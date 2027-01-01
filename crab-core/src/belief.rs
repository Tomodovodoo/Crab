//! Last-move inference of the tiles the opponent kept.
//!
//! Before its last move the opponent held seven tiles drawn uniformly from
//! the pool the observer could not see, so a rack's prior is its count of
//! physical subsets. Each hypothetical rack is scored by the static policy
//! (score plus KLV2 leave, softened by a temperature and a uniform floor) for
//! the probability of the move that was seen. An exchange reveals only its
//! tile count and sums over every discard. The posterior is a set of weighted
//! leaves, each with the pool its refill came from, so sampled racks follow
//! the draw rule: replacements come from the bag before any discard returns.
//!
//! Racks are proposed as uniform physical draws, written q below. For a
//! leave L kept after parting with T from rack R, the posterior over q is
//! g(L) = P(move | R) / prod C(R_t, T_t), which turns q's physical count of
//! L into the multiset count of R.
use crate::{
    Observation, Rack,
    klv::Klv,
    movegen::{Action, Hand, Kwg, Prepared, Supply, nonplacements},
    player::Rng,
    referee::{DISTRIBUTION, Draw, Placed, Public, PublicMove, scalar_board},
};
use std::time::Instant;
pub mod history;
pub mod kept;
pub mod late;
pub mod multiset;
pub mod pins;
pub mod racknet;
pub mod read;
/// The shared exact-density rack model interface (pins, SNIS, RackNet V2).
pub use pins::{Joint, LeaveModel, Traced};
pub mod single;
pub mod snis;
#[cfg(feature = "joint-leaf")]
pub mod valued;

/// Opponent rack distribution for a root search. Never used inside rollouts.
/// The type's `Default` stays `Uniform`: a record written before records
/// stored their rack models played uniform, and replays that way. What a
/// new search runs by default is `RackBelief::searched_default`.
#[derive(Clone, Copy, Debug, Default, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum RackBelief {
    #[default]
    Uniform,
    RackNet,
    /// The old path: score up to 2,048 racks before searching. Records tag it
    /// `bayesian`, as every record made before SNIS did, so those replay
    /// exactly as played. No command-line name selects it: only an old
    /// record does. Traces label it `bayesian-blocking`.
    Bayesian(f32),
    /// Live SNIS: RackNet's proposal reweighted by the static choice model
    /// at this temperature while the search runs. `bayesian` on the command
    /// line; records tag it `bayesian-snis`, so a replay never changes
    /// semantics.
    #[serde(rename = "bayesian-snis")]
    BayesianSnis(f32),
    /// Test of the SNIS plumbing: every stage runs with unit weights.
    #[serde(rename = "snis-unit")]
    SnisUnit,
}

impl std::str::FromStr for RackBelief {
    type Err = std::io::Error;
    fn from_str(s: &str) -> Result<Self, Self::Err> {
        let invalid = |msg| std::io::Error::new(std::io::ErrorKind::InvalidInput, msg);
        let s = s.trim().to_ascii_lowercase();
        let (name, arg) = s.split_once(':').map_or((s.as_str(), None), |(n,t)| (n,Some(t)));
        match (name, arg) {
            ("uniform", None) => Ok(Self::Uniform),
            ("racknet", None) => Ok(Self::RackNet),
            ("snis-unit", None) => Ok(Self::SnisUnit),
            ("bayesian-blocking", _) => Err(invalid("bayesian-blocking is reached only by replaying an old record; bayesian[:temperature] is SNIS")),
            ("bayesian" | "bayes", arg) => {
                let temperature = arg.map_or(Ok(Settings::default().policy.temperature), str::parse::<f32>)
                    .map_err(|_| invalid("invalid Bayesian temperature"))?;
                if !(temperature.is_finite() && temperature > 0.) {
                    Err(invalid("Bayesian temperature must be positive and finite"))
                } else {
                    Ok(Self::BayesianSnis(temperature))
                }
            }
            _ => Err(invalid("expected uniform, racknet or bayesian[:temperature]")),
        }
    }
}

impl std::fmt::Display for RackBelief {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::BayesianSnis(t) => write!(f, "bayesian:{t}"),
            Self::Bayesian(t) => write!(f, "bayesian-blocking:{t}"),
            other => f.write_str(other.as_str()),
        }
    }
}

impl RackBelief {
    /// The rack model every interface and searched arena player runs unless
    /// told otherwise: live SNIS (`bayesian`) at the default temperature,
    /// with RackNet V2 from manifest key `racknet` as its proposal.
    pub fn searched_default() -> Self {
        Self::BayesianSnis(Settings::default().policy.temperature)
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Uniform => "uniform",
            Self::RackNet => "racknet",
            Self::BayesianSnis(_) => "bayesian",
            Self::Bayesian(_) => "bayesian-blocking",
            Self::SnisUnit => "snis-unit",
        }
    }

    /// Worlds drawn from this belief carry importance weights that every
    /// estimator over worlds must apply.
    pub fn weighted(self) -> bool {
        matches!(self, Self::BayesianSnis(_) | Self::SnisUnit)
    }

    /// Draws its worlds from RackNet: directly, or as the SNIS proposal.
    /// A match binds such a seat to V2 like `racknet` itself.
    pub fn uses_racknet(self) -> bool {
        matches!(self, Self::RackNet | Self::BayesianSnis(_) | Self::SnisUnit)
    }
}

#[cfg(test)]
#[test]
fn bayesian_and_snis_unit_draw_from_racknet_like_racknet() {
    // A match binds every such seat to V2 (crab_arena check_racknet).
    for (name, uses) in [("uniform", false), ("racknet", true), ("bayesian", true), ("bayesian:0.5", true), ("snis-unit", true)] {
        assert_eq!(name.parse::<RackBelief>().unwrap().uses_racknet(), uses, "{name}");
    }
    assert!(!RackBelief::Bayesian(1.).uses_racknet());
}

/// Keep support for unlikely observations and for carries missed by the
/// finite Bayesian sample. This mixture is at the whole-world level.
pub const UNIFORM_SHARE: f64 = 0.05;
/// Root analysis can spend more proposals than the standard short probe.
pub const ROOT_HYPOTHESES: usize = 2048;

pub struct RootBelief {
    pool: Rack,
    model: PreparedModel,
}

/// The `racknet` model for this lexicon (`multiset::choose_model`), with
/// a notice, once per process, for each fallback.
pub(crate) fn racknet_choice(lex: &Kwg, klv: &Klv) -> multiset::Choice {
    let pending = multiset::resolving();
    let choice = multiset::choose_model(&lex.sha256(), &klv.sha256());
    // Still loading: this root deals from the fallback and is counted; the
    // once-per-process notices are for a fallback that lasts.
    if pending && choice != multiset::Choice::V2 {
        multiset::note_resolving_fallback();
        return choice;
    }
    match choice {
        multiset::Choice::V2 => {}
        multiset::Choice::V1 => {
            static NOTICE: std::sync::Once = std::sync::Once::new();
            NOTICE.call_once(|| eprintln!("crab: the RackNet file is not here; the smaller RackNet inside crab guesses the opponent's tiles"));
        }
        // No V2, and V1 was not fitted on this lexicon.
        multiset::Choice::Uniform => {
            static NOTICE: std::sync::Once = std::sync::Once::new();
            NOTICE.call_once(|| eprintln!("crab: the RackNet file is not here, and the smaller RackNet inside crab knows only NWL23; crab guesses the opponent's tiles from their last move alone"));
        }
    }
    choice
}

enum PreparedModel {
    /// The built-in V1 count model with static evidence.
    RackNet(Box<racknet::Law>),
    /// V2, when its weights are installed.
    RackNetV2(Box<multiset::Law>),
    Bayesian(Belief),
    Snis(Box<Snis>),
}

/// A weighted belief: the proposal and what its likelihood needs.
struct Snis {
    proposal: snis::Proposal,
    last: LastMove,
    policy: Policy,
    unit: bool,
    /// The static read's share of the target, and the unique leaves scored
    /// before the posterior freezes (`snis::Likelihood::with_target`).
    target: (f64, usize),
    /// Set once that many leaves are scored; later worlds draw from it.
    frozen: std::sync::OnceLock<snis::Particles>,
}

impl RootBelief {
    pub fn prepare(
        lex: &Kwg, klv: &Klv, v: &crate::player::View, mode: RackBelief,
        seed: u64, deadline: Instant,
    ) -> Option<Self> {
        let last = informative(v, mode)?;
        let spread = || v.scores[1] - v.scores[0] - racknet::points(last);
        let model = match mode {
            RackBelief::Uniform => return None,
            RackBelief::RackNet => {
                match racknet_choice(lex, klv) {
                    multiset::Choice::V2 => PreparedModel::RackNetV2(Box::new(
                        multiset::Law::predict(lex, klv, last, spread(), None).expect("matching V2 weights"),
                    )),
                    multiset::Choice::V1 => PreparedModel::RackNet(Box::new(racknet::Law::predict(lex, klv, last, spread()))),
                    multiset::Choice::Uniform => return None,
                }
            }
            RackBelief::BayesianSnis(_) | RackBelief::SnisUnit => {
                // The proposal is racknet's own model for this lexicon: V2
                // where its file is there, else V1 on NWL23. Elsewhere SNIS
                // weighs the physical prior, and snis-unit deals uniform
                // worlds as racknet does.
                let choice = racknet_choice(lex, klv);
                let share = snis::static_share(last.bag, choice != multiset::Choice::Uniform);
                let cap = snis::score_cap(deadline.saturating_duration_since(Instant::now()));
                let (law, refill): (Box<dyn LeaveModel>, _) = match choice {
                    multiset::Choice::V2 => (Box::new(multiset::Law::predict(lex, klv, last, spread(), None)
                        .expect("matching V2 weights")), snis::Refill::Draw),
                    multiset::Choice::V1 => (Box::new(racknet::Law::predict(lex, klv, last, spread())), snis::Refill::TileByTile),
                    multiset::Choice::Uniform if mode == RackBelief::SnisUnit => return None,
                    multiset::Choice::Uniform => {
                        let mut pool = last.unseen;
                        for (n, k) in pool.iter_mut().zip(last.placed()) { *n -= k }
                        (Box::new(snis::Uniform { pool, k: 7 - last.draws() }), snis::Refill::Draw)
                    }
                };
                let mut policy = Settings::default().policy;
                if let RackBelief::BayesianSnis(t) = mode {
                    assert!(t.is_finite() && t > 0.);
                    policy.temperature = t;
                }
                PreparedModel::Snis(Box::new(Snis {
                    proposal: snis::Proposal::with_refill(law, last, refill),
                    last: last.clone(),
                    policy,
                    unit: mode == RackBelief::SnisUnit,
                    target: (share, cap),
                    frozen: Default::default(),
                }))
            }
            RackBelief::Bayesian(temperature) => {
                assert!(temperature.is_finite() && temperature > 0.);
                let mut settings = Settings::default();
                settings.policy.temperature = temperature;
                settings.max_racks = ROOT_HYPOTHESES;
                let now = Instant::now();
                let until = now + deadline.saturating_duration_since(now).mul_f32(settings.share);
                let b = infer(lex, klv, last, &settings, until, seed);
                if b.effective == 0. { return None }
                PreparedModel::Bayesian(b)
            }
        };
        Some(Self { pool: v.unseen, model })
    }

    /// An unweighted world. A weighted belief refuses: its worlds must go
    /// through `sample_traced` and an estimator that applies W.
    pub fn sample(&self, rng: &mut Rng) -> Rack {
        assert!(!self.weighted(), "a weighted rack belief reached an unweighted consumer");
        if (rng.next() >> 11) as f64 / ((1u64 << 53) as f64) < UNIFORM_SHARE {
            return single::draw(&self.pool, 7, rng);
        }
        match &self.model {
            PreparedModel::RackNet(law) => law.sample_rack(rng),
            PreparedModel::RackNetV2(law) => law.sample_rack(rng),
            PreparedModel::Bayesian(b) => b.sample(rng).expect("positive posterior mass"),
            PreparedModel::Snis(_) => unreachable!(),
        }
    }

    pub fn weighted(&self) -> bool {
        matches!(self.model, PreparedModel::Snis(_))
    }

    /// A world with its leave and log importance ratio. An unweighted belief
    /// gives ratio zero and draws exactly as `sample`.
    pub fn sample_traced(&self, rng: &mut Rng) -> snis::TracedLeave {
        self.sample_world(u64::MAX, rng)
    }

    /// `sample_traced` for a numbered world. Worlds from the freeze on draw
    /// their leave from the scored particles; an earlier world redone after
    /// an interruption draws exactly as it first did.
    pub fn sample_world(&self, world: u64, rng: &mut Rng) -> snis::TracedLeave {
        match &self.model {
            PreparedModel::Snis(s) => {
                if let Some(p) = s.frozen.get() && world >= p.from {
                    return s.proposal.sample_particle(p, rng);
                }
                let mut t = s.proposal.sample(rng);
                if s.unit { t.log_ratio = 0. }
                t
            }
            _ => {
                let rack = self.sample(rng);
                snis::TracedLeave { rack, leave: [0; 27], log_ratio: 0., scored: false }
            }
        }
    }

    /// The live likelihood scorer for a weighted belief, on a background
    /// pool of `threads`.
    pub fn weigher<'a>(&'a self, lex: &'a Kwg, klv: &'a Klv, threads: usize) -> Option<snis::Weigher<'a>> {
        let PreparedModel::Snis(s) = &self.model else { return None };
        Some(snis::Weigher {
            likelihood: snis::Likelihood::new(lex, klv, &s.last, s.policy, s.unit).with_target(s.target.0, s.target.1),
            pool: snis::pool(threads),
            frozen: &s.frozen,
            barrier: Default::default(),
        })
    }
}

/// The last move a rack model can read: a model other than uniform, a full
/// rack with tiles still to draw, and a move that explains the unseen pool.
/// Whether a model other than uniform can read this root's last move: the
/// roots on which `racknet` and `bayesian` change the deal. A function of the
/// position alone, whatever model is asked for.
pub fn readable(v: &crate::player::View) -> bool {
    informative(v, RackBelief::RackNet).is_some()
}

pub(crate) fn informative(v: &crate::player::View, mode: RackBelief) -> Option<&LastMove> {
    let last = v.last.as_ref()?;
    if mode == RackBelief::Uniform || v.opponent_rack_size != 7 || last.draws() == 7
        || count(&v.unseen) <= 7
        || single::minus(&last.unseen, &last.placed()) != Some(v.unseen)
    {
        return None;
    }
    Some(last)
}

#[derive(Clone, Copy, Debug)]
pub struct Policy {
    /// Equity points per unit of log odds.
    pub temperature: f32,
    /// Probability spread evenly over every legal action.
    pub floor: f32,
}

#[derive(Clone, Copy, Debug)]
pub struct Settings {
    pub policy: Policy,
    /// Most hypothetical racks to score.
    pub max_racks: usize,
    /// Share of the time left before the deadline that inference may use.
    pub share: f32,
}

impl Default for Settings {
    fn default() -> Self {
        Self {
            policy: Policy {
                temperature: 3.0,
                floor: 0.05,
            },
            max_racks: 192,
            share: 0.15,
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub enum Seen {
    /// The scalar placement and the physical tiles it used.
    Place(Action, Rack),
    /// Only the number of tiles exchanged is public.
    Exchange(u8),
    Pass,
}

impl Seen {
    fn public_move(mv: &PublicMove) -> Self {
        match mv {
            PublicMove::Place(tiles) => Self::placed(tiles),
            PublicMove::Exchange(n) => Self::Exchange(*n),
            PublicMove::Pass => Self::Pass,
        }
    }

    pub fn placed(tiles: &[Placed]) -> Self {
        let mut slots = [0u16; 7];
        let mut used = [0u8; 27];
        let mut sorted = tiles.to_vec();
        sorted.sort_by_key(|t| t.square);
        for (slot, t) in slots.iter_mut().zip(&sorted) {
            *slot = ((u16::from(t.square) + 1) << 6)
                | (u16::from(t.tile.blank) << 5)
                | u16::from(t.tile.letter);
            used[if t.tile.blank {
                26
            } else {
                usize::from(t.tile.letter)
            }] += 1;
        }
        Self::Place(Action::Place(slots), used)
    }
}

/// What the observer knew as the opponent made its last move.
#[derive(Clone, Debug, PartialEq)]
pub struct LastMove {
    /// Scalar board before the move.
    pub board: [u8; 225],
    /// Opponent rack plus bag before the move, and the observer's own
    /// `hidden` tiles.
    pub unseen: Rack,
    /// Bag size before the move. The opponent held seven tiles.
    pub bag: usize,
    pub seen: Seen,
    /// Tiles of the observer's own rack it does not know (a host that names
    /// only some of them, or none). They are in `unseen`, so the pool the
    /// opponent's rack is read from holds them, but neither in the
    /// opponent's rack nor in `bag`, which stays the true bag for the
    /// move's draws and for which alternatives were legal. Zero whenever
    /// the observer knows its rack, as every game does.
    pub hidden: usize,
}

fn count(rack: &Rack) -> usize {
    rack.iter().map(|&n| usize::from(n)).sum()
}

fn choose(n: usize, k: usize) -> f64 {
    (0..k).fold(1.0, |c, i| c * (n - i) as f64 / (i + 1) as f64)
}

/// Physical subsets of the pool that form this multiset.
pub fn ways(pool: &Rack, tiles: &Rack) -> f64 {
    pool.iter()
        .zip(tiles)
        .map(|(&n, &k)| choose(n.into(), k.into()))
        .product()
}

/// Probability of this multiset when drawing its tile count without replacement.
pub fn physical_probability(pool: &Rack, tiles: &Rack) -> f64 {
    if tiles.iter().zip(pool).any(|(k, n)| k > n) {
        return 0.;
    }
    ways(pool, tiles) / choose(count(pool), count(tiles))
}

impl LastMove {
    pub fn new(
        board: [u8; 225],
        unseen: Rack,
        bag: usize,
        seen: Seen,
    ) -> Result<Self, &'static str> {
        Self::hiding(board, unseen, bag, seen, 0)
    }

    /// `new` for an observer whose own rack hides `hidden` tiles of `unseen`.
    pub fn hiding(
        board: [u8; 225],
        unseen: Rack,
        bag: usize,
        seen: Seen,
        hidden: usize,
    ) -> Result<Self, &'static str> {
        let mut free = DISTRIBUTION;
        for &cell in board.iter().filter(|&&cell| cell != 0) {
            let tile = if cell & 128 != 0 {
                26
            } else {
                usize::from(cell & 127) - 1
            };
            free[tile] = free[tile]
                .checked_sub(1)
                .ok_or("board exceeds tile distribution")?;
        }
        if bag == 0 || count(&unseen) != 7 + bag + hidden || unseen.iter().zip(free).any(|(&n, f)| n > f) {
            return Err("unseen pool violates tile conservation");
        }
        match &seen {
            Seen::Place(Action::Place(slots), used) => {
                let squares = slots.iter().take_while(|&&s| s != 0);
                if count(used) == 0
                    || used.iter().zip(unseen).any(|(&n, u)| n > u)
                    || squares.clone().count() != count(used)
                    || squares
                        .clone()
                        .any(|&s| board[usize::from(s >> 6) - 1] != 0)
                {
                    return Err("placement disagrees with the board or the unseen pool");
                }
            }
            Seen::Place(..) => return Err("placement must be a scalar placement"),
            Seen::Exchange(n) if bag < 7 || !(1..=7).contains(n) => {
                return Err("illegal exchange");
            }
            _ => {}
        }
        Ok(Self {
            board,
            unseen,
            bag,
            seen,
            hidden,
        })
    }

    /// Reverses the opponent's last public move from the mover's observation.
    /// Returns nothing before the first move and once the bag is empty, when
    /// the opponent's rack is the whole unseen pool.
    pub fn of(o: &Observation<'_, Public, Vec<Draw>>) -> Result<Option<Self>, &'static str> {
        Self::of_hiding(o, 0)
    }

    /// `of` for an observer whose rack (`o.own.rack`) names only some of
    /// its tiles: `hidden` more are in `o.unseen`, beside the opponent's
    /// rack and the `o.bag_size` tiles of the true bag.
    pub fn of_hiding(o: &Observation<'_, Public, Vec<Draw>>, hidden: usize) -> Result<Option<Self>, &'static str> {
        let Some((last, _)) = o.public.history.last() else {
            return Ok(None);
        };
        if o.bag_size == 0 || o.public.terminal {
            return Ok(None);
        }
        let board = scalar_board(&o.public.board);
        let mut seen_tiles = o.own.rack;
        for &cell in board.iter().filter(|&&cell| cell != 0) {
            seen_tiles[if cell & 128 != 0 {
                26
            } else {
                usize::from(cell & 127) - 1
            }] += 1;
        }
        if o.opponent_rack_size != 7
            || (0..27).any(|t| seen_tiles[t] + o.unseen[t] != DISTRIBUTION[t])
        {
            return Err("observation violates tile conservation");
        }
        let seen = Seen::public_move(last);
        Self::rewind(board, o.unseen, o.bag_size, seen, hidden).map(Some)
    }

    /// Recover the previous public decision from the next seat's observation.
    /// A nonempty bag means every tile placed on the preceding turn was refilled.
    /// `hidden` as in `hiding`.
    pub(crate) fn rewind(
        mut board: [u8; 225], mut unseen: Rack, mut bag: usize, seen: Seen, hidden: usize,
    ) -> Result<Self, &'static str> {
        if let Seen::Place(Action::Place(slots), used) = &seen {
            for &slot in slots.iter().take_while(|&&s| s != 0) {
                board[usize::from(slot >> 6) - 1] = 0;
            }
            for (n, k) in unseen.iter_mut().zip(used) {
                *n += k;
            }
            bag += count(used);
        }
        Self::hiding(board, unseen, bag, seen, hidden)
    }

    /// Tiles the opponent visibly parted with.
    pub fn placed(&self) -> Rack {
        match &self.seen {
            Seen::Place(_, used) => *used,
            _ => [0; 27],
        }
    }

    /// Tiles drawn after the move.
    pub fn draws(&self) -> usize {
        match &self.seen {
            Seen::Place(_, used) => count(used).min(self.bag),
            Seen::Exchange(n) => usize::from(*n),
            Seen::Pass => 0,
        }
    }

    /// The bag once the move is made and refilled.
    pub fn bag_after(&self) -> usize {
        self.bag.saturating_sub(count(&self.placed()))
    }

    /// Uniform physical-tile probability of a leave, with the played tiles
    /// removed from the pool. For an exchange the leave is any subset of the
    /// unseen pool.
    pub fn uniform(&self, leave: &Rack) -> f64 {
        let mut pool = self.unseen;
        for (n, k) in pool.iter_mut().zip(self.placed()) {
            *n -= k;
        }
        ways(&pool, leave) / choose(count(&pool), count(leave))
    }

    /// Racks to score with their proposal weights: every distinct rack in
    /// random order when at most `max` exist, otherwise `max` uniform
    /// physical draws.
    pub fn hypotheses(&self, max: usize, rng: &mut Rng) -> Hypotheses {
        let used = self.placed();
        let mut pool = self.unseen;
        for (n, k) in pool.iter_mut().zip(used) {
            *n -= k;
        }
        proposals(&pool, 7 - count(&used), &used, max, rng)
    }
}

/// Proposes `size` tiles from the pool, each returned together with `keep`.
pub fn proposals(pool: &Rack, size: usize, keep: &Rack, max: usize, rng: &mut Rng) -> Hypotheses {
    let mut distinct = [0u64; 8];
    distinct[0] = 1;
    for &n in pool {
        for have in (1..=size).rev() {
            distinct[have] = (1..=have.min(n.into())).fold(distinct[have], |sum, k| {
                sum.saturating_add(distinct[have - k])
            });
        }
    }
    let with_kept = |mut tiles: Rack| {
        for (n, k) in tiles.iter_mut().zip(keep) {
            *n += k;
        }
        tiles
    };
    let mut racks = Vec::new();
    if distinct[size] <= max as u64 {
        fn visit(pool: &Rack, from: usize, need: usize, held: &mut Rack, out: &mut Vec<Rack>) {
            if need == 0 {
                return out.push(*held);
            }
            for tile in from..27 {
                if held[tile] < pool[tile] {
                    held[tile] += 1;
                    visit(pool, tile, need - 1, held, out);
                    held[tile] -= 1;
                }
            }
        }
        let mut drawn = Vec::new();
        visit(pool, 0, size, &mut [0; 27], &mut drawn);
        for i in (1..drawn.len()).rev() {
            drawn.swap(i, rng.below(i + 1));
        }
        let all = choose(count(pool), size);
        racks.extend(drawn.iter().map(|d| (with_kept(*d), ways(pool, d))));
        return Hypotheses {
            mass: all / racks.len() as f64,
            racks,
            enumerated: true,
        };
    }
    let mut tiles = Vec::new();
    for (tile, &n) in pool.iter().enumerate() {
        tiles.extend(std::iter::repeat_n(tile as u8, n.into()));
    }
    for _ in 0..max {
        let mut drawn = [0u8; 27];
        for i in 0..size {
            let j = i + rng.below(tiles.len() - i);
            tiles.swap(i, j);
            drawn[usize::from(tiles[i])] += 1;
        }
        racks.push((with_kept(drawn), 1.0));
    }
    Hypotheses {
        racks,
        mass: 1.0,
        enumerated: false,
    }
}

pub struct Hypotheses {
    /// Seven-tile racks before the move, each with its proposal weight.
    pub racks: Vec<(Rack, f64)>,
    /// Dividing a sum of weighted values by `mass` times the number of racks
    /// scored estimates their mean under uniform physical draws.
    pub mass: f64,
    pub enumerated: bool,
}

/// One rack's legal actions under the static policy.
#[derive(Default)]
pub struct Scored {
    pub equities: Vec<f32>,
    /// Actions matching what was seen: the tiles parted with and the equity.
    pub seen: Vec<(Rack, f32)>,
    /// The seen move was an exchange, whose discards are hidden.
    pub hidden: bool,
}

impl Policy {
    pub fn probability(&self, equities: &[f32], equity: f32) -> f64 {
        let peak = equities.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let soft = |e: f32| f64::from((e - peak) / self.temperature).exp();
        let total: f64 = equities.iter().map(|&e| soft(e)).sum();
        let floor = f64::from(self.floor);
        (1.0 - floor) * soft(equity) / total + floor / equities.len() as f64
    }
}

impl Scored {
    /// g for one way of parting with tiles. A visible placement divides by
    /// the multiset correction. Hidden discards of a sampled rack need none:
    /// summing them replaces a uniform physical choice of discard.
    pub fn part(&self, policy: &Policy, rack: &Rack, gone: &Rack, equity: f32) -> f64 {
        let correction = if self.hidden { 1.0 } else { ways(rack, gone) };
        policy.probability(&self.equities, equity) / correction
    }

    /// g for this rack, summed over the discards an exchange could hide.
    pub fn weight(&self, policy: &Policy, rack: &Rack) -> f64 {
        self.seen
            .iter()
            .map(|(gone, equity)| self.part(policy, rack, gone, *equity))
            .sum()
    }
}

/// What every part of one rack is worth to the placement that leaves it: its
/// leave value and the points for the tiles played. A rack with blanks lists
/// tens of thousands of moves, and they leave at most 128 different sets.
struct Left {
    rack: Rack,
    /// What one tile of each kind adds to a part's index.
    strides: [u8; 27],
    values: Vec<f32>,
}

/// Part of a rack while its moves are listed, and its index in [`Left`].
#[derive(Clone, Copy)]
struct Held<'l> {
    hand: Hand,
    at: usize,
    strides: &'l [u8; 27],
}

impl Supply for Held<'_> {
    fn natural_letters(self) -> u32 {
        self.hand.natural_letters()
    }

    fn take(self, tile: u8) -> Option<Self> {
        let hand = self.hand.take(tile)?;
        Some(Self { hand, at: self.at - usize::from(self.strides[usize::from(tile)]), ..self })
    }
}

impl Left {
    fn new(klv: &Klv, placed: &[f32; 8], rack: &Rack) -> Self {
        let held = count(rack);
        let (mut strides, mut parts) = ([0; 27], vec![[0; 27]]);
        for t in (0..27).filter(|&t| rack[t] > 0) {
            strides[t] = parts.len() as u8;
            parts = (0..=rack[t]).flat_map(|n| parts.iter().map(move |p| { let mut p = *p; p[t] = n; p })).collect();
        }
        Self { rack: *rack, strides, values: parts.iter().map(|p| placed[held - count(p)] + klv.leave_value(p)).collect() }
    }

    fn whole(&self) -> Held<'_> {
        Held { hand: self.rack.into(), at: self.values.len() - 1, strides: &self.strides }
    }
}

pub struct Predictor<'a> {
    klv: &'a Klv,
    prepared: Prepared<'a>,
    last: &'a LastMove,
    /// Points for the number of tiles a placement plays.
    placed: [f32; 8],
}

impl<'a> Predictor<'a> {
    pub fn new(kwg: &'a Kwg, klv: &'a Klv, last: &'a LastMove) -> Self {
        Self {
            klv,
            prepared: Prepared::new(kwg, &last.board),
            last,
            placed: [0.; 8],
        }
    }

    /// Rank moves as the engine's own static equity does, tiles placed
    /// included. Without it equity is score plus leave.
    pub fn with_placed(mut self) -> Self {
        self.placed = crate::movegen::tiles_left::by_played(self.last.bag);
        self
    }

    pub fn score(&self, rack: &Rack, out: &mut Scored) {
        out.equities.clear();
        out.seen.clear();
        let seen = &self.last.seen;
        out.hidden = matches!(seen, Seen::Exchange(_));
        let left = Left::new(self.klv, &self.placed, rack);
        for lane in 0..30 {
            self.prepared
                .walk_lane(lane, left.whole(), |action, score, leave: Held| {
                    let equity = score as f32 + left.values[leave.at];
                    out.equities.push(equity);
                    if let Seen::Place(placement, used) = seen
                        && *placement == action
                    {
                        out.seen.push((*used, equity));
                    }
                });
        }
        nonplacements(*rack, self.last.bag, |action| {
            let mut leave = *rack;
            let gone = match action {
                Action::Exchange(tiles) => tiles,
                _ => [0; 27],
            };
            for (kept, n) in leave.iter_mut().zip(gone) {
                *kept -= n;
            }
            let equity = self.klv.leave_value(&leave);
            out.equities.push(equity);
            if match (seen, action) {
                (Seen::Exchange(n), Action::Exchange(_)) => count(&gone) == usize::from(*n),
                (Seen::Pass, Action::Pass) => true,
                _ => false,
            } {
                out.seen.push((gone, equity));
            }
        });
    }
}

/// Weighted leaves with the pools their refills came from.
pub struct Belief {
    /// Leave, refill pool and cumulative weight.
    particles: Vec<(Rack, Rack, f64)>,
    draws: usize,
    /// Racks scored before the deadline.
    pub racks: usize,
    pub enumerated: bool,
    /// Effective number of equally weighted racks.
    pub effective: f64,
    pub micros: u64,
}

pub fn infer(
    kwg: &Kwg,
    klv: &Klv,
    last: &LastMove,
    settings: &Settings,
    deadline: Instant,
    seed: u64,
) -> Belief {
    infer_prior(kwg, klv, last, settings, deadline, seed, None)
}

fn infer_prior(
    kwg: &Kwg,
    klv: &Klv,
    last: &LastMove,
    settings: &Settings,
    deadline: Instant,
    seed: u64,
    tilt: Option<&history::Tilt>,
) -> Belief {
    infer_core(kwg, klv, last, settings, deadline, seed, tilt, None).0
}

/// Physical tiles the opponent is known to have kept, and known to have
/// drawn after the move (so held before it by nobody the move involved).
#[derive(Clone, Copy)]
pub(crate) struct PinPair<'a> {
    pub kept: &'a Rack,
    pub drawn: &'a Rack,
}

/// The posterior given pins, and the pinned event's weight: the sum of
/// posterior weights over every rack, as a share of the uniform physical
/// proposal count, before the drawn pins' refill chance.
pub(crate) fn infer_pinned(
    kwg: &Kwg, klv: &Klv, last: &LastMove, settings: &Settings, deadline: Instant, seed: u64, pins: PinPair<'_>,
) -> (Belief, f64) {
    infer_core(kwg, klv, last, settings, deadline, seed, None, Some(pins))
}

#[allow(clippy::too_many_arguments)]
fn infer_core(
    kwg: &Kwg,
    klv: &Klv,
    last: &LastMove,
    settings: &Settings,
    deadline: Instant,
    seed: u64,
    tilt: Option<&history::Tilt>,
    pins: Option<PinPair<'_>>,
) -> (Belief, f64) {
    let start = Instant::now();
    let mut rng = Rng::new(seed ^ 0x6a09e667f3bcc909);
    // With pins, racks hold the kept pins and propose the rest from the
    // pool without any pinned tile, so each proposal counts the physical
    // racks that hold the kept pins and none of the drawn ones.
    let (mut hypotheses, physical) = match pins {
        None => (last.hypotheses(settings.max_racks.max(1), &mut rng), 0.),
        Some(p) => {
            let used = last.placed();
            let pool = single::minus(&single::minus(&single::minus(&last.unseen, &used).unwrap(), p.kept).unwrap(), p.drawn).unwrap();
            let size = 7 - count(&used) - count(p.kept);
            let keep = single::plus(&used, p.kept);
            (proposals(&pool, size, &keep, settings.max_racks.max(1), &mut rng), choose(count(&pool), size))
        }
    };
    if let Some(tilt) = tilt {
        history::reweight(last, tilt, &mut hypotheses, &mut rng);
    }
    let predictor = Predictor::new(kwg, klv, last);
    let mut scored = Scored::default();
    let mut particles = Vec::new();
    let (mut total, mut sum, mut squares, mut racks) = (0.0, 0.0, 0.0, 0);
    for (rack, proposal) in &hypotheses.racks {
        if racks > 0 && Instant::now() >= deadline {
            break;
        }
        racks += 1;
        predictor.score(rack, &mut scored);
        let mut pool = last.unseen;
        for (n, k) in pool.iter_mut().zip(rack) {
            *n -= k;
        }
        let mut whole = 0.0;
        for (gone, equity) in &scored.seen {
            let mut weight = proposal * scored.part(&settings.policy, rack, gone, *equity);
            let mut leave = *rack;
            for (kept, n) in leave.iter_mut().zip(gone) {
                *kept -= n;
            }
            let mut refill = pool;
            if let Some(p) = pins {
                // A hidden discard spares the kept pins: of the physical
                // ways to part with `gone`, those that avoid them.
                let Some(free) = single::minus(rack, p.kept) else { continue };
                if single::minus(&free, gone).is_none() {
                    continue;
                }
                if scored.hidden {
                    weight *= ways(&free, gone) / ways(rack, gone);
                }
                // The drawn pins were in the bag; the rest of the refill is
                // drawn around them.
                leave = single::plus(&leave, p.drawn);
                refill = single::minus(&pool, p.drawn).expect("drawn pins are in the bag");
            }
            whole += weight;
            total += weight;
            particles.push((leave, refill, total));
        }
        sum += whole;
        squares += whole * whole;
    }
    let belief = Belief {
        particles,
        draws: last.draws() - pins.map_or(0, |p| count(p.drawn)),
        racks,
        enumerated: hypotheses.enumerated && racks == hypotheses.racks.len(),
        effective: if squares > 0.0 {
            sum * sum / squares
        } else {
            0.0
        },
        micros: start.elapsed().as_micros() as u64,
    };
    // The mean weight per uniform physical proposal, times their number.
    let evidence = if racks > 0 { sum / (hypotheses.mass * racks as f64) * physical } else { 0. };
    (belief, evidence)
}

impl Belief {
    /// A belief from weighted leaves, each with the pool its refill came
    /// from. `racks` is the number of hypothetical racks behind them.
    pub fn from_weighted(
        parts: impl IntoIterator<Item = (Rack, Rack, f64)>,
        draws: usize,
        racks: usize,
        enumerated: bool,
    ) -> Self {
        let (mut total, mut squares) = (0.0, 0.0);
        let particles: Vec<_> = parts
            .into_iter()
            .map(|(leave, pool, weight)| {
                total += weight;
                squares += weight * weight;
                (leave, pool, total)
            })
            .collect();
        Self {
            particles,
            draws,
            racks,
            enumerated,
            effective: if squares > 0.0 { total * total / squares } else { 0.0 },
            micros: 0,
        }
    }

    /// Exact predictive mass under the finite mixture used by `sample`.
    /// A caller may score a recorded full rack after making its prediction.
    pub fn rack_probability(&self, rack: &Rack) -> Option<f64> {
        let total = self.particles.last()?.2;
        if total <= 0. {
            return None;
        }
        let mut previous = 0.;
        let mut probability = 0.;
        for (leave, pool, cumulative) in &self.particles {
            let weight = (cumulative - previous) / total;
            previous = *cumulative;
            if leave.iter().zip(rack).any(|(kept, held)| kept > held) {
                continue;
            }
            let drawn = std::array::from_fn(|t| rack[t] - leave[t]);
            if count(&drawn) == self.draws {
                probability += weight * physical_probability(pool, &drawn);
            }
        }
        Some(probability)
    }

    /// Draws the opponent's current rack: a leave by posterior weight, then
    /// its refill from the tiles that were in the bag.
    pub fn sample(&self, rng: &mut Rng) -> Option<Rack> {
        let total = self.particles.last()?.2;
        if total <= 0.0 {
            return None;
        }
        let target = (rng.next() >> 11) as f64 / (1u64 << 53) as f64 * total;
        let at = self
            .particles
            .partition_point(|p| p.2 <= target)
            .min(self.particles.len() - 1);
        let (mut rack, pool, _) = self.particles[at];
        let mut left = pool;
        let mut remaining = count(&left);
        for _ in 0..self.draws {
            let mut pick = rng.below(remaining);
            let tile = left
                .iter()
                .position(|&n| {
                    let here = usize::from(n);
                    if pick < here {
                        true
                    } else {
                        pick -= here;
                        false
                    }
                })
                .unwrap();
            left[tile] -= 1;
            rack[tile] += 1;
            remaining -= 1;
        }
        Some(rack)
    }
}
