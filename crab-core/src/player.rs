//! Baseline player: static equity (score plus KLV2 leave) and a Monte Carlo
//! search that plays each candidate on the same sampled hidden worlds and
//! continues with the static policy. Every simulated actor chooses from its
//! own rack and the public board. With an empty bag the opponent's rack is
//! public knowledge by tile counting, and only then does the policy read it.
#[cfg(feature = "joint-leaf")]
pub mod cutoff;
#[cfg(feature = "joint-leaf")]
pub mod boundary;
mod blocks;
mod deep;
pub mod clock;
mod crew;
pub mod depletion;
pub mod depletion_tree;
pub mod finite;
pub mod endgame;
pub mod even;
#[cfg(feature = "joint-leaf")]
pub mod finalists;
pub mod last_draw;
pub mod late_mid;
pub mod match_expectation;
pub mod next;
pub mod analysis;
#[doc(hidden)]
pub mod bench;
pub mod plystats;
pub mod published;
pub mod one_tile;
pub mod pre_endgame;
#[cfg(feature = "joint-leaf")]
pub mod midgame;
#[cfg(feature = "joint-leaf")]
pub mod searched_settlement;
pub mod training_endgame;

use crate::{
    Rack,
    belief::{self, LastMove},
    klv::{Klv, Statics},
    movegen::{Action, Kwg, Prepared, nonplacements},
    referee::{Draw, Public, VALUES, scalar_board},
};
use std::{sync::Mutex, time::Instant};

/// Everything one player may know when it is their turn.
#[derive(Clone, Debug)]
pub struct View {
    /// Scalar generator bytes: 0 empty, 1..=26 letter, bit 7 for a blank.
    pub board: [u8; 225],
    pub rack: Rack,
    /// Opponent rack plus bag.
    pub unseen: Rack,
    pub opponent_rack_size: usize,
    pub scores: [i32; 2],
    pub scoreless: u8,
    /// The opponent's last move as this player saw it, while the bag lasts.
    pub last: Option<LastMove>,
}

#[derive(Clone, Copy, Debug)]
pub struct Config {
    /// Static-equity shortlist size.
    pub candidates: usize,
    /// Plies simulated after the candidate while the bag holds tiles.
    pub plies: usize,
    pub threads: usize,
    /// Stop after this many rounds per thread even if time remains.
    pub max_rounds: u64,
    /// Sample opponent racks from last-move inference instead of uniformly.
    pub belief: Option<belief::Settings>,
}

impl View {
    /// The view of the player to move.
    pub fn of(observation: &crate::Observation<'_, Public, Vec<Draw>>) -> Self {
        let public = observation.public;
        let me = public.turn;
        Self {
            board: scalar_board(&public.board),
            rack: observation.own.rack,
            unseen: observation.unseen,
            opponent_rack_size: observation.opponent_rack_size,
            scores: [public.scores[me], public.scores[1 - me]],
            scoreless: public.scoreless,
            last: LastMove::of(observation).expect("referee observation conserves tiles"),
        }
    }
}

impl Default for Config {
    fn default() -> Self {
        Self {
            candidates: 16,
            plies: 2,
            threads: 1,
            max_rounds: u64::MAX,
            belief: None,
        }
    }
}

#[derive(Clone, Debug)]
pub struct Candidate {
    pub action: Action,
    pub score: i32,
    /// Root ranking score supplied by the static evaluator or the policy.
    pub prior: f32,
    pub samples: u64,
    pub mean: f64,
}

#[derive(Clone, Debug)]
pub struct Challenge {
    pub survivors: u32,
    pub pairs: u64,
    pub advantage: f64,
    pub switched: bool,
    pub retained_early: bool,
    pub elapsed: std::time::Duration,
}

// For a fixed pair, X is the rival's four-ply MP minus the incumbent's.
// Under E[X | past] >= 0 each product has conditional expectation at most
// its previous value, since |X| <= 1. Their equal-weight mixture crosses
// 200 with probability at most 1/200 under that null (Ville's inequality).
fn retain_incumbent(products: &mut [f64; 6], difference: f64) -> bool {
    paired_evidence(products, -difference) >= 1200.
}

/// Sum of six nonnegative betting processes. Divide by six for their mean.
fn paired_evidence(products: &mut [f64; 6], advantage: f64) -> f64 {
    debug_assert!((-1.0..=1.0).contains(&advantage));
    for (product, fraction) in products
        .iter_mut()
        .zip([1., 0.5, 0.25, 0.125, 0.0625, 0.03125])
    {
        *product *= 1.0 + fraction * advantage;
    }
    products.iter().sum()
}

#[derive(Clone, Debug)]
pub struct Choice {
    pub action: Action,
    pub score: i32,
    /// Chosen action first, then remaining candidates in shallow search order.
    pub candidates: Vec<Candidate>,
    pub rounds: u64,
    /// Balanced four-ply finalist pairs, paired rival advantage, and elapsed time.
    pub challenge: Option<Challenge>,
    /// Racks scored, effective racks and microseconds spent on inference.
    pub belief: Option<(usize, f64, u64)>,
}

pub fn points(rack: &Rack) -> i32 {
    rack.iter()
        .zip(VALUES)
        .map(|(&n, v)| i32::from(n) * i32::from(v))
        .sum()
}

fn count(rack: &Rack) -> usize {
    rack.iter().map(|&n| usize::from(n)).sum()
}


#[derive(Clone)]
pub struct Rng(u64);
impl Rng {
    pub fn new(seed: u64) -> Self {
        Self(seed)
    }
    pub(crate) fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e3779b97f4a7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
        z ^ (z >> 31)
    }
    /// Unbiased index below n.
    pub fn below(&mut self, n: usize) -> usize {
        let n = n as u64;
        loop {
            let z = self.next();
            if z >= n.wrapping_neg() % n {
                return (z % n) as usize;
            }
        }
    }
    fn shuffle(&mut self, tiles: &mut [u8]) {
        for i in (1..tiles.len()).rev() {
            tiles.swap(i, self.below(i + 1));
        }
    }
}

/// Draw order for one physical English deal. Keeping the tiles inline makes
/// a branch independent of its siblings without allocating a vector.
#[derive(Clone, Copy)]
struct DrawBag {
    tiles: [u8; 100],
    /// The tiles still in the bag are `tiles[start..end]`.
    start: u8,
    end: u8,
    own_ends: bool,
}

impl DrawBag {
    fn new(draws: &[u8]) -> Self {
        let mut tiles = [0; 100];
        tiles[..draws.len()].copy_from_slice(draws);
        Self { tiles, start: 0, end: draws.len() as u8, own_ends: false }
    }

    /// The same order, but the second seat draws from its front. Any order is
    /// as likely as any other, so no player's draws change in law. What changes
    /// is how root moves compare in one world: one that takes more tiles no
    /// longer shifts what the other player draws next, and on 2,746 recorded
    /// positions the gap between two moves varied 17% less (SEAT-DRAWS.md).
    fn own_ends(self) -> Self {
        Self { own_ends: true, ..self }
    }

    fn pop(&mut self) -> Option<u8> {
        if self.start == self.end {
            return None;
        }
        self.end -= 1;
        Some(self.tiles[self.end as usize])
    }

    /// The next tile for this seat.
    fn draw(&mut self, seat: usize) -> Option<u8> {
        if !self.own_ends || seat == 0 {
            return self.pop();
        }
        let tile = *self.first()?;
        self.start += 1;
        Some(tile)
    }

    /// Puts a tile back at depth `at`. A player returns tiles only after
    /// drawing as many.
    fn insert(&mut self, at: usize, tile: u8) {
        if self.end as usize == self.tiles.len() {
            self.tiles.copy_within(self.start as usize.., self.start as usize - 1);
            self.start -= 1;
            self.end -= 1;
        }
        let (at, end) = (self.start as usize + at, self.end as usize);
        self.tiles.copy_within(at..end, at + 1);
        self.tiles[at] = tile;
        self.end += 1;
    }
}

impl std::ops::Deref for DrawBag {
    type Target = [u8];
    fn deref(&self) -> &[u8] {
        &self.tiles[self.start as usize..self.end as usize]
    }
}

impl std::ops::DerefMut for DrawBag {
    fn deref_mut(&mut self) -> &mut [u8] {
        &mut self.tiles[self.start as usize..self.end as usize]
    }
}

/// A fully specified game state. Tiles are drawn from the end of the bag, by
/// the second seat from its front where the bag says so.
/// `prepared` always equals `Prepared::new` on `board`; placements update it
/// in place instead of rebuilding all 450 cells.
#[derive(Clone)]
struct State<'k> {
    kwg: &'k Kwg,
    board: [u8; 225],
    prepared: Prepared<'k>,
    racks: [Rack; 2],
    bag: DrawBag,
    scores: [i32; 2],
    turn: usize,
    scoreless: u8,
    terminal: bool,
}

impl State<'_> {
    fn reply_view(&self) -> View {
        let me = self.turn;
        let rack = self.racks[me];
        // The other rack and bag form one public pool. The split between
        // them never reaches the reply selector.
        let other = self.racks[1 - me];
        let mut unseen = other;
        for &tile in self.bag.iter() {
            unseen[usize::from(tile)] += 1;
        }
        View {
            board: self.board,
            rack,
            unseen,
            opponent_rack_size: count(&other),
            scores: [self.scores[me], self.scores[1 - me]],
            scoreless: self.scoreless,
            last: None,
        }
    }

    fn play(&mut self, action: Action, score: i32, rng: &mut Rng) -> Rack {
        let used = action.consumed();
        if let Action::Place(slots) = action {
            Self::place(self.kwg, &mut self.board, &mut self.prepared, &slots);
        }
        self.advance(action, score, used, rng)
    }

    /// The last ply of a rollout. Its board is read only where the bag is
    /// empty after it.
    fn play_last(&mut self, action: Action, score: i32, rng: &mut Rng) -> Rack {
        let used = action.consumed();
        if count(&used) >= self.bag.len() { self.play(action, score, rng) } else { self.advance(action, score, used, rng) }
    }

    fn place(
        kwg: &Kwg,
        board: &mut [u8; 225],
        prepared: &mut Prepared<'_>,
        slots: &[u16; 7],
    ) -> crate::lanes::LaneSet {
        for (square, tile) in crate::lanes::placed_tiles(slots) {
            board[square] = tile;
        }
        crate::lanes::update_cells(kwg, board, &mut prepared.cells, slots)
    }

    /// Advance the racks, bag and scores once the public board is in place.
    fn advance(&mut self, action: Action, score: i32, used: Rack, rng: &mut Rng) -> Rack {
        crate::profile_scope!(Refill);
        let me = self.turn;
        let mut drawn = 0;
        for (kept, &n) in self.racks[me].iter_mut().zip(&used) {
            *kept -= n;
            drawn += n;
        }
        let leave = self.racks[me];
        for _ in 0..drawn {
            let Some(tile) = self.bag.draw(me) else { break };
            self.racks[me][usize::from(tile)] += 1;
        }
        if matches!(action, Action::Exchange(_)) {
            // Returned tiles land at uniformly random depths.
            for (tile, &n) in used.iter().enumerate() {
                for _ in 0..n {
                    let at = rng.below(self.bag.len() + 1);
                    self.bag.insert(at, tile as u8);
                }
            }
        }
        self.scores[me] += score;
        self.scoreless = if score == 0 { self.scoreless + 1 } else { 0 };
        let out = count(&self.racks[me]) == 0;
        self.terminal = out || self.scoreless == 6;
        if self.terminal {
            for seat in 0..2 {
                let held = points(&self.racks[seat]);
                self.scores[seat] -= held;
                if out {
                    self.scores[me] += held;
                }
            }
        }
        self.turn = 1 - me;
        leave
    }

    fn finish_rollout(
        mut self,
        klv: &Klv,
        mut leaves: [Rack; 2],
        rng: &mut Rng,
        plies: usize,
        deadline: Option<Instant>,
        mut reply: Option<(Action, i32)>,
        objective: FixedObjective,
    ) -> Option<f64> {
        let ends_empty = objective == FixedObjective::WinCurve { ends_empty: true };
        for ply in 0..plies {
            if self.terminal || ends_empty && self.bag.is_empty() {
                break;
            }
            if deadline.is_some_and(|d| Instant::now() >= d) {
                return None;
            }
            let (action, score) = reply.take().unwrap_or_else(|| best(self.kwg, klv, &self));
            let actor = self.turn;
            // Spread and match expectation read only scores, racks and bag.
            // No subsequent generator reads the final position's cross checks.
            leaves[actor] = if ply + 1 == plies && objective != FixedObjective::StateExpectation {
                self.play_last(action, score, rng)
            } else {
                self.play(action, score, rng)
            };
        }
        if ends_empty && self.bag.is_empty() && !self.terminal {
            return Some(self.first_empty(klv, None));
        }
        if let FixedObjective::WinCurve { .. } = objective {
            return Some(self.match_points(klv, &leaves));
        }
        let margin = self.value(klv, 0, &leaves);
        Some(match objective {
            FixedObjective::Spread => margin,
            FixedObjective::StateExpectation if !self.terminal => match_expectation::state_value(
                margin,
                self.bag.len(),
                self.turn,
                &self.racks,
                &self.board,
            ),
            _ => match_expectation::value(margin, self.bag.len(), self.turn, self.terminal),
        })
    }

    /// The root seat's match points where the bag has just run out, from the
    /// mover's best static move and, if known, the root seat's chance by
    /// static play to the end.
    fn first_empty(&self, klv: &Klv, played: Option<f64>) -> f64 {
        self.first_empty_by(best(self.kwg, klv, self), played)
    }

    /// `first_empty` with that move known. The board is not read.
    fn first_empty_by(&self, (action, score): (Action, i32), played: Option<f64>) -> f64 {
        let (me, them) = (self.turn, 1 - self.turn);
        let seen = |p: f64| if me == 0 { p } else { 1. - p };
        let used = action.consumed();
        let left = std::array::from_fn(|t| self.racks[me][t] - used[t]);
        let lead = self.scores[me] - self.scores[them] + score;
        seen(match_expectation::first_empty(lead, &left, &self.racks[them], played.map(seen)))
    }

    /// The root seat's match points where a static rollout stops.
    fn match_points(&self, klv: &Klv, leaves: &[Rack; 2]) -> f64 {
        if self.terminal || self.bag.is_empty() {
            return match_expectation::value(self.value(klv, 0, leaves), 0, self.turn, self.terminal);
        }
        let blanks = self.bag.iter().filter(|&&t| t == 26).count() as u8
            + (0..2).map(|seat| self.racks[seat][26].saturating_sub(leaves[seat][26])).sum::<u8>();
        match_expectation::rollout_end(
            self.scores[0] - self.scores[1], self.bag.len(), self.turn, leaves,
            [klv.leave_value(&leaves[0]), klv.leave_value(&leaves[1])], blanks,
        )
    }

    /// Spread for `seat` plus what the racks are worth going forward.
    fn value(&self, klv: &Klv, seat: usize, leaves: &[Rack; 2]) -> f64 {
        let spread = f64::from(self.scores[seat] - self.scores[1 - seat]);
        if self.terminal {
            spread
        } else if self.bag.is_empty() {
            // Either side may go out; held points are a liability to both.
            spread + f64::from(points(&self.racks[1 - seat]) - points(&self.racks[seat]))
        } else {
            spread + f64::from(klv.leave_value(&leaves[seat]))
                - f64::from(klv.leave_value(&leaves[1 - seat]))
        }
    }
}

/// What the tiles kept add to a move's score. With tiles in the bag that is
/// the KLV2 leave value. With an empty bag, `opponent` is the other rack:
/// going out collects its points twice over, and staying in costs the kept
/// points twice plus ten.
pub fn leave_term<'a>(klv: &'a Klv, opponent: Option<&'a Rack>) -> impl Fn(&Rack) -> f32 + 'a {
    static_term(klv.into(), opponent)
}

/// The same with the leaves static equity counts, `Klv::statics`.
pub fn static_term<'a>(leaves: Statics<'a>, opponent: Option<&'a Rack>) -> impl Fn(&Rack) -> f32 + 'a {
    move |leave| match opponent {
        Some(theirs) if count(leave) == 0 => (2 * points(theirs)) as f32,
        Some(_) => (-2 * points(leave) - 10) as f32,
        None => leaves.leave_value(leave),
    }
}

/// Calls `visit(action, score, static equity)` for every legal action.
fn evaluate(
    kwg: &Kwg,
    klv: &Klv,
    board: &[u8; 225],
    rack: &Rack,
    bag: usize,
    opponent: Option<&Rack>,
    mut visit: impl FnMut(Action, i32, f32),
) {
    let term = static_term(klv.statics(bag), opponent);
    let placed = crate::movegen::tiles_left::by_played(bag);
    let prepared = Prepared::new(kwg, board);
    for lane in 0..30 {
        prepared.walk_lane(lane, *rack, |action, score, leave: Rack| {
            let tiles = count(rack) - count(&leave);
            visit(action, score, score as f32 + placed[tiles] + term(&leave))
        });
    }
    nonplacements(*rack, bag, |action| {
        let mut leave = *rack;
        if let Action::Exchange(tiles) = action {
            for (kept, n) in leave.iter_mut().zip(tiles) {
                *kept -= n;
            }
        }
        visit(action, 0, term(&leave))
    });
}

/// The static policy's move: highest equity, ties to the smallest action.
fn best(kwg: &Kwg, klv: &Klv, state: &State) -> (Action, i32) {
    crate::profile_scope!(Movegen);
    let me = state.turn;
    debug_assert!(std::ptr::eq(kwg, state.kwg));
    let top = if state.bag.is_empty() {
        crate::movegen::words::best_last(&state.prepared, &state.racks[me], points(&state.racks[1 - me]))
    } else {
        crate::movegen::words::best_klv(&state.prepared, &state.racks[me], state.bag.len(), klv)
    };
    (top.action, top.score)
}

/// The highest static-equity candidates under a public view, with canonical
/// ties. Static equity is score plus leave plus what a placement is worth for
/// the tiles it plays and leaves in the bag (`movegen::tiles_left`), with the
/// leaves of `Klv::statics`.
pub fn shortlist(kwg: &Kwg, klv: &Klv, view: &View, n: usize) -> Vec<Candidate> {
    let bag = count(&view.unseen) - view.opponent_rack_size;
    let opponent = (bag == 0).then_some(&view.unseen);
    let prepared = Prepared::new(kwg, &view.board);
    let rows = if let Some(theirs) = opponent {
        let term = leave_term(klv, Some(theirs));
        crate::movegen::words::top_k(&prepared, kwg.word_map(), &view.rack, bag, term, n.max(1))
    } else {
        crate::movegen::words::top_k_klv(&prepared, &view.rack, bag, klv, n.max(1))
    };
    rows.into_iter()
    .map(|row| Candidate {
        action: row.action,
        score: row.score,
        prior: row.equity,
        samples: 0,
        mean: 0.,
    })
    .collect()
}

/// `shortlist`'s field without waiting for the word map: while the map is
/// not yet built (a session's first moments, when it builds on another
/// thread), the same ranking (equity, then the smallest action; a first play only across) from the
/// GADDAG alone, so a static answer never waits for it.
pub fn static_field(kwg: &Kwg, klv: &Klv, view: &View, n: usize) -> Vec<Candidate> {
    if kwg.cached_word_map().is_some() {
        return shortlist(kwg, klv, view, n);
    }
    let bag = count(&view.unseen) - view.opponent_rack_size;
    let opponent = (bag == 0).then_some(&view.unseen);
    let mut all = Vec::new();
    evaluate(kwg, klv, &view.board, &view.rack, bag, opponent, |action, score, equity| all.push((action, score, equity)));
    if view.board == [0; 225] {
        all.retain(|r| !crate::movegen::words::first_play_down(r.0));
    }
    all.sort_by(|a, b| b.2.total_cmp(&a.2).then_with(|| a.0.cmp(&b.0)));
    all.truncate(n.max(1));
    all.into_iter()
        .map(|(action, score, prior)| Candidate { action, score, prior, samples: 0, mean: 0. })
        .collect()
}

/// The highest static-equity action.
pub fn static_choice(kwg: &Kwg, klv: &Klv, view: &View) -> Choice {
    let candidates = shortlist(kwg, klv, view, 1);
    Choice {
        action: candidates[0].action,
        score: candidates[0].score,
        candidates,
        challenge: None,
        rounds: 0,
        belief: None,
    }
}

/// The move for a turn that has no time to search: the highest static-equity
/// action that is not a pass. A pass can lead that ranking, when every play
/// breaks up a good rack, so it is taken only when nothing else is legal.
pub fn unsearched_move(kwg: &Kwg, klv: &Klv, view: &View) -> (Action, i32) {
    let field = static_field(kwg, klv, view, 2);
    let c = field.iter().find(|c| c.action != Action::Pass).unwrap_or(&field[0]);
    (c.action, c.score)
}

#[derive(Clone, Copy, Default)]
struct Tally {
    n: u64,
    sum: f64,
    squares: f64,
}

/// Paired moments of candidate pairs over the worlds both were evaluated on.
struct Pairs {
    k: usize,
    /// Indexed [i * k + j], i < j: count, sum and sum of squares of v_j - v_i.
    moments: Vec<(u64, f64, f64)>,
}

/// Whether a race separates `challenger` from `leader` at this look: the
/// weighted rule (with the frozen SE floor) whenever the book is weighted or
/// frozen, else the plain paired rule. One rule for the cutoff race and the
/// streamed race. A frozen book takes the weighted rule even when every
/// weight is one: only it knows the worlds resample the particles.
fn race_separated(
    k: usize,
    snis: Option<(&crate::belief::snis::WorldBook, &[crate::belief::snis::Weighted])>,
    pairs: &Pairs,
    leader: usize,
    challenger: usize,
    look: u32,
    offset: f64,
) -> bool {
    match snis.filter(|(book, _)| !book.unit() || book.frozen()) {
        Some((book, w)) => weighted_separated(k, crate::belief::snis::weighted_gap(book, w[leader].values(), w[challenger].values()), look, true, offset),
        None => pairs.separated_with_offset(leader, challenger, look, true, offset),
    }
}

/// The paired stopping rule of `Pairs::separated_with_offset` for a
/// weighted gap: (effective count, mean, SE) from `snis::weighted_gap`.
pub(crate) fn weighted_separated(k: usize, (n, gap, se): (f64, f64, f64), look: u32, match_points: bool, gap_offset: f64) -> bool {
    if n < 24. {
        return false;
    }
    let epoch = f64::from(look) + 1.;
    let comparisons = (k * (k - 1)) as f64;
    let z = (2. * (comparisons * epoch * (epoch + 1.) / 0.05).ln()).sqrt();
    let noise_scale = if match_points { 0.15 } else { 15. };
    let threshold = (z + (z.powi(3) + z) / (4. * (n - 1.))) * se + noise_scale * z * z / n;
    gap + gap_offset > threshold
}

impl Pairs {
    fn add(&mut self, values: &[Option<f64>]) {
        for i in 0..self.k {
            let Some(a) = values[i] else { continue };
            for j in i + 1..self.k {
                let Some(b) = values[j] else { continue };
                let m = &mut self.moments[i * self.k + j];
                m.0 += 1;
                m.1 += b - a;
                m.2 += (b - a) * (b - a);
            }
        }
    }

    fn separated(&self, leader: usize, challenger: usize, look: u32, match_points: bool) -> bool {
        self.separated_with_offset(leader, challenger, look, match_points, 0.)
    }

    fn separated_with_offset(
        &self,
        leader: usize,
        challenger: usize,
        look: u32,
        match_points: bool,
        gap_offset: f64,
    ) -> bool {
        let (n, gap, se) = self.gap(leader, challenger);
        if n < 24 {
            return false;
        }
        let epoch = f64::from(look) + 1.;
        let comparisons = (self.k * (self.k - 1)) as f64;
        let z = (2. * (comparisons * epoch * (epoch + 1.) / 0.05).ln()).sqrt();
        // Shrink short-run precision when rare replies have yet to appear.
        // Otherwise identical early differences can stop at zero estimated SE.
        let noise_scale = if match_points { 0.15 } else { 15. };
        let threshold =
            (z + (z.powi(3) + z) / (4. * (n - 1) as f64)) * se + noise_scale * z * z / n as f64;
        // A fixed difference between root corrections shifts every common
        // observation equally. Its sampling standard error stays the same.
        gap + gap_offset > threshold
    }

    /// Count, mean and SE of v_lead - v_other on their common worlds.
    fn gap(&self, lead: usize, other: usize) -> (u64, f64, f64) {
        let (i, j, sign) = if lead < other {
            (lead, other, -1.0)
        } else {
            (other, lead, 1.0)
        };
        let (n, sum, squares) = self.moments[i * self.k + j];
        let t = Tally { n, sum, squares };
        (n, sign * t.mean(), t.standard_error())
    }
}

impl Tally {
    fn observe(&mut self, value: f64) {
        self.n += 1;
        self.sum += value;
        self.squares += value * value;
    }

    fn mean(&self) -> f64 {
        self.sum / self.n as f64
    }
    fn standard_error(&self) -> f64 {
        let n = self.n as f64;
        ((self.squares / n - self.mean().powi(2)).max(0.0) / (n - 1.).max(1.)).sqrt()
    }
}

/// Simulates the shortlist until the deadline and returns the best mean.
/// Candidates far behind the leader stop receiving samples.
pub fn choose(
    kwg: &Kwg,
    klv: &Klv,
    view: &View,
    config: &Config,
    deadline: Instant,
    seed: u64,
) -> Choice {
    let candidates = shortlist(kwg, klv, view, config.candidates.min(64));
    search_shortlist(kwg, klv, view, config, deadline, seed, candidates)
}

/// Conditional on the rack, every ordering of the remaining physical tiles is equally likely.
fn draw_bag(unseen: &Rack, rack: &Rack, rng: &mut Rng) -> DrawBag {
    let mut bag = DrawBag::new(&[]);
    for (tile, (&total, &held)) in unseen.iter().zip(rack).enumerate() {
        let remaining = total
            .checked_sub(held)
            .expect("posterior rack exceeds unseen inventory");
        let start = usize::from(bag.end);
        bag.end += remaining;
        bag.tiles[start..usize::from(bag.end)].fill(tile as u8);
    }
    rng.shuffle(&mut bag);
    bag
}

/// Search a supplied list of legal candidates, ordered best prior first.
pub fn search_shortlist(
    kwg: &Kwg,
    klv: &Klv,
    view: &View,
    config: &Config,
    deadline: Instant,
    seed: u64,
    candidates: Vec<Candidate>,
) -> Choice {
    search(
        kwg,
        klv,
        view,
        config,
        Some(deadline),
        seed,
        candidates,
        None,
        FixedObjective::Spread,
        &[],
    )
}

/// Timed static continuations with the pinned per-world match expectation.
pub fn search_expected_match(
    kwg: &Kwg,
    klv: &Klv,
    view: &View,
    config: &Config,
    deadline: Instant,
    seed: u64,
    candidates: Vec<Candidate>,
) -> Choice {
    search_timed_scored(
        kwg,
        klv,
        view,
        config,
        deadline,
        seed,
        candidates,
        FixedObjective::MatchExpectation,
    )
}

pub fn search_timed_scored(
    kwg: &Kwg,
    klv: &Klv,
    view: &View,
    config: &Config,
    deadline: Instant,
    seed: u64,
    candidates: Vec<Candidate>,
    objective: FixedObjective,
) -> Choice {
    search(
        kwg,
        klv,
        view,
        config,
        Some(deadline),
        seed,
        candidates,
        None,
        objective,
        &[],
    )
}

/// Add the root-conditioned searched-minus-native estimate to each completed
/// four-reply sample. Pair differences and pruning then use the same estimate
/// as final selection. The within-candidate sampling variance is unchanged.
pub fn search_corrected_four(
    kwg: &Kwg,
    klv: &Klv,
    view: &View,
    config: &Config,
    deadline: Instant,
    seed: u64,
    candidates: Vec<Candidate>,
    correction: &[f64],
) -> Choice {
    assert!(candidates.len() == correction.len() && correction.iter().all(|x| x.is_finite()));
    let config = Config {
        plies: 4,
        ..*config
    };
    search(
        kwg,
        klv,
        view,
        &config,
        Some(deadline),
        seed,
        candidates,
        None,
        FixedObjective::MatchExpectation,
        correction,
    )
}

/// Reproducible common-world spread search for offline actors. No deadline,
/// posterior inference, candidate pruning or racing workers affect the label.
pub fn search_fixed(
    kwg: &Kwg,
    klv: &Klv,
    view: &View,
    rounds: u64,
    plies: usize,
    seed: u64,
    candidates: Vec<Candidate>,
) -> Choice {
    search_fixed_scored(
        kwg,
        klv,
        view,
        rounds,
        plies,
        seed,
        candidates,
        FixedObjective::Spread,
    )
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum FixedObjective {
    Spread,
    MatchExpectation,
    StateExpectation,
    /// crab-deep-v2's own, `match_expectation::rollout_end`. From eight tiles
    /// up its lines stop as the bag runs out, and
    /// `match_expectation::first_empty` values them.
    WinCurve { ends_empty: bool },
}

pub fn search_fixed_scored(
    kwg: &Kwg,
    klv: &Klv,
    view: &View,
    rounds: u64,
    plies: usize,
    seed: u64,
    candidates: Vec<Candidate>,
    objective: FixedObjective,
) -> Choice {
    assert!(rounds > 0);
    let config = Config {
        threads: 1,
        plies,
        max_rounds: rounds,
        belief: None,
        ..Config::default()
    };
    search(
        kwg,
        klv,
        view,
        &config,
        None,
        seed,
        candidates,
        None,
        objective,
        &[],
    )
}

/// Opponent observations share the public board and bag count. Return one
/// legal action and its raw score per rack, or None when the clock expires.
pub type ReplyPolicy<'a> =
    dyn Fn(&[View], usize, Instant) -> Option<Vec<(Action, i32)>> + Sync + 'a;

pub fn search_with_reply(
    kwg: &Kwg,
    klv: &Klv,
    view: &View,
    config: &Config,
    deadline: Instant,
    seed: u64,
    candidates: Vec<Candidate>,
    reply: &ReplyPolicy<'_>,
) -> Choice {
    search(
        kwg,
        klv,
        view,
        config,
        Some(deadline),
        seed,
        candidates,
        Some(reply),
        FixedObjective::Spread,
        &[],
    )
}

pub fn search_expected_match_with_reply(
    kwg: &Kwg,
    klv: &Klv,
    view: &View,
    config: &Config,
    deadline: Instant,
    seed: u64,
    candidates: Vec<Candidate>,
    reply: &ReplyPolicy<'_>,
) -> Choice {
    search(
        kwg,
        klv,
        view,
        config,
        Some(deadline),
        seed,
        candidates,
        Some(reply),
        FixedObjective::MatchExpectation,
        &[],
    )
}

fn search(
    kwg: &Kwg,
    klv: &Klv,
    view: &View,
    config: &Config,
    deadline: Option<Instant>,
    seed: u64,
    candidates: Vec<Candidate>,
    reply: Option<&ReplyPolicy<'_>>,
    objective: FixedObjective,
    offsets: &[f64],
) -> Choice {
    let expected_match = objective != FixedObjective::Spread;
    assert!((1..=64).contains(&candidates.len()));
    if candidates.len() == 1 {
        return Choice {
            action: candidates[0].action,
            score: candidates[0].score,
            candidates,
            challenge: None,
            rounds: 0,
            belief: None,
        };
    }
    let mut pool = Vec::new();
    for (tile, &n) in view.unseen.iter().enumerate() {
        pool.extend(std::iter::repeat_n(tile as u8, usize::from(n)));
    }
    let known = pool.len() == view.opponent_rack_size;
    let prepared = Prepared::new(kwg, &view.board);
    // With an empty bag the world is known: play each line out once.
    let plies = if known { 40 } else { config.plies };
    let belief = match (&config.belief, &view.last) {
        (Some(settings), Some(last)) if !known => {
            let now = Instant::now();
            let until = now
                + deadline
                    .expect("posterior needs a deadline")
                    .saturating_duration_since(now)
                    .mul_f32(settings.share);
            Some(belief::infer(kwg, klv, last, settings, until, seed))
        }
        _ => None,
    };
    let sample_world = |pool: &mut Vec<u8>, rng: &mut Rng| {
        let (theirs, bag) = if let Some(rack) = belief.as_ref().and_then(|b| b.sample(rng)) {
            (rack, draw_bag(&view.unseen, &rack, rng))
        } else {
            rng.shuffle(pool);
            let (held, bag) = pool.split_at(view.opponent_rack_size);
            let mut rack = [0u8; 27];
            for &tile in held {
                rack[usize::from(tile)] += 1;
            }
            (rack, DrawBag::new(bag))
        };
        State {
            kwg,
            board: view.board,
            prepared: prepared.clone(),
            racks: [view.rack, theirs],
            bag,
            scores: view.scores,
            turn: 0,
            scoreless: view.scoreless,
            terminal: false,
        }
    };
    let afterboards: Vec<_> = candidates
        .iter()
        .map(|candidate| {
            let mut board = view.board;
            let mut child = prepared.clone();
            let dirty = match candidate.action {
                Action::Place(slots) => State::place(kwg, &mut board, &mut child, &slots),
                _ => crate::lanes::LaneSet::default(),
            };
            (board, child, dirty, candidate.action.consumed())
        })
        .collect();
    let start = Instant::now();
    let active = u64::MAX >> (64 - candidates.len());
    let shared = Mutex::new((
        vec![Tally::default(); candidates.len()],
        active,
        0u64,
        Pairs {
            k: candidates.len(),
            moments: vec![
                (0, 0., 0.);
                if deadline.is_some() {
                    candidates.len().pow(2)
                } else {
                    0
                }
            ],
        },
        false,
    ));
    let work = |thread: u64| {
        let mut rng = Rng(seed ^ thread.wrapping_mul(0xd1342543de82ef95));
        let mut pool = pool.clone();
        let mut alive = active;
        let mut round = 0;
        // First replies by opponent rack, kept across this thread's worlds:
        // racks recur when the unseen pool is small. A candidate's first reply
        // depends only on its fixed afterboard, the rack and the bag size, so
        // its exact winner is kept per candidate as well.
        type FirstReplies = (crate::movegen::words::CommonReplies, Vec<Option<(Action, i32)>>);
        let mut first_replies: std::collections::HashMap<Rack, FirstReplies> = Default::default();
        while round < config.max_rounds {
            if (round > 0 && known) || deadline.is_some_and(|d| Instant::now() >= d) {
                break;
            }
            // Establish a clock fallback from one completed world before grouping racks.
            let width = if reply.is_some() && plies > 0 && round > 0 {
                4
            } else {
                1
            };
            let width = width.min(config.max_rounds - round);
            let mut worlds = Vec::with_capacity(width as usize);
            for _ in 0..width {
                let world = sample_world(&mut pool, &mut rng);
                worlds.push((world, rng.next()));
            }
            let mut values = vec![Tally::default(); candidates.len()];
            let mut paired = vec![
                vec![None; candidates.len()];
                if deadline.is_some() { worlds.len() } else { 0 }
            ];
            for (i, candidate) in candidates.iter().enumerate() {
                if alive & (1 << i) == 0 {
                    continue;
                }
                if deadline.is_some_and(|d| Instant::now() >= d) {
                    return;
                }
                let (board, prepared, dirty, used) = &afterboards[i];
                let branch = |world_index: usize| {
                    let (world, seed) = &worlds[world_index];
                    let mut state = State {
                        board: *board,
                        prepared: prepared.clone(),
                        ..*world
                    };
                    let mut rng = Rng(*seed);
                    let mut leaves = [[0; 27]; 2];
                    leaves[0] = state.advance(candidate.action, candidate.score, *used, &mut rng);
                    (state, rng, leaves)
                };
                let mut tally = |value| {
                    let value = if offsets.is_empty() {
                        value
                    } else {
                        value + offsets[i]
                    };
                    if !paired.is_empty() {
                        paired[values[i].n as usize][i] = Some(value);
                    }
                    values[i].observe(value);
                };
                if let Some(policy) = reply.filter(|_| plies > 0) {
                    let branches: Vec<_> = (0..worlds.len()).map(branch).collect();
                    let views: Vec<_> = branches
                        .iter()
                        .filter(|(s, _, _)| !s.terminal)
                        .map(|(s, _, _)| s.reply_view())
                        .collect();
                    let actions = if views.is_empty() {
                        Vec::new()
                    } else {
                        let Some(actions) = policy(
                            &views,
                            branches[0].0.bag.len(),
                            deadline.expect("live reply deadline"),
                        ) else {
                            return;
                        };
                        actions
                    };
                    assert_eq!(actions.len(), views.len());
                    let mut actions = actions.into_iter();
                    for (state, mut rng, leaves) in branches {
                        let first = (!state.terminal).then(|| actions.next().unwrap());
                        let Some(value) = state.finish_rollout(
                            klv, leaves, &mut rng, plies, deadline, first, objective,
                        ) else {
                            return;
                        };
                        tally(value);
                    }
                } else {
                    let (state, mut rng, leaves) = branch(0);
                    let first = if plies > 0 && !state.terminal && !state.bag.is_empty() {
                        let rack = state.racks[state.turn];
                        if first_replies.len() >= 4096 && !first_replies.contains_key(&rack) {
                            first_replies.clear();
                        }
                        let (replies, winners) = first_replies.entry(rack).or_insert_with(|| {
                            (crate::movegen::words::CommonReplies::new(&rack, klv), vec![None; candidates.len()])
                        });
                        Some(*winners[i].get_or_insert_with(|| {
                            let top = replies.best(&state.prepared, state.bag.len(), dirty.0);
                            (top.action, top.score)
                        }))
                    } else {
                        None
                    };
                    let Some(value) = state
                        .finish_rollout(klv, leaves, &mut rng, plies, deadline, first, objective)
                    else {
                        return;
                    };
                    tally(value);
                }
            }
            if reply.is_some() && deadline.is_some_and(|d| Instant::now() >= d) {
                return;
            }
            round += width;
            let mut guard = shared.lock().unwrap();
            let (tallies, mask, rounds, pairs, stop) = &mut *guard;
            if *stop {
                break;
            }
            for world in &paired {
                pairs.add(world);
            }
            *rounds += width;
            for (tally, batch) in tallies.iter_mut().zip(values) {
                tally.n += batch.n;
                tally.sum += batch.sum;
                tally.squares += batch.squares;
            }
            // Only the scheduled pruning looks and the deepening decision
            // need a leader. Workers still contribute every paired observation.
            let look = (*rounds / 24).checked_ilog2();
            let inspect = deadline.is_some() && look != ((*rounds - width) / 24).checked_ilog2();
            let can_deepen = plies == 2
                && !known
                && config.max_rounds == u64::MAX
                && *rounds >= 8
                && deadline.is_some_and(|d| {
                    d.saturating_duration_since(Instant::now()) <= start.elapsed()
                });
            if !inspect && !can_deepen {
                alive = *mask;
                if alive.count_ones() == 1 {
                    *stop = true;
                    break;
                }
                continue;
            }
            let lead = (0..tallies.len())
                .filter(|&i| *mask & (1 << i) != 0)
                .max_by(|&a, &b| {
                    tallies[a]
                        .mean()
                        .total_cmp(&tallies[b].mean())
                        .then(b.cmp(&a))
                })
                .unwrap();
            // Inspect at 24, 48, 96, ... worlds. Spend the nominal 5%
            // normal-tail budget across unordered pairs, signs and looks.
            // This is a studentized approximation for rollout differences.
            if inspect {
                for i in 0..tallies.len() {
                    if i == lead || *mask & (1 << i) == 0 {
                        continue;
                    }
                    if pairs.separated(lead, i, look.unwrap(), expected_match) {
                        *mask &= !(1 << i);
                    }
                }
            }
            alive = *mask;
            // Reserve the remaining clock once at most one rival is within
            // two paired standard errors of the leader. This changes depth
            // allocation only; all other live arms keep their shallow rank.
            let contested = can_deepen
                && alive.count_ones() >= 2
                && deadline.is_some_and(|d| {
                    let elapsed = start.elapsed();
                    let left = d.saturating_duration_since(Instant::now());
                    let samples: u64 = tallies.iter().map(|t| t.n).sum();
                    let single_worker_cost =
                        elapsed.mul_f64(config.threads.max(1) as f64 / samples as f64);
                    left <= elapsed && left >= single_worker_cost * 40
                })
                && (0..tallies.len())
                    .filter(|&i| {
                        if i == lead || alive & (1 << i) == 0 {
                            return false;
                        }
                        let (_, gap, se) = pairs.gap(lead, i);
                        gap <= 2. * se
                    })
                    .take(2)
                    .count()
                    <= 1;
            if contested || alive.count_ones() == 1 {
                *stop = true;
                break;
            }
        }
    };
    if config.threads <= 1 {
        work(0);
    } else {
        // Keep each rollout worker's lane geometry between turns. A caller
        // owns its pool so arenas with separate CPU affinities stay isolated.
        thread_local! {
            static WORKERS: std::cell::RefCell<Option<std::sync::Arc<rayon::ThreadPool>>> = const {
                std::cell::RefCell::new(None)
            };
        }
        let workers = WORKERS.with_borrow_mut(|workers| {
            if workers
                .as_ref()
                .is_none_or(|p| p.current_num_threads() != config.threads)
            {
                *workers = Some(
                    rayon::ThreadPoolBuilder::new()
                        .num_threads(config.threads)
                        .build()
                        .expect("create rollout workers")
                        .into(),
                );
            }
            workers.as_ref().unwrap().clone()
        });
        workers.broadcast(|worker| work(worker.index() as u64));
    }
    let (tallies, mask, rounds, pairs, stopped) = shared.into_inner().unwrap();
    if rounds == 0 {
        return Choice {
            action: candidates[0].action,
            score: candidates[0].score,
            candidates,
            challenge: None,
            rounds,
            belief: belief.map(|b| (b.racks, b.effective, b.micros)),
        };
    }
    // Survivors rank by simulated mean. Pruned candidates keep their partial
    // means and sort below.
    let mut order: Vec<usize> = (0..candidates.len()).collect();
    order.sort_by(|&a, &b| {
        (mask & (1 << b) != 0)
            .cmp(&(mask & (1 << a) != 0))
            .then(tallies[b].mean().total_cmp(&tallies[a].mean()))
    });
    // Timed spread actors keep their configured reply policy at both horizons.
    let mut challenge = None;
    if let Some(until) =
        deadline.filter(|_| !known && stopped && plies == 2 && config.max_rounds == u64::MAX)
    {
        // An uncertain challenger can rank below a narrowly separated arm.
        let rival = if mask.count_ones() > 1 {
            (1..order.len())
                .find(|&at| {
                    let i = order[at];
                    let (_, gap, se) = pairs.gap(order[0], i);
                    mask & (1 << i) != 0 && gap <= 2. * se
                })
                .unwrap_or(1)
        } else {
            1
        };
        let began = Instant::now();
        let samples: u64 = tallies.iter().map(|t| t.n).sum();
        // Four shallow candidate evaluations approximate one four-ply pair.
        let required: u32 = if mask.count_ones() > 1 { 8 } else { 24 };
        let workers = if reply.is_some() {
            1
        } else {
            config.threads.max(1)
        };
        let single_pair = start
            .elapsed()
            .mul_f64(4.0 * config.threads.max(1) as f64 / samples as f64);
        let minimum = single_pair * ((required as usize).div_ceil(workers) as u32);
        if until.saturating_duration_since(began) >= minimum {
            let mut diffs = Tally::default();
            let mut products = [1.; 6];
            let mut retained_early = false;
            let stop = until - std::time::Duration::from_millis(1);
            let pair = |(pool, rng): &mut (Vec<u8>, Rng)| {
                if Instant::now() >= stop {
                    return None;
                }
                let world = sample_world(pool, rng);
                let draw_seed = rng.next();
                let mut difference = 0.0;
                for (side, &i) in [order[0], order[rival]].iter().enumerate() {
                    let mut state = world.clone();
                    let mut draws = Rng(draw_seed);
                    let mut leaves = [[0; 27]; 2];
                    leaves[0] = state.play(candidates[i].action, candidates[i].score, &mut draws);
                    let first = if let Some(policy) = reply.filter(|_| !state.terminal) {
                        if Instant::now() >= stop {
                            return None;
                        }
                        let Some(actions) = policy(&[state.reply_view()], state.bag.len(), stop)
                        else {
                            return None;
                        };
                        let [first] = actions.as_slice() else {
                            panic!("one reply per view")
                        };
                        Some(*first)
                    } else {
                        None
                    };
                    let Some(value) = state.finish_rollout(
                        klv,
                        leaves,
                        &mut draws,
                        4,
                        Some(stop),
                        first,
                        objective,
                    ) else {
                        return None;
                    };
                    difference += if side == 0 { -value } else { value };
                }
                (Instant::now() < until).then_some(difference)
            };
            let mut observe = |difference: f64| {
                diffs.observe(difference);
                retained_early = expected_match && retain_incumbent(&mut products, difference);
                retained_early
            };
            let challenge_seed = seed ^ 0xa4e70f31dc12b659;
            if workers > 1 {
                deep::ordered(&pool, challenge_seed, workers, stop, pair, observe);
            } else {
                let mut stream = (pool.clone(), Rng(challenge_seed));
                let mut pair_cost = single_pair;
                while stop.saturating_duration_since(Instant::now()) > pair_cost {
                    let began = Instant::now();
                    let Some(delta) = pair(&mut stream) else {
                        break;
                    };
                    if observe(delta) {
                        break;
                    }
                    pair_cost = began.elapsed();
                }
            }
            // Spread has a one-point practical margin; probability uses a paired
            // uncertainty threshold in match points and requires positive gain.
            let margin = if expected_match { 0.0 } else { 1.0 };
            let switched = !retained_early
                && diffs.n >= u64::from(required)
                && diffs.mean()
                    > margin + (3.0 + 7.5 / (diffs.n as f64 - 1.)) * diffs.standard_error();
            if switched {
                let winner = order.remove(rival);
                order.insert(0, winner);
            }
            challenge = Some(Challenge {
                survivors: mask.count_ones(),
                pairs: diffs.n,
                advantage: if diffs.n == 0 { 0.0 } else { diffs.mean() },
                switched,
                retained_early,
                elapsed: began.elapsed(),
            });
        }
    }
    let candidates: Vec<Candidate> = order
        .into_iter()
        .map(|i| Candidate {
            samples: tallies[i].n,
            mean: tallies[i].mean(),
            ..candidates[i].clone()
        })
        .collect();
    Choice {
        action: candidates[0].action,
        score: candidates[0].score,
        candidates,
        rounds,
        challenge,
        belief: belief.map(|b| (b.racks, b.effective, b.micros)),
    }
}

#[cfg(test)]
mod rollout_tests {
    use super::*;

    /// The one race rule of the cutoff and streamed races: a frozen book
    /// takes the weighted rule, with its SE floor, even when every weight is
    /// one. Four particles resampled over 400 worlds: the plain paired rule
    /// separates a 0.05 gap, the frozen floor does not; an unfrozen unit
    /// book takes the plain rule.
    #[test]
    fn a_frozen_unit_book_races_by_the_weighted_rule() {
        use crate::belief::snis::{TracedLeave, Weighted, WorldBook};
        let leave = |i: u8| { let mut l = [0u8; 27]; l[usize::from(i)] = 1; l };
        let mut root = WorldBook::default();
        root.record(&(0..4).map(|i| TracedLeave { rack: leave(i), leave: leave(i), log_ratio: 0., scored: true }).collect::<Vec<_>>(), &[0.; 4]);
        root.settle();
        let particles = root.freeze();
        // Independent noise per arm, +-0.05.
        let hash = |w: u64, i: u64| {
            let mut x = w.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ i.wrapping_mul(0xC2B2_AE3D_27D4_EB4F);
            x ^= x >> 29;
            x = x.wrapping_mul(0xBF58_476D_1CE4_E5B9);
            x ^= x >> 32;
            (x % 1001) as f64 / 1000. - 0.5
        };
        let book_of = |frozen: bool| {
            let mut book = if frozen { WorldBook::after(&particles) } else { WorldBook::default() };
            let mut rng = Rng::new(7);
            let mut pairs = Pairs { k: 2, moments: vec![(0, 0., 0.); 4] };
            let mut arms = vec![Weighted::default(); 2];
            for _ in 0..400 {
                let l = particles.draw(&mut rng);
                let w = book.record(&[TracedLeave { rack: l, leave: l, log_ratio: 0., scored: false }], &[0.]).start;
                let (a, b) = (1. + 0.1 * hash(u64::from(w), 1), 0.95 + 0.1 * hash(u64::from(w), 2));
                arms[0].add(&book, w, a);
                arms[1].add(&book, w, b);
                pairs.add(&[Some(a), Some(b)]);
            }
            assert!(book.unit());
            (book, arms, pairs)
        };
        let (book, arms, pairs) = book_of(true);
        assert!(book.frozen());
        assert!(pairs.separated_with_offset(0, 1, 4, true, 0.), "the plain rule should separate this gap");
        assert!(race_separated(2, None, &pairs, 0, 1, 4, 0.), "no SNIS: the plain rule");
        assert!(!race_separated(2, Some((&book, &arms)), &pairs, 0, 1, 4, 0.), "the frozen unit book took the plain rule");
        let (book, arms, pairs) = book_of(false);
        assert!(race_separated(2, Some((&book, &arms)), &pairs, 0, 1, 4, 0.), "an unfrozen unit book takes the plain rule");
    }

    #[test]
    #[ignore = "requires CRAB_KWG and CRAB_KLV"]
    fn paired_null_calibration_on_nwl23_worlds() {
        let resource = |key| std::fs::read(std::env::var(key).unwrap()).unwrap();
        let kwg = Kwg::from_bytes(&resource("CRAB_KWG")).unwrap();
        let klv = Klv::from_bytes(&resource("CRAB_KLV")).unwrap();
        for match_points in [false, true] {
            let mut stopped = 0;
            for game_seed in [108, 501, 672] {
                let game = crate::referee::Referee::new(game_seed);
                let v = View::of(&game.observation(crate::Seat::First));
                let candidates = shortlist(&kwg, &klv, &v, 4);
                let mut observations = vec![];
                for seed in 0..256 {
                    let objective = if match_points {
                        FixedObjective::MatchExpectation
                    } else {
                        FixedObjective::Spread
                    };
                    let c = search_fixed_scored(
                        &kwg,
                        &klv,
                        &v,
                        1,
                        2,
                        seed,
                        candidates.clone(),
                        objective,
                    );
                    observations.push(std::array::from_fn::<_, 4, _>(|i| {
                        c.candidates
                            .iter()
                            .find(|r| r.action == candidates[i].action)
                            .unwrap()
                            .mean
                    }));
                }
                // Bootstrap entire common-world rows with each arm centered. Under
                // this empirical null every removal is a false stop, even as leaders change.
                let means = std::array::from_fn::<_, 4, _>(|i| {
                    observations.iter().map(|v| v[i]).sum::<f64>() / 256.
                });
                let mut rng = Rng::new(game_seed);
                for _ in 0..512 {
                    let mut pairs = Pairs {
                        k: 4,
                        moments: vec![(0, 0., 0.); 16],
                    };
                    let mut sums = [0.; 4];
                    for n in 1..=384 {
                        let row = observations[rng.below(256)];
                        let values: [_; 4] = std::array::from_fn(|i| {
                            let v = row[i] - means[i];
                            sums[i] += v;
                            Some(v)
                        });
                        pairs.add(&values);
                        if n % 24 == 0 && (n / 24u32).is_power_of_two() {
                            let leader =
                                (0..4).max_by(|&a, &b| sums[a].total_cmp(&sums[b])).unwrap();
                            if (0..4).any(|i| {
                                i != leader
                                    && pairs.separated(leader, i, (n / 24).ilog2(), match_points)
                            }) {
                                stopped += 1;
                                break;
                            }
                        }
                    }
                }
            }
            eprintln!("match_points={match_points} paired bootstrap false stops {stopped}/1536");
            assert!(stopped < 77);
        }
    }

    #[test]
    fn seat_draws_preserve_joint_law_with_exchange_and_pass() {
        use std::collections::BTreeMap;
        // Enumerate labelled physical orders and every reinsertion depth.
        // Return a known tile during seat one's exchange. Seat zero passes
        // before seat one draws again. Compare entire observed draw sequences.
        fn law(separate: bool) -> BTreeMap<Vec<u8>, usize> {
            let mut observed = BTreeMap::new();
            for a in 0..4 {
                for b in 0..4 {
                    if a == b { continue; }
                    for c in 0..4 {
                        if a == c || b == c { continue; }
                        let d = 6 - a - b - c;
                        for depth in 0..=2 {
                            let mut bag = DrawBag::new(&[a, b, c, d]);
                            let first = bag.pop().unwrap();
                            if separate { bag.reverse(); }
                            let exchanged = bag.pop().unwrap();
                            bag.insert(depth, 4);
                            if separate { bag.reverse(); } // pass
                            if separate { bag.reverse(); }
                            let second = bag.pop().unwrap();
                            if separate { bag.reverse(); }
                            let third = bag.pop().unwrap();
                            let last = bag.pop().unwrap();
                            *observed.entry(vec![first, exchanged, second, third, last]).or_default() += 1;
                        }
                    }
                }
            }
            observed
        }
        let ordinary = law(false);
        assert_eq!(ordinary.values().sum::<usize>(), 72);
        assert_eq!(law(true), ordinary);
        // The same game on a bag that knows which end belongs to whom.
        let mut own = BTreeMap::<Vec<u8>, usize>::new();
        for order in 0..256usize {
            let tiles = [0, 1, 2, 3].map(|i| (order >> (2 * i) & 3) as u8);
            if (0..4).any(|t| !tiles.contains(&t)) { continue; }
            for depth in 0..=2 {
                let mut bag = DrawBag::new(&tiles).own_ends();
                let first = bag.draw(0).unwrap();
                let exchanged = bag.draw(1).unwrap();
                bag.insert(depth, 4);
                let second = bag.draw(1).unwrap();
                let third = bag.draw(0).unwrap();
                *own.entry(vec![first, exchanged, second, third, bag.draw(0).unwrap()]).or_default() += 1;
                assert!(bag.is_empty() && bag.draw(0).is_none() && bag.draw(1).is_none());
            }
        }
        assert_eq!(own, ordinary);
        // However many tiles one seat takes, the other draws the same ones,
        // and a full bag has room for what an exchange returns.
        let tiles: Vec<u8> = (0..100).collect();
        let after = |taken: usize| {
            let mut bag = DrawBag::new(&tiles).own_ends();
            let mine: Vec<_> = (0..taken).map(|_| bag.draw(0).unwrap()).collect();
            let theirs: Vec<_> = (0..7).map(|_| bag.draw(1).unwrap()).collect();
            for &t in &theirs { bag.insert(bag.len(), t); }
            assert_eq!(bag.len(), 100 - taken);
            let mut all = [mine, bag.to_vec()].concat();
            all.sort_unstable();
            assert_eq!(all, tiles);
            theirs
        };
        assert!((0..=7).all(|n| after(n) == after(0)));

        // Merged case: inferred_rack_leaves_an_exchangeable_bag
        {
                let (q, s) = (16, 18);
                let mut held = [0; 27];
                held[0] = 6;
                held[s] = 1;
                let mut unseen = held;
                unseen[q] += 1;
                unseen[s] += 1;
                let mut rng = Rng::new(12);
                let mut draws_of_s = 0;
                for _ in 0..8192 {
                    let bag = draw_bag(&unseen, &held, &mut rng);
                    assert!(*bag == [q as u8, s as u8] || *bag == [s as u8, q as u8]);
                    draws_of_s += usize::from(bag[1] == s as u8);
                }
                // Removing the first S from a shuffled SSQ would give P(last S) = 2/3.
                assert!((3900..4300).contains(&draws_of_s), "{draws_of_s} / 8192");
        }

    }

    /// The static policy against a plain full search that knows nothing of
    /// bounds: every legal move is listed once and ranked by hand, at every
    /// bag up to 14 and at one of each fitted band above. Boards and racks
    /// come from random whole games. The pruned searches must return the same
    /// moves and the same equity bits.
    #[test]
    #[ignore = "requires CRAB_KWG and CRAB_KLV"]
    fn the_static_policy_counts_the_tiles_left_exactly() {
        use crate::{movegen::{best, tiles_left, words}, tuned::static_equity::LETTERS};
        const BAGS: [usize; 20] = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 21, 33, 34, 50, 70, 84];
        let resource = |key| std::fs::read(std::env::var(key).unwrap()).unwrap();
        let bytes = resource("CRAB_KWG");
        let kwg = Kwg::from_bytes(&bytes).unwrap();
        // Never builds its word map, as in a session's first moments.
        let cold = Kwg::from_bytes(&bytes).unwrap();
        let klv = Klv::from_bytes(&resource("CRAB_KLV")).unwrap();
        let map = kwg.word_map();
        let worth = |bag: usize, action: Action| match action {
            Action::Place(slots) => tiles_left::by_played(bag)[slots.iter().filter(|&&s| s != 0).count()],
            _ => 0.,
        };
        let mut s = [0; 27];
        s[18] = 1;
        assert_ne!(klv.statics(86).leave_value(&s), klv.leave_value(&s), "the letter corrections do not know this leave table");
        // Every legal move with its leave, exchanges included.
        let list = |prepared: &Prepared<'_>, rack: &Rack| {
            let mut moves = Vec::new();
            for lane in 0..30 {
                prepared.walk_lane(lane, *rack, |action, score, leave: Rack| moves.push((action, score, leave)));
            }
            nonplacements(*rack, 7, |action| {
                let used = action.consumed();
                let used = if action == Action::Pass { [0; 27] } else { used };
                moves.push((action, 0, std::array::from_fn(|t| rack[t] - used[t])));
            });
            moves
        };
        let rank = |moves: &[(Action, i32, Rack)], bag: usize, policy: bool| {
            let letters = LETTERS.iter().find(|l| bag <= l.0).unwrap().1;
            let mut all: Vec<_> = moves
                .iter()
                .filter(|m| bag >= 7 || !matches!(m.0, Action::Exchange(_)))
                .map(|&(a, score, leave)| {
                    let mut kept = klv.leave_value(&leave);
                    // Letter by letter, not from the folded table. A pass
                    // keeps all seven tiles, which no table values.
                    if policy && a != Action::Pass {
                        kept += leave.iter().zip(letters).map(|(&n, w)| f32::from(n) * w).sum::<f32>();
                    }
                    (a, score, score as f32 + if policy { worth(bag, a) } else { 0. } + kept)
                })
                .collect();
            all.sort_by(|a, b| b.2.total_cmp(&a.2).then_with(|| a.0.cmp(&b.0)));
            all.dedup_by_key(|m| m.0);
            all
        };
        let bits = |b: &best::Best| (b.action, b.score, b.equity.to_bits());
        let games: u64 = std::env::var("CRAB_GAMES").map_or(60, |n| n.parse().unwrap());
        let (mut moved, mut shared) = ([0usize; BAGS.len()], [0usize; BAGS.len()]);
        let mut tested = 0;
        for seed in 0..games {
            let mut rng = Rng::new(0x7111 + seed);
            let mut tiles: Vec<u8> = (0..27u8)
                .flat_map(|t| std::iter::repeat_n(t, usize::from(crate::referee::DISTRIBUTION[usize::from(t)])))
                .collect();
            rng.shuffle(&mut tiles);
            let mut racks = [[0; 27]; 2];
            for rack in &mut racks {
                for t in tiles.drain(tiles.len() - 7..) {
                    rack[usize::from(t)] += 1;
                }
            }
            let mut state = State {
                kwg: &kwg,
                board: [0; 225],
                prepared: Prepared::new(&kwg, &[0; 225]),
                racks,
                bag: DrawBag::new(&tiles),
                scores: [0; 2],
                turn: 0,
                scoreless: 0,
                terminal: false,
            };
            while !state.terminal && !state.bag.is_empty() {
                for rack in [state.racks[state.turn], state.racks[1 - state.turn]] {
                    let moves = list(&state.prepared, &rack);
                    let mut unseen = [0u8; 27];
                    for (b, bag) in BAGS.into_iter().enumerate() {
                        let want = rank(&moves, bag, true);
                        let raw = rank(&moves, bag, false);
                        let term = static_term(klv.statics(bag), None);
                        let first = (want[0].0, want[0].1, want[0].2.to_bits());
                        assert_eq!(bits(&words::best_klv(&state.prepared, &rack, bag, &klv)), first, "seed {seed} bag {bag}");
                        assert_eq!(bits(&best::best(&state.prepared, &rack, bag, &term)), first);
                        assert_eq!(bits(&best::walk(&state.prepared, &rack, bag, &term)), first);
                        assert_eq!(bits(&best::exhaustive(&state.prepared, &rack, bag, &term)), first);
                        let k = [2, 4, 8, 64][bag % 4];
                        let same = |got: Vec<best::Best>, want: &[(Action, i32, f32)]| {
                            assert_eq!(got.len(), k.min(want.len()));
                            for (g, w) in got.iter().zip(want) {
                                assert_eq!(bits(g), (w.0, w.1, w.2.to_bits()), "seed {seed} bag {bag}");
                            }
                        };
                        same(words::top_k(&state.prepared, map, &rack, bag, &term, k), &want);
                        let all = words::top_k(&state.prepared, map, &rack, bag, &term, usize::MAX);
                        assert_eq!(all.len(), want.len());
                        assert!(all.iter().zip(&want).all(|(g, w)| bits(g) == (w.0, w.1, w.2.to_bits())), "seed {seed} bag {bag}");
                        // Any pool of the right size gives a view of this bag.
                        unseen[0] = bag as u8 + 7;
                        let view = View {
                            board: state.board,
                            rack,
                            unseen,
                            opponent_rack_size: 7,
                            scores: [0; 2],
                            scoreless: 0,
                            last: None,
                        };
                        let key = |c: &Candidate| (c.action, c.score, c.prior.to_bits());
                        let warm = shortlist(&kwg, &klv, &view, k);
                        assert_eq!(key(&warm[0]), first);
                        assert_eq!(key(&static_choice(&kwg, &klv, &view).candidates[0]), first);
                        if seed % 4 == 0 {
                            let slow = static_field(&cold, &klv, &view, k);
                            assert!(slow.iter().map(key).eq(warm.iter().map(key)));
                            assert!(cold.cached_word_map().is_none());
                        }
                        moved[b] += usize::from(want[0].0 != raw[0].0);
                    }
                    tested += 1;
                }
                // One reply cache per world, asked at the bag each root move
                // leaves, on boards that differ in a few lanes.
                let rack = state.racks[1 - state.turn];
                let mut cache = words::CommonReplies::new(&rack, &klv);
                let field = shortlist(&kwg, &klv, &state.reply_view(), 12);
                let mut boards = Vec::new();
                for c in &field {
                    let mut child = state.clone();
                    let dirty = match c.action {
                        Action::Place(slots) => State::place(&kwg, &mut child.board, &mut child.prepared, &slots),
                        _ => crate::lanes::LaneSet::default(),
                    };
                    let moves = list(&child.prepared, &rack);
                    boards.push((child.prepared, dirty, moves));
                }
                for _ in 0..40 {
                    let (prepared, dirty, moves) = &boards[rng.below(boards.len())];
                    let b = rng.below(BAGS.len());
                    let bag = BAGS[b];
                    let want = rank(moves, bag, true)[0];
                    assert_eq!(bits(&cache.best(prepared, bag, dirty.0)), (want.0, want.1, want.2.to_bits()), "seed {seed} bag {bag}");
                    shared[b] += 1;
                }
                let (action, score) = best(&kwg, &klv, &state);
                state.play(action, score, &mut rng);
            }
        }
        eprintln!("{tested} positions at each bag of {BAGS:?}: best move changed {moved:?}, shared replies {shared:?}");
        assert!(tested > 0 && moved.iter().any(|&n| n > 0));
    }

    /// Whole games from shuffled standard bags. Before every ply the
    /// incrementally maintained cells must equal a fresh preparation and give
    /// the same best action and score. Forced pass runs and random exchanges
    /// mix in with the policy's own moves.
    #[test]
    #[ignore = "requires CRAB_KWG and CRAB_KLV"]
    fn incremental_cells_match_fresh_preparation_over_whole_games() {
        let resource = |key| std::fs::read(std::env::var(key).unwrap()).unwrap();
        let kwg = Kwg::from_bytes(&resource("CRAB_KWG")).unwrap();
        let klv = Klv::from_bytes(&resource("CRAB_KLV")).unwrap();
        kwg.word_map();
        let games: u64 = std::env::var("CRAB_GAMES").map_or(200, |n| n.parse().unwrap());
        let (mut plies, mut blanks, mut passes, mut exchanges, mut longest) = (0, 0, 0, 0, 0);
        for seed in 0..games {
            let mut rng = Rng::new(seed);
            let mut tiles: Vec<u8> = (0..27u8)
                .flat_map(|t| {
                    std::iter::repeat_n(
                        t,
                        usize::from(crate::referee::DISTRIBUTION[usize::from(t)]),
                    )
                })
                .collect();
            rng.shuffle(&mut tiles);
            let mut racks = [[0u8; 27]; 2];
            for rack in &mut racks {
                for _ in 0..7 {
                    rack[usize::from(tiles.pop().unwrap())] += 1;
                }
            }
            let board = [0; 225];
            let mut state = State {
                kwg: &kwg,
                board,
                prepared: Prepared::new(&kwg, &board),
                racks,
                bag: DrawBag::new(&tiles),
                scores: [0; 2],
                turn: 0,
                scoreless: 0,
                terminal: false,
            };
            let mut run = 0;
            while !state.terminal {
                let fresh = Prepared::new(&kwg, &state.board);
                assert!(
                    state.prepared.cells == fresh.cells,
                    "seed {seed} ply {plies}: cells"
                );
                let (mut action, mut score) = best(&kwg, &klv, &state);
                let me = state.turn;
                let opponent = state.bag.is_empty().then(|| &state.racks[1 - me]);
                let top = crate::movegen::best::best(
                    &fresh,
                    &state.racks[me],
                    state.bag.len(),
                    static_term(klv.statics(state.bag.len()), opponent),
                );
                assert_eq!(
                    (top.action, top.score),
                    (action, score),
                    "seed {seed} ply {plies}"
                );
                if seed < 4 && !state.bag.is_empty() {
                    let rack = &state.racks[1 - me];
                    let mut replies = crate::movegen::words::CommonReplies::new(rack, &klv);
                    let root = state.reply_view();
                    for candidate in shortlist(&kwg, &klv, &root, 16) {
                        let mut child = state.clone();
                        let dirty = match candidate.action {
                            Action::Place(slots) => {
                                State::place(&kwg, &mut child.board, &mut child.prepared, &slots)
                            }
                            _ => crate::lanes::LaneSet::default(),
                        };
                        let bag = match candidate.action {
                            Action::Place(_) => state
                                .bag
                                .len()
                                .saturating_sub(count(&candidate.action.consumed())),
                            _ => state.bag.len(),
                        };
                        // Exchanges return tiles after refilling the rack.
                        let got = replies.best(&child.prepared, bag, dirty.0);
                        let want = crate::movegen::best::exhaustive(
                            &child.prepared,
                            rack,
                            bag,
                            static_term(klv.statics(bag), None),
                        );
                        assert_eq!(
                            (got.action, got.score, got.equity.to_bits()),
                            (want.action, want.score, want.equity.to_bits()),
                        );
                    }
                }
                let roll = rng.below(12);
                if roll == 0 || (1..4).contains(&run) && roll < 8 {
                    (action, score) = (Action::Pass, 0);
                } else if roll == 1 && state.bag.len() >= 7 {
                    let mut tiles = [0u8; 27];
                    for (t, &n) in state.racks[me].iter().enumerate() {
                        tiles[t] = (0..n).filter(|_| rng.below(2) == 0).count() as u8;
                    }
                    if tiles != [0; 27] {
                        (action, score) = (Action::Exchange(tiles), 0);
                    }
                }
                match action {
                    Action::Pass => passes += 1,
                    Action::Exchange(_) => exchanges += 1,
                    Action::Place(slots) => {
                        blanks += slots.iter().filter(|&&s| s != 0 && s & 32 != 0).count()
                    }
                }
                run = if action == Action::Pass { run + 1 } else { 0 };
                longest = longest.max(run);
                state.play(action, score, &mut rng);
                plies += 1;
            }
            assert!(state.prepared.cells == Prepared::new(&kwg, &state.board).cells);
        }
        println!(
            "{games} games, {plies} plies: {passes} passes (longest run {longest}), {exchanges} exchanges, {blanks} blank tiles placed"
        );
        assert!(passes > 0 && exchanges > 0 && blanks > 0 && longest >= 3);
    }

    #[test]
    #[ignore = "requires CRAB_KWG and CRAB_KLV English NWL23 assets"]
    fn batched_static_replies_match_per_world_expectations() {
        let resource = |key| std::fs::read(std::env::var(key).unwrap()).unwrap();
        let kwg = Kwg::from_bytes(&resource("CRAB_KWG")).unwrap();
        let klv = Klv::from_bytes(&resource("CRAB_KLV")).unwrap();
        let game = crate::referee::Referee::new(42);
        let root = View::of(&game.observation(crate::Seat::First));
        let candidates = shortlist(&kwg, &klv, &root, 4);
        let cfg = Config {
            max_rounds: 5,
            threads: 1,
            ..Config::default()
        };
        let deadline = Instant::now() + std::time::Duration::from_secs(60);
        let callback = |views: &[View], _: usize, _: Instant| {
            Some(
                views
                    .iter()
                    .map(|v| {
                        let c = static_choice(&kwg, &klv, v);
                        (c.action, c.score)
                    })
                    .collect(),
            )
        };
        let scalar =
            search_expected_match(&kwg, &klv, &root, &cfg, deadline, 11, candidates.clone());
        let batch = search_expected_match_with_reply(
            &kwg, &klv, &root, &cfg, deadline, 11, candidates, &callback,
        );
        assert_eq!((scalar.rounds, batch.rounds), (5, 5));
        for (a, b) in scalar.candidates.iter().zip(&batch.candidates) {
            assert_eq!(a.action, b.action);
            assert_eq!((a.samples, b.samples), (5, 5));
            assert!(a.mean > 0.0 && a.mean < 1.0);
            assert!((a.mean - b.mean).abs() < 1e-12);
        }
    }

    #[test]
    #[ignore = "requires CRAB_KWG and CRAB_KLV"]
    fn root_correction_shifts_each_four_reply_mean_on_common_worlds() {
        let resource = |name| std::fs::read(std::env::var(name).unwrap()).unwrap();
        let lex = Kwg::from_bytes(&resource("CRAB_KWG")).unwrap();
        let klv = Klv::from_bytes(&resource("CRAB_KLV")).unwrap();
        let game = crate::referee::Referee::new(42);
        let view = View::of(&game.observation(crate::Seat::First));
        let candidates = shortlist(&lex, &klv, &view, 4);
        let cfg = Config {
            plies: 4,
            threads: 1,
            max_rounds: 5,
            ..Config::default()
        };
        let until = Instant::now() + std::time::Duration::from_secs(30);
        let shifts = [-0.03, 0.02, 0.04, -0.05];
        let baseline =
            search_expected_match(&lex, &klv, &view, &cfg, until, 77, candidates.clone());
        let corrected = search_corrected_four(
            &lex,
            &klv,
            &view,
            &cfg,
            until,
            77,
            candidates.clone(),
            &shifts,
        );
        for (c, shift) in candidates.iter().zip(shifts) {
            let tally = |choice: &Choice| {
                choice
                    .candidates
                    .iter()
                    .find(|r| r.action == c.action)
                    .map(|r| (r.mean, r.samples))
                    .unwrap()
            };
            let (a, n) = tally(&baseline);
            let (b, m) = tally(&corrected);
            assert_eq!((n, m), (5, 5));
            assert!((b - a - shift).abs() < 1e-12);
        }
    }

    #[test]
    #[ignore = "requires CRAB_KWG and CRAB_KLV"]
    fn stops_after_pruning_the_last_challenger() {
        let resource = |key| std::fs::read(std::env::var(key).unwrap()).unwrap();
        let kwg = Kwg::from_bytes(&resource("CRAB_KWG")).unwrap();
        let klv = Klv::from_bytes(&resource("CRAB_KLV")).unwrap();
        let referee = crate::referee::Referee::new(42);
        let view = View::of(&referee.observation(crate::Seat::First));
        let mut candidates = shortlist(&kwg, &klv, &view, 1);
        let favorite = candidates[0].action;
        assert!(matches!(favorite, Action::Place(_)));
        candidates.push(Candidate {
            action: Action::Pass,
            score: 0,
            prior: 0.0,
            samples: 0,
            mean: 0.0,
        });
        let cfg = Config {
            max_rounds: 256,
            ..Config::default()
        };
        let result = search_shortlist(
            &kwg,
            &klv,
            &view,
            &cfg,
            Instant::now() + std::time::Duration::from_secs(20),
            11,
            candidates.clone(),
        );
        assert!(result.challenge.is_none());
        let fixed = search_fixed(&kwg, &klv, &view, 32, 2, 11, candidates);
        assert!(fixed.challenge.is_none());
        assert!(fixed.candidates.iter().all(|c| c.samples == 32));
        assert_eq!(result.action, favorite);
        assert!(
            (24..cfg.max_rounds).contains(&result.rounds),
            "{} rounds",
            result.rounds
        );
        assert_eq!(result.candidates[0].samples, result.candidates[1].samples);
        // A reply timeout on the first deep branch cannot complete a paired world.
        let deadline = Instant::now() + std::time::Duration::from_secs(2);
        let policy = |views: &[View], _: usize, cutoff: Instant| {
            if cutoff < deadline {
                return None;
            }
            Some(vec![(Action::Pass, 0); views.len()])
        };
        let result = search_with_reply(
            &kwg,
            &klv,
            &view,
            &Config::default(),
            deadline,
            11,
            fixed.candidates.clone(),
            &policy,
        );
        let challenge = result
            .challenge
            .as_ref()
            .expect("pruned with time remaining");
        assert_eq!(challenge.pairs, 0);
        assert!(!challenge.switched);
        assert_eq!(result.action, favorite);
        println!(
            "seed 42: leader separated from pass after {} sampled worlds",
            result.rounds
        );
    }
}
