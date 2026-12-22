//! Anytime analysis of one position, for people and tools rather than for a
//! game clock. Nothing here is called from a game turn.
//!
//! The turn search stops: halving drops candidates for good and the time grant
//! ends it. Here every candidate stays live. World `w` of a level is a pure
//! function of the seed, the level and `w`, and each candidate holds results
//! for worlds `0..n` of the current level, so any two candidates are paired on
//! their common prefix and giving a candidate more work extends its prefix.
//! Work goes out in waves. The leader always extends; any other candidate gets
//! enough worlds to separate its paired gap from the leader's at three
//! standard errors, never fewer than a thirty-second of the leader's, so a
//! move ranked low early can climb back. Once the leader is resolved the
//! analysis deepens: longer rollouts in the midgame, larger exact-endgame node
//! caps once the bag empties inside a rollout, and larger caps for each root
//! move's endgame when the bag is already empty.
use super::{
    Candidate, DrawBag, Rng, State, View, count, endgame, match_expectation, points, shortlist,
    plystats::{ArmStats, PlyStat, Summary, Trace},
};
use crate::{
    Rack,
    klv::Klv,
    lanes::LaneSet,
    movegen::{Action, Kwg, Prepared, words::CommonReplies},
};
use rayon::prelude::*;
use std::{
    sync::atomic::{AtomicBool, Ordering},
    time::{Duration, Instant},
};

/// The champion's rollout: six plies, the root move included.
pub const MIDGAME_PLIES: usize = 6;
/// Exact-endgame node caps by level once a rollout empties the bag. Cap 0
/// plays the endgame out with static moves; a solve the cap stops keeps
/// that play-out's value, so a level changes a world only by proving it.
/// From bag 3 of search42 game 0 (768 rollout endgames) the caps
/// proved 27%, 36%, 50% and 70% at 32 ms, 0.16 s, 0.85 s and 4.4 s a solve
/// on one thread; 2,000 nodes proved 12%, too few to be a level.
pub const LATE_CAPS: [u64; 5] = [0, 16_000, 128_000, 1_000_000, 8_000_000];

/// How one level values a world.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Rule {
    /// Static replies for this many plies, the root move included, then the
    /// cutoff estimate.
    Plies(usize),
    /// Static replies until the bag empties, then the endgame solved under
    /// this node cap (0: played out with static moves).
    Exact(u64),
}

/// The levels a position deepens through, by tiles in the bag. Longer
/// static rollouts did not choose better at bags 15 and up, and long
/// greedy lines at bags 31 and up mostly add draw noise: there the
/// champion's six plies stay and more time buys worlds. From 8 to 30 the
/// rollouts deepen only by reaching the empty bag and solving its endgame;
/// at 7 or fewer they do from the start.
pub fn schedule(bag: usize) -> Vec<Rule> {
    match bag {
        0 => Vec::new(),
        1..=7 => LATE_CAPS.iter().map(|&c| Rule::Exact(c)).collect(),
        8..=30 => std::iter::once(Rule::Plies(MIDGAME_PLIES)).chain(LATE_CAPS[1..].iter().map(|&c| Rule::Exact(c))).collect(),
        _ => vec![Rule::Plies(MIDGAME_PLIES)],
    }
}
/// The first wave gives every candidate this many worlds.
pub const SCOUT: u64 = 16;

/// Draws the opponent's rack for one world, or `None` for a uniform deal.
/// It sees only what the root mover may know.
/// Draws world `w`'s opponent rack from `rng`.
pub type RackSampler<'a> = dyn Fn(u64, &mut Rng) -> Option<crate::belief::snis::TracedLeave> + Sync + 'a;
/// World weights of one level by world index, under the tempering in force,
/// and the frozen particles' leaf ESS once the posterior is frozen. `None`
/// while every weight is one, which keeps the unweighted arithmetic.
type Weights<'a> = Option<(&'a [f64], Option<f64>)>;

pub struct Settings<'a> {
    /// Static top-N field when `moves` is empty.
    pub width: usize,
    /// The user's candidate list, each a legal (action, score). Replaces the
    /// static field when not empty.
    pub moves: Vec<(Action, i32)>,
    /// Rows always worked as contenders and always reported.
    pub multipv: usize,
    pub threads: usize,
    pub seed: u64,
    /// Time between progress reports.
    pub interval: Duration,
    /// Stop deepening after this level (`None`: deepest).
    pub max_level: Option<usize>,
    /// Replies after the root move in every rollout (SIU's `depth`), at one
    /// level; `None` deepens by the bag's schedule.
    pub plies: Option<usize>,
    /// Paired SE of leader against runner-up, in match points, that counts as
    /// resolved and starts the next level.
    pub deepen_se: f64,
    /// Leader worlds that start the next level whatever the SE.
    pub deepen_worlds: u64,
    pub sampler: Option<&'a RackSampler<'a>>,
    /// Keep each candidate's ply summaries on the final report
    /// (`Report::summary`), for `result` queries. Off for a game turn, which
    /// would only pay for the copy at its deadline.
    pub summaries: bool,
    /// Scores the sampler's leaves when its belief is weighted.
    pub weigher: Option<&'a crate::belief::snis::Weigher<'a>>,
}

impl Default for Settings<'_> {
    fn default() -> Self {
        Self {
            width: 64,
            moves: Vec::new(),
            multipv: 5,
            threads: 4,
            seed: 1,
            interval: Duration::from_millis(400),
            max_level: None,
            plies: None,
            deepen_se: 0.004,
            deepen_worlds: 50_000,
            sampler: None,
            summaries: false,
            weigher: None,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Phase {
    /// Tiles in the bag after a full opponent rack and more than seven of them.
    Midgame,
    /// One to seven tiles in the bag: rollouts to the empty bag, then exact
    /// endgames under a node cap.
    PreEndgame,
    /// Empty bag: each root move's endgame solved under a growing node cap.
    Endgame,
}

#[derive(Clone, Debug)]
pub struct Line {
    pub action: Action,
    pub score: i32,
    pub leave: Rack,
    /// Static score plus leave, the field's prior.
    pub equity: f32,
    pub worlds: u64,
    /// Mean match points for the root mover, 0 to 1.
    pub win: f64,
    pub win_se: f64,
    /// SE of the paired gap to the leader on common worlds (0 for the leader).
    pub gap_se: f64,
    /// Mean final or cutoff spread with leave values, root mover's view.
    pub spread: f64,
    pub spread_se: f64,
    /// Endgames reached and endgames proved exactly.
    pub endgames: u64,
    pub proved: u64,
    /// Empty bag: the value is an exact solve.
    pub exact: bool,
    /// Empty bag: plies the deepest completed search of this move's endgame
    /// reached (the root move not counted).
    pub depth: usize,
    /// Empty bag: the solved line after this move.
    pub pv: Vec<(Action, i32)>,
    /// Sampled bag: what the rollouts did at each ply after this move, from
    /// ply 1 (the reply) to the last one any rollout reached.
    pub plies: Vec<PlyStat>,
}

#[derive(Clone, Debug)]
pub struct Report {
    pub phase: Phase,
    pub level: usize,
    /// Rollout plies (midgame) or 0.
    pub plies: usize,
    /// Endgame node cap of this level (0: played out statically).
    pub node_cap: u64,
    /// Ranked best first; `lines[0]` is the current choice.
    pub lines: Vec<Line>,
    /// Rollouts or endgame solves done at all levels.
    pub work: u64,
    /// Endgame positions searched (empty bag), 0 elsewhere.
    pub nodes: u64,
    pub elapsed: Duration,
    /// Every line is exact: more time changes nothing.
    pub done: bool,
    /// The lines hold every legal move, so `done` proves the best move and
    /// not only the best of the field.
    pub complete_field: bool,
    /// Why the run ended, once it has.
    pub stop: Option<&'static str>,
    /// The worlds come from pinned rack-model splits whose mass was
    /// estimated or fell back (`PinnedRack::approximate`), not summed
    /// exactly. Set by the caller that dealt them.
    pub rack_approximate: bool,
    /// The rack model found no drawn rack that could have played the last
    /// move (`snis::IMPOSSIBLE_LAST_MOVE`): its worlds were the proposal's.
    pub belief_impossible: bool,
    /// The final report of a sampled run: each candidate's ply summaries at
    /// the level shown, for `result` queries. `None` on progress reports,
    /// at an empty bag, and from searches that keep none.
    pub summary: Option<std::sync::Arc<Summary>>,
}

/// When to end. `stop` is polled between worlds and solves.
pub struct Limits<'a> {
    pub stop: &'a AtomicBool,
    pub until: Option<Instant>,
    /// End once the leader has run this many worlds at the current level
    /// (SIU's `iterations`). Not for an empty bag, whose solves are not
    /// worlds: the caller refuses it there.
    pub leader_worlds: Option<u64>,
    /// End once every other move trails the leader by this many paired
    /// standard errors (SIU's `stopcondition`). Not for an empty bag.
    pub threshold_z: Option<f64>,
}

impl Limits<'_> {
    fn reason(&self, leader: u64) -> Option<&'static str> {
        if self.stop.load(Ordering::Relaxed) {
            Some("stop")
        } else if self.until.is_some_and(|u| Instant::now() >= u) {
            Some("movetime")
        } else if self.leader_worlds.is_some_and(|n| leader >= n) {
            Some("worlds")
        } else {
            None
        }
    }
}

fn mix(mut x: u64) -> u64 {
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d049bb133111eb);
    x ^ (x >> 31)
}

fn leave_of(rack: &Rack, action: Action) -> Rack {
    let mut leave = *rack;
    for (n, used) in leave.iter_mut().zip(action.consumed()) {
        *n -= used;
    }
    leave
}

/// The field: the user's moves, or the static top `width` (with an empty
/// bag, ranked by the endgame leave term).
pub fn field(kwg: &Kwg, klv: &Klv, view: &View, settings: &Settings) -> Vec<Candidate> {
    if settings.moves.is_empty() {
        return shortlist(kwg, klv, view, settings.width.max(1));
    }
    let bag = count(&view.unseen) - view.opponent_rack_size;
    let opponent = (bag == 0).then_some(&view.unseen);
    let term = super::leave_term(klv, opponent);
    settings
        .moves
        .iter()
        .map(|&(action, score)| Candidate {
            action,
            score,
            prior: score as f32 + term(&leave_of(&view.rack, action)),
            samples: 0,
            mean: 0.,
        })
        .collect()
}

/// Analyse until `limits` end it, calling `report` about every
/// `settings.interval` and returning the final report.
pub fn analyze(
    kwg: &Kwg,
    klv: &Klv,
    view: &View,
    settings: &Settings,
    limits: &Limits,
    mut report: impl FnMut(&Report),
) -> Report {
    let start = Instant::now();
    let (candidates, field_whole) = if settings.moves.is_empty() {
        // One more than asked: a list that comes back no longer than the
        // width holds every legal move, the width itself included.
        let wanted = settings.width.max(1);
        let mut all = shortlist(kwg, klv, view, wanted.saturating_add(1));
        let whole = all.len() <= wanted;
        all.truncate(wanted);
        (all, whole)
    } else {
        (field(kwg, klv, view, settings), false)
    };
    assert!(!candidates.is_empty(), "no legal move");
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(settings.threads.max(1))
        .build()
        .expect("analysis workers");
    let bag = count(&view.unseen) - view.opponent_rack_size;
    // The static field holds every legal move when it came back shorter
    // than asked; a given list, when it names every legal move.
    let complete = if settings.moves.is_empty() {
        field_whole
    } else {
        let mut given: Vec<Action> = candidates.iter().map(|c| c.action).collect();
        given.sort_unstable_by_key(|a| format!("{a:?}"));
        given.dedup();
        given.len() >= shortlist(kwg, klv, view, usize::MAX >> 1).len()
    };
    let mut report = |r: &Report| {
        let mut r = r.clone();
        r.complete_field = complete;
        report(&r);
    };
    let mut last = if bag == 0 {
        endgame_run(kwg, view, settings, limits, &candidates, &pool, start, &mut report)
    } else {
        sampled_run(kwg, klv, view, settings, limits, &candidates, bag <= 7, &pool, start, &mut report)
    };
    last.complete_field = complete;
    // Callers answer on the report that names a reason; there is always one.
    if last.stop.is_none() {
        last.stop = Some("done");
        report(&last);
    }
    last
}

/// Worlds the leader of a deeper level needs before that level is shown:
/// until then reports keep the last resolved level, so deepening never
/// shows a ranking drawn from a handful of worlds.
pub const SHOW_DEEPER_AT: u64 = 512;

/// Where a level started after the freeze numbers its worlds: past any
/// freeze boundary.
const FROZEN_WORLDS: u64 = 1 << 62;

/// A level's world weights. Worlds are indexed as the sampler draws them,
/// so a world redone after an interrupted wave keeps its weight.
#[derive(Default)]
struct Book {
    worlds: crate::belief::snis::WorldBook,
    /// Weights in force by world, empty while every weight is one.
    weights: Vec<f64>,
    /// Added to a world's number when the sampler draws it. A level that
    /// starts after the freeze numbers its worlds past the freeze boundary,
    /// so every one of them draws from the frozen particles and no new
    /// leave is scored; a world redone after an interruption still draws
    /// exactly as it first did.
    offset: u64,
}

impl Book {
    /// A level's book. A level after the freeze continues the frozen
    /// posterior: the same particles and gamma, every world drawn from them.
    fn new(weigher: Option<&crate::belief::snis::Weigher<'_>>) -> Self {
        let frozen = weigher.is_some_and(|w| w.frozen.get().is_some());
        Self {
            worlds: weigher.map_or_else(Default::default, |w| w.book()),
            weights: Vec::new(),
            offset: if frozen { FROZEN_WORLDS } else { 0 },
        }
    }

    fn add(&mut self, worlds: &[crate::belief::snis::TracedLeave], log_w: &[f64]) {
        self.worlds.record(worlds, log_w);
        self.worlds.settle();
        // A frozen book keeps its weights even when every one is one: its
        // SE floor needs them to know the worlds resample the particles.
        // (A last move no rack could have played, a phony that stood,
        // tempers to gamma 0, and every later world then weighs one.)
        self.weights = if self.worlds.unit() && !self.worlds.frozen() {
            Vec::new()
        } else {
            (0..self.worlds.len() as u32).map(|i| self.worlds.weight(i)).collect()
        };
    }
}

fn weights(book: &Book) -> Weights<'_> {
    (!book.weights.is_empty()).then_some((book.weights.as_slice(), book.worlds.particle_ess()))
}

/// One candidate's results at one level: (match points, spread) per world
/// in world order, and endgame counts.
#[derive(Default, Clone)]
struct Arm {
    values: Vec<(f32, f32)>,
    endgames: u64,
    proved: u64,
    stats: ArmStats,
}

impl Arm {
    fn n(&self) -> u64 {
        self.values.len() as u64
    }
    fn mean(&self) -> f64 {
        if self.values.is_empty() {
            return f64::NEG_INFINITY;
        }
        self.values.iter().map(|v| f64::from(v.0)).sum::<f64>() / self.values.len() as f64
    }
}

/// `moments` under world weights: (effective count, mean, variance) such
/// that variance / count is the self-normalised mean's squared SE.
fn moments_w(xs: impl Iterator<Item = f64>, w: Weights) -> (u64, f64, f64) {
    let Some((w, particle_ess)) = w else { return moments(xs) };
    let rows: Vec<(f64, f64)> = w.iter().copied().zip(xs).collect();
    let (mut s, mut m) = (0., 0.);
    for &(wi, x) in &rows {
        if wi > 0. {
            s += wi;
            m += wi * (x - m) / s;
        }
    }
    if s <= 0. {
        return (0, 0., 0.);
    }
    let s2: f64 = rows.iter().map(|r| r.0 * r.0).sum();
    let se2 = rows.iter().map(|&(wi, x)| wi * wi * (x - m).powi(2)).sum::<f64>() / (s * s);
    let k = ((s * s / s2).floor() as u64).max(1);
    // After a freeze, resampled particles cannot beat the particles' own
    // error: the weighted variance over their leaf ESS stays in the SE.
    let floor = particle_ess.map_or(0., |e| {
        rows.iter().filter(|r| r.0 > 0.).map(|&(wi, x)| wi * (x - m).powi(2)).sum::<f64>() / s / e.max(1.)
    });
    (k, m, (se2 + floor) * k as f64)
}

fn moments(xs: impl Iterator<Item = f64>) -> (u64, f64, f64) {
    let (mut n, mut mean, mut m2) = (0u64, 0., 0.);
    for x in xs {
        n += 1;
        let d = x - mean;
        mean += d / n as f64;
        m2 += d * (x - mean);
    }
    (n, mean, if n > 1 { m2 / (n - 1) as f64 } else { 0. })
}

/// Paired gap of `leader` over `other` on their common worlds: (n, mean, variance).
fn paired(leader: &Arm, other: &Arm, w: Weights) -> (u64, f64, f64) {
    moments_w(
        leader
            .values
            .iter()
            .zip(&other.values)
            .map(|(a, b)| f64::from(a.0) - f64::from(b.0)),
        w,
    )
}

/// Ranked by mean match points among arms with at least the scout, then by
/// prior order.
fn ranking(arms: &[Arm], w: Weights) -> Vec<usize> {
    let floor = SCOUT.min(arms.iter().map(Arm::n).max().unwrap_or(0)).max(1);
    let mean = |a: &Arm| if a.values.is_empty() || w.is_none() { a.mean() } else {
        moments_w(a.values.iter().map(|v| f64::from(v.0)), w).1
    };
    let keys: Vec<(bool, f64)> = arms.iter().map(|a| (a.n() >= floor, mean(a))).collect();
    let mut order: Vec<usize> = (0..arms.len()).collect();
    order.sort_by(|&a, &b| keys[b].0.cmp(&keys[a].0).then(keys[b].1.total_cmp(&keys[a].1)).then(a.cmp(&b)));
    order
}

/// A rollout's root-mover outcome: match points, spread, and whether it
/// reached an endgame and proved it.
struct Outcome {
    mp: f64,
    spread: f64,
    endgame: bool,
    proved: bool,
    trace: Trace,
}

#[allow(clippy::too_many_arguments)]
fn rollout(
    kwg: &Kwg,
    klv: &Klv,
    mut state: State,
    mut leaves: [Rack; 2],
    rng: &mut Rng,
    mut first: Option<(Action, i32)>,
    plies: usize,
    late_cap: Option<u64>,
    deadline: Instant,
    stop: &AtomicBool,
) -> Outcome {
    // `plies` counts replies after the root move.
    let mut ply = 0;
    let mut trace = Trace::default();
    while !state.terminal && (late_cap.is_some() || ply < plies) {
        if late_cap.is_some() && state.bag.is_empty() {
            break;
        }
        let (action, score) = first.take().unwrap_or_else(|| super::best(kwg, klv, &state));
        // A rollout's plies end at the move that empties the bag, whatever
        // the level plays on to (`depth` at a small bag plays past it). The
        // search below is the same either way.
        if !state.bag.is_empty() {
            trace.record(ply, action, score, &state.board);
        }
        let actor = state.turn;
        // Nothing reads the board after a midgame rollout's last ply.
        leaves[actor] = if late_cap.is_none() && ply + 1 == plies {
            state.advance(action, score, action.consumed(), rng)
        } else {
            state.play(action, score, rng)
        };
        ply += 1;
        if ply > 200 {
            break;
        }
    }
    if let Some(cap) = late_cap
        && !state.terminal
    {
        let me = state.turn;
        let end = View {
            board: state.board,
            rack: state.racks[me],
            unseen: state.racks[1 - me],
            opponent_rack_size: count(&state.racks[1 - me]),
            scores: [state.scores[me], state.scores[1 - me]],
            scoreless: state.scoreless,
            last: None,
        };
        if cap > 0 {
            let solved = endgame::solve_capped_cancellable(kwg, &end, deadline, cap, stop);
            if solved.solved {
                let spread = f64::from(if me == 0 { solved.spread } else { -solved.spread });
                return Outcome {
                    mp: if spread > 0. { 1. } else if spread < 0. { 0. } else { 0.5 },
                    spread,
                    endgame: true,
                    proved: true,
                    trace,
                };
            }
            // A capped solve that did not finish holds only a bound, which is
            // biased; such a world keeps its static play-out value, so a
            // level differs from the last only where a world was proved.
        }
        // Level 0, and every unproved solve: play the endgame out with
        // static moves.
        while !state.terminal {
            let (action, score) = super::best(kwg, klv, &state);
            let actor = state.turn;
            leaves[actor] = state.play(action, score, rng);
        }
        let spread = state.value(klv, 0, &leaves);
        return Outcome {
            mp: match_expectation::value(spread, 0, state.turn, true),
            spread,
            endgame: true,
            proved: false,
            trace,
        };
    }
    let spread = state.value(klv, 0, &leaves);
    Outcome {
        mp: match_expectation::value(spread, state.bag.len(), state.turn, state.terminal),
        spread,
        endgame: false,
        proved: false,
        trace,
    }
}

#[allow(clippy::too_many_arguments)]
fn sampled_run(
    kwg: &Kwg,
    klv: &Klv,
    view: &View,
    settings: &Settings,
    limits: &Limits,
    candidates: &[Candidate],
    late: bool,
    workers: &rayon::ThreadPool,
    start: Instant,
    report: &mut impl FnMut(&Report),
) -> Report {
    let phase = if late { Phase::PreEndgame } else { Phase::Midgame };
    let rules = match settings.plies {
        // SIU's depth counts replies; a rule counts the root move too.
        Some(p) => vec![Rule::Plies(p.max(1) + 1)],
        None => schedule(count(&view.unseen) - view.opponent_rack_size),
    };
    let last_level = settings.max_level.unwrap_or(usize::MAX).min(rules.len() - 1);
    let prepared = Prepared::new(kwg, &view.board);
    let afterboards: Vec<_> = candidates
        .iter()
        .map(|c| {
            let mut board = view.board;
            let mut child = prepared.clone();
            let dirty = match c.action {
                Action::Place(slots) => State::place(kwg, &mut board, &mut child, &slots),
                _ => LaneSet::default(),
            };
            (board, child, dirty)
        })
        .collect();
    let mut pool: Vec<u8> = Vec::new();
    for (tile, &n) in view.unseen.iter().enumerate() {
        pool.extend(std::iter::repeat_n(tile as u8, usize::from(n)));
    }
    let mut level = 0;
    let mut arms = vec![Arm::default(); candidates.len()];
    // The last resolved level and its arms, shown until the deeper level's
    // leader reaches SHOW_DEEPER_AT worlds.
    let mut shown: Option<(usize, Vec<Arm>, Book)> = None;
    // A level's worlds, their log weights and the weights in force.
    let mut book = Book::new(settings.weigher);
    let mut wave = SCOUT;
    let mut work = 0u64;
    let mut last_report = start;
    let contenders = settings.multipv.max(1);
    loop {
        let w = weights(&book);
        let order = ranking(&arms, w);
        let lead = order[0];
        // SIU's iterations count the leader's worlds at the current level.
        let mut stop = limits.reason(arms[lead].n());
        if stop.is_none()
            && let Some(z) = limits.threshold_z
            && arms[lead].n() >= 256
            && order[1..].iter().all(|&i| {
                let (k, gap, var) = paired(&arms[lead], &arms[i], w);
                k >= 32 && gap > z * (var / k as f64).sqrt()
            })
        {
            stop = Some("threshold");
        }
        if shown.is_some() && arms[lead].n() >= SHOW_DEEPER_AT {
            shown = None;
        }
        if let Some(reason) = stop {
            let done = match &shown {
                Some((l, a, b)) => make_report(phase, *l, rules[*l], candidates, view, a, weights(b), work, start, Some(reason), settings.summaries),
                None => make_report(phase, level, rules[level], candidates, view, &arms, w, work, start, Some(reason), settings.summaries),
            };
            report(&done);
            return done;
        }
        // Deepen once the leader is resolved at this level. A lone move has
        // no rival to resolve: it deepens once its value has the worlds.
        if level < last_level && arms[lead].n() >= 1024 {
            let resolved = order.len() == 1 || arms[lead].n() >= settings.deepen_worlds || {
                let (n, _, var) = paired(&arms[lead], &arms[order[1]], w);
                (var / n.max(1) as f64).sqrt() < settings.deepen_se
            };
            if resolved {
                let finished = std::mem::replace(&mut book, Book::new(settings.weigher));
                shown = Some((level, std::mem::replace(&mut arms, vec![Arm::default(); candidates.len()]), finished));
                level += 1;
                wave = SCOUT;
                continue;
            }
        }
        // Targets for this wave.
        let n_lead = arms[lead].n();
        let mut top = if n_lead == 0 { SCOUT } else { n_lead + wave };
        // Never run past an iteration limit, even in the first wave.
        if let Some(limit) = limits.leader_worlds {
            top = top.min(limit.max(1));
        }
        let mut targets = vec![0u64; arms.len()];
        for (rank, &i) in order.iter().enumerate() {
            let have = arms[i].n();
            targets[i] = if i == lead || rank < contenders || have < SCOUT {
                top.max(have).max(SCOUT.min(top))
            } else {
                let (k, gap, var) = paired(&arms[lead], &arms[i], w);
                let se = (var / k.max(1) as f64).sqrt();
                if gap <= 2. * se {
                    top
                } else {
                    // Worlds to separate the gap at three standard errors.
                    let need = (9. * var / (gap * gap)).ceil() as u64;
                    need.clamp(top / 32, top).max(have)
                }
            };
            // A candidate must never run past the leader's prefix.
            targets[i] = targets[i].min(top).max(have);
        }
        let low = arms.iter().map(Arm::n).min().unwrap_or(0);
        let high = *targets.iter().max().unwrap();
        let (plies, cap) = match rules[level] {
            Rule::Plies(p) => (p - 1, None),
            Rule::Exact(c) => (200, Some(c)),
        };
        let salt = mix(settings.seed ^ (level as u64 + 1).wrapping_mul(0x9e3779b97f4a7c15));
        let have: Vec<u64> = arms.iter().map(Arm::n).collect();
        let offset = book.offset;
        let wave_start = Instant::now();
        let deadline = limits.until.unwrap_or(wave_start + Duration::from_secs(3600));
        let progress = |shown: &Option<(usize, Vec<Arm>, Book)>, arms: &[Arm], book: &Book, work: u64| match shown {
            Some((l, a, b)) => make_report(phase, *l, rules[*l], candidates, view, a, weights(b), work, start, None, false),
            None => make_report(phase, level, rules[level], candidates, view, arms, weights(book), work, start, None, false),
        };
        let run_wave = || workers.install(|| (low as usize..high as usize)
            .into_par_iter()
            .map(|w| {
                if limits.stop.load(Ordering::Relaxed) || Instant::now() >= deadline {
                    return None;
                }
                let w = w as u64;
                let mut rng = Rng::new(mix(salt ^ w.wrapping_mul(0xd1342543de82ef95)));
                let mut tiles = pool.clone();
                let theirs = settings.sampler.and_then(|s| s(offset + w, &mut rng)).map(|t| t.rack);
                let (theirs, bag) = match theirs {
                    Some(rack) => (rack, super::draw_bag(&view.unseen, &rack, &mut rng)),
                    None => {
                        rng.shuffle(&mut tiles);
                        let (held, rest) = tiles.split_at(view.opponent_rack_size);
                        let mut rack = [0u8; 27];
                        for &t in held {
                            rack[usize::from(t)] += 1;
                        }
                        (rack, DrawBag::new(rest))
                    }
                };
                let stream = rng.next();
                let mut replies: Option<CommonReplies> = None;
                let mut out = Vec::new();
                for (i, c) in candidates.iter().enumerate() {
                    if w < have[i] || w >= targets[i] {
                        continue;
                    }
                    // A world past the time limit is dropped below: stop
                    // working on it between candidates.
                    if limits.stop.load(Ordering::Relaxed) || Instant::now() >= deadline {
                        return None;
                    }
                    let (board, child, dirty) = &afterboards[i];
                    let mut state = State {
                        kwg,
                        board: *board,
                        prepared: child.clone(),
                        racks: [view.rack, theirs],
                        bag,
                        scores: view.scores,
                        turn: 0,
                        scoreless: view.scoreless,
                        terminal: false,
                    };
                    let mut rng = Rng(stream);
                    let mut leaves = [[0; 27]; 2];
                    leaves[0] = state.advance(c.action, c.score, c.action.consumed(), &mut rng);
                    let first = if plies > 0 && !state.terminal && !state.bag.is_empty() {
                        let r = replies.get_or_insert_with(|| CommonReplies::new(&state.racks[1], klv));
                        let top = r.best(&state.prepared, state.bag.len(), dirty.0);
                        Some((top.action, top.score))
                    } else {
                        None
                    };
                    out.push((i, rollout(kwg, klv, state, leaves, &mut rng, first, plies, cap, deadline, limits.stop)));
                }
                // A world the stop or the time limit reached may hold solves
                // it cut short: it is dropped, so a level's values never
                // depend on when it was interrupted.
                if limits.stop.load(Ordering::Relaxed) || Instant::now() >= deadline {
                    return None;
                }
                Some((theirs, out))
            })
            .collect::<Vec<Option<(crate::Rack, Vec<(usize, Outcome)>)>>>());
        // The wave runs beside this thread, which reports the last completed
        // worlds on the interval: a long wave never delays progress, and the
        // allocation is the same as without it.
        // New worlds' leaves, drawn as the workers will draw them, are
        // scored beside the wave and settled at its end.
        let fresh: Vec<_> = match (settings.weigher, settings.sampler) {
            (Some(_), Some(sampler)) => (book.worlds.len() as u64..high.max(book.worlds.len() as u64))
                .map(|w| sampler(offset + w, &mut Rng::new(mix(salt ^ w.wrapping_mul(0xd1342543de82ef95))))
                    .expect("a weighted sampler draws every world"))
                .collect(),
            _ => Vec::new(),
        };
        let mut run_scoped = || std::thread::scope(|scope| {
            let (done, finished) = std::sync::mpsc::channel::<()>();
            let wave = scope.spawn(move || {
                let r = run_wave();
                let _ = done.send(());
                r
            });
            // Woken by the wave's end, or by the next report's time.
            while let Err(std::sync::mpsc::RecvTimeoutError::Timeout) =
                finished.recv_timeout(settings.interval.saturating_sub(last_report.elapsed()))
            {
                last_report = Instant::now();
                report(&progress(&shown, &arms, &book, work));
            }
            wave.join().unwrap_or_else(|p| std::panic::resume_unwind(p))
        });
        let results = match settings.weigher {
            Some(weigher) if !fresh.is_empty() => {
                // No clock on the weights: every fresh world enters the
                // book, whatever its wave kept.
                let (results, log_w) = weigher.overlap(&fresh, None, run_scoped);
                book.add(&fresh, &log_w.expect("weights without a clock"));
                weigher.cap(&mut book.worlds);
                results
            }
            _ => run_scoped(),
        };
        // Keep each arm's contiguous completed prefix only.
        let mut open = vec![true; arms.len()];
        for (offset, world) in results.into_iter().enumerate() {
            let w = low + offset as u64;
            match world {
                Some((theirs, rows)) => {
                    for (i, o) in rows {
                        if open[i] && arms[i].n() == w {
                            arms[i].values.push((o.mp as f32, o.spread as f32));
                            arms[i].endgames += u64::from(o.endgame);
                            arms[i].proved += u64::from(o.proved);
                            arms[i].stats.add(&o.trace, &theirs);
                            work += 1;
                        }
                    }
                }
                None => {
                    for (i, t) in targets.iter().enumerate() {
                        if w >= have[i] && w < *t {
                            open[i] = false;
                        }
                    }
                }
            }
        }
        // The leader grows by an eighth a wave, up to a cap that falls as
        // rollouts get longer. A pure function of the worlds done, so the
        // allocation never depends on timing or the thread count.
        let wave_cap = match rules[level] {
            Rule::Plies(_) => 4096u64,
            Rule::Exact(c) => 1024u64 >> (c.max(1).ilog2() / 3).min(6),
        };
        wave = (arms[ranking(&arms, weights(&book))[0]].n() / 8).clamp(SCOUT, wave_cap.max(SCOUT));
        if last_report.elapsed() >= settings.interval {
            last_report = Instant::now();
            report(&progress(&shown, &arms, &book, work));
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn make_report(
    phase: Phase,
    level: usize,
    rule: Rule,
    candidates: &[Candidate],
    view: &View,
    arms: &[Arm],
    w: Weights,
    work: u64,
    start: Instant,
    stop: Option<&'static str>,
    keep: bool,
) -> Report {
    let order = ranking(arms, w);
    let lead = &arms[order[0]];
    let now = f64::from(view.scores[0] - view.scores[1]);
    let lines = order
        .iter()
        .map(|&i| {
            let c = &candidates[i];
            let arm = &arms[i];
            let (k, win, wv) = moments_w(arm.values.iter().map(|v| f64::from(v.0)), w);
            let (_, spread, sv) = moments_w(arm.values.iter().map(|v| f64::from(v.1)), w);
            let n = arm.n();
            // A move no world has valued yet: `worlds` 0 marks it, and it
            // shows its static fallback, a spread gain of its static equity
            // and an even chance, never a mean of nothing.
            let (win, spread) = if n == 0 { (0.5, now + f64::from(c.prior)) } else { (win, spread) };
            let gap_se = if i == order[0] {
                0.
            } else {
                let (k, _, var) = paired(lead, arm, w);
                (var / k.max(1) as f64).sqrt()
            };
            Line {
                action: c.action,
                score: c.score,
                leave: leave_of(&view.rack, c.action),
                equity: c.prior,
                worlds: n,
                win,
                win_se: (wv / k.max(1) as f64).sqrt(),
                gap_se,
                spread,
                spread_se: (sv / k.max(1) as f64).sqrt(),
                endgames: arm.endgames,
                proved: arm.proved,
                exact: false,
                depth: 0,
                pv: Vec::new(),
                plies: arm.stats.stats(),
            }
        })
        .collect();
    // The final report keeps the summaries the `result` queries read.
    let summary = stop.filter(|_| keep).map(|_| {
        std::sync::Arc::new(Summary {
            arms: candidates.iter().zip(arms).map(|(c, a)| (c.action, a.stats.clone())).collect(),
            leader: order[0],
        })
    });
    Report {
        phase,
        level,
        plies: if let Rule::Plies(p) = rule { p } else { 0 },
        node_cap: if let Rule::Exact(c) = rule { c } else { 0 },
        lines,
        work,
        nodes: 0,
        elapsed: start.elapsed(),
        done: false,
        complete_field: false,
        stop,
        rack_approximate: false,
        belief_impossible: false,
        summary,
    }
}

/// The node cap of an endgame's first round; each round raises it fourfold.
pub const FIRST_ENDGAME_CAP: u64 = 1_000;

/// Empty bag: solve each root move's child position, raising the node cap
/// fourfold a round, until every move is exact or the limits end it. Rounds
/// are bounded by nodes alone, so a fixed number of rounds gives the same
/// values on any machine; a solve cut short by `stop` or the time limit is
/// dropped, and a line keeps its deepest completed search.
#[allow(clippy::too_many_arguments)]
fn endgame_run(
    kwg: &Kwg,
    view: &View,
    settings: &Settings,
    limits: &Limits,
    candidates: &[Candidate],
    workers: &rayon::ThreadPool,
    start: Instant,
    report: &mut impl FnMut(&Report),
) -> Report {
    let mut lines: Vec<Line> = candidates
        .iter()
        .map(|c| Line {
            action: c.action,
            score: c.score,
            leave: leave_of(&view.rack, c.action),
            equity: c.prior,
            worlds: 0,
            // Unvalued until a round solves it: the static fallback.
            win: 0.5,
            win_se: 0.,
            gap_se: 0.,
            spread: f64::from(view.scores[0] - view.scores[1]) + f64::from(c.prior),
            spread_se: 0.,
            endgames: 0,
            proved: 0,
            exact: false,
            depth: 0,
            pv: Vec::new(),
            plies: Vec::new(),
        })
        .collect();
    let mut cap = FIRST_ENDGAME_CAP;
    // The cap of the last round every line finished, and rounds finished.
    let mut done_cap = 0u64;
    let mut rounds = 0usize;
    let mut work = 0u64;
    let mut last_report = start;
    let mut nodes = 0u64;
    let finish = |lines: &[Line], rounds: usize, done_cap: u64, work: u64, nodes: u64, stop: Option<&'static str>| {
        let mut lines = lines.to_vec();
        // Valued lines first; a line no round has valued yet keeps its
        // static order below them, never mixed with solved spreads.
        lines.sort_by(|a, b| {
            (b.worlds > 0)
                .cmp(&(a.worlds > 0))
                .then(if a.worlds > 0 { b.spread.total_cmp(&a.spread) } else { std::cmp::Ordering::Equal })
                .then(b.equity.total_cmp(&a.equity))
        });
        let done = lines.iter().all(|l| l.exact);
        Report {
            phase: Phase::Endgame,
            level: rounds,
            plies: lines.iter().map(|l| l.depth).max().unwrap_or(0),
            node_cap: done_cap,
            lines,
            work,
            nodes,
            elapsed: start.elapsed(),
            done,
            complete_field: false,
            stop: if done && stop.is_none() { Some("exact") } else { stop },
            rack_approximate: false,
            belief_impossible: false,
            summary: None,
        }
    };
    loop {
        if let Some(reason) = limits.reason(0) {
            let r = finish(&lines, rounds, done_cap, work, nodes, Some(reason));
            report(&r);
            return r;
        }
        if lines.iter().all(|l| l.exact) {
            let r = finish(&lines, rounds, done_cap, work, nodes, None);
            report(&r);
            return r;
        }
        if settings.max_level.is_some_and(|m| rounds > m) {
            let r = finish(&lines, rounds, done_cap, work, nodes, Some("depth"));
            report(&r);
            return r;
        }
        let deadline = limits.until.unwrap_or_else(|| Instant::now() + Duration::from_secs(365 * 86_400));
        let snapshot = &lines;
        let run_round = || workers.install(|| snapshot
            .par_iter()
            .map(|l| {
                if l.exact || limits.stop.load(Ordering::Relaxed) || Instant::now() >= deadline {
                    return None;
                }
                Some(child_value(kwg, view, l.action, l.score, deadline, cap, limits.stop))
            })
            .collect::<Vec<Option<(f64, bool, Vec<(Action, i32)>, u64, usize)>>>());
        // As in the sampled run: the last completed round is reported on the
        // interval while this one runs.
        let solved = std::thread::scope(|scope| {
            let (done, finished) = std::sync::mpsc::channel::<()>();
            let round = scope.spawn(move || {
                let r = run_round();
                let _ = done.send(());
                r
            });
            while let Err(std::sync::mpsc::RecvTimeoutError::Timeout) =
                finished.recv_timeout(settings.interval.saturating_sub(last_report.elapsed()))
            {
                last_report = Instant::now();
                let mut r = finish(snapshot, rounds, done_cap, work, nodes, None);
                r.stop = None;
                report(&r);
            }
            round.join().unwrap_or_else(|p| std::panic::resume_unwind(p))
        });
        // Solves running when the stop or the time limit came may have been
        // cut short by it rather than by the cap: only exact ones count.
        let interrupted = limits.stop.load(Ordering::Relaxed) || Instant::now() >= deadline;
        let mut finished = true;
        for (l, s) in lines.iter_mut().zip(solved) {
            if l.exact {
                continue;
            }
            let Some((spread, exact, pv, searched, depth)) = s else {
                finished = false;
                continue;
            };
            nodes += searched;
            if interrupted && !exact {
                finished = false;
                continue;
            }
            work += 1;
            // A search that finished no ply has no value; a shallower one
            // than this line already has adds nothing.
            if !exact && (depth == 0 || depth < l.depth) {
                continue;
            }
            l.spread = spread;
            l.exact = exact;
            l.depth = depth;
            l.win = if spread > 0. { 1. } else if spread < 0. { 0. } else { 0.5 };
            l.endgames = 1;
            l.proved = u64::from(exact);
            l.worlds = 1;
            l.pv = pv;
        }
        if finished {
            done_cap = cap;
            rounds += 1;
            cap = cap.saturating_mul(4);
        }
        if last_report.elapsed() >= settings.interval {
            last_report = Instant::now();
            // A progress report never names a stop: only the final one does.
            let mut r = finish(&lines, rounds, done_cap, work, nodes, None);
            r.stop = None;
            report(&r);
        }
    }
}

/// Final spread for the root mover after `action`, whether it is exact, and
/// the solved reply line.
fn child_value(
    kwg: &Kwg,
    view: &View,
    action: Action,
    score: i32,
    deadline: Instant,
    cap: u64,
    stop: &AtomicBool,
) -> (f64, bool, Vec<(Action, i32)>, u64, usize) {
    let leave = leave_of(&view.rack, action);
    let mut board = view.board;
    if let Action::Place(slots) = action {
        board = crate::lanes::apply_place(&board, &slots);
    }
    let mine = view.scores[0] + score;
    let theirs = view.scores[1];
    if count(&leave) == 0 {
        let held = points(&view.unseen);
        return (f64::from(mine + held - (theirs - held)), true, Vec::new(), 0, 0);
    }
    let scoreless = if score == 0 { view.scoreless + 1 } else { 0 };
    if scoreless >= 6 {
        return (
            f64::from((mine - points(&leave)) - (theirs - points(&view.unseen))),
            true,
            Vec::new(),
            0,
            0,
        );
    }
    let child = View {
        board,
        rack: view.unseen,
        unseen: leave,
        opponent_rack_size: count(&leave),
        scores: [theirs, mine],
        scoreless,
        last: None,
    };
    let solved = endgame::solve_capped_cancellable(kwg, &child, deadline, cap, stop);
    (f64::from(-solved.spread), solved.solved, solved.pv, solved.nodes, solved.depth)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_frozen_book_keeps_its_weights_when_every_one_is_one() {
        use crate::belief::snis::{Likelihood, TracedLeave, Weigher, WorldBook, pool};
        // A last move no rack could have played: every leave's Psi is 0,
        // so every log weight is -inf, tempering ends at gamma 0, and the
        // posterior freezes there with a recorded log weight of 0.
        let world = |i: u8| {
            let mut l = [0u8; 27];
            l[usize::from(i % 27)] = i / 27 + 1;
            TracedLeave { rack: l, leave: l, log_ratio: 0., scored: true }
        };
        let mut root = WorldBook::default();
        root.record(&(0..64).map(world).collect::<Vec<_>>(), &[f64::NEG_INFINITY; 64]);
        root.settle();
        assert_eq!(root.gamma(), 0., "tempering kept a positive gamma");
        let frozen = std::sync::OnceLock::new();
        frozen.set(root.freeze()).unwrap();
        let p = frozen.get().unwrap();
        assert_eq!(p.log_w, 0.);
        // A deeper level continues the posterior: every world weighs one.
        let weigher = Weigher { likelihood: Likelihood::given(|_| f64::NEG_INFINITY), pool: pool(1), frozen: &frozen, barrier: Default::default() };
        let mut book = Book::new(Some(&weigher));
        let later: Vec<TracedLeave> = (0..8).map(|i| TracedLeave { scored: false, ..world(i) }).collect();
        book.add(&later, &[p.log_w; 8]);
        assert!(book.worlds.unit() && book.worlds.frozen());
        assert!(weights(&book).is_some(), "the frozen book dropped its weights, and with them its SE floor");
    }

    fn data() -> Option<(Kwg, Klv)> {
        let kwg = std::env::var("CRAB_KWG").ok()?;
        let klv = std::env::var("CRAB_KLV").ok()?;
        Some((
            Kwg::from_bytes(&std::fs::read(kwg).ok()?).ok()?,
            Klv::from_bytes(&std::fs::read(klv).ok()?).ok()?,
        ))
    }

    /// The search42 game 0 position before turn 7 (bag 56), from the CGP.
    fn midgame() -> View {
        view_of("15/15/15/15/15/15/6FEU1G4/5TATTlED3/6Q3R4/6I3U4/2INJERA2NO3/2TOONS3DE3/15/15/15", "AENRTVY", [63, 156])
    }

    /// Board rows and the mover's rack, the opponent holding the rest.
    fn view_of(rows: &str, tiles: &str, scores: [i32; 2]) -> View {
        let mut board = [0u8; 225];
        for (r, row) in rows.split('/').enumerate() {
            let (mut c, mut gap) = (0, 0);
            for b in row.bytes() {
                if b.is_ascii_digit() {
                    gap = gap * 10 + usize::from(b - b'0');
                    continue;
                }
                c += std::mem::take(&mut gap);
                board[r * 15 + c] = if b.is_ascii_uppercase() { b - b'A' + 1 } else { (b - b'a' + 1) | 0x80 };
                c += 1;
            }
        }
        let mut rack = [0u8; 27];
        for b in tiles.bytes() {
            rack[if b == b'?' { 26 } else { usize::from(b - b'A') }] += 1;
        }
        let mut unseen = crate::referee::DISTRIBUTION;
        for &t in board.iter().filter(|&&t| t != 0) {
            unseen[if t & 0x80 != 0 { 26 } else { usize::from(t) - 1 }] -= 1;
        }
        for (u, r) in unseen.iter_mut().zip(rack) {
            *u -= r;
        }
        let opponent_rack_size = count(&unseen).min(7);
        View { board, rack, unseen, opponent_rack_size, scores, scoreless: 0, last: None }
    }

    /// search42 game 0 before turn 23: the bag is empty.
    fn endgame_view() -> View {
        view_of("5PLEWS4C/9CHINTZ/3WEBBIER4A/9I1G2R/9M1E3/7MOP1O3/6FEU1GI3/5TATTlED3/6Q2AR1A2/2V2YIN1XU1UH1/F1INJERA2NORIA/A1TOONS3DEETS/D1A1E7I1K/GULLY9O/E13I", "DELNORS", [327, 362])
    }

    #[test]
    #[ignore = "requires CRAB_KWG and CRAB_KLV"]
    fn a_depth_limited_endgame_ends_with_a_reason_and_the_cap_it_finished() {
        let Some((kwg, klv)) = data() else { return };
        let stop = AtomicBool::new(false);
        let settings = Settings { width: usize::MAX, max_level: Some(0), threads: 2, ..Settings::default() };
        let limits = Limits { stop: &stop, until: None, leader_worlds: None, threshold_z: None };
        let mut last = None;
        let r = analyze(&kwg, &klv, &endgame_view(), &settings, &limits, |r| last = Some(r.stop));
        assert_eq!(last, Some(r.stop));
        assert!(matches!(r.stop, Some("depth" | "exact")), "{:?}", r.stop);
        assert_eq!((r.level, r.node_cap), (1, FIRST_ENDGAME_CAP));
        assert!(r.complete_field);
        assert!(r.lines.len() > 64, "every legal move: {}", r.lines.len());
        // Valued lines come before unvalued ones.
        let first_unvalued = r.lines.iter().position(|l| l.worlds == 0).unwrap_or(r.lines.len());
        assert!(r.lines[first_unvalued..].iter().all(|l| l.worlds == 0));
    }

    #[test]
    #[ignore = "requires CRAB_KWG and CRAB_KLV"]
    fn iterations_are_a_hard_limit_and_plies_are_real() {
        let Some((kwg, klv)) = data() else { return };
        let stop = AtomicBool::new(false);
        let view = midgame();
        for n in [1u64, 5, 100] {
            let settings = Settings { width: 8, threads: 2, ..Settings::default() };
            let limits = Limits { stop: &stop, until: None, leader_worlds: Some(n), threshold_z: None };
            let r = analyze(&kwg, &klv, &view, &settings, &limits, |_| {});
            assert_eq!(r.stop, Some("worlds"));
            assert_eq!(r.lines[0].worlds, n);
            assert!(r.lines.iter().all(|l| l.worlds <= n));
        }
        let settings = Settings { width: 8, threads: 2, plies: Some(2), ..Settings::default() };
        let limits = Limits { stop: &stop, until: None, leader_worlds: Some(32), threshold_z: None };
        let r = analyze(&kwg, &klv, &view, &settings, &limits, |_| {});
        assert_eq!(r.plies, 3, "two replies after the root move");
    }

    #[test]
    #[ignore = "requires CRAB_KWG and CRAB_KLV"]
    fn a_width_equal_to_the_legal_count_is_a_complete_field() {
        // Width 12 with exactly 12 legal moves.
        let Some((kwg, klv)) = data() else { return };
        let view = endgame_view();
        let legal = shortlist(&kwg, &klv, &view, usize::MAX >> 1).len();
        let stop = AtomicBool::new(false);
        let limits = Limits { stop: &stop, until: None, leader_worlds: None, threshold_z: None };
        for (width, whole) in [(legal - 1, false), (legal, true), (legal + 1, true)] {
            let settings = Settings { width, max_level: Some(0), threads: 2, ..Settings::default() };
            let r = analyze(&kwg, &klv, &view, &settings, &limits, |_| {});
            assert_eq!(r.lines.len(), width.min(legal));
            assert_eq!(r.complete_field, whole, "width {width} of {legal}");
        }
    }

    /// search42 game 0 before turn 22: bag 1 after the opponent's rack.
    fn pre_endgame() -> View {
        view_of("5PLEWS4C/9CHINTZ/9R4A/9I1G2R/9M1E3/7MOP1O3/6FEU1GI3/5TATTlED3/6Q2AR1A2/2V2YIN1XU1UH1/F1INJERA2NORIA/A1TOONS3DEETS/D1A1E7I1K/GULLY9O/E13I", "BBEEIOW", [344, 327])
    }

    /// A weighted analysis deepens through three levels (bags 8 to 30 have
    /// more than one; six plies rarely reach their endgames). The posterior
    /// freezes once, at level 0, and every deeper level continues it
    /// without a second freeze (which would panic).
    #[test]
    #[ignore = "requires CRAB_KWG and CRAB_KLV"]
    fn a_weighted_analysis_deepens_through_three_levels_on_one_freeze() {
        crate::belief::multiset::install_from_env();
        use crate::{Seat, belief::{RackBelief, RootBelief}, referee::Referee};
        let Some((kwg, klv)) = data() else { return };
        // The first root over a few games at bags 15 to 30 whose last move
        // kept four tiles or more: enough distinct leaves for the cap.
        let (view, belief) = (61..200u64).find_map(|seed| {
            let mut game = Referee::new(seed);
            for ply in 0..40 {
                let obs = game.observation(if ply % 2 == 0 { Seat::First } else { Seat::Second });
                if obs.public.terminal || obs.bag_size < 15 { return None }
                let view = View::of(&obs);
                if obs.bag_size <= 30 && view.last.as_ref().is_some_and(|l| l.draws() <= 3)
                    && let Some(b) = RootBelief::prepare(&kwg, &klv, &view, RackBelief::BayesianSnis(3.), 5,
                        Instant::now() + Duration::from_secs(600)) {
                    return Some((view, b));
                }
                let top = shortlist(&kwg, &klv, &view, 1).remove(0);
                game.play(top.action.try_into().unwrap(), |w| kwg.contains_word(w)).ok()?;
            }
            None
        }).expect("a root at bags 15 to 30");
        let weigher = belief.weigher(&kwg, &klv, 2).unwrap();
        let sampler = |w: u64, rng: &mut Rng| Some(belief.sample_world(w, rng));
        let best = shortlist(&kwg, &klv, &view, 1)[0].clone();
        let settings = Settings { moves: vec![(best.action, best.score)], threads: 6, max_level: Some(2),
            interval: Duration::from_secs(3600), sampler: Some(&sampler), weigher: Some(&weigher), ..Settings::default() };
        let stop = AtomicBool::new(false);
        let limits = Limits { stop: &stop, until: None, leader_worlds: Some(1500), threshold_z: None };
        let r = analyze(&kwg, &klv, &view, &settings, &limits, |_| {});
        assert_eq!(r.level, 2, "three levels");
        let p = weigher.frozen.get().expect("level 0 reaches the score cap");
        assert!(p.from <= 1500 && p.leaf_ess >= 1., "froze at {} with leaf ESS {}", p.from, p.leaf_ess);
        // Deeper levels drew only frozen particles: no leave scored after the freeze.
        assert_eq!(weigher.likelihood.cached(), p.scored, "the likelihood cache grew after the freeze");
        assert!(r.lines[0].win_se > 0. && r.lines[0].win.is_finite());
    }

    #[test]
    #[ignore = "requires CRAB_KWG and CRAB_KLV"]
    fn a_single_move_deepens_and_iterations_count_the_current_level() {
        let Some((kwg, klv)) = data() else { return };
        let stop = AtomicBool::new(false);
        let view = pre_endgame();
        let best = shortlist(&kwg, &klv, &view, 1)[0].clone();
        // Level 1 at most: a lone move resolves at every level, and the
        // deepest solves take seconds each.
        let settings = Settings { moves: vec![(best.action, best.score)], threads: 6, max_level: Some(1), interval: Duration::from_secs(3600), ..Settings::default() };
        // Level 0 passes 1,024 worlds on a wave short of the limit and
        // deepens; level 1 then runs to the limit afresh.
        let limits = Limits { stop: &stop, until: None, leader_worlds: Some(2000), threshold_z: None };
        let r = analyze(&kwg, &klv, &view, &settings, &limits, |_| {});
        assert_eq!(r.stop, Some("worlds"));
        assert_eq!(r.level, 1, "a lone move deepens once it has 1,024 worlds");
        assert_eq!(r.lines[0].worlds, 2000, "the limit counts the level shown");
        assert!(r.work >= 1024 + 2000, "{}", r.work);
    }

    #[test]
    #[ignore = "requires CRAB_KWG and CRAB_KLV"]
    fn an_unvalued_move_shows_its_static_fallback_and_progress_keeps_time() {
        let Some((kwg, klv)) = data() else { return };
        let stopped = AtomicBool::new(true);
        let now = |v: &View| f64::from(v.scores[0] - v.scores[1]);
        for view in [midgame(), endgame_view()] {
            let settings = Settings { width: 8, threads: 2, ..Settings::default() };
            let limits = Limits { stop: &stopped, until: None, leader_worlds: None, threshold_z: None };
            let r = analyze(&kwg, &klv, &view, &settings, &limits, |_| {});
            assert_eq!(r.stop, Some("stop"));
            for l in &r.lines {
                assert_eq!(l.worlds, 0);
                assert_eq!((l.win, l.spread - now(&view)), (0.5, f64::from(l.equity)), "{l:?}");
            }
        }
        // Rounds of a large endgame outlast the interval; reports still
        // come on it.
        let stop = AtomicBool::new(false);
        let settings = Settings { width: usize::MAX, threads: 2, interval: Duration::from_millis(50), ..Settings::default() };
        let start = Instant::now();
        let limits = Limits { stop: &stop, until: Some(start + Duration::from_millis(1500)), leader_worlds: None, threshold_z: None };
        let mut at = vec![Duration::ZERO];
        analyze(&kwg, &klv, &endgame_view(), &settings, &limits, |_| at.push(start.elapsed()));
        let gap = at.windows(2).map(|w| w[1] - w[0]).max().unwrap();
        assert!(gap < Duration::from_millis(400), "largest gap between reports {gap:?} over {} reports", at.len());
    }

    #[test]
    #[ignore = "requires CRAB_KWG and CRAB_KLV"]
    fn worlds_and_values_do_not_depend_on_threads_and_no_move_starves() {
        let Some((kwg, klv)) = data() else { return };
        let view = midgame();
        let stop = AtomicBool::new(false);
        let run = |threads| {
            let settings = Settings { threads, width: 16, interval: Duration::from_secs(3600), ..Settings::default() };
            let limits = Limits { stop: &stop, until: None, leader_worlds: Some(2048), threshold_z: None };
            analyze(&kwg, &klv, &view, &settings, &limits, |_| {})
        };
        let (a, b) = (run(1), run(6));
        assert_eq!(a.lines.len(), 16);
        for (x, y) in a.lines.iter().zip(&b.lines) {
            assert_eq!((x.action, x.worlds), (y.action, y.worlds));
            assert_eq!(x.win.to_bits(), y.win.to_bits());
        }
        // Every move keeps getting worlds: at least a thirty-second of the leader's.
        let lead = a.lines[0].worlds;
        assert!(a.lines.iter().all(|l| l.worlds * 32 >= lead), "{:?}", a.lines.iter().map(|l| l.worlds).collect::<Vec<_>>());
    }
}
