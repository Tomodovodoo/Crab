//! The pre-endgame: one to four tiles in the bag.
//!
//! # What a move is worth
//!
//! A player to move with tiles in the bag knows the board, their own rack and
//! the pool of tiles they cannot see. They play the one move that is worth
//! most over every physical split of that pool into the other rack and the
//! ordered bag, all equally likely: win 1, draw 1/2. The opponent therefore
//! answers with one reply per rack, whatever is left in the bag, and does not
//! know what we kept; our own later turns follow the same rule. Replies of
//! equal worth go to the higher static rank. An empty bag is played out
//! perfectly. A root move is worth its average over the opponent's possible
//! racks, weighted by the caller's [`RackWeights`].
//!
//! # How it is found
//!
//! Every legal move is an [`Arm`] with one [`Cell`] per opponent rack. The
//! passes of [`steps`] price cells at rising effort ([`LEVELS`]): first with
//! static moves to one past the empty bag and a curve fitted to solved
//! endings, then with searched replies and empty-bag solves under growing
//! node caps, and at the last levels with every reply and no cap. A pass takes the moves that could still be best,
//! judged by estimate plus an allowance for what has not been looked at, so
//! a move falls behind but is never dropped, except by proof: a cell also
//! carries bounds, kept apart from its estimate, and a move whose upper bound
//! does not exceed another's lower bound is done. When every contender is
//! proved lost, the rest of the field takes their place. Passes that work on
//! the bounds alone stand between the others: [`prune`].
//!
//! # Fixed work
//!
//! A cell, a reply and a solve are functions of the position and the level
//! only. Which cells are priced depends on answers merged in a fixed order at
//! a fixed distance behind the work ([`WINDOW`]). So a run of n passes gives
//! the same report on any number of threads.
use super::{
    Rng, View, clock::Deadline, count, crew::{Ahead, Crew, Desk, discard},
    endgame::v2::{self, BLANKS, Mark, Plate, Play, Pool, Position, Rows, Speller, fast},
    even, published,
};
use crate::{
    Rack,
    belief::late::RackWeights,
    klv::Klv,
    movegen::{Action, Kwg, Prepared},
};
use std::{
    collections::HashMap,
    sync::{
        Arc,
        atomic::{AtomicBool, AtomicU64, Ordering::Relaxed},
    },
    time::{Duration, Instant},
};

mod prune;
mod lanes;
pub(in crate::player) mod state;
use state::{Finder, Ground, MOST, Stand, Statics, Tables, Tiles, name, orders, pack, unpack};

/// The bags this search takes.
pub const BAGS: std::ops::RangeInclusive<usize> = 1..=4;

pub struct Settings<'a> {
    pub threads: usize,
    /// None: until the best move is proved, `stop`, or the last pass.
    pub deadline: Option<Deadline>,
    /// Fixed work: stop after this many passes.
    pub passes: Option<usize>,
    /// Ends the search as the deadline does.
    pub stop: Option<&'a AtomicBool>,
    /// The opponent's possible racks. None: every physical draw counts once.
    pub racks: Option<&'a RackWeights>,
    /// The moves to compare. Empty: every legal move.
    pub only: Vec<Action>,
    /// Fill [`Line::draws`].
    pub draws: bool,
    /// Report inside a pass too, so often: one at the last levels can take
    /// minutes.
    pub news: Option<Duration>,
}

impl Default for Settings<'_> {
    fn default() -> Self {
        Self { threads: 1, deadline: None, passes: None, stop: None, racks: None, only: Vec::new(), draws: false, news: None }
    }
}

/// What the search knows, after a pass or at its end.
#[derive(Clone, Debug)]
pub struct Report {
    /// The move to play first, then the others by estimate.
    pub lines: Vec<Line>,
    /// No legal move (of those compared) is worth more than the first line's.
    /// Under a belief that is not uniform this speaks for the belief.
    pub proved: bool,
    /// Passes finished.
    pub passes: usize,
    /// The search ended by itself, not on a deadline or a stop.
    pub finished: bool,
    /// Lines judged after static moves, empty-bag solves and their nodes.
    pub playouts: u64,
    pub solves: u64,
    pub nodes: u64,
    pub elapsed: Duration,
}

impl Report {
    pub fn best(&self) -> &Line {
        &self.lines[0]
    }

    /// The search did all it can, every other move is proved lost, and the
    /// best one is neither proved lost nor proved to save anything.
    pub fn unsettled(&self) -> bool {
        let [lo, hi] = self.best().bounds;
        self.finished && !self.proved && lo == 0. && hi > 0. && self.lines[1..].iter().all(|l| l.bounds[1] == 0.)
    }
}

#[derive(Clone, Debug)]
pub struct Line {
    pub action: Action,
    pub score: i32,
    /// Estimated match points, 0 to 1, and its proved bounds.
    pub win: f64,
    pub bounds: [f64; 2],
    /// Mean final spread of the lines priced.
    pub spread: f64,
    /// Share of the opponent's racks priced, by weight.
    pub priced: f64,
    /// Lowest level among them: an index into the search's levels, the last
    /// when every one is exact.
    pub level: usize,
    pub draws: Vec<Draw>,
}

impl Line {
    pub fn exact(&self) -> bool {
        self.bounds[0] == self.bounds[1]
    }
}

/// The unseen tiles in one order, and the result.
#[derive(Clone, Debug)]
pub struct Draw {
    /// In the order they are drawn. The first [`Draw::ours`] go to the mover,
    /// in any order.
    pub tiles: Vec<u8>,
    pub ours: usize,
    /// How many orderings of the physical tiles this stands for.
    pub count: u64,
    /// The mover's result: 0 loss, 1 draw, 2 win.
    pub outcome: u8,
    pub proved: bool,
}

/// How hard one level looks.
#[derive(Clone, Copy)]
struct Effort {
    /// Replies considered, from the static order.
    replies: usize,
    /// How many of them are priced with solves, after the rest were played
    /// out. 0: the best played-out reply stands.
    solved: usize,
    /// The most splits of the unseen pool a reply is averaged over.
    splits: usize,
    /// Node cap of an empty-bag solve. 0: one static move and the curve.
    cap: u64,
    /// The static spreads (the mover's) worth a solve; outside them static
    /// play is right nearly always.
    window: [i32; 2],
    /// The level of the next decision down the line.
    next: usize,
}

const ALL: usize = usize::MAX;
const WIDE: [i32; 2] = [i32::MIN, i32::MAX];
const LEVELS: [Effort; 8] = [
    Effort { replies: 1, solved: 0, splits: 0, cap: 0, window: WIDE, next: 0 },
    Effort { replies: 8, solved: 0, splits: 12, cap: 0, window: WIDE, next: 0 },
    Effort { replies: 16, solved: 3, splits: 36, cap: 1_000, window: [-45, 12], next: 1 },
    Effort { replies: 32, solved: 6, splits: 120, cap: 4_000, window: [-70, 20], next: 2 },
    Effort { replies: 64, solved: 16, splits: ALL, cap: 32_000, window: WIDE, next: 3 },
    Effort { replies: ALL, solved: ALL, splits: ALL, cap: 256_000, window: WIDE, next: 5 },
    Effort { replies: ALL, solved: ALL, splits: ALL, cap: 4_000_000, window: WIDE, next: 6 },
    Effort { replies: ALL, solved: ALL, splits: ALL, cap: u64::MAX, window: WIDE, next: 7 },
];
/// The level of a cell nothing can change.
const EXACT: usize = LEVELS.len();

/// How often the player to move at an empty bag wins after a solve that ran
/// out of nodes, from the static spread and the spread of its last full
/// iteration. One fit for every node cap: at the same two spreads the solves
/// still open after 1,000, 4,000 and 32,000 nodes are won equally often. It
/// hangs on what the solver leaves open, so whoever changes that runs the
/// test `open_solves` and fits it again.
fn still_open(played: i32, estimate: i32) -> f64 {
    let bend = |x: i32, width: f64| (f64::from(x) / width).tanh();
    1. / (1. + (1.13 - 2.06 * bend(played, 20.) - 3.66 * bend(estimate, 45.)).exp())
}

/// One step of the search.
#[derive(Clone, Copy, Debug)]
enum Step {
    /// Prices the likeliest best moves: (level, moves, opponent racks). A few
    /// leaders are looked at harder before the field widens, and part of the
    /// racks before all of them: with four tiles in the bag there are 330.
    Price((usize, usize, usize)),
    /// The bounds that take no search: see [`prune`].
    Losses,
    /// Looks for a move that wins against every rack.
    Sweep(usize),
    /// Bounds only, under one level's caps.
    Prove(usize),
}

/// With one or two tiles in the bag a proof is in reach of a turn, so it
/// starts as soon as the field is ranked. With more it follows the prices,
/// which choose the move of a short turn.
fn steps(bag: usize) -> Vec<Step> {
    use Step::{Losses, Price, Prove, Sweep};
    let few = [
        Price((0, 48, 8)),
        Price((0, 12, 32)),
        Losses,
        Sweep(3),
        Price((0, ALL, 4)),
        Price((0, 64, ALL)),
        Price((1, 24, ALL)),
        Prove(2),
        Prove(3),
        Price((2, 12, ALL)),
        Prove(4),
        Price((3, 6, ALL)),
        Prove(5),
        Price((4, 6, ALL)),
    ];
    let many = [
        Price((0, 48, 8)),
        Price((0, 12, 32)),
        Price((1, 6, 8)),
        Losses,
        Price((0, ALL, 8)),
        Price((0, 64, 32)),
        Sweep(3),
        Price((1, 16, 48)),
        Price((0, 32, ALL)),
        Price((1, 24, 120)),
        Price((2, 6, 48)),
        Price((2, 12, 120)),
        Price((1, 24, ALL)),
        Price((3, 6, 120)),
        Price((2, 12, ALL)),
        Price((3, 6, ALL)),
        Price((1, 96, ALL)),
        Price((3, 16, ALL)),
        Price((4, 6, ALL)),
        Prove(2),
        Prove(3),
        Prove(4),
        Prove(5),
    ];
    let start: &[Step] = if bag <= 2 { &few } else { &many };
    [start, &[Prove(6), Prove(7), Price((7, ALL, ALL))]].concat()
}

/// How much of p(1 - p) a level flatters a move that leaves tiles in the bag:
/// the weaker the replies, the better such a move looks. Read off the falls
/// of the leading estimate from pass to pass over 40 recorded turns. A move
/// that empties the bag needs none: the curve is fitted to its result.
const FLATTERY: [f64; LEVELS.len()] = [0.8, 0.5, 0.15, 0.05, 0.02, 0., 0., 0.];

/// A task is issued once every task this many places before it is merged.
/// Wide enough that 24 threads never wait for the order, and the same for
/// every thread count.
const WINDOW: usize = 72;

fn factorial(n: usize) -> i64 {
    (1..=n as i64).product()
}

fn choose(n: usize, k: usize) -> i64 {
    (0..k as i64).fold(1, |v, i| v * (n as i64 - i) / (i + 1))
}

fn takes(action: Action) -> usize {
    match action {
        Action::Place(slots) => slots.iter().take_while(|&&s| s != 0).count(),
        _ => 0,
    }
}

/// Every multiset of `n` tiles from `pool` with its count of physical
/// subsets, in a fixed random order that favours the likelier ones: a prefix
/// is a fair sample.
fn subsets(pool: &Rack, n: usize) -> Vec<(Rack, i64)> {
    fn extend(pool: &Rack, tile: usize, left: usize, held: &mut Rack, ways: i64, out: &mut Vec<(Rack, i64)>) {
        if left == 0 {
            out.push((*held, ways));
            return;
        }
        if tile == 27 {
            return;
        }
        for k in 0..=left.min(usize::from(pool[tile])) {
            held[tile] = k as u8;
            extend(pool, tile + 1, left - k, held, ways * choose(usize::from(pool[tile]), k), out);
        }
        held[tile] = 0;
    }
    let mut out = Vec::new();
    extend(pool, 0, n, &mut [0; 27], 1, &mut out);
    shuffled(out, |&(_, ways)| ways as f64)
}

/// A weighted random order (Efraimidis and Spirakis) from a fixed seed.
fn shuffled<T>(items: Vec<T>, weight: impl Fn(&T) -> f64) -> Vec<T> {
    let mut rng = Rng::new(0x9e1b_4a65_3ab0);
    let mut keyed: Vec<_> = items
        .into_iter()
        .map(|x| {
            let u = (rng.next() >> 11) as f64 / (1u64 << 53) as f64;
            (-(1. - u).ln() / weight(&x), x)
        })
        .collect();
    keyed.sort_by(|a, b| a.0.total_cmp(&b.0));
    keyed.into_iter().map(|(_, x)| x).collect()
}

fn tiles_of(rack: &Rack) -> Vec<u8> {
    rack.iter().enumerate().flat_map(|(t, &n)| std::iter::repeat_n(t as u8, n.into())).collect()
}

fn minus(a: &Rack, b: &Rack) -> Rack {
    std::array::from_fn(|i| a[i] - b[i])
}

/// A result seen from the root mover's or a chooser's side, or a sum of them
/// times counts: certain bounds in half points, the estimate in thousandths
/// of one, and the final spread.
#[derive(Clone, Copy, Default, Debug, PartialEq)]
struct Value {
    lo: i64,
    hi: i64,
    est: i64,
    spread: i64,
}

/// Estimate units in a half point.
const PART: i64 = 1000;

impl Value {
    fn known(spread: i32) -> Self {
        let half = 1 + i64::from(spread.signum());
        Self { lo: half, hi: half, est: half * PART, spread: spread.into() }
    }
    fn open(win: f64, spread: i32) -> Self {
        Self { lo: 0, hi: 2, est: (win * (2 * PART) as f64).round() as i64, spread: spread.into() }
    }
    fn flip(self) -> Self {
        Self { lo: 2 - self.hi, hi: 2 - self.lo, est: 2 * PART - self.est, spread: -self.spread }
    }
    fn add(&mut self, v: Self, count: i64) {
        self.lo += v.lo * count;
        self.hi += v.hi * count;
        self.est += v.est * count;
        self.spread += v.spread * count;
    }
}

/// What every worker may reuse: static moves, replies by information set and
/// level, and what is known of empty-bag positions. A stored answer is the
/// one the reader would have worked out, so sharing saves time and changes
/// nothing.
struct Shared {
    statics: Statics,
    playouts: AtomicU64,
    solves: AtomicU64,
    nodes: AtomicU64,
}

impl Shared {
    fn new(statics: Statics) -> Self {
        Self { statics, playouts: AtomicU64::new(0), solves: AtomicU64::new(0), nodes: AtomicU64::new(0) }
    }
    fn tables(&self) -> &Tables {
        self.statics.tables()
    }
}

/// A chosen reply.
#[derive(Clone, Copy)]
struct Reply {
    row: (Action, i32),
    /// This is the reply the definition names, not an estimate of it.
    sure: bool,
    /// Half points the chooser is certain of, summed over every physical
    /// ordered draw from the pool.
    floor: i64,
}

impl Reply {
    const SET: u128 = 1 << 127;
    fn pack(self) -> u128 {
        debug_assert!((0..1 << 32).contains(&self.floor));
        Self::SET | pack(self.row) | (self.floor as u128) << 94 | u128::from(self.sure) << 126
    }
    fn unpack(v: u128) -> Self {
        Self { row: unpack(v), sure: v >> 126 & 1 != 0, floor: (v >> 94) as u32 as i64 }
    }
}

/// An empty-bag position, from its mover's side.
#[derive(Clone, Copy, Debug, PartialEq)]
struct End {
    /// Spread after static moves to the end, or what one of them promises.
    played: i32,
    /// The first of those moves goes out and wins.
    won: bool,
    /// How often the mover wins, in 65,535ths.
    chance: u16,
    /// The largest cap that is known to leave it open, by [`End::class`].
    open: u8,
    solved: Option<Solved>,
}

#[derive(Clone, Copy, Debug, PartialEq)]
struct Solved {
    cap: u64,
    half: Option<i64>,
    spread: i32,
}

impl End {
    fn pack(self) -> u128 {
        let low = 1 | u128::from(self.won) << 1 | u128::from(self.played as i16 as u16) << 8 | u128::from(self.chance) << 40 | u128::from(self.open) << 56;
        low | self.solved.map_or(0, |s| {
            1 << 2 | (s.half.unwrap_or(3) as u128) << 3 | u128::from(s.spread as i16 as u16) << 24 | u128::from(s.cap) << 64
        })
    }
    fn unpack(v: u128) -> Self {
        let solved = (v >> 2 & 1 != 0).then(|| Solved {
            cap: (v >> 64) as u64,
            half: Some((v >> 3 & 3) as i64).filter(|&h| h < 3),
            spread: i32::from((v >> 24) as u16 as i16),
        });
        Self { played: i32::from((v >> 8) as u16 as i16), won: v >> 1 & 1 != 0, chance: (v >> 40) as u16, open: (v >> 56) as u8, solved }
    }
    /// The size of a cap in a byte; none is 0.
    fn class(cap: u64) -> u8 {
        cap.checked_ilog2().map_or(0, |l| l as u8 + 1)
    }
    /// Proofs outlive guesses, dear ones outlive cheap ones. `v` may be half
    /// written by another thread, and then its cap can be 0.
    fn worth(v: u128) -> u32 {
        let e = Self::unpack(v);
        e.solved.map_or(0, |s| 1 + 64 * u32::from(s.half.is_some()) + s.cap.checked_ilog2().unwrap_or(0))
    }
}

struct Worker<'a> {
    kwg: &'a Kwg,
    klv: &'a Klv,
    shared: &'a Shared,
    solver: v2::Leaves<'a>,
    /// The board every line is played on and taken back from.
    ground: Ground<'a>,
    finder: Finder<'a>,
    hard: Instant,
    /// The caller's stop, which only the caller's thread may read, this
    /// search's own, and the answer given without it.
    stops: [Option<&'a AtomicBool>; 3],
    /// Questions the narrowing under way has paid for: see `prune`.
    paid: std::collections::HashSet<[u64; 2]>,
}

/// All that the threads of a search work on. Nobody waits for the last of
/// them, so it is theirs, not the caller's.
struct Job {
    kwg: Kwg,
    klv: Klv,
    view: View,
    cells: [[crate::movegen::Cell; 225]; 2],
    root: Root,
    shared: Shared,
    hard: Instant,
    halt: AtomicBool,
    /// The caller has answered without this search.
    answered: Option<Arc<AtomicBool>>,
}

impl Job {
    /// What a thread of the crew does.
    fn work(&self, desk: &Desk<Task, Answer>) {
        let mut worker = Worker::new(self, None);
        let mut done = None;
        while let Some((i, task)) = desk.next(done.take()) {
            #[cfg(test)]
            tests::dawdle(i);
            #[cfg(test)]
            super::crew::linger::at(i, &self.halt);
            if self.halt.load(Relaxed) {
                break;
            }
            done = Some((i, worker.answer(&self.root, &task)));
        }
    }
}

/// The public side of a decision, and the chooser's rack.
#[derive(Clone, Copy)]
struct Seat {
    rack: Tiles,
    scores: [i32; 2],
    scoreless: u8,
}

impl Seat {
    /// The position after `row` with the other rack and the draw order known.
    fn after(&self, row: (Action, i32), theirs: Tiles, order: &[u8]) -> Stand {
        let mut bag = [0; MOST];
        for (to, &from) in bag.iter_mut().zip(order.iter().rev()) {
            *to = from;
        }
        let mut s = Stand {
            racks: [self.rack, theirs],
            bag,
            left: order.len() as u8,
            scores: self.scores,
            turn: 0,
            scoreless: self.scoreless,
            terminal: false,
        };
        s.play(row);
        s
    }
}

impl<'a> Worker<'a> {
    fn new(job: &'a Job, stop: Option<&'a AtomicBool>) -> Self {
        let Job { kwg, klv, view, shared, .. } = job;
        let prepared = Prepared::from_cells(kwg, job.cells);
        Self {
            kwg,
            klv,
            shared,
            solver: v2::Leaves::new(kwg, &lanes::every(view)),
            ground: Ground::new(kwg, klv, &view.board, &prepared, &shared.statics),
            finder: Finder::new(klv, &shared.statics),
            hard: job.hard,
            stops: [stop, Some(&job.halt), job.answered.as_deref()],
            paid: Default::default(),
        }
    }

    fn over(&self) -> bool {
        self.stops.iter().flatten().any(|s| s.load(Relaxed)) || Instant::now() >= self.hard
    }

    /// Plays the replies of `level` until the bag is empty or the game over,
    /// then values the position at level `ends`, for seat 0. None when time
    /// ran out. The board is `s`'s on entry and on return.
    fn value(&mut self, mut s: Stand, mut level: usize, ends: usize) -> Option<Value> {
        let mut sure = true;
        let depth = self.ground.depth();
        let value = loop {
            if s.terminal {
                break Some(Value::known(s.scores[0] - s.scores[1]));
            }
            if s.left == 0 {
                break self.end(&s, ends);
            }
            let Some(reply) = self.reply(&s, level) else { break None };
            sure &= reply.sure;
            level = LEVELS[level].next;
            self.ground.push(reply.row.0);
            s.play(reply.row);
        };
        self.ground.back_to(depth);
        let mut v = value?;
        if !sure {
            (v.lo, v.hi) = (0, 2);
        }
        Some(v)
    }

    /// An empty-bag position for seat 0.
    fn end(&mut self, s: &Stand, level: usize) -> Option<Value> {
        self.ended(s, LEVELS[level].cap, LEVELS[level].window)
    }

    /// The same under a node cap, for the static spreads in `window`.
    fn ended(&mut self, s: &Stand, mut cap: u64, window: [i32; 2]) -> Option<Value> {
        let me = s.me();
        // Without a solve one static move and the curve tell as much as the
        // final spread of static play: a gap between two good moves is off by
        // 11 points of 100 against 13, on 127 recorded positions.
        let brief = cap == 0;
        let key = name(self.ground.name(), [s.racks[me], s.racks[1 - me]], [s.margin(), s.scoreless.into(), brief.into(), 0]);
        let known = self.shared.tables().ends.get(key).map(End::unpack);
        let mut end = match known {
            Some(end) => end,
            None => {
                if self.over() {
                    return None;
                }
                self.shared.playouts.fetch_add(1, Relaxed);
                let (played, won, chance) = if brief { self.finder.glance(&mut self.ground, s) } else { self.finder.play_out(&mut self.ground, s) };
                End { played, won, chance: (chance * 65_535.).round() as u16, open: 0, solved: None }
            }
        };
        if !(window[0]..=window[1]).contains(&end.played) {
            cap = 0;
        }
        // An answer found under another cap could differ from this one's.
        let fits = |s: &Solved| s.cap == cap || s.cap < cap && s.half.is_some();
        if cap > 0 && !end.won && !end.solved.as_ref().is_some_and(fits) {
            let pool = self.solver.pool();
            let position = Position {
                racks: [me, 1 - me].map(|seat| pool.tiles(&s.racks[seat].rack())),
                turn: 0,
                spread: s.margin(),
                scoreless: s.scoreless,
            };
            let r = self.solver.solve_on(&mut self.ground.plate, position, cap, self.hard, self.stops)?;
            self.shared.solves.fetch_add(1, Relaxed);
            self.shared.nodes.fetch_add(r.nodes, Relaxed);
            #[cfg(test)]
            prune::tests::NODES.with(|n| n.set(n.get() + r.nodes));
            let solved = Solved { cap, half: r.wdl.map(|o| 1 + o as i64), spread: r.spread.unwrap_or(r.estimate) };
            if solved.half.is_none() {
                end.open = end.open.max(End::class(cap));
            }
            // Keep a proof with the lowest cap that finds it.
            let first = end.solved.replace(solved);
            let keep = first.filter(|f| f.half.is_some() && (solved.half.is_none() || cap >= f.cap)).or(end.solved);
            self.shared.tables().ends.put(key, End { solved: keep, ..end }.pack(), End::worth);
        } else if known.is_none() {
            self.shared.tables().ends.put(key, end.pack(), End::worth);
        }
        let v = match end.solved.filter(|_| cap > 0) {
            _ if end.won => Value::known(end.played),
            None => Value::open(f64::from(end.chance) / 65_535., end.played),
            Some(Solved { half: None, spread, .. }) => {
                Value::open(still_open(end.played, spread), end.played)
            }
            Some(Solved { half: Some(half), .. }) => {
                let spread = [end.played.min(-1), 0, end.played.max(1)][half as usize];
                Value { spread: spread.into(), ..Value::known(half as i32 - 1) }
            }
        };
        Some(if me == 0 { v } else { v.flip() })
    }

    /// Bounds in half points of an empty-bag position for seat 0. What a cap
    /// left open is not tried again under that cap or a lower one, though a
    /// dearer solve may have closed it since: that answer would hang on who
    /// came first.
    fn bounded(&mut self, s: &Stand, cap: u64) -> Option<[i64; 2]> {
        let me = s.me();
        let key = name(self.ground.name(), [s.racks[me], s.racks[1 - me]], [s.margin(), s.scoreless.into(), 0, 0]);
        if self.shared.tables().ends.get(key).map(End::unpack).is_some_and(|e| !e.won && e.open >= End::class(cap)) {
            return Some([0, 2]);
        }
        let v = self.ended(s, cap, WIDE)?;
        Some([v.lo, v.hi])
    }

    /// The mover's reply at `level`: a function of what the mover can see.
    fn reply(&mut self, s: &Stand, level: usize) -> Option<Reply> {
        if level == 0 {
            return if self.over() { None } else { Some(Reply { row: self.finder.best(&mut self.ground, s), sure: false, floor: 0 }) };
        }
        let me = s.me();
        let pool = s.racks[1 - me] + s.bag();
        let key = name(self.ground.name(), [s.racks[me], pool], [s.margin(), s.scoreless.into(), s.left.into(), level as i32]);
        if let Some(reply) = self.shared.tables().replies.get(key) {
            return Some(Reply::unpack(reply));
        }
        if self.over() {
            return None;
        }
        let seat = Seat { rack: s.racks[me], scores: [s.scores[me], s.scores[1 - me]], scoreless: s.scoreless };
        let reply = self.search_reply(&seat, &pool.rack(), s.left.into(), level)?;
        self.shared.tables().replies.put(key, reply.pack(), |v| (v >> 120) as u32);
        Some(reply)
    }

    /// One reply, already on the board, on one split of the pool: the sum
    /// over the draw orders.
    fn split(&mut self, seat: &Seat, row: (Action, i32), pool: &Rack, bag: &Rack, next: usize, ends: usize) -> Option<Value> {
        let theirs = Tiles::of(&minus(pool, bag));
        let mut sum = Value::default();
        let n = count(bag);
        for (order, ways) in orders(bag, takes(row.0)).iter() {
            sum.add(self.value(seat.after(row, theirs, &order[..n]), next, ends)?, ways);
        }
        Some(sum)
    }

    /// Leaves the board as it was, unless time runs out.
    fn search_reply(&mut self, seat: &Seat, pool: &Rack, bag: usize, level: usize) -> Option<Reply> {
        let effort = LEVELS[level];
        let field: Vec<(Action, i32)> = crate::movegen::words::top_k_klv(
            self.ground.settle(), &seat.rack.rack(), bag, self.klv, effort.replies,
        )
        .into_iter()
        .map(|m| (m.action, m.score))
        .collect();
        if field.len() == 1 && effort.replies > 1 {
            return Some(Reply { row: field[0], sure: true, floor: 0 });
        }
        let mut splits = subsets(pool, bag);
        // Half points over every physical ordered draw.
        let whole = 2 * factorial(bag) * splits.iter().map(|s| s.1).sum::<i64>();
        splits.truncate(effort.splits);
        // Rank by playing out, on a sample when every reply will be solved.
        let (ranked, sample) = if effort.replies == ALL { (64, 12) } else { (field.len(), splits.len()) };
        let mut order = Vec::with_capacity(field.len());
        for (rank, &row) in field.iter().enumerate().take(ranked) {
            self.ground.push(row.0);
            let mut sum = Value::default();
            for (held, ways) in splits.iter().take(sample) {
                sum.add(self.split(seat, row, pool, held, 0, 0)?, *ways);
            }
            self.ground.pop();
            order.push((sum.est, sum.spread, rank));
        }
        order.sort_by_key(|&(est, spread, rank)| (std::cmp::Reverse((est, spread)), rank));
        if effort.replies != ALL {
            // A reply far behind in this ranking is not worth its solves.
            let near = order[0].0 - whole * PART / 5;
            order.retain(|o| o.0 >= near);
        }
        if effort.solved == 0 {
            return Some(Reply { row: field[order[0].2], sure: false, floor: 0 });
        }
        let mut order: Vec<usize> = order.into_iter().map(|o| o.2).chain(ranked..field.len()).collect();
        order.truncate(effort.solved);
        // Passing hands the same question to the other player: ask it last.
        if effort.replies == ALL && let Some(i) = order.iter().position(|&r| field[r].0 == Action::Pass) {
            let pass = order.remove(i);
            order.push(pass);
        }
        // How often each split was not won, to try the hardest first.
        let mut hard = vec![0i64; splits.len()];
        let mut trial: Vec<usize> = (0..splits.len()).collect();
        // The certain best: its floor and rank. The rest by their ceilings.
        let mut sure: Option<(i64, usize)> = None;
        let mut ceilings = Vec::with_capacity(order.len());
        let mut likely: Option<((i64, i64), usize)> = None;
        for rank in order {
            let row = field[rank];
            self.ground.push(row.0);
            trial.sort_by_key(|&i| (std::cmp::Reverse(hard[i]), i));
            let mut sum = Value { hi: whole, ..Value::default() };
            let mut cut = false;
            for &i in &trial {
                let (held, ways) = splits[i];
                let full = 2 * factorial(bag);
                let v = self.split(seat, row, pool, &held, effort.next, level)?;
                hard[i] += full * PART - v.est;
                sum.add(Value { hi: v.hi - full, ..v }, ways);
                if let Some((floor, best)) = sure && (sum.hi < floor || sum.hi == floor && rank > best) {
                    cut = true;
                    break;
                }
            }
            self.ground.pop();
            ceilings.push((sum.hi, rank));
            if cut {
                continue;
            }
            if sure.is_none_or(|(floor, best)| (sum.lo, std::cmp::Reverse(rank)) > (floor, std::cmp::Reverse(best))) {
                sure = Some((sum.lo, rank));
            }
            if likely.is_none_or(|(value, best)| ((sum.est, sum.spread), std::cmp::Reverse(rank)) > (value, std::cmp::Reverse(best))) {
                likely = Some(((sum.est, sum.spread), rank));
            }
            if sum.lo == whole {
                break;
            }
        }
        let (floor, best) = sure.expect("the first reply is never cut");
        // Every reply that wins them all leaves the same result behind.
        let settled = floor == whole
            || ceilings.len() == field.len()
                && effort.replies == ALL
                && ceilings.iter().all(|&(hi, rank)| rank == best || hi < floor || hi == floor && rank > best);
        let row = field[if settled { best } else { likely.expect("the first reply is never cut").1 }];
        Some(Reply { row, sure: settled, floor })
    }
}

/// One root move against one opponent rack: sums over the draw orders.
#[derive(Clone, Debug)]
struct Cell {
    value: Value,
    level: usize,
    /// The highest level at which a proof was tried.
    tried: usize,
    /// The spread stands after more than one static reply.
    answered: bool,
    orders: Vec<Order>,
}

#[derive(Clone, Copy, Debug)]
struct Order {
    tiles: [u8; 4],
    ways: u8,
    outcome: u8,
    proved: bool,
}

/// An opponent rack, the bag it leaves and its weight in whole units.
struct World {
    theirs: Rack,
    bag: Rack,
    weight: i64,
    /// Physical draws of this rack.
    ways: i64,
}

struct Arm {
    row: (Action, i32),
    takes: usize,
    cells: Vec<Option<Cell>>,
    sum: Summary,
}

/// An arm's cells added up under the rack weights.
#[derive(Clone, Copy, Debug)]
struct Summary {
    /// Whole weighted half points.
    lo: i128,
    hi: i128,
    /// Mean match points and spread of the racks priced.
    win: f64,
    spread: f64,
    priced: f64,
    cells: usize,
    level: usize,
    /// For [`even`]: match points kept with its handicap, the scatter of the
    /// spread between racks, and whether every reply was searched.
    safe: f64,
    scatter: f64,
    answered: bool,
}

/// The worth of a level or of unseen racks to a move not looked at: what the
/// estimate may still be off by.
const LEVEL_DOUBT: f64 = 0.01;
const RACK_DOUBT: f64 = 0.35;

impl Arm {
    fn summary(cells: &[Option<Cell>], worlds: &[World], full: i64, drains: bool) -> Summary {
        let (mut lo, mut hi, mut est, mut spread, mut seen, mut all) = (0i128, 0i128, 0i128, 0i128, 0i128, 0i128);
        let mut flattery = 0.;
        let (mut n, mut level) = (0, EXACT);
        let (mut every, mut open, mut closed, mut answered) = (even::Worlds::default(), even::Worlds::default(), 0., true);
        // Racks are priced in their random order. One past the first gap is
        // known to be lost without a look, which makes it no fair sample.
        let mut fair = true;
        for (cell, world) in cells.iter().zip(worlds) {
            let w = i128::from(world.weight);
            all += w;
            let Some(c) = cell else {
                hi += w * i128::from(full);
                fair = false;
                continue;
            };
            lo += w * i128::from(c.value.lo);
            hi += w * i128::from(c.value.hi);
            if !fair {
                continue;
            }
            est += w * i128::from(c.value.est);
            spread += w * i128::from(c.value.spread);
            seen += w;
            if !drains && c.level != EXACT {
                flattery += FLATTERY[c.level] * w as f64;
            }
            n += 1;
            level = level.min(c.level);
            let mean = 2. * c.value.spread as f64 / full as f64;
            every.add(w as f64, mean);
            if c.value.lo == c.value.hi {
                closed += w as f64 * c.value.lo as f64 / full as f64;
            } else {
                open.add(w as f64, mean);
            }
            answered &= c.answered;
        }
        let share = |x: i128, of: i128| if of == 0 { 0. } else { x as f64 / (of * i128::from(full)) as f64 };
        let win = share(est, seen) / PART as f64;
        let win = win - flattery / (seen as f64).max(1.) * win * (1. - win);
        Summary {
            lo,
            hi,
            win: win.clamp(share(lo, all), share(hi, all)),
            spread: 2. * share(spread, seen),
            priced: seen as f64 / all as f64,
            cells: n,
            level: if n == 0 { 0 } else { level },
            safe: if n == 0 { 0. } else { (closed + open.weight() * open.safe()) / seen as f64 },
            scatter: if n == 0 { 0. } else { every.scatter() },
            answered: answered && n > 0,
        }
    }
}

struct Task {
    arm: usize,
    cells: Vec<usize>,
    level: usize,
    /// Narrow the bounds of these cells, of a move that leaves tiles in the
    /// bag, instead of pricing them.
    want: Option<prune::Want>,
    /// Solve the positions a drained bag leaves, whatever static play says.
    proof: bool,
    /// The cells are racks, and their plays that end the game are asked for.
    outs: bool,
    /// The reply that did best when this cell was narrowed before, by its
    /// place in the static order.
    first: Option<u16>,
}

enum Answer {
    Priced(Vec<(usize, Cell)>),
    /// At a level.
    Narrowed(usize, Vec<(usize, prune::Found)>),
    /// Not issued: the move was done by then.
    Skipped,
    /// To `Task::outs`: each rack's plays that end the game.
    Outs(Vec<(usize, Vec<prune::OutWitness>)>),
    /// Out of time.
    Cut,
}

struct Root {
    seat: Seat,
    bag: usize,
    /// Keep each cell's draw orders for the report.
    draws: bool,
    worlds: Vec<World>,
    rows: Vec<(Action, i32)>,
}

impl<'a> Worker<'a> {
    fn answer(&mut self, root: &Root, task: &Task) -> Answer {
        if self.over() {
            return Answer::Cut;
        }
        match task.want {
            _ if task.outs => self.outs_task(root, task),
            Some(want) => self.narrow_task(root, task, want).map(|cells| Answer::Narrowed(task.level, cells)),
            None if task.proof => self.solve_task(root, task).map(Answer::Priced),
            None => self.task(root, task).map(Answer::Priced),
        }
        .unwrap_or(Answer::Cut)
    }

    /// None when time ran out.
    fn task(&mut self, root: &Root, task: &Task) -> Option<Vec<(usize, Cell)>> {
        let row = root.rows[task.arm];
        self.ground.push(row.0);
        let cells = task.cells.iter().map(|&i| Some((i, self.cell(root, row, &root.worlds[i], task.level)?))).collect();
        self.ground.back_to(0);
        cells
    }

    /// The root move is on the board.
    fn cell(&mut self, root: &Root, row: (Action, i32), world: &World, level: usize) -> Option<Cell> {
        let bag = root.bag;
        let full = 2 * factorial(bag);
        let draws = orders(&world.bag, takes(row.0));
        // The first look takes a few orders where the opponent draws too.
        let stride = if level == 0 && draws.len() > 4 { draws.len().div_ceil(3) } else { 1 };
        let mut sum = Value::default();
        let mut priced = 0;
        let mut ceiling = full;
        let mut out = Vec::with_capacity(draws.len().div_ceil(stride));
        let theirs = Tiles::of(&world.theirs);
        for (i, (tiles, ways)) in draws.iter().step_by(stride).enumerate() {
            let s = root.seat.after(row, theirs, &tiles[..bag]);
            if i == 0 && !s.terminal && s.left > 0 {
                // The replier takes the reply worth most to them, so at
                // least `floor` over all they think possible. What of that
                // cannot lie outside the draws open to this rack, we lose.
                let left = usize::from(s.left);
                let reply = self.reply(&s, level)?;
                let pool = s.racks[0].count() + left;
                let (open, here) = (choose(pool, left) * factorial(left), choose(bag, left) * factorial(left));
                let lost = (reply.floor - 2 * (open - here)).max(0);
                ceiling = (2 * here - lost) * factorial(bag) / here;
            }
            let cap = LEVELS[level].cap;
            // Nothing but the solve is uncertain here, so no window.
            let v = if s.left == 0 && !s.terminal && cap > 0 { self.ended(&s, cap, WIDE)? } else { self.value(s, level, level)? };
            sum.add(v, ways);
            priced += ways;
            if root.draws {
                out.push(Order { tiles, ways: ways as u8, outcome: if v.lo == v.hi { v.lo as u8 } else { 2 * u8::from(v.est > PART) }, proved: v.lo == v.hi });
            }
        }
        if priced < full / 2 {
            let scale = |x: i64| (2 * x * full / 2 / priced + x.signum()) / 2;
            sum = Value { lo: sum.lo, hi: sum.hi + 2 * (full / 2 - priced), est: scale(sum.est), spread: scale(sum.spread) };
        }
        sum.hi = sum.hi.min(ceiling);
        sum.est = sum.est.clamp(sum.lo * PART, sum.hi * PART);
        let answered = level > 0 || takes(row.0) >= bag;
        let level = if sum.lo == sum.hi {
            EXACT
        } else if takes(row.0) >= bag {
            // Levels that differ in the replies only are one level here.
            (level..LEVELS.len()).take_while(|&l| LEVELS[l].cap == LEVELS[level].cap).last().unwrap_or(level)
        } else {
            level
        };
        Some(Cell { value: sum, level, tried: 0, answered, orders: out })
    }
}

/// The state of a search on its own thread: every answer passes through here
/// in a fixed order.
struct Search<'s> {
    job: &'s Job,
    settings: &'s Settings<'s>,
    arms: Vec<Arm>,
    full: i64,
    /// The best lower bound of any move, and the move.
    floor: (i128, usize),
    hands: Hands<'s>,
    start: Instant,
    /// Answers are awaited no longer than this.
    until: Instant,
    cut: bool,
    passes: usize,
    posted: Option<Instant>,
    /// What tries at a loss found so far.
    tries: prune::Tries,
    /// The caller's ear, and when it last heard something.
    tell: &'s dyn Fn(&Report),
    told: std::cell::Cell<Instant>,
}

/// Who does the tasks: threads of their own, or the caller's.
enum Hands<'s> {
    Crew(Crew<Task, Answer>),
    Alone(Box<Worker<'s>>),
}

/// However the search ends, also by a panic, its threads stop at their next
/// look and not only after their task.
impl Drop for Search<'_> {
    fn drop(&mut self) {
        self.job.halt.store(true, Relaxed);
    }
}

impl Search<'_> {
    /// Time to answer, or nobody waits for the answer.
    fn over(&self) -> bool {
        let stops = [Some(&self.job.halt), self.settings.stop, self.job.answered.as_deref()];
        stops.into_iter().flatten().any(|s| s.load(Relaxed)) || Instant::now() >= self.until
    }

    /// Tells the caller how it stands, if that is due.
    fn news(&self) {
        if self.settings.news.is_some_and(|every| self.told.get().elapsed() >= every) {
            self.told.set(Instant::now());
            (self.tell)(&self.report(false));
        }
    }

    /// Nothing more can make this move worth more than the best one is sure of.
    fn done(&self, arm: usize) -> bool {
        self.arms[arm].sum.hi <= self.floor.0 && arm != self.floor.1
    }

    /// The deepest level a move was priced at. With three or four tiles in the
    /// bag those that empty it skip levels and say nothing about the rest.
    fn top_level(&self) -> usize {
        let bag = self.job.root.bag;
        self.arms.iter().filter(|a| bag <= 2 || a.takes < bag).map(|a| a.sum.level).filter(|&l| l != EXACT).max().unwrap_or(0)
    }

    /// What the estimate may be off by, for want of work.
    fn doubt(&self, arm: usize, top: usize) -> f64 {
        let s = &self.arms[arm].sum;
        if s.cells == 0 {
            return 1.;
        }
        LEVEL_DOUBT * top.saturating_sub(s.level) as f64 + RACK_DOUBT * ((1. - s.priced).max(0.) / s.cells as f64).sqrt()
    }

    /// A pass counts once its replies were searched against every rack: static
    /// ones flatter it.
    fn judged(&self, arm: usize) -> bool {
        let s = &self.arms[arm].sum;
        self.arms[arm].row.0 != Action::Pass || s.level >= 2 && s.priced == 1.
    }

    /// No other move is certain to match it, unless both are exact and level;
    /// and it is not lost for certain while another is not (`hope`).
    fn stands(&self, arm: usize, hope: bool) -> bool {
        let s = &self.arms[arm].sum;
        !hope || s.hi > 0 && (s.hi > self.floor.0 || arm == self.floor.1 || s.lo == s.hi && s.hi == self.floor.0)
    }

    /// The move most likely to win. A move that another one is certain to
    /// match is out, unless both are exact and level; one proved lost is out
    /// while another is not. The rest go by the estimate less its doubt.
    /// Spread decides between equals, and a hundred points of it outweigh half
    /// a percent that is only estimated.
    fn pick(&self) -> usize {
        let top = self.top_level();
        let hope = self.arms.iter().any(|a| a.sum.hi > 0);
        let key = |i: usize| {
            let s = &self.arms[i].sum;
            let exact = s.lo == s.hi;
            let stands = self.stands(i, hope);
            let worth = s.win - self.doubt(i, top) + s.spread * if exact { 1e-9 } else { 5e-5 };
            ((self.judged(i), stands), worth, s)
        };
        (0..self.arms.len())
            .max_by(|&i, &j| {
                let ((a, x, s), (b, y, t)) = (key(i), key(j));
                a.cmp(&b).then(x.total_cmp(&y)).then((s.hi > s.lo).cmp(&(t.hi > t.lo))).then(j.cmp(&i))
            })
            .expect("a legal move")
    }

    /// What [`even`] is told of every move.
    fn stakes(&self) -> Vec<even::Stake> {
        let mass = self.mass() as f64;
        (0..self.arms.len())
            .map(|i| {
                let s = &self.arms[i].sum;
                let win = if self.judged(i) { s.win } else { f64::NEG_INFINITY };
                let unseen = s.scatter * ((1. - s.priced).max(0.) / s.cells.max(1) as f64).sqrt();
                even::Stake { win, bounds: [s.lo as f64 / mass, s.hi as f64 / mass], safe: s.safe, spread: s.spread - unseen, answered: s.answered, level: s.level, racks: s.cells }
            })
            .collect()
    }

    /// The move to play now: the likeliest to win, or one that wins as often
    /// with more points. One that is certain to be best gives way only to one
    /// of which that is certain too.
    fn play(&self) -> usize {
        let (lead, hope) = (self.pick(), self.arms.iter().any(|a| a.sum.hi > 0));
        let mut stakes = self.stakes();
        for i in (0..stakes.len()).filter(|&i| i != lead && !self.stands(i, hope)) {
            stakes[i].win = f64::NEG_INFINITY;
        }
        let play = even::instead(&stakes, lead);
        if self.certain(lead) && !self.certain(play) { lead } else { play }
    }

    /// Half points of a move that wins on every rack and draw, weighted.
    fn mass(&self) -> i128 {
        self.job.root.worlds.iter().map(|w| i128::from(w.weight)).sum::<i128>() * i128::from(self.full)
    }

    /// Whether more work could still change the move, for a search past its
    /// target time.
    fn open(&self) -> bool {
        const NEAR: f64 = 0.05;
        let best = self.pick();
        let s = &self.arms[best].sum;
        if s.level < 3 {
            return true;
        }
        // Won or lost against nearly every rack: only proofs are missing.
        if s.win > 0.999 || self.arms.iter().all(|a| a.sum.win < 0.001 && a.sum.level >= 2) {
            return false;
        }
        (0..self.arms.len()).any(|i| i != best && !self.done(i) && self.arms[i].sum.win + self.doubt(i, s.level.min(EXACT - 1)) > s.win - NEAR)
    }

    fn merge(&mut self, arm: usize, answer: Answer) {
        let cells = match answer {
            Answer::Priced(cells) => cells,
            Answer::Narrowed(level, cells) => {
                let left = self.job.root.bag.saturating_sub(self.arms[arm].takes);
                let mut bounded = |(i, found): (usize, prune::Found)| {
                    let mut cell = self.arms[arm].cells[i].clone().expect("a cell priced before");
                    self.tries.add((arm, i), left, level, &cell, &found, self.full);
                    (cell.value.lo, cell.value.hi, cell.tried) = (found.bounds[0], found.bounds[1], level);
                    (i, cell)
                };
                cells.into_iter().map(&mut bounded).collect()
            }
            Answer::Skipped => return,
            Answer::Outs(_) => unreachable!("asked for by `losses` only"),
            Answer::Cut => {
                self.cut = true;
                return;
            }
        };
        let a = &mut self.arms[arm];
        for (i, mut new) in cells {
            if let Some(old) = &a.cells[i] {
                new.value.lo = new.value.lo.max(old.value.lo);
                new.value.hi = new.value.hi.min(old.value.hi);
                debug_assert!(new.value.lo <= new.value.hi, "bounds of one cell disagree");
                new.value.est = new.value.est.clamp(new.value.lo * PART, new.value.hi * PART);
                new.tried = new.tried.max(old.tried);
                if new.value.lo == new.value.hi {
                    new.level = EXACT;
                }
            }
            a.cells[i] = Some(new);
        }
        a.sum = Arm::summary(&a.cells, &self.job.root.worlds, self.full, a.takes >= self.job.root.bag);
        if a.sum.lo > self.floor.0 || a.sum.lo == self.floor.0 && arm < self.floor.1 {
            self.floor = (a.sum.lo, arm);
        }
        let now = Instant::now();
        if self.settings.passes.is_none()
            && !self.cut
            && let Some(d) = self.settings.deadline
            && now >= d.target
            && d.target < d.hard
            && !self.open()
        {
            self.job.halt.store(true, Relaxed);
        }
        if published::wanted() && self.posted.is_none_or(|t| now - t > Duration::from_millis(2)) {
            self.posted = Some(now);
            self.post();
        }
    }

    fn post(&self) {
        let best = self.play();
        let a = &self.arms[best];
        let same = a.cells.iter().all(|c| c.as_ref().is_some_and(|c| c.value.lo == self.full));
        let uniform = self.settings.racks.is_none_or(RackWeights::is_uniform);
        published::post(&self.job.view, published::Leader {
            action: a.row.0,
            score: a.row.1,
            source: "pre-endgame",
            rounds: self.passes as u64,
            samples: a.sum.cells as u64,
            mean: a.sum.win,
            proven: same || uniform && self.settled(best),
        });
        published::table(&self.job.view, "pre-endgame", self.passes as u64, || self.arms.iter().map(|a| published::Row {
            action: a.row.0, score: a.row.1, win: a.sum.win, samples: a.sum.cells as u64, racing: true,
        }).collect());
    }

    /// Whether every move loses to nearly every rack. Better prices have
    /// little to say then: the bar for a proof can hardly fall.
    fn lost_field(&self) -> bool {
        const LOST: i128 = 20;
        self.bar() * LOST < self.mass()
    }

    /// No other move can be worth more than this one is sure of.
    fn certain(&self, arm: usize) -> bool {
        let sure = self.arms[arm].sum.lo;
        self.arms.iter().enumerate().all(|(i, a)| i == arm || a.sum.hi <= sure)
    }

    /// The search can end: its best move is certain, and so is the one
    /// [`Search::play`] names.
    fn proved(&self) -> bool {
        self.certain(self.pick())
    }

    /// Whether this move is told as proved the best. Not while all others are
    /// lost and draws of its own are open ([`Search::last_hope`]): if it loses
    /// those too, another move is played.
    fn settled(&self, arm: usize) -> bool {
        let s = &self.arms[arm].sum;
        self.certain(arm) && (s.lo > 0 || s.hi == 0 || self.arms.len() == 1)
    }

    /// The work of one pass: the likeliest best moves, each one's likeliest
    /// losses first, the leader's cells before the rest's. A move that empties
    /// the bag has no reply to improve, only the empty bag after it, so its
    /// caps run ahead of the other moves' levels. After 1,000, 4,000 and
    /// 32,000 nodes its worth is off by 4.2, 3.1 and 2.2 points of a hundred at
    /// bag 3 and by 2.5, 1.5 and 0.9 at bag 4. At bag 3 it starts with the
    /// last; at bag 4, where solves take more nodes and racks are many, with
    /// the first. With one or two tiles in the bag the proofs choose the caps
    /// and it keeps the level of the pass.
    fn plan(&self, (level, width, racks): (usize, usize, usize)) -> Vec<Task> {
        let top = self.top_level().max(level);
        let mut field: Vec<usize> = (0..self.arms.len()).filter(|&i| !self.done(i)).collect();
        if self.passes > 0 {
            let hope: Vec<f64> = (0..self.arms.len()).map(|i| ((self.arms[i].sum.win + self.doubt(i, top)) * 1e9).round()).collect();
            let blank = |i: usize| self.arms[i].sum.cells == 0;
            // Moves not looked at yet wait in static order behind the rest.
            field.sort_by(|&i, &j| {
                blank(i).cmp(&blank(j))
                    .then(hope[j].total_cmp(&hope[i]))
                    .then(self.arms[j].sum.spread.total_cmp(&self.arms[i].sum.spread))
                    .then(i.cmp(&j))
            });
        }
        field.truncate(width);
        let drains = |arm: usize| self.arms[arm].takes >= self.job.root.bag;
        let level_of = |arm: usize| match level {
            1..=5 if drains(arm) && self.job.root.bag == 3 => level.max(2) + 2,
            1..=5 if drains(arm) && self.job.root.bag == 4 => level + 1,
            _ => level,
        };
        let mut work: Vec<(usize, Vec<usize>)> = field
            .into_iter()
            .map(|i| {
                let arm = &self.arms[i];
                let (drains, level) = (drains(i), level_of(i));
                let mut cells: Vec<usize> = (0..arm.cells.len().min(racks))
                    .filter(|&c| {
                        arm.cells[c].as_ref().is_none_or(|cell| {
                            cell.level != EXACT && cell.level < level && (!drains || LEVELS[cell.level].cap < LEVELS[level].cap)
                        })
                    })
                    .collect();
                if level > 0 {
                    cells.sort_by_key(|&c| (arm.cells[c].as_ref().map_or(self.full / 2 * PART, |cell| cell.value.est), c));
                }
                (i, cells)
            })
            .collect();
        let size = if level == 0 { 8 } else { 1 };
        let mut tasks = Vec::new();
        let task = |arm: usize, cells: &[usize]| Task { arm, cells: cells.to_vec(), level: level_of(arm), want: None, proof: false, outs: false, first: None };
        if level > 0 && !work.is_empty() {
            let (arm, cells) = work.remove(0);
            tasks.extend(cells.chunks(size).map(|c| task(arm, c)));
        }
        let longest = work.iter().map(|w| w.1.len().div_ceil(size)).max().unwrap_or(0);
        for round in 0..longest {
            tasks.extend(work.iter().filter_map(|(arm, cells)| cells.chunks(size).nth(round).map(|c| task(*arm, c))));
        }
        tasks
    }

    fn run(&mut self, tasks: Vec<Task>) {
        let arms: Vec<usize> = tasks.iter().map(|t| t.arm).collect();
        let mut waiting: HashMap<usize, Answer> = HashMap::new();
        let mut merged = 0;
        let total = tasks.len();
        let mut tasks = tasks.into_iter();
        for i in 0..total + WINDOW {
            while merged < total && merged + WINDOW <= i {
                while !waiting.contains_key(&merged) {
                    let Some((at, answer)) = self.next() else {
                        // Take what is finished, and go.
                        self.cut = true;
                        waiting.extend(std::iter::from_fn(|| self.ready()));
                        for i in merged..total {
                            if let Some(answer) = waiting.remove(&i) {
                                self.merge(arms[i], answer);
                            }
                        }
                        return;
                    };
                    waiting.insert(at, answer);
                }
                let answer = waiting.remove(&merged).expect("just found");
                self.merge(arms[merged], answer);
                merged += 1;
                self.news();
            }
            let Some(task) = tasks.next() else { continue };
            if self.cut || self.done(task.arm) {
                waiting.insert(i, Answer::Skipped);
            } else {
                match &mut self.hands {
                    Hands::Crew(crew) => crew.give(i, task),
                    Hands::Alone(worker) => {
                        waiting.insert(i, worker.answer(&self.job.root, &task));
                    }
                }
            }
        }
    }

    /// Does tasks that do not depend on each other's answers. `take` gets
    /// each answer as it comes, with its place among the tasks.
    fn each(&mut self, tasks: Vec<Task>, mut take: impl FnMut(&mut Self, usize, Answer)) {
        let total = tasks.len();
        let mut tasks = tasks.into_iter().enumerate();
        if let Hands::Crew(crew) = &self.hands {
            for (i, task) in tasks.by_ref() {
                // There may be a hundred thousand of them.
                if i % 256 == 255 && self.over() {
                    break;
                }
                crew.give(i, task);
            }
        }
        for _ in 0..total {
            if self.cut {
                return;
            }
            let answer = match &mut self.hands {
                Hands::Alone(worker) => tasks.next().map(|(i, task)| (i, worker.answer(&self.job.root, &task))),
                Hands::Crew(_) => self.next(),
            };
            let Some((i, answer)) = answer else {
                self.cut = true;
                while let Some((i, answer)) = self.ready() {
                    take(self, i, answer);
                }
                return;
            };
            take(self, i, answer);
            self.news();
        }
    }

    /// The crew's next answer, or none if it is time to go.
    fn next(&self) -> Option<(usize, Answer)> {
        let Hands::Crew(crew) = &self.hands else { return None };
        loop {
            let soon = self.settings.news.map_or(self.until, |every| self.until.min(Instant::now() + every));
            let answer = crew.next(soon, || self.over() || Instant::now() >= soon);
            if answer.is_none() && !self.over() {
                self.news();
                continue;
            }
            if answer.is_none() {
                self.job.halt.store(true, Relaxed);
            }
            return answer;
        }
    }
    fn ready(&self) -> Option<(usize, Answer)> {
        let Hands::Crew(crew) = &self.hands else { return None };
        crew.ready()
    }

    fn report(&self, finished: bool) -> Report {
        let best = self.play();
        let mut order: Vec<usize> = (0..self.arms.len()).collect();
        let top = self.top_level();
        order.sort_by(|&i, &j| {
            let (s, t) = (&self.arms[i].sum, &self.arms[j].sum);
            (j == best).cmp(&(i == best))
                .then((t.win - self.doubt(j, top)).total_cmp(&(s.win - self.doubt(i, top))))
                .then(t.spread.total_cmp(&s.spread))
                .then(i.cmp(&j))
        });
        let mass = self.mass();
        let lines = order
            .into_iter()
            .map(|i| {
                let a = &self.arms[i];
                let mut draws = Vec::new();
                if self.settings.draws {
                    for (cell, world) in a.cells.iter().zip(&self.job.root.worlds) {
                        draws.extend(cell.iter().flat_map(|c| &c.orders).map(|o| Draw {
                            tiles: o.tiles[..self.job.root.bag].to_vec(),
                            ours: a.takes.min(self.job.root.bag),
                            count: u64::from(o.ways) * world.ways as u64,
                            outcome: o.outcome,
                            proved: o.proved,
                        }));
                    }
                }
                Line {
                    action: a.row.0,
                    score: a.row.1,
                    win: a.sum.win,
                    bounds: [a.sum.lo as f64 / mass as f64, a.sum.hi as f64 / mass as f64],
                    spread: a.sum.spread,
                    priced: a.sum.priced,
                    level: a.sum.level,
                    draws,
                }
            })
            .collect();
        Report {
            lines,
            proved: self.settled(best),
            passes: self.passes,
            finished,
            playouts: self.job.shared.playouts.load(Relaxed),
            solves: self.job.shared.solves.load(Relaxed),
            nodes: self.job.shared.nodes.load(Relaxed),
            elapsed: self.start.elapsed(),
        }
    }
}

/// Frees what turns hand on to each other: a benchmark's cold start.
pub(super) fn cool() {
    state::Tables::forget();
}

/// Searches `view` (one to four tiles in the bag). `on_pass` gets a report
/// after every pass but the last, and inside one as [`Settings::news`] asks.
pub fn solve(kwg: &Kwg, klv: &Klv, view: &View, settings: &Settings<'_>, on_pass: impl FnMut(&Report)) -> Report {
    let start = Instant::now();
    let on_pass = std::cell::RefCell::new(on_pass);
    let tell = |r: &Report| on_pass.borrow_mut()(r);
    // Until this returns: dropped last.
    let _ahead = (settings.threads > 1).then(|| Ahead::to_the_answer(view));
    let bag = count(&view.unseen) - view.opponent_rack_size;
    assert!(BAGS.contains(&bag), "the pre-endgame has one to four tiles in the bag");
    let prepared = Prepared::new(kwg, &view.board);
    let mut rows: Vec<(Action, i32)> =
        crate::movegen::words::top_k_klv(&prepared, &view.rack, bag, klv, ALL)
            .into_iter()
            .map(|m| (m.action, m.score))
            .collect();
    if !settings.only.is_empty() {
        rows.retain(|r| settings.only.contains(&r.0));
        assert!(!rows.is_empty(), "no legal move among those asked for");
    }
    // Weights in whole units: a ratio is a multiple of 2^-16.
    const UNITS: f64 = 65536.;
    let worlds: Vec<World> = subsets(&view.unseen, bag)
        .into_iter()
        .map(|(bag, ways)| {
            let theirs = minus(&view.unseen, &bag);
            let weight = settings.racks.map_or(ways as f64, |r| r.weight(&theirs));
            World { theirs, bag, weight: (weight * UNITS).round() as i64, ways }
        })
        .filter(|w| w.weight > 0)
        .collect();
    assert!(!worlds.is_empty(), "the opponent has no possible rack");
    let worlds = shuffled(worlds, |w| w.weight as f64);
    let full = 2 * factorial(bag);
    let arms: Vec<Arm> = rows
        .iter()
        .map(|&row| {
            let cells = vec![None; worlds.len()];
            let sum = Arm::summary(&cells, &worlds, full, false);
            Arm { row, takes: takes(row.0), cells, sum }
        })
        .collect();
    let root = Root {
        seat: Seat { rack: Tiles::of(&view.rack), scores: view.scores, scoreless: view.scoreless },
        bag,
        draws: settings.draws,
        worlds,
        rows,
    };
    let far = start + Duration::from_secs(1 << 30);
    // With three or four tiles in the bag a proof takes minutes.
    let long = bag > 2 && settings.passes.is_none() && settings.deadline.is_none_or(|d| d.hard > start + Duration::from_secs(120));
    let job = Arc::new(Job {
        kwg: kwg.clone(),
        klv: klv.clone(),
        view: view.clone(),
        cells: prepared.cells,
        root,
        shared: Shared::new(if long { Statics::roomy(view) } else { Statics::new(view) }),
        hard: settings.deadline.map_or(far, |d| d.hard),
        halt: AtomicBool::new(false),
        answered: published::answered_flag(),
    });
    let threads = settings.threads.max(1);
    let mut search = Search {
        job: &job,
        settings,
        arms,
        full,
        floor: (0, 0),
        hands: if threads > 1 {
            Hands::Crew(Crew::start(threads, &job, Job::work))
        } else {
            Hands::Alone(Box::new(Worker::new(&job, settings.stop)))
        },
        start,
        until: job.hard,
        cut: false,
        passes: 0,
        posted: None,
        tries: prune::Tries::default(),
        tell: &tell,
        told: std::cell::Cell::new(start),
    };
    let mut finished = search.arms.len() == 1 && settings.only.is_empty();
    let steps = steps(bag);
    for (i, &step) in steps.iter().enumerate() {
        if finished || settings.passes.is_some_and(|n| i >= n) {
            break;
        }
        let deep = |s: &Step| matches!(s, Step::Price((3..=4, _, ALL)));
        if bag > 2 && deep(&step) && steps[..i].iter().any(deep) && search.lost_field() {
            continue;
        }
        match step {
            Step::Price(pass) => {
                let work = search.plan(pass);
                search.run(work);
            }
            Step::Losses => search.losses(),
            Step::Sweep(level) => search.sweep(level),
            Step::Prove(level) => search.prove(level),
        }
        if search.cut {
            break;
        }
        search.passes = i + 1;
        search.post();
        finished = search.proved() || i + 1 == steps.len();
        if !finished {
            tell(&search.report(false));
            search.told.set(Instant::now());
        }
    }
    if search.proved() {
        match settings.deadline {
            Some(d) => search.points(d.target),
            None if settings.passes.is_none() => search.last_hope(),
            None => {}
        }
    }
    // Cut with the last hope open, it ended for want of time. Not cut, it could
    // not settle it.
    let report = search.report(finished && (!search.proved() || search.settled(search.play()) || !search.over()));
    // Nothing is freed on the caller's clock: up to a million cells, and
    // the job if its threads have gone already.
    let arms = std::mem::take(&mut search.arms);
    drop(search);
    discard((arms, job));
    report
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A CGP position with every unseen tile hidden, `bag` of them in the bag.
    pub(super) fn cgp(text: &str, bag: usize) -> View {
        let part: Vec<&str> = text.split(' ').collect();
        let tile = |c: char| if c == '?' { 26 } else { c.to_ascii_uppercase() as usize - 65 };
        let (mut board, mut unseen, mut rack, mut q, mut gap) = ([0; 225], crate::referee::DISTRIBUTION, [0; 27], 0, 0);
        for c in part[0].chars().chain(['/']) {
            if let Some(d) = c.to_digit(10) {
                gap = gap * 10 + d as usize;
                continue;
            }
            q += std::mem::take(&mut gap);
            if c != '/' {
                board[q] = tile(c) as u8 + 1 | if c.is_ascii_lowercase() { 128 } else { 0 };
                unseen[if c.is_ascii_lowercase() { 26 } else { tile(c) }] -= 1;
                q += 1;
            }
        }
        for c in part[1].trim_end_matches('/').chars() {
            rack[tile(c)] += 1;
            unseen[tile(c)] -= 1;
        }
        let scores: Vec<i32> = part[2].split('/').map(|x| x.parse().unwrap()).collect();
        View { board, rack, unseen, opponent_rack_size: count(&unseen) - bag, scores: [scores[0], scores[1]], scoreless: part[3].parse().unwrap(), last: None }
    }

    pub(super) fn lexicon() -> (Kwg, Klv) {
        let read = |k: &str| std::fs::read(std::env::var(k).unwrap()).unwrap();
        (Kwg::from_bytes(&read("CRAB_KWG")).unwrap(), Klv::from_bytes(&read("CRAB_KLV")).unwrap())
    }

    /// Recorded positions with the size of their bag.
    pub(super) fn positions() -> Vec<(usize, View)> {
        [(TONE, 4), (FILM, 3), (ACID, 2), (JO, 2)].map(|(text, bag)| (bag, cgp(text, bag))).to_vec()
    }

    /// A worker of its own on `v`'s board, without a clock.
    pub(super) fn worker<'a>(kwg: &'a Kwg, klv: &'a Klv, shared: &'a Shared, v: &View, prepared: &Prepared<'a>) -> Worker<'a> {
        Worker {
            kwg,
            klv,
            shared,
            solver: v2::Leaves::new(kwg, &lanes::every(v)),
            ground: Ground::new(kwg, klv, &v.board, prepared, &shared.statics),
            finder: Finder::new(klv, &shared.statics),
            hard: Instant::now() + Duration::from_secs(9999),
            stops: [None; 3],
            paid: Default::default(),
        }
    }

    /// The placed tiles alone: "E11E E13U 6".
    pub(super) fn text(row: (Action, i32)) -> String {
        match row.0 {
            Action::Place(slots) => {
                let mut out = String::new();
                for s in slots.into_iter().take_while(|&s| s != 0) {
                    let q = (s >> 6) as usize - 1;
                    out += &format!("{}{}{} ", (b'A' + (q % 15) as u8) as char, q / 15 + 1, (if s & 32 != 0 { b'a' } else { b'A' } + (s & 31) as u8) as char);
                }
                format!("{}{}", out, row.1)
            }
            _ => "pass".into(),
        }
    }

    /// Whether one thread of a crew sleeps for three seconds: what a full
    /// machine does to a thread it does not run.
    static DAWDLE: AtomicBool = AtomicBool::new(false);
    pub(super) fn dawdle(task: usize) {
        if task == 5 && DAWDLE.load(Relaxed) {
            std::thread::sleep(Duration::from_secs(3));
        }
    }

    /// CAT in the middle, A, C, S and V to play, eight tiles unseen and one tile
    /// in the bag.
    fn small() -> (Kwg, Klv, View) {
        let kwg = Kwg::from_bytes(&crate::movegen::build::kwg_bytes(["CAT", "CATS", "SAC", "SACS", "TA", "AT", "AA"]).unwrap()).unwrap();
        let mut view = View { board: [0; 225], rack: [0; 27], unseen: [0; 27], opponent_rack_size: 7, scores: [0; 2], scoreless: 0, last: None };
        [3, 1, 20].iter().enumerate().for_each(|(i, &t)| view.board[7 * 15 + 6 + i] = t);
        [(0, 1), (2, 1), (18, 1), (21, 1)].iter().for_each(|&(t, n)| view.rack[t] = n);
        [(0, 2), (4, 1), (13, 1), (18, 2), (19, 1), (21, 1)].iter().for_each(|&(t, n)| view.unseen[t] = n);
        (kwg, crate::leaves::fallback(), view)
    }

    /// What is sent as proved is itself certain to be best, whichever of the
    /// moves the choice by points names.
    #[test]
    fn a_proof_is_of_the_move_that_is_sent() {
        let (kwg, klv, view) = small();
        let prepared = Prepared::new(&kwg, &view.board);
        let rows: Vec<(Action, i32)> = crate::movegen::words::top_k_klv(&prepared, &view.rack, 1, &klv, 3).into_iter().map(|m| (m.action, m.score)).collect();
        assert!(rows.len() == 3 && rows.iter().all(|r| r.0 != Action::Pass));
        let world = World { theirs: view.unseen, bag: [0; 27], weight: 50, ways: 1 };
        let job = Job {
            kwg: kwg.clone(),
            klv: klv.clone(),
            view: view.clone(),
            cells: prepared.cells,
            root: Root { seat: Seat { rack: Tiles::of(&view.rack), scores: [0; 2], scoreless: 0 }, bag: 1, draws: false, worlds: vec![world], rows: rows.clone() },
            shared: Shared::new(Statics::new(&view)),
            hard: Instant::now() + Duration::from_secs(9999),
            halt: AtomicBool::new(false),
            answered: None,
        };
        // Bounds of a hundred, the estimate and the spread.
        let sent = |moves: [(i128, i128, f64, f64); 3]| {
            let arms: Vec<Arm> = moves.iter().zip(&rows).map(|(&(lo, hi, win, spread), &row)| Arm {
                row,
                takes: takes(row.0),
                cells: Vec::new(),
                sum: Summary { lo, hi, win, spread, priced: 1., cells: 1, level: if lo == hi { EXACT } else { 4 }, safe: lo as f64 / 100., scatter: 0., answered: true },
            }).collect();
            let floor = (0..3).rev().map(|i| (moves[i].0, i)).max_by_key(|f| f.0).unwrap();
            let settings = Settings::default();
            let search = Search {
                job: &job,
                settings: &settings,
                arms,
                full: 2,
                floor,
                hands: Hands::Alone(Box::new(Worker::new(&job, None))),
                start: Instant::now(),
                until: job.hard,
                cut: false,
                passes: 1,
                posted: None,
                tries: prune::Tries::default(),
                tell: &|_| (),
                told: std::cell::Cell::new(Instant::now()),
            };
            let report = search.report(true);
            // The search ends on the proof of its own choice.
            let best = &report.lines[0];
            let hope = best.bounds[0] == 0. && best.bounds[1] > 0.;
            assert!(!search.proved() || report.proved != hope);
            assert_eq!(report.unsettled(), search.proved() && hope);
            let first = report.lines[0].bounds[0];
            assert!(!report.proved || report.lines[1..].iter().all(|l| l.bounds[1] <= first), "{:?}", report.lines);
            (rows.iter().position(|r| r.0 == report.lines[0].action).unwrap(), report.proved)
        };
        let out = (0, 60, 0.3, 0.);
        // The second is worth 70 for certain and has more points, but the
        // first is worth 70 at least.
        assert_eq!(sent([(70, 85, 0.7001, 0.), (70, 70, 0.7, 30.), out]), (0, true));
        // Both are worth the same for certain: points decide.
        assert_eq!(sent([(70, 70, 0.7, 0.), (70, 70, 0.7, 30.), out]), (1, true));
        // Nothing is proved, and points decide as they did.
        assert_eq!(sent([(70, 85, 0.7001, 0.), (70, 70, 0.7, 30.), (0, 80, 0.3, 0.)]), (1, false));
        // The others are lost, and the first may be: then points decide.
        let lost = |spread| (0, 0, 0., spread);
        assert_eq!(sent([(0, 40, 0.2, -60.), lost(-20.), lost(-30.)]), (0, false));
        assert_eq!(sent([lost(-60.), lost(-20.), lost(-30.)]), (1, true));
        assert_eq!(sent([(10, 40, 0.2, -60.), lost(-20.), lost(-30.)]), (0, true));
    }

    /// The thread that hands the move of a turn in is not put back among the
    /// others before it has done so; that of any other search is.
    #[cfg(windows)]
    #[test]
    fn a_turn_stays_ahead_until_its_answer() {
        let (kwg, klv, view) = small();
        kwg.word_map();
        let other = View { scores: [7, 0], ..view.clone() };
        let after = |view: &View| {
            let before = Ahead::now();
            _ = solve(&kwg, &klv, view, &Settings { threads: 3, passes: Some(2), ..Default::default() }, |_| ());
            Ahead::now() - before
        };
        std::thread::scope(|scope| {
            scope.spawn(|| {
                assert_eq!(after(&view), 0);
                let board = Arc::new(published::Board::for_root(&view));
                published::with(&board, || {
                    assert_eq!(after(&other), 0);
                    assert!(after(&view) > 0);
                });
            });
        });
    }

    #[test]
    fn a_panic_stops_a_thread_in_its_task() {
        let (kwg, klv, view) = small();
        kwg.word_map();
        crate::player::crew::linger::stops(|| _ = solve(&kwg, &klv, &view, &Settings { threads: 3, ..Default::default() }, |_| ()));
    }

    /// What a slot holds between the two halves of another thread's write is
    /// weighed too.
    #[test]
    fn a_half_written_end_has_a_worth() {
        let old = End { played: -7, won: false, chance: 20_000, open: 0, solved: None }.pack();
        let new = End { played: -7, won: false, chance: 20_000, open: 0, solved: Some(Solved { cap: 32_000, half: Some(0), spread: -9 }) }.pack();
        let torn = old >> 64 << 64 | u128::from(new as u64);
        assert!(End::unpack(torn).solved.unwrap().cap == 0 && End::worth(torn) < End::worth(new));
    }

    /// Twelve threads on two lines of a shelf: every write evicts, and every
    /// thread reads what another is writing. None may panic, and a name gives
    /// back only what was stored under it.
    #[test]
    fn threads_meet_on_a_small_shelf() {
        let shelf = state::Shelf::new(2);
        let end = |name: u64, solved: bool| End {
            played: name as i32 - 8,
            won: false,
            chance: 20_000,
            open: name as u8,
            solved: solved.then_some(Solved { cap: 1_000 << (name % 6), half: (name % 2 == 0).then_some(name as i64 % 3), spread: 3 * name as i32 }),
        };
        std::thread::scope(|scope| {
            for thread in 1..=12u64 {
                let (shelf, end) = (&shelf, &end);
                scope.spawn(move || {
                    let mut x = thread;
                    for _ in 0..200_000 {
                        x ^= x << 13;
                        x ^= x >> 7;
                        x ^= x << 17;
                        let name = x >> 8 & 15;
                        let key = [(name + 1).wrapping_mul(0x9e37_79b9_7f4a_7c15), (name + 1).wrapping_mul(0xd6e8_feb8_6659_fd93)];
                        if let Some(v) = shelf.get(key).map(End::unpack) {
                            assert!(v == end(name, false) || v == end(name, true), "{name} gave {v:?}");
                        }
                        shelf.put(key, end(name, x >> 20 & 1 == 0).pack(), End::worth);
                    }
                });
            }
        });
    }

    /// At the deadline and on a stop, whatever the threads are doing.
    #[test]
    #[ignore = "set CRAB_KWG and CRAB_KLV"]
    fn answers_on_time_with_a_thread_missing() {
        let (kwg, klv) = lexicon();
        kwg.word_map();
        DAWDLE.store(true, Relaxed);
        for (position, bag) in [(TONE, 4), (FILM, 3), (ACID, 2)] {
            let view = cgp(position, bag);
            let told = AtomicBool::new(false);
            let ms = |n| Duration::from_millis(n);
            let start = Instant::now();
            let r = solve(&kwg, &klv, &view, &Settings { threads: 3, deadline: Some(Deadline::from(start + ms(300))), ..Default::default() }, |_| {});
            let late = start.elapsed();
            assert!(!r.lines.is_empty() && late < ms(1_300), "{late:?} for 300 ms at bag {bag}");
            let start = Instant::now();
            let late = std::thread::scope(|scope| {
                scope.spawn(|| {
                    std::thread::sleep(ms(300));
                    told.store(true, Relaxed);
                });
                solve(&kwg, &klv, &view, &Settings { threads: 3, stop: Some(&told), ..Default::default() }, |_| {});
                start.elapsed()
            });
            assert!(late < ms(1_300), "stopped at 300 ms, back after {late:?} at bag {bag}");
        }
        DAWDLE.store(false, Relaxed);
    }

    #[test]
    fn draws_are_counted_as_physical_tiles() {
        let mut pool = [0; 27];
        (pool[0], pool[4], pool[26], pool[9]) = (3, 4, 2, 2);
        for n in 1..=4 {
            let sets = subsets(&pool, n);
            assert_eq!(sets.iter().map(|s| s.1).sum::<i64>(), choose(11, n));
            assert!(sets.iter().all(|s| count(&s.0) == n));
            for (bag, _) in &sets {
                for ours in 0..=n {
                    let all = orders(bag, ours);
                    assert_eq!(all.iter().map(|o| o.1).sum::<i64>(), factorial(n));
                    assert!(all.iter().all(|(t, _)| t[..ours].is_sorted()));
                }
            }
        }
    }

    #[test]
    fn a_win_chance_never_falls_with_the_spread() {
        for x in -200..200 {
            assert!((-200..200).map(|y| still_open(x, y)).is_sorted() && (-200..200).map(|y| still_open(y, x)).is_sorted());
        }
    }

    /// The data behind [`still_open`]: empty-bag positions reached from those
    /// in POSITIONS (one JSON object a line with `bag` and `cgp`) by random
    /// plays among the static best eight. A line a position goes to OUT: bag,
    /// board, static spread for the mover and whether it goes out and wins,
    /// then for each cap half points or -, spread and nodes. The last cap is
    /// the truth. Fit a logistic in tanh(static / 20) and tanh(spread / 45) to
    /// the solves without a result, and score it on boards left out.
    #[test]
    #[ignore = "set CRAB_KWG, CRAB_KLV, POSITIONS and OUT"]
    fn open_solves() {
        use std::{fmt::Write as _, io::Write as _};
        let (kwg, klv) = lexicon();
        let get = |k: &str, d: usize| std::env::var(k).ok().and_then(|v| v.parse().ok()).unwrap_or(d);
        let (bag, each, until) = (get("BAG", 3), get("EACH", 30), Instant::now() + Duration::from_millis(get("MS", 90_000) as u64));
        let views: Vec<View> = std::fs::read_to_string(std::env::var("POSITIONS").unwrap())
            .unwrap()
            .lines()
            .map(|l| serde_json::from_str::<serde_json::Value>(l).unwrap())
            .filter(|v| v["bag"] == bag)
            .skip(get("SKIP", 0))
            .map(|v| cgp(v["cgp"].as_str().unwrap(), bag))
            .collect();
        let out = std::sync::Mutex::new(std::fs::File::create(std::env::var("OUT").unwrap()).unwrap());
        let next = AtomicU64::new(0);
        let work = || {
            loop {
                let board = next.fetch_add(1, Relaxed) as usize;
                let Some(v) = views.get(board) else { return };
                let mut rng = crate::player::Rng::new(board as u64 + 1);
                let shared = Shared::new(Statics::new(v));
                let prepared = Prepared::new(&kwg, &v.board);
                let mut w = worker(&kwg, &klv, &shared, v, &prepared);
                let worlds = subsets(&v.unseen, bag);
                let root = Seat { rack: Tiles::of(&v.rack), scores: v.scores, scoreless: v.scoreless };
                let mut text = String::new();
                for _ in (0..each).take_while(|_| Instant::now() < until) {
                    let held = worlds[rng.below(worlds.len())].0;
                    let mut play = |ground: &mut Ground, rack: &Rack, left: usize| {
                        let field = crate::movegen::words::top_k_klv(ground.settle(), rack, left, &klv, 8);
                        let m = &field[rng.below(field.len())];
                        ground.push(m.action);
                        (m.action, m.score)
                    };
                    let row = play(&mut w.ground, &v.rack, bag);
                    let mut s = root.after(row, Tiles::of(&minus(&v.unseen, &held)), &tiles_of(&held));
                    while !s.terminal && s.left > 0 {
                        let row = play(&mut w.ground, &s.racks[s.me()].rack(), s.left.into());
                        s.play(row);
                    }
                    if !s.terminal {
                        let me = s.me();
                        let (played, won, _) = w.finder.play_out(&mut w.ground, &s);
                        write!(text, "{bag} {board} {played} {}", u8::from(won)).unwrap();
                        for cap in [1_000, 4_000, 32_000, 1_000_000] {
                            let pool = w.solver.pool();
                            let racks = [me, 1 - me].map(|seat| pool.tiles(&s.racks[seat].rack()));
                            let position = Position { racks, turn: 0, spread: s.margin(), scoreless: s.scoreless };
                            let r = w.solver.solve_on(&mut w.ground.plate, position, cap, w.hard, w.stops).unwrap();
                            let half = r.wdl.map_or("-".into(), |o| (1 + o as i64).to_string());
                            write!(text, " | {half} {} {}", r.spread.unwrap_or(r.estimate), r.nodes).unwrap();
                        }
                        text.push('\n');
                    }
                    w.ground.back_to(0);
                }
                out.lock().unwrap().write_all(text.as_bytes()).unwrap();
            }
        };
        std::thread::scope(|scope| (0..get("THREADS", 4)).for_each(|_| drop(scope.spawn(&work))));
    }

    const TONE: &str = "11GYVE/6G6I1/1iNARCHED4RE/6A6IF/6TI4JO1/7D1G1WONT/7O1R1IT1R/3VINAL1U1fAZE/6BIBE1E2F/3AURAS1LUDIC1/2KYTE1E2POD2/7R3M3/2EQUALS3S3/1OXIME9/15 AEINOOT/ 320/340 0";
    const FILM: &str = "7MARGINAL/6PE7/C1N3IN7/HOARD1NU1I5/A1E1EGOS1OBJET1/R1V2UT1OD5/R1I2LA1XI5/YA4GAYS5/1c3AE2EF4/1O3Z3SI4/1N2WO4L4/1I1HUT4I4/1T1ODE4A4/1E1V6t4/3EQUES2E4 CFILMOP/ 320/424 0";
    const ACID: &str = "1A1VODUN6J/1APE10I/2LI2B5S1V/2AN2OM3HYTE/2N1O1GO1AGON2/P1f1U2NAW2T2/REOUTFIT4HI1/E1R1W2AYE3C1/Z1M1O2GIT3K1/4R2eRA3I1/4E3R4E1/8SUDD1R1/9TEEN2/11BAIL/15 ACDEEIS/ 316/321 0";
    const STONE: &str = "7N7/6JINX5/2m4P7/2IF1TESTEEs3/2NAME9/W1UNI10/O1T1T2S7/R1I1Y2U3Q3/KRAI2IDEATIVE1/1A1B3O5FA/1D1I3R1C4V/1U1D3ABA1ORZO/1L1E3LOP4U/1A1MAYO1WE4C/1R2GONGS5H EEINOST/ 342/406 0";
    const JO: &str = "7OX1q4/1PICOTED2U4/1A4WEB1ID3/1L2KUE3ER3/1S1DE5TI3/1A1EF3W1UP3/3V1FAQIRS4/CANINE1IN6/3L1AB1O6/GYRI1ZA8/E2STERNITE3G/M2HADRON1HOLLY/O5EM6V/T2GUANO6E/e6I6S JO/ 390/378 0";

    /// Every move loses on all eight draws: (O)E by 64 points in the middle,
    /// STONE(WORK) by 24. One draw of (O)E that no proof had reached was
    /// counted at 0.4 of a win, and since nothing else could win it was played.
    #[test]
    #[ignore = "set CRAB_KWG and CRAB_KLV"]
    fn a_last_hope_is_looked_into() {
        let (kwg, klv) = lexicon();
        let v = cgp(STONE, 1);
        for threads in [1, 6] {
            // It ends by itself: 25 s on one thread beside other work.
            let settings = Settings { threads, deadline: Some((Instant::now() + Duration::from_secs(600)).into()), ..Default::default() };
            let mut told = Vec::new();
            let r = solve(&kwg, &klv, &v, &settings, |r| if r.proved { told.push(r.best().action) });
            let best = r.best();
            assert!(told.iter().all(|a| *a == best.action), "proved the best and not played: {told:?}");
            assert!(r.finished && r.proved && best.bounds == [0., 0.], "{} {:?}", text((best.action, best.score)), best.bounds);
            assert!(best.spread > -30., "{} {}", text((best.action, best.score)), best.spread);
        }
    }

    /// Values worked out by `examples/late_judge.rs`, which shares nothing
    /// above the empty-bag solver: moves that leave a tile, a pass, and moves
    /// that empty the bag.
    #[test]
    #[ignore = "set CRAB_KWG and CRAB_KLV"]
    fn exact_values_are_the_judges() {
        let (kwg, klv) = lexicon();
        let v = cgp(JO, 2);
        let shared = Shared::new(Statics::new(&v));
        let prepared = Prepared::new(&kwg, &v.board);
        let mut w = worker(&kwg, &klv, &shared, &v, &prepared);
        let rows: Vec<_> = super::super::shortlist(&kwg, &klv, &v, ALL).into_iter().map(|c| (c.action, c.score)).collect();
        let worlds: Vec<_> = subsets(&v.unseen, 2).into_iter().map(|(b, ways)| World { theirs: minus(&v.unseen, &b), bag: b, weight: ways, ways }).collect();
        let root = Root { seat: Seat { rack: Tiles::of(&v.rack), scores: v.scores, scoreless: 0 }, bag: 2, draws: false, worlds, rows };
        let mut shares: Vec<(String, f64)> = (0..root.rows.len()).map(|arm| {
            let cells = w.task(&root, &Task { arm, cells: (0..root.worlds.len()).collect(), level: LEVELS.len() - 1, want: None, proof: false, outs: false, first: None }).unwrap();
            let s = Arm::summary(&cells.into_iter().map(|c| Some(c.1)).collect::<Vec<_>>(), &root.worlds, 4, false);
            assert_eq!(s.lo, s.hi);
            (text(root.rows[arm]), s.win * 288.)
        }).collect();
        shares.sort_by(|a, b| b.1.total_cmp(&a.1));
        assert_eq!(shares.len(), 15);
        assert_eq!(shares.iter().filter(|s| (s.1 - 288.).abs() < 1e-6).count(), 6, "{shares:?}");
        for (row, value) in [("pass", 288.), ("M6O 5", 168.), ("C4O 2", 144.), ("B12O 4", 120.)] {
            assert!(shares.iter().any(|s| s.0 == row && (s.1 - value).abs() < 1e-6), "{row}: {shares:?}");
        }
    }

    /// Proved in tools/fixtures/classical12-audit/draining.md. The search it
    /// tells of answered a move that leaves tiles with nearly static replies
    /// and chose ONA, which wins at most 17 of 330 draws, over TONE's 45.5.
    #[test]
    #[ignore = "set CRAB_KWG and CRAB_KLV"]
    fn witnesses_of_the_older_search() {
        let (kwg, klv) = lexicon();
        for (position, bag, wins, loses) in [
            (TONE, 4, ("B4T C4O D4N E4E", 45.5 / 330.), "I4O I5N I6A"),
            (FILM, 3, ("J12F L12L M12M", 2. / 120.), "-"),
            (ACID, 2, ("A1A A2C A3I A4D", 28. / 36.), "-"),
        ] {
            let v = cgp(position, bag);
            let settings = Settings { threads: 6, deadline: Some((Instant::now() + Duration::from_secs(20)).into()), ..Default::default() };
            let r = solve(&kwg, &klv, &v, &settings, |_| {});
            for l in r.lines.iter().take(4) {
                eprintln!("{} {:.4} {:.4?} level {}", text((l.action, l.score)), l.win, l.bounds, l.level);
            }
            let named = r.lines.iter().find(|l| text((l.action, l.score)).starts_with(wins.0));
            if let Some(l) = named {
                assert!(l.bounds[0] <= wins.1 + 1e-9 && wins.1 <= l.bounds[1] + 1e-9, "{:?} without {}", l.bounds, wins.1);
            }
            assert!(r.best().bounds[1] + 1e-9 >= named.map_or(0., |l| l.bounds[0]), "a move certain to be worse was played");
            assert!(!text((r.best().action, r.best().score)).starts_with(loses), "{loses} was played");
        }
    }

    #[test]
    #[ignore = "set CRAB_KWG and CRAB_KLV"]
    fn fixed_work_is_the_same_on_any_thread_count() {
        let (kwg, klv) = lexicon();
        for (position, bag, passes) in [(TONE, 4, 6), (FILM, 3, 8), (ACID, 2, 10), (JO, 2, 14)] {
            let v = cgp(position, bag);
            let run = |threads| {
                let r = solve(&kwg, &klv, &v, &Settings { threads, passes: Some(passes), ..Default::default() }, |_| {});
                r.lines.iter().map(|l| (l.action, l.win.to_bits(), l.bounds.map(f64::to_bits), l.spread.to_bits(), l.level)).collect::<Vec<_>>()
            };
            let one = run(1);
            assert!(one == run(3) && one == run(8), "bag {bag}");
        }
    }

    #[test]
    #[ignore = "set CRAB_KWG and CRAB_KLV"]
    fn stops_when_told_and_always_has_a_move() {
        let (kwg, klv) = lexicon();
        kwg.word_map();
        for (position, bag) in [(TONE, 4), (FILM, 3), (ACID, 2)] {
            let v = cgp(position, bag);
            for ms in [0, 1, 20, 150] {
                for threads in [1, 6] {
                    let start = Instant::now();
                    let settings = Settings { threads, deadline: Some((start + Duration::from_millis(ms)).into()), ..Default::default() };
                    let r = solve(&kwg, &klv, &v, &settings, |_| {});
                    let late = start.elapsed().saturating_sub(Duration::from_millis(ms));
                    eprintln!("bag {bag} {ms} ms on {threads}: {late:?} late, passes {}, {}", r.passes, text((r.best().action, r.best().score)));
                    assert!(r.best().action != Action::Pass && late < Duration::from_millis(250));
                }
            }
            let stop = AtomicBool::new(false);
            std::thread::scope(|scope| {
                scope.spawn(|| {
                    std::thread::sleep(Duration::from_millis(300));
                    stop.store(true, Relaxed);
                });
                let start = Instant::now();
                let r = solve(&kwg, &klv, &v, &Settings { threads: 6, stop: Some(&stop), ..Default::default() }, |_| {});
                assert!(!r.finished && start.elapsed() < Duration::from_secs(6), "{:?}", start.elapsed());
            });
        }
    }
}
