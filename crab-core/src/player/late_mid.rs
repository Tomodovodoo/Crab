//! The late middle game: five tiles in the bag and up, every line played to
//! the end of the game.
//!
//! # What a move is worth
//!
//! The same as in [`super::pre_endgame`]: every player to move sees the
//! board, their rack and the pool of tiles they cannot see, and makes the one
//! move worth most over every split of that pool. So a reply is chosen for a
//! rack and a board, never for the draw order a world happens to hold, and
//! every world that reaches the same view plays the same reply.
//!
//! # How it is found
//!
//! Moves are compared on common worlds. A [`World`] is one opponent rack and
//! a draw order; the racks walk through the caller's [`RackWeights`] by a
//! low-discrepancy sequence, so every prefix covers them evenly.
//!
//! [`LEVELS`] add up instead of replacing each other. The first level plays
//! many worlds out with static moves and lets a curve fitted to solved
//! endings judge the result. Each further level measures, on fewer worlds,
//! what better replies and solved empty bags change against the level below
//! it. A move's gap to the leader is the sum of those terms, each shrunk by
//! its own noise towards what is known without it: static equity for the
//! first, no change for the others. What a level not looked at could still
//! change stays in the gap's error.
//!
//! Every pass spends its work where it is likeliest to change the move: on
//! the move and level with the largest drop in expected loss per unit of
//! work ([`Search::plan`]). A move can fall behind, but nothing is dropped.
//!
//! An analysis has more levels than a turn and no end: see [`endless`].
//!
//! Ideas owed to others: MAGPIE and Macondo play the pre-endgame out at
//! rising depth over a shrinking field, zeroberry plays late worlds to the
//! end on common draws and shrinks towards a prior. No code is theirs.
//!
//! # The answer
//!
//! The leader is who looks best after a pass. A new one may have got there on
//! few racks, and only the next pass asks it what its rivals were asked. Until
//! then the leader before it is the answer, unless that one fell far behind:
//! see [`field::answer`]. What is posted while the search runs and what it
//! returns are both that answer.
//!
//! # Fixed work
//!
//! A cell and a reply are functions of the position and the level only, and
//! a pass is planned from finished passes. So n passes give the same report
//! on any number of threads.
//!
//! # On time
//!
//! The work is done by a [`Crew`], and the caller's thread only plans, merges
//! and watches the clock. At its deadline, on a stop, and when it hands the
//! turn back, it leaves with what is merged and waits for no thread.
use super::{
    Rng, View, blocks::Blocks, clock::Deadline, count, crew::{Ahead, Crew, Desk, discard}, endgame::v2,
    pre_endgame::state::{Finder, Ground, MOST, Stand, Statics},
    published, unsearched_move,
};
use crate::{
    Rack,
    belief::late::RackWeights,
    klv::Klv,
    movegen::{Action, Cell, Kwg, Prepared},
};
use std::{
    collections::HashMap,
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, AtomicU64, Ordering::Relaxed},
    },
    time::{Duration, Instant},
};

mod endless;
mod field;
mod play;
mod points;

pub use field::{enough, has_time};
use field::{Claim, LOOK, Plan, Row, Standing, Worlds, certain, doubt, left_open, tail};
use play::{Seat, step};

/// The bags this search takes.
pub const BAGS: std::ops::RangeInclusive<usize> = 5..=14;
/// The bags at which crab-deep-v2 and the hybrid play it.
pub const PLAYED: std::ops::RangeInclusive<usize> = 5..=7;

pub struct Settings<'a> {
    pub threads: usize,
    /// None: until the move is settled, `stop`, or the last pass.
    pub deadline: Option<Deadline>,
    /// An analysis: it goes on until `stop`, on every level there is.
    pub endless: bool,
    /// Fixed work: stop after this many passes.
    pub passes: Option<usize>,
    /// Ends the search as the deadline does.
    pub stop: Option<&'a AtomicBool>,
    /// Play-outs below which the caller has a better search. With a
    /// deadline, a search that will not reach them hands the turn back after
    /// an eighth of its time ([`Report::short`]).
    pub least: Option<u64>,
    /// The opponent's possible racks. None: every physical draw counts once.
    pub racks: Option<&'a RackWeights>,
    /// The moves to compare. Empty: the search picks its field.
    pub only: Vec<Action>,
    /// Its own field is every legal move, for a search of minutes.
    pub whole: bool,
    /// The highest level a turn uses.
    pub max_level: usize,
    pub seed: u64,
}

impl Default for Settings<'_> {
    fn default() -> Self {
        Self { threads: 1, deadline: None, endless: false, passes: None, stop: None, least: None, racks: None, only: Vec::new(), whole: false, max_level: TURN - 1, seed: 0x1a7e_31d0 }
    }
}

/// What the search knows, after a pass or at its end.
#[derive(Clone, Debug)]
pub struct Report {
    /// The move to play first, then the others by estimate.
    pub lines: Vec<Line>,
    pub passes: usize,
    /// The search ended by itself, not on a deadline or a stop.
    pub finished: bool,
    /// It would not have reached [`Settings::least`]: the rest of the turn is
    /// the caller's.
    pub short: bool,
    /// The most any one rival is still expected to cost, in match points.
    pub doubt: f64,
    /// Planned work, in play-outs.
    pub work: f64,
    pub playouts: u64,
    pub replies: u64,
    pub solves: u64,
    pub nodes: u64,
    pub elapsed: Duration,
}

impl Report {
    pub fn best(&self) -> &Line {
        &self.lines[0]
    }
}

#[derive(Clone, Debug)]
pub struct Line {
    pub action: Action,
    pub score: i32,
    /// Estimated match points, 0 to 1, and the standard error.
    pub win: f64,
    pub se: f64,
    /// What the leader is ahead by, on common worlds, and its standard error
    /// with what deeper levels could still change.
    pub gap: f64,
    pub gap_se: f64,
    /// Mean final spread.
    pub spread: f64,
    /// Racks looked at, by level.
    pub cells: [usize; DEPTH],
}

#[derive(Clone, Copy)]
struct Level {
    /// (replies still in, splits of the pool each has been tried on) of each
    /// round of a reply's search. Empty: the static move.
    replies: &'static [(usize, usize)],
    /// Tiles in the bag up to which a reply is searched: [`SEARCHED`] or all.
    upto: usize,
    /// Node cap of an empty-bag solve. 0: played out with static moves.
    cap: u64,
    /// Draw orders per opponent rack.
    orders: usize,
    /// Racks of a move's first look.
    first: usize,
    /// Work of one rack in playouts, for a move that leaves tiles in the bag
    /// and for one that takes them all.
    cost: [f64; 2],
    /// What the level is known to add on average, in an even game, to a move
    /// that leaves no tile, one, two, or more in the bag.
    adds: [f64; 4],
    /// How far apart this level's term lies between two moves (SD), and its
    /// noise on one rack.
    apart: f64,
    noise: f64,
}

/// The levels of a turn, and those of an analysis.
const TURN: usize = 4;
const DEPTH: usize = TURN + 6;
/// Costs, spreads and noise measured on recorded positions at bags 5 to 7
/// (22 December 2026). A searched reply is worth 5 to 8 points of win chance
/// more than the static one. Both sides get them, so on 405 moves that came
/// to one point less on average, but to 5 more for a move that empties the
/// bag and 5 less for one that leaves one tile. Without the curve for the
/// first empty bag the second level had 7 points left to correct in place of
/// 5. The rounds of a reply's search are the best of those tried for their
/// work. The costs of the last two levels are the second one's with their
/// node caps.
const LEVELS: [Level; TURN] = [
    Level { replies: &[], upto: SEARCHED, cap: 0, orders: 1, first: 8, cost: [1.2, 1.2], adds: [0.; 4], apart: 0.10, noise: 0.44 },
    Level { replies: &[(16, 2), (8, 4), (4, 8), (2, 16)], upto: SEARCHED, cap: 1_000, orders: 4, first: 6, cost: [460., 70.], adds: [0.05, -0.045, -0.02, -0.01], apart: 0.052, noise: 0.29 },
    Level { replies: &[(24, 4), (12, 8), (6, 16), (3, 32)], upto: SEARCHED, cap: 4_000, orders: 4, first: 4, cost: [2100., 250.], adds: [0.; 4], apart: 0.035, noise: 0.18 },
    Level { replies: &LAST, upto: SEARCHED, cap: 32_000, orders: 4, first: 4, cost: [12000., 1500.], adds: [0.; 4], apart: 0.02, noise: 0.15 },
];

/// The same levels with eight tiles in the bag or more. There better play
/// moves a move's worth by 4 points at bags 8 and 9 and by 2.5 above, instead
/// of 7: 38 positions.
const HIGHER: [Level; TURN] = {
    let mut l = LEVELS;
    (l[0].apart, l[0].noise) = (0.075, 0.48);
    (l[1].apart, l[1].noise, l[1].cost, l[1].adds) = (0.035, 0.31, [280., 50.], [0., 0., -0.04, 0.]);
    (l[2].apart, l[2].noise, l[2].cost) = (0.015, 0.28, [1200., 170.]);
    (l[3].apart, l[3].noise) = (0.01, 0.2);
    l
};

/// Tiles in the bag up to which a turn searches a reply. With more, the reply
/// its search finds is no better than the static one (55 replies at 8 to 13
/// tiles: -0.02 to +0.01), with 6 or 7 it gains 2 points of win chance, with
/// fewer 5 to 7.
const SEARCHED: usize = 7;

/// How the last level of a turn searches a reply, and the levels after it:
/// each with twice the replies on twice the splits of the one before.
const LAST: [(usize, usize); 4] = [(40, 8), (20, 16), (10, 32), (5, 64)];
static MORE: [[(usize, usize); 4]; DEPTH - TURN] = {
    let mut all = [LAST; DEPTH - TURN];
    let mut n = 0;
    while n < all.len() {
        let mut round = 0;
        while round < LAST.len() {
            all[n][round] = (LAST[round].0 << (n + 1), LAST[round].1 << (n + 1));
            round += 1;
        }
        n += 1;
    }
    all
};

/// A turn's levels and those an analysis has after them. They search replies
/// at any number of tiles in the bag, and each solves an empty bag with eight
/// times the nodes. Their figures are guesses: five times the work of the
/// level before, and seven tenths of its size. No solve gets more nodes than
/// a thread does in a minute or two.
const fn endless(turn: [Level; TURN]) -> [Level; DEPTH] {
    let mut all = [turn[TURN - 1]; DEPTH];
    let mut n = 0;
    while n < DEPTH {
        if n < TURN {
            all[n] = turn[n];
        } else {
            let before = all[n - 1];
            all[n] = Level {
                replies: &MORE[n - TURN], upto: MOST, cap: if before.cap < 1 << 22 { 8 * before.cap } else { 1 << 25 }, first: 2,
                cost: [5. * before.cost[0], 5. * before.cost[1]], apart: 0.7 * before.apart, ..before
            };
        }
        n += 1;
    }
    all
}

/// The search's numbers.
struct Tuning {
    levels: [Level; DEPTH],
    higher: [Level; DEPTH],
    /// How far a reply's worth lies from what static equity says (SD), and
    /// the noise of one split.
    reply_apart: f64,
    reply_noise: f64,
    /// Work of the first pass, and the share of all work so far a later one
    /// adds.
    opening: f64,
    growth: f64,
    /// Expected loss at which a search on a clock may turn to the points, and
    /// above which one runs past its target. [`certain`] says when it is done.
    settled: f64,
    open: f64,
}

static TUNING: Tuning = Tuning {
    levels: endless(LEVELS), higher: endless(HIGHER), reply_apart: 0.09, reply_noise: 0.2, opening: 3000., growth: 0.35, settled: 2e-4, open: 4e-3,
};

/// How a level searches a reply and an empty bag: the replies tried, the most
/// splits for one of them, and the node cap.
pub fn care(level: usize) -> (usize, usize, u64) {
    let l = &TUNING.levels[level];
    (l.replies.first().map_or(0, |r| r.0), l.replies.last().map_or(0, |r| r.1), l.cap)
}

/// The chance that the player to move at the first empty bag wins, by the
/// spread that static play from there gives them: 5,611 first empty bags of
/// recorded games, solved. Better play is worth more to the first mover.
const CHANCE: [(f64, f64); 20] = [
    (-130., 0.), (-80., 0.01), (-50., 0.028), (-40., 0.044), (-31., 0.065), (-25., 0.11), (-19.5, 0.18),
    (-14.5, 0.28), (-10., 0.34), (-6., 0.41), (-2.5, 0.47), (-0.5, 0.56), (0., 0.75), (2.5, 0.90),
    (6., 0.94), (10., 0.973), (14.5, 0.988), (20., 0.994), (30., 0.998), (60., 1.),
];

pub(super) fn chance(spread: i32) -> f64 {
    let x = f64::from(spread);
    let after = CHANCE.partition_point(|k| k.0 <= x);
    match after {
        0 => 0.,
        n if n == CHANCE.len() => 1.,
        _ => {
            let ((a, p), (b, q)) = (CHANCE[after - 1], CHANCE[after]);
            p + (q - p) * (x - a) / (b - a)
        }
    }
}

/// The same after an empty-bag solve that ran out of nodes, from the static
/// spread and the solve's own estimate: logistic fits. The first is for solves
/// of 1,000 nodes; on the third of the positions that static play leaves open
/// it takes the squared error from 0.090 to 0.021. The second, for dearer
/// ones, is peg-state's fit to 117 boards (0.05 to 0.06 on boards left out,
/// at 4,000 and at 32,000 nodes).
pub(super) fn chance_searched(played: i32, estimate: i32, cap: u64) -> f64 {
    const SHORT: [f64; 9] = [-0.781, 0.52, 1.429, 1.56, -0.275, 0.633, 2.315, 1.8, -0.442];
    let bend = |x: i32, width: f64| (f64::from(x) / width).tanh();
    let (m, e) = (played, estimate);
    let sum: f64 = if cap >= 2_000 {
        -1.13 + 2.06 * bend(m, 20.) + 3.66 * bend(e, 45.)
    } else {
        let seen = [1., bend(m, 8.), bend(m, 25.), bend(m, 70.), bend(e, 8.), bend(e, 25.), bend(e, 70.), bend(e - 25, 15.), bend(m, 20.) * bend(e, 20.)];
        SHORT.iter().zip(seen).map(|(w, x)| w * x).sum()
    };
    1. / (1. + (-sum).exp())
}

fn result(spread: i32) -> f64 {
    f64::from(1 + spread.signum()) / 2.
}

/// Tiles a move draws, as far as the bag has them.
fn takes(action: Action) -> usize {
    match action {
        Action::Place(slots) => slots.iter().take_while(|&&s| s != 0).count(),
        _ => 0,
    }
}

/// A point of static equity before the first look at a move, in points of
/// spread: the slope over 409 moves of 40 positions, after two levels.
const STATIC: f64 = 1.4;

/// Match points one point of spread is worth at win chance `p`.
fn slope(p: f64, bag: usize) -> f64 {
    let p = p.clamp(0.02, 0.98);
    1.6 * p * (1. - p) / (900. + 99. * bag as f64).sqrt()
}

/// A 128-bit name for a position seen by its mover.
fn name(board: &[u8; 225], racks: [&Rack; 2], tail: [i64; 3]) -> [u64; 2] {
    let mut h = [0x9e37_79b9_7f4a_7c15u64, 0xd6e8_feb8_6659_fd93];
    let mut feed = |x: u64| {
        h[0] = (h[0].rotate_left(23) ^ x).wrapping_mul(0xff51_afd7_ed55_8ccd);
        h[1] = (h[1].rotate_left(37) ^ x).wrapping_mul(0x94d0_49bb_1331_11eb);
        h[0] ^= h[0] >> 32;
        h[1] ^= h[1] >> 29;
    };
    for bytes in [&board[..], &racks[0][..], &racks[1][..]] {
        for chunk in bytes.chunks(8) {
            let mut word = [0; 8];
            word[..chunk.len()].copy_from_slice(chunk);
            feed(u64::from_le_bytes(word));
        }
    }
    for x in tail {
        feed(x as u64);
    }
    h
}

/// What every worker may reuse. A stored answer is the one the reader would
/// have worked out, so sharing saves time and changes nothing.
struct Shared {
    statics: Statics,
    replies: Shelf<([u64; 2], usize), (Action, i32)>,
    ends: Shelf<([u64; 2], u64), (f32, i32)>,
    playouts: AtomicU64,
    searched: AtomicU64,
    solves: AtomicU64,
    nodes: AtomicU64,
}

impl Shared {
    fn new(view: &View) -> Self {
        Self {
            statics: Statics::eager(view), replies: Shelf::default(), ends: Shelf::default(), playouts: AtomicU64::default(),
            searched: AtomicU64::default(), solves: AtomicU64::default(), nodes: AtomicU64::default(),
        }
    }
}

/// A map in independently locked parts.
struct Shelf<K, V>(Vec<Mutex<HashMap<K, V>>>);

impl<K, V> Default for Shelf<K, V> {
    fn default() -> Self {
        Self((0..64).map(|_| Mutex::default()).collect())
    }
}

impl<K: Eq + std::hash::Hash, V: Copy> Shelf<K, V> {
    /// Entries kept in one part. Past it the part starts anew: a long run
    /// has little use for what it found long ago.
    const ROOM: usize = 1 << 15;

    fn part(&self, h: u64) -> std::sync::MutexGuard<'_, HashMap<K, V>> {
        self.0[(h >> 58) as usize].lock().unwrap_or_else(|p| p.into_inner())
    }
    fn get(&self, h: u64, key: &K) -> Option<V> {
        self.part(h).get(key).copied()
    }
    fn put(&self, h: u64, key: K, value: V) {
        let mut part = self.part(h);
        if part.len() >= Self::ROOM {
            part.clear();
        }
        part.insert(key, value);
    }
}

struct Worker<'a> {
    klv: &'a Klv,
    shared: &'a Shared,
    solver: v2::Leaves<'a>,
    /// The board every line is played on and taken back from.
    ground: Ground<'a>,
    finder: Finder<'a>,
    hard: Instant,
    halt: &'a AtomicBool,
}

/// All that the threads of a search work on. Nobody waits for the last of
/// them, so it is theirs, not the caller's.
struct Job {
    kwg: Kwg,
    klv: Klv,
    root: Root,
    /// Every tile that can be on a rack, ours and the unseen.
    pool: Rack,
    shared: Shared,
    hard: Instant,
    /// The search has ended.
    halt: AtomicBool,
}

impl Job {
    /// What a thread of the crew does.
    fn work(&self, desk: &Desk<Task, Done>) {
        #[cfg(test)]
        let _here = tests::AtWork::enter();
        let prepared = Prepared::from_cells(&self.kwg, self.root.cells);
        let mut worker = Worker::new(&self.kwg, &self.klv, &self.shared, &self.pool, &self.root.seat_board, &prepared, self.hard, &self.halt);
        let mut done = None;
        while let Some((i, task)) = desk.next(done.take()) {
            #[cfg(test)]
            tests::dawdle(i);
            #[cfg(test)]
            super::crew::linger::at(i, &self.halt);
            if self.halt.load(Relaxed) {
                break;
            }
            let start = Instant::now();
            let cells = worker.task(&self.root, &task);
            done = Some((i, Done { cells, time: start.elapsed() }));
        }
    }
}

impl<'a> Worker<'a> {
    #[allow(clippy::too_many_arguments)]
    fn new(
        kwg: &'a Kwg, klv: &'a Klv, shared: &'a Shared, pool: &Rack, board: &[u8; 225], prepared: &Prepared<'a>, hard: Instant, halt: &'a AtomicBool,
    ) -> Self {
        Self {
            klv,
            shared,
            solver: v2::Leaves::new(kwg, pool),
            ground: Ground::new(kwg, klv, board, prepared, &shared.statics),
            finder: Finder::new(klv, &shared.statics),
            hard,
            halt,
        }
    }

    fn over(&self) -> bool {
        self.halt.load(Relaxed) || Instant::now() >= self.hard
    }

    /// Seat 0's value of a world, both sides replying at `level`. Here and
    /// below the ground stands at `s` on entry and on return.
    fn line(&mut self, mut s: Stand, level: usize) -> Option<(f64, i32)> {
        if self.over() {
            return None;
        }
        let l = &TUNING.levels[level];
        if l.replies.is_empty() {
            return Some(self.judge(&s));
        }
        let depth = self.ground.depth();
        let value = loop {
            if s.terminal || s.left == 0 {
                break if s.terminal { Some(self.settle(&s)) } else { self.end(&s, l.cap) };
            }
            let row = if usize::from(s.left) > l.upto { Some(self.finder.best(&mut self.ground, &s)) } else { self.reply(&s, level) };
            let Some(row) = row else { break None };
            self.ground.push(row.0);
            step(&mut s, row);
        };
        self.ground.back_to(depth);
        value
    }

    /// An empty-bag position, solved where static play leaves it open.
    fn end(&mut self, s: &Stand, cap: u64) -> Option<(f64, i32)> {
        let me = s.me();
        let seen = |(p, spread): (f64, i32)| if me == 0 { (p, spread) } else { (1. - p, -spread) };
        let racks = [me, 1 - me].map(|seat| s.racks[seat].rack());
        let key = name(&self.ground.plate.tiles, [&racks[0], &racks[1]], [s.margin().into(), s.scoreless.into(), 0]);
        if let Some((p, spread)) = self.shared.ends.get(key[0], &(key, cap)) {
            return Some(seen((p.into(), spread)));
        }
        let (p, spread) = seen(self.settle(s));
        let found = if (0.015..0.99).contains(&p) {
            let pool = self.solver.pool();
            let position = v2::Position { racks: racks.map(|r| pool.tiles(&r)), turn: 0, spread: s.margin(), scoreless: s.scoreless };
            let r = self.solver.solve_on(&mut self.ground.plate, position, cap, self.hard, [Some(self.halt), None, None])?;
            self.shared.solves.fetch_add(1, Relaxed);
            self.shared.nodes.fetch_add(r.nodes, Relaxed);
            match r.wdl {
                Some(o) => (f64::from(1 + o as i32) / 2., spread),
                None => (chance_searched(spread, r.estimate, cap), r.estimate),
            }
        } else {
            (p, spread)
        };
        self.shared.ends.put(key[0], (key, cap), (found.0 as f32, found.1));
        // As a reader of the cache would see it.
        Some(seen((f64::from(found.0 as f32), found.1)))
    }

    /// The mover's reply at `level`: a function of what the mover can see.
    fn reply(&mut self, s: &Stand, level: usize) -> Option<(Action, i32)> {
        let me = s.me();
        let pool = (s.racks[1 - me] + s.bag()).rack();
        let seat = Seat { rack: s.racks[me].rack(), scores: [s.scores[me], s.scores[1 - me]], scoreless: s.scoreless };
        let named = name(&self.ground.plate.tiles, [&seat.rack, &pool], [s.margin().into(), s.scoreless.into(), s.left.into()]);
        if let Some(row) = self.shared.replies.get(named[0], &(named, level)) {
            return Some(row);
        }
        if self.over() {
            return None;
        }
        self.shared.searched.fetch_add(1, Relaxed);
        let row = self.search_reply(&seat, &pool, s.left.into(), TUNING.levels[level].replies, named[0])?;
        self.shared.replies.put(named[0], (named, level), row);
        Some(row)
    }

    /// The static moves and what each is worth on splits of the pool, as many
    /// moves and splits as `rounds` ask for.
    fn search_reply(&mut self, seat: &Seat, pool: &Rack, bag: usize, rounds: &[(usize, usize)], seed: u64) -> Option<(Action, i32)> {
        let field = self.field(&seat.rack, bag, rounds[0].0);
        if field.len() == 1 {
            return Some((field[0].0, field[0].1));
        }
        let depth = self.ground.depth();
        let mut splits = Splits::new(pool, bag, seed);
        let mut sums = vec![0.; field.len()];
        let mut live: Vec<usize> = (0..field.len()).collect();
        let mut tried = 0;
        for &(keep, total) in rounds {
            live.truncate(keep);
            if live.len() == 1 {
                break;
            }
            // With one tile in the bag a block holds every split.
            let total = if bag == 1 { total.min(count(pool)) } else { total };
            let these: Vec<_> = (tried..total).map(|_| splits.next()).collect();
            for &i in &live {
                let row = (field[i].0, field[i].1);
                self.ground.push(row.0);
                for (theirs, order) in &these {
                    if self.over() {
                        self.ground.back_to(depth);
                        return None;
                    }
                    sums[i] += self.judge(&seat.after(row, theirs, &order[..bag])).0;
                }
                self.ground.back_to(depth);
            }
            tried = tried.max(total);
            let n = tried as f64;
            let p = live.iter().map(|&i| sums[i]).sum::<f64>() / (n * live.len() as f64);
            let slope = slope(p, bag);
            let level = p - live.iter().map(|&i| slope * f64::from(field[i].2)).sum::<f64>() / live.len() as f64;
            let noise = if bag == 1 { TUNING.reply_noise * (1. - (n - 1.) / (count(pool) - 1) as f64).max(0.).sqrt() } else { TUNING.reply_noise };
            let apart = TUNING.reply_apart.powi(2);
            let trust = apart / (apart + noise.powi(2) / n);
            let worth = |i: usize| {
                let prior = level + slope * f64::from(field[i].2);
                prior + trust * (sums[i] / n - prior)
            };
            live.sort_by(|&i, &j| worth(j).total_cmp(&worth(i)).then(i.cmp(&j)));
        }
        Some((field[live[0]].0, field[live[0]].1))
    }

    /// The first `n` moves by static equity: move, score, equity.
    fn field(&mut self, rack: &Rack, bag: usize, n: usize) -> Vec<(Action, i32, f32)> {
        crate::movegen::words::top_k_klv(self.ground.settle(), rack, bag, self.klv, n)
            .into_iter()
            .map(|m| (m.action, m.score, m.equity))
            .collect()
    }

    /// One move, already on the ground, on one opponent rack: what `level`
    /// adds to the level below, in match points and in spread, over the
    /// level's draw orders.
    fn cell(&mut self, root: &Root, row: (Action, i32), at: usize, level: usize) -> Option<[f32; 2]> {
        let world = root.worlds.at(at);
        // The order counts only while tiles stay in the bag.
        let orders = if takes(row.0) >= root.bag { 1 } else { TUNING.levels[level].orders };
        let mut sum = [0.; 2];
        for k in 0..orders {
            let mut bag = world.bag;
            bag[..root.bag].rotate_left(k * root.bag / orders);
            let s = root.seat.after(row, &world.theirs, &bag[..root.bag]);
            if level > 0 {
                let low = self.line(s, level - 1)?;
                sum[0] -= low.0;
                sum[1] -= f64::from(low.1);
            }
            let high = self.line(s, level)?;
            sum[0] += high.0;
            sum[1] += f64::from(high.1);
        }
        Some(sum.map(|x| (x / orders as f64) as f32))
    }

    fn task(&mut self, root: &Root, task: &Task) -> Option<Vec<[f32; 2]>> {
        let row = root.rows[task.arm];
        self.ground.push(row.0);
        let cells = (task.from..task.to).map(|at| self.cell(root, (row.0, row.1), at, task.level)).collect();
        self.ground.pop();
        cells
    }
}

/// Splits of a pool into a rack and an ordered bag. Each block of as many
/// splits as the pool has tiles puts every tile in every place once.
struct Splits {
    tiles: Vec<u8>,
    bag: usize,
    at: usize,
    rng: Rng,
}

impl Splits {
    fn new(pool: &Rack, bag: usize, seed: u64) -> Self {
        let tiles = pool.iter().enumerate().flat_map(|(t, &n)| std::iter::repeat_n(t as u8, n.into())).collect();
        Self { tiles, bag, at: 0, rng: Rng::new(seed) }
    }

    fn next(&mut self) -> (Rack, [u8; MOST]) {
        let n = self.tiles.len();
        if self.at % n == 0 {
            self.rng.shuffle(&mut self.tiles);
        }
        let mut bag = [0; MOST];
        let mut theirs = [0; 27];
        for i in 0..n {
            let t = self.tiles[(self.at + i) % n];
            if i < self.bag { bag[i] = t } else { theirs[usize::from(t)] += 1 }
        }
        self.at += 1;
        (theirs, bag)
    }
}

struct Root {
    seat: Seat,
    seat_board: [u8; 225],
    cells: [[Cell; 225]; 2],
    bag: usize,
    worlds: Worlds,
    /// The moves compared.
    rows: Vec<Row>,
}

struct Task {
    arm: usize,
    level: usize,
    from: usize,
    to: usize,
}

/// Racks one by one up to 1,024, then 512 blocks to a doubling.
const RACKS: Blocks = Blocks(512);

/// What a level added on the racks of a block: how many are in, and the sums
/// of their match points and spreads.
#[derive(Clone, Copy, Default)]
struct Sum {
    n: u64,
    x: [f64; 2],
}

/// A move, and what each level added on the racks looked at, by block.
struct Arm {
    steps: [Vec<Sum>; DEPTH],
    /// The move's mean at each level with the luck of its racks taken out.
    mean: [f64; DEPTH],
    /// Against the leader.
    gap: f64,
    /// Variance of each term on one rack, noise and all.
    noise: [f64; DEPTH],
}

impl Arm {
    /// The blocks of a level that are complete: number, racks and sums.
    fn known(&self, level: usize) -> impl Iterator<Item = (usize, f64, [f64; 2])> + '_ {
        self.steps[level].iter().enumerate().filter(|(b, s)| s.n == RACKS.size(*b)).map(|(b, s)| (b, s.n as f64, s.x))
    }

    /// Racks looked at, by level.
    fn cells(&self) -> [usize; DEPTH] {
        std::array::from_fn(|l| self.known(l).map(|k| k.1 as usize).sum())
    }

    fn add(&mut self, level: usize, from: usize, cells: &[[f32; 2]]) {
        let steps = &mut self.steps[level];
        for (at, x) in (from..).zip(cells) {
            let b = RACKS.of(at as u64);
            if b >= steps.len() {
                steps.resize(b + 1, Sum::default());
            }
            let sum = &mut steps[b];
            sum.n += 1;
            sum.x.iter_mut().zip(x).for_each(|(sum, x)| *sum += f64::from(*x));
        }
    }
}

/// A task done: its racks, unless it was cut short, and the time it took.
struct Done {
    cells: Option<Vec<[f32; 2]>>,
    time: Duration,
}

/// When the search looks at how far it will get.
struct Look {
    at: Instant,
    /// The end it plans for, and the play-outs it needs by then.
    end: Instant,
    least: u64,
}

/// Half a point of win chance: in an analysis moves closer than this do not
/// trade places while the racks cannot tell them apart.
const KEEP_PLACE: f64 = 0.005;

struct Search<'s> {
    view: &'s View,
    settings: &'s Settings<'s>,
    job: &'s Job,
    levels: &'static [Level; DEPTH],
    crew: Crew<Task, Done>,
    arms: Vec<Arm>,
    lead: usize,
    /// The move to play if the turn ends now: see [`field::answer`].
    answer: usize,
    /// The leader's win chance: what a point of equity is worth hangs on it.
    chance: f64,
    /// See [`Search::apart`].
    apart: [f64; DEPTH],
    /// What each rack brings at each level, whatever the move.
    luck: [Vec<f64>; DEPTH],
    start: Instant,
    /// Until it is past.
    look: Option<Look>,
    /// The first pass was done, with so many play-outs: threads start and
    /// caches fill in it.
    warm: (Instant, u64),
    /// How long the last pass took to be summed up.
    summing: Duration,
    cut: bool,
    short: bool,
    passes: usize,
    spent: f64,
}

/// However the search ends, also by a panic, its threads stop at their next
/// look and not only after their task.
impl Drop for Search<'_> {
    fn drop(&mut self) {
        self.job.halt.store(true, Relaxed);
    }
}

impl Search<'_> {
    /// How many racks both moves were tried on at a level, and the variance
    /// of their difference on one rack. It leans on the level's usual one
    /// while racks are few.
    fn pair(&self, arm: usize, lead: usize, level: usize) -> (usize, f64) {
        const USUAL: f64 = 6.;
        let (mut n, mut blocks, mut sum, mut squares) = (0., 0., 0., 0.);
        let whole = |b: usize, s: &Sum| s.n == RACKS.size(b);
        for (b, (x, y)) in self.arms[arm].steps[level].iter().zip(&self.arms[lead].steps[level]).enumerate() {
            if whole(b, x) && whole(b, y) {
                let (d, size) = (x.x[0] - y.x[0], x.n as f64);
                n += size;
                blocks += 1.;
                sum += d;
                squares += d * d / size;
            }
        }
        let usual = (self.levels[level].noise * self.swing()).powi(2);
        let about = if n == 0. { 0. } else { (squares - sum * sum / n).max(0.) };
        (n as usize, (about + USUAL * usual) / ((blocks - 1f64).max(0.) + USUAL))
    }

    /// `arm`'s worth less the leader's, and each term's variance on one rack.
    fn against(&self, arm: usize, lead: usize) -> (f64, [f64; DEPTH]) {
        let mut worth = 0.;
        let noise = std::array::from_fn(|level| {
            let (n, noise) = self.pair(arm, lead, level);
            let mean = self.arms[arm].mean[level] - self.arms[lead].mean[level];
            let prior = self.expected(arm, lead, level);
            let trust = 1. - left_open(self.apart(level), noise, n) / self.apart(level);
            worth += prior + trust * (mean - prior);
            noise
        });
        (worth, noise)
    }

    /// How much there is to win or lose here: 1 in an even game, near 0 in a
    /// decided one. Differences between moves shrink with it.
    fn swing(&self) -> f64 {
        2. * (self.chance * (1. - self.chance)).max(0.0025).sqrt()
    }

    /// How far a level's term lies apart between two moves (variance).
    fn apart(&self, level: usize) -> f64 {
        self.apart[level]
    }

    /// Learns that from the moves tried on enough racks: how far their terms
    /// lie from what was expected, less what noise explains. It leans on the
    /// usual figure while moves are few.
    fn learn(&mut self) {
        if self.settings.endless {
            return self.learn_all();
        }
        const USUAL: f64 = 10.;
        const ENOUGH: usize = 6;
        let cells: Vec<[usize; DEPTH]> = self.arms.iter().map(Arm::cells).collect();
        for level in 0..DEPTH {
            let usual = (self.levels[level].apart * self.swing()).powi(2);
            let mut off = Vec::new();
            let mut noise = 0.;
            for i in (0..self.arms.len()).filter(|&i| i != self.lead && cells[i][level] >= ENOUGH) {
                let expected = self.expected(i, self.lead, level);
                // Moves far behind say nothing about those in question.
                if level > 0 || expected > -0.2 * self.swing() {
                    let (n, each) = self.pair(i, self.lead, level);
                    off.push(self.arms[i].mean[level] - self.arms[self.lead].mean[level] - expected);
                    // Half of a pair's noise is the leader's, common to all.
                    noise += each / n.max(1) as f64 / 2.;
                }
            }
            let n = off.len() as f64;
            let mut found = usual;
            if n >= 2. {
                let mean = off.iter().sum::<f64>() / n;
                let around = off.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / (n - 1.) - noise / n;
                found = (USUAL * usual + (n - 1.) * around.max(0.)) / (USUAL + n - 1.);
            }
            self.apart[level] = found.clamp(usual / 9., usual * 4.);
        }
    }

    /// Splits every level's values into what the move is worth and what the
    /// rack brings, by least squares over all moves and racks tried. Moves
    /// tried on different racks then compare the same way whichever pair is
    /// looked at. It goes on from the last pass's split.
    fn settle_means(&mut self) {
        const ROUNDS: usize = 24;
        /// Far below what any move is known to.
        const STILL: f64 = 1e-5;
        for level in 0..DEPTH {
            let most = self.arms.iter().map(|a| a.steps[level].len()).max().unwrap_or(0);
            let luck = &mut self.luck[level];
            luck.resize(most, 0.);
            for round in 0..ROUNDS {
                let mut sum = vec![(0., 0.); most];
                let mut moved = 0f64;
                for a in &mut self.arms {
                    let (mut own, mut n) = (0., 0.);
                    for (b, racks, x) in a.known(level) {
                        own += x[0] - racks * luck[b];
                        n += racks;
                    }
                    let mean = if n > 0. { own / n } else { 0. };
                    moved = moved.max((mean - a.mean[level]).abs());
                    a.mean[level] = mean;
                    for (b, racks, x) in a.known(level) {
                        sum[b].0 += x[0] - racks * mean;
                        sum[b].1 += racks;
                    }
                }
                if round > 1 && moved < STILL {
                    break;
                }
                // The luck of all racks is nothing on the whole.
                for (l, (x, n)) in luck.iter_mut().zip(sum) {
                    *l = if n > 0. { x / n } else { 0. };
                }
                let all = if most == 0 { 1 } else { RACKS.end(most - 1) } as f64;
                let mean = luck.iter().enumerate().map(|(b, l)| RACKS.size(b) as f64 * l).sum::<f64>() / all;
                luck.iter_mut().for_each(|l| *l -= mean);
            }
        }
    }

    /// What `arm`'s term at a level is expected to be against `lead`'s before
    /// it is measured. All levels together expect what static equity says, so
    /// the first is expected to miss what the others add: without a sample
    /// the static order stands.
    fn expected(&self, arm: usize, lead: usize, level: usize) -> f64 {
        let adds = |level| self.adds(arm, level) - self.adds(lead, level);
        if level == 0 {
            let equity = |i: usize| f64::from(self.job.root.rows[i].2);
            STATIC * slope(self.chance, self.job.root.bag) * (equity(arm) - equity(lead)) - (1..DEPTH).map(adds).sum::<f64>()
        } else {
            adds(level)
        }
    }

    /// What a level is expected to add to a move it was not tried on.
    fn adds(&self, arm: usize, level: usize) -> f64 {
        let left = self.job.root.bag.saturating_sub(takes(self.job.root.rows[arm].0));
        self.levels[level].adds[left.min(3)] * self.swing()
    }

    /// The move takes every tile in the bag.
    fn drains(&self, arm: usize) -> bool {
        takes(self.job.root.rows[arm].0) >= self.job.root.bag
    }

    /// Brings the leader and every gap up to date. In an analysis the leader
    /// keeps its place until a rival is ahead by one error of the racks they
    /// were tried on, or by [`KEEP_PLACE`] if that is less.
    fn rank(&mut self) {
        self.settle_means();
        self.learn();
        for turn in 0..4 {
            let mut next = (self.lead, 1e-9);
            for i in 0..self.arms.len() {
                let (worth, noise) = self.against(i, self.lead);
                self.arms[i].gap = if i == self.lead { 0. } else { -worth };
                self.arms[i].noise = noise;
                // A pass has to earn it.
                let unearned = self.job.root.rows[i].0 == Action::Pass && self.arms[i].cells()[0] < self.levels[0].first;
                let keeps = self.settings.endless && worth <= self.sampling(i).min(KEEP_PLACE);
                if i != self.lead && worth > next.1 && !unearned && !keeps {
                    next = (i, worth);
                }
            }
            // The gaps are left standing against the leader named.
            if next.0 == self.lead || turn == 3 {
                break;
            }
            self.lead = next.0;
        }
        // The best of many moves looks better than it is: lean on an even game
        // while its racks are few.
        let n = self.arms[self.lead].cells()[0] as f64;
        if n > 0. {
            self.chance = (self.value().0 * n + 0.5 * 8.) / (n + 8.);
        }
        // An analysis has its own rule for a change of leader, above.
        if self.settings.endless {
            self.answer = self.lead;
        } else if self.answer != self.lead {
            let claims: Vec<Claim> = (0..self.arms.len())
                .map(|i| Claim { gap: self.arms[i].gap, error: self.variance(i).sqrt(), cells: self.arms[i].cells() })
                .collect();
            self.answer = field::answer(&claims, self.lead, self.answer);
        }
    }

    /// The leader's own worth and standard error, all levels added up.
    fn value(&self) -> (f64, f64) {
        let lead = &self.arms[self.lead];
        let (mut worth, mut variance) = (0., 0.);
        for level in 0..=self.top() {
            let mean = lead.mean[level];
            let (n, blocks, squares) = lead.known(level)
                .fold((0., 0., 0.), |(n, blocks, sum), (_, racks, x)| (n + racks, blocks + 1., sum + (x[0] - racks * mean).powi(2) / racks));
            let (n, noise) = (n as usize, (squares + 6. * self.levels[level].noise.powi(2)) / (blocks + 6.));
            if level == 0 {
                worth += mean;
                variance += noise / n.max(1) as f64;
            } else {
                let prior = self.adds(self.lead, level);
                let open = left_open(self.apart(level), noise, n);
                worth += prior + (1. - open / self.apart(level)) * (mean - prior);
                variance += open;
            }
        }
        (worth.clamp(0., 1.), variance.sqrt())
    }

    /// How uncertain a move's gap is, by the racks it and the leader have both
    /// looked at.
    fn variance(&self, arm: usize) -> f64 {
        let (cells, lead) = (self.arms[arm].cells(), self.arms[self.lead].cells());
        (0..=self.top()).map(|l| left_open(self.apart(l), self.arms[arm].noise[l], cells[l].min(lead[l]))).sum()
    }

    /// The part of that error which more of the same racks would take away.
    fn sampling(&self, arm: usize) -> f64 {
        let (cells, lead) = (self.arms[arm].cells(), self.arms[self.lead].cells());
        (0..=self.top()).map(|l| {
            let open = left_open(self.apart(l), self.arms[arm].noise[l], cells[l].min(lead[l]));
            open * (1. - open / self.apart(l))
        }).sum::<f64>().sqrt()
    }

    fn top(&self) -> usize {
        if self.settings.endless { DEPTH - 1 } else { self.settings.max_level.min(TURN - 1) }
    }

    /// The most any rival is still expected to cost.
    fn doubt(&self) -> f64 {
        (0..self.arms.len())
            .filter(|&i| i != self.lead)
            .map(|i| doubt(self.arms[i].gap, self.variance(i)))
            .fold(0., f64::max)
    }

    /// The work of one pass. `allowed`: what the clock has room for.
    fn plan(&mut self, allowed: f64) -> Vec<Task> {
        let budget = TUNING.opening.max(self.spent * TUNING.growth).min(allowed);
        let moves: Vec<Standing> = self.arms.iter().enumerate().map(|(i, a)| Standing {
            gap: a.gap,
            noise: a.noise,
            cells: a.cells(),
            cost: self.levels.each_ref().map(|l| l.cost[usize::from(self.drains(i))]),
        }).collect();
        let plan = Plan {
            moves: &moves,
            lead: self.lead,
            apart: self.apart,
            first: self.levels.each_ref().map(|l| l.first),
            top: self.top(),
            opening: self.passes == 0,
        };
        let (cells, spent) = plan.spend(budget);
        self.spent += spent;
        let mut tasks = Vec::new();
        for level in (0..DEPTH).rev() {
            let size = if level == 0 { 16 } else { 1 };
            let most = cells.iter().map(|c| c[level]).max().unwrap_or(0);
            // The same racks for every move before the next ones, so that a
            // pass cut short leaves pairs.
            for chunk in 0..most.div_ceil(size) {
                for (arm, m) in moves.iter().enumerate() {
                    let (from, to) = ((chunk * size).max(m.cells[level]), ((chunk + 1) * size).min(cells[arm][level]));
                    if from < to {
                        tasks.push(Task { arm, level, from, to });
                    }
                }
            }
        }
        tasks
    }


    fn playouts(&self) -> u64 {
        self.job.shared.playouts.load(Relaxed)
    }

    /// The time is up, or nobody waits for the answer.
    fn over(&self, until: Instant) -> bool {
        self.settings.stop.is_some_and(|s| s.load(Relaxed)) || Instant::now() >= until
    }

    /// Once, when it is time to look: whether the turn is too short for the
    /// play-outs asked for.
    fn falls_short(&mut self) -> bool {
        let now = Instant::now();
        let Some(look) = self.look.take_if(|l| now >= l.at) else { return false };
        let done = self.playouts();
        let steady = self.passes > 0 && now - self.warm.0 >= (look.at - self.start) / 2;
        let (since, before) = if steady { self.warm } else { (self.start, 0) };
        let rate = (done - before) as f64 / (now - since).as_secs_f64().max(1e-6);
        self.short = done as f64 + rate * look.end.saturating_duration_since(now).as_secs_f64() < look.least as f64;
        self.short
    }

    /// Does the tasks, or as many as are done by `until`.
    fn run(&mut self, tasks: Vec<Task>, until: Instant) {
        let places: Vec<(usize, usize, usize)> = tasks.iter().map(|t| (t.arm, t.level, t.from)).collect();
        let mut left = tasks.len();
        for (i, task) in tasks.into_iter().enumerate() {
            self.crew.give(i, task);
        }
        while left > 0 {
            let next = self.look.as_ref().map_or(until, |l| l.at.min(until));
            if let Some(answer) = self.crew.next(next, || self.over(next)) {
                self.merge(places[answer.0], answer.1);
                left -= 1;
            } else if self.falls_short() || self.over(until) {
                self.cut = true;
                self.job.halt.store(true, Relaxed);
                while let Some(answer) = self.crew.ready() {
                    self.merge(places[answer.0], answer.1);
                }
                return;
            }
        }
    }

    /// What a task found of `arm` at `level` from rack `from` on.
    fn merge(&mut self, (arm, level, from): (usize, usize, usize), done: Done) {
        match done.cells {
            Some(cells) => self.arms[arm].add(level, from, &cells),
            None => self.cut = true,
        }
    }

    /// `settled`: nothing more will be looked at, and not for want of time.
    fn post(&self, settled: bool) {
        if published::wanted() {
            let play = self.play();
            let (action, score, _) = self.job.root.rows[play];
            // Of every level, as an analysis counts them.
            let samples = self.arms[play].cells().iter().sum::<usize>() as u64;
            let mean = (self.chance - self.arms[self.answer].gap).clamp(0., 1.);
            let leader = published::Leader {
                action, score, source: "late-mid", rounds: self.passes as u64, samples, mean, proven: false,
            };
            if settled { published::settle(self.view, leader) } else { published::post(self.view, leader) }
            published::table(self.view, "late-mid", self.passes as u64, || self.arms.iter().zip(&self.job.root.rows).map(|(a, row)| published::Row {
                action: row.0, score: row.1, win: (self.chance - a.gap).clamp(0., 1.),
                samples: a.cells().iter().sum::<usize>() as u64, racing: true,
            }).collect());
        }
    }

    fn report(&self, finished: bool) -> Report {
        let mut order: Vec<usize> = (0..self.arms.len()).collect();
        let play = self.play();
        order.sort_by(|&i, &j| (j == play).cmp(&(i == play)).then(self.arms[i].gap.total_cmp(&self.arms[j].gap)).then(i.cmp(&j)));
        let (win, se) = self.value();
        let spread = |i: usize| {
            let of = |level: usize| {
                let (n, sum) = self.arms[i].known(level).fold((0., 0.), |(n, sum), (_, racks, x)| (n + racks, sum + x[1]));
                sum / f64::max(n, 1.)
            };
            (0..DEPTH).map(of).sum::<f64>()
        };
        let lines = order
            .into_iter()
            .map(|i| {
                let (action, score, _) = self.job.root.rows[i];
                let a = &self.arms[i];
                let gap_se = if i == self.lead { 0. } else { self.variance(i).sqrt() };
                Line { action, score, win: (win - a.gap).clamp(0., 1.), se: if i == self.lead { se } else { se.hypot(gap_se) }, gap: a.gap, gap_se, spread: spread(i), cells: a.cells() }
            })
            .collect();
        Report {
            lines,
            passes: self.passes,
            finished,
            short: self.short,
            doubt: self.doubt(),
            work: self.spent,
            playouts: self.playouts(),
            replies: self.job.shared.searched.load(Relaxed),
            solves: self.job.shared.solves.load(Relaxed),
            nodes: self.job.shared.nodes.load(Relaxed),
            elapsed: self.start.elapsed(),
        }
    }
}

/// Whether the search is done: its choice is certain, the leader is the
/// answer, and no points of a decided game are left to look at. A clock
/// changes nothing in that.
fn done(passes: usize, doubt: f64, caught_up: bool, points_left: bool) -> bool {
    passes > 0 && certain(doubt) && caught_up && !points_left
}

/// Whether the move at the end is the answer to the question, however few
/// racks that took: nothing held before it counts against it. The search
/// ended by itself, or its clock ran out while it only made sure (`clocked`).
/// A leader that has not caught up settles nothing.
fn settles(finished: bool, clocked: bool, doubt: f64, caught_up: bool) -> bool {
    caught_up && (finished || clocked && doubt <= TUNING.settled)
}

/// Searches `view` (five to fourteen tiles in the bag). `on_pass` gets a
/// report after every pass but the last.
pub fn solve(kwg: &Kwg, klv: &Klv, view: &View, settings: &Settings<'_>, mut on_pass: impl FnMut(&Report)) -> Report {
    let start = Instant::now();
    // Until this returns: dropped last.
    let mut ahead = Ahead::to_the_answer(view);
    let bag = count(&view.unseen) - view.opponent_rack_size;
    assert!(BAGS.contains(&bag), "the late middle game has 5 to 14 tiles in the bag");
    if published::wanted() {
        let (action, score) = unsearched_move(kwg, klv, view);
        published::post(view, published::Leader { action, score, source: "late-mid", rounds: 0, samples: 0, mean: 0.5, proven: false });
    }
    let prepared = Prepared::new(kwg, &view.board);
    let mut rows: Vec<Row> =
        crate::movegen::words::top_k_klv(&prepared, &view.rack, bag, klv, usize::MAX)
            .into_iter()
            .map(|m| (m.action, m.score, m.equity))
            .collect();
    if !settings.only.is_empty() {
        rows.retain(|r| settings.only.contains(&r.0));
        assert!(!rows.is_empty(), "no legal move among those asked for");
    } else if !settings.whole {
        rows = field::choose(rows, field::width(settings.threads.max(1), settings.deadline.as_ref()));
    }
    // Without a sample the move is the static one, and never a pass.
    let lead = rows.iter().position(|r| r.0 != Action::Pass).unwrap_or(0);
    let levels = if bag > SEARCHED { &TUNING.higher } else { &TUNING.levels };
    let arms = rows.iter().map(|_| Arm { steps: Default::default(), mean: [0.; DEPTH], gap: 0., noise: levels.each_ref().map(|l| l.noise.powi(2)) }).collect();
    let margin = f64::from(view.scores[0] - view.scores[1]);
    let root = Root {
        seat: Seat { rack: view.rack, scores: view.scores, scoreless: view.scoreless },
        seat_board: view.board,
        cells: prepared.cells,
        bag,
        worlds: Worlds::new(view, settings.racks, settings.seed),
        rows,
    };
    let far = start + Duration::from_secs(1 << 30);
    let threads = settings.threads.max(1);
    let job = Arc::new(Job {
        kwg: kwg.clone(),
        klv: klv.clone(),
        root,
        pool: std::array::from_fn(|t| view.rack[t] + view.unseen[t]),
        shared: Shared::new(view),
        hard: settings.deadline.map_or(far, |d| d.hard),
        halt: AtomicBool::new(false),
    });
    let mut search = Search {
        view,
        settings,
        job: &job,
        levels,
        crew: Crew::start(threads, &job, Job::work),
        arms,
        lead,
        answer: lead,
        chance: tail(-(margin + 5.) / (900. + 99. * bag as f64).sqrt()).clamp(0.05, 0.95),
        apart: [0.; DEPTH],
        luck: Default::default(),
        start,
        look: settings.least.zip(settings.deadline).map(|(least, d)| Look { at: start + d.target.saturating_duration_since(start) / LOOK, end: d.target, least }),
        warm: (start, 0),
        summing: Duration::ZERO,
        cut: false,
        short: false,
        passes: 0,
        spent: 0.,
    };
    search.rank();
    let mut finished = false;
    if settings.endless {
        search.go_on(&mut on_pass);
    }
    while !settings.endless && !settings.passes.is_some_and(|n| search.passes >= n) {
        let doubt = search.doubt();
        let settled = doubt <= TUNING.settled && search.passes > 0;
        // In a decided game the points come next, and then the search goes on
        // until its choice is certain.
        let wider = if settled && settings.deadline.is_some() { search.wider() } else { Vec::new() };
        if done(search.passes, doubt, search.answer == search.lead, !wider.is_empty()) {
            finished = true;
            break;
        }
        if search.falls_short() {
            break;
        }
        let (mut until, mut allowed) = (far, f64::INFINITY);
        if let Some(d) = settings.deadline {
            // Room to sum up what the pass brings, which is more than before.
            until = d.until(doubt > TUNING.open).checked_sub(search.summing * 2).unwrap_or(start);
            // The next pass ends with the time, or with the look, by the speed
            // so far.
            let left = search.look.as_ref().map_or(until, |l| l.at).saturating_duration_since(Instant::now()).as_secs_f64().max(1e-3);
            allowed = if search.passes == 0 { 250. * threads as f64 } else { search.spent * left / start.elapsed().as_secs_f64() };
        }
        if search.over(until) {
            break;
        }
        let work = if wider.is_empty() { search.plan(allowed) } else { wider };
        // Only where more racks say nothing new.
        if work.is_empty() {
            finished = true;
            break;
        }
        #[cfg(test)]
        let work = tests::cut(search.passes, work, &mut search.cut);
        search.run(work, until);
        if search.short {
            break;
        }
        let summing = Instant::now();
        search.rank();
        search.passes += usize::from(!search.cut);
        if search.passes == 1 {
            search.warm = (Instant::now(), search.playouts());
        }
        search.post(false);
        search.summing = summing.elapsed();
        if search.cut {
            break;
        }
        on_pass(&search.report(false));
    }
    if search.passes > 0 && settles(finished, settings.deadline.is_some() && !search.short, search.doubt(), search.answer == search.lead) {
        search.post(true);
    }
    let report = search.report(finished);
    if report.short {
        ahead.no_answer();
    }
    // Nothing is freed on the caller's clock.
    let arms = std::mem::take(&mut search.arms);
    drop(search);
    discard((arms, job));
    report
}

#[cfg(test)]
mod tests;
