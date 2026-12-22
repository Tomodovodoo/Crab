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
//! passes of [`PASSES`] price cells at rising effort ([`LEVELS`]): first by
//! playing the game out with static moves, then with searched replies and
//! empty-bag solves under growing node caps, and at the last levels with
//! every reply and no cap. A pass takes the moves that could still be best,
//! judged by estimate plus an allowance for what has not been looked at, so
//! a move falls behind but is never dropped, except by proof: a cell also
//! carries bounds, kept apart from its estimate, and a move whose upper bound
//! does not exceed another's lower bound is done. When every contender is
//! proved lost, the rest of the field takes their place.
//!
//! # Fixed work
//!
//! A cell, a reply and a solve are functions of the position and the level
//! only. Which cells are priced depends on answers merged in a fixed order at
//! a fixed distance behind the work ([`WINDOW`]). So a run of n passes gives
//! the same report on any number of threads.
use super::{
    DrawBag, Rng, State, View, best, clock::Deadline, count,
    endgame::v2,
    leave_term, published,
};
use crate::{
    Rack,
    belief::late::RackWeights,
    klv::Klv,
    movegen::{Action, Kwg, Prepared},
};
use crossbeam_channel::{Receiver, Sender, unbounded};
use std::{
    collections::HashMap,
    sync::{
        Mutex,
        atomic::{AtomicBool, AtomicU64, Ordering::Relaxed},
    },
    time::{Duration, Instant},
};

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
}

impl Default for Settings<'_> {
    fn default() -> Self {
        Self { threads: 1, deadline: None, passes: None, stop: None, racks: None, only: Vec::new(), draws: false }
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
    /// Lines played out with static moves, empty-bag solves and their nodes.
    pub playouts: u64,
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
    /// Node cap of an empty-bag solve. 0: played out with static moves.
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

/// How often the player to move at an empty bag wins, by the spread that an
/// estimate gives them, linear between knots. From 5,611 first empty-bag
/// positions of 260 recorded games, solved under 128,000 nodes. Static play
/// is not neutral: the mover finds better far more often than the replier.
const PLAYED: [(i32, f64); 12] = [
    (-120, 0.), (-70, 0.02), (-45, 0.035), (-30, 0.07), (-20, 0.17), (-12, 0.3), (-4, 0.43), (0, 0.7), (2, 0.9), (8, 0.95),
    (15, 0.985), (28, 1.),
];
/// The same for the last full iteration of a solve that found no proof,
/// under up to 1,000, 4,000 and more nodes.
const SEARCHED: [&[(i32, f64)]; 3] = [
    &[(-8, 0.), (0, 0.03), (15, 0.06), (20, 0.15), (25, 0.42), (31, 0.72), (40, 0.83), (52, 0.96), (62, 1.)],
    &[(-28, 0.), (-17, 0.13), (-8, 0.28), (0, 0.6), (3, 0.95), (12, 1.)],
    &[(-10, 0.), (0, 0.08), (5, 0.4), (10, 0.85), (25, 0.93), (30, 1.)],
];

fn chance(knots: &[(i32, f64)], spread: i32) -> f64 {
    let i = knots.partition_point(|k| k.0 <= spread);
    match (i.checked_sub(1).map(|i| knots[i]), knots.get(i)) {
        (None, _) => knots[0].1,
        (Some(a), None) => a.1,
        (Some(a), Some(b)) => a.1 + (b.1 - a.1) * f64::from(spread - a.0) / f64::from(b.0 - a.0),
    }
}

/// (level, moves, opponent racks) of each pass. A few leaders are looked at
/// harder before the field widens, and part of the racks before all of them:
/// with four tiles in the bag there are 330.
const PASSES: [(usize, usize, usize); 26] = [
    (0, 48, 8),
    (0, 12, 32),
    (1, 6, 8),
    (0, ALL, 8),
    (0, 64, 32),
    (1, 16, 48),
    (0, 32, ALL),
    (1, 24, 120),
    (2, 6, 48),
    (2, 12, 120),
    (1, 24, ALL),
    (3, 6, 120),
    (2, 12, ALL),
    (3, 6, ALL),
    (1, 96, ALL),
    (3, 16, ALL),
    (4, 6, ALL),
    (2, 96, ALL),
    (4, 16, ALL),
    (5, 4, ALL),
    (3, ALL, ALL),
    (5, 16, ALL),
    (4, ALL, ALL),
    (5, ALL, ALL),
    (6, ALL, ALL),
    (7, ALL, ALL),
];

/// How much of p(1 - p) a level flatters a move that leaves tiles in the bag:
/// the weaker the replies, the better such a move looks. Read off the falls
/// of the leading estimate from pass to pass over 40 recorded turns. A move
/// that empties the bag needs none: [`PLAYED`] is fitted to its result.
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

/// The orders in which the tiles of `bag` can be drawn, with counts that add
/// up to `|bag|!`. The first `ours` go to one rack, so their order does not
/// count.
fn orders(bag: &Rack, ours: usize) -> Vec<([u8; 4], i64)> {
    let tiles: Vec<u8> = tiles_of(bag);
    let n = tiles.len();
    let ours = ours.min(n);
    let mut out: Vec<([u8; 4], i64)> = Vec::new();
    let mut at = [0usize; 4];
    let mut walk = |at: &[usize; 4]| {
        let mut row = [0; 4];
        for i in 0..n {
            row[i] = tiles[at[i]];
        }
        row[..ours].sort_unstable();
        match out.iter_mut().find(|(r, _)| *r == row) {
            Some((_, k)) => *k += 1,
            None => out.push((row, 1)),
        }
    };
    fn permute(n: usize, i: usize, used: u8, at: &mut [usize; 4], walk: &mut impl FnMut(&[usize; 4])) {
        if i == n {
            return walk(at);
        }
        for j in 0..n {
            if used & (1 << j) == 0 {
                at[i] = j;
                permute(n, i + 1, used | 1 << j, at, walk);
            }
        }
    }
    permute(n, 0, 0, &mut at, &mut walk);
    out
}

fn tiles_of(rack: &Rack) -> Vec<u8> {
    rack.iter().enumerate().flat_map(|(t, &n)| std::iter::repeat_n(t as u8, n.into())).collect()
}

fn minus(a: &Rack, b: &Rack) -> Rack {
    std::array::from_fn(|i| a[i] - b[i])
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

/// What every worker may reuse: replies by information set and level, and
/// what is known of empty-bag positions. A stored answer is the one the
/// reader would have worked out, so sharing saves time and changes nothing.
#[derive(Default)]
struct Shared {
    replies: Shelf<([u64; 2], usize), Reply>,
    ends: Shelf<[u64; 2], End>,
    playouts: AtomicU64,
    solves: AtomicU64,
    nodes: AtomicU64,
}

/// A map in independently locked parts.
struct Shelf<K, V>(Vec<Mutex<HashMap<K, V>>>);

impl<K, V> Default for Shelf<K, V> {
    fn default() -> Self {
        Self((0..64).map(|_| Mutex::default()).collect())
    }
}

impl<K: Eq + std::hash::Hash, V: Copy> Shelf<K, V> {
    /// Entries kept in one part; past it answers are worked out again.
    const ROOM: usize = 1 << 15;

    fn part(&self, h: u64) -> std::sync::MutexGuard<'_, HashMap<K, V>> {
        self.0[(h >> 58) as usize].lock().unwrap_or_else(|p| p.into_inner())
    }
    fn get(&self, h: u64, key: &K) -> Option<V> {
        self.part(h).get(key).copied()
    }
    fn put(&self, h: u64, key: K, value: V) {
        let mut part = self.part(h);
        if part.len() < Self::ROOM || part.contains_key(&key) {
            part.insert(key, value);
        }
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

/// An empty-bag position, from its mover's side.
#[derive(Clone, Copy)]
struct End {
    /// Spread after static moves to the end.
    played: i32,
    /// The first of those moves goes out and wins.
    won: bool,
    solved: Option<Solved>,
}

#[derive(Clone, Copy)]
struct Solved {
    cap: u64,
    half: Option<i64>,
    spread: i32,
}

struct Worker<'a> {
    kwg: &'a Kwg,
    klv: &'a Klv,
    shared: &'a Shared,
    solver: v2::Leaves<'a>,
    hard: Instant,
    /// The caller's stop, this search's own, and the answer given without it.
    stops: [Option<&'a AtomicBool>; 3],
}

/// A board after a placement, ready for the next generator call.
struct After<'a> {
    board: [u8; 225],
    prepared: Prepared<'a>,
}

impl<'a> After<'a> {
    fn of(kwg: &'a Kwg, board: &[u8; 225], prepared: &Prepared<'a>, action: Action) -> Self {
        let mut after = Self { board: *board, prepared: prepared.clone() };
        if let Action::Place(slots) = action {
            State::place(kwg, &mut after.board, &mut after.prepared, &slots);
        }
        after
    }
}

/// The public side of a decision, and the chooser's rack.
struct Seat {
    rack: Rack,
    scores: [i32; 2],
    scoreless: u8,
}

impl<'a> Worker<'a> {
    fn over(&self) -> bool {
        self.stops.iter().flatten().any(|s| s.load(Relaxed)) || Instant::now() >= self.hard
    }

    /// The position after `row` with the other rack and the draw order known.
    fn after(&self, seat: &Seat, after: &After<'a>, row: (Action, i32), theirs: Rack, order: &[u8]) -> State<'a> {
        let mut bag = [0; 4];
        for (to, &from) in bag.iter_mut().zip(order.iter().rev()) {
            *to = from;
        }
        let mut s = State {
            kwg: self.kwg,
            board: after.board,
            prepared: after.prepared.clone(),
            racks: [seat.rack, theirs],
            bag: DrawBag::new(&bag[..order.len()]),
            scores: seat.scores,
            turn: 0,
            scoreless: seat.scoreless,
            terminal: false,
        };
        s.advance(row.0, row.1, row.0.consumed(), &mut Rng::new(0));
        s
    }

    /// Plays the replies of `level` until the bag is empty or the game over,
    /// then values the position at level `ends`, for seat 0. None when time
    /// ran out.
    fn value(&mut self, mut s: State<'a>, mut level: usize, ends: usize) -> Option<Value> {
        let mut sure = true;
        while !s.terminal && !s.bag.is_empty() {
            let reply = self.reply(&s, level)?;
            sure &= reply.sure;
            level = LEVELS[level].next;
            s.play(reply.row.0, reply.row.1, &mut Rng::new(0));
        }
        let mut v = if s.terminal { Value::known(s.scores[0] - s.scores[1]) } else { self.end(&s, ends)? };
        if !sure {
            (v.lo, v.hi) = (0, 2);
        }
        Some(v)
    }

    /// An empty-bag position for seat 0.
    fn end(&mut self, s: &State<'a>, level: usize) -> Option<Value> {
        let me = s.turn;
        let margin = s.scores[me] - s.scores[1 - me];
        let key = name(&s.board, [&s.racks[me], &s.racks[1 - me]], [margin.into(), s.scoreless.into(), 0]);
        let known = self.shared.ends.get(key[0], &key);
        let mut end = match known {
            Some(end) => end,
            None => {
                if self.over() {
                    return None;
                }
                let (played, won) = self.play_out(s);
                End { played, won, solved: None }
            }
        };
        let Effort { mut cap, window, .. } = LEVELS[level];
        if !(window[0]..=window[1]).contains(&end.played) {
            cap = 0;
        }
        // An answer found under another cap could differ from this one's.
        let fits = |s: &Solved| s.cap == cap || s.cap < cap && s.half.is_some();
        if cap > 0 && !end.won && !end.solved.as_ref().is_some_and(fits) {
            let r = self.solver.solve(&s.reply_view(), &s.prepared, cap, self.hard, self.stops)?;
            self.shared.solves.fetch_add(1, Relaxed);
            self.shared.nodes.fetch_add(r.nodes, Relaxed);
            let solved = Solved { cap, half: r.wdl.map(|o| 1 + o as i64), spread: r.spread.unwrap_or(r.estimate) };
            let first = end.solved.replace(solved);
            // Keep a proof with the lowest cap that finds it.
            if first.is_none_or(|f| f.half.is_none() || solved.half.is_some() && cap < f.cap) {
                self.shared.ends.put(key[0], key, end);
            }
        } else if known.is_none() {
            self.shared.ends.put(key[0], key, end);
        }
        let v = match end.solved.filter(|_| cap > 0) {
            _ if end.won => Value::known(end.played),
            None => Value::open(chance(&PLAYED, end.played), end.played),
            Some(Solved { half: None, spread, .. }) => {
                Value::open(chance(SEARCHED[usize::from(cap > 1_000) + usize::from(cap > 4_000)], spread), end.played)
            }
            Some(Solved { half: Some(half), .. }) => {
                let spread = [end.played.min(-1), 0, end.played.max(1)][half as usize];
                Value { spread: spread.into(), ..Value::known(half as i32 - 1) }
            }
        };
        Some(if me == 0 { v } else { v.flip() })
    }

    /// The mover's final spread under static moves, and whether the first
    /// one goes out and wins.
    fn play_out(&self, s: &State<'a>) -> (i32, bool) {
        self.shared.playouts.fetch_add(1, Relaxed);
        let me = s.turn;
        let mut s = s.clone();
        let mut won = None;
        while !s.terminal {
            let (action, score) = best(self.kwg, self.klv, &s);
            s.play(action, score, &mut Rng::new(0));
            won.get_or_insert(s.terminal && s.scores[me] > s.scores[1 - me]);
        }
        (s.scores[me] - s.scores[1 - me], won == Some(true))
    }

    /// The mover's reply at `level`: a function of what the mover can see.
    fn reply(&mut self, s: &State<'a>, level: usize) -> Option<Reply> {
        let me = s.turn;
        let mut pool = s.racks[1 - me];
        for &t in s.bag.iter() {
            pool[usize::from(t)] += 1;
        }
        let seat = Seat { rack: s.racks[me], scores: [s.scores[me], s.scores[1 - me]], scoreless: s.scoreless };
        let margin = i64::from(seat.scores[0] - seat.scores[1]);
        let named = name(&s.board, [&seat.rack, &pool], [margin, s.scoreless.into(), s.bag.len() as i64]);
        if let Some(reply) = self.shared.replies.get(named[0], &(named, level)) {
            return Some(reply);
        }
        if self.over() {
            return None;
        }
        let reply = if level == 0 {
            Reply { row: best(self.kwg, self.klv, s), sure: false, floor: 0 }
        } else {
            self.search_reply(&seat, &s.board, &s.prepared, &pool, s.bag.len(), level)?
        };
        self.shared.replies.put(named[0], (named, level), reply);
        Some(reply)
    }

    /// One reply on one split of the pool: the sum over the draw orders.
    #[allow(clippy::too_many_arguments)]
    fn split(&mut self, seat: &Seat, after: &After<'a>, row: (Action, i32), pool: &Rack, bag: &Rack, next: usize, ends: usize) -> Option<Value> {
        let theirs = minus(pool, bag);
        let mut sum = Value::default();
        let n = count(bag);
        for (order, ways) in orders(bag, takes(row.0)) {
            let s = self.after(seat, after, row, theirs, &order[..n]);
            sum.add(self.value(s, next, ends)?, ways);
        }
        Some(sum)
    }

    fn search_reply(&mut self, seat: &Seat, board: &[u8; 225], prepared: &Prepared<'a>, pool: &Rack, bag: usize, level: usize) -> Option<Reply> {
        let effort = LEVELS[level];
        let field: Vec<(Action, i32)> = crate::movegen::words::top_k(
            prepared, self.kwg.word_map(), &seat.rack, bag, leave_term(self.klv, None), effort.replies,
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
        let mut afters: Vec<Option<After<'a>>> = Vec::new();
        for (rank, &row) in field.iter().enumerate().take(ranked) {
            let after = After::of(self.kwg, board, prepared, row.0);
            let mut sum = Value::default();
            for (held, ways) in splits.iter().take(sample) {
                sum.add(self.split(seat, &after, row, pool, held, 0, 0)?, *ways);
            }
            order.push((sum.est, sum.spread, rank));
            afters.push(Some(after));
        }
        order.sort_by_key(|&(est, spread, rank)| (std::cmp::Reverse((est, spread)), rank));
        if effort.replies != ALL {
            // A reply far behind when played out is not worth its solves.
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
            let after = match afters.get_mut(rank).and_then(Option::take) {
                Some(after) => after,
                None => After::of(self.kwg, board, prepared, row.0),
            };
            trial.sort_by_key(|&i| (std::cmp::Reverse(hard[i]), i));
            let mut sum = Value { hi: whole, ..Value::default() };
            let mut cut = false;
            for &i in &trial {
                let (held, ways) = splits[i];
                let full = 2 * factorial(bag);
                let v = self.split(seat, &after, row, pool, &held, effort.next, level)?;
                hard[i] += full * PART - v.est;
                sum.add(Value { hi: v.hi - full, ..v }, ways);
                if let Some((floor, best)) = sure && (sum.hi < floor || sum.hi == floor && rank > best) {
                    cut = true;
                    break;
                }
            }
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
        for (cell, world) in cells.iter().zip(worlds) {
            let w = i128::from(world.weight);
            all += w;
            let Some(c) = cell else {
                hi += w * i128::from(full);
                continue;
            };
            lo += w * i128::from(c.value.lo);
            hi += w * i128::from(c.value.hi);
            est += w * i128::from(c.value.est);
            spread += w * i128::from(c.value.spread);
            seen += w;
            if !drains && c.level != EXACT {
                flattery += FLATTERY[c.level] * w as f64;
            }
            n += 1;
            level = level.min(c.level);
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
        }
    }
}

struct Task {
    arm: usize,
    cells: Vec<usize>,
    level: usize,
}

enum Answer {
    Priced(Vec<(usize, Cell)>),
    /// Not issued: the move was done by then.
    Skipped,
    /// Out of time.
    Cut,
}

struct Root<'a> {
    seat: Seat,
    board: [u8; 225],
    prepared: Prepared<'a>,
    bag: usize,
    /// Keep each cell's draw orders for the report.
    draws: bool,
    worlds: Vec<World>,
    rows: Vec<(Action, i32)>,
}

impl<'a> Worker<'a> {
    fn task(&mut self, root: &Root<'a>, task: &Task) -> Option<Vec<(usize, Cell)>> {
        let row = root.rows[task.arm];
        let after = After::of(self.kwg, &root.board, &root.prepared, row.0);
        task.cells.iter().map(|&i| Some((i, self.cell(root, &after, row, &root.worlds[i], task.level)?))).collect()
    }

    fn cell(&mut self, root: &Root<'a>, after: &After<'a>, row: (Action, i32), world: &World, level: usize) -> Option<Cell> {
        let bag = root.bag;
        let full = 2 * factorial(bag);
        let mut draws = orders(&world.bag, takes(row.0));
        // The first look takes a few orders where the opponent draws too.
        let every = draws.len();
        if level == 0 && every > 4 {
            let stride = every.div_ceil(3);
            draws = draws.into_iter().step_by(stride).collect();
        }
        let mut sum = Value::default();
        let mut priced = 0;
        let mut ceiling = full;
        let mut out = Vec::new();
        for (i, &(tiles, ways)) in draws.iter().enumerate() {
            let s = self.after(&root.seat, after, row, world.theirs, &tiles[..bag]);
            if i == 0 && !s.terminal && !s.bag.is_empty() {
                // The replier takes the reply worth most to them, so at
                // least `floor` over all they think possible. What of that
                // cannot lie outside the draws open to this rack, we lose.
                let left = s.bag.len();
                let reply = self.reply(&s, level)?;
                let pool = count(&s.racks[0]) + left;
                let (open, here) = (choose(pool, left) * factorial(left), choose(bag, left) * factorial(left));
                let lost = (reply.floor - 2 * (open - here)).max(0);
                ceiling = (2 * here - lost) * factorial(bag) / here;
            }
            let v = self.value(s, level, level)?;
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
        let level = if sum.lo == sum.hi {
            EXACT
        } else if takes(row.0) >= bag {
            // Levels that differ in the replies only are one level here.
            (level..LEVELS.len()).take_while(|&l| LEVELS[l].cap == LEVELS[level].cap).last().unwrap_or(level)
        } else {
            level
        };
        Some(Cell { value: sum, level, orders: out })
    }
}

/// The state of a search on its own thread: every answer passes through here
/// in a fixed order.
struct Search<'s, 'a> {
    view: &'s View,
    settings: &'s Settings<'s>,
    root: &'s Root<'a>,
    shared: &'s Shared,
    arms: Vec<Arm>,
    full: i64,
    /// The best lower bound of any move, and the move.
    floor: (i128, usize),
    tasks: Option<Sender<(usize, Task)>>,
    answers: Receiver<(usize, Answer)>,
    /// The worker of a search on one thread.
    alone: Option<Worker<'a>>,
    halt: &'s AtomicBool,
    start: Instant,
    cut: bool,
    passes: usize,
    posted: Option<Instant>,
}

impl<'a> Search<'_, 'a> {
    /// Nothing more can make this move worth more than the best one is sure of.
    fn done(&self, arm: usize) -> bool {
        self.arms[arm].sum.hi <= self.floor.0 && arm != self.floor.1
    }

    fn top_level(&self) -> usize {
        self.arms.iter().map(|a| a.sum.level).filter(|&l| l != EXACT).max().unwrap_or(0)
    }

    /// What the estimate may be off by, for want of work.
    fn doubt(&self, arm: usize, top: usize) -> f64 {
        let s = &self.arms[arm].sum;
        if s.cells == 0 {
            return 1.;
        }
        LEVEL_DOUBT * top.saturating_sub(s.level) as f64 + RACK_DOUBT * ((1. - s.priced).max(0.) / s.cells as f64).sqrt()
    }

    /// The move to play now. A move that another one is certain to match is
    /// out, unless both are exact and level; one proved lost is out while
    /// another is not; and a pass is out until its replies were searched
    /// against every rack, since static replies flatter it. The rest go by
    /// the estimate less its doubt. Spread decides between equals, and a
    /// hundred points of it outweigh half a percent that is only estimated.
    fn pick(&self) -> usize {
        let top = self.top_level();
        let hope = self.arms.iter().any(|a| a.sum.hi > 0);
        let key = |i: usize| {
            let s = &self.arms[i].sum;
            let exact = s.lo == s.hi;
            let judged = self.arms[i].row.0 != Action::Pass || s.level >= 2 && s.priced == 1.;
            let stands = if hope { s.hi > 0 && (s.hi > self.floor.0 || i == self.floor.1 || exact && s.hi == self.floor.0) } else { true };
            let worth = s.win - self.doubt(i, top) + s.spread * if exact { 1e-9 } else { 5e-5 };
            ((judged, stands), worth, s)
        };
        (0..self.arms.len())
            .max_by(|&i, &j| {
                let ((a, x, s), (b, y, t)) = (key(i), key(j));
                a.cmp(&b).then(x.total_cmp(&y)).then((s.hi > s.lo).cmp(&(t.hi > t.lo))).then(j.cmp(&i))
            })
            .expect("a legal move")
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
            Answer::Skipped => return,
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
                if new.value.lo == new.value.hi {
                    new.level = EXACT;
                }
            }
            a.cells[i] = Some(new);
        }
        a.sum = Arm::summary(&a.cells, &self.root.worlds, self.full, a.takes >= self.root.bag);
        if a.sum.lo > self.floor.0 {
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
            self.halt.store(true, Relaxed);
        }
        if published::wanted() && self.posted.is_none_or(|t| now - t > Duration::from_millis(2)) {
            self.posted = Some(now);
            self.post();
        }
    }

    fn post(&self) {
        let best = self.pick();
        let a = &self.arms[best];
        let same = a.cells.iter().all(|c| c.as_ref().is_some_and(|c| c.value.lo == self.full));
        let uniform = self.settings.racks.is_none_or(RackWeights::is_uniform);
        published::post(self.view, published::Leader {
            action: a.row.0,
            score: a.row.1,
            source: "pre-endgame",
            rounds: self.passes as u64,
            samples: a.sum.cells as u64,
            mean: a.sum.win,
            proven: same || uniform && self.proved(),
        });
    }

    fn proved(&self) -> bool {
        let best = self.pick();
        self.arms[best].sum.lo == self.floor.0 && (0..self.arms.len()).all(|i| i == best || self.arms[i].sum.hi <= self.floor.0)
    }

    /// The work of one pass: the likeliest best moves, each one's likeliest
    /// losses first, the leader's cells before the rest's. A move that empties
    /// the bag has no reply for level 1 to improve and gets level 2's solves.
    fn plan(&self, (level, width, racks): (usize, usize, usize)) -> Vec<Task> {
        let top = self.top_level().max(level);
        let mut field: Vec<usize> = (0..self.arms.len()).filter(|&i| !self.done(i)).collect();
        if self.arms.iter().any(|a| a.sum.cells > 0) {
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
        let drains = |arm: usize| self.arms[arm].takes >= self.root.bag;
        let level_of = |arm: usize| if level == 1 && drains(arm) { 2 } else { level };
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
        let task = |arm: usize, cells: &[usize]| Task { arm, cells: cells.to_vec(), level: level_of(arm) };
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
                let answer = loop {
                    match waiting.remove(&merged) {
                        Some(answer) => break answer,
                        None => {
                            let (at, answer) = self.answers.recv().expect("a worker answers every task");
                            waiting.insert(at, answer);
                        }
                    }
                };
                self.merge(arms[merged], answer);
                merged += 1;
            }
            let Some(task) = tasks.next() else { continue };
            if self.cut || self.done(task.arm) {
                waiting.insert(i, Answer::Skipped);
            } else if let Some(worker) = &mut self.alone {
                waiting.insert(i, worker.task(self.root, &task).map_or(Answer::Cut, Answer::Priced));
            } else {
                self.tasks.as_ref().expect("workers").send((i, task)).expect("workers wait for tasks");
            }
        }
    }

    fn report(&self, finished: bool) -> Report {
        let best = self.pick();
        let mut order: Vec<usize> = (0..self.arms.len()).collect();
        let top = self.top_level();
        order.sort_by(|&i, &j| {
            let (s, t) = (&self.arms[i].sum, &self.arms[j].sum);
            (j == best).cmp(&(i == best))
                .then((t.win - self.doubt(j, top)).total_cmp(&(s.win - self.doubt(i, top))))
                .then(t.spread.total_cmp(&s.spread))
                .then(i.cmp(&j))
        });
        let mass: i128 = self.root.worlds.iter().map(|w| i128::from(w.weight)).sum::<i128>() * i128::from(self.full);
        let lines = order
            .into_iter()
            .map(|i| {
                let a = &self.arms[i];
                let mut draws = Vec::new();
                if self.settings.draws {
                    for (cell, world) in a.cells.iter().zip(&self.root.worlds) {
                        draws.extend(cell.iter().flat_map(|c| &c.orders).map(|o| Draw {
                            tiles: o.tiles[..self.root.bag].to_vec(),
                            ours: a.takes.min(self.root.bag),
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
            proved: self.proved(),
            passes: self.passes,
            finished,
            playouts: self.shared.playouts.load(Relaxed),
            solves: self.shared.solves.load(Relaxed),
            nodes: self.shared.nodes.load(Relaxed),
            elapsed: self.start.elapsed(),
        }
    }
}

/// Searches `view` (one to four tiles in the bag). `on_pass` gets a report
/// after every pass but the last.
pub fn solve(kwg: &Kwg, klv: &Klv, view: &View, settings: &Settings<'_>, mut on_pass: impl FnMut(&Report)) -> Report {
    let start = Instant::now();
    let bag = count(&view.unseen) - view.opponent_rack_size;
    assert!(BAGS.contains(&bag), "the pre-endgame has one to four tiles in the bag");
    let prepared = Prepared::new(kwg, &view.board);
    let mut rows: Vec<(Action, i32)> =
        crate::movegen::words::top_k(&prepared, kwg.word_map(), &view.rack, bag, leave_term(klv, None), ALL)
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
        seat: Seat { rack: view.rack, scores: view.scores, scoreless: view.scoreless },
        board: view.board,
        prepared,
        bag,
        draws: settings.draws,
        worlds,
        rows,
    };
    let shared = Shared::default();
    let halt = AtomicBool::new(false);
    let far = start + Duration::from_secs(1 << 30);
    let hard = settings.deadline.map_or(far, |d| d.hard);
    let answered = published::answered_flag();
    let worker = || Worker { kwg, klv, shared: &shared, solver: v2::Leaves::new(kwg), hard, stops: [settings.stop, Some(&halt), answered.as_deref()] };
    let (tasks, inbox) = unbounded::<(usize, Task)>();
    let (outbox, answers) = unbounded();
    std::thread::scope(|scope| {
        let threads = settings.threads.max(1);
        if threads > 1 {
            for _ in 0..threads {
                let (inbox, outbox, root, worker) = (inbox.clone(), outbox.clone(), &root, &worker);
                scope.spawn(move || {
                    let mut worker = worker();
                    for (i, task) in inbox {
                        let answer = worker.task(root, &task).map_or(Answer::Cut, Answer::Priced);
                        if outbox.send((i, answer)).is_err() {
                            break;
                        }
                    }
                });
            }
        }
        drop((inbox, outbox));
        let mut search = Search {
            view,
            settings,
            root: &root,
            shared: &shared,
            arms,
            full,
            floor: (0, 0),
            tasks: (threads > 1).then_some(tasks),
            answers,
            alone: (threads == 1).then(&worker),
            halt: &halt,
            start,
            cut: false,
            passes: 0,
            posted: None,
        };
        let mut finished = search.arms.len() == 1 && settings.only.is_empty();
        for (i, &pass) in PASSES.iter().enumerate() {
            if finished || settings.passes.is_some_and(|n| i >= n) {
                break;
            }
            let work = search.plan(pass);
            search.run(work);
            if search.cut {
                break;
            }
            search.passes = i + 1;
            search.post();
            finished = search.proved() || i + 1 == PASSES.len();
            if !finished {
                on_pass(&search.report(false));
            }
        }
        search.report(finished)
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A CGP position with every unseen tile hidden, `bag` of them in the bag.
    fn cgp(text: &str, bag: usize) -> View {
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

    fn lexicon() -> (Kwg, Klv) {
        let read = |k: &str| std::fs::read(std::env::var(k).unwrap()).unwrap();
        (Kwg::from_bytes(&read("CRAB_KWG")).unwrap(), Klv::from_bytes(&read("CRAB_KLV")).unwrap())
    }

    /// The placed tiles alone: "E11E E13U 6".
    fn text(row: (Action, i32)) -> String {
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
        for knots in std::iter::once(&PLAYED[..]).chain(SEARCHED) {
            let line: Vec<f64> = (-200..200).map(|x| chance(knots, x)).collect();
            assert!(line.is_sorted() && line[0] == 0. && line[399] == 1.);
        }
    }

    const TONE: &str = "11GYVE/6G6I1/1iNARCHED4RE/6A6IF/6TI4JO1/7D1G1WONT/7O1R1IT1R/3VINAL1U1fAZE/6BIBE1E2F/3AURAS1LUDIC1/2KYTE1E2POD2/7R3M3/2EQUALS3S3/1OXIME9/15 AEINOOT/ 320/340 0";
    const FILM: &str = "7MARGINAL/6PE7/C1N3IN7/HOARD1NU1I5/A1E1EGOS1OBJET1/R1V2UT1OD5/R1I2LA1XI5/YA4GAYS5/1c3AE2EF4/1O3Z3SI4/1N2WO4L4/1I1HUT4I4/1T1ODE4A4/1E1V6t4/3EQUES2E4 CFILMOP/ 320/424 0";
    const ACID: &str = "1A1VODUN6J/1APE10I/2LI2B5S1V/2AN2OM3HYTE/2N1O1GO1AGON2/P1f1U2NAW2T2/REOUTFIT4HI1/E1R1W2AYE3C1/Z1M1O2GIT3K1/4R2eRA3I1/4E3R4E1/8SUDD1R1/9TEEN2/11BAIL/15 ACDEEIS/ 316/321 0";
    const JO: &str = "7OX1q4/1PICOTED2U4/1A4WEB1ID3/1L2KUE3ER3/1S1DE5TI3/1A1EF3W1UP3/3V1FAQIRS4/CANINE1IN6/3L1AB1O6/GYRI1ZA8/E2STERNITE3G/M2HADRON1HOLLY/O5EM6V/T2GUANO6E/e6I6S JO/ 390/378 0";

    /// Values worked out by `examples/late_judge.rs`, which shares nothing
    /// above the empty-bag solver: moves that leave a tile, a pass, and moves
    /// that empty the bag.
    #[test]
    #[ignore = "set CRAB_KWG and CRAB_KLV"]
    fn exact_values_are_the_judges() {
        let (kwg, klv) = lexicon();
        let v = cgp(JO, 2);
        let shared = Shared::default();
        let prepared = Prepared::new(&kwg, &v.board);
        let hard = Instant::now() + Duration::from_secs(600);
        let mut w = Worker { kwg: &kwg, klv: &klv, shared: &shared, solver: v2::Leaves::new(&kwg), hard, stops: [None; 3] };
        let rows: Vec<_> = super::super::shortlist(&kwg, &klv, &v, ALL).into_iter().map(|c| (c.action, c.score)).collect();
        let worlds: Vec<_> = subsets(&v.unseen, 2).into_iter().map(|(b, ways)| World { theirs: minus(&v.unseen, &b), bag: b, weight: ways, ways }).collect();
        let root = Root { seat: Seat { rack: v.rack, scores: v.scores, scoreless: 0 }, board: v.board, prepared, bag: 2, draws: false, worlds, rows };
        let mut shares: Vec<(String, f64)> = (0..root.rows.len()).map(|arm| {
            let cells = w.task(&root, &Task { arm, cells: (0..root.worlds.len()).collect(), level: LEVELS.len() - 1 }).unwrap();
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
                    // Starting and joining threads waits its turn on a full machine.
                    assert!(r.best().action != Action::Pass && (threads > 1 || late < Duration::from_millis(250)));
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
