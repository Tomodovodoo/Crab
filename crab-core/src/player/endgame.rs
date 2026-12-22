//! Empty-bag alpha-beta search. A completed iteration publishes its entire PV.
//! Only a search with no heuristic leaves can certify the terminal spread.
#[cfg(test)]
use super::{Rng, State};
use super::{View, count};
use crate::movegen::{Action, Hand, Kwg, Prepared, Supply};
pub mod v2;

use std::{
    collections::HashMap,
    rc::Rc,
    sync::atomic::{AtomicBool, Ordering as AtomicOrdering},
    time::Instant,
};

#[derive(Debug)]
pub struct Outcome {
    pub pv: Vec<(Action, i32)>,
    pub spread: i32,
    pub solved: bool,
    pub depth: usize,
    pub nodes: u64,
}

// The board dictionary verifies all 225 bytes on every fingerprint hit.
pub(super) struct Board<'k> {
    tiles: [u8; 225],
    prepared: Box<Prepared<'k>>,
    lane_ids: [u64; 30],
    id: u64,
    hash: u64,
    undo: Vec<(u16, crate::movegen::Cell)>,
}

/// The tiles in `before` that `now` no longer holds, as physical tiles.
fn spent(before: Hand, now: Hand) -> ([u8; 7], usize) {
    let count = |h: Hand, bit: u32| (0..3).map(|j| ((h.planes[j] >> bit) & 1) << j).sum::<u32>();
    let (mut out, mut n) = ([0; 7], 0);
    let mut letters = before.natural_letters();
    while letters != 0 {
        let bit = letters.trailing_zeros();
        letters &= letters - 1;
        let gone = count(before, bit) - count(now, bit);
        for _ in 0..gone {
            out[n] = bit as u8 - 1;
            n += 1;
        }
    }
    (out, n)
}

fn square_hash(q: usize, t: u8) -> u64 {
    let mut x = (((q as u64) << 8) + u64::from(t)).wrapping_mul(0x9e3779b97f4a7c15);
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d049bb133111eb);
    x ^ (x >> 31)
}

struct Mark {
    id: u64,
    hash: u64,
    lanes: [u64; 30],
    changes: usize,
}

impl Board<'_> {
    fn pop(&mut self, slots: &[u16; 7], mark: Mark) {
        for (square, _) in crate::lanes::placed_tiles(slots) {
            self.tiles[square] = 0;
        }
        for (index, cell) in self.undo.drain(mark.changes..) {
            let i = index as usize;
            self.prepared.cells[i / 225][i % 225] = cell;
        }
        self.id = mark.id;
        self.hash = mark.hash;
        self.lane_ids = mark.lanes;
    }
}

#[derive(Clone, Copy)]
struct Position {
    racks: [Hand; 2],
    /// Each side's rack before its last move: a lane walked with that rack
    /// yields this side's rows on the unchanged lane by filtering.
    before: [Hand; 2],
    turn: usize,
    spread: i32,
    scoreless: u8,
}

impl Position {
    // Without a rack blank, each placement scores and resets the pass count.
    // Let A and B be the mover's best placement value and the opponent's best
    // placement value (both in the mover's coordinates), and S the pass-out
    // settlement. With two scoreless turns left, f(S) = max(A, min(B, S)).
    // Another pair gives f(f(S)) = f(S). One extra turn gives f(max(A,S)) = f(S).
    // A player preferring to place after two passes could place immediately.
    fn after_pass(self) -> u8 {
        if self.scoreless < 4
            && (self.racks[0].natural_letters() | self.racks[1].natural_letters()) & (1 << 27) == 0
        {
            5
        } else {
            self.scoreless + 1
        }
    }
}

#[derive(Clone, Copy)]
struct Move {
    row: (Action, i32),
    // From the mover's perspective: score plus the settled rack difference
    // (the same rack difference the horizon evaluation uses).
    swing: i32,
    leave: Hand,
}

// The board here precedes both sibling moves. A placement can change an
// out only by taking one of its squares or extending a word through one
// of them. Mark the first vacant square in each direction. If that square
// belongs to the out, the ray from that tile covers the rest of the word.
pub(super) struct OutWitness {
    needed: [u64; 4],
    pub(super) score: i32,
}

impl OutWitness {
    pub(super) fn new(board: &[u8; 225], slots: [u16; 7], score: i32) -> Self {
        let mut needed = [0; 4];
        let mut mark = |q: usize| needed[q / 64] |= 1 << (q % 64);
        for (q, _) in crate::lanes::placed_tiles(&slots) {
            mark(q);
            for vertical in [false, true] {
                for forward in [false, true] {
                    let mut p = q;
                    while let Some(next) = crate::movegen::step(p, vertical, forward) {
                        if board[next] == 0 {
                            mark(next);
                            break;
                        }
                        p = next;
                    }
                }
            }
        }
        Self { needed, score }
    }

    pub(super) fn survives(&self, action: Action) -> bool {
        let Action::Place(slots) = action else {
            return true;
        };
        crate::lanes::placed_tiles(&slots).all(|(q, _)| self.needed[q / 64] & (1 << (q % 64)) == 0)
    }
}

type Moves = Rc<[Move]>;

enum Generated {
    Moves(Moves),
    Cutoff(Move),
}

#[derive(Clone, Copy, Hash, Eq, PartialEq)]
struct Key {
    board: u64,
    racks: [Hand; 2],
    turn: usize,
    scoreless: u8,
}

#[derive(Clone, Copy)]
struct Entry {
    depth: usize,
    swing: i32,
    bound: std::cmp::Ordering, // Less = upper, Equal = exact, Greater = lower
    first: (Action, i32),
    horizon: bool,
}

impl Key {
    fn hash(self) -> u64 {
        let mut h = self.board.wrapping_mul(0x9e3779b97f4a7c15);
        for i in 0..3 {
            let planes =
                u64::from(self.racks[0].planes[i]) | u64::from(self.racks[1].planes[i]) << 32;
            h = (h ^ planes).wrapping_mul(0xd6e8feb86659fd93);
            h ^= h >> 32;
        }
        h ^= (self.turn as u64 * 8 + u64::from(self.scoreless)).wrapping_mul(0x9e3779b97f4a7c15);
        h ^ (h >> 29)
    }
}

// Each shard grows independently so expanding the table never requires
// rehashing a million slots on the playing clock. A hit checks the complete
// position identity before using any bound.
#[derive(Default)]
struct Shard {
    slots: Vec<Option<(Key, Entry)>>,
    used: usize,
}
struct Table(Box<[Shard]>);
impl Table {
    fn new() -> Self {
        Self((0..256).map(|_| Shard::default()).collect())
    }
    fn get(&self, key: &Key) -> Option<&Entry> {
        let h = key.hash();
        let slots = &self.0[h as u8 as usize].slots;
        if slots.is_empty() {
            return None;
        }
        slots[((h >> 8) as usize) & (slots.len() - 1)]
            .as_ref()
            .filter(|(stored, _)| stored == key)
            .map(|(_, value)| value)
    }
    fn insert(&mut self, key: Key, value: Entry) {
        let h = key.hash();
        let shard = &mut self.0[h as u8 as usize];
        let n = shard.slots.len();
        if n == 0 || (n < 4096 && shard.used * 4 >= n * 3) {
            let size = (n * 2).max(4);
            let mut larger = vec![None; size];
            for (k, v) in shard.slots.drain(..).flatten() {
                larger[(k.hash() >> 8) as usize & (size - 1)] = Some((k, v));
            }
            shard.slots = larger;
        }
        let mask = shard.slots.len() - 1;
        let slot = &mut shard.slots[((h >> 8) as usize) & mask];
        if let Some((old_key, old)) = slot {
            if *old_key == key && !old.horizon && value.horizon {
                return;
            }
        } else {
            shard.used += 1;
        }
        *slot = Some((key, value));
    }
}

pub(super) struct Search<'k> {
    kwg: &'k Kwg,
    table: Table,
    // Rack points of the opponent affect settlement and move ordering.
    // Include them when sharing generated rows across sampled empty leaves.
    moves: HashMap<(u64, Hand, u8), Moves>,
    cached_rows: usize,
    lane_moves: HashMap<(u64, Hand), std::ops::Range<usize>>,
    lane_rows: Vec<(Action, i32, Hand)>,
    lane_scratch: Vec<(Action, i32, Hand)>,
    lane_serial: u64,
    boards: HashMap<u16, (u64, usize)>,
    board_tiles: Vec<[u8; 225]>,
    board_serial: u64,
    deadline: Instant,
    pv: Vec<Vec<(Action, i32)>>,
    cancelled: Option<&'k AtomicBool>,
    horizon_visits: u64,
    nodes: u64,
}

/// Match play only needs the sign of the terminal spread. Parallel workers
/// can exclude a proved loss from the fallback even if the root is incomplete.
pub struct MatchOutcome {
    pub best: (Action, i32),
    /// Spread from the last completed spread iteration, before the WDL probe.
    pub spread_estimate: i32,
    pub outcome: Option<std::cmp::Ordering>,
    pub nodes: u64,
    pub depth: usize,
}

/// A score bound or heuristic spread can accompany a leaf's WDL certificate.
pub(super) struct LeafValue {
    pub(super) spread_estimate: i32,
    pub(super) outcome: Option<std::cmp::Ordering>,
    pub(super) nodes: u64,
    pub(super) depth: usize,
}

impl<'k> Search<'k> {
    pub(super) fn new(kwg: &'k Kwg, deadline: Instant) -> Self {
        Self {
            kwg,
            deadline,
            moves: HashMap::new(),
            table: Table::new(),
            cached_rows: 0,
            lane_moves: HashMap::new(),
            lane_rows: Vec::new(),
            lane_scratch: Vec::new(),
            lane_serial: 0,
            boards: HashMap::new(),
            board_tiles: Vec::new(),
            board_serial: 0,
            pv: Vec::new(),
            cancelled: None,
            horizon_visits: 0,
            nodes: 0,
        }
    }

    fn board_id(&mut self, tiles: &[u8; 225], hash: u64) -> u64 {
        use std::collections::hash_map::Entry;
        match self.boards.entry(hash as u16) {
            Entry::Occupied(mut slot) => {
                let (id, index) = slot.get_mut();
                let stored = &mut self.board_tiles[*index];
                if stored != tiles {
                    self.board_serial += 1;
                    *id = self.board_serial;
                    *stored = *tiles;
                }
                *id
            }
            Entry::Vacant(slot) => {
                self.board_serial += 1;
                slot.insert((self.board_serial, self.board_tiles.len()));
                self.board_tiles.push(*tiles);
                self.board_serial
            }
        }
    }

    pub(super) fn root(&mut self, tiles: [u8; 225]) -> Board<'k> {
        let hash = tiles
            .iter()
            .enumerate()
            .filter(|(_, t)| **t != 0)
            .fold(0, |h, (q, &t)| h ^ square_hash(q, t));
        self.lane_serial += 30;
        Board {
            id: self.board_id(&tiles, hash),
            hash,
            tiles,
            prepared: Box::new(Prepared::new(self.kwg, &tiles)),
            lane_ids: std::array::from_fn(|i| self.lane_serial + i as u64),
            undo: Vec::new(),
        }
    }

    fn push(&mut self, board: &mut Board, slots: &[u16; 7]) -> Mark {
        let mark = Mark {
            id: board.id,
            hash: board.hash,
            lanes: board.lane_ids,
            changes: board.undo.len(),
        };
        for (q, t) in crate::lanes::placed_tiles(slots) {
            debug_assert_eq!(board.tiles[q], 0);
            board.tiles[q] = t;
            board.hash ^= square_hash(q, t);
        }
        board.id = self.board_id(&board.tiles, board.hash);
        let dirty = crate::lanes::update_cells_record(
            self.kwg,
            &board.tiles,
            &mut board.prepared.cells,
            slots,
            |axis, q, old| board.undo.push(((axis * 225 + q) as u16, old)),
        );
        self.lane_serial += 30;
        for i in dirty.iter() {
            board.lane_ids[i] = self.lane_serial + i as u64;
        }
        mark
    }

    pub(super) fn cancel_on(&mut self, flag: &'k AtomicBool) {
        self.cancelled = Some(flag);
    }

    pub(super) fn set_deadline(&mut self, deadline: Instant) {
        self.deadline = deadline;
    }

    fn expired(&self) -> bool {
        Instant::now() >= self.deadline
            || self
                .cancelled
                .is_some_and(|flag| flag.load(AtomicOrdering::Relaxed))
    }

    fn moves_for(
        &mut self,
        board: &Board,
        state: Position,
        beta: i32,
        leaf: bool,
    ) -> Option<Generated> {
        crate::profile_scope!(Movegen);
        let me = state.turn;
        let key = (board.id, state.racks[me], state.racks[1 - me].points);
        if let Some(moves) = self.moves.get(&key) {
            return Some(Generated::Moves(Rc::clone(moves)));
        }
        let (prep, ids) = (&board.prepared, &board.lane_ids);
        let opponent = i32::from(state.racks[1 - me].points);
        let pass = Move {
            row: (Action::Pass, 0),
            swing: opponent - i32::from(state.racks[me].points),
            leave: state.racks[me],
        };
        let cuts = |m: Move| {
            (leaf || m.leave.natural_letters() == 0 || state.scoreless == 5 && m.row.1 == 0)
                && state.spread + m.swing >= beta
        };
        if cuts(pass) {
            return Some(Generated::Cutoff(pass));
        }
        let mut moves = vec![(0, pass)];
        let hand = state.racks[me];
        if hand.planes[0].is_power_of_two() && hand.planes[1] | hand.planes[2] == 0 {
            // Every placement goes out. Only the best settled spread can
            // improve on passing, regardless of the opponent's reply policy.
            let tile = hand.planes[0].trailing_zeros() as u8 - 1;
            if let Some(row) = prep.best_single_out(tile) {
                let swing = row.1 + 2 * opponent;
                let out = Move {
                    row,
                    swing,
                    leave: Hand {
                        planes: [0; 3],
                        points: 0,
                    },
                };
                if cuts(out) {
                    return Some(Generated::Cutoff(out));
                }
                moves.push((swing, out));
            }
        } else {
            let mut best_out: Option<Move> = None;
            for (lane, &id) in ids.iter().enumerate() {
                if self.expired() {
                    return None;
                }
                let rack = state.racks[me];
                // Lane cells include the anchor, hooks and perpendicular scores.
                // Unchanged siblings can share generated words for the same rack,
                // even when the other player's remaining rack value differs.
                let key = (id, rack);
                let rows = if let Some(range) = self.lane_moves.get(&key) {
                    &self.lane_rows[range.clone()]
                } else {
                    self.lane_scratch.clear();
                    let prior = state.before[me];
                    match self.lane_moves.get(&(id, prior)) {
                        // The walk tries letters in ascending order, then the
                        // blank, and prunes a branch only when the hand lacks
                        // its tile. The rows of a smaller hand are therefore
                        // the larger hand's rows that do not need the spent
                        // tiles, in the same order.
                        Some(range) if prior != rack => {
                            let (spent, n) = spent(prior, rack);
                            for &(action, score, leave) in &self.lane_rows[range.clone()] {
                                if let Some(leave) =
                                    spent[..n].iter().try_fold(leave, |l, &t| l.take(t))
                                {
                                    self.lane_scratch.push((action, score, leave));
                                }
                            }
                        }
                        _ => prep.walk_lane(lane, rack, |a, s, r| self.lane_scratch.push((a, s, r))),
                    }
                    #[cfg(debug_assertions)]
                    {
                        let mut fresh = Vec::new();
                        prep.walk_lane(lane, rack, |a, s, r| fresh.push((a, s, r)));
                        assert!(fresh == self.lane_scratch, "carried lane rows differ from a walk");
                    }
                    // Lane ids are never reused after a solve, so a full
                    // cache holds mostly dead entries and starts over.
                    if self.lane_moves.len() >= 32768
                        || self.lane_rows.len() + self.lane_scratch.len() > 131_072
                    {
                        self.lane_moves.clear();
                        self.lane_rows.clear();
                    }
                    let start = self.lane_rows.len();
                    self.lane_rows.extend_from_slice(&self.lane_scratch);
                    self.lane_moves.insert(key, start..self.lane_rows.len());
                    &self.lane_scratch[..]
                };
                for &(action, score, leave) in rows.iter() {
                    let out = leave.natural_letters() == 0;
                    let order = if out {
                        score + 2 * opponent
                    } else {
                        score - i32::from(leave.points)
                    };
                    let m = Move {
                        row: (action, score),
                        swing: if out { order } else { order + opponent },
                        leave,
                    };
                    if cuts(m) {
                        return Some(Generated::Cutoff(m));
                    }
                    if out {
                        if best_out.is_none_or(|old| {
                            score > old.row.1 || score == old.row.1 && action < old.row.0
                        }) {
                            best_out = Some(m);
                        }
                    } else {
                        moves.push((order, m));
                    }
                }
            }
            if let Some(m) = best_out {
                moves.push((m.swing, m));
            }
        }
        moves.sort_unstable_by_key(|(order, m)| (std::cmp::Reverse(*order), m.row.0));
        let moves: Moves = moves.into_iter().map(|(_, m)| m).collect();
        // Bound storage even on a blank-heavy position with long clocks.
        if self.moves.len() < 8192 && self.cached_rows + moves.len() <= 131_072 {
            self.cached_rows += moves.len();
            self.moves.insert(key, Rc::clone(&moves));
        }
        Some(Generated::Moves(moves))
    }

    fn visit<const CAPPED: bool, const PROOF: bool>(
        &mut self,
        board: &mut Board,
        state: Position,
        depth: usize,
        alpha: i32,
        beta: i32,
        hint: &[(Action, i32)],
        node_cap: u64,
    ) -> Option<(i32, Vec<(Action, i32)>)> {
        let (value, first) =
            self.node::<CAPPED, PROOF>(board, state, depth, alpha, beta, hint, node_cap, 0)?;
        let line = if PROOF || alpha + 1 == beta || self.pv[0].is_empty() {
            vec![first]
        } else {
            self.pv[0].clone()
        };
        Some((value, line))
    }

    fn node<const CAPPED: bool, const PROOF: bool>(
        &mut self,
        board: &mut Board,
        state: Position,
        depth: usize,
        mut alpha: i32,
        beta: i32,
        hint: &[(Action, i32)],
        node_cap: u64,
        ply: usize,
    ) -> Option<(i32, (Action, i32))> {
        if (CAPPED && self.nodes >= node_cap) || self.expired() {
            return None;
        }
        let save_line = !PROOF && alpha + 1 < beta;
        if !PROOF {
            if self.pv.len() <= ply {
                self.pv.resize_with(ply + 1, Vec::new);
            }
            self.pv[ply].clear();
        }
        self.nodes += 1;
        let me = state.turn;
        let spread = state.spread;
        let key = Key {
            board: board.id,
            racks: state.racks,
            turn: me,
            scoreless: state.scoreless,
        };
        let entry = self.table.get(&key);
        let original_alpha = alpha;
        let before = self.horizon_visits;
        // Spread searches need a full principal variation. Outcome proofs
        // only need a witness move and can reuse terminal bounds at any depth.
        if let Some(hit) = entry.filter(|e| {
            if PROOF {
                !e.horizon
            } else {
                alpha + 1 == beta && (e.depth == depth || (!e.horizon && e.depth < depth))
            }
        }) {
            let value = spread + hit.swing;
            use std::cmp::Ordering::*;
            if hit.bound == Equal
                || (hit.bound == Greater && value >= beta)
                || (hit.bound == Less && value <= alpha)
            {
                self.horizon_visits += u64::from(hit.horizon);
                return Some((value, hit.first));
            }
        }
        let preferred = hint.first().copied().or_else(|| entry.map(|e| e.first));
        let moves = match self.moves_for(board, state, beta, depth == 1)? {
            Generated::Moves(rows) => rows,
            Generated::Cutoff(m) => {
                if CAPPED && self.nodes >= node_cap {
                    return None;
                }
                self.nodes += 1;
                self.horizon_visits += u64::from(
                    m.leave.natural_letters() != 0 && !(state.scoreless == 5 && m.row.1 == 0),
                );
                if save_line {
                    self.pv[ply].push(m.row);
                }
                return Some((spread + m.swing, m.row));
            }
        };
        // A legal settlement meeting beta is a terminal lower bound.
        // Check all outs before following a high-scoring nonterminal hint.
        if PROOF
            && let Some(m) = moves.iter().find(|m| {
                (m.leave.natural_letters() == 0 || (m.row.1 == 0 && state.scoreless == 5))
                    && spread + m.swing >= beta
            })
        {
            return Some((spread + m.swing, m.row));
        }
        let first = preferred.and_then(|p| moves.iter().position(|m| m.row == p));
        let ordered = first
            .into_iter()
            .chain((0..moves.len()).filter(|&i| Some(i) != first));
        let mut best = i32::MIN;
        let mut first_row = moves[0].row;
        let mut outs: [Option<OutWitness>; 2] = [None, None];
        let opponent_tiles: u32 = state.racks[1 - me]
            .planes
            .iter()
            .enumerate()
            .map(|(bit, plane)| plane.count_ones() << bit)
            .sum();
        for (index, i) in ordered.enumerate() {
            let m = moves[i];
            let (action, score) = m.row;
            let terminal = m.leave.natural_letters() == 0 || (score == 0 && state.scoreless == 5);
            let reply = if terminal || depth == 1 {
                // Cached leaf scoring is integer arithmetic. Check the clock
                // every 16 nodes here; expansion still checks each lane.
                if (CAPPED && self.nodes >= node_cap) || (self.nodes % CLOCK_EVERY == 0 && self.expired()) {
                    return None;
                }
                self.nodes += 1;
                self.horizon_visits += u64::from(!terminal);
                -(spread + m.swing)
            } else {
                if let Some(upper) = outs.iter().flatten().find_map(|out| {
                    let upper = spread + score - out.score - 2 * i32::from(m.leave.points);
                    (upper <= alpha && out.survives(action)).then_some(upper)
                }) {
                    // A fail-low node may return this upper bound. In a
                    // full window only an improvement above alpha needs a PV.
                    if index as u64 % CLOCK_EVERY == 0 && self.expired() {
                        return None;
                    }
                    if upper > best {
                        best = upper;
                        first_row = m.row;
                    }
                    continue;
                }
                let undo = match action {
                    Action::Place(slots) => Some((slots, self.push(board, &slots))),
                    Action::Pass => None,
                    Action::Exchange(_) => unreachable!("empty bag"),
                };
                let mut racks = state.racks;
                racks[me] = m.leave;
                let mut prior = state.before;
                prior[me] = state.racks[me];
                let child = Position {
                    racks,
                    before: prior,
                    turn: 1 - me,
                    spread: -spread - score,
                    scoreless: if action == Action::Pass {
                        state.after_pass()
                    } else if score == 0 {
                        state.scoreless + 1
                    } else {
                        0
                    },
                };
                let next_hint = if hint.first() == Some(&m.row) {
                    &hint[1..]
                } else {
                    &[]
                };
                let scout = index > 0 && alpha + 1 < beta;
                let window = if scout { alpha + 1 } else { beta };
                let searched = (|| {
                    let result = self.node::<CAPPED, PROOF>(
                        board,
                        child,
                        depth - 1,
                        -window,
                        -alpha,
                        next_hint,
                        node_cap,
                        ply + 1,
                    )?;
                    if scout && -result.0 > alpha && -result.0 < beta {
                        self.node::<CAPPED, PROOF>(
                            board,
                            child,
                            depth - 1,
                            -beta,
                            -alpha,
                            next_hint,
                            node_cap,
                            ply + 1,
                        )
                    } else {
                        Some(result)
                    }
                })();
                if let Some((slots, mark)) = undo {
                    board.pop(&slots, mark);
                }
                let (value, (reply, points)) = searched?;
                if let Action::Place(slots) = reply
                    && slots.iter().take_while(|&&s| s != 0).count() as u32 == opponent_tiles
                    && outs[1].as_ref().is_none_or(|out| points > out.score)
                {
                    let out = OutWitness::new(&board.tiles, slots, points);
                    if out.survives(action)
                        && !outs
                            .iter()
                            .flatten()
                            .any(|old| old.needed == out.needed && old.score >= points)
                    {
                        if outs[0].as_ref().is_none_or(|old| points >= old.score) {
                            outs[1] = outs[0].replace(out);
                        } else {
                            outs[1] = Some(out);
                        }
                    }
                }
                value
            };
            if -reply > best {
                best = -reply;
                first_row = m.row;
                if save_line {
                    let (path, children) = self.pv.split_at_mut(ply + 1);
                    let line = &mut path[ply];
                    line.clear();
                    line.push(m.row);
                    if !terminal && depth > 1 {
                        line.extend_from_slice(&children[0]);
                        if action == Action::Pass
                            && children[0].first() == Some(&(Action::Pass, 0))
                            && state.after_pass() > state.scoreless + 1
                        {
                            line.resize(6 - usize::from(state.scoreless), (Action::Pass, 0));
                        }
                    }
                }
            }
            alpha = alpha.max(best);
            if alpha >= beta {
                break;
            }
        }
        // All children needed for this bound finished. Aborted visits never store.
        {
            use std::cmp::Ordering::*;
            self.table.insert(
                key,
                Entry {
                    depth,
                    swing: best - spread,
                    bound: if best <= original_alpha {
                        Less
                    } else if best >= beta {
                        Greater
                    } else {
                        Equal
                    },
                    first: first_row,
                    horizon: self.horizon_visits != before,
                },
            );
        }
        Some((best, first_row))
    }
}

/// How many cheap leaf scorings pass between clock reads in the v1 search.
const CLOCK_EVERY: u64 = 16;

/// Solve for final spread from the actor's perspective. A timed-out result
/// carries the last completed depth and its estimate. At depth zero pass is
/// the legal fallback and the spread is the current scoreboard difference.
pub fn solve(kwg: &Kwg, view: &View, deadline: Instant) -> Outcome {
    run::<false>(kwg, view, deadline, u64::MAX)
}

/// Fixed node budget for reproducible spread targets. Only a solved result
/// certifies a terminal spread, including at a different score margin.
pub fn solve_capped(kwg: &Kwg, view: &View, deadline: Instant, nodes: u64) -> Outcome {
    assert!(nodes > 0);
    run::<true>(kwg, view, deadline, nodes)
}

/// `solve_capped` that also ends as soon as `cancel` is set, returning the
/// last completed depth as a timed-out search does.
pub fn solve_capped_cancellable(kwg: &Kwg, view: &View, deadline: Instant, nodes: u64, cancel: &AtomicBool) -> Outcome {
    assert!(nodes > 0);
    let mut search = Search::new(kwg, deadline);
    search.cancel_on(cancel);
    search.iterations::<true>(view, nodes, false).0
}

pub(super) fn run<const CAPPED: bool>(
    kwg: &Kwg,
    view: &View,
    deadline: Instant,
    node_cap: u64,
) -> Outcome {
    Search::new(kwg, deadline)
        .iterations::<CAPPED>(view, node_cap, false)
        .0
}

pub fn solve_match(kwg: &Kwg, view: &View, deadline: Instant) -> MatchOutcome {
    Search::new(kwg, deadline).match_run::<false>(view, u64::MAX)
}

/// Prove a win, draw or loss at the current scoreboard within a node budget.
pub fn solve_match_capped(kwg: &Kwg, view: &View, deadline: Instant, nodes: u64) -> MatchOutcome {
    assert!(nodes > 0);
    Search::new(kwg, deadline).match_run::<true>(view, nodes)
}

/// Keep one worker on the ordinary anytime search. Other workers test
/// disjoint root moves to terminal depth. A winning child settles the root
/// immediately; a draw or loss requires a certificate for every legal move.
pub fn solve_match_parallel(
    kwg: &Kwg,
    view: &View,
    deadline: Instant,
    threads: usize,
) -> MatchOutcome {
    if threads <= 1 {
        return solve_match(kwg, view, deadline);
    }
    let cancelled = AtomicBool::new(false);
    let mut main = Search::new(kwg, deadline);
    main.cancelled = Some(&cancelled);
    let board = main.root(view.board);
    let state = Position {
        racks: [view.rack.into(), view.unseen.into()],
            before: [view.rack.into(), view.unseen.into()],
        turn: 0,
        spread: view.scores[0] - view.scores[1],
        scoreless: view.scoreless,
    };
    let Some(Generated::Moves(moves)) = main.moves_for(&board, state, i32::MAX, false) else {
        return main.match_run::<false>(view, u64::MAX);
    };
    let moves: &[Move] = &moves;
    let workers = (threads - 1).min(moves.len());
    let depth = 6 * (1 + count(&view.rack) + count(&view.unseen));
    let witness = |worker: usize| {
        let mut solver = Search::new(kwg, deadline);
        solver.cancelled = Some(&cancelled);
        let mut pending: Vec<_> = (worker..moves.len()).step_by(workers).collect();
        let mut done = Vec::new();
        let mut nodes = 0;
        let mut limit = 128u64;
        while !pending.is_empty() && !solver.expired() {
            pending.retain(|&i| {
                if solver.expired() {
                    return true;
                }
                let m = moves[i];
                let (action, score) = m.row;
                let value = if m.leave.natural_letters() == 0
                    || (score == 0 && state.scoreless == 5)
                {
                    Some(state.spread + m.swing)
                } else {
                    let tiles = match action {
                        Action::Place(slots) => crate::lanes::apply_place(&view.board, &slots),
                        Action::Pass => view.board,
                        Action::Exchange(_) => unreachable!("empty bag"),
                    };
                    let mut child = solver.root(tiles);
                    let pos = Position {
                        racks: [m.leave, state.racks[1]],
                        before: state.racks,
                        turn: 1,
                        spread: -state.spread - score,
                        scoreless: if score == 0 { state.scoreless + 1 } else { 0 },
                    };
                    solver.nodes = 0;
                    let result =
                        solver.visit::<true, true>(&mut child, pos, depth - 1, -1, 1, &[], limit);
                    nodes += solver.nodes;
                    result.map(|(value, _)| -value)
                };
                if let Some(v) = value {
                    done.push((i, v.cmp(&0)));
                    if v > 0 {
                        cancelled.store(true, AtomicOrdering::Relaxed);
                    }
                    false
                } else {
                    true
                }
            });
            limit = limit.saturating_mul(4);
        }
        (done, nodes)
    };
    std::thread::scope(|scope| {
        let handles: Vec<_> = (0..workers)
            .map(|i| scope.spawn(move || witness(i)))
            .collect();
        let mut result = main.match_run::<false>(view, u64::MAX);
        if result.outcome.is_some() {
            cancelled.store(true, AtomicOrdering::Relaxed);
        }
        let mut proofs = Vec::new();
        for h in handles {
            let (rows, nodes) = h.join().unwrap();
            proofs.extend(rows);
            result.nodes += nodes;
        }
        if result.outcome.is_none() {
            apply_root_proofs(&mut result, moves, &proofs);
        }
        result
    })
}

fn apply_root_proofs(
    result: &mut MatchOutcome,
    moves: &[Move],
    proofs: &[(usize, std::cmp::Ordering)],
) {
    use std::cmp::Ordering::*;
    let Some(&(index, best)) = proofs.iter().max_by_key(|&&(i, w)| (w, std::cmp::Reverse(i))) else {
        return;
    };
    if best == Greater || proofs.len() == moves.len() {
        result.outcome = Some(best);
        if best != Less {
            result.best = moves[index].row;
        }
        return;
    }
    // A partial root has no certified value. A proved loss, however, is
    // dominated in match points by every unresolved move and by a proved draw.
    if proofs.iter().any(|&(i, w)| w == Less && moves[i].row == result.best) {
        let replacement = if best == Equal {
            index
        } else {
            let mut lost = vec![false; moves.len()];
            for &(i, _) in proofs {
                lost[i] = true;
            }
            lost.iter().position(|&v| !v).expect("partial root")
        };
        result.best = moves[replacement].row;
    }
}

type MatchProof = ((Action, i32), i32);

impl Search<'_> {
    /// A postdraw leaf needs only its value. Try a direct winning out or
    /// a winning out against every legal move before searching to settlement.
    pub(super) fn postdraw(&mut self, view: &View, cap: u64, estimate: bool) -> LeafValue {
        let mut board = self.root(view.board);
        self.postdraw_on(&mut board, view, cap, estimate, None)
    }

    pub(super) fn postdraw_on(
        &mut self,
        board: &mut Board,
        view: &View,
        cap: u64,
        estimate: bool,
        map: Option<&crate::movegen::words::WordMap>,
    ) -> LeafValue {
        debug_assert_eq!(count(&view.unseen), view.opponent_rack_size);

        let root = Position {
            racks: [view.rack.into(), view.unseen.into()],
            before: [view.rack.into(), view.unseen.into()],
            turn: 0,
            spread: view.scores[0] - view.scores[1],
            scoreless: view.scoreless,
        };
        let terminal = |m: &Move, pos: Position| {
            m.leave.natural_letters() == 0 || pos.scoreless == 5 && m.row.1 == 0
        };
        // Search only full-rack placements when proving a terminal reply.
        // Each surviving witness on the unchanged board can bypass a child search.
        if map.is_some() && (cap == 0 || self.expired()) {
            return LeafValue {
                outcome: None,
                spread_estimate: root.spread,
                nodes: 0,
                depth: 0,
            };
        }
        let direct_out = |board: &Board, rack: &crate::Rack| {
            map.and_then(|map| crate::movegen::words::best_out(&board.prepared, map, rack))
        };
        if let Some((_, score)) = direct_out(board, &view.rack) {
            let final_spread = root.spread + score + 2 * i32::from(root.racks[1].points);
            if final_spread > 0 {
                return LeafValue {
                    outcome: Some(std::cmp::Ordering::Greater),
                    spread_estimate: final_spread,
                    nodes: 1,
                    depth: 0,
                };
            }
        }
        let threat = direct_out(board, &view.unseen).and_then(|(action, score)| {
            if let Action::Place(slots) = action {
                Some(OutWitness::new(&board.tiles, slots, score))
            } else {
                None
            }
        });
        let mut nodes = 0;
        let mut value = None;
        if let Some(g) = self.moves_for(board, root, 1, false) {
            match g {
                Generated::Cutoff(m) => value = Some(root.spread + m.swing),
                Generated::Moves(rows) => {
                    if let Some(m) = rows
                        .iter()
                        .find(|m| terminal(m, root) && root.spread + m.swing > 0)
                    {
                        value = Some(root.spread + m.swing);
                    } else {
                        let mut upper = i32::MIN;
                        for m in rows.iter() {
                            if self.expired() || nodes >= cap {
                                upper = 1;
                                break;
                            }
                            nodes += 1;
                            if terminal(m, root) {
                                upper = upper.max(root.spread + m.swing);
                            } else {
                                if let Some(out) = &threat {
                                    let counter = -root.spread - m.row.1
                                        + out.score
                                        + 2 * i32::from(m.leave.points);
                                    if counter > 0 && out.survives(m.row.0) {
                                        upper = upper.max(-counter);
                                        continue;
                                    }
                                }
                                let undo = if let Action::Place(slots) = m.row.0 {
                                    Some((slots, self.push(board, &slots)))
                                } else {
                                    None
                                };
                                let child = Position {
                                    racks: [m.leave, root.racks[1]],
                                    before: root.racks,
                                    turn: 1,
                                    spread: -root.spread - m.row.1,
                                    scoreless: if m.row.1 == 0 { root.scoreless + 1 } else { 0 },
                                };
                                let witness = if child.scoreless < 5 && map.is_some() {
                                    direct_out(board, &view.unseen)
                                        .map(|(_, score)| {
                                            child.spread + score + 2 * i32::from(m.leave.points)
                                        })
                                        .filter(|&v| v > 0)
                                } else {
                                    match self.moves_for(board, child, 1, false) {
                                        Some(Generated::Cutoff(m)) => Some(child.spread + m.swing),
                                        Some(Generated::Moves(ms)) => ms
                                            .iter()
                                            .find(|m| {
                                                terminal(m, child) && child.spread + m.swing > 0
                                            })
                                            .map(|m| child.spread + m.swing),
                                        None => None,
                                    }
                                };
                                if let Some((slots, mark)) = undo {
                                    board.pop(&slots, mark);
                                }
                                upper = upper.max(witness.map_or(1, |score| -score));
                            }
                            if upper >= 0 {
                                break;
                            }
                        }
                        if upper < 0 {
                            value = Some(upper);
                        }
                    }
                }
            }
        }
        if value.is_none() && !estimate && nodes < cap && !self.expired() {
            let r = self.prove_on(board, view, cap - nodes);
            value = r.outcome.map(|_| r.spread_estimate);
            nodes += r.nodes;
        }
        if value.is_none() && estimate && nodes < cap && !self.expired() {
            let mut r = self.match_run::<true>(view, cap - nodes);
            r.nodes += nodes;
            return LeafValue {
                outcome: r.outcome,
                spread_estimate: r.spread_estimate,
                nodes: r.nodes,
                depth: r.depth,
            };
        }
        LeafValue {
            spread_estimate: value.unwrap_or(root.spread),
            outcome: value.map(|v| v.cmp(&0)),
            depth: 0,
            nodes,
        }
    }

    /// Use a terminal-depth window around zero when no move or principal variation is needed.
    pub(super) fn prove_on(&mut self, board: &mut Board, view: &View, cap: u64) -> LeafValue {
        let root = Position {
            racks: [view.rack.into(), view.unseen.into()],
            before: [view.rack.into(), view.unseen.into()],
            turn: 0,
            spread: view.scores[0] - view.scores[1],
            scoreless: view.scoreless,
        };
        let depth = 6 * (1 + count(&view.rack) + count(&view.unseen));
        self.nodes = 0;
        let value = self
            .node::<true, true>(board, root, depth, -1, 1, &[], cap, 0)
            .map(|(v, _)| v);
        LeafValue {
            outcome: value.map(|v| v.cmp(&0)),
            spread_estimate: value.unwrap_or(root.spread),
            nodes: self.nodes,
            depth: 0,
        }
    }

    pub(super) fn match_run<const CAPPED: bool>(
        &mut self,
        view: &View,
        node_cap: u64,
    ) -> MatchOutcome {
        let (spread, proof) = self.iterations::<CAPPED>(view, node_cap, true);
        let (best, outcome) = match proof {
            Some((_, value)) if value < 0 => (spread.pv[0], Some(std::cmp::Ordering::Less)),
            Some((action, value)) => (action, Some(value.cmp(&0))),
            None => (spread.pv[0], spread.solved.then(|| spread.spread.cmp(&0))),
        };
        MatchOutcome {
            best,
            spread_estimate: spread.spread,
            outcome,
            nodes: spread.nodes,
            depth: spread.depth,
        }
    }

    pub(super) fn iterations<const CAPPED: bool>(
        &mut self,
        view: &View,
        node_cap: u64,
        match_play: bool,
    ) -> (Outcome, Option<MatchProof>) {
        assert_eq!(
            count(&view.unseen),
            view.opponent_rack_size,
            "endgame requires an empty bag"
        );
        let mut board = self.root(view.board);
        let root = Position {
            racks: [view.rack.into(), view.unseen.into()],
            before: [view.rack.into(), view.unseen.into()],
            turn: 0,
            spread: view.scores[0] - view.scores[1],
            scoreless: view.scoreless,
        };
        let mut result = Outcome {
            pv: vec![(Action::Pass, 0)],
            spread: view.scores[0] - view.scores[1],
            solved: false,
            depth: 0,
            nodes: 0,
        };
        self.nodes = 0;
        let mut proof = None;
        // Each scoring turn consumes a tile. Six consecutive scoreless turns
        // settle the game, including any zero-point placements.
        let terminal_depth = 6 * (1 + count(&view.rack) + count(&view.unseen));
        for depth in 1.. {
            let before = self.nodes;
            self.horizon_visits = 0;
            let Some((spread, pv)) = self.visit::<CAPPED, false>(
                &mut board,
                root,
                depth,
                -i32::MAX,
                i32::MAX,
                &result.pv,
                node_cap,
            ) else {
                break;
            };
            result.pv = pv;
            result.spread = spread;
            result.depth = depth;
            // Every completed full-window root visits each legal child.
            if CAPPED
                && !match_play
                && self.horizon_visits > 0
                && self
                    .moves
                    .get(&(board.id, root.racks[0], root.racks[1].points))
                    .is_some_and(|moves| node_cap - self.nodes < 1 + moves.len() as u64)
            {
                break;
            }
            if self.horizon_visits == 0 {
                result.solved = true;
                break;
            }
            if !match_play && depth >= 2 {
                // Probe the full spread tree using the last completed line for
                // ordering. Bound the failed attempt so the next ordinary
                // iteration can still improve the move on difficult boards.
                let allowance = (self.nodes - before).saturating_mul(2);
                if allowance <= (node_cap - self.nodes) / 2 {
                    let cap = self.nodes + allowance;
                    if let Some((value, line)) = self.visit::<true, false>(
                        &mut board,
                        root,
                        terminal_depth,
                        -i32::MAX,
                        i32::MAX,
                        &result.pv,
                        cap,
                    ) {
                        result.spread = value;
                        result.pv = line;
                        result.depth = terminal_depth;
                        result.solved = true;
                        break;
                    }
                }
            } else if match_play {
                // Give the proof at most the work of the completed iteration.
                // On interruption retain its spread-ranked move. Scout bounds
                // from completed subtrees survive in the shared table.
                let cap = node_cap.min(self.nodes.saturating_add(self.nodes - before));
                if let Some((value, line)) = self.visit::<true, true>(
                    &mut board,
                    root,
                    terminal_depth,
                    -1,
                    1,
                    &result.pv,
                    cap,
                ) {
                    proof = Some((line[0], value));
                    break;
                }
            }
        }
        result.nodes = self.nodes;
        (result, proof)
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;

    #[test]
    fn partial_certificates_protect_against_a_known_losing_fallback() {
        use std::cmp::Ordering::*;
        let moves = [65, 129, 193].map(|slot| Move {
            row: (Action::Place([slot, 0, 0, 0, 0, 0, 0]), 1),
            swing: 1,
            leave: [0; 27].into(),
        });
        let check = |fallback: usize, proofs: &[(usize, std::cmp::Ordering)], best: usize, outcome| {
            let mut result = MatchOutcome {
                best: moves[fallback].row,
                spread_estimate: -10,
                outcome: None,
                nodes: 100,
                depth: 2,
            };
            apply_root_proofs(&mut result, &moves, proofs);
            assert_eq!((result.best, result.outcome), (moves[best].row, outcome));
        };
        check(0, &[(0, Less), (2, Equal)], 2, None);
        check(0, &[(0, Less), (1, Less)], 2, None);
        check(0, &[(2, Equal)], 0, None);
        check(0, &[(1, Greater)], 1, Some(Greater));
        check(1, &[(0, Less), (1, Less), (2, Equal)], 2, Some(Equal));
        check(1, &[(0, Less), (1, Less), (2, Less)], 1, Some(Less));
    }

    #[test]
    fn out_witness_covers_word_extensions_and_crosses() {
        let mut board = [0; 225];
        let center = 112;
        board[center] = 1;
        board[center + 2] = 128 | 2;
        board[center + 3] = 4;
        board[center + 1 - 15] = 5;
        let slot = |q: usize| ((q as u16 + 1) << 6) | 1;
        let edit = |q| Action::Place([slot(q), 0, 0, 0, 0, 0, 0]);
        let out = OutWitness::new(
            &board,
            [slot(center - 1), slot(center + 1), 0, 0, 0, 0, 0],
            32,
        );
        for q in [
            center - 2,
            center - 1,
            center + 1,
            center + 4,
            center + 1 - 30,
            center - 1 + 15,
        ] {
            assert!(!out.survives(edit(q)));
        }
        for q in [center - 3, center + 5, center + 1 - 45, center + 15] {
            assert!(out.survives(edit(q)));
        }
        assert!(out.survives(Action::Pass));
        // Restored guard: bit_planes_consume_the_same_physical_tiles_as_a_rack
        {
                for tile in 0..27 {
                    let other = (tile + 1) % 27;
                    for copies in 0..=7 {
                        let mut rack = [0; 27];
                        rack[tile] = copies;
                        rack[other] = 7 - copies;
                        let mut hand = Hand::from(rack);
                        for t in [tile, other] {
                            while rack[t] != 0 {
                                assert_ne!(hand.natural_letters() & (1 << (t + 1)), 0);
                                rack[t] -= 1;
                                hand = hand.take(t as u8).unwrap();
                                assert_eq!(hand.planes, Hand::from(rack).planes);
                                assert_eq!(i32::from(hand.points), super::super::points(&rack));
                            }
                            assert!(hand.take(t as u8).is_none());
                        }
                        assert_eq!(hand.natural_letters(), 0);
                    }
                }
        }

    }

    #[test]
    #[ignore = "requires CRAB_KWG"]
    fn singleton_placements_match_full_lane_generation() {
        let lex =
            Kwg::from_bytes(&std::fs::read(std::env::var("CRAB_KWG").unwrap()).unwrap()).unwrap();
        // The GABY / FUGUE opening from cross-tables game 55256, plus a
        // blank-valued version to exercise tied scores and blank assignments.
        let mut board = [0; 225];
        for (squares, word) in [([97, 112, 127, 142], b"GABY"), ([95, 96, 98, 99], b"FUUE")] {
            for (q, &letter) in squares.into_iter().zip(word) {
                board[q] = letter - b'A' + 1;
            }
        }
        for board in [
            [0; 225],
            board,
            board.map(|v| if v > 0 { v | 128 } else { v }),
        ] {
            let prepared = Prepared::new(&lex, &board);
            for tile in 0..27 {
                let mut rack = [0; 27];
                rack[tile] = 1;
                let mut best = None;
                for lane in 0..30 {
                    prepared.walk_lane(lane, rack, |action, score, _| {
                        best = best.max(Some((score, std::cmp::Reverse(action))));
                    });
                }
                assert_eq!(
                    prepared.best_single_out(tile as u8),
                    best.map(|(s, std::cmp::Reverse(a))| (a, s))
                );
            }
        }
    }

    // Exhaustive reference with fresh scalar generation and no alpha/beta bounds.
    fn brute(s: &State) -> (i32, Vec<Action>) {
        if s.terminal {
            return (s.scores[s.turn] - s.scores[1 - s.turn], vec![]);
        }
        let rows = crate::movegen::generate(s.kwg, &s.board, &[s.racks[s.turn]], 0);
        let mut best = i32::MIN;
        let mut actions = vec![];
        for row in rows {
            let mut child = s.clone();
            child.play(row.action, row.score, &mut Rng(0));
            let score = -brute(&child).0;
            if score > best {
                best = score;
                actions.clear();
            }
            if score == best {
                actions.push(row.action);
            }
        }
        (best, actions)
    }

    #[test]
    #[ignore = "requires CRAB_KWG"]
    fn pass_out_proofs_replay_through_six_scoreless_turns() {
        let lex =
            Kwg::from_bytes(&std::fs::read(std::env::var("CRAB_KWG").unwrap()).unwrap()).unwrap();
        // Q and V cannot play alone on the empty board. With an A at center,
        // one or both players can go out, depending on the rack.
        for (center, own, other) in [(0, 16, 21), (1, 16, 19), (1, 19, 16), (1, 19, 23)] {
            for scoreless in 0..6 {
                let mut board = [0; 225];
                board[112] = center;
                let mut racks = [[0; 27]; 2];
                racks[0][own] = 1;
                racks[1][other] = 1;
                let mut game = State {
                    kwg: &lex,
                    board,
                    prepared: Prepared::new(&lex, &board),
                    racks,
                    bag: crate::player::DrawBag::new(&[]),
                    scores: [0; 2],
                    turn: 0,
                    scoreless,
                    terminal: false,
                };
                let (value, best) = brute(&game);
                let view = View {
                    board,
                    rack: racks[0],
                    unseen: racks[1],
                    opponent_rack_size: 1,
                    scores: game.scores,
                    scoreless,
                    last: None,
                };
                let solved = solve(&lex, &view, Instant::now() + Duration::from_secs(1));
                assert!(solved.solved);
                assert_eq!(solved.spread, value);
                assert!(best.contains(&solved.pv[0].0));
                for (action, score) in solved.pv {
                    assert!(!game.terminal);
                    game.play(action, score, &mut Rng(0));
                }
                assert!(game.terminal);
                assert_eq!(game.scores[0] - game.scores[1], value);
            }
        }
    }

    #[test]
    #[ignore = "requires CRAB_KWG"]
    fn nested_placements_restore_board_cells_and_identity() {
        let lex =
            Kwg::from_bytes(&std::fs::read(std::env::var("CRAB_KWG").unwrap()).unwrap()).unwrap();
        let mut search = Search::new(&lex, Instant::now() + Duration::from_secs(2));
        let mut board = search.root([0; 225]);
        let first = [113 << 6, (114 << 6) | 19, 0, 0, 0, 0, 0];
        let second = [(99 << 6) | 32 | 4, (129 << 6) | 18, 0, 0, 0, 0, 0];
        let root = (board.id, board.hash, board.lane_ids);
        let outer = search.push(&mut board, &first);
        let middle = (board.tiles, board.id, board.hash, board.lane_ids);
        let inner = search.push(&mut board, &second);
        assert_eq!(
            board.prepared.cells,
            Prepared::new(&lex, &board.tiles).cells
        );
        board.pop(&second, inner);
        assert_eq!((board.tiles, board.id, board.hash, board.lane_ids), middle);
        assert_eq!(board.prepared.cells, Prepared::new(&lex, &middle.0).cells);
        board.pop(&first, outer);
        assert_eq!((board.id, board.hash, board.lane_ids), root);
        assert_eq!(board.tiles, [0; 225]);
        assert_eq!(board.prepared.cells, Prepared::new(&lex, &[0; 225]).cells);
        assert!(board.undo.is_empty());
        // Forced fingerprint collisions must never alias distinct boards.
        assert_ne!(
            search.board_id(&board.tiles, 0),
            search.board_id(&middle.0, 0)
        );
    }

    #[test]
    #[ignore = "requires CRAB_KWG"]
    fn interrupted_and_warm_values_match_exhaustive_actions() {
        let lex =
            Kwg::from_bytes(&std::fs::read(std::env::var("CRAB_KWG").unwrap()).unwrap()).unwrap();
        let deadline = Instant::now() + Duration::from_secs(10);
        let mut search = Search::new(&lex, deadline);
        let mut match_solver = Search::new(&lex, deadline);
        for (center, own, other, scoreless) in [
            (0, 26, 16, 4),
            (129, 26, 16, 5),
            (129, 26, 0, 5),
            (129, 26, 4, 5),
            (1, 19, 26, 4),
            (1, 26, 19, 5),
        ] {
            // Exercise both caches across different boards, racks and scoreless counts.
            let mut board = [0; 225];
            board[112] = center;
            let mut racks = [[0; 27]; 2];
            racks[0][own] = 1;
            racks[1][other] = 1;
            let mut root = State {
                kwg: &lex,
                board,
                prepared: Prepared::new(&lex, &board),
                racks,
                bag: crate::player::DrawBag::new(&[]),
                scores: [0; 2],
                turn: 0,
                scoreless,
                terminal: false,
            };
            let (reference, actions) = brute(&root);
            for target in [-1, 0, 1] {
                let view = View {
                    board,
                    rack: racks[0],
                    unseen: racks[1],
                    opponent_rack_size: 1,
                    scores: [target - reference, 0],
                    scoreless,
                    last: None,
                };
                root.scores = view.scores;
                let proof = match_solver.match_run::<true>(&view, 10_000);
                assert_eq!(proof.outcome, Some(target.cmp(&0)));
                for estimate in [false, true] {
                    let leaf = Search::new(&lex, deadline).postdraw(&view, 10_000, estimate);
                    assert_eq!(leaf.outcome, Some(target.cmp(&0)));
                }
                let mut child = root.clone();
                child.play(proof.best.0, proof.best.1, &mut Rng(0));
                assert_eq!((-brute(&child).0).cmp(&0), target.cmp(&0));
                let parallel = solve_match_parallel(&lex, &view, deadline, 3);
                assert_eq!(parallel.outcome, Some(target.cmp(&0)));
                let mut parallel_child = root.clone();
                parallel_child.play(parallel.best.0, parallel.best.1, &mut Rng(0));
                assert_eq!((-brute(&parallel_child).0).cmp(&0), target.cmp(&0));
                let interrupted = Search::new(&lex, deadline).match_run::<true>(&view, 1);
                assert_eq!(interrupted.outcome, None);
                assert_eq!(interrupted.nodes, 1);
            }
            for scores in [[0, 0], [127, 52]] {
                root.scores = scores;
                let expected = reference + scores[0] - scores[1];
                let mut board = search.root(root.board);
                let state = Position {
                    racks: root.racks.map(Hand::from),
                    before: root.racks.map(Hand::from),
                    turn: root.turn,
                    scoreless: root.scoreless,
                    spread: scores[0] - scores[1],
                };
                search.deadline = Instant::now();
                assert!(
                    search
                        .visit::<false, false>(&mut board, state, 8, -1000, 1000, &[], 0)
                        .is_none()
                );
                search.deadline = deadline;
                if scores[0] != 0 {
                    let before = search.nodes;
                    assert_eq!(
                        search
                            .visit::<false, false>(
                                &mut board,
                                state,
                                8,
                                expected - 1,
                                expected,
                                &[],
                                0
                            )
                            .unwrap()
                            .0,
                        expected
                    );
                    assert_eq!(search.nodes, before + 1);
                }
                search.nodes = 0;
                assert!(
                    search
                        .visit::<true, false>(&mut board, state, 8, -1000, 1000, &[], 1)
                        .is_none()
                );
                let (value, pv) = search
                    .visit::<false, false>(&mut board, state, 8, -1000, 1000, &[], 0)
                    .unwrap();
                assert_eq!(value, expected);
                assert!(actions.contains(&pv[0].0));
                let before = search.nodes;
                assert_eq!(
                    search
                        .visit::<false, false>(&mut board, state, 8, expected - 1, expected, &[], 0)
                        .unwrap()
                        .0,
                    expected
                );
                assert_eq!(search.nodes - before, 1);
            }
        }
    }
}
