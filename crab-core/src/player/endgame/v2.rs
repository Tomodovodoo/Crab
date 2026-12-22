//! Empty-bag solver, version 2. It has its own entry points and no caller
//! uses it yet. A certified value is the exact minimax value. A result whose
//! budget ran out says so, and its best action is always legal.
//!
//! Differences from version 1, each measured separately:
//! - WDL-first: the terminal-depth (-1, 1) proof receives most of the budget.
//!   Spread iterations run only for ordering and the fallback move.
//! - One node per searched position. Horizon and settlement evaluations are
//!   counted as leaves, not nodes.
//! - The clock is read once per 64 units of work.
//! - No Pass default: the fallback is the best static placement.
//! - Board identity is a 128-bit incremental Zobrist pair, independent of
//!   search history. The table is a fixed two-way bucket array keyed by the
//!   full 128-bit position key. Terminal entries are reused at any depth,
//!   horizon entries at any shallower depth, and cutoffs apply on every
//!   window. Certified spreads rebuild their line from exact re-searches.
use super::{Generated, Move, Moves, OutWitness, Position, square_hash};
use crate::movegen::{Action, Hand, Kwg, Prepared, Supply};
use crate::player::{View, count};
use std::{
    cmp::Ordering,
    collections::HashMap,
    rc::Rc,
    sync::atomic::{AtomicBool, Ordering as AtomicOrdering},
    time::Instant,
};

#[derive(Debug, Clone)]
pub struct Solution {
    /// Always a legal action for the side to move.
    pub best: (Action, i32),
    /// Certified match result from the mover's perspective.
    pub wdl: Option<Ordering>,
    /// Certified exact final spread from the mover's perspective.
    pub spread: Option<i32>,
    /// Exact principal variation when `spread` is certified, otherwise the
    /// line from the deepest completed iteration.
    pub pv: Vec<(Action, i32)>,
    /// Value of the deepest completed iteration (heuristic unless certified).
    pub estimate: i32,
    pub depth: usize,
    pub root_candidates: usize,
    pub nodes: u64,
    pub leaves: u64,
    /// The budget ran out before the requested certificate was found.
    pub exhausted: bool,
    /// `pv` replays a certified spread to settlement.
    pub pv_complete: bool,
    /// Work counters: list cache hits, full generations, generated rows,
    /// lane walks, lane cache hits, nanoseconds spent generating, table probes,
    /// table hits that returned a value.
    pub stats: [u64; 8],
    /// Microseconds (threaded WDL only): the latest search thread's return
    /// past `deadline`, the longest time any thread spent releasing its
    /// solver, the end of the whole call past `deadline`, the latest a thread
    /// noticed the deadline past it, and the longest a thread took from
    /// noticing to returning.
    pub lag_us: [u64; 6],
}

/// How far above beta the mover must be before placing more tiles comes first.
const FAST_OUT_MARGIN: i32 = 1;

/// Releases a busy claim when its node returns, including on abort.
struct Claim<'a>(Option<&'a std::sync::atomic::AtomicU64>);
impl Drop for Claim<'_> {
    fn drop(&mut self) {
        if let Some(slot) = self.0 {
            slot.store(0, AtomicOrdering::Relaxed);
        }
    }
}

/// A board with a 128-bit incremental Zobrist identity.
pub(crate) struct Plate<'k> {
    tiles: [u8; 225],
    prepared: Box<Prepared<'k>>,
    lane_ids: [[u64; 2]; 30],
    h: [u64; 2],
    undo: Vec<(u16, crate::movegen::Cell)>,
    /// The last placement, whose cells and lane keys are not yet updated. A
    /// child answered by the table or the move cache never reads them.
    pending: Option<[u16; 7]>,
}

struct PlateMark {
    h: [u64; 2],
    lanes: [[u64; 2]; 30],
    changes: usize,
}

fn square_keys(q: usize, t: u8) -> [u64; 2] {
    [square_hash(q, t), square_hash(q + 1024, t ^ 0x5a)]
}

impl Plate<'_> {
    fn pop(&mut self, slots: &[u16; 7], mark: PlateMark) {
        for (square, _) in crate::lanes::placed_tiles(slots) {
            self.tiles[square] = 0;
        }
        for (index, cell) in self.undo.drain(mark.changes..) {
            let i = index as usize;
            self.prepared.cells[i / 225][i % 225] = cell;
        }
        self.h = mark.h;
        self.lane_ids = mark.lanes;
        self.pending = None;
    }
}

/// Content identity of a lane: the XOR over its 15 cells of a key salted
/// by lane and position (premium squares differ by lane). Pushes update it
/// from the changed cells only. Revisits, re-searches and transpositions
/// share it.
fn cell_key(lane: usize, position: usize, c: crate::movegen::Cell) -> [u64; 2] {
    let word = u64::from(c.tile)
        | u64::from(c.anchor) << 8
        | u64::from(c.cross) << 9
        | u64::from(c.cross_score) << 16
        | u64::from(c.mask) << 32;
    let salt = (lane * 16 + position + 1) as u64;
    [
        fmix(word ^ salt.wrapping_mul(0x9e3779b97f4a7c15)),
        fmix(word.rotate_left(17) ^ salt.wrapping_mul(0xd6e8feb86659fd93) ^ 0x2545_f491_4f6c_dd1d),
    ]
}

fn lane_key(prepared: &Prepared, lane: usize) -> [u64; 2] {
    let axis = usize::from(lane >= 15);
    let mut k = [0, 0];
    for position in 0..15 {
        let q = if axis == 1 {
            position * 15 + lane - 15
        } else {
            lane * 15 + position
        };
        let c = cell_key(lane, position, prepared.cells[axis][q]);
        k[0] ^= c[0];
        k[1] ^= c[1];
    }
    k
}

/// Multiplicative hashing for keys that are already well mixed.
#[derive(Default, Clone, Copy)]
struct Fast(u64);
impl std::hash::Hasher for Fast {
    fn finish(&self) -> u64 {
        self.0
    }
    fn write(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.write_u64(u64::from(b));
        }
    }
    fn write_u8(&mut self, n: u8) {
        self.write_u64(u64::from(n));
    }
    fn write_u32(&mut self, n: u32) {
        self.write_u64(u64::from(n));
    }
    fn write_usize(&mut self, n: usize) {
        self.write_u64(n as u64);
    }
    fn write_u64(&mut self, n: u64) {
        self.0 = (self.0.rotate_left(5) ^ n).wrapping_mul(0x517cc1b727220a95);
    }
}
type FastMap<K, V> = HashMap<K, V, std::hash::BuildHasherDefault<Fast>>;

fn fmix(mut x: u64) -> u64 {
    x ^= x >> 33;
    x = x.wrapping_mul(0xff51afd7ed558ccd);
    x ^= x >> 33;
    x = x.wrapping_mul(0xc4ceb9fe1a85ec53);
    x ^ (x >> 33)
}

/// Board identity, both racks, the mover and the scoreless count.
fn position_key(h: [u64; 2], s: &Position) -> [u64; 2] {
    let mut k = h;
    for i in 0..3 {
        let p = u64::from(s.racks[0].planes[i]) | u64::from(s.racks[1].planes[i]) << 32;
        k[0] = fmix(k[0] ^ p.wrapping_add(0x9e3779b97f4a7c15u64.wrapping_mul(i as u64 + 1)));
        k[1] = fmix(k[1].rotate_left(29) ^ p.wrapping_mul(0xd6e8feb86659fd93) ^ (i as u64 + 7));
    }
    let tail = (s.turn as u64) << 8 | u64::from(s.scoreless);
    [
        fmix(k[0] ^ tail ^ 0x51ed_270b),
        fmix(k[1] ^ tail.wrapping_mul(0x94d049bb133111eb) ^ 0x1234_5678),
    ]
}

#[derive(Clone, Copy)]
struct Hit {
    depth: usize,
    swing: i32,
    bound: Ordering, // Less = upper, Equal = exact, Greater = lower
    first: (Action, i32),
    horizon: bool,
}

#[derive(Clone, Copy, Default)]
struct Slot {
    key: [u64; 2],
    swing: i32,
    score: i32,
    slots: [u16; 7],
    depth: u16,
    // Bits 0-1: 0 empty, 1 upper, 2 exact, 3 lower. Bit 2: horizon.
    flags: u8,
}

impl Slot {
    fn hit(&self) -> Hit {
        Hit {
            depth: usize::from(self.depth),
            swing: self.swing,
            bound: [
                Ordering::Less,
                Ordering::Less,
                Ordering::Equal,
                Ordering::Greater,
            ][usize::from(self.flags & 3)],
            first: (
                if self.slots[0] == 0 {
                    Action::Pass
                } else {
                    Action::Place(self.slots)
                },
                self.score,
            ),
            horizon: self.flags & 4 != 0,
        }
    }
    fn of(key: [u64; 2], hit: Hit) -> Self {
        Self {
            key,
            swing: hit.swing,
            score: hit.first.1,
            slots: match hit.first.0 {
                Action::Place(slots) => slots,
                _ => [0; 7],
            },
            depth: hit.depth.min(usize::from(u16::MAX)) as u16,
            flags: match hit.bound {
                Ordering::Less => 1,
                Ordering::Equal => 2,
                Ordering::Greater => 3,
            } | if hit.horizon { 4 } else { 0 },
        }
    }
    /// Terminal entries outrank any horizon entry.
    fn priority(&self) -> u32 {
        if self.flags & 4 == 0 {
            u32::MAX
        } else {
            u32::from(self.depth)
        }
    }
}

impl Slot {
    // Four words: key0 ^ d0 ^ d1, key1, d0, d1. A reader checks both key
    // words against the data it read, so a slot torn by a concurrent writer
    // reads as a miss. d0 holds swing (i16), score (u16), depth (u8), flags
    // and the move's first 16 bits; d1 holds the rest of the move.
    fn encode(&self) -> Option<[u64; 4]> {
        let swing = i16::try_from(self.swing).ok()?;
        let score = u16::try_from(self.score).ok()?;
        let line = pack_line(&self.slots);
        let d0 = u64::from(swing as u16)
            | u64::from(score) << 16
            | u64::from(self.depth.min(255)) << 32
            | u64::from(self.flags) << 40
            | ((line as u64) & 0xffff) << 48;
        let d1 = (line >> 16) as u64;
        Some([self.key[0] ^ d0 ^ d1, self.key[1], d0, d1])
    }
    fn decode(w: [u64; 4]) -> Option<Self> {
        let flags = (w[2] >> 40) as u8;
        (flags & 3 != 0).then(|| Self {
            key: [w[0] ^ w[2] ^ w[3], w[1]],
            swing: i32::from(w[2] as u16 as i16),
            score: i32::from((w[2] >> 16) as u16),
            slots: unpack_line(u128::from(w[2] >> 48) | u128::from(w[3]) << 16),
            depth: u16::from((w[2] >> 32) as u8),
            flags,
        })
    }
}

// A placement's tiles lie on one line in ascending square order. Pack the
// first square (8 bits), the direction (1), the tile count (3), each tile's
// low six slot bits (letter and blank) and each later tile's offset along
// the line (4): at most 78 bits. A pass packs to zero.
fn pack_line(slots: &[u16; 7]) -> u128 {
    let n = slots.iter().take_while(|&&s| s != 0).count();
    if n == 0 {
        return 0;
    }
    let square = |s: u16| usize::from(s >> 6) - 1;
    let first = square(slots[0]);
    let vertical = n > 1 && square(slots[1]) - first >= 15;
    let step = if vertical { 15 } else { 1 };
    let mut line = first as u128 | u128::from(vertical) << 8 | (n as u128) << 9;
    for (i, &s) in slots[..n].iter().enumerate() {
        line |= u128::from(s & 63) << (12 + 6 * i);
        if i > 0 {
            line |= (((square(s) - first) / step) as u128) << (54 + 4 * (i - 1));
        }
    }
    line
}

fn unpack_line(line: u128) -> [u16; 7] {
    let mut slots = [0; 7];
    let n = (line >> 9 & 7) as usize;
    let first = (line & 255) as usize;
    let step = if line >> 8 & 1 != 0 { 15 } else { 1 };
    for (i, slot) in slots[..n].iter_mut().enumerate() {
        let offset = if i == 0 { 0 } else { (line >> (54 + 4 * (i - 1)) & 15) as usize };
        *slot = ((first + step * offset + 1) << 6) as u16 | (line >> (12 + 6 * i) & 63) as u16;
    }
    slots
}

/// Lock-free two-way buckets shared by the search threads. The first way
/// keeps the deeper or terminal entry, the second takes the newcomer. A hit
/// compares the full 128-bit key, so a torn or foreign slot is a miss.
/// Two 32-byte ways in one cache line.
#[repr(align(64))]
struct Bucket([std::sync::atomic::AtomicU64; 8]);

pub(crate) struct SharedTable {
    buckets: Box<[Bucket]>,
    mask: usize,
    /// Move-list caches of finished solvers, reused by the next ones. Their
    /// keys are full positions and lane contents, so they stay valid for any
    /// root. Freeing them instead cost up to 0.9 s on 12 threads after a
    /// clock-limited solve on the 60-second series, all on the turn clock.
    parked: std::sync::Mutex<Vec<Parked>>,
}

/// A solver's move-list caches, between solvers.
struct Caches {
    moves: FastMap<([u64; 2], Hand, u8), Moves>,
    move_order: std::collections::VecDeque<([u64; 2], Hand, u8)>,
    cached_rows: usize,
    lane_moves: FastMap<([u64; 2], Hand), std::ops::Range<usize>>,
    lane_rows: Vec<(Action, i32, Hand)>,
}

struct Parked(Caches);
// SAFETY: the only non-Send content is the `Rc` move lists. A solver parks
// its caches when it is dropped, after its search has returned, so the cache
// map holds every remaining clone of each list. The whole set then moves to
// the next solver (possibly on another thread) and is never shared.
unsafe impl Send for Parked {}

/// Parked caches beyond this are freed.
const MAX_PARKED: usize = 32;

impl SharedTable {
    /// Sized to the expected number of searched positions; zeroed pages are
    /// mapped lazily, so an unused table costs nothing.
    fn for_budget(deadline: Instant, node_cap: u64, threads: usize) -> Self {
        let ms = deadline
            .saturating_duration_since(Instant::now())
            .as_millis() as u64;
        let expected = node_cap
            .min(ms.saturating_mul(400))
            .saturating_mul(threads as u64);
        Self::new((expected / 2).next_power_of_two().clamp(1 << 12, 1 << 20) as usize)
    }
    fn new(buckets: usize) -> Self {
        let layout = std::alloc::Layout::array::<Bucket>(buckets).expect("table size");
        // SAFETY: Bucket is a nonzero-size array of atomics, for which all
        // zero bits are a valid value; the slice owns the whole allocation.
        let buckets_box = unsafe {
            let ptr = std::alloc::alloc_zeroed(layout) as *mut Bucket;
            if ptr.is_null() {
                std::alloc::handle_alloc_error(layout);
            }
            Box::from_raw(std::ptr::slice_from_raw_parts_mut(ptr, buckets))
        };
        Self {
            buckets: buckets_box,
            mask: buckets - 1,
            parked: Default::default(),
        }
    }
    fn load(bucket: &Bucket, way: usize) -> Option<Slot> {
        let w: [u64; 4] = std::array::from_fn(|i| bucket.0[4 * way + i].load(AtomicOrdering::Relaxed));
        Slot::decode(w)
    }
    fn get(&self, key: [u64; 2]) -> Option<Hit> {
        let bucket = &self.buckets[key[0] as usize & self.mask];
        (0..2)
            .find_map(|way| Self::load(bucket, way).filter(|s| s.key == key))
            .map(|s| s.hit())
    }
    fn insert(&self, key: [u64; 2], hit: Hit) {
        let slot = Slot::of(key, hit);
        let bucket = &self.buckets[key[0] as usize & self.mask];
        let ways = [Self::load(bucket, 0), Self::load(bucket, 1)];
        let store = |way: usize, slot: &Slot| {
            // Values outside 16 bits cannot occur in an endgame; such a
            // slot would simply not be stored.
            if let Some(words) = slot.encode() {
                #[cfg(debug_assertions)]
                {
                    let back = Slot::decode(words).expect("stored slot is empty");
                    assert_eq!(
                        (back.key, back.swing, back.score, back.slots, back.depth, back.flags),
                        (slot.key, slot.swing, slot.score, slot.slots, slot.depth.min(255), slot.flags),
                    );
                }
                for (i, w) in words.into_iter().enumerate() {
                    bucket.0[4 * way + i].store(w, AtomicOrdering::Relaxed);
                }
            }
        };
        if let Some(i) = (0..2).find(|&i| ways[i].is_some_and(|s| s.key == key)) {
            // Keep a terminal entry over a horizon one, and an exact terminal value always.
            let old = ways[i].unwrap();
            if old.flags & 4 == 0 && (slot.flags & 4 != 0 || old.flags & 3 == 2) {
                return;
            }
            store(i, &slot);
        } else if ways[0].is_none_or(|old| slot.priority() >= old.priority()) {
            if let Some(old) = ways[0] {
                store(1, &old);
            }
            store(0, &slot);
        } else {
            store(1, &slot);
        }
    }
}

/// A table that outlives single solves: callers solving many related
/// positions (each draw and move of a last-draw search) share one, from any
/// number of threads. Entries are keyed by full positions, so they are
/// valid for every root.
pub struct Table(SharedTable);

impl Table {
    /// `buckets` is rounded up to a power of two; two entries per bucket.
    pub fn new(buckets: usize) -> Self {
        Self(SharedTable::new(buckets.next_power_of_two().max(1 << 12)))
    }

    /// Forget every entry. Entries stay valid across roots, but a table kept
    /// for many games would fill its first ways with old terminal entries.
    pub fn clear(&self) {
        for w in self.0.buckets.iter().flat_map(|b| b.0.iter()) {
            w.store(0, AtomicOrdering::Relaxed);
        }
    }
}

/// One worker's solver for many separate short solves. Each result depends
/// only on the position and the node cap, never on what this worker solved
/// before, so a search that spreads its solves over any number of workers
/// gets the same answers. What is kept between solves holds complete move
/// lists by lane, which no result depends on.
pub(in crate::player) struct Leaves<'k> {
    kwg: &'k Kwg,
    // Always there until drop, which returns it to `IDLE`.
    table: Option<SharedTable>,
    /// The most buckets a solve of this worker used.
    used: usize,
}

/// Tables of finished workers with the lexicon their lane lists were made
/// from, for the next search. One that has grown is freed instead, by a
/// thread of its own: nothing is freed on a turn's clock, and a long session
/// keeps at most 10 MB or so a table.
static IDLE: std::sync::Mutex<Vec<([u8; 32], SharedTable)>> = std::sync::Mutex::new(Vec::new());

impl Drop for Leaves<'_> {
    fn drop(&mut self) {
        let Some(mut table) = self.table.take() else { return };
        let caches = table.parked.get_mut().unwrap_or_else(|p| p.into_inner());
        if self.used <= Self::KEPT && caches.iter().all(|Parked(c)| c.lane_rows.capacity() <= Self::KEPT) {
            let mut idle = IDLE.lock().unwrap_or_else(|p| p.into_inner());
            if idle.len() < MAX_PARKED {
                idle.push((self.kwg.sha256(), table));
                return;
            }
        }
        // Without a thread to spare the closure, and the table, end here.
        let _ = std::thread::Builder::new().spawn(move || drop(table));
    }
}

impl<'k> Leaves<'k> {
    /// The most buckets a solve uses (16 MB; pages are mapped when touched).
    const BUCKETS: usize = 1 << 18;
    /// The most buckets, and the most lane rows, of a table that is kept:
    /// about 4 MB each.
    const KEPT: usize = 1 << 16;
    /// Lists and rows of the move and lane caches: about 10 MB each.
    const ROOM: [usize; 2] = [1 << 14, 1 << 18];

    pub(in crate::player) fn new(kwg: &'k Kwg) -> Self {
        let mut idle = IDLE.lock().unwrap_or_else(|p| p.into_inner());
        let table = idle.iter().position(|(sha, _)| *sha == kwg.sha256()).map(|i| idle.swap_remove(i).1);
        drop(idle);
        Self { kwg, table: Some(table.unwrap_or_else(|| SharedTable::new(Self::BUCKETS))), used: 0 }
    }

    fn forget(&mut self, cap: u64) -> &SharedTable {
        let table = self.table.as_mut().expect("a table until drop");
        // Two entries a bucket and at most one a node.
        let buckets = (cap.min(Self::BUCKETS as u64) as usize).next_power_of_two().clamp(1 << 8, Self::BUCKETS);
        table.mask = buckets - 1;
        self.used = self.used.max(buckets);
        for w in table.buckets[..buckets].iter_mut().flat_map(|b| b.0.iter_mut()) {
            *w.get_mut() = 0;
        }
        for Parked(c) in table.parked.get_mut().unwrap_or_else(|p| p.into_inner()) {
            c.moves.clear();
            c.move_order.clear();
            c.cached_rows = 0;
        }
        table
    }

    /// The match result under `cap` nodes, without a principal variation.
    /// `prepared` holds the view's cells. None when `deadline` or a stop cut
    /// the solve: only a finished one is a function of its inputs.
    pub(in crate::player) fn solve(
        &mut self, view: &View, prepared: &Prepared<'k>, cap: u64, deadline: Instant, stops: [Option<&'k AtomicBool>; 3],
    ) -> Option<Solution> {
        let kwg = self.kwg;
        let mut solver = Solver::new(kwg, deadline, self.forget(cap), None, None);
        solver.stops = stops;
        solver.prepared = Some(prepared.clone());
        solver.room = Self::ROOM;
        solver.pv_within_deadline = true;
        solver.pv_node_limit = Some(0);
        let solution = solver.wdl(view, cap);
        (!solver.out_of_time).then_some(solution)
    }
}

/// `solve_wdl` on one thread with a caller-owned table.
pub fn solve_wdl_in(
    table: &Table,
    kwg: &Kwg,
    view: &View,
    deadline: Instant,
    node_cap: u64,
) -> Solution {
    Solver::new(kwg, deadline, &table.0, None, None).wdl(view, node_cap)
}

/// `solve_wdl_in` that also ends when `stop` is set, as at `deadline`.
pub fn solve_wdl_stop_in(
    table: &Table,
    kwg: &Kwg,
    view: &View,
    deadline: Instant,
    node_cap: u64,
    stop: &AtomicBool,
) -> Solution {
    Solver::new(kwg, deadline, &table.0, Some(stop), None).wdl(view, node_cap)
}

/// Certify win, draw or loss. `node_cap` of `u64::MAX` means clock only.
pub fn solve_wdl(kwg: &Kwg, view: &View, deadline: Instant, node_cap: u64) -> Solution {
    solve_wdl_threads(kwg, view, deadline, node_cap, 1)
}

/// An exact-spread solve whose certificate line cannot be extracted (a
/// zero extraction cap): a certified value with an older best move.
#[cfg(test)]
pub(crate) fn spread_without_line(kwg: &Kwg, view: &View, until: Instant, nodes: u64) -> Solution {
    let table = Table::new(1 << 16);
    let mut solver = Solver::new(kwg, until, &table.0, None, None);
    solver.pv_node_limit = Some(0);
    solver.spread(view, nodes)
}

/// Single-worker finite work, including any principal-variation extraction.
pub fn fixed_in(table: &Table, kwg: &Kwg, view: &View, until: Instant, nodes: u64, spread: bool) -> Solution {
    fixed_stop_in(table, kwg, view, until, nodes, spread, None)
}

/// `fixed_in`, which also ends when `stop` is set.
pub fn fixed_stop_in(table: &Table, kwg: &Kwg, view: &View, until: Instant, nodes: u64, spread: bool, stop: Option<&AtomicBool>) -> Solution {
    let mut solver = Solver::new(kwg, until, &table.0, stop, None);
    solver.pv_within_deadline = true;
    solver.pv_node_limit = Some(nodes);
    if spread { solver.spread(view,nodes) } else { solver.wdl(view,nodes) }
}

/// WDL with `threads` searchers sharing one table and the same move order.
/// A searcher postpones a non-first child that another searcher is in
/// (simplified ABDADA), so they split the work at nodes where every move must
/// be searched. The first certificate stops the others. `node_cap` applies
/// to each thread.
pub fn solve_wdl_threads(
    kwg: &Kwg,
    view: &View,
    deadline: Instant,
    node_cap: u64,
    threads: usize,
) -> Solution {
    let table = SharedTable::for_budget(deadline, node_cap, threads);
    wdl_threads(&table, kwg, view, deadline, node_cap, threads)
}

/// `solve_wdl_threads` on a caller-owned table, which may outlive the call
/// and serve later roots: a player can keep one for the whole game, so no
/// table is allocated or freed on the turn clock.
pub fn solve_wdl_threads_in(
    table: &Table,
    kwg: &Kwg,
    view: &View,
    deadline: Instant,
    node_cap: u64,
    threads: usize,
) -> Solution {
    wdl_threads(&table.0, kwg, view, deadline, node_cap, threads)
}

/// Certified match result, from the mover's side, after `row` at an empty
/// bag (the opponent holds every unseen tile). None when the child's proof
/// does not finish by `deadline`.
pub fn wdl_after(
    table: &Table,
    kwg: &Kwg,
    view: &View,
    row: (Action, i32),
    deadline: Instant,
    threads: usize,
) -> Option<Ordering> {
    use crate::player::{DrawBag, Rng, State};
    debug_assert_eq!(count(&view.unseen), view.opponent_rack_size);
    let mut s = State {
        kwg,
        board: view.board,
        prepared: Prepared::new(kwg, &view.board),
        racks: [view.rack, view.unseen],
        bag: DrawBag::new(&[]),
        scores: view.scores,
        turn: 0,
        scoreless: view.scoreless,
        terminal: false,
    };
    s.play(row.0, row.1, &mut Rng::new(0));
    if s.terminal {
        return Some((s.scores[0] - s.scores[1]).cmp(&0));
    }
    wdl_threads(&table.0, kwg, &s.reply_view(), deadline, u64::MAX, threads)
        .wdl
        .map(Ordering::reverse)
}

/// `solve_spread` on a caller-owned table.
pub fn solve_spread_in(
    table: &Table,
    kwg: &Kwg,
    view: &View,
    deadline: Instant,
    node_cap: u64,
) -> Solution {
    Solver::new(kwg, deadline, &table.0, None, None).spread(view, node_cap)
}

/// One collection budget including PV extraction. A short WDL probe gives
/// coverage diagnostics even when exact spread cannot finish.
pub fn solve_training_in(table: &Table, kwg: &Kwg, view: &View, deadline: Instant) -> Solution {
    let wdl_until = deadline.min(Instant::now() + std::time::Duration::from_millis(12));
    let mut probe = Solver::new(kwg, wdl_until, &table.0, None, None);
    probe.pv_within_deadline = true;
    let wdl = probe.wdl(view, u64::MAX);
    drop(probe);
    if wdl.pv_complete || Instant::now() >= deadline {
        return wdl;
    }
    let mut solver = Solver::new(kwg, deadline, &table.0, None, None);
    solver.pv_within_deadline = true;
    let mut exact = solver.spread(view, u64::MAX);
    exact.wdl = exact.wdl.or(wdl.wdl);
    exact
}

/// `best`, the solver's root move so far, posted for a caller answering by
/// a deadline (player::published). Read only. `proven` when a certificate
/// stands behind the move itself: see [`proven`].
fn post_iteration(view: &View, s: &Solution, best: (Action, i32), proven: bool) {
    if crate::player::published::wanted() {
        crate::player::published::post(view, crate::player::published::Leader {
            action: best.0, score: best.1, source: "endgame", rounds: s.depth as u64, samples: 0, mean: f64::from(s.estimate), proven,
        });
    }
}

/// Whether `s.best` is proven: an exact spread whose line was extracted
/// (`certify` sets the value first, and a failed extraction leaves an older
/// move), or a proved match result that is not a loss (after a proved loss
/// every move loses, and the spread search still ranks them).
fn proven(s: &Solution) -> bool {
    if s.spread.is_some() { s.pv_complete } else { s.wdl.is_some_and(|o| o != Ordering::Less) }
}

fn wdl_threads(
    table: &SharedTable,
    kwg: &Kwg,
    view: &View,
    deadline: Instant,
    node_cap: u64,
    threads: usize,
) -> Solution {
    if threads <= 1 {
        return Solver::new(kwg, deadline, table, None, None).wdl(view, node_cap);
    }
    let past = |t: Instant| t.saturating_duration_since(deadline).as_micros() as u64;
    let stop = AtomicBool::new(false);
    let busy: Box<[std::sync::atomic::AtomicU64]> =
        (0..1 << 16).map(|_| Default::default()).collect();
    // Search, then free the solver; report when each happened.
    let run = |stop: &AtomicBool, busy: &[std::sync::atomic::AtomicU64]| {
        let mut solver = Solver::new(kwg, deadline, table, Some(stop), Some(busy));
        let r = solver.wdl(view, node_cap);
        let returned = Instant::now();
        if r.wdl.is_some() || crate::player::published::answered() {
            stop.store(true, AtomicOrdering::Relaxed);
        }
        let noticed = (solver.noticed, solver.longest_clear);
        drop(solver);
        (r, returned, returned.elapsed(), noticed)
    };
    let mut result = std::thread::scope(|scope| {
        let (stop, busy) = (&stop, &busy[..]);
        let helpers: Vec<_> = (1..threads)
            .map(|_| scope.spawn(move || run(stop, busy)))
            .collect();
        let (mut result, mut last, mut free, (noticed, mut clear)) = run(stop, busy);
        let mut late = noticed.map_or(0, past);
        let mut unwind = noticed.map_or(0, |n| last.saturating_duration_since(n).as_micros() as u64);
        let (mut nodes, mut leaves) = (result.nodes, result.leaves);
        for h in helpers {
            let (r, returned, freed, (noticed, cleared)) = h.join().expect("search thread");
            clear = clear.max(cleared);
            nodes += r.nodes;
            leaves += r.leaves;
            last = last.max(returned);
            free = free.max(freed);
            late = late.max(noticed.map_or(0, past));
            unwind = unwind.max(noticed.map_or(0, |n| returned.saturating_duration_since(n).as_micros() as u64));
            if result.wdl.is_none() && r.wdl.is_some() {
                result = r;
            }
        }
        result.nodes = nodes;
        result.leaves = leaves;
        result.lag_us = [past(last), free.as_micros() as u64, 0, late, unwind, clear.as_micros() as u64];
        result
    });
    result.lag_us[2] = past(Instant::now());
    // A helper's proof, posted from this thread (helpers have no board).
    post_iteration(view, &result, result.best, proven(&result));
    result
}

/// Certify the exact final spread (which also certifies WDL).
pub fn solve_spread(kwg: &Kwg, view: &View, deadline: Instant, node_cap: u64) -> Solution {
    let table = SharedTable::for_budget(deadline, node_cap, 1);
    Solver::new(kwg, deadline, &table, None, None).spread(view, node_cap)
}

pub(crate) struct Solver<'k> {
    kwg: &'k Kwg,
    table: &'k SharedTable,
    /// Flags that end the search as the deadline does.
    stops: [Option<&'k AtomicBool>; 3],
    /// The root's cells, when the caller has them.
    prepared: Option<Prepared<'k>>,
    // Positions other searchers are expanding, by key; shared with them.
    busy: Option<&'k [std::sync::atomic::AtomicU64]>,
    order_bufs: Vec<Vec<usize>>,
    moves: FastMap<([u64; 2], Hand, u8), Moves>,
    // Keys of `moves` in insertion order, for eviction.
    move_order: std::collections::VecDeque<([u64; 2], Hand, u8)>,
    cached_rows: usize,
    lane_moves: FastMap<([u64; 2], Hand), std::ops::Range<usize>>,
    lane_rows: Vec<(Action, i32, Hand)>,
    lane_scratch: Vec<(Action, i32, Hand)>,
    /// The most lists and rows kept: the lane cache holds twice as
    /// many lists.
    room: [usize; 2],
    deadline: Instant,
    pv_within_deadline: bool,
    pv_node_limit: Option<u64>,
    pv: Vec<Vec<(Action, i32)>>,
    horizon_visits: u64,
    nodes: u64,
    leaves: u64,
    cap: u64,
    ticks: u32,
    out_of_time: bool,
    /// When the clock or the stop flag ended the search.
    noticed: Option<Instant>,
    longest_clear: std::time::Duration,
    stats: [u64; 8],
    // Reused generation buffers: rows and their sort keys.
    gen_moves: Vec<Move>,
    gen_keys: Vec<u64>,
}

impl Drop for Solver<'_> {
    fn drop(&mut self) {
        let caches = Caches {
            moves: std::mem::take(&mut self.moves),
            move_order: std::mem::take(&mut self.move_order),
            cached_rows: self.cached_rows,
            lane_moves: std::mem::take(&mut self.lane_moves),
            lane_rows: std::mem::take(&mut self.lane_rows),
        };
        if let Ok(mut parked) = self.table.parked.lock()
            && parked.len() < MAX_PARKED
        {
            parked.push(Parked(caches));
        }
    }
}

impl<'k> Solver<'k> {
    fn new(
        kwg: &'k Kwg,
        deadline: Instant,
        table: &'k SharedTable,
        stop: Option<&'k AtomicBool>,
        busy: Option<&'k [std::sync::atomic::AtomicU64]>,
    ) -> Self {
        let caches = table
            .parked
            .lock()
            .ok()
            .and_then(|mut p| p.pop())
            .map_or_else(
                || Caches {
                    moves: FastMap::default(),
                    move_order: Default::default(),
                    cached_rows: 0,
                    lane_moves: FastMap::default(),
                    lane_rows: Vec::new(),
                },
                |p| p.0,
            );
        Self {
            kwg,
            table,
            stops: [stop, None, None],
            prepared: None,
            busy,
            order_bufs: Vec::new(),
            moves: caches.moves,
            move_order: caches.move_order,
            cached_rows: caches.cached_rows,
            lane_moves: caches.lane_moves,
            lane_rows: caches.lane_rows,
            lane_scratch: Vec::new(),
            room: [1 << 15, 1 << 21],
            deadline,
            pv_within_deadline: false,
            pv_node_limit: None,
            pv: Vec::new(),
            horizon_visits: 0,
            nodes: 0,
            leaves: 0,
            cap: u64::MAX,
            ticks: 0,
            out_of_time: false,
            noticed: None,
            longest_clear: Default::default(),
            stats: [0; 8],
            gen_moves: Vec::new(),
            gen_keys: Vec::new(),
        }
    }

    fn root(&mut self, tiles: [u8; 225]) -> Plate<'k> {
        let mut h = [0u64; 2];
        for (q, &t) in tiles.iter().enumerate().filter(|(_, t)| **t != 0) {
            let k = square_keys(q, t);
            h[0] ^= k[0];
            h[1] ^= k[1];
        }
        let prepared = Box::new(self.prepared.take().unwrap_or_else(|| Prepared::new(self.kwg, &tiles)));
        Plate {
            h,
            tiles,
            lane_ids: std::array::from_fn(|lane| lane_key(&prepared, lane)),
            prepared,
            undo: Vec::new(),
            pending: None,
        }
    }

    /// Places the tiles and updates the Zobrist identity. Cells and lane
    /// keys follow in `settle`, only when a generation needs them.
    fn push(&mut self, board: &mut Plate, slots: &[u16; 7]) -> PlateMark {
        self.settle(board);
        let mark = PlateMark {
            h: board.h,
            lanes: board.lane_ids,
            changes: board.undo.len(),
        };
        for (q, t) in crate::lanes::placed_tiles(slots) {
            debug_assert_eq!(board.tiles[q], 0);
            board.tiles[q] = t;
            let k = square_keys(q, t);
            board.h[0] ^= k[0];
            board.h[1] ^= k[1];
        }
        board.pending = Some(*slots);
        mark
    }

    /// Brings the cells and lane keys up to date with the last placement.
    fn settle(&self, board: &mut Plate) {
        let Some(slots) = board.pending.take() else { return };
        let slots = &slots;
        let changes = board.undo.len();
        let dirty = crate::lanes::update_cells_record(
            self.kwg,
            &board.tiles,
            &mut board.prepared.cells,
            slots,
            |axis, q, old| board.undo.push(((axis * 225 + q) as u16, old)),
        );
        // Each changed cell is recorded once with its old value.
        let _ = dirty;
        for &(index, old) in &board.undo[changes..] {
            let (axis, q) = (usize::from(index) / 225, usize::from(index) % 225);
            let lane = crate::lanes::lane_of(axis, q);
            let position = if axis == 0 { q % 15 } else { q / 15 };
            let (a, b) = (
                cell_key(lane, position, old),
                cell_key(lane, position, board.prepared.cells[axis][q]),
            );
            board.lane_ids[lane][0] ^= a[0] ^ b[0];
            board.lane_ids[lane][1] ^= a[1] ^ b[1];
        }
        #[cfg(test)]
        for lane in 0..30 {
            assert_eq!(
                board.lane_ids[lane],
                lane_key(&board.prepared, lane),
                "incremental lane key"
            );
        }
    }

    /// Sticky once the deadline passes; reads the clock once per 64 calls.
    fn expired(&mut self) -> bool {
        if !self.out_of_time {
            self.ticks = self.ticks.wrapping_add(1);
            if self.ticks & 63 == 0 {
                let now = Instant::now();
                if now >= self.deadline || self.stops.iter().flatten().any(|f| f.load(AtomicOrdering::Relaxed)) || crate::player::published::answered() {
                    self.out_of_time = true;
                    self.noticed = Some(now);
                }
            }
        }
        self.out_of_time
    }

    fn stopped(&mut self) -> bool {
        self.nodes >= self.cap || self.expired()
    }

    /// `clock: false` generates regardless of the deadline (root fallback).
    fn moves_for(
        &mut self,
        board: &mut Plate,
        state: Position,
        beta: i32,
        leaf: bool,
        clock: bool,
    ) -> Option<Generated> {
        let me = state.turn;
        let key = (board.h, state.racks[me], state.racks[1 - me].points);
        if let Some(moves) = self.moves.get(&key) {
            self.stats[0] += 1;
            return Some(Generated::Moves(Rc::clone(moves)));
        }
        self.stats[1] += 1;
        self.settle(board);
        let started = Instant::now();
        let mut rows = std::mem::take(&mut self.gen_moves);
        let mut keys = std::mem::take(&mut self.gen_keys);
        rows.clear();
        keys.clear();
        let result = self.generate(board, state, beta, leaf, clock, &mut rows, &mut keys);
        // A full generation can take milliseconds on a cold cache, so the
        // next clock check comes right after one rather than 64 ticks later.
        self.ticks |= 63;
        if let Some(Generated::Moves(moves)) = &result {
            self.stats[2] += moves.len() as u64;
            self.stats[5] += started.elapsed().as_nanos() as u64;
            // Evict the oldest lists one at a time. Clearing the whole cache
            // at once freed up to 2M rows in one step and kept a thread off
            // the clock for up to 0.33 s on the 60-second series.
            let t = Instant::now();
            while self.moves.len() >= self.room[0] || self.cached_rows + moves.len() > self.room[1] {
                let Some(old) = self.move_order.pop_front() else { break };
                if let Some(list) = self.moves.remove(&old) {
                    self.cached_rows -= list.len();
                }
            }
            self.longest_clear = self.longest_clear.max(t.elapsed());
            self.cached_rows += moves.len();
            self.move_order.push_back(key);
            self.moves.insert(key, Rc::clone(moves));
        }
        self.gen_moves = rows;
        self.gen_keys = keys;
        result
    }

    /// Rows sort by settled order (descending), then generation order. Only
    /// 8-byte keys are sorted; the rows are gathered once.
    #[allow(clippy::too_many_arguments)]
    fn generate(
        &mut self,
        board: &Plate,
        state: Position,
        beta: i32,
        leaf: bool,
        clock: bool,
        moves: &mut Vec<Move>,
        keys: &mut Vec<u64>,
    ) -> Option<Generated> {
        let me = state.turn;
        let mut push = |order: i32, m: Move| {
            keys.push(((0x7fff_ffff_i64 - i64::from(order)) as u64) << 32 | moves.len() as u64);
            moves.push(m);
        };
        let prep = &board.prepared;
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
        push(0, pass);
        let hand = state.racks[me];
        if hand.planes[0].is_power_of_two() && hand.planes[1] | hand.planes[2] == 0 {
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
                push(swing, out);
            }
        } else {
            let mut best_out: Option<Move> = None;
            for lane in 0..30 {
                if clock && self.expired() {
                    return None;
                }
                let rack = state.racks[me];
                let key = (board.lane_ids[lane], rack);
                let rows = if let Some(range) = self.lane_moves.get(&key) {
                    self.stats[4] += 1;
                    &self.lane_rows[range.clone()]
                } else {
                    self.stats[3] += 1;
                    self.lane_scratch.clear();
                    prep.walk_lane(lane, rack, |a, s, r| self.lane_scratch.push((a, s, r)));
                    // A full cache starts over rather than freezing.
                    if self.lane_moves.len() >= 2 * self.room[0]
                        || self.lane_rows.len() + self.lane_scratch.len() > self.room[1]
                    {
                        let t = Instant::now();
                        self.lane_moves.clear();
                        self.lane_rows.clear();
                        self.longest_clear = self.longest_clear.max(t.elapsed());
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
                        push(order, m);
                    }
                }
            }
            if let Some(m) = best_out {
                push(m.swing, m);
            }
        }
        keys.sort_unstable();
        let moves: Moves = keys
            .iter()
            .map(|&k| moves[(k & 0xffff_ffff) as usize])
            .collect();
        Some(Generated::Moves(moves))
    }

    fn visit<const PROOF: bool>(
        &mut self,
        board: &mut Plate,
        state: Position,
        depth: usize,
        alpha: i32,
        beta: i32,
        hint: &[(Action, i32)],
    ) -> Option<(i32, Vec<(Action, i32)>)> {
        let (value, first) = self.node::<PROOF>(board, state, depth, alpha, beta, hint, 0)?;
        let line = if PROOF || alpha + 1 == beta || self.pv[0].is_empty() {
            vec![first]
        } else {
            self.pv[0].clone()
        };
        Some((value, line))
    }

    #[allow(clippy::too_many_arguments)]
    fn node<const PROOF: bool>(
        &mut self,
        board: &mut Plate,
        state: Position,
        depth: usize,
        mut alpha: i32,
        beta: i32,
        hint: &[(Action, i32)],
        ply: usize,
    ) -> Option<(i32, (Action, i32))> {
        if self.stopped() {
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
        let key = position_key(board.h, &state);
        let entry = self.table.get(key);
        self.stats[6] += 1;
        let original_alpha = alpha;
        let before = self.horizon_visits;
        // Terminal bounds hold at any depth. A horizon bound from an equal or
        // deeper iteration may stand in for this one; it stays a horizon value.
        if let Some(hit) = entry.filter(|e| !e.horizon || (!PROOF && e.depth >= depth)) {
            let value = spread + hit.swing;
            use std::cmp::Ordering::*;
            if hit.bound == Equal
                || (hit.bound == Greater && value >= beta)
                || (hit.bound == Less && value <= alpha)
            {
                self.stats[7] += 1;
                self.horizon_visits += u64::from(hit.horizon);
                return Some((value, hit.first));
            }
        }
        let preferred = hint.first().copied().or_else(|| entry.map(|e| e.first));
        let moves = match self.moves_for(board, state, beta, depth == 1, true)? {
            Generated::Moves(rows) => rows,
            Generated::Cutoff(m) => {
                self.leaves += 1;
                let horizon =
                    m.leave.natural_letters() != 0 && !(state.scoreless == 5 && m.row.1 == 0);
                self.horizon_visits += u64::from(horizon);
                // Store settlements only: horizon leaf cutoffs are so numerous
                // that they evict the proof's entries from the two-way table.
                if !horizon {
                    self.table.insert(
                        key,
                        Hit {
                            depth,
                            swing: m.swing,
                            bound: Ordering::Greater,
                            first: m.row,
                            horizon,
                        },
                    );
                }
                if save_line {
                    self.pv[ply].push(m.row);
                }
                return Some((spread + m.swing, m.row));
            }
        };
        if PROOF
            && let Some(m) = moves.iter().find(|m| {
                (m.leave.natural_letters() == 0 || (m.row.1 == 0 && state.scoreless == 5))
                    && spread + m.swing >= beta
            })
        {
            self.table.insert(
                key,
                Hit {
                    depth,
                    swing: m.swing,
                    bound: Ordering::Greater,
                    first: m.row,
                    horizon: false,
                },
            );
            return Some((spread + m.swing, m.row));
        }
        // Far above the window, ending the game sooner shrinks the opponent's
        // remaining turns: without a table or hint move, try the move that
        // places the most tiles first. Ordering only.
        let first = preferred
            .and_then(|p| moves.iter().position(|m| m.row == p))
            .or_else(|| {
                (spread >= beta.saturating_add(FAST_OUT_MARGIN)).then(|| {
                    (0..moves.len())
                        .max_by_key(|&i| {
                            let tiles = match moves[i].row.0 {
                                Action::Place(slots) => {
                                    slots.iter().take_while(|&&x| x != 0).count()
                                }
                                _ => 0,
                            };
                            (tiles, moves[i].swing, std::cmp::Reverse(i))
                        })
                        .unwrap()
                })
            });
        let ordered = first
            .into_iter()
            .chain((0..moves.len()).filter(|&i| Some(i) != first));
        // Claim this position while it is expanded.
        let _claim = Claim(self.busy.and_then(|b| {
            let slot = &b[key[0] as usize & (b.len() - 1)];
            slot.compare_exchange(
                0,
                key[0] | 1,
                AtomicOrdering::Relaxed,
                AtomicOrdering::Relaxed,
            )
            .is_ok()
            .then_some(slot)
        }));
        if self.order_bufs.len() <= ply {
            self.order_bufs.resize_with(ply + 1, Vec::new);
        }
        let mut order = std::mem::take(&mut self.order_bufs[ply]);
        order.clear();
        order.extend(ordered);
        let limit = order.len();
        let mut next = 0;
        let mut best = i32::MIN;
        let mut first_row = moves[0].row;
        let mut outs: [Option<OutWitness>; 2] = [None, None];
        let opponent_tiles: u32 = state.racks[1 - me]
            .planes
            .iter()
            .enumerate()
            .map(|(bit, plane)| plane.count_ones() << bit)
            .sum();
        while next < order.len() {
            let (index, i) = (next, order[next]);
            next += 1;
            let m = moves[i];
            let (action, score) = m.row;
            let terminal = m.leave.natural_letters() == 0 || (score == 0 && state.scoreless == 5);
            if index > 0
                && index < limit
                && !terminal
                && depth > 1
                && self.child_busy(board, &state, m)
            {
                order.push(i);
                continue;
            }
            let reply = if terminal || depth == 1 {
                if self.expired() {
                    return None;
                }
                self.leaves += 1;
                self.horizon_visits += u64::from(!terminal);
                -(spread + m.swing)
            } else {
                if let Some(upper) = outs.iter().flatten().find_map(|out| {
                    let upper = spread + score - out.score - 2 * i32::from(m.leave.points);
                    (upper <= alpha && out.survives(action)).then_some(upper)
                }) {
                    if self.expired() {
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
                    let result = self.node::<PROOF>(
                        board,
                        child,
                        depth - 1,
                        -window,
                        -alpha,
                        next_hint,
                        ply + 1,
                    )?;
                    if scout && -result.0 > alpha && -result.0 < beta {
                        self.node::<PROOF>(
                            board,
                            child,
                            depth - 1,
                            -beta,
                            -alpha,
                            next_hint,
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
        self.order_bufs[ply] = order;
        {
            use std::cmp::Ordering::*;
            self.table.insert(
                key,
                Hit {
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

    fn setup(&mut self, view: &View) -> (Plate<'k>, Position, usize) {
        assert_eq!(
            count(&view.unseen),
            view.opponent_rack_size,
            "endgame requires an empty bag"
        );
        let board = self.root(view.board);
        let root = Position {
            racks: [view.rack.into(), view.unseen.into()],
            before: [view.rack.into(), view.unseen.into()],
            turn: 0,
            spread: view.scores[0] - view.scores[1],
            scoreless: view.scoreless,
        };
        // Each scoring turn consumes a tile; six scoreless turns settle.
        (
            board,
            root,
            6 * (1 + count(&view.rack) + count(&view.unseen)),
        )
    }

    /// Whether another searcher is expanding the position after `m`.
    fn child_busy(&self, board: &Plate, state: &Position, m: Move) -> bool {
        let Some(busy) = self.busy else { return false };
        let mut h = board.h;
        if let Action::Place(slots) = m.row.0 {
            for (q, t) in crate::lanes::placed_tiles(&slots) {
                let k = square_keys(q, t);
                h[0] ^= k[0];
                h[1] ^= k[1];
            }
        }
        let mut racks = state.racks;
        racks[state.turn] = m.leave;
        let child = Position {
            racks,
            before: state.racks,
            turn: 1 - state.turn,
            spread: 0,
            scoreless: if m.row.0 == Action::Pass {
                state.after_pass()
            } else if m.row.1 == 0 {
                state.scoreless + 1
            } else {
                0
            },
        };
        let k = position_key(h, &child)[0];
        busy[k as usize & (busy.len() - 1)].load(AtomicOrdering::Relaxed) == k | 1
    }

    /// The best static placement, or Pass when no placement exists.
    fn fallback(&mut self, board: &mut Plate, root: Position) -> ((Action, i32), usize) {
        match self.moves_for(board, root, i32::MAX, false, false) {
            Some(Generated::Moves(moves)) => (moves
                .iter()
                .find(|m| m.row.0 != Action::Pass)
                .map_or((Action::Pass, 0), |m| m.row), moves.len()),
            _ => unreachable!("an infinite beta never cuts"),
        }
    }

    fn solution(&self, best: (Action, i32), root_candidates: usize, estimate: i32) -> Solution {
        Solution {
            root_candidates, best,
            wdl: None,
            spread: None,
            pv: vec![best],
            estimate,
            depth: 0,
            nodes: 0,
            leaves: 0,
            exhausted: true,
            pv_complete: false,
            stats: [0; 8],
            lag_us: [0; 6],
        }
    }

    fn child(
        &mut self,
        board: &mut Plate,
        pos: Position,
        m: Move,
    ) -> (Position, Option<([u16; 7], PlateMark)>) {
        let mut racks = pos.racks;
        racks[pos.turn] = m.leave;
        let mut prior = pos.before;
        prior[pos.turn] = pos.racks[pos.turn];
        let (action, score) = m.row;
        let child = Position {
            racks,
            before: prior,
            turn: 1 - pos.turn,
            spread: -pos.spread - score,
            scoreless: if action == Action::Pass {
                pos.after_pass()
            } else if score == 0 {
                pos.scoreless + 1
            } else {
                0
            },
        };
        let undo = match action {
            Action::Place(slots) => Some((slots, self.push(board, &slots))),
            _ => None,
        };
        (child, undo)
    }

    /// Rebuild an exact line for a certified value: at each position take a
    /// move whose child null-window search proves the value is kept. Passes
    /// skipped by pass compression are written out so the line settles.
    fn extract(
        &mut self,
        board: &mut Plate,
        root: Position,
        value: i32,
        depth: usize,
    ) -> Option<Vec<(Action, i32)>> {
        let mut line = Vec::new();
        let mut undo = Vec::new();
        let (mut pos, mut v, mut real) = (root, value, root.scoreless);
        let result = 'walk: loop {
            let Some(Generated::Moves(moves)) = self.moves_for(board, pos, i32::MAX, false, false)
            else {
                unreachable!("an infinite beta never cuts")
            };
            let hinted = self.table.get(position_key(board.h, &pos)).map(|e| e.first);
            let first = hinted.and_then(|p| moves.iter().position(|m| m.row == p));
            let mut found = None;
            for i in first
                .into_iter()
                .chain((0..moves.len()).filter(|&i| Some(i) != first))
            {
                let m = moves[i];
                let terminal =
                    m.leave.natural_letters() == 0 || (m.row.1 == 0 && pos.scoreless == 5);
                if terminal {
                    if pos.spread + m.swing == v {
                        found = Some((m, None));
                        break;
                    }
                    continue;
                }
                let (child, mark) = self.child(board, pos, m);
                let searched = self.node::<true>(board, child, depth, -v, -v + 1, &[], 0);
                match searched {
                    Some((r, _)) if r <= -v => {
                        found = Some((m, Some((child, mark))));
                        break;
                    }
                    _ => {
                        if let Some((slots, mark)) = mark {
                            board.pop(&slots, mark);
                        }
                        if searched.is_none() {
                            break 'walk None;
                        }
                    }
                }
            }
            let Some((m, next)) = found else {
                debug_assert!(false, "no move keeps a certified value");
                break None;
            };
            line.push(m.row);
            real = if m.row.1 == 0 { real + 1 } else { 0 };
            match next {
                None => {
                    if m.row.0 == Action::Pass {
                        while real < 6 {
                            line.push((Action::Pass, 0));
                            real += 1;
                        }
                    }
                    break Some(line);
                }
                Some((child, mark)) => {
                    undo.push(mark);
                    pos = child;
                    v = -v;
                }
            }
        };
        for mark in undo.into_iter().rev().flatten() {
            board.pop(&mark.0, mark.1);
        }
        result
    }

    /// Record a certified exact spread and its replayable line. Extraction
    /// gets its own allowance; a failure leaves the value certified and the
    /// line marked incomplete.
    fn certify(
        &mut self,
        board: &mut Plate,
        root: Position,
        value: i32,
        depth: usize,
        s: &mut Solution,
    ) {
        s.spread = Some(value);
        s.wdl = Some(value.cmp(&0));
        s.estimate = value;
        s.exhausted = false;
        let (deadline, out) = (self.deadline, self.out_of_time);
        if !self.pv_within_deadline {
            self.deadline = Instant::now() + std::time::Duration::from_millis(250);
        }
        self.out_of_time = false;
        self.cap = self.nodes.saturating_add(1 << 20).min(self.pv_node_limit.unwrap_or(u64::MAX));
        if let Some(line) = self.extract(board, root, value, depth) {
            s.best = line[0];
            s.pv = line;
            s.pv_complete = true;
        }
        (self.deadline, self.out_of_time) = (deadline, out);
    }

    fn finish(&self, mut s: Solution) -> Solution {
        s.nodes = self.nodes;
        s.leaves = self.leaves;
        s.stats = self.stats;
        s
    }

    /// One full-window iteration at `depth`, within `cap` total nodes.
    /// Returns true when the iteration touched no horizon (exact spread).
    fn iterate(
        &mut self,
        board: &mut Plate,
        root: Position,
        depth: usize,
        cap: u64,
        s: &mut Solution,
    ) -> Option<bool> {
        self.cap = cap;
        self.horizon_visits = 0;
        let (value, line) = self.visit::<false>(board, root, depth, -i32::MAX, i32::MAX, &s.pv)?;
        s.pv = line;
        s.best = s.pv[0];
        s.estimate = value;
        s.depth = depth;
        Some(self.horizon_visits == 0)
    }

    fn wdl(&mut self, view: &View, node_cap: u64) -> Solution {
        let (mut board, root, terminal_depth) = self.setup(view);
        let (fallback, candidates) = self.fallback(&mut board, root);
        let mut s = self.solution(fallback, candidates, root.spread);
        s.pv.clear();
        let mut depth = 1;
        let mut budget: u64 = 2048;
        loop {
            // Ordering iterations get a quarter of the next proof's budget.
            let id_cap = if depth == 1 {
                node_cap
            } else {
                self.nodes.saturating_add(budget / 4).min(node_cap)
            };
            let completed = self.iterate(&mut board, root, depth, id_cap, &mut s);
            if completed.is_some() {
                post_iteration(view, &s, s.best, false);
            }
            match completed {
                Some(true) => {
                    self.certify(&mut board, root, s.estimate, terminal_depth, &mut s);
                    post_iteration(view, &s, s.best, proven(&s));
                    return self.finish(s);
                }
                Some(false) => depth += 1,
                None => {}
            }
            if s.pv.is_empty() {
                s.pv = vec![fallback];
            }
            if self.out_of_time || self.nodes >= node_cap {
                return self.finish(s);
            }
            self.cap = self.nodes.saturating_add(budget).min(node_cap);
            self.horizon_visits = 0;
            if let Some((value, line)) =
                self.visit::<true>(&mut board, root, terminal_depth, -1, 1, &s.pv)
            {
                assert_eq!(self.horizon_visits, 0, "terminal depth reached a horizon");
                let outcome = value.cmp(&0);
                s.wdl = Some(outcome);
                // On a proved loss every move loses: keep the spread-ranked move.
                if outcome != Ordering::Less {
                    s.best = line[0];
                    if s.pv.first() != Some(&s.best) {
                        s.pv = vec![s.best];
                    }
                }
                s.exhausted = false;
                post_iteration(view, &s, s.best, proven(&s));
                return self.finish(s);
            }
            if self.out_of_time || self.nodes >= node_cap {
                return self.finish(s);
            }
            budget = budget.saturating_mul(4);
        }
    }

    fn spread(&mut self, view: &View, node_cap: u64) -> Solution {
        let (mut board, root, terminal_depth) = self.setup(view);
        let (fallback, candidates) = self.fallback(&mut board, root);
        let mut s = self.solution(fallback, candidates, root.spread);
        s.pv.clear();
        for depth in 1.. {
            // Budget the terminal probe by work done (nodes and leaves) as v1 did.
            let before = self.nodes + self.leaves;
            let completed = self.iterate(&mut board, root, depth, node_cap, &mut s);
            if completed.is_some() {
                post_iteration(view, &s, s.best, false);
            }
            match completed {
                Some(true) => {
                    self.certify(&mut board, root, s.estimate, terminal_depth, &mut s);
                    post_iteration(view, &s, s.best, proven(&s));
                    break;
                }
                Some(false) => {}
                None => break,
            }
            if depth >= 2 {
                let allowance = (self.nodes + self.leaves - before).saturating_mul(2);
                if allowance <= (node_cap - self.nodes) / 2 {
                    self.cap = self.nodes + allowance;
                    self.horizon_visits = 0;
                    if let Some((value, line)) = self.visit::<false>(
                        &mut board,
                        root,
                        terminal_depth,
                        -i32::MAX,
                        i32::MAX,
                        &s.pv,
                    ) {
                        assert_eq!(self.horizon_visits, 0, "terminal depth reached a horizon");
                        s.depth = terminal_depth;
                        // The probe's own move, taken before extraction:
                        // proven only if the certificate's line comes out.
                        let probed = line.first().copied().unwrap_or(s.best);
                        self.certify(&mut board, root, value, terminal_depth, &mut s);
                        let (best, sure) = if s.pv_complete { (s.best, true) } else { (probed, false) };
                        post_iteration(view, &s, best, sure);
                        break;
                    }
                    // A cap-limited probe must not end the anytime search.
                    if self.out_of_time {
                        break;
                    }
                }
            }
        }
        if s.pv.is_empty() {
            s.pv = vec![fallback];
        }
        self.finish(s)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::player::{DrawBag, Rng, State};
    use crate::{Rack, Seat, referee::Referee};
    use std::{collections::HashMap, time::Duration};

    type Memo = HashMap<([u8; 225], [Rack; 2], usize, u8), i32>;

    /// Exhaustive minimax with fresh scalar generation, memoized on the full
    /// position. Returns the mover's final spread minus the current spread.
    fn future(s: &State, memo: &mut Memo) -> i32 {
        let current = s.scores[s.turn] - s.scores[1 - s.turn];
        if s.terminal {
            return 0;
        }
        let key = (s.board, s.racks, s.turn, s.scoreless);
        if let Some(&v) = memo.get(&key) {
            return v;
        }
        let mut best = i32::MIN;
        for row in crate::movegen::generate(s.kwg, &s.board, &[s.racks[s.turn]], 0) {
            let mut child = s.clone();
            child.play(row.action, row.score, &mut Rng(0));
            let child_current = child.scores[child.turn] - child.scores[1 - child.turn];
            let value = -(child_current + future(&child, memo)) - current;
            best = best.max(value);
        }
        memo.insert(key, best);
        best
    }

    /// Greedy self-play until the bag is empty and the racks are small.
    fn small_endgame(lex: &Kwg, seed: u64, max_tiles: usize) -> Option<View> {
        let mut game = Referee::new(seed);
        for _ in 0..200 {
            let public = game.observation(Seat::First).public.clone();
            if public.terminal {
                return None;
            }
            let seat = if public.turn == 0 {
                Seat::First
            } else {
                Seat::Second
            };
            let obs = game.observation(seat);
            let view = View::of(&obs);
            let tiles = count(&view.rack) + count(&view.unseen);
            if obs.bag_size == 0 && tiles <= max_tiles {
                return Some(view);
            }
            let rows = crate::movegen::generate(lex, &view.board, &[view.rack], obs.bag_size);
            let row = rows
                .iter()
                .filter(|r| matches!(r.action, Action::Place(_)))
                .max_by_key(|r| (r.score, std::cmp::Reverse(r.action)))
                .or_else(|| rows.iter().find(|r| r.action == Action::Pass))?;
            let action = crate::referee::Action::try_from(row.action).ok()?;
            game.play(action, |w| lex.contains_word(w)).ok()?;
        }
        None
    }

    fn state<'k>(lex: &'k Kwg, view: &View) -> State<'k> {
        State {
            kwg: lex,
            board: view.board,
            prepared: Prepared::new(lex, &view.board),
            racks: [view.rack, view.unseen],
            bag: DrawBag::new(&[]),
            scores: view.scores,
            turn: 0,
            scoreless: view.scoreless,
            terminal: false,
        }
    }

    /// v2 against exhaustive minimax and v1 on small real endgames, with the
    /// scoreboard set so that the exact value lands on -1, 0 and +1.
    #[test]
    #[ignore = "requires CRAB_KWG"]
    fn v2_matches_exhaustive_minimax_on_small_endgames() {
        let lex =
            Kwg::from_bytes(&std::fs::read(std::env::var("CRAB_KWG").unwrap()).unwrap()).unwrap();
        let positions: usize = std::env::var("CRAB_BRUTE_POSITIONS")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(40);
        let max_tiles: usize = std::env::var("CRAB_BRUTE_TILES")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(5);
        let (mut checked, mut seed) = (0, 0u64);
        while checked < positions {
            seed += 1;
            let Some(mut view) = small_endgame(&lex, seed, max_tiles) else {
                continue;
            };
            let reference = future(&state(&lex, &view), &mut Memo::new());
            let training_table = Table::new(1 << 15);
            for target in [-1, 0, 1, 37] {
                view.scores = [target - reference, 0];
                let deadline = Instant::now() + Duration::from_secs(30);
                let training = solve_training_in(&training_table, &lex, &view, deadline);
                assert_eq!(training.spread, Some(target), "seed {seed} training spread");
                assert!(training.pv_complete, "seed {seed} training PV");
                let mut replay = state(&lex, &view);
                for (action, score) in training.pv {
                    assert!(!replay.terminal);
                    replay.play(action, score, &mut Rng(0));
                }
                assert!(replay.terminal && replay.scores[0] - replay.scores[1] == target);
                let spread = solve_spread(&lex, &view, deadline, u64::MAX);
                assert_eq!(spread.spread, Some(target), "seed {seed} spread");
                assert!(spread.pv_complete, "seed {seed} line");
                let mut line = state(&lex, &view);
                for &(action, score) in &spread.pv {
                    assert!(!line.terminal, "seed {seed} line overruns settlement");
                    line.play(action, score, &mut Rng(0));
                }
                assert!(
                    line.terminal && line.scores[0] - line.scores[1] == target,
                    "seed {seed} line value"
                );
                let wdl = solve_wdl(&lex, &view, deadline, u64::MAX);
                assert_eq!(wdl.wdl, Some(target.cmp(&0)), "seed {seed} wdl");
                let shared = solve_wdl_threads(&lex, &view, deadline, u64::MAX, 2);
                assert_eq!(
                    shared.wdl,
                    Some(target.cmp(&0)),
                    "seed {seed} two-thread wdl"
                );
                let old = super::super::solve(&lex, &view, deadline);
                assert!(old.solved && old.spread == target, "seed {seed} v1");
                // The certified best move keeps the certified outcome.
                for (best, outcome) in [(spread.best, Some(target)), (wdl.best, None)] {
                    let mut child = state(&lex, &view);
                    child.play(best.0, best.1, &mut Rng(0));
                    let after = if child.terminal {
                        child.scores[0] - child.scores[1]
                    } else {
                        let cur = child.scores[1] - child.scores[0];
                        -(cur + future(&child, &mut Memo::new()))
                    };
                    match outcome {
                        Some(v) => assert_eq!(after, v, "seed {seed} best spread"),
                        None => assert_eq!(after.cmp(&0), target.cmp(&0), "seed {seed} best wdl"),
                    }
                }
                // A one-node cap never certifies and still returns a legal move.
                let capped = solve_wdl(&lex, &view, deadline, 1);
                assert!(capped.exhausted || capped.wdl.is_some());
            }
            checked += 1;
        }
    }
}
