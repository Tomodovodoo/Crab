//! What the pre-endgame plays on: one board per worker, racks that add and
//! subtract in one instruction, and tables that remember best moves.
//!
//! Nothing here can change a result. A remembered move is the one the plain
//! search would find; a remembered bound says that nothing in a lane beats a
//! given move for a given rack. Lanes repeat far more often than boards: two
//! boards that differ by one placement share about two thirds of them.
use super::*;
use super::lanes::{self, Ask, Before, Builder, Lanes, List};
use crate::{movegen::{best::Best, tiles_left, words::{self, Held}}, player::{late_mid, match_expectation::first_empty}};
use std::sync::atomic::AtomicU64 as Word;

/// Tiles of one rack, pool or placement: four bits for each of the 27 kinds,
/// then their number (8 bits) and their points (12 bits). Sums and
/// differences of the numbers are sums and differences of the tiles.
#[derive(Clone, Copy, PartialEq, Eq, Default, Debug, Hash)]
pub(in crate::player) struct Tiles(u128);

const UNIT: [u128; 27] = {
    let mut unit = [0; 27];
    let mut t = 0;
    while t < 27 {
        unit[t] = 1 << (4 * t) | 1 << 108 | (crate::referee::VALUES[t] as u128) << 116;
        t += 1;
    }
    unit
};

impl Tiles {
    pub fn of(rack: &Rack) -> Self {
        debug_assert!(rack.iter().all(|&n| n < 16));
        Self(rack.iter().zip(UNIT).map(|(&n, unit)| u128::from(n) * unit).sum())
    }
    pub fn one(tile: u8) -> Self {
        Self(UNIT[usize::from(tile)])
    }
    /// The tiles a move takes from the rack.
    pub fn used(action: Action) -> Self {
        match action {
            Action::Place(slots) => Self(
                slots.iter().take_while(|&&s| s != 0)
                    .map(|&s| UNIT[if s & 32 != 0 { 26 } else { usize::from(s & 31) }])
                    .sum(),
            ),
            Action::Pass => Self(0),
            Action::Exchange(tiles) => Self::of(&tiles),
        }
    }
    pub fn rack(self) -> Rack {
        std::array::from_fn(|t| (self.0 >> (4 * t)) as u8 & 15)
    }
    pub fn count(self) -> usize {
        (self.0 >> 108) as usize & 255
    }
    pub fn of_kind(self, kind: u8) -> u32 {
        (self.0 >> (4 * kind)) as u32 & 15
    }
    pub fn points(self) -> i32 {
        (self.0 >> 116) as i32
    }
    pub fn is_empty(self) -> bool {
        self.0 == 0
    }
}

impl std::ops::Add for Tiles {
    type Output = Self;
    fn add(self, other: Self) -> Self {
        Self(self.0 + other.0)
    }
}

impl std::ops::Sub for Tiles {
    type Output = Self;
    fn sub(self, other: Self) -> Self {
        debug_assert!((0..27).all(|t| (self.0 >> (4 * t)) & 15 >= (other.0 >> (4 * t)) & 15));
        Self(self.0 - other.0)
    }
}

fn fmix(mut x: u64) -> u64 {
    x ^= x >> 33;
    x = x.wrapping_mul(0xff51_afd7_ed55_8ccd);
    x ^= x >> 33;
    x = x.wrapping_mul(0xc4ce_b9fe_1a85_ec53);
    x ^ (x >> 33)
}

/// A 128-bit name for a position seen by its mover.
pub(super) fn name(board: [u64; 2], racks: [Tiles; 2], tail: [i32; 4]) -> [u64; 2] {
    let tail = tail.into_iter().fold(0u128, |sum, x| sum << 32 | u128::from(x as u32));
    done(with(with(with(board, racks[0].0), racks[1].0), tail))
}

/// A 128-bit name grown by one more value.
fn with(k: [u64; 2], x: u128) -> [u64; 2] {
    let (a, b) = (x as u64, (x >> 64) as u64);
    [
        fmix(k[0] ^ a).wrapping_add(b.wrapping_mul(0x9e37_79b9_7f4a_7c15)),
        fmix(k[1].rotate_left(29) ^ b.wrapping_mul(0xd6e8_feb8_6659_fd93)).wrapping_add(a.wrapping_mul(0x94d0_49bb_1331_11eb)),
    ]
}
fn done(k: [u64; 2]) -> [u64; 2] {
    [fmix(k[0]), fmix(k[1])]
}

/// A fixed table without locks: 128-bit names and values, two to a cache
/// line. A reader checks the name against the value it read, so a line torn
/// by another writer is a miss. Values are never zero.
///
/// It is kept from turn to turn: a value belongs to its name for good. Eight
/// bits of a name are given up for the turn it was stored in, because what
/// an earlier turn left behind makes room first.
pub(super) struct Shelf {
    lines: Box<[Line]>,
    mask: usize,
    turn: Word,
}

#[repr(align(64))]
struct Line([Word; 8]);

impl Shelf {
    const TURN: u64 = 255;

    /// `lines` is rounded up to a power of two. Pages are mapped when first
    /// written, so room that is not used costs nothing.
    pub fn new(lines: usize) -> Self {
        let lines = lines.next_power_of_two();
        let layout = std::alloc::Layout::array::<Line>(lines).expect("table size");
        // SAFETY: the layout is not empty, all-zero bytes are valid atomics,
        // and the box owns the whole allocation.
        let memory = unsafe {
            let ptr = std::alloc::alloc_zeroed(layout) as *mut Line;
            if ptr.is_null() {
                std::alloc::handle_alloc_error(layout);
            }
            Box::from_raw(std::ptr::slice_from_raw_parts_mut(ptr, lines))
        };
        Self { lines: memory, mask: lines - 1, turn: Word::new(0) }
    }

    /// What is stored from now on outlives what is there.
    pub fn next_turn(&self) {
        self.turn.fetch_add(1, Relaxed);
    }

    #[inline(always)]
    fn read(line: &Line, way: usize) -> [u64; 4] {
        std::array::from_fn(|i| line.0[4 * way + i].load(Relaxed))
    }
    #[inline(always)]
    fn holds(w: [u64; 4], key: [u64; 2]) -> bool {
        (w[1] ^ key[1]) & !Self::TURN == 0 && w[0] ^ w[2] ^ w[3] == key[0] && w[2] | w[3] != 0
    }

    #[inline]
    pub fn get(&self, key: [u64; 2]) -> Option<u128> {
        let line = &self.lines[key[0] as usize & self.mask];
        (0..2).map(|way| Self::read(line, way)).find(|&w| Self::holds(w, key)).map(|w| u128::from(w[2]) | u128::from(w[3]) << 64)
    }

    /// Stores `value` over the same name if it is there, else over the way
    /// that is worth less: a newcomer always gets in.
    #[inline]
    pub fn put(&self, key: [u64; 2], value: u128, worth: impl Fn(u128) -> u32) {
        debug_assert_ne!(value, 0);
        let line = &self.lines[key[0] as usize & self.mask];
        let turn = self.turn.load(Relaxed) & Self::TURN;
        let ways = [Self::read(line, 0), Self::read(line, 1)];
        let way = ways.iter().position(|&w| Self::holds(w, key)).unwrap_or_else(|| {
            let of = |w: [u64; 4]| match w[2] | w[3] != 0 {
                true if w[1] & Self::TURN == turn => 2 + worth(u128::from(w[2]) | u128::from(w[3]) << 64),
                old => u32::from(old),
            };
            usize::from(of(ways[1]) <= of(ways[0]))
        });
        let (a, b) = (value as u64, (value >> 64) as u64);
        for (i, w) in [key[0] ^ a ^ b, key[1] & !Self::TURN | turn, a, b].into_iter().enumerate() {
            line.0[4 * way + i].store(w, Relaxed);
        }
    }
}

/// A move with its score in 94 bits: the first square, the direction, the
/// count, then six bits a tile and the later tiles' places along the lane.
/// An exchange has no first square.
pub(super) fn pack((action, score): (Action, i32)) -> u128 {
    let slots = match action {
        Action::Place(slots) => slots,
        Action::Exchange(tiles) => {
            let each = tiles.iter().enumerate().flat_map(|(t, &n)| std::iter::repeat_n(t as u128, n.into()));
            let (n, code) = each.fold((0, 0), |(n, code), t| (n + 1, code | t << (12 + 6 * n)));
            return code | (n as u128) << 9 | 255;
        }
        Action::Pass => return 0,
    };
    let square = |s: u16| usize::from(s >> 6) - 1;
    let n = slots.iter().take_while(|&&s| s != 0).count();
    let first = square(slots[0]);
    let down = n > 1 && square(slots[1]) - first >= 15;
    let step = if down { 15 } else { 1 };
    let mut code = first as u128 | u128::from(down) << 8 | (n as u128) << 9;
    for (i, &s) in slots[..n].iter().enumerate() {
        code |= u128::from(s & 63) << (12 + 6 * i);
        if i > 0 {
            code |= (((square(s) - first) / step) as u128) << (54 + 4 * (i - 1));
        }
    }
    debug_assert!((0..1 << 16).contains(&score));
    code | (score as u128) << 78
}

pub(super) fn unpack(code: u128) -> (Action, i32) {
    let n = (code >> 9 & 7) as usize;
    if n == 0 {
        return (Action::Pass, 0);
    }
    let first = (code & 255) as usize;
    if first == 255 {
        let mut tiles = [0; 27];
        (0..n).for_each(|i| tiles[(code >> (12 + 6 * i) & 63) as usize] += 1);
        return (Action::Exchange(tiles), 0);
    }
    let mut slots = [0; 7];
    let step = if code >> 8 & 1 != 0 { 15 } else { 1 };
    for (i, slot) in slots[..n].iter_mut().enumerate() {
        let along = if i == 0 { 0 } else { (code >> (54 + 4 * (i - 1)) & 15) as usize };
        *slot = ((first + step * along + 1) << 6) as u16 | (code >> (12 + 6 * i) & 63) as u16;
    }
    (Action::Place(slots), (code >> 78) as u16 as i32)
}

/// A thread's board, played forward and back: the empty-bag solver's own, so
/// a solve starts from it as it stands. Its name follows every placement; its
/// cells and lane names follow when somebody asks for them, so a line of
/// remembered moves costs a few exclusive ors a move.
pub(in crate::player) struct Ground<'a> {
    kwg: &'a Kwg,
    pub(in crate::player) plate: Plate<'a>,
    line: Vec<(Play, Mark)>,
    /// The dictionary and the leave values.
    files: [u64; 2],
    /// The lanes at the depths of the line that were asked about.
    plies: Vec<Ply<'a>>,
}

/// The lanes of one board on the line.
struct Ply<'a> {
    /// Moves on the board, and changes to its cells so far.
    depth: usize,
    changes: usize,
    names: [[u64; 2]; 30],
    /// For racks without a blank, then for those with one.
    lists: [[Option<List<'a>>; 30]; 2],
    /// The last ply that had a list for a lane before it changed, `NONE`
    /// without one.
    from: [[u8; 30]; 2],
    /// The squares filled since the ply before, and those still empty that
    /// changed.
    since: [[u16; 2]; 30],
}
const NONE: u8 = u8::MAX;

impl<'a> Ground<'a> {
    /// The board of the turn that `shared` was made for. Its name also stands
    /// for the dictionary and the leave values.
    pub fn new(kwg: &'a Kwg, klv: &Klv, tiles: &[u8; 225], prepared: &Prepared<'a>, shared: &Statics) -> Self {
        let files = [kwg.sha256(), klv.sha256()];
        let part = |i: usize| files.iter().fold(0u64, |sum, f| fmix(sum ^ u64::from_le_bytes(f[8 * i..8 * i + 8].try_into().expect("eight bytes"))));
        Self {
            kwg,
            plate: Plate::new(kwg, &shared.lists.numbers.pool, *tiles, Some(prepared)),
            line: Vec::with_capacity(32),
            files: [part(0), part(1)],
            plies: Vec::with_capacity(32),
        }
    }

    pub fn name(&self) -> [u64; 2] {
        let name = self.plate.name();
        [name[0] ^ self.files[0], name[1] ^ self.files[1]]
    }

    pub fn push(&mut self, action: Action) {
        let play = if let Action::Place(slots) = action { Play::of(&slots) } else { Play::PASS };
        let mark = self.plate.push(play);
        self.line.push((play, mark));
    }

    /// Moves on the board since the start.
    pub fn depth(&self) -> usize {
        self.line.len()
    }
    pub fn back_to(&mut self, depth: usize) {
        while self.line.len() > depth {
            self.pop();
        }
    }
    pub fn pop(&mut self) {
        let (play, mark) = self.line.pop().expect("a move to take back");
        self.plate.pop(play, mark);
        while self.plies.last().is_some_and(|p| p.depth > self.line.len()) {
            self.plies.pop();
        }
    }

    /// Makes the last ply that of the board as it stands, once settled. Lanes
    /// that did not change keep their lists.
    fn enter(&mut self) {
        let depth = self.line.len();
        let from = self.plies.len();
        let (names, changes) = (*self.plate.settle().1, self.plate.changes());
        let ply = match self.plies.last() {
            Some(last) if last.depth == depth => return,
            None => Ply { depth, changes, names, lists: [[None; 30]; 2], from: [[NONE; 30]; 2], since: [[0; 2]; 30] },
            Some(last) => {
                let mut ply = Ply { depth, changes, names, lists: last.lists, from: last.from, since: self.plate.changed(last.changes) };
                for lane in 0..30 {
                    if names[lane] != last.names[lane] {
                        for (lists, had) in ply.lists.iter_mut().zip(&mut ply.from) {
                            if lists[lane].take().is_some() {
                                had[lane] = from as u8 - 1;
                            }
                        }
                    }
                }
                ply
            }
        };
        self.plies.push(ply);
    }

    /// What a lane without a list had when it last had one.
    fn before(&self, lane: usize, wild: bool) -> Option<Before<'a>> {
        let kind = usize::from(wild);
        let from = usize::from(self.plies.last()?.from[kind][lane]);
        let old = self.plies.get(from)?.lists[kind][lane]?;
        let [taken, altered] = self.plies[from + 1..].iter().fold([0; 2], |sum, p| [sum[0] | p.since[lane][0], sum[1] | p.since[lane][1]]);
        let only = u32::from(altered) | v2::beside(self.plate.cells(lane / 15), lane, taken.into());
        Some(Before { list: old, clear: u32::from(taken) | only, only })
    }

    pub fn tiles(&self) -> [u8; 225] {
        self.plate.tiles
    }

    /// The generator's view of the board as it stands.
    pub fn settle(&mut self) -> &Prepared<'a> {
        self.plate.settle().0
    }
}

/// The orders in which the tiles of a bag can be drawn.
pub(super) struct Orders {
    tiles: [u8; 4],
    rows: &'static [([u8; 4], u8)],
}

impl Orders {
    pub fn len(&self) -> usize {
        self.rows.len()
    }
    /// Each order that differs, and the number of orderings of the physical
    /// tiles it stands for: they add up to the factorial of the bag.
    pub fn iter(&self) -> impl Iterator<Item = ([u8; 4], i64)> + use<> {
        let tiles = self.tiles;
        self.rows.iter().map(move |&(at, ways)| (at.map(|i| tiles[usize::from(i)]), ways.into()))
    }
}

/// The first `ours` tiles drawn go to one rack, so their order does not
/// count. Which orders differ depends only on which tiles are equal.
pub(super) fn orders(bag: &Rack, ours: usize) -> Orders {
    static TABLE: std::sync::OnceLock<Vec<Vec<([u8; 4], u8)>>> = std::sync::OnceLock::new();
    let table = TABLE.get_or_init(|| {
        (0..5 * 5 * 8usize).map(|i| {
            let (n, ours, equal) = (i / 40, (i / 8 % 5).min(i / 40), i % 8);
            let mut kinds = [0; 4];
            for t in 1..4 {
                kinds[t] = if equal >> (t - 1) & 1 != 0 { kinds[t - 1] } else { t as u8 };
            }
            distinct(&kinds[..n], ours)
        }).collect()
    });
    let mut tiles = [0; 4];
    let mut n = 0;
    for (t, &k) in bag.iter().enumerate() {
        tiles[n..n + usize::from(k)].fill(t as u8);
        n += usize::from(k);
    }
    let equal: usize = (1..n).filter(|&t| tiles[t] == tiles[t - 1]).map(|t| 1 << (t - 1)).sum();
    Orders { tiles, rows: &table[n * 40 + ours.min(4) * 8 + equal] }
}

/// The distinct orders of tiles named by their first equal's place.
fn distinct(kinds: &[u8], ours: usize) -> Vec<([u8; 4], u8)> {
    fn permute(kinds: &[u8], ours: usize, i: usize, used: u8, row: &mut [u8; 4], out: &mut Vec<([u8; 4], u8)>) {
        if i == kinds.len() {
            let mut row = *row;
            row[..ours].sort_unstable();
            match out.iter_mut().find(|(r, _)| *r == row) {
                Some((_, ways)) => *ways += 1,
                None => out.push((row, 1)),
            }
            return;
        }
        for j in (0..kinds.len()).filter(|j| used & 1 << j == 0) {
            row[i] = kinds[j];
            permute(kinds, ours, i + 1, used | 1 << j, row, out);
        }
    }
    let mut out = Vec::new();
    permute(kinds, ours, 0, 0, &mut [0; 4], &mut out);
    out
}

/// The most tiles in a bag here.
pub(in crate::player) const MOST: usize = 14;

/// Racks, bag, scores and turn: everything of a position but its board. The
/// side it was made for is seat 0.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(in crate::player) struct Stand {
    pub racks: [Tiles; 2],
    /// Drawn from the end.
    pub bag: [u8; MOST],
    pub left: u8,
    pub turn: u8,
    pub scoreless: u8,
    pub terminal: bool,
    pub scores: [i32; 2],
}

impl Stand {
    pub fn me(&self) -> usize {
        usize::from(self.turn)
    }
    pub fn margin(&self) -> i32 {
        self.scores[self.me()] - self.scores[1 - self.me()]
    }
    pub fn bag(&self) -> Tiles {
        self.bag[..usize::from(self.left)].iter().fold(Tiles::default(), |sum, &t| sum + Tiles::one(t))
    }

    /// The next draws come from the other end of the bag.
    pub fn turn_round(&mut self) {
        self.bag[..usize::from(self.left)].reverse();
    }

    /// The mover plays `row`: tiles, draws, scores, the end of the game.
    pub fn play(&mut self, row: (Action, i32)) {
        self.play_with(row, &mut Rng::new(0));
    }

    /// `play` where `rng` says how deep the tiles of an exchange go.
    pub fn play_with(&mut self, (action, score): (Action, i32), rng: &mut Rng) {
        let me = self.me();
        let used = Tiles::used(action);
        let mut rack = self.racks[me] - used;
        for _ in 0..used.count().min(self.left.into()) {
            self.left -= 1;
            rack = rack + Tiles::one(self.bag[usize::from(self.left)]);
        }
        if let Action::Exchange(tiles) = action {
            for (tile, &n) in tiles.iter().enumerate() {
                for _ in 0..n {
                    let (at, end) = (rng.below(usize::from(self.left) + 1), usize::from(self.left));
                    self.bag.copy_within(at..end, at + 1);
                    self.bag[at] = tile as u8;
                    self.left += 1;
                }
            }
        }
        self.racks[me] = rack;
        self.scores[me] += score;
        self.scoreless = if score == 0 { self.scoreless + 1 } else { 0 };
        let out = rack.is_empty();
        self.terminal = out || self.scoreless == 6;
        if self.terminal {
            for seat in 0..2 {
                let held = self.racks[seat].points();
                self.scores[seat] -= held;
                if out {
                    self.scores[me] += held;
                }
            }
        }
        self.turn ^= 1;
    }
}

/// What outlives a turn. The names say which dictionary and which leave
/// values an answer belongs to.
pub(super) struct Tables {
    /// Best moves by position with tiles in the bag, where the same question
    /// comes back for every draw.
    whole: Shelf,
    pub replies: Shelf,
    pub ends: Shelf,
    /// Bounds of positions with tiles in the bag: see `prune`.
    pub known: Shelf,
    /// Made for one long search, which keeps them to itself.
    roomy: bool,
}

static IDLE: std::sync::Mutex<Vec<Tables>> = std::sync::Mutex::new(Vec::new());

/// Puts what a turn is done with among the idle for the next one, or frees it
/// if two are there. A turn that starts while threads of the last are still
/// at work makes its own, and so many of them never come into use again.
pub(super) fn keep<T>(idle: &std::sync::Mutex<Vec<T>>, one: T) {
    const KEPT: usize = 2;
    let mut kept = idle.lock().unwrap_or_else(|p| p.into_inner());
    if kept.len() < KEPT {
        kept.push(one);
    } else {
        // Nobody waits for the list while it is freed.
        drop(kept);
        drop(one);
    }
}

impl Tables {
    pub fn take() -> Self {
        let idle = IDLE.lock().unwrap_or_else(|p| p.into_inner()).pop();
        let tables = idle.unwrap_or_else(|| Self {
            whole: Shelf::new(1 << 15),
            replies: Shelf::new(1 << 16),
            ends: Shelf::new(1 << 19),
            known: Shelf::new(1 << 16),
            roomy: false,
        });
        for shelf in [&tables.whole, &tables.replies, &tables.ends, &tables.known] {
            shelf.next_turn();
        }
        tables
    }
    /// Room for minutes, 445 MB when all of it is used.
    fn roomy() -> Self {
        Self { whole: Shelf::new(1 << 17), replies: Shelf::new(1 << 19), ends: Shelf::new(1 << 22), known: Shelf::new(1 << 21), roomy: true }
    }
    pub fn give_back(self) {
        if !self.roomy {
            keep(&IDLE, self);
        }
    }
    /// Tests and benchmarks that count work start from nothing.
    pub fn forget() {
        IDLE.lock().unwrap_or_else(|p| p.into_inner()).clear();
    }
}

/// What a rack's kept tiles are worth: the leave table with tiles in the bag,
/// by the smallest bag that ranks moves alike; the points of the other rack
/// once it is empty.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Worth {
    Bag(u8),
    Empty(u8),
}

const SET: u128 = 1 << 95;

/// What the threads of one search share of the static policy.
pub(in crate::player) struct Statics {
    /// There until the end, when the next search gets them.
    tables: Option<Tables>,
    pub(super) lists: Lanes,
}

impl Statics {
    /// Whether they can be had for `view`: a set has a bit for each of 30
    /// letters and two blanks, ours and unseen.
    pub fn fits(view: &View) -> bool {
        let blanks = view.rack[26] + view.unseen[26];
        blanks <= 2 && count(&view.rack) + count(&view.unseen) <= 30 + usize::from(blanks)
    }
    /// For a turn of the search that plays whole games from bag 5 up.
    pub fn eager(view: &View) -> Self {
        let mut statics = Self::new(view);
        statics.lists.first = Lanes::SOON;
        statics
    }
    /// For the turn of `view`.
    pub fn new(view: &View) -> Self {
        Self { tables: Some(Tables::take()), lists: Lanes::new(view) }
    }
    /// For minutes on `view`.
    pub(super) fn roomy(view: &View) -> Self {
        Self { tables: Some(Tables::roomy()), lists: Lanes::new(view) }
    }
    pub(super) fn tables(&self) -> &Tables {
        self.tables.as_ref().expect("there until the end")
    }
}

impl Drop for Statics {
    fn drop(&mut self) {
        if let Some(tables) = self.tables.take() {
            tables.give_back();
        }
    }
}

/// One thread's side of the static policy.
pub(in crate::player) struct Finder<'a> {
    klv: &'a Klv,
    shared: &'a Statics,
    /// What racks keep, with tiles in the bag.
    cards: Vec<Option<Card>>,
    /// Racks ready for the lanes without a list, by the bag's class.
    held: Vec<(Option<(Tiles, u8)>, Held)>,
    builder: Builder,
}

impl<'a> Finder<'a> {
    pub fn new(klv: &'a Klv, shared: &'a Statics) -> Self {
        Self {
            klv,
            shared,
            cards: (0..256).map(|_| None).collect(),
            held: (0..16).map(|_| Default::default()).collect(),
            builder: Builder::default(),
        }
    }

    /// Static moves on `ground` from an empty bag to the end of the game: the
    /// final spread for the mover, whether the first move goes out and wins,
    /// and how often the mover wins with best play.
    pub fn play_out(&mut self, ground: &mut Ground<'a>, start: &Stand) -> (i32, bool, f64) {
        let (me, mut s, depth) = (start.me(), *start, ground.depth());
        let first = self.best(ground, &s);
        let mut row = first;
        loop {
            ground.push(row.0);
            s.play(row);
            if s.terminal {
                break;
            }
            row = self.best(ground, &s);
        }
        let played = s.scores[me] - s.scores[1 - me];
        let won = ground.depth() == depth + 1 && played > 0;
        ground.back_to(depth);
        let (left, theirs) = (start.racks[me] - Tiles::used(first.0), start.racks[1 - me]);
        let seen = Some(late_mid::chance(played));
        (played, won, first_empty(start.margin() + first.1, &left.rack(), &theirs.rack(), seen))
    }

    /// The mover's static move at an empty bag alone: the final spread that
    /// static play would reach on average (fitted, 18 points either way),
    /// whether that move goes out and wins, and how often the mover wins with
    /// best play.
    pub fn glance(&mut self, ground: &mut Ground<'a>, s: &Stand) -> (i32, bool, f64) {
        let row = self.best(ground, s);
        let (left, theirs) = (s.racks[s.me()] - Tiles::used(row.0), s.racks[1 - s.me()]);
        let lead = s.margin() + row.1;
        let spread = lead + if left.is_empty() { 2 * theirs.points() } else { (7 * theirs.points() - 14 * left.points() - 24 * theirs.count() as i32 - 80) / 10 };
        (spread, left.is_empty() && spread > 0, first_empty(lead, &left.rack(), &theirs.rack(), None))
    }

    /// The static policy's move for the mover of `s` on `ground`: what
    /// `player::best` returns.
    pub fn best(&mut self, ground: &mut Ground<'a>, s: &Stand) -> (Action, i32) {
        self.reply(ground, s.racks[s.me()], s.racks[1 - s.me()], s.left.into())
    }

    /// The same for `rack` against `theirs` with `left` tiles in the bag.
    pub fn reply(&mut self, ground: &mut Ground<'a>, rack: Tiles, theirs: Tiles, left: usize) -> (Action, i32) {
        let (klv, shared) = (self.klv, self.shared);
        let Self { cards, held, builder, .. } = self;
        let (tables, lists) = (shared.tables(), &shared.lists);
        let worth = if left > 0 { Worth::Bag(tiles_left::class(left) as u8) } else { Worth::Empty(theirs.points() as u8) };
        let whole = match worth {
            Worth::Bag(bag) => Some(done(with(with(ground.name(), rack.0), bag.into()))),
            Worth::Empty(_) => None,
        };
        if let Some(v) = whole.and_then(|k| tables.whole.get(k)) {
            return unpack(v);
        }
        let kwg = ground.kwg;
        let general = |prepared: &Prepared| match worth {
            Worth::Bag(bag) => words::best_klv(prepared, &rack.rack(), bag.into(), klv),
            Worth::Empty(theirs) => words::best_last(prepared, &rack.rack(), theirs.into()),
        };
        if let Worth::Empty(_) = worth && rack.count() == 1 {
            // The last tile goes out if it can: any square beats keeping it.
            let tile = rack.0.trailing_zeros() as u8 / 4;
            return ground.settle().best_single_out(tile).unwrap_or((Action::Pass, 0));
        }
        let set = lists.numbers.set(rack);
        let Some(part) = lists.numbers.part(set) else {
            let row = general(ground.settle());
            return (row.action, row.score);
        };
        ground.enter();
        let wild = set & BLANKS != 0;
        let kind = usize::from(wild);
        let here = &ground.plies[ground.plies.len() - 1];
        for lane in (0..30).filter(|&lane| here.lists[kind][lane].is_none()) {
            lists.fetch(lanes::named(here.names[lane], wild));
        }
        // Lanes with a list, then what the others had before they changed.
        let (mut plays, mut olds) = ([None; 30], [None; 30]);
        let mut cold = 0u32;
        for lane in 0..30 {
            let here = &ground.plies[ground.plies.len() - 1];
            if here.lists[kind][lane].is_none() {
                let (name, before) = (lanes::named(here.names[lane], wild), ground.before(lane, wild));
                let made = lists.get(kwg, builder, ground.plate.cells(lane / 15), lane, name, wild, before);
                ground.plies.last_mut().expect("just entered").lists[kind][lane] = made;
                if made.is_none() {
                    olds[lane] = before;
                    cold |= 1 << lane;
                }
            }
            plays[lane] = ground.plies[ground.plies.len() - 1].lists[kind][lane].map(|list| (list, 0));
        }
        let at = done(with(ground.files, rack.0))[0] as usize;
        // Start from passing, where every tile stays, or the best exchange.
        let mut winner = Best { action: Action::Pass, score: 0, equity: (-2 * rack.points() - 10) as f32 };
        let ask = match worth {
            Worth::Empty(theirs) => Ask::Empty { held: rack.points(), theirs: theirs.into() },
            Worth::Bag(bag) => {
                let at = at & (cards.len() - 1);
                let card = Card::ready(&mut cards[at], klv, rack, bag);
                winner = card.rest;
                Ask::Leaves { kept: &card.kept, full: card.full, placed: &card.placed, most: card.most }
            }
        };
        lanes::scan(&plays, part, set, ask, &mut winner);
        if cold != 0 {
            // The plays that no change touched, then those that cover one.
            let (mut plays, mut only) = ([None; 30], [u32::MAX; 30]);
            for (lane, old) in olds.iter().enumerate() {
                if let Some(old) = old {
                    (plays[lane], only[lane]) = (Some((old.list, old.clear)), old.only);
                }
            }
            lanes::scan(&plays, part, set, ask, &mut winner);
            let at = at & (held.len() - 1);
            let (name, held) = &mut held[at];
            let (bag, placed) = match worth {
                Worth::Bag(bag) => (bag, tiles_left::by_played(bag.into())),
                Worth::Empty(theirs) => (0, std::array::from_fn(|t| if t == rack.count() { 2. * f32::from(theirs) } else { 0. })),
            };
            if *name != Some((rack, bag)) {
                *name = Some((rack, bag));
                if bag == 0 { held.last(kwg, &rack.rack()) } else { held.klv(kwg, klv, &rack.rack(), bag.into()) }
            }
            winner = held.best_in(ground.settle(), &placed, winner, cold, &only);
        }
        #[cfg(debug_assertions)]
        {
            let row = general(ground.settle());
            assert_eq!((winner.action, winner.score), (row.action, row.score), "not the general search's move");
        }
        if let Some(whole) = whole {
            tables.whole.put(whole, pack((winner.action, winner.score)) | SET, |_| 0);
        }
        (winner.action, winner.score)
    }
}

/// What a rack keeps when it plays, with tiles in the bag.
struct Card {
    rack: Tiles,
    /// The bag's class.
    bag: u8,
    /// The worth of what stays, by the rack's tiles in letter order, the
    /// blanks last; the mask of all of them; what a play is worth for the
    /// tiles it leaves in the bag; and the most by which all of that exceeds
    /// minus twice the points played.
    kept: [f32; 128],
    full: u8,
    placed: [f32; 8],
    most: f32,
    /// The best pass or exchange.
    rest: Best,
}

impl Card {
    /// The rack's card, made anew if another rack took its place.
    fn ready<'c>(place: &'c mut Option<Self>, klv: &Klv, rack: Tiles, bag: u8) -> &'c Self {
        if place.as_ref().is_none_or(|c| (c.rack, c.bag) != (rack, bag)) {
            *place = Some(Self::new(klv, rack, bag));
        }
        place.as_ref().expect("just made")
    }

    fn new(klv: &Klv, rack: Tiles, bag: u8) -> Self {
        let rest = Best { action: Action::Pass, score: 0, equity: f32::NEG_INFINITY };
        let mut card = Self { rack, bag, kept: [0.; 128], full: 0, placed: tiles_left::by_played(bag.into()), most: f32::NEG_INFINITY, rest };
        // The leave table numbers the tiles in another order.
        let counts = rack.rack();
        let mut tiles = [(0u8, 0usize); 7];
        let mut n = 0;
        for tile in crate::klv::ORDER {
            for _ in 0..counts[usize::from(tile)] {
                tiles[n] = (tile, n);
                n += 1;
            }
        }
        let values = klv.statics(bag.into()).subset_values(&tiles.map(|t| t.0)[..n], &crate::klv::ranks(&tiles.map(|t| t.0)[..n]));
        tiles[..n].sort_unstable();
        card.full = ((1u32 << n) - 1) as u8;
        let mut theirs = [0usize; 128];
        let mut points = [0i32; 128];
        for (i, (tile, slot)) in tiles[..n].iter().enumerate() {
            for m in 0..1 << i {
                theirs[m | 1 << i] = theirs[m] | 1 << slot;
                points[m | 1 << i] = points[m] + i32::from(crate::referee::VALUES[usize::from(*tile)]);
            }
        }
        let full = usize::from(card.full);
        card.rest.equity = values[(1 << n) - 1];
        if bag >= 7 {
            card.rest = crate::movegen::words::nonplacement(klv, &counts, bag.into());
        }
        for stay in 0..=full {
            card.kept[stay] = values[theirs[stay]];
            if stay != full {
                let gain = card.placed[(full ^ stay).count_ones() as usize] - (2 * points[full ^ stay]) as f32;
                card.most = card.most.max(gain + card.kept[stay]);
            }
        }
        // Against rounding.
        card.most += 0.01;
        card
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::player::{DrawBag, State, best};

    /// Two are kept for the next turn, the rest is freed at once.
    #[test]
    fn idle_tables_are_two_at_most() {
        let (idle, one) = (std::sync::Mutex::new(Vec::new()), std::sync::Arc::new(()));
        (0..5).for_each(|_| keep(&idle, one.clone()));
        assert_eq!((idle.lock().unwrap().len(), std::sync::Arc::strong_count(&one)), (2, 3));
        idle.lock().unwrap().pop();
        keep(&idle, one.clone());
        assert_eq!(std::sync::Arc::strong_count(&one), 3);
    }

    /// Static play from every kind of late position, on both boards at once,
    /// from racks that can be there and from racks only imagined.
    #[test]
    #[ignore = "set CRAB_KWG and CRAB_KLV"]
    fn remembered_moves_are_the_static_policys() {
        let (kwg, klv) = super::super::tests::lexicon();
        kwg.word_map();
        let all = super::super::tests::positions();
        let mut rng = Rng::new(7);
        for bag in 1..=4 {
            for (_, view) in all.iter().filter(|v| v.0 == bag) {
                let shared = Statics::new(view);
                let mut finder = Finder::new(&klv, &shared);
                let prepared = Prepared::new(&kwg, &view.board);
                let mut ground = Ground::new(&kwg, &klv, &view.board, &prepared, &shared);
                for round in 0..40 {
                    // The first are ours, the last are the bag.
                    let mut tiles = [tiles_of(&view.rack), tiles_of(&view.unseen)].concat();
                    rng.shuffle(&mut tiles[if round % 2 == 0 { count(&view.rack) } else { 0 }..]);
                    let rack = |part: &[u8]| part.iter().fold([0; 27], |mut r: Rack, &t| { r[usize::from(t)] += 1; r });
                    let (ours, rest) = tiles.split_at(count(&view.rack));
                    let (theirs, draws) = rest.split_at(view.opponent_rack_size);
                    let mut old = State {
                        kwg: &kwg, board: view.board, prepared: prepared.clone(), racks: [rack(ours), rack(theirs)], bag: DrawBag::new(draws),
                        scores: view.scores, turn: 0, scoreless: view.scoreless, terminal: false,
                    };
                    let mut new = Stand {
                        racks: old.racks.map(|r| Tiles::of(&r)), bag: std::array::from_fn(|i| draws.get(i).copied().unwrap_or(0)), left: bag as u8,
                        turn: 0, scoreless: view.scoreless, terminal: false, scores: view.scores,
                    };
                    let mut plies = 0;
                    while !old.terminal {
                        let next = finder.best(&mut ground, &new);
                        assert_eq!(next, best(&kwg, &klv, &old), "after {plies} plies");
                        assert_eq!(unpack(pack(next)), next);
                        old.play(next.0, next.1, &mut Rng::new(0));
                        ground.push(next.0);
                        new.play(next);
                        plies += 1;
                        assert_eq!(ground.plate.tiles, old.board);
                        assert_eq!((new.scores, new.me(), new.scoreless, new.terminal, usize::from(new.left)), (old.scores, old.turn, old.scoreless, old.terminal, old.bag.len()));
                        assert_eq!(new.racks.map(Tiles::rack), old.racks);
                    }
                    for _ in 0..plies {
                        ground.pop();
                    }
                    assert_eq!(ground.plate.tiles, view.board);
                    ground.settle();
                }
                assert!(shared.lists.built() > 0);
            }
        }
    }
}
