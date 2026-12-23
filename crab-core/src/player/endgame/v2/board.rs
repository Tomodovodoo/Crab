//! A board that can be played forward and back, with 128-bit identities for
//! itself, its lanes and the positions on it.
use super::super::square_hash;
use super::tiles::{Play, Pool, Position};
use crate::movegen::{Cell, Kwg, Prepared};

/// A board, the cells a generator reads and what names them.
pub(in crate::player) struct Plate<'k> {
    pub(super) kwg: &'k Kwg,
    /// Letters some tile of the pool can be.
    letters: u32,
    pub(in crate::player) tiles: [u8; 225],
    /// Current only after `settle`, as are the lane names.
    prepared: Prepared<'k>,
    lanes: [[u64; 2]; 30],
    name: [u64; 2],
    undo: Vec<Undo>,
    /// The placements played, and how many of them the cells know. A
    /// position answered by the table never needs its cells.
    placed: Vec<[u16; 7]>,
    settled: usize,
    checks: Checks,
}

/// The letters that fit between two runs of a cross word, by the runs.
struct Checks(Box<[(u64, u32)]>);

impl Checks {
    const BITS: u32 = 13;

    fn letters(&mut self, kwg: &Kwg, left: &[u8], right: &[u8]) -> u32 {
        // One letter alone has a table of its own; more than eleven do not
        // fit in the key.
        if !(2..=11).contains(&(left.len() + right.len())) {
            return kwg.cross_letters(left, right);
        }
        let key = left.iter().chain([&0]).chain(right).fold(1u64, |key, &t| key << 5 | u64::from(t));
        let slot = &mut self.0[(key.wrapping_mul(0x9e37_79b9_7f4a_7c15) >> (64 - Self::BITS)) as usize];
        if slot.0 != key {
            *slot = (key, kwg.cross_letters(left, right));
        }
        debug_assert_eq!(slot.1, kwg.cross_letters(left, right));
        slot.1
    }
}

/// A cell before a change, and what the change did to its lane's name.
struct Undo {
    cell: Cell,
    index: u16,
    name: [u64; 2],
}

/// Where to go back to.
#[derive(Clone, Copy)]
pub(in crate::player) struct Mark {
    name: [u64; 2],
    changes: usize,
    settled: usize,
}

fn square_keys(q: usize, t: u8) -> [u64; 2] {
    [square_hash(q, t), square_hash(q + 1024, t ^ 0x5a)]
}

impl<'k> Plate<'k> {
    /// `prepared` holds the cells of `tiles`, when the caller has them.
    pub(in crate::player) fn new(kwg: &'k Kwg, pool: &Pool, tiles: [u8; 225], prepared: Option<&Prepared<'k>>) -> Self {
        let mut name = [0u64; 2];
        for (q, &t) in tiles.iter().enumerate().filter(|(_, t)| **t != 0) {
            let k = square_keys(q, t);
            name[0] ^= k[0];
            name[1] ^= k[1];
        }
        let prepared = prepared.map_or_else(|| Prepared::new(kwg, &tiles), Prepared::clone);
        Self {
            kwg,
            letters: pool.letters,
            name,
            tiles,
            lanes: std::array::from_fn(|lane| lane_name(&prepared.cells, lane, pool.letters)),
            prepared,
            undo: Vec::new(),
            placed: Vec::new(),
            settled: 0,
            checks: Checks(vec![(0, 0); 1 << Checks::BITS].into()),
        }
    }

    /// Places the tiles and names the board. Cells and lane names follow in
    /// `settle`, only when a generation needs them.
    pub(in crate::player) fn push(&mut self, play: Play) -> Mark {
        let mark = Mark { name: self.name, changes: self.undo.len(), settled: self.settled };
        for (q, t) in play.placed() {
            debug_assert_eq!(self.tiles[q], 0);
            self.tiles[q] = t;
            let k = square_keys(q, t);
            self.name[0] ^= k[0];
            self.name[1] ^= k[1];
        }
        self.placed.push(play.slots());
        mark
    }

    /// Brings the cells and lane names up to date with every placement.
    pub(in crate::player) fn settle(&mut self) -> (&Prepared<'k>, &[[u64; 2]; 30]) {
        if self.settled < self.placed.len() {
            let Self { kwg, letters, tiles, prepared, lanes, undo, placed, settled, checks, .. } = self;
            let kwg: &Kwg = kwg;
            let changes = undo.len();
            let new = placed[*settled..].iter().flat_map(crate::lanes::placed_tiles);
            crate::lanes::update_cells_with(
                kwg, tiles, &mut prepared.cells, new,
                |left, right| checks.letters(kwg, left, right),
                |axis, q, old| undo.push(Undo { cell: old, index: (axis * 225 + q) as u16, name: [0; 2] }),
            );
            // Each changed cell is there once, with its old value.
            for change in &mut undo[changes..] {
                let (axis, q) = (usize::from(change.index) / 225, usize::from(change.index) % 225);
                let lane = crate::lanes::lane_of(axis, q);
                let position = if axis == 0 { q % 15 } else { q / 15 };
                let old = cell_key(lane, position, change.cell, *letters);
                let new = cell_key(lane, position, prepared.cells[axis][q], *letters);
                change.name = [old[0] ^ new[0], old[1] ^ new[1]];
                lanes[lane][0] ^= change.name[0];
                lanes[lane][1] ^= change.name[1];
            }
            *settled = placed.len();
        }
        #[cfg(debug_assertions)]
        for lane in 0..30 {
            assert_eq!(self.lanes[lane], lane_name(&self.prepared.cells, lane, self.letters), "incremental lane name");
        }
        (&self.prepared, &self.lanes)
    }

    pub(in crate::player) fn pop(&mut self, play: Play, mark: Mark) {
        for (square, _) in play.placed() {
            self.tiles[square] = 0;
        }
        // Latest first: a cell changed twice ends as it began.
        for change in self.undo.drain(mark.changes..).rev() {
            let i = usize::from(change.index);
            self.prepared.cells[i / 225][i % 225] = change.cell;
            let lane = crate::lanes::lane_of(i / 225, i % 225);
            self.lanes[lane][0] ^= change.name[0];
            self.lanes[lane][1] ^= change.name[1];
        }
        self.name = mark.name;
        self.settled = mark.settled;
        self.placed.pop();
    }

    /// The lanes that are not what they were at `mark`, once settled, and by
    /// lane the squares that changed for a tile of the pool.
    pub(super) fn since(&self, mark: &Mark) -> (u32, [u16; 30]) {
        debug_assert_eq!(self.settled, self.placed.len());
        let (mut lanes, mut squares) = (0, [0; 30]);
        for change in self.undo[mark.changes..].iter().filter(|c| c.name != [0; 2]) {
            let (axis, q) = (usize::from(change.index) / 225, usize::from(change.index) % 225);
            let lane = crate::lanes::lane_of(axis, q);
            lanes |= 1 << lane;
            squares[lane] |= 1 << if axis == 0 { q % 15 } else { q / 15 };
        }
        (lanes, squares)
    }

    /// The cells of a lane, once settled.
    #[inline(always)]
    pub(super) fn line(&self, lane: usize) -> [Cell; 15] {
        let cells = &self.prepared.cells[lane / 15];
        std::array::from_fn(|p| cells[crate::lanes::lane_square(lane, p)])
    }

    /// The lanes that `play` changes and that `matters` keeps. It sees the
    /// cells after `play`, with any letter allowed where a cross word
    /// changed, and which squares changed. `play` is on the tiles, the cells
    /// are from just before it.
    #[inline(always)]
    pub(super) fn loosely(&self, play: Play, mut matters: impl FnMut(usize, &[Cell; 15], u16) -> bool) -> u32 {
        debug_assert_eq!(self.settled + 1, self.placed.len());
        let value = |q: usize| crate::movegen::value(self.tiles[q]) as u8;
        // The sum of the tiles that follow a square, and the empty one after.
        let run = |from: usize, vertical: bool, forward: bool| {
            let (mut at, mut sum) = (from, 0);
            loop {
                match crate::movegen::step(at, vertical, forward) {
                    Some(next) if self.tiles[next] != 0 => {
                        at = next;
                        sum += value(next);
                    }
                    end => return (sum, end),
                }
            }
        };
        let lane = play.lane();
        let down = lane >= 15;
        let place = |axis: usize, q: usize| (crate::lanes::lane_of(axis, q), if axis == 0 { q % 15 } else { q / 15 });
        // By lane, position and score: a cross word ends there.
        let (mut ends, mut n) = ([(0usize, 0usize, 0u8); 16], 0);
        let mut word = |first: usize, vertical: bool| {
            let (back, start) = run(first, vertical, false);
            let (on, end) = run(first, vertical, true);
            for (end, forward) in [(start, false), (end, true)] {
                if let Some(q) = end {
                    let (lane, position) = place(usize::from(!vertical), q);
                    ends[n] = (lane, position, back + value(first) + on + run(q, vertical, forward).0);
                    n += 1;
                }
            }
        };
        let mut open = 0;
        let mut look = |lane: usize, line: &[Cell; 15], changed: u16| open |= u32::from(matters(lane, line, changed)) << lane;
        let mut line = self.line(lane);
        for (q, t) in play.placed() {
            line[place(lane / 15, q).1] = Cell { tile: t, ..Cell::default() };
            let (across, position) = place(usize::from(!down), q);
            let mut other = self.line(across);
            other[position] = Cell { tile: t, ..Cell::default() };
            look(across, &other, 1 << position);
            word(q, !down);
        }
        look(lane, &line, play.squares() as u16);
        word(play.placed().next().expect("a tile").0, down);
        let mut done = 0u32;
        for i in 0..n {
            let lane = ends[i].0;
            if done >> lane & 1 != 0 {
                continue;
            }
            done |= 1 << lane;
            let (mut line, mut changed) = (self.line(lane), 0);
            for &(_, position, score) in ends[i..n].iter().filter(|e| e.0 == lane) {
                line[position] = Cell { cross: true, cross_score: score, mask: u32::MAX, ..line[position] };
                changed |= 1 << position;
            }
            look(lane, &line, changed);
        }
        open
    }

    /// The board's name after `play`, without playing it.
    #[inline(always)]
    pub(super) fn name_after(&self, play: Play) -> [u64; 2] {
        play.placed().fold(self.name, |h, (q, t)| {
            let k = square_keys(q, t);
            [h[0] ^ k[0], h[1] ^ k[1]]
        })
    }

    #[inline(always)]
    pub(in crate::player) fn name(&self) -> [u64; 2] {
        self.name
    }

    /// Whether a play that was there before the last `since` placements still
    /// is, word for word: none of them took one of its squares or touches a
    /// word it makes.
    pub(super) fn stands(&self, play: Play, since: usize) -> bool {
        let mut recent = [0u64; 4];
        for (q, _) in self.placed[self.placed.len() - since..].iter().flat_map(crate::lanes::placed_tiles) {
            recent[q / 64] |= 1 << (q % 64);
        }
        let new = |q: usize| recent[q / 64] >> (q % 64) & 1 != 0;
        play.placed().all(|(q, _)| {
            !new(q)
                && [(false, false), (false, true), (true, false), (true, true)].into_iter().all(|(vertical, forward)| {
                    let mut at = q;
                    while let Some(next) = crate::movegen::step(at, vertical, forward).filter(|&n| self.tiles[n] != 0) {
                        if new(next) {
                            return false;
                        }
                        at = next;
                    }
                    true
                })
        })
    }

    /// How far the changes go, to ask later what came after.
    pub(in crate::player) fn changes(&self) -> usize {
        self.undo.len()
    }

    /// By lane, the positions filled since `changes` stood at `since`, and
    /// those still empty that take other letters or score otherwise now, for
    /// the tiles of the pool. Once settled.
    pub(in crate::player) fn changed(&self, since: usize) -> [[u16; 2]; 30] {
        debug_assert_eq!(self.settled, self.placed.len());
        let mut out = [[0; 2]; 30];
        for change in &self.undo[since..] {
            let (axis, q) = (usize::from(change.index) / 225, usize::from(change.index) % 225);
            let lane = crate::lanes::lane_of(axis, q);
            let position = if axis == 0 { q % 15 } else { q / 15 };
            let (old, new) = (&change.cell, &self.prepared.cells[axis][q]);
            if new.tile != 0 {
                out[lane][0] |= 1 << position;
            } else if (old.mask | new.mask) & self.letters != 0
                && ((old.mask ^ new.mask) & self.letters != 0 || old.cross != new.cross || old.cross_score != new.cross_score)
            {
                out[lane][1] |= 1 << position;
            }
        }
        out
    }

    /// How many placements have been played.
    pub(super) fn played(&self) -> usize {
        self.placed.len()
    }

    /// Cells of an axis, once settled.
    #[inline(always)]
    pub(in crate::player) fn cells(&self, axis: usize) -> &[Cell; 225] {
        debug_assert_eq!(self.settled, self.placed.len());
        &self.prepared.cells[axis]
    }

    /// A lane's content by name, once settled.
    #[inline(always)]
    pub(super) fn lanes(&self) -> &[[u64; 2]; 30] {
        debug_assert_eq!(self.settled, self.placed.len());
        &self.lanes
    }

    /// The best square for one physical tile, once settled: its slot and
    /// score. On each axis the cross set checks the whole word through the
    /// square. The first square, then the first letter, wins a tie.
    pub(super) fn best_single(&self, tile: u8) -> Option<(u16, i32)> {
        debug_assert_eq!(self.settled, self.placed.len());
        let blank = tile == 26;
        let mask = if blank { u32::MAX } else { 2u32 << tile };
        let points = i32::from(crate::referee::VALUES[usize::from(tile)]);
        let mut best = None;
        let mut highest = -1;
        for (q, (row, col)) in self.prepared.cells[0].iter().zip(&self.prepared.cells[1]).enumerate() {
            let allowed = row.mask & col.mask & mask;
            if allowed == 0 || !(row.cross || col.cross) {
                continue;
            }
            let (letter, word) = crate::referee::premium(q as u8);
            let words = i32::from(row.cross) + i32::from(col.cross);
            let score = (i32::from(row.cross_score) + i32::from(col.cross_score) + words * points * i32::from(letter)) * i32::from(word);
            if score > highest {
                highest = score;
                best = Some((((q as u16 + 1) << 6) | (u16::from(blank) << 5) | (allowed.trailing_zeros() as u16 - 1), score));
            }
        }
        best
    }

    /// Every square one physical tile can take alone, once settled, with its
    /// score there.
    pub(super) fn each_single(&self, tile: u8, mut emit: impl FnMut(usize, i32)) {
        debug_assert_eq!(self.settled, self.placed.len());
        let mask = if tile == 26 { u32::MAX } else { 2u32 << tile };
        let points = i32::from(crate::referee::VALUES[usize::from(tile)]);
        for (q, (row, col)) in self.prepared.cells[0].iter().zip(&self.prepared.cells[1]).enumerate() {
            if row.mask & col.mask & mask == 0 || !(row.cross || col.cross) {
                continue;
            }
            let (letter, word) = crate::referee::premium(q as u8);
            let words = i32::from(row.cross) + i32::from(col.cross);
            emit(q, (i32::from(row.cross_score) + i32::from(col.cross_score) + words * points * i32::from(letter)) * i32::from(word));
        }
    }

    #[cfg(test)]
    pub(super) fn all_cells(&mut self) -> [[Cell; 225]; 2] {
        self.settle().0.cells
    }
}

/// A lane's name is the XOR over its 15 cells of a key salted by lane and
/// position (premium squares differ by lane), so a placement updates it from
/// the changed cells only. Letters no tile of the pool can be are left out,
/// and a square nobody can fill has one key whatever closed it: lanes with
/// one name have the same placements for every rack of the pool.
fn cell_key(lane: usize, position: usize, c: Cell, letters: u32) -> [u64; 2] {
    let word = if c.tile != 0 {
        u64::from(c.tile) | 1 << 40
    } else if c.mask & letters == 0 {
        return [0; 2];
    } else {
        u64::from(c.mask & letters) | u64::from(c.anchor) << 28 | u64::from(c.cross) << 29 | u64::from(c.cross_score) << 32
    };
    let salt = (lane * 16 + position + 1) as u64;
    [
        fmix(word ^ salt.wrapping_mul(0x9e3779b97f4a7c15)),
        fmix(word.rotate_left(17) ^ salt.wrapping_mul(0xd6e8feb86659fd93) ^ 0x2545_f491_4f6c_dd1d),
    ]
}

fn lane_name(cells: &[[Cell; 225]; 2], lane: usize, letters: u32) -> [u64; 2] {
    let (axis, first, step) = if lane < 15 { (0, lane * 15, 1) } else { (1, lane - 15, 15) };
    (0..15).fold([0; 2], |k, position| {
        let c = cell_key(lane, position, cells[axis][first + step * position], letters);
        [k[0] ^ c[0], k[1] ^ c[1]]
    })
}

pub(super) fn fmix(mut x: u64) -> u64 {
    x ^= x >> 33;
    x = x.wrapping_mul(0xff51afd7ed558ccd);
    x ^= x >> 33;
    x = x.wrapping_mul(0xc4ceb9fe1a85ec53);
    x ^ (x >> 33)
}

/// The board, the mover's rack, the other rack and the scoreless count: all
/// that the rest of the game depends on. The spread is not in it.
#[inline(always)]
pub(super) fn position_key(board: [u64; 2], pool: &Pool, s: &Position) -> [u64; 2] {
    let (mine, theirs) = (pool.key(s.racks[s.turn].bits), pool.key(s.racks[1 - s.turn].bits));
    let scoreless = u64::from(s.scoreless);
    [
        board[0] ^ mine[0] ^ theirs[1].rotate_left(23) ^ scoreless.wrapping_mul(0x9fb2_1c65_1e98_df25),
        board[1] ^ mine[1] ^ theirs[0].rotate_left(41) ^ scoreless.wrapping_mul(0xd8ac_a3f1_09c2_6e4b),
    ]
}

/// The squares an out in one turn needs, by lane.
///
/// The board here precedes both sibling moves. A placement can change an
/// out only by taking one of its squares or extending a word through one
/// of them. Mark the first vacant square in each direction. If that square
/// belongs to the out, the ray from that tile covers the rest of the word.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) struct Witness {
    needed: [u16; 30],
    pub(super) score: i32,
}

impl Witness {
    pub(super) fn new(board: &[u8; 225], play: Play, score: i32) -> Self {
        let mut needed = [0; 30];
        let mut mark = |q: usize| {
            needed[q / 15] |= 1 << (q % 15);
            needed[15 + q % 15] |= 1 << (q / 15);
        };
        for (q, _) in play.placed() {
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

    /// Whether the out is still there after `play` (a pass included).
    #[inline(always)]
    pub(super) fn survives(&self, play: Play) -> bool {
        u32::from(self.needed[play.lane()]) & play.squares() == 0
    }

    /// Whether it is still there after a play that takes `squares` of a lane.
    #[inline(always)]
    pub(super) fn free(&self, lane: usize, squares: u16) -> bool {
        self.needed[lane] & squares == 0
    }

    /// The same squares, so the same plays leave it standing.
    pub(super) fn same_squares(&self, other: &Self) -> bool {
        self.needed == other.needed
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::player::Rng;

    /// Random lines of plays, settled now and then, compared with cells
    /// made afresh and undone in order.
    #[test]
    #[ignore = "requires CRAB_KWG"]
    fn playing_back_and_forth_keeps_the_cells() {
        let kwg = Kwg::from_bytes(&std::fs::read(std::env::var("CRAB_KWG").unwrap()).unwrap()).unwrap();
        let tiles = crate::referee::DISTRIBUTION;
        let pool = Pool::new(&std::array::from_fn(|i| tiles[i].min(1)));
        let mut rng = Rng::new(7);
        let mut pick = |n: usize| (rng.next() % n as u64) as usize;
        for _ in 0..60 {
            let mut plate = Plate::new(&kwg, &pool, [0; 225], None);
            let mut line = Vec::new();
            for step in 0..14 {
                let rack: crate::Rack = {
                    let mut r = [0; 27];
                    for _ in 0..7 {
                        r[pick(27)] = 1;
                    }
                    r
                };
                let rows = crate::movegen::generate(&kwg, &plate.tiles, &[rack], 0);
                let row = &rows[pick(rows.len())];
                if let crate::movegen::Action::Place(slots) = row.action {
                    let play = Play::of(&slots);
                    assert_eq!(play.slots(), slots);
                    let named = plate.name_after(play);
                    plate.settle();
                    let mark = plate.push(play);
                    assert_eq!(named, plate.name());
                    // What is seen of the lanes before the cells follow.
                    let mut seen = vec![None; 30];
                    plate.loosely(play, |lane, cells, changed| {
                        assert!(seen[lane].replace((*cells, changed)).is_none(), "a lane seen twice");
                        true
                    });
                    plate.settle();
                    let (lanes, squares) = plate.since(&mark);
                    for lane in 0..30 {
                        let now = plate.line(lane);
                        let Some((cells, changed)) = seen[lane] else {
                            assert!(lanes >> lane & 1 == 0, "a changed lane not seen");
                            continue;
                        };
                        for (p, (loose, now)) in cells.iter().zip(&now).enumerate() {
                            assert_eq!((loose.tile, loose.cross, loose.cross_score), (now.tile, now.cross, now.cross_score));
                            assert_eq!(now.mask & !loose.mask, 0);
                            // A square may change without a new letter or
                            // score only by where a play is anchored.
                            assert!(changed >> p & 1 != 0 || squares[lane] >> p & 1 == 0 || loose.mask == now.mask);
                        }
                    }
                    line.push((play, mark));
                }
                if step % 3 == 1 {
                    let fresh = Prepared::new(&kwg, &plate.tiles).cells;
                    assert!(plate.all_cells() == fresh);
                }
                if step % 5 == 4 {
                    for _ in 0..pick(3) {
                        if let Some((play, mark)) = line.pop() {
                            plate.pop(play, mark);
                        }
                    }
                }
            }
            while let Some((play, mark)) = line.pop() {
                plate.pop(play, mark);
            }
            assert!(plate.undo.is_empty() && plate.name() == [0; 2]);
            assert!(plate.all_cells() == Prepared::new(&kwg, &[0; 225]).cells);
        }
    }
}
