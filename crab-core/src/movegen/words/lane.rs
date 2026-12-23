//! One lane's windows as arrays over their first empty square.
//!
//! Number a lane's empty squares e[0], e[1], .. from its start. A window of t
//! tiles from e[k] fills e[k]..e[k + t - 1]. Its main word runs from just after
//! e[k - 1] to just before e[k + t], so every sum over the board tiles inside
//! is a difference of two prefix sums. For one t, all windows of the lane then
//! follow from the same few vector operations, without a table lookup.
use super::{
    WordMap, positions, square,
    vector::{Bytes, Packed, Row, Vector, WIDE},
};
use crate::{
    klv::{ORDER, STEP},
    movegen::{Cell, premium, value},
};

/// A window whose main word holds two or more board tiles.
pub(super) const MANY: u8 = 27;

/// Where the rows of `weights` for t tiles start.
pub(super) const fn rows(t: usize) -> usize {
    t * (t - 1) / 2
}

const _: () = assert!(size_of::<Cell>() == 8);
type Cells = [u64; 15];

/// Cells hold a u32 and four bytes without padding, so equal words are equal cells.
#[inline(always)]
fn pack(cell: &Cell) -> u64 {
    // SAFETY: same size (asserted above) and no padding: 4 + 1 + 1 + 1 + 1.
    unsafe { std::mem::transmute_copy(cell) }
}

/// `row[from..from + WIDE]` as an array.
#[inline(always)]
pub(super) fn part<T, const N: usize>(row: &[T; N], from: usize) -> &[T; WIDE] {
    row[from..from + WIDE].try_into().unwrap()
}

/// Letter sets by byte of a cross-check mask, for `by_place`.
static PLACES: [[u32; 256]; 4] = {
    let mut table = [[0; 256]; 4];
    let mut byte = 0;
    while byte < 4 {
        let mut set = 0;
        while set < 256 {
            let mut bit = 0;
            while bit < 8 {
                let letter = 8 * byte + bit;
                if set >> bit & 1 != 0 && letter >= 1 && letter <= 26 {
                    table[byte][set] |= 1 << STEP[letter - 1][0];
                }
                bit += 1;
            }
            set += 1;
        }
        byte += 1;
    }
    table
};

/// A mask of machine letters as a mask of places in `klv::ORDER`: its lowest
/// bit is then its most valuable letter.
#[inline(always)]
fn by_place(mask: u32) -> u32 {
    let [a, b, c, d] = mask.to_le_bytes();
    PLACES[0][usize::from(a)] | PLACES[1][usize::from(b)] | PLACES[2][usize::from(c)] | PLACES[3][usize::from(d)]
}

/// Points of the most valuable letter in a set by place, zero for none.
#[inline(always)]
pub(super) fn worth(letters: u32) -> i16 {
    static WORTH: [i16; 64] = {
        let mut table = [0; 64];
        let mut place = 0;
        while place < 26 {
            table[place] = crate::referee::VALUES[ORDER[place] as usize] as i16;
            place += 1;
        }
        table
    };
    WORTH[letters.trailing_zeros() as usize & 63]
}

#[derive(Clone)]
#[repr(C, align(64))]
pub(super) struct Lane {
    cells: Cells,
    /// Windows that may hold a word, one bit per first empty square, by tile
    /// count. A window leaves this set once no word fits its board letters.
    pub(super) valid: [u16; 8],
    /// Windows whose `hands` entry is filled.
    known: [u16; 8],
    pub(super) base: [Row; 8],
    /// Points per tile point at each placed square, highest first. At most
    /// 3 * (27 + 3).
    weights: [Bytes; 28],
    /// Machine letter of the only board tile in the main word, zero without
    /// one, `MANY` with two or more.
    pub(super) through: [Bytes; 8],
    /// Allowed letters of each empty square by their place in `klv::ORDER`.
    /// Full where no word crosses.
    pub(super) masks: [u32; WIDE],
    /// Word multiplier of each window.
    pub(super) mult: [Row; 8],
    /// First square of the main word that starts at each empty square, then
    /// one entry past the last empty square and one past the lane.
    edge: [u8; 18],
    /// Empty squares with a cross word.
    pub(super) crossed: u16,
    empties: u8,
    fitted: bool,
    vertical: bool,
    index: u8,
    letter: [i16; 32],
    word: [i16; 32],
    cross: [i16; 32],
    /// Sums over the board tiles before each empty square.
    keys: [u64; 18],
    sums: [u8; 18],
    /// Squares of the lane where each letter can stand, or already does.
    fits: [u16; 32],
    /// Possible additive fingerprints of the tiles to place.
    hands: [[u64; WIDE]; 8],
}

impl Default for Lane {
    fn default() -> Self {
        Self {
            cells: [0; 15],
            valid: [0; 8],
            known: [0; 8],
            base: [[0; WIDE]; 8],
            weights: [[0; WIDE]; 28],
            through: [[0; WIDE]; 8],
            masks: [u32::MAX; WIDE],
            edge: [0; 18],
            mult: [[0; WIDE]; 8],
            crossed: 0,
            empties: 0,
            fitted: false,
            vertical: false,
            index: 0,
            letter: [1; 32],
            word: [1; 32],
            cross: [0; 32],
            keys: [0; 18],
            sums: [0; 18],
            fits: [0; 32],
            hands: [[0; WIDE]; 8],
        }
    }
}

/// Sorts every column, highest first.
#[inline(always)]
fn sort<const T: usize>(rows: &mut [Packed; T]) {
    // One line per comparison, so that no loop hides them from the compiler.
    macro_rules! net {
        ($($a:literal $b:literal),*) => {{
            $(
                let (x, y) = (rows[$a % T], rows[$b % T]);
                rows[$a % T] = x.max(y);
                rows[$b % T] = x.min(y);
            )*
        }};
    }
    match T {
        2 => net!(0 1),
        3 => net!(0 2, 0 1, 1 2),
        4 => net!(0 2, 1 3, 0 1, 2 3, 1 2),
        5 => net!(0 3, 1 4, 0 2, 1 3, 0 1, 2 4, 1 2, 3 4, 2 3),
        6 => net!(0 5, 1 3, 2 4, 1 2, 3 4, 0 3, 2 5, 0 1, 2 3, 4 5, 1 2, 3 4),
        7 => net!(0 6, 2 3, 4 5, 0 2, 1 4, 3 6, 0 1, 2 5, 3 4, 1 2, 4 6, 2 3, 4 5, 1 2, 3 4, 5 6),
        _ => {}
    }
}

impl Lane {
    /// A placement changes about a quarter of the lanes, so this runs several
    /// times per search of a rollout.
    #[inline(always)]
    fn build<V: Vector>(&mut self, cells: &[Cell; 15], vertical: bool, index: usize, map: &WordMap) {
        self.cells = std::array::from_fn(|i| pack(&cells[i]));
        self.vertical = vertical;
        self.index = index as u8;
        self.fitted = false;
        self.valid = [0; 8];
        self.known = [0; 8];
        self.crossed = 0;
        self.masks = [u32::MAX; WIDE];
        if !cells.iter().fold(false, |any, c| any | c.anchor) {
            return;
        }
        // Prefix values, tile counts and the exclusive or of the letters.
        let mut total = [0i16; 40];
        let (mut seen, mut mixed) = ([0u8; 40], [0u8; 40]);
        let mut fixed = [0i16; 32];
        let (mut anchors, mut dead, mut crossed, mut beside) = (0u32, 0u32, 0u32, 0u32);
        let (mut sum, mut count, mut letters, mut key, mut residue) = (0i16, 0u8, 0u8, 0u64, 0u8);
        let mut m = 0;
        // Which squares hold tiles is hard to predict, so every square writes
        // an entry and only an empty one keeps it.
        let mut before = 0;
        for i in 0..15 {
            let c = &cells[i];
            let after = if i < 14 { cells[i + 1].tile } else { 0 };
            let empty = u32::from(c.tile == 0);
            let (lm, wm) = premium(square(vertical, index, i));
            let cross = i16::from(c.cross) * wm as i16;
            self.letter[m] = lm as i16;
            self.word[m] = wm as i16;
            self.cross[m] = cross;
            fixed[m] = i16::from(c.cross_score) * cross;
            self.masks[m] = if c.cross { by_place(c.mask) } else { u32::MAX };
            anchors |= u32::from(c.anchor) << m;
            dead |= (empty & u32::from(c.mask == 0)) << m;
            crossed |= u32::from(c.cross) << m;
            beside |= (empty & u32::from(before | after != 0)) << m;
            before = c.tile;
            // An empty square has letter zero, and nothing to add.
            let letter = c.tile & 31;
            sum += value(c.tile) as i16;
            count += u8::from(c.tile != 0);
            letters ^= letter;
            key = key.wrapping_add(map.code(letter));
            residue = residue.wrapping_add(positions::residue(letter) as u8);
            total[m + 1] = sum;
            seen[m + 1] = count;
            mixed[m + 1] = letters;
            self.edge[m + 1] = i as u8 + 1;
            self.keys[m + 1] = key;
            self.sums[m + 1] = residue;
            m += empty as usize;
        }
        self.masks[m] = u32::MAX;
        total[m + 1] = sum;
        seen[m + 1] = count;
        mixed[m + 1] = letters;
        self.edge[m + 1] = 16;
        self.keys[m + 1] = key;
        self.sums[m + 1] = residue;
        self.crossed = crossed as u16;
        self.empties = m as u8;

        let (mut mult, mut points) = (V::all(1), V::all(0));
        let (mut live, mut anchored) = (u32::MAX, 0);
        macro_rules! size {
            ($($t:literal)*) => {$(
                if $t <= m {
                    mult = mult.mul(V::load(part(&self.word, $t - 1)));
                    points = points.add(V::load(part(&fixed, $t - 1)));
                    live &= !(dead >> ($t - 1));
                    anchored |= anchors >> ($t - 1);
                    let mut valid = live & anchored & ((1 << (m + 1 - $t)) - 1);
                    if $t == 1 {
                        // A one-letter word is none, and a lone tile with a
                        // word across it belongs to the row lane.
                        valid &= beside & if vertical { !crossed } else { u32::MAX };
                    }
                    if valid != 0 {
                        self.valid[$t] = valid as u16;
                        mult.store(&mut self.mult[$t]);
                        let inside = V::load(part(&total, $t + 1)).sub(V::load(part(&total, 0)));
                        let bonus = V::all(if $t == 7 { 50 } else { 0 });
                        inside.mul(mult).add(points).add(bonus).store(&mut self.base[$t]);
                        let tiles = Packed::load(part(&seen, $t + 1)).sub(Packed::load(part(&seen, 0)));
                        let single = Packed::load(part(&mixed, $t + 1)).xor(Packed::load(part(&mixed, 0)));
                        tiles.above(2, MANY, single).store(&mut self.through[$t]);
                        let mut weights = [tiles; $t];
                        for j in 0..$t {
                            let cross = V::load(part(&self.cross, j));
                            weights[j] = V::load(part(&self.letter, j)).mul(mult.add(cross)).narrow();
                        }
                        sort::<$t>(&mut weights);
                        for j in 0..$t {
                            weights[j].store(&mut self.weights[rows($t) + j]);
                        }
                    }
                }
            )*};
        }
        size!(1 2 3 4 5 6 7);
    }

    /// By tile count, the windows that fill one of these squares of the lane.
    #[inline(always)]
    pub(super) fn covering(&self, squares: u32) -> [u16; 8] {
        if squares == u32::MAX {
            return [u16::MAX; 8];
        }
        let (mut asked, mut m) = (0u32, 0);
        for i in 0..15 {
            let empty = u32::from(self.cell(i).tile == 0);
            asked |= (empty & squares >> i) << m;
            m += empty;
        }
        let mut cover = [0; 8];
        for t in 1..8 {
            cover[t] = cover[t - 1] | (asked >> (t - 1)) as u16;
        }
        cover
    }

    #[inline(always)]
    pub(super) fn weights<const T: usize>(&self) -> &[Bytes; T] {
        self.weights[rows(T)..rows(T) + T].try_into().unwrap()
    }

    /// What single squares can score at best with the rack letters of
    /// `letters` (by place): prefix sums over the empty squares, without the
    /// word multiplier and for cross words.
    #[inline(always)]
    pub(super) fn ceilings(&self, letters: u32) -> [[i16; 40]; 2] {
        let mut sums = [[0; 40]; 2];
        let (mut plain, mut across) = (0i16, 0i16);
        for k in 0..usize::from(self.empties).min(15) {
            let points = self.letter[k] * worth(self.masks[k] & letters);
            plain += points;
            across += points * self.cross[k];
            sums[0][k + 1] = plain;
            sums[1][k + 1] = across;
        }
        sums
    }

    /// Main word of the window: its first square and one past its last.
    #[inline(always)]
    pub(super) fn span(&self, t: usize, k: usize) -> (usize, usize) {
        (usize::from(self.edge[k]), usize::from(self.edge[k + t + 1]) - 1)
    }

    /// Points per tile point at the window's j-th square.
    #[inline(always)]
    pub(super) fn weight(&self, t: usize, k: usize, j: usize) -> i16 {
        self.letter[k + j].wrapping_mul(self.mult[t][k].wrapping_add(self.cross[k + j]))
    }

    /// Key of the board tiles in the main word.
    #[inline(always)]
    pub(super) fn key(&self, t: usize, k: usize) -> u64 {
        self.keys[k + t + 1].wrapping_sub(self.keys[k])
    }

    /// Bit s permits a hand whose natural letters sum to s modulo 64. Read
    /// from the dictionary on a window's first visit and then kept, also for
    /// other racks. Zero removes the window.
    #[inline(always)]
    pub(super) fn hands(&mut self, t: usize, k: usize, map: &WordMap) -> u64 {
        if self.known[t] & (1 << k) == 0 {
            self.known[t] |= 1 << k;
            let (from, to) = self.span(t, k);
            let mut occupied = 0u16;
            let tile = |i: usize| self.cell(i).tile;
            for i in from..to {
                occupied |= u16::from(tile(i) != 0) << i;
            }
            let sum = u32::from(self.sums[k + t + 1].wrapping_sub(self.sums[k]));
            let hands = map.positions.hand_mask(tile, from, to, occupied, sum);
            self.hands[t][k] = hands;
            if hands == 0 {
                self.valid[t] &= !(1 << k);
            }
        }
        self.hands[t][k]
    }

    /// `hands` of a window that was visited before, all of them otherwise.
    #[inline(always)]
    pub(super) fn hands_seen(&self, t: usize, k: usize) -> u64 {
        if self.known[t] >> k & 1 != 0 { self.hands[t][k] } else { u64::MAX }
    }

    #[inline(always)]
    fn cell(&self, i: usize) -> Cell {
        // SAFETY: `cells` holds packed cells, or zeros, which are a valid empty cell.
        unsafe { std::mem::transmute_copy(&self.cells[i]) }
    }

    /// Whether every letter of `word` may stand on its square from `from` on.
    #[inline(always)]
    pub(super) fn admits(&mut self, from: usize, word: &[u8]) -> bool {
        if !self.fitted {
            self.fit();
        }
        // From the last letter back, one shift each: a chain the compiler
        // leaves alone, where it would vectorise a loop over positions badly.
        let mut squares = u16::MAX;
        for &letter in word.iter().rev() {
            squares = squares >> 1 & self.fits[usize::from(letter & 31)];
        }
        squares >> from & 1 != 0
    }

    #[inline(never)]
    fn fit(&mut self) {
        self.fitted = true;
        let mut open = 0;
        let mut fits = [0u16; 32];
        for i in 0..15 {
            let c = self.cell(i);
            if c.tile != 0 {
                fits[usize::from(c.tile & 31)] |= 1 << i;
            } else if !c.cross {
                open |= 1 << i;
            } else {
                let mut letters = c.mask;
                while letters != 0 {
                    fits[letters.trailing_zeros() as usize & 31] |= 1 << i;
                    letters &= letters - 1;
                }
            }
        }
        for (out, fit) in self.fits.iter_mut().zip(fits) {
            *out = fit | open;
        }
    }

    /// Board square, letter weight and cross-word multiplier (zero without a
    /// cross word) of empty square `j`.
    #[inline(always)]
    pub(super) fn target(&self, j: usize) -> (usize, usize, i32, i32, i32) {
        let i = usize::from(self.edge[j + 1]) - 1;
        (
            i,
            square(self.vertical, usize::from(self.index), i),
            i32::from(self.letter[j]),
            i32::from(self.word[j]),
            i32::from(self.cross[j]),
        )
    }
}

/// Common-world branches revisit a root lane after one or more intervening
/// edits, so the last few versions of every lane stay in a worker's cache.
const VERSIONS: usize = 4;

/// An odd number for each cell of a lane.
const SPREAD: [u64; 15] = {
    let (mut row, mut i) = ([0x9e37_79b9_7f4a_7c15u64; 15], 1);
    while i < 15 {
        row[i] = row[i - 1].wrapping_mul(0xd134_2543_de82_ef95);
        i += 1;
    }
    row
};

pub(super) struct Lanes {
    entries: Box<[Lane]>,
    /// A sum over the cells of each version. The versions of a lane lie
    /// kilobytes apart, and looking at all of them waits for memory.
    sums: [[u64; VERSIONS]; 30],
    selected: [u8; 30],
    replace: [u8; 30],
}

impl Default for Lanes {
    fn default() -> Self {
        Self {
            entries: vec![Lane::default(); 30 * VERSIONS].into_boxed_slice(),
            sums: [[0; VERSIONS]; 30],
            selected: [0; 30],
            replace: [0; 30],
        }
    }
}

impl Lanes {
    /// This lane's windows on the given board, kept or built.
    #[inline(always)]
    pub(super) fn select<V: Vector>(&mut self, cells: &[[Cell; 225]; 2], index: usize, map: &WordMap) -> &mut Lane {
        if index < 15 {
            let row = &cells[0][index * 15..index * 15 + 15];
            self.find::<V>(index, |i| row[i], map)
        } else {
            let column = &cells[1][index - 15..index + 196];
            self.find::<V>(index, |i| column[i * 15], map)
        }
    }

    #[inline(always)]
    fn find<V: Vector>(&mut self, index: usize, cell: impl Fn(usize) -> Cell, map: &WordMap) -> &mut Lane {
        let entries: &mut [Lane; VERSIONS] =
            (&mut self.entries[index * VERSIONS..(index + 1) * VERSIONS]).try_into().unwrap();
        let same = |lane: &Lane| (0..15).fold(0, |d, i| d | (lane.cells[i] ^ pack(&cell(i)))) == 0;
        let mut at = usize::from(self.selected[index]) % VERSIONS;
        if !same(&entries[at]) {
            // Vector code must not sit in a closure: a closure is compiled
            // without the features of the function around it.
            let sum = (0..15).fold(0u64, |sum, i| sum.wrapping_add(pack(&cell(i)).wrapping_mul(SPREAD[i])));
            let sums = &mut self.sums[index];
            at = match (0..VERSIONS).find(|&v| sums[v] == sum && same(&entries[v])) {
                Some(at) => at,
                None => {
                    let at = usize::from(self.replace[index]) % VERSIONS;
                    sums[at] = sum;
                    self.replace[index] = ((at + 1) % VERSIONS) as u8;
                    entries[at].build::<V>(&std::array::from_fn(&cell), index >= 15, index % 15, map);
                    at
                }
            };
            self.selected[index] = at as u8;
        }
        &mut entries[at]
    }

    /// The version `select` returned last for this lane.
    #[inline(always)]
    pub(super) fn current(&mut self, index: usize) -> &mut Lane {
        &mut self.entries[index * VERSIONS + usize::from(self.selected[index]) % VERSIONS]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn networks_sort_every_order() {
        fn check<const T: usize>() {
            // A network that sorts every column of zeros and ones sorts any input.
            for bits in 0..1usize << T {
                let mut rows = std::array::from_fn(|j| Packed::load(&[(bits >> j & 1) as u8; WIDE]));
                sort::<T>(&mut rows);
                let ones = bits.count_ones() as usize;
                for (j, row) in rows.iter().enumerate() {
                    let mut out = [0; WIDE];
                    row.store(&mut out);
                    assert_eq!(out, [u8::from(j < ones); WIDE], "{T} {bits:b}");
                }
            }
        }
        check::<1>();
        check::<2>();
        check::<3>();
        check::<4>();
        check::<5>();
        check::<6>();
        check::<7>();
    }
}
