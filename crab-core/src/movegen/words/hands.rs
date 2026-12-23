//! The distinct sub-multisets of a rack, laid out for the vectors of `search`.
//!
//! A hand is a mask of rack slots. What is needed for one hand at a time is
//! indexed by the mask. What is read for sixteen hands at once is grouped by
//! tile count, with the masks of each group in a fixed order.
use super::{
    WordMap, positions,
    vector::{Bytes, Row, Vector, WIDE},
};
use crate::{
    klv::{DENSE, OFFSET, SIZE, STEP},
    movegen::{VALUE, best::Subsets},
};

/// First entry of the hands of t tiles. Every group is padded to whole rows.
pub(super) const START: [usize; 9] = [0, 0, 16, 48, 96, 144, 176, 192, 208];
/// Rows of sixteen that hold the hands of t tiles.
pub(super) const ROWS: [usize; 8] = [0, 1, 2, 3, 3, 2, 1, 1];
const GROUPED: usize = START[8];

/// Equities compare in eighths of a point. Bounds round up, thresholds down.
/// Tile scores above this many points share one bound that admits them all.
pub(super) const CAP: i16 = 4000;

/// An upper bound on `x` in eighths.
#[inline(always)]
pub(super) fn eighths(x: f32) -> i16 {
    // The floor plus one. A worth out of range rounds up, never down.
    let x = (x * 8.).max(-16000.);
    if x >= 32000. {
        return i16::MAX;
    }
    // SAFETY: `max` returns a number, and the sum lies in 16768..=64768.
    (unsafe { (x + 32768.).to_int_unchecked::<i32>() } - 32767) as i16
}

/// A bar in eighths that every equity of at least `x` clears.
#[inline(always)]
pub(super) fn bar(x: f32) -> i16 {
    // The margin covers rounding in the sum of score, extra points and leave.
    (x * 8. - 0.125).floor() as i16
}

struct Groups {
    /// Slot mask of each grouped entry, zero in the padding.
    masks: [u8; GROUPED],
    count: [usize; 8],
    /// Slot of the j-th tile of each hand of t tiles, 7 for none.
    slots: [[[Bytes; 3]; 7]; 8],
    /// Entries whose masks fit a rack of n tiles.
    fit: [[u64; 8]; 8],
    /// Entries with slot i but not slot i - 1.
    skip: [[u64; 8]; 8],
}

static GROUPS: Groups = {
    let mut g = Groups {
        masks: [0; GROUPED],
        count: [0; 8],
        slots: [[[[7; WIDE]; 3]; 7]; 8],
        fit: [[0; 8]; 8],
        skip: [[0; 8]; 8],
    };
    let mut m = 1;
    while m < 128 {
        let t = SIZE[m] as usize;
        let i = g.count[t];
        g.count[t] += 1;
        g.masks[START[t] + i] = m as u8;
        let (mut slot, mut j) = (0, 0);
        while slot < 7 {
            if m >> slot & 1 != 0 {
                g.slots[t][j][i / WIDE][i % WIDE] = slot as u8;
                j += 1;
                if slot > 0 && m >> (slot - 1) & 1 == 0 {
                    g.skip[slot][t] |= 1 << i;
                }
            }
            slot += 1;
        }
        let mut n = 0;
        while n < 8 {
            if m < 1 << n {
                g.fit[n][t] |= 1 << i;
            }
            n += 1;
        }
        m += 1;
    }
    g
};

/// Slot mask of a grouped entry.
#[inline(always)]
pub(super) fn mask(entry: usize) -> usize {
    usize::from(GROUPS.masks[entry] & 127)
}

/// The rack's hands with their leaves, dictionary masks and bounds. It
/// depends only on the rack, its leave table and the dictionary.
#[derive(Clone)]
#[repr(C, align(64))]
pub(crate) struct RackHands {
    /// Identity of the dictionary the masks were read from.
    pub(super) lexicon: usize,
    pub(super) n: usize,
    /// Natural tiles by their place in `klv::ORDER`.
    pub(super) letters: u32,
    pub(super) blanks: usize,
    /// Tile points, highest first.
    pub(super) values: Row,
    /// Best leave after t tiles, in eighths.
    pub(super) kept: [i16; 8],
    /// Distinct hands of t tiles, one bit each from `START[t]`: a mask that
    /// skips an earlier copy of a tile names a hand that is already there.
    pub(super) full: [u64; 8],
    /// Those with a blank.
    pub(super) wild: [u64; 8],
    /// Three bits per distinct natural letter; other letters share bit 24.
    pub(super) codes: [u32; 32],
    /// Best leave after t tiles that spell a word on their own (index 0) or
    /// with one board letter, in eighths. The minimum where none does.
    pub(super) reach: [[Row; 2]; 8],
    /// Fingerprints of the hands of t natural tiles.
    sums: [u64; 8],
    /// Best leave after such a hand, by its fingerprint. Any number where
    /// `sums` has no bit.
    after: [[i16; 64]; 8],
    /// Best leave after t tiles with a blank, the minimum without one.
    blank_kept: [i16; 8],
    /// Points of the j-th highest tile of each hand of t tiles.
    pub(super) top: [[[Bytes; 3]; 7]; 8],
    /// Leaves in eighths, grouped.
    pub(super) leaves: [i16; GROUPED],
    /// Which single through letters (or none, bit 0) can form a word, grouped.
    pub(super) allowed: [u32; GROUPED],
    /// Sums of the natural letters' residues modulo 64, grouped.
    pub(super) finger: [u8; GROUPED],
    /// From here on by slot mask. Key of the natural letters.
    pub(super) key: [u64; 128],
    /// Natural letters by their place in `klv::ORDER`.
    pub(super) natural: [u32; 128],
    /// Sum of `codes` over the natural letters.
    pub(super) code: [u32; 128],
    /// Place of the hand in the dictionary masks.
    place: [u32; 128],
    /// The caller's term, by the mask of the tiles kept.
    table: [f32; 128],
    tiles: [u8; 8],
}

impl Default for RackHands {
    fn default() -> Self {
        Self {
            lexicon: 0,
            n: 0,
            letters: 0,
            blanks: 0,
            values: [0; WIDE],
            kept: [0; 8],
            full: [0; 8],
            wild: [0; 8],
            codes: [0; 32],
            reach: [[[i16::MIN; WIDE]; 2]; 8],
            sums: [0; 8],
            after: [[i16::MIN; 64]; 8],
            blank_kept: [i16::MIN; 8],
            top: [[[[0; WIDE]; 3]; 7]; 8],
            leaves: [0; GROUPED],
            allowed: [0; GROUPED],
            finger: [0; GROUPED],
            key: [0; 128],
            natural: [0; 128],
            code: [0; 128],
            place: [0; 128],
            table: [0.; 128],
            tiles: [0; 8],
        }
    }
}

/// Fills the masks that hold slot `i` from those that end below it.
#[inline(always)]
fn extend<T: Copy>(row: &mut [T; 128], i: usize, add: impl Fn(T) -> T) {
    let (low, high) = row.split_at_mut(1 << i);
    for (x, y) in low.iter().zip(high) {
        *y = add(*x);
    }
}

impl RackHands {
    /// Fills the hands of `sizes` tiles.
    #[inline(always)]
    pub(super) fn fill<V: Vector>(
        &mut self,
        map: &WordMap,
        subsets: &Subsets,
        sizes: std::ops::RangeInclusive<usize>,
    ) {
        let n = subsets.n;
        self.lexicon = map.id();
        self.n = n;
        self.tiles[..7].copy_from_slice(&subsets.tiles);
        self.table = subsets.table;
        self.letters = 0;
        self.codes = [1 << 24; 32];
        let naturals = subsets.tiles[..n].iter().filter(|&&tile| tile != 26).count();
        self.blanks = n - naturals;
        let mut values: Bytes = [0; WIDE];
        let mut skip = [0u64; 8];
        let mut finger = [0u8; 128];
        let mut kinds = 0;
        for (i, &tile) in subsets.tiles[..n].iter().enumerate() {
            let copy = i > 0 && subsets.tiles[i - 1] == tile;
            if copy {
                for (skip, more) in skip.iter_mut().zip(&GROUPS.skip[i & 7]) {
                    *skip |= more;
                }
            }
            // A blank adds nothing to what the natural letters say.
            let (mut key, mut code, mut bit, mut residue) = (0, 0, 0, 0);
            if tile != 26 {
                let letter = tile + 1;
                if !copy {
                    self.codes[usize::from(letter & 31)] = 1 << (3 * kinds);
                    kinds += 1;
                }
                values[i] = VALUE[usize::from(letter)] as u8;
                key = map.code(letter);
                code = self.codes[usize::from(letter & 31)];
                bit = 1 << STEP[usize::from(tile)][0];
                residue = positions::residue(letter) as u8;
            }
            self.letters |= bit;
            extend(&mut self.key, i, |x| x.wrapping_add(key));
            extend(&mut self.code, i, |x| x + code);
            extend(&mut self.natural, i, |x| x | bit);
            extend(&mut finger, i, |x| x.wrapping_add(residue));
        }
        for (m, (place, rank)) in self.place.iter_mut().zip(&subsets.ranks).enumerate() {
            *place = OFFSET[usize::from(SIZE[m]) & 7] + rank;
        }
        for (i, value) in values.into_iter().enumerate() {
            self.values[i] = i16::from(value);
        }
        let mut leaves = [0i16; 128];
        for (out, &worth) in leaves.iter_mut().zip(&subsets.table) {
            *out = eighths(worth);
        }
        self.full = [0; 8];
        for t in sizes {
            let start = START[t];
            let full = GROUPS.fit[n][t] & !skip[t];
            self.full[t] = full;
            if let Some((words, lexicon)) = &subsets.words
                && *lexicon == self.lexicon
                && t <= DENSE
            {
                for entry in start..start + GROUPS.count[t] {
                    self.allowed[entry] = words[mask(entry)];
                }
            } else {
                // These masks lie all over a few megabytes. Nothing else happens
                // in this loop, so that the processor waits for many at once.
                let mut left = full;
                while left != 0 {
                    let entry = start + left.trailing_zeros() as usize;
                    left &= left - 1;
                    self.allowed[entry] = map.stems.at(self.place[mask(entry)]);
                }
            }
            // Hands without any blank are those of the natural tiles.
            self.wild[t] = !GROUPS.fit[naturals][t];
            for entry in start..start + GROUPS.count[t] {
                let m = mask(entry);
                self.leaves[entry] = leaves[usize::from(subsets.full) ^ m & 127];
                self.finger[entry] = finger[m] & 63;
            }
            for j in 0..t {
                for row in 0..ROWS[t] {
                    self.top[t][j][row] = V::lookup(&values, &GROUPS.slots[t][j][row]);
                }
            }
            let (mut kept, mut blank, mut sums) = (i16::MIN, i16::MIN, 0u64);
            let after = &mut self.after[t];
            *after = [i16::MIN; 64];
            let (mut low, mut high) = (V::all(i16::MIN), V::all(i16::MIN));
            let mut left = full;
            while left != 0 {
                let entry = start + left.trailing_zeros() as usize;
                left &= left - 1;
                let (allowed, worth) = (self.allowed[entry], self.leaves[entry]);
                kept = kept.max(worth);
                if self.wild[t] >> (entry - start) & 1 != 0 {
                    blank = blank.max(worth);
                } else {
                    let sum = usize::from(self.finger[entry] & 63);
                    sums |= 1 << sum;
                    after[sum] = after[sum].max(worth);
                }
                low = low.max(V::pick(allowed as u16, worth));
                high = high.max(V::pick((allowed >> 16) as u16, worth));
            }
            self.kept[t] = kept;
            self.sums[t] = sums;
            self.blank_kept[t] = blank;
            low.store(&mut self.reach[t][0]);
            high.store(&mut self.reach[t][1]);
        }
    }

    /// Best leave after t tiles, if natural letters alone need one of these
    /// fingerprints. The minimum if no hand of the rack will do.
    #[inline(always)]
    pub(super) fn kept_among(&self, t: usize, fingers: u64) -> i16 {
        let mut sums = fingers & self.sums[t];
        if sums.count_ones() > 4 {
            return self.kept[t];
        }
        let mut best = self.blank_kept[t];
        while sums != 0 {
            best = best.max(self.after[t][sums.trailing_zeros() as usize & 63]);
            sums &= sums - 1;
        }
        best
    }

    /// Slots of the natural tiles.
    #[inline(always)]
    fn naturals(&self) -> usize {
        (1 << (self.n - self.blanks)) - 1
    }

    /// Blanks in hand `m`.
    #[inline(always)]
    pub(super) fn blanks_in(&self, m: usize) -> u8 {
        SIZE[(m & !self.naturals()) & 127]
    }

    /// What the tiles kept after playing hand `m` are worth.
    #[inline(always)]
    pub(super) fn leave(&self, m: usize) -> f32 {
        self.table[((1 << self.n) - 1 ^ m) & 127]
    }

    /// Letters one blank of hand `m` can stand for when it spells a word on
    /// its own.
    #[inline(always)]
    pub(super) fn wildcards(&self, map: &WordMap, m: usize) -> u32 {
        // The blanks hold the highest slots.
        map.stems.at(self.place[(m & !(1 << m.ilog2())) & 127])
    }

    /// Letters that turn hand `m`'s natural tiles plus `extra` into a word,
    /// for at most seven letters in all.
    #[inline(always)]
    pub(super) fn completions(&self, map: &WordMap, m: usize, extra: &[u8]) -> u32 {
        let mut tiles = [26u8; 8];
        let mut len = 0;
        let mut left = m & self.naturals();
        while left != 0 {
            tiles[len & 7] = self.tiles[left.trailing_zeros() as usize & 7];
            left &= left - 1;
            len += 1;
        }
        for &letter in extra {
            tiles[len & 7] = letter - 1;
            len += 1;
        }
        map.stems.completions(&mut tiles[..len.min(8)])
    }
}
