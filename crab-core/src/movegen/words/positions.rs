//! Necessary conditions for fitting a hand between known board letters.
use super::Cell;

// An additive fingerprint modulo 64 is unchanged by anagrams. The particular
// residues affect collisions only. Index zero is unused.
const RESIDUES: [u32; 27] = [
    0, 59, 13, 39, 45, 33, 1, 7, 30, 11, 26, 63, 8, 2, 41, 20, 40, 52, 15, 12, 35, 28, 21, 6, 36,
    43, 22,
];

pub(super) fn residue(letter: u8) -> u32 {
    RESIDUES[usize::from(letter & 127)]
}

/// Each position pair stores the set of whole-word fingerprints that
/// match its two fixed letters. The dictionary shares one 3.1 MiB table.
pub(super) struct Positions(Vec<u64>);

impl Positions {
    /// Each word length has C(len, 2) position pairs. There are C(len, 3)
    /// pairs at shorter lengths, and C(j, 2) pairs ending before j.
    fn index(len: usize, i: usize, j: usize, a: u8, b: u8) -> usize {
        debug_assert!(i < j && j < len && len <= 15);
        let start = len * (len - 1) * (len - 2) / 6;
        let pair = start + j * (j - 1) / 2 + i;
        (pair * 27 + usize::from(a & 127)) * 27 + usize::from(b & 127)
    }

    pub(super) fn new(words: &[(u128, u32, u8)], letters: &[u8]) -> Self {
        // C(16, 3) pairs and two machine letters per pair.
        let mut masks = vec![0; 560 * 27 * 27];
        for &(_, offset, n) in words {
            let word = &letters[offset as usize..offset as usize + n as usize];
            let bit = 1u64.rotate_left(word.iter().map(|&tile| residue(tile)).sum());
            for (j, &b) in word.iter().enumerate() {
                for (i, &a) in word[..j].iter().enumerate() {
                    masks[Self::index(word.len(), i, j, a, b)] |= bit;
                }
            }
        }
        Self(masks)
    }

    /// Bit s permits a hand whose natural letters sum to s modulo 64.
    /// For a hand with a blank, only an entirely empty mask can reject it.
    pub(super) fn hand_mask(
        &self,
        cells: &[Cell; 15],
        from: usize,
        to: usize,
        mut occupied: u16,
        sum: u32,
    ) -> u64 {
        if occupied.count_ones() < 2 {
            return u64::MAX;
        }
        // A legal word must occur at every consecutive pair of through
        // letters. A collision can add spurious possibilities to the mask.
        let mut i = occupied.trailing_zeros() as usize;
        occupied &= occupied - 1;
        let mut mask = u64::MAX;
        while occupied != 0 {
            let j = occupied.trailing_zeros() as usize;
            mask &=
                self.0[Self::index(to - from, i - from, j - from, cells[i].tile, cells[j].tile)];
            i = j;
            occupied &= occupied - 1;
        }
        // Subtract the known letters, leaving the sum of the tiles to place.
        mask.rotate_right(sum)
    }
}
