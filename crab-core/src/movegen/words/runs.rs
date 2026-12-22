//! Which word lengths can contain a run of fixed board letters at a given offset?
use super::Cell;

/// One 16-byte mask per slot, 8 MiB per dictionary.
pub(super) struct Runs(Vec<u128>);

impl Runs {
    const BITS: u32 = 19;

    // At prefix p, lengths p+2 through 15 take 14-p bits. All 14 prefixes
    // fit in 105 bits. Longer runs only use a suffix of their prefix's bits.
    fn start(prefix: usize) -> usize {
        prefix * (29 - prefix) / 2
    }

    fn extend(code: u64, letter: u8) -> u64 {
        code.wrapping_mul(27).wrapping_add(u64::from(letter))
    }

    fn slot(code: u64) -> usize {
        (code.wrapping_mul(0x9e3779b97f4a7c15) >> (64 - Self::BITS)) as usize
    }

    pub(super) fn new(words: &[(u128, u32, u8)], letters: &[u8]) -> Self {
        // OR together every word with the same run. Wrapping and slot
        // collisions only admit extra windows to the exact word lookup.
        let mut masks = vec![0; 1 << Self::BITS];
        for &(_, offset, n) in words {
            let word = &letters[offset as usize..offset as usize + n as usize];
            for i in 0..word.len().saturating_sub(1) {
                let bit = 1u128 << (Self::start(i) + word.len() - i - 2);
                let mut code = u64::from(word[i]);
                for &letter in &word[i + 1..] {
                    code = Self::extend(code, letter);
                    masks[Self::slot(code)] |= bit;
                }
            }
        }
        Self(masks)
    }

    /// Bit n permits a main word of n letters. Shifting the shortest length
    /// into place also discards all the bits for the next prefix.
    pub(super) fn lengths(&self, run: &[Cell], prefix: usize) -> u16 {
        debug_assert!(run.len() >= 2 && prefix + run.len() <= 15);
        let code = run
            .iter()
            .fold(0, |code, c| Self::extend(code, c.tile & 127));
        let lengths = self.0[Self::slot(code)] >> Self::start(prefix);
        (lengths as u16) << (prefix + 2)
    }
}
