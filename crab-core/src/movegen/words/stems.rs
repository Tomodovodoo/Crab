//! Dictionary feasibility for a rack submultiset and at most one board letter.
use crate::klv::{OFFSET, STEP};

/// Place of a machine letter among tiles in `klv::ORDER`.
fn place(letter: u8) -> u32 {
    STEP[usize::from(letter) - 1][0]
}

/// The physical blank comes last in `klv::ORDER`.
const BLANK: usize = 26;

/// For every multiset of up to seven physical tiles, by size and rank: bit c
/// says that they and a through letter c spell a word, bit 0 that they do so
/// alone.
pub(super) struct Stems(Vec<u32>);

impl Stems {
    pub(super) fn new(classes: &[(u64, u32, u8)], letters: &[u8]) -> Self {
        let longest = classes.iter().map(|c| usize::from(c.2)).filter(|&n| n <= 8).max().unwrap_or(0);
        let mut masks = vec![0; OFFSET[longest.min(7) + 1] as usize];
        for class in classes.chunk_by(|a, b| a.0 == b.0) {
            let (_, start, length) = class[0];
            let n = usize::from(length);
            if n > 8 {
                continue;
            }
            let mut word = [0; 8];
            let word = &mut word[..n];
            word.copy_from_slice(&letters[start as usize..start as usize + n]);
            word.sort_unstable_by_key(|&letter| place(letter));
            // Each omitted letter is either supplied by a blank or present on the board.
            for removed in 0u32..1 << n {
                let holes = removed.count_ones() as usize;
                if holes > 3 || n - holes > 7 {
                    continue;
                }
                let mut rank = 0;
                let mut kept = 0;
                let mut omitted = 0;
                for (i, &letter) in word.iter().enumerate() {
                    if removed & (1 << i) == 0 {
                        rank += STEP[usize::from(letter) - 1][kept];
                        kept += 1;
                    } else {
                        omitted |= 1 << letter;
                    }
                }
                let at = |blanks: usize| {
                    let blanks = (kept..kept + blanks).map(|j| STEP[BLANK][j]).sum::<u32>();
                    rank + blanks
                };
                if n <= 7 && holes <= 2 {
                    masks[(OFFSET[n] + at(holes)) as usize] |= 1;
                }
                if holes > 0 {
                    masks[(OFFSET[n - 1] + at(holes - 1)) as usize] |= omitted;
                }
            }
        }
        Self(masks)
    }

    /// The entry of a multiset at `place`, its size's `OFFSET` plus its rank.
    #[inline(always)]
    pub(super) fn at(&self, place: u32) -> u32 {
        self.0.get(place as usize).copied().unwrap_or(0)
    }

    /// Letters that complete up to seven physical tiles to a word.
    #[inline]
    pub(super) fn completions(&self, tiles: &mut [u8]) -> u32 {
        // Insertion sort: the tiles arrive sorted but for the last few.
        for i in 1..tiles.len() {
            let mut j = i;
            while j > 0 && place(tiles[j - 1] + 1) > place(tiles[j] + 1) {
                tiles.swap(j - 1, j);
                j -= 1;
            }
        }
        let rank: u32 = tiles.iter().enumerate().map(|(j, &tile)| STEP[usize::from(tile)][j & 7]).sum();
        self.at(OFFSET[tiles.len()] + rank)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn masks_match_words_with_blanks_and_through_letters() {
        let words: [&[u8]; 3] = [&[1, 2, 1], &[2, 3], &[1, 3, 3, 2]];
        let lex = Stems::new(&[(1, 0, 3), (2, 3, 2), (3, 5, 4)], &words.concat());
        for a in 0..=4 {
            for b in 0..=4 {
                for c in 0..=4 {
                    let mut hand = [1u8, 2, 3]
                        .into_iter()
                        .zip([a, b, c])
                        .flat_map(|(t, n)| std::iter::repeat_n(t, n))
                        .collect::<Vec<_>>();
                    hand.sort_by_key(|&t| place(t));
                    if hand.len() > 7 {
                        continue;
                    }
                    let rank: u32 = hand
                        .iter()
                        .enumerate()
                        .map(|(j, &t)| STEP[usize::from(t) - 1][j])
                        .sum();
                    for blanks in 0..=2.min(7 - hand.len()) {
                        let size = hand.len() + blanks;
                        let wild = (hand.len()..size).map(|j| STEP[BLANK][j]).sum::<u32>();
                        let mask = lex.at(OFFSET[size] + rank + wild);
                        for through in 0..=3 {
                            let want = words.iter().any(|word| {
                                if word.len() != hand.len() + blanks + usize::from(through != 0) {
                                    return false;
                                }
                                (1..=3).all(|t| {
                                    word.iter().filter(|&&x| x == t).count()
                                        >= hand.iter().filter(|&&x| x == t).count()
                                            + usize::from(through == t)
                                })
                            });
                            assert_eq!(
                                mask & (1 << through) != 0,
                                want,
                                "{hand:?} {blanks} {through}"
                            );
                        }
                    }
                }
            }
        }
    }
}
