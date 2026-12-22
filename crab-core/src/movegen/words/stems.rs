//! Dictionary feasibility for a rack submultiset and at most one board letter.
use super::VALUE;

const fn choose(n: usize, k: usize) -> usize {
    if k > n {
        return 0;
    }
    let mut ways = 1;
    let mut i = 0;
    while i < k {
        ways = ways * (n - i) / (i + 1);
        i += 1;
    }
    ways
}

// For sorted letter indices x, sum C(x[j]+j,j+1) is the multiset's
// colexicographic rank. The hand builder orders letters by descending face
// value and then by ascending letter. Use the same indices in the dictionary.
const EXTENSION: [[usize; 26]; 7] = {
    let mut table = [[0; 26]; 7];
    let mut t = 0;
    while t < 26 {
        let mut rank = 0;
        let mut other = 0;
        while other < 26 {
            if VALUE[other + 1] > VALUE[t + 1] || VALUE[other + 1] == VALUE[t + 1] && other < t {
                rank += 1;
            }
            other += 1;
        }
        let mut i = 0;
        while i < 7 {
            table[i][t] = choose(rank + i, i + 1);
            i += 1;
        }
        t += 1;
    }
    table
};

const OFFSET: [usize; 9] = {
    let mut offsets = [0; 9];
    let mut n = 0;
    while n < 8 {
        offsets[n + 1] = offsets[n] + choose(25 + n, n);
        n += 1;
    }
    offsets
};

#[inline]
pub(super) fn extension(previous: usize, tile: u8) -> usize {
    EXTENSION[previous][usize::from(tile)]
}

pub(super) struct Stems {
    masks: [Vec<u32>; 3],
}

impl Stems {
    pub(super) fn new(classes: &[(u128, u32, u8)], letters: &[u8]) -> Self {
        let longest = classes
            .iter()
            .map(|c| usize::from(c.2))
            .filter(|&n| n <= 8)
            .max()
            .unwrap_or(0);
        let mut masks = std::array::from_fn(|blanks| {
            vec![0; OFFSET[longest.saturating_sub(blanks).min(7 - blanks) + 1]]
        });
        for class in classes.chunk_by(|a, b| a.0 == b.0) {
            let (_, start, length) = class[0];
            let n = usize::from(length);
            if n > 8 {
                continue;
            }
            let mut word = [0; 8];
            let word = &mut word[..n];
            word.copy_from_slice(&letters[start as usize..start as usize + n]);
            word.sort_unstable_by_key(|&letter| (-VALUE[usize::from(letter)], letter));
            // Each omitted letter is either supplied by a blank or present on the board.
            for removed in 0u32..1 << n {
                let holes = removed.count_ones() as usize;
                if holes > 3 || n - holes > 7 {
                    continue;
                }
                let mut key = OFFSET[n - holes];
                let mut kept = 0;
                let mut omitted = 0;
                for (i, &letter) in word.iter().enumerate() {
                    if removed & (1 << i) == 0 {
                        key += extension(kept, letter - 1);
                        kept += 1;
                    } else {
                        omitted |= 1 << letter;
                    }
                }
                if n <= 7 && holes <= 2 {
                    masks[holes][key] |= 1;
                }
                if holes > 0 {
                    masks[holes - 1][key] |= omitted;
                }
            }
        }
        Self { masks }
    }
    #[inline]
    pub(super) fn mask(&self, tiles: usize, blanks: u8, rank: usize) -> u32 {
        let blanks = usize::from(blanks);
        let Some(table) = self.masks.get(blanks) else {
            return u32::MAX;
        };
        table
            .get(OFFSET[tiles - blanks] + rank)
            .copied()
            .unwrap_or(0)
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
                    hand.sort_by_key(|&t| (-VALUE[usize::from(t)], t));
                    if hand.len() > 7 {
                        continue;
                    }
                    let rank = hand
                        .iter()
                        .enumerate()
                        .map(|(j, &t)| extension(j, t - 1))
                        .sum();
                    for blanks in 0..=2.min(7 - hand.len()) {
                        let mask = lex.mask(hand.len() + blanks, blanks as u8, rank);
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
