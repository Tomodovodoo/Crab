//! The words by length, and for every place in them the words with a given
//! letter there.
//!
//! What fits between known letters is then an AND of bit sets that lie in one
//! piece each, where a walk of the graph waits for memory at every letter.
use super::super::{ACCEPT, ARC, END, Kwg};

/// Up to fifteen machine letters, then zeros.
pub(crate) type Text = [u8; 16];

pub(crate) struct Book {
    words: Vec<Text>,
    /// The first word of each length, and where that length's sets begin.
    first: [usize; 17],
    sets: [usize; 17],
    bits: Vec<u64>,
    /// The same for the words with so many of a letter.
    counts: Vec<u64>,
}

impl Book {
    /// Words with more than this many of a letter count as having this many.
    pub(crate) const MANY: usize = 4;

    pub(crate) fn new(kwg: &Kwg) -> Self {
        fn visit(kwg: &Kwg, mut i: usize, word: &mut Vec<u8>, words: &mut [Vec<Text>; 16]) {
            loop {
                let n = kwg.nodes[i];
                let letter = (n >> 24) as u8;
                // Separator arcs lead to partial words; skip them.
                if letter != 0 {
                    word.push(letter);
                    if n & ACCEPT != 0 && word.len() < 16 {
                        let mut text = [0; 16];
                        text.iter_mut().zip(word.iter().rev()).for_each(|(t, &w)| *t = w);
                        words[word.len()].push(text);
                    }
                    if word.len() < 15 && n & ARC != 0 {
                        visit(kwg, (n & ARC) as usize, word, words);
                    }
                    word.pop();
                }
                if n & END != 0 {
                    return;
                }
                i += 1;
            }
        }
        // By length, and there in the order of the graph.
        let mut words: [Vec<Text>; 16] = Default::default();
        visit(kwg, (kwg.nodes[1] & ARC) as usize, &mut Vec::new(), &mut words);
        let mut book = Self {
            first: std::array::from_fn(|n| words[..n].iter().map(Vec::len).sum()),
            sets: [0; 17],
            bits: Vec::new(),
            counts: Vec::new(),
            words: words.concat(),
        };
        for n in 0..16 {
            book.sets[n + 1] = book.sets[n] + n * 26 * book.span(n);
        }
        book.bits = vec![0; book.sets[16]];
        book.counts = vec![0; (0..16).map(|n| book.span(n)).sum::<usize>() * 26 * Self::MANY];
        for n in 2..16 {
            for i in 0..book.count(n) {
                let word = book.words[book.first[n] + i];
                for (p, &c) in word[..n].iter().enumerate() {
                    let at = book.place(n, p, c) + i / 64;
                    book.bits[at] |= 1 << (i % 64);
                    let copy = word[..p].iter().filter(|&&other| other == c).count();
                    if copy < Self::MANY {
                        let at = book.crowd(n, c, copy + 1) + i / 64;
                        book.counts[at] |= 1 << (i % 64);
                    }
                }
            }
        }
        book
    }

    /// Words of `n` letters.
    #[inline(always)]
    pub(crate) fn count(&self, n: usize) -> usize {
        self.first[n + 1] - self.first[n]
    }

    /// Numbers of 64 bits in a set of words of `n` letters: whole blocks of
    /// eight.
    #[inline(always)]
    pub(crate) fn span(&self, n: usize) -> usize {
        self.count(n).div_ceil(512) * 8
    }

    fn place(&self, n: usize, place: usize, letter: u8) -> usize {
        self.sets[n] + (place * 26 + usize::from(letter) - 1) * self.span(n)
    }

    /// Before a length's `counts` come those of the shorter ones.
    fn crowd(&self, n: usize, letter: u8, many: usize) -> usize {
        // `sets` holds n * 26 spans for length n.
        let shorter: usize = (0..n).map(|n| self.span(n)).sum();
        shorter * 26 * Self::MANY + (usize::from(letter - 1) * Self::MANY + many - 1) * self.span(n)
    }

    /// Those with at least `many` of `letter`, up to `MANY`.
    pub(crate) fn having(&self, n: usize, letter: u8, many: usize) -> &[u64] {
        let at = self.crowd(n, letter, many);
        &self.counts[at..at + self.span(n)]
    }

    /// The words of `n` letters.
    #[inline(always)]
    pub(crate) fn words(&self, n: usize) -> &[Text] {
        &self.words[self.first[n]..self.first[n + 1]]
    }

    /// Those with `letter` at `place`, one bit each.
    #[inline(always)]
    pub(crate) fn with(&self, n: usize, place: usize, letter: u8) -> &[u64] {
        let at = self.place(n, place, letter);
        &self.bits[at..at + self.span(n)]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[ignore = "requires CRAB_KWG"]
    fn sets_name_the_words_with_a_letter_in_place() {
        let kwg = Kwg::from_bytes(&std::fs::read(std::env::var("CRAB_KWG").unwrap()).unwrap()).unwrap();
        let book = kwg.book();
        assert_eq!((2..16).map(|n| book.count(n)).sum::<usize>(), kwg.word_map().words());
        for n in 2..16 {
            for place in 0..n {
                for letter in 1..27 {
                    let set = book.with(n, place, letter);
                    for (i, word) in book.words(n).iter().enumerate() {
                        assert_eq!(set[i / 64] >> (i % 64) & 1 != 0, word[place] == letter);
                    }
                    let many = place % Book::MANY + 1;
                    let set = book.having(n, letter, many);
                    for (i, word) in book.words(n).iter().enumerate() {
                        assert_eq!(set[i / 64] >> (i % 64) & 1 != 0, word.iter().filter(|&&c| c == letter).count() >= many);
                    }
                }
            }
        }
    }
}
