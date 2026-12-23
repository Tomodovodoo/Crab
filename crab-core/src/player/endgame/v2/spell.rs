//! All placements of a set of tiles on one lane, read from lists of words.
//!
//! A window is a run of a lane from just after an empty square, or the lane's
//! start, to just before another, with one to seven empty squares inside. A
//! play fills all of them, so a lane has a few dozen windows. What can stand
//! in one depends on its length, the letters it already holds and the turn's
//! tiles, which stay the same for the turn. So the words of such a pattern are
//! looked up once and kept, each with the tiles it takes. A lane is then a
//! walk through a few short lists in order, where the graph ([`super::walk`])
//! waits for memory at almost every letter.
//!
//! A window without letters of its own touches a crossing word somewhere. It
//! is read letter by letter allowed there, and a pattern then says that the
//! letter in this place comes from the tiles as well. Together with those of
//! one letter on the board that makes a few hundred patterns, soon all known.
//!
//! The rows come window by window, by first square and then by length, and in
//! a window by pattern, by word and then by where the blanks are. Like the order of
//! `walk` it does not depend on the tiles.
use super::rows::Rows;
use super::tiles::{BLANK, BLANKS, Play, Pool};
use super::walk::{BONUS, LETTERS, VALUE};
use crate::movegen::{
    Cell,
    words::{Book, Text},
};

/// Where a pattern's plays lie. `start` is `NEVER` for one with too many.
#[derive(Clone, Copy, Default)]
struct Slot {
    key: u128,
    start: u32,
    len: u32,
}

/// What a play of a window needs beside its word.
struct Window {
    /// Points of the letters on the board and of the crossing words, and 50
    /// for seven tiles.
    base: i32,
    /// Points for each point of the letter, by place in the word.
    weights: [u8; 16],
    /// The places to fill in order, then 0x80.
    fill: [u8; 16],
    count: u32,
    squares: u32,
    /// Places with a crossing word, and the letters allowed there.
    crossed: [(u8, u32); 7],
    crossings: usize,
}

/// One worker's lists of words.
#[derive(Default)]
pub(in crate::player) struct Speller {
    /// The pool the lists are for.
    salt: [u64; 2],
    slots: Vec<Slot>,
    used: usize,
    /// The plays: tiles, places of blanks, word. The tiles are followed by
    /// eight that nobody holds.
    needs: Vec<u32>,
    blanks: Vec<u16>,
    texts: Vec<Text>,
    /// By length and number: the words that lack at most so many tiles, and
    /// a few more. Empty until asked for.
    near: [[Vec<u64>; Speller::LACK + 1]; 16],
}

impl Speller {
    /// Two letters on the board and two blanks. With three letters few words
    /// are left without asking what the pool lacks.
    const LACK: usize = 4;
    const NEVER: u32 = u32::MAX;
    /// The most plays of a pattern. A lane with more is not worth its list.
    const MOST: usize = 1 << 12;
    /// All lists start anew when they take more than this many plays.
    const PLAYS: usize = 1 << 19;

    fn clear(&mut self, salt: [u64; 2]) {
        self.salt = salt;
        self.forget();
        self.near.iter_mut().flatten().for_each(Vec::clear);
    }

    fn forget(&mut self) {
        self.slots.clear();
        self.slots.resize(1 << 12, Slot::default());
        self.used = 0;
        self.needs.clear();
        self.blanks.clear();
        self.texts.clear();
    }

    /// Every placement of `rack`'s tiles on `lane` that fills one of the
    /// squares `only` and whose tiles `keep` accepts, appended to `out`.
    /// False if there may be more: then some window has too many.
    #[allow(clippy::too_many_arguments)]
    pub(in crate::player) fn list(
        &mut self, book: &Book, pool: &Pool, cells: &[Cell; 225], lane: usize, rack: u32, only: u32, keep: impl FnMut(u32) -> bool, out: &mut Rows,
    ) -> bool {
        #[cfg(target_arch = "x86_64")]
        if super::lists::fast() {
            #[target_feature(enable = "avx2,popcnt,bmi1,bmi2")]
            #[allow(clippy::too_many_arguments)]
            fn quick(
                speller: &mut Speller, book: &Book, pool: &Pool, cells: &[Cell; 225], lane: usize, rack: u32, only: u32, keep: impl FnMut(u32) -> bool, out: &mut Rows,
            ) -> bool {
                speller.body::<true>(book, pool, cells, lane, rack, only, keep, out)
            }
            // SAFETY: `fast` saw these features on this processor.
            return unsafe { quick(self, book, pool, cells, lane, rack, only, keep, out) };
        }
        self.body::<false>(book, pool, cells, lane, rack, only, keep, out)
    }

    #[allow(clippy::too_many_arguments)]
    #[inline(always)]
    fn body<const FAST: bool>(
        &mut self, book: &Book, pool: &Pool, cells: &[Cell; 225], lane: usize, rack: u32, only: u32, mut keep: impl FnMut(u32) -> bool, out: &mut Rows,
    ) -> bool {
        if self.salt != pool.salt || self.slots.is_empty() {
            self.clear(pool.salt);
        } else if self.needs.len() > Self::PLAYS {
            self.forget();
        }
        let held = pool.letters_of(rack);
        let reach = if held >> BLANK != 0 { LETTERS } else { held };
        let blanks = (rack & BLANKS).count_ones();
        let most = rack.count_ones().min(7) as usize;
        let (first, step) = if lane < 15 { (lane * 15, 1) } else { (lane - 15, 15) };
        let cell = |i: usize| &cells[first + i * step];
        // The empty squares, then the end of the lane.
        let (mut empty, mut empties) = ([15usize; 17], 0);
        for i in 0..15 {
            empty[empties] = i;
            empties += usize::from(cell(i).tile == 0);
        }
        empty[empties] = 15;
        for k in 0..empties {
            let start = if k == 0 { 0 } else { empty[k - 1] + 1 };
            let (mut key, mut letters, mut points) = (0u128, 0, 0);
            let mut board = |from: usize, to: usize, key: &mut u128| {
                for i in from..to {
                    let letter = cell(i).tile & 127;
                    *key |= u128::from(letter) << (5 * (i - start));
                    letters += 1;
                    points += if cell(i).tile & 128 != 0 { 0 } else { i32::from(VALUE[usize::from(letter & 31)]) };
                }
                (letters, points)
            };
            board(start, empty[k], &mut key);
            let mut w = Window { base: 0, weights: [0; 16], fill: [0x80; 16], count: 0, squares: 0, crossed: [(0, 0); 7], crossings: 0 };
            let (mut times, mut flat, mut anchored) = (1, 0, false);
            let mut bonus = [(0i32, 0i32); 7];
            for t in 1..=most.min(empties - k) {
                let i = empty[k + t - 1];
                let c = cell(i);
                let open = c.mask & pool.letters;
                if open & reach == 0 {
                    break;
                }
                let place = i - start;
                let (letter, word) = BONUS[lane][i];
                times *= i32::from(word);
                bonus[t - 1] = (i32::from(letter), if c.cross { i32::from(word) } else { 0 });
                if c.cross {
                    flat += i32::from(c.cross_score) * i32::from(word);
                    w.crossed[w.crossings] = (place as u8, open);
                    w.crossings += 1;
                }
                anchored |= c.anchor;
                w.fill[t - 1] = place as u8;
                w.squares |= 1 << i;
                let end = empty[k + t];
                let (letters, points) = board(i + 1, end, &mut key);
                let len = end - start;
                if !anchored || w.squares & only == 0 || len < 2 || t == 1 && lane >= 15 && c.cross {
                    continue;
                }
                let key = key | (len as u128) << 75 | u128::from(blanks) << 79 | 1 << 127;
                w.base = points * times + flat + if t == 7 { 50 } else { 0 };
                w.count = t as u32;
                for (&p, &(letter, across)) in w.fill[..t].iter().zip(&bonus) {
                    w.weights[usize::from(p) & 15] = (letter * (times + across)) as u8;
                }
                // Without letters on the board, those of the narrowest crossing.
                let pin = if letters == 0 { w.crossed[..w.crossings].iter().min_by_key(|c| c.1.count_ones()).copied() } else { None };
                let (place, mut pins) = pin.unwrap_or((0, 1));
                while pins != 0 {
                    let letter = pins.trailing_zeros();
                    pins &= pins - 1;
                    let key = if letter == 0 { key } else { key | u128::from(letter) << (5 * place) | 1 << 81 };
                    let slot = self.find(book, pool, key, len, letters, blanks);
                    if slot.len == 0 {
                        continue;
                    }
                    if slot.start == Self::NEVER {
                        return false;
                    }
                    let range = slot.start as usize..(slot.start + slot.len) as usize;
                    // Eight more can be read: `fill` puts them there.
                    let needs = &self.needs[range.start..range.end + 8];
                    let (wild, texts) = (&self.blanks[range.clone()], &self.texts[range]);
                    for (block, eight) in needs.chunks_exact(8).enumerate() {
                        let mut fits = within::<FAST>(eight.try_into().unwrap(), rack);
                        while fits != 0 {
                            let i = 8 * block + fits.trailing_zeros() as usize;
                            fits &= fits - 1;
                            let (Some(text), Some(&wild)) = (texts.get(i), wild.get(i)) else { break };
                            let stands = w.crossed[..w.crossings].iter().all(|&(p, open)| open >> (text[usize::from(p) & 15] & 31) & 1 != 0);
                            if !stands || !keep(needs[i]) {
                                continue;
                            }
                            let (points, tiles) = lay::<FAST>(text, wild, &w);
                            out.push(needs[i], w.base + points, pool.points(needs[i]), Play::new(lane as u32, w.squares, tiles));
                        }
                    }
                }
            }
        }
        true
    }

    /// The plays of a pattern, kept or looked up.
    #[inline(always)]
    fn find(&mut self, book: &Book, pool: &Pool, key: u128, len: usize, letters: usize, blanks: u32) -> Slot {
        let mut at = (((key >> 64) as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ key as u64).wrapping_mul(0xd6e8_feb8_6659_fd93) as usize >> 32;
        loop {
            at &= self.slots.len() - 1;
            let slot = self.slots[at];
            if slot.key == key {
                return slot;
            }
            if slot.key == 0 {
                return self.fill(book, pool, at, key, len, letters, blanks);
            }
            at += 1;
        }
    }

    /// Looks a pattern's words up.
    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    fn fill(&mut self, book: &Book, pool: &Pool, at: usize, key: u128, len: usize, letters: usize, blanks: u32) -> Slot {
        let lack = blanks as usize + letters;
        let near = letters <= 2 && lack <= Self::LACK;
        if near && self.near[len][0].is_empty() {
            self.sort_out(book, pool, len);
        }
        // Taken out while `self` grows.
        let few = if near { std::mem::take(&mut self.near[len][lack]) } else { Vec::new() };
        let mut sets = [&[][..]; 16];
        let (mut n, mut known) = (0, 0u32);
        for p in 0..len {
            let letter = (key >> (5 * p)) as u8 & 31;
            if letter != 0 {
                sets[n] = book.with(len, p, letter);
                n += 1;
                known |= 1 << p;
            }
        }
        if near {
            sets[n] = &few;
            n += 1;
        }
        // The letter comes from the pool too.
        if key >> 81 & 1 != 0 {
            known = 0;
        }
        let from = self.needs.len();
        let mut many = false;
        'blocks: for block in 0..book.span(len) / 8 {
            let mut both = [u64::MAX; 8];
            for set in &sets[..n] {
                let set: &[u64; 8] = set[8 * block..8 * block + 8].try_into().unwrap();
                both.iter_mut().zip(set).for_each(|(b, s)| *b &= s);
            }
            if both.iter().fold(0, |any, b| any | b) == 0 {
                continue;
            }
            for (i, mut some) in both.into_iter().enumerate() {
                while some != 0 {
                    let word = 512 * block + 64 * i + some.trailing_zeros() as usize;
                    some &= some - 1;
                    let Some(text) = book.words(len).get(word) else { break };
                    self.spell(pool, text, len, known, blanks);
                    if self.needs.len() - from > Self::MOST {
                        many = true;
                        break 'blocks;
                    }
                }
            }
        }
        if near {
            self.near[len][lack] = few;
        }
        let mut slot = Slot { key, start: from as u32, len: (self.needs.len() - from) as u32 };
        if many {
            self.needs.truncate(from);
            self.blanks.truncate(from);
            self.texts.truncate(from);
            slot = Slot { key, start: Self::NEVER, len: 1 };
        } else if slot.len != 0 {
            // Past the end nobody holds the tiles.
            self.needs.extend([u32::MAX; 8]);
            self.blanks.extend([0; 8]);
            self.texts.extend([[0; 16]; 8]);
        }
        self.slots[at] = slot;
        self.used += 1;
        if 2 * self.used > self.slots.len() {
            let old = std::mem::take(&mut self.slots);
            self.slots.resize(2 * old.len(), Slot::default());
            for slot in old.into_iter().filter(|s| s.key != 0) {
                let mut at = (((slot.key >> 64) as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ slot.key as u64).wrapping_mul(0xd6e8_feb8_6659_fd93) as usize >> 32;
                loop {
                    at &= self.slots.len() - 1;
                    if self.slots[at].key == 0 {
                        self.slots[at] = slot;
                        break;
                    }
                    at += 1;
                }
            }
        }
        slot
    }

    /// Adds the ways to lay `text` with the pool's tiles and at most `blanks`
    /// of its blanks around the places `known`.
    fn spell(&mut self, pool: &Pool, text: &Text, len: usize, known: u32, blanks: u32) {
        let open = !known & ((1 << len) - 1);
        // The tiles of the places `natural`, if the pool has them.
        let tiles = |mut natural: u32| {
            let mut need = 0;
            while natural != 0 {
                let letter = u32::from(text[natural.trailing_zeros() as usize & 15]);
                natural &= natural - 1;
                let bit = pool.next(need, letter);
                if bit & pool.group(letter) == 0 {
                    return None;
                }
                need |= bit;
            }
            Some(need)
        };
        let mut add = |wild: u32, held: u32| {
            if let Some(need) = tiles(open & !wild) {
                self.needs.push(need | held);
                self.blanks.push(wild as u16);
                self.texts.push(*text);
            }
        };
        add(0, 0);
        if blanks == 0 {
            return;
        }
        let one = pool.next(0, BLANK);
        let mut a = open;
        while a != 0 {
            let first = a & a.wrapping_neg();
            a ^= first;
            add(first, one);
            let mut b = if blanks > 1 { a } else { 0 };
            while b != 0 {
                let second = b & b.wrapping_neg();
                b ^= second;
                add(first | second, one | pool.next(one, BLANK));
            }
        }
    }

    /// For all words of `len` letters at once, how many tiles the pool lacks
    /// for each: a sum over the letters in binary, one bit set for each digit.
    #[inline(never)]
    fn sort_out(&mut self, book: &Book, pool: &Pool, len: usize) {
        let span = book.span(len);
        let mut lacks = Vec::new();
        for letter in 1..27 {
            let held = pool.group(letter).count_ones() as usize;
            lacks.extend((held + 1..=Book::MANY.min(len)).map(|many| book.having(len, letter as u8, many)));
        }
        let near = &mut self.near[len];
        near.iter_mut().for_each(|set| set.resize(span, 0));
        for block in 0..span / 8 {
            let at = 8 * block..8 * block + 8;
            // Ones, twos, fours, and eight or more.
            let mut sum = [[0u64; 8]; 4];
            for lack in &lacks {
                let lack: &[u64; 8] = lack[at.clone()].try_into().unwrap();
                for i in 0..8 {
                    let mut carry = lack[i];
                    for digit in &mut sum[..3] {
                        let both = digit[i] & carry;
                        digit[i] ^= carry;
                        carry = both;
                    }
                    sum[3][i] |= carry;
                }
            }
            for i in 0..8 {
                let [one, two, four, more] = [sum[0][i], sum[1][i], sum[2][i], sum[3][i]];
                near[0][at.start + i] = !(one | two | four | more);
                near[1][at.start + i] = !(two | four | more);
                near[2][at.start + i] = !(one & two | four | more);
                near[3][at.start + i] = !(four | more);
                near[4][at.start + i] = !(four & (one | two) | more);
            }
        }
    }
}

/// Which of eight sets of tiles lie within `rack`.
#[inline(always)]
fn within<const FAST: bool>(needs: &[u32; 8], rack: u32) -> u32 {
    #[cfg(target_arch = "x86_64")]
    if FAST {
        use std::arch::x86_64::*;
        // SAFETY: with `FAST` the processor has AVX2.
        return unsafe {
            let more = _mm256_andnot_si256(_mm256_set1_epi32(rack as i32), _mm256_loadu_si256(needs.as_ptr().cast()));
            _mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(more, _mm256_setzero_si256()))) as u32
        };
    }
    needs.iter().enumerate().fold(0, |m, (i, need)| m | u32::from(need & !rack == 0) << i)
}

/// The points of a word's new tiles, and those tiles as `Play` holds them.
#[inline(always)]
fn lay<const FAST: bool>(text: &Text, blanks: u16, w: &Window) -> (i32, u64) {
    #[cfg(target_arch = "x86_64")]
    if FAST {
        use std::arch::x86_64::*;
        static LOW: [u8; 16] = half(0);
        static HIGH: [u8; 16] = half(16);
        const fn half(from: usize) -> [u8; 16] {
            let mut out = [0; 16];
            let mut i = 0;
            while i < 16 {
                out[i] = VALUE[from + i];
                i += 1;
            }
            out
        }
        // SAFETY: with `FAST` the processor has AVX2 and BMI2; all loads are
        // of sixteen bytes.
        // No closures: they are compiled without the features.
        return unsafe {
            macro_rules! load {
                ($bytes:expr) => {
                    _mm_loadu_si128($bytes.as_ptr().cast())
                };
            }
            let text = load!(text);
            // Bit 4 of a letter chooses the half of the table.
            let values = _mm_blendv_epi8(_mm_shuffle_epi8(load!(LOW), text), _mm_shuffle_epi8(load!(HIGH), text), _mm_slli_epi16::<3>(text));
            let mut wild = _mm_setzero_si128();
            if blanks != 0 {
                const ONES: u64 = 0x0101_0101_0101_0101;
                let (low, high) = (_pdep_u64(u64::from(blanks & 255), ONES) * 255, _pdep_u64(u64::from(blanks >> 8), ONES) * 255);
                wild = _mm_set_epi64x(high as i64, low as i64);
            }
            let pairs = _mm_maddubs_epi16(_mm_andnot_si128(wild, values), load!(w.weights));
            let fours = _mm_madd_epi16(pairs, _mm_set1_epi16(1));
            let twos = _mm_add_epi32(fours, _mm_srli_si128::<8>(fours));
            let points = _mm_cvtsi128_si32(_mm_add_epi32(twos, _mm_srli_si128::<4>(twos)));
            let codes = _mm_or_si128(_mm_sub_epi8(text, _mm_set1_epi8(1)), _mm_and_si128(wild, _mm_set1_epi8(32)));
            let new = _mm_cvtsi128_si64(_mm_shuffle_epi8(codes, load!(w.fill))) as u64;
            (points, _pext_u64(new, 0x3f3f_3f3f_3f3f_3f3f))
        };
    }
    let (mut points, mut tiles) = (0, 0);
    for (j, &p) in w.fill[..w.count as usize].iter().enumerate() {
        let p = usize::from(p) & 15;
        let blank = blanks >> p & 1 != 0;
        points += if blank { 0 } else { i32::from(VALUE[usize::from(text[p] & 31)]) * i32::from(w.weights[p]) };
        tiles |= u64::from(text[p] - 1 | u8::from(blank) << 5) << (6 * j);
    }
    (points, tiles)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{movegen::{Action, Kwg, Prepared, generate}, player::Rng, referee::DISTRIBUTION};

    /// The rows of the graph's walk, on boards of random plays: for all tiles
    /// left, for a rack of them and for the plays through some squares.
    #[test]
    #[ignore = "requires CRAB_KWG"]
    fn lists_hold_what_a_walk_finds() {
        let kwg = Kwg::from_bytes(&std::fs::read(std::env::var("CRAB_KWG").unwrap()).unwrap()).unwrap();
        let mut rng = Rng::new(11);
        let (mut quick, mut plain) = (Speller::default(), Speller::default());
        let (mut same, mut long) = (0, 0);
        for _ in 0..12 {
            let (mut left, mut board) = (DISTRIBUTION, [0u8; 225]);
            loop {
                let mut rack = [0u8; 27];
                let tiles = left.iter().map(|&n| usize::from(n)).sum::<usize>();
                if tiles < 9 {
                    break;
                }
                while rack.iter().sum::<u8>() < 7 {
                    let t = rng.below(27);
                    let n = rng.below(100);
                    rack[t] += u8::from(rack[t] < left[t] && n < 10 * usize::from(left[t]));
                }
                if tiles <= 28 {
                    let pool = Pool::new(&left);
                    let (all, held) = (pool.tiles(&left).bits, pool.tiles(&rack).bits);
                    let prepared = Prepared::new(&kwg, &board);
                    for lane in 0..30 {
                        let cells = &prepared.cells[lane / 15];
                        let (first, step) = if lane < 15 { (lane * 15, 1) } else { (lane - 15, 15) };
                        let some = (0..15).filter(|i| cells[first + i * step].anchor && rng.below(3) == 0).fold(0, |m, i| m | 1 << i);
                        let few = rng.next() as u32;
                        let keep = |need: u32| (need & few).count_ones() < 4;
                        for (tiles, only) in [(all, u32::MAX), (held, u32::MAX), (all, some)] {
                            let (mut walked, mut fast, mut slow) = (Rows::default(), Rows::default(), Rows::default());
                            super::super::walk::walk(kwg.fan(), &pool, cells, lane, tiles, &mut walked);
                            let whole = quick.list(kwg.book(), &pool, cells, lane, tiles, only, keep, &mut fast);
                            assert_eq!(whole, plain.body::<false>(kwg.book(), &pool, cells, lane, tiles, only, keep, &mut slow));
                            assert_eq!(fast.all(), slow.all());
                            if !whole {
                                long += 1;
                                continue;
                            }
                            let sorted = |mut rows: Vec<(u32, i16, i16, Play)>| {
                                rows.sort_unstable_by_key(|r| r.3.0);
                                rows
                            };
                            assert_eq!(sorted(fast.all()), sorted(walked.all().into_iter().filter(|r| keep(r.0) && r.3.squares() & only != 0).collect()), "lane {lane}");
                            same += 1;
                        }
                    }
                }
                let rows = generate(&kwg, &board, &[rack], 0);
                let row = &rows[rng.below(rows.len())];
                let Action::Place(slots) = row.action else { break };
                for (q, tile) in crate::lanes::placed_tiles(&slots) {
                    board[q] = tile;
                    left[if tile & 128 != 0 { 26 } else { usize::from(tile) - 1 }] -= 1;
                }
            }
        }
        println!("{same} lists as walked, {long} with too many plays");
        assert!(same > 1000 && long < same / 4);
    }
}
