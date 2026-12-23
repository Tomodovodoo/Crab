//! The most that any play can be worth on the lanes a move changes, by the
//! squares alone, before the move is made: the premiums, the tiles there,
//! the scores across and the letters that fit, for every run of free
//! squares, whatever words there are. Sixteen first squares go at once.
use super::board::Plate;
use super::lists::fast;
use super::look::Hand;
use super::tiles::Play;
use super::walk::BONUS;
use crate::movegen::Cell;
#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;

/// A lane by position along it. Position 15 is past its end.
#[derive(Clone, Copy)]
struct Strip {
    /// The letters that fit on each free square.
    masks: [u32; 16],
    /// The worth of all tiles before each position.
    before: [u8; 16],
    /// Where a word runs across, all ones, and the worth of its tiles.
    crossed: [u8; 16],
    across: [u8; 16],
    /// The free squares.
    free: u32,
}

/// The factors of a square by lane: the letter bonus less one, the word
/// bonus, and both together.
struct Factors {
    letter: [u8; 16],
    word: [u8; 16],
    both: [u8; 16],
}

static FACTORS: [Factors; 30] = {
    let mut all = [const { Factors { letter: [0; 16], word: [0; 16], both: [0; 16] } }; 30];
    let mut lane = 0;
    while lane < 30 {
        let mut p = 0;
        while p < 15 {
            let (l, w) = BONUS[lane][p];
            all[lane].letter[p] = l as u8 - 1;
            all[lane].word[p] = w as u8;
            all[lane].both[p] = (l * w) as u8;
            p += 1;
        }
        lane += 1;
    }
    all
};

/// Every lane of one settled board.
pub(super) struct Strips([Strip; 30]);

/// By lane that a move changes, the most a play of each number of tiles
/// scores there, if it has to do with what changed.
pub(super) struct Bounds {
    pub(super) count: usize,
    pub(super) lanes: [u8; 24],
    pub(super) most: [[i16; 8]; 24],
}

/// No play of so many tiles.
pub(super) const LEAST: i16 = i16::MIN / 2;

impl Default for Strips {
    fn default() -> Self {
        Self([Strip { masks: [0; 16], before: [0; 16], crossed: [0; 16], across: [0; 16], free: 0 }; 30])
    }
}

impl Default for Bounds {
    fn default() -> Self {
        Self { count: 0, lanes: [0; 24], most: [[LEAST; 8]; 24] }
    }
}

impl Bounds {
    pub(super) fn each(&self) -> impl Iterator<Item = (usize, &[i16; 8])> {
        self.lanes[..self.count].iter().map(|&lane| usize::from(lane)).zip(&self.most)
    }
}

impl Strips {
    pub(super) fn read(&mut self, board: &Plate) {
        for (lane, strip) in self.0.iter_mut().enumerate() {
            *strip = Strip::of(board, lane);
        }
    }

    /// The bounds after `play` for the tiles in `hand`.
    pub(super) fn after(&self, play: Play, hand: &Hand, out: &mut Bounds) {
        #[cfg(target_arch = "x86_64")]
        if fast() {
            #[target_feature(enable = "avx2,popcnt,bmi1,bmi2")]
            fn quick(strips: &Strips, play: Play, hand: &Hand, out: &mut Bounds) {
                after::<true>(strips, play, hand, out);
            }
            // SAFETY: `fast` saw these features on this processor.
            return unsafe { quick(self, play, hand, out) };
        }
        after::<false>(self, play, hand, out);
    }
}

impl Strip {
    #[inline(always)]
    fn of(board: &Plate, lane: usize) -> Self {
        let mut strip = Self { masks: [0; 16], before: [0; 16], crossed: [0; 16], across: [0; 16], free: 0 };
        let cells = board.cells(lane / 15);
        let (first, step) = if lane < 15 { (15 * lane, 1) } else { (lane - 15, 15) };
        let mut sum = 0;
        for p in 0..15 {
            let cell: &Cell = &cells[first + step * p];
            strip.before[p] = sum;
            strip.masks[p] = cell.mask;
            strip.crossed[p] = if cell.cross { 255 } else { 0 };
            strip.across[p] = if cell.cross { cell.cross_score } else { 0 };
            if cell.tile == 0 {
                strip.free |= 1 << p;
            } else {
                sum += crate::movegen::value(cell.tile) as u8;
            }
        }
        strip.before[15] = sum;
        strip
    }

    /// A tile worth `value` on a free square.
    #[inline(always)]
    fn place(&mut self, position: usize, value: u8) {
        self.free &= !(1 << position);
        for (p, sum) in self.before.iter_mut().enumerate() {
            *sum += if p > position { value } else { 0 };
        }
    }

    /// A word that now runs across a free square: any letter may fit.
    #[inline(always)]
    fn cross(&mut self, position: usize, score: u8) {
        self.masks[position] = u32::MAX;
        self.crossed[position] = 255;
        self.across[position] = score;
    }

    /// The free squares at both ends of the run through `position`, each
    /// with the worth of all tiles of the run through it once it is filled.
    #[inline(always)]
    fn ends(&self, position: usize) -> [Option<(usize, u8)>; 2] {
        let below = |p: usize| (self.free & ((1 << p) - 1)).checked_ilog2().map(|p| p as usize);
        let above = |p: usize| ((self.free | 1 << 15) & !((2 << p) - 1)).trailing_zeros() as usize;
        let before = |p: Option<usize>| p.map_or(0, |p| self.before[p]);
        let (low, high) = (below(position), above(position));
        [
            low.map(|p| (p, self.before[high] - before(below(p)))),
            (high < 15).then(|| (high, self.before[above(high)] - before(low))),
        ]
    }
}

#[inline(always)]
fn after<const FAST: bool>(strips: &Strips, play: Play, hand: &Hand, out: &mut Bounds) {
    let lane = play.lane();
    // The lanes along the play and those across it, and which of the first
    // it is.
    let (along, across) = if lane < 15 { (0, 15) } else { (15, 0) };
    let index = lane - along;
    let mut n = 0;
    let mut look = |lane: usize, strip: &Strip, first: usize, last: usize| {
        out.lanes[n] = lane as u8;
        out.most[n] = any_runs::<FAST>(strip, &FACTORS[lane], hand, first, last);
        n += 1;
    };
    let mut own = strips.0[lane];
    // By lane along the play, where words across it end and their worth.
    let mut ended = [0u32; 15];
    let mut worth = [[0u8; 15]; 15];
    let mut first = 15;
    for (q, tile) in play.placed() {
        let p = if lane < 15 { q % 15 } else { q / 15 };
        let value = crate::movegen::value(tile) as u8;
        first = first.min(p);
        own.place(p, value);
        let mut strip = strips.0[across + p];
        strip.place(index, value);
        look(across + p, &strip, index, index);
        for (end, score) in strip.ends(index).into_iter().flatten() {
            ended[end] |= 1 << p;
            worth[end][p] = score;
        }
    }
    look(lane, &own, first, first);
    for (end, score) in own.ends(first).into_iter().flatten() {
        let mut strip = strips.0[across + end];
        strip.cross(index, score);
        look(across + end, &strip, index, index);
    }
    for (i, &at) in ended.iter().enumerate() {
        if at != 0 {
            let mut strip = strips.0[along + i];
            let mut left = at;
            while left != 0 {
                let p = left.trailing_zeros() as usize;
                strip.cross(p, worth[i][p]);
                left &= left - 1;
            }
            look(along + i, &strip, at.trailing_zeros() as usize, at.ilog2() as usize);
        }
    }
    out.count = n;
}

/// The bounds for one lane of a settled board, for plays that have to do
/// with the squares in `changed`.
pub(super) fn now(board: &Plate, lane: usize, changed: u16, hand: &Hand) -> [i16; 8] {
    let strip = Strip::of(board, lane);
    let (first, last) = (changed.trailing_zeros() as usize, changed.ilog2() as usize);
    #[cfg(target_arch = "x86_64")]
    if fast() {
        // SAFETY: `fast` saw these features on this processor.
        return unsafe { quick_runs(&strip, &FACTORS[lane], hand, first, last) };
    }
    runs::<false>(&strip, &FACTORS[lane], hand, first, last)
}

/// The free squares of a strip that matter, close together, with zeros
/// behind them: a square that is not there fits no letter.
struct Squares {
    position: [i16; 32],
    before: [i16; 32],
    letter: [i16; 32],
    word: [i16; 32],
    /// Factor of a tile in the word across, and that word's worth without it.
    both: [i16; 32],
    across: [i16; 32],
    crossed: [i16; 32],
    fits: [i16; 32],
}

impl Default for Squares {
    #[inline(always)]
    fn default() -> Self {
        Self {
            position: [0; 32],
            before: [0; 32],
            letter: [0; 32],
            word: [0; 32],
            both: [0; 32],
            across: [0; 32],
            crossed: [0; 32],
            fits: [0; 32],
        }
    }
}

impl Squares {
    #[cfg(target_arch = "x86_64")]
    #[inline]
    #[target_feature(enable = "avx2,popcnt,bmi1,bmi2")]
    fn quickly(strip: &Strip, factors: &Factors, letters: u32, set: u32) -> Self {
        let mut s = Self::default();
        // SAFETY: all loads and stores are of whole arrays.
        let load = |a: &[u8; 16]| unsafe { _mm_loadu_si128(a.as_ptr().cast()) };
        let store = |to: &mut [i16; 32], words: __m256i| unsafe { _mm256_storeu_si256(to.as_mut_ptr().cast(), words) };
        // The set's positions in order, four bits each, then as bytes with
        // the high bit where there are no more.
        let chosen = _pdep_u64(u64::from(set), 0x1111_1111_1111_1111) * 15;
        let packed = _mm_cvtsi64_si128(_pext_u64(0xfedc_ba98_7654_3210, chosen) as i64);
        let low = _mm_set1_epi8(15);
        let each = _mm_setr_epi8(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15);
        let order = _mm_unpacklo_epi8(_mm_and_si128(packed, low), _mm_and_si128(_mm_srli_epi16(packed, 4), low));
        let order = _mm_or_si128(order, _mm_cmpgt_epi8(each, _mm_set1_epi8(set.count_ones() as i8 - 1)));
        let pick = |bytes: __m128i| _mm256_cvtepu8_epi16(_mm_shuffle_epi8(bytes, order));
        let flags = |bytes: __m128i| _mm256_cvtepi8_epi16(_mm_shuffle_epi8(bytes, order));
        let crossed = load(&strip.crossed);
        let word = pick(load(&factors.word));
        store(&mut s.position, pick(each));
        store(&mut s.before, pick(load(&strip.before)));
        store(&mut s.letter, pick(load(&factors.letter)));
        store(&mut s.word, word);
        store(&mut s.both, pick(_mm_and_si128(load(&factors.both), crossed)));
        store(&mut s.across, _mm256_mullo_epi16(word, pick(load(&strip.across))));
        store(&mut s.crossed, flags(crossed));
        let none = |masks: &[u32]| {
            assert!(masks.len() == 8);
            // SAFETY: eight words of 32 bits.
            let masks = unsafe { _mm256_loadu_si256(masks.as_ptr().cast()) };
            _mm256_cmpeq_epi32(_mm256_and_si256(masks, _mm256_set1_epi32(letters as i32)), _mm256_setzero_si256())
        };
        let none = _mm256_packs_epi32(none(&strip.masks[..8]), none(&strip.masks[8..]));
        let none = _mm256_permute4x64_epi64(none, 0b11_01_10_00);
        let none = _mm_packs_epi16(_mm256_castsi256_si128(none), _mm256_extracti128_si256(none, 1));
        store(&mut s.fits, flags(_mm_xor_si128(none, _mm_set1_epi8(-1))));
        s
    }

    #[inline(always)]
    fn of<const FAST: bool>(strip: &Strip, factors: &Factors, letters: u32, set: u32) -> Self {
        #[cfg(target_arch = "x86_64")]
        if FAST {
            // SAFETY: `FAST` comes from `fast`, which saw these features.
            return unsafe { Self::quickly(strip, factors, letters, set) };
        }
        let mut s = Self::default();
        let (mut left, mut n) = (set, 0);
        while left != 0 {
            let p = left.trailing_zeros() as usize;
            left &= left - 1;
            let crossed = strip.crossed[p] != 0;
            s.position[n] = p as i16;
            s.before[n] = i16::from(strip.before[p]);
            s.letter[n] = i16::from(factors.letter[p]);
            s.word[n] = i16::from(factors.word[p]);
            s.both[n] = if crossed { i16::from(factors.both[p]) } else { 0 };
            s.across[n] = i16::from(factors.word[p]) * i16::from(strip.across[p]);
            s.crossed[n] = -i16::from(crossed);
            s.fits[n] = -i16::from(strip.masks[p] & letters != 0);
            n += 1;
        }
        s
    }
}

/// The lowest `n` of the squares in a set.
#[inline(always)]
fn lowest<const FAST: bool>(set: u32, n: u32) -> u32 {
    #[cfg(target_arch = "x86_64")]
    if FAST {
        // SAFETY: `FAST` comes from `fast`, which saw BMI2.
        return unsafe { _pdep_u32((1 << n) - 1, set) };
    }
    let mut left = set;
    for _ in 0..n {
        left &= left.wrapping_sub(1);
    }
    set & !left
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,popcnt,bmi1,bmi2")]
fn quick_runs(strip: &Strip, factors: &Factors, hand: &Hand, first: usize, last: usize) -> [i16; 8] {
    runs::<true>(strip, factors, hand, first, last)
}

#[inline(always)]
fn any_runs<const FAST: bool>(strip: &Strip, factors: &Factors, hand: &Hand, first: usize, last: usize) -> [i16; 8] {
    #[cfg(target_arch = "x86_64")]
    if FAST {
        // SAFETY: `FAST` comes from `fast`, which saw these features.
        return unsafe { quick_runs(strip, factors, hand, first, last) };
    }
    runs::<false>(strip, factors, hand, first, last)
}

/// The most that a play of 1, 2, ... tiles on a strip scores, if its word
/// takes in or meets one of the positions from `first` to `last`.
#[inline(always)]
fn runs<const FAST: bool>(strip: &Strip, factors: &Factors, hand: &Hand, first: usize, last: usize) -> [i16; 8] {
    // A play fills free squares that follow one another. Only so many on
    // either side can be of one that matters, and one more to end the word.
    let most = hand.count as u32 + 1;
    let below = strip.free & ((1 << first) - 1);
    let below = below & !lowest::<FAST>(below, below.count_ones().saturating_sub(most));
    let above = lowest::<FAST>((strip.free | 1 << 15) & !((2 << last) - 1), most);
    let within = strip.free & ((2 << last) - (1 << first));
    let s = Squares::of::<FAST>(strip, factors, hand.all, below | within | above);
    let (first, last) = (first as i16, last as i16);
    // By first square: the one before it, and the worth of what precedes.
    let (mut from, mut before) = ([-1i16; 16], [0i16; 16]);
    from[1..].copy_from_slice(&s.position[..15]);
    before[1..].copy_from_slice(&s.before[..15]);
    let [v1, v2, v3] = hand.three();
    #[cfg(target_arch = "x86_64")]
    if FAST {
        // SAFETY: `FAST` comes from `fast`, which saw AVX2.
        return unsafe { widely(&s, &from, &before, hand, first, last) };
    }
    let mut times = [1i16; 16];
    let mut across = [0i16; 16];
    // The largest factors in the word and across it: first, second, others.
    let (mut l1, mut l2, mut l3) = ([0i16; 16], [0i16; 16], [0i16; 16]);
    let (mut x1, mut x2, mut x3) = ([0i16; 16], [0i16; 16], [0i16; 16]);
    let mut fits = [-1i16; 16];
    let mut crossed = [0i16; 16];
    let mut out = [LEAST; 8];
    for j in 1..=hand.count {
        let tiles = hand.tops[j] as i16;
        let more = j as i16;
        let mut best = LEAST;
        for i in 0..16 {
            let e = i + j - 1;
            times[i] = times[i].wrapping_mul(s.word[e]);
            across[i] = across[i].wrapping_add(s.across[e]);
            let l = s.letter[e];
            let (a, l) = (l1[i].max(l), l1[i].min(l));
            let (b, l) = (l2[i].max(l), l2[i].min(l));
            (l1[i], l2[i], l3[i]) = (a, b, l3[i].wrapping_add(l));
            let x = s.both[e];
            let (c, x) = (x1[i].max(x), x1[i].min(x));
            let (d, x) = (x2[i].max(x), x2[i].min(x));
            (x1[i], x2[i], x3[i]) = (c, d, x3[i].wrapping_add(x));
            fits[i] &= s.fits[e];
            crossed[i] |= s.crossed[e];
            let to = s.position[e + 1];
            let there = to.wrapping_sub(from[i]).wrapping_sub(more + 1);
            let word = s.before[e + 1]
                .wrapping_sub(before[i])
                .wrapping_add(tiles)
                .wrapping_add(l1[i].wrapping_mul(v1))
                .wrapping_add(l2[i].wrapping_mul(v2))
                .wrapping_add(l3[i].wrapping_mul(v3))
                .wrapping_mul(times[i]);
            let beside = across[i]
                .wrapping_add(x1[i].wrapping_mul(v1))
                .wrapping_add(x2[i].wrapping_mul(v2))
                .wrapping_add(x3[i].wrapping_mul(v3));
            let alone = there + more <= 1;
            let score = if alone { beside } else { word.wrapping_add(beside) };
            let there_is = (fits[i] != 0) & ((there > 0) | (crossed[i] != 0)) & (from[i] < last) & (to > first);
            best = best.max(if there_is { score } else { LEAST });
        }
        out[j] = best;
    }
    out
}

/// The loop of `runs`, sixteen at a time.
#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2,popcnt,bmi1,bmi2")]
fn widely(s: &Squares, from: &[i16; 16], before: &[i16; 16], hand: &Hand, first: i16, last: i16) -> [i16; 8] {
    let at = |a: &[i16; 32], k: usize| {
        assert!(k <= 16);
        // SAFETY: sixteen elements from there are inside.
        unsafe { _mm256_loadu_si256(a.as_ptr().add(k).cast()) }
    };
    // SAFETY: whole arrays.
    let load = |a: &[i16; 16]| unsafe { _mm256_loadu_si256(a.as_ptr().cast()) };
    let all = |x: i16| _mm256_set1_epi16(x);
    let add = |a: __m256i, b: __m256i| _mm256_add_epi16(a, b);
    let sub = |a: __m256i, b: __m256i| _mm256_sub_epi16(a, b);
    let times = |a: __m256i, b: __m256i| _mm256_mullo_epi16(a, b);
    let more = |a: __m256i, b: __m256i| _mm256_cmpgt_epi16(a, b);
    let both = |a: __m256i, b: __m256i| _mm256_and_si256(a, b);
    let order = |a: __m256i, b: __m256i| (_mm256_max_epi16(a, b), _mm256_min_epi16(a, b));
    let mut out = [LEAST; 8];
    let (from, before) = (load(from), load(before));
    let [v1, v2, v3] = hand.three();
    let (v1, v2, v3) = (all(v1), all(v2), all(v3));
    let zero = _mm256_setzero_si256();
    let (mut product, mut across, mut crossed) = (all(1), zero, zero);
    let (mut l1, mut l2, mut l3, mut x1, mut x2, mut x3) = (zero, zero, zero, zero, zero, zero);
    // The word begins before the last square that matters.
    let mut fits = more(all(last), from);
    for j in 1..=hand.count.min(7) {
        let k = j - 1;
        product = times(product, at(&s.word, k));
        across = add(across, at(&s.across, k));
        let (a, l) = order(l1, at(&s.letter, k));
        let (b, l) = order(l2, l);
        (l1, l2, l3) = (a, b, add(l3, l));
        let (a, x) = order(x1, at(&s.both, k));
        let (b, x) = order(x2, x);
        (x1, x2, x3) = (a, b, add(x3, x));
        fits = both(fits, at(&s.fits, k));
        crossed = _mm256_or_si256(crossed, at(&s.crossed, k));
        let to = at(&s.position, j);
        let there = more(sub(to, from), all(j as i16 + 1));
        let tiles = add(times(l1, v1), add(times(l2, v2), times(l3, v3)));
        let word = times(add(sub(at(&s.before, j), before), add(all(hand.tops[j] as i16), tiles)), product);
        // One tile that meets none on this lane makes no word here.
        let word = if j > 1 { word } else { both(word, there) };
        let beside = add(across, add(times(x1, v1), add(times(x2, v2), times(x3, v3))));
        let meets = both(_mm256_or_si256(there, crossed), more(to, all(first)));
        let score = _mm256_blendv_epi8(all(LEAST), add(word, beside), both(fits, meets));
        // The largest, as the smallest distance from the top.
        let half = _mm_max_epi16(_mm256_castsi256_si128(score), _mm256_extracti128_si256(score, 1));
        let least = _mm_minpos_epu16(_mm_sub_epi16(_mm_set1_epi16(i16::MAX), half));
        out[j] = (i32::from(i16::MAX) - (_mm_cvtsi128_si32(least) & 0xffff)) as i16;
    }
    out
}

#[cfg(test)]
mod tests {
    use super::super::rows::Rows;
    use super::super::tiles::Pool;
    use super::super::walk::walk;
    use super::*;
    use crate::movegen::{Action, Kwg, generate};
    use crate::player::Rng;

    /// Random positions and moves: both ways to count agree, a lane without
    /// a bound has no new play, and no new play scores more than its bound.
    #[test]
    #[ignore = "requires CRAB_KWG"]
    fn bounds_hold_for_every_changed_lane() {
        let kwg = Kwg::from_bytes(&std::fs::read(std::env::var("CRAB_KWG").unwrap()).unwrap()).unwrap();
        let pool = Pool::new(&std::array::from_fn(|i| crate::referee::DISTRIBUTION[i].min(1)));
        let mut rng = Rng::new(11);
        let mut pick = |n: usize| (rng.next() % n as u64) as usize;
        let (mut strips, mut bounds, mut plain) = (Strips::default(), Bounds::default(), Bounds::default());
        let mut seen = 0;
        for _ in 0..60 {
            let mut plate = Plate::new(&kwg, &pool, [0; 225], None);
            for _ in 0..12 {
                let mut rack = [0; 27];
                for _ in 0..7 {
                    rack[pick(27)] = 1;
                }
                let rows = generate(&kwg, &plate.tiles, &[rack], 0);
                let Action::Place(slots) = rows[pick(rows.len())].action else { continue };
                let play = Play::of(&slots);
                let mut left = [0; 27];
                for _ in 0..1 + pick(6) {
                    left[pick(27)] = 1;
                }
                let tiles = pool.tiles(&left).bits;
                let hand = Hand::new(&pool, tiles);
                let all = |plate: &Plate| {
                    std::array::from_fn::<_, 30, _>(|lane| {
                        let mut rows = Rows::default();
                        walk(plate.kwg.fan(), &pool, plate.cells(lane / 15), lane, tiles, &mut rows);
                        rows
                    })
                };
                plate.settle();
                let before = all(&plate);
                strips.read(&plate);
                strips.after(play, &hand, &mut bounds);
                after::<false>(&strips, play, &hand, &mut plain);
                assert_eq!((bounds.count, bounds.lanes), (plain.count, plain.lanes));
                assert_eq!(bounds.most[..bounds.count], plain.most[..plain.count]);
                let mark = plate.push(play);
                plate.settle();
                let (lanes, changed) = plate.since(&mark);
                for (lane, (now_, old)) in all(&plate).iter().zip(&before).enumerate() {
                    let loose = bounds.each().find(|b| b.0 == lane).map_or([LEAST; 8], |b| *b.1);
                    let tight = if lanes >> lane & 1 != 0 { now(&plate, lane, changed[lane], &hand) } else { [LEAST; 8] };
                    for i in 0..now_.len() {
                        let (made, score) = (now_.play()[i], now_.score()[i]);
                        if (0..old.len()).any(|k| old.play()[k] == made && old.score()[k] == score) {
                            continue;
                        }
                        let j = now_.need()[i].count_ones() as usize;
                        assert!(score <= loose[j] && score <= tight[j], "lane {lane}, {j} tiles, {score}: {loose:?} {tight:?}");
                        seen += 1;
                    }
                }
            }
        }
        assert!(seen > 1_000, "{seen}");
    }
}
