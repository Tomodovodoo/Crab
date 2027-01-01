//! Best action by looking words up instead of walking the GADDAG.
//!
//! A placement is a lane, a first empty square and a tile count: it fills
//! that many consecutive empty squares, and the main word is those squares
//! plus every tile they touch along the lane. For each such window the
//! search takes the sub-multisets of the rack of that size, bounds each one's
//! equity with its own tile values and its own leave, and only then asks the
//! map whether any word is spelled by exactly those tiles plus the tiles in
//! the window. Words that exist are checked against the board and scored.
//!
//! `WordMap` keys every word by a sum of one random number per letter. The
//! sum is the same for every anagram, and the key of a hand and the tiles
//! already on the board is the sum of their keys. Two letter sets could share
//! a key, so a word only counts once its tiles match the hand's.
use super::{
    ACCEPT, ARC, Action, END, Kwg, Prepared,
    best::{Best, Subsets},
    tiles_left,
};
use crate::{Rack, lanes::LaneSet};
use std::sync::{Arc, Weak};

mod book;
mod hands;
mod lane;
mod positions;
mod replies;
mod search;
mod stems;
mod vector;
pub(crate) use book::{Book, Text};
use hands::RackHands;
use positions::Positions;
pub(crate) use replies::{CommonReplies, Replies};
use stems::Stems;

pub struct WordMap {
    positions: Arc<Positions>,
    stems: Stems,
    /// Key of each machine letter.
    codes: [u64; 32],
    /// One bit per hash of a word's key. It rejects most other keys without
    /// touching the larger tables.
    present: Vec<u64>,
    /// Open addressing: 36 key bits, 22 bits of offset into `letters`, and
    /// the number of words with this key in the low 6. Zero is free.
    slots: Vec<u64>,
    shift: u32,
    /// Words grouped by key, each as machine letters 1..=26.
    letters: Vec<u8>,
    /// For a key missing one letter of some word, the letters that complete
    /// it. Slots are shared, so a mask can also name letters that do not.
    blank: Vec<u32>,
    words: usize,
}

const PRESENT_BITS: u32 = 20;
const PRESENT: usize = 1 << (PRESENT_BITS - 6);
const BLANK_BITS: u32 = 20;
const TAIL: u32 = 28;

impl WordMap {
    /// Every word in the lexicon: the GADDAG paths that spell a whole word
    /// backwards, as `Kwg::contains_word` reads them.
    pub fn new(kwg: &Kwg) -> Self {
        let mut spans: Vec<(u32, u8)> = Vec::new();
        let mut text: Vec<u8> = Vec::new();
        fn visit(kwg: &Kwg, mut i: usize, word: &mut Vec<u8>, spans: &mut Vec<(u32, u8)>, text: &mut Vec<u8>) {
            loop {
                let n = kwg.nodes[i];
                let letter = (n >> 24) as u8;
                // Separator arcs lead to partial words; skip them.
                if letter != 0 {
                    word.push(letter);
                    if n & ACCEPT != 0 {
                        spans.push((text.len() as u32, word.len() as u8));
                        text.extend(word.iter().rev());
                    }
                    if word.len() < 15 && n & ARC != 0 {
                        visit(kwg, (n & ARC) as usize, word, spans, text);
                    }
                    word.pop();
                }
                if n & END != 0 {
                    return;
                }
                i += 1;
            }
        }
        let root = (kwg.nodes[1] & ARC) as usize;
        if root != 0 {
            visit(kwg, root, &mut Vec::new(), &mut spans, &mut text);
        }
        assert!(text.len() < 1 << 22, "lexicon exceeds the word map's offsets");
        // Redraw the letters' numbers until the stored part of every key names
        // one letter set.
        let mut draws = crate::player::Rng::new(0x6a09e667f3bcc908);
        for _ in 0..64 {
            let mut codes = [0; 32];
            for code in &mut codes[1..=26] {
                *code = draws.below(usize::MAX) as u64;
            }
            if let Some(map) = Self::keyed(codes, &spans, &text) {
                return map;
            }
        }
        panic!("no distinct word keys");
    }

    fn keyed(codes: [u64; 32], spans: &[(u32, u8)], text: &[u8]) -> Option<Self> {
        let word = |start: u32, len: u8| &text[start as usize..start as usize + usize::from(len)];
        let key = |word: &[u8]| word.iter().fold(0u64, |key, &c| key.wrapping_add(codes[usize::from(c)]));
        let mut found: Vec<(u64, u32, u8)> =
            spans.iter().map(|&(start, len)| (key(word(start, len)), start, len)).collect();
        found.sort_unstable();
        let sorted = |&(_, start, len): &(u64, u32, u8)| {
            let mut letters = word(start, len).to_vec();
            letters.sort_unstable();
            letters
        };
        let classes: Vec<_> = found.chunk_by(|a, b| a.0 == b.0).collect();
        if classes.iter().any(|class| class[1..].iter().any(|w| sorted(w) != sorted(&class[0]))) {
            return None;
        }
        let mut tags: Vec<u64> = classes.iter().map(|class| class[0].0 << TAIL).collect();
        tags.sort_unstable();
        if tags.windows(2).any(|pair| pair[0] == pair[1]) {
            return None;
        }
        let bits = (classes.len() * 5 / 4).next_power_of_two().trailing_zeros().max(4);
        let mut map = Self {
            stems: Stems::new(&found, text),
            positions: Arc::new(Positions::new(&found, text)),
            codes,
            present: vec![0; PRESENT],
            slots: vec![0; 1 << bits],
            shift: 64 - bits,
            letters: Vec::with_capacity(text.len()),
            blank: vec![0; 1 << BLANK_BITS],
            words: found.len(),
        };
        for class in classes {
            let (key, start, len) = class[0];
            let bit = key >> (64 - PRESENT_BITS);
            map.present[(bit >> 6) as usize] |= 1 << (bit & 63);
            let mut at = (key >> map.shift) as usize;
            while map.slots[at] != 0 {
                at = (at + 1) & (map.slots.len() - 1);
            }
            assert!(class.len() < 64);
            map.slots[at] = key << TAIL | (map.letters.len() as u64) << 6 | class.len() as u64;
            for &letter in word(start, len) {
                let short = key.wrapping_sub(codes[usize::from(letter)]);
                map.blank[(short >> (64 - BLANK_BITS)) as usize] |= 1 << letter;
            }
            for &(_, start, len) in class {
                map.letters.extend_from_slice(word(start, len));
            }
        }
        Some(map)
    }

    /// Puts this dictionary's masks beside `klv`'s leaves, once.
    #[inline]
    fn join(&self, klv: &crate::klv::Klv) {
        klv.join(|| self.positions.clone(), self.id(), |place| self.stems.at(place));
    }

    /// Names this map while it lives.
    fn id(&self) -> usize {
        Arc::as_ptr(&self.positions) as usize
    }

    pub fn words(&self) -> usize {
        self.words
    }

    #[inline(always)]
    fn code(&self, letter: u8) -> u64 {
        self.codes[usize::from(letter & 31)]
    }

    /// A superset of the letters that turn `key` into the key of a word.
    #[inline(always)]
    fn completions(&self, key: u64) -> u32 {
        self.blank[(key >> (64 - BLANK_BITS)) as usize]
    }

    /// Number of seven-letter NWL words an entire rack can spell before board
    /// constraints. Unordered blank substitutions count each word once.
    pub fn seven_letter_words(&self, rack: &Rack) -> usize {
        if rack.iter().map(|&v| usize::from(v)).sum::<usize>() != 7 {
            return 0;
        }
        let count = |wild: &[usize]| {
            let mut counts = *rack;
            counts[26] = 0;
            wild.iter().for_each(|&letter| counts[letter] += 1);
            let key = counts.iter().zip(&self.codes[1..])
                .fold(0u64, |key, (&n, code)| key.wrapping_add(code.wrapping_mul(u64::from(n))));
            let (start, words) = self.find(key).unwrap_or((0, 0));
            self.words_at(start, words, 7).chunks_exact(7).filter(|word| {
                let mut left = counts;
                word.iter().all(|&c| {
                    let n = &mut left[usize::from(c) - 1];
                    *n = n.wrapping_sub(1);
                    *n != u8::MAX
                })
            }).count()
        };
        match rack[26] {
            0 => count(&[]),
            1 => (0..26).map(|a| count(&[a])).sum(),
            2 => (0..26).flat_map(|a| (a..26).map(move |b| [a, b])).map(|pair| count(&pair)).sum(),
            _ => 0,
        }
    }

    /// Whether a word may have this key. Few other keys pass.
    #[inline(always)]
    fn may_hold(&self, key: u64) -> bool {
        let bit = key >> (64 - PRESENT_BITS);
        self.present[(bit >> 6) as usize & (PRESENT - 1)] >> (bit & 63) & 1 != 0
    }

    /// Offset and number of the words with this key. A foreign key can find
    /// another set's words, so callers check the letters.
    #[inline(always)]
    fn find(&self, key: u64) -> Option<(u32, u32)> {
        let mask = self.slots.len() - 1;
        let mut at = (key >> self.shift) as usize;
        loop {
            let slot = self.slots[at & mask];
            if slot == 0 {
                return None;
            }
            if (slot ^ key << TAIL) >> TAIL == 0 {
                return Some(((slot >> 6) as u32 & ((1 << 22) - 1), (slot & 63) as u32));
            }
            at += 1;
        }
    }

    /// `count` words of `len` letters from `start` on, end to end.
    #[inline(always)]
    fn words_at(&self, start: u32, count: u32, len: usize) -> &[u8] {
        self.letters.get(start as usize..start as usize + count as usize * len).unwrap_or(&[])
    }

    /// Asks for the memory `may_hold`, `find` and `words_at` will read.
    #[inline(always)]
    fn fetch_bit(&self, key: u64) {
        fetch(&self.present, (key >> (64 - PRESENT_BITS + 6)) as usize);
    }
    #[inline(always)]
    fn fetch_slot(&self, key: u64) {
        fetch(&self.slots, (key >> self.shift) as usize);
    }
    #[inline(always)]
    fn fetch_words(&self, start: u32) {
        fetch(&self.letters, start as usize);
    }
}

/// Asks the processor to load an entry that is read soon.
#[inline(always)]
fn fetch<T>(table: &[T], at: usize) {
    #[cfg(target_arch = "x86_64")]
    // SAFETY: a prefetch reads nothing, whatever its address.
    unsafe {
        use std::arch::x86_64::{_MM_HINT_T0, _mm_prefetch};
        _mm_prefetch::<_MM_HINT_T0>(table.as_ptr().wrapping_add(at).cast());
    }
    #[cfg(not(target_arch = "x86_64"))]
    let _ = (table, at);
}

fn square(v: bool, lane: usize, i: usize) -> usize {
    if v { i * 15 + lane } else { lane * 15 + i }
}

trait Winners {
    fn threshold(&self) -> f32;
    fn offer(&mut self, action: Action, score: i32, equity: f32);
}
impl Winners for Best {
    fn threshold(&self) -> f32 {
        self.equity
    }
    fn offer(&mut self, action: Action, score: i32, equity: f32) {
        Best::offer(self, action, score, equity);
    }
}

/// The k best moves, kept in order while they are few. A longer list is put
/// in order once, at its end: two blanks have over ten thousand moves.
struct Ranked {
    k: usize,
    rows: Vec<Best>,
}

impl Ranked {
    const FEW: usize = 256;

    fn done(mut self) -> Vec<Best> {
        if self.k > Self::FEW {
            self.rows.sort_unstable_by(|a, b| b.equity.total_cmp(&a.equity).then_with(|| a.action.cmp(&b.action)));
            self.rows.dedup_by(|a, b| a.action == b.action && a.equity == b.equity);
            self.rows.truncate(self.k);
        }
        self.rows
    }
}

impl Winners for Ranked {
    fn threshold(&self) -> f32 {
        if self.k <= Self::FEW && self.rows.len() == self.k {
            self.rows[self.k - 1].equity
        } else {
            f32::NEG_INFINITY
        }
    }

    fn offer(&mut self, action: Action, score: i32, equity: f32) {
        if self.k > Self::FEW {
            self.rows.push(Best { action, score, equity });
            return;
        }
        if equity < self.threshold() {
            return;
        }
        let pos = self.rows.partition_point(|old| {
            old.equity
                .total_cmp(&equity)
                .then_with(|| action.cmp(&old.action))
                .is_gt()
        });
        if pos == self.k || self.rows.get(pos).is_some_and(|old| old.action == action) {
            return;
        }
        if self.rows.len() == self.k {
            self.rows.pop();
        }
        self.rows.insert(
            pos,
            Best {
                action,
                score,
                equity,
            },
        );
    }
}

/// The best action by static equity, with the value of the tiles it plays and
/// leaves in the bag. Equal to `best::exhaustive` on every input.
pub fn best(
    prepared: &Prepared<'_>,
    map: &WordMap,
    rack: &Rack,
    bag: usize,
    term: impl Fn(&Rack) -> f32,
) -> Best {
    let subsets = Subsets::new(rack, term);
    let winner = subsets.nonplacement(bag);
    search(prepared, map, &subsets, tiles_left::by_played(bag), winner)
}

/// `best` with the leaves static equity counts at this bag.
pub fn best_klv(prepared: &Prepared<'_>, rack: &Rack, bag: usize, klv: &crate::klv::Klv) -> Best {
    prepared.kwg.word_map().join(klv);
    let subsets = Subsets::klv(rack, klv.statics(bag));
    search(
        prepared,
        prepared.kwg.word_map(),
        &subsets,
        tiles_left::by_played(bag),
        subsets.nonplacement(bag),
    )
}

/// The best pass or exchange by KLV leaves.
pub(crate) fn nonplacement(klv: &crate::klv::Klv, rack: &Rack, bag: usize) -> Best {
    Subsets::klv(rack, klv.statics(bag)).nonplacement(bag)
}

/// `best` with an empty bag, where the other rack holds `theirs` points. The
/// term is that of `player::leave_term` with the other rack known.
pub fn best_last(prepared: &Prepared<'_>, rack: &Rack, theirs: i32) -> Best {
    let subsets = Subsets::last(rack, theirs);
    search(prepared, prepared.kwg.word_map(), &subsets, [0.; 8], subsets.pass())
}

/// A rack ready to be searched on any board, and on some of its lanes only.
/// Getting one ready costs some ten thousand cycles, most of them waits for
/// memory. It takes 10 KB, so keep it where it is and put the next rack there.
pub(crate) struct Held {
    subsets: Subsets,
    hands: RackHands,
}

impl Default for Held {
    fn default() -> Self {
        Self { subsets: Subsets::plain(&[0; 27]), hands: RackHands::default() }
    }
}

impl Held {
    fn hold(&mut self, kwg: &Kwg, subsets: Subsets) {
        self.subsets = subsets;
        fill(&mut self.hands, kwg.word_map(), &self.subsets, 1..=self.subsets.n);
    }

    /// Holds `rack` for a board with this many tiles in the bag, or as many
    /// as share its leaves.
    pub(crate) fn klv(&mut self, kwg: &Kwg, klv: &crate::klv::Klv, rack: &Rack, bag: usize) {
        kwg.word_map().join(klv);
        self.hold(kwg, Subsets::klv(rack, klv.statics(bag)));
    }

    /// Holds `rack` for an empty bag, as `best_last` counts, but that going
    /// out is worth nothing: `best_in` takes that among the values of
    /// placing, so that one rack serves against every other.
    pub(crate) fn last(&mut self, kwg: &Kwg, rack: &Rack) {
        self.hold(kwg, Subsets::last(rack, 0));
    }

    /// The better of `start` and any placement on the lanes in `mask`, by
    /// equity and then the smallest action, where placing t tiles is worth
    /// `placed[t]`. `start` need not be a move of this rack: a play known to
    /// be legal, or a bar to beat, saves most of the work. Of each lane only
    /// placements on one of its squares in `only` are looked at (bit i is the
    /// lane's square i, `u32::MAX` all placements).
    pub(crate) fn best_in(&self, prepared: &Prepared<'_>, placed: &[f32; 8], start: Best, mask: u32, only: &[u32; 30]) -> Best {
        let map = prepared.kwg.word_map();
        debug_assert_eq!(self.hands.lexicon, map.id());
        SCRATCH.with_borrow_mut(|scratch| {
            scratch.select_map(map);
            let Scratch { lanes, queue, pending, .. } = scratch;
            scan(&prepared.cells, map, &self.hands, placed, lanes, queue, pending, start, mask, &NO_ROOF, Some(only))
        })
    }
}

/// Exact highest equity under a nonnegative placement penalty, with the same
/// constant penalty for all nonplacements. Unpenalized bounds still
/// upper-bound every placement that has yet to reach the readout.
pub fn best_penalized_klv(
    prepared: &Prepared<'_>, rack: &Rack, bag: usize, klv: &crate::klv::Klv,
    nonplacement_penalty: f32, placement_penalty: impl Fn(Action) -> f32,
) -> Best {
    prepared.kwg.word_map().join(klv);
    let subsets = Subsets::klv(rack, klv.statics(bag));
    penalized(prepared, &subsets, bag, subsets.nonplacement(bag), nonplacement_penalty, placement_penalty)
}

fn penalized(
    prepared: &Prepared<'_>, subsets: &Subsets, bag: usize, mut winner: Best,
    nonplacement_penalty: f32, placement_penalty: impl Fn(Action) -> f32,
) -> Best {
    struct Penalized<F> { winner: Best, penalty: F }
    impl<F: Fn(Action) -> f32> Winners for Penalized<F> {
        fn threshold(&self) -> f32 { self.winner.equity }
        fn offer(&mut self, action: Action, score: i32, equity: f32) {
            if equity >= self.winner.equity {
                let cost = (self.penalty)(action);
                assert!(cost.is_finite() && cost >= 0.);
                self.winner.offer(action, score, equity - cost);
            }
        }
    }
    assert!(nonplacement_penalty.is_finite() && nonplacement_penalty >= 0.);
    winner.equity -= nonplacement_penalty;
    search(prepared, prepared.kwg.word_map(), subsets, tiles_left::by_played(bag),
        Penalized { winner, penalty: placement_penalty }).winner
}

/// Frozen public square credits in quarter points. Pass and exchange have zero
/// credit. Applying a constant offset lets all existing static bounds prune.
pub(crate) struct SquareCredits {
    quarters: [i8; 225],
    ceiling: i16,
    active: bool,
}

impl SquareCredits {
    fn new(quarters: [i8; 225]) -> Self {
        let mut sorted = quarters;
        sorted.sort_unstable_by(|a, b| b.cmp(a));
        let ceiling = sorted[..7].iter().map(|&v| i16::from(v.max(0))).sum();
        Self { active: quarters.iter().any(|&v| v != 0), quarters, ceiling }
    }

    fn penalty(&self, action: Action) -> f32 {
        let mut cost = self.ceiling;
        if let Action::Place(slots) = action {
            for slot in slots.into_iter().take_while(|&s| s != 0) {
                cost -= i16::from(self.quarters[usize::from(slot >> 6) - 1]);
            }
        }
        f32::from(cost) * 0.25
    }
}

/// One immutable snapshot per root. Each reply selects a plane from its own
/// current public score. Both seats must be allowed to observe all inputs
/// used to construct the snapshot.
pub struct ReplyMap {
    planes: [SquareCredits; 3],
    neutral_margin: u16,
    minimum_bag: usize,
}

impl ReplyMap {
    pub fn new(behind_level_ahead: [[i8; 225]; 3], neutral_margin: u16, minimum_bag: usize) -> Self {
        Self { planes: behind_level_ahead.map(SquareCredits::new), neutral_margin, minimum_bag }
    }

    pub(crate) fn at(&self, mover_margin: i32, bag: usize) -> Option<&SquareCredits> {
        let band = i32::from(self.neutral_margin);
        let plane = &self.planes[if mover_margin < -band { 0 } else if mover_margin > band { 2 } else { 1 }];
        (bag != 0 && bag >= self.minimum_bag && plane.active).then_some(plane)
    }
}

/// Highest-scoring legal placement using the complete rack. Only windows
/// with the required number of empty squares can play out.
pub fn best_out(prepared: &Prepared<'_>, map: &WordMap, rack: &Rack) -> Option<(Action, i32)> {
    let subsets = Subsets::plain(rack);
    if subsets.n == 0 {
        return None;
    }
    let nothing = Best { action: Action::Pass, score: 0, equity: f32::NEG_INFINITY };
    let best = SCRATCH.with_borrow_mut(|scratch| {
        scratch.select_map(map);
        let Scratch { lanes, rack, queue, pending, .. } = scratch;
        fill(rack, map, &subsets, subsets.n..=subsets.n);
        scan(&prepared.cells, map, rack, &[0.; 8], lanes, queue, pending, nothing, LaneSet::ALL.0, &NO_ROOF, None)
    });
    matches!(best.action, Action::Place(_)).then_some((best.action, best.score))
}

/// Up to k unique canonical moves ordered by descending static equity then ascending action.
pub fn top_k(
    prepared: &Prepared<'_>,
    map: &WordMap,
    rack: &Rack,
    bag: usize,
    term: impl Fn(&Rack) -> f32,
    k: usize,
) -> Vec<Best> {
    crate::profile_scope!(Movegen);
    ranked(prepared, map, &Subsets::new(rack, term), bag, k)
}

/// `top_k` with the leaves static equity counts at this bag.
pub fn top_k_klv(prepared: &Prepared<'_>, rack: &Rack, bag: usize, klv: &crate::klv::Klv, k: usize) -> Vec<Best> {
    crate::profile_scope!(Movegen);
    prepared.kwg.word_map().join(klv);
    ranked(prepared, prepared.kwg.word_map(), &Subsets::klv(rack, klv.statics(bag)), bag, k)
}

fn ranked(prepared: &Prepared<'_>, map: &WordMap, subsets: &Subsets, bag: usize, k: usize) -> Vec<Best> {
    if k == 0 {
        return Vec::new();
    }
    // A first play is worth the same across and down. Only across is listed,
    // as people and other engines write it.
    let opening = prepared.cells[0].iter().all(|c| c.tile == 0);
    let mut ranked = Ranked {
        k: if opening { usize::MAX } else { k },
        rows: vec![subsets.pass()],
    };
    subsets.exchanges(bag, |action, equity| ranked.offer(action, 0, equity));
    let mut rows = search(prepared, map, subsets, tiles_left::by_played(bag), ranked).done();
    if opening {
        rows.retain(|r| !first_play_down(r.action));
        rows.truncate(k);
    }
    rows
}

/// Whether a play on an empty board goes down.
pub(crate) fn first_play_down(action: Action) -> bool {
    matches!(action, Action::Place(s) if s[1] != 0 && (s[1] >> 6) - (s[0] >> 6) == 15)
}

fn search<W: Winners>(prepared: &Prepared<'_>, map: &WordMap, subsets: &Subsets, placed: [f32; 8], best: W) -> W {
    if subsets.n == 0 {
        return best;
    }
    SCRATCH.with_borrow_mut(|scratch| {
        scratch.select_map(map);
        let Scratch { lanes, rack, queue, pending, .. } = scratch;
        fill(rack, map, subsets, 1..=subsets.n);
        scan(&prepared.cells, map, rack, &placed, lanes, queue, pending, best, LaneSet::ALL.0, &NO_ROOF, None)
    })
}

/// Whether this machine runs the build for AVX2 and BMI2. `CRAB_PORTABLE=1`
/// turns it off, to compare the two: they run the same code.
#[cfg(target_arch = "x86_64")]
pub(crate) fn wide() -> bool {
    static WIDE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *WIDE.get_or_init(|| {
        std::env::var_os("CRAB_PORTABLE").is_none()
            && is_x86_feature_detected!("avx2")
            && is_x86_feature_detected!("bmi1")
            && is_x86_feature_detected!("bmi2")
            && is_x86_feature_detected!("lzcnt")
            && is_x86_feature_detected!("popcnt")
    })
}

/// The rack's hands of `sizes` tiles.
fn fill(rack: &mut RackHands, map: &WordMap, subsets: &Subsets, sizes: std::ops::RangeInclusive<usize>) {
    #[cfg(target_arch = "x86_64")]
    if wide() {
        #[target_feature(enable = "avx2,bmi1,bmi2,lzcnt,popcnt")]
        fn fast(rack: &mut RackHands, map: &WordMap, subsets: &Subsets, sizes: std::ops::RangeInclusive<usize>) {
            rack.fill::<vector::Avx2>(map, subsets, sizes);
        }
        // SAFETY: `wide` found every feature.
        return unsafe { fast(rack, map, subsets, sizes) };
    }
    rack.fill::<vector::Base>(map, subsets, sizes);
}

const NO_ROOF: [i16; 30] = [i16::MAX; 30];

/// The best action of the lanes in `mask`, starting from `best`. Placing t
/// tiles is worth `placed[t]` on top of score plus leave. The caller knows
/// that no placement on a lane is worth more than its roof, in eighths.
#[allow(clippy::too_many_arguments)]
fn scan<W: Winners>(
    cells: &[[super::Cell; 225]; 2],
    map: &WordMap,
    rack: &RackHands,
    placed: &[f32; 8],
    lanes: &mut lane::Lanes,
    queue: &mut search::Queue,
    pending: &mut search::Pending,
    best: W,
    mask: u32,
    roofs: &[i16; 30],
    only: Option<&[u32; 30]>,
) -> W {
    #[cfg(target_arch = "x86_64")]
    if wide() {
        #[target_feature(enable = "avx2,bmi1,bmi2,lzcnt,popcnt")]
        #[allow(clippy::too_many_arguments)]
        fn fast<W: Winners>(
            cells: &[[super::Cell; 225]; 2],
            map: &WordMap,
            rack: &RackHands,
            placed: &[f32; 8],
            lanes: &mut lane::Lanes,
            queue: &mut search::Queue,
            pending: &mut search::Pending,
            best: W,
            mask: u32,
            roofs: &[i16; 30],
            only: Option<&[u32; 30]>,
        ) -> W {
            search::scan::<vector::Avx2, W>(cells, map, rack, placed, lanes, queue, pending, best, mask, roofs, only)
        }
        // SAFETY: `wide` found every feature.
        return unsafe { fast(cells, map, rack, placed, lanes, queue, pending, best, mask, roofs, only) };
    }
    search::scan::<vector::Base, W>(cells, map, rack, placed, lanes, queue, pending, best, mask, roofs, only)
}

#[derive(Default)]
struct Scratch {
    lexicon: Weak<Positions>,
    lanes: lane::Lanes,
    rack: RackHands,
    queue: search::Queue,
    pending: search::Pending,
}

impl Scratch {
    fn select_map(&mut self, map: &WordMap) {
        // Lane cells alone cannot identify windows after the dictionary
        // screen. A weak reference prevents address reuse without retaining
        // a discarded dictionary's table.
        if self.lexicon.as_ptr() != Arc::as_ptr(&map.positions) {
            self.lanes = Default::default();
            self.lexicon = Arc::downgrade(&map.positions);
        }
    }
}

thread_local! {
    static SCRATCH: std::cell::RefCell<Scratch> = Default::default();
}
