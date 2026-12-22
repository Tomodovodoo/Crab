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
//! `WordMap` keys every word by the product of one prime per letter, which is
//! unique and fits in 128 bits for fifteen letters.
use super::{
    ACCEPT, ARC, Action, Cell, END, Kwg, Prepared, VALUE,
    best::{Best, Subsets},
    premium, tiles_left, value,
};
use crate::Rack;
use std::sync::{Arc, Weak};

const PRIME: [u128; 27] = [
    1, 5, 53, 31, 29, 2, 61, 37, 43, 7, 97, 79, 19, 47, 13, 11, 41, 101, 17, 3, 23, 59, 73, 67, 89,
    71, 83,
];

mod bounds;
mod positions;
mod runs;
mod stems;
use bounds::HandBlock;
use positions::Positions;
use runs::Runs;
use stems::Stems;

pub struct WordMap {
    runs: Arc<Runs>,
    positions: Positions,
    stems: Stems,
    keys: Vec<u128>,
    /// Reject absent anagram classes without touching the full keys table.
    present: Vec<u64>,
    /// Offset into `letters` and word count for the key in the same slot.
    spans: Vec<(u32, u32)>,
    /// Words grouped by key, each as machine letters 1..=26.
    letters: Vec<u8>,
    shift: u32,
    /// For a key missing one letter of some word, the letters that complete
    /// it. Slots are shared, so a mask can also name letters that do not.
    blank: Vec<u32>,
}

const BLANK_BITS: u32 = 22;

fn slot(key: u128, shift: u32) -> usize {
    (((key as u64) ^ ((key >> 64) as u64).rotate_left(29)).wrapping_mul(0x9e3779b97f4a7c15)
        >> shift) as usize
}

impl WordMap {
    /// Every word in the lexicon: the GADDAG paths that spell a whole word
    /// backwards, as `Kwg::contains_word` reads them.
    pub fn new(kwg: &Kwg) -> Self {
        let mut found: Vec<(u128, u32, u8)> = Vec::new();
        let mut text: Vec<u8> = Vec::new();
        let mut word = Vec::new();
        fn visit(
            kwg: &Kwg,
            mut i: usize,
            word: &mut Vec<u8>,
            key: u128,
            found: &mut Vec<(u128, u32, u8)>,
            text: &mut Vec<u8>,
        ) {
            loop {
                let n = kwg.nodes[i];
                let letter = (n >> 24) as u8;
                // Separator arcs lead to partial words; skip them.
                if letter != 0 {
                    word.push(letter);
                    let key = key * PRIME[usize::from(letter)];
                    if n & ACCEPT != 0 {
                        found.push((key, text.len() as u32, word.len() as u8));
                        text.extend(word.iter().rev());
                    }
                    if word.len() < 15 && n & ARC != 0 {
                        visit(kwg, (n & ARC) as usize, word, key, found, text);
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
            visit(kwg, root, &mut word, 1, &mut found, &mut text);
        }
        found.sort_unstable();
        let classes = found.chunk_by(|a, b| a.0 == b.0).count();
        let bits = (classes * 2).next_power_of_two().trailing_zeros().max(4);
        let size = 1usize << bits;
        let mut map = Self {
            stems: Stems::new(&found, &text),
            runs: Arc::new(Runs::new(&found, &text)),
            positions: Positions::new(&found, &text),
            keys: vec![0; size],
            present: vec![0; size.min(1 << 14)],
            spans: vec![(0, 0); size],
            letters: Vec::with_capacity(text.len()),
            shift: 64 - bits,
            blank: vec![0; 1 << BLANK_BITS],
        };
        for class in found.chunk_by(|a, b| a.0 == b.0) {
            let bit = slot(class[0].0, map.shift - 6);
            let bucket = (bit >> 6) & (map.present.len() - 1);
            map.present[bucket] |= 1 << (bit & 63);
            let mut at = slot(class[0].0, map.shift);
            while map.keys[at] != 0 {
                at = (at + 1) & (size - 1);
            }
            map.keys[at] = class[0].0;
            let (_, start, len) = class[0];
            for &letter in &text[start as usize..start as usize + usize::from(len)] {
                let short = class[0].0 / PRIME[usize::from(letter)];
                map.blank[slot(short, 64 - BLANK_BITS)] |= 1 << letter;
            }
            map.spans[at] = (map.letters.len() as u32, class.len() as u32);
            for &(_, start, len) in class {
                map.letters
                    .extend_from_slice(&text[start as usize..start as usize + usize::from(len)]);
            }
        }
        map
    }

    pub fn words(&self) -> usize {
        self.spans.iter().map(|s| s.1 as usize).sum()
    }

    /// A superset of the letters that turn `key` into the key of a word.
    #[inline]
    fn completions(&self, key: u128) -> u32 {
        self.blank[slot(key, 64 - BLANK_BITS)]
    }

    /// Number of seven-letter NWL words an entire rack can spell before board
    /// constraints. Unordered blank substitutions count each word once.
    pub fn seven_letter_words(&self, rack: &Rack) -> usize {
        if rack.iter().map(|&v| usize::from(v)).sum::<usize>() != 7 {
            return 0;
        }
        let key = (0..26).fold(1u128, |k, i| k * PRIME[i + 1].pow(u32::from(rack[i])));
        let word_count = |product| self.lookup(product, 7).len() / 7;
        match rack[26] {
            0 => word_count(key),
            1 => PRIME[1..].iter().map(|p| word_count(key * p)).sum(),
            2 => (1..=26)
                .flat_map(|i| PRIME[i..].iter().map(move |p| key * PRIME[i] * p))
                .map(word_count)
                .sum(),
            _ => 0,
        }
    }

    /// The natural tiles include any letters already on the board.
    fn may_spell(&self, key: u128, blanks: u8, len: usize) -> bool {
        match blanks {
            0 => !self.lookup(key, len).is_empty(),
            1 => self.completions(key) != 0,
            _ => PRIME[1..]
                .iter()
                .any(|p| self.completions(key * p) != 0),
        }
    }

    /// The words of `len` letters whose letters multiply to `key`, end to end.
    #[inline]
    fn lookup(&self, key: u128, len: usize) -> &[u8] {
        let bit = slot(key, self.shift - 6);
        let mut at = bit >> 6;
        if self.present[at & (self.present.len() - 1)] & (1 << (bit & 63)) == 0 {
            return &[];
        }
        loop {
            let found = self.keys[at];
            if found == key {
                let (start, count) = self.spans[at];
                return &self.letters[start as usize..start as usize + count as usize * len];
            }
            if found == 0 {
                return &[];
            }
            at = (at + 1) & (self.keys.len() - 1);
        }
    }
}

/// One way to fill consecutive empty squares of a lane.
#[derive(Clone, Copy)]
struct Window {
    /// Possible additive fingerprints of the tiles to place.
    hand_mask: u64,
    /// Empty spans use bit zero. A single through letter uses its letter bit.
    /// Longer spans use the general dictionary lookup.
    through_bit: u32,
    v: bool,
    lane: u8,
    /// First and one past the last square of the main word, along the lane.
    from: u8,
    to: u8,
    tiles: u8,
    /// Product of the primes of the tiles already in the main word.
    through: u128,
    /// Points of those tiles.
    existing: i32,
    word: i32,
    /// Cross-word points that do not depend on the tiles placed.
    fixed: i32,
    /// Points per tile point at each placed square, highest first.
    weights: [i16; 8],
    /// Cross-check masks of the placed squares that have a cross word.
    checks: [u32; 7],
    checked: u8,
}

// Zero-padded to eight lanes so the exact rearrangement bound can use
// the packed 16-bit multiply/add instruction on x86.
#[inline]
fn weighted_points(weights: &[i16; 8], points: &[i16; 8]) -> i32 {
    weights.iter().zip(points)
        .map(|(&weight, &points)| i32::from(weight) * i32::from(points))
        .sum()
}

fn square(v: bool, lane: usize, i: usize) -> usize {
    if v { i * 15 + lane } else { lane * 15 + i }
}

/// A sub-multiset of the rack to play, one per distinct multiset.
#[derive(Clone, Copy)]
struct Hand {
    /// One bit for a natural hand. A blank admits every fingerprint.
    fingerprint: u64,
    /// Dense rank of the natural tiles among multisets of this size.
    rank: usize,
    /// Which single through letters (or no through letter) can form a word.
    allowed: u32,
    /// Slots still on the rack, in the KLV subset table's numbering.
    kept: u8,
    /// First available slot in decreasing face-value order.
    next: u8,
    /// Product of the primes of its natural tiles.
    key: u128,
    blanks: u8,
    /// Bits 1..=26 for its natural letters.
    letters: u32,
    /// Tile points, highest first.
    values: [i16; 8],
    /// The caller's term for the tiles kept.
    leave: f32,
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

struct Ranked {
    k: usize,
    rows: Vec<Best>,
}
impl Winners for Ranked {
    fn threshold(&self) -> f32 {
        if self.rows.len() == self.k {
            self.rows[self.k - 1].equity
        } else {
            f32::NEG_INFINITY
        }
    }

    fn offer(&mut self, action: Action, score: i32, equity: f32) {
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

struct Search<'a, 'k, W> {
    prepared: &'a Prepared<'k>,
    map: &'a WordMap,
    hands: &'a [Hand],
    blocks: &'a [HandBlock],
    /// Blocks for t placed tiles occupy offsets[t]..offsets[t + 1].
    offsets: [usize; 9],
    /// Points for placing t tiles, on top of score plus leave.
    placed: [f32; 8],
    best: W,
}

impl<W: Winners> Search<'_, '_, W> {
    /// Tries one word in a window for one sub-multiset whose blanks stand for
    /// the letters in `wild`.
    fn place(&mut self, w: &Window, word: &[u8], leave: f32, wild: [u8; 2]) {
        let cells = &self.prepared.cells[w.v as usize];
        let lane = usize::from(w.lane);
        // Placed squares holding each wild letter: any of them may be the blank.
        let mut spots = [[0u8; 7]; 2];
        let mut counts = [0usize; 2];
        for (i, &letter) in word.iter().enumerate() {
            let c = &cells[square(w.v, lane, usize::from(w.from) + i)];
            if c.tile != 0 {
                if c.tile & 127 != letter {
                    return;
                }
                continue;
            }
            if c.mask & (1 << letter) == 0 {
                return;
            }
            for k in 0..2 {
                if letter == wild[k] && (k == 0 || wild[1] != wild[0]) {
                    spots[k][counts[k]] = i as u8;
                    counts[k] += 1;
                }
            }
        }
        let mut score_with = |blank: [u8; 2]| {
            let (mut sum, mut cross) = (w.existing, 0);
            let mut slots = [0u16; 7];
            let mut n = 0;
            for (i, &letter) in word.iter().enumerate() {
                let q = square(w.v, lane, usize::from(w.from) + i);
                let c = &cells[q];
                if c.tile != 0 {
                    continue;
                }
                let is_blank = blank.contains(&(i as u8));
                let (lm, wm) = premium(q);
                let points = if is_blank {
                    0
                } else {
                    VALUE[usize::from(letter)] * lm
                };
                sum += points;
                if c.cross {
                    cross += (i32::from(c.cross_score) + points) * wm;
                }
                slots[n] = ((q as u16 + 1) << 6) | ((is_blank as u16) << 5) | u16::from(letter - 1);
                n += 1;
            }
            let score = sum * w.word + cross + if n == 7 { 50 } else { 0 };
            self.best
                .offer(Action::Place(slots), score, score as f32 + self.placed[n] + leave);
        };
        const NONE: u8 = u8::MAX;
        match (wild[0] != 0, wild[1] != 0) {
            (false, _) => score_with([NONE; 2]),
            (true, false) => {
                for &a in &spots[0][..counts[0]] {
                    score_with([a, NONE]);
                }
            }
            (true, true) if wild[0] == wild[1] => {
                for (i, &a) in spots[0][..counts[0]].iter().enumerate() {
                    for &b in &spots[0][i + 1..counts[0]] {
                        score_with([a, b]);
                    }
                }
            }
            (true, true) => {
                for &a in &spots[0][..counts[0]] {
                    for &b in &spots[1][..counts[1]] {
                        score_with([a, b]);
                    }
                }
            }
        }
    }

    fn spell(&mut self, w: &Window, key: u128, blanks: u8, leave: f32) {
        let len = usize::from(w.to - w.from);
        match blanks {
            0 => {
                for word in self.map.lookup(key, len).chunks_exact(len) {
                    self.place(w, word, leave, [0, 0]);
                }
            }
            1 => {
                let mut letters = self.map.completions(key);
                while letters != 0 {
                    let a = letters.trailing_zeros() as u8;
                    letters &= letters - 1;
                    let key = key * PRIME[usize::from(a)];
                    for word in self.map.lookup(key, len).chunks_exact(len) {
                        self.place(w, word, leave, [a, 0]);
                    }
                }
            }
            _ => {
                for a in 1..=26u8 {
                    let key = key * PRIME[usize::from(a)];
                    // Unordered pairs: the second letter is not below the first.
                    let mut letters = self.map.completions(key) >> a << a;
                    while letters != 0 {
                        let b = letters.trailing_zeros() as u8;
                        letters &= letters - 1;
                        let key = key * PRIME[usize::from(b)];
                        for word in self.map.lookup(key, len).chunks_exact(len) {
                            self.place(w, word, leave, [a, b]);
                        }
                    }
                }
            }
        }
    }

    fn window(&mut self, w: &Window) {
        let t = usize::from(w.tiles);
        let base = (w.existing * w.word + w.fixed + if t == 7 { 50 } else { 0 }) as f32 + self.placed[t];
        for idx in self.offsets[t]..self.offsets[t + 1] {
            let block = &self.blocks[idx];
            let mut bits = block.mask(w, base, self.best.threshold());
            while bits != 0 {
                let h = block.start + bits.trailing_zeros() as usize;
                bits &= bits - 1;
                let hand = self.hands[h];
                if hand.fingerprint & w.hand_mask == 0 {
                    continue;
                }
                if w.through_bit != 0 && hand.allowed & w.through_bit == 0 {
                    continue;
                }
                // Without a blank, every cross-checked square needs one of its letters.
                if hand.blanks == 0
                    && w.checks[..usize::from(w.checked)]
                        .iter()
                        .any(|mask| mask & hand.letters == 0)
                {
                    continue;
                }
                self.spell(w, w.through * hand.key, hand.blanks, hand.leave);
            }
        }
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

/// `best` with KLV leaves, sharing sorted leave prefixes between subsets.
pub fn best_klv(prepared: &Prepared<'_>, rack: &Rack, bag: usize, klv: &crate::klv::Klv) -> Best {
    let subsets = Subsets::with_table(rack, |tiles| klv.subset_values(tiles));
    search(
        prepared,
        prepared.kwg.word_map(),
        &subsets,
        tiles_left::by_played(bag),
        subsets.nonplacement(bag),
    )
}

/// Exact highest equity under a nonnegative placement penalty, with the same
/// constant penalty for all nonplacements. Unpenalized bounds still
/// upper-bound every placement that has yet to reach the readout.
pub fn best_penalized_klv(
    prepared: &Prepared<'_>, rack: &Rack, bag: usize, klv: &crate::klv::Klv,
    nonplacement_penalty: f32, placement_penalty: impl Fn(Action) -> f32,
) -> Best {
    let subsets = Subsets::with_table(rack, |tiles| klv.subset_values(tiles));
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

/// First replies to alternative root moves share a rack and its leave table.
pub(crate) struct CommonReplies {
    subsets: Subsets,
    /// Built on the first search and kept for the rack's later replies.
    hands: Option<RackHands>,
    exchange_or_pass: Best,
    // The exact winner, lanes needed by that winner, lanes changed from root,
    // and the class of the bag it was found at.
    previous: Vec<(Best, u32, u32, usize)>,
}

impl CommonReplies {
    /// Adjusted winners need not be reusable across score bands. The rack's
    /// leave table is independent of the plane and survives that change.
    pub(crate) fn best_mapped(&self, prepared: &Prepared<'_>, bag: usize, plane: &SquareCredits) -> Best {
        let winner = if bag >= 7 { self.exchange_or_pass } else { self.subsets.pass() };
        penalized(prepared, &self.subsets, bag, winner, plane.penalty(Action::Pass), |a| plane.penalty(a))
    }

    pub(crate) fn new(rack: &Rack, klv: &crate::klv::Klv) -> Self {
        let subsets = Subsets::with_table(rack, |tiles| klv.subset_values(tiles));
        Self {
            exchange_or_pass: subsets.nonplacement(7),
            subsets,
            hands: None,
            previous: Vec::new(),
        }
    }

    pub(crate) fn best(&mut self, prepared: &Prepared<'_>, bag: usize, dirty: u32) -> Best {
        crate::profile_scope!(Movegen);
        let mut winner = if bag >= 7 {
            self.exchange_or_pass
        } else {
            self.subsets.pass()
        };
        let mut lanes = crate::lanes::LaneSet::ALL.0;
        let class = tiles_left::class(bag);
        for &(old, required, changed, at) in &self.previous {
            let different = changed | dirty;
            // A bag of another class values the same placements differently.
            if at != class || required & different != 0 {
                continue;
            }
            // The old winner remains legal with the same score. Every placement
            // on a lane unchanged between the two boards already lost to it,
            // including under the canonical action tie break.
            winner.offer(old.action, old.score, old.equity);
            lanes &= different;
        }
        if lanes != 0 {
            let map = prepared.kwg.word_map();
            let hands = self.hands.get_or_insert_with(Default::default);
            if hands.runs != Arc::as_ptr(&map.runs) as usize {
                hands.fill(map, &self.subsets);
            }
            winner = search_lanes_with(prepared, map, &self.subsets, hands, tiles_left::by_played(bag), winner, lanes);
        }
        let required = match winner.action {
            Action::Place(slots) => {
                let first = usize::from(slots[0] >> 6) - 1;
                let row = 1 << (first / 15);
                let column = 1 << (15 + first % 15);
                if slots[1] == 0 {
                    row | column
                } else if (usize::from(slots[1] >> 6) - 1) / 15 == first / 15 {
                    row
                } else {
                    column
                }
            }
            _ => 0,
        };
        self.previous.push((winner, required, dirty, class));
        winner
    }
}

/// Highest-scoring legal placement using the complete rack. Only windows
/// with the required number of empty squares can play out.
pub fn best_out(prepared: &Prepared<'_>, map: &WordMap, rack: &Rack) -> Option<(Action, i32)> {
    let n: usize = rack.iter().map(|&t| usize::from(t)).sum();
    if n == 0 {
        return None;
    }
    let mut key = 1u128;
    let mut letters = 0u32;
    let mut sum = 0;
    for (t, &copies) in rack[..26].iter().enumerate() {
        if copies > 0 {
            letters |= 2 << t;
            key *= PRIME[t + 1].pow(copies.into());
            sum += positions::residue(t as u8 + 1) * u32::from(copies);
        }
    }
    let blanks = rack[26];
    assert!(n <= 7 && blanks <= 2);
    let fingerprint = if blanks == 0 {
        1u64.rotate_left(sum)
    } else {
        u64::MAX
    };
    let mut search = Search {
        prepared,
        map,
        hands: &[],
        blocks: &[],
        offsets: [0; 9],
        placed: [0.; 8],
        best: Best {
            action: Action::Pass,
            score: 0,
            equity: f32::NEG_INFINITY,
        },
    };
    SCRATCH.with_borrow_mut(|scratch| {
        scratch.select_map(map);
        for (index, cache) in scratch.lanes.iter_mut().enumerate() {
            let v = index >= 15;
            let lane = index % 15;
            let cells = std::array::from_fn(|i| prepared.cells[v as usize][square(v, lane, i)]);
            for w in &cache.select(cells, v, lane, map).windows {
                if usize::from(w.tiles) != n || w.hand_mask & fingerprint == 0 {
                    continue;
                }
                if w.checks[..w.checked as usize]
                    .iter()
                    .filter(|&&mask| mask & letters == 0)
                    .count()
                    > blanks as usize
                {
                    continue;
                }
                search.spell(w, w.through * key, blanks, 0.);
            }
        }
    });
    matches!(search.best.action, Action::Place(_))
        .then_some((search.best.action, search.best.score))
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
    if k == 0 {
        return Vec::new();
    }
    let subsets = Subsets::new(rack, term);
    let mut ranked = Ranked {
        k,
        rows: vec![subsets.pass()],
    };
    subsets.exchanges(bag, |action, equity| ranked.offer(action, 0, equity));
    search(prepared, map, &subsets, tiles_left::by_played(bag), ranked).rows
}

fn search<W: Winners>(prepared: &Prepared<'_>, map: &WordMap, subsets: &Subsets, placed: [f32; 8], best: W) -> W {
    search_lanes(prepared, map, subsets, placed, best, crate::lanes::LaneSet::ALL.0)
}

/// The rack's distinct sub-multisets with their leaves, dictionary masks and
/// bounds. It depends only on the rack, its leave table and the dictionary,
/// so first replies to every root move of a world share one.
#[derive(Default)]
pub(crate) struct RackHands {
    hands: Vec<Hand>,
    blocks: Vec<HandBlock>,
    /// Blocks for t placed tiles occupy offsets[t]..offsets[t + 1].
    offsets: [usize; 9],
    /// Hands with t tiles occupy sized[t]..sized[t + 1].
    sized: [usize; 9],
    fingerprints: [u64; 8],
    values: [i16; 8],
    letters: u32,
    blanks: usize,
    /// The dictionary the masks were read from.
    runs: usize,
}

impl RackHands {
    fn fill(&mut self, map: &WordMap, subsets: &Subsets) {
        let n = subsets.n;
        // Extend each distinct multiset once, by slots in decreasing face
        // value. Its bound then needs no per-hand sort or rack rescan.
        let hands = &mut self.hands;
        hands.clear();
        let mut slots = [(0, 0u8, 0usize); 7];
        for (i, &tile) in subsets.tiles[..n].iter().enumerate() {
            let points = if tile == 26 {
                0
            } else {
                VALUE[usize::from(tile) + 1]
            };
            slots[i] = (points, tile, i);
        }
        slots[..n].sort_unstable_by_key(|&(points, tile, i)| (-points, tile, i));
        let mut values = [0i16; 8];
        for (value, slot) in values.iter_mut().zip(slots) {
            *value = slot.0 as i16;
        }
        let mut letters = 0;
        let mut blanks = 0;
        for &(_, tile, _) in &slots[..n] {
            if tile == 26 {
                blanks += 1;
            } else {
                letters |= 2 << tile;
            }
        }

        hands.push(Hand {
            fingerprint: 1,
            rank: 0,
            allowed: 0,
            kept: subsets.full,
            next: 0,
            key: 1,
            blanks: 0,
            letters: 0,
            values: [0; 8],
            leave: subsets.table[usize::from(subsets.full)],
        });
        let mut fingerprints = [0u64; 8];
        let mut sized = [0; 9];
        sized[1] = 1;
        for t in 1..=n {
            for parent in sized[t - 1]..sized[t] {
                let prefix = hands[parent];
                let start = usize::from(prefix.next);
                for j in start..n {
                    let (points, tile, bit) = slots[j];
                    // Extending past an unused identical tile would duplicate this hand.
                    if j > start && slots[j - 1].1 == tile {
                        continue;
                    }
                    let mut h = prefix;
                    h.kept &= !(1 << bit);
                    h.next = (j + 1) as u8;
                    h.values[t - 1] = points as i16;
                    h.leave = subsets.table[usize::from(h.kept)];
                    if tile == 26 {
                        h.blanks += 1;
                        h.fingerprint = u64::MAX;
                    } else {
                        h.rank += stems::extension(t - 1, tile);
                        h.fingerprint = h.fingerprint.rotate_left(positions::residue(tile + 1));
                        h.key *= PRIME[usize::from(tile) + 1];
                        h.letters |= 2 << tile;
                    }
                    h.allowed = map.stems.mask(t, h.blanks, h.rank);
                    fingerprints[t] |= h.fingerprint;
                    hands.push(h);
                }
            }
            sized[t + 1] = hands.len();
        }
        let blocks = &mut self.blocks;
        blocks.clear();
        let mut offsets = [0; 9];
        for t in 1..=n {
            for i in (sized[t]..sized[t + 1]).step_by(8) {
                blocks.push(HandBlock::new(i, &hands[i..(i + 8).min(sized[t + 1])]));
            }
            offsets[t + 1] = blocks.len();
        }
        self.offsets = offsets;
        self.sized = sized;
        self.fingerprints = fingerprints;
        self.values = values;
        self.letters = letters;
        self.blanks = blanks;
        self.runs = Arc::as_ptr(&map.runs) as usize;
    }
}

fn search_lanes<W: Winners>(
    prepared: &Prepared<'_>,
    map: &WordMap,
    subsets: &Subsets,
    placed: [f32; 8],
    best: W,
    lane_mask: u32,
) -> W {
    if subsets.n == 0 {
        return best;
    }
    SCRATCH.with_borrow_mut(|scratch| {
        scratch.select_map(map);
        let Scratch { lanes, rack, order, .. } = scratch;
        rack.fill(map, subsets);
        scan(prepared, map, subsets, rack, lanes, order, placed, best, lane_mask)
    })
}

/// `search_lanes` with the rack's hands already built for this dictionary.
fn search_lanes_with<W: Winners>(
    prepared: &Prepared<'_>,
    map: &WordMap,
    subsets: &Subsets,
    rack: &RackHands,
    placed: [f32; 8],
    best: W,
    lane_mask: u32,
) -> W {
    if subsets.n == 0 {
        return best;
    }
    debug_assert_eq!(rack.runs, Arc::as_ptr(&map.runs) as usize);
    SCRATCH.with_borrow_mut(|scratch| {
        scratch.select_map(map);
        let Scratch { lanes, order, .. } = scratch;
        scan(prepared, map, subsets, rack, lanes, order, placed, best, lane_mask)
    })
}

#[allow(clippy::too_many_arguments)]
fn scan<W: Winners>(
    prepared: &Prepared<'_>,
    map: &WordMap,
    subsets: &Subsets,
    rack: &RackHands,
    lanes: &mut [LaneCache; 30],
    order: &mut Vec<(f32, u16, u16)>,
    placed: [f32; 8],
    best: W,
    lane_mask: u32,
) -> W {
    let n = subsets.n;
    order.clear();
    let RackHands { hands, blocks, offsets, sized, fingerprints, values, letters, blanks, .. } = rack;
    let (sized, fingerprints, values, letters, blanks) = (*sized, *fingerprints, *values, *letters, *blanks);
    let mut search = Search {
        prepared,
        map,
        hands,
        blocks,
        offsets: *offsets,
        placed,
        best,
    };
    // Cache the dictionary screen by board letter product and tile count.
    // One existing letter has a prime <= 101. A product of two or more
    // primes can share this range but always spells the same multiset.
    let mut feasible_leave = [[None; 3]; 102];
    for (index, lane_windows) in lanes.iter_mut().enumerate() {
        if lane_mask & (1 << index) == 0 {
            continue;
        }
        let v = index >= 15;
        let lane = index % 15;
        let cells = std::array::from_fn(|i| prepared.cells[v as usize][square(v, lane, i)]);
        let geometry = lane_windows.select(cells, v, lane, map);
        for (i, w) in geometry.windows.iter().enumerate() {
            let t = usize::from(w.tiles);
            if t > n || w.hand_mask & fingerprints[t] == 0 {
                continue;
            }
            // Each unavailable cross-word letter must consume a distinct blank.
            let checks = &w.checks[..usize::from(w.checked)];
            if checks.iter().filter(|&&mask| mask & letters == 0).count() > blanks {
                continue;
            }
            let tiles = weighted_points(&w.weights, &values);
            let score = w.existing * w.word + w.fixed + tiles + if t == 7 { 50 } else { 0 };
            // Share the dictionary screen across all windows with the
            // same through letters. An impossible bingo adds no bonus.
            let leave = if t >= 5 && w.through <= 101 {
                *feasible_leave[w.through as usize][t - 5].get_or_insert_with(|| {
                    search.hands[sized[t]..sized[t + 1]]
                        .iter()
                        .filter(|h| {
                            if w.through_bit != 0 {
                                h.allowed & w.through_bit != 0
                            } else {
                                map.may_spell(
                                    h.key * w.through,
                                    h.blanks,
                                    usize::from(w.to - w.from),
                                )
                            }
                        })
                        .map(|h| h.leave)
                        .fold(f32::NEG_INFINITY, f32::max)
                })
            } else {
                subsets.kept_best[t]
            };
            let bound = score as f32 + placed[t] + leave;
            if bound < search.best.threshold() {
                continue;
            }
            order.push((bound, index as u16, i as u16));
        }
    }
    // Search the highest bounds first. Usually only a small prefix can
    // still beat the incumbent after these windows have been scored.
    if order.len() > 8 {
        order.select_nth_unstable_by(8, |a, b| b.0.total_cmp(&a.0));
        for &(bound, lane, i) in &order[..8] {
            if bound >= search.best.threshold() {
                search.window(&lanes[usize::from(lane)].current().windows[usize::from(i)]);
            }
        }
        order.drain(..8);
        order.retain(|&(bound, _, _)| bound >= search.best.threshold());
    }
    order.sort_unstable_by(|a, b| b.0.total_cmp(&a.0));
    for &(bound, lane, i) in order.iter() {
        if bound < search.best.threshold() {
            break;
        }
        search.window(&lanes[usize::from(lane)].current().windows[usize::from(i)]);
    }
    search.best
}

#[derive(Default)]
struct LaneWindows {
    cells: [Cell; 15],
    windows: Vec<Window>,
}

// Repeated common-world branches revisit a root lane after one or more
// intervening reply edits. Keep the last few versions in a worker-local cache.
#[derive(Default)]
struct LaneCache {
    entries: [LaneWindows; 4],
    selected: usize,
    replace: usize,
}

impl LaneCache {
    fn current(&self) -> &LaneWindows {
        &self.entries[self.selected]
    }

    fn select(
        &mut self,
        cells: [Cell; 15],
        vertical: bool,
        lane: usize,
        map: &WordMap,
    ) -> &LaneWindows {
        if self.current().cells != cells {
            self.selected = self.entries.iter().position(|entry| entry.cells == cells)
                .unwrap_or_else(|| {
                    let slot = self.replace;
                    self.replace = (slot + 1) % self.entries.len();
                    self.entries[slot].cells = cells;
                    self.entries[slot].rebuild(vertical, lane, map);
                    slot
                });
        }
        self.current()
    }
}

#[derive(Default)]
struct Scratch {
    runs: Weak<Runs>,
    lanes: [LaneCache; 30],
    rack: RackHands,
    order: Vec<(f32, u16, u16)>,
}

impl Scratch {
    fn select_map(&mut self, map: &WordMap) {
        // Lane cells alone cannot identify windows after the dictionary
        // screen. A weak reference prevents address reuse without retaining
        // a discarded dictionary's table.
        if self.runs.as_ptr() != Arc::as_ptr(&map.runs) {
            self.lanes = Default::default();
            self.runs = Arc::downgrade(&map.runs);
        }
    }
}

thread_local! {
    static SCRATCH: std::cell::RefCell<Scratch> = Default::default();
}

impl LaneWindows {
    fn rebuild(&mut self, v: bool, lane: usize, map: &WordMap) {
        let windows = &mut self.windows;
        windows.clear();
        if !self.cells.iter().any(|c| c.anchor) {
            return;
        }
        let cell = |i: usize| &self.cells[i];
        for start in 0..15 {
            if cell(start).tile != 0 {
                continue;
            }
            let (mut through, mut existing) = (1u128, 0);
            let mut occupied = 0u16;
            let mut board_sum = 0;
            let mut from = start;
            while from > 0 && cell(from - 1).tile != 0 {
                from -= 1;
                through *= PRIME[usize::from(cell(from).tile & 127)];
                occupied |= 1 << from;
                board_sum += positions::residue(cell(from).tile);
                existing += value(cell(from).tile);
            }
            // Every longer window keeps each previous run at the same
            // offset. Intersect their possible word lengths as we extend.
            let mut lengths = if start - from >= 2 {
                map.runs.lengths(&self.cells[from..start], 0)
            } else {
                u16::MAX
            };
            let (mut word, mut fixed, mut anchored) = (1, 0, false);
            let mut placed = [(0, 0, 0); 7];
            let mut checks = [0; 7];
            let mut checked = 0;
            let mut to = start;
            for t in 1..=7 {
                if to == 15 {
                    break;
                }
                let c = cell(to);
                if c.mask == 0 {
                    // Every longer window from this start must fill the same square.
                    break;
                }
                let (lm, wm) = premium(square(v, lane, to));
                placed[t - 1] = (lm, wm, i32::from(c.cross));
                word *= wm;
                if c.cross {
                    fixed += i32::from(c.cross_score) * wm;
                    checks[checked] = c.mask;
                    checked += 1;
                }
                anchored |= c.anchor;
                // A lone tile with a word across it belongs to the row lane.
                let lone_across = v && t == 1 && c.cross;
                to += 1;
                let run = to;
                while to < 15 && cell(to).tile != 0 {
                    through *= PRIME[usize::from(cell(to).tile & 127)];
                    occupied |= 1 << to;
                    board_sum += positions::residue(cell(to).tile);
                    existing += value(cell(to).tile);
                    to += 1;
                }
                if to - run >= 2 {
                    lengths &= map.runs.lengths(&self.cells[run..to], run - from);
                }
                let len = to - from;
                let remaining = lengths >> len;
                if remaining == 0 {
                    break;
                }
                if remaining & 1 == 0 || !anchored || len < 2 || lone_across {
                    continue;
                }
                let hand_mask = map
                    .positions
                    .hand_mask(&self.cells, from, to, occupied, board_sum);
                if hand_mask == 0 {
                    continue;
                }
                let mut weights = [0; 8];
                for (weight, &(lm, wm, cross)) in weights.iter_mut().zip(&placed[..t]) {
                    *weight = (lm * (word + cross * wm)) as i16;
                }
                weights[..t].sort_unstable_by(|x, y| y.cmp(x));
                let through_bit = match to - from - t {
                    0 => 1,
                    1 => 1 << (from..to).map(|i| cell(i).tile & 127).max().unwrap(),
                    _ => 0,
                };
                windows.push(Window {
                    hand_mask,
                    through_bit,
                    v,
                    lane: lane as u8,
                    from: from as u8,
                    to: to as u8,
                    tiles: t as u8,
                    through,
                    existing,
                    word,
                    fixed,
                    weights,
                    checks,
                    checked: checked as u8,
                });
            }
        }
    }
}
