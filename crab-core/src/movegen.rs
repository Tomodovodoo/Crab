//! Standard English scalar GADDAG generation. Board bytes are 1..=26,
//! with bit 7 set for a physical blank. Zero denotes an empty square.
pub mod best;
pub mod build;
pub mod tiles_left;
pub(crate) mod fan;
pub mod words;

use crate::Rack;
use std::{collections::BTreeMap, sync::Arc};

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Action {
    Place([u16; 7]),
    Exchange(Rack),
    Pass,
}
impl Action {
    pub fn consumed(self) -> Rack {
        match self {
            Action::Exchange(r) => r,
            Action::Pass => [0; 27],
            Action::Place(slots) => {
                let mut r = [0; 27];
                for slot in slots.into_iter().take_while(|&x| x != 0) {
                    r[if slot & 32 != 0 {
                        26
                    } else {
                        (slot & 31) as usize
                    }] += 1
                }
                r
            }
        }
    }
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PackedMove {
    pub action: Action,
    pub score: i32,
    pub consumed: Rack,
    pub worlds: u64,
}

pub trait Supply: Copy {
    fn natural_letters(self) -> u32 {
        u32::MAX
    }
    fn take(self, physical: u8) -> Option<Self>;
}
impl Supply for Rack {
    fn take(mut self, p: u8) -> Option<Self> {
        self[p as usize] = self[p as usize].checked_sub(1)?;
        Some(self)
    }
}

// Three bit planes encode counts 0..7 for each physical tile. Bit i+1
// matches the generator's machine-letter mask. Bit 27 holds the blank.
#[derive(Clone, Copy, Hash, Eq, PartialEq)]
pub(crate) struct Hand {
    pub(crate) planes: [u32; 3],
    pub(crate) points: u8,
}

impl From<crate::Rack> for Hand {
    fn from(rack: crate::Rack) -> Self {
        let mut planes = [0; 3];
        for (i, count) in rack.into_iter().enumerate() {
            for (j, plane) in planes.iter_mut().enumerate() {
                *plane |= u32::from((count >> j) & 1) << (i + 1);
            }
        }
        Self {
            planes,
            points: rack
                .iter()
                .zip(crate::referee::VALUES)
                .map(|(n, value)| n * value)
                .sum(),
        }
    }
}

impl Supply for Hand {
    fn natural_letters(self) -> u32 {
        self.planes[0] | self.planes[1] | self.planes[2]
    }

    fn take(mut self, physical: u8) -> Option<Self> {
        let bit = 1 << (physical + 1);
        if self.natural_letters() & bit == 0 {
            return None;
        }
        // Subtract one at this tile, borrowing from each higher plane
        // only when every lower bit was clear.
        let borrow = bit & !self.planes[0];
        self.planes[2] ^= borrow & !self.planes[1];
        self.planes[1] ^= borrow;
        self.planes[0] ^= bit;
        self.points -= crate::referee::VALUES[usize::from(physical)];
        Some(self)
    }
}

/// Cheap to clone: the tables are shared, so a thread that may outlive its
/// search holds its own handle.
#[derive(Clone)]
pub struct Kwg {
    nodes: Arc<[u32]>,
    masks: Arc<[u32]>,
    words: Arc<std::sync::OnceLock<words::WordMap>>,
    fan: Arc<std::sync::OnceLock<fan::Fan>>,
    book: Arc<std::sync::OnceLock<words::Book>>,
    adjacent: [[u32; 27]; 2],
    /// SHA-256 of the file, naming the lexicon for models trained on it.
    sha256: [u8; 32],
}
const ARC: u32 = 0x3fffff;
const END: u32 = 1 << 22;
const ACCEPT: u32 = 1 << 23;
impl Kwg {
    /// SHA-256 of the bytes this graph was read from.
    pub fn sha256(&self) -> [u8; 32] {
        self.sha256
    }
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, String> {
        if bytes.len() % 4 != 0 {
            return Err("partial KWG node".into());
        }
        let nodes: Vec<_> = bytes
            .chunks_exact(4)
            .map(|x| u32::from_le_bytes(x.try_into().unwrap()))
            .collect();
        if nodes.len() < 3
            || nodes[1] & ARC == 0
            || nodes.last().unwrap() & END == 0
            || nodes
                .iter()
                .any(|n| (n & ARC) as usize >= nodes.len() || n >> 24 > 26)
        {
            return Err("invalid English KWG or missing GADDAG".into());
        }
        // Some published files hold empty nodes as padding. They are that only
        // if no arc leads to one and no list runs into one (below); else the
        // file has a hole.
        if nodes.iter().any(|n| n & ARC != 0 && nodes[(n & ARC) as usize] == 0) {
            return Err("KWG arc to an empty node".into());
        }
        // KWG sibling arcs are in machine-letter order. Each suffix mask
        // gives the rank of a letter within its sibling list.
        let mut masks = vec![0; nodes.len()];
        for i in (2..nodes.len()).rev() {
            if nodes[i] == 0 {
                if nodes[i - 1] != 0 && nodes[i - 1] & END == 0 {
                    return Err("KWG list runs into an empty node".into());
                }
                continue;
            }
            let bit = 1u32 << (nodes[i] >> 24);
            let tail = if nodes[i] & END != 0 { 0 } else { masks[i + 1] };
            if tail & (bit | (bit - 1)) != 0 {
                return Err("unsorted KWG siblings".into());
            }
            masks[i] = bit | tail;
        }
        use sha2::Digest;
        let mut kwg = Self {
            nodes: nodes.into(),
            masks: masks.into(),
            words: Default::default(),
            fan: Default::default(),
            book: Default::default(),
            adjacent: [[0; 27]; 2],
            sha256: sha2::Sha256::digest(bytes).into(),
        };
        // Most new cross checks touch one letter. Precompute both ends
        // directly from accepted two-letter words in the reversed graph.
        for letter in 1..=26 {
            let Some(node) = kwg.child(kwg.nodes[1], letter) else {
                continue;
            };
            let accepted = |parent| {
                kwg.edges(parent)
                    .filter(|&n| n & ACCEPT != 0 && n >> 24 != 0)
                    .fold(0, |mask, n| mask | (1 << (n >> 24)))
            };
            let suffix = accepted(node);
            let prefix = kwg.separator(node).map_or(0, accepted);
            kwg.adjacent[0][usize::from(letter)] = prefix;
            kwg.adjacent[1][usize::from(letter)] = suffix;
        }
        Ok(kwg)
    }
    /// The lexicon's words keyed by their letters, built on first use (about
    /// 50 ms and 30 MB). Call it once before any timed search.
    pub fn word_map(&self) -> &words::WordMap {
        self.words.get_or_init(|| {
            self.fan();
            self.book();
            words::WordMap::new(self)
        })
    }
    /// The GADDAG laid out for walking, built on first use or with the word map.
    pub(crate) fn fan(&self) -> &fan::Fan {
        self.fan.get_or_init(|| fan::Fan::new(self))
    }
    /// The words by length and by letter in place, built on first use or
    /// with the word map.
    pub(crate) fn book(&self) -> &words::Book {
        self.book.get_or_init(|| words::Book::new(self))
    }
    /// The word map if it is built, without building it.
    pub fn cached_word_map(&self) -> Option<&words::WordMap> {
        self.words.get()
    }
    /// Tests an uppercase ASCII word against the reverse-word GADDAG path.
    pub fn contains_word(&self, word: &[u8]) -> bool {
        let mut node = self.nodes[1];
        for &letter in word.iter().rev() {
            if !letter.is_ascii_uppercase() {
                return false;
            }
            let Some(next) = self.child(node, letter - b'A' + 1) else {
                return false;
            };
            node = next;
        }
        !word.is_empty() && node & ACCEPT != 0
    }

    /// Bits 1..=26 of the letters that make a word between a run read
    /// backwards from the square (`left`) and one read forwards (`right`).
    pub(crate) fn cross_letters(&self, left: &[u8], right: &[u8]) -> u32 {
        if let ([letter], []) = (left, right) {
            return self.adjacent[0][usize::from(*letter)];
        }
        if let ([], [letter]) = (left, right) {
            return self.adjacent[1][usize::from(*letter)];
        }
        // Traverse the fixed run once. With a suffix, use the reversed
        // whole-word path. Otherwise pivot on the last prefix letter
        // and cross the separator before the missing final letter.
        let root = self.nodes[1];
        let (parent, tail) = if right.is_empty() {
            (left.iter().try_fold(root, |n, &t| self.child(n, t)).and_then(|n| self.separator(n)), &[][..])
        } else {
            (right.iter().rev().try_fold(root, |n, &t| self.child(n, t)), left)
        };
        let mut mask = 0;
        if let Some(parent) = parent {
            for n in self.edges(parent) {
                let letter = n >> 24;
                if letter != 0 && tail.iter().try_fold(n, |p, &t| self.child(p, t)).is_some_and(|p| p & ACCEPT != 0) {
                    mask |= 1 << letter;
                }
            }
        }
        mask
    }

    fn edges(&self, start: u32) -> impl Iterator<Item = u32> + '_ {
        let mut i = (start & ARC) as usize;
        std::iter::from_fn(move || {
            if i == 0 {
                return None;
            }
            let n = self.nodes[i];
            i = if n & END != 0 { 0 } else { i + 1 };
            Some(n)
        })
    }
    fn separator(&self, n: u32) -> Option<u32> {
        let base = (n & ARC) as usize;
        if base == 0 {
            return None;
        }
        let first = self.nodes[base];
        (first >> 24 == 0).then_some(first)
    }
    fn child(&self, n: u32, c: u8) -> Option<u32> {
        let base = (n & ARC) as usize;
        let bit = 1u32 << c;
        let mask = self.masks[base];
        (mask & bit != 0).then(|| self.nodes[base + (mask & (bit - 1)).count_ones() as usize])
    }
}
const VALUE: [i32; 27] = [
    0, 1, 3, 3, 2, 1, 4, 2, 4, 1, 8, 5, 1, 3, 1, 1, 3, 10, 1, 1, 1, 1, 4, 4, 8, 4, 10,
];
pub(crate) fn value(tile: u8) -> i32 {
    if tile & 128 != 0 {
        0
    } else {
        VALUE[tile as usize]
    }
}
fn premium(q: usize) -> (i32, i32) {
    let (letter, word) = crate::referee::premium(q as u8);
    (i32::from(letter), i32::from(word))
}
pub(crate) fn step(q: usize, vertical: bool, forward: bool) -> Option<usize> {
    let pos = if vertical { q / 15 } else { q % 15 };
    let d = if vertical { 15 } else { 1 };
    if forward {
        (pos < 14).then(|| q + d)
    } else {
        (pos > 0).then(|| q - d)
    }
}
#[derive(Clone, Copy, Default, PartialEq, Eq, Debug)]
pub struct Cell {
    pub tile: u8,
    pub anchor: bool,
    pub cross: bool,
    pub mask: u32,
    /// At most fourteen existing face values, each at most ten.
    pub cross_score: u8,
}
#[derive(Clone)]
pub struct Prepared<'a> {
    kwg: &'a Kwg,
    pub cells: [[Cell; 225]; 2],
}
impl Cell {
    /// Generator inputs for square `q` of its row (`axis` 0) or column (`axis` 1) lane.
    pub fn compute(kwg: &Kwg, b: &[u8; 225], axis: usize, q: usize) -> Self {
        let tile = b[q];
        assert!(tile == 0 || (1..=26).contains(&(tile & 127)));
        let mut c = Cell {
            tile,
            ..Cell::default()
        };
        if tile != 0 {
            return c;
        }
        let v = axis == 0;
        let mut left = [0; 14];
        let mut right = [0; 14];
        let mut run = |dir, word: &mut [u8; 14]| {
            let mut p = q;
            let mut len = 0;
            while let Some(i) = step(p, v, dir) {
                if b[i] == 0 {
                    break;
                }
                word[len] = b[i] & 127;
                len += 1;
                c.cross_score += value(b[i]) as u8;
                p = i;
            }
            len
        };
        let n = run(false, &mut left);
        let left = &left[..n];
        let n = run(true, &mut right);
        let right = &right[..n];
        c.cross = !left.is_empty() || !right.is_empty();
        c.anchor = c.cross
            || [false, true]
                .iter()
                .any(|&d| step(q, !v, d).is_some_and(|i| b[i] != 0))
            || q == 112 && b.iter().all(|&c| c == 0);
        c.mask = if c.cross { kwg.cross_letters(left, right) } else { 0x7fffffe };
        c
    }
}
impl<'a> Prepared<'a> {
    pub fn new(kwg: &'a Kwg, b: &[u8; 225]) -> Self {
        crate::profile_scope!(CrossChecks);
        let cells =
            std::array::from_fn(|axis| std::array::from_fn(|q| Cell::compute(kwg, b, axis, q)));
        Self { kwg, cells }
    }
    /// Best placement of one physical tile (26 is blank). On each axis the
    /// cross set checks the entire word formed by filling the square.
    pub(crate) fn best_single_out(&self, tile: u8) -> Option<(Action, i32)> {
        let blank = tile == 26;
        let mask = if blank { u32::MAX } else { 2u32 << tile };
        let points = i32::from(crate::referee::VALUES[usize::from(tile)]);
        let mut highest = -1;
        let mut slots = [0; 7];
        for (q, (row, col)) in self.cells[0].iter().zip(&self.cells[1]).enumerate() {
            let allowed = row.mask & col.mask & mask;
            if allowed == 0 || !(row.cross || col.cross) {
                continue;
            }
            let (lm, wm) = premium(q);
            let words = i32::from(row.cross) + i32::from(col.cross);
            let score =
                (i32::from(row.cross_score) + i32::from(col.cross_score) + words * points * lm)
                    * wm;
            if score > highest {
                highest = score;
                // First square, then first assigned letter is canonical on a tie.
                slots[0] = ((q as u16 + 1) << 6)
                    | (u16::from(blank) << 5)
                    | (allowed.trailing_zeros() as u16 - 1);
            }
        }
        (highest >= 0).then_some((Action::Place(slots), highest))
    }

    /// Empty squares where this tile completes a cross word, and how many of
    /// them are bonus squares. A blank fits wherever any letter does.
    pub fn hook_squares(&self, tile: u8) -> (u32, u32) {
        let mask = if tile == 26 { u32::MAX } else { 2u32 << tile };
        let (mut hooks, mut bonus) = (0, 0);
        for (q, (row, col)) in self.cells[0].iter().zip(&self.cells[1]).enumerate() {
            if row.mask & col.mask & mask == 0 || !(row.cross || col.cross) {
                continue;
            }
            hooks += 1;
            bonus += u32::from(premium(q) != (1, 1));
        }
        (hooks, bonus)
    }

    /// Wraps cells that equal `Prepared::new` on some board, e.g. after incremental updates.
    pub fn from_cells(kwg: &'a Kwg, cells: [[Cell; 225]; 2]) -> Self {
        Self { kwg, cells }
    }
    pub fn walk_lane<S: Supply>(
        &self,
        lane: usize,
        state: S,
        mut emit: impl FnMut(Action, i32, S),
    ) {
        assert!(lane < 30);
        let line = Lane::new(self, lane);
        for pos in 1..=15 {
            if line.squares[pos].cell.anchor {
                line.anchor(pos, u32::MAX, state, &mut emit);
            }
        }
    }
}

// Both orientations run through the same contiguous lane. The two sentinel
// squares give each end an empty neighbor for the word boundary test.
#[derive(Clone, Copy, Default)]
struct Square {
    cell: Cell,
    slot: u16,
    letter_mult: i32,
    word_mult: i32,
}

pub(crate) struct Lane<'a> {
    kwg: &'a Kwg,
    squares: [Square; 17],
    vertical: bool,
}

#[derive(Clone, Copy)]
struct Pivot {
    right: usize,
    left_limit: usize,
    single_owner: bool,
}

impl<'a> Lane<'a> {
    pub(crate) fn new(prepared: &Prepared<'a>, lane: usize) -> Self {
        let vertical = lane >= 15;
        let mut squares = [Square::default(); 17];
        for (i, square) in squares[1..16].iter_mut().enumerate() {
            let q = if vertical {
                i * 15 + lane - 15
            } else {
                lane * 15 + i
            };
            let (letter_mult, word_mult) = premium(q);
            *square = Square {
                cell: prepared.cells[usize::from(vertical)][q],
                slot: ((q + 1) << 6) as u16,
                letter_mult,
                word_mult,
            };
        }
        Self {
            squares,
            kwg: prepared.kwg,
            vertical,
        }
    }

    pub(crate) fn starts(&self) -> Vec<(usize, u32)> {
        let mut starts = Vec::new();
        for pos in 1..=15 {
            let cell = self.squares[pos].cell;
            if cell.anchor {
                let mut letters = cell.mask;
                while letters != 0 {
                    let bit = letters & letters.wrapping_neg();
                    starts.push((pos, bit));
                    letters ^= bit;
                }
            }
        }
        starts
    }

    pub(crate) fn anchor<S: Supply>(
        &self,
        pos: usize,
        mask: u32,
        hand: S,
        emit: &mut impl FnMut(Action, i32, S),
    ) {
        // The empty square before a left-hand run is another anchor.
        // This anchor therefore owns no placements further left. Consume
        // the known prefix and its separator once, then extend to the right.
        if self.squares[pos - 1].cell.tile != 0 {
            let mut root = self.kwg.nodes[1];
            let mut sum = 0;
            for square in self.squares[..pos]
                .iter()
                .rev()
                .take_while(|s| s.cell.tile != 0)
            {
                let tile = square.cell.tile;
                let Some(child) = self.kwg.child(root, tile & 127) else {
                    return;
                };
                root = child;
                sum += value(tile);
            }
            if let Some(sep) = self.kwg.separator(root) {
                let pivot = Pivot {
                    right: pos,
                    left_limit: 0,
                    single_owner: !self.vertical || !self.squares[pos].cell.cross,
                };
                self.walk::<true, _>(
                    pivot,
                    pos,
                    sep,
                    mask,
                    hand,
                    7,
                    7,
                    sum,
                    1,
                    0,
                    &mut [0; 14],
                    emit,
                );
            }
            return;
        }
        // A play through the occupied run immediately right of the anchor
        // must contain every one of its letters. Start at its far end, where
        // one reverse dictionary path screens every rack prefix at once.
        let mut right = pos + 1;
        while self.squares[right].cell.tile != 0 {
            right += 1;
        }
        let mut root = self.kwg.nodes[1];
        let mut sum = 0;
        for square in self.squares[pos + 1..right].iter().rev() {
            let tile = square.cell.tile;
            let Some(child) = self.kwg.child(root, tile & 127) else {
                return;
            };
            root = child;
            sum += value(tile);
        }
        let mut left_limit = pos - 1;
        while left_limit != 0 && !self.squares[left_limit].cell.anchor {
            left_limit -= 1;
        }
        let pivot = Pivot {
            right,
            left_limit,
            single_owner: !self.vertical || !self.squares[pos].cell.cross,
        };
        let mut slots = [0; 14];
        self.walk::<false, _>(
            pivot, pos, root, mask, hand, 7, 7, sum, 1, 0, &mut slots, emit,
        );
    }

    #[allow(clippy::too_many_arguments)]
    fn walk<const RIGHT: bool, S: Supply>(
        &self,
        pivot: Pivot,
        pos: usize,
        parent: u32,
        mask: u32,
        hand: S,
        lo: usize,
        hi: usize,
        sum: i32,
        mult: i32,
        cross: i32,
        slots: &mut [u16; 14],
        emit: &mut impl FnMut(Action, i32, S),
    ) {
        let square = self.squares[pos];
        let cell = square.cell;
        let next = if RIGHT { pos + 1 } else { pos - 1 };
        let base = (parent & ARC) as usize;
        let siblings = self.kwg.masks[base];
        let mut advance =
            |node: u32, hand: S, lo: usize, hi: usize, sum, mult, cross, slots: &mut [u16; 14]| {
                let count = hi - lo;
                if self.squares[next].cell.tile == 0 {
                    if node & ACCEPT != 0
                        && (RIGHT || pos + 1 != pivot.right)
                        && (count != 1 || pivot.single_owner)
                    {
                        let mut result = [0; 7];
                        result[..count].copy_from_slice(&slots[lo..hi]);
                        emit(
                            Action::Place(result),
                            sum * mult + cross + if count == 7 { 50 } else { 0 },
                            hand,
                        );
                    }
                    if !RIGHT
                        && pivot.right <= 15
                        && let Some(sep) = self.kwg.separator(node)
                    {
                        self.walk::<true, _>(
                            pivot,
                            pivot.right,
                            sep,
                            u32::MAX,
                            hand,
                            lo,
                            hi,
                            sum,
                            mult,
                            cross,
                            slots,
                            emit,
                        );
                    }
                }
                if node & ARC != 0
                    && (if RIGHT {
                        next <= 15
                    } else {
                        next > pivot.left_limit
                    })
                {
                    self.walk::<RIGHT, _>(
                        pivot,
                        next,
                        node,
                        u32::MAX,
                        hand,
                        lo,
                        hi,
                        sum,
                        mult,
                        cross,
                        slots,
                        emit,
                    );
                }
            };
        if cell.tile != 0 {
            if let Some(node) = self.kwg.child(parent, cell.tile & 127) {
                advance(
                    node,
                    hand,
                    lo,
                    hi,
                    sum + value(cell.tile),
                    mult,
                    cross,
                    slots,
                );
            }
            return;
        }
        let allowed = siblings & cell.mask & mask;
        if allowed == 0 || hi - lo == 7 {
            return;
        }
        let (lo, hi, at) = if RIGHT {
            (lo, hi + 1, hi)
        } else {
            (lo - 1, hi, lo - 1)
        };
        let mult = mult * square.word_mult;
        let fixed = cross + i32::from(cell.cross_score) * square.word_mult;
        let cross_mult = i32::from(cell.cross) * square.word_mult;
        let mut natural = allowed & hand.natural_letters();
        while natural != 0 {
            let letter = natural.trailing_zeros() as u8;
            natural &= natural - 1;
            if let Some(rest) = hand.take(letter - 1) {
                let at_node = base + (siblings & ((1 << letter) - 1)).count_ones() as usize;
                slots[at] = square.slot | u16::from(letter - 1);
                let points = VALUE[usize::from(letter)] * square.letter_mult;
                advance(
                    self.kwg.nodes[at_node],
                    rest,
                    lo,
                    hi,
                    sum + points,
                    mult,
                    fixed + cross_mult * points,
                    slots,
                );
            }
        }
        if let Some(rest) = hand.take(26) {
            let mut letters = allowed;
            while letters != 0 {
                let letter = letters.trailing_zeros() as u8;
                letters &= letters - 1;
                let at_node = base + (siblings & ((1 << letter) - 1)).count_ones() as usize;
                slots[at] = square.slot | 32 | u16::from(letter - 1);
                advance(
                    self.kwg.nodes[at_node],
                    rest,
                    lo,
                    hi,
                    sum,
                    mult,
                    fixed,
                    slots,
                );
            }
        }
    }
}
#[derive(Clone, Copy)]
struct Play {
    slots: [u16; 7],
    count: usize,
    length: usize,
    sum: i32,
    mult: i32,
    cross: i32,
}
impl Default for Play {
    fn default() -> Self {
        Self {
            slots: [0; 7],
            count: 0,
            length: 0,
            sum: 0,
            mult: 1,
            cross: 0,
        }
    }
}

pub fn nonplacements(rack: Rack, bag: usize, mut emit: impl FnMut(Action)) {
    emit(Action::Pass);
    if bag < 7 {
        return;
    }
    fn visit(start: usize, r: &Rack, x: &mut Rack, f: &mut impl FnMut(Action)) {
        for i in start..27 {
            if x[i] < r[i] {
                x[i] += 1;
                f(Action::Exchange(*x));
                visit(i, r, x, f);
                x[i] -= 1
            }
        }
    }
    visit(0, &rack, &mut [0; 27], &mut emit)
}
#[derive(Default)]
pub struct Packer(BTreeMap<Action, (i32, u64)>);
impl Packer {
    pub fn add(&mut self, a: Action, score: i32, worlds: u64) {
        let e = self.0.entry(a).or_insert((score, 0));
        assert_eq!(e.0, score);
        assert_eq!(e.1 & worlds, 0, "duplicate action");
        e.1 |= worlds
    }
    pub fn finish(self) -> Vec<PackedMove> {
        self.0
            .into_iter()
            .map(|(action, (score, worlds))| {
                let consumed = action.consumed();
                PackedMove {
                    action,
                    score,
                    worlds,
                    consumed,
                }
            })
            .collect()
    }
}
pub fn generate(kwg: &Kwg, board: &[u8; 225], racks: &[Rack], bag: usize) -> Vec<PackedMove> {
    assert!(racks.len() <= 64);
    let p = Prepared::new(kwg, board);
    // A single observed rack has no overlapping worlds to merge. Sort compact
    // rows once before attaching leaves, preserving the canonical action order.
    if let [rack] = racks {
        assert!(rack.iter().map(|&x| usize::from(x)).sum::<usize>() <= 7);
        let hand = Hand::from(*rack);
        let mut rows = Vec::new();
        for lane in 0..30 {
            p.walk_lane(lane, hand, |action, score, _| rows.push((action, score)));
        }
        nonplacements(*rack, bag, |action| rows.push((action, 0)));
        rows.sort_unstable_by_key(|row| row.0);
        debug_assert!(rows.windows(2).all(|pair| pair[0].0 != pair[1].0));
        return rows
            .into_iter()
            .map(|(action, score)| PackedMove {
                action,
                score,
                consumed: action.consumed(),
                worlds: 1,
            })
            .collect();
    }
    let mut groups = BTreeMap::new();
    for (i, &r) in racks.iter().enumerate() {
        assert!(r.iter().map(|&x| x as usize).sum::<usize>() <= 7);
        *groups.entry(r).or_insert(0u64) |= 1 << i
    }
    let mut packed = Packer::default();
    for (rack, mask) in groups {
        let hand = Hand::from(rack);
        for lane in 0..30 {
            p.walk_lane(lane, hand, |a, score, _| packed.add(a, score, mask))
        }
        nonplacements(rack, bag, |a| packed.add(a, 0, mask))
    }
    packed.finish()
}
