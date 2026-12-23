//! The single best action by static equity, for rollouts.
//!
//! `best` is the entry point. `walk` and `exhaustive` are the slower searches
//! it is checked against.
//!
//! Equity is `score as f32 + placed + term(leave)`, where the caller's `term`
//! values the tiles kept and `placed` the tiles a placement leaves in the bag
//! (`tiles_left`, zero for passes and exchanges). Ties go to the smallest `Action`, the same total order the
//! exhaustive shortlist uses, so pruning cannot change the answer.
//!
//! `walk` values every sub-multiset of the rack once. It then bounds each
//! anchor from above, walks anchors from the highest bound down, and stops at
//! the first anchor whose bound is below the best equity found.
use super::{ACCEPT, ARC, Action, Play, Prepared, VALUE, nonplacements, premium, step, tiles_left, value};
use crate::Rack;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Best {
    pub action: Action,
    pub score: i32,
    pub equity: f32,
}

impl Best {
    /// Higher equity first, then the smaller action.
    pub(super) fn offer(&mut self, action: Action, score: i32, equity: f32) {
        if equity
            .total_cmp(&self.equity)
            .then_with(|| self.action.cmp(&action))
            .is_gt()
        {
            *self = Best {
                action,
                score,
                equity,
            };
        }
    }
}

/// Every legal action, valued one at a time. The reference for `best`.
pub fn exhaustive(
    prepared: &Prepared<'_>,
    rack: &Rack,
    bag: usize,
    term: impl Fn(&Rack) -> f32,
) -> Best {
    let mut best = Best {
        action: Action::Pass,
        score: 0,
        equity: term(rack),
    };
    let placed = tiles_left::by_played(bag);
    for lane in 0..30 {
        prepared.walk_lane(lane, *rack, |action, score, leave: Rack| {
            let placed = placed[usize::from(action.consumed().iter().sum::<u8>())];
            best.offer(action, score, score as f32 + placed + term(&leave))
        });
    }
    nonplacements(*rack, bag, |action| {
        if let Action::Exchange(tiles) = action {
            let mut leave = *rack;
            for (kept, n) in leave.iter_mut().zip(tiles) {
                *kept -= n;
            }
            best.offer(action, 0, term(&leave));
        }
    });
    best
}

/// The rack as up to seven numbered tiles, with the caller's term for the
/// tiles kept after playing any subset of them.
#[derive(Clone, Copy)]
pub(super) struct Subsets {
    pub n: usize,
    pub full: u8,
    /// Physical tile in each slot, in the order of `klv::ORDER`: falling face
    /// value, then letter, blanks last.
    pub tiles: [u8; 7],
    /// First slot of each physical tile.
    pub base: [u8; 27],
    /// Rank of the tiles in each slot mask among multisets of that size.
    pub ranks: [u32; 128],
    /// `term` of the tiles kept, indexed by the kept-slot mask.
    pub table: [f32; 128],
    /// The best kept-tile value after playing exactly t tiles.
    pub kept_best: [f32; 8],
    /// A dictionary's masks for the tiles in each slot mask of up to
    /// `klv::DENSE` slots, and its identity, where the leaves came with them.
    pub words: Option<([u32; 128], usize)>,
}

impl Subsets {
    pub fn new(rack: &Rack, term: impl Fn(&Rack) -> f32) -> Self {
        Self::with_table(rack, |tiles, _| {
            let mut table = [0.0; 128];
            let mut leaves = [[0u8; 27]; 128];
            for (slot, &tile) in tiles.iter().enumerate() {
                let (low, high) = leaves.split_at_mut(1 << slot);
                for (leave, out) in low.iter().zip(high) {
                    *out = *leave;
                    out[usize::from(tile)] += 1;
                }
            }
            for (worth, leave) in table[..1 << tiles.len()].iter_mut().zip(&leaves) {
                *worth = term(leave);
            }
            table
        })
    }

    pub(super) fn klv(rack: &Rack, klv: crate::klv::Statics) -> Self {
        let mut words = None;
        let mut subsets = Self::with_table(rack, |tiles, ranks| {
            let (values, masks) = klv.subsets(tiles, ranks);
            words = masks;
            values
        });
        subsets.words = words;
        subsets
    }

    /// The empty bag's term: going out collects the other rack's `theirs`
    /// points twice, and staying in costs the kept points twice plus ten.
    pub(super) fn last(rack: &Rack, theirs: i32) -> Self {
        Self::with_table(rack, |tiles, _| {
            let mut table = [-10f32; 128];
            for (i, &tile) in tiles.iter().enumerate() {
                let points = 2. * f32::from(crate::referee::VALUES[usize::from(tile)]);
                let (low, high) = table.split_at_mut(1 << i);
                for (kept, out) in low.iter().zip(high) {
                    *out = kept - points;
                }
            }
            table[0] = (2 * theirs) as f32;
            table
        })
    }

    /// The rack with every leave worth nothing.
    pub(super) fn plain(rack: &Rack) -> Self {
        Self::with_table(rack, |_, _| [0.; 128])
    }

    #[inline]
    fn with_table(rack: &Rack, values: impl FnOnce(&[u8], &[u32; 128]) -> [f32; 128]) -> Self {
        let mut base = [0u8; 27];
        let mut tiles = [0u8; 7];
        let mut n = 0;
        for &tile in &crate::klv::ORDER {
            let tile = usize::from(tile);
            base[tile] = n as u8;
            for _ in 0..rack[tile] {
                assert!(n < 7, "rack holds more than seven tiles");
                tiles[n] = tile as u8;
                n += 1;
            }
        }
        let full = ((1u16 << n) - 1) as u8;
        let ranks = crate::klv::ranks(&tiles[..n]);
        let table = values(&tiles[..n], &ranks);
        let mut kept_best = [f32::NEG_INFINITY; 8];
        for (kept, &worth) in table[..=usize::from(full)].iter().enumerate() {
            let best = &mut kept_best[(n - usize::from(crate::klv::SIZE[kept])) & 7];
            if worth > *best {
                *best = worth;
            }
        }
        Self {
            n,
            full,
            tiles,
            base,
            ranks,
            table,
            kept_best,
            words: None,
        }
    }

    /// The better of passing and, with seven tiles in the bag, any exchange.
    pub fn nonplacement(&self, bag: usize) -> Best {
        let mut best = self.pass();
        if bag >= 7 {
            // `total_cmp` on integers, so the maximum needs no branches.
            let key = |x: f32| {
                let bits = x.to_bits() as i32;
                bits ^ ((bits >> 31) as u32 >> 1) as i32
            };
            let kept = &self.table[..usize::from(self.full)];
            let top = kept.iter().fold(key(best.equity), |top, &x| top.max(key(x)));
            for (kept, &equity) in kept.iter().enumerate() {
                if key(equity) == top {
                    best.offer(self.exchange(kept as u8), 0, equity);
                }
            }
        }
        best
    }

    pub(super) fn pass(&self) -> Best {
        Best {
            action: Action::Pass,
            score: 0,
            equity: self.table[usize::from(self.full)],
        }
    }

    pub(super) fn exchanges(&self, bag: usize, mut offer: impl FnMut(Action, f32)) {
        if bag >= 7 {
            for kept in 0..self.full {
                offer(self.exchange(kept), self.table[usize::from(kept)]);
            }
        }
    }

    fn exchange(&self, kept: u8) -> Action {
        let mut exchanged = [0u8; 27];
        let mut mask = self.full ^ kept;
        while mask != 0 {
            exchanged[self.tiles[mask.trailing_zeros() as usize] as usize] += 1;
            mask &= mask - 1;
        }
        Action::Exchange(exchanged)
    }
}

/// The rack as up to seven numbered tiles. Copies of a tile are taken in
/// slot order, so `used` identifies the multiset played.
#[derive(Clone, Copy)]
struct Hand {
    counts: Rack,
    used: u8,
    /// Bits 1..=26 for letters still held as natural tiles.
    natural: u32,
}

struct Search<'a, 'k> {
    prepared: &'a Prepared<'k>,
    rack: Rack,
    /// First slot of each physical tile.
    base: [u8; 27],
    full: u8,
    /// `term` of the tiles kept, indexed by the kept-slot mask.
    table: [f32; 128],
    /// Points for placing t tiles, on top of score plus leave.
    placed: [f32; 8],
    best: Best,
    /// For the anchor being walked: the highest equity any play of at least
    /// this many tiles can reach.
    reach: [f32; 8],
}

impl Search<'_, '_> {
    #[inline(always)]
    fn take(&self, hand: &Hand, physical: usize) -> Option<Hand> {
        let left = hand.counts[physical];
        if left == 0 {
            return None;
        }
        let mut rest = *hand;
        rest.used |= 1 << (self.base[physical] + self.rack[physical] - left);
        rest.counts[physical] = left - 1;
        if left == 1 && physical < 26 {
            rest.natural &= !(2 << physical);
        }
        Some(rest)
    }

    /// Mirrors `Prepared::walk`, with one cut: leave when no play holding at
    /// least the tiles already placed can match the best equity so far.
    #[allow(clippy::too_many_arguments)]
    fn walk(
        &mut self,
        v: bool,
        anchor: usize,
        q: usize,
        forward: bool,
        parent: u32,
        hand: Hand,
        play: Play,
    ) {
        if self.reach[play.count] < self.best.equity {
            return;
        }
        let c = self.prepared.cells[v as usize][q];
        if !forward && q != anchor && c.anchor {
            return;
        }
        let kwg = self.prepared.kwg;
        let base = (parent & ARC) as usize;
        let siblings = kwg.masks[base];
        if c.tile != 0 {
            let bit = 1u32 << (c.tile & 127);
            if siblings & bit != 0 {
                let n = kwg.nodes[base + (siblings & (bit - 1)).count_ones() as usize];
                let mut p = play;
                p.sum += value(c.tile);
                self.next(v, anchor, q, forward, n, hand, p);
            }
            return;
        }
        if play.count >= 7 {
            return;
        }
        let blank = self.take(&hand, 26);
        let (lm, wm) = premium(q);
        let allowed = if blank.is_some() {
            c.mask
        } else {
            c.mask & hand.natural
        };
        let mut letters = siblings & allowed & !1;
        while letters != 0 {
            let bit = letters & letters.wrapping_neg();
            letters ^= bit;
            let letter = bit.trailing_zeros() as usize;
            let n = kwg.nodes[base + (siblings & (bit - 1)).count_ones() as usize];
            for (rest, is_blank) in [(self.take(&hand, letter - 1), false), (blank, true)] {
                let Some(rest) = rest else { continue };
                let mut p = play;
                let points = if is_blank { 0 } else { VALUE[letter] * lm };
                p.sum += points;
                p.mult *= wm;
                if c.cross {
                    p.cross += (i32::from(c.cross_score) + points) * wm;
                }
                p.slots[p.count] =
                    ((q as u16 + 1) << 6) | ((is_blank as u16) << 5) | (letter as u16 - 1);
                p.count += 1;
                self.next(v, anchor, q, forward, n, rest, p);
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn next(
        &mut self,
        v: bool,
        anchor: usize,
        q: usize,
        forward: bool,
        n: u32,
        hand: Hand,
        mut p: Play,
    ) {
        let cells = &self.prepared.cells[v as usize];
        p.length += 1;
        let neighbor = step(q, v, forward);
        if neighbor.is_none_or(|i| cells[i].tile == 0) {
            let end_right = forward || step(anchor, v, true).is_none_or(|i| cells[i].tile == 0);
            if end_right
                && n & ACCEPT != 0
                && p.length >= 2
                && !(v && p.count == 1 && cells[anchor].cross)
            {
                let mut slots = p.slots;
                if !forward {
                    slots[..p.count].reverse();
                }
                let score = p.sum * p.mult + p.cross + if p.count == 7 { 50 } else { 0 };
                let equity = score as f32 + self.placed[p.count] + self.table[usize::from(self.full & !hand.used)];
                self.best.offer(Action::Place(slots), score, equity);
            }
            if !forward && n & ARC != 0 {
                if let (Some(sep), Some(i)) =
                    (self.prepared.kwg.separator(n), step(anchor, v, true))
                {
                    let mut turned = p;
                    turned.slots[..p.count].reverse();
                    self.walk(v, anchor, i, true, sep, hand, turned);
                }
            }
        }
        if n & ARC != 0
            && let Some(i) = neighbor
        {
            self.walk(v, anchor, i, forward, n, hand, p);
        }
    }
}

/// Square index of position `i` in the lane through `anchor`.
fn square(v: bool, anchor: usize, i: usize) -> usize {
    if v {
        i * 15 + anchor % 15
    } else {
        anchor / 15 * 15 + i
    }
}

/// An upper bound on the score of any play of exactly t tiles (index t) that
/// `Prepared::walk` can emit from this anchor; negative infinity when no
/// window of t squares exists.
///
/// Such a play fills `a` empty non-anchor squares directly before the anchor,
/// the anchor, and the next empty squares after it. For each window the bound
/// gives every square the best rack tile its cross-check admits, and
/// separately gives the highest rack tiles to the highest multipliers, and
/// takes the smaller total.
fn score_bounds(
    prepared: &Prepared<'_>,
    v: bool,
    anchor: usize,
    values: &[i32],
    cap: &impl Fn(u32) -> Option<i32>,
) -> [f32; 8] {
    let cells = &prepared.cells[v as usize];
    let at = if v { anchor / 15 } else { anchor % 15 };
    let cell = |i: usize| &cells[square(v, anchor, i)];
    let mut bounds = [f32::NEG_INFINITY; 8];
    // Existing tiles ending just before the anchor join the word.
    let mut before = 0;
    let mut i = at;
    while i > 0 && cell(i - 1).tile != 0 {
        before += value(cell(i - 1).tile);
        i -= 1;
    }
    let mut room = 0;
    while room < at && cell(at - 1 - room).tile == 0 && !cell(at - 1 - room).anchor {
        room += 1;
    }
    'left: for a in 0..=room.min(values.len() - 1) {
        // Per placed square: letter multiplier, word multiplier, cross word
        // (0 or 1) and the best tile value its cross-check admits.
        let mut placed = [(0, 0, 0, 0); 7];
        let mut count = 0;
        let mut existing = if a == 0 { before } else { 0 };
        let mut fixed = 0;
        let mut word = 1;
        let mut end = at - a;
        while count < values.len() {
            // Next empty square, absorbing tiles on the way.
            while end < 15 && cell(end).tile != 0 {
                existing += value(cell(end).tile);
                end += 1;
            }
            if end == 15 {
                break;
            }
            let c = cell(end);
            let Some(best) = cap(c.mask) else {
                if end <= at {
                    continue 'left;
                }
                break;
            };
            let (lm, wm) = premium(square(v, anchor, end));
            placed[count] = (lm, wm, i32::from(c.cross), best);
            count += 1;
            word *= wm;
            if c.cross {
                fixed += i32::from(c.cross_score) * wm;
            }
            end += 1;
            if count <= a {
                continue;
            }
            // Tiles directly after the last placed square join the word.
            let mut tail = 0;
            let mut j = end;
            while j < 15 && cell(j).tile != 0 {
                tail += value(cell(j).tile);
                j += 1;
            }
            let mut weights = [0; 7];
            let mut capped = 0;
            for (weight, &(lm, wm, cross, best)) in weights.iter_mut().zip(&placed[..count]) {
                *weight = lm * (word + cross * wm);
                capped += *weight * best;
            }
            weights[..count].sort_unstable_by(|x, y| y.cmp(x));
            let matched: i32 = weights.iter().zip(values).map(|(w, v)| w * v).sum();
            let score = (existing + tail) * word
                + fixed
                + capped.min(matched)
                + if count == 7 { 50 } else { 0 };
            bounds[count] = bounds[count].max(score as f32);
        }
    }
    bounds
}

/// The best action for `rack` on the prepared board. `term` values the tiles
/// kept and is called once per sub-multiset of the rack. This looks words up
/// in the lexicon's word map; `walk` finds the same action in the GADDAG.
pub fn best(prepared: &Prepared<'_>, rack: &Rack, bag: usize, term: impl Fn(&Rack) -> f32) -> Best {
    super::words::best(prepared, prepared.kwg.word_map(), rack, bag, term)
}

/// `best` by walking the GADDAG from every anchor, highest bound first.
pub fn walk(prepared: &Prepared<'_>, rack: &Rack, bag: usize, term: impl Fn(&Rack) -> f32) -> Best {
    let subsets = Subsets::new(rack, term);
    let Subsets {
        n,
        full,
        tiles,
        base,
        table,
        kept_best,
        ..
    } = subsets;
    let mut search = Search {
        prepared,
        rack: *rack,
        base,
        full,
        table,
        placed: tiles_left::by_played(bag),
        best: subsets.nonplacement(bag),
        reach: [f32::NEG_INFINITY; 8],
    };
    if n == 0 {
        return search.best;
    }

    // Rack tile values, highest first, and the best value a cross-check admits.
    let mut values = [0; 7];
    for (slot, &tile) in tiles[..n].iter().enumerate() {
        values[slot] = if tile == 26 {
            0
        } else {
            VALUE[usize::from(tile) + 1]
        };
    }
    values[..n].sort_unstable_by(|x, y| y.cmp(x));
    let has_blank = rack[26] > 0;
    let cap = |mask: u32| {
        let mut top = has_blank.then_some(0);
        for (letter, &copies) in rack[..26].iter().enumerate() {
            if copies > 0 && mask & (2 << letter) != 0 {
                top = top.max(Some(VALUE[letter + 1]));
            }
        }
        top
    };
    let mut anchors = Vec::with_capacity(96);
    for v in [false, true] {
        for (q, c) in prepared.cells[v as usize].iter().enumerate() {
            if !c.anchor {
                continue;
            }
            let scores = score_bounds(prepared, v, q, &values[..n], &cap);
            let mut reach = [f32::NEG_INFINITY; 8];
            for t in (1..=n).rev() {
                reach[t] = (scores[t] + search.placed[t] + kept_best[t]).max(if t < 7 {
                    reach[t + 1]
                } else {
                    f32::NEG_INFINITY
                });
            }
            reach[0] = reach[1];
            if reach[0] > f32::NEG_INFINITY {
                anchors.push((reach, v, q));
            }
        }
    }
    anchors.sort_unstable_by(|x, y| y.0[0].total_cmp(&x.0[0]));
    let mut natural = 0;
    for (letter, &copies) in rack[..26].iter().enumerate() {
        natural |= u32::from(copies > 0) << (letter + 1);
    }
    let hand = Hand {
        counts: *rack,
        used: 0,
        natural,
    };
    for (reach, v, q) in anchors {
        if reach[0] < search.best.equity {
            break;
        }
        search.reach = reach;
        search.walk(v, q, q, false, prepared.kwg.nodes[1], hand, Play::default());
    }
    search.best
}
