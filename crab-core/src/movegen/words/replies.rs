//! What earlier searches of a rack say about the next one.
//!
//! The boards of one search descend from a common root and differ from it in a
//! few lanes. The best reply of a rack on one of them bounds every lane that
//! still stands as at the root, for as long as the root lasts. Bounds per lane
//! that outlive a move are also in Macondo and MAGPIE.
use super::{
    Action, Best, Kwg, NO_ROOF, Prepared, RackHands, SCRATCH, Scratch, SquareCredits, Subsets, fill,
    hands::eighths, penalized, scan, tiles_left,
};
use crate::{Rack, klv::{Klv, Statics}, lanes::LaneSet};

/// A rack ready to be searched, with the leaves of one band of bags.
struct Ready {
    rack: Rack,
    /// `tiles_left::band`.
    band: usize,
    /// The tiles in the order of `klv::ORDER`, five bits each.
    key: u64,
    subsets: Subsets,
    exchange_or_pass: Best,
    /// Belongs to another rack while `filled` is false.
    hands: Box<RackHands>,
    filled: bool,
    /// When it was last asked for.
    used: u64,
}

impl Ready {
    fn new(rack: &Rack, band: usize, leaves: Statics) -> Self {
        let subsets = Subsets::klv(rack, leaves);
        let mut ready =
            Self { rack: *rack, band, key: 0, exchange_or_pass: subsets.nonplacement(7), subsets, hands: Default::default(), filled: false, used: 0 };
        ready.name();
        ready
    }

    fn turn_into(&mut self, rack: &Rack, band: usize, leaves: Statics) {
        self.rack = *rack;
        self.band = band;
        self.subsets = Subsets::klv(rack, leaves);
        self.exchange_or_pass = self.subsets.nonplacement(7);
        self.filled = false;
        self.name();
    }

    fn name(&mut self) {
        self.key = self.subsets.tiles[..self.subsets.n].iter().fold(1, |key, &tile| key << 5 | u64::from(tile));
    }

    fn nonplacement(&self, bag: usize) -> Best {
        if bag >= 7 { self.exchange_or_pass } else { self.subsets.pass() }
    }

    fn hands(&mut self, kwg: &Kwg) -> &RackHands {
        let map = kwg.word_map();
        if !self.filled || self.hands.lexicon != map.id() {
            fill(&mut self.hands, map, &self.subsets, 1..=self.subsets.n);
            self.filled = true;
        }
        &self.hands
    }

    /// Adjusted winners need not be reusable across score bands, but the
    /// rack's leave table survives that change.
    fn best_mapped(&self, prepared: &Prepared<'_>, bag: usize, plane: &SquareCredits) -> Best {
        penalized(prepared, &self.subsets, bag, self.nonplacement(bag), plane.penalty(Action::Pass), |a| plane.penalty(a))
    }
}

/// The best placement of an earlier search, on root lanes only.
#[derive(Clone, Copy, Default)]
struct Winner {
    equity: f32,
    /// The lanes that make the placement what it is. None for no winner.
    needs: u32,
    /// Lanes where nothing beats it at the root, also not on the tie break.
    clean: u32,
    score: i16,
    slots: [u16; 7],
}

/// What a rack's searches proved about the root's lanes. Two cache lines.
#[derive(Clone, Copy)]
#[repr(C, align(64))]
struct Known {
    /// The rack and the class of the bag. A bag of another class values the
    /// same placements differently.
    key: u64,
    winners: [Winner; 2],
    /// No placement on the lane is worth more, in eighths.
    roofs: [i16; 30],
}
const _: () = assert!(size_of::<Known>() == 128);

impl Known {
    fn new(key: u64) -> Self {
        Self { key, winners: Default::default(), roofs: NO_ROOF }
    }

    /// The rack's best action on a board that differs from the root in the
    /// `dirty` lanes at most.
    fn best(&mut self, ready: &mut Ready, prepared: &Prepared<'_>, bag: usize, dirty: u32) -> Best {
        let mut winner = ready.nonplacement(bag);
        let mut lanes = LaneSet::ALL.0;
        for old in &self.winners {
            if old.needs != 0 && old.needs & dirty == 0 {
                // It remains legal with the same score, and still beats every
                // placement on its clean lanes.
                winner.offer(Action::Place(old.slots), i32::from(old.score), old.equity);
                lanes &= !old.clean | dirty;
            }
        }
        if lanes != 0 {
            let mut roofs = self.roofs;
            for lane in LaneSet(dirty).iter() {
                roofs[lane] = i16::MAX;
            }
            let map = prepared.kwg.word_map();
            let hands = ready.hands(prepared.kwg);
            winner = SCRATCH.with_borrow_mut(|scratch| {
                scratch.select_map(map);
                let Scratch { lanes: boards, queue, pending, .. } = scratch;
                scan(&prepared.cells, map, hands, &tiles_left::by_played(bag), boards, queue, pending, winner, lanes, &roofs, None)
            });
        }
        let clean = LaneSet::ALL.0 & !dirty;
        let roof = eighths(winner.equity);
        for lane in LaneSet(clean).iter() {
            self.roofs[lane] = self.roofs[lane].min(roof);
        }
        if let Action::Place(slots) = winner.action {
            self.remember(slots, winner, clean, dirty);
        }
        winner
    }

    fn remember(&mut self, slots: [u16; 7], winner: Best, clean: u32, dirty: u32) {
        let first = usize::from(slots[0] >> 6) - 1;
        let (row, column) = (1 << (first / 15), 1 << (15 + first % 15));
        let needs = if slots[1] == 0 {
            row | column
        } else if (usize::from(slots[1] >> 6) - 1) / 15 == first / 15 {
            row
        } else {
            column
        };
        if needs & dirty != 0 {
            return;
        }
        if let Some(old) = self.winners.iter_mut().find(|old| old.needs != 0 && old.slots == slots) {
            old.clean |= clean;
            return;
        }
        // The two best plays of the root answer most boards.
        let [a, b] = &mut self.winners;
        let worse = if a.needs == 0 || b.needs != 0 && a.equity < b.equity { a } else { b };
        if worse.needs == 0 || worse.equity < winner.equity {
            *worse = Winner { equity: winner.equity, needs, clean, score: winner.score as i16, slots };
        }
    }
}

/// Replies of one rack to boards of one root.
pub(crate) struct CommonReplies {
    rack: Rack,
    klv: Klv,
    /// One for each band of bags asked about: root moves that take different
    /// numbers of tiles can end in different ones.
    ready: Vec<Ready>,
    known: Vec<(usize, Known)>,
}

impl CommonReplies {
    pub(crate) fn new(rack: &Rack, klv: &Klv) -> Self {
        Self { rack: *rack, klv: klv.clone(), ready: Vec::new(), known: Vec::new() }
    }

    /// The best action with `bag` tiles left to draw, on a board that differs
    /// from the root in the `dirty` lanes at most.
    pub(crate) fn best(&mut self, prepared: &Prepared<'_>, bag: usize, dirty: u32) -> Best {
        crate::profile_scope!(Movegen);
        let band = tiles_left::band(bag);
        let ready = self.ready.iter().position(|ready| ready.band == band).unwrap_or_else(|| {
            self.ready.push(Ready::new(&self.rack, band, self.klv.statics(bag)));
            self.ready.len() - 1
        });
        let class = tiles_left::class(bag);
        let at = self.known.iter().position(|known| known.0 == class).unwrap_or_else(|| {
            self.known.push((class, Known::new(0)));
            self.known.len() - 1
        });
        self.known[at].1.best(&mut self.ready[ready], prepared, bag, dirty)
    }
}

/// Replies of any rack to boards of one root, for one thread. Most racks of a
/// search come back in a later world, even at its last reply. Of those the
/// table keeps two cache lines. The next moves of the same world ask for the
/// last few racks again, so those stay ready to be searched.
pub(crate) struct Replies {
    ready: Vec<Ready>,
    clock: u64,
    known: Box<[Known]>,
}

impl Replies {
    const READY: usize = 8;
    const KNOWN_BITS: u32 = 9;

    pub(crate) fn new() -> Self {
        Self { ready: Vec::with_capacity(Self::READY), clock: 0, known: vec![Known::new(0); 1 << Self::KNOWN_BITS].into() }
    }

    /// The rack's place among those ready, with this bag's leaves.
    fn hold(&mut self, rack: &Rack, bag: usize, klv: &Klv) -> usize {
        self.clock += 1;
        let band = tiles_left::band(bag);
        let at = self.ready.iter().position(|ready| ready.rack == *rack && ready.band == band).unwrap_or_else(|| {
            let leaves = klv.statics(bag);
            if self.ready.len() < Self::READY {
                self.ready.push(Ready::new(rack, band, leaves));
                return self.ready.len() - 1;
            }
            let oldest = (0..Self::READY).min_by_key(|&i| self.ready[i].used).unwrap_or(0);
            self.ready[oldest].turn_into(rack, band, leaves);
            oldest
        });
        self.ready[at].used = self.clock;
        at
    }

    /// The best action of `rack` with `bag` tiles left to draw, on a board
    /// that differs from the root in the `dirty` lanes at most.
    pub(crate) fn best(&mut self, prepared: &Prepared<'_>, rack: &Rack, bag: usize, klv: &Klv, dirty: u32) -> Best {
        crate::profile_scope!(Movegen);
        prepared.kwg.word_map().join(klv);
        let at = self.hold(rack, bag, klv);
        let ready = &mut self.ready[at];
        let key = ready.key << 8 | tiles_left::class(bag) as u64;
        let known = &mut self.known[(key.wrapping_mul(0x9e37_79b9_7f4a_7c15) >> (64 - Self::KNOWN_BITS)) as usize];
        if known.key != key {
            *known = Known::new(key);
        }
        known.best(ready, prepared, bag, dirty)
    }

    /// The same under a map of square credits.
    pub(crate) fn best_mapped(&mut self, prepared: &Prepared<'_>, rack: &Rack, bag: usize, klv: &Klv, plane: &SquareCredits) -> Best {
        let at = self.hold(rack, bag, klv);
        self.ready[at].best_mapped(prepared, bag, plane)
    }
}
