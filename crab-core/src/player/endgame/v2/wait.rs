//! What a mover with one or two tiles can still get while the other side's
//! last tile fits nowhere. The other side can only pass, so two tiles are
//! played together, one after the other, or not at all.
use super::board::Plate;
use super::lists::Lists;
use super::look::{Hand, NONE, by_set, lanes_of, place};
use super::strips::{self, Bounds, LEAST, Strips};
use super::tiles::{Move, Pool, Tiles};

/// One position of a mover against a last tile that has no square.
pub(super) struct Wait {
    pub(super) ready: bool,
    pub(super) rack: Tiles,
    pub(super) hand: Hand,
    /// By a set of the rack, the best score of a play of just those tiles.
    pub(super) outs: [i16; 128],
    pub(super) strips: Strips,
    bounds: Bounds,
}

impl Default for Wait {
    fn default() -> Self {
        Self { ready: false, rack: Tiles::default(), hand: Hand::default(), outs: [NONE; 128], strips: Strips::default(), bounds: Bounds::default() }
    }
}

/// The best the mover can get on a board where two tiles score `pair`
/// together and `alone` each by itself, from the spread now to the end.
///
/// A second tile that joins the first in a word scores no more than both
/// played there together: that is a play of its own, with the same words and
/// the first tile's bonus as well. Otherwise it scores as if the first were
/// not there.
fn best(pair: i32, alone: [i32; 2], keeps: [i32; 2], points: i32) -> i32 {
    let both = |i: usize| alone[i] + (alone[1 - i].max(pair) + 2 * points).max(points - keeps[1 - i]);
    (points - keeps[0] - keeps[1]).max(pair + 2 * points).max(both(0)).max(both(1))
}

impl Wait {
    /// `ply` of `lists` holds all moves of `rack`.
    pub(super) fn read(&mut self, pool: &Pool, board: &Plate, lists: &Lists, ply: usize, rack: Tiles) {
        self.ready = true;
        self.rack = rack;
        self.hand = Hand::new(pool, rack.bits);
        self.outs = by_set(lists.rows(ply), rack.bits);
        self.strips.read(board);
    }

    /// No more than what the mover adds to the spread after `m`, which
    /// leaves it one or two tiles, when that is at most `limit`. `points` are the
    /// last tile's. `ply` of `lists` is free to use.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn most(&mut self, lists: &mut Lists, pool: &Pool, board: &mut Plate, ply: usize, m: &Move, points: i32, limit: i32) -> Option<i32> {
        let bits = m.leave.bits;
        let count = m.leave.count() as usize;
        debug_assert!((1..3).contains(&count));
        let low = bits & bits.wrapping_neg();
        // Of two equal tiles either one is the lower.
        let ones = [pool.without(m.leave, bits ^ low), pool.without(m.leave, low)];
        let keeps = ones.map(|t| i32::from(t.points));
        let before = |bits: u32| i32::from(self.outs[place(bits, self.rack.bits)]);
        let mut can = (before(bits), ones.map(|t| before(t.bits)));
        let best = |(pair, alone): (i32, [i32; 2])| if count == 1 { (points - i32::from(m.leave.points)).max(pair + 2 * points) } else { best(pair, alone, keeps, points) };
        if best(can) > limit {
            return None;
        }
        if m.play.is_pass() {
            return Some(best(can));
        }
        let hand = self.hand.only(bits);
        // Takes a lane in if that changes nothing.
        let mut takes = |by: &[i16; 8]| {
            let one = if count == 2 { i32::from(by[1]) } else { i32::from(LEAST) };
            let now = (can.0.max(i32::from(by[count])), can.1.map(|a| a.max(one)));
            let fine = best(now) <= limit;
            if fine {
                can = now;
            }
            fine
        };
        let mut open = 0;
        self.strips.after(m.play, &hand, &mut self.bounds);
        for (lane, by) in self.bounds.each() {
            open |= u32::from(!takes(by)) << lane;
        }
        if open == 0 {
            return Some(best(can));
        }
        let mark = board.push(m.play);
        board.settle();
        let (lanes, changed) = board.since(&mark);
        open &= lanes;
        for lane in lanes_of(open) {
            if takes(&strips::now(board, lane, changed[lane], &hand)) {
                open &= !(1 << lane);
            }
        }
        if open != 0 {
            for lane in lanes_of(lists.known_lanes(board, ply, open, bits)) {
                lists.walk_lane(pool, board, ply, lane, bits);
            }
            let rows = lists.rows(ply);
            for (&need, &score) in rows.need().iter().zip(rows.score()) {
                let score = i32::from(score);
                if need == bits {
                    can.0 = can.0.max(score);
                }
                for (one, best) in ones.iter().zip(&mut can.1) {
                    if need == one.bits {
                        *best = (*best).max(score);
                    }
                }
            }
        }
        board.pop(m.play, mark);
        let most = best(can);
        (most <= limit).then_some(most)
    }
}
