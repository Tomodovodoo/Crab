//! What a mover with one or two tiles can still get while the other side's
//! last tile fits nowhere. The other side can only pass, so two tiles are
//! played together, one after the other, or not at all.
use super::board::Plate;
use super::lists::Lists;
use super::look::{NONE, by_set, lanes_of, place, reach, tiles_of};
use super::tiles::{Move, Pool, Tiles};
use crate::movegen::Cell;

/// One position of a mover against a last tile that has no square.
pub(super) struct Wait {
    pub(super) ready: bool,
    pub(super) rack: Tiles,
    /// By a set of the rack, the best score of a play of just those tiles.
    pub(super) outs: [i16; 128],
}

impl Default for Wait {
    fn default() -> Self {
        Self { ready: false, rack: Tiles::default(), outs: [NONE; 128] }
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
    pub(super) fn read(&mut self, lists: &Lists, ply: usize, rack: Tiles) {
        self.ready = true;
        self.rack = rack;
        self.outs = by_set(lists.rows(ply), rack.bits);
    }

    /// No more than what the mover adds to the spread after `m`, which
    /// leaves it one or two tiles, when that is at most `limit`. `points` are the
    /// last tile's. `ply` of `lists` is free to use.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn most(&self, lists: &mut Lists, pool: &Pool, board: &mut Plate, ply: usize, m: &Move, points: i32, limit: i32) -> Option<i32> {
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
        let (letters, tops) = tiles_of(pool, bits);
        let mut matters = |lane: usize, line: &[Cell; 15], changed: u16| {
            let (mut pair, mut alone) = can;
            reach(line, lane, changed, letters, &tops, count, |score, j| {
                if j == count {
                    pair = pair.max(score);
                } else {
                    alone = alone.map(|a| a.max(score));
                }
                0
            });
            let open = best((pair, alone)) > limit;
            if !open {
                can = (pair, alone);
            }
            open
        };
        let mark = board.push(m.play);
        let mut open = board.loosely(m.play, &mut matters);
        if open != 0 {
            board.settle();
            let (lanes, changed) = board.since(&mark);
            open = lanes_of(open & lanes).filter(|&lane| matters(lane, &board.line(lane), changed[lane])).fold(0, |open, lane| open | 1 << lane);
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
