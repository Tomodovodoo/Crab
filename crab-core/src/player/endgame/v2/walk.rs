//! All placements of a set of tiles on one lane, found on the GADDAG.
//!
//! The order of the rows is that of `movegen::Prepared::walk_lane`: by the
//! anchor that owns the play, then depth first, each letter before the blank
//! that stands for it. It does not depend on the tiles, so the rows a smaller
//! rack can play are, in order, a filter of a larger one's.
use super::rows::Rows;
use super::tiles::{BLANK, Play, Pool};
use crate::movegen::{Cell, fan::Fan};
use crate::referee::VALUES;

/// A square as a walk needs it. Those past the ends are all zero: empty, and
/// closed to every letter.
#[derive(Clone, Copy, Default)]
struct Spot {
    /// Letters some tile of the pool can put here.
    open: u32,
    /// The letter on it, 1 to 26, or 0.
    letter: u8,
    value: u8,
    anchor: bool,
    /// It has a perpendicular neighbour.
    cross: bool,
    times: i16,
    word_times: i16,
    /// The perpendicular word's tiles, times the word bonus.
    fixed: i16,
    /// `word_times` where a perpendicular word counts the new tile too.
    again: i16,
}

/// What has been placed on the way to a node.
#[derive(Clone, Copy)]
struct Laid {
    tiles: u64,
    need: u32,
    /// Letters still held, the blank as 27.
    held: u32,
    squares: u32,
    count: u32,
    sum: i32,
    times: i32,
    cross: i32,
}

/// A node at an empty square with the letters left to try there.
#[derive(Clone, Copy)]
struct Frame {
    laid: Laid,
    node: u32,
    natural: u32,
    blank: u32,
    position: u8,
    right: bool,
}

pub(super) const LETTERS: u32 = 0x7fffffe;
pub(super) const VALUE: [u8; 32] = {
    let mut v = [0; 32];
    let mut i = 0;
    while i < 26 {
        v[i + 1] = VALUES[i];
        i += 1;
    }
    v
};
/// Letter and word bonus by lane and position.
pub(super) const BONUS: [[(i16, i16); 15]; 30] = {
    let mut b = [[(1, 1); 15]; 30];
    let mut lane = 0;
    while lane < 30 {
        let mut p = 0;
        while p < 15 {
            let q = if lane < 15 { lane * 15 + p } else { p * 15 + lane - 15 };
            let (letter, word) = crate::referee::premium_at(q as u8);
            b[lane][p] = (letter as i16, word as i16);
            p += 1;
        }
        lane += 1;
    }
    b
};

/// Every placement of `rack`'s tiles on `lane`, appended to `out`. `cells`
/// are the lane's axis. A square no tile of the pool can fill counts as
/// closed, whatever else its cell says.
pub(super) fn walk(fan: &Fan, pool: &Pool, cells: &[Cell; 225], lane: usize, rack: u32, out: &mut Rows) {
    #[cfg(target_arch = "x86_64")]
    if super::lists::fast() {
        #[target_feature(enable = "popcnt,bmi1,bmi2")]
        fn quick(fan: &Fan, pool: &Pool, cells: &[Cell; 225], lane: usize, rack: u32, out: &mut Rows) {
            body(fan, pool, cells, lane, rack, out);
        }
        // SAFETY: `fast` saw these features on this processor.
        return unsafe { quick(fan, pool, cells, lane, rack, out) };
    }
    body(fan, pool, cells, lane, rack, out);
}

/// The empty positions at either end of the runs through `taken`: with the
/// squares that changed, the ones a new play covers.
pub(in crate::player) fn beside(cells: &[Cell; 225], lane: usize, taken: u32) -> u32 {
    let (first, step) = if lane < 15 { (lane * 15, 1) } else { (lane - 15, 15) };
    let full = |p: usize| cells[first + step * p].tile != 0;
    let (mut out, mut left) = (0, taken);
    while left != 0 {
        let p = left.trailing_zeros() as usize;
        left &= left - 1;
        let (mut a, mut b) = (p, p);
        while a > 0 && full(a) {
            a -= 1;
        }
        while b < 14 && full(b) {
            b += 1;
        }
        out |= u32::from(!full(a)) << a | u32::from(!full(b)) << b;
    }
    out
}

struct Walk<'a> {
    fan: &'a Fan,
    pool: &'a Pool,
    /// Positions 1 to 15; a power of two so that `& 31` needs no check.
    spots: [Spot; 32],
    lane: u32,
    /// Whether the anchor's one-tile plays belong to this lane.
    single: bool,
    /// The most tiles a play can have.
    most: u32,
    out: &'a mut Rows,
}

impl Walk<'_> {
    #[inline(always)]
    fn emit(&mut self, laid: &Laid) {
        let score = laid.sum * laid.times + laid.cross + if laid.count == 7 { 50 } else { 0 };
        self.out.push(laid.need, score, self.pool.points(laid.need), Play::new(self.lane, laid.squares, laid.tiles));
    }

    /// The frame at an empty square, if some letter goes there.
    #[inline(always)]
    fn frame(&self, laid: &Laid, node: u32, position: usize, right: bool) -> Option<Frame> {
        let mut open = self.fan.letters(node) & self.spots[position & 31].open;
        if laid.count + 1 >= self.most {
            if laid.count == self.most {
                return None;
            }
            // The last tile must end the word, unless tiles follow it.
            let beyond = if right { position + 1 } else { position.wrapping_sub(1) };
            if self.spots[beyond & 31].letter == 0 {
                open &= self.fan.ends(node);
            }
        }
        let natural = open & laid.held;
        let blank = if laid.held >> BLANK != 0 { open } else { 0 };
        (natural | blank != 0)
            .then_some(Frame { laid: *laid, node, natural, blank, position: position as u8, right })
    }

    /// Onward to the right from `position`: through the tiles there, noting
    /// a word that ends after them, to the next empty square.
    #[inline(always)]
    fn rightward(&mut self, mut laid: Laid, mut node: u32, mut position: usize) -> Option<Frame> {
        while self.spots[position & 31].letter != 0 {
            let spot = self.spots[position & 31];
            let letter = u32::from(spot.letter);
            if self.fan.letters(node) >> letter & 1 == 0 {
                return None;
            }
            laid.sum += i32::from(spot.value);
            position += 1;
            if self.fan.ends(node) >> letter & 1 != 0 && self.spots[position & 31].letter == 0 && (laid.count != 1 || self.single) {
                self.emit(&laid);
            }
            node = self.fan.after(node, letter);
            if node == 0 {
                return None;
            }
        }
        self.frame(&laid, node, position, true)
    }
}

#[inline(always)]
fn body(fan: &Fan, pool: &Pool, cells: &[Cell; 225], lane: usize, rack: u32, out: &mut Rows) {
    let mut walk = Walk { fan, pool, spots: [Spot::default(); 32], lane: lane as u32, single: true, most: rack.count_ones().min(7), out };
    let (first, step) = if lane < 15 { (lane * 15, 1) } else { (lane - 15, 15) };
    for (i, (spot, bonus)) in walk.spots[1..16].iter_mut().zip(&BONUS[lane]).enumerate() {
        let c = &cells[first + i * step];
        *spot = if c.tile != 0 {
            let letter = c.tile & 127;
            Spot { letter, value: if c.tile & 128 != 0 { 0 } else { VALUE[letter as usize & 31] }, ..Spot::default() }
        } else {
            Spot {
                open: c.mask & pool.letters,
                anchor: c.anchor,
                cross: c.cross,
                times: bonus.0,
                word_times: bonus.1,
                fixed: i16::from(c.cross_score) * bonus.1,
                again: if c.cross { bonus.1 } else { 0 },
                ..Spot::default()
            }
        };
    }
    let held = pool.letters_of(rack);
    let reach = if held >> BLANK != 0 { LETTERS } else { held };
    let none = Laid { tiles: 0, need: 0, held, squares: 0, count: 0, sum: 0, times: 1, cross: 0 };
    let idle = Frame { laid: none, node: 0, natural: 0, blank: 0, position: 0, right: false };
    // Each step opens at most two frames and closes its own when it was the
    // last: seven tiles never hold more than fifteen.
    let mut stack = [idle; 16];
    for anchor in 1..16 {
        let spot = walk.spots[anchor];
        if !spot.anchor || spot.open & reach == 0 {
            continue;
        }
        walk.single = lane < 15 || !spot.cross;
        let mut depth = 0;
        let (mut node, mut laid) = (Fan::ROOT, none);
        let mut turn = anchor;
        let mut limit = 0;
        if walk.spots[anchor - 1].letter != 0 {
            // The empty square before a run on the left is another anchor, so
            // this one owns no play further left. Read the run once and go on
            // to the right.
            let mut p = anchor - 1;
            while walk.spots[p].letter != 0 {
                node = fan.step(node, u32::from(walk.spots[p].letter));
                laid.sum += i32::from(walk.spots[p].value);
                p -= 1;
            }
            node = fan.step(node, 0);
            if let Some(frame) = walk.frame(&laid, node, anchor, true) {
                stack[0] = frame;
                depth = 1;
            }
        } else {
            // A play through the run on the right holds all of it. Start at
            // its far end, where one path screens every beginning.
            turn = anchor + 1;
            while walk.spots[turn].letter != 0 {
                turn += 1;
            }
            for spot in walk.spots[anchor + 1..turn].iter().rev() {
                node = fan.step(node, u32::from(spot.letter));
                laid.sum += i32::from(spot.value);
            }
            limit = anchor - 1;
            while limit != 0 && !walk.spots[limit].anchor && walk.spots[limit].open != 0 {
                limit -= 1;
            }
            if let Some(frame) = walk.frame(&laid, node, anchor, false) {
                stack[0] = frame;
                depth = 1;
            }
        }
        while depth != 0 {
            let frame = &mut stack[(depth - 1) & 15];
            let (letter, unit) = if frame.natural != 0 {
                let letter = frame.natural.trailing_zeros();
                frame.natural &= frame.natural - 1;
                (letter, letter)
            } else {
                let letter = frame.blank.trailing_zeros();
                frame.blank &= frame.blank - 1;
                (letter, BLANK)
            };
            if frame.natural | frame.blank == 0 {
                depth -= 1;
            }
            let (from, node, position, right) = (frame.laid, frame.node, usize::from(frame.position), frame.right);
            let spot = walk.spots[position & 31];
            let points = if unit == BLANK { 0 } else { i32::from(VALUE[letter as usize & 31]) * i32::from(spot.times) };
            let bit = pool.next(from.need, unit);
            let more = rack & pool.group(unit) & bit.wrapping_shl(1) != 0;
            let code = u64::from(letter - 1 | u32::from(unit == BLANK) << 5);
            let laid = Laid {
                tiles: if right { from.tiles | code << (6 * from.count) } else { from.tiles << 6 | code },
                need: from.need | bit,
                held: from.held & !(u32::from(!more) << unit),
                squares: from.squares | 1 << (position - 1),
                count: from.count + 1,
                sum: from.sum + points,
                times: from.times * i32::from(spot.word_times),
                cross: from.cross + i32::from(spot.fixed) + i32::from(spot.again) * points,
            };
            let ends = fan.ends(node) >> letter & 1 != 0;
            // Nothing is placed after the last tile, so its node is not read.
            let last = laid.count == walk.most;
            if right {
                let empty = walk.spots[(position + 1) & 31].letter == 0;
                if ends && empty && (laid.count != 1 || walk.single) {
                    walk.emit(&laid);
                }
                if last && empty {
                    continue;
                }
                let next = fan.after(node, letter);
                if next != 0
                    && let Some(frame) = walk.rightward(laid, next, position + 1)
                {
                    stack[depth & 15] = frame;
                    depth += 1;
                }
            } else {
                // Squares left of an anchor with no tile beside it are empty.
                if ends && position + 1 != turn && (laid.count != 1 || walk.single) {
                    walk.emit(&laid);
                }
                if last {
                    continue;
                }
                let next = fan.after(node, letter);
                if next == 0 {
                    continue;
                }
                if position - 1 > limit
                    && let Some(frame) = walk.frame(&laid, next, position - 1, false)
                {
                    stack[depth & 15] = frame;
                    depth += 1;
                }
                if fan.letters(next) & 1 != 0 && turn < 16 {
                    let next = fan.after(next, 0);
                    if next != 0
                        && let Some(frame) = walk.rightward(laid, next, turn)
                    {
                        stack[depth & 15] = frame;
                        depth += 1;
                    }
                }
            }
        }
    }
}
