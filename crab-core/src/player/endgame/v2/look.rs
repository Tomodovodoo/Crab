//! What a move leaves to the mover once a known reply lets the other side
//! go out at its next turn. The mover then has one more play at most, and
//! that is nearly always one it could make without the move: only the lanes
//! the move touches are looked at again. Most moves of a side that falls
//! short are answered so, without a position of their own.
use super::board::{Plate, Witness};
use super::last::drop_at;
use super::lists::{Lists, fast};
use super::rows::Rows;
use super::strips::{self, Bounds, LEAST};
use super::tiles::{BLANKS, Move, Play, Pool, Position};
use super::wait::Wait;

/// Ways to go out to rely on.
const DROPS: usize = 6;
/// Nothing is there.
pub(super) const NONE: i16 = i16::MIN / 2;
/// A play that may leave the other side no way out: worth anything.
const OPEN: i16 = i16::MAX / 2;
/// Tables kept at once, by which squares still stand.
const TABLES: usize = 4;

/// By a set of the mover's tiles, the most that a play of some of them is
/// worth less what the other side then scores.
struct Table {
    standing: u32,
    most: [i16; 128],
}

/// One reply, and what the mover has after it before any move.
pub(super) struct Look {
    pub(super) reply: Play,
    /// What there is when the other side only passes.
    wait: Wait,
    /// All plays of the rack: which of its tiles, by place; the score and
    /// twice what is played; the lane and the squares taken.
    set: Vec<u8>,
    worth: Vec<i16>,
    lane: Vec<u8>,
    squares: Vec<u16>,
    drops: Vec<Witness>,
    tables: Vec<Table>,
    bounds: Bounds,
}

/// The places of `bits` among those of `rack`.
#[inline(always)]
fn places<const FAST: bool>(bits: u32, rack: u32) -> u32 {
    #[cfg(target_arch = "x86_64")]
    if FAST {
        // SAFETY: `FAST` comes from `fast`, which saw BMI2.
        return unsafe { std::arch::x86_64::_pext_u32(bits, rack) };
    }
    let (mut found, mut left, mut place) = (0, rack, 0);
    while left != 0 {
        found |= u32::from(bits & left & left.wrapping_neg() != 0) << place;
        left &= left - 1;
        place += 1;
    }
    found
}

pub(super) fn place(bits: u32, rack: u32) -> usize {
    (if fast() { places_fast(bits, rack) } else { places::<false>(bits, rack) }) as usize
}

fn places_fast(bits: u32, rack: u32) -> u32 {
    #[cfg(target_arch = "x86_64")]
    {
        #[target_feature(enable = "bmi2")]
        fn quick(bits: u32, rack: u32) -> u32 {
            places::<true>(bits, rack)
        }
        // SAFETY: only called where `fast` saw BMI2.
        unsafe { quick(bits, rack) }
    }
    #[cfg(not(target_arch = "x86_64"))]
    places::<false>(bits, rack)
}

impl Look {
    pub(super) fn new() -> Self {
        Self {
            reply: Play::PASS,
            wait: Wait::default(),
            set: Vec::new(),
            worth: Vec::new(),
            lane: Vec::new(),
            squares: Vec::new(),
            drops: Vec::new(),
            tables: Vec::new(),
            bounds: Bounds::default(),
        }
    }

    /// Where one last tile goes out on a settled board.
    pub(super) fn drop_one(&mut self, board: &Plate, tile: u8) {
        let mut best = [(-1, 0); DROPS];
        board.each_single(tile, |q, score| {
            if score > best[DROPS - 1].0 {
                let at = best.iter().position(|b| score > b.0).expect("above the last");
                best[at..].rotate_right(1);
                best[at] = (score, q);
            }
        });
        self.drops.clear();
        self.drops.extend(best.iter().filter(|b| b.0 >= 0).map(|&(score, q)| Witness::new(&board.tiles, drop_at(q), score)));
    }

    /// Where several last tiles go out together, of all their plays: the
    /// best few, then others that share no square with the best.
    pub(super) fn drop_all(&mut self, board: &Plate, rows: &Rows, rack: u32) {
        let mut outs: Vec<(i16, usize)> = rows.need().iter().enumerate().filter(|(_, n)| **n == rack).map(|(i, _)| (rows.score()[i], i)).collect();
        outs.sort_unstable_by_key(|&(score, i)| (std::cmp::Reverse(score), i));
        self.drops.clear();
        for (score, i) in outs {
            let out = Witness::new(&board.tiles, rows.play()[i], i32::from(score));
            let near = self.drops.len() < DROPS / 2;
            if self.drops.iter().take(if near { DROPS } else { 1 }).all(|d| if near { !d.same_squares(&out) } else { d.apart(&out) }) {
                self.drops.push(out);
                if self.drops.len() == DROPS {
                    break;
                }
            }
        }
    }

    /// Whether nothing can be said of a move that leaves so many tiles.
    pub(super) fn mute(&self, left: u32) -> bool {
        self.drops.is_empty() && left > 2
    }

    /// `ply` of `lists` holds all plays of the mover at `here`, on the settled
    /// `board` after `reply`. The drops are known.
    pub(super) fn read(&mut self, pool: &Pool, board: &Plate, lists: &Lists, ply: usize, here: &Position, reply: Play) {
        self.reply = reply;
        self.wait.read(pool, board, lists, ply, here.racks[here.turn]);
        self.tables.clear();
        self.set.clear();
        self.worth.clear();
        self.lane.clear();
        self.squares.clear();
        if self.drops.is_empty() {
            return;
        }
        let (rows, rack) = (lists.rows(ply), self.wait.rack.bits);
        self.set.extend(rows.need().iter().map(|&need| place(need, rack) as u8));
        // A gain is the score and what is played.
        self.worth.extend(rows.gain().iter().zip(rows.score()).map(|(&gain, &score)| 2 * gain - score));
        self.lane.extend(rows.play().iter().map(|p| p.lane() as u8));
        self.squares.extend(rows.play().iter().map(|p| p.squares() as u16));
    }

    /// The table for when only the drops in `standing` are sure.
    fn table(&mut self, standing: u32) -> &[i16; 128] {
        if let Some(i) = self.tables.iter().position(|t| t.standing == standing) {
            return &self.tables[i].most;
        }
        let mut most = [NONE; 128];
        let first = &self.drops[standing.trailing_zeros() as usize];
        for i in 0..self.set.len() {
            let (lane, squares) = (usize::from(self.lane[i]), self.squares[i]);
            let worth = self.worth[i];
            let value = if first.free(lane, squares) { worth - first.score as i16 } else { answered(&self.drops, standing, lane, squares, worth) };
            let best = &mut most[usize::from(self.set[i])];
            *best = (*best).max(value);
        }
        // From plays of just these tiles to plays of any of them.
        for b in 0..self.wait.rack.count() {
            let step = 1 << b;
            for from in (0..128).step_by(2 * step) {
                let (without, with) = most[from..from + 2 * step].split_at_mut(step);
                for (a, b) in with.iter_mut().zip(without) {
                    *a = (*a).max(*b);
                }
            }
        }
        if self.tables.len() == TABLES {
            self.tables.pop();
        }
        self.tables.push(Table { standing, most });
        &self.tables.last().expect("just pushed").most
    }

    /// No more than what the mover adds to the spread from here on, after
    /// `m` and the reply, when that is at most `limit`. `points` are those
    /// of the other side's tiles. `board` holds the reply and is settled;
    /// `ply` of `lists` is free to use.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn most(&mut self, lists: &mut Lists, pool: &Pool, board: &mut Plate, ply: usize, m: &Move, points: i32, limit: i32) -> Option<i32> {
        let standing = self.drops.iter().enumerate().fold(0, |s, (i, d)| s | u32::from(d.survives(m.play)) << i);
        if standing == 0 {
            // It gets no more than if the other side only passed.
            return if m.leave.count() <= 2 { self.wait.most(lists, pool, board, ply, m, points, limit) } else { None };
        }
        let kept = 2 * i32::from(m.leave.points);
        let first = standing.trailing_zeros() as usize;
        let set = place(m.leave.bits, self.wait.rack.bits);
        // To pass is to let the other side go out.
        let mut most = (-self.drops[first].score - kept).max(i32::from(self.wait.outs[set]) + 2 * points);
        most = most.max(i32::from(self.table(standing)[set]) - kept);
        if most > limit {
            return None;
        }
        if m.play.is_pass() {
            return Some(most);
        }
        let hand = self.wait.hand.only(m.leave.bits);
        let drops = &self.drops;
        // The most on a lane, by what plays of each number of tiles score.
        let worth = |lane: usize, by: &[i16; 8]| {
            let sure = drops.iter().enumerate().find(|(i, d)| standing >> i & 1 != 0 && d.free(lane, u16::MAX));
            let floor = sure.map_or(-i32::from(OPEN), |(_, d)| d.score);
            let out = i32::from(by[hand.count]) + 2 * points;
            let some = (1..hand.count).filter(|&j| by[j] != LEAST).map(|j| i32::from(by[j]) + 2 * hand.tops[j]);
            some.map(|w| w - kept - floor).fold(out, i32::max)
        };
        // Most lanes do not matter whatever words there are.
        let mut open = 0;
        self.wait.strips.after(m.play, &hand, &mut self.bounds);
        for (lane, by) in self.bounds.each() {
            let worth = worth(lane, by);
            if worth <= limit {
                most = most.max(worth);
            } else {
                open |= 1 << lane;
            }
        }
        if open == 0 {
            return Some(most);
        }
        let mark = board.push(m.play);
        board.settle();
        let (lanes, changed) = board.since(&mark);
        open &= lanes;
        // Fewer still with the letters that fit across.
        for lane in lanes_of(open) {
            let worth = worth(lane, &strips::now(board, lane, changed[lane], &hand));
            if worth <= limit {
                most = most.max(worth);
                open &= !(1 << lane);
            }
        }
        for lane in lanes_of(lists.known_lanes(board, ply, open, m.leave.bits)) {
            lists.walk_lane(pool, board, ply, lane, m.leave.bits);
        }
        let rows = lists.rows(ply);
        let first = &self.drops[first];
        for i in 0..rows.len() {
            let (score, gain, play) = (rows.score()[i], rows.gain()[i], rows.play()[i]);
            let value = if rows.need()[i] == m.leave.bits {
                i32::from(score) + 2 * points
            } else {
                let (lane, squares, worth) = (play.lane(), play.squares() as u16, 2 * gain - score);
                let value = if first.free(lane, squares) { worth - first.score as i16 } else { answered(&self.drops, standing, lane, squares, worth) };
                i32::from(value) - kept
            };
            most = most.max(value);
        }
        board.pop(m.play, mark);
        (most <= limit).then_some(most)
    }
}

/// The best score of a play of just these tiles, by their places in `rack`.
pub(super) fn by_set(rows: &Rows, rack: u32) -> [i16; 128] {
    let mut outs = [NONE; 128];
    for (&need, &score) in rows.need().iter().zip(rows.score()) {
        let out = &mut outs[place(need, rack)];
        *out = (*out).max(score);
    }
    outs
}

/// Some tiles, the most valuable first: each with its value and the letters
/// it can be.
#[derive(Clone, Copy, Default)]
pub(super) struct Hand {
    pub(super) count: usize,
    /// Every letter that one of them can be.
    pub(super) all: u32,
    bits: [u32; 7],
    letters: [u32; 7],
    values: [i32; 7],
    /// What the most valuable tiles are worth together, by how many.
    pub(super) tops: [i32; 8],
}

impl Hand {
    pub(super) fn new(pool: &Pool, bits: u32) -> Self {
        let mut all = [(0, 0, 0); 7];
        let (mut left, mut n) = (bits, 0);
        while left != 0 {
            let bit = left & left.wrapping_neg();
            all[n] = (i32::from(pool.points(bit)), bit, if bit & BLANKS != 0 { u32::MAX } else { pool.letters_of(bit) });
            left ^= bit;
            n += 1;
        }
        all[..n].sort_unstable_by_key(|t| std::cmp::Reverse(t.0));
        let mut hand = Self::default();
        all[..n].iter().for_each(|&(value, bit, letters)| hand.add(value, bit, letters));
        hand
    }

    #[inline(always)]
    fn add(&mut self, value: i32, bit: u32, letters: u32) {
        let n = self.count;
        (self.values[n], self.bits[n], self.letters[n]) = (value, bit, letters);
        self.all |= letters;
        self.tops[n + 1] = self.tops[n] + value;
        self.count += 1;
    }

    /// Those of the tiles in `bits`.
    pub(super) fn only(&self, bits: u32) -> Self {
        let mut hand = Self::default();
        for i in 0..self.count {
            if self.bits[i] & bits != 0 {
                hand.add(self.values[i], self.bits[i], self.letters[i]);
            }
        }
        hand
    }

    /// The values of the best three.
    #[inline(always)]
    pub(super) fn three(&self) -> [i16; 3] {
        [self.values[0] as i16, self.values[1] as i16, self.values[2] as i16]
    }
}

/// Every lane in a set.
pub(super) fn lanes_of(mut set: u32) -> impl Iterator<Item = usize> {
    std::iter::from_fn(move || {
        let lane = (set != 0).then(|| set.trailing_zeros() as usize);
        set &= set.wrapping_sub(1);
        lane
    })
}

/// A play's worth less the best drop it leaves standing.
fn answered(drops: &[Witness], standing: u32, lane: usize, squares: u16, worth: i16) -> i16 {
    drops.iter().enumerate().find(|(i, d)| standing >> i & 1 != 0 && d.free(lane, squares)).map_or(OPEN, |(_, d)| worth - d.score as i16)
}
