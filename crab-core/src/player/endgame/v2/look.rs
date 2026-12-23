//! What a move leaves to the mover once a known reply has left the other
//! side one tile. That tile goes out at the next turn, so the mover has one
//! more play, and that is nearly always one it could make without the move:
//! only the lanes the move touches are looked at again. Most moves of a
//! side that falls short are answered so, without a position of their own.
use super::board::{Plate, Witness};
use super::last::drop_at;
use super::lists::{Lists, fast};
use super::rows::Rows;
use super::tiles::{BLANKS, Move, Play, Pool, Position};
use super::wait::Wait;
use super::walk::BONUS;
use crate::movegen::Cell;
use crate::referee::VALUES;

/// Squares of the last tile to rely on, the best first.
const DROPS: usize = 6;
/// Nothing is there.
pub(super) const NONE: i16 = i16::MIN / 2;
/// A play that may leave the last tile no square: worth anything.
const OPEN: i16 = i16::MAX / 2;
/// Tables kept at once, by which squares still stand.
const TABLES: usize = 4;

/// By a set of the mover's tiles, the most that a play of some of them is
/// worth less what the last tile then scores.
struct Table {
    standing: u32,
    most: [i16; 128],
}

/// One reply, and what the mover has after it before any move.
pub(super) struct Look {
    pub(super) reply: Play,
    /// What there is when the last tile has no square.
    wait: Wait,
    /// All plays of the rack: which of its tiles, by place; the score and
    /// twice what is played; the lane and the squares taken.
    set: Vec<u8>,
    worth: Vec<i16>,
    lane: Vec<u8>,
    squares: Vec<u16>,
    drops: Vec<Witness>,
    tables: Vec<Table>,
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
        }
    }

    /// `ply` of `lists` holds all plays of the mover at `here`, on the settled
    /// `board` after `reply`.
    pub(super) fn read(&mut self, pool: &Pool, board: &Plate, lists: &Lists, ply: usize, here: &Position, reply: Play) {
        self.reply = reply;
        self.wait.read(lists, ply, here.racks[here.turn]);
        self.tables.clear();
        let mut best = [(-1, 0); DROPS];
        board.each_single(pool.tile(here.racks[1 - here.turn].bits), |q, score| {
            if score > best[DROPS - 1].0 {
                let at = best.iter().position(|b| score > b.0).expect("above the last");
                best[at..].rotate_right(1);
                best[at] = (score, q);
            }
        });
        self.drops.clear();
        self.drops.extend(best.iter().filter(|b| b.0 >= 0).map(|&(score, q)| Witness::new(&board.tiles, drop_at(q), score)));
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
    /// `m` and the reply, when that is at most `limit`. `points` are the last
    /// tile's. `board` holds the reply and is settled; `ply` of `lists` is
    /// free to use.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn most(&mut self, lists: &mut Lists, pool: &Pool, board: &mut Plate, ply: usize, m: &Move, points: i32, limit: i32) -> Option<i32> {
        let standing = self.drops.iter().enumerate().fold(0, |s, (i, d)| s | u32::from(d.survives(m.play)) << i);
        if standing == 0 {
            // Then it is no better off than with no square at all.
            return if m.leave.count() <= 2 { self.wait.most(lists, pool, board, ply, m, points, limit) } else { None };
        }
        let kept = 2 * i32::from(m.leave.points);
        let first = standing.trailing_zeros() as usize;
        let set = place(m.leave.bits, self.wait.rack.bits);
        // To pass is to let the last tile go out.
        let mut most = (-self.drops[first].score - kept).max(i32::from(self.wait.outs[set]) + 2 * points);
        most = most.max(i32::from(self.table(standing)[set]) - kept);
        if most > limit {
            return None;
        }
        if m.play.is_pass() {
            return Some(most);
        }
        let (letters, tops) = tiles_of(pool, m.leave.bits);
        let count = m.leave.count() as usize;
        let drops = &self.drops;
        // Most lanes do not matter whatever words there are.
        let mut matters = |lane: usize, line: &[Cell; 15], changed: u16| {
            let Some(sure) = drops.iter().enumerate().find(|(i, d)| standing >> i & 1 != 0 && d.free(lane, u16::MAX)) else { return true };
            let floor = sure.1.score;
            let reach = reach(line, lane, changed, letters, &tops, count, |score, j| {
                if j == count { score + 2 * points } else { score + 2 * tops[j] - kept - floor }
            });
            if reach <= limit {
                most = most.max(reach);
            }
            reach > limit
        };
        let mark = board.push(m.play);
        let mut open = board.loosely(m.play, &mut matters);
        if open == 0 {
            board.pop(m.play, mark);
            return Some(most);
        }
        board.settle();
        let (lanes, changed) = board.since(&mark);
        open = lanes_of(open & lanes).filter(|&lane| matters(lane, &board.line(lane), changed[lane])).fold(0, |open, lane| open | 1 << lane);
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

/// The letters that `bits` can be, and the most that any number of them is
/// worth.
pub(super) fn tiles_of(pool: &Pool, bits: u32) -> (u32, [i32; 8]) {
    let mut tops = [0; 8];
    let (mut left, mut n) = (bits, 0);
    while left != 0 {
        n += 1;
        tops[n] = i32::from(pool.points(left & left.wrapping_neg()));
        left &= left - 1;
    }
    tops[1..=n].sort_unstable_by(|a, b| b.cmp(a));
    for i in 1..=n {
        tops[i] += tops[i - 1];
    }
    (if bits & BLANKS != 0 { u32::MAX } else { pool.letters_of(bits) }, tops)
}

pub(super) fn lanes_of(mut set: u32) -> impl Iterator<Item = usize> {
    std::iter::from_fn(move || {
        let lane = (set != 0).then(|| set.trailing_zeros() as usize);
        set &= set.wrapping_sub(1);
        lane
    })
}

/// The most that a play of up to `count` tiles on a lane can be worth by the
/// squares, the tiles there and the letters that fit across, whatever words
/// there are. A play takes empty squares that follow one another. Only those
/// that have to do with a square in `changed` count.
#[inline(always)]
pub(super) fn reach(line: &[Cell; 15], lane: usize, changed: u16, letters: u32, tops: &[i32; 8], count: usize, mut worth: impl FnMut(i32, usize) -> i32) -> i32 {
    // The empty squares, from 1, with the sum of the tiles before each; the
    // edges count as two more.
    let mut empty = [(0usize, 0i32); 17];
    let (mut n, mut sum) = (1, 0);
    for (p, cell) in line.iter().enumerate() {
        if cell.tile == 0 {
            empty[n] = (p + 1, sum);
            n += 1;
        } else if cell.tile & 128 == 0 {
            sum += i32::from(VALUES[usize::from(cell.tile) - 1]);
        }
    }
    empty[n] = (16, sum);
    let changed = u32::from(changed) << 1;
    let (first, last) = (changed.trailing_zeros() as usize, 32 - changed.leading_zeros() as usize);
    let mut best = i32::MIN / 2;
    for i in 1..n {
        let from = empty[i - 1];
        // Words from here on begin after the last one, or all end before the
        // first.
        if from.0 + 1 >= last {
            break;
        }
        if empty[n.min(i + count)].0 <= first {
            continue;
        }
        let (mut times, mut letter, mut across, mut again, mut crossed) = (1, 0, 0, 0, false);
        for j in 1..=count.min(n - i) {
            let p = empty[i + j - 1].0 - 1;
            let cell = &line[p];
            if cell.mask & letters == 0 {
                break;
            }
            let (l, w) = BONUS[lane][p];
            let (l, w) = (i32::from(l), i32::from(w));
            times *= w;
            letter = letter.max(l);
            if cell.cross {
                crossed = true;
                across += w * i32::from(cell.cross_score);
                again = again.max(l * w);
            }
            let to = empty[i + j];
            // The word, by positions from 1.
            if (1u32 << to.0) - (2 << from.0) & changed == 0 {
                continue;
            }
            // The tiles in the word that were there.
            let there = to.0 - from.0 - 1 - j;
            if there == 0 && !crossed {
                continue;
            }
            let word = if there + j > 1 { times * (to.1 - from.1 + letter * tops[j]) } else { 0 };
            best = best.max(worth(word + across + again * tops[j], j));
        }
    }
    best
}

/// A play's worth less the best drop it leaves standing.
fn answered(drops: &[Witness], standing: u32, lane: usize, squares: u16, worth: i16) -> i16 {
    drops.iter().enumerate().find(|(i, d)| standing >> i & 1 != 0 && d.free(lane, squares)).map_or(OPEN, |(_, d)| worth - d.score as i16)
}
