//! A rack's last tile, answered without a search. It has one play to make,
//! so what follows a move against it is read off the board: the best square
//! left for it, and only the squares beside the new tiles are looked at
//! again.
use super::board::{Plate, Witness};
use super::tiles::{Move, Play, Pool, Position};
use crate::movegen::{fan::Fan, step};

/// What a move against a last tile is worth to its mover.
pub(super) enum Answer {
    Exact(i32),
    /// No more than this, which is no more than alpha.
    AtMost(i32),
    /// The other side cannot but pass.
    Passed,
    /// The other side's tile had no square before the move.
    Stuck,
    Open,
}

/// What single tiles can do at one position.
#[derive(Default)]
pub(super) struct Last {
    /// The squares each tile can take alone: the score above eight bits of
    /// 255 less the square, so that the best is the largest. Each tile's
    /// first `spans.2` are in order, the rest are not.
    drops: Vec<u32>,
    /// By tile, where its squares begin and end, and how many are in order.
    spans: [(u32, u32, u32); 27],
    known: u32,
    /// The other side's best drops, as far as they were needed.
    outs: Vec<Witness>,
}

const ALONE: [u16; 7] = [0; 7];

fn split(drop: u32) -> (i32, usize) {
    ((drop >> 8) as i32, 255 - (drop & 255) as usize)
}

impl Last {
    pub(super) fn clear(&mut self) {
        self.drops.clear();
        self.outs.clear();
        self.known = 0;
    }

    /// A tile's best drop but `k`, on the settled board of this position.
    fn drop(&mut self, board: &Plate, tile: u8, k: u32) -> Option<(i32, usize)> {
        let t = usize::from(tile);
        if self.known >> t & 1 == 0 {
            let from = self.drops.len();
            board.each_single(tile, |q, score| self.drops.push((score as u32) << 8 | (255 - q as u32)));
            self.spans[t] = (from as u32, self.drops.len() as u32, 0);
            self.known |= 1 << t;
        }
        let (from, to, sorted) = &mut self.spans[t];
        let rows = &mut self.drops[*from as usize..*to as usize];
        while *sorted <= k && (*sorted as usize) < rows.len() {
            let rest = &mut rows[*sorted as usize..];
            let best = rest.iter().copied().fold(0, u32::max);
            let at = rest.iter().position(|&d| d == best).expect("the largest is one of them");
            rest.swap(0, at);
            *sorted += 1;
        }
        rows.get(k as usize).map(|&d| split(d))
    }

    /// The best score of a tile alone after a play that is on the tiles of
    /// `board` but not in its cells, if it is above `floor`, and the most it
    /// can be in any case. Both are -1 when it fits nowhere.
    fn after(&mut self, board: &Plate, near: &Near, tile: u8, floor: i32) -> (i32, i32) {
        let mut best = -1;
        for k in 0.. {
            let Some((score, q)) = self.drop(board, tile, k) else { break };
            if !near.changed(q) {
                best = score;
                break;
            }
        }
        let fan = board.kwg.fan();
        let mut most = best;
        for &q in &near.rims[..near.n] {
            let (score, open) = single(fan, &board.tiles, usize::from(q), tile, best.max(floor));
            best = best.max(score);
            most = most.max(open);
        }
        (best, most)
    }

    /// Where the other side's last tile scores most.
    pub(super) fn best(&mut self, board: &Plate, pool: &Pool, state: &Position) -> Option<&Witness> {
        let (score, q) = self.drop(board, pool.tile(state.racks[1 - state.turn].bits), 0)?;
        if self.outs.is_empty() {
            self.outs.push(Witness::new(&board.tiles, drop_at(q), score));
        }
        self.outs.first()
    }

    /// What `m` is worth when the other side has one tile left.
    ///
    /// If that tile fits somewhere it goes out at once, where it scores most.
    /// Waiting is no better: the mover can wait as well, on the same board,
    /// until it goes out after all or six turns without a score settle the
    /// racks, which leaves the mover more.
    pub(super) fn answer(&mut self, board: &mut Plate, pool: &Pool, state: &Position, m: &Move, alpha: i32) -> Answer {
        let theirs = state.racks[1 - state.turn];
        debug_assert!(theirs.count() == 1 && !m.leave.is_empty());
        let tile = pool.tile(theirs.bits);
        let left = i32::from(m.leave.points);
        let base = state.spread + m.score;
        // The least they have to score for `m` to fail.
        let enough = base.saturating_sub(alpha) - 2 * left;
        for k in 0.. {
            let Some((score, q)) = self.drop(board, tile, k as u32).filter(|d| d.0 >= enough) else { break };
            if self.outs.len() == k {
                self.outs.push(Witness::new(&board.tiles, drop_at(q), score));
            }
            if self.outs[k].survives(m.play) {
                return Answer::AtMost(base - score - 2 * left);
            }
        }
        let top = self.drop(board, tile, 0);
        if m.play.is_pass() {
            return match top {
                Some((score, _)) => Answer::Exact(base - score - 2 * left),
                None => Answer::Open,
            };
        }
        if top.is_none() && m.leave.count() > 1 {
            return Answer::Stuck;
        }
        // At best it has no square after the move either, and the mover goes
        // out, or passes too until it is over.
        let points = i32::from(theirs.points);
        let stop = base + points - left;
        let enough = alpha.saturating_sub(base + 2 * points);
        if top.is_none() && stop <= alpha && enough >= 0 {
            for (q, t) in m.play.placed() {
                board.tiles[q] = t;
            }
            let near = Near::new(&board.tiles, m.play);
            let (score, most) = self.after(board, &near, pool.tile(m.leave.bits), enough);
            for (q, _) in m.play.placed() {
                board.tiles[q] = 0;
            }
            if score <= enough {
                return Answer::AtMost(if most >= 0 { stop.max(base + 2 * points + most) } else { stop });
            }
        }
        self.settled(board, pool, state, m, alpha)
    }

    /// The same for a move that may give the last tile a square or take one.
    pub(super) fn settled(&mut self, board: &mut Plate, pool: &Pool, state: &Position, m: &Move, alpha: i32) -> Answer {
        let theirs = state.racks[1 - state.turn];
        let tile = pool.tile(theirs.bits);
        let left = i32::from(m.leave.points);
        let base = state.spread + m.score;
        for (q, t) in m.play.placed() {
            board.tiles[q] = t;
        }
        let near = Near::new(&board.tiles, m.play);
        let (score, _) = self.after(board, &near, tile, -1);
        let value = base - score - 2 * left;
        let answer = if score >= 0 {
            if value <= alpha { Answer::AtMost(value) } else { Answer::Exact(value) }
        } else if m.leave.count() > 1 {
            Answer::Passed
        } else if m.score == 0 && state.scoreless >= 4 {
            Answer::Open
        } else {
            // They pass. The mover goes out, or passes too until it is over.
            let points = i32::from(theirs.points);
            let (score, _) = self.after(board, &near, pool.tile(m.leave.bits), -1);
            Answer::Exact(if score >= 0 { base + score + 2 * points } else { base + points - left })
        };
        for (q, _) in m.play.placed() {
            board.tiles[q] = 0;
        }
        answer
    }
}

/// One tile's play on a square, for a witness: the letter does not matter.
pub(super) fn drop_at(q: usize) -> Play {
    let mut slots = ALONE;
    slots[0] = (q as u16 + 1) << 6;
    Play::of(&slots)
}

/// The squares a play took, and the empty ones next to a run it is part of.
/// Everywhere else one tile scores what it did before the play.
struct Near {
    changed: [u64; 4],
    rims: [u8; 28],
    n: usize,
}

impl Near {
    /// `tiles` holds the play.
    fn new(tiles: &[u8; 225], play: Play) -> Self {
        let mut near = Self { changed: [0; 4], rims: [0; 28], n: 0 };
        for (q, _) in play.placed() {
            near.changed[q / 64] |= 1 << (q % 64);
        }
        for (q, _) in play.placed() {
            for (vertical, forward) in [(false, false), (false, true), (true, false), (true, true)] {
                let mut at = q;
                while let Some(next) = step(at, vertical, forward) {
                    if tiles[next] == 0 {
                        if !near.changed(next) {
                            near.changed[next / 64] |= 1 << (next % 64);
                            near.rims[near.n] = next as u8;
                            near.n += 1;
                        }
                        break;
                    }
                    at = next;
                }
            }
        }
        near
    }

    fn changed(&self, q: usize) -> bool {
        self.changed[q / 64] >> (q % 64) & 1 != 0
    }
}

/// The score of `tile` alone on the empty square `q`, when it fits there and
/// beats `floor`, else -1; and the most it can be, without a look at the
/// words when that does not beat `floor`.
fn single(fan: &Fan, tiles: &[u8; 225], q: usize, tile: u8, floor: i32) -> (i32, i32) {
    let value = |t: u8| if t & 128 != 0 { 0 } else { i32::from(crate::referee::VALUES[usize::from(t) - 1]) };
    let (letter, word) = crate::referee::premium(q as u8);
    let points = i32::from(crate::referee::VALUES[usize::from(tile)]) * i32::from(letter);
    // Each way: the word's last square and first, and its length.
    let mut words = [(0, 0, 1); 2];
    let mut score = 0;
    for (vertical, (last, first, length)) in [false, true].into_iter().zip(&mut words) {
        let mut run = 0;
        for (forward, end) in [(true, &mut *last), (false, &mut *first)] {
            let mut at = q;
            while let Some(next) = step(at, vertical, forward).filter(|&n| tiles[n] != 0) {
                run += value(tiles[next]);
                *length += 1;
                at = next;
            }
            *end = at;
        }
        if *length > 1 {
            score += run + points;
        }
    }
    score *= i32::from(word);
    if words[0].2 + words[1].2 == 2 {
        return (-1, -1);
    }
    if score <= floor {
        return (-1, score);
    }
    let fits = |letter: u32| {
        [(1, words[0]), (15, words[1])].into_iter().all(|(stride, (last, first, length))| {
            if length == 1 {
                return true;
            }
            let at = |p: usize| if p == q { letter } else { u32::from(tiles[p] & 31) };
            let (mut node, mut p) = (Fan::ROOT, last);
            while p != first {
                node = fan.step(node, at(p));
                if node == 0 {
                    return false;
                }
                p -= stride;
            }
            fan.ends(node) >> at(first) & 1 != 0
        })
    };
    let fit = if tile == 26 { (1..=26).any(fits) } else { fits(u32::from(tile) + 1) };
    if fit { (score, score) } else { (-1, -1) }
}

/// The value of a position to a mover with one tile, with its first move, on
/// a settled board. It goes out if it can, as in [`Last::answer`]. If not it
/// passes, and that is worth a search when the other side has more tiles.
pub(super) fn alone(board: &Plate, pool: &Pool, state: &Position) -> Option<(i32, Play, i32)> {
    let (mine, theirs) = (state.racks[state.turn], state.racks[1 - state.turn]);
    let (left, points) = (i32::from(mine.points), i32::from(theirs.points));
    if let Some((slot, score)) = board.best_single(pool.tile(mine.bits)) {
        let mut slots = ALONE;
        slots[0] = slot;
        return Some((state.spread + score + 2 * points, Play::of(&slots), score));
    }
    if theirs.count() > 1 {
        return None;
    }
    let out = if state.scoreless < 5 { board.best_single(pool.tile(theirs.bits)) } else { None };
    let value = out.map_or(points - left, |(_, score)| -score - 2 * left);
    Some((state.spread + value, Play::PASS, 0))
}
