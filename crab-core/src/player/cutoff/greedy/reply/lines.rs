//! Worlds for an analysis without an end: the same line judged two ways.
//!
//! What the net's plain rollouts say of a move can be bettered in many ways,
//! and each is a question of its own: what would change if the cutoff were
//! seen from more sides, if the line went on, if its replies were chosen with
//! more care? A [`Way`] answers one of them in one world, as the value found
//! the better way less the value found the way before it. Both lines share the
//! deal and the draws, and are one line until the better way moves differently,
//! so most of the luck cancels and most of the work is done once.
//!
//! A world is a pure function of its deal: the draws, the deals a player
//! thinks on and every choice follow from it.
use super::{Branch, BranchHistory, Leaf, Move, Outcome, ReplyField, best};
use crate::{
    Rack,
    belief::single,
    klv::Klv,
    movegen::{Action, Kwg, Prepared},
    player::{Candidate, DrawBag, Rng, State, View, count, cutoff::judges, draw_bag, endgame},
};
use rayon::prelude::*;
use std::{
    sync::atomic::{AtomicBool, Ordering::Relaxed},
    time::Instant,
};

/// A way to judge a move.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Way {
    /// The first phase's own: its replies, its plies and the net at the end.
    Plain,
    /// The end seen from every side the net has, the mean of them all: the
    /// board, the board mirrored, both again with the second net. And if the
    /// plain way plays on past an empty bag, a line now stops there, judged by
    /// the net and the curve for it.
    Views,
    /// The same line two plies further, to this one.
    Longer(usize),
    /// This many replies compared where half as many were (half as many at
    /// the later plies), or where the static one was played.
    Wider(usize),
    /// The first replies tried on `8 << e` deals of what the player cannot
    /// see, two static moves on, where half as many were tried, or none.
    Thought(u32),
    /// The line played on until the bag is empty, and the ending solved with
    /// `1000 << 2e` nodes where a quarter of them, or none, were spent.
    Solved(u32),
}

/// Plies of a line whose replies differ between two ways, and the plies whose
/// replies are thought about. What a better reply is worth shows within a
/// move or two, and later luck only hides it.
const HORIZON: usize = 6;
const THOUGHTFUL: std::ops::RangeInclusive<usize> = 2..=4;
/// Moves a player thinks about, and what the net's word on the board just
/// after each counts for, in deals.
const CONSIDERED: usize = 6;
const FIRST_WORD: f64 = 16.;
const DEALS: usize = 8;
const NODES: u64 = 1000;
/// No line is longer: a game has some thirty moves.
const LONGEST: usize = 48;

impl Way {
    /// Rows the net judges for one move in one world, about.
    pub fn rows(self, first: usize, later: usize, depth: usize, views: usize) -> usize {
        let menu = |k: usize| if k > 1 { k } else { 0 };
        let line = |to: usize| menu(first) + to.saturating_sub(2) * menu(later);
        match self {
            Self::Plain => line(depth) + 1,
            Self::Views => line(depth) + views,
            Self::Longer(to) => line(to) + (to - depth) / 2 * views + views,
            Self::Wider(k) => k + (HORIZON - 2) * (k / 2).max(1) + 2 * views,
            Self::Thought(e) => line(HORIZON) + THOUGHTFUL.count() * CONSIDERED * (DEALS << e.min(20)) + 2 * views,
            // Some twenty plies, fewer with fewer tiles.
            Self::Solved(_) => line(20) + views,
        }
    }

    /// The most replies it tries, and the most deals it tries one on.
    pub fn tries(self) -> (usize, usize) {
        match self {
            Self::Wider(k) => (k, 0),
            Self::Thought(e) => (CONSIDERED, DEALS << e),
            _ => (0, 0),
        }
    }

    /// The next step the same way, which opens once this one is under way.
    pub fn after(self) -> Option<Self> {
        match self {
            Self::Plain | Self::Views => None,
            Self::Longer(to) => (to + 2 <= LONGEST).then_some(Self::Longer(to + 2)),
            // More than any position's moves.
            Self::Wider(k) => (k < 1 << 14).then_some(Self::Wider(2 * k)),
            Self::Thought(e) => (e < 40).then_some(Self::Thought(e + 1)),
            Self::Solved(e) => (e < 25).then_some(Self::Solved(e + 1)),
        }
    }
}

/// What a wave taught of one way: [match points, spread] for each move in
/// each world, world by world in the order of the moves.
pub type Lesson = (Way, Vec<[f64; 2]>);

/// Asks the card: rows for the first net, or for the second. `None` once the
/// search has been told to end.
pub type Ask<'a, T> = &'a dyn Fn(bool, Vec<T>) -> Option<Vec<f32>>;

pub(in crate::player::cutoff::greedy) struct Lines<'a, 'k, T> {
    pub kwg: &'k Kwg,
    pub klv: &'a Klv,
    pub view: &'a View,
    pub exchanges: [u16; 2],
    /// The plain way: replies compared at the first ply and at later ones, and
    /// its plies.
    pub first: usize,
    pub later: usize,
    pub depth: usize,
    pub encode: &'a (dyn Fn(Leaf<'_, '_>) -> T + Sync),
    pub mirror: &'a (dyn Fn(Leaf<'_, '_>) -> T + Sync),
    pub two_nets: bool,
    /// As the hybrid plays at 8 to 14 tiles: every line stops where the bag
    /// runs out, and every end is judged by the net and crab-deep-v2's curve.
    /// Else only an empty bag has the curve's word, and not the plain way's.
    pub both: bool,
    pub workers: &'a rayon::ThreadPool,
    pub stop: &'a AtomicBool,
    pub until: Instant,
}

/// Which of the two ways a line follows: both until they part.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Side {
    Both,
    Old,
    New,
}

struct Cell<'k> {
    line: usize,
    side: Side,
    b: Branch<'k>,
    /// The position in which the bag ran out, if the plain way plays past it.
    empty: Option<Box<Branch<'k>>>,
}

/// How a player compares replies at one ply: so many, on so many deals.
#[derive(Clone, Copy, PartialEq, Eq)]
struct Care {
    width: usize,
    deals: usize,
}

/// The end of a line for the root player.
#[derive(Clone, Copy, Default)]
struct End {
    plain: f64,
    all: f64,
    spread: f64,
}

impl<'k, T: Clone + Send> Lines<'_, 'k, T> {
    fn over(&self) -> bool {
        self.stop.load(Relaxed) || Instant::now() >= self.until
    }

    /// Both ways' care for the reply at `ply`.
    fn care(&self, way: Way, ply: usize) -> [Care; 2] {
        let plain = Care { width: if ply == 2 { self.first } else { self.later }, deals: 0 };
        let wide = |k: usize| Care { width: if ply == 2 { k } else { (k / 2).max(1) }, deals: 0 };
        let thought = |e: u32| Care { width: CONSIDERED, deals: DEALS << e };
        match way {
            Way::Wider(k) if k > 4.max(2 * self.first) => [wide(k / 2), wide(k)],
            Way::Wider(k) => [plain, wide(k)],
            Way::Thought(e) if THOUGHTFUL.contains(&ply) => [if e == 0 { plain } else { thought(e - 1) }, thought(e)],
            _ => [plain; 2],
        }
    }

    fn roots(&self, arms: &[Candidate], deals: &[(Rack, DrawBag, u64)]) -> Vec<Cell<'k>> {
        let prepared = Prepared::new(self.kwg, &self.view.board);
        let after: Vec<_> = arms.iter().map(|root| {
            let (mut board, mut child) = (self.view.board, prepared.clone());
            if let Action::Place(slots) = root.action {
                State::place(self.kwg, &mut board, &mut child, &slots);
            }
            (board, child, root.action.consumed())
        }).collect();
        let mut cells = Vec::with_capacity(arms.len() * deals.len());
        for &(rack, bag, seed) in deals {
            for (root, (board, child, used)) in arms.iter().zip(&after) {
                let mut state = State {
                    kwg: self.kwg, board: *board, prepared: child.clone(), racks: [self.view.rack, rack], bag,
                    scores: self.view.scores, turn: 0, scoreless: self.view.scoreless, terminal: false,
                };
                let mut draws = Rng::new(seed);
                let kept = [state.advance(root.action, root.score, *used, &mut draws), [0; 27]];
                let mut history = BranchHistory::default();
                history.push(0, root.action, root.score);
                cells.push(Cell {
                    line: cells.len(), side: Side::Both, empty: None,
                    b: Branch { state, draws, kept, history, two_ended: false },
                });
            }
        }
        cells
    }

    /// The net's word for whoever moves on each branch, for a list of moves.
    fn menus(&self, ask: Ask<'_, T>, cells: &[&Branch<'k>], widths: &[usize]) -> Result<Option<Vec<Vec<(Move, f64)>>>, String> {
        let menus: Vec<Vec<(Move, Outcome<T>)>> = self.workers.install(|| cells.par_iter().zip(widths).map(|(b, &k)| {
            if self.over() {
                return Vec::new();
            }
            b.moves(self.klv, k, ReplyField::Static).into_iter()
                .map(|mv| (mv, b.chooser_outcome(mv, self.klv, self.exchanges, &self.encode)))
                .collect()
        }).collect());
        let mut rows = Vec::new();
        let menus: Vec<Vec<(Move, Outcome<usize>)>> = menus.into_iter().map(|m| m.into_iter().map(|(mv, o)| (mv, file(o, &mut rows))).collect()).collect();
        let Some(values) = self.score(ask, false, rows)? else { return Ok(None) };
        Ok(Some(menus.iter().zip(cells).map(|(m, b)| m.iter().map(|(mv, o)| {
            let root = o.root_mp(&|&i: &usize| f64::from(values[i]));
            (*mv, if b.state.turn == 0 { root } else { 1. - root })
        }).collect()).collect()))
    }

    fn score(&self, ask: Ask<'_, T>, second: bool, rows: Vec<T>) -> Result<Option<Vec<f32>>, String> {
        let n = rows.len();
        if self.over() {
            return Ok(None);
        }
        if n == 0 {
            return Ok(Some(Vec::new()));
        }
        match ask(second, rows) {
            Some(v) if v.len() != n => Err("the card answered another number of rows".into()),
            v => Ok(v),
        }
    }

    /// The means of the moves in `menu` over deals of what the player to move
    /// cannot see, after the first so many deals for each of `counts`.
    #[allow(clippy::type_complexity)]
    fn thoughts(&self, ask: Ask<'_, T>, asked: &[(&Branch<'k>, &[(Move, f64)], usize)], ply: usize, counts: [usize; 2]) -> Result<Option<Vec<Vec<[f64; 2]>>>, String> {
        let deals: usize = counts[1];
        // Every branch, deal and move; with an empty bag there is one deal.
        let tasks: Vec<(usize, usize)> = asked.iter().enumerate()
            .flat_map(|(i, (_, _, own))| (0..deals.min(*own)).map(move |d| (i, d))).collect();
        let played: Vec<Vec<(Outcome<T>, Option<judges::Seen>)>> = self.workers.install(|| tasks.par_iter().map(|&(i, d)| {
            let (b, menu, _) = asked[i];
            if self.over() {
                return Vec::new();
            }
            let mut rng = b.draws.clone();
            let mut rng = Rng::new(rng.next() ^ ((ply as u64) << 56 | d as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15));
            let unseen = b.state.reply_view().unseen;
            let other = 1 - b.state.turn;
            let rack = single::draw(&unseen, count(&b.state.racks[other]), &mut rng);
            let bag = draw_bag(&unseen, &rack, &mut rng).own_ends();
            let draws = Rng::new(rng.next());
            menu.iter().map(|&(mv, _)| {
                let mut s = b.clone();
                (s.state.racks[other], s.state.bag, s.draws) = (rack, bag, draws.clone());
                s.play(mv);
                for _ in 0..2 {
                    if s.at_cutoff(true) {
                        break;
                    }
                    s.play(best(self.kwg, self.klv, &s.state));
                }
                self.end(&s, &self.encode)
            }).collect()
        }).collect());
        let mut rows = Vec::new();
        let filed: Vec<Vec<_>> = played.into_iter().map(|m| m.into_iter().map(|(o, seen)| (file(o, &mut rows), seen)).collect()).collect();
        let Some(values) = self.score(ask, false, rows)? else { return Ok(None) };
        let mut sums: Vec<Vec<[f64; 2]>> = asked.iter().map(|(_, m, _)| vec![[0.; 2]; m.len()]).collect();
        for (&(i, d), row) in tasks.iter().zip(&filed) {
            let (b, _, own) = &asked[i];
            for (m, (o, seen)) in row.iter().enumerate() {
                let root = with_curve(o, *seen, &|&r: &usize| f64::from(values[r]));
                let x = if b.state.turn == 0 { root } else { 1. - root };
                for (sum, n) in sums[i][m].iter_mut().zip(counts) {
                    if d < n {
                        *sum += x / n.min(*own) as f64;
                    }
                }
            }
        }
        // The net's word on the board just after the move steadies them.
        for ((_, menu, own), sums) in asked.iter().zip(&mut sums) {
            for ((_, first), s) in menu.iter().zip(sums) {
                for (s, n) in s.iter_mut().zip(counts) {
                    let n = if *own == 1 { 1e3 } else { n as f64 };
                    *s = (FIRST_WORD * first + n * *s) / (FIRST_WORD + n);
                }
            }
        }
        Ok(Some(sums))
    }

    /// Plays reply number `ply` on every line that goes on, and parts the
    /// lines on which the two ways choose differently.
    fn reply(&self, ask: Ask<'_, T>, cells: &mut Vec<Cell<'k>>, way: Way, ply: usize, past_empty: bool) -> Result<bool, String> {
        let care = self.care(way, ply);
        let open: Vec<usize> = (0..cells.len()).filter(|&i| !cells[i].b.at_cutoff(!past_empty)).collect();
        let sides = |side: Side| match side {
            Side::Both => [care[0], care[1]],
            Side::Old => [care[0]; 2],
            Side::New => [care[1]; 2],
        };
        // The first of equals, and the static move where nobody compares.
        let top = |values: &mut dyn Iterator<Item = f64>| values.enumerate().fold((0, f64::NEG_INFINITY), |t, (i, v)| if v > t.1 { (i, v) } else { t }).0;
        let chosen: Vec<[Move; 2]> = {
            let (asked, plain): (Vec<usize>, Vec<usize>) = open.iter().partition(|&&i| sides(cells[i].side).iter().any(|c| c.width > 1));
            let mut chosen: Vec<Option<[Move; 2]>> = vec![None; cells.len()];
            let statics: Vec<Move> = self.workers.install(|| plain.par_iter().map(|&i| best(self.kwg, self.klv, &cells[i].b.state)).collect());
            for (&i, mv) in plain.iter().zip(statics) {
                chosen[i] = Some([mv; 2]);
            }
            let branches: Vec<&Branch<'k>> = asked.iter().map(|&i| &cells[i].b).collect();
            let widths: Vec<usize> = asked.iter().map(|&i| sides(cells[i].side).iter().map(|c| c.width).max().unwrap_or(1)).collect();
            let Some(menus) = self.menus(ask, &branches, &widths)? else { return Ok(false) };
            if menus.iter().any(Vec::is_empty) {
                return if self.over() { Ok(false) } else { Err("empty reply shortlist".into()) };
            }
            let deals = care.map(|c| c.deals);
            let thinks: Vec<usize> = (0..asked.len()).filter(|&j| sides(cells[asked[j]].side).iter().any(|c| c.deals > 0)).collect();
            let think: Vec<_> = thinks.iter().map(|&j| {
                (branches[j], &menus[j][..], if branches[j].state.bag.is_empty() { 1 } else { usize::MAX })
            }).collect();
            let mut thought = vec![None; asked.len()];
            if !think.is_empty() {
                let Some(means) = self.thoughts(ask, &think, ply, deals)? else { return Ok(false) };
                for (&j, m) in thinks.iter().zip(means) {
                    thought[j] = Some(m);
                }
            }
            for (j, &i) in asked.iter().enumerate() {
                let menu = &menus[j];
                chosen[i] = Some(sides(cells[i].side).map(|c| match &thought[j] {
                    Some(means) if c.deals > 0 => menu[top(&mut means.iter().map(|m| m[usize::from(c == care[1])]))].0,
                    _ => menu[top(&mut menu.iter().take(c.width).map(|m| m.1))].0,
                }));
            }
            open.iter().map(|&i| chosen[i].expect("a reply for every open line")).collect()
        };
        let mut parted = Vec::new();
        for (&i, [old, new]) in open.iter().zip(&chosen) {
            let c = &mut cells[i];
            if c.side == Side::Both && old != new {
                c.side = Side::Old;
                parted.push((Cell { line: c.line, side: Side::New, b: c.b.clone(), empty: c.empty.clone() }, *new));
            }
        }
        self.workers.install(|| {
            let mut moves: Vec<Option<Move>> = vec![None; cells.len()];
            for (&i, m) in open.iter().zip(&chosen) {
                moves[i] = Some(m[usize::from(cells[i].side == Side::New)]);
            }
            let step = |c: &mut Cell<'k>, mv: Move| {
                c.b.play(mv);
                if past_empty && c.empty.is_none() && c.b.state.bag.is_empty() {
                    c.empty = Some(Box::new(c.b.clone()));
                }
            };
            cells.par_iter_mut().zip(moves).for_each(|(c, mv)| if let Some(mv) = mv { step(c, mv) });
            parted.par_iter_mut().for_each(|(c, mv)| step(c, *mv));
        });
        cells.extend(parted.into_iter().map(|p| p.0));
        Ok(true)
    }

    /// What there is to judge of a line that ends here, and the curve's word
    /// if it has one.
    fn end<U>(&self, b: &Branch<'k>, encode: &impl Fn(Leaf<'_, '_>) -> U) -> (Outcome<U>, Option<judges::Seen>) {
        let s = &b.state;
        let seen = (!s.terminal && (self.both || s.bag.is_empty())).then(|| judges::Seen {
            own: if s.bag.is_empty() { s.first_empty(self.klv, None) } else { s.match_points(self.klv, &b.kept) },
            share: judges::curve_share(s.bag.len()), ours: s.turn == 1,
        });
        (b.price(self.klv, self.exchanges, super::Valuation::ModelWithEmptyLeaves, false, self.until, encode), seen)
    }

    /// The root player's spread at an end. Whoever empties the bag has made one
    /// move more than the other, so from there static moves finish the game.
    fn spread(&self, b: &Branch<'k>) -> f64 {
        if b.state.terminal || !b.state.bag.is_empty() {
            return b.state.value(self.klv, 0, &b.kept);
        }
        let mut rest = b.clone();
        while !rest.state.terminal {
            rest.play(best(self.kwg, self.klv, &rest.state));
        }
        f64::from(rest.state.scores[0] - rest.state.scores[1])
    }

    /// Judges the ends of these lines by the net alone and from every side.
    fn judge(&self, ask: Ask<'_, T>, ends: &[&Cell<'k>], plain: bool) -> Result<Option<Vec<End>>, String> {
        let both = |leaf: Leaf<'_, '_>| ((self.encode)(leaf), (self.mirror)(leaf));
        let seen: Vec<_> = self.workers.install(|| ends.par_iter().map(|c| {
            let at = c.empty.as_deref().unwrap_or(&c.b);
            // The plain way has played on where the bag ran out before.
            let own = (plain && c.empty.is_some()).then(|| self.end(&c.b, &self.encode).0);
            (self.end(at, &both), own, self.spread(at))
        }).collect());
        let (mut rows, mut mirrored, mut past) = (Vec::new(), Vec::new(), Vec::new());
        let filed: Vec<_> = seen.into_iter().map(|((o, curve), own, spread)| {
            let o = match o {
                Outcome::Settled(s) => Outcome::Settled(s),
                Outcome::Empty { root_mp, proved } => Outcome::Empty { root_mp, proved },
                Outcome::Leaf { prediction: (a, b), last_is_root } => {
                    rows.push(a);
                    mirrored.push(b);
                    Outcome::Leaf { prediction: rows.len() - 1, last_is_root }
                }
            };
            (o, curve, own.map(|o| file(o, &mut past)), spread)
        }).collect();
        let (n, again) = (rows.len(), if self.two_nets { [rows.clone(), mirrored.clone()].concat() } else { Vec::new() });
        rows.append(&mut mirrored);
        rows.append(&mut past);
        let (Some(first), Some(second)) = (self.score(ask, false, rows)?, self.score(ask, true, again)?) else { return Ok(None) };
        let views = |i: usize| {
            let mine = f64::from(first[i]) + f64::from(first[n + i]);
            if second.is_empty() { mine / 2. } else { (mine + f64::from(second[i]) + f64::from(second[n + i])) / 4. }
        };
        Ok(Some(filed.iter().map(|(o, curve, own, spread)| {
            let alone = with_curve(o, curve.filter(|_| self.both), &|&i: &usize| f64::from(first[i]));
            End {
                plain: own.as_ref().map_or(alone, |o| o.root_mp(&|&i: &usize| f64::from(first[2 * n + i]))),
                all: with_curve(o, *curve, &|&i: &usize| views(i)),
                spread: *spread,
            }
        }).collect()))
    }

    /// Plays `arms` in the worlds of `deals`. `None` once the search has been
    /// told to end.
    pub fn play(&self, ask: Ask<'_, T>, way: Way, arms: &[Candidate], deals: &[(Rack, DrawBag, u64)]) -> Result<Option<Vec<Lesson>>, String> {
        let n = arms.len() * deals.len();
        let mut cells = self.roots(arms, deals);
        match way {
            Way::Plain => {
                for ply in 2..=self.depth {
                    if !self.reply(ask, &mut cells, way, ply, !self.both)? {
                        return Ok(None);
                    }
                }
                let ends: Vec<_> = self.workers.install(|| cells.par_iter()
                    .map(|c| (self.end(&c.b, &self.encode), if self.both { self.spread(&c.b) } else { c.b.state.value(self.klv, 0, &c.b.kept) })).collect());
                let mut rows = Vec::new();
                let ends: Vec<_> = ends.into_iter().map(|((o, curve), spread)| (file(o, &mut rows), curve.filter(|_| self.both), spread)).collect();
                let Some(values) = self.score(ask, false, rows)? else { return Ok(None) };
                Ok(Some(vec![(way, ends.iter().map(|(o, curve, spread)| [with_curve(o, *curve, &|&i: &usize| f64::from(values[i])), *spread]).collect())]))
            }
            Way::Views | Way::Longer(_) => {
                let last = if let Way::Longer(to) = way { to } else { self.depth };
                let mut lessons = Vec::new();
                let mut before: Vec<End> = Vec::new();
                let mut going = vec![true; n];
                for ply in 2..=last {
                    // Up to its own depth the plain way plays on past an empty bag.
                    if !self.reply(ask, &mut cells, way, ply, ply <= self.depth && !self.both)? {
                        return Ok(None);
                    }
                    if ply < self.depth || (ply - self.depth) % 2 != 0 && ply != last {
                        continue;
                    }
                    let judged: Vec<&Cell<'k>> = cells.iter().filter(|c| going[c.line]).collect();
                    let Some(ends) = self.judge(ask, &judged, ply == self.depth)? else { return Ok(None) };
                    let mut now = if before.is_empty() { vec![End::default(); n] } else { before.clone() };
                    for (c, e) in judged.iter().zip(ends) {
                        now[c.line] = e;
                    }
                    if ply == self.depth {
                        lessons.push((Way::Views, now.iter().map(|e| [e.all - e.plain, 0.]).collect()));
                    } else {
                        lessons.push((Way::Longer(ply), now.iter().zip(&before).map(|(a, b)| [a.all - b.all, a.spread - b.spread]).collect()));
                    }
                    for c in &cells {
                        // Where it stopped, more plies change nothing.
                        going[c.line] = !c.b.at_cutoff(true) && c.empty.is_none();
                    }
                    for c in cells.iter_mut().filter(|c| c.empty.is_some()) {
                        c.b.state.terminal = true;
                    }
                    before = now;
                }
                Ok(Some(lessons))
            }
            Way::Wider(_) | Way::Thought(_) => {
                for ply in 2..=HORIZON.max(self.depth) {
                    if !self.reply(ask, &mut cells, way, ply, false)? {
                        return Ok(None);
                    }
                }
                // Lines that never parted end in one position, and are level.
                let apart: Vec<&Cell<'k>> = cells.iter().filter(|c| c.side != Side::Both).collect();
                let Some(ends) = self.judge(ask, &apart, false)? else { return Ok(None) };
                let mut found = vec![[0.; 2]; n];
                for (c, e) in apart.iter().zip(ends) {
                    let sign = if c.side == Side::New { 1. } else { -1. };
                    found[c.line][0] += sign * e.all;
                    found[c.line][1] += sign * e.spread;
                }
                Ok(Some(vec![(way, found)]))
            }
            Way::Solved(e) => {
                for ply in 2..=LONGEST {
                    if cells.iter().all(|c| c.b.at_cutoff(true)) {
                        break;
                    }
                    if !self.reply(ask, &mut cells, way, ply, false)? {
                        return Ok(None);
                    }
                }
                // The nodes first: an ending they do not solve has nothing new.
                let solved: Vec<Option<i32>> = self.workers.install(|| cells.par_iter().map(|c| self.solve(&c.b, e)).collect());
                if self.over() {
                    return Ok(None);
                }
                let ends: Vec<&Cell<'k>> = cells.iter().zip(&solved).filter(|(_, s)| s.is_some()).map(|(c, _)| c).collect();
                let Some(judged) = self.judge(ask, &ends, false)? else { return Ok(None) };
                let mut found = vec![[0.; 2]; n];
                for ((c, s), end) in ends.iter().zip(solved.iter().flatten()).zip(judged) {
                    let mp = if *s > 0 { 1. } else if *s < 0 { 0. } else { 0.5 };
                    found[c.line] = [mp - end.all, f64::from(*s) - end.spread];
                }
                Ok(Some(vec![(way, found)]))
            }
        }
    }

    /// The root player's final spread by best play, if this many nodes prove
    /// it and the step before did not.
    fn solve(&self, b: &Branch<'k>, e: u32) -> Option<i32> {
        let s = &b.state;
        if s.terminal || !s.bag.is_empty() || self.over() {
            return None;
        }
        let table = endgame::v2::Table::new(4096 << e.min(8));
        let proof = |nodes: u64| {
            let p = endgame::v2::fixed_stop_in(&table, s.kwg, &s.reply_view(), self.until, nodes, true, Some(self.stop));
            p.spread.filter(|_| p.pv_complete).map(|x| if s.turn == 0 { x } else { -x })
        };
        if e > 0 && proof(NODES << (2 * (e - 1))).is_some() {
            return None;
        }
        proof(NODES << (2 * e))
    }
}

/// Puts an outcome's row into `rows` and its place there into the outcome.
fn file<T>(o: Outcome<T>, rows: &mut Vec<T>) -> Outcome<usize> {
    match o {
        Outcome::Settled(s) => Outcome::Settled(s),
        Outcome::Empty { root_mp, proved } => Outcome::Empty { root_mp, proved },
        Outcome::Leaf { prediction, last_is_root } => {
            rows.push(prediction);
            Outcome::Leaf { prediction: rows.len() - 1, last_is_root }
        }
    }
}

/// The root player's match points at an end, with the curve's word if it has
/// one there.
fn with_curve(o: &Outcome<usize>, seen: Option<judges::Seen>, net: &impl Fn(&usize) -> f64) -> f64 {
    match (o, seen) {
        (Outcome::Leaf { prediction, .. }, Some(seen)) => seen.with(net(prediction)),
        _ => o.root_mp(net),
    }
}
