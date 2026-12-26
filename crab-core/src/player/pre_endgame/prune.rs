//! Proving the best move with as little work as possible.
//!
//! A move is dropped once its best case is no better than what another move
//! is certain of. So the two sides need different work. The move to play
//! must be shown to hold its own on every rack ([`Search::contend`]). A rival
//! only needs enough losses, and those are taken where they are likeliest
//! and cheapest ([`Search::cut`], and [`Search::cheapest`] for moves that
//! leave tiles in the bag): one good reply of the opponent settles a rack.
//!
//! Where a move leaves tiles in the bag, the opponent picks one reply for all
//! the splits they think possible, and only some of those splits agree with
//! what we really hold. [`Worker::narrow`] keeps the set of replies that can
//! still be the best one and reads our result over that set. To show that we
//! do well, only replies that hurt us in our real splits have to be ruled
//! out; to show that we do badly, one reply that wins every split is enough.
//!
//! Every bound here is a bound: no estimate goes into one. Estimates choose
//! what is looked at next, and the state at the start of a round decides the
//! whole round, so fixed work does not depend on the number of threads.
use super::*;
pub(super) use crate::player::endgame::OutWitness;
use std::{cmp::Reverse, collections::HashMap};

/// The solves that one narrowing may take at each level, to show that the
/// chooser gets much. One reply can do that; the opposite needs them all, and
/// gets four times as many.
const FUEL: [i64; LEVELS.len()] = [0, 0, 64, 256, 1_024, 8_192, 1 << 17, i64::MAX / 64];

/// What is to be shown about the player choosing a reply.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) enum Want {
    /// That they get little in the real splits.
    Low,
    /// That they get much there.
    High,
}

/// What narrowing found out about one rack.
#[derive(Clone, Copy)]
pub(super) struct Found {
    pub bounds: [i64; 2],
    spent: i64,
    /// The opponent's reply that did best, by its place in the static order.
    first: Option<u16>,
    /// What we get if that reply is the best one.
    likely: Option<i64>,
}

/// What tries to show a loss found and cost, by the tiles the move leaves, how
/// near to lost the rack was priced and the level, and what they said about
/// single racks. Read between rounds only, so the order they came in is
/// nothing.
#[derive(Default)]
pub(super) struct Tries {
    sums: [[[[Tried; LEVELS.len()]; 2]; 4]; 4],
    /// By move, then by rack.
    hints: HashMap<usize, HashMap<usize, Hint>>,
}

#[derive(Clone, Copy, Default)]
struct Tried {
    n: i64,
    /// How much of what they were after the tries got, in all, in
    /// thousandths: the sum may not hang on the order they came in.
    got: i64,
    solves: i64,
}

#[derive(Clone, Copy, Default)]
struct Hint {
    first: Option<u16>,
    likely: Option<i64>,
}

/// The part of a cell's best case that a try takes off, and its thousands of
/// nodes and its solves as `narrow` counts them, by tiles left (1, more), the
/// estimate (0, up to 0.1, above, above but by level 0 or 1 only: a guess),
/// whether an earlier try took some already, and level from 3 on. From 1,000
/// tries on racks and moves drawn at random on one board at bag 3. Levels 6
/// and 7 are guesses.
const TRIED: [[[[(f64, f64, f64); 5]; 2]; 4]; 2] = {
    const L6: (f64, f64, f64) = (0.2, 8000., 60000.);
    const L7: (f64, f64, f64) = (0.8, 60000., 500000.);
    [
        [
            [[(0.81, 1., 10.), (0.46, 124., 666.), (0.2, 350., 3000.), L6, L7], [(0.81, 1., 10.), (0.65, 103., 392.), (0.16, 388., 3413.), L6, L7]],
            [[(0.53, 8., 26.), (0.33, 319., 626.), (0.4, 450., 1200.), L6, L7], [(0.53, 8., 26.), (0.55, 108., 213.), (0.45, 491., 1229.), L6, L7]],
            [[(0.23, 3., 14.), (0.23, 107., 407.), (0.15, 515., 2938.), L6, L7], [(0.23, 3., 14.), (0.3, 46., 290.), (0.08, 192., 1368.), L6, L7]],
            [[(0.4, 5., 20.), (0.28, 200., 500.), (0.25, 480., 2000.), L6, L7], [(0.4, 5., 20.), (0.4, 75., 250.), (0.25, 340., 1300.), L6, L7]],
        ],
        [
            [[(0.34, 11., 33.), (0.16, 150., 1032.), (0.05, 481., 5367.), L6, L7], [(0.34, 11., 33.), (0.57, 42., 390.), (0.22, 535., 5632.), L6, L7]],
            [[(0.08, 14., 43.), (0.2, 152., 959.), (0.18, 621., 4546.), L6, L7], [(0.08, 14., 43.), (0.44, 36., 558.), (0.31, 607., 4998.), L6, L7]],
            [[(0.02, 6., 16.), (0.01, 160., 1014.), (0.02, 355., 3528.), L6, L7], [(0.02, 6., 16.), (0.02, 237., 1069.), (0.01, 1150., 8226.), L6, L7]],
            [[(0.06, 10., 30.), (0.1, 155., 1000.), (0.1, 490., 4000.), L6, L7], [(0.06, 10., 30.), (0.3, 80., 700.), (0.2, 700., 5000.), L6, L7]],
        ],
    ]
};

impl Tries {
    /// What tries said about each rack of a move.
    fn hints(&self, arm: usize) -> impl Fn(usize) -> Hint {
        let of = self.hints.get(&arm);
        move |c| of.and_then(|h| h.get(&c)).copied().unwrap_or_default()
    }

    /// The class of a cell: how near to lost it looks, and whether a try took
    /// a part of it.
    fn class(hint: Hint, cell: &Cell, full: i64) -> (usize, usize) {
        let est = hint.likely.map_or(cell.value.est, |l| l * PART);
        let near = match est as f64 / (full * PART) as f64 {
            e if e < 0.0005 => 0,
            e if e <= 0.1 => 1,
            _ if cell.level > 1 || hint.likely.is_some() => 2,
            _ => 3,
        };
        (near, usize::from(cell.value.hi < full))
    }

    /// Of one cell, as it was before the try.
    pub(super) fn add(&mut self, (arm, c): (usize, usize), left: usize, level: usize, cell: &Cell, found: &Found, full: i64) {
        let hint = self.hints.entry(arm).or_default().entry(c).or_default();
        // Those priced as wins were tried for the opposite.
        if 2 * cell.value.est <= full * PART {
            let (near, part) = Self::class(*hint, cell, full);
            let t = &mut self.sums[left.min(3)][near][part][level];
            let hi = cell.value.hi.max(1);
            (t.n, t.got, t.solves) = (t.n + 1, t.got + 1000 * (hi - found.bounds[1].min(hi)) / hi, t.solves + found.spent);
        }
        *hint = Hint { first: found.first.or(hint.first), likely: found.likely.or(hint.likely) };
    }

    /// The nodes a try at a level from 3 on is expected to take, and the half
    /// points it is expected to take off the cell's best case.
    fn price(&self, hint: Hint, left: usize, level: usize, cell: &Cell, full: i64) -> (f64, f64) {
        /// Tries the table above counts for.
        const FIRM: f64 = 6.;
        let (near, part) = Self::class(hint, cell, full);
        let (share, nodes, solves) = TRIED[usize::from(left > 1)][near][part][level - 3];
        let t = self.sums[left.min(3)][near][part][level];
        let n = FIRM + t.n as f64;
        (1e3 * nodes * (FIRM + t.solves as f64 / solves) / n, (FIRM * share + t.got as f64 / 1e3) / n * cell.value.hi as f64)
    }
}

/// The splits that agree with the hidden tiles, which the chooser of a reply
/// does not know.
#[derive(Clone, Copy)]
enum Real<'x> {
    /// The bag holds some of these tiles, any as likely.
    Bag(&'x Rack),
    /// The bag in the order it is drawn.
    Draw(&'x [u8]),
}

/// Bounds of a position with tiles in the bag, from its mover's side, and
/// the solves they took.
#[derive(Clone, Copy)]
pub(super) struct Known {
    bounds: [i64; 2],
    spent: i64,
    /// The chooser's best reply so far, by its place in the static order.
    best: Option<u16>,
    /// What it gets in the real splits, where that is certain. Not stored.
    real: Option<i64>,
}

impl Known {
    fn pack(self) -> u128 {
        let best = self.best.unwrap_or(u16::MAX);
        1 << 127 | self.bounds[0] as u128 | (self.bounds[1] as u128) << 4 | u128::from(best) << 8 | (self.spent as u128) << 32
    }
    fn unpack(v: u128) -> Self {
        let best = Some((v >> 8) as u16).filter(|&b| b != u16::MAX);
        Self { bounds: [(v & 15) as i64, (v >> 4 & 15) as i64], spent: (v >> 32) as u64 as i64, best, real: None }
    }
}

/// One reply over the chooser's splits: their half points, each split's sum
/// over the draw orders times its count.
struct Row {
    rank: usize,
    got: Vec<Option<[i64; 2]>>,
    all: [i64; 2],
    /// The same over the real splits.
    real: [i64; 2],
}

/// A decision with tiles in the bag.
struct Ask<'x> {
    seat: &'x Seat,
    pool: Rack,
    left: usize,
    field: Vec<(Action, i32)>,
    splits: Vec<(Rack, i64)>,
    /// Each split's count among the real ones.
    real: Vec<i64>,
    draw: Option<&'x [u8]>,
    /// Half points of one split.
    turn: i64,
    level: usize,
}

fn ways_of(from: &Rack, part: &Rack) -> i64 {
    from.iter().zip(part).map(|(&n, &k)| if k > n { 0 } else { choose(n.into(), k.into()) }).product()
}

impl<'a> Worker<'a> {
    /// Bounds in half points for seat 0 of a position nobody has to guess
    /// about: both racks and the bag's order are given, and each player with
    /// tiles in the bag picks the reply the definition names.
    /// The board is this position's, on entry and on return.
    fn certain(&mut self, s: &Stand, level: usize, fuel: &mut i64) -> Option<[i64; 2]> {
        if s.terminal {
            let v = Value::known(s.scores[0] - s.scores[1]);
            return Some([v.lo, v.hi]);
        }
        if s.left == 0 {
            let cap = LEVELS[level].cap;
            let v = self.bounded(s, cap)?;
            // One that runs out of nodes takes as many as hundreds of others.
            *fuel -= if v[0] < v[1] { 1 + (cap / 1_000) as i64 } else { 1 };
            return Some(v);
        }
        let [lo, hi] = self.asked(s, level, fuel)?.bounds;
        Some(if s.me() == 0 { [lo, hi] } else { [2 - hi, 2 - lo] })
    }

    /// The same with tiles in the bag, for the mover. What is stored hangs on
    /// the position and the level alone.
    fn asked(&mut self, s: &Stand, level: usize, fuel: &mut i64) -> Option<Known> {
        let mut before = None;
        if level > 3 {
            // Most of these are settled for much less.
            let known = self.asked(s, level - 1, fuel)?;
            if known.bounds[0] == known.bounds[1] {
                return Some(known);
            }
            before = known.best;
        }
        let me = s.me();
        let mut draw = [0; MOST];
        let left = usize::from(s.left);
        for (to, &from) in draw.iter_mut().zip(s.bag[..left].iter().rev()) {
            *to = from;
        }
        let draw = &draw[..left];
        let code = draw.iter().fold(1, |c, &t| c * 32 + i32::from(t));
        let key = name(self.ground.name(), [s.racks[me], s.racks[1 - me]], [s.margin(), s.scoreless.into(), code, level as i32]);
        let known = match self.shared.tables().known.get(key).map(Known::unpack) {
            Some(known) => known,
            None => {
                let guess = self.value(*s, 0, 0)?;
                let ahead = if me == 0 { guess.spread > 0 } else { guess.spread < 0 };
                let pool = (s.racks[1 - me] + s.bag()).rack();
                let seat = Seat { rack: s.racks[me], scores: [s.scores[me], s.scores[1 - me]], scoreless: s.scoreless };
                let want = if ahead { Want::High } else { Want::Low };
                let guess = if want == Want::High { Some(self.reply(s, 1)?.row.0) } else { None };
                // To show that they get nothing takes one solve a reply.
                let budget = FUEL[level] / if want == Want::Low { 2 } else { 8 };
                // It pays for all it asks, whoever asked before.
                let outer = std::mem::take(&mut self.paid);
                let known = self.narrow(&seat, pool, left, Real::Draw(draw), want, level, (guess, before), budget)?;
                self.paid = outer;
                self.shared.tables().known.put(key, known.pack(), |_| 0);
                known
            }
        };
        // Asked again by the same narrowing it costs nothing.
        *fuel -= if self.paid.insert(key) { known.spent } else { 1 };
        Some(known)
    }

    /// Adds split `i` to a row whose move is on the board.
    fn look(&mut self, ask: &Ask<'_>, row: &mut Row, i: usize, fuel: &mut i64) -> Option<[i64; 2]> {
        if let Some(got) = row.got[i] {
            return Some(got);
        }
        self.look_at(ask, row, i, ask.level, fuel)
    }

    /// The same at a level of its own, which may add to what a lower one found.
    fn look_at(&mut self, ask: &Ask<'_>, row: &mut Row, i: usize, level: usize, fuel: &mut i64) -> Option<[i64; 2]> {
        let old = row.got[i].unwrap_or([0, ask.turn]);
        let played = ask.field[row.rank];
        let (held, ways) = ask.splits[i];
        let theirs = Tiles::of(&minus(&ask.pool, &held));
        let mut v = [0, 0];
        for (order, n) in orders(&held, takes(played.0)).iter() {
            let s = ask.seat.after(played, theirs, &order[..ask.left]);
            let [lo, hi] = self.certain(&s, level, fuel)?;
            v[0] += n * lo;
            v[1] += n * hi;
        }
        v = [v[0].max(old[0]), v[1].min(old[1])];
        row.got[i] = Some(v);
        row.all[0] += ways * (v[0] - old[0]);
        row.all[1] -= ways * (old[1] - v[1]);
        if ask.draw.is_none() {
            row.real[0] += ask.real[i] * (v[0] - old[0]);
            row.real[1] -= ask.real[i] * (old[1] - v[1]);
        }
        Some(v)
    }

    /// The row's result in the one real draw.
    fn look_draw(&mut self, ask: &Ask<'_>, row: &mut Row, fuel: &mut i64) -> Option<()> {
        let draw = ask.draw.expect("a real draw");
        let played = ask.field[row.rank];
        let mut theirs = ask.pool;
        for &t in draw {
            theirs[usize::from(t)] -= 1;
        }
        let s = ask.seat.after(played, Tiles::of(&theirs), draw);
        row.real = self.certain(&s, ask.level, fuel)?;
        Some(())
    }

    /// Puts the replies that do best in a small playout first.
    fn rank(&mut self, ask: &Ask<'_>, order: &mut [usize]) -> Option<()> {
        let n = order.len().min(16);
        let mut first = Vec::with_capacity(n);
        for &rank in &order[..n] {
            let row = ask.field[rank];
            self.ground.push(row.0);
            let mut sum = Value::default();
            for (held, ways) in ask.splits.iter().take(6) {
                sum.add(self.split(ask.seat, row, &ask.pool, held, 0, 0)?, *ways);
            }
            self.ground.pop();
            first.push((Reverse((sum.est, sum.spread)), rank));
        }
        first.sort_unstable();
        for (to, (_, rank)) in order.iter_mut().zip(first) {
            *to = rank;
        }
        Some(())
    }

    /// Bounds on what the player in `seat` gets in the real splits with the
    /// reply the definition names, in half points summed over them, and the
    /// solves spent. None when time ran out, which leaves the board in play.
    /// `guess` is the reply that seems best and the place of the one that did
    /// best at a lower level.
    #[allow(clippy::too_many_arguments)]
    fn narrow(
        &mut self, seat: &Seat, pool: Rack, left: usize, real: Real<'_>, want: Want, level: usize,
        (guess, before): (Option<Action>, Option<u16>), budget: i64,
    ) -> Option<Known> {
        let mut fuel = budget;
        let field: Vec<(Action, i32)> =
            crate::movegen::words::top_k_klv(self.ground.settle(), &seat.rack.rack(), left, self.klv, ALL)
                .into_iter()
                .map(|m| (m.action, m.score))
                .collect();
        let splits = subsets(&pool, left);
        let turn = 2 * factorial(left);
        let whole = turn * splits.iter().map(|s| s.1).sum::<i64>();
        let (ways, draw): (Vec<i64>, Option<&[u8]>) = match real {
            Real::Bag(bag) => (splits.iter().map(|(held, _)| ways_of(bag, held)).collect(), None),
            Real::Draw(draw) => (vec![0; splits.len()], Some(draw)),
        };
        let share = if draw.is_some() { 2 } else { turn * ways.iter().sum::<i64>() };
        let ask = Ask { seat, pool, left, field, splits, real: ways, draw, turn, level };
        let answer = |bounds: [i64; 2], fuel: i64, best: Option<usize>| {
            Some(Known { bounds, spent: budget - fuel, best: best.map(|r| r as u16).or(before), real: None })
        };
        let fresh = |rank| Row { rank, got: vec![None; ask.splits.len()], all: [0, whole], real: [0, share] };
        // How often each split was not won, to try the hardest first.
        let mut hard = vec![0i64; ask.splits.len()];
        // The chooser's spread when the guess is played out, weakest first.
        let mut weak = vec![0i64; ask.splits.len()];
        let mut trial: Vec<usize> = (0..ask.splits.len()).collect();
        // The guess first, then the static order. Passing hands the same
        // question to the other player, so it comes last.
        let mut order: Vec<usize> = (0..ask.field.len()).collect();
        // One that leaves a tile asks a question of its own in every split,
        // hundreds of solves each: those wait until the rest is settled and
        // the bar for them is as high as it gets.
        let late = |r: usize| want == Want::High && draw.is_none() && takes(ask.field[r].0) < left;
        let front = |r: usize| before.map_or(Some(ask.field[r].0) == guess, |b| usize::from(b) == r);
        order.sort_by_key(|&r| (late(r), !front(r), ask.field[r].0 == Action::Pass, r));
        // Replies never looked at, and ones that get nothing here.
        let (mut unseen, mut tame) = (false, false);
        let mut rows: Vec<Row> = Vec::new();
        if want == Want::Low {
            let each = if draw.is_some() { 1 } else { ask.real.iter().filter(|&&w| w > 0).count() };
            if (each * order.len()) as i64 > fuel {
                return answer([0, share], fuel, None);
            }
            for &rank in &order {
                // What is known already is found without a look at the clock.
                if self.over() {
                    return None;
                }
                // Those that stand are looked at in every split.
                let most = if draw.is_some() { 2 } else { 6 };
                if fuel <= 0 || rows.len() >= most && level < 6 {
                    unseen = true;
                    break;
                }
                let mut row = fresh(rank);
                self.ground.push(ask.field[rank].0);
                if ask.draw.is_some() {
                    self.look_draw(&ask, &mut row, &mut fuel)?;
                } else {
                    trial.sort_by_key(|&i| (hard[i], i));
                    for &i in trial.iter().filter(|&&i| ask.real[i] > 0) {
                        hard[i] += turn - self.look(&ask, &mut row, i, &mut fuel)?[0];
                    }
                }
                self.ground.pop();
                if row.real[1] == 0 {
                    tame = true;
                } else {
                    rows.push(row);
                }
            }
            if rows.is_empty() && !unseen {
                return answer([0, 0], fuel, None);
            }
            if unseen {
                // Nothing to gain below without every reply.
                return answer([0, share], fuel, None);
            }
        }
        // The best certain sum over all splits, and its reply.
        let mut floor: Option<(i64, usize)> = None;
        let beaten = |all: i64, rank: usize, floor: Option<(i64, usize)>| floor.is_some_and(|(f, best)| all < f || all == f && rank > best);
        let high = want == Want::High;
        // To rule out the others the first replies have to be looked at in full.
        let whole_look = draw.is_none();
        let reals = ask.real.iter().filter(|&&w| w > 0).count() as i64;
        let most = if high { order.len() } else { rows.len() };
        // How each split goes after a late reply, played out.
        let mut own: HashMap<usize, Vec<i64>> = HashMap::new();
        // What a reply has to get in the real splits to do no harm.
        let mut goal = share;
        for n in 0..most {
            if self.over() {
                return None;
            }
            if fuel <= 0 {
                unseen |= high;
                break;
            }
            if high {
                if n == 1 {
                    self.rank(&ask, &mut order[1..])?;
                }
                if n == 3 {
                    // Ruling out the rest takes some lost splits of each.
                    let (sure, _) = floor.expect("three replies looked at");
                    let common = ask.splits.iter().map(|s| s.1).max().unwrap_or(1) * turn;
                    if whole_look {
                        // One that wins every real split does no harm, however
                        // it does elsewhere: most need no more than those.
                        if level < 6 {
                            // What one of them may lose there the rest may too.
                            goal = rows.iter().filter(|r| !beaten(r.all[1], r.rank, floor)).map(|r| r.real[0]).min().unwrap_or(share);
                        }
                        if level < 4 || goal == 0 || (reals + 1).saturating_mul(order.len() as i64) > fuel {
                            unseen = true;
                            break;
                        }
                    } else if level < 5 || ((whole - sure) / common + 1).saturating_mul(order.len() as i64) > fuel {
                        unseen = true;
                        break;
                    }
                }
                // A late reply is worth a play-out of its own in every split.
                let few = left == 2 && n == 3;
                let look: Vec<usize> = match few {
                    true => order[n..].iter().copied().filter(|&r| late(r)).collect(),
                    false => order[n..=n].iter().copied().filter(|&r| late(r) && !own.contains_key(&r)).collect(),
                };
                for &rank in &look {
                    if self.over() {
                        return None;
                    }
                    let played = ask.field[rank];
                    self.ground.push(played.0);
                    let mut spreads = Vec::with_capacity(ask.splits.len());
                    for (held, _) in &ask.splits {
                        spreads.push(self.split(seat, played, &ask.pool, held, 0, 0)?.spread);
                    }
                    self.ground.pop();
                    own.insert(rank, spreads);
                }
                if few {
                    // The likeliest to stand come before all the rest: if one
                    // does, the others need no look.
                    const AHEAD: usize = 2;
                    let won = |r: usize| own[&r].iter().zip(&ask.splits).filter(|o| *o.0 > 0).map(|o| o.1.1).sum::<i64>();
                    order[n..].sort_by_key(|&r| (late(r), if late(r) { Reverse(won(r)) } else { Reverse(0) }));
                    let at = order.len() - look.len();
                    let ahead = look.len().min(AHEAD);
                    order[n..at + ahead].rotate_right(ahead);
                }
                rows.push(fresh(order[n]));
            }
            let row = &mut rows[n];
            self.ground.push(ask.field[row.rank].0);
            if high && n == 0 {
                let played = ask.field[row.rank];
                for (weak, (held, _)) in weak.iter_mut().zip(&ask.splits) {
                    *weak = self.split(seat, played, &ask.pool, held, 0, 0)?.spread;
                }
                // Too many splits look lost to say anything by itself.
                let short: i64 = weak.iter().zip(&ask.splits).filter(|w| *w.0 < -15 * turn / 2).map(|w| w.1.1 * turn).sum();
                if level < if whole_look { 4 } else { 5 } && ask.lost(short) >= share {
                    self.ground.pop();
                    return answer([0, share], fuel, None);
                }
            }
            if high && n > 0 && draw.is_some() {
                self.look_draw(&ask, row, &mut fuel)?;
            }
            let least = goal;
            let harmless = |row: &Row| high && n > 0 && row.real[0] >= least;
            let mut settled = false;
            let first = n > 2 && whole_look;
            trial.sort_by_key(|&i| (first && ask.real[i] == 0, Reverse(hard[i]), weak[i], i));
            if let Some(own) = own.get(&row.rank) && let Some((sure, _)) = floor {
                // If enough splits look lost to it, those rule it out; if not,
                // it has to win all that can be real.
                let looks = |spread: i64| own.iter().zip(&ask.splits).filter(|o| 2 * *o.0 < spread * turn).map(|o| o.1.1 * turn).sum::<i64>();
                let beat = looks(-5) > whole - sure;
                // Losses are looked for where they are likely only.
                const LIKELY: i64 = 10;
                trial.sort_by_key(|&i| (own[i], i));
                let lossy: Vec<usize> = trial.iter().copied().filter(|&i| 2 * own[i] < LIKELY * turn).collect();
                let real: Vec<usize> = trial.iter().copied().filter(|&i| ask.real[i] > 0).collect();
                let open = |row: &Row, i: usize| row.got[i].map_or(turn, |v| v[1] - v[0]);
                let hope = |row: &Row| row.all[1] - lossy.iter().map(|&i| ask.splits[i].1 * open(row, i)).sum::<i64>() <= sure;
                // What level 4 settles takes a few thousand nodes, what
                // it does not a million at level 5, mostly for nothing.
                let top = if level == 5 && left > 1 { 4 } else { level };
                'plans: for beat in [beat, !beat] {
                    for at in 3..=top {
                        for &i in if beat { &lossy } else { &real } {
                            if beaten(row.all[1], row.rank, floor) || harmless(&*row) || fuel <= 0 {
                                break 'plans;
                            }
                            let vain = if beat { !hope(&*row) } else { row.real[1] < least };
                            if vain {
                                continue 'plans;
                            }
                            if open(&*row, i) > 0 {
                                self.look_at(&ask, row, i, at, &mut fuel)?;
                            }
                        }
                    }
                }
                if level < 6 && !beaten(row.all[1], row.rank, floor) && !harmless(&*row) {
                    // It may be the best one, and hurts us less than all.
                    for &i in &real {
                        if fuel > 0 && open(&*row, i) > 0 {
                            self.look_at(&ask, row, i, top, &mut fuel)?;
                        }
                    }
                    settled = true;
                }
            }
            for &i in &trial {
                if settled || beaten(row.all[1], row.rank, floor) || harmless(&*row) || fuel <= 0 {
                    break;
                }
                if row.got[i].is_none_or(|v| own.contains_key(&row.rank) && v[0] < v[1]) {
                    hard[i] += turn - self.look_at(&ask, row, i, level, &mut fuel)?[0];
                    // Too few wins to say anything by itself.
                    if high && level < if whole_look { 4 } else { 6 } && ask.lost(whole - row.all[1]) >= share {
                        break;
                    }
                }
            }
            if high && n == 0 && draw.is_some() && row.all[0] < whole {
                self.look_draw(&ask, row, &mut fuel)?;
            }
            self.ground.pop();
            if floor.is_none_or(|(f, best)| (row.all[0], Reverse(row.rank)) > (f, Reverse(best))) {
                floor = Some((row.all[0], row.rank));
            }
            if row.all[0] == whole {
                return answer([share, share], fuel, Some(row.rank));
            }
            row.got = Vec::new();
            if high && whole_look && n > 2 && level < 6 && !beaten(row.all[1], row.rank, floor) && row.real[0] < goal {
                // It may be the best one, so more than this cannot be shown.
                goal = row.real[0];
                if goal == 0 {
                    unseen = true;
                    break;
                }
            }
        }
        let mut bounds = if unseen { [0, share] } else { [if tame { 0 } else { share }, 0] };
        for row in rows.iter().filter(|r| !beaten(r.all[1], r.rank, floor)) {
            bounds = [bounds[0].min(row.real[0]), bounds[1].max(row.real[1])];
        }
        if let Some((sure, _)) = floor {
            bounds[0] = bounds[0].max(share - ask.lost(whole - sure));
        }
        debug_assert!(bounds[0] <= bounds[1], "no reply left");
        let best = floor.map(|f| f.1).filter(|_| high);
        let real = rows.iter().find(|r| Some(r.rank) == best).map(|r| r.real).filter(|r| r[0] == r[1]).map(|r| r[0]);
        answer(bounds, fuel, best).map(|known| Known { real, ..known })
    }

    /// Bounds in half points on a root move that leaves tiles in the bag,
    /// against one rack. The move is on the board. `first` is the reply that
    /// did best at a lower level.
    fn narrow_cell(&mut self, root: &Root, row: (Action, i32), world: &World, want: Want, level: usize, first: Option<u16>) -> Option<Found> {
        let (bag, takes) = (root.bag, takes(row.0));
        let full = 2 * factorial(bag);
        let s = root.seat.after(row, Tiles::of(&world.theirs), &tiles_of(&world.bag));
        debug_assert!(!s.terminal && usize::from(s.left) == bag - takes);
        let pool = (s.racks[0] + s.bag()).rack();
        let seat = Seat { rack: s.racks[1], scores: [s.scores[1], s.scores[0]], scoreless: s.scoreless };
        // Our own draw comes in any order.
        let scale = factorial(takes);
        self.paid.clear();
        let mut found = Found { bounds: [0, full], spent: 0, first, likely: None };
        for want in [want, if want == Want::Low { Want::High } else { Want::Low }] {
            let budget = if want == Want::Low { FUEL[level].saturating_mul(4) } else { FUEL[level] };
            let guess = if want == Want::High { Some(self.reply(&s, 1)?.row.0) } else { None };
            let known = self.narrow(&seat, pool, bag - takes, Real::Bag(&world.bag), want, level, (guess, found.first), budget)?;
            let [lo, hi] = known.bounds;
            found = Found {
                bounds: [found.bounds[0].max(full - scale * hi), found.bounds[1].min(full - scale * lo)],
                spent: found.spent + known.spent,
                first: known.best.or(found.first),
                likely: known.real.map(|r| full - scale * r).or(found.likely),
            };
            if found.bounds[0] == found.bounds[1] || level < 6 {
                break;
            }
        }
        Some(found)
    }

    /// Solves a move that empties the bag against some racks.
    pub(super) fn solve_task(&mut self, root: &Root, task: &Task) -> Option<Vec<(usize, Cell)>> {
        let row = root.rows[task.arm];
        self.ground.push(row.0);
        let ways = factorial(root.bag);
        let mut cells = Vec::with_capacity(task.cells.len());
        for &i in &task.cells {
            #[cfg(test)]
            let since = tests::begin();
            let world = &root.worlds[i];
            let mut tiles = [0; 4];
            for (to, from) in tiles.iter_mut().zip(tiles_of(&world.bag)) {
                *to = from;
            }
            let s = root.seat.after(row, Tiles::of(&world.theirs), &tiles[..root.bag]);
            let v = if s.terminal { Some(Value::known(s.scores[0] - s.scores[1])) } else { self.ended(&s, LEVELS[task.level].cap, WIDE) };
            let Some(v) = v else {
                self.ground.back_to(0);
                return None;
            };
            #[cfg(test)]
            tests::count_cell(root.bag, row.0, task.level, [v.lo, v.hi], 2, since);
            let mut value = Value::default();
            value.add(v, ways);
            let order = Order { tiles, ways: ways as u8, outcome: if v.lo == v.hi { v.lo as u8 } else { 2 * u8::from(v.est > PART) }, proved: v.lo == v.hi };
            cells.push((i, Cell { value, level: if v.lo == v.hi { EXACT } else { task.level }, tried: task.level, answered: true, orders: if root.draws { vec![order] } else { Vec::new() } }));
        }
        self.ground.back_to(0);
        Some(cells)
    }

    /// The plays with which the opponent goes out next, for some racks, on
    /// the root's board.
    pub(super) fn outs_task(&mut self, root: &Root, task: &Task) -> Option<Answer> {
        let (board, prepared) = (self.ground.tiles(), self.ground.settle());
        Some(Answer::Outs(task.cells.iter().map(|&i| (i, outs(&board, prepared, &root.worlds[i].theirs))).collect()))
    }

    /// Narrows a move's cells; a level that finds nothing leaves the bounds.
    pub(super) fn narrow_task(&mut self, root: &Root, task: &Task, want: Want) -> Option<Vec<(usize, Found)>> {
        let row = root.rows[task.arm];
        self.ground.push(row.0);
        let mut one = |i: usize| {
            #[cfg(test)]
            let since = tests::begin();
            let found = self.narrow_cell(root, row, &root.worlds[i], want, task.level, task.first)?;
            #[cfg(test)]
            tests::count_cell(root.bag, row.0, task.level, found.bounds, 2 * factorial(root.bag), since);
            Some((i, found))
        };
        let cells: Option<Vec<_>> = task.cells.iter().map(|&i| one(i)).collect();
        self.ground.back_to(0);
        cells
    }
}

impl Ask<'_> {
    /// The most the real splits can lack when all of them lack `short`.
    fn lost(&self, short: i64) -> i64 {
        if let Some(draw) = self.draw {
            // The physical draws that look like this one share its result.
            let mut pool = self.pool;
            let same: i64 = draw
                .iter()
                .map(|&t| {
                    pool[usize::from(t)] -= 1;
                    i64::from(pool[usize::from(t)]) + 1
                })
                .product();
            return (short / same).min(2);
        }
        let mut real: Vec<(i64, i64)> = self.real.iter().zip(&self.splits).filter(|r| *r.0 > 0).map(|(&r, s)| (r, s.1)).collect();
        real.sort_by(|a, b| (b.0 * a.1).cmp(&(a.0 * b.1)));
        let (mut left, mut lost) = (short, 0);
        for (real, all) in real {
            let part = left.min(all * self.turn);
            lost += (part * real + all - 1) / all;
            left -= part;
        }
        lost
    }
}

/// The opponent's plays that use their whole rack on the root board, best
/// first. A root move that empties the bag and leaves one standing lets it
/// end the game.
fn outs(board: &[u8; 225], prepared: &Prepared<'_>, theirs: &Rack) -> Vec<OutWitness> {
    let mut outs = Vec::new();
    for lane in 0..30 {
        prepared.walk_lane(lane, *theirs, |action, score, leave: Rack| {
            if let Action::Place(slots) = action
                && count(&leave) == 0
            {
                outs.push(OutWitness::new(board, slots, score));
            }
        });
    }
    outs.sort_by_key(|o| Reverse(o.score));
    outs
}

/// What a move is worth to its owner once an out of the opponent wins: a
/// certain loss, or None.
fn lost_to(outs: &[OutWitness], root: &Root, row: (Action, i32), world: &World) -> Option<Cell> {
    if row.1 == 0 && root.seat.scoreless == 5 {
        return None;
    }
    let out = outs.iter().find(|o| o.survives(row.0))?;
    let held = root.seat.rack - Tiles::used(row.0) + Tiles::of(&world.bag);
    let spread = root.seat.scores[0] + row.1 - root.seat.scores[1] - out.score - 2 * held.points();
    (spread < 0).then(|| {
        let ways = factorial(root.bag);
        let mut tiles = [0; 4];
        for (to, from) in tiles.iter_mut().zip(tiles_of(&world.bag)) {
            *to = from;
        }
        Cell {
            value: Value { spread: ways * i64::from(spread), ..Value::default() },
            level: EXACT,
            tried: EXACT,
            answered: true,
            orders: if root.draws { vec![Order { tiles, ways: ways as u8, outcome: 0, proved: true }] } else { Vec::new() },
        }
    })
}

/// Proved losses for the mover in a thousand nodes, by the spread they have
/// after static play: from 5,611 first empty-bag positions of 260 games.
fn yield_at(spread: f64) -> f64 {
    const AT: [(f64, f64); 9] =
        [(-100., 3.), (-60., 1.9), (-5., 1.7), (-1., 1.3), (0., 0.6), (5., 0.35), (15., 0.25), (25., 0.09), (40., 0.02)];
    let i = AT.partition_point(|a| a.0 <= spread);
    match (i.checked_sub(1).map(|i| AT[i]), AT.get(i)) {
        (None, _) => AT[0].1,
        (Some(a), None) => a.1,
        (Some(a), Some(b)) => a.1 + (b.1 - a.1) * (spread - a.0) / (b.0 - a.0),
    }
}

impl Search<'_> {
    /// The losses that take no search: racks with an out that survives the
    /// move and wins.
    pub(super) fn losses(&mut self) {
        let root = &self.job.root;
        let racks: Vec<usize> = (0..root.worlds.len()).collect();
        let tasks = racks.chunks(8).map(|c| Task { arm: 0, cells: c.to_vec(), level: 0, want: None, proof: false, outs: true, first: None }).collect();
        let mut outs: Vec<Vec<OutWitness>> = racks.iter().map(|_| Vec::new()).collect();
        self.each(tasks, |search, _, answer| match answer {
            Answer::Outs(found) => found.into_iter().for_each(|(i, found)| outs[i] = found),
            _ => search.cut = true,
        });
        if self.cut {
            return;
        }
        for i in (0..self.arms.len()).filter(|&i| self.arms[i].takes >= root.bag).collect::<Vec<_>>() {
            // Thousands of moves against hundreds of racks take a while.
            if self.over() {
                self.cut = true;
                return;
            }
            let arm = &mut self.arms[i];
            for ((cell, world), outs) in arm.cells.iter_mut().zip(&root.worlds).zip(&outs) {
                if !outs.is_empty()
                    && cell.as_ref().is_none_or(|c| c.value.lo < c.value.hi)
                    && let Some(lost) = lost_to(outs, root, arm.row, world)
                {
                    *cell = Some(lost);
                }
            }
            arm.sum = Arm::summary(&arm.cells, &root.worlds, self.full, true);
        }
    }

    /// Whether a level's solves reach over every split a reply is judged on.
    fn able(&self, arm: usize, level: usize) -> bool {
        let (bag, takes) = (self.job.root.bag, self.arms[arm].takes);
        takes >= bag || level > 2 && choose(self.job.root.seat.rack.count() - takes + bag, bag - takes) <= FUEL[level]
    }

    /// Whether a cell can be tried at this level.
    fn open_at(&self, arm: usize, c: usize, level: usize) -> bool {
        self.able(arm, level) && self.arms[arm].cells[c].as_ref().is_some_and(|cell| cell.value.lo < cell.value.hi && cell.tried < level)
    }

    /// What a move is certain of once its open racks turn out as estimated.
    fn hoped(&self, arm: usize) -> i128 {
        let a = &self.arms[arm];
        let drains = a.takes >= self.job.root.bag;
        let worth = |c: &Cell| match c.value {
            v if v.lo == v.hi => v.lo * PART,
            v if !drains => v.est,
            v if 2 * v.est > self.full * PART => v.hi * PART,
            v => v.lo * PART,
        };
        a.cells.iter().zip(&self.job.root.worlds).map(|(c, w)| c.as_ref().map_or(0, |c| i128::from(w.weight) * i128::from(worth(c)))).sum::<i128>() / i128::from(PART)
    }

    /// Proofs at one level's cap, and for the likeliest best moves at the
    /// next one's: those moves on every rack, and beside them the losses the
    /// rest need. While the leader's proof is under way the rest are held to
    /// the value it is expected to reach, which asks for no loss that would
    /// not be needed anyway.
    pub(super) fn prove(&mut self, level: usize) {
        while !self.cut && !self.proved() {
            let mut tasks = self.contend((level + 1).min(LEVELS.len() - 1), false);
            let contenders: Vec<usize> = tasks.iter().map(|t| t.arm).collect();
            let mut bar = self.floor.0;
            if level < 6 || !contenders.is_empty() {
                bar = bar.max(self.bar());
            }
            let mut field: Vec<usize> =
                (0..self.arms.len()).filter(|&i| !self.done(i) && i != self.floor.1 && !contenders.contains(&i) && self.arms[i].sum.hi > bar).collect();
            field.sort_by(|&i, &j| self.arms[j].sum.win.total_cmp(&self.arms[i].sum.win).then(i.cmp(&j)));
            let (keep, drain): (Vec<usize>, Vec<usize>) = field.into_iter().partition(|&i| self.arms[i].takes < self.job.root.bag);
            tasks.extend(drain.into_iter().take_while(|_| !self.over()).flat_map(|i| self.cut(i, level, bar)));
            tasks.extend(self.cheapest(&keep, level, bar));
            // On a wide board the choice alone takes a while, and it ends early
            // when the time is up.
            if self.over() {
                self.cut = true;
                return;
            }
            if tasks.is_empty() {
                return;
            }
            self.run_all(tasks);
            #[cfg(test)]
            self.show_progress(level, true);
        }
    }

    /// How far the proof is: what is certain, what is still open by the tiles
    /// a move leaves, and the racks its proof still wants at least.
    #[cfg(test)]
    fn show_progress(&self, level: usize, round: bool) {
        static LAST: std::sync::Mutex<(u64, u64)> = std::sync::Mutex::new((0, 0));
        let Some(every) = std::env::var("PROGRESS").ok().and_then(|s| s.parse::<u64>().ok()) else { return };
        let at = self.start.elapsed().as_secs();
        let mut last = LAST.lock().unwrap();
        if at < last.0 {
            *last = (0, 0);
        }
        // At the end of a round every five seconds, within one every PROGRESS;
        // the counts each minute.
        if at < last.0 + if round { 5 } else { every } {
            return;
        }
        last.0 = at;
        let minute = at / 60 > last.1;
        last.1 = at / 60;
        drop(last);
        let bag = self.job.root.bag;
        let mass: i128 = self.job.root.worlds.iter().map(|w| i128::from(w.weight)).sum::<i128>() * i128::from(self.full);
        let part = |x: i128| x as f64 / mass as f64;
        let best = self.pick();
        let s = &self.arms[best].sum;
        let bar = self.bar();
        let racks = self.job.root.worlds.len() as f64;
        let mut text = format!(
            "at {:.1} s level {level}: best {} leaves {} {:.3} [{:.3} {:.3}], sure of {:.3}, bar {:.3};",
            self.start.elapsed().as_secs_f64(), super::tests::text(self.arms[best].row), bag.saturating_sub(self.arms[best].takes), s.win, part(s.lo), part(s.hi), part(self.floor.0), part(bar)
        );
        for left in 0..=bag {
            let class = || self.arms.iter().enumerate().filter(move |(i, a)| *i != best && bag.saturating_sub(a.takes) == left);
            let open = class().filter(|(i, _)| !self.done(*i));
            let (n, need) = open.fold((0, 0.), |(n, need), (_, a)| (n + 1, need + (part(a.sum.hi - bar).max(0.) * racks).ceil()));
            text += &format!(" leaving {left}: {n} of {} open, {need} racks to lose;", class().count());
        }
        println!("{text} nodes {}", self.job.shared.nodes.load(Relaxed));
        if minute {
            tests::show_counts();
        }
    }

    /// Looks for a move that wins against every rack. It ends the search
    /// before the rest of the field is priced, so it comes early, and a move
    /// leaves the race at its first rack that is not a certain win.
    pub(super) fn sweep(&mut self, level: usize) {
        while !self.cut && !self.proved() {
            let tasks = self.contend(level, true);
            if tasks.is_empty() {
                return;
            }
            self.run_all(tasks);
        }
    }

    /// The game is won against every rack and draw, or lost with every move:
    /// no later turn can be contested, so what is left until `until` goes to
    /// moves that may do the same with more points. A rival is priced on every
    /// rack against searched replies, as the move it competes with, and then
    /// has to be proved.
    pub(super) fn points(&mut self, until: Instant) {
        if self.cut || Instant::now() >= until {
            return;
        }
        self.until = self.until.min(until);
        if let Hands::Alone(worker) = &mut self.hands {
            worker.hard = self.until;
        }
        self.last_hope();
        let mut best = self.play();
        let sum = &self.arms[best].sum;
        let decided = sum.lo == sum.hi && (sum.hi == 0 || sum.hi == self.mass());
        if self.cut || !decided {
            return;
        }
        let racks = self.job.root.worlds.len();
        self.answer_all(best);
        let mut tried = vec![false; self.arms.len()];
        while !self.cut && let Some(rival) = even::rivals(&self.stakes(), best, racks).into_iter().find(|&i| !tried[i]) {
            tried[rival] = true;
            self.answer_all(rival);
            if !self.cut && even::rivals(&self.stakes(), best, racks).contains(&rival) {
                self.hold(rival);
            }
            best = self.play();
        }
    }

    /// Prices the cells of a move that saw static replies only.
    fn answer_all(&mut self, arm: usize) {
        let cells = self.arms[arm].cells.iter().enumerate();
        let cells: Vec<usize> = cells.filter(|(_, c)| c.as_ref().is_none_or(|c| !c.answered)).map(|(i, _)| i).collect();
        self.run_all(cells.into_iter().map(|c| Task { arm, cells: vec![c], level: 1, want: None, proof: false, outs: false, first: None }).collect());
    }

    /// Where every other move is lost, the best one is certain with draws of
    /// its own still open. They are solved, the likeliest win first, until one
    /// of them is not lost. If all are, it is one of the lost moves.
    pub(super) fn last_hope(&mut self) {
        const EACH: usize = 16;
        let arm = self.play();
        if self.arms[arm].sum.lo > 0 || !self.certain(arm) {
            return;
        }
        for level in 2..LEVELS.len() {
            let mut cells: Vec<usize> = (0..self.arms[arm].cells.len()).filter(|&c| self.open_at(arm, c, level)).collect();
            cells.sort_by_key(|&c| (std::cmp::Reverse(self.arms[arm].cells[c].as_ref().map(|c| c.value.est)), c));
            for some in cells.chunks(EACH) {
                if self.cut || self.arms[arm].sum.lo > 0 || self.arms[arm].sum.hi == 0 {
                    return;
                }
                let tasks = some.iter().map(|&c| self.task(arm, vec![c], level)).collect();
                self.run_all(tasks);
            }
        }
    }

    /// Tries to prove that a move wins against every rack, on those that look
    /// worst for it first. It is out at the first that is no certain win.
    fn hold(&mut self, arm: usize) {
        const EACH: usize = 16;
        let mass = self.mass();
        for level in 2..5 {
            while !self.cut && self.arms[arm].sum.lo != mass && self.arms[arm].sum.hi == mass {
                let mut cells: Vec<usize> = (0..self.arms[arm].cells.len()).filter(|&c| self.open_at(arm, c, level)).collect();
                if cells.is_empty() {
                    break;
                }
                cells.sort_by_key(|&c| (self.arms[arm].cells[c].as_ref().map(|c| c.value.spread), c));
                cells.truncate(EACH);
                let tasks = cells.into_iter().map(|c| self.task(arm, vec![c], level)).collect();
                self.run_all(tasks);
            }
        }
    }

    fn task(&self, arm: usize, cells: Vec<usize>, level: usize) -> Task {
        let a = &self.arms[arm];
        // One cell a task where it is narrowed or solved.
        let want = (level > 0 && a.takes < self.job.root.bag).then(|| {
            let cell = a.cells[cells[0]].as_ref().expect("a cell priced before");
            if 2 * cell.value.est > self.full * PART { Want::Low } else { Want::High }
        });
        // One cell a task where a reply was noted.
        let first = self.tries.hints(arm)(cells[0]).first;
        Task { arm, cells, level, want, proof: level > 0, outs: false, first }
    }

    /// Work on the moves that may be the best one. The leader goes through all
    /// its racks. Any other proof will do as well where several moves look
    /// alike, and it is cheap for the move that leaves us few tiles: each of
    /// those tries its hardest racks first and drops out until the next level
    /// once one of them stays open, which makes room for the move behind it.
    /// Moves further behind get their turn when the leader itself is stuck.
    /// `sweep` asks for moves that have not lost to any rack yet and likely
    /// will not.
    fn contend(&self, level: usize, sweep: bool) -> Vec<Task> {
        const NEAR: f64 = 0.02;
        const FAR: f64 = 0.1;
        const SWEEPS: f64 = 0.95;
        /// Moves tried in all.
        const WIDTH: [usize; LEVELS.len()] = [0, 0, 16, 12, 8, 5, 3, ALL];
        /// What a move that needs a proof over every reply has to be ahead.
        const COSTLY: [f64; LEVELS.len()] = [0., 0., 0.05, 0.05, 0.03, 0.02, 0.01, 0.];
        let bag = self.job.root.bag;
        let worth = |i: usize| self.arms[i].sum.win - if self.arms[i].takes < bag { COSTLY[level] } else { 0. };
        let best = |field: &[usize]| field.iter().map(|&i| worth(i)).fold(0., f64::max);
        let mut field: Vec<usize> = (0..self.arms.len()).filter(|&i| self.able(i, level) && !self.done(i) && self.arms[i].sum.cells > 0).collect();
        let stuck = |i: usize| self.arms[i].cells.iter().flatten().any(|c| c.value.lo < c.value.hi && c.tried >= level);
        let top = best(&field);
        if sweep {
            let mass = self.mass();
            field.retain(|&i| self.arms[i].sum.win >= SWEEPS && self.arms[i].sum.hi == mass);
        }
        field.sort_by(|&i, &j| {
            let (a, b) = (&self.arms[i], &self.arms[j]);
            (a.takes < bag).cmp(&(b.takes < bag)).then(b.takes.cmp(&a.takes)).then(b.sum.spread.total_cmp(&a.sum.spread)).then(i.cmp(&j))
        });
        let leader = field.iter().copied().find(|&i| !sweep && worth(i) == top);
        let reach = if leader.is_some_and(|i| !stuck(i)) { NEAR } else { FAR };
        field.retain(|&i| worth(i) >= top - reach && Some(i) != leader);
        let near = field.len();
        field.retain(|&i| !stuck(i));
        let room = WIDTH[level].saturating_sub(near - field.len());
        let next = best(&field);
        field.retain(|&i| worth(i) >= next - NEAR);
        field.truncate(room);
        let mut tasks = Vec::new();
        for &arm in leader.iter().chain(&field) {
            let a = &self.arms[arm];
            let blank: Vec<usize> = (0..a.cells.len()).filter(|&c| a.cells[c].is_none()).collect();
            if !blank.is_empty() {
                tasks.extend(blank.chunks(8).map(|c| self.task(arm, c.to_vec(), 0)));
                continue;
            }
            let mut cells: Vec<usize> = (0..a.cells.len()).filter(|&c| self.open_at(arm, c, level)).collect();
            cells.sort_by_key(|&c| (a.cells[c].as_ref().map(|c| c.value.spread), c));
            cells.truncate(match Some(arm) == leader {
                true if field.is_empty() => 96,
                true => cells.len().div_ceil(2),
                false => cells.len().div_ceil(8),
            });
            tasks.extend(cells.into_iter().map(|c| self.task(arm, vec![c], level)));
        }
        tasks
    }

    /// The cells whose loss would put this move under the bar, if all of them
    /// are lost: none can be left out, so they need not wait for each other.
    fn cut(&self, arm: usize, level: usize, bar: i128) -> Vec<Task> {
        let a = &self.arms[arm];
        if !self.able(arm, level) {
            return Vec::new();
        }
        let mut need = a.sum.hi - bar;
        let least = [0., 0., 0.12, 0.12, 0.08, 0.03, 0., 0.][level];
        let mut cells: Vec<(f64, usize)> = (0..a.cells.len())
            .filter(|&c| self.open_at(arm, c, level))
            .filter_map(|c| {
                let value = &a.cells[c].as_ref().expect("an open cell").value;
                let gain = yield_at(2. * value.spread as f64 / self.full as f64);
                let size = self.job.root.worlds[c].weight as f64 * value.hi as f64;
                (gain >= least).then_some((gain * size, c))
            })
            .collect();
        cells.sort_by(|x, y| y.0.total_cmp(&x.0).then(x.1.cmp(&y.1)));
        let mut tasks = Vec::new();
        for (_, c) in cells {
            if need <= 0 {
                break;
            }
            need -= i128::from(self.job.root.worlds[c].weight) * i128::from(a.cells[c].as_ref().expect("an open cell").value.hi);
            tasks.push(self.task(arm, vec![c], level));
        }
        if need <= 0 {
            return tasks;
        }
        // Not enough of them yet: look at more racks.
        let blank: Vec<usize> = (0..a.cells.len()).filter(|&c| a.cells[c].is_none()).take(32).collect();
        blank.chunks(8).map(|c| self.task(arm, c.to_vec(), 0)).collect()
    }

    /// What the best move is expected to be certain of in the end, by the
    /// moves whose replies were searched on every rack.
    pub(super) fn bar(&self) -> i128 {
        let searched = |i: &usize| self.arms[*i].sum.level >= 1 && self.arms[*i].sum.priced == 1.;
        (0..self.arms.len()).filter(searched).map(|i| self.hoped(i)).fold(self.floor.0, i128::max)
    }

    /// For moves that keep tiles, the racks each has to lose to get under the
    /// bar, where and at the level a loss is cheapest: the nodes of a try
    /// over the share of a rack it is expected to show lost. Of all those
    /// tries the cheapest make a round.
    fn cheapest(&self, field: &[usize], level: usize, bar: i128) -> Vec<Task> {
        /// The most nodes a lost rack may be expected to cost, by step.
        const LIMIT: [f64; LEVELS.len()] = [0., 0., 0., 1e5, 6e5, 4e6, 5e7, f64::INFINITY];
        const ROUND: usize = 96;
        // Each round looks at every move, so wide boards get longer ones.
        let round = ROUND.max(field.len() / 2);
        const REACH: f64 = 2.;
        // With one or two tiles in the bag prices follow each step, so no try
        // runs ahead of it.
        let top = match self.job.root.bag {
            _ if level < 3 => return Vec::new(),
            1..=2 => level + 1,
            _ => LEVELS.len(),
        };
        let mut tries: Vec<(f64, usize, usize, usize, f64)> = Vec::new();
        let mut tasks = Vec::new();
        for &arm in field {
            if self.over() {
                return Vec::new();
            }
            let a = &self.arms[arm];
            let left = self.job.root.bag - a.takes;
            let hints = self.tries.hints(arm);
            let mut need = a.sum.hi - bar;
            let mut cells: Vec<(f64, f64, usize, usize, f64)> = (0..a.cells.len())
                .filter_map(|c| {
                    let cell = a.cells[c].as_ref()?;
                    let hint = hints(c);
                    // Level 3 costs next to nothing and comes first.
                    let best = (3..if cell.tried < 3 { 4 } else { top }).filter(|&l| self.open_at(arm, c, l)).map(|l| {
                        let (nodes, gain) = self.tries.price(hint, left, l, cell, self.full);
                        (nodes / gain, l, nodes)
                    });
                    let (price, l, nodes) = best.min_by(|x, y| x.0.total_cmp(&y.0))?;
                    Some((price / self.job.root.worlds[c].weight as f64, price * self.full as f64, c, l, nodes))
                })
                .collect();
            cells.sort_by(|x, y| x.0.total_cmp(&y.0).then(x.2.cmp(&y.2)));
            for (_, price, c, l, nodes) in cells {
                if need <= 0 {
                    break;
                }
                need -= i128::from(self.job.root.worlds[c].weight) * i128::from(a.cells[c].as_ref().expect("an open cell").value.hi);
                tries.push((price, arm, c, l, nodes));
            }
            if need > 0 {
                // Not enough of them yet: look at more racks.
                let blank: Vec<usize> = (0..a.cells.len()).filter(|&c| a.cells[c].is_none()).take(32).collect();
                tasks.extend(blank.chunks(8).map(|c| self.task(arm, c.to_vec(), 0)));
            }
        }
        tries.retain(|t| t.3 == 3 || t.0 <= LIMIT[level]);
        tries.sort_by(|x, y| x.0.total_cmp(&y.0).then((x.1, x.2).cmp(&(y.1, y.2))));
        let Some(first) = tries.first().map(|t| t.0) else { return tasks };
        tries.truncate(tries.partition_point(|t| t.0 <= REACH * first).max(round));
        // The dear ones start first, so that nobody waits long at the end.
        tries.sort_by(|x, y| y.4.total_cmp(&x.4).then((x.1, x.2).cmp(&(y.1, y.2))));
        tasks.extend(tries.iter().map(|&(_, arm, c, l, _)| Task { want: Some(Want::High), ..self.task(arm, vec![c], l) }));
        tasks
    }

    /// Tasks that do not depend on each other's answers, merged as they come.
    fn run_all(&mut self, tasks: Vec<Task>) {
        let arms: Vec<usize> = tasks.iter().map(|t| t.arm).collect();
        self.each(tasks, |search, i, answer| {
            search.merge(arms[i], answer);
            #[cfg(test)]
            search.show_progress(0, false);
        });
    }
}

#[cfg(test)]
pub(super) mod tests {
    use super::super::tests::{cgp, lexicon, worker};
    use super::*;
    use std::sync::Mutex;

    /// Cells of proofs by the tiles the move leaves, level and outcome (0 lost,
    /// 1 won, 2 closed in between, 3 bounded, 4 open), and their microseconds.
    type Counts = std::collections::BTreeMap<(usize, usize, u8), (u64, u64, u64, u64)>;
    static COUNTS: Mutex<Counts> = Mutex::new(Counts::new());
    thread_local! {
        /// Of the empty-bag solver on this thread.
        pub(in crate::player::pre_endgame) static NODES: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
    }

    pub(super) fn begin() -> (Instant, u64) {
        (Instant::now(), NODES.get())
    }

    pub(super) fn show_counts() {
        for ((left, level, end), (n, us, most, nodes)) in COUNTS.lock().unwrap().iter() {
            let end = ["lost", "won", "between", "bounded", "open"][*end as usize];
            println!("  proof cells leaving {left} level {level} {end}: {n}, nodes {nodes}, {} each, {:.1} s in all, {:.1} ms each, {:.1} ms at most", nodes / n, *us as f64 / 1e6, *us as f64 / 1e3 / *n as f64, *most as f64 / 1e3);
        }
    }

    pub(super) fn count_cell(bag: usize, action: Action, level: usize, [lo, hi]: [i64; 2], full: i64, (since, before): (Instant, u64)) {
        let end = match (lo, hi) {
            (_, 0) => 0,
            _ if lo == full => 1,
            _ if lo == hi => 2,
            _ if lo > 0 || hi < full => 3,
            _ => 4,
        };
        let us = since.elapsed().as_micros() as u64;
        let mut counts = COUNTS.lock().unwrap();
        let c = counts.entry((bag.saturating_sub(takes(action)), level, end)).or_default();
        *c = (c.0 + 1, c.1 + us, c.2.max(us), c.3 + NODES.get() - before);
    }

    /// Positions by line: `bag` and `cgp`, or the bench's fields.
    fn load(path: &str) -> Vec<(usize, View)> {
        let text = std::fs::read_to_string(path).unwrap();
        text.lines()
            .map(|l| {
                let v: serde_json::Value = serde_json::from_str(l).unwrap();
                let bag = v["bag"].as_u64().unwrap() as usize;
                (bag, cgp(v["cgp"].as_str().unwrap(), bag))
            })
            .collect()
    }

    fn root(kwg: &Kwg, klv: &Klv, v: &View, bag: usize) -> Root {
        let prepared = Prepared::new(kwg, &v.board);
        let rows = crate::movegen::words::top_k_klv(&prepared, &v.rack, bag, klv, ALL)
            .into_iter()
            .map(|m| (m.action, m.score))
            .collect();
        let worlds = subsets(&v.unseen, bag)
            .into_iter()
            .map(|(bag, ways)| World { theirs: minus(&v.unseen, &bag), bag, weight: ways, ways })
            .collect();
        Root { seat: Seat { rack: Tiles::of(&v.rack), scores: v.scores, scoreless: v.scoreless }, bag, worlds, rows, draws: true }
    }

    /// Every bound of this file against the full expansion of the same cell,
    /// and the searches' proofs against the best of all moves.
    #[test]
    #[ignore = "set CRAB_KWG, CRAB_KLV and SMALL"]
    fn bounds_hold_on_small_positions() {
        let (kwg, klv) = lexicon();
        kwg.word_map();
        let skip: usize = std::env::var("STRIDE").ok().and_then(|v| v.parse().ok()).unwrap_or(1);
        let mut views = load(&std::env::var("SMALL").unwrap());
        // The same positions close to the draw, where each result matters.
        for i in 0..views.len() {
            let (bag, mut v) = views[i].clone();
            v.scores[1] = v.scores[0] + [-9, -4, 0, 3, 8][i % 5];
            v.scoreless = [0, 2, 3, 4][i % 4];
            views.push((bag, v));
        }
        let next = std::sync::atomic::AtomicUsize::new(0);
        let tally = Mutex::new([[0usize; 4]; 2]);
        let outs = AtomicU64::new(0);
        std::thread::scope(|scope| {
            for _ in 0..4 {
                scope.spawn(|| {
                    loop {
                        let at = next.fetch_add(skip, Relaxed);
                        let Some((bag, v)) = views.get(at) else { break };
                        let root = root(&kwg, &klv, v, *bag);
                        let full = 2 * factorial(*bag);
                        let prepared = Prepared::new(&kwg, &v.board);
                        let fresh = || Shared::new(Statics::new(v));
                        let (plain, sharp) = (fresh(), fresh());
                        let (mut a, mut b) = (worker(&kwg, &klv, &plain, v, &prepared), worker(&kwg, &klv, &sharp, v, &prepared));
                        let mut sums = Vec::new();
                        for (arm, &row) in root.rows.iter().enumerate() {
                            a.ground.back_to(0);
                            b.ground.back_to(0);
                            a.ground.push(row.0);
                            b.ground.push(row.0);
                            let mut sum = 0;
                            for world in &root.worlds {
                                let cell = a.cell(&root, row, world, LEVELS.len() - 1).unwrap();
                                assert_eq!(cell.value.lo, cell.value.hi, "position {at} move {arm} is not exact");
                                let exact = cell.value.lo;
                                sum += exact * world.weight;
                                if takes(row.0) >= *bag {
                                    if let Some(lost) = lost_to(&super::outs(&v.board, &prepared, &world.theirs), &root, row, world) {
                                        assert_eq!(lost.value.hi, exact, "position {at} move {arm}: an out was wrong");
                                        outs.fetch_add(1, Relaxed);
                                    }
                                    continue;
                                }
                                let s = root.seat.after(row, Tiles::of(&world.theirs), &tiles_of(&world.bag));
                                if s.terminal {
                                    continue;
                                }
                                for (w, want) in [Want::Low, Want::High].into_iter().enumerate() {
                                    for (l, level) in [2, 3, 5, 7].into_iter().enumerate() {
                                        let [lo, hi] = b.narrow_cell(&root, row, world, want, level, None).unwrap().bounds;
                                        assert!(lo <= exact && exact <= hi, "position {at} move {arm} {want:?} level {level}: {exact} not in {lo}..{hi} of {full}");
                                        tally.lock().unwrap()[w][l] += usize::from(lo == hi);
                                    }
                                }
                            }
                            sums.push((row.0, sum));
                        }
                        let best = sums.iter().map(|s| s.1).max().unwrap();
                        let mass: i64 = root.worlds.iter().map(|w| w.weight).sum::<i64>() * full;
                        let mut last: Option<String> = None;
                        for threads in [1, 3] {
                            let r = solve(&kwg, &klv, v, &Settings { threads, ..Default::default() }, |_| {});
                            // Where all others are lost, narrowing may leave the
                            // best move open to the end: then it is not told as
                            // proved, and is the best all the same (below).
                            let hope = r.best().bounds[0] == 0. && r.best().bounds[1] > 0. && r.lines[1..].iter().all(|l| l.bounds[1] == 0.);
                            assert!(r.proved != hope || r.lines.len() == 1, "position {at}: proved {}, last hope {hope}", r.proved);
                            assert!(r.finished && r.unsettled() != r.proved, "position {at}: finished {}, unsettled {}", r.finished, r.unsettled());
                            for l in &r.lines {
                                let exact = sums.iter().find(|s| s.0 == l.action).unwrap().1 as f64 / mass as f64;
                                assert!(l.bounds[0] - 1e-9 <= exact && exact <= l.bounds[1] + 1e-9, "position {at}: {l:?} is worth {exact}");
                                assert!(r.lines.len() == 1 || l.action != r.best().action || exact == best as f64 / mass as f64, "position {at}: played {l:?}, best is {best}/{mass}");
                            }
                            let text = format!("{:?}", r.lines);
                            assert!(last.as_ref().is_none_or(|t| *t == text), "position {at}: threads changed the answer");
                            last = Some(text);
                        }
                    }
                });
            }
        });
        println!("closed cells by want (low, high) and level (2, 3, 5, 7): {:?}; outs {}", tally.lock().unwrap(), outs.load(Relaxed));
    }

    /// Work to a proof on recorded positions.
    #[test]
    #[ignore = "set CRAB_KWG, CRAB_KLV and POSITIONS"]
    fn work_to_proof() {
        let (kwg, klv) = lexicon();
        kwg.word_map();
        let get = |k: &str, d: usize| std::env::var(k).ok().and_then(|v| v.parse().ok()).unwrap_or(d);
        let (n, ms, threads, only, skip) = (get("N", 8), get("MS", 4000), get("THREADS", 4), get("BAG", 0), get("SKIP", 0));
        let views = load(&std::env::var("POSITIONS").unwrap());
        for bag in 1..=4 {
            if only != 0 && only != bag {
                continue;
            }
            let (mut proved, mut total) = (0, [0u64; 3]);
            for (i, (_, v)) in views.iter().enumerate().filter(|(_, (b, v))| *b == bag && (v.scores[0] - v.scores[1]).abs() <= 60).skip(skip).take(n) {
                let start = Instant::now();
                let deadline = Some(Deadline::from(start + Duration::from_millis(ms as u64)));
                let mut log = String::new();
                let mut trace = |r: &Report| {
                    let floor = r.lines.iter().map(|l| l.bounds[0]).fold(0., f64::max);
                    let open = r.lines.iter().filter(|l| l.bounds[1] > floor).count();
                    log += &format!("    {:2} {:6} ms best {:.3} [{:.3}, {:.3}] bar {floor:.3} open {open} solves {} nodes {}\n", r.passes, r.elapsed.as_millis(), r.best().win, r.best().bounds[0], r.best().bounds[1], r.solves, r.nodes);
                };
                let r = solve(&kwg, &klv, v, &Settings { threads, deadline, news: Some(Duration::from_secs(1)), ..Default::default() }, &mut trace);
                trace(&r);
                proved += usize::from(r.proved);
                total[0] += r.solves;
                total[1] += r.nodes;
                total[2] += r.elapsed.as_millis() as u64;
                println!("bag {bag} view {i} margin {} moves {} proved {} in {} ms, playouts {} solves {} nodes {}", v.scores[0] - v.scores[1], r.lines.len(), r.proved, r.elapsed.as_millis(), r.playouts, r.solves, r.nodes);
                if get("LOG", 0) > 0 {
                    print!("{log}");
                }
                show_counts();
                COUNTS.lock().unwrap().clear();
            }
            println!("BAG {bag} proved {proved} of {n}, solves {} nodes {} ms {}", total[0], total[1], total[2]);
        }
    }

    /// What a try to show that a rack is lost finds and costs, for moves that
    /// keep tiles: cells of a board drawn at random, each priced at levels 1
    /// and 2 and then tried at 3 to 6 until it is lost. A line a try goes to
    /// OUT. SEED draws other cells; a cell ends after CELL_MS, all after LIMIT.
    #[test]
    #[ignore = "set CRAB_KWG, CRAB_KLV, POSITIONS and OUT"]
    fn tries_at_a_loss() {
        use std::io::Write;
        let (kwg, klv) = lexicon();
        kwg.word_map();
        let get = |k: &str, d: usize| std::env::var(k).ok().and_then(|v| v.parse().ok()).unwrap_or(d);
        let (threads, bag, skip, left, last) = (get("THREADS", 4), get("BAG", 3), get("SKIP", 0), get("LEFT", 2), get("LAST", 6));
        let until = Instant::now() + Duration::from_millis(get("LIMIT", 100_000) as u64);
        let views = load(&std::env::var("POSITIONS").unwrap());
        let out = Mutex::new(std::fs::OpenOptions::new().create(true).append(true).open(std::env::var("OUT").unwrap()).unwrap());
        let (i, (_, v)) = views.iter().enumerate().filter(|(_, (b, v))| *b == bag && (v.scores[0] - v.scores[1]).abs() <= 60).nth(skip).unwrap();
        let root = root(&kwg, &klv, v, bag);
        let arms: Vec<usize> = (0..root.rows.len()).filter(|&a| bag.saturating_sub(takes(root.rows[a].0)) == left).collect();
        let mut rng = Rng::new(get("SEED", 1) as u64);
        let cells: Vec<(usize, usize)> = (0..4000).map(|_| (arms[rng.below(arms.len())], rng.below(root.worlds.len()))).collect();
        let next = std::sync::atomic::AtomicUsize::new(0);
        let prepared = Prepared::new(&kwg, &v.board);
        let shared = Shared::new(Statics::new(v));
        std::thread::scope(|scope| {
            for _ in 0..threads {
                scope.spawn(|| {
                    let mut w = worker(&kwg, &klv, &shared, v, &prepared);
                    while let Some(&(arm, c)) = cells.get(next.fetch_add(1, Relaxed)).filter(|_| Instant::now() < until) {
                        let (row, world, full) = (root.rows[arm], &root.worlds[c], 2 * factorial(bag));
                        w.hard = until.min(Instant::now() + Duration::from_millis(get("CELL_MS", 30_000) as u64));
                        w.ground.back_to(0);
                        w.ground.push(row.0);
                        let mut text = format!("{i} {arm} {left} {c} {}", world.weight);
                        let mut priced = Vec::new();
                        for level in 0..=2 {
                            priced.extend(w.cell(&root, row, world, level).map(|x| x.value));
                        }
                        if priced.len() < 3 {
                            continue;
                        }
                        for p in &priced {
                            text += &format!(" | {:.4} {:.1}", p.est as f64 / (full * PART) as f64, 2. * p.spread as f64 / full as f64);
                        }
                        // As the search asks: a loss where the price says so.
                        let (mut hi, mut first) = (full, None);
                        for level in 3..=last {
                            let (since, before) = begin();
                            let Some(Found { bounds: [lo, top], spent, first: next, .. }) = w.narrow_cell(&root, row, world, Want::High, level, first) else {
                                text += &format!(" | {level} - - 0 {} {}", NODES.get() - before, since.elapsed().as_millis());
                                break;
                            };
                            hi = hi.min(top);
                            first = next;
                            text += &format!(" | {level} {lo} {hi} {spent} {} {}", NODES.get() - before, since.elapsed().as_millis());
                            if hi == 0 || lo == hi {
                                break;
                            }
                        }
                        writeln!(out.lock().unwrap(), "{text}").unwrap();
                    }
                });
            }
        });
    }

    /// Prices of the same cells at rising levels, for trying schedules on
    /// paper: every move at level 0, then ever fewer of the best, on the same
    /// racks. WIDTHS moves at levels 1 to 4; a line a cell goes to OUT. FROM
    /// is the first rack; LIKE, an earlier file, names the moves of each level
    /// for further racks of its positions. Ends after LIMIT ms, done or not.
    #[test]
    #[ignore = "set CRAB_KWG, CRAB_KLV, POSITIONS and OUT"]
    fn prices_by_level() {
        use std::io::Write;
        let (kwg, klv) = lexicon();
        kwg.word_map();
        let get = |k: &str, d: usize| std::env::var(k).ok().and_then(|v| v.parse().ok()).unwrap_or(d);
        let (n, threads, only, skip, racks, first) = (get("N", 1), get("THREADS", 4), get("BAG", 3), get("SKIP", 0), get("RACKS", 96), get("FROM", 0));
        let until = Instant::now() + Duration::from_millis(get("LIMIT", 110_000) as u64);
        let like = std::env::var("LIKE").ok().map(|f| std::fs::read_to_string(f).unwrap());
        let widths: Vec<usize> = std::env::var("WIDTHS").unwrap_or("64,32,16,8".into()).split(',').map(|w| w.parse().unwrap()).collect();
        let views = load(&std::env::var("POSITIONS").unwrap());
        let mut out = std::io::BufWriter::new(std::fs::OpenOptions::new().create(true).append(true).open(std::env::var("OUT").unwrap()).unwrap());
        for (i, (_, v)) in views.iter().enumerate().filter(|(_, (b, v))| *b == only && (v.scores[0] - v.scores[1]).abs() <= 60).skip(skip).take(n) {
            let bag = only;
            let root = root(&kwg, &klv, v, bag);
            let (racks, full) = ((first + racks).min(root.worlds.len()), 2 * factorial(bag));
            // The moves of each level in the earlier file.
            let given: Option<Vec<Vec<usize>>> = like.as_ref().map(|text| {
                let mut fields = vec![Vec::new(); widths.len() + 1];
                let mut here = false;
                for l in text.lines() {
                    let part: Vec<&str> = l.split(' ').collect();
                    match part[0] {
                        "P" => here = part[1] == i.to_string(),
                        "C" if here && part.len() == 12 => {
                            let (arm, level): (usize, usize) = (part[1].parse().unwrap(), part[2].parse().unwrap());
                            if level < fields.len() && !fields[level].contains(&arm) {
                                fields[level].push(arm);
                            }
                        }
                        _ => {}
                    }
                }
                fields
            });
            writeln!(out, "P {i} bag {bag} margin {} moves {} racks {racks} of {} from {first}", v.scores[0] - v.scores[1], root.rows.len(), root.worlds.len()).unwrap();
            for (arm, row) in root.rows.iter().enumerate() {
                writeln!(out, "A {arm} {} {} {}", takes(row.0), row.1, super::super::tests::text(*row)).unwrap();
            }
            for (c, w) in root.worlds.iter().take(racks).enumerate() {
                writeln!(out, "W {c} {}", w.weight).unwrap();
            }
            let prepared = Prepared::new(&kwg, &v.board);
            let gate = std::sync::Barrier::new(threads);
            let field = Mutex::new(given.as_ref().map_or_else(|| (0..root.rows.len()).collect(), |g| g[0].clone()));
            let best = Mutex::new(vec![vec![None::<Cell>; racks]; root.rows.len()]);
            let out = Mutex::new(&mut out);
            std::thread::scope(|scope| {
                for me in 0..threads {
                    let (root, widths, field, best, gate, out, prepared, given) = (&root, &widths, &field, &best, &gate, &out, &prepared, &given);
                    let (kwg, klv) = (&kwg, &klv);
                    scope.spawn(move || {
                        let shared = Shared::new(Statics::new(v));
                        let mut w = worker(kwg, klv, &shared, v, prepared);
                        w.hard = until;
                        for level in 0..=widths.len() {
                            let mine: Vec<usize> = field.lock().unwrap().iter().copied().skip(me).step_by(threads).collect();
                            let start = Instant::now();
                            for arm in mine {
                                let row = root.rows[arm];
                                let drains = takes(row.0) >= bag;
                                if level == 1 && drains {
                                    continue;
                                }
                                w.ground.back_to(0);
                                w.ground.push(row.0);
                                let mut text = String::new();
                                for c in first..racks {
                                    let count = || [&shared.playouts, &shared.solves, &shared.nodes].map(|x| x.load(Relaxed));
                                    let (from, before) = (Instant::now(), count());
                                    let Some(cell) = w.cell(root, row, &root.worlds[c], level) else { break };
                                    let after = count();
                                    text += &format!("C {arm} {level} {c} {} {} {} {} {} {} {} {}\n", cell.value.est, cell.value.spread, cell.value.lo, cell.value.hi, after[0] - before[0], after[1] - before[1], after[2] - before[2], from.elapsed().as_micros());
                                    best.lock().unwrap()[arm][c] = Some(cell);
                                }
                                out.lock().unwrap().write_all(text.as_bytes()).unwrap();
                            }
                            println!("thread {me} level {level} {} ms", start.elapsed().as_millis());
                            if gate.wait().is_leader() && level < widths.len() {
                                let best = best.lock().unwrap();
                                let mut field = field.lock().unwrap();
                                if let Some(given) = given {
                                    *field = given[level + 1].clone();
                                    drop((best, field));
                                    gate.wait();
                                    continue;
                                }
                                let win = |arm: usize| Arm::summary(&best[arm], &root.worlds[..racks], full, takes(root.rows[arm].0) >= bag).win;
                                field.sort_by(|&a, &b| win(b).total_cmp(&win(a)).then(a.cmp(&b)));
                                field.truncate(widths[level]);
                            }
                            gate.wait();
                        }
                    });
                }
            });
        }
    }
}
