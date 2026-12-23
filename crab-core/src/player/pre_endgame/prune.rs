//! Proving the best move with as little work as possible.
//!
//! A move is dropped once its best case is no better than what another move
//! is certain of. So the two sides need different work. The move to play
//! must be shown to hold its own on every rack ([`Search::contend`]). A rival
//! only needs enough losses, and those are taken where they are likeliest
//! and cheapest ([`Search::cut`]): one good reply of the opponent settles a
//! rack.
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
use std::cmp::Reverse;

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
}

impl Known {
    fn pack(self) -> u128 {
        1 << 127 | self.bounds[0] as u128 | (self.bounds[1] as u128) << 4 | (self.spent as u128) << 32
    }
    fn unpack(v: u128) -> Self {
        Self { bounds: [(v & 15) as i64, (v >> 4 & 15) as i64], spent: (v >> 32) as u64 as i64 }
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
            *fuel -= 1;
            let v = self.ended(s, LEVELS[level].cap, WIDE)?;
            return Some([v.lo, v.hi]);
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
        let known = match self.shared.tables().known.get(key) {
            Some(known) => Known::unpack(known),
            None => {
                let guess = self.value(*s, 0, 0)?;
                let ahead = if me == 0 { guess.spread > 0 } else { guess.spread < 0 };
                let pool = (s.racks[1 - me] + s.bag()).rack();
                let seat = Seat { rack: s.racks[me], scores: [s.scores[me], s.scores[1 - me]], scoreless: s.scoreless };
                let want = if ahead { Want::High } else { Want::Low };
                let guess = if want == Want::High { Some(self.reply(s, 1)?.row.0) } else { None };
                let known = self.narrow(&seat, pool, left, Real::Draw(draw), want, level, guess, FUEL[level] / 8)?;
                self.shared.tables().known.put(key, known.pack(), |_| 0);
                known
            }
        };
        *fuel -= known.spent;
        let [lo, hi] = known.bounds;
        Some(if me == 0 { [lo, hi] } else { [2 - hi, 2 - lo] })
    }

    /// Adds split `i` to a row whose move is on the board.
    fn look(&mut self, ask: &Ask<'_>, row: &mut Row, i: usize, fuel: &mut i64) -> Option<[i64; 2]> {
        if let Some(got) = row.got[i] {
            return Some(got);
        }
        let played = ask.field[row.rank];
        let (held, ways) = ask.splits[i];
        let theirs = Tiles::of(&minus(&ask.pool, &held));
        let mut v = [0, 0];
        for (order, n) in orders(&held, takes(played.0)).iter() {
            let s = ask.seat.after(played, theirs, &order[..ask.left]);
            let [lo, hi] = self.certain(&s, ask.level, fuel)?;
            v[0] += n * lo;
            v[1] += n * hi;
        }
        row.got[i] = Some(v);
        row.all[0] += ways * v[0];
        row.all[1] -= ways * (ask.turn - v[1]);
        if ask.draw.is_none() {
            row.real[0] += ask.real[i] * v[0];
            row.real[1] -= ask.real[i] * (ask.turn - v[1]);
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
    #[allow(clippy::too_many_arguments)]
    fn narrow(
        &mut self, seat: &Seat, pool: Rack, left: usize, real: Real<'_>, want: Want, level: usize, guess: Option<Action>,
        budget: i64,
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
        let answer = |bounds: [i64; 2], fuel: i64| Some(Known { bounds, spent: budget - fuel });
        let fresh = |rank| Row { rank, got: vec![None; ask.splits.len()], all: [0, whole], real: [0, share] };
        // How often each split was not won, to try the hardest first.
        let mut hard = vec![0i64; ask.splits.len()];
        // The chooser's spread when the guess is played out, weakest first.
        let mut weak = vec![0i64; ask.splits.len()];
        let mut trial: Vec<usize> = (0..ask.splits.len()).collect();
        // The guess first, then the static order. Passing hands the same
        // question to the other player, so it comes last.
        let mut order: Vec<usize> = (0..ask.field.len()).collect();
        order.sort_by_key(|&r| (Some(ask.field[r].0) != guess, ask.field[r].0 == Action::Pass, r));
        // Replies never looked at, and ones that get nothing here.
        let (mut unseen, mut tame) = (false, false);
        let mut rows: Vec<Row> = Vec::new();
        if want == Want::Low {
            let each = if draw.is_some() { 1 } else { ask.real.iter().filter(|&&w| w > 0).count() };
            if (each * order.len()) as i64 > fuel {
                return answer([0, share], fuel);
            }
            for &rank in &order {
                if fuel <= 0 || rows.len() >= 6 && level < 6 {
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
                return answer([0, 0], fuel);
            }
            if unseen {
                // Nothing to gain below without every reply.
                return answer([0, share], fuel);
            }
        }
        // The best certain sum over all splits, and its reply.
        let mut floor: Option<(i64, usize)> = None;
        let beaten = |all: i64, rank: usize, floor: Option<(i64, usize)>| floor.is_some_and(|(f, best)| all < f || all == f && rank > best);
        let high = want == Want::High;
        let most = if high { order.len() } else { rows.len() };
        for n in 0..most {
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
                    if level < 5 || ((whole - sure) / common + 1).saturating_mul(order.len() as i64) > fuel {
                        unseen = true;
                        break;
                    }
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
                if level < 5 && ask.lost(short) >= share {
                    self.ground.pop();
                    return answer([0, share], fuel);
                }
            }
            if high && n > 0 && draw.is_some() {
                self.look_draw(&ask, row, &mut fuel)?;
            }
            let harmless = |row: &Row| high && n > 0 && row.real[0] == share;
            trial.sort_by_key(|&i| (Reverse(hard[i]), weak[i], i));
            for &i in &trial {
                if beaten(row.all[1], row.rank, floor) || harmless(&*row) || fuel <= 0 {
                    break;
                }
                if row.got[i].is_none() {
                    hard[i] += turn - self.look(&ask, row, i, &mut fuel)?[0];
                    // Too few wins to say anything by itself.
                    if high && level < 6 && ask.lost(whole - row.all[1]) >= share {
                        break;
                    }
                }
            }
            if high && n == 0 && draw.is_some() && row.all[0] < whole {
                self.look_draw(&ask, row, &mut fuel)?;
            }
            self.ground.pop();
            if row.all[0] == whole {
                return answer([share, share], fuel);
            }
            row.got = Vec::new();
            if floor.is_none_or(|(f, best)| (row.all[0], Reverse(row.rank)) > (f, Reverse(best))) {
                floor = Some((row.all[0], row.rank));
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
        answer(bounds, fuel)
    }

    /// Bounds in half points on a root move that leaves tiles in the bag,
    /// against one rack. The move is on the board.
    fn narrow_cell(&mut self, root: &Root, row: (Action, i32), world: &World, want: Want, level: usize) -> Option<[i64; 2]> {
        let (bag, takes) = (root.bag, takes(row.0));
        let full = 2 * factorial(bag);
        let s = root.seat.after(row, Tiles::of(&world.theirs), &tiles_of(&world.bag));
        debug_assert!(!s.terminal && usize::from(s.left) == bag - takes);
        let pool = (s.racks[0] + s.bag()).rack();
        let seat = Seat { rack: s.racks[1], scores: [s.scores[1], s.scores[0]], scoreless: s.scoreless };
        // Our own draw comes in any order.
        let scale = factorial(takes);
        let mut bounds = [0, full];
        for want in [want, if want == Want::Low { Want::High } else { Want::Low }] {
            let budget = if want == Want::Low { FUEL[level].saturating_mul(4) } else { FUEL[level] };
            let guess = if want == Want::High { Some(self.reply(&s, 1)?.row.0) } else { None };
            let known = self.narrow(&seat, pool, bag - takes, Real::Bag(&world.bag), want, level, guess, budget)?.bounds;
            bounds = [bounds[0].max(full - scale * known[1]), bounds[1].min(full - scale * known[0])];
            if bounds[0] == bounds[1] || level < 6 {
                break;
            }
        }
        Some(bounds)
    }

    /// Solves a move that empties the bag against some racks.
    pub(super) fn solve_task(&mut self, root: &Root, task: &Task) -> Option<Vec<(usize, Cell)>> {
        let row = root.rows[task.arm];
        self.ground.push(row.0);
        let ways = factorial(root.bag);
        let mut cells = Vec::with_capacity(task.cells.len());
        for &i in &task.cells {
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
            let mut value = Value::default();
            value.add(v, ways);
            let order = Order { tiles, ways: ways as u8, outcome: if v.lo == v.hi { v.lo as u8 } else { 2 * u8::from(v.est > PART) }, proved: v.lo == v.hi };
            cells.push((i, Cell { value, level: if v.lo == v.hi { EXACT } else { task.level }, tried: task.level, orders: if root.draws { vec![order] } else { Vec::new() } }));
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
    pub(super) fn narrow_task(&mut self, root: &Root, task: &Task, want: Want) -> Option<Vec<(usize, [i64; 2])>> {
        let row = root.rows[task.arm];
        self.ground.push(row.0);
        let cells = task.cells.iter().map(|&i| Some((i, self.narrow_cell(root, row, &root.worlds[i], want, task.level)?))).collect();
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
        let tasks = racks.chunks(8).map(|c| Task { arm: 0, cells: c.to_vec(), level: 0, want: None, proof: false, outs: true }).collect();
        let mut outs: Vec<Vec<OutWitness>> = racks.iter().map(|_| Vec::new()).collect();
        self.each(tasks, |search, _, answer| match answer {
            Answer::Outs(found) => found.into_iter().for_each(|(i, found)| outs[i] = found),
            _ => search.cut = true,
        });
        if self.cut {
            return;
        }
        for arm in self.arms.iter_mut().filter(|a| a.takes >= root.bag) {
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
                bar = (0..self.arms.len()).map(|i| self.hoped(i)).fold(bar, i128::max);
            }
            let mut field: Vec<usize> =
                (0..self.arms.len()).filter(|&i| !self.done(i) && i != self.floor.1 && !contenders.contains(&i) && self.arms[i].sum.hi > bar).collect();
            field.sort_by(|&i, &j| self.arms[j].sum.win.total_cmp(&self.arms[i].sum.win).then(i.cmp(&j)));
            tasks.extend(field.into_iter().flat_map(|i| self.cut(i, level, bar)));
            if tasks.is_empty() {
                return;
            }
            self.run_all(tasks);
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

    fn task(&self, arm: usize, cells: Vec<usize>, level: usize) -> Task {
        let a = &self.arms[arm];
        // One cell a task where it is narrowed or solved.
        let want = (level > 0 && a.takes < self.job.root.bag).then(|| {
            let cell = a.cells[cells[0]].as_ref().expect("a cell priced before");
            if 2 * cell.value.est > self.full * PART { Want::Low } else { Want::High }
        });
        Task { arm, cells, level, want, proof: level > 0, outs: false }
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
            let mass: i128 = self.job.root.worlds.iter().map(|w| i128::from(w.weight)).sum::<i128>() * i128::from(self.full);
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

    /// Tasks that do not depend on each other's answers, merged as they come.
    fn run_all(&mut self, tasks: Vec<Task>) {
        let arms: Vec<usize> = tasks.iter().map(|t| t.arm).collect();
        self.each(tasks, |search, i, answer| search.merge(arms[i], answer));
    }
}

#[cfg(test)]
mod tests {
    use super::super::tests::{cgp, lexicon, worker};
    use super::*;
    use std::sync::Mutex;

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
                                        let [lo, hi] = b.narrow_cell(&root, row, world, want, level).unwrap();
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
                            assert!(r.proved || r.lines.len() == 1, "position {at}: no proof");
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
                let r = solve(&kwg, &klv, v, &Settings { threads, deadline, ..Default::default() }, &mut trace);
                trace(&r);
                proved += usize::from(r.proved);
                total[0] += r.solves;
                total[1] += r.nodes;
                total[2] += r.elapsed.as_millis() as u64;
                println!("bag {bag} view {i} margin {} moves {} proved {} in {} ms, playouts {} solves {} nodes {}", v.scores[0] - v.scores[1], r.lines.len(), r.proved, r.elapsed.as_millis(), r.playouts, r.solves, r.nodes);
                if get("LOG", 0) > 0 {
                    print!("{log}");
                }
            }
            println!("BAG {bag} proved {proved} of {n}, solves {} nodes {} ms {}", total[0], total[1], total[2]);
        }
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
