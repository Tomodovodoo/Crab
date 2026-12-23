//! Which moves are compared, on which worlds, and how a pass spends its work.
//! Nothing here plays a tile: every function is one of its arguments only.
use super::{DEPTH, MOST, RACKS};
use crate::{
    Rack,
    belief::late::RackWeights,
    movegen::Action,
    player::{Rng, View, clock::Deadline, count, points},
};
use std::{collections::BinaryHeap, time::Instant};

/// A root move: its score and its static equity.
pub(super) type Row = (Action, i32, f32);

/// Play-outs this search needs to choose better than crab-deep-v2's six-ply
/// race, at bags 5 to 7 with its refinement. On recorded positions at bags 5
/// to 7 it was ahead at 22,000 to 44,000 (half of 48 turns lay there); fewer
/// were not measured. At bags 8 to 14 it was level at 155,000.
pub fn enough(bag: usize) -> u64 {
    if bag <= 7 { 20_000 } else { 200_000 }
}
/// More play-outs a second than one thread makes: 47,000 in the match of 22
/// December 2026.
const FASTEST: f64 = 50_000.;
/// The share of the turn after which the search looks at how far it will get.
pub(super) const LOOK: u32 = 8;

/// The play-outs a turn has time for, at the most.
fn room(threads: usize, deadline: &Deadline) -> f64 {
    deadline.target.saturating_duration_since(Instant::now()).as_secs_f64() * threads as f64 * FASTEST
}

/// Whether a turn can be long enough for [`enough`] play-outs.
pub fn has_time(bag: usize, threads: usize, deadline: &Deadline) -> bool {
    room(threads, deadline) >= enough(bag) as f64
}

/// Moves compared at the least and at the most, and the play-outs a turn must
/// have room for to compare one more. A first look at a move costs ten. With
/// a blank, a hundred moves can be the same few bingos: in the match of 22
/// December 2026 the best move stood 123rd, outside, and 21 points of win
/// chance went with it.
const FIELD: [usize; 2] = [100, 1_000];
const FOR_ONE: f64 = 2_000.;
/// One in so many of them is kept for each number of tiles played.
const EACH: usize = 12;

/// How many moves a turn compares.
pub(super) fn width(threads: usize, deadline: Option<&Deadline>) -> usize {
    deadline.map_or(FIELD[0], |d| ((room(threads, d) / FOR_ONE) as usize).clamp(FIELD[0], FIELD[1]))
}

/// The moves compared, of all legal ones, the best static equity first.
pub(super) fn choose(mut rows: Vec<Row>, width: usize) -> Vec<Row> {
    // The best by static equity, and the best of each number of tiles
    // played: how many stay in the bag matters more here than equity knows.
    let mut kinds = [0; 8];
    let mut at = 0;
    rows.retain(|r| {
        at += 1;
        kinds[super::takes(r.0)] += 1;
        at <= width || kinds[super::takes(r.0)] <= width / EACH || r.0 == Action::Pass
    });
    rows
}

/// An opponent rack and an order of the bag.
pub(super) struct World {
    pub theirs: Rack,
    pub bag: [u8; MOST],
}

/// The worlds of a turn.
pub(super) struct Worlds {
    /// The opponent's racks with their running weight, alike racks together.
    /// Empty where they are too many: then they are dealt.
    racks: Vec<(f64, Rack)>,
    unseen: Rack,
    opponent: usize,
    bag: usize,
    seed: u64,
}

impl Worlds {
    pub fn new(view: &View, racks: Option<&RackWeights>, seed: u64) -> Self {
        let bag = count(&view.unseen) - view.opponent_rack_size;
        let racks = match racks {
            Some(racks) => rack_walk(racks),
            None if bag <= crate::belief::late::MOST_BAG => rack_walk(&RackWeights::uniform(view)),
            None => Vec::new(),
        };
        Self { racks, unseen: view.unseen, opponent: view.opponent_rack_size, bag, seed }
    }

    /// World number `at`: a function of the seed and the number.
    pub fn at(&self, at: usize) -> World {
        let mut rng = Rng::new(self.seed ^ (at as u64).wrapping_mul(0xd134_2543_de82_ef95));
        let mut left = self.unseen;
        let mut bag = [0; MOST];
        if let Some(&(total, _)) = self.racks.last() {
            // Steps of the golden ratio leave no gap and no cluster.
            let start = (self.seed >> 12) as f64 / (1u64 << 52) as f64;
            let u = (start + at as f64 * 0.618_033_988_749_894_9).fract() * total;
            let theirs = self.racks[self.racks.partition_point(|r| r.0 <= u).min(self.racks.len() - 1)].1;
            for (l, n) in left.iter_mut().zip(theirs) {
                *l -= n;
            }
            let mut n = 0;
            for (t, &k) in left.iter().enumerate() {
                for _ in 0..k {
                    bag[n] = t as u8;
                    n += 1;
                }
            }
            debug_assert_eq!(n, self.bag);
            rng.shuffle(&mut bag[..n]);
            return World { theirs, bag };
        }
        let mut tiles: Vec<u8> = left.iter().enumerate().flat_map(|(t, &n)| std::iter::repeat_n(t as u8, n.into())).collect();
        rng.shuffle(&mut tiles);
        let mut theirs = [0; 27];
        tiles[..self.opponent].iter().for_each(|&t| theirs[usize::from(t)] += 1);
        bag[..self.bag].copy_from_slice(&tiles[self.opponent..]);
        World { theirs, bag }
    }
}

/// The opponent's racks with their running weights. Alike racks (blanks,
/// then the S, then the points held) lie side by side, so a walk in even
/// steps meets every kind in proportion.
fn rack_walk(racks: &RackWeights) -> Vec<(f64, Rack)> {
    let mut all = racks.racks();
    all.sort_by_key(|&(r, _)| (r[26], r[18], points(&r), r));
    let mut total = 0.;
    all.into_iter()
        .filter(|r| r.1 > 0.)
        .map(|(rack, weight)| {
            total += weight;
            (total, rack)
        })
        .collect()
}

fn normal(x: f64) -> f64 {
    (-x * x / 2.).exp() / (2. * std::f64::consts::PI).sqrt()
}

/// P(Z > x), Abramowitz and Stegun 26.2.17.
pub(super) fn tail(x: f64) -> f64 {
    if x < 0. {
        return 1. - tail(-x);
    }
    let t = 1. / (1. + 0.2316419 * x);
    normal(x) * t * (0.319381530 + t * (-0.356563782 + t * (1.781477937 + t * (-1.821255978 + t * 1.330274429))))
}

/// What playing the leader is expected to cost against a move `gap` behind
/// it, known with this variance.
pub(super) fn loss(gap: f64, variance: f64) -> f64 {
    let sd = variance.sqrt();
    if sd < 1e-9 {
        return (-gap).max(0.);
    }
    let z = gap / sd;
    sd * (normal(z) - z * tail(z)).max(0.)
}

/// The same before the search may stop for it. Moves miss what is expected of
/// them with fatter tails than a normal's (kurtosis near 5 on 412 moves at
/// bags 8 to 14), so here one error in ten is three times as wide. A plan
/// made with such tails spends too much on moves far behind.
pub(super) fn doubt(gap: f64, variance: f64) -> f64 {
    const SHARE: f64 = 0.1;
    const WILD: f64 = 9.;
    let variance = variance / (1. - SHARE + SHARE * WILD);
    (1. - SHARE) * loss(gap, variance) + SHARE * loss(gap, WILD * variance)
}

/// An expected loss not worth another question. The plan asks until then and
/// a search ends there, by this one line: when the end waited for less than
/// the plan did, the plan ran empty first and the turn ended on that.
pub(super) fn certain(loss: f64) -> bool {
    loss <= 1e-5
}

/// How much of a term that lies `apart` between moves (variance) stays open
/// after `n` racks with this noise.
pub(super) fn left_open(apart: f64, noise: f64, n: usize) -> f64 {
    if n == 0 { apart } else { apart * noise / (apart * n as f64 + noise) }
}

/// Racks of the move tried on most, by level.
pub(super) fn most(cells: impl Iterator<Item = [usize; DEPTH]>) -> [usize; DEPTH] {
    cells.fold([0; DEPTH], |most, c| std::array::from_fn(|l| most[l].max(c[l])))
}

/// Whether a move was tried on at least half of those, at every level. A look
/// adds half as many again, so that is one look behind at the most.
pub(super) fn caught_up(cells: &[usize; DEPTH], most: &[usize; DEPTH]) -> bool {
    cells.iter().zip(most).all(|(n, most)| 2 * n >= *most)
}

/// What a turn that ends now knows of a move.
#[derive(Clone, Copy)]
pub(super) struct Claim {
    /// What the leader is ahead by, and the standard error of that.
    pub gap: f64,
    pub error: f64,
    /// Racks tried.
    pub cells: [usize; DEPTH],
}

/// The move to play if the turn ends now. `last` was that move before.
///
/// A leader that has [`caught_up`] plays.
///
/// For one that has not, `last` plays: it was asked, the new one was not. In
/// position 27 of 23 December 2026 (four tiles in the bag) the clock cut the
/// pass in which a new leader with 40 racks of searched replies was to catch up
/// with rivals on 202 to 454. It said 43.5% and won 21% of 200 worlds, the
/// leader before it won 48%.
///
/// `last` plays as long as it lies no more than three errors behind. The best
/// of some hundred equal moves looks about that much better than it is, so a
/// larger gap is no luck of the draw. Then the best placed move that has caught
/// up plays, within the same three errors, and without one the leader.
pub(super) fn answer(moves: &[Claim], lead: usize, last: usize) -> usize {
    const FAR: f64 = 3.;
    let most = most(moves.iter().map(|m| m.cells));
    let caught_up = |i: usize| caught_up(&moves[i].cells, &most);
    let near = |i: usize| moves[i].gap <= FAR * moves[i].error;
    if caught_up(lead) {
        lead
    } else if near(last) {
        last
    } else {
        (0..moves.len())
            .filter(|&i| caught_up(i) && near(i))
            .min_by(|&i, &j| moves[i].gap.total_cmp(&moves[j].gap))
            .unwrap_or(lead)
    }
}

/// More racks for a move at a level, ordered by what they are worth.
struct Offer {
    worth: f64,
    arm: usize,
    level: usize,
    to: usize,
}
impl Ord for Offer {
    fn cmp(&self, o: &Self) -> std::cmp::Ordering {
        self.worth.total_cmp(&o.worth).then(o.arm.cmp(&self.arm)).then(o.level.cmp(&self.level))
    }
}
impl PartialOrd for Offer {
    fn partial_cmp(&self, o: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(o))
    }
}
impl PartialEq for Offer {
    fn eq(&self, o: &Self) -> bool {
        self.cmp(o).is_eq()
    }
}
impl Eq for Offer {}

/// What the plan knows of a move.
pub(super) struct Standing {
    /// What the leader is ahead by.
    pub gap: f64,
    /// Variance of each level's term on one rack, noise and all.
    pub noise: [f64; DEPTH],
    /// Racks tried.
    pub cells: [usize; DEPTH],
    /// Work of one rack.
    pub cost: [f64; DEPTH],
}

/// What a pass is planned from.
pub(super) struct Plan<'a> {
    pub moves: &'a [Standing],
    pub lead: usize,
    /// How far each level's term lies apart between two moves (variance).
    pub apart: [f64; DEPTH],
    /// Racks of a move's first look.
    pub first: [usize; DEPTH],
    /// The highest level used.
    pub top: usize,
    /// Nothing has been tried yet.
    pub opening: bool,
}

impl Plan<'_> {
    /// How uncertain a move's gap is once it has these racks.
    pub fn variance(&self, arm: usize, cells: &[usize; DEPTH]) -> f64 {
        (0..=self.top).map(|l| left_open(self.apart[l], self.moves[arm].noise[l], cells[l])).sum()
    }

    /// The best use of more work on `arm`, given the racks it will have.
    /// `loss` says what the move may still cost.
    fn offer(&self, arm: usize, cells: &[usize; DEPTH], budget: f64, loss: fn(f64, f64) -> f64) -> Option<Offer> {
        let m = &self.moves[arm];
        let now = loss(m.gap, self.variance(arm, cells));
        (0..=self.top)
            .map(|level| {
                // Half as many again, if that is no more than the pass has
                // room for, and up to the end of a block.
                let most = (budget / m.cost[level]) as usize;
                let to = RACKS.whole((cells[level] + (cells[level] / 2).min(most).max(self.first[level])) as u64) as usize;
                let mut then = *cells;
                then[level] = to;
                let drop = now - loss(m.gap, self.variance(arm, &then));
                Offer { worth: drop / (m.cost[level] * (to - cells[level]) as f64), arm, level, to }
            })
            .max()
            .filter(|o| o.worth > 0. && !certain(now))
    }

    /// The racks every move should have by the end of the pass, and the work
    /// that takes. A plan by a normal's tails has no more questions about a
    /// rival some three errors behind, while [`doubt`], which ends the search,
    /// still counts its rare large misses. Then what is in doubt gets the
    /// pass, so that the plan is empty only when the search is done.
    pub fn spend(&self, budget: f64) -> (Vec<[usize; DEPTH]>, f64) {
        let plan = self.give(budget, loss);
        if plan.0.iter().zip(self.moves).any(|(c, m)| *c != m.cells) { plan } else { self.give(budget, doubt) }
    }

    /// The offers that take most off the expected loss for their cost, until
    /// the budget is spent. The leader is tried on every rack a rival is.
    fn give(&self, budget: f64, loss: fn(f64, f64) -> f64) -> (Vec<[usize; DEPTH]>, f64) {
        let (moves, lead) = (self.moves, self.lead);
        let mut cells: Vec<[usize; DEPTH]> = moves.iter().map(|m| m.cells).collect();
        let mut spent = 0.;
        if self.opening {
            // However clear it looks, a few moves are played out once.
            for i in (0..moves.len().min(8)).chain([lead]) {
                cells[i][0] = self.first[0];
            }
        }
        // A new leader first catches up with the racks its rivals have seen.
        for level in 0..DEPTH {
            let most = cells.iter().map(|c| c[level]).max().unwrap_or(0);
            spent += moves[lead].cost[level] * (most - cells[lead][level]) as f64;
            cells[lead][level] = most;
        }
        let mut offers: BinaryHeap<Offer> = (0..moves.len()).filter(|&i| i != lead).filter_map(|i| self.offer(i, &cells[i], budget, loss)).collect();
        while spent < budget
            && let Some(o) = offers.pop()
        {
            spent += moves[o.arm].cost[o.level] * (o.to - cells[o.arm][o.level]) as f64;
            cells[o.arm][o.level] = o.to;
            let own = &mut cells[lead][o.level];
            if o.to > *own {
                spent += moves[lead].cost[o.level] * (o.to - *own) as f64;
                *own = o.to;
            }
            offers.extend(self.offer(o.arm, &cells[o.arm], budget, loss));
        }
        (cells, spent)
    }
}
