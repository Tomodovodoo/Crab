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
/// More play-outs a second than one thread makes.
const FASTEST: f64 = 20_000.;
/// The share of the turn after which the search looks at how far it will get.
pub(super) const LOOK: u32 = 8;

/// Whether a turn can be long enough for [`enough`] play-outs.
pub fn has_time(bag: usize, threads: usize, deadline: &Deadline) -> bool {
    deadline.target.saturating_duration_since(Instant::now()).as_secs_f64() * threads as f64 * FASTEST >= enough(bag) as f64
}

/// Moves compared: the first by static equity, and the first of each number
/// of tiles played.
const FIELD: usize = 100;
const FIELD_EACH: usize = 8;

/// The moves compared, of all legal ones, the best static equity first.
pub(super) fn choose(mut rows: Vec<Row>) -> Vec<Row> {
    // The best by static equity, and the best of each number of tiles
    // played: how many stay in the bag matters more here than equity knows.
    let mut kinds = [0; 8];
    let mut at = 0;
    rows.retain(|r| {
        at += 1;
        kinds[super::takes(r.0)] += 1;
        at <= FIELD || kinds[super::takes(r.0)] <= FIELD_EACH || r.0 == Action::Pass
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

/// How much of a term that lies `apart` between moves (variance) stays open
/// after `n` racks with this noise.
pub(super) fn left_open(apart: f64, noise: f64, n: usize) -> f64 {
    if n == 0 { apart } else { apart * noise / (apart * n as f64 + noise) }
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
    /// Expected loss below which a move is not looked at again.
    pub certain: f64,
    /// Nothing has been tried yet.
    pub opening: bool,
}

impl Plan<'_> {
    /// How uncertain a move's gap is once it has these racks.
    pub fn variance(&self, arm: usize, cells: &[usize; DEPTH]) -> f64 {
        (0..=self.top).map(|l| left_open(self.apart[l], self.moves[arm].noise[l], cells[l])).sum()
    }

    /// The best use of more work on `arm`, given the racks it will have.
    fn offer(&self, arm: usize, cells: &[usize; DEPTH], budget: f64) -> Option<Offer> {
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
            .filter(|o| o.worth > 0. && now > self.certain)
    }

    /// The racks every move should have by the end of the pass, and the work
    /// that takes: the offers that take most off the expected loss for their
    /// cost, until the budget is spent. The leader is tried on every rack a
    /// rival is.
    pub fn spend(&self, budget: f64) -> (Vec<[usize; DEPTH]>, f64) {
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
        let mut offers: BinaryHeap<Offer> = (0..moves.len()).filter(|&i| i != lead).filter_map(|i| self.offer(i, &cells[i], budget)).collect();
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
            offers.extend(self.offer(o.arm, &cells[o.arm], budget));
        }
        (cells, spent)
    }
}
