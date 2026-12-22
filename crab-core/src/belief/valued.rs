//! Last-move inference of the opponent's kept tiles with a choice model
//! scored by a value function.
//!
//! The observer saw a board, a move and the pool it could not see. For each
//! hypothetical rack the opponent might have held, the exact generator lists
//! its legal actions, static equity (score plus KLV2 leave) ranks them, and
//! the afterstates of the best `top` plus the seen move are valued by the
//! caller's scorer as the mover's match points. The likelihood of the seen
//! move is a softmax of those values. A log-linear mix with the static
//! softmax of [`super`] is available: `q_net^w * q_static^(1 - w)`.
//!
//! An exchange hides its discards, so its likelihood sums over every discard
//! of the seen count, each with its own afterstate (the kept leave differs).
//!
//! Hypotheses come in two stages. Up to `candidates` racks are scored by the
//! static policy alone, every feasible rack when that many exist and a
//! physical sample otherwise. The scorer then values all of them when at
//! most `exact` exist, and otherwise an importance sample of `leaves` draws
//! made in proportion to prior times the square root of the static
//! likelihood, with weights that keep sums over the prior unbiased.
//!
//! Nothing here can read a hidden rack: [`Model::new`] takes a
//! [`PublicTurn`] and the lexicon, and every later call goes through it.
//!
//! The afterstate row shows the mover's kept leave before its refill and no
//! tiles for the observer, whose rack the mover could not see. Those seven
//! tiles stay in the unassigned pool with the bag, as in a depth-one row
//! whose other leave is unknown.
use super::{
    Belief, LastMove, Seen, count, physical_probability,
    single::{distinct, draw, leaves, minus, plus},
    ways,
};
use crate::{
    Rack,
    klv::Klv,
    movegen::{Action, Cell, Kwg, Prepared, nonplacements},
    player::{
        Rng,
        cutoff::greedy::{Leaf, LeafMove},
        match_expectation, points,
    },
    referee::DISTRIBUTION,
};
use rayon::prelude::*;
use std::collections::{BTreeMap, HashMap};

/// Temperatures of the static softmax, in equity points.
pub const STATIC_TEMPERATURES: [f64; 9] = [1., 1.5, 2., 3., 4., 6., 8., 12., 20.];
/// Static policy that steers the importance sample: index into
/// [`STATIC_TEMPERATURES`] and uniform floor.
pub const REFERENCE: (usize, f64) = (2, 0.05);

/// Everything the observer knew as the opponent moved.
#[derive(Clone, Debug, PartialEq)]
pub struct PublicTurn {
    pub last: LastMove,
    /// Scores before the move, mover first.
    pub scores: [i32; 2],
    /// Consecutive scoreless turns before the move.
    pub scoreless: u8,
    /// Exchanges each seat had made before the move, mover first.
    pub exchanges: [u16; 2],
    /// The observer's own move just before, which both seats saw.
    pub previous: LeafMove,
}

#[derive(Clone, Copy, Debug)]
pub struct Settings {
    /// Most racks to score with the static policy.
    pub candidates: usize,
    /// Value every candidate when at most this many exist, which makes the
    /// posterior exact whenever the candidates list every feasible rack.
    pub exact: usize,
    /// Racks drawn for the scorer when the candidates exceed `exact`.
    pub leaves: usize,
    /// Static rank below which an action's afterstate is valued.
    pub top: usize,
    /// Most discards of one rack to value after an exchange. The rest take
    /// the value of the last one valued, moved by the native difference.
    pub discards: usize,
    /// Rows per scorer call.
    pub batch: usize,
    pub seed: u64,
}

impl Default for Settings {
    fn default() -> Self {
        Self { candidates: 1024, exact: 256, leaves: 256, top: 32, discards: 35, batch: 128, seed: 0 }
    }
}

/// One legal action of a hypothetical rack.
#[derive(Clone, Copy, Debug)]
pub struct Move {
    pub action: Action,
    pub score: i32,
    /// Score plus KLV2 leave.
    pub equity: f32,
    /// Position among all the rack's actions by static equity.
    pub rank: u16,
    /// The mover's match points after it. NaN until valued.
    pub value: f32,
}

/// A hypothetical rack's legal actions under the static policy, and after
/// [`Model::value`] the values of its best afterstates.
#[derive(Clone, Debug)]
pub struct Appraisal {
    pub rack: Rack,
    pub actions: f64,
    pub peak: f64,
    /// Sum of exp((equity - peak) / T) for each static temperature.
    pub totals: [f64; STATIC_TEMPERATURES.len()],
    /// Actions matching what was seen, best static equity first. One for a
    /// placement or a pass, every discard of the seen count for an exchange.
    pub seen: Vec<Move>,
    /// The other actions among the static top `top`.
    pub others: Vec<Move>,
}

/// One point of the choice model.
#[derive(Clone, Copy, Debug)]
pub struct Policy {
    /// Soften log odds of the match points instead of the match points.
    pub log_odds: bool,
    /// Temperature of the value softmax, in units of the utility.
    pub temperature: f64,
    /// Static rank below which an action competes with the seen move.
    pub top: usize,
    /// Weight of the value softmax in the log-linear mix.
    pub weight: f64,
    /// Static softmax: index into [`STATIC_TEMPERATURES`] and uniform floor.
    pub static_temperature: usize,
    pub floor: f64,
}

fn utility(value: f32, log_odds: bool) -> f64 {
    let v = f64::from(value);
    if log_odds {
        let p = v.clamp(1e-4, 1. - 1e-4);
        (p / (1. - p)).ln()
    } else {
        v
    }
}

impl Appraisal {
    /// Static probability of an action with this equity.
    pub fn static_q(&self, temperature: usize, floor: f64, equity: f32) -> f64 {
        (1. - floor) * ((f64::from(equity) - self.peak) / STATIC_TEMPERATURES[temperature]).exp()
            / self.totals[temperature]
            + floor / self.actions
    }

    /// Static probability of what was seen, summed over hidden discards.
    pub fn static_likelihood(&self, temperature: usize, floor: f64) -> f64 {
        self.seen.iter().map(|m| self.static_q(temperature, floor, m.equity)).sum()
    }

    /// Log probability of each seen action under the value softmax over the
    /// seen actions and the others ranked below `top`.
    pub fn net_logs(&self, log_odds: bool, temperature: f64, top: usize, out: &mut Vec<f64>) {
        out.clear();
        let soft = |m: &Move| utility(m.value, log_odds) / temperature;
        let field = || {
            self.seen.iter().chain(self.others.iter().filter(move |m| usize::from(m.rank) < top))
        };
        let peak = field().map(soft).fold(f64::NEG_INFINITY, f64::max);
        let total: f64 = field().map(|m| (soft(m) - peak).exp()).sum();
        out.extend(self.seen.iter().map(|m| soft(m) - peak - total.ln()));
    }

    /// The mixed probability of each seen action.
    pub fn parts(&self, policy: &Policy) -> Vec<f64> {
        let mut logs = Vec::new();
        self.net_logs(policy.log_odds, policy.temperature, policy.top, &mut logs);
        self.seen
            .iter()
            .zip(logs)
            .map(|(m, net)| {
                let fixed = self.static_q(policy.static_temperature, policy.floor, m.equity).ln();
                (policy.weight * net + (1. - policy.weight) * fixed).exp()
            })
            .collect()
    }

    pub fn likelihood(&self, policy: &Policy) -> f64 {
        self.parts(policy).iter().sum()
    }
}

/// Scorer rows spent on one call.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Tally {
    /// Afterstates sent to the scorer.
    pub rows: usize,
    /// Afterstates the scorer cannot take (an emptied bag or a sixth
    /// scoreless turn), valued by the native match expectation.
    pub native: usize,
}

/// Picks at most `picks` of the items for closer scoring. Returns each
/// chosen index with the factor that keeps a weighted sum unbiased: the sum
/// of `factor * term` over the result estimates the sum of every term. All
/// items come back with factor one when at most `exact` exist. Otherwise
/// `picks` draws are made in proportion to `mass`.
pub fn select(mass: &[f64], exact: usize, picks: usize, rng: &mut Rng) -> Vec<(usize, f64)> {
    if mass.len() <= exact {
        return (0..mass.len()).map(|i| (i, 1.)).collect();
    }
    let mut total = 0.;
    let cumulative: Vec<f64> = mass
        .iter()
        .map(|&m| {
            total += m;
            total
        })
        .collect();
    if total <= 0. {
        return Vec::new();
    }
    let mut drawn = BTreeMap::new();
    for _ in 0..picks {
        let target = (rng.next() >> 11) as f64 / (1u64 << 53) as f64 * total;
        let at = cumulative.partition_point(|&c| c <= target).min(mass.len() - 1);
        *drawn.entry(at).or_insert(0u32) += 1;
    }
    drawn
        .into_iter()
        .map(|(i, times)| (i, total * f64::from(times) / (picks as f64 * mass[i])))
        .collect()
}

struct After {
    leave: Rack,
    unassigned: Rack,
    scores: [i32; 2],
    history: [LeafMove; 2],
    exchanges: [u16; 2],
    bag: u8,
    scoreless: u8,
    native_spread: f32,
    native_mp: f32,
    /// The scorer takes this row.
    live: bool,
}

pub struct Model<'a> {
    kwg: &'a Kwg,
    klv: &'a Klv,
    turn: &'a PublicTurn,
    settings: Settings,
    prepared: Prepared<'a>,
    /// Tiles not on the board before the move.
    free: Rack,
}

impl<'a> Model<'a> {
    pub fn new(kwg: &'a Kwg, klv: &'a Klv, turn: &'a PublicTurn, settings: Settings) -> Self {
        let mut free = DISTRIBUTION;
        for &cell in turn.last.board.iter().filter(|&&cell| cell != 0) {
            free[if cell & 128 != 0 { 26 } else { usize::from(cell & 127) - 1 }] -= 1;
        }
        Self { kwg, klv, turn, settings, prepared: Prepared::new(kwg, &turn.last.board), free }
    }

    pub fn turn(&self) -> &PublicTurn {
        self.turn
    }

    /// Every legal action of the rack on the board before the move.
    pub fn appraise(&self, rack: &Rack) -> Appraisal {
        let mut all: Vec<Move> = Vec::new();
        let mut push = |action, score: i32, equity| {
            all.push(Move { action, score, equity, rank: 0, value: f32::NAN })
        };
        for lane in 0..30 {
            self.prepared.walk_lane(lane, *rack, |action, score, leave: Rack| {
                push(action, score, score as f32 + self.klv.leave_value(&leave))
            });
        }
        nonplacements(*rack, self.turn.last.bag, |action| {
            let leave = minus(rack, &action.consumed()).expect("exchange outside its rack");
            push(action, 0, self.klv.leave_value(&leave))
        });
        let peak = all.iter().map(|m| m.equity).fold(f32::NEG_INFINITY, f32::max) as f64;
        let mut totals = [0.; STATIC_TEMPERATURES.len()];
        for m in &all {
            for (total, t) in totals.iter_mut().zip(STATIC_TEMPERATURES) {
                *total += ((f64::from(m.equity) - peak) / t).exp();
            }
        }
        let actions = all.len() as f64;
        let order = |a: &Move, b: &Move| b.equity.total_cmp(&a.equity).then(a.action.cmp(&b.action));
        let matches = |m: &Move| match (&self.turn.last.seen, m.action) {
            (Seen::Place(placement, _), action) => *placement == action,
            (Seen::Exchange(n), Action::Exchange(gone)) => count(&gone) == usize::from(*n),
            (Seen::Pass, Action::Pass) => true,
            _ => false,
        };
        let top = self.settings.top.min(all.len());
        if top < all.len() && top > 0 {
            all.select_nth_unstable_by(top - 1, order);
        }
        let (head, tail) = all.split_at_mut(top);
        head.sort_unstable_by(order);
        for (rank, m) in head.iter_mut().enumerate() {
            m.rank = rank as u16;
        }
        let mut seen: Vec<Move> = head.iter().filter(|m| matches(m)).copied().collect();
        seen.extend(tail.iter().filter(|m| matches(m)).map(|m| Move { rank: u16::MAX, ..*m }));
        seen.sort_unstable_by(order);
        let others = head.iter().filter(|m| !matches(m)).copied().collect();
        Appraisal { rack: *rack, actions, peak, totals, seen, others }
    }

    fn after(&self, rack: &Rack, mv: &Move) -> After {
        let used = mv.action.consumed();
        let leave = minus(rack, &used).expect("action outside its rack");
        let placed = matches!(mv.action, Action::Place(_));
        let before = self.turn.last.bag;
        let drawn = if placed { count(&used).min(before) } else { 0 };
        let bag = before - drawn;
        let scores = [self.turn.scores[0] + mv.score, self.turn.scores[1]];
        let scoreless = if mv.score == 0 { self.turn.scoreless + 1 } else { 0 };
        let mut unassigned = self.free;
        for t in 0..27 {
            unassigned[t] -= leave[t] + if placed { used[t] } else { 0 };
        }
        let margin = f64::from(scores[0] - scores[1]);
        let spread = if bag > 0 {
            margin + f64::from(self.klv.leave_value(&leave))
        } else {
            // Nothing is left to draw: both racks settle on face value, the
            // observer's seven and the mover's draw at the pool's mean.
            let mean = f64::from(points(&unassigned)) / (count(&unassigned).max(1)) as f64;
            margin + (7. - drawn as f64) * mean - f64::from(points(&leave))
        };
        After {
            leave,
            unassigned,
            scores,
            history: [self.turn.previous, LeafMove::from_action(mv.action, mv.score)],
            exchanges: [
                self.turn.exchanges[0] + u16::from(matches!(mv.action, Action::Exchange(_))),
                self.turn.exchanges[1],
            ],
            bag: bag as u8,
            scoreless,
            native_spread: spread as f32,
            native_mp: match_expectation::value(spread, bag, 1, scoreless >= 6) as f32,
            live: bag > 0 && scoreless < 6,
        }
    }

    /// The board after a placement and the generator cells that go with it.
    /// Only the rows and columns through the new tiles can differ.
    fn placed(&self, slots: &[u16; 7]) -> ([u8; 225], Prepared<'a>) {
        let mut board = self.turn.last.board;
        let squares = || slots.iter().take_while(|&&s| s != 0);
        for &s in squares() {
            board[usize::from(s >> 6) - 1] = ((s & 31) as u8 + 1) | if s & 32 != 0 { 128 } else { 0 };
        }
        let mut cells = self.prepared.cells;
        let mut done = [false; 225];
        for &s in squares() {
            let q = usize::from(s >> 6) - 1;
            for i in 0..15 {
                for square in [q / 15 * 15 + i, i * 15 + q % 15] {
                    if !std::mem::replace(&mut done[square], true) {
                        for (axis, lane) in cells.iter_mut().enumerate() {
                            lane[square] = Cell::compute(self.kwg, &board, axis, square);
                        }
                    }
                }
            }
        }
        (board, Prepared::from_cells(self.kwg, cells))
    }

    /// Values the afterstates of the chosen appraisals in place. `encode`
    /// turns an afterstate into a scorer row and `score` returns the last
    /// mover's match points of each row it is handed, at most `batch` a call.
    pub fn value<T: Send>(
        &self,
        appraisals: &mut [Appraisal],
        which: &[usize],
        encode: &(impl Fn(Leaf<'_, '_>) -> T + Sync),
        score: &mut impl FnMut(&[T]) -> Result<Vec<f32>, String>,
    ) -> Result<Tally, String> {
        let mut boards = vec![(self.turn.last.board, self.prepared.clone())];
        let mut index: HashMap<[u16; 7], usize> = HashMap::new();
        // Row, its board and where the value goes: appraisal, seen or other, position.
        let mut rows: Vec<(After, usize, (usize, bool, usize))> = Vec::new();
        let mut tally = Tally::default();
        let valued = |a: &Appraisal| a.seen.len().min(self.settings.discards.max(1));
        for &r in which {
            let a = &appraisals[r];
            if a.seen.is_empty() {
                continue;
            }
            let rack = a.rack;
            let field = a.seen[..valued(a)]
                .iter()
                .enumerate()
                .map(|(i, m)| (true, i, *m))
                .chain(a.others.iter().enumerate().map(|(i, m)| (false, i, *m)))
                .collect::<Vec<_>>();
            for (seen, at, mv) in field {
                let after = self.after(&rack, &mv);
                if !after.live {
                    tally.native += 1;
                    let slot = if seen { &mut appraisals[r].seen } else { &mut appraisals[r].others };
                    slot[at].value = after.native_mp;
                    continue;
                }
                let board = match mv.action {
                    Action::Place(slots) => *index.entry(slots).or_insert_with(|| {
                        boards.push(self.placed(&slots));
                        boards.len() - 1
                    }),
                    _ => 0,
                };
                rows.push((after, board, (r, seen, at)));
            }
        }
        tally.rows = rows.len();
        for chunk in rows.chunks(self.settings.batch.max(1)) {
            let encoded: Vec<T> = chunk
                .par_iter()
                .map(|(after, board, _)| {
                    encode(Leaf {
                        public_choice: true,
                        scores: after.scores,
                        history: after.history,
                        exchanges: after.exchanges,
                        board: &boards[*board].0,
                        prepared: &boards[*board].1,
                        kept: [after.leave, [0; 27]],
                        unassigned: after.unassigned,
                        margin: (after.scores[0] - after.scores[1]).clamp(-32768, 32767) as i16,
                        bag: after.bag,
                        scoreless: after.scoreless,
                        native_mp: after.native_mp,
                        native_spread: after.native_spread,
                    })
                })
                .collect();
            let values = score(&encoded)?;
            if values.len() != chunk.len() || values.iter().any(|v| !v.is_finite()) {
                return Err("scorer returned the wrong number of values or a nonfinite one".into());
            }
            for (&(_, _, (r, seen, at)), value) in chunk.iter().zip(values) {
                let slot = if seen { &mut appraisals[r].seen } else { &mut appraisals[r].others };
                slot[at].value = value;
            }
        }
        // Discards past the limit follow the last valued one by the native difference.
        for &r in which {
            let n = valued(&appraisals[r]);
            if n == 0 || n == appraisals[r].seen.len() {
                continue;
            }
            let rack = appraisals[r].rack;
            let anchor = appraisals[r].seen[n - 1];
            let base = self.after(&rack, &anchor).native_mp;
            for i in n..appraisals[r].seen.len() {
                let native = self.after(&rack, &appraisals[r].seen[i]).native_mp;
                appraisals[r].seen[i].value = (anchor.value + native - base).clamp(0., 1.);
            }
        }
        Ok(tally)
    }

    /// The posterior over what the opponent kept, from public inputs alone.
    pub fn infer<T: Send>(
        &self,
        encode: &(impl Fn(Leaf<'_, '_>) -> T + Sync),
        score: &mut impl FnMut(&[T]) -> Result<Vec<f32>, String>,
    ) -> Result<Inference, String> {
        let last = &self.turn.last;
        let s = &self.settings;
        let mut rng = Rng::new(s.seed ^ 0x243f6a8885a308d3);
        let placed = last.placed();
        let pool = minus(&last.unseen, &placed).ok_or("placed tiles outside the pool")?;
        let size = 7 - count(&placed);
        let listed = distinct(&pool, size) <= s.candidates.max(1) as u64;
        // Racks with prior weights in physical subsets of the unseen pool.
        let mut racks: Vec<(Rack, f64)> = Vec::new();
        if listed {
            for l in leaves(&pool, size) {
                let rack = plus(&placed, &l);
                racks.push((rack, ways(&last.unseen, &rack)));
            }
        } else {
            let mut at: HashMap<Rack, usize> = HashMap::new();
            for _ in 0..s.candidates {
                let l = draw(&pool, size, &mut rng);
                let rack = plus(&placed, &l);
                let weight = ways(&last.unseen, &rack) / (physical_probability(&pool, &l) * s.candidates as f64);
                match at.get(&rack) {
                    Some(&i) => racks[i].1 += weight,
                    None => {
                        at.insert(rack, racks.len());
                        racks.push((rack, weight));
                    }
                }
            }
        }
        let mut candidates: Vec<Appraisal> = racks.par_iter().map(|(rack, _)| self.appraise(rack)).collect();
        let prior: Vec<f64> = racks.iter().map(|r| r.1).collect();
        let mass: Vec<f64> = candidates
            .iter()
            .zip(&prior)
            .map(|(a, w)| w * a.static_likelihood(REFERENCE.0, REFERENCE.1).sqrt())
            .collect();
        let scored: Vec<(usize, f64)> =
            select(&mass, s.exact, s.leaves.max(1), &mut rng).into_iter().map(|(i, f)| (i, f * prior[i])).collect();
        let which: Vec<usize> = scored.iter().map(|s| s.0).collect();
        let tally = self.value(&mut candidates, &which, encode, score)?;
        Ok(Inference {
            enumerated: listed && candidates.len() <= s.exact,
            listed,
            candidates,
            prior,
            scored,
            tally,
            unseen: last.unseen,
            draws: last.draws(),
        })
    }
}

pub struct Inference {
    /// Every rack scored by the static policy.
    pub candidates: Vec<Appraisal>,
    /// Prior weight of each candidate in physical subsets of the unseen
    /// pool: a sum of weight times f over the candidates estimates the sum
    /// of ways(unseen, rack) f(rack) over every feasible rack.
    pub prior: Vec<f64>,
    /// Candidates valued by the scorer, each with the weight that plays the
    /// part of `prior` in a sum over them alone.
    pub scored: Vec<(usize, f64)>,
    /// Every feasible rack was a candidate.
    pub listed: bool,
    /// Every feasible rack was valued, so the posterior is exact.
    pub enumerated: bool,
    pub tally: Tally,
    unseen: Rack,
    draws: usize,
}

impl Inference {
    /// Prior-weighted likelihood of the seen move under the mixed policy.
    pub fn evidence(&self, policy: &Policy) -> f64 {
        self.scored.iter().map(|&(i, w)| w * self.candidates[i].likelihood(policy)).sum()
    }

    /// Kept leave, the pool its refill came from and weight, for every way a
    /// valued rack could have made the seen move.
    pub fn particles(&self, policy: &Policy) -> Vec<(Rack, Rack, f64)> {
        let mut out = Vec::new();
        for &(i, w) in &self.scored {
            let a = &self.candidates[i];
            let pool = minus(&self.unseen, &a.rack).expect("hypothesis outside the pool");
            for (m, part) in a.seen.iter().zip(a.parts(policy)) {
                let leave = minus(&a.rack, &m.action.consumed()).expect("action outside its rack");
                out.push((leave, pool, w * part));
            }
        }
        out
    }

    /// The same particles under the static policy alone, over every candidate.
    pub fn static_particles(&self, temperature: usize, floor: f64) -> Vec<(Rack, Rack, f64)> {
        let mut out = Vec::new();
        for (a, w) in self.candidates.iter().zip(&self.prior) {
            let pool = minus(&self.unseen, &a.rack).expect("hypothesis outside the pool");
            for m in &a.seen {
                let leave = minus(&a.rack, &m.action.consumed()).expect("action outside its rack");
                out.push((leave, pool, w * a.static_q(temperature, floor, m.equity)));
            }
        }
        out
    }

    /// What a root sampler draws from: weighted leaves with their refill pools.
    pub fn belief(&self, policy: &Policy) -> Belief {
        Belief::from_weighted(self.particles(policy), self.draws, self.scored.len(), self.enumerated)
    }

    /// Probability of each distinct kept leave.
    pub fn posterior(&self, policy: &Policy) -> Vec<(Rack, f64)> {
        let mut by: BTreeMap<Rack, f64> = BTreeMap::new();
        let mut total = 0.;
        for (leave, _, w) in self.particles(policy) {
            *by.entry(leave).or_default() += w;
            total += w;
        }
        by.into_iter().map(|(leave, w)| (leave, w / total)).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::belief::single::containing_mass;

    fn rack(text: &str) -> Rack {
        let mut r = [0; 27];
        for c in text.bytes() {
            r[if c == b'?' { 26 } else { usize::from(c - b'A') }] += 1;
        }
        r
    }

    fn assets() -> (Kwg, Klv) {
        let read = |key| std::fs::read(std::env::var(key).unwrap()).unwrap();
        (Kwg::from_bytes(&read("CRAB_KWG")).unwrap(), Klv::from_bytes(&read("CRAB_KLV")).unwrap())
    }

    /// CARE across the center, then the opponent adds tiles from `rack`.
    fn turn(lex: &Kwg, hidden: &Rack, observer: &Rack, seen: impl Fn(&Model) -> Seen) -> PublicTurn {
        let mut board = [0u8; 225];
        board[110..114].copy_from_slice(&[3, 1, 18, 5]);
        let mut unseen = DISTRIBUTION;
        for t in [2, 0, 17, 4] {
            unseen[t] -= 1;
        }
        for t in 0..27 {
            unseen[t] -= observer[t];
        }
        assert!(minus(&unseen, hidden).is_some());
        let bag = count(&unseen) - 7;
        let draft = PublicTurn {
            last: LastMove::new(board, unseen, bag, Seen::Pass).unwrap(),
            scores: [0, 12],
            scoreless: 0,
            exchanges: [0, 0],
            previous: LeafMove::Place([(111 << 6) | 2, (112 << 6), (113 << 6) | 17, (114 << 6) | 4, 0, 0, 0], 12),
        };
        let klv = Klv::from_bytes(&std::fs::read(std::env::var("CRAB_KLV").unwrap()).unwrap()).unwrap();
        let seen = seen(&Model::new(lex, &klv, &draft, Settings::default()));
        PublicTurn { last: LastMove::new(board, unseen, bag, seen).unwrap(), ..draft }
    }

    /// The best static placement of the hidden rack that uses `tiles` tiles.
    fn best_play(tiles: usize, hidden: Rack) -> impl Fn(&Model) -> Seen {
        move |model| {
            let mut best: Option<Move> = None;
            for lane in 0..30 {
                model.prepared.walk_lane(lane, hidden, |action, score, leave: Rack| {
                    let equity = score as f32 + model.klv.leave_value(&leave);
                    if count(&action.consumed()) == tiles && best.is_none_or(|b| equity > b.equity) {
                        best = Some(Move { action, score, equity, rank: 0, value: 0. });
                    }
                });
            }
            let action = best.expect("no play of that length").action;
            Seen::Place(action, action.consumed())
        }
    }

    /// A stand-in value: a fixed function of the row a scorer would see.
    fn encode(leaf: Leaf<'_, '_>) -> f32 {
        let kept: f32 = leaf.kept[0].iter().enumerate().map(|(t, &n)| (t % 5) as f32 * f32::from(n)).sum();
        let value: f32 = 0.5 + 0.004 * leaf.native_spread + 0.01 * kept;
        value.clamp(0.01, 0.99)
    }

    fn echo(rows: &[f32]) -> Result<Vec<f32>, String> {
        Ok(rows.to_vec())
    }

    fn policy(weight: f64) -> Policy {
        Policy { log_odds: true, temperature: 0.1, top: 16, weight, static_temperature: 2, floor: 0.02 }
    }

    #[test]
    #[ignore = "requires CRAB_KWG and CRAB_KLV"]
    fn posterior_ignores_the_hidden_rack() {
        let (lex, klv) = assets();
        let observer = rack("DEINORS");
        // Two different hidden racks make the same public move.
        let seen = best_play(5, rack("AEGLNST"));
        let a = turn(&lex, &rack("AEGLNST"), &observer, &seen);
        let b = turn(&lex, &rack("AEGLNSQ"), &observer, |m| seen(m));
        let Seen::Place(action, used) = &a.last.seen else { unreachable!() };
        assert_eq!(count(used), 5);
        // Both racks hold the played tiles, so both could have made the move.
        let b = PublicTurn { last: LastMove::new(b.last.board, b.last.unseen, b.last.bag, Seen::Place(*action, *used)).unwrap(), ..b };
        assert_eq!(a, b, "the public input must not depend on the hidden rack");
        let run = |t: &PublicTurn| {
            let model = Model::new(&lex, &klv, t, Settings { seed: 7, ..Settings::default() });
            model.infer(&encode, &mut echo).unwrap().posterior(&policy(0.5))
        };
        assert_eq!(run(&a), run(&b));
    }

    #[test]
    #[ignore = "requires CRAB_KWG and CRAB_KLV"]
    fn posterior_is_a_distribution_and_sampling_keeps_sums_unbiased() {
        let (lex, klv) = assets();
        let hidden = rack("AEGLNST");
        let t = turn(&lex, &hidden, &rack("DEINORS"), best_play(5, hidden));
        let exact = Model::new(&lex, &klv, &t, Settings { exact: 4096, candidates: 4096, ..Settings::default() });
        let whole = exact.infer(&encode, &mut echo).unwrap();
        assert!(whole.enumerated);
        let p = policy(0.5);
        let posterior = whole.posterior(&p);
        assert!((posterior.iter().map(|x| x.1).sum::<f64>() - 1.).abs() < 1e-12);
        assert!(posterior.iter().all(|x| x.1 >= 0. && count(&x.0) == 2));
        // The belief a sampler would draw from is the same distribution.
        let belief = whole.belief(&p);
        let after = minus(&t.last.unseen, &t.last.placed()).unwrap();
        let total: f64 = leaves(&after, 7).iter().map(|x| belief.rack_probability(x).unwrap()).sum();
        assert!((total - 1.).abs() < 1e-9, "{total}");
        // Valuing a sample of the leaves estimates the same evidence.
        let mut mean = 0.;
        for seed in 0..40 {
            let few = Model::new(&lex, &klv, &t, Settings { exact: 0, leaves: 48, candidates: 4096, seed, ..Settings::default() });
            let part = few.infer(&encode, &mut echo).unwrap();
            assert!(!part.enumerated && part.scored.len() <= 48);
            mean += part.evidence(&p) / 40.;
        }
        assert!((mean / whole.evidence(&p) - 1.).abs() < 0.1, "{mean} {}", whole.evidence(&p));
    }

    #[test]
    #[ignore = "requires CRAB_KWG and CRAB_KLV"]
    fn a_constant_value_returns_the_prior() {
        let (lex, klv) = assets();
        let hidden = rack("AEGLNST");
        let t = turn(&lex, &hidden, &rack("DEINORS"), best_play(5, hidden));
        let model = Model::new(&lex, &klv, &t, Settings { exact: 4096, candidates: 4096, top: 0, ..Settings::default() });
        let flat = model.infer(&|_| 0f32, &mut |rows: &[f32]| Ok(vec![0.37; rows.len()])).unwrap();
        let placed = t.last.placed();
        let z = containing_mass(&t.last.unseen, &placed, 2);
        let p = Policy { weight: 1., ..policy(1.) };
        for (leave, q) in flat.posterior(&p) {
            let prior = ways(&t.last.unseen, &plus(&placed, &leave)) / z;
            assert!((q - prior).abs() < 1e-12, "{q} {prior}");
        }
        // With rivals in the field a constant value still cancels: each
        // rack's softmax is one over its field size, so only racks with
        // fewer than `top` legal actions can differ from the prior.
        let wide = Model::new(&lex, &klv, &t, Settings { exact: 4096, candidates: 4096, top: 8, ..Settings::default() });
        let flat = wide.infer(&|_| 0f32, &mut |rows: &[f32]| Ok(vec![0.37; rows.len()])).unwrap();
        for a in &flat.candidates {
            let mut logs = Vec::new();
            a.net_logs(false, 0.02, 8, &mut logs);
            let field = a.seen.len() + a.others.iter().filter(|m| m.rank < 8).count();
            assert!((logs[0].exp() - 1. / field as f64).abs() < 1e-12);
        }
    }

    #[test]
    #[ignore = "requires CRAB_KWG and CRAB_KLV"]
    fn an_exchange_sums_over_its_discards() {
        let (lex, klv) = assets();
        let hidden = rack("AEIIUUV");
        let t = turn(&lex, &hidden, &rack("DEINORS"), |_| Seen::Exchange(4));
        let model = Model::new(&lex, &klv, &t, Settings { candidates: 64, exact: 16, leaves: 16, seed: 3, ..Settings::default() });
        let mut a = vec![model.appraise(&hidden)];
        // AEIIUUV has 5 distinct tile types: every multiset of four from it.
        assert_eq!(a[0].seen.len(), leaves(&hidden, 4).len());
        assert!(a[0].seen.iter().all(|m| matches!(m.action, Action::Exchange(g) if count(&g) == 4)));
        assert!(a[0].others.iter().all(|m| !matches!(m.action, Action::Exchange(g) if count(&g) == 4)));
        let tally = model.value(&mut a, &[0], &encode, &mut echo).unwrap();
        assert_eq!(tally.rows, a[0].seen.len() + a[0].others.len());
        // Each discard keeps a different leave, so the values differ.
        assert!(a[0].seen.windows(2).any(|w| w[0].value != w[1].value));
        let p = policy(0.7);
        let parts = a[0].parts(&p);
        assert_eq!(parts.len(), a[0].seen.len());
        assert!((a[0].likelihood(&p) - parts.iter().sum::<f64>()).abs() < 1e-15);
        // The pure value softmax over the whole field sums to one, and the
        // exchange takes exactly the share of its discards.
        let pure = Policy { weight: 1., top: usize::MAX, ..p };
        let soft = |m: &Move| (utility(m.value, true) / pure.temperature).exp();
        let all: f64 = a[0].seen.iter().chain(&a[0].others).map(soft).sum();
        let ours: f64 = a[0].seen.iter().map(soft).sum();
        assert!((a[0].likelihood(&pure) - ours / all).abs() < 1e-12);
        // Particles of the belief are (leave, pool) pairs that leave the
        // discards out of the refill pool.
        let inference = model.infer(&encode, &mut echo).unwrap();
        for (leave, pool, w) in inference.particles(&p) {
            assert_eq!(count(&leave), 3);
            assert_eq!(count(&pool), count(&t.last.unseen) - 7);
            assert!(w >= 0.);
        }
        // A discard limit values fewer rows and still fills every discard.
        let capped = Model::new(&lex, &klv, &t, Settings { discards: 3, ..Settings::default() });
        let mut b = vec![capped.appraise(&hidden)];
        let fewer = capped.value(&mut b, &[0], &encode, &mut echo).unwrap();
        assert_eq!(fewer.rows, 3 + b[0].others.len());
        assert!(b[0].seen.iter().all(|m| m.value.is_finite()));
    }

    #[test]
    #[ignore = "requires CRAB_KWG and CRAB_KLV"]
    fn incremental_cells_match_a_fresh_board_and_rows_hide_the_observer() {
        let (lex, klv) = assets();
        let hidden = rack("AEGLNST");
        let observer = rack("DEINORS");
        let t = turn(&lex, &hidden, &observer, best_play(5, hidden));
        let model = Model::new(&lex, &klv, &t, Settings::default());
        let a = model.appraise(&hidden);
        assert_eq!(a.seen.len(), 1);
        for m in a.seen.iter().chain(&a.others) {
            if let Action::Place(slots) = m.action {
                let (board, prepared) = model.placed(&slots);
                assert!(prepared.cells == Prepared::new(&lex, &board).cells);
            }
            let after = model.after(&hidden, m);
            // The row accounts for every tile: four on the board before the
            // move, the move's own, the leave, and a pool holding the bag
            // before the draw plus the observer's seven.
            let on_board = match m.action {
                Action::Place(_) => count(&m.action.consumed()),
                _ => 0,
            };
            assert_eq!(count(&after.unassigned) + count(&after.leave) + 4 + on_board, 100);
            assert_eq!(count(&after.unassigned), t.last.bag + 7);
            assert_eq!(usize::from(after.bag), t.last.bag - on_board.min(t.last.bag));
        }
        // No row names a tile for the observer, and the pool it shows holds
        // the observer's rack: the mover could not tell those tiles from the bag.
        let mut a = vec![model.appraise(&hidden)];
        let rows = std::sync::atomic::AtomicUsize::new(0);
        let check = |leaf: Leaf<'_, '_>| {
            assert_eq!(leaf.kept[1], [0; 27]);
            assert!(minus(&leaf.unassigned, &observer).is_some());
            assert_eq!(leaf.history[0], t.previous);
            rows.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            encode(leaf)
        };
        let tally = model.value(&mut a, &[0], &check, &mut echo).unwrap();
        assert_eq!(rows.into_inner(), tally.rows);
        assert!(a[0].seen[0].value.is_finite() && a[0].others.iter().all(|m| m.value.is_finite()));
    }

    #[test]
    fn select_keeps_weighted_sums_unbiased() {
        let mass: Vec<f64> = (0..200).map(|i| 1. + (i % 7) as f64).collect();
        let term: Vec<f64> = (0..200).map(|i| (i % 11) as f64 + 0.5).collect();
        let truth: f64 = term.iter().sum();
        let mut rng = Rng::new(5);
        let mut mean = 0.;
        for _ in 0..400 {
            mean += select(&mass, 32, 32, &mut rng).iter().map(|&(i, f)| f * term[i]).sum::<f64>() / 400.;
        }
        assert!((mean / truth - 1.).abs() < 0.03, "{mean} {truth}");
        assert_eq!(select(&mass[..8], 32, 32, &mut rng), (0..8).map(|i| (i, 1.)).collect::<Vec<_>>());
    }
}
