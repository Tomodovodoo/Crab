//! How much of the opponent's rack its last one to three placements reveal at
//! the first turn with seven tiles or fewer in the bag, where the unseen pool
//! is at most fourteen tiles and every rack can be listed.
//!
//! The positions are the late-oracle entries (`tools/late_oracle_gate.py`).
//! The inference reads what the entry mover saw: the boards, the opponent's
//! placements and the pools it could not see. The opponent's real rack and
//! kept tiles are read only to grade the answer.
//!
//! Tiles are physical. Every draw is uniform over the tiles in the bag, so
//! every history of who held which tile when has the same prior weight, and a
//! history's posterior weight is the product of the choice model's
//! probabilities of the placements seen. Write U1, U2, U3 for the tiles the
//! opponent placed on its last, second-last and third-last moves, Q1, Q2, Q3
//! for its racks before them and R for its rack now. It kept K1 = Q1 - U1 and
//! drew the rest of R. One move back it drew some D2 inside Q1 after its
//! second-last move, so Q2 = Q1 - D2 + U2, and likewise for Q3. Summed over
//! physical subsets:
//!
//!   weight(K1) = ways(V, K1) h1(K1 + U1)
//!   h_j(Q)     = a_j(Q) sum over D in Q, |D| = |U_{j+1}|, of ways(Q, D) h_{j+1}(Q - D + U_{j+1})
//!   a_j(Q)     = q(move j | Q) / ways(Q, U_j)
//!
//! with the sum replaced by one at the last move used. V is the pool unseen
//! now. The rack R has the weight of its leaves, each times the physical ways
//! to draw the rest of R from what the leave left. q is a static softmax:
//! score plus KLV2 leave over every legal action, mixed with a
//! uniform floor. A chain stops at an exchange or a pass by either side.
use super::{Kwg, fixed_pair};
use anyhow::{Context, Result, ensure};
use crab_core::{
    Rack, Seat,
    belief::{
        LastMove, Predictor, Scored, Seen, history, ways,
        single::{binomial, leaves, minus, plus},
    },
    klv::Klv,
    referee::PublicMove,
};
use rayon::prelude::*;
use std::{collections::HashMap, fs, io::Write, time::Instant};

pub(super) const TEMPERATURES: [f64; 9] = [1., 1.5, 2., 3., 4., 6., 8., 12., 20.];
pub(super) const FLOORS: [f64; 5] = [0.005, 0.02, 0.05, 0.15, 0.4];
const POLICIES: usize = TEMPERATURES.len() * FLOORS.len();
const DEPTHS: usize = 3;
type Grid = [f64; POLICIES];

fn count(rack: &Rack) -> usize {
    rack.iter().map(|&n| usize::from(n)).sum()
}

/// What one of the opponent's moves says about the rack it was made from.
trait Evidence {
    /// The tiles the move put on the board.
    fn used(&self) -> Rack;
    /// The move's probability from this rack over the ways to pick its tiles.
    fn a(&mut self, rack: &Rack) -> Result<Grid>;
}

/// One of the opponent's placements, as the observer saw it.
struct Step<'a> {
    predictor: Predictor<'a>,
    used: Rack,
    pool: Rack,
    scored: Scored,
    /// a(Q) under each policy.
    seen: HashMap<Rack, Grid>,
}

impl<'a> Step<'a> {
    fn new(lex: &'a Kwg, klv: &'a Klv, last: &'a LastMove) -> Self {
        Self { predictor: Predictor::new(lex, klv, last), used: last.placed(), pool: last.unseen,
            scored: Scored::default(), seen: HashMap::new() }
    }

}

impl Evidence for Step<'_> {
    fn used(&self) -> Rack {
        self.used
    }

    /// Zero for a rack the observer's pool could not have supplied.
    fn a(&mut self, rack: &Rack) -> Result<Grid> {
        if let Some(grid) = self.seen.get(rack) {
            return Ok(*grid);
        }
        let mut grid = [0.; POLICIES];
        if minus(&self.pool, rack).is_some() {
            self.predictor.score(rack, &mut self.scored);
            ensure!(self.scored.seen.len() == 1, "recorded placement missing from its rack's legal moves");
            let equity = f64::from(self.scored.seen[0].1);
            let peak = f64::from(self.scored.equities.iter().copied().fold(f32::NEG_INFINITY, f32::max));
            let actions = self.scored.equities.len() as f64;
            let picks = ways(rack, &self.used);
            for (t, temperature) in TEMPERATURES.iter().enumerate() {
                let total: f64 = self.scored.equities.iter().map(|&e| ((f64::from(e) - peak) / temperature).exp()).sum();
                let soft = ((equity - peak) / temperature).exp() / total;
                for (f, floor) in FLOORS.iter().enumerate() {
                    grid[t * FLOORS.len() + f] = ((1. - floor) * soft + floor / actions) / picks;
                }
            }
        }
        self.seen.insert(*rack, grid);
        Ok(grid)
    }
}

/// h_j(Q) for a chain of `steps.len()` moves, most recent first.
fn chain<E: Evidence>(steps: &mut [E], memo: &mut [HashMap<Rack, Grid>], rack: &Rack) -> Result<Grid> {
    if let Some(grid) = memo[0].get(rack) {
        return Ok(*grid);
    }
    let (step, earlier) = steps.split_first_mut().context("empty chain")?;
    let mut grid = step.a(rack)?;
    if let Some(used) = earlier.first().map(|next| next.used())
        && grid.iter().any(|&g| g > 0.)
    {
        let mut sum = [0.; POLICIES];
        for drawn in leaves(rack, count(&used)) {
            let before = plus(&minus(rack, &drawn).expect("drawn tiles come from the rack"), &used);
            let tail = chain(earlier, &mut memo[1..], &before)?;
            let picks = ways(rack, &drawn);
            for (s, t) in sum.iter_mut().zip(tail) {
                *s += picks * t;
            }
        }
        for (g, s) in grid.iter_mut().zip(sum) {
            *g *= s;
        }
    }
    memo[0].insert(*rack, grid);
    Ok(grid)
}

/// Log losses in nats of the true kept tiles and the true rack for chains of
/// one, two and three moves, under every policy. `moves` is most recent first.
fn losses(lex: &Kwg, klv: &Klv, moves: &[&LastMove], unseen: &Rack, kept: &Rack, truth: &Rack)
    -> Result<(Vec<Grid>, Vec<Grid>, Vec<usize>)> {
    let used = moves[0].placed();
    let k = 7 - count(&used);
    ensure!(count(kept) == k && count(truth) == 7, "the truth disagrees with the last placement");
    let support = leaves(unseen, k);
    // Physical ways to complete a leave to a rack; the same for every leave.
    let completions = binomial(count(unseen) - k, 7 - k);
    let (mut kept_loss, mut rack_loss, mut evaluations) = (vec![], vec![], vec![]);
    for depth in 1..=moves.len().min(DEPTHS) {
        let mut steps: Vec<Step<'_>> = moves[..depth].iter().map(|last| Step::new(lex, klv, last)).collect();
        let mut memo = vec![HashMap::new(); depth];
        let mut total = [0.; POLICIES];
        let mut weights = HashMap::with_capacity(support.len());
        for leave in &support {
            let h = chain(&mut steps, &mut memo, &plus(leave, &used))?;
            let prior = ways(unseen, leave);
            let weight: Grid = std::array::from_fn(|p| prior * h[p]);
            for (z, w) in total.iter_mut().zip(weight) {
                *z += w;
            }
            weights.insert(*leave, weight);
        }
        let mut mass = [0.; POLICIES];
        for leave in leaves(truth, k) {
            let rest = minus(truth, &leave).expect("a leave of the rack");
            let refills = ways(&minus(unseen, &leave).context("true rack outside the unseen pool")?, &rest);
            for (m, w) in mass.iter_mut().zip(weights[&leave]) {
                *m += w * refills;
            }
        }
        let truth_weight = weights.get(kept).context("true kept tiles outside the unseen pool")?;
        kept_loss.push(std::array::from_fn(|p| -(truth_weight[p] / total[p]).ln()));
        rack_loss.push(std::array::from_fn(|p| -(mass[p] / (total[p] * completions)).ln()));
        evaluations.push(steps.iter().map(|s| s.seen.len()).sum());
    }
    Ok((kept_loss, rack_loss, evaluations))
}

fn evaluate(lex: &Kwg, klv: &Klv, row: &serde_json::Value) -> Result<Option<serde_json::Value>> {
    let start = Instant::now();
    let entry = &row["entry"];
    if entry.is_null() {
        return Ok(None);
    }
    let game = fixed_pair::entry_state(entry.clone(), lex)?;
    let mover = game.observation(Seat::First).public.turn;
    let (seat, other) = if mover == 0 { (Seat::First, Seat::Second) } else { (Seat::Second, Seat::First) };
    let obs = game.observation(seat);
    // The opponent's placements since the last exchange or pass by either side.
    let recent = obs.public.history.iter().rev()
        .take_while(|(mv, _)| matches!(mv, PublicMove::Place(_))).count();
    let all = history::observations(&obs).map_err(anyhow::Error::msg)?;
    let moves: Vec<&LastMove> = all.iter().rev().take((recent + 1) / 2).take(DEPTHS).collect();
    ensure!(moves.iter().all(|last| matches!(last.seen, Seen::Place(..))), "a chain holds placements only");
    // Hidden state, read for grading only.
    let theirs = game.observation(other).own;
    let truth = theirs.rack;
    let drawn = theirs.private_history.last().context("the opponent has not moved")?.drawn;
    let kept: Rack = std::array::from_fn(|t| truth[t] - drawn[t]);
    let unseen = obs.unseen;
    let mut out = serde_json::json!({"ordinal": row["ordinal"], "seed": row["seed"], "bag": obs.bag_size,
        "kept_tiles": count(&kept), "moves": moves.len(),
        "rack_uniform": -(ways(&unseen, &truth) / binomial(count(&unseen), 7)).ln(),
        "kept_uniform": -(ways(&unseen, &kept) / binomial(count(&unseen), count(&kept))).ln()});
    if !moves.is_empty() {
        ensure!(count(&moves[0].placed()) + count(&kept) == 7, "kept tiles disagree with the last placement");
        let (kept_loss, rack_loss, evaluations) = losses(lex, klv, &moves, &unseen, &kept, &truth)?;
        out["kept"] = serde_json::json!(kept_loss.iter().map(|g| g.to_vec()).collect::<Vec<_>>());
        out["rack"] = serde_json::json!(rack_loss.iter().map(|g| g.to_vec()).collect::<Vec<_>>());
        out["evaluations"] = serde_json::json!(evaluations);
        out["placed"] = serde_json::json!(moves.iter().map(|last| count(&last.placed())).collect::<Vec<_>>());
    }
    out["micros"] = (start.elapsed().as_micros() as u64).into();
    Ok(Some(out))
}

pub(super) fn run(args: &[String]) -> Result<()> {
    let [kwg, klv, output, threads, panels @ ..] = args else {
        anyhow::bail!("late-posterior KWG KLV OUTPUT.jsonl THREADS PANEL.json...");
    };
    ensure!(!panels.is_empty() && !std::path::Path::new(output).exists());
    let lex = Kwg::from_bytes(&fs::read(kwg)?).map_err(anyhow::Error::msg)?;
    lex.word_map();
    let klv = Klv::from_bytes(&fs::read(klv)?).map_err(anyhow::Error::msg)?;
    let mut rows: Vec<serde_json::Value> = Vec::new();
    for panel in panels {
        rows.extend(serde_json::from_slice::<Vec<serde_json::Value>>(&fs::read(panel)?)?);
    }
    let pool = rayon::ThreadPoolBuilder::new().num_threads(threads.parse()?).build()?;
    let done = pool.install(|| rows.par_iter().map(|row| evaluate(&lex, &klv, row)
        .with_context(|| format!("entry {}", row["ordinal"]))).collect::<Result<Vec<_>>>())?;
    let mut file = fs::File::create(output)?;
    writeln!(file, "{}", serde_json::json!({"temperatures": TEMPERATURES, "floors": FLOORS, "depths": DEPTHS}))?;
    for row in done.into_iter().flatten() {
        writeln!(file, "{row}")?;
    }
    Ok(())
}
