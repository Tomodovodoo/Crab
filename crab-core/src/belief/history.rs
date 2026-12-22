//! Sequential physical rack prior, from an early held-out experiment.
//! Carry expected tile counts between observations and refresh the support on
//! each new public action. This module only receives the observer's information.
use super::{Belief, Hypotheses, LastMove, Seen, Settings, choose, count, infer_prior, ways};
use crate::{
    Observation, Rack,
    klv::Klv,
    movegen::{Action, Kwg},
    player::Rng,
    referee::{DISTRIBUTION, Draw, Public, scalar_board},
};
use std::{sync::Arc, time::Instant};

const SHRINK: f64 = 16.0;

/// Previous opponent moves as seen by the seat to play. Own refills are
/// private observations of that seat. An opposing exchange reveals its size.
/// For a current nonempty bag all earlier plays could replenish both racks.
pub fn observations(
    obs: &Observation<'_, Public, Vec<Draw>>,
) -> Result<Vec<LastMove>, &'static str> {
    if obs.bag_size == 0 || obs.public.terminal {
        return Err("carried midgame prior requires an active nonempty bag");
    }
    let mut own = obs.own.private_history.iter();
    let initial = own.next().ok_or("missing initial rack")?;
    if count(&initial.drawn) != 7 {
        return Err("initial rack must have seven tiles");
    }
    let mut pool = DISTRIBUTION;
    for (n, k) in pool.iter_mut().zip(initial.drawn) {
        *n = n
            .checked_sub(k)
            .ok_or("initial rack exceeds tile distribution")?;
    }
    let mut bag = count(&pool) - 7;
    let mut board = [0; 225];
    let mut history = Vec::new();
    for (ply, (mv, _)) in obs.public.history.iter().enumerate() {
        let seen = Seen::public_move(mv);
        let theirs = ply % 2 != obs.public.turn;
        if theirs {
            history.push(LastMove::new(board, pool, bag, seen.clone())?);
        } else {
            let draw = own.next().ok_or("missing private refill")?;
            for ((n, &drawn), &returned) in pool.iter_mut().zip(&draw.drawn).zip(&draw.exchanged) {
                *n = n
                    .checked_sub(drawn)
                    .ok_or("private draw exceeds unseen pool")?
                    + returned;
            }
        }
        if let Seen::Place(Action::Place(slots), used) = seen {
            for (square, byte) in crate::lanes::placed_tiles(&slots) {
                board[square] = byte;
            }
            bag = bag
                .checked_sub(count(&used))
                .ok_or("recorded placements exceed bag")?;
            if theirs {
                for (n, k) in pool.iter_mut().zip(used) {
                    *n = n.checked_sub(k).ok_or("public play exceeds unseen pool")?;
                }
            }
        }
    }
    if own.next().is_some()
        || pool != obs.unseen
        || bag != obs.bag_size
        || board != scalar_board(&obs.public.board)
    {
        return Err("forward history diverged from the acting player's observation");
    }
    Ok(history)
}
/// Log-linear tilt per tile type on a rack's prior. Zero is the uniform deal.
pub type Tilt = [f64; 27];

/// Unit-interval draw.
fn unit(rng: &mut Rng) -> f64 {
    (rng.next() >> 11) as f64 / (1u64 << 53) as f64
}

/// Prior over the tiles kept beside `used`. The rack R of both has weight
/// prod C(unseen_t, R_t) exp(tilt_t R_t): its count of physical subsets,
/// tilted by what earlier moves suggested the opponent holds.
struct Prior {
    pool: Rack,
    size: usize,
    /// Weight of keeping j tiles of each type.
    cells: [[f64; 8]; 27],
    /// Total weight of keeping r tiles among types t and later.
    suffix: [[f64; 8]; 28],
}

impl Prior {
    pub fn new(unseen: &Rack, used: &Rack, tilt: &Tilt) -> Self {
        let size = 7 - count(used);
        let mut pool = *unseen;
        let mut cells = [[0.0; 8]; 27];
        for t in 0..27 {
            pool[t] -= used[t];
            for j in 0..=size.min(pool[t].into()) {
                cells[t][j] =
                    choose(unseen[t].into(), j + usize::from(used[t])) * (tilt[t] * j as f64).exp();
            }
        }
        let mut suffix = [[0.0; 8]; 28];
        suffix[27][0] = 1.0;
        for t in (0..27).rev() {
            for r in 0..=size {
                suffix[t][r] = (0..=r).map(|j| cells[t][j] * suffix[t + 1][r - j]).sum();
            }
        }
        Self {
            pool,
            size,
            cells,
            suffix,
        }
    }

    /// Probability of keeping exactly these tiles.
    pub fn density(&self, kept: &Rack) -> f64 {
        if count(kept) != self.size {
            return 0.0;
        }
        (0..27)
            .map(|t| self.cells[t][usize::from(kept[t]).min(7)])
            .product::<f64>()
            / self.suffix[0][self.size]
    }

    fn sample(&self, rng: &mut Rng) -> Rack {
        let mut kept = [0u8; 27];
        let mut left = self.size;
        for t in 0..27 {
            let mut target = unit(rng) * self.suffix[t][left];
            let mut pick = 0;
            for j in 0..=left {
                let weight = self.cells[t][j] * self.suffix[t + 1][left - j];
                if weight > 0.0 {
                    pick = j;
                    if target < weight {
                        break;
                    }
                    target -= weight;
                }
            }
            kept[t] = pick as u8;
            left -= pick;
        }
        kept
    }
}

/// Tilt under which a seven-tile rack from `unseen` has these expected tile
/// counts, found by iterative scaling and clamped to four nats.
fn fit(unseen: &Rack, moments: &[f64; 27]) -> Tilt {
    let mut tilt = [0.0; 27];
    for _ in 0..60 {
        let prior = Prior::new(unseen, &[0; 27], &tilt);
        let mut prefix = [0.0; 8];
        prefix[0] = 1.0;
        for t in 0..27 {
            let mut expected = 0.0;
            let mut next = [0.0; 8];
            for j in 0..8 {
                for before in 0..8 - j {
                    let weight = prior.cells[t][j] * prefix[before];
                    next[before + j] += weight;
                    expected += j as f64 * weight * prior.suffix[t + 1][7 - j - before];
                }
            }
            prefix = next;
            expected /= prior.suffix[0][7];
            if unseen[t] > 0 {
                let step = if moments[t] > 0.0 {
                    (moments[t] / expected).ln()
                } else {
                    -4.0
                };
                tilt[t] = (tilt[t] + 0.5 * step).clamp(-4.0, 4.0);
            }
        }
    }
    tilt
}

pub(super) fn reweight(last: &LastMove, tilt: &Tilt, fresh: &mut Hypotheses, rng: &mut Rng) {
    let used = last.placed();
    let prior = Prior::new(&last.unseen, &used, tilt);
    let all = choose(count(&prior.pool), prior.size);
    for (rack, weight) in &mut fresh.racks {
        let mut leave = *rack;
        for (n, k) in leave.iter_mut().zip(used) {
            *n -= k;
        }
        if !fresh.enumerated && unit(rng) >= 0.25 {
            leave = prior.sample(rng);
            for ((n, k), placed) in rack.iter_mut().zip(leave).zip(used) {
                *n = k + placed;
            }
        }
        let target = prior.density(&leave);
        let ratio = if fresh.enumerated {
            target
        } else {
            target / (0.75 * target + 0.25 * ways(&prior.pool, &leave) / all)
        };
        // The legacy uniform proposal fixes one copy of every placed tile.
        // Its likelihood divides by this multiplicity; this prior has already
        // counted the full pre-action rack, so cancel that correction.
        *weight = ratio * ways(rack, &used);
    }
}

impl Belief {
    /// Tilt for the opponent's refilled rack. It matches the posterior's
    /// expected tile counts, shrunk toward the uniform deal because few
    /// effective racks say little about rare tiles.
    pub fn tilt(&self, last: &LastMove) -> Tilt {
        let mut after = last.unseen;
        for (n, k) in after.iter_mut().zip(last.placed()) {
            *n -= k;
        }
        let total = self.particles.last().map_or(0.0, |p| p.2);
        if total <= 0.0 || self.draws < count(&last.placed()) {
            // Nothing was inferred, or the bag ran out and the rack is known.
            return [0.0; 27];
        }
        let mut moments = [0.0; 27];
        let mut before = 0.0;
        for (leave, pool, cumulative) in &self.particles {
            let weight = (cumulative - before) / total;
            before = *cumulative;
            let refill = self.draws as f64 / count(pool) as f64;
            for t in 0..27 {
                moments[t] += weight * (f64::from(leave[t]) + refill * f64::from(pool[t]));
            }
        }
        let held: f64 = moments.iter().sum();
        let tiles = count(&after) as f64;
        for t in 0..27 {
            let uniform = held * f64::from(after[t]) / tiles;
            moments[t] =
                (self.effective * moments[t] + SHRINK * uniform) / (self.effective + SHRINK);
        }
        fit(&after, &moments)
    }
}

#[derive(Clone, Default)]
pub struct Filter {
    tilt: Tilt,
}

/// Full-support distribution over the seven physical tiles held after refill.
/// The tilt changes the odds of tile types. Multiplicities still count
/// physical subsets, so repeated letters and the two blanks are exchangeable.
pub struct RackProjection(Prior);

impl RackProjection {
    pub fn probability(&self, rack: &Rack) -> f64 {
        self.0.density(rack)
    }

    pub fn sample(&self, rng: &mut Rng) -> Rack {
        self.0.sample(rng)
    }
}

/// Incremental in live games, reproducible from the observation in a replay.
/// A retry resumes at the last completely inferred public move. Reusing this
/// object across divergent prefixes starts a fresh filter.
pub struct History {
    settings: Settings,
    seed: u64,
    seen: Vec<LastMove>,
    filter: Filter,
    latest: Option<Arc<Belief>>,
}

impl History {
    pub fn new(settings: Settings, seed: u64) -> Self {
        Self {
            settings,
            seed,
            seen: Vec::new(),
            filter: Filter::default(),
            latest: None,
        }
    }

    /// A completed public history gives a positive-mass distribution for all
    /// feasible refilled racks. Openings and interrupted updates yield None.
    pub fn projection(
        &mut self,
        lex: &Kwg,
        klv: &Klv,
        obs: &Observation<'_, Public, Vec<Draw>>,
        until: Instant,
    ) -> Result<Option<RackProjection>, &'static str> {
        Ok(self
            .posterior(lex, klv, obs, until)?
            .and_then(|_| self.filter.projection(&obs.unseen)))
    }

    pub fn posterior(
        &mut self,
        lex: &Kwg,
        klv: &Klv,
        obs: &Observation<'_, Public, Vec<Draw>>,
        until: Instant,
    ) -> Result<Option<Arc<Belief>>, &'static str> {
        let history = observations(obs)?;
        if !history.starts_with(&self.seen) {
            self.filter = Filter::default();
            self.seen.clear();
            self.latest = None;
        }
        for last in &history[self.seen.len()..] {
            if Instant::now() >= until {
                return Ok(None);
            }
            let mut next = self.filter.clone();
            let b = next.update(
                lex,
                klv,
                last,
                &self.settings,
                until,
                self.seed.wrapping_add(self.seen.len() as u64),
            );
            if !(b.enumerated || b.racks == self.settings.max_racks.max(1)) {
                return Ok(None);
            }
            self.filter = next;
            self.seen.push(last.clone());
            self.latest = Some(Arc::new(b));
        }
        Ok(self.latest.clone())
    }
}

impl Filter {
    /// Project the latest fitted moments onto racks feasible in this pool.
    pub fn projection(&self, unseen: &Rack) -> Option<RackProjection> {
        (count(unseen) >= 7).then(|| RackProjection(Prior::new(unseen, &[0; 27], &self.tilt)))
    }

    /// Draw fresh hypotheses conditional on the latest public action, then
    /// project their refilled rack moments for the following observation.
    pub fn update(
        &mut self,
        lex: &Kwg,
        klv: &Klv,
        last: &LastMove,
        settings: &Settings,
        deadline: Instant,
        seed: u64,
    ) -> Belief {
        let belief = infer_prior(lex, klv, last, settings, deadline, seed, Some(&self.tilt));
        self.tilt = belief.tilt(last);
        belief
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn predictive_rack_probability_sums_hidden_leaves_and_refills() {
        let mut a = [0; 27];
        let mut b = [0; 27];
        a[0] = 1;
        b[1] = 1;
        let mut pool = [0; 27];
        pool[..2].copy_from_slice(&[2, 1]);
        let belief = Belief {
            particles: vec![(a, pool, 1.), (b, pool, 4.)],
            draws: 1,
            racks: 2,
            enumerated: true,
            effective: 1.6,
            micros: 0,
        };
        // Keep A one quarter of the time. Refill with A two thirds of the time.
        for (counts, expected) in [([2, 0], 1. / 6.), ([1, 1], 7. / 12.), ([0, 2], 1. / 4.)] {
            let mut held = [0; 27];
            held[..2].copy_from_slice(&counts);
            assert!((belief.rack_probability(&held).unwrap() - expected).abs() < 1e-12);
        }
        assert_eq!(belief.rack_probability(&pool), Some(0.));

        // Merged case: projected_rack_draws_follow_tilted_physical_multiplicity
        {
                let mut filter = Filter::default();
                filter.tilt[1] = 2f64.ln();
                let mut pool = [0; 27];
                assert!(filter.projection(&pool).is_none());
                pool[..2].copy_from_slice(&[6, 2]);
                let law = filter.projection(&pool).unwrap();
                let mut two = pool;
                two[0] -= 1;
                let mut one = pool;
                one[1] -= 1;
                assert!((law.probability(&two) - 6. / 7.).abs() < 1e-12);
                assert!((law.probability(&one) - 1. / 7.).abs() < 1e-12);
                let mut rng = Rng::new(8891);
                let mut both = 0;
                for _ in 0..4096 {
                    let sample = law.sample(&mut rng);
                    assert!(sample == one || sample == two);
                    both += usize::from(sample == two);
                }
                assert!((both as f64 / 4096. - 6. / 7.).abs() < 0.025);
        }

        // Merged case: tilted_density_counts_the_whole_pre_action_rack
        {
                let mut pool = [0; 27];
                pool[..3].copy_from_slice(&[4, 4, 2]);
                let mut used = [0; 27];
                used[..2].copy_from_slice(&[3, 3]);
                let mut tilt = [0.; 27];
                tilt[1] = 2f64.ln();
                let prior = Prior::new(&pool, &used, &tilt);
                // For a seventh A, B or C there are 4, 4 and 32 physical racks.
                // Doubling B's prior odds gives masses 4, 8 and 32.
                for (tile, weight) in [4., 8., 32.].into_iter().enumerate() {
                    let mut leave = [0; 27];
                    leave[tile] = 1;
                    assert!((prior.density(&leave) - weight / 44.).abs() < 1e-12);
                }
        }

    }

}
