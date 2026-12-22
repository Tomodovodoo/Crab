//! Sorted multiset law on the public unseen pool. The marginal law weights
//! each physical subset by a product of tile odds. The autoregression tilts
//! its exact next-tile conditional using the preceding sorted tile.
use crate::{Rack, player::Rng};

pub const START: usize = 27;
pub struct Head {
    pub odds: [f64; 27],
    pub transition: [[f64; 27]; 28],
}
impl Default for Head {
    fn default() -> Self {
        Self {
            odds: [1.; 27],
            transition: [[1.; 27]; 28],
        }
    }
}

pub struct LeaveLaw<'a> {
    head: &'a Head,
    pool: Rack,
    m: usize,
    coeff: [[f64; 8]; 27],
    suffix: [[f64; 8]; 28],
}

impl<'a> LeaveLaw<'a> {
    pub fn new(head: &'a Head, pool: Rack, m: usize) -> Self {
        assert!(m <= 7 && pool.iter().map(|&n| usize::from(n)).sum::<usize>() >= m);
        let mut coeff = [[0.; 8]; 27];
        let mut suffix = [[0.; 8]; 28];
        suffix[27][0] = 1.;
        for t in (0..27).rev() {
            coeff[t][0] = 1.;
            for d in 1..=m.min(pool[t] as usize) {
                coeff[t][d] =
                    coeff[t][d - 1] * (pool[t] as usize + 1 - d) as f64 * head.odds[t] / d as f64;
            }
            for r in 0..=m {
                suffix[t][r] = (0..=r).map(|d| coeff[t][d] * suffix[t + 1][r - d]).sum();
            }
        }
        Self {
            head,
            pool,
            m,
            coeff,
            suffix,
        }
    }

    /// Exact gradient of the marginal log partition with respect to log odds.
    pub fn marginal_counts(&self) -> [f64; 27] {
        let mut result = [0.; 27];
        let mut state = [0.; 8];
        state[self.m] = 1.;
        for t in 0..27 {
            let mut next = [0.; 8];
            for (r, &p) in state.iter().enumerate().take(self.m + 1) {
                if p == 0. {
                    continue;
                }
                for d in 0..=r.min(self.pool[t] as usize) {
                    let mass = p * self.coeff[t][d] * self.suffix[t + 1][r - d] / self.suffix[t][r];
                    result[t] += mass * d as f64;
                    next[r - d] += mass;
                }
            }
            state = next;
        }
        result
    }

    pub fn marginal_nll(&self, kept: &Rack) -> f64 {
        self.suffix[0][self.m].ln()
            - (0..27)
                .map(|t| self.coeff[t][kept[t] as usize].ln())
                .sum::<f64>()
    }

    /// Upper suffix counts include every completion. For a repeated tile
    /// divide out the prefix coefficient so identical copies stay unordered.
    pub fn next(&self, last: usize, run: usize, remaining: usize) -> [f64; 27] {
        let mut p = [0.; 27];
        for t in (if last == START { 0 } else { last })..27 {
            let used = if t == last { run } else { 0 };
            let max = remaining.min(self.pool[t] as usize - used);
            let mass: f64 = (1..=max)
                .map(|d| self.coeff[t][d + used] * self.suffix[t + 1][remaining - d])
                .sum();
            p[t] = mass / self.coeff[t][used] * self.head.transition[last][t];
        }
        let total: f64 = p.iter().sum();
        assert!(total.is_finite() && total > 0.);
        p.map(|p| p / total)
    }

    pub fn sample_leave(&self, rng: &mut Rng) -> Rack {
        let mut kept = [0; 27];
        let (mut last, mut run) = (START, 0);
        for remaining in (1..=self.m).rev() {
            let p = self.next(last, run, remaining);
            let mut u = (rng.next() >> 11) as f64 / (1u64 << 53) as f64;
            let t = p
                .iter()
                .position(|&w| {
                    u -= w;
                    u < 0.
                })
                .unwrap_or_else(|| p.iter().rposition(|&w| w > 0.).unwrap());
            kept[t] += 1;
            run = if t == last { run + 1 } else { 1 };
            last = t;
        }
        kept
    }

    pub fn sample_rack(&self, held: usize, rng: &mut Rng) -> Rack {
        let mut rack = self.sample_leave(rng);
        let mut total = self.pool.iter().map(|&n| usize::from(n)).sum::<usize>() - self.m;
        assert!(held >= self.m && held - self.m <= total);
        for _ in self.m..held {
            let mut ticket = rng.below(total);
            for (t, n) in rack.iter_mut().enumerate() {
                let left = usize::from(self.pool[t] - *n);
                if ticket < left {
                    *n += 1;
                    break;
                }
                ticket -= left;
            }
            total -= 1;
        }
        rack
    }
}
