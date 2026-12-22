//! Paired terminal comparisons on complete physical deals. Elimination uses
//! the raw terminal result. The control-adjusted returns only rank survivors.
use super::super::{Tally, paired_evidence};
use super::diagnostics::Moments;

#[derive(Clone, Copy)]
pub(super) struct Return {
    pub mp: f64,
    pub adjusted: f64,
    pub d6: Option<f64>,
    pub empty: Option<bool>,
}

struct Pair {
    adjusted: Tally,
    products: [f64; 6],
    evidence: f64,
}

pub(super) struct Race {
    pub live: Vec<bool>,
    pub worlds: u64,
    pub empty: usize,
    pub unresolved: usize,
    pub diagnostics: Vec<Moments>,
    pairs: Vec<Pair>,
}

impl Race {
    pub fn new(n: usize) -> Self {
        Self {
            live: vec![true; n],
            worlds: 0,
            empty: 0,
            unresolved: 0,
            diagnostics: vec![Moments::default(); n],
            pairs: (0..n * n)
                .map(|_| Pair {
                    adjusted: Tally::default(),
                    products: [1.; 6],
                    evidence: 6.,
                })
                .collect(),
        }
    }

    pub fn observe(&mut self, row: &[Option<Return>], timed: bool) {
        self.worlds += 1;
        for (i, r) in row.iter().enumerate() {
            let Some(r) = r else {
                continue;
            };
            self.empty += usize::from(r.empty.is_some());
            self.unresolved += usize::from(r.empty == Some(false));
            self.diagnostics[i].observe(*r, row[0]);
            for (j, s) in row.iter().enumerate() {
                let Some(s) = s else { continue };
                let pair = &mut self.pairs[i * row.len() + j];
                let d = r.adjusted - s.adjusted;
                pair.adjusted.observe(d);
                if timed && i != j {
                    pair.evidence = paired_evidence(&mut pair.products, r.mp - s.mp);
                }
            }
        }
    }

    /// Ville's inequality for each ordered pair, conditional on the preceding
    /// screen. Fresh outer deals and a fixed stochastic reply policy make each
    /// raw difference bounded in [-1,1]. The family-wise error budget is 5%.
    pub fn prune(&mut self) {
        let n = self.live.len();
        let threshold = 6. * (n * (n - 1)) as f64 / 0.05;
        let before = self.live.clone();
        for (j, on) in self.live.iter_mut().enumerate() {
            if *on
                && (0..n)
                    .any(|i| i != j && before[i] && self.pairs[i * n + j].evidence >= threshold)
            {
                *on = false;
            }
        }
        debug_assert!(self.live.iter().any(|&on| on));
    }

    pub fn gap(&self, i: usize, j: usize) -> (u64, f64, Option<f64>) {
        let s = &self.pairs[i * self.live.len() + j].adjusted;
        (
            s.n,
            if s.n > 0 { s.mean() } else { 0. },
            (s.n > 1).then(|| s.standard_error()),
        )
    }

    pub fn winner(&self) -> usize {
        let mut best = self.live.iter().position(|&on| on).unwrap();
        for i in best + 1..self.live.len() {
            if !self.live[i] {
                continue;
            }
            if self.live[0] {
                let (n, d, se) = self.gap(i, 0);
                if n < 8 || !se.is_some_and(|s| d > s) {
                    continue;
                }
            }
            if self.gap(i, best).1 > 0. {
                best = i;
            }
        }
        best
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn game(mp: f64) -> Option<Return> {
        Some(Return {
            mp,
            adjusted: mp,
            d6: None,
            empty: None,
        })
    }

    #[test]
    fn inferior_incumbent_can_leave_before_a_contested_rival() {
        let mut race = Race::new(3);
        for i in 0..128 {
            race.observe(
                &[game(0.), game((i % 2) as f64), game(((i + 1) % 2) as f64)],
                true,
            );
        }
        race.prune();
        assert_eq!(race.live, [false, true, true]);
        for _ in 0..256 {
            race.observe(&[None, game(0.), game(1.)], true);
        }
        race.prune();
        assert_eq!(race.winner(), 2);
        assert_eq!(race.gap(2, 0).0, 128);
        assert_eq!(race.gap(2, 1).0, 384);

        // Merged case: tied_terminal_returns_cannot_prune_on_a_control_estimate
        {
                let mut race = Race::new(2);
                for _ in 0..512 {
                    race.observe(
                        &[
                            game(0.5),
                            Some(Return {
                                mp: 0.5,
                                adjusted: 1.,
                                d6: None,
                                empty: None,
                            }),
                        ],
                        true,
                    );
                }
                race.prune();
                assert_eq!(race.live, [true, true]);
        }

        // Merged case: d6_residual_uses_only_common_deals_for_covariance
        {
                let obs = |mp, low| {
                    Some(Return {
                        mp,
                        adjusted: mp,
                        d6: Some(low),
                        empty: None,
                    })
                };
                let mut race = Race::new(2);
                race.observe(&[obs(0.5, 0.25), obs(0., 0.)], false);
                race.observe(&[obs(0.5, 0.25), obs(1., 0.5)], false);
                race.observe(&[None, obs(0.5, 0.)], false);
                let d = race.diagnostics[1].report();
                let own = d.residual.unwrap();
                assert_eq!((own.worlds, own.mean), (3, 1. / 3.));
                let paired = d.paired_residual.unwrap();
                assert_eq!(
                    (paired.worlds, paired.mean, paired.standard_error),
                    (2, 0., Some(0.25))
                );
                let matrix = d.gap_covariance.unwrap();
                for (actual, expected) in matrix.into_iter().flatten().zip([0.5, 0.25, 0.25, 0.125]) {
                    assert!((actual - expected).abs() < 1e-12);
                }
        }

    }

}
