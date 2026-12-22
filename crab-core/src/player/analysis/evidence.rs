//! What an analysis concludes from worlds of several kinds.
//!
//! The kinds form a ladder. Static equity is a guess at what six-ply
//! rollouts say; six-ply rollouts are a guess at what whole games between
//! searching players say; and so on up. Each rung is measured with sampling
//! noise, and each step up can move the value by about a known amount, its
//! drift. [`combine`] walks up that ladder. A few worlds of a deeper kind
//! nudge the value and many replace it, so nothing learnt is thrown away, a
//! new level never makes the ranking jump, and the error that is left counts
//! the rungs not yet climbed.

/// The most rungs above the static guess.
pub(super) const RUNGS: usize = 4;

/// One rung's measurement: its mean and the sampling variance of that mean.
#[derive(Clone, Copy, Debug)]
pub(super) struct Seen {
    pub mean: f64,
    pub noise: f64,
}

/// An estimate of the value at the top of the ladder.
#[derive(Clone, Copy, Debug, Default)]
pub(super) struct Estimate {
    pub mean: f64,
    /// Variance of the truth about `mean`: sampling noise and the drift of
    /// every rung not measured well.
    pub var: f64,
    /// The part of it that is sampling noise in `mean` itself.
    pub noise: f64,
    /// What the static guess (first) and each rung contribute to `mean`.
    /// They sum to one.
    pub weights: [f64; RUNGS + 1],
}

/// Climb from the static guess `prior` (standard deviation `spread` about
/// the first rung) through the rungs measured. `drift[t]` is the standard
/// deviation of the change from rung `t` to the next, the last one's being
/// what no rung measures.
pub(super) fn combine(prior: f64, spread: f64, seen: &[Option<Seen>], drift: &[f64]) -> Estimate {
    debug_assert!(seen.len() == drift.len() && seen.len() <= RUNGS);
    let mut e = Estimate { mean: prior, var: spread * spread, ..Estimate::default() };
    e.weights[0] = 1.;
    for (t, (s, d)) in seen.iter().zip(drift).enumerate() {
        if let Some(s) = s
            && e.var > 0.
        {
            let k = e.var / (e.var + s.noise);
            e.mean += k * (s.mean - e.mean);
            e.var *= 1. - k;
            e.noise = (1. - k).powi(2) * e.noise + k * k * s.noise;
            for w in &mut e.weights {
                *w *= 1. - k;
            }
            e.weights[t + 1] = k;
        }
        e.var += d * d;
    }
    e
}

/// How fast the chance of regretting the leader falls as a rival's variance
/// falls: the derivative of the expected loss, `sd * phi(z) - gap * Phi(-z)`,
/// with respect to that variance.
pub(super) fn urgency(gap: f64, var: f64) -> f64 {
    if var <= 0. {
        return 0.;
    }
    (-0.5 * gap * gap / var).exp() / (2. * (2. * std::f64::consts::PI * var).sqrt())
}

/// A mean's inputs: effective count, mean and per-world variance.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(super) struct Moments {
    pub k: f64,
    pub mean: f64,
    pub var: f64,
}

/// Moments of a self-normalised weighted mean, such that `var / k` is its
/// squared standard error. Without weights, the plain ones.
pub(super) fn moments(xs: impl Iterator<Item = f64> + Clone, w: Option<&[f64]>) -> Moments {
    let Some(w) = w else {
        let (mut n, mut mean, mut m2) = (0f64, 0., 0.);
        for x in xs {
            n += 1.;
            let d = x - mean;
            mean += d / n;
            m2 += d * (x - mean);
        }
        return Moments { k: n, mean, var: if n > 1. { m2 / (n - 1.) } else { 0. } };
    };
    let (mut s, mut s2, mut mean) = (0., 0., 0.);
    for (&w, x) in w.iter().zip(xs.clone()) {
        if w > 0. {
            s += w;
            s2 += w * w;
            mean += w * (x - mean) / s;
        }
    }
    if s <= 0. {
        return Moments::default();
    }
    let k = s * s / s2;
    let se2 = w.iter().zip(xs).map(|(w, x)| (w * (x - mean)).powi(2)).sum::<f64>() / (s * s);
    Moments { k, mean, var: se2 * k * if k > 1. { k / (k - 1.) } else { 1. } }
}

/// The error a frozen rack read leaves in a weighted mean, as a variance.
/// Worlds dealt after the freeze reuse the leaves scored before it, so
/// dealing more of them never averages out which leaves those were. Only
/// the part of the variance that goes with the leave counts: each leave's
/// worlds are summed and their spread compared with what independent worlds
/// would give. `leaf` names each world's leave, `repeats` is how often the
/// scored block drew an average leave, and `ess` how many leaves the read
/// effectively holds.
pub(super) fn read_error(xs: impl Iterator<Item = f64>, w: &[f64], leaf: &[u32], leaves: usize, repeats: f64, ess: f64) -> f64 {
    let mut by_leaf = vec![(0f64, 0f64); leaves];
    let (mut s, mut sx, mut rows, mut cross, mut squares) = (0., 0., 0., 0., 0.);
    for ((&w, &l), x) in w.iter().zip(leaf).zip(xs) {
        s += w;
        sx += w * x;
        rows += (w * x).powi(2);
        cross += w * w * x;
        squares += w * w;
        let c = &mut by_leaf[l as usize];
        c.0 += w;
        c.1 += w * x;
    }
    if s <= 0. {
        return 0.;
    }
    let m = sx / s;
    let alone = (rows - 2. * m * cross + m * m * squares).max(0.) / (s * s);
    let grouped = by_leaf.iter().map(|(w, x)| (x - m * w).powi(2)).sum::<f64>() / (s * s);
    // The estimate is noisy while few worlds share a leave: one standard
    // error of it is added.
    ((grouped - alone).max(0.) + grouped * (2. / ess.max(2.)).sqrt()) / repeats.max(1.)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::player::Rng;

    fn uniform(rng: &mut Rng) -> f64 {
        (rng.next() >> 11) as f64 / (1u64 << 53) as f64
    }

    #[test]
    fn deeper_worlds_take_over_as_they_arrive_and_never_jump() {
        let drift = [0.02, 0.01];
        let shallow = Some(Seen { mean: 0.03, noise: 1e-6 });
        let at = |n: f64| combine(0.05, 0.04, &[shallow, Some(Seen { mean: -0.02, noise: 0.2 / n })], &drift);
        // A handful of deep worlds hardly move the value; many replace it.
        let start = combine(0.05, 0.04, &[shallow, None], &drift);
        assert!((at(1.).mean - start.mean).abs() < 2e-4);
        assert!((at(1e7).mean + 0.02).abs() < 1e-4);
        let mut last = start;
        for n in 1..200 {
            let e = at(f64::from(n * n));
            assert!(e.mean <= last.mean + 1e-12 && e.var <= last.var + 1e-15, "not steady at {n}");
            assert!((e.weights.iter().sum::<f64>() - 1.).abs() < 1e-12);
            last = e;
        }
        // The rung nobody measured stays in the error.
        assert!(last.var > 0.01f64.powi(2));
    }

    #[test]
    fn a_read_error_counts_the_leave_and_not_the_draws() {
        // 100 leaves, 200 worlds each. Leaves that change nothing leave no
        // error; leaves that carry variance V leave about V / 100.
        for (carried, low, high) in [(0., 0., 1.5e-5), (0.1, 0.5e-4, 2e-4)] {
            let mut rng = Rng::new(7);
            let effect: Vec<f64> = (0..100).map(|_| carried * if rng.below(2) == 0 { 1. } else { -1. }).collect();
            let leaf: Vec<u32> = (0..20_000).map(|i| i % 100).collect();
            let xs: Vec<f64> = leaf.iter().map(|&l| effect[l as usize] + 0.4 * (uniform(&mut rng) - 0.5)).collect();
            let w = vec![1.; xs.len()];
            let e = read_error(xs.iter().copied(), &w, &leaf, 100, 1., 100.);
            // The old rule charged the whole variance to the leave.
            let whole = moments(xs.iter().copied(), None).var / 100.;
            assert!(e >= low && e <= high, "{carried}: {e}");
            assert!(e < 1.3 * whole);
        }
    }

    #[test]
    fn weights_of_one_give_the_plain_moments() {
        let mut rng = Rng::new(3);
        let xs: Vec<f64> = (0..500).map(|_| uniform(&mut rng)).collect();
        let (a, b) = (moments(xs.iter().copied(), None), moments(xs.iter().copied(), Some(&vec![1.; 500])));
        assert!((a.mean - b.mean).abs() < 1e-12 && (a.k - b.k).abs() < 1e-9 && (a.var / b.var - 1.).abs() < 1e-9);
    }

    #[test]
    fn effort_goes_to_close_rivals() {
        let v = 0.01f64.powi(2);
        assert!(urgency(0.001, v) > urgency(0.02, v));
        assert!(urgency(0.1, v) < 1e-12);
        assert_eq!(urgency(0., 0.), 0.);
    }
}
