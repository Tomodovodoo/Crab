//! Terminal value, heteroscedastic spread and common-deal ranking.
//! Sample counts affect the precision of a target. Every root has equal training weight.
#[derive(Clone, Copy, Default)]
pub struct ValueTarget {
    pub mp: f64,
    pub mp_square: f64,
    pub residual: f64,
    pub variance: f64,
    pub four: Option<f64>,
    pub native_correction: Option<f64>,
}

#[derive(Clone, Copy)]
pub struct PairTarget {
    pub values: [ValueTarget; 2],
    pub wins: f64,
    pub losses: f64,
}

pub fn match_points(spread: i32) -> f64 {
    f64::from(spread.signum() + 1) * 0.5
}

impl PairTarget {
    pub fn new(
        after_margin: [i32; 2],
        spreads: [&[i32]; 2],
        four: [Option<f64>; 2],
        native: [Option<f64>; 2],
    ) -> Self {
        assert!(!spreads[0].is_empty() && spreads[0].len() == spreads[1].len());
        let n = spreads[0].len() as f64;
        let values = std::array::from_fn(|i| {
            let y = |s: i32| (f64::from(s) - f64::from(after_margin[i])) / 32.;
            let residual = spreads[i].iter().map(|&s| y(s)).sum::<f64>() / n;
            let mp = spreads[i].iter().copied().map(match_points).sum::<f64>() / n;
            ValueTarget {
                mp,
                mp_square: spreads[i]
                    .iter()
                    .map(|&s| match_points(s).powi(2))
                    .sum::<f64>()
                    / n,
                residual,
                variance: spreads[i]
                    .iter()
                    .map(|&s| (y(s) - residual).powi(2))
                    .sum::<f64>()
                    / n,
                four: four[i].map(|s| (s - f64::from(after_margin[i])) / 32.),
                native_correction: native[i].map(|p| mp - p),
            }
        });
        let mut wins = 0.;
        let mut losses = 0.;
        for (&a, &b) in spreads[0].iter().zip(spreads[1]) {
            let d = match_points(a) - match_points(b);
            wins += d.max(0.);
            losses += (-d).max(0.);
        }
        Self {
            values,
            wins: wins / n,
            losses: losses / n,
        }
    }
}

pub fn sigmoid(x: f64) -> f64 {
    0.5 * (1. + (0.5 * x).tanh())
}
fn softplus(x: f64) -> f64 {
    x.max(0.) + (-x.abs()).exp().ln_1p()
}

/// Sum of the per-root objectives. Callers divide by the effective number
/// of roots in the optimizer step (including its final partial microbatch).
pub fn evaluate<F: Copy + Into<f64>>(
    outputs: &[F],
    stride: usize,
    targets: &[PairTarget],
) -> (f64, Vec<f64>) {
    assert!(stride >= 6 && outputs.len() == targets.len() * 2 * stride);
    let mut total = 0.;
    let mut grad = vec![0.; outputs.len()];
    for (i, p) in targets.iter().enumerate() {
        let first = 2 * i * stride;
        for (j, t) in p.values.iter().enumerate() {
            let k = first + j * stride;
            let mu = outputs[k].into();
            let logit = outputs[k + 1].into();
            let bounded = (outputs[k + 2].into() / 3.).tanh();
            let log_sigma = 3. * bounded;
            let precision = (-2. * log_sigma).exp();
            let diff = mu - t.residual;
            let square = diff * diff + t.variance;
            total += 0.5 * (softplus(logit) - t.mp * logit)
                + 0.075 * (log_sigma + 0.5 * square * precision);
            grad[k] = 0.075 * diff * precision;
            grad[k + 1] = 0.5 * (sigmoid(logit) - t.mp);
            grad[k + 2] = 0.075 * (1. - square * precision) * (1. - bounded * bounded);
            if let Some(y) = t.four {
                let d = outputs[k + 4].into() - y;
                total += 0.05 * d * d;
                grad[k + 4] = 0.1 * d;
            }
            if let Some(y) = t.native_correction {
                let d = outputs[k + 5].into() - y;
                total += 0.25 * d * d;
                grad[k + 5] = 0.5 * d;
            }
        }
        let a = first + 3;
        let b = a + stride;
        let d = outputs[a].into() - outputs[b].into();
        total += p.wins * softplus(-d) + p.losses * softplus(d);
        grad[a] = (p.wins + p.losses) * sigmoid(d) - p.wins;
        grad[b] = -grad[a];
    }
    (total, grad)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn common_deals_ties_masks_and_gradient() {
        let a = [-9, 0, 40, 51];
        let b = [0, 7, -10, 20];
        let t = PairTarget::new([8, -4], [&a, &b], [Some(12.), None], [Some(0.4), Some(0.7)]);
        assert_eq!((t.wins, t.losses), (0.25, 0.25));
        let mut x = [
            0.3_f64, 0.1, -0.7, 0.9, -0.5, 0.6, -0.3, 0.8, 0.05, 1.1, -0.4, 0.23,
        ];
        let (l, grad) = evaluate(&x, 6, &[t]);
        assert_eq!(grad[10], 0.);
        for j in 0..x.len() {
            let original = x[j];
            x[j] = original + 1e-5;
            let hi = evaluate(&x, 6, &[t]).0;
            x[j] = original - 1e-5;
            let lo = evaluate(&x, 6, &[t]).0;
            x[j] = original;
            assert!(((hi - lo) / 2e-5 - grad[j]).abs() < 1e-8);
        }
        x.rotate_left(6);
        let rev = PairTarget::new([-4, 8], [&b, &a], [None, Some(12.)], [Some(0.7), Some(0.4)]);
        assert!((evaluate(&x, 6, &[rev]).0 - l).abs() < 1e-12);
    }
}
