//! What an analysis concludes from worlds of several kinds.
//!
//! A move is worth what plain six-ply rollouts say of it, plus what each
//! further level found that better play changes. Every one of those parts is
//! measured on worlds of its own, with sampling noise, and there is a guess
//! beforehand of how far it lies apart between two moves: static equity's
//! ranking for the first part, no difference for the others. [`combine`]
//! shrinks each part towards its guess as far as its noise asks and adds them
//! up. So a few worlds of a new level nudge the value and many settle it, no
//! level makes the ranking jump, and the error counts the parts not measured.
use crate::player::next::Seen;

/// Levels: the rollouts and the differences on top of them.
pub(super) const RUNGS: usize = 20;

/// An estimate of what a gap or a value is with every level counted.
#[derive(Clone, Copy, Debug, Default)]
pub(super) struct Estimate {
    pub mean: f64,
    /// Variance of the truth about `mean`: sampling noise, and what is left
    /// open of every part not measured well.
    pub var: f64,
    /// The part of it that is sampling noise in `mean` itself.
    pub noise: f64,
    /// How much of each level's mean is in `mean`. What is missing from the
    /// first is the static guess's share.
    pub weights: [f64; RUNGS],
}

/// How far each level's part lies apart between two moves (standard
/// deviations): the first from the static guess, the others from nothing,
/// and what no level measures.
#[derive(Clone, Copy, Debug)]
pub(super) struct Apart {
    pub parts: [f64; RUNGS],
    pub rest: f64,
}

impl Apart {
    pub fn times(&self, scale: f64) -> Self {
        Self { parts: self.parts.map(|p| p * scale), rest: self.rest * scale }
    }
}

/// Adds the levels up, from the static guess `prior`.
pub(super) fn combine(prior: f64, seen: &[Option<Seen>; RUNGS], apart: &Apart) -> Estimate {
    let mut e = Estimate { mean: prior, var: apart.rest * apart.rest, ..Estimate::default() };
    for (t, (s, a)) in seen.iter().zip(apart.parts).enumerate() {
        let open = a * a;
        let k = match s {
            Some(s) if open > 0. => {
                let k = open / (open + s.noise);
                e.mean += k * (s.mean - if t == 0 { prior } else { 0. });
                e.noise += k * k * s.noise;
                k
            }
            _ => 0.,
        };
        e.var += (1. - k) * open;
        e.weights[t] = k;
    }
    e
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_new_level_moves_the_value_as_its_worlds_arrive_and_never_jumps() {
        let apart = Apart { parts: std::array::from_fn(|t| if t == 0 { 0.04 } else { 0.02 }), rest: 0.003 };
        let after = |more: Option<Seen>| {
            let mut seen = [None; RUNGS];
            (seen[0], seen[1]) = (Some(Seen { mean: 0.03, noise: 1e-6 }), more);
            combine(0.05, &seen, &apart)
        };
        let at = |n: f64| after(Some(Seen { mean: -0.05, noise: 0.2 / n }));
        // A handful of worlds hardly move the value; many settle that part.
        let start = after(None);
        assert!((start.mean - 0.03).abs() < 1e-4 && start.noise < 1.1e-6);
        assert!((at(1.).mean - start.mean).abs() < 2e-4);
        assert!((at(1e8).mean + 0.02).abs() < 1e-4);
        let mut last = start;
        for n in 1..200 {
            let e = at(f64::from(n * n));
            assert!(e.mean <= last.mean + 1e-12 && e.var <= last.var + 1e-15, "not steady at {n}");
            last = e;
        }
        // The levels nobody measured stay in the error.
        assert!(last.var > 3. * 0.02f64.powi(2));
    }
}
