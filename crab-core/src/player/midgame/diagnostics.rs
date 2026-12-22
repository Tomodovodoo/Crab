use super::{super::Tally, race::Return};

#[derive(Clone, Copy, Debug)]
pub struct Estimate {
    pub worlds: u64,
    pub mean: f64,
    pub standard_error: Option<f64>,
}

/// The D6 value here is always from the very same deal as the terminal game.
/// Entries are absent when running a forced field without a D6 control.
#[derive(Clone, Copy, Debug, Default)]
pub struct ControlDiagnostics {
    /// Terminal MP minus D6 for this arm on all its completed worlds.
    pub residual: Option<Estimate>,
    /// Difference of residuals relative to the original incumbent. Once either
    /// arm leaves the race, only the earlier joint observations contribute.
    pub paired_residual: Option<Estimate>,
    /// Sample covariance matrix of sibling MP differences, in [terminal, D6]
    /// order, using the same sample as paired_residual.
    pub gap_covariance: Option<[[f64; 2]; 2]>,
}

#[derive(Clone, Copy, Default)]
pub(super) struct Moments {
    own: Tally,
    paired: Tally,
    terminal_gap: Tally,
    d6_gap: Tally,
}

impl Moments {
    pub fn observe(&mut self, value: Return, incumbent: Option<Return>) {
        let Some(low) = value.d6 else { return };
        self.own.observe(value.mp - low);
        if let Some(base) = incumbent {
            let high = value.mp - base.mp;
            let cheap = low - base.d6.expect("same D6 control on all surviving siblings");
            self.terminal_gap.observe(high);
            self.d6_gap.observe(cheap);
            self.paired.observe(high - cheap);
        }
    }

    pub fn report(&self) -> ControlDiagnostics {
        let estimate = |t: &Tally| {
            (t.n > 0).then(|| Estimate {
                worlds: t.n,
                mean: t.mean(),
                standard_error: (t.n > 1).then(|| t.standard_error()),
            })
        };
        let gap_covariance = (self.paired.n > 1).then(|| {
            let variance = |t: &Tally| t.standard_error().powi(2) * t.n as f64;
            let high = variance(&self.terminal_gap);
            let low = variance(&self.d6_gap);
            let cross = (high + low - variance(&self.paired)) * 0.5;
            [[high, cross], [cross, low]]
        });
        ControlDiagnostics {
            residual: estimate(&self.own),
            paired_residual: estimate(&self.paired),
            gap_covariance,
        }
    }
}
