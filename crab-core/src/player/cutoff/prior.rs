//! What a root move is worth before it is sampled, and while few worlds have
//! come in.
//!
//! Put through a match curve at the root's margin, a move's static equity
//! misses its searched match points by 0.017 (RMS) at bags 31+, 0.025
//! at 15 to 30 and 0.045 at 8 to 14. One sampled world misses by 0.16, 0.20
//! and 0.28. So the static estimate is worth dozens of worlds, and a clocked
//! search that ranked its first few worlds alone would play about ten times
//! worse than the static move. It starts from the static estimate instead and
//! moves away as worlds arrive.
use super::{Candidate, View};
use crate::{movegen::Action, player::{count, match_expectation}};

/// Worlds an estimate is worth against the next, dearer one: static equity
/// against six-ply rollouts, and those against the net's. In simulated races
/// on 192 recorded roots every value from 24 to 90 is within 0.1 match points
/// a hundred games of the best at 3,000 branches a turn, in every bag band,
/// and none matters at 60,000.
pub const WORLDS: f64 = 40.;

/// The common worlds a stage must be able to show each live move. A field too
/// wide for that is halved on what is known already.
pub(super) const STAGE_WORLDS: f64 = 4.;

/// Match points a turn may leave on the table by stopping before its clock.
pub(in crate::player) const STAKE: f64 = 1e-4;

/// The first look at which a race may stop on [`STAKE`]. In a 60-second game
/// the last two moves reach a median 13,553 worlds on twelve threads, so this
/// acts on longer turns alone.
pub(super) const SETTLING_WORLDS: u64 = 24 << 12;

/// Average `mean`, seen on `worlds` worlds, with an estimate worth [`WORLDS`].
pub(super) fn anchored(estimate: f64, mean: f64, worlds: f64) -> f64 {
    (worlds * mean + WORLDS * estimate) / (worlds + WORLDS)
}

/// Each move's match points by static equity alone.
#[derive(Clone, Debug)]
pub(super) struct Statics(Vec<f64>);

impl Statics {
    /// `field` carries static equity in `prior`.
    pub(super) fn new(view: &View, field: &[Candidate]) -> Self {
        let bag = count(&view.unseen) - view.opponent_rack_size;
        let margin = f64::from(view.scores[0] - view.scores[1]);
        let mut values: Vec<_> = field.iter()
            .map(|c| match_expectation::win(margin + f64::from(c.prior), bag, 1, false))
            .collect();
        // A pass leads the static ranking when every play breaks up a good
        // rack. As in `unsearched_move`, it is played on evidence only, so
        // it starts below the rest, even in a game decided to the last digit.
        let worst = field.iter().zip(&values)
            .filter(|(c, _)| c.action != Action::Pass)
            .map(|(_, &v)| v).fold(f64::INFINITY, f64::min);
        if worst.is_finite() {
            for (v, _) in values.iter_mut().zip(field).filter(|(_, c)| c.action == Action::Pass) {
                *v = v.min(worst) - 1e-6;
            }
        }
        Self(values)
    }

    /// Move `i`'s estimate after `worlds` effective worlds of mean `mean`.
    pub(super) fn estimate(&self, i: usize, mean: f64, worlds: f64) -> f64 {
        anchored(self.0[i], mean, worlds)
    }

    /// The moves at `ids`, in that order.
    pub(super) fn select(&self, ids: &[usize]) -> Self {
        Self(ids.iter().map(|&i| self.0[i]).collect())
    }
}

/// Effective worlds a sampled world under a belief's weights.
pub(super) fn trust(book: &crate::belief::snis::WorldBook) -> f64 {
    if book.is_empty() { 1. } else { book.ess() / book.len() as f64 }
}

/// The best of `arms` by `value`. A tie goes to the first: the static order.
pub(super) fn best(arms: impl IntoIterator<Item = usize>, value: impl Fn(usize) -> f64) -> Option<usize> {
    arms.into_iter().map(|i| (i, value(i)))
        .reduce(|a, b| if b.1.total_cmp(&a.1).is_gt() { b } else { a })
        .map(|(i, _)| i)
}

/// What playing the leader now can cost against sampling on for ever, in
/// match points: E[(se Z - gap)+] for a normal estimate, from above.
pub(in crate::player) fn at_stake(gap: f64, se: f64) -> f64 {
    if se <= 0. {
        return 0.;
    }
    let z = gap.max(0.) / se;
    se * (-0.5 * z * z).exp() / (std::f64::consts::TAU.sqrt() * (1. + z * z))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn view(spread: i32) -> View {
        let mut unseen = [0; 27];
        unseen[0] = 40;
        View { board: [0; 225], rack: [0; 27], unseen, opponent_rack_size: 7, scores: [spread, 0], scoreless: 0, last: None }
    }

    fn field(equities: &[f32]) -> Vec<Candidate> {
        equities.iter().enumerate().map(|(i, &prior)| Candidate {
            action: if i == 0 { Action::Pass } else { Action::Place([i as u16, 0, 0, 0, 0, 0, 0]) },
            score: 0, prior, samples: 0, mean: 0.,
        }).collect()
    }

    #[test]
    fn worlds_overtake_the_static_order_only_as_they_accumulate() {
        let statics = Statics::new(&view(0), &field(&[30., 25., 20., 5.]));
        let value = |mean: [f64; 4], n: f64| move |i: usize| (i, mean[i], n);
        let lead = |f: &dyn Fn(usize) -> (usize, f64, f64)| best(0..4, |i| {
            let (i, mean, n) = f(i);
            statics.estimate(i, mean, n)
        }).unwrap();
        // Nothing sampled: the best move that is not a pass.
        assert_eq!(lead(&value([0.; 4], 0.)), 1);
        // One lucky world for a move the static ranking puts 20 points back
        // is not enough. The same lead over a thousand worlds is.
        let lucky = [0.5, 0.5, 0.5, 0.9];
        assert_eq!(lead(&value(lucky, 1.)), 1);
        assert_eq!(lead(&value(lucky, 1000.)), 3);
        // A pass is played on evidence.
        assert_eq!(lead(&value([0.6, 0.5, 0.5, 0.5], 1.)), 1);
        assert_eq!(lead(&value([0.6, 0.5, 0.5, 0.5], 1000.)), 0);
        // A decided game rounds every estimate to one. The static order stands.
        let decided = Statics::new(&view(5000), &field(&[40., 30., 20., 10.]));
        assert_eq!(best(0..4, |i| decided.estimate(i, 1., 10.)), Some(1));
    }

    #[test]
    fn the_stake_shrinks_with_the_gap_and_with_the_error() {
        // Exact at a tie: se / sqrt(2 pi).
        assert!((at_stake(0., 0.01) - 0.003_989_4).abs() < 1e-6);
        // The integral itself, by a fine sum, is never above it.
        for z in [0.5, 1., 2., 3.] {
            let exact: f64 = (0..100_000).map(|i| {
                let x = i as f64 * 1e-4;
                x * (-0.5 * (x + z) * (x + z)).exp() * 1e-4
            }).sum::<f64>() / std::f64::consts::TAU.sqrt();
            let bound = at_stake(z, 1.);
            assert!(bound >= exact && bound < 2. * exact, "z={z}: {bound} against {exact}");
        }
        assert_eq!(at_stake(0.1, 0.), 0.);
        assert!(at_stake(-0.1, 0.01) == at_stake(0., 0.01));
    }
}
