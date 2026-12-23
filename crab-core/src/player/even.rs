//! Points in decided positions: which of several moves that win equally often
//! to play. The one with the better final spread, but never at the price of a
//! win.
//!
//! The search names its move by win chance as before. [`instead`] then looks
//! for one that gives up nothing that is proved, and next to nothing that is
//! not, with more points at the end. A move that wins every play-out is not
//! certain yet: somebody plays better than static moves and a rack was never
//! dealt. So a win chance counts twice, as the search has it and once more
//! where the opponent is given some points ([`Worlds`]), and a move seen on
//! fewer racks or less deeply than the leader does not count as its equal.
//! Below a proof the safer win then stays ahead of the bigger one, and of two
//! that are equally safe the bigger one is played.

/// The win chance a move may give up for points: 2 games in 10,000. It is
/// the expected loss at which the search at bags 5 to 7 stops thinking, so no
/// more than it leaves open already. Were it given up on three turns of every
/// game, that would be 0.06 match points in 100 games.
pub const GIVE: f64 = 2e-4;

/// A leader with no more than this has nothing to lose. Any other gives way
/// only to a move that was looked at as hard: over 231 decided turns at bags
/// 3 and 4 moves that won all of 8 or 32 racks and took the place of one
/// seen on more lost 0.15 wins in 14 changes and brought no points.
const NOTHING: f64 = 0.002;

/// The points a move must gain to be worth a change.
const LEAST: f64 = 1.;

/// Points the opponent is given to see how safe a win is.
const HANDICAP: f64 = 20.;

/// What a search knows of a move.
#[derive(Clone, Copy, Debug)]
pub struct Stake {
    /// Match points, 0 to 1: the search's estimate, and what is proved.
    pub win: f64,
    pub bounds: [f64; 2],
    /// The same where the opponent has [`HANDICAP`] points more. `win` for a
    /// move whose bounds meet.
    pub safe: f64,
    /// Mean final spread, less what it may be too high by.
    pub spread: f64,
    /// The opponent's replies were searched. Static ones flatter a move, so
    /// one without takes no other's place.
    pub answered: bool,
    /// How deep the win chance was looked into, and on how many racks.
    pub level: usize,
    pub racks: usize,
}

impl Stake {
    /// Playing this for `lead` gives up no win.
    fn stands_in_for(&self, lead: &Self) -> bool {
        self.bounds[0] >= lead.bounds[0]
            // A move that is lost for certain is no match for one that is not.
            && (self.bounds[1] > 0. || lead.bounds[1] <= 0.)
            && self.win >= lead.win - GIVE
            && self.safe >= lead.safe - GIVE
            && (self.answered || !lead.answered)
            && (lead.win <= NOTHING || self.level >= lead.level && self.racks >= lead.racks)
    }
}

/// The move to play where the search would play `lead`.
pub fn instead(moves: &[Stake], lead: usize) -> usize {
    let first = &moves[lead];
    (0..moves.len())
        .filter(|&i| moves[i].stands_in_for(first) && moves[i].spread >= first.spread + LEAST)
        .max_by(|&i, &j| moves[i].spread.total_cmp(&moves[j].spread).then(j.cmp(&i)))
        .unwrap_or(lead)
}

/// Once `lead` is proved to win against all of `racks` racks, or everything
/// is lost: the moves that may do the same with more points, best first, by
/// what they would gain and the chance that every rack turns out so.
pub fn rivals(moves: &[Stake], lead: usize, racks: usize) -> Vec<usize> {
    let first = &moves[lead];
    let hope = |i: usize| (moves[i].spread - first.spread) * (-(first.win - moves[i].win) * racks as f64).exp();
    let mut out: Vec<usize> = (0..moves.len())
        .filter(|&i| i != lead && moves[i].bounds[1] >= first.bounds[0] && hope(i) >= LEAST)
        .collect();
    out.sort_by(|&i, &j| hope(j).total_cmp(&hope(i)).then(i.cmp(&j)));
    out
}

/// The final spreads of a move's play-outs, for [`Stake::safe`].
#[derive(Clone, Copy, Debug, Default)]
pub struct Worlds {
    weight: f64,
    sum: f64,
    squares: f64,
    /// Won with the handicap.
    won: f64,
}

impl Worlds {
    pub fn add(&mut self, weight: f64, spread: f64) {
        self.weight += weight;
        self.sum += weight * spread;
        self.squares += weight * spread * spread;
        self.won += weight * if spread > HANDICAP { 1. } else if spread == HANDICAP { 0.5 } else { 0. };
    }

    pub fn weight(&self) -> f64 {
        self.weight
    }

    pub fn mean(&self) -> f64 {
        self.sum / self.weight
    }

    /// The standard deviation from one play-out to the next.
    pub fn scatter(&self) -> f64 {
        (self.squares / self.weight - self.mean().powi(2)).max(0.).sqrt()
    }

    /// The match points left with the handicap: as counted, or as the mean
    /// and the scatter say, whichever is less. A few hundred racks say
    /// nothing about the one that loses, their scatter does.
    pub fn safe(&self) -> f64 {
        /// The least scatter to reckon with: few racks can agree by chance.
        const SCATTER: f64 = 10.;
        if self.weight <= 0. {
            return 0.;
        }
        (self.won / self.weight).min(normal((self.mean() - HANDICAP) / self.scatter().max(SCATTER)))
    }
}

/// The normal distribution, to 1e-7 (Abramowitz and Stegun 26.2.17).
fn normal(z: f64) -> f64 {
    let t = 1. / (1. + 0.2316419 * z.abs());
    let tail = (-z * z / 2.).exp() / (2. * std::f64::consts::PI).sqrt()
        * t * (0.319381530 + t * (-0.356563782 + t * (1.781477937 + t * (-1.821255978 + t * 1.330274429))));
    if z < 0. { tail } else { 1. - tail }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn proved(win: f64, spread: f64) -> Stake {
        Stake { win, bounds: [win; 2], safe: win, spread, answered: true, level: 8, racks: 36 }
    }
    fn played(win: f64, safe: f64, spread: f64) -> Stake {
        Stake { win, bounds: [0., 1.], safe, spread, answered: true, level: 1, racks: 36 }
    }

    #[test]
    fn points_never_buy_a_win() {
        // Both proved: the better spread. Any proved loss of chance: none.
        assert_eq!(instead(&[proved(1., 20.), proved(1., 60.), proved(0.999, 90.)], 0), 1);
        // A proved win is not given up for one that only looks certain.
        assert_eq!(instead(&[proved(1., 20.), played(1., 1., 90.)], 0), 0);
        // Below a proof the safer win, and among equally safe ones the bigger.
        assert_eq!(instead(&[played(1., 0.999, 50.), played(1., 0.99, 70.)], 0), 0);
        assert_eq!(instead(&[played(1., 0.999, 50.), played(0.9999, 0.9989, 70.)], 0), 1);
        // More than GIVE of an estimate stays with the leader.
        assert_eq!(instead(&[played(0.6, 0.4, 5.), played(0.5996, 0.45, 40.)], 0), 0);
        // Few racks or a short look flatter a move, unless there is nothing to lose.
        let few = |win: f64| [played(win, 0., 50.), Stake { racks: 8, ..played(win, 0., 70.) }, Stake { level: 0, ..played(win, 0., 70.) }];
        assert_eq!((instead(&few(0.999), 0), instead(&few(0.001), 0)), (0, 1));
        // Points against static replies do not count for more.
        assert_eq!(instead(&[proved(1., 20.), Stake { answered: false, ..proved(1., 60.) }], 0), 0);
        // All lost: points. Not if the leader may still be saved.
        assert_eq!(instead(&[proved(0., -60.), proved(0., -40.)], 0), 1);
        assert_eq!(instead(&[Stake { bounds: [0., 0.1], ..proved(0., -60.) }, proved(0., -40.)], 0), 0);
    }

    #[test]
    fn a_proof_is_tried_where_it_may_pay() {
        let moves = [proved(1., 50.), played(1., 1., 60.), played(0.98, 0.9, 90.), played(0.5, 0.4, 120.), proved(0.9, 99.), played(1., 1., 40.)];
        assert_eq!(rivals(&moves, 0, 36), [2, 1]);
        assert_eq!(rivals(&moves, 0, 330), [1]);
        // With everything lost only the points count.
        assert_eq!(rivals(&[proved(0., -60.), proved(0., -50.), proved(0., -30.)], 0, 36), [2, 1]);
    }

    #[test]
    fn a_wide_scatter_is_less_safe() {
        let of = |spreads: &[f64]| {
            let mut w = Worlds::default();
            spreads.iter().for_each(|&s| w.add(1., s));
            w
        };
        let (steady, wild) = (of(&[60., 62., 58., 60.]), of(&[30., 130., 25., 115.]));
        assert!(wild.mean() > steady.mean() && wild.safe() < steady.safe() && steady.safe() > 0.999);
        assert!((normal(1.) - 0.8413447).abs() < 1e-6 && (normal(-2.) - 0.0227501).abs() < 1e-6);
    }
}
