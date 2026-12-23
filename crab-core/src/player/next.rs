//! What an analysis looks at next.
//!
//! An analysis has a best move, and may be wrong about it. Everything it can
//! do about that is a piece of work of one kind: more worlds, under some way
//! of judging, for some rival and the leader together. A way is anything that
//! moves values: six-ply rollouts, a longer line, a searched reply, a net's
//! second view, a solved ending. A move nobody has looked at yet is a rival
//! with no worlds. There is no order among them and no last one. The only
//! question, asked again after every piece, is which one takes most off the
//! expected loss of playing the leader for its cost.
//!
//! # The price of a piece
//!
//! A gap is a sum of parts, one for each way ([`Part`]). Of a part we know
//! how far it usually lies apart between two moves, its size, and what its
//! worlds have shown, with their noise. More worlds are expected to move the
//! gap by a standard deviation `s`, the root of what they take off the part's
//! open variance. With the leader ahead by `g`, that is worth
//! `s * f(-g / s)`, `f(z) = phi(z) + z * Phi(z)`: how much better the best
//! move is on average once the piece is done. Divided by the cost, that is
//! the piece's [`worth`]. It is kept as a logarithm, since a rival far behind
//! is worth next to nothing and never exactly nothing.
//!
//! # Where asking for one step goes wrong
//!
//! - *Work that pays only in bulk.* A few worlds may move nothing where many
//!   would. So [`choose`] prices a batch, its double, and so on.
//! - *The leader's worlds serve every rival.* Priced pair by pair they look
//!   too dear. So a piece is a set of rivals on the same worlds, and the
//!   leader is paid for once. A rival with fewer worlds than the leader
//!   catches up without that.
//! - *A size learnt too small stops its way for good,* and nothing would ever
//!   show the mistake. So [`learn`] never goes below a third of the start
//!   figure, and a way or a move without a look gets one as soon as that is
//!   cheap beside all that was done ([`cheap`]).
//! - *It sharpens the choice and not the numbers.* With a clear leader all the
//!   work would go to rivals without a hope, while the value of the best move,
//!   the first thing one reads, stood still. So a part of the work is for the
//!   values shown, and a part for the moves nobody asks about ([`Shares`]).
//!
//! No search is done here: plain numbers in, a choice out. The cost may be in
//! seconds or in any other unit, the same for every piece.

/// One part of a gap: what one way of judging adds to it.
#[derive(Clone, Copy, Debug)]
pub struct Part {
    /// How far it may lie from what is expected of it before any world
    /// (variance): the square of the way's size.
    pub open: f64,
    /// The variance of the gap in one world.
    pub each: f64,
    /// Worlds both moves hold, with those under way.
    pub worlds: f64,
}

impl Part {
    /// How much of it is still open (variance) once both moves hold `worlds`.
    pub fn left(&self, worlds: f64) -> f64 {
        if self.open <= 0. { 0. } else { self.open * self.each / (self.open * worlds + self.each) }
    }

    /// How far going on to `worlds` is expected to move the gap (variance).
    pub fn moved(&self, worlds: f64) -> f64 {
        (self.left(self.worlds) - self.left(worlds)).max(0.)
    }
}

/// The natural logarithm of what a piece of work is worth for its cost: it is
/// expected to move the gap `gap` by `moved` (a variance). Match points per
/// unit of cost.
pub fn worth(gap: f64, moved: f64, cost: f64) -> f64 {
    if moved <= 0. || cost <= 0. {
        return f64::NEG_INFINITY;
    }
    let s = moved.sqrt();
    s.ln() + gained(gap.abs() / s) - cost.ln()
}

/// `ln(phi(z) - z * Q(z))` for `z >= 0`, `Q` the normal tail: the expected
/// gain over a rival `z` standard deviations behind.
fn gained(z: f64) -> f64 {
    let ln_phi = -0.5 * z * z - 0.918_938_533_204_672_7;
    if z < 2. {
        // Q = 1/2 - phi * (z + z^3/3 + z^5/15 + ...)
        let phi = ln_phi.exp();
        let (mut term, mut sum) = (z, z);
        for k in 1..40 {
            term *= z * z / f64::from(2 * k + 1);
            sum += term;
        }
        return (phi - z * (0.5 - phi * sum)).ln();
    }
    // Q / phi = 1 / (z + 1 / (z + 2 / (z + ...))). With `k` the fraction after
    // the first z, 1 - z * Q / phi is k / (z + k): no difference to round off.
    let k = (1..60).rev().fold(z, |below, n| z + f64::from(n + 1) / below);
    let k = 1. / k;
    ln_phi + (k / (z + k)).ln()
}

/// One way of judging, as [`choose`] sees it.
#[derive(Clone, Copy, Debug)]
pub struct Way {
    /// Worlds the leader holds, with those under way.
    pub lead: f64,
    /// What one more costs the leader.
    pub cost: f64,
    /// The fewest and the most worlds the leader takes on at a time.
    pub batch: [f64; 2],
}

/// A rival's part under one way.
#[derive(Clone, Copy, Debug)]
pub struct Offer {
    /// An index into the ways.
    pub way: usize,
    /// The caller's name for the move.
    pub rival: usize,
    /// How far it is behind the leader, by all that is known.
    pub gap: f64,
    /// [`Part::worlds`] is what it and the leader both hold.
    pub part: Part,
    /// What it holds itself: more than the leader when that is a new one.
    pub held: f64,
    /// What one more world costs it.
    pub cost: f64,
}

/// The piece of work to do next: every rival named goes on to `worlds` worlds
/// under `way`, and so does the leader if it has fewer.
#[derive(Clone, Debug, PartialEq)]
pub struct Choice {
    pub way: usize,
    pub worlds: f64,
    /// Best first.
    pub rivals: Vec<usize>,
    /// As [`worth`].
    pub worth: f64,
}

/// The best piece of work among `offers`. None when nothing is open.
pub fn choose(ways: &[Way], offers: &[Offer]) -> Option<Choice> {
    let mut best: Option<Choice> = None;
    // Of each rival that goes on: what it gains for its own cost, what it
    // gains (logarithms), that cost, and its name.
    let mut rows: Vec<(f64, f64, f64, usize)> = Vec::new();
    for (w, way) in ways.iter().enumerate() {
        // Rivals that are behind catch up for their own cost alone, a part of
        // the way or all of it; then the leader goes on with them.
        let steps = |from: f64, below: f64| std::iter::successors(Some(way.batch[0]).filter(|&b| b > 0.), |b| Some(2. * b))
            .map(move |b| from + b).take_while(move |&to| to < below);
        let behind = steps(0., way.lead).chain([way.lead]);
        for to in behind.chain(steps(way.lead, way.lead + way.batch[1] + 0.5)) {
            rows.clear();
            rows.extend(offers.iter().filter(|o| o.way == w && o.part.worlds < to).filter_map(|o| {
                let gain = worth(o.gap, o.part.moved(to), 1.);
                // A new leader goes through worlds its rivals have already.
                let cost = o.cost * (to - o.held).max(0.);
                (gain > f64::NEG_INFINITY).then_some((gain - cost.ln(), gain, cost, o.rival))
            }));
            rows.sort_by(|a, b| b.0.total_cmp(&a.0).then(b.1.total_cmp(&a.1)).then(a.3.cmp(&b.3)));
            let top = rows.iter().map(|r| r.1).fold(f64::NEG_INFINITY, f64::max);
            // The leader's worlds are shared, so a rival joins as long as it
            // brings more for its cost than the set so far. Where the leader
            // has nothing to pay, those join that would come next: they bring
            // at least half as much for their cost as the best.
            let shared = way.cost * (to - way.lead).max(0.);
            let (mut gain, mut cost, mut n) = (0., shared, 0);
            for r in &rows {
                let each = (r.1 - top).exp();
                if n > 0 && each * cost <= gain * r.2 * if shared > 0. { 1. } else { 0.5 } {
                    break;
                }
                gain += each;
                cost += r.2;
                n += 1;
            }
            let worth = top + (gain / cost).ln();
            if n > 0 && worth > best.as_ref().map_or(f64::NEG_INFINITY, |b| b.worth) {
                best = Some(Choice { way: w, worlds: to, rivals: rows[..n].iter().map(|r| r.3).collect(), worth });
            }
        }
    }
    best
}

/// A first look at a way or a move that costs `look` is due once `done`, the
/// cost of all work so far, makes it cheap: whatever it seems worth, nothing
/// is left out for good.
pub fn cheap(look: f64, done: f64) -> bool {
    look <= done / 32.
}

/// What a way showed of one gap: the mean and the sampling variance of that
/// mean.
#[derive(Clone, Copy, Debug)]
pub struct Seen {
    pub mean: f64,
    pub noise: f64,
}

/// A way's size: how far what it adds lies apart between two moves (standard
/// deviation), learnt from the moves tried here. `seen` holds what it showed
/// of each one's gap to the leader less what was expected. A move counts by
/// how well its noise lets that be seen. It leans on the `start` figure, which
/// counts for ten moves seen clearly, and never goes further than twice or a
/// third of it.
pub fn learn(start: f64, seen: impl Iterator<Item = Seen>) -> f64 {
    const START: f64 = 10.;
    let (mut n, mut sum) = (0., 0.);
    for s in seen {
        let clear = (start * start / (start * start + s.noise)).powi(2);
        n += clear;
        sum += clear * (s.mean * s.mean - s.noise);
    }
    let found = (START * start * start + sum) / (START + n);
    found.max(0.).sqrt().clamp(start / 3., start * 2.)
}

/// What a piece of work is for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Aim {
    /// The choice of the move: [`choose`].
    Choice,
    /// The error of the values shown.
    Values,
    /// All the moves nobody asks about, so that one ranked low early can climb
    /// back.
    Field,
}

/// How the work is shared out: three quarters to the choice, an eighth to the
/// values shown and an eighth to the field.
#[derive(Clone, Copy, Debug, Default)]
pub struct Shares([f64; 3]);

impl Shares {
    /// The aim furthest behind its share, of those that are `open`.
    pub fn next(&self, open: impl Fn(Aim) -> bool) -> Aim {
        let behind = |(_, i, share): &(Aim, usize, f64)| self.0[*i] / share;
        [(Aim::Choice, 0, 6.), (Aim::Values, 1, 1.), (Aim::Field, 2, 1.)]
            .into_iter()
            .filter(|a| open(a.0))
            .min_by(|a, b| behind(a).total_cmp(&behind(b)))
            .map_or(Aim::Choice, |a| a.0)
    }

    /// `work` went to this aim.
    pub fn give(&mut self, aim: Aim, work: f64) {
        self.0[aim as usize] += work;
    }
}

/// Start figures for the size of each way ([`Part::open`] is its square), in
/// match points in an even game: with 31 tiles in the bag and up, 15 to 30, 8
/// to 14, and 1 to 7.
///
/// `FURTHER`, `REPLY` and `LATE` are from the gaps between the best four moves
/// of 16 positions, up to 6,000 worlds a way (22 December 2026). What the last
/// tiles change was below what 390 worlds could show, so that one is a guess,
/// and so are the others.
pub mod sizes {
    /// The line goes on past the sixth ply, to where the schedule has it.
    pub const FURTHER: [f64; 4] = [0.006, 0.01, 0.022, 0.];
    /// And from there to the end of the game.
    pub const TO_THE_END: [f64; 4] = [0.002; 4];
    /// One searched reply.
    pub const REPLY: [f64; 4] = [0.003, 0.003, 0., 0.];
    /// The last tiles searched and the ending solved.
    pub const LATE: [f64; 4] = [0.005, 0.01, 0.03, 0.07];
    /// Every reply searched, with care doubled once; and the last tiles.
    pub const REPLIES: [f64; 4] = [0.002; 4];
    pub const ENDING: [f64; 4] = [0.002, 0.002, 0.012, 0.03];

    /// A row's figure with so many tiles in the bag.
    pub fn at(row: [f64; 4], bag: usize) -> f64 {
        row[match bag { 31.. => 0, 15..=30 => 1, 8..=14 => 2, _ => 3 }]
    }

    /// Each doubling of care finds seven tenths of what the one before found:
    /// what number `n` finds where the first finds `first`.
    pub fn doubled(first: f64, n: usize) -> f64 {
        first * 0.7f64.powi(n as i32 - 1)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn part(open: f64, each: f64, worlds: f64) -> Part {
        Part { open: open * open, each: each * each, worlds }
    }

    #[test]
    fn the_gain_is_right_near_and_far() {
        // phi(z) - z Q(z), from tables.
        for (z, f) in [(0., 0.398_942_28), (0.5, 0.197_796_56), (1., 0.083_315_47), (2., 0.008_490_702), (3., 3.821_543e-4), (5., 5.346_165e-8)] {
            let x = gained(z).exp();
            assert!((x / f - 1.).abs() < 1e-5, "{z}: {x} for {f}");
        }
        // The two halves meet, and it falls for ever without reaching nothing.
        assert!((gained(2. - 1e-9) - gained(2. + 1e-9)).abs() < 1e-7);
        let far: Vec<f64> = (0..200).map(|z| gained(f64::from(z))).collect();
        assert!(far.windows(2).all(|w| w[1] < w[0]) && far[199].is_finite());
    }

    #[test]
    fn worlds_close_a_part_and_the_first_ones_most() {
        let p = part(0.02, 0.4, 0.);
        assert!((p.left(0.) / p.open - 1.).abs() < 1e-12);
        assert!((p.left(400.) - p.open / 2.).abs() < 1e-12, "as much noise as size: half is left");
        assert!(p.moved(100.) > Part { worlds: 100., ..p }.moved(200.));
        assert_eq!(part(0., 0.4, 0.).moved(1e9), 0.);
    }

    #[test]
    fn what_moves_the_close_rival_for_less_comes_first() {
        let way = |lead: f64, cost: f64| Way { lead, cost, batch: [16., 1024.] };
        let offer = |way, rival, gap, part: Part, cost| Offer { way, rival, gap, part, held: part.worlds, cost };
        // The same part, at a hundredth of the cost.
        let c = choose(&[way(0., 1.), way(0., 100.)], &[
            offer(0, 1, 0.01, part(0.01, 0.2, 0.), 1.), offer(1, 1, 0.01, part(0.01, 0.2, 0.), 100.),
        ]).unwrap();
        assert_eq!((c.way, c.rivals), (0, vec![1]));
        // A way whose part is known gives place to one that is open.
        let c = choose(&[way(1e6, 1.), way(0., 100.)], &[
            offer(0, 1, 0.01, part(0.01, 0.2, 1e6), 1.), offer(1, 1, 0.01, part(0.01, 0.2, 0.), 100.),
        ]).unwrap();
        assert_eq!(c.way, 1);
        // The close rival, and not the one far behind.
        let c = choose(&[way(100., 1.)], &[offer(0, 1, 0.2, part(0.01, 0.2, 100.), 1.), offer(0, 2, 0.01, part(0.01, 0.2, 100.), 1.)]).unwrap();
        assert_eq!(c.rivals, [2]);
        // Both, if both are close: the leader's worlds serve them both.
        let c = choose(&[way(100., 1.)], &[offer(0, 1, 0.0102, part(0.01, 0.2, 100.), 1.), offer(0, 2, 0.01, part(0.01, 0.2, 100.), 1.)]).unwrap();
        assert_eq!(c.rivals, [2, 1]);
    }

    #[test]
    fn catching_up_costs_the_leader_nothing() {
        let ways = [Way { lead: 1000., cost: 50., batch: [16., 16.] }];
        let c = choose(&ways, &[Offer { way: 0, rival: 3, gap: 0.01, part: part(0.01, 0.2, 200.), held: 200., cost: 1. }]).unwrap();
        assert!(c.worlds > 200. && c.worlds <= 1000. && c.rivals == [3], "{c:?}");
        // A new leader goes through the worlds its rivals have.
        let ways = [Way { lead: 0., cost: 1., batch: [16., 1024.] }];
        let c = choose(&ways, &[Offer { way: 0, rival: 3, gap: 0.01, part: part(0.01, 0.2, 0.), held: 5000., cost: 1. }]).unwrap();
        assert!(c.worlds >= 16. && c.rivals == [3]);
    }

    #[test]
    fn a_late_comer_does_not_have_to_catch_up_at_once() {
        // Its first worlds are the best buy there is, all of them a poor one.
        let ways = [Way { lead: 1e6, cost: 1., batch: [16., 4096.] }];
        let offer = |rival, gap| Offer { way: 0, rival, gap, part: part(0.05, 0.3, 0.), held: 0., cost: 1. };
        let c = choose(&ways, &[offer(1, 0.02), offer(2, 0.025), offer(3, 0.4)]).unwrap();
        assert!(c.worlds <= 1024. && c.rivals == [1, 2], "{c:?}");
    }

    #[test]
    fn work_that_pays_only_in_bulk_is_seen() {
        // So noisy that a small batch cannot reach a rival this far behind.
        let ways = [Way { lead: 0., cost: 1., batch: [8., 4096.] }];
        let c = choose(&ways, &[Offer { way: 0, rival: 1, gap: 0.05, part: part(0.03, 0.8, 0.), held: 0., cost: 1. }]).unwrap();
        assert!(c.worlds >= 1024., "{c:?}");
    }

    #[test]
    fn something_is_always_worth_doing() {
        // A rival hopelessly behind, known on a billion worlds.
        let ways = [Way { lead: 1e9, cost: 1., batch: [16., 4096.] }];
        let c = choose(&ways, &[Offer { way: 0, rival: 1, gap: 0.5, part: part(0.01, 0.2, 1e9), held: 1e9, cost: 1. }]).unwrap();
        assert!(c.worth.is_finite() && c.worlds > 1e9);
        assert_eq!(choose(&ways, &[]), None);
    }

    #[test]
    fn work_is_shared_out() {
        let (mut shares, mut got) = (Shares::default(), [0; 3]);
        for _ in 0..80 {
            let aim = shares.next(|_| true);
            got[aim as usize] += 1;
            shares.give(aim, 5.);
        }
        assert_eq!(got, [60, 10, 10]);
        assert_eq!(Shares::default().next(|a| a == Aim::Field), Aim::Field);
    }

    #[test]
    fn a_size_is_learnt_from_the_moves_tried() {
        let seen = |mean: f64, n: usize| (0..n).map(move |i| Seen { mean: if i % 2 == 0 { mean } else { -mean }, noise: 1e-6 });
        assert_eq!(learn(0.01, std::iter::empty()), 0.01);
        assert!((learn(0.01, seen(0.01, 9)) - 0.01).abs() < 1e-4);
        assert!(learn(0.01, seen(0.001, 100)) < 0.004 && learn(0.01, seen(0.05, 100)) == 0.02);
        // What the noise explains teaches nothing.
        assert!(learn(0.01, (0..50).map(|_| Seen { mean: 0.02, noise: 4e-4 })) < 0.01);
    }
}
