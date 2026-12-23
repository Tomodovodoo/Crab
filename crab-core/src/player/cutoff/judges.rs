//! One value for a move from two judges: the net at the end of its rollouts,
//! and crab-deep-v2's curve at the end of the CPU's.
//!
//! The two are wrong in part about different moves. On close moves of 128
//! recorded roots their gaps, noise removed, differ by 0.64 match points in
//! 100 games at bags 31 and up and by 0.98 at 15 to 30 (RMS). So a mix is
//! nearer the truth than either alone.

/// The net's share once neither judge has noise left.
///
/// As a judge of one and the same position the net carries nearly all the
/// weight: 1.0 (SE 0.2) at bags 15 and up against the curve, on 32,000
/// positions of played games. That is not the whole of it. The CPU's rollouts
/// play six moves out and the net's four, and at 15 to 30 the two moves more
/// change the gap of close moves by 0.63 in 100 games, at 31 and up by
/// nothing. And where the two chose differently at 15 to 30, the CPU's move
/// did better in 93 positions played to the end. So the net has half there,
/// and more with a fuller bag. Below 15 both play the same six moves and only
/// the net's judgement tells them apart.
pub fn net_share(bag: usize) -> f64 {
    if bag < 15 {
        return 0.8;
    }
    0.5 + 0.2 * ((bag as f64 - 22.) / 16.).clamp(0., 1.)
}

/// The curve's share where both judge the same rollout end, by the tiles in
/// the bag there: what is left of the net's weight on the same positions, 0.65
/// (0.12) at 8 to 14 tiles, 0.75 (0.10) at 4 to 7 and 0.85 (0.07) at 1 to 3.
/// Where the bag has just run out the curve is one of its own
/// (`match_expectation::first_empty`), and good: on the first empty bag of
/// 1,208 match games its best share is 0.58 (0.08). The squared error against
/// the result is 0.0457 for the net, 0.0421 for the curve and 0.0383 for half
/// of each.
pub(super) fn curve_share(bag: usize) -> f64 {
    match bag {
        0 => 0.5,
        1..=3 => 0.15,
        4..=7 => 0.25,
        _ => 0.35,
    }
}

/// What crab-deep-v2 makes of a rollout end that the net judges as well.
#[derive(Clone, Copy)]
pub(super) struct Seen {
    /// The root player's match points by the curve, and its share.
    pub own: f64,
    pub share: f64,
    /// The root player made the last move. The net speaks for whoever did.
    pub ours: bool,
}

impl Seen {
    /// The root player's match points by both.
    pub fn with(self, net: f64) -> f64 {
        let net = if self.ours { net } else { 1. - net };
        net + self.share * (self.own - net)
    }
}

/// Worlds after which a judge's sampling noise in the gap of two close moves
/// equals its own distance from the truth. Measured on the same roots, for the
/// net with its native control 348 and 205 (bags 31+ and 15 to 30), for the
/// CPU 1,998 and 930.
const NET_WORLDS: f64 = 300.;
pub(super) const CPU_WORLDS: f64 = 1500.;

/// The squared error of the net after `worlds` effective worlds, one being
/// what is left of it without noise. Infinite before the first.
pub fn net_error(worlds: f64) -> f64 {
    1. + NET_WORLDS / worlds
}

/// The same for the CPU's six-ply rollouts.
pub fn cpu_error(worlds: f64) -> f64 {
    1. + CPU_WORLDS / worlds
}

/// The same once the CPU has played its last moves on in better worlds
/// (`player::finalists`), which have left `open` of the variance that six
/// plies leave in a gap. They count for twice six-ply worlds at most: what
/// they add are longer lines, most of them with static replies, and the net
/// knows other things.
pub(super) fn deeper_error(open: f64) -> f64 {
    open.clamp(0.5, 1.)
}

/// The net's part of a move's value: each judge counts by its share and by
/// the inverse of its squared error.
pub fn net_part(bag: usize, net: f64, cpu: f64) -> f64 {
    let share = net_share(bag);
    let (a, b) = (share / net, (1. - share) / cpu);
    if a + b > 0. { a / (a + b) } else { share }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_judge_counts_by_its_share_and_its_worlds() {
        for bag in 15..=86 {
            let s = net_share(bag);
            assert!((0.5..=0.7).contains(&s) && (s - net_share(bag + 1)).abs() < 0.02, "bag {bag}: {s}");
            // One judge alone decides alone. Both without noise have their shares.
            let part = |net, cpu| net_part(bag, net_error(net), cpu_error(cpu));
            assert_eq!((part(8., 0.), part(0., 192.)), (1., 0.));
            assert!((part(1e9, 1e9) - s).abs() < 1e-5);
            // Better worlds count for more, up to a limit.
            let deep = [1., 0.7, 0.5, 0.1].map(|open| net_part(bag, 1., deeper_error(open)));
            assert!((deep[0] - s).abs() < 1e-9 && deep[1] < deep[0] && deep[2] < deep[1] && deep[3] == deep[2] && deep[3] > 0.3, "{deep:?}");
        }
        // The first waves of a turn count for little against the screen, and
        // for more with every world.
        let parts = [4., 40., 400., 4000.].map(|n| net_part(22, net_error(n), cpu_error(1000.)));
        assert!(parts[0] < 0.05 && parts.is_sorted() && parts[3] > 0.6, "{parts:?}");
    }
}
