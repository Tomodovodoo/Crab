use crate::{Rack, tuned};

mod first_empty;
pub use first_empty::first_empty;

const BAGS: usize = 87;

/// One fitted curve's weights by tiles in the bag, linear between its knots.
const fn by_bag<const F: usize, const K: usize>(knots: &[usize; K], weights: &[[f64; K]; F]) -> [[f64; F]; BAGS] {
    let mut table = [[0.; F]; BAGS];
    let mut bag = 0;
    while bag < BAGS {
        let mut hi = 1;
        while hi + 1 < K && knots[hi] < bag {
            hi += 1;
        }
        let (low, high) = (knots[hi - 1], knots[hi]);
        let at = if bag < low { low } else { bag };
        let w = (at - low) as f64 / (high - low) as f64;
        let mut f = 0;
        while f < F {
            table[bag][f] = (1. - w) * weights[f][hi - 1] + w * weights[f][hi];
            f += 1;
        }
        bag += 1;
    }
    table
}

const ROLLOUT_END: [[f64; tuned::rollout_end::WEIGHTS.len()]; BAGS] =
    by_bag(&tuned::rollout_end::KNOTS, &tuned::rollout_end::WEIGHTS);
const STATIC_WIN: [[f64; tuned::static_win::WEIGHTS.len()]; BAGS] =
    by_bag(&tuned::static_win::KNOTS, &tuned::static_win::WEIGHTS);

/// Seat 0's match points from the odds of the side to move.
fn seat_zero(features: &[f64], weights: &[f64], next_seat: usize) -> f64 {
    let odds: f64 = features.iter().zip(weights).map(|(x, w)| x * w).sum();
    let mover = 1. / (1. + (-odds).exp());
    if next_seat == 0 { mover } else { 1. - mover }
}

/// A lead beyond 200 points adds nothing to the curves' bend.
fn bend(lead: f64) -> f64 {
    lead.clamp(-4., 4.).powi(3) / 10.
}

/// Match points for the root when a static rollout stops with tiles in the
/// bag, fitted to who won recorded games (`tools/tune.py`). `spread` is
/// the root's lead on the scoreboard. `kept` holds what each seat kept from
/// its last move, before the refill, and `leaves` what that is worth.
/// `blanks` counts those neither kept nor on the board: they went to a refill
/// or are still in the bag, and a lead is worth less for each.
///
/// `value` below is older and rougher. CrabNet was trained on top of it, so
/// its inputs and its control variate use that one. Where the two engines'
/// judgements are mixed (`cutoff::judges`), this is the CPU's.
pub fn rollout_end(spread: i32, bag: usize, next_seat: usize, kept: &[Rack; 2], leaves: [f32; 2], blanks: u8) -> f64 {
    debug_assert!(bag > 0);
    let (me, last) = (next_seat, 1 - next_seat);
    let lead = f64::from(if me == 0 { spread } else { -spread }) / 50.;
    let tile = |seat: usize, t: usize| f64::from(kept[seat][t]);
    let tiles = |seat: usize| super::count(&kept[seat]) as f64;
    let features: [f64; tuned::rollout_end::WEIGHTS.len()] = [
        1.,
        lead,
        f64::from(leaves[me]) / 50.,
        -f64::from(leaves[last]) / 50.,
        tile(me, 26),
        -tile(last, 26),
        tile(me, 18),
        -tile(last, 18),
        tile(me, 16),
        -tile(last, 16),
        tiles(me) / 7.,
        -tiles(last) / 7.,
        bend(lead),
        lead * f64::from(blanks) / 2.,
        f64::from(blanks) * (tiles(last) - tiles(me)) / 7.,
    ];
    seat_zero(&features, &ROLLOUT_END[bag.min(BAGS - 1)], me)
}

/// Match points for seat 0 after a move nobody has searched: `margin` is its
/// lead before the move plus the move's static equity, `bag` the tiles in the
/// bag before it. Fitted to the same games as `rollout_end`, which knows both
/// leaves and is the one to use where a rollout stops. A settled game and an
/// empty bag read as in `value`.
pub fn win(margin: f64, bag: usize, next_seat: usize, terminal: bool) -> f64 {
    if terminal || bag == 0 {
        return value(margin, bag, next_seat, terminal);
    }
    let lead = (if next_seat == 0 { margin } else { -margin }) / 50.;
    seat_zero(&[1., lead, bend(lead)], &STATIC_WIN[bag.min(BAGS - 1)], next_seat)
}

// TRAIN_MODEL from 1748298, fitted at a four-ply cutoff with the root seat to move.
const TRAIN_MODEL: [[f64; 2]; 4] = [
    [1.5994021202865825, 3.673928706223007],
    [0.788770717934425, 2.2500553937894137],
    [0.6347870747365041, 1.6224818278606388],
    [0.4614565490446607, 1.1199815378138498],
];

pub fn value(root_margin: f64, bag: usize, next_seat: usize, terminal: bool) -> f64 {
    if terminal {
        return if root_margin > 0.0 {
            1.0
        } else if root_margin < 0.0 {
            0.0
        } else {
            0.5
        };
    }
    let [bias, slope] = coefficients(bag, next_seat);
    1.0 / (1.0 + (-(bias + slope * root_margin / 50.0)).exp())
}

/// Signed mover intercept and slope of the native logistic calibration.
pub fn coefficients(bag: usize, next_seat: usize) -> [f64; 2] {
    let phase = match bag {
        0 => 0,
        1..=7 => 1,
        8..=30 => 2,
        _ => 3,
    };
    let [bias, slope] = TRAIN_MODEL[phase];
    [if next_seat == 0 { bias } else { -bias }, slope]
}

/// Four-ply fit to settled common-world outcomes. All features and odds
/// below are from the next mover's perspective. Racks belong to the sampled
/// rollout world, never to a private observation from the referee.
pub fn state_features(
    mover_margin: f64,
    bag: usize,
    me: &crate::Rack,
    them: &crate::Rack,
    board: &[u8; 225],
) -> [f64; 20] {
    const KNOTS: [usize; 6] = [0, 3, 9, 24, 50, 86];
    let bag = bag.min(86);
    let right = KNOTS.partition_point(|&point| point < bag).max(1);
    let left = right - 1;
    let w = (bag - KNOTS[left]) as f64 / (KNOTS[right] - KNOTS[left]) as f64;
    let scale = 12. / (12. + bag as f64);
    let blanks = f64::from(me[26]) - f64::from(them[26]);
    let esses = f64::from(me[18]) - f64::from(them[18]);
    let open = board
        .iter()
        .enumerate()
        .filter(|&(i, &c)| {
            c == 0
                && (i >= 15 && board[i - 15] != 0
                    || i < 210 && board[i + 15] != 0
                    || i % 15 > 0 && board[i - 1] != 0
                    || i % 15 < 14 && board[i + 1] != 0)
        })
        .count();
    let openness = (open as f64 - 55.) / 25.;
    let x = mover_margin / 50.;
    let mut features = [0.; 20];
    features[left] = 1. - w;
    features[right] = w;
    features[6 + left] = x * (1. - w);
    features[6 + right] = x * w;
    features[12..].copy_from_slice(&[
        blanks,
        esses,
        blanks * scale,
        esses * scale,
        openness,
        openness * x,
        (super::count(me) as f64 - 7.) * scale,
        (super::count(them) as f64 - 7.) * scale,
    ]);
    features
}

pub fn state_value(
    root_margin: f64,
    bag: usize,
    next: usize,
    racks: &[crate::Rack; 2],
    board: &[u8; 225],
) -> f64 {
    const WEIGHTS: [f64; 20] = [
        1.47920138,
        0.60534856,
        0.60065957,
        0.48726467,
        0.51710975,
        0.66623372,
        3.50685743,
        2.15839801,
        1.87945698,
        1.36784697,
        1.15617214,
        0.96101703,
        0.31953887,
        0.10787955,
        0.63365307,
        0.19372430,
        0.21153541,
        0.15449991,
        0.21289961,
        -0.05774170,
    ];
    let sign = if next == 0 { 1. } else { -1. };
    let x = state_features(
        sign * root_margin,
        bag,
        &racks[next],
        &racks[1 - next],
        board,
    );
    let odds = x.iter().zip(WEIGHTS).map(|(a, b)| a * b).sum::<f64>();
    1. / (1. + (-sign * odds).exp())
}

#[cfg(test)]
mod tests {
    use super::{super::Pairs, BAGS, rollout_end, value, win};

    /// The seats are interchangeable, a bigger lead never hurts, and neither
    /// does a better leave, at every bag. A refit must keep all three.
    #[test]
    fn the_fitted_curves_are_fair_between_the_seats_and_rise_with_the_lead() {
        let mut held = [[0u8; 27]; 2];
        (held[0][26], held[0][18], held[1][0], held[1][16]) = (1, 1, 2, 1);
        let swapped = [held[1], held[0]];
        for bag in 1..BAGS + 3 {
            for (next, blanks) in (0..2).flat_map(|next| [(next, 0), (next, 1), (next, 2)]) {
                let (mut before, mut plain) = (0., 0.);
                for spread in (-300..=300).step_by(5) {
                    let mp = rollout_end(spread, bag, next, &held, [12., -3.], blanks);
                    let mirror = rollout_end(-spread, bag, 1 - next, &swapped, [-3., 12.], blanks);
                    assert!((mp + mirror - 1.).abs() < 1e-12);
                    assert!(mp > before && mp < 1.);
                    before = mp;
                    let known = win(f64::from(spread), bag, next, false);
                    assert!((known + win(f64::from(-spread), bag, 1 - next, false) - 1.).abs() < 1e-12);
                    assert!(known > plain && known < 1.);
                    plain = known;
                    assert!(rollout_end(spread, bag, next, &held, [13., -3.], blanks) > mp);
                    assert!(rollout_end(spread, bag, next, &held, [12., -2.], blanks) < mp);
                }
                // Level, with nothing kept, moving is worth something.
                assert!(rollout_end(0, bag, 0, &[[0; 27]; 2], [0.; 2], 2) > 0.5 && win(0., bag, 0, false) > 0.5);
            }
        }
        // The tool's own arithmetic on these racks.
        for (bag, spread, blanks, end, known) in crate::tuned::EXAMPLES {
            assert!((rollout_end(spread, bag, 1, &held, [12., -3.], blanks) - end).abs() < 1e-9, "bag {bag}");
            assert!((win(f64::from(spread), bag, 1, false) - known).abs() < 1e-9, "bag {bag}");
        }
        assert_eq!(win(12., 0, 1, false), value(12., 0, 1, false));
        assert_eq!((win(1., 30, 0, true), win(0., 30, 0, true)), (1., 0.5));
    }

    #[test]
    fn identical_worlds_eliminate_opposite_moves_under_the_two_objectives() {
        // One 300-point win and three 20-point losses versus four 1-point wins.
        for match_points in [false, true] {
            let mut pairs = Pairs {
                k: 3,
                moments: vec![(0, 0., 0.); 9],
            };
            for margin in [300., -20., -20., -20.].into_iter().cycle().take(512) {
                let metric = |m| {
                    if match_points {
                        value(m, 0, 1, true)
                    } else {
                        m
                    }
                };
                pairs.add(&[Some(metric(margin)), Some(metric(1.)), None]);
            }
            let lead = usize::from(match_points);
            assert!(pairs.separated(lead, 1 - lead, 4, match_points));
            assert!(!pairs.separated(1 - lead, lead, 4, match_points));
            assert!(!pairs.separated(lead, 2, 4, match_points));
            pairs.add(&[None, Some(1.), Some(1.)]);
            assert_eq!(pairs.gap(1, 2).0, 1);
        }
        assert_eq!(value(0.0, 0, 1, true), 0.5);
        assert!((value(15.0, 18, 1, false) + value(-15.0, 18, 0, false) - 1.0).abs() < 1e-12);
    }
}
