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
    use super::{super::Pairs, value};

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
