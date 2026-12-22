use super::*;
use crate::{Rack, referee::{DISTRIBUTION, VALUES}};

/// Racks that score the points on their tiles make a leave worth its own
/// points and the average of what is drawn to it.
#[test]
fn leaves_follow_from_racks() {
    let ranks = Ranks::new();
    let tally = Tally::new(&ranks);
    let points = |tiles: &Rack| tiles.iter().zip(VALUES).map(|(&n, v)| f64::from(n) * f64::from(v)).sum::<f64>();
    let mut squares = 0.;
    for (rank, rack) in ranks.all(7).iter().enumerate() {
        assert_eq!(ranks.of(rack, 7), rank);
        tally.tried[rank].store(4, Relaxed);
        tally.sums[rank].store((4. * points(rack) * f64::from(UNIT)) as i64, Relaxed);
        squares += 4. * points(rack) * points(rack);
    }
    tally.squares.store(squares as u64, Relaxed);
    let values = solve::solve(&ranks, &tally);
    let all = points(&DISTRIBUTION);
    for size in 1..7 {
        for (leave, value) in ranks.all(size).iter().zip(&values[size]) {
            let held = points(leave);
            let expected = held + (all - held) * (7 - size) as f64 / (100 - size) as f64 - all * 0.07;
            assert!((f64::from(*value) - expected).abs() < 0.02, "{leave:?} {value} {expected}");
        }
    }
}
