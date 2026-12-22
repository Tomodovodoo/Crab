//! From the average equity of every whole rack to the value of every leave.
use super::{Tally, UNIT, ranks::Ranks};
use crate::{Rack, referee::DISTRIBUTION};
use rayon::prelude::*;
use std::sync::atomic::Ordering::Relaxed;

/// Tries at which a rack's own average counts for half of what it would in
/// full. It keeps a rack seen once from speaking for a whole leave.
const HALF: f64 = 2.;

/// A weighted mean on its way: weighted sum, weight, variance of the sum.
#[derive(Clone, Copy, Default)]
struct Sum {
    total: f64,
    weight: f64,
    noise: f64,
}

/// Values by number of tiles (0 to 6) and rank.
pub(super) fn solve(ranks: &Ranks, tally: &Tally) -> [Vec<f32>; 7] {
    let racks: Vec<(f64, f64)> = tally.tried.iter().zip(&tally.sums)
        .map(|(n, sum)| (f64::from(n.load(Relaxed)), sum.load(Relaxed) as f64 / f64::from(UNIT)))
        .collect();
    // The spread of one try around its rack's average.
    let (mut tries, mut seen, mut between) = (0., 0., 0.);
    for &(n, sum) in &racks {
        if n > 0. {
            tries += n;
            seen += 1.;
            between += sum * sum / n;
        }
    }
    let spread = ((tally.squares.load(Relaxed) as f64 - between) / (tries - seen).max(1.)).max(1.);

    let mut longer: Vec<Sum> = racks.into_iter()
        .map(|(n, sum)| if n == 0. { Sum::default() } else {
            let weight = n / (n + HALF);
            Sum { total: weight * sum / n, weight, noise: weight * weight * spread / n }
        })
        .collect();
    // A leave is worth the mean of what drawing one more tile makes of it.
    let lists: [Vec<Rack>; 7] = std::array::from_fn(|size| ranks.all(size));
    let mut measured: [Vec<Sum>; 7] = Default::default();
    for size in (0..7).rev() {
        let left: f64 = (100 - size) as f64;
        let now: Vec<Sum> = lists[size].par_iter().map(|leave| {
            let mut sum = Sum::default();
            let mut more = *leave;
            for t in 0..27 {
                if leave[t] < DISTRIBUTION[t] {
                    let chance = f64::from(DISTRIBUTION[t] - leave[t]) / left;
                    more[t] += 1;
                    let x = longer[ranks.of(&more, size + 1)];
                    more[t] -= 1;
                    sum.total += chance * x.total;
                    sum.weight += chance * x.weight;
                    // The draws still to come can come in any order, and each
                    // order leads to the same racks.
                    sum.noise += (7 - size) as f64 * chance * chance * x.noise;
                }
            }
            sum
        }).collect();
        longer.clone_from(&now);
        measured[size] = now;
    }
    let average = measured[0][0].total / measured[0][0].weight;

    // From short to long, each leave is weighed against what the leaves inside
    // it make one expect. `means[j]` is the mean value of its parts with j
    // tiles fewer.
    let mut parts: Vec<[f64; 7]> = vec![[0.; 7]];
    let mut values: [Vec<f32>; 7] = Default::default();
    values[0] = vec![0.];
    for size in 1..7 {
        let mut rows: Vec<[f64; 7]> = lists[size].par_iter().map(|leave| {
            let mut row = [0.; 7];
            let mut less = *leave;
            for t in 0..27 {
                if leave[t] > 0 {
                    less[t] -= 1;
                    let part = &parts[ranks.of(&less, size - 1)];
                    less[t] += 1;
                    for j in 1..size {
                        row[j] += part[j - 1] * f64::from(leave[t]) / size as f64;
                    }
                }
            }
            row
        }).collect();
        let raw: Vec<(f64, f64)> = measured[size].iter()
            .map(|m| if m.weight > 0. { (m.total / m.weight - average, m.noise / (m.weight * m.weight)) } else { (0., f64::INFINITY) })
            .collect();
        let (line, misfit) = fit(&rows, &raw, size);
        rows.par_iter_mut().zip(&raw).for_each(|(row, &(value, noise))| {
            let expected = predict(&line, row, size);
            let trust = if noise.is_finite() { misfit / (misfit + noise) } else { 0. };
            row[0] = expected + trust * (value - expected);
        });
        values[size] = rows.iter().map(|r| r[0] as f32).collect();
        parts = rows;
    }
    values
}

/// `row[0]` is the leave's own value and no part of the prediction.
fn predict(line: &[f64; 7], row: &[f64; 7], size: usize) -> f64 {
    line[0] + (1..size).map(|j| line[j] * row[j]).sum::<f64>()
}

/// Least squares of the measured values on the parts' means, and the variance
/// of the true values around it.
fn fit(rows: &[[f64; 7]], raw: &[(f64, f64)], size: usize) -> ([f64; 7], f64) {
    let mut line = [0.; 7];
    if size == 1 {
        // Nothing to borrow from: a single tile is always measured well.
        return (line, f64::MAX);
    }
    let mut misfit = 1.;
    for _ in 0..4 {
        let mut normal = [[0f64; 8]; 7];
        for (row, &(value, noise)) in rows.iter().zip(raw) {
            let w = 1. / (misfit + noise);
            let mut x = *row;
            x[0] = 1.;
            for i in 0..size {
                for j in 0..size {
                    normal[i][j] += w * x[i] * x[j];
                }
                normal[i][7] += w * x[i] * value;
            }
        }
        for i in 0..size {
            normal[i][i] *= 1. + 1e-9;
        }
        for i in 0..size {
            let pivot = (i..size).max_by(|&a, &b| normal[a][i].abs().total_cmp(&normal[b][i].abs())).expect("a row");
            normal.swap(i, pivot);
            for k in 0..size {
                if k != i {
                    let f = normal[k][i] / normal[i][i];
                    for j in i..8 {
                        normal[k][j] -= f * normal[i][j];
                    }
                }
            }
        }
        for i in 0..size {
            line[i] = normal[i][7] / normal[i][i];
        }
        let (mut sum, mut weight) = (0., 0.);
        for (row, &(value, noise)) in rows.iter().zip(raw) {
            if noise.is_finite() {
                let w = 1. / (misfit + noise);
                let off = value - predict(&line, row, size);
                sum += w * (off * off - noise);
                weight += w;
            }
        }
        misfit = (sum / f64::max(weight, 1e-12)).max(1e-3);
    }
    (line, misfit)
}
