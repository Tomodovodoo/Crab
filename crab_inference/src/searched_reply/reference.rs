//! Independent FP64 forward and centered finite differences on real queries.
use super::*;

impl Query {
    /// Check the necessary span and cross constraints against every legal bingo
    /// returned by scalar generation on this genuine responder rack.
    pub fn audit_bingos(&self, lex: &Kwg, view: &View) -> Result<usize> {
        use crab_core::{
            lanes::placed_tiles,
            movegen::{Action, generate},
        };
        let bag =
            view.unseen.iter().map(|&n| usize::from(n)).sum::<usize>() - view.opponent_rack_size;
        let mut checked = 0;
        for play in generate(lex, &view.board, &[view.rack], bag) {
            let Action::Place(slots) = play.action else {
                continue;
            };
            if slots[6] == 0 {
                continue;
            }
            let tiles: Vec<_> = placed_tiles(&slots).collect();
            let axis = usize::from(tiles[0].0 / 15 != tiles[1].0 / 15);
            let offset = |q: usize| if axis == 0 { q % 15 } else { q / 15 };
            let mut first = tiles.iter().map(|t| offset(t.0)).min().unwrap();
            let mut last = tiles.iter().map(|t| offset(t.0)).max().unwrap();
            let lane = crab_core::lanes::lane_of(axis, tiles[0].0);
            let square = |i| crab_core::lanes::lane_square(lane, i);
            while first > 0 && view.board[square(first - 1)] != 0 {
                first -= 1;
            }
            while last < 14 && view.board[square(last + 1)] != 0 {
                last += 1;
            }
            let uses_triple = tiles.iter().any(|&(q, _)| premium(q as u8).1 == 3);
            for &(q, byte) in &tiles {
                let mask = self.cells[q][axis + 1];
                if ((mask >> 27) & 15) < (last - first + 1) as u32
                    || (uses_triple && mask >> 31 == 0)
                    || mask & (1 << (byte & 127)) == 0
                {
                    return Err(format!("missing legal bingo span or letter at square {q}"));
                }
            }
            checked += 1;
        }
        Ok(checked)
    }
}
fn linear(input: &[f64], weights: &[f64], width: usize) -> Vec<f64> {
    let mut out = vec![0.; width];
    for (v, row) in input.iter().zip(weights.chunks_exact(width)) {
        if *v != 0. {
            for (dst, w) in out.iter_mut().zip(row) {
                *dst += v * w;
            }
        }
    }
    out
}
fn softmax(z: &[f64]) -> Vec<f64> {
    let m = z.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let mut a: Vec<_> = z.iter().map(|v| (v - m).exp()).collect();
    let sum: f64 = a.iter().sum();
    for p in &mut a {
        *p /= sum;
    }
    a
}
pub(super) fn board_logits(query: &Query, w: &[Vec<f64>], spans: bool) -> Vec<Vec<f64>> {
    let context = query.context.map(f64::from);
    let bias = linear(&context, &w[1], H);
    let mut board = vec![[0.; D + 4]; 225];
    for lane in 0..30 {
        let mut input = [0.; 960];
        let axis = usize::from(lane >= 15);
        for j in 0..15 {
            let q = if axis == 0 {
                lane * 15 + j
            } else {
                j * 15 + lane - 15
            };
            let [packed, across, down] = query.cells[q];
            let x = &mut input[64 * j..64 * (j + 1)];
            let tile = (packed & 127) as usize;
            x[tile] = 1.;
            let mask = [across, down][axis];
            let mut compatible = [0.; 2];
            for t in 0..26 {
                if mask & (2 << t) != 0 {
                    x[27 + t] = 1.;
                    compatible[0] += context[t];
                    compatible[1] += context[27 + t];
                }
            }
            if mask & 0x07fffffe != 0 {
                compatible[0] += context[26];
                compatible[1] += context[53];
            }
            board[q][D + 2 * axis..D + 2 * axis + 2].copy_from_slice(&compatible);
            x[53] = f64::from(packed >> 7 & 1);
            x[54] = f64::from(packed >> (13 + 8 * axis) & 255) / 32.;
            if tile == 0 {
                x[55] = f64::from(packed >> 9 & 3) / 2.;
                x[56] = f64::from(packed >> 11 & 3) / 2.;
            }
            x[57] = (lane % 15) as f64 / 14.;
            x[58] = 1.;
            if spans {
                x[59] = f64::from(packed >> 29 & 1);
                x[60] = f64::from(packed >> (30 + axis) & 1);
                x[61] = f64::from(mask >> 27 & 15) / 15.;
                x[62] = f64::from(mask >> 31);
                x[63] = f64::from((mask & 0x07fffffe).count_ones()) / 26.;
            }
        }
        let mut h = linear(&input, &w[0], H);
        for (x, b) in h.iter_mut().zip(&bias) {
            *x = (*x + b).max(0.);
        }
        for (j, row) in linear(&h, &w[2], 15 * D).chunks_exact(D).enumerate() {
            let q = if axis == 0 {
                lane * 15 + j
            } else {
                j * 15 + lane - 15
            };
            for (dst, v) in board[q].iter_mut().zip(row) {
                *dst += v;
            }
        }
    }
    board
        .iter_mut()
        .map(|x| {
            for a in &mut x[..D] {
                *a = a.max(0.);
            }
            linear(x, &w[3], O)
        })
        .collect()
}
fn reference(ex: &Example, w: &[Vec<f64>], spans: bool) -> ([f64; 3], f64) {
    let z = board_logits(&ex.query, w, spans);
    let heat = softmax(&z.iter().map(|s| s[0]).collect::<Vec<_>>());
    let mut p = [0.; 3];
    for (r, weight) in z.iter().zip(&heat) {
        for j in 0..3 {
            p[j] += weight * r[j + 1];
        }
    }
    for v in &mut p[1..] {
        *v = 1. / (1. + (-*v).exp());
    }
    let ce = |p: f64, t: f64| -t * p.ln() - (1. - t) * (-p).ln_1p();
    let mut loss = 0.5 * (p[0] - f64::from(ex.score) / 64.).powi(2)
        + ce(p[1], f64::from(ex.slots[6] != 0))
        + 0.25 * ce(p[2], f64::from(ex.twice_mp) * 0.5);
    let n = ex.slots.iter().take_while(|&&s| s != 0).count();
    for &s in &ex.slots[..n] {
        let q = (s >> 6) as usize - 1;
        let prob = softmax(&z[q][4..30]);
        loss -= (heat[q].ln() + 0.25 * prob[(s & 31) as usize].ln()) / n as f64;
    }
    p[0] *= 64.;
    (p, loss)
}
impl Model {
    pub fn audit(&mut self, batch: [&Example; 2]) -> Result<()> {
        let mut weights = self
            .w
            .iter()
            .map(|w| {
                self.stream
                    .clone_dtoh(w)
                    .map(|v| v.into_iter().map(f64::from).collect::<Vec<_>>())
                    .map_err(err)
            })
            .collect::<Result<Vec<_>>>()?;
        for ex in batch {
            let actual = self.predict(&[&ex.query])?[0];
            let (pred, _) = reference(ex, &weights, self.bingo_spans);
            for (a, b) in actual.into_iter().zip(pred) {
                if (f64::from(a) - b).abs() > 2e-4 * (1. + b.abs()) {
                    return Err(format!("forward mismatch {a} and {b}"));
                }
            }
        }
        let spans = self.bingo_spans;
        let objective = |weights: &[Vec<f64>]| {
            let [(a, al), (b, bl)] = batch.map(|ex| reference(ex, weights, spans));
            let delta =
                a[2] - b[2] - (f64::from(batch[0].twice_mp) - f64::from(batch[1].twice_mp)) / 2.;
            (al + bl) / 2. + 0.5 * delta * delta
        };
        let mut grads = Vec::new();
        self.step_batch(&batch, Some(&mut grads), true)?;
        let mut probes = Vec::new();
        for (i, g) in grads.iter().enumerate() {
            // Check each output loss separately. Picking only the largest
            // derivative in the matrix would usually test the score head.
            let groups: &[(usize, usize)] = if i == 3 {
                &[(0, 1), (1, 2), (2, 3), (3, 4), (4, 30)]
            } else {
                &[(0, O)]
            };
            for &(start, end) in groups {
                let (j, _) = g
                    .iter()
                    .enumerate()
                    .filter(|(k, _)| (start..end).contains(&(k % O)))
                    .max_by(|a, b| a.1.abs().total_cmp(&b.1.abs()))
                    .unwrap();
                probes.push((i, j));
            }
        }
        for (i, j) in probes {
            let analytic = grads[i][j];
            let old = weights[i][j];
            let eps = 1e-6;
            weights[i][j] = old + eps;
            let plus = objective(&weights);
            weights[i][j] = old - eps;
            let minus = objective(&weights);
            weights[i][j] = old;
            let numerical = (plus - minus) / (2. * eps);
            if !numerical.is_finite()
                || !analytic.is_finite()
                || analytic.abs() < 1e-8
                || (f64::from(analytic) - numerical).abs() > 3e-4 * (1. + numerical.abs())
            {
                return Err(format!(
                    "gradient mismatch matrix {i} index {j}, CUDA {analytic}, FP64 {numerical}"
                ));
            }
            println!("matrix {i} index {j} CUDA {analytic:.8} FP64 {numerical:.8}");
        }
        Ok(())
    }
}
