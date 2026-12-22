use super::{INPUT, OUTPUT, Observation};
fn linear(x: &[f64], k: usize, w: &[f64]) -> Vec<f64> {
    let c = w.len() / k;
    let mut out = vec![0.; x.len() / k * c];
    for (row, y) in x.chunks_exact(k).zip(out.chunks_exact_mut(c)) {
        for (&v, weights) in row.iter().zip(w.chunks_exact(c)) {
            for (o, &a) in y.iter_mut().zip(weights) {
                *o += v * a;
            }
        }
    }
    out
}
fn norm(x: &[f64], scale: &[f64]) -> Vec<f64> {
    x.chunks_exact(scale.len())
        .flat_map(|r| {
            let k = (r.iter().map(|v| v * v).sum::<f64>() / r.len() as f64 + 1e-5).sqrt();
            r.iter().zip(scale).map(move |(v, g)| v * g / k)
        })
        .collect()
}
#[cfg(test)]
pub(super) fn forward(obs: &Observation, h: usize, blocks: usize, w: &[Vec<f64>]) -> Vec<f64> {
    forward_features(obs, h, blocks, w, false)
}
pub(super) fn forward_features(
    obs: &Observation,
    h: usize,
    blocks: usize,
    w: &[Vec<f64>],
    trajectory_patch: bool,
) -> Vec<f64> {
    forward_with_spatial(obs, h, blocks, w, trajectory_patch).0
}
pub(super) fn forward_with_spatial(
    obs: &Observation,
    h: usize,
    blocks: usize,
    w: &[Vec<f64>],
    trajectory_patch: bool,
) -> (Vec<f64>, Vec<f64>) {
    let searched = w.len() == 5 + 8 * blocks;
    let conditioned = searched || w.len() == 5 + 7 * blocks;
    let hot = conditioned || w.len() == 3 + 7 * blocks;
    let patch = w[0].len() == 9 * INPUT * h;
    let mut obs = obs.clone();
    if patch && !trajectory_patch {
        if obs.context[92] == 0. {
            obs.context[90] -= (obs.context[83] - obs.context[84]) * 6.25;
        }
        obs.context[83] = 0.;
        obs.context[84] = 0.;
    }
    let side: usize = if patch { 5 } else { 15 };
    let mut raw = vec![0.; 225 * INPUT];
    for (q, (cell, row)) in obs.cells.iter().zip(raw.chunks_mut(INPUT)).enumerate() {
        let p = cell[0];
        let tile = (p & 127) as usize;
        row[tile] = 1.;
        row[27] = ((p >> 7) & 1) as f64;
        row[28] = ((p >> 8) & 1) as f64;
        if tile == 0 {
            row[29] = ((p >> 9) & 3) as f64 / 2.;
            row[30] = ((p >> 11) & 3) as f64 / 2.;
        }
        for axis in 0..2 {
            for c in 0..26 {
                row[31 + 26 * axis + c] = ((cell[1 + axis] >> (1 + c)) & 1) as f64;
            }
        }
        row[83] = ((p >> 13) & 255) as f64 / 32.;
        row[84] = ((p >> 21) & 255) as f64 / 32.;
        row[85] = (q / 15) as f64 / 7. - 1.;
        row[86] = (q % 15) as f64 / 7. - 1.;
        row[87] = 1.;
        if searched || trajectory_patch {
            for (i, value) in row[88..192].iter_mut().enumerate() {
                let letter = i % 26;
                let allowed = cell[1 + i / 26 % 2] >> (1 + letter) & 1;
                let other = if obs.context[127] == 1. { 96 } else { 27 };
                *value = f64::from(allowed)
                    * f64::from(obs.context[usize::from(i >= 52) * other + letter]);
            }
            for f in 0..8 {
                let vertical = f / 2 % 2 == 1;
                let pos = if vertical { q / 15 } else { q % 15 };
                let step: i32 = if f % 2 == 1 { 1 } else { -1 };
                let mut dest = pos as i32 + step;
                let mut count = 0;
                while (0..15).contains(&dest) {
                    let j = if vertical {
                        dest as usize * 15 + q % 15
                    } else {
                        q / 15 * 15 + dest as usize
                    };
                    if (obs.cells[j][0] & 127 != 0) != (f < 4) {
                        break;
                    }
                    count += 1;
                    dest += step;
                }
                row[192 + f] = f64::from(count) / 14.;
            }
            for a in 0..2 {
                let mask = cell[a + 1];
                for seat in 0..2 {
                    row[200 + seat * 2 + a] = if mask == 0 {
                        0.
                    } else {
                        let other = if obs.context[127] == 1. { 96 } else { 27 };
                        f64::from(obs.context[26 + seat * other])
                    };
                }
                row[204 + a] = f64::from(mask.count_ones()) / 26.;
                row[206 + a] = f64::from(mask != 0 && mask != 0x07ff_fffe);
            }
            for (a, b) in row[208..].iter_mut().zip(&obs.context[80..96]) {
                *a = f64::from(*b);
            }
        } else if hot && tile == 0 {
            for seat in 0..2 {
                for axis in 0..2 {
                    let k = 88 + seat * 4 + axis * 2;
                    let mask = cell[axis + 1] >> 1;
                    let hidden = conditioned && seat == 1 && obs.context[92] == 1.;
                    let start = if hidden { 27 } else { seat * 96 };
                    let held = 7. * f64::from(obs.context[82]);
                    let scale = if hidden {
                        2. * held / (86. * f64::from(obs.context[81]) + held).max(1.)
                    } else {
                        1.
                    };
                    let points = [
                        1, 3, 3, 2, 1, 4, 2, 4, 1, 8, 5, 1, 3, 1, 1, 3, 10, 1, 1, 1, 1, 4, 4, 8, 4,
                        10,
                    ];
                    for t in 0..26 {
                        if mask & (1 << t) != 0 {
                            let multiplier = if conditioned {
                                points[t] as f64
                                    * f64::from(1 + ((p >> 9) & 3))
                                    * f64::from(1 + ((p >> 11) & 3))
                                    * 0.25
                            } else {
                                1.
                            };
                            row[k] += f64::from(obs.context[start + t]) * scale * multiplier;
                        }
                    }
                    if mask != 0 {
                        row[k + 1] = f64::from(obs.context[start + 26]) * scale;
                    }
                }
            }
        }
        if !searched && !trajectory_patch {
            for (v, c) in row[96..].iter_mut().zip(obs.context) {
                *v = c.into();
            }
        }
    }
    let input_width = w[0].len() / h;
    if patch {
        let cells = raw.clone();
        for q in 0..225 {
            let slot = (q / 45 * 5 + (q % 15) / 3) * 9 + (q / 15 % 3) * 3 + q % 3;
            raw[slot * INPUT..(slot + 1) * INPUT]
                .copy_from_slice(&cells[q * INPUT..(q + 1) * INPUT]);
        }
    }
    let mut x = linear(&raw, input_width, &w[0]);
    let scale = (2. * blocks as f64).sqrt().recip();
    for l in 0..blocks {
        if searched {
            let film = linear(&obs.context.map(f64::from), 128, &w[1 + 7 * blocks + l]);
            for (idx, v) in x.iter_mut().enumerate() {
                let c = idx % h;
                *v = *v * (1. + 0.25 * film[c].tanh()) + 0.25 * film[h + c];
            }
        } else if hot && (!conditioned || patch) {
            for (i, v) in x.iter_mut().enumerate() {
                *v += 0.25 * f64::from(obs.context[(i % h + l * 37) % 128]);
            }
        }
        let p = &w[1 + l * 7..];
        let qkv = linear(&norm(&x, &p[0]), h, &p[1]);
        let mut y = vec![0.; x.len()];
        for sq in 0usize..side * side {
            for head in 0..h / 32 {
                let col = (head + l) % 2 == 1;
                let pos = if col { sq / side } else { sq % side };
                let mut mix = vec![];
                let reach = if searched { 14 } else { 7 };
                for dest in pos.saturating_sub(reach)..=(pos + reach).min(side - 1) {
                    let other = if col {
                        dest * side + sq % side
                    } else {
                        sq / side * side + dest
                    };
                    let logit = (0..32)
                        .map(|c| {
                            qkv[sq * 3 * h + head * 32 + c] * qkv[other * 3 * h + h + head * 32 + c]
                        })
                        .sum::<f64>()
                        / 32f64.sqrt()
                        + p[2][head * (2 * reach + 1) + dest + reach - pos];
                    mix.push((other, logit.exp()));
                }
                let den = mix.iter().map(|a| a.1).sum::<f64>();
                for (other, weight) in mix {
                    for c in head * 32..head * 32 + 32 {
                        y[sq * h + c] += weight / den * qkv[other * 3 * h + 2 * h + c];
                    }
                }
            }
        }
        for (a, b) in x.iter_mut().zip(linear(&y, h, &p[3])) {
            *a += scale * b;
        }
        let up = linear(&norm(&x, &p[4]), h, &p[5]);
        let mut gate = vec![];
        for row in up.chunks_exact(10 * h) {
            for i in 0..5 * h {
                gate.push(row[i] / (1. + (-row[i]).exp()) * row[5 * h + i]);
            }
        }
        for (a, b) in x.iter_mut().zip(linear(&gate, 5 * h, &p[6])) {
            *a += scale * b;
        }
    }
    if conditioned {
        x = linear(&x, h, &w[w.len() - 4]);
    }
    let width = x.len() / (side * side);
    let pool: Vec<_> = (0..h)
        .map(|i| x[i..].iter().step_by(h).sum::<f64>() / (side * side) as f64)
        .collect();
    let pool = if hot {
        let v: Vec<_> = (0..h)
            .map(|c| {
                let head = if width == h { c / 32 * 32 } else { h + c / 32 };
                let den = x[head..]
                    .iter()
                    .step_by(width)
                    .map(|v| v.exp())
                    .sum::<f64>();
                (0..side * side)
                    .map(|q| x[q * width + head].exp() * x[q * width + c] / den)
                    .sum()
            })
            .collect();
        let mut u = linear(&v, h, &w[w.len() - 2]);
        if conditioned {
            let ctx = obs.context.map(f64::from);
            for (v, s) in u.iter_mut().zip(linear(&ctx, 128, &w[w.len() - 3])) {
                *v += s;
            }
        }
        (0..h)
            .map(|i| u[i] / (1. + (-u[i]).exp()) * u[i + h])
            .collect()
    } else {
        pool
    };
    let y = linear(&pool, h, w.last().unwrap());
    assert_eq!(y.len(), OUTPUT);
    let maps = if searched && width > h + h / 32 {
        x.chunks_exact(width)
            .flat_map(|r| r[width - 4..].iter().copied())
            .collect()
    } else {
        vec![]
    };
    (y, maps)
}

pub(super) fn trajectory_loss(z: &[f64], label: [f32; 4], regularized: bool) -> f64 {
    let [margin, spread, mu, scale] = label.map(f64::from);
    let max = z.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let weights: Vec<_> = z.iter().map(|&v| (v - max).exp()).collect();
    let den = weights.iter().sum::<f64>();
    let center = ((spread - margin) / 8. + 23.5).clamp(0., 47.);
    let mut loss = 0.;
    let mut mp = 0.;
    let mut cdf = 0.;
    for (i, w) in weights.iter().enumerate() {
        let p = w / den;
        let projected = (1. - (i as f64 - center).abs()).max(0.);
        loss -= if regularized { 0.12 } else { 1. } * projected * p.ln();
        let upper = (i as f64 - 23.) * 8.;
        mp += p * ((margin + upper) / 8.).clamp(0., 1.);
        if regularized {
            cdf += p;
            if i + 1 < OUTPUT {
                loss += (cdf - f64::from(spread - margin < upper)).powi(2) / 47.;
            }
            if scale > 0. {
                let logistic = |t: f64| 1. / (1. + ((mu - margin - t) / scale).exp());
                let lo = if i == 0 { 0. } else { logistic(upper - 8.) };
                let hi = if i + 1 == OUTPUT { 1. } else { logistic(upper) };
                loss -= 0.18 * (hi - lo) * p.ln();
            }
        }
    }
    let target = if spread == 0. {
        0.5
    } else {
        f64::from(spread > 0.)
    };
    loss + (mp - target).powi(2)
}
