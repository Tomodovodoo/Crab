//! Double-precision forward and analytic backward for the reply scorer, written
//! from the formula alone. It checks the CUDA kernels and, by finite
//! differences, itself.
use crate::data::Position;
use crab_core::movegen::{Action, PackedMove};
use crab_inference::model::{D, LAYOUT as L, SQUARES, board_code};

fn neighbours(s: usize) -> impl Iterator<Item = usize> {
    let (r, c) = (s / 15, s % 15);
    [(r > 0).then(|| s - 15), (c > 0).then(|| s - 1), (c < 14).then(|| s + 1), (r < 14).then(|| s + 15)]
        .into_iter()
        .flatten()
}

fn neighbour_sum(h: &[f64]) -> Vec<f64> {
    let mut out = vec![0.0; SQUARES * D];
    for s in 0..SQUARES {
        for n in neighbours(s) {
            for c in 0..D {
                out[s * D + c] += h[n * D + c];
            }
        }
    }
    out
}

fn layer(w: &[f64], (ws, wn, b): (usize, usize, usize), h: &[f64], nbr: &[f64]) -> Vec<f64> {
    let mut out = vec![0.0; SQUARES * D];
    for s in 0..SQUARES {
        for c in 0..D {
            let mut o = w[b + c];
            for k in 0..D {
                o += w[ws + k * D + c] * h[s * D + k] + w[wn + k * D + c] * nbr[s * D + k];
            }
            out[s * D + c] = o.max(0.0);
        }
    }
    out
}

/// One consumed tile: its square and placed code for a placement, and the
/// physical tile it takes from the rack.
struct Tile {
    placed: Option<(usize, usize)>,
    physical: usize,
}

fn tiles(m: &PackedMove) -> Vec<Tile> {
    match m.action {
        Action::Place(slots) => slots
            .iter()
            .take_while(|&&s| s != 0)
            .map(|&s| {
                let (letter, blank) = (usize::from(s & 31), s & 32 != 0);
                Tile {
                    placed: Some((usize::from(s >> 6) - 1, letter + if blank { 26 } else { 0 })),
                    physical: if blank { 26 } else { letter },
                }
            })
            .collect(),
        Action::Exchange(r) => (0..27)
            .flat_map(|t| (0..r[t]).map(move |_| Tile { placed: None, physical: t }))
            .collect(),
        Action::Pass => Vec::new(),
    }
}

fn kind(m: &PackedMove) -> usize {
    match m.action {
        Action::Place(_) => 0,
        Action::Exchange(_) => 1,
        Action::Pass => 2,
    }
}

struct Forward {
    h: [Vec<f64>; 3],
    nbr: [Vec<f64>; 2],
    /// Per row: action embedding and tanh of the rack query.
    rows: Vec<(Vec<f64>, Vec<f64>)>,
    logits: Vec<f64>,
}

const LAYERS: [(usize, usize, usize); 2] = [(L.w1_self, L.w1_nbr, L.b1), (L.w2_self, L.w2_nbr, L.b2)];

fn forward(w: &[f64], p: &Position) -> Forward {
    let h0: Vec<f64> = (0..SQUARES * D)
        .map(|i| w[L.embed + board_code(p.board[i / D]) * D + i % D] + w[L.position + i])
        .collect();
    let n0 = neighbour_sum(&h0);
    let h1 = layer(w, LAYERS[0], &h0, &n0);
    let n1 = neighbour_sum(&h1);
    let h2 = layer(w, LAYERS[1], &h1, &n1);
    let query: Vec<f64> = (0..D)
        .map(|c| {
            (0..27).fold(w[L.bq + c], |q, t| {
                q + f64::from(p.rack[t]) * (w[L.wr + t * D + c] + w[L.wl + t * D + c])
            })
        })
        .collect();
    let mut rows = Vec::with_capacity(p.moves.len());
    let mut logits = Vec::with_capacity(p.moves.len());
    for (row, m) in p.moves.iter().enumerate() {
        let mut a = w[L.kind + kind(m) * D..][..D].to_vec();
        let mut q = query.clone();
        for t in tiles(m) {
            for c in 0..D {
                a[c] += match t.placed {
                    Some((square, code)) => h2[square * D + c] + w[L.placed + code * D + c],
                    None => w[L.exchanged + t.physical * D + c],
                };
                q[c] -= w[L.wl + t.physical * D + c];
            }
        }
        q.iter_mut().for_each(|x| *x = x.tanh());
        let mut logit = w[L.alpha] * f64::from(m.score);
        logit += a.iter().zip(&q).map(|(a, t)| a * t).sum::<f64>();
        for (t, &n) in p.leave(row).iter().enumerate() {
            logit += w[L.leave_v + t] * f64::from(n) + w[L.dup_g + t] * f64::from(n.saturating_sub(1));
        }
        rows.push((a, q));
        logits.push(logit);
    }
    Forward { h: [h0, h1, h2], nbr: [n0, n1], rows, logits }
}

pub fn logits(w: &[f64], p: &Position) -> Vec<f64> {
    forward(w, p).logits
}

/// Log of the softmax normalizer.
pub fn log_sum_exp(logits: &[f64]) -> f64 {
    let top = logits.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    top + logits.iter().map(|x| (x - top).exp()).sum::<f64>().ln()
}

/// Mean listwise cross-entropy over the positions and its gradient.
pub fn loss_and_gradient(w: &[f64], batch: &[&Position]) -> (f64, Vec<f64>) {
    let mut grad = vec![0.0; L.len];
    let mut loss = 0.0;
    let scale = 1.0 / batch.len() as f64;
    for p in batch {
        let f = forward(w, p);
        let norm = log_sum_exp(&f.logits);
        loss += scale * (norm - f.logits[p.chosen]);
        let mut dh = vec![0.0; SQUARES * D];
        let mut dquery = vec![0.0; D];
        for (row, m) in p.moves.iter().enumerate() {
            let g = scale * ((f.logits[row] - norm).exp() - f64::from(u8::from(row == p.chosen)));
            let (a, t) = &f.rows[row];
            grad[L.alpha] += g * f64::from(m.score);
            for (tile, &n) in p.leave(row).iter().enumerate() {
                grad[L.leave_v + tile] += g * f64::from(n);
                grad[L.dup_g + tile] += g * f64::from(n.saturating_sub(1));
            }
            let used = tiles(m);
            for c in 0..D {
                let da = g * t[c];
                let dq = g * a[c] * (1.0 - t[c] * t[c]);
                grad[L.kind + kind(m) * D + c] += da;
                dquery[c] += dq;
                for tile in &used {
                    match tile.placed {
                        Some((square, code)) => {
                            dh[square * D + c] += da;
                            grad[L.placed + code * D + c] += da;
                        }
                        None => grad[L.exchanged + tile.physical * D + c] += da,
                    }
                    grad[L.wl + tile.physical * D + c] -= dq;
                }
            }
        }
        for c in 0..D {
            grad[L.bq + c] += dquery[c];
            for t in 0..27 {
                let n = f64::from(p.rack[t]);
                grad[L.wr + t * D + c] += n * dquery[c];
                grad[L.wl + t * D + c] += n * dquery[c];
            }
        }
        for layer in [1, 0] {
            let (ws, wn, b) = LAYERS[layer];
            let (input, nbr, out) = (&f.h[layer], &f.nbr[layer], &f.h[layer + 1]);
            let dz: Vec<f64> = dh.iter().zip(out).map(|(&d, &o)| if o > 0.0 { d } else { 0.0 }).collect();
            let dz_nbr = neighbour_sum(&dz);
            let mut din = vec![0.0; SQUARES * D];
            for s in 0..SQUARES {
                for c in 0..D {
                    let (z, zn) = (dz[s * D + c], dz_nbr[s * D + c]);
                    grad[b + c] += z;
                    for k in 0..D {
                        grad[ws + k * D + c] += input[s * D + k] * z;
                        grad[wn + k * D + c] += nbr[s * D + k] * z;
                        din[s * D + k] += w[ws + k * D + c] * z + w[wn + k * D + c] * zn;
                    }
                }
            }
            dh = din;
        }
        for i in 0..SQUARES * D {
            grad[L.embed + board_code(p.board[i / D]) * D + i % D] += dh[i];
            grad[L.position + i] += dh[i];
        }
    }
    (loss, grad)
}
