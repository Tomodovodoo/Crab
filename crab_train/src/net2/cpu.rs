//! Double-precision CRABNET2 forward and analytic backward, written from the
//! formulas in crab_inference/net2.rs. Checks the kernels and, by finite
//! differences, itself.
use super::data::Views;
use crate::cpu::log_sum_exp;
use crate::data::Position;
use crab_core::movegen::{Action, PackedMove};
use crab_inference::model::{D, SQUARES, board_code};
use crab_inference::net2::{F, LAYER, Layout, spread_bin};

/// Loss weights for policy, wdl, spread and heat.
pub type Mix = [f64; 4];

fn neighbour_sum(h: &[f64]) -> Vec<f64> {
    let mut out = vec![0.0; SQUARES * D];
    for s in 0..SQUARES {
        let (r, c) = (s / 15, s % 15);
        for n in [(r > 0).then(|| s - 15), (c > 0).then(|| s - 1), (c < 14).then(|| s + 1), (r < 14).then(|| s + 15)].into_iter().flatten() {
            for k in 0..D {
                out[s * D + k] += h[n * D + k];
            }
        }
    }
    out
}

/// y[j] = bias[j] + sum_k x[k] w[at + k * n + j]
fn affine(w: &[f64], at: usize, bias: Option<usize>, x: &[f64], n: usize) -> Vec<f64> {
    (0..n).map(|j| bias.map_or(0.0, |b| w[b + j]) + x.iter().enumerate().map(|(k, x)| x * w[at + k * n + j]).sum::<f64>()).collect()
}

/// Adds d y / d w and returns d y / d x for `affine`.
fn affine_back(w: &[f64], grad: &mut [f64], at: usize, bias: Option<usize>, x: &[f64], dy: &[f64]) -> Vec<f64> {
    let n = dy.len();
    if let Some(b) = bias {
        (0..n).for_each(|j| grad[b + j] += dy[j]);
    }
    x.iter()
        .enumerate()
        .map(|(k, x)| {
            let mut dx = 0.0;
            for j in 0..n {
                grad[at + k * n + j] += x * dy[j];
                dx += w[at + k * n + j] * dy[j];
            }
            dx
        })
        .collect()
}

fn relu(x: Vec<f64>) -> Vec<f64> {
    x.into_iter().map(|v| v.max(0.0)).collect()
}

fn gate(d: Vec<f64>, out: &[f64]) -> Vec<f64> {
    d.into_iter().zip(out).map(|(d, &o)| if o > 0.0 { d } else { 0.0 }).collect()
}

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
                Tile { placed: Some((usize::from(s >> 6) - 1, letter + if blank { 26 } else { 0 })), physical: if blank { 26 } else { letter } }
            })
            .collect(),
        Action::Exchange(r) => (0..27).flat_map(|t| (0..r[t]).map(move |_| Tile { placed: None, physical: t })).collect(),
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

struct Trunk {
    /// Input of each layer, then the final H.
    h: Vec<Vec<f64>>,
    nbr: Vec<Vec<f64>>,
    relu: Vec<Vec<f64>>,
    mean: Vec<f64>,
}

fn layer_at(l: &Layout, layer: usize) -> (usize, usize, usize) {
    let at = l.trunk + layer * LAYER;
    (at, at + D * D, at + 2 * D * D)
}

fn trunk(l: &Layout, w: &[f64], board: &[u8; 225]) -> Trunk {
    let mut h = vec![(0..SQUARES * D).map(|i| w[l.embed + board_code(board[i / D]) * D + i % D] + w[l.position + i]).collect::<Vec<f64>>()];
    let (mut nbr, mut relu) = (Vec::new(), Vec::new());
    for layer in 0..l.layers {
        let (ws, wn, b) = layer_at(l, layer);
        let (x, n) = (&h[layer], neighbour_sum(&h[layer]));
        let mut u = vec![0.0; SQUARES * D];
        for s in 0..SQUARES {
            for c in 0..D {
                let mut o = w[b + c];
                for k in 0..D {
                    o += w[ws + k * D + c] * x[s * D + k] + w[wn + k * D + c] * n[s * D + k];
                }
                u[s * D + c] = o.max(0.0);
            }
        }
        let out = x.iter().zip(&u).map(|(a, b)| a + b).collect();
        nbr.push(n);
        relu.push(u);
        h.push(out);
    }
    let top = &h[l.layers];
    let mean = (0..D).map(|c| (0..SQUARES).map(|s| top[s * D + c]).sum::<f64>() / SQUARES as f64).collect();
    Trunk { h, nbr, relu, mean }
}

struct Seat {
    x: Vec<f64>,
    p1: Vec<f64>,
    p: Vec<f64>,
    query: Vec<f64>,
    z: Vec<f64>,
    r: Vec<f64>,
    wdl: Vec<f64>,
    spread: Vec<f64>,
    heat: Vec<f64>,
}

fn seat(l: &Layout, w: &[f64], t: &Trunk, x: &[f32; F], rack: &[u8; 27]) -> Seat {
    let x: Vec<f64> = x.iter().map(|&v| f64::from(v)).collect();
    let p1 = relu(affine(w, l.wp1, Some(l.bp1), &x, D));
    let p = relu(affine(w, l.wp2, Some(l.bp2), &p1, D));
    let mut query = affine(w, l.wpq, Some(l.bq), &p, D);
    for c in 0..D {
        query[c] += (0..27).map(|t| f64::from(rack[t]) * (w[l.wr + t * D + c] + w[l.wl + t * D + c])).sum::<f64>();
    }
    let mut z = affine(w, l.wvg, Some(l.bv), &t.mean, D);
    z.iter_mut().zip(affine(w, l.wvp, None, &p, D)).for_each(|(z, v)| *z += v);
    let z = relu(z);
    let r = affine(w, l.wheat, None, &z, D);
    let top = &t.h[l.layers];
    let heat = (0..SQUARES).map(|s| w[l.bheat + s] + (0..D).map(|c| top[s * D + c] * r[c]).sum::<f64>()).collect();
    Seat { wdl: affine(w, l.wwdl, Some(l.bwdl), &z, 3), spread: affine(w, l.wsp, Some(l.bsp), &z, l.bins), heat, x, p1, p, query, z, r }
}

/// Per row: action embedding, tanh of its query, policy logit, match logit.
fn rows(l: &Layout, w: &[f64], t: &Trunk, query: &[f64], p: &Position) -> Vec<(Vec<f64>, Vec<f64>, f64, f64)> {
    let top = &t.h[l.layers];
    (0..p.moves.len())
        .map(|row| {
            let m = &p.moves[row];
            let mut a = w[l.kind + kind(m) * D..][..D].to_vec();
            let mut q = query.to_vec();
            for tile in tiles(m) {
                for c in 0..D {
                    a[c] += match tile.placed {
                        Some((square, code)) => top[square * D + c] + w[l.placed + code * D + c],
                        None => w[l.exchanged + tile.physical * D + c],
                    };
                    q[c] -= w[l.wl + tile.physical * D + c];
                }
            }
            q.iter_mut().for_each(|x| *x = x.tanh());
            let base = w[l.klv_beta] * (f64::from(m.score) + p.klv.get(row).map_or(0.0, |&x| f64::from(x)));
            let mut logit = w[l.alpha] * f64::from(m.score) + base + a.iter().zip(&q).map(|(a, t)| a * t).sum::<f64>();
            let mut outcome = w[l.match_b0] + w[l.match_beta] * f64::from(m.score);
            outcome += (0..D).map(|c| (w[l.match_g + c] * a[c] + w[l.match_m + c]) * q[c]).sum::<f64>();
            for (tile, &n) in p.leave(row).iter().enumerate() {
                logit += w[l.leave_v + tile] * f64::from(n) + w[l.dup_g + tile] * f64::from(n.saturating_sub(1));
                outcome += w[l.match_leave + tile] * f64::from(n);
            }
            (a, q, logit, outcome)
        })
        .collect()
}

/// Outputs for one decision: the actor's policy logits and each seat's
/// wdl, spread and heat logits concatenated.
pub fn outputs(l: &Layout, w: &[f64], p: &Position, v: &Views) -> (Vec<f64>, [Vec<f64>; 2]) {
    let t = trunk(l, w, &p.board);
    let seats: [Seat; 2] = std::array::from_fn(|i| seat(l, w, &t, &v.seats[i].x, &v.seats[i].rack));
    let logits = rows(l, w, &t, &seats[v.actor].query, p).into_iter().map(|r| r.2).collect();
    (logits, seats.map(|s| [s.wdl, s.spread, s.heat].concat()))
}

/// The actor's match logit for each legal row.
pub fn match_logits(l: &Layout, w: &[f64], p: &Position, v: &Views) -> Vec<f64> {
    let t = trunk(l, w, &p.board);
    let actor = &v.seats[v.actor];
    let query = seat(l, w, &t, &actor.x, &actor.rack).query;
    rows(l, w, &t, &query, p).into_iter().map(|r| r.3).collect()
}

/// Cross-entropy of a match logit against expected match points in [0, 1].
fn match_ce(x: f64, y: f64) -> f64 {
    x.max(0.0) - x * y + (-x.abs()).exp().ln_1p()
}

/// Cross-entropy of the difference of a pair's match logits against the
/// difference of their match points, mapped to [0, 1].
fn pair_target(y: &[f64]) -> f64 {
    (y[1] - y[0] + 1.0) / 2.0
}

/// Mean over decisions of the mean over their rows of the match
/// cross-entropy, plus `pair` times the pair cross-entropy on two-row
/// decisions. `targets[k][row]` is the match points of that row of `batch[k]`.
pub fn match_loss(l: &Layout, w: &[f64], batch: &[(&Position, &Views)], targets: &[Vec<f64>], pair: f64) -> f64 {
    let mut loss = 0.0;
    for (&(p, v), y) in batch.iter().zip(targets) {
        let x = match_logits(l, w, p, v);
        loss += x.iter().zip(y).map(|(&x, &y)| match_ce(x, y)).sum::<f64>() / (x.len() * batch.len()) as f64;
        if x.len() == 2 {
            loss += pair * match_ce(x[1] - x[0], pair_target(y)) / batch.len() as f64;
        }
    }
    loss
}

/// `match_loss` and its gradient.
pub fn match_loss_and_gradient(l: &Layout, w: &[f64], batch: &[(&Position, &Views)], targets: &[Vec<f64>], pair: f64) -> (f64, Vec<f64>) {
    let (_, loss, grad) = gradient(l, w, batch, [0.0; 4], Some((targets, pair)));
    (loss, grad)
}

fn bce(x: f64, y: bool) -> f64 {
    x.max(0.0) - if y { x } else { 0.0 } + (-x.abs()).exp().ln_1p()
}

/// The four mean losses of `loss_and_gradient`, from the forward alone.
pub fn losses(l: &Layout, w: &[f64], batch: &[(&Position, &Views)]) -> [f64; 4] {
    let mut loss = [0.0; 4];
    let decisions = batch.len() as f64;
    let targets = policy_targets(batch);
    let labelled = batch.iter().flat_map(|(_, v)| &v.seats).filter(|s| s.heat.is_some()).count().max(1) as f64;
    for &(p, v) in batch {
        let (logits, heads) = outputs(l, w, p, v);
        if v.policy {
            loss[0] += (log_sum_exp(&logits) - logits[p.chosen]) / targets;
        }
        for (head, view) in heads.iter().zip(&v.seats) {
            let (wdl, spread, heat) = (&head[..3], &head[3..3 + l.bins], &head[3 + l.bins..]);
            loss[1] += (log_sum_exp(wdl) - wdl[view.wdl()]) / (2.0 * decisions);
            loss[2] += (log_sum_exp(spread) - spread[spread_bin(view.spread, l.bins)]) / (2.0 * decisions);
            if let Some(target) = &view.heat {
                loss[3] += (0..SQUARES).map(|q| bce(heat[q], target[q])).sum::<f64>() / (SQUARES as f64 * labelled);
            }
        }
    }
    loss
}

/// Decisions whose played move is a policy target, counted as the kernels count them.
fn policy_targets(batch: &[(&Position, &Views)]) -> f64 {
    batch.iter().filter(|(_, v)| v.policy).count().max(1) as f64
}

fn softmax_back(logits: &[f64], label: usize, scale: f64) -> (f64, Vec<f64>) {
    let norm = log_sum_exp(logits);
    (norm - logits[label], logits.iter().enumerate().map(|(j, x)| scale * ((x - norm).exp() - f64::from(u8::from(j == label)))).collect())
}

/// The four mean losses (policy, wdl, spread, heat) over the batch and the
/// gradient of their weighted sum. Heat averages over squares and over the
/// views that have a placement label.
pub fn loss_and_gradient(l: &Layout, w: &[f64], batch: &[(&Position, &Views)], mix: Mix) -> ([f64; 4], Vec<f64>) {
    let (loss, _, grad) = gradient(l, w, batch, mix, None);
    (loss, grad)
}

/// The head losses, the match loss when `matches` gives targets, and the
/// gradient of the weighted head losses plus the match loss.
fn gradient(l: &Layout, w: &[f64], batch: &[(&Position, &Views)], mix: Mix, matches: Option<(&[Vec<f64>], f64)>) -> ([f64; 4], f64, Vec<f64>) {
    let mut grad = vec![0.0; l.len];
    let mut loss = [0.0; 4];
    let mut match_loss = 0.0;
    let decisions = batch.len() as f64;
    let targets = policy_targets(batch);
    let labelled = batch.iter().flat_map(|(_, v)| &v.seats).filter(|s| s.heat.is_some()).count().max(1) as f64;
    for (k, &(p, v)) in batch.iter().enumerate() {
        let t = trunk(l, w, &p.board);
        let top = &t.h[l.layers];
        let mut dh = vec![0.0; SQUARES * D];
        let mut dmean = vec![0.0; D];
        for (i, view) in v.seats.iter().enumerate() {
            let s = seat(l, w, &t, &view.x, &view.rack);
            let mut dquery = vec![0.0; D];
            if i == v.actor {
                let scored = rows(l, w, &t, &s.query, p);
                let logits: Vec<f64> = scored.iter().map(|r| r.2).collect();
                // Only policy-target decisions carry the policy loss.
                let (ce, g) = softmax_back(&logits, p.chosen, if v.policy { mix[0] / targets } else { 0.0 });
                if v.policy {
                    loss[0] += ce / targets;
                }
                // Gradient of the pair term in the second row's match logit.
                let pair_g = match matches {
                    Some((y, pair)) if p.moves.len() == 2 => {
                        let d = scored[1].3 - scored[0].3;
                        match_loss += pair * match_ce(d, pair_target(&y[k])) / decisions;
                        pair * (1.0 / (1.0 + (-d).exp()) - pair_target(&y[k])) / decisions
                    }
                    _ => 0.0,
                };
                for (row, m) in p.moves.iter().enumerate() {
                    let (a, tq, _, outcome) = &scored[row];
                    let g = g[row];
                    // Gradient of the match loss in this row's match logit.
                    let gm = matches.map_or(0.0, |(y, _)| {
                        let rows = (p.moves.len() * batch.len()) as f64;
                        match_loss += match_ce(*outcome, y[k][row]) / rows;
                        (1.0 / (1.0 + (-outcome).exp()) - y[k][row]) / rows
                    }) + if row == 1 { pair_g } else { -pair_g } * f64::from(u8::from(p.moves.len() == 2));
                    grad[l.alpha] += g * f64::from(m.score);
                    grad[l.match_b0] += gm;
                    grad[l.match_beta] += gm * f64::from(m.score);
                    for (tile, &n) in p.leave(row).iter().enumerate() {
                        grad[l.leave_v + tile] += g * f64::from(n);
                        grad[l.dup_g + tile] += g * f64::from(n.saturating_sub(1));
                        grad[l.match_leave + tile] += gm * f64::from(n);
                    }
                    let used = tiles(m);
                    for c in 0..D {
                        grad[l.match_g + c] += gm * a[c] * tq[c];
                        grad[l.match_m + c] += gm * tq[c];
                        let da = (g + gm * w[l.match_g + c]) * tq[c];
                        let dq = (g * a[c] + gm * (w[l.match_g + c] * a[c] + w[l.match_m + c])) * (1.0 - tq[c] * tq[c]);
                        grad[l.kind + kind(m) * D + c] += da;
                        dquery[c] += dq;
                        for tile in &used {
                            match tile.placed {
                                Some((square, code)) => {
                                    dh[square * D + c] += da;
                                    grad[l.placed + code * D + c] += da;
                                }
                                None => grad[l.exchanged + tile.physical * D + c] += da,
                            }
                            grad[l.wl + tile.physical * D + c] -= dq;
                        }
                    }
                }
            }
            let (ce, dwdl) = softmax_back(&s.wdl, view.wdl(), mix[1] / (2.0 * decisions));
            loss[1] += ce / (2.0 * decisions);
            let (ce, dspread) = softmax_back(&s.spread, spread_bin(view.spread, l.bins), mix[2] / (2.0 * decisions));
            loss[2] += ce / (2.0 * decisions);
            let mut dheat = vec![0.0; SQUARES];
            if let Some(target) = &view.heat {
                for q in 0..SQUARES {
                    let (x, y) = (s.heat[q], f64::from(u8::from(target[q])));
                    loss[3] += (x.max(0.0) - x * y + (-x.abs()).exp().ln_1p()) / (SQUARES as f64 * labelled);
                    dheat[q] = mix[3] / (SQUARES as f64 * labelled) * (1.0 / (1.0 + (-x).exp()) - y);
                }
            }
            let mut dr = vec![0.0; D];
            for q in 0..SQUARES {
                grad[l.bheat + q] += dheat[q];
                for c in 0..D {
                    dr[c] += top[q * D + c] * dheat[q];
                    dh[q * D + c] += dheat[q] * s.r[c];
                }
            }
            let mut dz = affine_back(w, &mut grad, l.wwdl, Some(l.bwdl), &s.z, &dwdl);
            for part in [affine_back(w, &mut grad, l.wsp, Some(l.bsp), &s.z, &dspread), affine_back(w, &mut grad, l.wheat, None, &s.z, &dr)] {
                dz.iter_mut().zip(part).for_each(|(a, b)| *a += b);
            }
            let dz = gate(dz, &s.z);
            let dg = affine_back(w, &mut grad, l.wvg, Some(l.bv), &t.mean, &dz);
            dmean.iter_mut().zip(dg).for_each(|(a, b)| *a += b);
            let mut dp = affine_back(w, &mut grad, l.wvp, None, &s.p, &dz);
            for (a, b) in dp.iter_mut().zip(affine_back(w, &mut grad, l.wpq, Some(l.bq), &s.p, &dquery)) {
                *a += b;
            }
            for c in 0..D {
                for tile in 0..27 {
                    let n = f64::from(view.rack[tile]);
                    grad[l.wr + tile * D + c] += n * dquery[c];
                    grad[l.wl + tile * D + c] += n * dquery[c];
                }
            }
            let dp1 = affine_back(w, &mut grad, l.wp2, Some(l.bp2), &s.p1, &gate(dp, &s.p));
            affine_back(w, &mut grad, l.wp1, Some(l.bp1), &s.x, &gate(dp1, &s.p1));
        }
        for i in 0..SQUARES * D {
            dh[i] += dmean[i % D] / SQUARES as f64;
        }
        for layer in (0..l.layers).rev() {
            let (ws, wn, b) = layer_at(l, layer);
            let (input, nbr) = (&t.h[layer], &t.nbr[layer]);
            let dz = gate(dh.clone(), &t.relu[layer]);
            let dz_nbr = neighbour_sum(&dz);
            for s in 0..SQUARES {
                for c in 0..D {
                    let (z, zn) = (dz[s * D + c], dz_nbr[s * D + c]);
                    grad[b + c] += z;
                    for k in 0..D {
                        grad[ws + k * D + c] += input[s * D + k] * z;
                        grad[wn + k * D + c] += nbr[s * D + k] * z;
                        dh[s * D + k] += w[ws + k * D + c] * z + w[wn + k * D + c] * zn;
                    }
                }
            }
        }
        for i in 0..SQUARES * D {
            grad[l.embed + board_code(p.board[i / D]) * D + i % D] += dh[i];
            grad[l.position + i] += dh[i];
        }
    }
    (loss, match_loss, grad)
}
