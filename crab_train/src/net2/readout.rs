//! crab_train net2-readout <NWL23.kwg> <NWL23.klv2> <net.crabnet> <out prefix> <corpus dir> [source warm dir]
//!
//! Fits only a CRABNET2 net's match-point head (net2::Layout match_*) on the
//! searched-terminal corpus, with every other weight frozen. Given the frozen
//! trunk, a candidate's match logit is linear in the 157 head weights:
//!   phi = [a * t (D), t (D), 1, score, rack - consumed (27)]
//! where a and t are the policy logit's row embedding and tanh'd query
//! (net2::Reference::row_terms). The fit is f64 Newton (IRLS) logistic
//! regression of each candidate's mean static terminal match points over its
//! 16 worlds (terminal.rs), on standardized features with a unit ridge.
//!
//! Training uses every complete train-* part; validation-* parts, whose game
//! seeds training never sees, are reported once, after the fit. Validation
//! intervals cluster by game seed. Searched source outcomes are reported
//! separately for the candidate the source game played. The input net is not
//! modified: <out>.crabnet is a copy with only the match-point block changed,
//! written with <out>.report.json and <out>.reference.jsonl: CPU policy and
//! match-point logits of every legal row of the first 256 validation roots,
//! in crab_inference net2-heldout's format. All three refuse to overwrite.
use super::terminal::{self, MatchRoot, Source};
use crate::sha256;
use crab_core::klv::Klv;
use crab_core::movegen::Kwg;
use crab_inference::model::D;
use crab_inference::net2::{MATCH, Net, Reference};
use serde_json::json;
use std::collections::HashMap;
use std::io::Write;
use std::path::Path;
use std::time::Instant;

/// Index of the constant feature: phi follows the layout order match_g,
/// match_m, match_b0, match_beta, match_leave.
const BIAS: usize = 2 * D;
const RIDGE: f64 = 1.0;

/// Features of one root's four candidates, and the frozen policy logits
/// recomputed from them.
fn features(net: &Net, root: &MatchRoot) -> ([[f64; MATCH]; 4], [f32; 4]) {
    let (l, w) = (&net.layout, &net.w);
    let r = Reference::new(net, &root.board, &root.moves);
    let terms = r.all_row_terms(&root.moves, &root.rack, &root.x);
    let mut phi = [[0.0; MATCH]; 4];
    let mut logits = [0.0f32; 4];
    for (i, (m, (a, t))) in root.moves.iter().zip(&terms).enumerate() {
        let mut dot = 0.0f32;
        for c in 0..D {
            phi[i][c] = f64::from(a[c] * t[c]);
            phi[i][D + c] = f64::from(t[c]);
            dot += a[c] * t[c];
        }
        phi[i][BIAS] = 1.0;
        phi[i][BIAS + 1] = f64::from(m.score);
        let mut lv = 0.0f32;
        for k in 0..27 {
            let leave = i32::from(root.rack[k]) - i32::from(m.consumed[k]);
            phi[i][BIAS + 2 + k] = f64::from(leave);
            lv += w[l.leave_v + k] * leave as f32 + w[l.dup_g + k] * (leave - 1).max(0) as f32;
        }
        logits[i] = w[l.alpha] * m.score as f32 + dot + lv;
    }
    (phi, logits)
}

fn all_features(net: &Net, roots: &[MatchRoot], workers: usize) -> Vec<[[f64; MATCH]; 4]> {
    let chunk = roots.len().div_ceil(workers.max(1)).max(1);
    let parts: Vec<Vec<([[f64; MATCH]; 4], [f32; 4])>> = std::thread::scope(|s| {
        let handles: Vec<_> = roots.chunks(chunk).map(|c| s.spawn(move || c.iter().map(|r| features(net, r)).collect())).collect();
        handles.into_iter().map(|h| h.join().unwrap()).collect()
    });
    let mut worst = 0.0f32;
    let mut out = Vec::with_capacity(roots.len());
    for (root, (phi, logits)) in roots.iter().zip(parts.into_iter().flatten()) {
        for i in 0..4 {
            let gap = (logits[i] - root.logits[i]).abs();
            assert!(gap <= 1e-3 + 1e-3 * root.logits[i].abs(), "{} ply {}: recomputed policy logit {} vs recorded {}", root.game, root.ply, logits[i], root.logits[i]);
            worst = worst.max(gap);
        }
        out.push(phi);
    }
    println!("  row features of {} roots; recomputed policy logits within {worst:.2e} of the corpus's recorded logits", roots.len());
    out
}

fn sigmoid(z: f64) -> f64 {
    1.0 / (1.0 + (-z).exp())
}

/// Cross-entropy of prediction p against soft target y.
fn xent(p: f64, y: f64) -> f64 {
    let p = p.clamp(1e-12, 1.0 - 1e-12);
    -(y * p.ln() + (1.0 - y) * (1.0 - p).ln())
}

/// Solves A x = b for symmetric positive definite A (n x n, row major).
fn cholesky_solve(mut a: Vec<f64>, mut b: Vec<f64>, n: usize) -> Vec<f64> {
    for j in 0..n {
        let mut d = a[j * n + j];
        for k in 0..j {
            d -= a[j * n + k] * a[j * n + k];
        }
        assert!(d > 0.0, "Hessian is not positive definite");
        let d = d.sqrt();
        a[j * n + j] = d;
        for i in j + 1..n {
            let mut v = a[i * n + j];
            for k in 0..j {
                v -= a[i * n + k] * a[j * n + k];
            }
            a[i * n + j] = v / d;
        }
    }
    for i in 0..n {
        for k in 0..i {
            b[i] -= a[i * n + k] * b[k];
        }
        b[i] /= a[i * n + i];
    }
    for i in (0..n).rev() {
        for k in i + 1..n {
            b[i] -= a[k * n + i] * b[k];
        }
        b[i] /= a[i * n + i];
    }
    b
}

/// Standardized logistic fit. Returns raw-feature weights in layout order.
fn fit(x: &[[f64; MATCH]], y: &[f64], workers: usize) -> ([f64; MATCH], usize) {
    let n = x.len() as f64;
    let mut mu = [0.0; MATCH];
    let mut sd = [1.0; MATCH];
    for j in (0..MATCH).filter(|&j| j != BIAS) {
        mu[j] = x.iter().map(|r| r[j]).sum::<f64>() / n;
        let var = x.iter().map(|r| (r[j] - mu[j]).powi(2)).sum::<f64>() / n;
        sd[j] = if var > 1e-12 { var.sqrt() } else { 1.0 };
    }
    let z = |r: &[f64; MATCH], j: usize| if j == BIAS { 1.0 } else { (r[j] - mu[j]) / sd[j] };
    let mean = y.iter().sum::<f64>() / n;
    let mut beta = [0.0; MATCH];
    beta[BIAS] = (mean / (1.0 - mean)).ln();
    let chunk = x.len().div_ceil(workers.max(1));
    let mut iterations = 0;
    for it in 1..=50 {
        iterations = it;
        // Gradient and Hessian of the mean cross-entropy plus ridge / n.
        let partial: Vec<(Vec<f64>, Vec<f64>)> = std::thread::scope(|s| {
            let handles: Vec<_> = x
                .chunks(chunk)
                .zip(y.chunks(chunk))
                .map(|(xc, yc)| {
                    let beta = &beta;
                    s.spawn(move || {
                        let (mut g, mut h) = (vec![0.0; MATCH], vec![0.0; MATCH * MATCH]);
                        let mut zr = [0.0; MATCH];
                        for (r, &t) in xc.iter().zip(yc) {
                            for j in 0..MATCH {
                                zr[j] = z(r, j);
                            }
                            let p = sigmoid((0..MATCH).map(|j| beta[j] * zr[j]).sum());
                            let wgt = p * (1.0 - p);
                            for j in 0..MATCH {
                                g[j] += (p - t) * zr[j];
                                let wj = wgt * zr[j];
                                for k in 0..=j {
                                    h[j * MATCH + k] += wj * zr[k];
                                }
                            }
                        }
                        (g, h)
                    })
                })
                .collect();
            handles.into_iter().map(|h| h.join().unwrap()).collect()
        });
        let (mut g, mut h) = (vec![0.0; MATCH], vec![0.0; MATCH * MATCH]);
        for (pg, ph) in partial {
            g.iter_mut().zip(pg).for_each(|(a, b)| *a += b);
            h.iter_mut().zip(ph).for_each(|(a, b)| *a += b);
        }
        for j in 0..MATCH {
            for k in 0..j {
                h[k * MATCH + j] = h[j * MATCH + k];
            }
            if j != BIAS {
                g[j] += RIDGE * beta[j];
                h[j * MATCH + j] += RIDGE;
            }
        }
        let step = cholesky_solve(h, g, MATCH);
        let mut biggest = 0.0f64;
        for j in 0..MATCH {
            beta[j] -= step[j];
            biggest = biggest.max(step[j].abs());
        }
        if biggest < 1e-10 {
            break;
        }
    }
    let mut raw = [0.0; MATCH];
    raw[BIAS] = beta[BIAS];
    for j in (0..MATCH).filter(|&j| j != BIAS) {
        raw[j] = beta[j] / sd[j];
        raw[BIAS] -= beta[j] * mu[j] / sd[j];
    }
    (raw, iterations)
}

/// Mean over roots and its standard error with one cluster per game seed.
fn clustered(values: &[f64], seeds: &[u64]) -> (f64, f64) {
    let n = values.len() as f64;
    let mean = values.iter().sum::<f64>() / n;
    let mut c: HashMap<u64, f64> = HashMap::new();
    for (v, s) in values.iter().zip(seeds) {
        *c.entry(*s).or_default() += v - mean;
    }
    let g = c.len() as f64;
    if g < 2.0 {
        return (mean, f64::NAN);
    }
    (mean, (g / (g - 1.0) * c.values().map(|s| s * s).sum::<f64>()).sqrt() / n)
}

/// Picks one candidate per root by `value` and reports its regret in match
/// points against the best candidate's all-world mean.
fn regrets(roots: &[MatchRoot], value: impl Fn(usize, usize) -> f64) -> Vec<f64> {
    roots
        .iter()
        .enumerate()
        .map(|(r, root)| {
            let t = root.target();
            let pick = (0..4).fold(0, |b, i| if value(r, i) > value(r, b) { i } else { b });
            t.iter().copied().fold(f64::NEG_INFINITY, f64::max) - t[pick]
        })
        .collect()
}

struct Evaluation {
    json: serde_json::Value,
}

fn evaluate(name: &str, roots: &[MatchRoot], x: &[[[f64; MATCH]; 4]], head: &[f64; MATCH], base_rate: f64, klv: &Klv) -> Evaluation {
    let seeds: Vec<u64> = roots.iter().map(|r| r.seed).collect();
    let pred: Vec<[f64; 4]> = x.iter().map(|phi| std::array::from_fn(|i| sigmoid((0..MATCH).map(|j| head[j] * phi[i][j]).sum()))).collect();
    let per_root = |f: &dyn Fn(usize, usize) -> f64| -> Vec<f64> { (0..roots.len()).map(|r| (0..4).map(|i| f(r, i)).sum::<f64>() / 4.0).collect() };
    let fitted_xent = per_root(&|r, i| xent(pred[r][i], roots[r].target()[i]));
    let const_xent = per_root(&|r, i| xent(base_rate, roots[r].target()[i]));
    let brier = per_root(&|r, i| (pred[r][i] - roots[r].target()[i]).powi(2));
    let static_eq: Vec<[f64; 4]> = roots
        .iter()
        .map(|root| {
            let leave = klv.packed_leave_values(&root.rack, 0, &root.moves).expect("candidates come from this rack");
            std::array::from_fn(|i| f64::from(root.moves[i].score) + f64::from(leave[i]))
        })
        .collect();
    let fitted = regrets(roots, |r, i| pred[r][i]);
    let policy = regrets(roots, |r, i| f64::from(roots[r].logits[i]));
    let equity = regrets(roots, |r, i| static_eq[r][i]);
    let gap = |a: &[f64], b: &[f64]| clustered(&a.iter().zip(b).map(|(x, y)| x - y).collect::<Vec<_>>(), &seeds);
    let (xf, xf_se) = clustered(&fitted_xent, &seeds);
    let (xc, _) = clustered(&const_xent, &seeds);
    let (bf, _) = clustered(&brier, &seeds);
    let (rf, rf_se) = clustered(&fitted, &seeds);
    let (rp, _) = clustered(&policy, &seeds);
    let (re, _) = clustered(&equity, &seeds);
    let (vp, vp_se) = gap(&fitted, &policy);
    let (ve, ve_se) = gap(&fitted, &equity);
    let games: std::collections::HashSet<u64> = seeds.iter().copied().collect();
    println!(
        "  {name}: {} roots, {} game seeds; static terminal targets: cross-entropy {xf:.5} +/- {xf_se:.5} (constant {base_rate:.4}: {xc:.5}), Brier {bf:.5}",
        roots.len(),
        games.len()
    );
    println!(
        "    mean regret in match points when picking one of the four by: fitted head {rf:.5} +/- {rf_se:.5}, frozen policy logit {rp:.5}, score + leave {re:.5}; fitted minus policy {vp:+.5} +/- {vp_se:.5}, minus score + leave {ve:+.5} +/- {ve_se:.5}"
    );
    // Searched source outcomes: only the candidate the source game played.
    let played: Vec<(usize, usize, f64)> =
        roots.iter().enumerate().filter_map(|(r, root)| match &root.source { Some(Source { pick: Some(i), points, .. }) => Some((r, *i, *points)), _ => None }).collect();
    let source = if played.is_empty() {
        json!(null)
    } else {
        let s: Vec<u64> = played.iter().map(|p| roots[p.0].seed).collect();
        let (sx, sx_se) = clustered(&played.iter().map(|&(r, i, y)| xent(pred[r][i], y)).collect::<Vec<_>>(), &s);
        let (sc, _) = clustered(&played.iter().map(|&(_, _, y)| xent(base_rate, y)).collect::<Vec<_>>(), &s);
        let (st, _) = clustered(&played.iter().map(|&(r, i, y)| xent(roots[r].target()[i], y)).collect::<Vec<_>>(), &s);
        let mean_pred = played.iter().map(|&(r, i, _)| pred[r][i]).sum::<f64>() / played.len() as f64;
        let mean_actual = played.iter().map(|p| p.2).sum::<f64>() / played.len() as f64;
        let mean_static = played.iter().map(|&(r, i, _)| roots[r].target()[i]).sum::<f64>() / played.len() as f64;
        println!(
            "    searched source outcomes, four-candidate slice ({} roots whose source move is one of the four; selection-biased): cross-entropy of the fitted head {sx:.5} +/- {sx_se:.5}, of the static terminal mean {st:.5}, of the constant {sc:.5}; mean predicted {mean_pred:.4}, static terminal mean {mean_static:.4}, actual {mean_actual:.4}",
            played.len()
        );
        json!({"roots": played.len(), "cross_entropy_fitted": sx, "cross_entropy_fitted_se": sx_se, "cross_entropy_static_terminal_mean": st,
               "cross_entropy_constant": sc, "mean_predicted": mean_pred, "mean_static_terminal": mean_static, "mean_actual": mean_actual})
    };
    Evaluation {
        json: json!({
            "roots": roots.len(), "game_seeds": games.len(),
            "static_terminal": {"cross_entropy": xf, "cross_entropy_se": xf_se, "cross_entropy_constant": xc, "brier": bf,
                "mean_regret": {"fitted": rf, "fitted_se": rf_se, "frozen_policy_logit": rp, "score_plus_leave": re,
                    "fitted_minus_policy": vp, "fitted_minus_policy_se": vp_se, "fitted_minus_score_plus_leave": ve, "fitted_minus_score_plus_leave_se": ve_se}},
            "searched_source": source,
        }),
    }
}

/// Held-out searched source outcomes on every root: the fitted head's
/// expected match points for the move the source game actually played
/// (whether or not it was one of the four candidates) against the frozen
/// net's state WDL expected points, both scored on the game's actual result.
/// CPU policy and match-point logits of every legal row of the first 256
/// roots, in crab_inference net2-heldout's format.
pub(super) fn reference(kwg: &Kwg, net: &Net, roots: &[MatchRoot]) -> String {
    let hex = |b: &[u8; 225]| b.iter().map(|x| format!("{x:02x}")).collect::<String>();
    let mut reference = String::new();
    for root in roots.iter().take(256) {
        let moves = crab_core::movegen::generate(kwg, &root.board, &[root.rack], root.bag);
        let rows = Reference::new(net, &root.board, &moves).rows(&moves, &root.rack, &root.x, 0);
        assert_eq!(rows.len(), moves.len());
        let line = json!({
            "game": root.game, "ply": root.ply, "board": hex(&root.board), "rack": root.rack.to_vec(), "bag": root.bag,
            "features": root.x.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
            "logits": rows.iter().map(|r| r.1.to_bits()).collect::<Vec<_>>(),
            "match": rows.iter().map(|r| r.2.to_bits()).collect::<Vec<_>>(),
        });
        reference += &(line.to_string() + "
");
    }
    reference
}

/// `frozen` gives the state WDL baseline.
pub(super) fn source_all(kwg: &Kwg, fitted: &Net, frozen: &Net, roots: &[MatchRoot], workers: usize) -> serde_json::Value {
    let (l, w) = (&fitted.layout, &fitted.w);
    let head = &w[l.match_g..l.len];
    let with: Vec<&MatchRoot> = roots.iter().filter(|r| r.source.is_some()).collect();
    let chunk = with.len().div_ceil(workers.max(1)).max(1);
    // Per root: (seed, in the four, P from the fitted head, P from state WDL, actual).
    let scored: Vec<(u64, bool, f64, f64, f64)> = std::thread::scope(|s| {
        let handles: Vec<_> = with
            .chunks(chunk)
            .map(|c| {
                s.spawn(move || {
                    c.iter()
                        .map(|root| {
                            let src = root.source.as_ref().unwrap();
                            let legal = crab_core::movegen::generate(kwg, &root.board, &[root.rack], root.bag);
                            let m = legal.iter().find(|m| m.action == src.action).cloned().unwrap_or_else(|| panic!("{} ply {}: played move is not legal", root.game, root.ply));
                            let r = Reference::new(fitted, &root.board, std::slice::from_ref(&m));
                            let (a, t) = r.all_row_terms(std::slice::from_ref(&m), &root.rack, &root.x)[0];
                            let mut z = f64::from(head[BIAS]) + f64::from(head[BIAS + 1]) * f64::from(m.score);
                            for c in 0..D {
                                z += f64::from(head[c]) * f64::from(a[c] * t[c]) + f64::from(head[D + c]) * f64::from(t[c]);
                            }
                            for k in 0..27 {
                                z += f64::from(head[BIAS + 2 + k]) * f64::from(i32::from(root.rack[k]) - i32::from(m.consumed[k]));
                            }
                            let wdl = Reference::new(frozen, &root.board, std::slice::from_ref(&m)).heads(&root.x).wdl.map(f64::from);
                            let top = wdl.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                            let e = wdl.map(|x| (x - top).exp());
                            let state = (e[0] + 0.5 * e[1]) / (e[0] + e[1] + e[2]);
                            (root.seed, src.pick.is_some(), sigmoid(z), state, src.points)
                        })
                        .collect::<Vec<_>>()
                })
            })
            .collect();
        handles.into_iter().flat_map(|h| h.join().unwrap()).collect()
    });
    let seeds: Vec<u64> = scored.iter().map(|x| x.0).collect();
    let col = |f: &dyn Fn(&(u64, bool, f64, f64, f64)) -> f64| clustered(&scored.iter().map(f).collect::<Vec<_>>(), &seeds);
    let (xm, xm_se) = col(&|x| xent(x.2, x.4));
    let (xs, xs_se) = col(&|x| xent(x.3, x.4));
    let (dx, dx_se) = col(&|x| xent(x.2, x.4) - xent(x.3, x.4));
    let (bm, _) = col(&|x| (x.2 - x.4).powi(2));
    let (bs, _) = col(&|x| (x.3 - x.4).powi(2));
    let (db, db_se) = col(&|x| (x.2 - x.4).powi(2) - (x.3 - x.4).powi(2));
    let n = scored.len() as f64;
    let inside = scored.iter().filter(|x| x.1).count();
    let mean = |f: &dyn Fn(&(u64, bool, f64, f64, f64)) -> f64| scored.iter().map(f).sum::<f64>() / n;
    println!(
        "    searched source outcomes, every held-out root ({} roots, {inside} with the played move among the four): played row by the fitted head cross-entropy {xm:.5} +/- {xm_se:.5}, Brier {bm:.5}; frozen state WDL cross-entropy {xs:.5} +/- {xs_se:.5}, Brier {bs:.5}; head minus WDL cross-entropy {dx:+.5} +/- {dx_se:.5}, Brier {db:+.5} +/- {db_se:.5}; mean head {:.4}, WDL {:.4}, actual {:.4}",
        scored.len(),
        mean(&|x| x.2),
        mean(&|x| x.3),
        mean(&|x| x.4)
    );
    json!({"roots": scored.len(), "played_among_four": inside,
           "fitted_head_played_row": {"cross_entropy": xm, "cross_entropy_se": xm_se, "brier": bm, "mean": mean(&|x| x.2)},
           "frozen_state_wdl": {"cross_entropy": xs, "cross_entropy_se": xs_se, "brier": bs, "mean": mean(&|x| x.3)},
           "head_minus_wdl": {"cross_entropy": dx, "cross_entropy_se": dx_se, "brier": db, "brier_se": db_se},
           "mean_actual": mean(&|x| x.4)})
}

pub fn run(kwg_path: &str, klv_path: &str, net_path: &str, out: &str, corpus: &str, source: Option<&str>, workers: usize) {
    let started = Instant::now();
    let (graph, table) = (std::fs::read(kwg_path).expect("KWG"), std::fs::read(klv_path).expect("KLV2"));
    let (kwg, klv) = (&Kwg::from_bytes(&graph).unwrap(), &Klv::from_bytes(&table).unwrap());
    let net_bytes = std::fs::read(net_path).unwrap_or_else(|e| panic!("{net_path}: {e}"));
    let net = Net::from_bytes(&net_bytes).unwrap_or_else(|e| panic!("{net_path}: {e}"));
    assert!(!net.has_match(), "{net_path} already has a match-point head; this fits one from zero");
    let net_sha = sha256(&net_bytes);
    let hashes = [sha256(&graph), sha256(&table), net_sha.clone()];
    let hashes = [hashes[0].as_str(), hashes[1].as_str(), hashes[2].as_str()];
    let corpus = vec![corpus.to_string()];
    let (train_parts, val_parts) = (terminal::parts(&corpus, "train"), terminal::parts(&corpus, "validation"));
    let src = source.map(Path::new);
    let train = terminal::load(kwg, &train_parts, "train", hashes, src);
    let val = terminal::load(kwg, &val_parts, "validation", hashes, src);
    let shared: std::collections::HashSet<u64> = train.iter().map(|r| r.seed).collect();
    assert!(val.iter().all(|r| !shared.contains(&r.seed)), "a validation game seed also appears in training");
    println!(
        "{net_path} (sha256 {net_sha}): {} train roots from {} parts, {} validation roots from {} parts, {} worlds each; loaded in {:.1}s",
        train.len(),
        train_parts.len(),
        val.len(),
        val_parts.len(),
        terminal::WORLDS,
        started.elapsed().as_secs_f64()
    );
    let t = Instant::now();
    let xt = all_features(&net, &train, workers);
    let xv = all_features(&net, &val, workers);
    println!("  features in {:.1}s on {workers} workers", t.elapsed().as_secs_f64());
    let rows: Vec<[f64; MATCH]> = xt.iter().flat_map(|phi| phi.iter().copied()).collect();
    let targets: Vec<f64> = train.iter().flat_map(|r| r.target()).collect();
    let base_rate = targets.iter().sum::<f64>() / targets.len() as f64;
    let t = Instant::now();
    let (head, iterations) = fit(&rows, &targets, workers);
    println!("  fitted {MATCH} weights on {} candidates in {iterations} Newton steps, {:.1}s (ridge {RIDGE} on standardized features)", rows.len(), t.elapsed().as_secs_f64());
    let mut fitted = Net { layout: net.layout, w: net.w.clone() };
    let l = fitted.layout;
    for (j, v) in head.iter().enumerate() {
        fitted.w[l.match_g + j] = *v as f32;
    }
    assert!(fitted.has_match());
    assert!(fitted.w[..l.match_g] == net.w[..l.match_g], "only the match-point block may change");
    let train_eval = evaluate("train", &train, &xt, &head, base_rate, klv);
    let val_eval = evaluate("validation", &val, &xv, &head, base_rate, klv);

    let source_all = if val.iter().any(|r| r.source.is_some()) { source_all(kwg, &fitted, &net, &val, workers) } else { json!(null) };
    let bytes = fitted.to_bytes();
    let reference = reference(kwg, &fitted, &val);
    let report = json!({
        "command": "net2-readout", "input": net_path, "input_sha256": net_sha, "kwg_sha256": hashes[0], "klv_sha256": hashes[1],
        "train_parts": train_parts, "validation_parts": val_parts, "source": source,
        "fit": {"features": "a*t, t, 1, score, rack-consumed", "target": "mean static terminal match points over 16 worlds",
                "ridge_standardized": RIDGE, "newton_steps": iterations, "base_rate": base_rate},
        "train": train_eval.json, "validation": val_eval.json, "validation_searched_source_all_roots": source_all,
        "head": head.to_vec(), "output_sha256": sha256(&bytes), "output_fingerprint": format!("{:016x}", fitted.fingerprint()),
        "seconds": started.elapsed().as_secs_f64(),
    });
    let write = |suffix: &str, data: &[u8]| {
        let path = format!("{out}{suffix}");
        let dir = Path::new(&path).parent().filter(|p| !p.as_os_str().is_empty()).unwrap_or(Path::new("."));
        let mut file = tempfile::NamedTempFile::new_in(dir).unwrap_or_else(|e| panic!("{path}: {e}"));
        file.write_all(data).unwrap_or_else(|e| panic!("{path}: {e}"));
        file.persist_noclobber(&path).unwrap_or_else(|e| panic!("{path}: {e}"));
        println!("wrote {path}  sha256 {}", sha256(data));
    };
    write(".crabnet", &bytes);
    write(".reference.jsonl", reference.as_bytes());
    write(".report.json", serde_json::to_string_pretty(&report).unwrap().as_bytes());
}
