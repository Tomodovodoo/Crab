//! crab_train net2-check <NWL23.kwg> <shard.crabwarm>
//! crab_train net2-train <NWL23.kwg> <NWL23.klv2> <out prefix> <shard.crabwarm | shard dir>... [options]
//!
//! CRABNET2 (crab_inference/net2.rs) on warm-start shards. Each recorded turn
//! gives both seats' views: the mover's legal-move policy label, and for both
//! the final result, final spread bin and the squares the move covers.
//!
//! net2-check: the f64 reference gradient against finite differences, then the
//! CUDA kernels' losses, gradient and outputs against that reference and
//! against net2::Reference.
//!
//! net2-train keeps the weights with the lowest weighted validation loss and
//! writes <out>.crabnet, <out>.init.crabnet, <out>.reference.jsonl (held-out
//! decisions in net2-heldout's format) and <out>.report.json.
//! Fine-tuning: --init <net.crabnet> starts from a checkpoint (its layers and
//! bins apply) and reports it frozen on the same decisions as the fitted net.
//! --replay N draws N generated static-policy training decisions afresh each
//! epoch, a third from each game phase, beside every searched one. --select
//! searched keeps the epoch with the lowest loss on searched validation games.
//! Held-out results are grouped by who chose the move.
//! Options: --layers N --bins N --epochs N --batch N --lr X --decay X --seed N
//!          --init PATH --replay N --select all|searched
//!          --mix policy,wdl,spread,heat --no-mirror --test --workers N
//!
//! Shards load on --workers threads (default: every processor in the process's
//! affinity mask) and stay on the host as packed records; each step uploads
//! only its batch. Per-epoch lines report examples/s and the GPU phase split.
mod cpu;
mod data;
mod distill;
mod freeze;
mod gpu;
mod match_grade;
mod paired;
mod quartet;
mod readout;
mod stream;
mod terminal;

pub use stream::affinity_processors;

use crate::cpu::log_sum_exp;
use crate::data::{Position, Split};
use crate::{Control, Metrics, hex, max_gap, metrics, sha256};
use crab_core::klv::Klv;
use crab_core::movegen::Kwg;
use crab_inference::fixture::Rng;
use crab_inference::model::{D, SQUARES};
use crab_inference::net2::{F, LAYER, Layout, Net, Reference, spread_bin};
use data::Views;
use gpu::{Outputs, Packed, Timing, Trainer};
use serde_json::json;
use std::sync::Arc;
use std::{io::Write, path::Path, time::Instant};

fn tensors(l: &Layout) -> Vec<(String, usize)> {
    let mut t = vec![("embed".to_string(), l.embed), ("position".into(), l.position)];
    for layer in 0..l.layers {
        let at = l.trunk + layer * LAYER;
        t.extend([(format!("layer{layer}.w_self"), at), (format!("layer{layer}.w_nbr"), at + D * D), (format!("layer{layer}.b"), at + 2 * D * D)]);
    }
    for (name, at) in [
        ("wp1", l.wp1),
        ("bp1", l.bp1),
        ("wp2", l.wp2),
        ("bp2", l.bp2),
        ("placed", l.placed),
        ("exchanged", l.exchanged),
        ("kind", l.kind),
        ("wr", l.wr),
        ("wl", l.wl),
        ("wpq", l.wpq),
        ("bq", l.bq),
        ("leave_v", l.leave_v),
        ("dup_g", l.dup_g),
        ("alpha", l.alpha),
        ("wvg", l.wvg),
        ("wvp", l.wvp),
        ("bv", l.bv),
        ("wwdl", l.wwdl),
        ("bwdl", l.bwdl),
        ("wsp", l.wsp),
        ("bsp", l.bsp),
        ("wheat", l.wheat),
        ("bheat", l.bheat),
        ("match_g", l.match_g),
        ("match_m", l.match_m),
        ("match_b0", l.match_b0),
        ("match_beta", l.match_beta),
        ("match_leave", l.match_leave),
        // klv_beta, last, is fitted before training and has no gradient.
        ("end", l.klv_beta),
    ] {
        t.push((name.into(), at));
    }
    t
}

/// Starting weights: a softmax over raw score at alpha, small random
/// embeddings and heads, zero biases and leave terms.
fn initial_weights(l: &Layout, seed: u64, alpha: f32) -> Vec<f32> {
    let mut rng = Rng::new(seed);
    let mut w = vec![0.0f32; l.len];
    let mut fill = |start: usize, len: usize, scale: f32| {
        for x in &mut w[start..start + len] {
            *x = ((rng.next() >> 40) as f32 / (1u64 << 24) as f32 * 2.0 - 1.0) * scale;
        }
    };
    let fan = |n: usize| (3.0 / n as f32).sqrt();
    fill(l.embed, l.trunk - l.embed, 0.5);
    for layer in 0..l.layers {
        let at = l.trunk + layer * LAYER;
        let scale = fan(2 * D) / (l.layers as f32).sqrt();
        fill(at, D * D, scale);
        fill(at + D * D, D * D, scale / 2.0);
    }
    fill(l.wp1, F * D, fan(F) / 4.0);
    fill(l.wp2, D * D, fan(D));
    fill(l.placed, l.wr - l.placed, 0.05);
    fill(l.wr, l.wpq - l.wr, 0.01);
    fill(l.wpq, D * D, 0.005);
    fill(l.wvg, 2 * D * D, fan(2 * D));
    fill(l.wwdl, 3 * D, 0.05);
    fill(l.wsp, l.bins * D, 0.05);
    fill(l.wheat, D * D, 0.02);
    w[l.alpha] = alpha;
    w
}

fn wide(w: &[f32]) -> Vec<f64> {
    w.iter().map(|&x| f64::from(x)).collect()
}

/// Largest differences of the kernels' policy logits and head logits from the
/// f64 reference and from net2::Reference.
fn output_gaps(l: Layout, w: &[f32], data: &[Position], views: &[Views], ids: &[usize], got: &[Outputs]) -> [f64; 4] {
    let w64 = wide(w);
    let net = Net { layout: l, w: w.to_vec() };
    let mut gaps = [0.0f64; 4];
    for (&id, (logits, heads)) in ids.iter().zip(got) {
        let (p, v) = (&data[id], &views[id]);
        let (want_logits, want_heads) = cpu::outputs(&l, &w64, p, v);
        let inference = Reference::new(&net, &p.board, &p.moves);
        let actor = &v.seats[v.actor];
        let scored: Vec<(u32, f32)> = inference.rows_with_klv(&p.moves, &actor.rack, &actor.x, 0, &p.klv).into_iter().map(|r| (r.0, r.1)).collect();
        assert_eq!(scored.len(), logits.len());
        let f = |x: &[f32]| x.iter().map(|&v| f64::from(v)).collect::<Vec<_>>();
        gaps[0] = gaps[0].max(max_gap(f(logits).into_iter(), want_logits.into_iter()));
        gaps[1] = gaps[1].max(max_gap(f(logits).into_iter(), scored.iter().map(|s| f64::from(s.1))));
        for seat in 0..2 {
            let h = inference.heads(&v.seats[seat].x);
            let theirs: Vec<f32> = h.wdl.iter().chain(&h.spread).chain(&h.heat).copied().collect();
            gaps[2] = gaps[2].max(max_gap(f(&heads[seat]).into_iter(), want_heads[seat].iter().copied()));
            gaps[3] = gaps[3].max(max_gap(f(&heads[seat]).into_iter(), f(&theirs).into_iter()));
        }
    }
    gaps
}

/// Largest relative error of `grad` against central differences of `total`,
/// on the three largest and three random weights of each tensor, taking
/// the closer of two step sizes.
fn finite_differences(names: &[(String, usize)], w: &[f64], grad: &[f64], total: &dyn Fn(&[f64]) -> f64, rng: &mut Rng) -> f64 {
    let mut worst = 0.0f64;
    for pair in names.windows(2) {
        let ((name, start), (_, end)) = (&pair[0], &pair[1]);
        let mut picks: Vec<usize> = (*start..*end).collect();
        picks.sort_by(|&a, &b| grad[b].abs().total_cmp(&grad[a].abs()));
        picks.truncate(3);
        picks.extend((0..3).map(|_| start + rng.below(end - start)));
        let mut tensor_worst = 0.0f64;
        for i in picks {
            // A step that crosses a ReLU kink or drowns a small gradient in
            // rounding spoils one step size, not both.
            let error = [1e-5, 1e-6].map(|h| {
                let mut moved = w.to_vec();
                moved[i] = w[i] + h;
                let up = total(&moved);
                moved[i] = w[i] - h;
                let numeric = (up - total(&moved)) / (2.0 * h);
                // Floor 1e-6: rounding of an O(10) loss over these steps is ~1e-10 absolute.
                (numeric - grad[i]).abs() / (1e-6 + numeric.abs().max(grad[i].abs()))
            });
            tensor_worst = tensor_worst.max(error[0].min(error[1]));
        }
        worst = worst.max(tensor_worst);
        assert!(tensor_worst < 1e-4, "{name}: analytic gradient is {tensor_worst:.2e} from finite differences");
    }
    worst
}

/// Checks the f64 reference against finite differences and, with `gpu`, the kernels against the reference.
fn check(kwg: &Kwg, shard: &str, gpu: bool) {
    let l = Layout::new(8, 51);
    let (all, all_views) = data::load(kwg, &[shard.to_string()]);
    // Small legal lists keep the f64 reference quick.
    // Up to four policy targets and two outcome-only decisions, so both sides of the policy mask are compared.
    let (mut eligible, mut outcome) = (0, 0);
    let (mut data, views): (Vec<Position>, Vec<Views>) = all
        .into_iter()
        .zip(all_views)
        .filter(|(p, v)| {
            if p.moves.len() >= 1500 {
                return false;
            }
            let n = if v.policy { &mut eligible } else { &mut outcome };
            *n += 1;
            *n <= if v.policy { 4 } else { 2 }
        })
        .unzip();
    let mix = [1.0, 0.5, 0.25, 10.0];
    let mut rng = Rng::new(5);
    // Biases and leave terms start at zero; move every weight so each gradient is exercised.
    let mut w: Vec<f32> = initial_weights(&l, 11, 0.05).iter().map(|x| x + ((rng.next() >> 40) as f32 / (1u64 << 24) as f32 - 0.5) * 0.1).collect();
    // The static-equity base: a temperature and per-row leave terms on the packed 1/128 grid.
    w[l.klv_beta] = 0.07;
    for p in &mut data {
        p.klv = (0..p.moves.len()).map(|_| (rng.below(8001) as f32 - 4000.0) / 128.0).collect();
    }
    let batch: Vec<(&Position, &Views)> = data.iter().zip(&views).collect();
    println!("{} decisions ({} policy targets), {} legal rows, {} weights ({} layers, {} bins)", batch.len(), views.iter().filter(|v| v.policy).count(),batch.iter().map(|b| b.0.moves.len()).sum::<usize>(), l.len, l.layers, l.bins);
    let w64 = wide(&w);
    let (loss, grad) = cpu::loss_and_gradient(&l, &w64, &batch, mix);
    let total = |w: &[f64]| {
        let part = cpu::losses(&l, w, &batch);
        (0..4).map(|i| mix[i] * part[i]).sum::<f64>()
    };

    let names = tensors(&l);
    let worst = finite_differences(&names, &w64, &grad, &total, &mut rng);
    println!("f64 analytic gradient against central finite differences (the closer of h = 1e-5 and 1e-6), 6 weights in each of {} tensors: max relative error {worst:.2e}", names.len() - 1);

    // Match head: the same decisions cut to four rows, as counterfactual roots are.
    let four: Vec<Position> = data.iter().map(|p| Position { seed: p.seed, leg: p.leg, ply: p.ply, split: p.split, board: p.board, rack: p.rack, bag: p.bag, moves: p.moves[..4].to_vec(), chosen: 0, klv: Vec::new() }).collect();
    let four_batch: Vec<(&Position, &Views)> = four.iter().zip(&views).collect();
    let points: Vec<Vec<f64>> = four.iter().map(|_| (0..4).map(|_| rng.below(17) as f64 / 16.0).collect()).collect();
    let (match_loss, match_grad) = cpu::match_loss_and_gradient(&l, &w64, &four_batch, &points, 0.0);
    let worst = finite_differences(&names, &w64, &match_grad, &|w| cpu::match_loss(&l, w, &four_batch, &points, 0.0), &mut rng);
    println!("match cross-entropy {match_loss:.5}: analytic gradient against finite differences, max relative error {worst:.2e}");
    // Searched pairs: two rows, with the pair-difference term.
    let two: Vec<Position> = four.iter().map(|p| Position { seed: p.seed, leg: p.leg, ply: p.ply, split: p.split, board: p.board, rack: p.rack, bag: p.bag, moves: p.moves[1..3].to_vec(), chosen: 0, klv: Vec::new() }).collect();
    let two_batch: Vec<(&Position, &Views)> = two.iter().zip(&views).collect();
    let pair_points: Vec<Vec<f64>> = points.iter().map(|y| y[..2].to_vec()).collect();
    let (pair_loss, pair_grad) = cpu::match_loss_and_gradient(&l, &w64, &two_batch, &pair_points, 0.7);
    let worst = finite_differences(&names, &w64, &pair_grad, &|w| cpu::match_loss(&l, w, &two_batch, &pair_points, 0.7), &mut rng);
    println!("pair match loss {pair_loss:.5}: analytic gradient against finite differences, max relative error {worst:.2e}");
    if !gpu {
        println!("net2 f64 check ok; kernels not run");
        return;
    }

    let mut packed = Packed::default();
    for (p, v) in data.iter().zip(&views) {
        packed.push(l.bins, p, v);
    }
    let mut trainer = Trainer::new(l, &w, Arc::new(packed), data.len(), mix.map(|x| x as f32));
    let ids: Vec<usize> = (0..data.len()).collect();
    let (gpu_loss, gpu_grad) = trainer.loss_and_gradient(&ids);
    println!("{}: policy, wdl, spread, heat losses {gpu_loss:.5?} on the kernels, {loss:.5?} on the f64 reference", trainer.name());
    for i in 0..4 {
        assert!((f64::from(gpu_loss[i]) - loss[i]).abs() < 1e-4 * loss[i].abs().max(1.0), "loss {i}");
    }
    let (mut worst_gap, mut worst_name) = (0.0f64, String::new());
    for pair in names.windows(2) {
        let ((name, start), (_, end)) = (&pair[0], &pair[1]);
        let scale = grad[*start..*end].iter().fold(0.0f64, |m, x| m.max(x.abs()));
        let gap = max_gap(gpu_grad[*start..*end].iter().map(|&x| f64::from(x)), grad[*start..*end].iter().copied());
        assert!(gap <= 5e-4 * scale + 1e-7, "{name}: kernel gradient differs by {gap:.2e} at scale {scale:.2e}");
        if gap / (scale + 1e-12) > worst_gap {
            (worst_gap, worst_name) = (gap / (scale + 1e-12), name.clone());
        }
    }
    println!("kernel gradient against the f64 reference: every tensor within 5e-4 of its largest entry; worst is {worst_name} at {worst_gap:.2e}");
    {
        let mut packed = Packed::default();
        for (p, v) in four.iter().zip(&views) {
            packed.push(l.bins, p, v);
        }
        let mut trainer = Trainer::new(l, &w, Arc::new(packed), four.len(), [0.0; 4]);
        trainer.set_quartets(0, vec![[0.0; 4]; four.len()], points.iter().map(|y| std::array::from_fn(|i| y[i] as f32)).collect());
        let (_, gpu_grad) = trainer.loss_and_gradient_on(&ids, gpu::Loss::Quartet { spread: 0.0, outcome: 1.0 });
        let gpu_loss = f64::from(trainer.outcome_loss(ids.len()));
        assert!((gpu_loss - match_loss).abs() < 1e-4, "match loss {gpu_loss} on the kernels, {match_loss} on the f64 reference");
        for pair in names.windows(2) {
            let ((name, start), (_, end)) = (&pair[0], &pair[1]);
            let scale = match_grad[*start..*end].iter().fold(0.0f64, |m, x| m.max(x.abs()));
            let gap = max_gap(gpu_grad[*start..*end].iter().map(|&x| f64::from(x)), match_grad[*start..*end].iter().copied());
            assert!(gap <= 5e-4 * scale + 1e-7, "{name}: kernel match gradient differs by {gap:.2e} at scale {scale:.2e}");
        }
        let mut gap = 0.0f64;
        for ((p, v), got) in four_batch.iter().zip(trainer.match_outputs(&ids)) {
            gap = gap.max(max_gap(got.iter().map(|&x| f64::from(x)), cpu::match_logits(&l, &w64, p, v).into_iter()));
        }
        assert!(gap < 1e-3, "match logits differ by {gap:.2e}");
        println!("match head on the kernels: loss {gpu_loss:.5}, every tensor's gradient within 5e-4 of its largest entry, logits within {gap:.2e}");
    }
    {
        let mut packed = Packed::default();
        for (p, v) in two.iter().zip(&views) {
            packed.push(l.bins, p, v);
        }
        let mut trainer = Trainer::new(l, &w, Arc::new(packed), two.len(), [0.0; 4]);
        trainer.set_outcomes(0, pair_points.iter().map(|y| [y[0] as f32, y[1] as f32, 0.0, 0.0]).collect());
        let (_, gpu_grad) = trainer.loss_and_gradient_on(&ids, gpu::Loss::Outcome { outcome: 1.0, difference: 0.7 });
        let gpu_loss = f64::from(trainer.outcome_loss(ids.len()));
        assert!((gpu_loss - pair_loss).abs() < 1e-4, "pair loss {gpu_loss} on the kernels, {pair_loss} on the f64 reference");
        for pair in names.windows(2) {
            let ((name, start), (_, end)) = (&pair[0], &pair[1]);
            let scale = pair_grad[*start..*end].iter().fold(0.0f64, |m, x| m.max(x.abs()));
            let gap = max_gap(gpu_grad[*start..*end].iter().map(|&x| f64::from(x)), pair_grad[*start..*end].iter().copied());
            assert!(gap <= 5e-4 * scale + 1e-7, "{name}: kernel pair gradient differs by {gap:.2e} at scale {scale:.2e}");
        }
        println!("pair loss on the kernels: {gpu_loss:.5}, every tensor's gradient within 5e-4 of its largest entry");
        // Difference weight 0 and outcome weight 2, as an outcome-only fit with a
        // non-unit weight: the reported loss is the unweighted row cross-entropy
        // and the gradient is twice the reference's.
        let (row_loss, row_grad) = cpu::match_loss_and_gradient(&l, &w64, &two_batch, &pair_points, 0.0);
        let (_, gpu_grad) = trainer.loss_and_gradient_on(&ids, gpu::Loss::Outcome { outcome: 2.0, difference: 0.0 });
        let gpu_loss = f64::from(trainer.outcome_loss(ids.len()));
        assert!((gpu_loss - row_loss).abs() < 1e-4, "outcome-only loss {gpu_loss} on the kernels, {row_loss} on the f64 reference");
        for pair in names.windows(2) {
            let ((name, start), (_, end)) = (&pair[0], &pair[1]);
            let scale = 2.0 * row_grad[*start..*end].iter().fold(0.0f64, |m, x| m.max(x.abs()));
            let gap = max_gap(gpu_grad[*start..*end].iter().map(|&x| f64::from(x)), row_grad[*start..*end].iter().map(|x| 2.0 * x));
            assert!(gap <= 5e-4 * scale + 1e-7, "{name}: outcome-only kernel gradient differs by {gap:.2e} at scale {scale:.2e}");
        }
        println!("outcome-only (difference 0, outcome 2) on the kernels: loss {gpu_loss:.5}, every tensor's gradient within 5e-4 of its largest entry");
    }
    let got = trainer.outputs(&ids);
    let gaps = output_gaps(l, &w, &data, &views, &ids, &got);
    println!(
        "kernel policy logits: max difference {:.2e} from the f64 reference, {:.2e} from net2::Reference; head logits: {:.2e} and {:.2e}",
        gaps[0], gaps[1], gaps[2], gaps[3]
    );
    assert!(gaps.iter().all(|&g| g < 1e-3));
    println!("net2 check ok");
}

/// Held-out quality of every head.
#[derive(Clone, Copy)]
struct Eval {
    policy: Metrics,
    wdl_loss: f64,
    wdl_accuracy: f64,
    spread_loss: f64,
    heat_loss: f64,
}

impl Eval {
    fn total(&self, mix: [f64; 4]) -> f64 {
        mix[0] * self.policy.log_loss + mix[1] * self.wdl_loss + mix[2] * self.spread_loss + mix[3] * self.heat_loss
    }

    fn json(&self) -> serde_json::Value {
        json!({"policy": self.policy.json(), "wdl_log_loss": self.wdl_loss, "wdl_accuracy": self.wdl_accuracy,
               "spread_log_loss": self.spread_loss, "heat_bce_per_square": self.heat_loss})
    }
}

impl std::fmt::Display for Eval {
    fn fmt(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        write!(
            f,
            "policy {}  wdl {:.4} ({:4.1}%)  spread {:.4}  heat {:.5}",
            self.policy,
            self.wdl_loss,
            100.0 * self.wdl_accuracy,
            self.spread_loss,
            self.heat_loss
        )
    }
}

fn bce(x: f64, y: bool) -> f64 {
    x.max(0.0) - if y { x } else { 0.0 } + (-x.abs()).exp().ln_1p()
}

/// Scores per-decision policy logits and per-seat head logits against the labels.
fn score(l: &Layout, data: &[Position], views: &[Views], ids: &[usize], outputs: &[(Vec<f64>, [Vec<f64>; 2])]) -> Eval {
    let policy = metrics(outputs.iter().zip(ids).map(|(o, &id)| (&o.0[..], data[id].chosen)));
    score_heads(l, views, ids, policy, |k, seat| &outputs[k].1[seat])
}

/// Scores head logits for decision `ids[k]` and seat, given the policy statistics.
fn score_heads<'a>(l: &Layout, views: &[Views], ids: &[usize], policy: Metrics, head: impl Fn(usize, usize) -> &'a [f64]) -> Eval {
    let (mut wdl, mut hit, mut spread, mut heat, mut labelled) = (0.0, 0.0, 0.0, 0.0, 0usize);
    for (k, &id) in ids.iter().enumerate() {
        for (i, seat) in views[id].seats.iter().enumerate() {
            let head = head(k, i);
            let (w, s, h) = (&head[..3], &head[3..3 + l.bins], &head[3 + l.bins..]);
            wdl += log_sum_exp(w) - w[seat.wdl()];
            // Classes tied with the best share the credit.
            if w.iter().all(|&x| x <= w[seat.wdl()]) {
                hit += 1.0 / w.iter().filter(|&&x| x == w[seat.wdl()]).count() as f64;
            }
            spread += log_sum_exp(s) - s[spread_bin(seat.spread, l.bins)];
            if let Some(target) = &seat.heat {
                heat += (0..SQUARES).map(|q| bce(h[q], target[q])).sum::<f64>() / SQUARES as f64;
                labelled += 1;
            }
        }
    }
    let seats = 2.0 * ids.len() as f64;
    Eval { policy, wdl_loss: wdl / seats, wdl_accuracy: hit / seats, spread_loss: spread / seats, heat_loss: heat / labelled.max(1) as f64 }
}

fn evaluate(trainer: &mut Trainer, l: &Layout, data: &[Position], views: &[Views], ids: &[usize]) -> Eval {
    let f = |x: Vec<f32>| x.into_iter().map(f64::from).collect::<Vec<f64>>();
    let outputs: Vec<_> = trainer.outputs(ids).into_iter().map(|(logits, heads)| (f(logits), heads.map(f))).collect();
    score(l, data, views, ids, &outputs)
}

/// Golden-section search on log beta with the full statistics pass, as the
/// control was fitted before `Control::fit_on`. Kept to measure against.
fn golden_beta(c: &Control, data: &[Position], ids: &[usize]) -> f64 {
    let loss = |x: f64| c.at(data, ids, x.exp()).log_loss;
    let ratio = (5f64.sqrt() - 1.0) / 2.0;
    let (mut lo, mut hi) = (0.001f64.ln(), 10f64.ln());
    let (mut a, mut b) = (hi - ratio * (hi - lo), lo + ratio * (hi - lo));
    let (mut fa, mut fb) = (loss(a), loss(b));
    for _ in 0..40 {
        if fa < fb {
            (hi, b, fb) = (b, a, fa);
            a = hi - ratio * (hi - lo);
            fa = loss(a);
        } else {
            (lo, a, fa) = (a, b, fb);
            b = lo + ratio * (hi - lo);
            fb = loss(b);
        }
    }
    ((lo + hi) / 2.0).exp()
}

/// Times both control fits on the training split of real shards and compares
/// the fitted inverse temperatures and log losses.
fn control_bench(kwg: &Kwg, klv: &Klv, shards: &[String], workers: usize) {
    let loaded = stream::load(kwg, klv, shards, 51, false, workers);
    let data = loaded.data;
    let train: Vec<usize> = (0..data.len()).filter(|&i| data[i].split == Split::Train).collect();
    let rows: usize = train.iter().map(|&i| loaded.equity[i].len()).sum();
    println!("{} training decisions, {rows} legal rows, loaded in {:.1}s; {} threads", train.len(), loaded.seconds, stream::affinity_processors());
    for (name, values) in [("score + KLV2 leave", loaded.equity), ("score only", loaded.raw)] {
        let c = Control { name, values, beta: 0.0 };
        let t = Instant::now();
        let new = c.fit_on(&data, &train);
        let new_seconds = t.elapsed().as_secs_f64();
        let t = Instant::now();
        let old = golden_beta(&c, &data, &train);
        let old_seconds = t.elapsed().as_secs_f64();
        let (old_loss, new_loss) = (c.at(&data, &train, old).log_loss, c.at(&data, &train, new).log_loss);
        println!(
            "{name}: golden section {old_seconds:.2}s, beta {old:.12}, log loss {old_loss:.12}; Newton {new_seconds:.2}s, beta {new:.12}, log loss {new_loss:.12}; beta differs by {:.1e} relative",
            (new - old).abs() / old
        );
        assert!((new - old).abs() <= 1e-6 * old && new_loss <= old_loss + 1e-12);
    }
}

struct Options {
    layers: usize,
    bins: usize,
    epochs: usize,
    batch: usize,
    lr: f32,
    decay: f32,
    seed: u64,
    mix: [f64; 4],
    mirror: bool,
    test: bool,
    workers: usize,
    init: Option<String>,
    replay: Option<usize>,
    select_searched: bool,
}

fn timing_line(t: &Timing, seconds: f64) -> String {
    let n = t.steps.max(1) as f64;
    format!(
        "{:.0} decisions/s, {:.0} legal rows/s; per step ms: wall {:.2}, gather {:.2} ({} overlapped), wait {:.2}, upload {:.3}, forward {:.2}, backward {:.2}, adam {:.3}; {:.1} MB/step uploaded",
        t.decisions as f64 / seconds,
        t.rows as f64 / seconds,
        t.step_ms / n,
        t.gather_ms / n,
        t.gathers_overlapped,
        t.wait_ms / n,
        t.upload_ms / n,
        t.forward_ms / n,
        t.backward_ms / n,
        t.adam_ms / n,
        t.upload_bytes as f64 / n / 1e6
    )
}

fn timing_json(t: &Timing, seconds: f64) -> serde_json::Value {
    let n = t.steps.max(1) as f64;
    json!({
        "steps": t.steps, "decisions": t.decisions, "legal_rows": t.rows, "seconds": seconds,
        "decisions_per_second": t.decisions as f64 / seconds,
        "ms_per_step": {"wall": t.step_ms / n, "gather": t.gather_ms / n, "wait": t.wait_ms / n, "upload": t.upload_ms / n,
                        "forward": t.forward_ms / n, "backward": t.backward_ms / n, "adam": t.adam_ms / n},
        "gathers_overlapped": t.gathers_overlapped, "upload_bytes_per_step": t.upload_bytes as f64 / n,
    })
}

fn train(kwg: &Kwg, klv: &Klv, out: &str, shards: &[String], o: &Options) {
    for suffix in [".crabnet", ".init.crabnet", ".reference.jsonl", ".report.json"] {
        let path = format!("{out}{suffix}");
        assert!(!Path::new(&path).try_exists().expect("check output path"), "output already exists: {path}");
    }
    // Exclusive wall-clock stages; each mark closes the stage that just ran.
    let mut clock = Instant::now();
    let mut stages: Vec<(&str, f64)> = Vec::new();
    let mut mark = |name: &'static str, stages: &mut Vec<(&str, f64)>| {
        stages.push((name, clock.elapsed().as_secs_f64()));
        clock = Instant::now();
    };
    let warm = o.init.as_ref().map(|path| Net::load(std::path::Path::new(path)).unwrap_or_else(|e| panic!("{e}")));
    let l = warm.as_ref().map_or_else(|| Layout::new(o.layers, o.bins), |net| net.layout);
    let loaded = stream::load(kwg, klv, shards, l.bins, o.mirror, o.workers);
    let (data, views) = (loaded.data, loaded.views);
    let packed = Arc::new(loaded.packed);
    let recorded = data.len();
    let split = |s: Split| -> Vec<usize> { (0..recorded).filter(|&i| data[i].split == s).collect() };
    let (train_ids, val_ids, test_ids) = (split(Split::Train), split(Split::Validation), split(Split::Test));
    let seeds = |ids: &[usize]| -> Vec<u64> {
        let mut s: Vec<u64> = ids.iter().map(|&i| data[i].seed).collect();
        s.sort_unstable();
        s.dedup();
        s
    };
    let (train_seeds, val_seeds, test_seeds) = (seeds(&train_ids), seeds(&val_ids), seeds(&test_ids));
    assert!(
        train_seeds.iter().all(|s| !val_seeds.contains(s) && !test_seeds.contains(s)) && val_seeds.iter().all(|s| !test_seeds.contains(s)),
        "a seed appears in two splits"
    );
    assert!(!train_ids.is_empty() && !val_ids.is_empty(), "need training and validation decisions");
    // Mirrors follow the recorded decisions in training order.
    assert!(loaded.mirrors == 0 || loaded.mirrors == train_ids.len());
    let is_static = |i: usize| views[i].teacher == crab_core::warm::KLV;
    let mut always = Vec::new();
    // Static training decisions by phase of the game: early, middle, late bag.
    let mut pool: [Vec<usize>; 3] = Default::default();
    for (k, &i) in train_ids.iter().enumerate() {
        if o.replay.is_some() && is_static(i) {
            pool[if data[i].bag >= 58 { 0 } else if data[i].bag >= 29 { 1 } else { 2 }].push(i);
            continue;
        }
        always.push(i);
        if loaded.mirrors > 0 {
            always.push(recorded + k);
        }
    }
    let replay = o.replay.unwrap_or(0).min(pool.iter().map(Vec::len).sum());
    let epoch_size = always.len() + replay;
    assert!(epoch_size > 0, "nothing to fit");
    let rows = packed.total_rows();
    println!(
        "decisions: {} train ({} seeds), {} validation ({} seeds), {} test ({} seeds), two views each; {} mirrored training copies; {rows} legal rows; loaded on {} workers in {:.1}s; packed {:.2} GB on the host, peak working set {:.2} GB",
        train_ids.len(),
        train_seeds.len(),
        val_ids.len(),
        val_seeds.len(),
        test_ids.len(),
        test_seeds.len(),
        loaded.mirrors,
        loaded.workers,
        loaded.seconds,
        packed.bytes() as f64 / 1e9,
        stream::peak_working_set() as f64 / 1e9
    );
    let load_seconds = loaded.seconds;
    mark("load", &mut stages);
    let (equity, raw) = (loaded.equity, loaded.raw);
    let controls = [Control::fit("score + KLV2 leave", equity, &data, &train_ids), Control::fit("score only", raw, &data, &train_ids)];
    // Each control gets one temperature fitted on searched training decisions
    // and one on static ones; a held-out group uses the one for its kind.
    let searched_train: Vec<usize> = train_ids.iter().copied().filter(|&i| !is_static(i)).collect();
    let static_train: Vec<usize> = train_ids.iter().copied().filter(|&i| is_static(i)).collect();
    let betas: Vec<[f64; 2]> = controls
        .iter()
        .map(|c| [&searched_train, &static_train].map(|ids| if ids.is_empty() { c.beta } else { c.fit_on(&data, ids) }))
        .collect();

    mark("control fitting", &mut stages);
    // Head controls ignore the position: training-split class frequencies.
    let train_seats = || train_ids.iter().flat_map(|&i| &views[i].seats);
    let mut wdl_prior = [1.0f64; 3];
    let mut spread_prior = vec![1.0f64; l.bins];
    let (mut covered, mut squares) = (0.0f64, 0.0f64);
    for seat in train_seats() {
        wdl_prior[seat.wdl()] += 1.0;
        spread_prior[spread_bin(seat.spread, l.bins)] += 1.0;
        if let Some(h) = &seat.heat {
            covered += h.iter().filter(|&&x| x).count() as f64;
            squares += SQUARES as f64;
        }
    }
    let rate = covered / squares;
    let prior_head: Vec<f64> = wdl_prior.iter().chain(&spread_prior).map(|c| c.ln()).chain(std::iter::repeat_n((rate / (1.0 - rate)).ln(), SQUARES)).collect();

    // Held-out decisions are reported by who chose the move.
    let by_teacher = |ids: &[usize], klv: bool| -> Vec<usize> { ids.iter().copied().filter(|&i| is_static(i) == klv).collect() };
    let by_policy = |ids: &[usize], policies: &[u8]| -> Vec<usize> { ids.iter().copied().filter(|&i| policies.contains(&views[i].teacher)).collect() };
    // warm.rs policy ids: 0 static, 1 Macondo and 2 MAGPIE search, 3 and 4
    // their static backups when search returned no move, 5 Crab search.
    let kinds: [(&str, &[u8]); 4] = [("external", &[1, 2]), ("backup", &[3, 4]), ("crab", &[5]), ("static", &[0])];
    let mut groups = vec![("train".to_string(), train_ids.clone())];
    for (split, ids) in [("val", &val_ids), ("test", &test_ids)] {
        if split == "val" || o.test {
            groups.extend(kinds.iter().map(|(kind, policies)| (format!("{split} {kind}"), by_policy(ids, policies))));
        }
    }
    let select_ids = if o.select_searched { by_teacher(&val_ids, false) } else { val_ids.clone() };
    assert!(!select_ids.is_empty(), "no validation decisions to select on");
    let splits: Vec<(&str, &Vec<usize>)> = groups.iter().filter(|g| !g.1.is_empty()).map(|g| (g.0.as_str(), &g.1)).collect();
    let mut report = serde_json::Map::new();
    let mut table = |name: &str, evals: Vec<Eval>| {
        let mut by_split = serde_json::Map::new();
        for ((split, _), e) in splits.iter().zip(evals) {
            println!("  {name:<32} {split:<13} {:>6}  {e}", e.policy.count);
            by_split.insert((*split).into(), e.json());
        }
        report.insert(name.into(), by_split.into());
    };
    let init = warm.map_or_else(|| initial_weights(&l, o.seed, controls[1].beta as f32), |net| net.w);
    let start_name = if o.init.is_some() { "frozen warm start" } else { "initialized model" };
    let mut trainer = Trainer::new(l, &init, packed.clone(), o.batch, o.mix.map(|x| x as f32));
    let (cap_batch, cap_rows) = trainer.capacity();
    println!(
        "before training ({}, {} weights, {} layers, {} bins; batch capacity {cap_batch} decisions, {cap_rows} rows; {:.1} MiB on the device):",
        trainer.name(),
        l.len,
        l.layers,
        l.bins,
        trainer.device_bytes() as f64 / 1048576.0
    );
    table(start_name, splits.iter().map(|(_, ids)| evaluate(&mut trainer, &l, &data, &views, ids)).collect());
    for (c, beta) in controls.iter().zip(&betas) {
        // Policy from the control; heads from the training-split priors.
        let eval = |ids: &Vec<usize>| {
            let policy = c.at_each(&data, ids, |id| beta[usize::from(is_static(id))]);
            score_heads(&l, &views, ids, policy, |_, _| &prior_head)
        };
        table(&format!("{}, prior heads", c.name), splits.iter().map(|(_, ids)| eval(ids)).collect());
    }

    mark("pre-fit evaluation", &mut stages);
    let mut rng = Rng::new(o.seed ^ 0x5eed);
    let steps_per_epoch = epoch_size.div_ceil(o.batch);
    let total_steps = (o.epochs * steps_per_epoch) as f32;
    let mut best = (f64::INFINITY, 0, init.clone());
    let mut step = 0;
    let train_start = Instant::now();
    let sampler = stream::GpuSampler::start(200);
    let mut epochs_json = Vec::new();
    for epoch in 1..=o.epochs {
        let mut fit_ids = always.clone();
        // Replay: a fresh draw without replacement, a third from each phase.
        // What a short phase cannot supply comes from the others, so exactly
        // `replay` decisions are drawn.
        let mut take: [usize; 3] = std::array::from_fn(|k| (replay / 3 + usize::from(k < replay % 3)).min(pool[k].len()));
        let mut short = replay - take.iter().sum::<usize>();
        for (k, phase) in pool.iter_mut().enumerate() {
            let extra = short.min(phase.len() - take[k]);
            take[k] += extra;
            short -= extra;
            for i in 0..take[k] {
                let j = i + rng.below(phase.len() - i);
                phase.swap(i, j);
            }
            fit_ids.extend(&phase[..take[k]]);
        }
        assert!(fit_ids.len() == epoch_size, "replay draw came up short");
        for i in (1..fit_ids.len()).rev() {
            fit_ids.swap(i, rng.below(i + 1));
        }
        let mut running = [0.0f64; 4];
        let (fit_start, before) = (Instant::now(), trainer.timing);
        let batches: Vec<&[usize]> = fit_ids.chunks(o.batch).collect();
        for (j, &batch) in batches.iter().enumerate() {
            // Linear warm-up over the first epoch, then cosine decay to zero.
            let progress = step as f32 / total_steps;
            let lr = o.lr * (step as f32 / steps_per_epoch as f32).min(1.0) * 0.5 * (1.0 + (std::f32::consts::PI * progress).cos());
            let loss = trainer.step(batch, batches.get(j + 1).copied(), lr, o.decay);
            for i in 0..4 {
                running[i] += f64::from(loss[i]) * batch.len() as f64 / fit_ids.len() as f64;
            }
            step += 1;
        }
        let fit_seconds = fit_start.elapsed().as_secs_f64();
        let mut t = trainer.timing;
        for (a, b) in [(&mut t.gather_ms, before.gather_ms), (&mut t.wait_ms, before.wait_ms), (&mut t.upload_ms, before.upload_ms), (&mut t.forward_ms, before.forward_ms), (&mut t.backward_ms, before.backward_ms), (&mut t.adam_ms, before.adam_ms), (&mut t.step_ms, before.step_ms)] {
            *a -= b;
        }
        (t.steps, t.decisions, t.rows, t.upload_bytes, t.gathers_overlapped) = (t.steps - before.steps, t.decisions - before.decisions, t.rows - before.rows, t.upload_bytes - before.upload_bytes, t.gathers_overlapped - before.gathers_overlapped);
        println!("  epoch {epoch} fit: {:.1}s, {}", fit_seconds, timing_line(&t, fit_seconds));
        epochs_json.push(timing_json(&t, fit_seconds));
        let val = evaluate(&mut trainer, &l, &data, &views, &select_ids);
        println!(
            "epoch {epoch:>3}  fit policy {:.4} wdl {:.4} spread {:.4} heat {:.5}  selection validation {val}  [{:.0}s, {:.0} decisions/s fitting]",
            running[0],
            running[1],
            running[2],
            running[3],
            train_start.elapsed().as_secs_f64(),
            fit_ids.len() as f64 / fit_seconds
        );
        assert!(val.total(o.mix).is_finite(), "training diverged");
        if val.total(o.mix) < best.0 {
            best = (val.total(o.mix), epoch, trainer.weights());
        }
    }
    let train_seconds = train_start.elapsed().as_secs_f64();
    let gpu = sampler.stop();
    let fit_timing = trainer.timing;
    let device_mib = trainer.device_bytes() as f64 / 1048576.0;
    println!(
        "training: {train_seconds:.1}s for {} epochs; {}; GPU utilization sampled every 200 ms over {} samples: mean {:.1}%, peak {:.0}%; device memory in use peak {:.0} MiB (all processes), trainer allocation {device_mib:.1} MiB; host peak working set {:.2} GB",
        o.epochs,
        timing_line(&fit_timing, fit_timing.step_ms / 1e3),
        gpu.samples,
        gpu.mean_util,
        gpu.peak_util,
        gpu.peak_mib,
        stream::peak_working_set() as f64 / 1e9
    );
    let (_, best_epoch, trained) = best;
    drop(trainer);
    mark("training and per-epoch validation", &mut stages);

    // Reload the kept weights so every reported number comes from the written checkpoint.
    let mut trainer = Trainer::new(l, &trained, packed.clone(), o.batch, o.mix.map(|x| x as f32));
    println!("after training, epoch {best_epoch} of {} by weighted loss on {} validation decisions:", o.epochs, if o.select_searched { "searched" } else { "all" });
    table("trained model", splits.iter().map(|(_, ids)| evaluate(&mut trainer, &l, &data, &views, ids)).collect());

    mark("final evaluation", &mut stages);
    let trained_bytes = Net { layout: l, w: trained.clone() }.to_bytes();
    let init_bytes = Net { layout: l, w: init }.to_bytes();
    let write = |suffix: &str, bytes: &[u8]| {
        let path = format!("{out}{suffix}");
        // A reader never sees a partly written file.
        let dir = Path::new(&path).parent().filter(|p| !p.as_os_str().is_empty()).unwrap_or(Path::new("."));
        let mut file = tempfile::NamedTempFile::new_in(dir).unwrap_or_else(|e| panic!("{path}: {e}"));
        file.write_all(bytes).unwrap_or_else(|e| panic!("{path}: {e}"));
        file.persist_noclobber(&path).unwrap_or_else(|e| panic!("{path}: {e}"));
        println!("wrote {path}  sha256 {}", sha256(bytes));
    };
    write(".crabnet", &trained_bytes);
    write(".init.crabnet", &init_bytes);

    mark("checkpoint", &mut stages);
    // Reference decisions: every held-out arena decision and an even sample of
    // up to 256 generated ones. The f64 forward is too slow for all of them.
    let held: Vec<usize> = val_ids.iter().chain(&test_ids).copied().collect();
    let generated = by_teacher(&held, true);
    let mut held_out = by_teacher(&held, false);
    held_out.extend(generated.iter().step_by(generated.len().div_ceil(256).max(1)));
    let got = trainer.outputs(&held_out);
    let gaps = output_gaps(l, &trained, &data, &views, &held_out, &got);
    println!(
        "reference kernel policy logits: max difference {:.2e} from the f64 reference, {:.2e} from net2::Reference; head logits: {:.2e} and {:.2e}",
        gaps[0], gaps[1], gaps[2], gaps[3]
    );
    let bits = |x: &[f32]| x.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
    let mut lines = String::new();
    for ((logits, heads), &id) in got.iter().zip(&held_out) {
        let (p, v) = (&data[id], &views[id]);
        let head = &heads[v.actor];
        let line = json!({
            "seed": p.seed, "leg": p.leg, "ply": p.ply,
            "split": if p.split == Split::Test { "test" } else { "validation" },
            "board": hex(&p.board), "rack": p.rack.to_vec(), "bag": p.bag, "chosen": p.chosen,
            "features": bits(&v.seats[v.actor].x),
            "scores": p.moves.iter().map(|m| m.score).collect::<Vec<_>>(),
            "logits": bits(logits),
            "wdl": bits(&head[..3]), "spread": bits(&head[3..3 + l.bins]), "heat": bits(&head[3 + l.bins..]),
        });
        lines += &format!("{line}\n");
    }
    write(".reference.jsonl", lines.as_bytes());
    mark("references", &mut stages);
    let total: f64 = stages.iter().map(|s| s.1).sum();
    println!("stages (s): {}; total {total:.1}", stages.iter().map(|(name, s)| format!("{name} {s:.1}")).collect::<Vec<_>>().join(", "));
    let summary = json!({
        "stage_seconds": stages.iter().map(|(name, s)| (name.to_string(), json!(s))).collect::<serde_json::Map<_, _>>(),
        "checkpoint_sha256": sha256(&trained_bytes),
        "init_sha256": sha256(&init_bytes),
        "reference_sha256": sha256(lines.as_bytes()),
        "weights": l.len, "layers": l.layers, "bins": l.bins,
        "shards": shards,
        "train_seeds": train_seeds, "validation_seeds": val_seeds, "test_seeds": test_seeds,
        "mirrored_training_copies": loaded.mirrors,
        "load": {"workers": loaded.workers, "seconds": load_seconds, "packed_host_bytes": packed.bytes()},
        "throughput": {"epochs": epochs_json, "total": timing_json(&fit_timing, fit_timing.step_ms / 1e3)},
        "gpu_samples": {"interval_ms": 200, "samples": gpu.samples, "mean_util_percent": gpu.mean_util, "peak_util_percent": gpu.peak_util, "peak_device_mib_all_processes": gpu.peak_mib},
        "trainer_device_mib": device_mib,
        "peak_working_set_bytes": stream::peak_working_set(),
        "legal_rows": rows,
        "reference_decisions": held_out.len(),
        "warm_start": o.init, "replay_static_decisions_per_epoch": o.replay, "decisions_per_epoch": epoch_size,
        "selection": if o.select_searched { "searched validation" } else { "all validation" },
        "epochs": o.epochs, "best_epoch": best_epoch, "batch": o.batch, "lr": o.lr, "decay": o.decay, "seed": o.seed,
        "loss_weights": {"policy": o.mix[0], "wdl": o.mix[1], "spread": o.mix[2], "heat": o.mix[3]},
        "train_seconds": train_seconds,
        "policy_control_inverse_temperature": {"score + KLV2 leave": {"searched": betas[0][0], "static": betas[0][1]}, "score only": {"searched": betas[1][0], "static": betas[1][1]}},
        "held_out_max_difference": {"policy_f64": gaps[0], "policy_net2_reference": gaps[1], "heads_f64": gaps[2], "heads_net2_reference": gaps[3]},
        "metrics": report,
    });
    write(".report.json", serde_json::to_string_pretty(&summary).unwrap().as_bytes());
}

/// A directory argument stands for its .crabwarm shards in name order.
fn expand(args: &[String]) -> Vec<String> {
    let mut out = Vec::new();
    for a in args {
        if std::path::Path::new(a).is_dir() {
            let mut found: Vec<String> = std::fs::read_dir(a)
                .unwrap()
                .map(|e| e.unwrap().path())
                .filter(|p| p.extension().is_some_and(|x| x == "crabwarm"))
                .map(|p| p.to_string_lossy().into_owned())
                .collect();
            found.sort();
            assert!(!found.is_empty(), "{a}: no .crabwarm shards");
            out.extend(found);
        } else {
            out.push(a.clone());
        }
    }
    out
}

pub fn run(args: &[String]) {
    if args.first().is_some_and(|a| a == "net2-quartet") {
        return quartet::run(args);
    }
    if args.first().is_some_and(|a| a == "net2-paired") {
        return paired::run(args);
    }
    let mut o = Options { layers: 8, bins: 51, epochs: 8, batch: 32, lr: 1e-3, decay: 1.0, seed: 1, mix: [1.0, 0.5, 0.25, 10.0], mirror: true, test: false, workers: stream::affinity_processors(), init: None, replay: None, select_searched: false };
    let mut plain = Vec::new();
    let mut it = args.iter();
    while let Some(a) = it.next() {
        let mut value = |name: &str| it.next().unwrap_or_else(|| panic!("{name} needs a value")).as_str();
        match a.as_str() {
            "--layers" => o.layers = value("--layers").parse().unwrap(),
            "--bins" => o.bins = value("--bins").parse().unwrap(),
            "--epochs" => o.epochs = value("--epochs").parse().unwrap(),
            "--batch" => o.batch = value("--batch").parse().unwrap(),
            "--lr" => o.lr = value("--lr").parse().unwrap(),
            "--decay" => o.decay = value("--decay").parse().unwrap(),
            "--seed" => o.seed = value("--seed").parse().unwrap(),
            "--mix" => {
                let parts: Vec<f64> = value("--mix").split(',').map(|x| x.parse().unwrap()).collect();
                o.mix = parts.try_into().expect("--mix takes policy,wdl,spread,heat");
            }
            "--init" => o.init = Some(value("--init").to_string()),
            "--replay" => o.replay = Some(value("--replay").parse().unwrap()),
            "--select" => {
                o.select_searched = match value("--select") {
                    "searched" => true,
                    "all" => false,
                    other => panic!("--select takes all or searched, not {other}"),
                }
            }
            "--no-mirror" => o.mirror = false,
            "--test" => o.test = true,
            "--workers" => o.workers = value("--workers").parse().unwrap(),
            _ => plain.push(a.clone()),
        }
    }
    let kwg = |path: &str| Kwg::from_bytes(&std::fs::read(path).expect("KWG")).unwrap();
    let shards = expand;
    match plain.first().map(String::as_str) {
        Some("net2-control-bench") if plain.len() >= 4 => {
            let klv = Klv::from_bytes(&std::fs::read(&plain[2]).expect("KLV2")).unwrap();
            control_bench(&kwg(&plain[1]), &klv, &shards(&plain[3..]), o.workers)
        }
        Some("net2-check") if plain.len() == 3 => check(&kwg(&plain[1]), &plain[2], true),
        Some("net2-check-cpu") if plain.len() == 3 => check(&kwg(&plain[1]), &plain[2], false),
        Some("net2-load") if plain.len() >= 4 => {
            let klv = Klv::from_bytes(&std::fs::read(&plain[2]).expect("KLV2")).unwrap();
            let list = shards(&plain[3..]);
            let l = stream::load(&kwg(&plain[1]), &klv, &list, o.bins, o.mirror, o.workers);
            println!(
                "{} shards on {} workers in {:.1}s: {} recorded decisions + {} mirrors, {} legal rows, packed {:.2} GB; peak working set {:.2} GB",
                list.len(),
                l.workers,
                l.seconds,
                l.data.len(),
                l.mirrors,
                l.packed.total_rows(),
                l.packed.bytes() as f64 / 1e9,
                stream::peak_working_set() as f64 / 1e9
            );
        }
        Some("net2-readout") if plain.len() == 6 || plain.len() == 7 => {
            readout::run(&plain[1], &plain[2], &plain[3], &plain[4], &plain[5], plain.get(6).map(String::as_str), o.workers)
        }
        Some("net2-match-grade") if plain.len() >= 6 => match_grade::run(&kwg(&plain[1]), &plain[2], &plain[3], &plain[4], &plain[5..]),
        Some("net2-train") if plain.len() >= 5 => {
            let inputs = shards(&plain[4..]);
            crate::data::reject_mixed_policy_input(&inputs);
            let klv = Klv::from_bytes(&std::fs::read(&plain[2]).expect("KLV2")).unwrap();
            train(&kwg(&plain[1]), &klv, &plain[3], &inputs, &o)
        }
        Some("net2-freeze") if plain.len() >= 3 => {
            let mut need = 50_000;
            let mut snapshot = false;
            let mut rest = plain[3..].iter();
            while let Some(x) = rest.next() {
                match x.as_str() {
                    "--need" => need = rest.next().expect("--need needs a value").parse().unwrap(),
                    "--snapshot" => snapshot = true,
                    other => panic!("net2-freeze: unknown argument {other}"),
                }
            }
            freeze::run(&plain[1], &plain[2], need, snapshot)
        }
        Some("net2-distill") if plain.len() >= 4 => {
            let klv = Klv::from_bytes(&std::fs::read(&plain[2]).expect("KLV2")).unwrap();
            let mut a = distill::Args { train: Vec::new(), validation: Vec::new(), window: 4, dry_run: false, count_only: false, check: false, min_policy: 50_000, klv_residual: false };
            let (mut listed, mut listed_validation) = (Vec::new(), Vec::new());
            let mut list: Option<&mut Vec<String>> = None;
            let mut rest = plain[4..].iter();
            while let Some(x) = rest.next() {
                match x.as_str() {
                    "--train" => list = Some(&mut a.train),
                    "--validation" => list = Some(&mut a.validation),
                    flag @ ("--train-list" | "--validation-list") => {
                        let file = rest.next().unwrap_or_else(|| panic!("{flag} needs a file"));
                        let paths = std::fs::read_to_string(file).unwrap_or_else(|e| panic!("{file}: {e}")).lines().map(str::trim).filter(|l| !l.is_empty()).map(String::from).collect::<Vec<_>>();
                        if flag == "--train-list" { listed.extend(paths) } else { listed_validation.extend(paths) }
                    }
                    "--window" => a.window = rest.next().expect("--window needs a value").parse().unwrap(),
                    "--dry-run" => a.dry_run = true,
                    "--count" => a.count_only = true,
                    "--check" => a.check = true,
                    "--klv-residual" => a.klv_residual = true,
                    "--min-policy" => a.min_policy = rest.next().expect("--min-policy needs a value").parse().unwrap(),
                    _ => list.as_mut().unwrap_or_else(|| panic!("{x}: shards follow --train or --validation")).push(x.clone()),
                }
            }
            (a.train, a.validation) = (shards(&a.train), shards(&a.validation));
            a.train.extend(listed);
            a.validation.extend(listed_validation);
            distill::run(&kwg(&plain[1]), &klv, &plain[3], &a, &o)
        }
        _ => panic!("usage: crab_train net2-check <kwg> <shard> | net2-load <kwg> <klv2> <shard>... | net2-train <kwg> <klv2> <out> <shard>... | net2-freeze <mixed-cap root> <out list> [--need N] [--snapshot] | net2-distill <kwg> <klv2> <out> --train <shard>... | --train-list <file>, --validation <shard>... | --validation-list <file> [--window N] [--min-policy N] [--klv-residual] [--count | --dry-run | --check]"),
    }
}
