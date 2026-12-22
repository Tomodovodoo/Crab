//! crab_train check <NWL23.kwg> <corpus dir> <labels.jsonl>
//! crab_train train <NWL23.kwg> <NWL23.klv2> <corpus dir> <out prefix> <labels.jsonl>... [options]
//!
//! check: the double-precision reference gradient against finite differences,
//! then the CUDA kernels' logits and gradient against that reference and
//! against crab_inference's expanded scorer.
//!
//! train: listwise cross-entropy on the row the arena engine played, over the
//! complete legal list. Keeps the weights with the lowest validation loss and
//! writes <out>.crabpol, <out>.init.crabpol, <out>.reference.jsonl (held-out
//! decisions with their logits) and <out>.report.json.
//! Test-split metrics are computed only with --test, so tuning runs never see them.
//! Options: --epochs N --batch N --lr X --decay X --seed N --no-mirror --test
mod cpu;
mod data;
mod counterfactual;
mod gpu;
mod net2;

use crab_core::klv::Klv;
use crab_core::movegen::Kwg;
use crab_inference::fixture::Rng;
use crab_inference::model::{D, LAYOUT as L, Reference, Weights};
use data::{Position, Split};
use gpu::Trainer;
use serde_json::json;
use sha2::{Digest, Sha256};
use std::path::Path;
use std::time::Instant;

const TENSORS: [(&str, usize); 18] = [
    ("embed", L.embed),
    ("position", L.position),
    ("w1_self", L.w1_self),
    ("w1_nbr", L.w1_nbr),
    ("b1", L.b1),
    ("w2_self", L.w2_self),
    ("w2_nbr", L.w2_nbr),
    ("b2", L.b2),
    ("placed", L.placed),
    ("exchanged", L.exchanged),
    ("kind", L.kind),
    ("wr", L.wr),
    ("wl", L.wl),
    ("bq", L.bq),
    ("leave_v", L.leave_v),
    ("dup_g", L.dup_g),
    ("alpha", L.alpha),
    ("end", L.len),
];

/// Starting weights: a softmax over raw score at alpha, plus a small random scorer.
fn initial_weights(seed: u64, alpha: f32) -> Vec<f32> {
    let mut rng = Rng::new(seed);
    let mut w = vec![0.0f32; L.len];
    let fan = (3.0 / (2.0 * D as f32)).sqrt();
    for (range, scale) in [
        (L.embed..L.w1_self, 0.5),
        (L.w1_self..L.w1_nbr, fan),
        (L.w1_nbr..L.b1, fan / 2.0),
        (L.w2_self..L.w2_nbr, fan),
        (L.w2_nbr..L.b2, fan / 2.0),
        (L.placed..L.wr, 0.1),
        (L.wr..L.bq, 0.03),
    ] {
        for x in &mut w[range] {
            *x = ((rng.next() >> 40) as f32 / (1u64 << 24) as f32 * 2.0 - 1.0) * scale;
        }
    }
    w[L.alpha] = alpha;
    w
}

fn checkpoint(w: &[f32]) -> Vec<u8> {
    let mut out = b"CRABPOL1".to_vec();
    out.extend((D as u32).to_le_bytes());
    out.extend((w.len() as u32).to_le_bytes());
    out.extend(w.iter().flat_map(|x| x.to_le_bytes()));
    out
}

fn sha256(bytes: &[u8]) -> String {
    Sha256::digest(bytes).iter().map(|b| format!("{b:02x}")).collect()
}

#[derive(Clone, Copy, Default)]
struct Metrics {
    count: usize,
    log_loss: f64,
    top1: f64,
    mean_rank: f64,
}

impl Metrics {
    fn json(&self) -> serde_json::Value {
        json!({"decisions": self.count, "log_loss": self.log_loss, "top1": self.top1, "mean_rank": self.mean_rank})
    }
}

impl std::fmt::Display for Metrics {
    fn fmt(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        write!(f, "log loss {:.4}  top-1 {:5.1}%  mean rank {:6.2}", self.log_loss, 100.0 * self.top1, self.mean_rank)
    }
}

impl Metrics {
    /// Adds one decision. Rows tied with the chosen one share its rank and its top-1 credit.
    fn add(&mut self, logits: &[f64], chosen: usize) {
        let at = logits[chosen];
        let above = logits.iter().filter(|&&x| x > at).count();
        let tied = logits.iter().filter(|&&x| x == at).count();
        self.count += 1;
        self.log_loss += cpu::log_sum_exp(logits) - at;
        self.top1 += if above == 0 { 1.0 / tied as f64 } else { 0.0 };
        self.mean_rank += 1.0 + above as f64 + (tied - 1) as f64 / 2.0;
    }

    /// Turns the sums from `add` into means.
    fn mean(self) -> Self {
        let n = self.count as f64;
        Self { count: self.count, log_loss: self.log_loss / n, top1: self.top1 / n, mean_rank: self.mean_rank / n }
    }
}

/// Chosen-row statistics over decisions.
fn metrics<'a>(rows: impl Iterator<Item = (&'a [f64], usize)>) -> Metrics {
    let mut m = Metrics::default();
    for (logits, chosen) in rows {
        m.add(logits, chosen);
    }
    m.mean()
}

fn evaluate(trainer: &mut Trainer, data: &[Position], ids: &[usize]) -> Metrics {
    let logits: Vec<Vec<f64>> =
        trainer.logits(ids).into_iter().map(|l| l.into_iter().map(f64::from).collect()).collect();
    metrics(logits.iter().zip(ids).map(|(l, &id)| (&l[..], data[id].chosen)))
}

/// A softmax over fixed per-row values at one inverse temperature fitted to training decisions.
struct Control {
    name: &'static str,
    values: Vec<Vec<f64>>,
    beta: f64,
}

impl Control {
    fn at(&self, data: &[Position], ids: &[usize], beta: f64) -> Metrics {
        self.at_each(data, ids, |_| beta)
    }

    /// Statistics with a per-decision inverse temperature.
    fn at_each(&self, data: &[Position], ids: &[usize], beta: impl Fn(usize) -> f64) -> Metrics {
        let mut m = Metrics::default();
        let mut scaled = Vec::new();
        for &id in ids {
            let b = beta(id);
            scaled.clear();
            scaled.extend(self.values[id].iter().map(|v| b * v));
            m.add(&scaled, data[id].chosen);
        }
        m.mean()
    }

    /// Summed log loss over `ids` at `beta`, with its first and second
    /// derivatives in beta: the softmax mean of the values minus the chosen
    /// value, and the softmax variance. Decisions are split across threads.
    fn loss_curve(&self, data: &[Position], ids: &[usize], beta: f64) -> [f64; 3] {
        let part = |ids: &[usize]| {
            let mut sum = [0.0f64; 3];
            for &id in ids {
                let v = &self.values[id];
                let top = v.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                let (mut s0, mut s1, mut s2) = (0.0f64, 0.0f64, 0.0f64);
                for x in v {
                    let d = x - top;
                    let e = (beta * d).exp();
                    s0 += e;
                    s1 += d * e;
                    s2 += d * d * e;
                }
                let (chosen, mean) = (v[data[id].chosen] - top, s1 / s0);
                sum[0] += s0.ln() - beta * chosen;
                sum[1] += mean - chosen;
                sum[2] += s2 / s0 - mean * mean;
            }
            sum
        };
        let threads = net2::affinity_processors().min(ids.len()).max(1);
        std::thread::scope(|s| {
            let jobs: Vec<_> = ids.chunks(ids.len().div_ceil(threads).max(1)).map(|chunk| s.spawn(move || part(chunk))).collect();
            jobs.into_iter().map(|j| j.join().unwrap()).fold([0.0; 3], |a, b| [a[0] + b[0], a[1] + b[1], a[2] + b[2]])
        })
    }

    /// The inverse temperature in [0.001, 10] with the lowest log loss on `ids`.
    /// The loss is convex in beta, so Newton steps on its derivative, kept
    /// inside a bracket that bisects when a step leaves it, find the minimum.
    fn fit_on(&self, data: &[Position], ids: &[usize]) -> f64 {
        let (mut lo, mut hi) = (0.001f64, 10.0f64);
        if self.loss_curve(data, ids, lo)[1] >= 0.0 {
            return lo;
        }
        if self.loss_curve(data, ids, hi)[1] <= 0.0 {
            return hi;
        }
        let mut beta = 0.1;
        for _ in 0..60 {
            let [_, slope, curvature] = self.loss_curve(data, ids, beta);
            if slope > 0.0 {
                hi = beta;
            } else {
                lo = beta;
            }
            let newton = beta - slope / curvature;
            let next = if curvature > 0.0 && newton > lo && newton < hi { newton } else { (lo * hi).sqrt() };
            if (next - beta).abs() <= 1e-12 * beta || hi - lo <= 1e-12 * beta {
                return next;
            }
            beta = next;
        }
        beta
    }

    fn fit(name: &'static str, values: Vec<Vec<f64>>, data: &[Position], train: &[usize]) -> Self {
        let mut c = Self { name, values, beta: 0.0 };
        c.beta = c.fit_on(data, train);
        c
    }
}

fn max_gap(a: impl Iterator<Item = f64>, b: impl Iterator<Item = f64>) -> f64 {
    a.zip(b).map(|(x, y)| (x - y).abs()).fold(0.0, f64::max)
}

/// Largest difference between the kernels' logits and the two CPU forwards.
fn logit_gaps(trainer: &mut Trainer, w: &[f32], data: &[Position], ids: &[usize]) -> (f64, f64) {
    let wide: Vec<f64> = w.iter().map(|&x| f64::from(x)).collect();
    let weights = Weights(w.to_vec());
    let (mut reference_gap, mut inference_gap) = (0.0f64, 0.0f64);
    for (gpu, &id) in trainer.logits(ids).iter().zip(ids) {
        let p = &data[id];
        let gpu = || gpu.iter().map(|&x| f64::from(x));
        reference_gap = reference_gap.max(max_gap(gpu(), cpu::logits(&wide, p).into_iter()));
        let scorer = Reference::new(&weights, &p.board, &p.moves);
        let scored = scorer.scores(&weights, &p.moves, &p.rack, 0);
        assert_eq!(scored.len(), p.moves.len());
        inference_gap = inference_gap.max(max_gap(gpu(), scored.iter().map(|s| f64::from(s.logit))));
    }
    (reference_gap, inference_gap)
}

fn check(kwg: &Kwg, corpus: &Path, labels: &Path) {
    let all = data::load(kwg, labels, corpus);
    // Placements, an exchange-eligible bag, a pass and both layers' ReLUs all occur in these.
    let data: Vec<Position> = all.into_iter().filter(|p| p.moves.len() < 3000).take(8).collect();
    let rows: usize = data.iter().map(|p| p.moves.len()).sum();
    println!("{} decisions, {rows} legal rows, {} weights", data.len(), L.len);
    let w = initial_weights(11, 0.05);
    // Leave terms and biases start at zero; move them so every gradient is exercised.
    let mut rng = Rng::new(5);
    let w: Vec<f32> = w.iter().map(|x| x + ((rng.next() >> 40) as f32 / (1u64 << 24) as f32 - 0.5) * 0.1).collect();
    let wide: Vec<f64> = w.iter().map(|&x| f64::from(x)).collect();
    let batch: Vec<&Position> = data.iter().collect();
    let (loss, grad) = cpu::loss_and_gradient(&wide, &batch);

    println!("finite differences against the f64 analytic gradient (central, h = 1e-5), 12 weights per tensor:");
    let mut worst = 0.0f64;
    for pair in TENSORS.windows(2) {
        let ((name, start), (_, end)) = (pair[0], pair[1]);
        // The largest analytic entries plus random ones.
        let mut picks: Vec<usize> = (start..end).collect();
        picks.sort_by(|&a, &b| grad[b].abs().total_cmp(&grad[a].abs()));
        picks.truncate(6);
        picks.extend((0..6).map(|_| start + rng.below(end - start)));
        let mut tensor_worst = 0.0f64;
        for i in picks {
            let mut moved = wide.clone();
            moved[i] = wide[i] + 1e-5;
            let up = cpu::loss_and_gradient(&moved, &batch).0;
            moved[i] = wide[i] - 1e-5;
            let down = cpu::loss_and_gradient(&moved, &batch).0;
            let numeric = (up - down) / 2e-5;
            tensor_worst = tensor_worst.max((numeric - grad[i]).abs() / (1e-7 + numeric.abs().max(grad[i].abs())));
        }
        println!("  {name:<10} max relative error {tensor_worst:.2e}");
        worst = worst.max(tensor_worst);
    }
    assert!(worst < 1e-4, "analytic gradient disagrees with finite differences");

    let mut trainer = Trainer::new(&w, &data, data.len());
    let ids: Vec<usize> = (0..data.len()).collect();
    let (gpu_loss, gpu_grad) = trainer.loss_and_gradient(&ids);
    println!("{}: loss {gpu_loss:.6} on the kernels, {loss:.6} on the f64 reference", trainer.name());
    assert!((f64::from(gpu_loss) - loss).abs() < 1e-4 * loss.abs().max(1.0));
    println!("kernel gradient against the f64 reference, per tensor:");
    for pair in TENSORS.windows(2) {
        let ((name, start), (_, end)) = (pair[0], pair[1]);
        let scale = grad[start..end].iter().fold(0.0f64, |m, x| m.max(x.abs()));
        let gap = max_gap(gpu_grad[start..end].iter().map(|&x| f64::from(x)), grad[start..end].iter().copied());
        println!("  {name:<10} max |gradient| {scale:.3e}  max difference {gap:.2e}");
        assert!(gap <= 2e-4 * scale + 1e-7, "{name} gradient");
    }
    let (reference_gap, inference_gap) = logit_gaps(&mut trainer, &w, &data, &ids);
    println!("kernel logits: max difference {reference_gap:.2e} from the f64 reference, {inference_gap:.2e} from crab_inference::model::Reference");
    assert!(reference_gap < 1e-3 && inference_gap < 1e-3);
    println!("check ok");
}

struct Options {
    epochs: usize,
    batch: usize,
    lr: f32,
    decay: f32,
    seed: u64,
    mirror: bool,
    test: bool,
}

fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

fn train(kwg: &Kwg, klv: &Klv, corpus: &Path, out: &str, labels: &[String], o: &Options) {
    let started = Instant::now();
    data::reject_mixed_policy_input(labels);
    let mut data: Vec<Position> = labels.iter().flat_map(|l| data::load(kwg, Path::new(l), corpus)).collect();
    let recorded = data.len();
    let split = |data: &[Position], s: Split| -> Vec<usize> { (0..recorded).filter(|&i| data[i].split == s).collect() };
    let (train_ids, val_ids, test_ids) = (split(&data, Split::Train), split(&data, Split::Validation), split(&data, Split::Test));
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
    if o.mirror {
        let mirrored: Vec<Position> = train_ids.iter().map(|&i| data::mirror(kwg, &data[i])).collect();
        data.extend(mirrored);
    }
    let mut fit_ids = train_ids.clone();
    fit_ids.extend(recorded..data.len());
    let rows: usize = data.iter().map(|p| p.moves.len()).sum();
    println!(
        "decisions: {} train ({} seeds), {} validation (seeds {val_seeds:?}), {} test (seeds {test_seeds:?}); {} mirrored training copies; {rows} legal rows; loaded in {:.1}s",
        train_ids.len(),
        train_seeds.len(),
        val_ids.len(),
        test_ids.len(),
        data.len() - recorded,
        started.elapsed().as_secs_f64()
    );

    let equity: Vec<Vec<f64>> = data[..recorded]
        .iter()
        .map(|p| (0..p.moves.len()).map(|r| f64::from(p.moves[r].score) + f64::from(klv.leave_value(&p.leave(r)))).collect())
        .collect();
    let score: Vec<Vec<f64>> = data[..recorded].iter().map(|p| p.moves.iter().map(|m| f64::from(m.score)).collect()).collect();
    let controls = [Control::fit("score + KLV2 leave", equity, &data, &train_ids), Control::fit("score only", score, &data, &train_ids)];

    let init = initial_weights(o.seed, controls[1].beta as f32);
    let mut trainer = Trainer::new(&init, &data, o.batch);
    let mut splits = vec![("train", &train_ids), ("validation", &val_ids)];
    if o.test {
        splits.push(("test", &test_ids));
    }
    let mut report = serde_json::Map::new();
    let mut table = |name: &str, metrics: Vec<Metrics>| {
        let mut by_split = serde_json::Map::new();
        for ((split, _), m) in splits.iter().zip(metrics) {
            println!("  {name:<22} {split:<10} {m}");
            by_split.insert((*split).into(), m.json());
        }
        report.insert(name.into(), by_split.into());
    };
    println!("before training ({}):", trainer.name());
    table("initialized model", splits.iter().map(|(_, ids)| evaluate(&mut trainer, &data, ids)).collect());
    for c in &controls {
        table(c.name, splits.iter().map(|(_, ids)| c.at(&data, ids, c.beta)).collect());
    }

    let mut rng = Rng::new(o.seed ^ 0x5eed);
    let steps_per_epoch = fit_ids.len().div_ceil(o.batch);
    let total_steps = (o.epochs * steps_per_epoch) as f32;
    let mut best = (f64::INFINITY, 0, init.clone());
    let mut step = 0;
    let train_start = Instant::now();
    for epoch in 1..=o.epochs {
        for i in (1..fit_ids.len()).rev() {
            fit_ids.swap(i, rng.below(i + 1));
        }
        let mut running = 0.0;
        for batch in fit_ids.chunks(o.batch) {
            // Linear warm-up over the first epoch, then cosine decay to zero.
            let progress = step as f32 / total_steps;
            let lr = o.lr * (step as f32 / steps_per_epoch as f32).min(1.0) * 0.5 * (1.0 + (std::f32::consts::PI * progress).cos());
            running += f64::from(trainer.step(batch, lr, o.decay)) * batch.len() as f64;
            step += 1;
        }
        let val = evaluate(&mut trainer, &data, &val_ids);
        println!(
            "epoch {epoch:>3}  fit loss {:.4}  validation {val}  [{:.0}s]",
            running / fit_ids.len() as f64,
            train_start.elapsed().as_secs_f64()
        );
        assert!(val.log_loss.is_finite(), "training diverged");
        if val.log_loss < best.0 {
            best = (val.log_loss, epoch, trainer.weights());
        }
    }
    let train_seconds = train_start.elapsed().as_secs_f64();
    let (_, best_epoch, trained) = best;
    drop(trainer);

    // Reload the kept weights so every reported number comes from the written checkpoint.
    let mut trainer = Trainer::new(&trained, &data, o.batch);
    println!("after training, epoch {best_epoch} of {} by validation loss:", o.epochs);
    table("trained model", splits.iter().map(|(_, ids)| evaluate(&mut trainer, &data, ids)).collect());

    let held_out: Vec<usize> = val_ids.iter().chain(&test_ids).copied().collect();
    let (reference_gap, inference_gap) = logit_gaps(&mut trainer, &trained, &data, &held_out);
    println!("held-out kernel logits: max difference {reference_gap:.2e} from the f64 reference, {inference_gap:.2e} from crab_inference::model::Reference");
    let mut lines = String::new();
    for (logits, &id) in trainer.logits(&held_out).iter().zip(&held_out) {
        let p = &data[id];
        let line = json!({
            "seed": p.seed, "leg": p.leg, "ply": p.ply,
            "split": if p.split == Split::Test { "test" } else { "validation" },
            "board": hex(&p.board), "rack": p.rack.to_vec(), "bag": p.bag, "chosen": p.chosen,
            "scores": p.moves.iter().map(|m| m.score).collect::<Vec<_>>(),
            "logits": logits.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
        });
        lines += &format!("{line}\n");
    }
    let (trained_bytes, init_bytes) = (checkpoint(&trained), checkpoint(&init));
    let write = |suffix: &str, bytes: &[u8]| {
        let path = format!("{out}{suffix}");
        std::fs::write(&path, bytes).unwrap_or_else(|e| panic!("{path}: {e}"));
        println!("wrote {path}  sha256 {}", sha256(bytes));
    };
    write(".crabpol", &trained_bytes);
    write(".init.crabpol", &init_bytes);
    write(".reference.jsonl", lines.as_bytes());
    let summary = json!({
        "checkpoint_sha256": sha256(&trained_bytes),
        "init_sha256": sha256(&init_bytes),
        "reference_sha256": sha256(lines.as_bytes()),
        "weights": L.len,
        "labels": labels,
        "train_seeds": train_seeds, "validation_seeds": val_seeds, "test_seeds": test_seeds,
        "mirrored_training_copies": data.len() - recorded,
        "legal_rows": rows,
        "epochs": o.epochs, "best_epoch": best_epoch, "batch": o.batch, "lr": o.lr, "decay": o.decay, "seed": o.seed,
        "train_seconds": train_seconds,
        "control_inverse_temperature": {"score + KLV2 leave": controls[0].beta, "score only": controls[1].beta},
        "held_out_logit_max_difference": {"f64_reference": reference_gap, "crab_inference_reference": inference_gap},
        "metrics": report,
    });
    write(".report.json", serde_json::to_string_pretty(&summary).unwrap().as_bytes());
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.first().is_some_and(|s| s.starts_with("net2-")) {
        return net2::run(&args);
    }
    if args.first().is_some_and(|s| s == "counterfactual") {
        return counterfactual::fit(&args[1..]);
    }
    if args.first().is_some_and(|s| s == "cf-controls") {
        return counterfactual::controls(&args[1..]);
    }
    let mut o = Options { epochs: 30, batch: 32, lr: 1e-3, decay: 0.0, seed: 1, mirror: true, test: false };
    let mut plain = Vec::new();
    let mut it = args.into_iter();
    while let Some(a) = it.next() {
        let mut value = |name: &str| it.next().unwrap_or_else(|| panic!("{name} needs a value"));
        match a.as_str() {
            "--epochs" => o.epochs = value("--epochs").parse().unwrap(),
            "--batch" => o.batch = value("--batch").parse().unwrap(),
            "--lr" => o.lr = value("--lr").parse().unwrap(),
            "--decay" => o.decay = value("--decay").parse().unwrap(),
            "--seed" => o.seed = value("--seed").parse().unwrap(),
            "--no-mirror" => o.mirror = false,
            "--test" => o.test = true,
            _ => plain.push(a),
        }
    }
    let usage = "usage: crab_train audit-shards <kwg> <shard>... | check <kwg> <corpus> <labels> | train <kwg> <klv2> <corpus> <out> <labels>...";
    let kwg = |path: &str| Kwg::from_bytes(&std::fs::read(path).expect("KWG")).unwrap();
    match plain.first().map(String::as_str) {
        Some("audit-shards") if plain.len() >= 3 => {
            let lex = kwg(&plain[1]);
            let mut splits = std::collections::HashMap::new();
            let mut decisions = std::collections::HashSet::new();
            let mut counts = [0_u64; 3];
            let mut legal = 0_u64;
            for file in &plain[2..] {
                let path = Path::new(file);
                assert_eq!(path.extension().and_then(|x| x.to_str()), Some("crabwarm"));
                for r in crab_core::warm::read(path).unwrap() {
                    assert!(decisions.insert((r.series,r.seed,r.leg,r.ply)), "duplicate decision");
                }
                for p in data::load(&lex, path, Path::new(".")) {
                    assert!(splits.insert(p.seed, p.split).is_none_or(|old| old == p.split), "seed crosses splits");
                    counts[match p.split { Split::Train => 0, Split::Validation => 1, Split::Test => 2 }] += 1;
                    legal += p.moves.len() as u64;
                }
            }
            println!("{} teacher decisions matched in {legal} regenerated legal rows; train/validation/test {counts:?}; {} seeds",
                decisions.len(), splits.len());
        }
        Some("check") if plain.len() == 4 => check(&kwg(&plain[1]), Path::new(&plain[2]), Path::new(&plain[3])),
        Some("train") if plain.len() >= 6 => {
            let klv = Klv::from_bytes(&std::fs::read(&plain[2]).expect("KLV2")).unwrap();
            train(&kwg(&plain[1]), &klv, Path::new(&plain[3]), &plain[4], &plain[5..], &o)
        }
        _ => panic!("{usage}"),
    }
}
