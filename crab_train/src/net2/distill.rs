//! crab_train net2-distill <NWL23.kwg> <NWL23.klv2> <out prefix> --train <shard | dir>... | --train-list <file of shard paths>, --validation <shard | dir>... | --validation-list <file>
//!     [--window N] [--dry-run] [net2-train options: --init --epochs --batch --lr --decay --seed --mix --no-mirror --workers]
//!
//! Distils searched decisions into CRABNET2 with host memory bounded by a
//! window of N training shards (default 4), not by the corpus. The training
//! shards are warm shards, including searched-continuation forks
//! (CRABFRK1), whose readers expose only the searched decisions after the
//! fork. Only their training-split decisions are fitted. Decisions of other
//! splits are counted and excluded, never silently dropped.
//!
//! A first pass reads every training shard's turns without generating moves,
//! to count the epoch exactly and fix the learning-rate schedule (linear
//! warm-up over the first epoch, then cosine decay, as net2-train). Each
//! epoch visits every training shard once: shards are shuffled, grouped into
//! windows and loaded one window at a time (the next window loads on the CPU
//! while the current one trains), and each window's decisions and their
//! mirrors are shuffled into batches. One trainer runs throughout, so the
//! weights, Adam moments and step count carry across windows
//! (Trainer::set_data).
//!
//! Every decision supervises the outcome heads (WDL, spread). Only decisions
//! whose played move is a policy target (warm `policy_eligible`: completed
//! ordinary full-budget searches) supervise the policy and heat; fast, forced
//! and timeout turns, and their mirrors, are masked there. A fit needs at
//! least --min-policy (default 50,000) distinct eligible training states
//! (board and acting rack), not counting states that are also eligible
//! validation or test decisions; repeated states still train.
//!
//! The validation-split decisions of the validation shards stay resident;
//! their other splits are counted and never generated, packed or scored. A
//! seed shared with the training shards is an error. After every epoch the
//! net is scored on validation and the epoch with the lowest validation policy
//! log loss on the eligible validation decisions is kept: the net supplies reply-policy logits.
//! The frozen starting net, and score + KLV2 leave and score-only controls
//! with temperatures fitted on validation itself (an optimistic baseline),
//! are reported on the same decisions.
//!
//! --klv-residual starts the policy at the static policy itself. Every
//! row's logit gets the base klv_beta * (score + the static leave term,
//! net2::klv_term: KLV2 with tiles in the bag, the going-out rule with an
//! empty bag, for placements, exchanges and pass alike), with klv_beta the
//! inverse temperature fitted to the eligible TRAINING decisions before any
//! step and never updated. The learned part starts at zero: the warm start's
//! trunk and heads are kept, and the policy's raw-score, leave and rack-query
//! weights (alpha, leave_v, dup_g, wr, wl, wpq, bq) are zeroed, so the
//! starting net is exactly that control. That control, at its training
//! temperature, is reported on the same validation decisions.
//!
//! With --klv-residual the run also writes <out>.reference.jsonl: CPU
//! policy logits with the base, for the GPU path's parity.
//!
//! --count stops after the count pass. --dry-run stops before the GPU: it runs the count pass and loads every
//! window once and the validation shards, reporting decisions, legal rows and
//! peak host memory. Writes <out>.crabnet and <out>.report.json, refusing
//! to overwrite.
use super::gpu::Trainer;
use super::gpu::Packed;
use super::{Eval, Options, initial_weights, score_heads, stream};
use crate::data::Split;
use crate::{Control, metrics, sha256};
use crab_core::klv::Klv;
use crab_core::movegen::Kwg;
use crab_core::warm;
use crab_inference::fixture::Rng;
use crab_inference::model::SQUARES;
use crab_inference::net2::{Layout, Net, spread_bin};
use serde_json::json;
use std::collections::HashSet;
use std::io::Write;
use std::path::Path;
use std::sync::Arc;
use std::time::Instant;

pub struct Args {
    pub train: Vec<String>,
    pub validation: Vec<String>,
    pub window: usize,
    pub dry_run: bool,
    /// Stop after the count pass.
    pub count_only: bool,
    /// Brief GPU integration check of the masked loss and windowed set_data; writes nothing.
    pub check: bool,
    /// Least policy-eligible training decisions a fit needs.
    pub min_policy: usize,
    /// Start the policy at the static policy's softmax and fit a residual.
    pub klv_residual: bool,
}

/// Decisions of one shard by split, by the warm reader without move generation.
/// `eligible` counts training decisions whose played move is a policy target.
/// `states` are the distinct (board, acting rack) of the eligible training
/// decisions, `held` those of eligible validation and test decisions.
pub(super) struct Count {
    train: usize,
    eligible: usize,
    other: usize,
    seeds: HashSet<u64>,
    states: HashSet<State>,
    held: HashSet<State>,
}

type State = ([u8; 225], crab_core::Rack);

pub(super) fn count(shard: &str) -> Count {
    let rows = warm::read(Path::new(shard)).unwrap_or_else(|e| panic!("{shard}: {e}"));
    let format = super::data::shard_format(shard);
    let target = |r: &warm::Row| format.policy_target(r.policy_eligible, r.policy);
    let train: Vec<&warm::Row> = rows.iter().filter(|r| r.split == 0).collect();
    Count {
        train: train.len(),
        eligible: train.iter().filter(|r| target(r)).count(),
        other: rows.len() - train.len(),
        seeds: train.iter().map(|r| r.seed).collect(),
        states: train.iter().filter(|r| target(r)).map(|r| (r.board, r.rack)).collect(),
        held: rows.iter().filter(|r| r.split != 0 && target(r)).map(|r| (r.board, r.rack)).collect(),
    }
}

/// Distinct eligible training states of `train` not also an eligible held-out
/// state of `train` or `extra_held`, and the number shared.
pub(super) fn distinct<'a>(train: impl Iterator<Item = &'a Count>, extra_held: impl Iterator<Item = &'a Count>) -> (usize, usize) {
    let train: Vec<&Count> = train.collect();
    let held: HashSet<&State> = train.iter().flat_map(|c| &c.held).chain(extra_held.flat_map(|c| &c.held)).collect();
    let states: HashSet<&State> = train.iter().flat_map(|c| &c.states).collect();
    let shared = states.iter().filter(|s| held.contains(*s)).count();
    (states.len() - shared, shared)
}

/// One loaded window: the packed decisions and the ids to fit (training-split
/// recorded decisions, then their mirrors).
#[derive(Default)]
struct Window {
    packed: Arc<Packed>,
    fit: Vec<usize>,
    /// Recorded decisions that are policy targets (their mirrors are too).
    eligible: usize,
    /// Policy target flag of each id in `fit`.
    policy: Vec<bool>,
    rows: usize,
}

/// Only training-split decisions are generated and packed.
fn load_window(kwg: &Kwg, klv: &Klv, shards: &[String], bins: usize, mirror: bool, workers: usize) -> Window {
    let loaded = stream::load_split(kwg, klv, shards, bins, mirror, workers, Some(Split::Train));
    let recorded = loaded.data.len();
    assert!(loaded.data.iter().all(|p| p.split == Split::Train));
    assert!(loaded.mirrors == 0 || loaded.mirrors == recorded);
    let packed = Arc::new(loaded.packed);
    let recorded_policy: Vec<bool> = loaded.views.iter().take(recorded).map(|v| v.policy).collect();
    let eligible = recorded_policy.iter().filter(|&&x| x).count();
    let mut policy = recorded_policy.clone();
    policy.extend(recorded_policy.iter().take(loaded.mirrors));
    Window { rows: packed.total_rows(), eligible, policy, packed, fit: (0..recorded + loaded.mirrors).collect() }
}

pub fn run(kwg: &Kwg, klv: &Klv, out: &str, a: &Args, o: &Options) {
    let started = Instant::now();
    if !a.dry_run {
        for suffix in [".crabnet", ".reference.jsonl", ".report.json"] {
            let path = format!("{out}{suffix}");
            assert!(!Path::new(&path).try_exists().expect("check output path"), "output already exists: {path}");
        }
    }
    assert!(a.window >= 1 && !a.train.is_empty() && !a.validation.is_empty(), "need training and validation shards");
    let warm_start = o.init.as_ref().map(|p| Net::load(Path::new(p)).unwrap_or_else(|e| panic!("{e}")));
    let l = warm_start.as_ref().map_or_else(|| Layout::new(o.layers, o.bins), |net| net.layout);

    // Count pass: the exact epoch, and the training seeds.
    let counts: Vec<Count> = std::thread::scope(|s| {
        let chunk = a.train.len().div_ceil(o.workers.max(1));
        let handles: Vec<_> = a.train.chunks(chunk).map(|c| s.spawn(move || c.iter().map(|p| count(p)).collect::<Vec<_>>())).collect();
        handles.into_iter().flat_map(|h| h.join().unwrap()).collect()
    });
    let train_decisions: usize = counts.iter().map(|c| c.train).sum();
    let train_eligible: usize = counts.iter().map(|c| c.eligible).sum();
    let excluded: usize = counts.iter().map(|c| c.other).sum();
    let train_seeds: HashSet<u64> = counts.iter().flat_map(|c| c.seeds.iter().copied()).collect();
    // Scale denominator: distinct eligible training states not also a held-out eligible state.
    let extra: Vec<Count> = a.validation.iter().filter(|p| !a.train.contains(p)).map(|p| count(p)).collect();
    let (distinct, shared) = distinct(counts.iter(), extra.iter());
    drop(extra);
    let epoch_size = train_decisions * if o.mirror { 2 } else { 1 };
    assert!(epoch_size > 0, "no training-split decisions");
    println!(
        "{} training shards: {train_decisions} training-split decisions from {} seeds: {train_eligible} policy-eligible ({distinct} distinct board+rack states not shared with held-out eligible decisions; {shared} shared), {} not (fast, forced or timeout; outcome heads only); {excluded} decisions of other splits not loaded; {epoch_size} fitted per epoch{}; windows of {} shards; counted in {:.1}s",
        a.train.len(),
        train_seeds.len(),
        train_decisions - train_eligible,
        if o.mirror { " with mirrors" } else { "" },
        a.window,
        started.elapsed().as_secs_f64()
    );

    if a.count_only {
        return;
    }
    // Resident validation: other splits are never generated or packed.
    let unused: usize = a.validation.iter().map(|p| warm::read(Path::new(p)).unwrap_or_else(|e| panic!("{p}: {e}")).iter().filter(|r| r.split != 1).count()).sum();
    let v = stream::load_split(kwg, klv, &a.validation, l.bins, false, o.workers, Some(Split::Validation));
    let val_ids: Vec<usize> = (0..v.data.len()).collect();
    assert!(v.data.iter().all(|p| p.split == Split::Validation));
    // The policy is scored on eligible decisions only; the heads on all.
    let val_policy: Vec<usize> = val_ids.iter().copied().filter(|&i| v.views[i].policy).collect();
    assert!(!val_policy.is_empty(), "no policy-eligible validation decisions");
    assert!(!val_ids.is_empty(), "no validation-split decisions in the validation shards");
    let val_seeds: HashSet<u64> = val_ids.iter().map(|&i| v.data[i].seed).collect();
    assert!(val_seeds.is_disjoint(&train_seeds), "a validation seed also appears in the training shards");
    let val_packed = Arc::new(v.packed);
    println!(
        "{} validation shards: {} validation-split decisions from {} seeds, {} policy-eligible ({unused} decisions of other splits not loaded), {} legal rows; packed {:.2} GB; peak working set {:.2} GB",
        a.validation.len(),
        val_ids.len(),
        val_seeds.len(),
        val_policy.len(),
        val_packed.total_rows(),
        val_packed.bytes() as f64 / 1e9,
        stream::peak_working_set() as f64 / 1e9
    );

    let mut rng = Rng::new(o.seed ^ 0xd157);
    let order = |rng: &mut Rng| -> Vec<Vec<String>> {
        let mut shards = a.train.clone();
        for i in (1..shards.len()).rev() {
            shards.swap(i, rng.below(i + 1));
        }
        shards.chunks(a.window).map(<[String]>::to_vec).collect()
    };
    // Every epoch's windows up front, so the schedule counts the steps actually taken.
    let plan: Vec<Vec<Vec<String>>> = (0..o.epochs.max(1)).map(|_| order(&mut rng)).collect();
    let per_shard: std::collections::HashMap<&str, usize> = a.train.iter().zip(&counts).map(|(p, c)| (p.as_str(), c.train * if o.mirror { 2 } else { 1 })).collect();
    let epoch_steps: Vec<usize> = plan.iter().map(|ws| ws.iter().map(|w| w.iter().map(|p| per_shard[p.as_str()]).sum::<usize>().div_ceil(o.batch)).sum()).collect();
    // --klv-residual: the static control's temperature, fitted on the eligible
    // training decisions in one pass over the training shards, without mirrors.
    let static_fit = a.klv_residual.then(|| {
        let t = Instant::now();
        let (mut data, mut exact, mut rounded) = (Vec::new(), Vec::new(), Vec::new());
        for shards in a.train.chunks(a.window) {
            let loaded = stream::load_split(kwg, klv, shards, l.bins, false, o.workers, Some(Split::Train));
            for (((p, view), e), r) in loaded.data.into_iter().zip(loaded.views).zip(loaded.static_equity).zip(loaded.static_rounded) {
                if view.policy {
                    data.push(p);
                    exact.push(e);
                    rounded.push(r);
                }
            }
        }
        assert_eq!(data.len(), train_eligible, "the temperature pass found a different number of eligible training decisions");
        let ids: Vec<usize> = (0..data.len()).collect();
        // The exact static policy is the deployment comparator; the base packs
        // its leave term rounded to 1/128 point, with its own temperature.
        let fits = [("exact", exact), ("rounded", rounded)].map(|(kind, values)| {
            let c = Control::fit("score + static leave", values, &data, &ids);
            let m = c.at(&data, &ids, c.beta);
            println!("static control ({kind} leave terms) fitted on {} eligible training decisions: inverse temperature {:.6}; training {m}", ids.len(), c.beta);
            (c.beta, m)
        });
        println!("temperature pass {:.1}s", t.elapsed().as_secs_f64());
        fits
    });
    if a.dry_run {
        let (mut fitted, mut eligible, mut rows, mut peak_window) = (0usize, 0usize, 0usize, 0f64);
        for (k, shards) in plan[0].iter().enumerate() {
            let t = Instant::now();
            let w = load_window(kwg, klv, shards, l.bins, o.mirror, o.workers);
            fitted += w.fit.len();
            eligible += w.eligible;
            rows += w.rows;
            peak_window = peak_window.max(w.packed.bytes() as f64 / 1e9);
            println!(
                "  window {k}: {} shards, {} decisions to fit ({} policy-eligible before mirroring), {} legal rows, packed {:.3} GB, loaded in {:.1}s; peak working set {:.2} GB",
                shards.len(),
                w.fit.len(),
                w.eligible,
                w.rows,
                w.packed.bytes() as f64 / 1e9,
                t.elapsed().as_secs_f64(),
                stream::peak_working_set() as f64 / 1e9
            );
        }
        assert_eq!(fitted, epoch_size, "the loader fitted a different number of decisions than counted");
        assert_eq!(eligible, train_eligible, "the loader and the count pass disagree on policy eligibility");
        println!(
            "dry run: one epoch would fit {fitted} decisions in {} steps of batch {} over {rows} legal rows; largest window packed {peak_window:.3} GB; peak working set {:.2} GB; no GPU used",
            epoch_steps[0],
            o.batch,
            stream::peak_working_set() as f64 / 1e9
        );
        return;
    }
    assert!(a.check || distinct >= a.min_policy, "{distinct} distinct policy-eligible training states; the fit needs {}", a.min_policy);

    // Validation-only controls: temperatures fitted on validation itself.
    let controls = [Control::fit("score + KLV2 leave", v.equity, &v.data, &val_policy), Control::fit("score only", v.raw, &v.data, &val_policy)];
    let prior_head: Vec<f64> = {
        let (mut wdl, mut spread, mut covered, mut squares) = ([1.0f64; 3], vec![1.0f64; l.bins], 0.0f64, 0.0f64);
        for seat in val_ids.iter().flat_map(|&i| &v.views[i].seats) {
            wdl[seat.wdl()] += 1.0;
            spread[spread_bin(seat.spread, l.bins)] += 1.0;
            if let Some(h) = &seat.heat {
                covered += h.iter().filter(|&&x| x).count() as f64;
                squares += SQUARES as f64;
            }
        }
        let rate = covered / squares;
        wdl.iter().chain(&spread).map(|c| c.ln()).chain(std::iter::repeat_n((rate / (1.0 - rate)).ln(), SQUARES)).collect()
    };
    let mut init = warm_start.map_or_else(|| initial_weights(&l, o.seed, controls[0].beta as f32), |net| net.w);
    let mut residual = serde_json::Value::Null;
    let static_control = static_fit.map(|[(exact_beta, exact_train), (beta, train_metrics)]| {
        // Zero the learned policy terms so the starting logit is the control's.
        for at in [l.alpha, l.leave_v, l.dup_g, l.wr, l.wl, l.wpq, l.bq] {
            let end = [l.leave_v, l.dup_g, l.alpha, l.wr, l.wl, l.wpq, l.bq, l.wvg].into_iter().filter(|&e| e > at).min().unwrap();
            init[at..end].fill(0.0);
        }
        init[l.klv_beta] = beta as f32;
        residual = json!({"klv_beta_fitted_on_train": beta, "train_eligible_decisions": train_eligible,
                          "train_control_rounded_leave": train_metrics.json(),
                          "exact_control_beta_fitted_on_train": exact_beta, "train_control_exact_leave": exact_train.json(),
                          "leave_term_rounding": "1/128 point", "zeroed": ["alpha", "leave_v", "dup_g", "wr", "wl", "wpq", "bq"]});
        [Control { name: "score + static leave", values: v.static_equity.clone(), beta: exact_beta }, Control { name: "score + rounded static leave", values: v.static_rounded.clone(), beta }]
    });
    let mut report = serde_json::Map::new();
    let mut show = |name: &str, e: Eval| {
        println!("  {name:<44} validation {:>7}  {e}", e.policy.count);
        report.insert(name.into(), e.json());
    };
    for c in &controls {
        let policy = c.at_each(&v.data, &val_policy, |_| c.beta);
        show(&format!("{} (beta fitted on validation), prior heads", c.name), score_heads(&l, &v.views, &val_ids, policy, |_, _| &prior_head));
    }
    // The exact static policy (the deployment comparator), then the rounded one the base starts from.
    let static_val = static_control.as_ref().map(|[exact, rounded]| {
        let e = exact.at(&v.data, &val_policy, exact.beta);
        show("static policy, exact leave (beta fitted on train), prior heads", score_heads(&l, &v.views, &val_ids, e, |_, _| &prior_head));
        let r = rounded.at(&v.data, &val_policy, rounded.beta);
        show("static policy, 1/128 leave = quantized start (train beta)", score_heads(&l, &v.views, &val_ids, r, |_, _| &prior_head));
        r
    });

    let mut plan = plan.into_iter();
    // One forward pass over validation: the policy on eligible decisions, the heads on all.
    let validate = |trainer: &mut Trainer| -> Eval {
        let f = |x: Vec<f32>| x.into_iter().map(f64::from).collect::<Vec<f64>>();
        let outputs: Vec<_> = trainer.outputs(&val_ids).into_iter().map(|(logits, heads)| (f(logits), heads.map(f))).collect();
        let policy = metrics(val_policy.iter().map(|&i| (&outputs[i].0[..], v.data[i].chosen)));
        score_heads(&l, &v.views, &val_ids, policy, |k, seat| &outputs[k].1[seat])
    };
    let mut windows = plan.next().unwrap().into_iter();
    let mut current = load_window(kwg, klv, &windows.next().unwrap(), l.bins, o.mirror, o.workers);
    // Built on the resident validation set (nonempty); windows arrive by set_data,
    // and a window without training decisions only contributes no batches.
    let mut trainer = Trainer::new(l, &init, val_packed.clone(), o.batch, o.mix.map(|x| x as f32));
    let start = validate(&mut trainer);
    if let Some(control) = &static_val {
        // The zeroed residual leaves exactly the static control.
        assert!((start.policy.log_loss - control.log_loss).abs() < 1e-3, "residual start {} differs from the rounded static control {}", start.policy.log_loss, control.log_loss);
    }
    show(if a.klv_residual { "quantized static base, zero residual (start)" } else if o.init.is_some() { "frozen warm start" } else { "initialized model" }, start);

    if a.check {
        // Per window: an outcome-only batch (recorded and mirrored) has zero policy
        // loss and finite head losses; a mixed batch's policy loss equals that of
        // its eligible half alone; then a few real steps carry Adam into the next window.
        let t = Instant::now();
        let mut steps = 0usize;
        for k in 0.. {
            let w = std::mem::take(&mut current);
            trainer.set_data(w.packed.clone());
            let half = o.batch / 2;
            let recorded = w.policy.len() / if o.mirror { 2 } else { 1 };
            let eligible: Vec<usize> = (0..recorded).filter(|&i| w.policy[i]).take(half).collect();
            let mut fast: Vec<usize> = (0..recorded).filter(|&i| !w.policy[i]).take(half).collect();
            fast.extend((recorded..w.policy.len()).filter(|&i| !w.policy[i]).take(half));
            assert!(!eligible.is_empty() && !fast.is_empty(), "window {k} lacks eligible or outcome-only decisions");
            let (masked, _) = trainer.loss_and_gradient(&fast);
            assert!(masked[0] == 0.0 && masked[1..3].iter().all(|x| x.is_finite() && *x > 0.0), "window {k}: outcome-only batch losses {masked:?}");
            let mixed: Vec<usize> = eligible.iter().chain(fast.iter().take(half)).copied().collect();
            let (m, _) = trainer.loss_and_gradient(&mixed);
            let (e, _) = trainer.loss_and_gradient(&eligible);
            assert!((m[0] - e[0]).abs() <= 1e-4 * e[0].abs().max(1.0), "window {k}: mixed policy loss {} vs eligible-only {}", m[0], e[0]);
            for batch in w.fit.chunks(o.batch).take(4) {
                let loss = trainer.step(batch, None, o.lr, o.decay);
                assert!(loss.iter().all(|x| x.is_finite()), "window {k}: step loss {loss:?}");
                steps += 1;
            }
            println!(
                "  check window {k}: outcome-only batch of {} policy {} wdl {:.4} spread {:.4}; mixed policy {:.5} = eligible-only {:.5}; {steps} steps so far",
                fast.len(),
                masked[0],
                masked[1],
                masked[2],
                m[0],
                e[0]
            );
            match windows.next() {
                Some(shards) => current = load_window(kwg, klv, &shards, l.bins, o.mirror, o.workers),
                None => break,
            }
        }
        trainer.set_data(val_packed.clone());
        let after = validate(&mut trainer);
        assert!(after.total(o.mix).is_finite(), "validation after the check is not finite");
        show(&format!("after {steps} check steps (not a fit)"), after);
        println!("check passed in {:.1}s; nothing written", t.elapsed().as_secs_f64());
        return;
    }

    // Linear warm-up over the first epoch's steps, then cosine decay over all steps.
    let steps_per_epoch = epoch_steps[0];
    let total_steps = epoch_steps.iter().sum::<usize>() as f32;
    let (mut step, mut best) = (0usize, (f64::INFINITY, 0usize, init.clone()));
    let mut epochs = Vec::new();
    for epoch in 1..=o.epochs {
        let (t, mut fitted, mut running) = (Instant::now(), 0usize, [0.0f64; 4]);
        loop {
            let w = std::mem::take(&mut current);
            trainer.set_data(w.packed.clone());
            let mut ids = w.fit;
            drop(w.packed);
            for i in (1..ids.len()).rev() {
                ids.swap(i, rng.below(i + 1));
            }
            // The next window loads on the CPU while this one trains.
            let next = std::thread::scope(|s| {
                let pending = windows.next().map(|shards| s.spawn(move || load_window(kwg, klv, &shards, l.bins, o.mirror, o.workers)));
                let batches: Vec<&[usize]> = ids.chunks(o.batch).collect();
                for (j, &batch) in batches.iter().enumerate() {
                    let progress = step as f32 / total_steps;
                    let lr = o.lr * (step as f32 / steps_per_epoch as f32).min(1.0) * 0.5 * (1.0 + (std::f32::consts::PI * progress).cos());
                    let loss = trainer.step(batch, batches.get(j + 1).copied(), lr, o.decay);
                    for k in 0..4 {
                        running[k] += f64::from(loss[k]) * batch.len() as f64 / epoch_size as f64;
                    }
                    step += 1;
                }
                pending.map(|h| h.join().unwrap())
            });
            fitted += ids.len();
            match next {
                Some(n) => current = n,
                None => break,
            }
        }
        assert_eq!(fitted, epoch_size, "epoch fitted a different number of decisions than counted");
        assert_eq!(step, epoch_steps[..epoch].iter().sum::<usize>(), "the schedule counted a different number of steps");
        trainer.set_data(val_packed.clone());
        let val = validate(&mut trainer);
        println!(
            "epoch {epoch:>3}  fit policy {:.4} wdl {:.4} spread {:.4} heat {:.5}  validation {val}  [{:.0}s; peak working set {:.2} GB]",
            running[0],
            running[1],
            running[2],
            running[3],
            t.elapsed().as_secs_f64(),
            stream::peak_working_set() as f64 / 1e9
        );
        assert!(val.total(o.mix).is_finite(), "training diverged");
        epochs.push(json!({"epoch": epoch, "fit": running, "validation": val.json(), "seconds": t.elapsed().as_secs_f64()}));
        // The net supplies reply-policy logits only: select by validation policy log loss.
        if val.policy.log_loss < best.0 {
            best = (val.policy.log_loss, epoch, trainer.weights());
        }
        if epoch < o.epochs {
            windows = plan.next().unwrap().into_iter();
            current = load_window(kwg, klv, &windows.next().unwrap(), l.bins, o.mirror, o.workers);
        }
    }
    let (_, best_epoch, trained) = best;
    drop(trainer);
    let mut trainer = Trainer::new(l, &trained, val_packed.clone(), o.batch, o.mix.map(|x| x as f32));
    show(&format!("trained model (epoch {best_epoch})"), validate(&mut trainer));

    let bytes = Net { layout: l, w: trained }.to_bytes();
    let summary = json!({
        "command": "net2-distill", "train_shards": a.train, "validation_shards": a.validation, "window_shards": a.window,
        "train_decisions": train_decisions, "train_policy_eligible": train_eligible, "train_policy_distinct_states": distinct, "train_states_shared_with_held_out": shared, "train_outcome_only": train_decisions - train_eligible, "min_policy": a.min_policy, "excluded_other_splits": excluded, "decisions_per_epoch": epoch_size, "mirror": o.mirror,
        "validation_decisions": val_ids.len(), "validation_policy_eligible": val_policy.len(), "validation_unused_other_splits": unused, "selection": "validation policy log loss", "epoch_steps": epoch_steps,
        "epochs": o.epochs, "best_epoch": best_epoch, "batch": o.batch, "lr": o.lr, "decay": o.decay, "seed": o.seed, "mix": o.mix,
        "warm_start": o.init, "klv_residual": residual, "validation_results": report, "per_epoch": epochs,
        "peak_working_set_bytes": stream::peak_working_set(), "seconds": started.elapsed().as_secs_f64(), "output_sha256": sha256(&bytes),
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
    if a.klv_residual {
        // CPU logits (Reference::rows_with_klv) of every legal row of up to 64
        // empty-bag and 192 other eligible validation decisions, in
        // crab_inference net2-heldout's format, for GPU parity of the base.
        let net = Net::from_bytes(&bytes).unwrap();
        let hex = |b: &[u8; 225]| b.iter().map(|x| format!("{x:02x}")).collect::<String>();
        let empty = val_policy.iter().copied().filter(|&i| v.data[i].bag == 0).take(64);
        let other = val_policy.iter().copied().filter(|&i| v.data[i].bag > 0).take(192);
        let mut lines = String::new();
        for i in empty.chain(other) {
            let (p, x) = (&v.data[i], &v.views[i].seats[v.views[i].actor].x);
            let rows = crab_inference::net2::Reference::new(&net, &p.board, &p.moves).rows_with_klv(&p.moves, &p.rack, x, 0, &p.klv);
            assert_eq!(rows.len(), p.moves.len());
            let line = json!({
                "game": format!("{}/{}", p.seed, p.leg), "ply": p.ply, "board": hex(&p.board), "rack": p.rack.to_vec(), "bag": p.bag,
                "features": x.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
                "klv": p.klv.iter().map(|x| (x * 128.0).round() as i32).collect::<Vec<_>>(),
                "logits": rows.iter().map(|r| r.1.to_bits()).collect::<Vec<_>>(),
                "match": rows.iter().map(|r| r.2.to_bits()).collect::<Vec<_>>(),
            });
            lines += &line.to_string();
            lines.push('\n');
        }
        write(".reference.jsonl", lines.as_bytes());
    }
    write(".report.json", serde_json::to_string_pretty(&summary).unwrap().as_bytes());
}
