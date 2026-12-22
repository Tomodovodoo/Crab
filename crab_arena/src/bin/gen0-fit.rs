use anyhow::{Context, Result, ensure};
use crab_arena::{
    factual,
    gen0::{self, Corpus, Deal, Row},
};
use crab_core::{
    klv::Klv,
    movegen::Kwg,
};
use crab_inference::spatial::{
    Precision,
    leaf::{EXPRESSIVE_SPECS, LeafCritic, REGISTERED_SPECS},
};
#[cfg(test)]
use crab_inference::spatial::leaf::{LeafCriticInput,LeafTarget};
use rand::{Rng, SeedableRng, rngs::StdRng, seq::SliceRandom};
use rayon::prelude::*;
use serde_json::{Value, json};
use std::{fs, io::Write, path::Path, sync::mpsc, time::Instant};
#[path = "shared/gpu_samples.rs"]
mod gpu_samples;
#[path = "gen0_fit/tier0.rs"]
mod tier0;

const BATCH: usize = 256;
const SEED: u64 = 0x4e574c3233473031;

use crab_arena::draw_returns::pack;

/// Assign consecutive turns of a deal to different batches, then shuffle the
/// batch order. At most 255 rows per pass are dropped. Every retained row
/// gets one exposure, and the second pass flips its physical orientation.
fn batches(counts: &[(usize, usize)], epoch: u64) -> Result<Vec<Vec<(usize, usize)>>> {
    let mut rng = StdRng::seed_from_u64(SEED ^ epoch);
    let mut order = counts.to_vec();
    order.shuffle(&mut rng);
    let n = order.iter().map(|&(_, rows)| rows).sum::<usize>() / BATCH;
    ensure!(n > 0, "empty epoch");
    let mut out: Vec<_> = (0..n).map(|_| Vec::with_capacity(BATCH)).collect();
    let mut ordinal = 0;
    for (d, rows) in order {
        ensure!(rows <= n, "cannot separate this deal's turns");
        let mut turns: Vec<_> = (0..rows).collect();
        turns.shuffle(&mut rng);
        for r in turns {
            if ordinal < n * BATCH {
                out[ordinal % n].push((d, r));
            }
            ordinal += 1;
        }
    }
    out.shuffle(&mut rng);
    Ok(out)
}

fn lr(step: usize, total: usize, peak: f32, wsd: bool, floor: f32) -> f32 {
    let warmup = (total / 50).max(1);
    if step < warmup {
        return peak * (step + 1) as f32 / warmup as f32;
    }
    let decay_start = if wsd { total * 4 / 5 } else { warmup };
    if step < decay_start {
        return peak;
    }
    let progress = (step - decay_start) as f64 / (total - 1 - decay_start).max(1) as f64;
    peak * (f64::from(floor)
        + (1. - f64::from(floor)) * 0.5 * (1. + (std::f64::consts::PI * progress).cos()))
        as f32
}

fn load_deals(dir: &Path, corpus: &Corpus, include_empty: bool) -> Result<Vec<Deal>> {
    let mut deals = vec![];
    for shard in &corpus.shards {
        for mut deal in shard.read(dir)? {
            match gen0::split(deal.seed) {
                0 if !include_empty => deal.rows.retain(|row| row.bag != 0),
                0 => {}
                1 => {
                    let handicap = deal.handicap;
                    deal.rows.retain(|row| tier0::is_natural_row(handicap, row));
                }
                _ => continue,
            }
            deal.rows.shrink_to_fit();
            deals.push(deal);
        }
    }
    Ok(deals)
}

fn save_checkpoints(net: &mut LeafCritic, out: &Path, model: &Path, brier_model: &Path, save_primary: bool, save_brier: bool) -> Result<()> {
    if save_primary || save_brier {
        let tmp = tempfile::NamedTempFile::new_in(out)?;
        net.save_ema(tmp.path()).map_err(anyhow::Error::msg)?;
        if save_primary && save_brier {
            let copy = tempfile::NamedTempFile::new_in(out)?;
            fs::copy(tmp.path(), copy.path())?;
            copy.persist(&brier_model)?;
        }
        tmp.persist(if save_primary { model } else { brier_model })?;
    }
    Ok(())
}

fn main() -> Result<()> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    if let [cmd, graph, leaves, corpus_dir, output, models @ ..] = args.as_slice()
        && matches!(cmd.as_str(), "--grade-played-dev" | "--paired-dev" | "--paired-played-roster")
    {
        let (roster, models) = if cmd == "--paired-played-roster" {
            let [seeds, reference, candidate] = models else {
                anyhow::bail!("expected seed roster, reference checkpoint and candidate checkpoint");
            };
            let seeds: Vec<u64> = fs::read_to_string(seeds)?.lines()
                .map(str::parse).collect::<std::result::Result<_, _>>()?;
            let unique: std::collections::BTreeSet<_> = seeds.iter().copied().collect();
            ensure!(!seeds.is_empty() && unique.len() == seeds.len(), "empty or duplicate roster");
            (Some(unique), vec![reference.clone(), candidate.clone()])
        } else {
            (None, models.to_vec())
        };
        ensure!(!models.is_empty(), "expected at least one checkpoint");
        gen0::pin_workstation()?;
        let dir = Path::new(corpus_dir);
        let c = Corpus::open(dir, Path::new(leaves), false)?;
        ensure!(c.kwg == factual::digest(Path::new(graph))?, "graph mismatch");
        let k = Kwg::from_bytes(&fs::read(graph)?).map_err(anyhow::Error::msg)?;
        let l = Klv::from_bytes(&fs::read(leaves)?).map_err(anyhow::Error::msg)?;
        let mut deals = Vec::new();
        let mut matched = std::collections::BTreeSet::new();
        for shard in &c.shards {
            for mut deal in shard.read(dir)? {
                if gen0::split(deal.seed) != 1 || deal.handicap != 0 { continue; }
                if let Some(seeds) = &roster {
                    if !seeds.contains(&deal.seed) { continue; }
                    ensure!(matched.insert(deal.seed), "duplicate roster game in corpus");
                }
                deal.rows.retain(|r| tier0::is_natural_row(0, r)
                    && (cmd == "--paired-dev" || r.proof_ply.is_none()));
                if !deal.rows.is_empty() { deals.push(deal); }
            }
        }
        if cmd != "--grade-played-dev" {
            let mut comparison = tier0::compare_dev(&k, &l, &deals, &models)?;
            if let Some(seeds) = roster {
                ensure!(seeds == matched, "corpus does not cover the dev roster");
                comparison["roster_games"] = json!(matched.len());
                comparison["played_settlements_only"] = json!(true);
                comparison["roster_sha256"] = json!(factual::digest(Path::new(&args[5]))?);
            }
            serde_json::to_writer_pretty(fs::File::create_new(output)?, &comparison)?;
            return Ok(());
        }
        let mut scores = Vec::new();
        for model in &models {
            let path = Path::new(model);
            let net = LeafCritic::load(path, Precision::F16).map_err(anyhow::Error::msg)?;
            let report = tier0::evaluate(&net, &k, &l, &deals, 1)?;
            scores.push(json!({"checkpoint":factual::digest(path)?, "scores":report}));
        }
        serde_json::to_writer_pretty(fs::File::create_new(output)?, &scores)?;
        return Ok(());
    }
    if let [cmd, staging, sample, producer, out] = args.as_slice() {
        if cmd == "--publish-warm" {
            return gen0::publish_warm(Path::new(staging),Path::new(sample),Path::new(producer),Path::new(out));
        }
    }
    if args.first().is_some_and(|s| s == "--grade-final") {
        let [_, graph, leaves, dir, model, expected_hash, output] = args.as_slice() else {
            anyhow::bail!("--grade-final KWG KLV FINAL_CORPUS FROZEN_EMA SHA256 NEW_RECEIPT");
        };
        gen0::pin_workstation()?;
        ensure!(
            factual::digest(Path::new(model))? == *expected_hash,
            "checkpoint hash"
        );
        let dir = Path::new(dir);
        let c: Corpus = serde_json::from_slice(&fs::read(dir.join("manifest.json"))?)?;
        ensure!(
            c.schema == gen0::SCHEMA_V2
                && c.options.clean
                && c.first == gen0::require_final_seed()?
                && c.games == gen0::FINAL_DEALS
        );
        ensure!(c.kwg == factual::GRAPH && c.kwg == factual::digest(Path::new(graph))?);
        ensure!(c.klv == gen0::KLV_SHA256 && c.klv == factual::digest(Path::new(leaves))?);
        let k = Kwg::from_bytes(&fs::read(graph)?).map_err(anyhow::Error::msg)?;
        let l = Klv::from_bytes(&fs::read(leaves)?).map_err(anyhow::Error::msg)?;
        let net = LeafCritic::load(Path::new(model), Precision::F16).map_err(anyhow::Error::msg)?;
        let mut deals = Vec::new();
        for shard in c.shards {
            ensure!(shard.first == c.first + deals.len() as u64 && (1..=64).contains(&shard.games));
            deals.extend(shard.read(dir)?);
        }
        ensure!(deals.len() == c.games && deals.iter().all(|d| d.handicap == 0));
        let report = tier0::evaluate(&net, &k, &l, &deals, 2)?;
        ensure!(
            report.deals >= 4000,
            "fewer than 4000 eligible independent deals"
        );
        let passed = report.paired_lower95.iter().all(|&bound| bound > 0.)
            && report.network[0].ece <= report.classical[0].ece.max(0.015);
        let receipt = json!({"passed":passed,"checkpoint":expected_hash,"manifest":factual::digest(&dir.join("manifest.json"))?,
            "final_deals":deals.len(),"scores":report});
        serde_json::to_writer_pretty(fs::File::create_new(output)?, &receipt)?;
        ensure!(passed, "final holdout missed its registered gate");
        return Ok(());
    }
    let pricing = args.first().is_some_and(|s| s == "--price-training");
    let a = &args[usize::from(pricing)..];
    let fixed = if pricing { 5 } else { 6 };
    ensure!(
        a.len() >= fixed && (a.len() - fixed) % 2 == 0,
        "gen0-fit [--price-training] KWG KLV CORPUS SIZING_RECEIPT NEW_OUTPUT [SYSTEMS_RECEIPT]"
    );
    gen0::pin_workstation()?;
    rayon::ThreadPoolBuilder::new()
        .num_threads(10)
        .build_global()?;
    let mut epochs = 2u64;
    let mut wsd = false;
    let mut last_epoch = false;
    let mut lr_floor: Option<f32> = None;
    let mut ema_decay = 0.999f32;
    let mut peak_lr = 3e-4f32;
    let mut decay = 0.01f32;
    let mut aux = None;
    let mut archive = None;
    let mut dual = false;
    let mut include_empty = false;
    for pair in a[fixed..].chunks_exact(2) {
        match pair[0].as_str() {
            "--schedule" => {
                wsd = match pair[1].as_str() {
                    "wsd" => true,
                    "cosine" => false,
                    _ => anyhow::bail!("expected wsd or cosine"),
                }
            }
            "--select" => {
                last_epoch = match pair[1].as_str() {
                    "last" => true,
                    "best-dev" => false,
                    _ => anyhow::bail!("expected best-dev or last"),
                }
            }
            "--epochs" => epochs = pair[1].parse()?,
            "--lr-floor-fraction" => lr_floor = Some(pair[1].parse()?),
            "--ema-decay" => ema_decay = pair[1].parse()?,
            "--lr" => peak_lr = pair[1].parse()?,
            "--weight-decay" => decay = pair[1].parse()?,
            "--placement-weight" => aux = Some(pair[1].parse::<f32>()?),
            "--dev-archive" => archive = Some(Path::new(&pair[1])),
            "--include-empty" => include_empty = pair[1].parse::<bool>()?,
            "--dual-reply" => dual = pair[1].parse::<bool>()?,
            other => anyhow::bail!("unknown fit option {other}"),
        }
    }
    ensure!((2..=1000).contains(&epochs) && peak_lr.is_finite() && peak_lr > 0.);
    let lr_floor = lr_floor.unwrap_or(if wsd { 0.01 } else { 0.1 });
    ensure!((0.0..=1.0).contains(&lr_floor), "invalid LR floor fraction");
    ensure!(decay.is_finite() && decay >= 0.);
    let dir = Path::new(&a[2]);
    let corpus = Corpus::open(dir, Path::new(&a[1]), pricing)?;
    ensure!(
        factual::digest(Path::new(&a[0]))? == corpus.kwg,
        "graph mismatch"
    );
    let sizing: Value = serde_json::from_slice(&fs::read(&a[3])?)?;
    let kernel_mode = |key| u8::from(crab_inference::spatial::live_kernel(key));
    let kernels = json!({
        "source_sha": option_env!("CRAB_KERNEL_SOURCE_SHA"),
        "fit_source_sha": option_env!("CRAB_FIT_SOURCE_SHA"),
        "CRAB_AXIAL_LANES": kernel_mode("CRAB_AXIAL_LANES"),
        "CRAB_RESIDUAL_NORM": kernel_mode("CRAB_RESIDUAL_NORM"),
        "CRAB_PACKED_OPS": kernel_mode("CRAB_PACKED_OPS"),
    });
    let spec = sizing["selected_spec"]
        .as_str()
        .context("missing Stage 1A selection")?;
    ensure!(
        (REGISTERED_SPECS.contains(&spec) || EXPRESSIVE_SPECS.contains(&spec))
            && sizing["committed_leaves_s"].as_f64().is_some_and(|speed| {
                if REGISTERED_SPECS.contains(&spec) {
                    speed >= 25000.
                } else {
                    sizing["minimum_committed_leaves_s"]
                        .as_f64()
                        .is_some_and(|floor| floor > 0. && speed >= floor)
                }
            })
            && sizing["fallback_rate"].as_f64() == Some(0.)
            && (matches!(sizing["selected_depth"].as_u64(), Some(4 | 6))
                || (EXPRESSIVE_SPECS.contains(&spec) && sizing["selected_depth"] == 2))
            && matches!(sizing["selected_batch"].as_u64(), Some(128 | 256)),
        "unqualified Stage 1A selection"
    );
    let fit_spec = if dual {
        format!("{spec}-dual")
    } else {
        spec.to_owned()
    };
    if !pricing {
        let systems: Value = serde_json::from_slice(&fs::read(&a[5])?)?;
        if dual {
            ensure!(systems["kernels"] == kernels, "training price used different kernels");
        }
        ensure!(
            systems["schema"] == "gen0-training-price-v1"
                && systems["sustained"] == true
                && systems["selected_spec"] == fit_spec.as_str()
                && systems["kwg"] == corpus.kwg
                && systems["klv"] == corpus.klv,
            "missing qualified training-step price for selected trunk"
        );
    }
    let k = Kwg::from_bytes(&fs::read(&a[0])?).map_err(anyhow::Error::msg)?;
    let l = Klv::from_bytes(&fs::read(&a[1])?).map_err(anyhow::Error::msg)?;
    let deals = load_deals(dir, &corpus, include_empty)?;
    let train_empty: usize = deals
        .iter()
        .filter(|d| gen0::split(d.seed) == 0)
        .map(|d| d.rows.iter().filter(|r| r.bag == 0).count())
        .sum();
    ensure!(
        !include_empty || (train_empty > 0 && EXPRESSIVE_SPECS.contains(&spec)),
        "known-rack training requires LeafV2 and verified empty-bag rows"
    );
    let out = Path::new(&a[4]);
    fs::create_dir(out)?;
    let mut log = fs::File::create_new(out.join("progress.jsonl"))?;
    let sampler = gpu_samples::Sampler::start(&out.join("gpu-200ms.csv"))?;
    ensure!(
        !dual
            || (EXPRESSIVE_SPECS.contains(&spec) && corpus.shards.iter().all(|s| s.second_events)),
        "dual reply needs LeafV2 and second-event frames"
    );
    let mut net = LeafCritic::new(&fit_spec, SEED, Precision::F16).map_err(anyhow::Error::msg)?;
    net.set_ema_decay(ema_decay).map_err(anyhow::Error::msg)?;
    net.set_weight_decay(decay).map_err(anyhow::Error::msg)?;
    if let Some(weight) = aux {
        net.set_placement_weight(weight)
            .map_err(anyhow::Error::msg)?;
    }
    let mut reports = vec![];
    let mut train_nll = vec![];
    let mut utilization = vec![];
    let mut sustained = true;
    let train_counts: Vec<_> = deals
        .iter()
        .enumerate()
        .filter(|(_, d)| gen0::split(d.seed) == 0)
        .map(|(i, d)| (i, d.rows.len()))
        .collect();
    ensure!(
        pricing || corpus.warm_start() || train_counts.iter().map(|(_, n)| *n).sum::<usize>() >= 3_000_000,
        "insufficient training rows after phase selection"
    );
    // One natural factual row per sampled training deal. Weight by the number of
    // eligible rows in that deal to match Tier 0's pooled per-row likelihood.
    let mut panel_rng = StdRng::seed_from_u64(SEED ^ 0x4e4c4c);
    let mut eligible: Vec<_> = train_counts
        .iter()
        .filter_map(|&(i, _)| {
            let n = tier0::natural_rows(&deals[i]).count();
            (n > 0).then_some((i, n))
        })
        .collect();
    eligible.shuffle(&mut panel_rng);
    let panel: Vec<_> = eligible
        .iter()
        .take(4096)
        .map(|&(i, n)| {
            let r = tier0::natural_rows(&deals[i])
                .nth(panel_rng.gen_range(0..n))
                .unwrap();
            (r, n)
        })
        .collect();
    let panel_weight = panel.iter().map(|(_, n)| *n).sum::<usize>();
    ensure!(
        pricing || panel_weight > 0,
        "empty natural factual training panel"
    );
    let model = out.join("gen0-ema.bin");
    let brier_model = out.join("gen0-ema-best-brier.bin");
    let mut best_dev_nll = f64::INFINITY;
    let mut best_dev_brier = f64::INFINITY;
    let mut best_brier_epoch = 0;
    let mut best_epoch = 0;
    for epoch in 0..epochs {
        let batches = batches(&train_counts, epoch)?;
        let iters = batches.len();
        let mut windows = 0usize;
        let mut above = 0usize;
        let mut weighted = 0.;
        let mut duration = 0.;
        let mut minimum = 100f64;
        let (total_examples, total_wait) = std::thread::scope(|scope| -> Result<_> {
            let (tx, rx) = mpsc::sync_channel(3);
            let (k, l, deals) = (&k, &l, &deals);
            scope.spawn(move || {
                for batch in batches
                    .iter()
                    .cycle()
                    .take(if pricing { usize::MAX } else { iters })
                {
                    let data = batch
                        .par_iter()
                        .map(|&(i, r)| {
                            let d = &deals[i];
                            let transpose = (d.seed ^ (r as u64) ^ epoch) & 1 != 0;
                            pack(&d.rows[r], transpose, k, l)
                        })
                        .collect::<Result<Vec<_>>>()
                        .map(|rows| rows.into_iter().unzip::<_, _, Vec<_>, Vec<_>>());
                    if tx.send(data).is_err() {
                        break;
                    }
                }
            });
            let mut start = gpu_samples::unix_ms();
            let mut measured = Instant::now();
            let mut examples = 0;
            let mut input_wait = std::time::Duration::ZERO;
            let mut total_examples = 0usize;
            let mut total_wait = std::time::Duration::ZERO;
            for step in 0..if pricing { usize::MAX } else { iters } {
                let waiting = Instant::now();
                let (x, y) = rx.recv()??;
                input_wait += waiting.elapsed();
                ensure!(x.len() == BATCH, "short training batch");
                let rate = if pricing {
                    0.
                } else {
                    lr(
                        epoch as usize * iters + step,
                        epochs as usize * iters,
                        peak_lr,
                        wsd,
                        lr_floor,
                    )
                };
                net.enqueue_train(&x, &y, rate)
                    .map_err(anyhow::Error::msg)?;
                if pricing && step == 0 {
                    net.synchronize().map_err(anyhow::Error::msg)?;
                    measured = Instant::now();
                    start = gpu_samples::unix_ms();
                    input_wait = std::time::Duration::ZERO;
                    continue;
                }
                examples += x.len();
                if measured.elapsed().as_secs_f64() >= 10. {
                    if pricing || net.is_v2() {
                        net.synchronize().map_err(anyhow::Error::msg)?;
                    }
                    let seconds = measured.elapsed().as_secs_f64();
                    let end = gpu_samples::unix_ms();
                    let (util, peak, n) = sampler.window(start, end);
                    ensure!(n as f64 >= seconds * 3., "missing 200 ms GPU telemetry");
                    let util = util.context("no GPU samples")?;
                    minimum = minimum.min(util);
                    above += usize::from(util > 80.);
                    weighted += util * seconds;
                    duration += seconds;
                    windows += 1;
                    writeln!(
                        log,
                        "{}",
                        json!({"epoch":epoch+1,"step":step+1,"lr":rate,"seconds":seconds,
                        "samples":n,"examples_s":examples as f64/seconds,"gpu_utilization_pct":util,
                        "packed_batch_wait_s":input_wait.as_secs_f64(),"peak_mib":peak})
                    )?;
                    total_examples += examples;
                    total_wait += input_wait;
                    if pricing && windows == 6 {
                        break;
                    }
                    examples = 0;
                    input_wait = std::time::Duration::ZERO;
                    start = end;
                    measured = Instant::now();
                }
            }
            Ok((total_examples, total_wait))
        })?;
        if pricing {
            ensure!(windows == 6, "incomplete training price");
            let mean = weighted / duration;
            let receipt = json!({"schema":"gen0-training-price-v1","selected_spec":fit_spec,"kernels":kernels,
                    "kwg":corpus.kwg,"klv":corpus.klv,"precision":"fp16","batch":BATCH,"lr":0,
                    "sizing":sizing,"corpus_manifest":factual::digest(&dir.join("manifest.json"))?,
                    "trainer":factual::digest(&std::env::current_exe()?)?,"elapsed_s":duration,
                    "examples":total_examples,"examples_s":total_examples as f64/duration,
                    "packed_batch_wait_s":total_wait.as_secs_f64(),"weighted_mean_pct":mean,
                    "windows":windows,"above_80":above,"minimum_pct":minimum,
                    "sustained":mean>80. && 10*above>=9*windows});
            fs::write(
                out.join("systems.json"),
                serde_json::to_vec_pretty(&receipt)?,
            )?;
            println!("{receipt}");
            return Ok(());
        }
        ensure!(windows > 0, "missing representative training windows");
        let mean = weighted / duration;
        sustained &= mean > 80. && 10 * above >= 9 * windows;
        utilization.push(json!({"epoch":epoch+1,"seconds":duration,"windows":windows,
            "windows_above_80":above,"weighted_mean_pct":mean,"minimum_pct":minimum}));
        let epoch_checkpoint = if corpus.warm_start() && archive.is_some() {
            let path = out.join(format!("epoch-{}-ema.bin", epoch + 1));
            net.save_ema(&path).map_err(anyhow::Error::msg)?;
            Some(path)
        } else { None };
        net.swap_average().map_err(anyhow::Error::msg)?;
        let mut nll = 0.;
        for batch in panel.chunks(BATCH) {
            let inputs = batch
                .par_iter()
                .map(|(r, _)| pack(r, false, &k, &l).map(|p| p.0))
                .collect::<Result<Vec<_>>>()?;
            let pred = net.predict(&inputs).map_err(anyhow::Error::msg)?;
            ensure!(pred.len() == batch.len(), "training panel length");
            for (p, (r, weight)) in pred.iter().zip(batch) {
                let mass = p.pmf[(r.spread.clamp(-129, 129) + 129) as usize];
                ensure!(
                    mass.is_finite() && (0.0..=1.0).contains(&mass),
                    "invalid training likelihood"
                );
                nll -= *weight as f64 * f64::from(mass).max(1e-30).ln();
            }
        }
        train_nll.push(nll / panel_weight as f64);
        let report = tier0::evaluate(&net, &k, &l, &deals, 1)?;
        let archive_dev = if let Some(path) = archive {
            let saved = epoch_checkpoint.as_ref().map(|p| LeafCritic::load(p, Precision::F16))
                .transpose().map_err(anyhow::Error::msg)?;
            let mut metrics = crab_arena::spatial_leaf_archive::evaluate(
                path,
                &k,
                &l,
                &corpus.kwg,
                &corpus.klv,
                saved.as_ref().unwrap_or(&net),
            )?;
            if let Some(p) = &epoch_checkpoint {
                metrics["checkpoint_sha256"] = factual::digest(p)?.into();
            }
            ensure!(
                metrics["original_games"].as_u64().unwrap_or(0)
                    + metrics["fork_games"].as_u64().unwrap_or(0)
                    == 2880,
                "development archive must contain 2880 source and fork games"
            );
            Some(metrics)
        } else {
            None
        };
        net.swap_average().map_err(anyhow::Error::msg)?;
        let save_primary = (last_epoch && epoch + 1 == epochs)
            || (!last_epoch && report.network[0].nll < best_dev_nll);
        let save_brier = report.network[0].brier < best_dev_brier;
        save_checkpoints(&mut net, out, &model, &brier_model, save_primary, save_brier)?;
        if save_primary {
            best_dev_nll = report.network[0].nll;
            best_epoch = epoch + 1;
        }
        if save_brier {
            best_dev_brier = report.network[0].brier;
            best_brier_epoch = epoch + 1;
        }
        writeln!(
            log,
            "{}",
            json!({"epoch":epoch+1,"tier0":report,"archive_development":archive_dev,"train_nll":train_nll.last()})
        )?;
        reports.push(report);
    }
    ensure!(best_epoch > 0, "missing finite validation NLL");
    ensure!(best_brier_epoch > 0, "missing finite validation Brier score");
    let final_report = &reports[best_epoch as usize - 1];
    let improved = final_report.paired_lower95.iter().all(|&x| x > 0.);
    let calibration = final_report.network[0].ece <= final_report.classical[0].ece.max(0.015);
    let convergence = train_nll[best_epoch as usize - 1] < train_nll[0]
        && best_dev_nll < reports[0].network[0].nll;
    let qualified = sustained && convergence && improved && calibration;
    let receipt = json!({"schema":"gen0-tier0-v1","qualified":qualified,"spec":fit_spec,"schedule":if wsd {"wsd"} else {"cosine"},"select":if last_epoch {"last"} else {"best-dev"},"epochs":epochs,"peak_lr":peak_lr,"lr_floor_fraction":lr_floor,"ema_decay":ema_decay,"weight_decay":decay,"placement_weight_override":aux,"sizing":sizing,
        "kwg":corpus.kwg,"klv":corpus.klv,"kernels":kernels,"corpus_manifest":factual::digest(&dir.join("manifest.json"))?,
            "trainer_sha256":factual::digest(&std::env::current_exe()?)?,
            "training_price_sha256":factual::digest(Path::new(&a[5]))?,
        "ema_sha256":factual::digest(&model)?,"train_exact_empty_rows":train_empty,"selected_epoch":best_epoch,"best_dev_brier_epoch":best_brier_epoch,"best_dev_brier_ema_sha256":factual::digest(&brier_model)?,"train_sample_nll":train_nll,"validation":reports,
        "epoch_utilization":utilization,"sustained_utilization":sustained,"fixed_train_panel_rows":panel.len(),"train_panel_population":"natural_factual_positive_bag","train_panel_row_weight":panel_weight,
        "converged":convergence,"pooled_loss_gain":improved,"calibration_guard":calibration});
    fs::write(out.join("tier0.json"), serde_json::to_vec_pretty(&receipt)?)?;
    println!("{receipt}");
    ensure!(
        qualified,
        "Stage 1C missed a gate; see tier0.json and progress.jsonl"
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    #[ignore = "Hill 1 scalar versus optimized first-step fixture on archived rows"]
    fn hill1_first_steps() -> Result<()> {
        let out = std::path::PathBuf::from(std::env::var("CRAB_STEP_OUTPUT")?);
        fs::create_dir(&out)?;
        let dir = std::path::PathBuf::from(std::env::var("CRAB_AUDIT_CORPUS")?);
        let c: Corpus = serde_json::from_slice(&fs::read(dir.join("manifest.json"))?)?;
        let k = Kwg::from_bytes(&fs::read(std::env::var("CRAB_KWG")?)?).map_err(anyhow::Error::msg)?;
        let l = Klv::from_bytes(&fs::read(std::env::var("CRAB_KLV")?)?).map_err(anyhow::Error::msg)?;
        let mut net = LeafCritic::new("w256;sq;c3,a,m,a,m,c3,a,m,a,g,m;leaf-v2-dual", SEED, Precision::F16).map_err(anyhow::Error::msg)?;
        net.set_ema_decay(0.).map_err(anyhow::Error::msg)?;
        net.set_weight_decay(0.01).map_err(anyhow::Error::msg)?;
        for (i,s) in c.shards.iter().take(3).enumerate() {
            let rows = s.read(&dir)?;
            let (x,y): (Vec<_>,Vec<_>) = rows.iter().filter(|d| gen0::split(d.seed)==0)
                .flat_map(|d| &d.rows).take(BATCH).map(|r| pack(r,false,&k,&l))
                .collect::<Result<Vec<_>>>()?.into_iter().unzip();
            ensure!(x.len()==BATCH);
            if std::env::var_os("CRAB_STEP_GRADIENT_AUDIT").is_some() {
                for (label,fast) in [("scalar",false),("optimized",true)] {
                    let (tensors,clip)=net.audit_step_grads(&x,&y,fast).map_err(anyhow::Error::msg)?;
                    let sizes:Vec<_>=tensors.iter().map(Vec::len).collect();
                    fs::write(out.join(format!("{i}-{label}.json")),serde_json::to_vec(&json!({"sizes":sizes,"clip":clip}))?)?;
                    let mut file=std::io::BufWriter::new(fs::File::create(out.join(format!("{i}-{label}.grad")))?);
                    for tensor in tensors { file.write_all(&tensor.into_iter().flat_map(f32::to_le_bytes).collect::<Vec<_>>())?; }
                    file.flush()?;
                }
            }
            net.train(&x,&y,3e-4).map_err(anyhow::Error::msg)?;
            net.save_ema(&out.join(format!("{i}.bin"))).map_err(anyhow::Error::msg)?;
            let p = net.predict(&x).map_err(anyhow::Error::msg)?;
            fs::write(out.join(format!("{i}.pmf")), p.iter().flat_map(|r| r.pmf.iter().flat_map(|m| m.to_le_bytes())).collect::<Vec<_>>())?;
        }
        Ok(())
    }
    #[test]
    #[ignore = "loads an existing physical corpus"]
    fn check_resident_order() -> Result<()> {
        let dir = std::path::PathBuf::from(std::env::var("CRAB_AUDIT_CORPUS")?);
        let c: Corpus = serde_json::from_slice(&fs::read(dir.join("manifest.json"))?)?;
        let deals = load_deals(&dir, &c, true)?;
        let mut loaded = deals.iter();
        let mut counts = [0usize; 2];
        for shard in &c.shards {
            let mut original = Vec::new();
            for mut d in shard.read(&dir)? {
                gen0::write_game(&mut original, &d, shard.second_events)?;
                let split = gen0::split(d.seed);
                if split == 2 { continue; }
                if split == 1 { d.rows.retain(|r| d.handicap == 0 && r.depth == 0 && r.bag > 0); }
                let actual = loaded.next().context("missing deal")?;
                let mut expected = Vec::new();
                let mut observed = Vec::new();
                gen0::write_game(&mut expected, &d, shard.second_events)?;
                gen0::write_game(&mut observed, actual, shard.second_events)?;
                ensure!(observed == expected, "retained row or deal differs at {}", d.seed);
                counts[split] += actual.rows.len();
            }
            ensure!(original == fs::read(dir.join(gen0::Shard::name(shard.first)))?, "frame order differs");
        }
        ensure!(loaded.next().is_none());
        let train: Vec<_> = deals.iter().enumerate().filter(|(_, d)| gen0::split(d.seed)==0)
            .map(|(i,d)| (i,d.rows.len())).collect();
        let batch = batches(&train,0)?;
        println!("train={} dev={} deals={} row_bytes={} deal_bytes={} batches={} input_bytes={} target_bytes={}", counts[0], counts[1], deals.len(), size_of::<gen0::Row>(), size_of::<Deal>(),batch.len(),size_of::<LeafCriticInput>(),size_of::<LeafTarget>());
        Ok(())
    }

    #[test]
    #[ignore = "requires CUDA; no optimizer step"]
    fn brier_checkpoint_roundtrip() -> Result<()> {
        let out = tempfile::tempdir()?;
        let primary = out.path().join("gen0-ema.bin");
        let brier = out.path().join("gen0-ema-best-brier.bin");
        let mut first = LeafCritic::new("w64;sq;c3,a,g,m;leaf-v2-dual",11,Precision::F16).map_err(anyhow::Error::msg)?;
        save_checkpoints(&mut first,out.path(),&primary,&brier,true,true)?;
        let initial=factual::digest(&primary)?;
        ensure!(initial==factual::digest(&brier)?);
        let mut second=LeafCritic::new("w64;sq;c3,a,g,m;leaf-v2-dual",12,Precision::F16).map_err(anyhow::Error::msg)?;
        save_checkpoints(&mut second,out.path(),&primary,&brier,false,true)?;
        let alternate=factual::digest(&brier)?;
        ensure!(alternate!=initial && factual::digest(&primary)?==initial);
        let mut loaded=LeafCritic::load(&brier,Precision::F16).map_err(anyhow::Error::msg)?;
        let roundtrip=out.path().join("roundtrip.bin");
        loaded.save_ema(&roundtrip).map_err(anyhow::Error::msg)?;
        ensure!(alternate==factual::digest(&roundtrip)?);
        Ok(())
    }

}
