//! Alternating fit phase. Only complete fits publish an EMA and receipt.
use anyhow::{Context, Result, ensure};
use crab_arena::{
    draw_returns::{
        IngestionTeacher, ReturnInbox, SCHEMA, TrainingSwitches, pack, pack_cached_batch,
    },
    factual,
    gen0::{self, Row},
    stage2_raw::RawGameManifest,
};
use crab_core::{klv::Klv, movegen::Kwg};
use crab_inference::spatial::{Precision, leaf::LeafCritic};
use rand::{Rng, SeedableRng, rngs::StdRng, seq::SliceRandom};
use serde::Deserialize;
use serde_json::{Value, json};
use std::{
    collections::HashSet,
    fs,
    path::{Path, PathBuf},
    time::Instant,
};

#[path = "shared/gpu_samples.rs"]
mod gpu_samples;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Cohort {
    raw: PathBuf,
    wave: u32,
    first: u64,
    games: u32,
    actor_sha256: String,
    producer_sha256: String,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Recipe {
    wave: u32,
    parent_wave: u32,
    parent_updates: u64,
    parent: PathBuf,
    parent_sha256: String,
    kwg: PathBuf,
    klv: PathBuf,
    ledger: PathBuf,
    cohorts: Vec<Cohort>,
}

struct Game<'a> {
    cohort: &'a Cohort,
    seed: u64,
    dir: PathBuf,
}

fn roster(r: &Recipe) -> Result<Vec<Game<'_>>> {
    ensure!(r.wave > r.parent_wave, "parent wave must precede candidate");
    let mut seeds = HashSet::new();
    let mut games = Vec::new();
    for c in &r.cohorts {
        ensure!(c.wave > 0 && c.wave <= r.wave && c.games > 0);
        let end = c
            .first
            .checked_add(c.games.into())
            .context("seed overflow")?;
        for seed in c.first..end {
            ensure!(seeds.insert(seed), "repeated physical deal {seed}");
            games.push(Game {
                cohort: c,
                seed,
                dir: c.raw.join(c.wave.to_string()).join(seed.to_string()),
            });
        }
    }
    Ok(games)
}

fn manifest(g: &Game) -> Result<RawGameManifest> {
    let m: RawGameManifest = serde_json::from_slice(
        &fs::read(g.dir.join("manifest.json"))
            .with_context(|| format!("unpublished game {}", g.dir.display()))?,
    )?;
    ensure!(
        m.schema == "stage2-raw-game-v1"
            && m.generation == g.cohort.wave
            && m.seed == g.seed
            && m.leg == 0
            && m.shard.games == 1
            && m.shard.first == g.seed
            && m.shard.stage2_targets_v1
            && m.shard.second_events
            && m.kwg_sha256 == factual::GRAPH
            && m.klv_sha256 == gen0::KLV_SHA256
            && m.actor_checkpoint_sha256 == g.cohort.actor_sha256
            && m.producer_binary_sha256 == g.cohort.producer_sha256,
        "raw identity at {}",
        g.dir.display()
    );
    Ok(m)
}

/// Held-out scores for one bag band, with the native one-dimensional value
/// (margin plus leave values, or minus rack points at the empty bag) beside
/// the critic. Empty-bag rows split into certified and played settlements.
#[derive(Default, Clone, Copy)]
struct Band {
    rows: u64,
    nll: f64,
    brier: f64,
    agreements: u64,
    error: f64,
    native_agreements: u64,
    native_error: f64,
}

const BANDS: [&str; 6] = [
    "empty_proved",
    "empty_played",
    "1-7",
    "8-14",
    "15-30",
    "31+",
];

fn band(r: &Row) -> usize {
    match r.bag {
        0 if r.proof_ply == Some(r.ply) => 0,
        0 => 1,
        1..=7 => 2,
        8..=14 => 3,
        15..=30 => 4,
        _ => 5,
    }
}

impl Band {
    fn json(&self) -> Value {
        let n = self.rows.max(1) as f64;
        json!({"rows":self.rows,"settled_nll":self.nll/n,"mp_brier":self.brier/n,
            "mp_class_agreements":self.agreements,"spread_mae":self.error/n,
            "native_mp_class_agreements":self.native_agreements,"native_spread_mae":self.native_error/n})
    }
}

/// Both depth-one rows of a held-out sibling root, played arm first, and
/// the searched gap between them in root-mover match points.
type Pair = ([Row; 2], f64, bool); // True for a dev pair.

fn evaluate(
    net: &mut LeafCritic,
    rows: &[Row],
    pairs: &[Pair],
    k: &Kwg,
    l: &Klv,
    batch_size: usize,
    mut errors: Option<&mut Vec<f64>>,
) -> Result<Value> {
    let mut bands = [Band::default(); 6];
    ensure!(!rows.is_empty(), "empty validation panel");
    net.swap_average().map_err(anyhow::Error::msg)?;
    let (mut nll, mut brier) = (0., 0.);
    let (mut exact, mut agree, mut absolute_error) = (0, 0, 0.);
    let (mut certificate_rows, mut certificate_agreements, mut certificate_error) = (0, 0, 0.);
    for batch in rows.chunks(batch_size) {
        let x = batch
            .iter()
            .map(|r| pack(r, false, k, l).map(|p| p.0))
            .collect::<Result<Vec<_>>>()?;
        let predictions = net.predict(&x).map_err(anyhow::Error::msg)?;
        ensure!(predictions.len() == batch.len());
        for (r, p) in batch.iter().zip(predictions) {
            let mp = (1. + f64::from(r.spread.signum())) / 2.;
            let mass = f64::from(p.pmf[(r.spread.clamp(-129, 129) + 129) as usize]);
            ensure!(
                (0. ..=1.).contains(&mass) && (0. ..=1.).contains(&p.mp) && p.spread.is_finite()
            );
            nll -= mass.max(1e-30).ln();
            let loss = (f64::from(p.mp) - mp).powi(2);
            brier += loss;
            if let Some(v) = &mut errors {
                v.push(loss);
            }
            let agreement = usize::from(p.mp.total_cmp(&0.5) == mp.total_cmp(&0.5));
            let error = (f64::from(p.spread) - f64::from(r.spread)).abs();
            let native = r.baseline(l);
            let b = &mut bands[band(r)];
            b.rows += 1;
            b.nll -= mass.max(1e-30).ln();
            b.brier += loss;
            b.agreements += agreement as u64;
            b.error += error;
            b.native_agreements += u64::from(native.total_cmp(&0.) == r.spread.cmp(&0));
            b.native_error += (native - f64::from(r.spread)).abs();
            if r.bag <= 7 && r.proof_ply.is_some() {
                exact += 1;
                agree += agreement;
                absolute_error += error;
                if r.proof_ply == Some(r.ply) {
                    certificate_rows += 1;
                    certificate_agreements += agreement;
                    certificate_error += error;
                }
            }
        }
    }
    // Predicted against searched gap. The rows are in the root mover's
    // orientation, so the two match-point outputs subtract directly.
    let (mut squared, mut signs) = (0., 0u64);
    let (mut dev_squared, mut dev_signs, mut dev_count) = (0., 0u64, 0usize);
    for chunk in pairs.chunks((batch_size / 2).max(1)) {
        let x = chunk
            .iter()
            .flat_map(|(arms, _, _)| arms.iter())
            .map(|r| pack(r, false, k, l).map(|p| p.0))
            .collect::<Result<Vec<_>>>()?;
        let p = net.predict(&x).map_err(anyhow::Error::msg)?;
        ensure!(p.len() == 2 * chunk.len());
        for (i, (_, gap, is_dev)) in chunk.iter().enumerate() {
            let predicted = f64::from(p[2 * i].mp) - f64::from(p[2 * i + 1].mp);
            let error = (predicted - gap).powi(2);
            let agrees = u64::from((predicted > 0.) == (*gap > 0.));
            squared += error;
            signs += agrees;
            if *is_dev {
                dev_squared += error;
                dev_signs += agrees;
                dev_count += 1;
            }
        }
    }
    net.swap_average().map_err(anyhow::Error::msg)?;
    let by_bag: serde_json::Map<String, Value> = BANDS
        .iter()
        .zip(&bands)
        .map(|(name, b)| (name.to_string(), b.json()))
        .collect();
    Ok(
        json!({"rows":rows.len(),"by_bag":by_bag,"sibling_pairs":dev_count,
        "sibling_gap_rmse":(dev_count>0).then(||(dev_squared/dev_count as f64).sqrt()),
        "sibling_sign_agreements":dev_signs,
        "pooled_dev_test_siblings":{"pairs":pairs.len(),"sign_agreements":signs,
            "gap_rmse":(!pairs.is_empty()).then(||(squared/pairs.len() as f64).sqrt())},
        "settled_nll":nll/rows.len() as f64,"mp_brier":brier/rows.len() as f64,
        "certificate_ply_rows":certificate_rows,"certificate_mp_class_agreements":certificate_agreements,
        "certificate_spread_mae":(certificate_rows>0).then(||certificate_error/certificate_rows as f64),
        "low_bag_proof_rows":exact,"proof_mp_class_agreements":agree,
        "proof_spread_mae":(exact>0).then(||absolute_error/exact as f64)}),
    )
}

fn main() -> Result<()> {
    let args: Vec<_> = std::env::args_os().skip(1).map(PathBuf::from).collect();
    let (plan, output, published) = match args.as_slice() {
        [plan, output] => (plan, output, None),
        [plan, output, flag, ema] if flag == Path::new("--calibrate") => (plan, output, Some(ema)),
        _ => anyhow::bail!("selfplay-fit RECIPE.json NEW_OUTPUT_DIR [--calibrate PUBLISHED_EMA]"),
    };
    let passes = std::env::var("CRAB_FIT_PASSES")
        .unwrap_or_else(|_| "2".into())
        .parse::<usize>()?;
    let lr = std::env::var("CRAB_FIT_LR")
        .unwrap_or_else(|_| "0.00003".into())
        .parse::<f32>()?;
    // Zero samples earlier waves down to the size of the newest one.
    let replay_window = std::env::var("CRAB_FIT_WINDOW_WAVES")
        .unwrap_or_else(|_| "8".into())
        .parse::<u32>()?;
    let siblings_from = std::env::var("CRAB_FIT_SIBLINGS_FROM_WAVE")
        .unwrap_or_else(|_| "1".into())
        .parse::<u32>()?;
    ensure!(
        passes > 0 && lr.is_finite() && lr > 0.,
        "invalid fit recipe"
    );
    ensure!(!output.try_exists()?, "fit output already published");
    let bytes = fs::read(plan)?;
    let r: Recipe = serde_json::from_slice(&bytes)?;
    let all = roster(&r)?;
    for flag in crab_inference::spatial::LIVE_KERNELS {
        ensure!(crab_inference::spatial::live_kernel(flag), "live kernel {flag} must be enabled");
    }
    ensure!(
        factual::digest(&r.kwg)? == factual::GRAPH && factual::digest(&r.klv)? == gen0::KLV_SHA256
    );
    ensure!(
        factual::digest(&r.parent)? == r.parent_sha256,
        "wrong parent checkpoint"
    );
    let k = Kwg::from_bytes(&fs::read(&r.kwg)?).map_err(anyhow::Error::msg)?;
    let l = Klv::from_bytes(&fs::read(&r.klv)?).map_err(anyhow::Error::msg)?;
    let parent = output
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    fs::create_dir_all(parent)?;
    let tmp = tempfile::Builder::new()
        .prefix(".fit-")
        .tempdir_in(parent)?;
    fs::write(tmp.path().join("recipe.json"), bytes)?;
    let sampler = gpu_samples::Sampler::start(&tmp.path().join("gpu.csv"))?;
    let mut net = LeafCritic::load(&r.parent, Precision::F16).map_err(anyhow::Error::msg)?;
    let physical = std::env::var("CRAB_FIT_PHYSICAL_BATCH")
        .unwrap_or_else(|_| "256".into())
        .parse::<usize>()?;
    net.set_return_batch_limit(physical)
        .map_err(anyhow::Error::msg)?;
    // CRAB_FIT_SIBLING_WEIGHT scales the sibling contrast against the value terms.
    let sibling_weight = std::env::var("CRAB_FIT_SIBLING_WEIGHT")
        .unwrap_or_else(|_| "10".into())
        .parse::<f32>()?;
    net.set_sibling_weight(sibling_weight)
        .map_err(anyhow::Error::msg)?;
    let inbox = ReturnInbox::new(r.ledger.clone());
    let mut fresh = Vec::new();
    let mut old = Vec::new();
    let mut dev = Vec::new();
    let mut train_panel = Vec::new();
    let mut held_out_pairs: Vec<Pair> = Vec::new();
    let mut games = 0;
    let mut rows = 0;
    let mut proofs = [0_u64; 3];
    let mut proof_rows = 0;
    let mut outcomes = 0;
    let admission_start = gpu_samples::unix_ms();
    {
        let teacher = if published.is_none() {
            Some(IngestionTeacher::snapshot(
                &mut net,
                r.parent_wave,
                r.parent_updates,
                &r.ledger.join("teachers"),
            )?)
        } else {
            None
        };
        for g in &all {
            if g.cohort.wave < r.wave {
                if gen0::split(g.seed) == 0
                    && (replay_window == 0 || r.wave - g.cohort.wave < replay_window)
                {
                    old.push(g);
                }
                continue;
            }
            let m = manifest(g)?;
            let (deal, side) = m
                .shard
                .read_with_targets(&g.dir)?
                .pop()
                .context("missing game")?;
            games += 1;
            rows += deal.rows.len();
            for (p, n) in proofs.iter_mut().zip(deal.proofs) {
                *p += u64::from(n);
            }
            proof_rows += deal
                .rows
                .iter()
                .filter(|p| p.depth != 1 && p.bag <= 7 && p.proof_ply.is_some())
                .count();
            outcomes += deal.rows.iter().filter(|p| p.depth != 1).count();
            match gen0::split(g.seed) {
                0 => {
                    train_panel.extend(deal.rows.into_iter().filter(|r| r.depth == 0));
                    let a = match &teacher {
                        Some(t) => {
                            inbox
                                .admit(&g.dir, t, &k, &l, 14.)?
                                .admission
                        }
                        None => inbox.read(&g.dir)?.admission,
                    };
                    ensure!(
                        a.schema == SCHEMA
                            && a.teacher.generation == r.parent_wave
                            && a.teacher.optimizer_update == r.parent_updates
                            && a.teacher.checkpoint_sha256 == r.parent_sha256
                            && a.half_life == 14.,
                        "wave was already admitted under a different teacher"
                    );
                    fresh.push(g);
                }
                split @ (1 | 2) => {
                    for group in side
                        .iter()
                        .flat_map(|s| &s.siblings)
                        .filter(|g| g.arms.len() == 2)
                    {
                        let arm = |i: usize| deal.rows[group.arms[i].row_index as usize].clone();
                        held_out_pairs.push((
                            [arm(0), arm(1)],
                            group.arms[0].root_mp - group.arms[1].root_mp,
                            split == 1,
                        ));
                    }
                    if split == 1 {
                        dev.extend(
                            deal.rows
                                .into_iter()
                                .filter(|p| p.depth == 0)
                                .map(|p| (g.seed, p)),
                        )
                    }
                }
                _ => (),
            }
        }
    }
    ensure!(!fresh.is_empty(), "empty training wave");
    let admission_end = gpu_samples::unix_ms();
    let mut rng = StdRng::seed_from_u64(0x53454c46504c4159 ^ u64::from(r.wave));
    dev.shuffle(&mut rng);
    dev.truncate(2048);
    let (dev_seeds, dev): (Vec<_>, Vec<_>) = dev.into_iter().unzip();
    old.shuffle(&mut rng);
    if replay_window == 0 {
        old.truncate(fresh.len());
    }
    let mut history: Vec<_> = old.iter().map(|g| g.seed).collect();
    history.sort_unstable();
    let mut train_scores = vec![];
    let mut before_errors = vec![];
    let mut published_errors = vec![];
    let eval_batch = if published.is_some() {
        physical.min(128)
    } else {
        128
    };
    let mut validation = vec![evaluate(
        &mut net,
        &dev,
        &held_out_pairs,
        &k,
        &l,
        eval_batch,
        published.map(|_| &mut before_errors),
    )?];
    train_panel.shuffle(&mut StdRng::seed_from_u64(0x747261696e));
    train_panel.truncate(2048);
    train_scores.push(evaluate(
        &mut net,
        &train_panel,
        &[],
        &k,
        &l,
        eval_batch,
        None,
    )?);
    if let Some(path) = published {
        let mut original = LeafCritic::load(path, Precision::F16).map_err(anyhow::Error::msg)?;
        evaluate(
            &mut original,
            &dev,
            &held_out_pairs,
            &k,
            &l,
            eval_batch,
            Some(&mut published_errors),
        )?;
    }
    net.set_weight_decay(0.01).map_err(anyhow::Error::msg)?;
    net.set_ema_decay(0.999).map_err(anyhow::Error::msg)?;
    let switches = TrainingSwitches {
        use_draw_return: true,
        spread_changes: true,
        sibling_differences: true,
    };
    let mut epochs = Vec::new();
    let mut first_orientation = std::collections::HashMap::new();
    for g in &fresh {
        first_orientation.insert(g.seed, rng.gen_bool(0.5));
    }
    for epoch in 0..passes {
        let mut pool: Vec<_> = fresh
            .iter()
            .map(|g| (*g, first_orientation[&g.seed] ^ (epoch % 2 == 1)))
            .collect();
        pool.extend(
            old.iter()
                .skip(epoch)
                .step_by(passes)
                .map(|g| (*g, rng.gen_bool(0.5))),
        );
        pool.shuffle(&mut rng);
        let (mut examples, mut sibling_roots, mut sibling_arms) = (0, 0, 0);
        let mut batch_sizes = std::collections::BTreeMap::new();
        let start = Instant::now();
        let begin = gpu_samples::unix_ms();
        // Decode a bounded group of games, then mix their individual positions.
        // Holding decoded targets for the whole replay history would exceed RAM.
        let mut input_wait = std::time::Duration::ZERO;
        std::thread::scope(|scope| -> Result<()> {
            let (tx, rx) = std::sync::mpsc::sync_channel(3);
            let (k, l, inbox, rng) = (&k, &l, &inbox, &mut rng);
            let producer = scope.spawn(move || -> Result<()> {
                for chunk in pool.chunks(64) {
                    let decoded = chunk
                        .iter()
                        .map(|(g, orientation)| {
                            manifest(g)?;
                            Ok((
                                inbox.read(&g.dir)?,
                                *orientation,
                                g.cohort.wave >= siblings_from,
                            ))
                        })
                        .collect::<Result<Vec<_>>>()?;
                    let mut units: Vec<_> = decoded
                        .iter()
                        .flat_map(|(g, t, siblings)| g.units(*siblings).map(move |u| (u, *t)))
                        .collect();
                    units.shuffle(rng);
                    let mut batch = &units[..];
                    while !batch.is_empty() {
                        let mut n = 0;
                        let take = batch
                            .iter()
                            .take_while(|(u, _)| {
                                if n + u.rows() > 256 {
                                    return false;
                                }
                                n += u.rows();
                                true
                            })
                            .count();
                        ensure!(take > 0);
                        let packed = pack_cached_batch(&batch[..take], k, l, switches)?;
                        if tx.send((n, packed)).is_err() {
                            return Ok(());
                        }
                        batch = &batch[take..];
                    }
                }
                Ok(())
            });
            loop {
                let wait = Instant::now();
                let next = rx.recv();
                input_wait += wait.elapsed();
                let Ok((n, packed)) = next else { break };
                let coverage = packed.train(&mut net, lr)?;
                *batch_sizes.entry(n).or_insert(0usize) += 1;
                examples += n;
                sibling_roots += coverage.sibling_roots;
                sibling_arms += coverage.sibling_arms;
            }
            producer
                .join()
                .map_err(|_| anyhow::anyhow!("batch packer panicked"))?
        })?;
        net.synchronize().map_err(anyhow::Error::msg)?;
        let seconds = start.elapsed().as_secs_f64();
        let end = gpu_samples::unix_ms();
        let (pct, peak, samples) = sampler.window(begin, end);
        epochs.push(json!({"optimizer_start_ms":begin,"optimizer_end_ms":end,"seconds":seconds,"examples":examples,
            "packed_batch_wait_s":input_wait.as_secs_f64(),"batch_size_histogram":batch_sizes,"examples_s":examples as f64/seconds,"gpu_mean_pct":pct,"peak_gpu_mib":peak,"gpu_samples":samples,
            "sibling_roots":sibling_roots,"sibling_arms":sibling_arms}));
        validation.push(evaluate(
            &mut net, &dev, &held_out_pairs, &k, &l, eval_batch, None,
        )?);
        train_scores.push(evaluate(
            &mut net,
            &train_panel,
            &[],
            &k,
            &l,
            eval_batch,
            None,
        )?);
        println!(
            "{}",
            json!({"pass":epoch+1,"train":train_scores.last(),"dev":validation.last(),
            "examples_s":examples as f64/seconds,"packed_batch_wait_s":input_wait.as_secs_f64()})
        );
    }
    if let Some(path) = published {
        fs::write(
            tmp.path().join("calibration.json"),
            serde_json::to_vec(&json!({
            "train_parent_then_epochs":train_scores,"dev_parent_then_epochs":validation,
            "original_ema_sha256":factual::digest(path)?,"parent_brier_per_row":before_errors,
            "original_ema_brier_per_row":published_errors,"dev_seed_per_row":dev_seeds,"evaluation_batch":eval_batch}))?,
        )?;
    }
    let checkpoint = tmp.path().join("ema.bin");
    net.save_ema(&checkpoint).map_err(anyhow::Error::msg)?;
    let (pct, peak, samples) = sampler.window(admission_start, admission_end);
    let updates = r
        .parent_updates
        .checked_add(net.optimizer_updates())
        .context("update count overflow")?;
    let receipt = json!({"schema":"selfplay-fit-v1","wave":r.wave,"parent_sha256":r.parent_sha256,
        "recipe_sha256":factual::digest(plan)?,"fit_binary_sha256":factual::digest(&std::env::current_exe()?)?,
        "ema_sha256":factual::digest(&checkpoint)?,"updates_since_warm_start":updates,
        "games_generated":games,"rows_generated":rows,"train_games":fresh.len(),"replay_seeds":history,
        "window_waves":replay_window,"siblings_from_wave":siblings_from,"new_wave_train_parent_then_epochs":train_scores,
        "proof_attempts_exact_wdl_incomplete":proofs,"proved_low_bag_rows":proof_rows,"value_rows":outcomes,
        "admission":{"start_ms":admission_start,"end_ms":admission_end,"gpu_mean_pct":pct,"peak_gpu_mib":peak,"samples":samples},
        "epochs":epochs,"held_out_parent_then_epochs":validation,"draw_return_schema":SCHEMA,"sibling_weight":sibling_weight,"lr":lr,"passes":passes,"batch_max":256,"physical_batch_max":physical,"static_games":0});
    fs::write(
        tmp.path().join("fit.json"),
        serde_json::to_vec_pretty(&receipt)?,
    )?;
    drop(sampler);
    fs::rename(tmp.path(), output)?;
    Ok(())
}
