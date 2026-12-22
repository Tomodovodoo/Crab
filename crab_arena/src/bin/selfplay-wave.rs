//! Produce, freeze and fit one wave. Resume the same command after interruption.
use anyhow::{Context, Result, ensure};
use crab_arena::factual::digest;
use crab_arena::{gen0, stage2_raw::RawGameManifest};
use serde::Deserialize;
use serde_json::{Value, json};
use std::{
    fs,
    io::Write,
    path::{Path, PathBuf},
    process::{Command, Stdio},
    time::Instant,
};

#[path = "shared/gpu_samples.rs"]
mod gpu_samples;
#[path = "selfplay_wave/series.rs"]
mod series;

const WARM: &str = "60b3a2d5ff07476d75a8b0b32d1c52e111a0d0c9fd202d6d46737862a3667548";
const BASE: u64 = 6_460_400_000_000_000_000;
const GAMES: u32 = 1024;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Assets {
    kwg: PathBuf,
    klv: PathBuf,
    warm: PathBuf,
    archive: PathBuf,
    workers: usize,
    #[serde(default)]
    prune_late: bool,
}

fn read(path: &Path) -> Result<Value> {
    serde_json::from_slice(&fs::read(path).with_context(|| path.display().to_string())?)
        .map_err(Into::into)
}

fn record(path: &Path, value: &Value) -> Result<()> {
    if path.try_exists()? {
        ensure!(
            read(path)? == *value,
            "registration changed: {}",
            path.display()
        );
    } else {
        let mut f = tempfile::NamedTempFile::new_in(path.parent().unwrap())?;
        serde_json::to_writer_pretty(&mut f, value)?;
        f.flush()?;
        f.as_file().sync_all()?;
        f.persist_noclobber(path)?;
    }
    Ok(())
}

fn seed_ranges(seeds: impl Iterator<Item = u64>) -> Vec<(u64, u64)> {
    let mut ranges: Vec<(u64, u64)> = Vec::new();
    for seed in seeds {
        if let Some((start, count)) = ranges.last_mut()
            && *start + *count == seed
        {
            *count += 1;
        } else {
            ranges.push((seed, 1));
        }
    }
    ranges
}

fn main() -> Result<()> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    if args.first().is_some_and(|s| s == "series") {
        return series::run(&args[1..]);
    }
    let generate_only = args.last().is_some_and(|s| s == "--generate-only");
    let shared_fit = args.last().is_some_and(|s| s == "--shared-fit");
    let [settings, root, wave, parent] =
        &args[..args.len() - usize::from(generate_only || shared_fit)]
    else {
        anyhow::bail!(
            "selfplay-wave ASSETS.json LINEAGE WAVE PARENT_WAVE [--generate-only|--shared-fit]"
        )
    };
    let wave: u32 = wave.parse()?;
    let parent: u32 = parent.parse()?;
    ensure!(wave > parent && wave > 0);
    let a: Assets = serde_json::from_slice(&fs::read(settings)?)?;
    ensure!(
        a.kwg.is_absolute()
            && a.klv.is_absolute()
            && a.archive.is_absolute()
            && a.warm.is_absolute()
    );
    ensure!(digest(&a.warm)? == WARM && (1..=32).contains(&a.workers));
    let root = std::path::absolute(root)?;
    fs::create_dir_all(&root)?;
    let lock = fs::OpenOptions::new()
        .create(true)
        .read(true)
        .write(true)
        .truncate(false)
        .open(root.join("wave.lock"))?;
    lock.try_lock().context("another wave owns this lineage")?;
    let wave_dir = |n: u32| root.join("waves").join(n.to_string());
    let work = wave_dir(wave);
    fs::create_dir_all(&work)?;
    if generate_only {
        record(&work.join("shared-generation"), &json!(true))?;
    }
    let exe = std::env::current_exe()?;
    let bin = |name: &str| exe.with_file_name(format!("{name}{}", std::env::consts::EXE_SUFFIX));
    let producer = bin("stage2-produce");
    let trainer = bin("selfplay-fit");
    let arena = bin("crab-arena");
    let producer_sha = digest(&producer)?;
    let registration = work.join("registration.json");
    let existing = registration
        .is_file()
        .then(|| read(&registration))
        .transpose()?;
    // A resumed wave keeps its registered play even when the next wave opts in.
    let prune_late = match &existing {
        None => a.prune_late,
        Some(prior) => match prior.get("late_policy").and_then(Value::as_str) {
            None | Some("flat-1024") => false,
            Some("paired-halving-1024") => true,
            Some(policy) => anyhow::bail!("unknown registered late policy {policy}"),
        },
    };
    let target_plan = work.join("target-settings.json");
    let target_defaults = root.join("target-settings.json");
    let target = if target_plan.is_file() {
        Some(read(&target_plan)?)
    } else if target_defaults.is_file() {
        let plan = read(&target_defaults)?;
        let first = plan["first_wave"]
            .as_u64()
            .context("missing target transition wave")?;
        if u64::from(wave) >= first {
            ensure!(
                first > 0 && existing.is_none(),
                "target transition requires a new wave"
            );
            let mut plan = plan;
            // Pin the full-turn allocator in the wave's own copy. A lineage
            // file that omits it takes sequential halving.
            if plan.get("full_halving").is_none() {
                plan["full_halving"] = true.into();
            }
            record(&target_plan, &plan)?;
            Some(plan)
        } else {
            None
        }
    } else {
        None
    };
    // The producer labels sibling pairs on 64 keep-conditioned worlds. A plan
    // registered with another count belongs to an older producer.
    if let Some(plan) = &target {
        ensure!(
            plan.get("keep_worlds").is_none_or(|n| n == 64),
            "registered sibling worlds differ from the producer's 64"
        );
    }
    // A pinned plan or registration keeps the allocator it recorded. Plans
    // written before the allocator was a setting used Top-Two on full turns.
    // A new wave without either takes sequential halving.
    let full_halving = match (&target, &existing) {
        (Some(plan), _) => plan["full_halving"] == true,
        (None, Some(prior)) => prior
            .get("allocators")
            .is_some_and(|a| a["full"] == "halving"),
        (None, None) => true,
    };
    let allocators = crab_arena::stage2_raw::allocators(full_halving);
    let actor_wave = existing
        .as_ref()
        .and_then(|r| r["actor_wave"].as_u64())
        .map(u32::try_from)
        .transpose()?
        .unwrap_or(parent);
    let load_parent = |n: u32| -> Result<(PathBuf, String, u64)> {
        if n == 0 {
            return Ok((a.warm.clone(), WARM.to_owned(), 0));
        }
        let fit = wave_dir(n).join("fit");
        let receipt = read(&fit.join("fit.json"))?;
        let path = fit.join("ema.bin");
        let sha = digest(&path)?;
        ensure!(receipt["ema_sha256"] == sha);
        Ok((
            path,
            sha,
            receipt["updates_since_warm_start"]
                .as_u64()
                .context("parent updates")?,
        ))
    };
    let (actor, actor_sha, _) = load_parent(actor_wave)?;
    let raw = root.join("raw");
    let first = BASE + u64::from(wave - 1) * u64::from(GAMES);
    let count = if wave == 1 { GAMES } else { 3 * GAMES / 4 };
    let mut actors = vec![(actor.as_path(), actor_sha.as_str(), first, count)];
    if count < GAMES {
        actors.push((&a.warm, WARM, first + u64::from(count), GAMES - count));
    }
    let mut cohorts = Vec::new();
    for &(_, sha, seed, n) in &actors {
        cohorts.push(json!({"raw":raw,"wave":wave,"first":seed,"games":n,"actor_sha256":sha,"producer_sha256":producer_sha}));
    }
    // The evaluator verifies every pair and fork against complete.json during replay.
    // Hash the sorted, named receipts so all waves use the same archive.
    let mut manifests = std::collections::BTreeMap::new();
    for entry in fs::read_dir(&a.archive)? {
        let dir = entry?.path();
        if dir.join("pair.json").is_file() {
            let name = dir
                .file_name()
                .and_then(|n| n.to_str())
                .context("archive entry name")?;
            manifests.insert(name.to_owned(), digest(&dir.join("complete.json"))?);
        }
    }
    ensure!(!manifests.is_empty(), "empty archive");
    use sha2::{Digest, Sha256};
    let archive_sha = format!("{:x}", Sha256::digest(serde_json::to_vec(&manifests)?));
    record(
        &root.join("archive-identity.json"),
        &json!({"archive_sha256":archive_sha}),
    )?;
    let generated = work.join("generation.json");
    if shared_fit {
        ensure!(
            generated.is_file(),
            "shared fit requires completed generation"
        );
        record(&work.join("shared-fit"), &json!(true))?;
    }
    let legacy = existing
        .as_ref()
        .is_some_and(|r| r["recipe_sha256"].is_string());
    if legacy {
        let prior = existing.as_ref().unwrap();
        ensure!(
            prior["recipe_sha256"] == digest(&work.join("recipe.json"))?
                && prior["archive"] == json!(a.archive)
                && prior["workers"] == a.workers
                && prior["batch"] == 128
                && prior["depth"] == 2
                && wave == 1
                && parent == 0
                && (generated.is_file() || prior["producer"] == producer_sha),
            "legacy generation mismatch"
        );
        // Preserve the original registration including all historical binary digests.
        cohorts = read(&work.join("recipe.json"))?["cohorts"]
            .as_array()
            .context("legacy cohorts")?
            .clone();
    } else {
        if let Some(prior) = &existing
            && generated.is_file()
        {
            cohorts = prior["cohorts"]
                .as_array()
                .context("published cohorts")?
                .clone();
        }
        let mut settings = json!({"actor_wave":actor_wave,"cohorts":cohorts,
            "workers":a.workers,"batch":128,"depth":2,"archive":a.archive,"archive_sha256":archive_sha});
        if existing.is_none() || existing.as_ref().is_some_and(|p| p.get("allocators").is_some()) {
            settings["allocators"] = allocators.clone();
        }
        if prune_late {
            settings["late_policy"] = crab_arena::stage2_raw::late_policy(true).into();
        }
        record(&registration, &settings)?;
    }
    let fast_command = |program: &Path| {
        let mut cmd = Command::new(program);
        cmd.env("CRAB_STAGE2_FULL_HALVING", if full_halving { "1" } else { "0" });
        for flag in ["CRAB_AXIAL_LANES", "CRAB_RESIDUAL_NORM", "CRAB_PACKED_OPS"] {
            cmd.env(flag, "1");
        }
        cmd.env_remove("CRAB_STAGE2_METER_ARM")
            .env_remove("CRAB_STAGE2_PERMUTATION_TEST");
        cmd
    };
    let mut generation = Vec::new();
    for (model, sha, seed, n) in actors {
        let end = seed + u64::from(n);
        let metrics = work.join(format!("serving-{seed}.json"));
        if !metrics.try_exists()? {
            let started = Instant::now();
            let begin = gpu_samples::unix_ms();
            let samples = work.join(format!("serving-{seed}-{begin}.csv"));
            let sampler = gpu_samples::Sampler::start(&samples)?;
            // Each raw directory was atomically published. A crashed producer
            // can leave completed games in the middle of a seed interval.
            let ready = |s: u64| {
                raw.join(wave.to_string())
                    .join(s.to_string())
                    .join("manifest.json")
                    .is_file()
            };
            let skipped = |s| work.join(format!("skipped-{s}.json"));
            let actual = |s| {
                if skipped(s).is_file() {
                    s | (1 << 63)
                } else {
                    s
                }
            };
            let mut leaf_serving = Vec::new();
            let resumed = (seed..end).filter(|&s| ready(actual(s))).count();
            let mut cursor = seed;
            while cursor < end {
                let lower = actual(cursor);
                if ready(lower) {
                    cursor += 1;
                    continue;
                }
                let mut n = 1u64;
                while cursor + n < end
                    && n < 128
                    && actual(cursor + n) == lower + n
                    && !ready(lower + n)
                {
                    n += 1;
                }
                let result = fast_command(&producer)
                    .arg(&a.kwg)
                    .arg(&a.klv)
                    .arg(model)
                    .arg(&raw)
                    .args([
                        wave.to_string(),
                        lower.to_string(),
                        n.to_string(),
                        a.workers.to_string(),
                    ])
                    .args(["128", "2", "--meter-seconds", "604800"])
                    .args(prune_late.then_some("--prune-late"))
                    .output()?;
                if result.status.success() {
                    ensure!(
                        (lower..lower + n).all(ready),
                        "producer left unfinished games"
                    );
                    let receipt = read(&raw.join(format!("receipt-{wave}-{lower}-{n}.json")))?;
                    ensure!(
                        receipt["played_empty_rows"] == true
                            && receipt["sibling_keep_worlds"] == 64
                            && receipt["separated_siblings"] == !full_halving
                            && receipt["allocators"] == allocators,
                        "producer target settings differ from registration"
                    );
                    if let Some(stats) = receipt.get("leaf_serving") {
                        leaf_serving.push(json!({"first_seed":lower,"games":n,"stats":stats}));
                    }
                    cursor += n;
                    continue;
                }
                let error = String::from_utf8_lossy(&result.stderr);
                eprintln!("{error}");
                // Only an error returned by game() can identify a bad seed. A device,
                // process or publication failure always stops the wave.
                let event: Value = serde_json::from_str(
                    error
                        .lines()
                        .find_map(|line| line.strip_prefix("Error: stage2-game-failure "))
                        .context("producer failed outside game")?,
                )?;
                let failed = event["seed"].as_u64().context("missing failed seed")?;
                ensure!((lower..lower + n).contains(&failed) && !ready(failed));
                let attempt = work.join(format!("failed-{failed}.json"));
                let repeated = attempt.is_file();
                let evidence = json!({"wave":wave,"seed":failed,"reason":event["reason"],"actor_sha256":sha,
                    "producer_sha256":producer_sha});
                record(&attempt, &evidence)?;
                if repeated {
                    ensure!(failed < (1 << 63), "replacement deal also failed twice");
                    record(
                        &skipped(failed),
                        &json!({"twice":evidence,"replacement_seed":failed | (1 << 63)}),
                    )?;
                }
            }
            let elapsed = started.elapsed().as_secs_f64();
            let finish = gpu_samples::unix_ms();
            let (pct, peak, total) = sampler.window(begin, finish);
            drop(sampler);
            let complete_timing = resumed == 0 && total > 0;
            record(
                &metrics,
                &json!({"actor_sha256":sha,"games":n,"previously_published":resumed,"utilization_scope":"device-wide",
                "start_ms":begin,"end_ms":finish,"seconds_this_invocation":elapsed,"gpu_pct_this_invocation":pct,
                "leaf_serving_this_invocation":leaf_serving,"peak_gpu_mib":peak,"gpu_samples":total,"complete_timing":complete_timing,
                "games_s":complete_timing.then(||f64::from(n)/elapsed)}),
            )?;
        }
        generation.push(read(&metrics)?);
    }
    // Group actual published seed IDs into ranges for both the census and the trainer.
    // A replacement uses the high bit of its original deal, outside all scheduled ranges.
    if generated.is_file() && !legacy {
        cohorts = read(&generated)?["cohorts"]
            .as_array()
            .context("published cohorts")?
            .clone();
    } else if !legacy {
        let mut published = Vec::new();
        for cohort in &cohorts {
            let first = cohort["first"].as_u64().context("cohort start")?;
            let n = cohort["games"].as_u64().context("cohort size")?;
            let actual = (first..first + n).map(|planned| {
                if work.join(format!("skipped-{planned}.json")).is_file() {
                    planned | (1 << 63)
                } else {
                    planned
                }
            });
            for (start, count) in seed_ranges(actual) {
                let mut range = cohort.clone();
                range["first"] = start.into();
                range["games"] = count.into();
                published.push(range);
            }
        }
        cohorts = published;
    }
    if !generated.try_exists()? {
        let mut counts = [0usize; 3];
        let mut rows = [0usize; 3];
        let mut proofs = [0u64; 3];
        let (mut value_rows, mut proved_rows, mut sibling_roots) = (0, 0, 0);
        for c in cohorts.iter().filter(|c| c["wave"] == wave) {
            let first = c["first"].as_u64().context("missing seed")?;
            for seed in first..first + c["games"].as_u64().context("missing cohort size")? {
                let dir = raw.join(wave.to_string()).join(seed.to_string());
                let m: RawGameManifest =
                    serde_json::from_slice(&fs::read(dir.join("manifest.json"))?)?;
                ensure!(
                    m.seed == seed
                        && m.generation == wave
                        && m.shard.games == 1
                        && m.shard.first == seed
                        && m.late_policy.as_deref().unwrap_or("flat-1024")
                            == crab_arena::stage2_raw::late_policy(prune_late)
                        && (!full_halving || m.allocators.as_ref() == Some(&allocators))
                        && m.actor_checkpoint_sha256 == c["actor_sha256"]
                        && m.producer_binary_sha256 == c["producer_sha256"]
                        && m.sibling_pricing.as_deref() == Some("opponent-keep")
                );
                let (d, targets) = m
                    .shard
                    .read_with_targets(&dir)?
                    .pop()
                    .context("empty shard")?;
                counts[gen0::split(seed)] += 1;
                rows[gen0::split(seed)] += d.rows.len();
                for (p, n) in proofs.iter_mut().zip(d.proofs) {
                    *p += u64::from(n);
                }
                value_rows += d.rows.iter().filter(|r| r.depth != 1).count();
                proved_rows += d
                    .rows
                    .iter()
                    .filter(|r| r.depth != 1 && r.bag <= 7 && r.proof_ply.is_some())
                    .count();
                sibling_roots += targets.context("missing D2 targets")?.siblings.len();
            }
        }
        record(
            &generated,
            &json!({"wave":wave,"parent_sha256":actor_sha,"cohorts":cohorts,"games_train_dev_test":counts,
            "rows_train_dev_test":rows,"value_rows":value_rows,"proved_low_bag_rows":proved_rows,
            "proof_attempts_exact_wdl_incomplete":proofs,"sibling_roots":sibling_roots,"serving":generation}),
        )?;
    }
    if generate_only {
        return Ok(());
    }
    let (checkpoint, parent_sha, updates) = load_parent(parent)?;
    if wave > 1 {
        let previous = wave_dir(wave - 1);
        ensure!(
            previous.join("wave.json").is_file(),
            "previous fit incomplete"
        );
        let mut history = read(&previous.join("fit/recipe.json"))?["cohorts"]
            .as_array()
            .context("previous cohorts")?
            .clone();
        history.extend(cohorts);
        cohorts = history;
    }
    let ledger = if let Some(plan) = &target {
        let first = plan["first_wave"]
            .as_u64()
            .context("target transition wave")?;
        let recovered = root.join("played-empty");
        for cohort in &mut cohorts {
            if cohort["wave"].as_u64().context("cohort wave")? < first {
                cohort["raw"] = json!(recovered.join("raw"));
            }
        }
        recovered.join("eligible")
    } else {
        root.join("eligible")
    };
    let recipe = work.join("recipe.json");
    record(
        &recipe,
        &json!({"wave":wave,"parent_wave":parent,"parent_updates":updates,
        "parent":checkpoint,"parent_sha256":parent_sha,"kwg":a.kwg,"klv":a.klv,
        "ledger":ledger,"cohorts":cohorts}),
    )?;
    let fit = work.join("fit");
    let attempts = work.join("fit-attempts");
    fs::create_dir_all(&attempts)?;
    if !fit.try_exists()? {
        let binary = digest(&trainer)?;
        let physical = std::env::var("CRAB_FIT_PHYSICAL_BATCH")
            .unwrap_or_else(|_| "256".into())
            .parse::<usize>()?;
        let optimizer_plan = work.join("optimizer.json");
        let defaults = root.join("fit-settings.json");
        let mut optimizer = if optimizer_plan.is_file() {
            read(&optimizer_plan)?
        } else {
            let mut plan = if defaults.is_file() {
                read(&defaults)?
            } else {
                json!({"passes":2,"lr":0.00003})
            };
            // A new wave pins every fit setting. Unset ones take these values.
            for (key, value) in [("sibling_weight", json!(10)), ("window_waves", json!(8))] {
                if plan.get(key).is_none() {
                    plan[key] = value;
                }
            }
            plan
        };
        if let Some(plan) = &target {
            optimizer["siblings_from_wave"] = plan["first_wave"].clone();
            optimizer["target_settings_sha256"] = json!(digest(&target_plan)?);
        }
        let passes = optimizer["passes"].as_u64().context("missing fit passes")?;
        let lr = optimizer["lr"].as_f64().context("missing learning rate")?;
        ensure!(passes > 0 && lr.is_finite() && lr > 0.);
        record(&optimizer_plan, &optimizer)?;
        record(
            &attempts.join(format!("{binary}-b{physical}.json")),
            &json!({
            "recipe_sha256":digest(&recipe)?,"generation_sha256":digest(&generated)?,
            "archive_sha256":archive_sha,"trainer":binary,"physical_batch_max":physical,"optimizer":optimizer}),
        )?;
        let begin = gpu_samples::unix_ms();
        let started = Instant::now();
        ensure!(
            fast_command(&trainer)
                .env("CRAB_FIT_PASSES", passes.to_string())
                .env("CRAB_FIT_LR", lr.to_string())
                // A plan pinned before these keys existed ran at weight 1 and
                // sampled earlier waves down to the newest one's size.
                .env(
                    "CRAB_FIT_SIBLING_WEIGHT",
                    optimizer["sibling_weight"]
                        .as_f64()
                        .unwrap_or(1.)
                        .to_string()
                )
                .env(
                    "CRAB_FIT_WINDOW_WAVES",
                    optimizer["window_waves"].as_u64().unwrap_or(0).to_string()
                )
                .env(
                    "CRAB_FIT_SIBLINGS_FROM_WAVE",
                    optimizer["siblings_from_wave"]
                        .as_u64()
                        .unwrap_or(1)
                        .to_string()
                )
                .arg(&recipe)
                .arg(&fit)
                .status()?
                .success(),
            "fit failed"
        );
        record(
            &work.join("fit-wall.json"),
            &json!({"start_ms":begin,"end_ms":gpu_samples::unix_ms(),
            "seconds":started.elapsed().as_secs_f64(),"receipt_sha256":digest(&fit.join("fit.json"))?}),
        )?;
    }
    let receipt = read(&fit.join("fit.json"))?;
    let optimizer = work.join("optimizer.json");
    if optimizer.is_file()
        && let Some(weight) = read(&optimizer)?["sibling_weight"].as_f64()
    {
        ensure!(
            receipt["sibling_weight"].as_f64() == Some(weight),
            "wrong sibling weight"
        );
        let epochs = receipt["held_out_parent_then_epochs"]
            .as_array()
            .context("missing dev metrics")?;
        ensure!(!epochs.is_empty(), "empty dev metrics");
        for epoch in epochs {
            let pairs = epoch["sibling_pairs"]
                .as_u64()
                .context("missing dev pair count")?;
            ensure!(
                pairs > 0
                    && epoch["sibling_gap_rmse"].is_number()
                    && epoch["sibling_sign_agreements"]
                        .as_u64()
                        .is_some_and(|n| n <= pairs),
                "missing or invalid dev sibling metric"
            );
        }
    }
    if let Some(plan) = &target {
        ensure!(
            receipt["siblings_from_wave"] == plan["first_wave"],
            "fit did not use registered target settings"
        );
    }
    let ema = fit.join("ema.bin");
    ensure!(receipt["recipe_sha256"] == digest(&recipe)? && receipt["ema_sha256"] == digest(&ema)?);
    let trainer_hash = receipt["fit_binary_sha256"]
        .as_str()
        .context("missing fit binary hash")?;
    let physical = receipt["physical_batch_max"]
        .as_u64()
        .context("missing physical batch")?;
    let completed = read(&attempts.join(format!("{trainer_hash}-b{physical}.json")))?;
    ensure!(
        completed["recipe_sha256"] == digest(&recipe)?
            && completed["generation_sha256"] == digest(&generated)?
            && completed["archive_sha256"] == archive_sha
            && completed["trainer"] == trainer_hash
    );
    record(&work.join("fit-registration.json"), &completed)?;
    let archive = work.join("archive.json");
    if !archive.try_exists()? {
        let f = tempfile::NamedTempFile::new_in(&work)?;
        ensure!(
            fast_command(&arena)
                .arg("leaf-archive-eval")
                .arg(&a.archive)
                .arg(&a.kwg)
                .arg(&a.klv)
                .arg(&ema)
                .stdout(Stdio::from(f.reopen()?))
                .status()?
                .success(),
            "archive evaluation failed"
        );
        let metrics = read(f.path())?;
        ensure!(
            metrics["checkpoint_sha256"] == receipt["ema_sha256"]
                && metrics["original_games"]
                    .as_u64()
                    .context("original games")?
                    + metrics["fork_games"].as_u64().context("fork games")?
                    == 2880,
            "incomplete development archive"
        );
        record(&archive, &metrics)?;
    }
    record(
        &work.join("wave.json"),
        &json!({"wave":wave,"parent_wave":parent,"generation":generation,
        "actor_wave":actor_wave,"actor_sha256":actor_sha,"fit_parent_sha256":parent_sha,
        "shared_fit":work.join("shared-fit").is_file(),"fit_registration_sha256":digest(&work.join("fit-registration.json"))?,
        "fit":receipt,"archive_sha256":digest(&archive)?,"registration_sha256":digest(&work.join("registration.json"))?}),
    )?;
    println!("{}", work.join("wave.json").display());
    Ok(())
}
