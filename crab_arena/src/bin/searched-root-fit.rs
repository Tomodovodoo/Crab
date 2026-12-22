use anyhow::{Context, Result, ensure};
use crab_arena::{
    factual,
    searched_root::{
        self, Group,
        loss::{PairTarget, evaluate, match_points, sigmoid},
        scorer::observation,
    },
};
use crab_core::movegen::Kwg;
use crab_inference::lane::{Model, OUTPUT, Observation, SEARCHED_EMA_DECAY};
use rand::{SeedableRng, rngs::StdRng, seq::SliceRandom};
use serde::Deserialize;
use serde_json::{Value, json};
use std::{
    collections::{HashMap, HashSet},
    fs,
    io::{BufRead, BufReader, Write},
    path::Path,
    time::{Instant, SystemTime, UNIX_EPOCH},
};

struct Example {
    seed: u64,
    identity: Option<[u8; 32]>,
    obs: [Observation; 2],
    target: PairTarget,
    classical: Option<usize>,
    /// (native cutoff gap, searched terminal gap) for each independent half of the deals.
    folds: Option<[(f64, f64); 2]>,
}

fn example(lex: &Kwg, g: Group) -> Result<Example> {
    let [a, b] = &g.siblings;
    let target = PairTarget::new(
        [a.after_margin, b.after_margin],
        [&a.settled_spreads, &b.settled_spreads],
        [&a.four, &b.four]
            .map(|hs| Some(hs.iter().map(|h| f64::from(h.margin)).sum::<f64>() / hs.len() as f64)),
        [&a.four, &b.four].map(|hs| {
            Some(hs.iter().map(|h| f64::from(h.native_mp)).sum::<f64>() / hs.len() as f64)
        }),
    );
    let folds = std::array::from_fn(|half| {
        let mut native = 0.;
        let mut searched = 0.;
        let mut n = 0;
        for w in (half..g.world_seeds.len()).step_by(2) {
            native += f64::from(a.four[w].native_mp) - f64::from(b.four[w].native_mp);
            searched += match_points(a.settled_spreads[w]) - match_points(b.settled_spreads[w]);
            n += 1;
        }
        (native / f64::from(n), searched / f64::from(n))
    });
    Ok(Example {
        seed: g.seed,
        identity: Some(g.identity),
        target,
        folds: Some(folds),
        classical: Some(usize::from(
            b.static_equity > a.static_equity
                || (b.static_equity == a.static_equity && b.legal_row < a.legal_row),
        )),
        obs: [
            observation(lex, &g.before, &a.board, &a.context)?,
            observation(lex, &g.before, &b.board, &b.context)?,
        ],
    })
}

fn partition(lex: &Kwg, dir: &Path, split: &str) -> Result<(Vec<Example>, Value)> {
    let mut items = Vec::new();
    let plan = searched_root::read(dir, |g| {
        items.push(example(lex, g)?);
        Ok(())
    })?;
    ensure!(plan["split"] == split);
    Ok((items, plan))
}

#[derive(Deserialize)]
struct SmokeSibling {
    board: Vec<u8>,
    context: Vec<f32>,
    after_margin: i32,
    settled_spreads: Vec<i32>,
}
#[derive(Deserialize)]
struct SmokeGroup {
    split: String,
    seed: u64,
    before: Vec<u8>,
    world_seeds: Vec<u64>,
    siblings: [SmokeSibling; 2],
}
fn smoke(lex: &Kwg, path: &Path) -> Result<(Vec<Example>, Vec<Example>)> {
    ensure!(
        factual::digest(path)?
            == "dd8d03ff6671aa1c3bad3cbab7b12c1c7c1510e93812f2e69c77298ae74262c5"
    );
    let mut train = vec![];
    let mut dev = vec![];
    let mut seeds = HashSet::new();
    for line in BufReader::new(fs::File::open(path)?).lines() {
        let g: SmokeGroup = serde_json::from_str(&line?)?;
        ensure!(seeds.insert(g.seed) && g.world_seeds.len() == 4);
        let [a, b] = &g.siblings;
        ensure!(a.settled_spreads.len() == 4 && b.settled_spreads.len() == 4);
        let target = PairTarget::new(
            [a.after_margin, b.after_margin],
            [&a.settled_spreads, &b.settled_spreads],
            [None, None],
            [None, None],
        );
        let item = Example {
            seed: g.seed,
            identity: None,
            target,
            classical: None,
            folds: None,
            obs: [
                observation(lex, &g.before, &a.board, &a.context)?,
                observation(lex, &g.before, &b.board, &b.context)?,
            ],
        };
        match (g.split.as_str(), g.seed % 10) {
            ("train", 0..=7) => train.push(item),
            ("dev", 8) => dev.push(item),
            _ => anyhow::bail!("physical split mismatch"),
        }
    }
    ensure!(train.len() == 32 && dev.len() == 32);
    Ok((train, dev))
}

#[derive(Default)]
struct Metrics {
    objective: f64,
    brier: f64,
    gap_mse: f64,
    regret: f64,
    played_regret: f64,
    spread_error: f64,
    static_regret: f64,
    rank_correct: usize,
    static_correct: usize,
    decisive: usize,
}
fn validate(model: &Model, dev: &[Example], micro: usize) -> Result<Value> {
    let mut m = Metrics::default();
    let mut correction_gains: HashMap<u64, (f64, usize)> = HashMap::new();
    let mut native_error = 0.;
    let mut corrected_error = 0.;
    let mut correction_mse = 0.;
    let mut zero_correction_mse = 0.;
    let mut native_regret = 0.;
    let mut corrected_regret = 0.;
    for rows in dev.chunks(micro) {
        let obs: Vec<_> = rows.iter().flat_map(|g| g.obs.iter().cloned()).collect();
        let raw = model.predict(&obs).map_err(anyhow::Error::msg)?;
        ensure!(raw.len() == obs.len() * OUTPUT && raw.iter().all(|v| v.is_finite()));
        for (r, out) in rows.iter().zip(raw.chunks_exact(2 * OUTPUT)) {
            let t = r.target;
            if let Some(folds) = r.folds {
                for (j, value) in t.values.iter().enumerate() {
                    let target = value
                        .native_correction
                        .context("missing correction target")?;
                    correction_mse += 0.5 * (f64::from(out[j * OUTPUT + 5]) - target).powi(2);
                    zero_correction_mse += 0.5 * target.powi(2);
                }
                let correction = f64::from(out[5]) - f64::from(out[OUTPUT + 5]);
                let mut gain = 0.;
                for half in 0..2 {
                    let (native, _) = folds[half];
                    let grade = folds[1 - half].1;
                    let hybrid = native + correction;
                    native_error += 0.5 * (native - grade).powi(2);
                    corrected_error += 0.5 * (hybrid - grade).powi(2);
                    let regret = |pick_a: bool| {
                        if pick_a {
                            (-grade).max(0.)
                        } else {
                            grade.max(0.)
                        }
                    };
                    native_regret += 0.5 * regret(native >= 0.);
                    corrected_regret += 0.5 * regret(hybrid >= 0.);
                    gain += 0.5
                        * (f64::from(i32::from(hybrid >= 0.)) - f64::from(i32::from(native >= 0.)))
                        * grade;
                }
                let e = correction_gains.entry(r.seed).or_default();
                e.0 += gain;
                e.1 += 1;
            }
            m.objective += evaluate(out, OUTPUT, &[t]).0;
            let p = [sigmoid(out[1].into()), sigmoid(out[OUTPUT + 1].into())];
            let delta = t.values[0].mp - t.values[1].mp;
            m.gap_mse += (p[0] - p[1] - delta).powi(2);
            let best = t.values[0].mp.max(t.values[1].mp);
            let selected = usize::from(out[OUTPUT + 3] > out[3]);
            m.regret += best - t.values[selected].mp;
            m.played_regret += best - t.values[0].mp;
            if let Some(j) = r.classical {
                m.static_regret += best - t.values[j].mp;
                if delta != 0. {
                    m.decisive += 1;
                    m.static_correct += usize::from(t.values[j].mp == best);
                    m.rank_correct += usize::from(t.values[selected].mp == best);
                }
            }
            for j in 0..2 {
                let v = t.values[j];
                m.brier += 0.5 * (p[j] * p[j] - 2. * p[j] * v.mp + v.mp_square);
                m.spread_error += 0.5
                    * 32_f64.powi(2)
                    * ((f64::from(out[j * OUTPUT]) - v.residual).powi(2) + v.variance);
            }
        }
    }
    let n = dev.len() as f64;
    let correction = if correction_gains.is_empty() {
        None
    } else {
        let mean = correction_gains.values().map(|&(sum, _)| sum).sum::<f64>() / n;
        let groups = correction_gains.len() as f64;
        let se = (groups / (groups - 1.)
            * correction_gains
                .values()
                .map(|&(s, k)| (s - mean * k as f64).powi(2))
                .sum::<f64>())
        .sqrt()
            / n;
        Some(
            json!({"native_gap_mse":native_error/n,"corrected_gap_mse":corrected_error/n,
            "native_correction_mse":correction_mse/n,"zero_correction_mse":zero_correction_mse/n,
            "native_decision_regret":native_regret/n,"corrected_decision_regret":corrected_regret/n,
            "corrected_minus_native_pp":100.*mean,"physical_seed_cluster_se_pp":100.*se,"physical_seeds":groups}),
        )
    };
    Ok(
        json!({"roots":dev.len(),"objective":m.objective/n,"terminal_brier":m.brier/n,
        "paired_gap_mse":m.gap_mse/n,"paired_rank_regret":m.regret/n,
        "recorded_move_regret":m.played_regret/n,"terminal_spread_rmse":(m.spread_error/n).sqrt(),
        "classical_regret":dev[0].classical.map(|_|m.static_regret/n),
        "crossfit_native_correction":correction,
        "neural_minus_classical_mp":dev[0].classical.map(|_|(m.static_regret-m.regret)/n),
        "decisive_pairs":m.decisive,"neural_correct":m.rank_correct,"classical_correct":m.static_correct}),
    )
}

const RECIPE: &str = "searched-ema-cosine-v1";

fn learning_rate(step: usize, total: usize, warmup: usize, peak: f32) -> f32 {
    if step <= warmup {
        return peak * (step as f32 / warmup as f32);
    }
    let progress = (step - warmup) as f64 / (total - warmup) as f64;
    peak * (0.1 + 0.45 * (1. + (std::f64::consts::PI * progress).cos())) as f32
}

/// Prefer a checkpoint that clears all three correction controls. Within
/// either tier minimize cross-fitted regret, gap error, then terminal gap error.
fn selection(dev: &Value, smoke: bool) -> Result<(bool, f64, f64, f64)> {
    let gap = dev["paired_gap_mse"].as_f64().context("nonfinite MP gap")?;
    if smoke {
        return Ok((true, gap, 0., 0.));
    }
    let c = &dev["crossfit_native_correction"];
    let read = |k: &str| c[k].as_f64().with_context(|| format!("nonfinite {k}"));
    let regret = read("corrected_decision_regret")?;
    let mse = read("corrected_gap_mse")?;
    let fails = regret > read("native_decision_regret")?
        || mse > read("native_gap_mse")?
        || read("native_correction_mse")? > read("zero_correction_mse")?;
    Ok((fails, regret, mse, gap))
}

fn main() -> Result<()> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    if args == ["--recipe"] {
        println!("{RECIPE}");
        return Ok(());
    }
    let [mode, graph, data, out, epochs, micro, effective, lr] = args.as_slice() else {
        anyhow::bail!(
            "fit|pilot|smoke KWG RELEASE_PARENT|SMOKE_JSONL OUT EPOCHS ROOTS_PER_MICROBATCH ROOTS_PER_STEP LR"
        );
    };
    ensure!(
        matches!(mode.as_str(), "fit" | "pilot" | "smoke")
            && factual::digest(graph.as_ref())? == factual::GRAPH
    );
    let (epochs, micro, effective, lr): (usize, usize, usize, f32) = (
        epochs.parse()?,
        micro.parse()?,
        effective.parse()?,
        lr.parse()?,
    );
    ensure!(epochs > 0 && micro > 0 && effective >= micro && lr.is_finite() && lr > 0.);
    let lex = Kwg::from_bytes(&fs::read(graph)?).map_err(anyhow::Error::msg)?;
    let path = Path::new(data);
    let (train, dev, source) = if mode != "smoke" {
        let (train, t) = partition(&lex, &path.join("train"), "train")?;
        let (dev, d) = partition(&lex, &path.join("dev"), "dev")?;
        ensure!((mode == "pilot" || train.len() >= 50000) && !train.is_empty() && !dev.is_empty());
        for k in [
            "factual",
            "kwg",
            "klv",
            "producer",
            "inner",
            "nodes",
            "teacher",
            "candidate_policy",
        ] {
            ensure!(
                t[k] == d[k],
                "different release parents or teacher settings: {k}"
            );
        }
        let hashes = ["train", "dev"].map(|s| factual::digest(&path.join(s).join("release.json")));
        let [a, b] = hashes;
        (train, dev, json!({"train":a?,"dev":b?}))
    } else {
        let (train, dev) = smoke(&lex, path)?;
        (train, dev, json!({"smoke":factual::digest(path)?}))
    };
    let train_seeds: HashSet<_> = train.iter().map(|r| r.seed).collect();
    let dev_seeds: HashSet<_> = dev.iter().map(|r| r.seed).collect();
    ensure!(train_seeds.is_disjoint(&dev_seeds));
    let train_ids: HashSet<_> = train.iter().filter_map(|r| r.identity).collect();
    ensure!(
        dev.iter()
            .filter_map(|r| r.identity)
            .all(|id| !train_ids.contains(&id)),
        "transposed root repeated across physical splits"
    );
    let out = Path::new(out);
    fs::create_dir(out).context("new training directory")?;
    let mut model = Model::searched(256, 6, 20261128).map_err(anyhow::Error::msg)?;
    ensure!(
        model.parameters() >= 6_000_000,
        "expected the full production trunk"
    );
    let mut opt = model.optimizer().map_err(anyhow::Error::msg)?;
    let mut acc = model.accumulator().map_err(anyhow::Error::msg)?;
    let total_steps = train
        .len()
        .div_ceil(effective)
        .checked_mul(epochs)
        .context("step count overflow")?;
    let warmup = total_steps.div_ceil(20);
    let run = json!({"architecture":"CRABAX01","width":256,"blocks":6,"parameters":model.parameters(),
        "mode":mode,"roots":[train.len(),dev.len()],"physical_seeds":[train_seeds.len(),dev_seeds.len()],
        "source":source,"microbatch_roots":micro,"effective_roots":effective,"epochs":epochs,
        "recipe":RECIPE,"peak_lr":lr,"floor_lr":0.1*lr,"warmup_steps":warmup,
        "total_steps":total_steps,"ema_decay_cap":SEARCHED_EMA_DECAY});
    fs::write(out.join("run.json"), serde_json::to_vec_pretty(&run)?)?;
    let mut log = fs::File::create(out.join("epochs.jsonl"))?;
    let mut order: Vec<_> = (0..train.len()).collect();
    let mut rng = StdRng::seed_from_u64(20261128);
    let mut best = None;
    let mut completed = 0;
    for epoch in 0..=epochs {
        let start_ms = SystemTime::now().duration_since(UNIX_EPOCH)?.as_millis();
        let start = Instant::now();
        let first_step = completed + 1;
        if epoch > 0 {
            order.shuffle(&mut rng);
            for step in order.chunks(effective) {
                for chunk in step.chunks(micro) {
                    let obs: Vec<_> = chunk
                        .iter()
                        .flat_map(|&j| train[j].obs.iter().cloned())
                        .collect();
                    let targets: Vec<_> = chunk.iter().map(|&j| train[j].target).collect();
                    model
                        .accumulate(&mut acc, &obs, |raw| {
                            evaluate(raw, OUTPUT, &targets)
                                .1
                                .into_iter()
                                .map(|v| (v / step.len() as f64) as f32)
                                .collect()
                        })
                        .map_err(anyhow::Error::msg)?;
                }
                completed += 1;
                model
                    .step(
                        &mut opt,
                        &mut acc,
                        learning_rate(completed, total_steps, warmup, lr),
                    )
                    .map_err(anyhow::Error::msg)?;
            }
        }
        model.synchronize().map_err(anyhow::Error::msg)?;
        let seconds = start.elapsed().as_secs_f64();
        let end_ms = SystemTime::now().duration_since(UNIX_EPOCH)?.as_millis();
        // Reload the exact EMA file that can be promoted. The raw training
        // parameters and Adam moments remain live for the next epoch.
        let (dev_metrics, checkpoint) = if epoch == 0 {
            (validate(&model, &dev, micro)?, None)
        } else {
            let checkpoint = tempfile::NamedTempFile::new_in(out)?;
            model
                .save(checkpoint.path(), Some(&opt))
                .map_err(anyhow::Error::msg)?;
            let ema = Model::load(checkpoint.path()).map_err(anyhow::Error::msg)?;
            (validate(&ema, &dev, micro)?, Some(checkpoint))
        };
        let metric = selection(&dev_metrics, mode == "smoke")?;
        if let Some(checkpoint) = checkpoint
            && best.is_none_or(|old| metric < old)
        {
            let digest = factual::digest(checkpoint.path())?;
            checkpoint.persist(out.join("best.crabax"))?;
            best = Some(metric);
            let mut receipt = tempfile::NamedTempFile::new_in(out)?;
            serde_json::to_writer_pretty(
                &mut receipt,
                &json!({"epoch":epoch,"sha256":digest,"recipe":RECIPE,"weights":"ema",
                  "passes_native_controls":!metric.0,"dev":dev_metrics}),
            )?;
            receipt.flush()?;
            receipt.persist(out.join("best.json"))?;
        }
        let event = json!({"epoch":epoch,"train_start_unix_ms":start_ms,"train_end_unix_ms":end_ms,
            "weights":if epoch==0 {"initial"} else {"ema"},"optimizer_steps":completed,
            "first_lr":(epoch>0).then(||learning_rate(first_step,total_steps,warmup,lr)),
            "last_lr":(epoch>0).then(||learning_rate(completed,total_steps,warmup,lr)),
            "train_seconds":seconds,"train_afterboards_per_s":
            if epoch==0 {0.} else {2.*train.len() as f64/seconds},"dev":dev_metrics});
        writeln!(log, "{event}")?;
        log.flush()?;
        println!("{event}");
    }
    Ok(())
}
