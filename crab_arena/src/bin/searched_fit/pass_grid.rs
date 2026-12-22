//! Use held-out searched MSE to choose the learning rate and pass before comparing outcome anchors.
use super::*;

const PASSES: [usize; 3] = [1, 3, 10];

#[derive(Default)]
struct Timing {
    examples: usize,
    seconds: f64,
    busy_seconds: f64,
    sampled_seconds: f64,
    peak: f64,
    samples: usize,
}
impl Timing {
    fn record(&mut self, n: usize, seconds: f64, util: Option<f64>, peak: f64, samples: usize) {
        self.examples += n;
        self.seconds += seconds;
        if let Some(util) = util {
            self.busy_seconds += util * seconds;
            self.sampled_seconds += seconds;
        }
        self.peak = self.peak.max(peak);
        self.samples += samples;
    }
}

fn improves(value: f64, best: Option<f64>) -> bool {
    best.is_none_or(|old| value < old)
}

pub fn run(
    r: &Recipe,
    recipe: &Path,
    output: &Path,
    tmp: tempfile::TempDir,
    sampler: gpu_samples::Sampler,
    train: Vec<Root>,
    dev: Vec<Root>,
    cohorts: Vec<Value>,
    binaries: BTreeSet<String>,
    parent: Dev,
    warm: Option<Dev>,
    init: impl Fn() -> Result<LeafCritic>,
) -> Result<()> {
    let fit_binary = factual::digest(&std::env::current_exe()?)?;
    let min_rate = min_examples_s(r.shared_fit);
    let parent_train = evaluate(&mut init()?, &train, None, false)?;
    let dev_seeds = dev.iter().map(|g| g.seed).collect::<BTreeSet<_>>();
    let train_seeds = train.iter().map(|g| g.seed).collect::<BTreeSet<_>>();
    ensure!(
        dev_seeds.is_disjoint(&train_seeds),
        "training and held-out deals overlap"
    );
    let mut trials = Vec::new();
    let mut best: Option<(usize, f64, f32, usize)> = None;
    let mut selected_outcomes = BTreeMap::new();
    let ema = tmp.path().join("ema.bin");
    for arm in 0..=RATES.len() {
        let alternate = arm == RATES.len();
        let (lr, limit, anchor) = if alternate {
            let (_, _, lr, pass) = best.context("no base-grid winner")?;
            (lr, pass, ANCHORS[1])
        } else {
            (RATES[arm], PASSES[2], ANCHORS[0])
        };
        let mut net = init()?;
        let mut timing = Timing::default();
        for pass in 1..=limit {
            let t = Instant::now();
            let begin = gpu_samples::unix_ms();
            let n = epoch(
                &mut net,
                &train,
                pass,
                r.wave,
                anchor,
                lr,
                None,
                &mut FitGuard::new(&sampler, min_rate),
                None,
                r.equal_band_batches,
            )?;
            let seconds = t.elapsed().as_secs_f64();
            let (util, peak, samples) = sampler.window(begin, gpu_samples::unix_ms());
            ensure!(
                samples > 0 && peak <= MAX_GPU_MIB,
                "epoch guard: {peak} MiB, {samples} samples"
            );
            check_fit_rate(n as f64 / seconds, min_rate)?;
            timing.record(n, seconds, util, peak, samples);
            if (alternate && pass != limit) || (!alternate && !PASSES.contains(&pass)) {
                continue;
            }
            let candidate = evaluate(&mut net, &dev, None, false)?;
            let fitted_train = evaluate(&mut net, &train, None, false)?;
            let paired =
                paired_report::summary(&parent, warm.as_ref(), &candidate, &r.parent_sha256, true)?;
            let gain = mse_gain(&parent, &candidate, 0);
            let train_gain = mse_gain(&parent_train, &fitted_train, 0);
            let [brier, nll] = outcome_gains(&parent, &candidate);
            let score = candidate.pooled.searched_mse;
            let index = trials.len();
            let trial = json!({"grid_stage":if alternate {"compare_anchor"} else {"learning_rate_and_pass"},
                "lr":lr,"pass":pass,"outcome_anchor":anchor,"shared_fit":r.shared_fit,"min_examples_s":min_rate,"dev":candidate.json(),"train":fitted_train.json(),
                "train_searched_mse_gain":train_gain,"gain":{"searched_mse":gain,"outcome_brier":brier,"outcome_nll":nll},
                "searched_mse_improvement":gain.improvement,"paired_game_se":gain.paired_game_se,"paired_searched_error":paired,
                "outcome_brier_warning":brier.improvement< -0.002,"examples":timing.examples,"seconds":timing.seconds,
                "examples_s":timing.examples as f64/timing.seconds,"gpu_mean_pct":(timing.sampled_seconds>0.).then(||timing.busy_seconds/timing.sampled_seconds),
                "peak_gpu_mib":timing.peak,"gpu_samples":timing.samples});
            if improves(score, best.map(|b| b.1)) {
                best = Some((index, score, lr, pass));
                net.save_ema(&ema).map_err(anyhow::Error::msg)?;
                selected_outcomes = candidate.outcome_by_game;
            }
            println!("{trial}");
            trials.push(trial);
        }
    }
    let index = best.context("missing grid selection")?.0;
    let selected = &trials[index];
    let dev_games = dev_seeds.len();
    let report = json!({"schema":"searched-reply-fit-v2","grid_policy":"Choose lowest held-out searched MSE over 3 learning rates and passes 1,3,10 with outcome anchor 0.02. Compare 0.10 only at winning learning rate/pass. Exact ties retain first evaluated cell.",
        "timing_scope":"Cumulative optimizer intervals through the cell pass, excluding evaluation. GPU utilization is device-wide.",
        "recipe_sha256":factual::digest(recipe)?,"fit_binary_sha256":fit_binary,"producer_binaries":binaries,"cohorts":cohorts,
        "wave":r.wave,"target":r.target,"teacher":r.teacher,"replay_window":r.replay_window,"physical_batch":PHYSICAL_BATCH,"logical_batch":256,
        "shared_fit":r.shared_fit,"min_examples_s":min_rate,"precision_floor_se":PRECISION_FLOOR_SE,
        "train_games":train_seeds.len(),"dev_games":dev_games,"train_roots":train.len(),"dev_roots":dev.len(),"train_seeds":train_seeds,"dev_seeds":dev_seeds,
        "dev_sample_warning":(dev_games<=2).then(||format!("Only {dev_games} held-out games.")),
        "parent_train":parent_train.json(),"parent":parent.json(),"parent_sha256":r.parent_sha256,
        "gen0":warm.as_ref().unwrap_or(&parent).json(),"gen0_sha256":paired_report::GEN0_SHA,"ema_sha256":factual::digest(&ema)?,
        "parent_played_by_seed_brier_sum_nll_sum_rows":parent.outcome_by_game,"selected_played_by_seed_brier_sum_nll_sum_rows":selected_outcomes,
        "paired_searched_error":selected["paired_searched_error"],"best_trial_index":index,"selected":selected,"trials":trials});
    fs::write(
        tmp.path().join("fit.json"),
        serde_json::to_vec_pretty(&report)?,
    )?;
    fs::copy(recipe, tmp.path().join("recipe.json"))?;
    drop(sampler);
    fs::rename(tmp.path(), output)?;
    Ok(())
}
