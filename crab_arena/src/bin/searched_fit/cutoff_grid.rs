use super::*;
use crab_arena::gen0::PublicAction;
use crab_core::movegen::Prepared;
use crab_inference::spatial::leaf::LeafMove;

#[derive(Deserialize, Serialize)]
pub struct Grid {
    pub lr: f32,
    pub passes: usize,
    pub anchor: f32,
    pub parent_recipe_wave: u32,
    pub parent_fit_sha256: String,
    pub games: Vec<Game>,
}
#[derive(Deserialize, Serialize)]
pub struct Game {
    wave: u32,
    seed: u64,
    manifest_sha256: String,
    cutoff_sha256: String,
    cutoff_rows: usize,
    sidecar_sha256: Option<String>,
}
#[derive(Deserialize)]
struct Record {
    schema: String,
    game_seed: u64,
    source_seed: u64,
    split: String,
    source_split: usize,
    checkpoint: String,
    input: Row,
    native_spread: f32,
    label: f32,
    label_pmf: Vec<f32>,
    label_se: f32,
    pricing_worlds: u32,
    last_mover_seat: u8,
}

pub struct Sample {
    pub(super) inputs: Vec<LeafCriticInput>,
    pub(super) label: ReturnLabel,
    pub(super) source: u64,
    bag: u8,
}

fn input(row: &Row, spread: f32, k: &Kwg) -> LeafCriticInput {
    let history = row.history.map(|h| match h.map(|e| (e.action, e.score)) {
        Some((PublicAction::Place(p), score)) => LeafMove::Place(p, score),
        Some((PublicAction::Exchange(n), _)) => LeafMove::Exchange(n),
        Some((PublicAction::Pass, _)) => LeafMove::Pass,
        None => LeafMove::Missing,
    });
    LeafCriticInput::new(
        &Prepared::new(k, &row.board),
        &row.board,
        row.kept,
        row.unassigned,
        row.scores,
        row.bag,
        row.scoreless,
        history,
        row.exchanges,
        spread,
    )
}

pub fn samples(r: &Recipe, k: &Kwg) -> Result<[Vec<Sample>; 2]> {
    let grid = r.cutoff_grid.as_ref().context("missing cutoff grid")?;
    let admissions = r.admissions()?;
    let mut splits: [Vec<Sample>; 2] = Default::default();
    let mut seen = BTreeSet::new();
    for g in &grid.games {
        ensure!(seen.insert(g.seed), "duplicate cutoff game {}", g.seed);
        let a = admissions
            .iter()
            .find(|a| a.wave == g.wave)
            .context("cutoff wave outside recipe")?;
        ensure!(
            a.actor == paired_report::GEN0_SHA
                && a.rung.as_ref().is_some_and(|r| r.depths == [4; 3]
                    && r.held_out_depths == [4; 3]
                    && r.depth_schedule.is_none())
        );
        let dir = a.raw.join(format!("game-{}", g.seed));
        let manifest = dir.join("manifest.json");
        ensure!(factual::digest(&manifest)? == g.manifest_sha256);
        let m: Value = serde_json::from_slice(&fs::read(manifest)?)?;
        ensure!(m["seed"] == g.seed && m["generation"] == g.wave && m["checkpoint"] == a.actor);
        let source = if let Some(e) = m.get("entry") {
            let seed = e["source_seed"].as_u64().context("source seed")?;
            let parent =
                Path::new(e["source_game"].as_str().context("source game")?).join("manifest.json");
            ensure!(
                e["source_sha256"] == factual::digest(&parent)?
                    && e["source_split"] == gen0::split(seed)
            );
            let original: Value = serde_json::from_slice(&fs::read(parent)?)?;
            ensure!(original["seed"] == seed && original.get("entry").is_none());
            seed
        } else {
            g.seed
        };
        let split = gen0::split(source);
        ensure!(split < 2, "reserved source in cutoff recipe");
        let receipt = if let Some(sha) = &g.sidecar_sha256 {
            let p = dir.join("cutoff-receipt.json");
            ensure!(factual::digest(&p)? == *sha);
            let meta: Value = serde_json::from_slice(&fs::read(p)?)?;
            ensure!(meta["source_manifest_sha256"] == g.manifest_sha256);
            meta
        } else {
            m
        };
        let p = dir.join("cutoff.jsonl");
        ensure!(
            receipt["cutoff_sha256"] == g.cutoff_sha256
                && receipt["cutoff_rows"] == g.cutoff_rows
                && factual::digest(&p)? == g.cutoff_sha256
        );
        let rows = &mut splits[split];
        let before = rows.len();
        for line in BufReader::new(fs::File::open(p)?).lines() {
            let mut s: Record = serde_json::from_str(&line?)?;
            ensure!(
                s.schema == "cutoff-searched-v1"
                    && s.game_seed == g.seed
                    && s.source_seed == source
                    && s.source_split == split
                    && s.split == ["train", "dev"][split]
                    && s.checkpoint == a.actor
                    && s.pricing_worlds == 64
                    && s.last_mover_seat <= 1
            );
            ensure!(
                s.input.bag >= 2
                    && s.input.depth == 4
                    && s.native_spread.is_finite()
                    && s.label_se.is_finite()
                    && s.label_se >= 0.
                    && (0. ..=1.).contains(&s.label)
            );
            let pmf: [f32; BINS] = s
                .label_pmf
                .try_into()
                .map_err(|_| anyhow::anyhow!("cutoff PMF length"))?;
            ensure!(
                pmf.iter().all(|p| p.is_finite() && *p >= 0.)
                    && (pmf.iter().sum::<f32>() - 1.).abs() < 1e-4
            );
            let mut inputs = vec![input(&s.input, s.native_spread, k)];
            if split == 0 {
                s.input.transpose();
                inputs.push(input(&s.input, s.native_spread, k));
            }
            rows.push(Sample {
                inputs,
                label: ReturnLabel {
                    pmf,
                    location: 0.,
                    change: [None; 2],
                    sibling: None,
                    searched: Some((s.label, 1.)),
                },
                source,
                bag: s.input.bag,
            });
        }
        ensure!(rows.len() - before == g.cutoff_rows);
    }
    Ok(splits)
}

type Panel = BTreeMap<(&'static str, u64), (f64, usize)>;
fn panel(net: &mut LeafCritic, rows: &[Sample]) -> Result<Panel> {
    let mut result = Panel::new();
    net.swap_average().map_err(anyhow::Error::msg)?;
    for batch in rows.chunks(PHYSICAL_BATCH) {
        let inputs = batch
            .iter()
            .map(|s| s.inputs[0].clone())
            .collect::<Vec<_>>();
        let pred = net.predict(&inputs).map_err(anyhow::Error::msg)?;
        ensure!(pred.len() == batch.len());
        for (s, p) in batch.iter().zip(pred) {
            ensure!(p.mp.is_finite());
            let e = (f64::from(p.mp) - f64::from(s.label.searched.unwrap().0)).powi(2);
            for b in ["pooled", band(s.bag)] {
                let c = result.entry((b, s.source)).or_default();
                c.0 += e;
                c.1 += 1;
            }
        }
    }
    net.swap_average().map_err(anyhow::Error::msg)?;
    Ok(result)
}
fn compare(reference: &Panel, selected: &Panel) -> Value {
    let mut out = json!({});
    for b in ["pooled", "1-7", "8-14", "15-30", "31+"] {
        let mut deltas = Vec::new();
        let mut total = 0.;
        let mut baseline = 0.;
        let mut per_source = Vec::new();
        for (&(band, source), &(sum, n)) in selected {
            if band != b {
                continue;
            }
            let (other, rows) = reference[&(band, source)];
            assert_eq!(n, rows);
            total += sum;
            baseline += other;
            deltas.push((other - sum, n));
            per_source
                .push(json!({"source":source,"rows":n,"selected_sse":sum,"reference_sse":other}));
        }
        let n = deltas.iter().map(|x| x.1).sum::<usize>();
        let games = deltas.len();
        out[b] = if n == 0 {
            Value::Null
        } else {
            let se = (games > 1).then(|| gain(deltas.into_iter()).paired_game_se);
            json!({"rows":n,"source_games":games,"mse":total/n as f64,"reference_mse":baseline/n as f64,
                   "improvement":(baseline-total)/n as f64,"paired_game_se":se,"by_source":per_source})
        };
    }
    out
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
    init: impl Fn() -> Result<LeafCritic>,
    k: &Kwg,
) -> Result<()> {
    let grid = r.cutoff_grid.as_ref().unwrap();
    ensure!(
        grid.passes > 0
            && grid.lr.is_finite()
            && grid.lr > 0.
            && grid.anchor.is_finite()
            && grid.anchor >= 0.
    );
    let [extra, held] = samples(r, k)?;
    ensure!(
        !held.is_empty(),
        "cutoff receipt requires held-out examples"
    );
    let gen0 = panel(&mut init()?, &held)?;
    let min_rate = min_examples_s(r.shared_fit);
    let mut trials = Vec::new();
    let mut panels = Vec::new();
    let mut outcomes = Vec::new();
    let mut train_sources = train.iter().map(|g| g.seed).collect::<BTreeSet<_>>();
    train_sources.extend(extra.iter().map(|s| s.source));
    let dev_sources = dev
        .iter()
        .map(|g| g.seed)
        .chain(held.iter().map(|s| s.source))
        .collect::<BTreeSet<_>>();
    ensure!(train_sources.is_disjoint(&dev_sources));
    let root_exposures = equal_band_order(&train, &mut StdRng::seed_from_u64(0))?.len();
    for (index, cutoffs) in [&[][..], extra.as_slice()].into_iter().enumerate() {
        if index == 1 && cutoffs.is_empty() {
            break; // Score the control, without duplicating it as an augmented fit.
        }
        let mut net = init()?;
        let mut guard = FitGuard::new(&sampler, min_rate);
        let mut examples = 0;
        let start = Instant::now();
        let begin = gpu_samples::unix_ms();
        for pass in 1..=grid.passes {
            examples += epoch_with_cutoffs(
                &mut net,
                &train,
                cutoffs,
                pass,
                r.wave,
                grid.anchor,
                grid.lr,
                None,
                &mut guard,
                None,
                true,
            )?;
        }
        let seconds = start.elapsed().as_secs_f64();
        let (util, peak, n) = sampler.window(begin, gpu_samples::unix_ms());
        ensure!(n > 0 && peak <= MAX_GPU_MIB);
        check_fit_rate(examples as f64 / seconds, min_rate)?;
        let d = evaluate(&mut net, &dev, None, false)?;
        let paired = paired_report::summary(&parent, None, &d, &r.parent_sha256, true)?;
        let [brier, nll] = outcome_gains(&parent, &d);
        let scores = panel(&mut net, &held)?;
        let cut = compare(&gen0, &scores);
        let g = mse_gain(&parent, &d, 0);
        let ck = tmp.path().join(format!("cell-{index}.bin"));
        net.save_ema(&ck).map_err(anyhow::Error::msg)?;
        let trial = json!({"cell":if index==0{"parent_recipe"}else{"parent_plus_cutoffs"},"checkpoint_sha256":factual::digest(&ck)?,
            "lr":grid.lr,"pass":grid.passes,"outcome_anchor":grid.anchor,"shared_fit":r.shared_fit,"min_examples_s":min_rate,
            "examples":examples,"examples_s":examples as f64/seconds,"seconds":seconds,"gpu_mean_pct":util,"peak_gpu_mib":peak,
            "root_exposures_per_pass":root_exposures,"cutoff_exposures_per_pass":cutoffs.len(),"cutoff_loss_weight":1.,
            "dev":d.json(),"cutoff_vs_gen0":cut,"paired_searched_error":paired,
            "gain":{"searched_mse":g,"outcome_brier":brier,"outcome_nll":nll}});
        println!("{trial}");
        trials.push(trial);
        panels.push(scores);
        outcomes.push(d.outcome_by_game);
    }
    let versus_control = panels.get(1).map(|p| compare(&panels[0], p));
    let idx = usize::from(
        versus_control
            .as_ref()
            .is_some_and(|v| v["pooled"]["improvement"].as_f64().unwrap() > 0.),
    );
    let selected = &trials[idx];
    let ema = tmp.path().join("ema.bin");
    fs::copy(tmp.path().join(format!("cell-{idx}.bin")), &ema)?;
    let fit = json!({"schema":"searched-reply-fit-cutoff-v1","grid_policy":"Two equal parent recipes; choose lower held-out cutoff MSE, exact tie to root-only.",
        "parent_recipe_wave":grid.parent_recipe_wave,"parent_fit_sha256":grid.parent_fit_sha256,"recipe_sha256":factual::digest(recipe)?,"fit_binary_sha256":factual::digest(&std::env::current_exe()?)?,
        "producer_binaries":binaries,"cohorts":cohorts,"equal_band_batches":true,"physical_batch":PHYSICAL_BATCH,"logical_batch":256,
        "wave":r.wave,"target":r.target,"teacher":r.teacher,"replay_window":r.replay_window,"shared_fit":r.shared_fit,"min_examples_s":min_rate,
        "train_games":train_sources.len(),"dev_games":dev_sources.len(),"train_roots":train.len(),"dev_roots":dev.len(),"train_seeds":train_sources,"dev_seeds":dev_sources,
        "cutoff_train_rows":extra.len(),"cutoff_dev_rows":held.len(),"cutoff_augmented_vs_control":versus_control,"augmented_unavailable":extra.is_empty().then_some("no source-eligible cutoff training rows"),
        "dev_sample_warning":null,"parent":parent.json(),"gen0":parent.json(),"gen0_sha256":paired_report::GEN0_SHA,"parent_sha256":r.parent_sha256,
        "parent_played_by_seed_brier_sum_nll_sum_rows":parent.outcome_by_game,"selected_played_by_seed_brier_sum_nll_sum_rows":outcomes[idx],
        "ema_sha256":factual::digest(&ema)?,"paired_searched_error":selected["paired_searched_error"],"best_trial_index":idx,"selected":selected,"trials":trials});
    fs::write(
        tmp.path().join("fit.json"),
        serde_json::to_vec_pretty(&fit)?,
    )?;
    fs::copy(recipe, tmp.path().join("recipe.json"))?;
    drop(sampler);
    fs::rename(tmp.path(), output)?;
    Ok(())
}
