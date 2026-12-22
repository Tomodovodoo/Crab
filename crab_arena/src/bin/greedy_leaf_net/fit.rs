use super::{
    corpus::*,
    data::*,
    judge::{Judge, Policy},
    smoke::model,
    *,
};
use crab_inference::lane::Optimizer;
use rand::{Rng, SeedableRng, rngs::StdRng, seq::SliceRandom};
use std::{collections::HashSet, sync::mpsc::sync_channel};
const INITIAL_CAP: usize = 2;
const HARD_CAP: usize = 8;
const GROUPS: usize = 4;
fn epoch(
    m: &mut Network,
    opt: &mut Optimizer,
    idx: &Index,
    epoch: usize,
    steps: &mut usize,
) -> Result<Value> {
    let mut order = idx.entries.clone();
    let mut rng = StdRng::seed_from_u64(545187 + epoch as u64);
    order.shuffle(&mut rng);
    let per_epoch = 64 * order.len() / GROUPS;
    let total = per_epoch * INITIAL_CAP;
    let warm = ((per_epoch / 4).max(1)).min(250);
    let mut norm = [0.; 3];
    let mut losses = [0.; 3];
    let mut batches = 0;
    let mut exposure = 0;
    let mut lr_bounds = [0f32; 2];
    let first_step = *steps;
    let mut share_min = 1f64;
    let mut share_max = 0f64;
    let mut measured = 0;
    std::thread::scope(|scope| -> Result<()> {
        let (tx, rx) = sync_channel::<Result<Vec<Vec<Sample>>>>(1);
        scope.spawn(move || {
            for block in order.chunks(8) {
                let groups = block
                    .iter()
                    .map(load_packed)
                    .collect::<Result<Vec<_>>>()
                    .map(|v| v.into_iter().flat_map(|f| f.groups).collect());
                if tx.send(groups).is_err() {
                    break;
                }
            }
        });
        for block in rx {
            let mut block = block?;
            block.shuffle(&mut rng);
            for groups in block.chunks(GROUPS) {
                let mut x = vec![];
                let mut y = vec![];
                let mut lengths = vec![];
                for g in groups {
                    let transpose = rng.gen_bool(0.5);
                    lengths.push(g.len());
                    for r in g {
                        x.push(if transpose {
                            r.leaf.transposed()
                        } else {
                            r.leaf.clone()
                        });
                        y.push(r.target.clone());
                    }
                }
                let n = y.iter().filter(|t| t.exposed).count();
                if n == 0 {
                    continue;
                }
                *steps += 1;
                let step = *steps;
                let rate = if epoch > INITIAL_CAP {
                    let part = (epoch - INITIAL_CAP - 1) % 2;
                    let phase = (part as f64
                        + (step - first_step - 1) as f64 / per_epoch.max(1) as f64)
                        / 2.;
                    0.10 + 0.20 * (1. + (std::f64::consts::PI * phase.min(1.)).cos())
                } else if step <= warm {
                    step as f64 / warm as f64
                } else {
                    let phase = (step - warm) as f64 / (total - warm).max(1) as f64;
                    0.10 + 0.45 * (1. + (std::f64::consts::PI * phase.min(1.)).cos())
                };
                let lr = (0.0002 * rate) as f32;
                if batches == 0 {
                    lr_bounds[0] = lr;
                }
                lr_bounds[1] = lr;
                let g = gpu(m.train(opt, &x, &y, &lengths, lr))?;
                for (a, v) in
                    norm.iter_mut()
                        .zip([g.absolute_norm, g.contrast_norm, g.combined_norm])
                {
                    *a += v;
                }
                if g.combined_norm > 0. && g.contrast_norm > 0. {
                    ensure!((0.10..=0.20).contains(&g.contrast_share));
                    share_min = share_min.min(g.contrast_share);
                    share_max = share_max.max(g.contrast_share);
                    measured += 1;
                }
                for (a, v) in losses.iter_mut().zip([g.wdl_ce, g.spread_ce, g.gap_mse]) {
                    *a += f64::from(v) * n as f64;
                }
                batches += 1;
                exposure += n;
            }
        }
        Ok(())
    })?;
    ensure!(exposure > 0 && measured > 0 && batches > 0);
    Ok(
        json!({"exposures":exposure,"steps":batches,"wdl_ce":losses[0]/exposure as f64,"spread_ce":losses[1]/exposure as f64,"gap_mse":losses[2]/exposure as f64,
        "mean_trunk_norms":norm.map(|x|x/batches as f64),"contrast_share_min":share_min,"contrast_share_max":share_max,"probed_updates":measured,"lr_start":lr_bounds[0],"lr_end":lr_bounds[1]}),
    )
}
fn enroll(train: &Path, dev: &Path, arm: &str, out: &Path) -> Result<Index> {
    let idx: Index = jsonfile(train)?;
    let di: Index = jsonfile(dev)?;
    ensure!(
        matches!(idx.split.as_str(), "pilot" | "train")
            && di.split == "dev"
            && !idx.entries.is_empty()
    );
    let held: HashSet<_> = di.entries.iter().map(|e| e.game).collect();
    let ids: HashSet<_> = di.entries.iter().map(|e| &e.identity).collect();
    ensure!(
        idx.entries
            .iter()
            .all(|e| !held.contains(&e.game) && !ids.contains(&e.identity))
    );
    fs::create_dir_all(out)?;
    let games: HashSet<_> = idx.entries.iter().map(|x| x.game).collect();
    let mut bands = [0; 3];
    for e in &idx.entries {
        bands[band(e.bag)] += 1;
    }
    let mut run = json!({"schema":"greedy-leaf-fit-v2","arm":arm,"train_source":idx.source,"training_index_sha256":factual::digest(train)?,"training_roots":idx.entries.len(),"games":games.len(),"band_roots":bands,"selection_sha256":di.source,"groups_per_update":GROUPS,"peak_lr":0.0002,"initial_epoch_cap":INITIAL_CAP,"hard_epoch_cap":HARD_CAP,"patience":2,"selection":"development paired move-choice MP/100 at depth 2 or 4, earliest epoch then shallower depth on ties"});
    let enrollment = out.join("run.json");
    if !enrollment.is_file() || jsonfile::<Value>(&enrollment)?["schema"] != "greedy-leaf-fit-v2" {
        run["schema"] = json!("greedy-leaf-fit-v3");
        run["selection"] = json!(
            "original development paired move choice, earliest epoch then registered policy order"
        );
    }
    super::rolling::record(&enrollment, &run)?;
    super::rolling::record(
        &out.join("selection-policy.json"),
        &json!({
            "policies":Policy::ALL,"actor_settings":Policy::ALL.map(Policy::actor),
            "selection_sha256":di.source,"ties":"earliest epoch then listed policy order"
        }),
    )?;
    Ok(idx)
}
pub(super) fn warm(train: &Path, dev: &Path, arm: &str, out: &Path, to: usize) -> Result<()> {
    ensure!(to <= HARD_CAP, "hard exposure ceiling exceeded");
    let idx = enroll(train, dev, arm, out)?;
    let receipt = |i: usize| out.join(format!("epoch-{i}.training.json"));
    let Some(first) = (0..=to).find(|&i| !receipt(i).is_file()) else {
        return Ok(());
    };
    ensure!(
        to <= INITIAL_CAP
            || out
                .join(format!("cap-{}.json", to.next_multiple_of(2)))
                .is_file(),
        "unregistered exposure"
    );
    let mut m = model(arm)?;
    let mut opt = gpu(m.optimizer())?;
    let mut steps = 0;
    if first > 0 {
        let prior = first - 1;
        let row: Value = jsonfile(&receipt(prior))?;
        let state = out.join(format!("epoch-{prior}.state"));
        ensure!(row["optimizer_sha256"] == factual::digest(&state)?);
        steps = gpu(m.restore_training(&mut opt, &state))?;
        ensure!(row["steps"] == steps);
    }
    let monitor = gpu_samples::Sampler::start(
        &out.join(format!("gpu-from-{first}-{}.csv", gpu_samples::unix_ms())),
    )?;
    for i in first..=to {
        let start = gpu_samples::unix_ms();
        let timer = Instant::now();
        let metrics = if i == 0 {
            Value::Null
        } else {
            epoch(&mut m, &mut opt, &idx, i, &mut steps)?
        };
        gpu(m.synchronize())?;
        let seconds = timer.elapsed().as_secs_f64();
        let util = monitor.window(start, gpu_samples::unix_ms());
        let path = out.join(format!("epoch-{i}.ema"));
        let state = out.join(format!("epoch-{i}.state"));
        // A previous interruption between weights and their commit record
        // leaves uncommitted artifacts. Preserve them outside the active run.
        for file in [&path, &state] {
            if file.exists() {
                fs::rename(
                    file,
                    file.with_extension(format!(
                        "{}-incomplete-{}",
                        file.extension().unwrap().to_string_lossy(),
                        gpu_samples::unix_ms()
                    )),
                )?;
            }
        }
        gpu(m.save_ema(&opt, &path))?;
        gpu(m.save_training(&opt, &state))?;
        let metrics = json!({"epoch":i,"training":metrics,"seconds":seconds,"steps":steps,
            "exposures_per_s":metrics["exposures"].as_u64().map(|x|x as f64/seconds),"gpu_util_peak_mib_samples":util,
            "checkpoint_sha256":factual::digest(&path)?,"optimizer_sha256":factual::digest(&state)?});
        super::rolling::record(&receipt(i), &metrics)?;
        println!("{metrics}");
    }
    Ok(())
}

fn trend(old: &Value, new: &Value, prior_loss: &Value, current_loss: &Value) -> Result<Value> {
    let prior = old["fields"].as_array().unwrap();
    let current = new["fields"].as_array().unwrap();
    ensure!(prior.len() == current.len());
    let mut depths = vec![];
    let mut rising = false;
    let mut within_one_se = false;
    let mut positive = false;
    for policy in Policy::ALL {
        let mut strata: [Vec<f64>; 3] = Default::default();
        let mut all = vec![];
        for (a, b) in prior.iter().zip(current) {
            ensure!(a["game"] == b["game"] && a["identity"] == b["identity"]);
            let h = policy.index(b["bag"].as_u64().unwrap() as u8);
            let delta = b["depths"][h]["gain_mp100"].as_f64().unwrap()
                - a["depths"][h]["gain_mp100"].as_f64().unwrap();
            strata[band(b["bag"].as_u64().unwrap() as u8)].push(delta);
            all.push(delta);
        }
        let total = super::judge::interval(&all);
        let delta = total["mean"].as_f64().unwrap();
        let se = total["se"].as_f64().unwrap();
        positive |= delta > 0.;
        rising |= delta > se;
        if policy != Policy::From29 {
            within_one_se |= delta >= -se;
        }
        depths.push(json!({"policy":policy,"actor":policy.actor(),"all":total,"bands":strata.iter().map(|s|super::judge::interval(s)).collect::<Vec<_>>()}));
    }
    let loss =
        |v: &Value| -> Option<f64> { Some(v["wdl_ce"].as_f64()? + 0.5 * v["spread_ce"].as_f64()?) };
    let reduction = loss(prior_loss)
        .zip(loss(current_loss))
        .map(|(a, b)| (a - b) / a.max(1e-12));
    Ok(
        json!({"depths":depths[..2],"policies":depths,"positive_change":positive,"gain_over_one_se":rising,"within_one_se":within_one_se,
        "relative_absolute_loss_reduction":reduction,"loss_falling":reduction.is_some_and(|d|d>=0.01)}),
    )
}
pub(super) fn run(
    train: &Path,
    dev: &Path,
    selection: &Path,
    grade: &Path,
    arm: &str,
    out: &Path,
) -> Result<()> {
    warm(train, dev, arm, out, INITIAL_CAP)?;
    let di: Index = jsonfile(dev)?;
    let judge = Judge::load(&di, selection, grade)?;
    let idx: Index = jsonfile(train)?;
    let judge_games = judge.games();
    ensure!(idx.entries.iter().all(|e| !judge_games.contains(&e.game)));
    let mut log = fs::File::create(out.join("epochs.jsonl"))?;
    let mut best = f64::NEG_INFINITY;
    let mut best_epoch = 0;
    let mut cap = INITIAL_CAP;
    let mut stale = 0usize;
    let mut previous: Option<(Value, Value)> = None;
    let mut i = 0;
    let ceiling_rising;
    loop {
        warm(train, dev, arm, out, i)?;
        let mut row: Value = jsonfile(&out.join(format!("epoch-{i}.training.json")))?;
        let path = out.join(format!("epoch-{i}.ema"));
        ensure!(row["checkpoint_sha256"] == factual::digest(&path)?);
        let p = out.join(format!("epoch-{i}.dev.json"));
        if !p.exists() {
            super::rolling::record(&p, &judge.evaluate(gpu(Network::load(&path))?)?)?;
        }
        let panel: Value = jsonfile(&p)?;
        ensure!(
            panel["policies"]
                .as_array()
                .is_some_and(|p| p.len() == Policy::ALL.len())
                && panel["selection_sha256"] == di.source
                && panel["grade_sha256"] == factual::digest(grade)?
        );
        if i == 0 {
            ensure!(
                panel["depths"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .all(|h| h["switches"] == 0 && h["rms"] == 0.)
            );
        }
        row["depths"] = panel["depths"].clone();
        row["policies"] = panel["policies"].clone();
        if let Some((old, metrics)) = &previous {
            let t = trend(old, &panel, metrics, &row["training"])?;
            if i >= 2 {
                let rising_below =
                    panel["best_mean"].as_f64().unwrap() < 0. && t["positive_change"] == true;
                if t["gain_over_one_se"] == true
                    || (t["loss_falling"] == true && t["within_one_se"] == true)
                    || rising_below
                {
                    stale = 0;
                } else {
                    stale += 1;
                }
            }
            row["paired_epoch_change"] = t;
        }
        row["patience_count"] = json!(stale);
        writeln!(log, "{row}")?;
        log.flush()?;
        let value = panel["best_mean"].as_f64().unwrap();
        let policy: Policy = serde_json::from_value(panel["best_policy"].clone())?;
        if value > best {
            best = value;
            best_epoch = i;
            let state = json!({"arm":arm,"epoch":i,"policy":policy,"actor":policy.actor(),"dev_mp100":value,"checkpoint":path,"checkpoint_sha256":row["checkpoint_sha256"],"selection_sha256":di.source,"grade_sha256":panel["grade_sha256"],"train_sha256":idx.source});
            fs::write(out.join("selected.json"), serde_json::to_vec(&state)?)?;
        }
        if i == HARD_CAP {
            ceiling_rising =
                i == best_epoch || row["paired_epoch_change"]["positive_change"] == true;
            break;
        }
        if i >= INITIAL_CAP && stale >= 2 && i != best_epoch {
            ceiling_rising = false;
            break;
        }
        if i == cap {
            let next = cap + 2;
            let trend = &row["paired_epoch_change"];
            let status = if best_epoch == 0 && trend["positive_change"] == true {
                "cap-bound, below baseline, still rising"
            } else if i == best_epoch {
                "cap-bound, not converged"
            } else {
                "cap-bound, trend unresolved"
            };
            let registration = json!({"status":status,"old_cap":cap,"new_cap":next,"epoch":i,"optimizer_steps":row["steps"],"dev_mp100":value,"policy":policy,"actor":policy.actor(),"checkpoint_sha256":row["checkpoint_sha256"],"training":row["training"],"paired_epoch_change":trend,"patience":stale,"depths":panel["depths"],"policies":panel["policies"],"restart_lr":0.0001,"floor_lr":0.00002});
            super::rolling::record(&out.join(format!("cap-{next}.json")), &registration)?;
            cap = next;
        }
        previous = Some((panel, row["training"].clone()));
        i += 1;
    }
    let mut complete: Value = jsonfile(&out.join("selected.json"))?;
    complete["last_epoch"] = json!(i);
    complete["exposure_cap"] = json!(cap);
    complete["selection_status"] = json!(if ceiling_rising {
        "ceiling-bound, still rising"
    } else if i == HARD_CAP {
        "hard exposure ceiling reached"
    } else if best_epoch == 0 {
        "no development gain over the baseline at this exposure budget"
    } else {
        "earlier development choice retained after two unresolved or declining updates"
    });
    super::rolling::record(&out.join("complete.json"), &complete)
}
