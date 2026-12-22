use super::{
    corpus::{self, Index},
    data, fit,
    judge::{Judge, Policy},
    *,
};
use std::{collections::HashSet, fs::OpenOptions, path::PathBuf, time::Duration};
const VOLUME: [usize; 10] = [155, 310, 625, 1250, 2500, 5000, 10000, 20000, 40000, 50000];
fn wait_file(p: &Path) {
    while !p.is_file() {
        std::thread::sleep(Duration::from_secs(10));
    }
}
pub(super) fn record(path: &Path, value: &Value) -> Result<()> {
    let text = serde_json::to_vec(value)?;
    if path.exists() {
        ensure!(
            fs::read(path)? == text,
            "different immutable record {}",
            path.display()
        );
        return Ok(());
    }
    let tmp = path.with_extension(format!("{}.tmp", std::process::id()));
    fs::File::create_new(&tmp)?.write_all(&text)?;
    fs::rename(tmp, path)?;
    Ok(())
}
fn arm_list(root: &Path) -> &'static [&'static str] {
    let n = root
        .file_name()
        .and_then(|s| s.to_str())
        .and_then(|s| s.strip_prefix("roots-"))
        .and_then(|s| s.parse::<usize>().ok());
    if matches!(n, Some(5000 | 20000 | 50000)) {
        return &["fast", "pooled", "axial128", "large"];
    }
    // Preserve any fit already enrolled under an earlier registration.
    if n.is_some() && !root.join("large/run.json").is_file() {
        return &["fast", "pooled"];
    }
    &["fast", "large", "pooled"]
}
fn project_cost(runs: &Path, release: &Value) -> Result<()> {
    let mut rows = vec![];
    let mut seconds_per_root = 0.;
    for arm in ["fast", "large", "pooled"] {
        let folder = runs.join("pilot-confirmed").join(arm);
        let enrollment: Value = data::jsonfile(&folder.join("run.json"))?;
        let n = enrollment["training_roots"].as_u64().unwrap() as f64;
        let mut seconds = 0.;
        let mut exposures = 0u64;
        for i in 1..=2 {
            let row: Value = data::jsonfile(&folder.join(format!("epoch-{i}.training.json")))?;
            seconds += row["seconds"].as_f64().unwrap();
            exposures += row["training"]["exposures"].as_u64().unwrap();
        }
        let rate = seconds / n;
        seconds_per_root += rate;
        let projection: Vec<_> = [5000, 20000, 50000]
            .into_iter()
            .map(|n| json!({"roots":n,"two_epoch_hours":n as f64*rate/3600.}))
            .collect();
        rows.push(json!({"arm":arm,"pilot_roots":n,"training_seconds":seconds,"exposures":exposures,"exposures_per_s":exposures as f64/seconds,"two_epoch_seconds_per_root":rate,"projection":projection}));
    }
    let production = release["seven_core_hours_to_50000"]
        .as_f64()
        .ok_or_else(|| anyhow::anyhow!("missing producer cost"))?
        * 3600.
        / 50000.;
    // Preserve the initial timing receipt. Schedule version two accounts for refits
    // and cap extensions in addition to the producer's initial two-epoch price.
    record(
        &runs.join("cost-projection-v2.json"),
        &json!({"pilot_sha256":release["sha256"],"arms":rows,"full_two_pass_contrast":true,"producer_wall_seconds_per_root":production,"combined_training_seconds_per_root":seconds_per_root,"large_volume_milestones":[5000,20000,50000],"cost_scope":"two full epochs, excluding grading and extensions"}),
    )
}
fn arms(root: &Path, train: &Path, dev: &Path, selection: &Path, grade: &Path) -> Result<()> {
    fs::create_dir_all(root)?;
    for &arm in arm_list(root) {
        let dir = root.join(arm);
        let done = dir.join("complete.json");
        if !done.exists() {
            fit::run(train, dev, selection, grade, arm, &dir)?;
        }
        let selected: Value = data::jsonfile(&done)?;
        let path = Path::new(
            selected["checkpoint"]
                .as_str()
                .ok_or_else(|| anyhow::anyhow!("missing selected weights"))?,
        );
        ensure!(factual::digest(path)? == selected["checkpoint_sha256"] && selected["arm"] == arm);
    }
    let mut summary = vec![];
    for &arm in arm_list(root) {
        let dir = root.join(arm);
        let selected: Value = data::jsonfile(&dir.join("complete.json"))?;
        let log = fs::read_to_string(dir.join("epochs.jsonl"))?;
        let mut points = vec![];
        for line in log.lines() {
            let r: Value = serde_json::from_str(line)?;
            points.push(r);
        }
        summary.push(json!({"selected":selected,"epochs":points}));
    }
    record(
        &root.join("readout.json"),
        &json!({"train_index_sha256":factual::digest(train)?,"arms":summary}),
    )?;
    println!("Readout {}", root.join("readout.json").display());
    Ok(())
}
fn index(k: &Path, source: &Path, cache: &Path, split: &str, out: &Path) -> Result<()> {
    if out.exists() {
        let i: Index = data::jsonfile(out)?;
        ensure!(i.split == split && i.source == factual::digest(source)?);
    } else {
        corpus::prepare(k, source, cache, split, out)?;
    }
    Ok(())
}
// Pin the same pair across retries, even if the producer subsequently adds a registration.
fn supplements(cache: &Path, runs: &Path) -> Result<[&'static str; 2]> {
    let pinned = runs.join("confirmation-panels.json");
    let full_band = if pinned.try_exists()? {
        let pair: [String; 2] = data::jsonfile(&pinned)?;
        ensure!(pair[0] == "confirmation");
        match pair[1].as_str() {
            "confirmation-edge" => false,
            "confirmation-extension" => true,
            _ => anyhow::bail!("unrecognized locked confirmation panel"),
        }
    } else {
        // Older executables wrote only the checkpoint lock and used the narrow edge pair.
        !runs.join("confirmation-lock.json").try_exists()?
            && cache.join("full-band-extension.json").try_exists()?
    };
    Ok(if full_band {
        ["dev-extension", "confirmation-extension"]
    } else {
        ["dev-edge", "confirmation-edge"]
    })
}

fn finish(k: &Path, cache: &Path, runs: &Path, jobs: &[(PathBuf, PathBuf)]) -> Result<()> {
    wait_file(&cache.join("dev/grade-catalog.json"));
    grade_available(k, cache, runs, jobs)?;
    let result = runs.join("offline-gate.json");
    if result.exists() {
        return Ok(());
    }
    let mut candidates = Vec::new();
    let root = runs.join("roots-50000");
    for &arm in arm_list(&root) {
        let dir = root.join(arm);
        let selected: Value = data::jsonfile(&dir.join("complete.json"))?;
        let i = selected["epoch"].as_u64().unwrap();
        let panel: Value = data::jsonfile(&dir.join(format!("epoch-{i}.dev.json")))?;
        let h = panel["policies"]
            .as_array()
            .unwrap()
            .iter()
            .find(|row| row["policy"] == selected["policy"])
            .ok_or_else(|| anyhow::anyhow!("selected policy missing from development panel"))?;
        if h["bands"]
            .as_array()
            .unwrap()
            .iter()
            .all(|b| b["mean"].as_f64().unwrap() > 0.)
        {
            candidates.push(selected);
        }
    }
    if candidates.is_empty() {
        return record(
            &result,
            &json!({"passed":false,"stage":"development","reason":"no selected 50k checkpoint improved move choice in all three bag bands","confirmation_opened":false}),
        );
    }
    candidates.sort_by(|a, b| {
        b["dev_mp100"]
            .as_f64()
            .unwrap()
            .total_cmp(&a["dev_mp100"].as_f64().unwrap())
    });
    let lock = &candidates[0];
    let [_, confirmation] = supplements(cache, runs)?;
    let splits = ["confirmation", confirmation];
    record(&runs.join("confirmation-panels.json"), &json!(splits))?;
    record(&runs.join("confirmation-lock.json"), lock)?;
    let checkpoint = Path::new(lock["checkpoint"].as_str().unwrap());
    ensure!(lock["checkpoint_sha256"] == factual::digest(checkpoint)?);
    let policy: Policy = serde_json::from_value(lock["policy"].clone())?;
    ensure!(lock["actor"] == policy.actor());
    let mut games = HashSet::new();
    let mut identities = HashSet::new();
    for p in [
        runs.join("dev-index.json"),
        runs.join("roots-50000/index.json"),
        runs.join("pilot-index.json"),
    ] {
        let i: Index = data::jsonfile(&p)?;
        games.extend(i.entries.iter().map(|e| e.game));
        identities.extend(i.entries.into_iter().map(|e| e.identity));
    }
    // Keep the combined receipt in registered order even when the edge grades arrive first.
    let mut panels = [Value::Null, Value::Null];
    let mut order = [0, 1];
    // On resume, reserve the already published panel's games before pricing the other.
    if runs
        .join(format!("{confirmation}-locked-result.json"))
        .try_exists()?
    {
        order.reverse();
    }
    if confirmation == "confirmation-extension" {
        // The full-band protocol makes one locked read after both catalogs are complete.
        for split in splits {
            wait_file(&cache.join(split).join("grade-catalog.json"));
        }
    }
    for _ in splits {
        let slot = loop {
            grade_available(k, cache, runs, jobs)?;
            if let Some(ready) = order.into_iter().find(|&i| {
                panels[i].is_null() && cache.join(splits[i]).join("grade-catalog.json").is_file()
            }) {
                break ready;
            }
            std::thread::sleep(Duration::from_secs(10));
        };
        let split = splits[slot];
        let conf = cache.join(split);
        let index_path = runs.join(format!("{split}-index.json"));
        let selector = conf.join("selection-catalog.json");
        let grade = conf.join("grade-catalog.json");
        for development in ["dev-edge", "dev-extension"] {
            let path = runs.join(format!("{development}-index.json"));
            if path.try_exists()? {
                let i: Index = data::jsonfile(&path)?;
                games.extend(i.entries.iter().map(|e| e.game));
                identities.extend(i.entries.into_iter().map(|e| e.identity));
            }
        }
        index(k, &selector, runs, split, &index_path)?;
        let ci: Index = data::jsonfile(&index_path)?;
        ensure!(
            ci.entries
                .iter()
                .all(|e| games.insert(e.game) && identities.insert(e.identity.clone())),
            "sealed game or root overlaps another panel"
        );
        let p = runs.join(format!("{split}-locked-result.json"));
        if !p.exists() {
            let j = Judge::load(&ci, &selector, &grade)?;
            let raw = j.evaluate_locked(gpu(Network::load(checkpoint))?, policy)?;
            let fixed = &raw["result"];
            let passed = fixed["bands"]
                .as_array()
                .unwrap()
                .iter()
                .all(|b| b["mean"].as_f64().unwrap() > 0.);
            record(
                &p,
                &json!({"split":split,"passed":passed,"registered":lock,"selected_policy":policy,"actor":policy.actor(),"result":fixed,"fields":raw["fields"],"selection_sha256":raw["selection_sha256"],"grade_sha256":raw["grade_sha256"]}),
            )?;
        }
        let panel: Value = data::jsonfile(&p)?;
        ensure!(
            panel["registered"] == *lock
                && panel["split"] == split
                && panel["selection_sha256"] == ci.source
                && panel["grade_sha256"] == factual::digest(&grade)?,
            "locked result does not match its checkpoint and panel"
        );
        panels[slot] = panel;
    }
    record(
        &result,
        &json!({"stage":"sealed","passed":panels.iter().all(|p|p["passed"]==true),"panels":panels,"registered":lock}),
    )
}
fn warm_arms(root: &Path, train: &Path, dev: &Path) -> Result<()> {
    for &arm in arm_list(root) {
        fit::warm(train, dev, arm, &root.join(arm), 2)?;
    }
    Ok(())
}
fn grade_available(k: &Path, cache: &Path, runs: &Path, jobs: &[(PathBuf, PathBuf)]) -> Result<()> {
    let dev = runs.join("dev-index.json");
    let base = cache.join("dev");
    let grade = base.join("grade-catalog.json");
    if grade.is_file() {
        for (out, train) in jobs {
            if !out.join("readout.json").is_file() {
                arms(
                    out,
                    train,
                    &dev,
                    &base.join("selection-catalog.json"),
                    &grade,
                )?;
            }
            if out.file_name().is_some_and(|name| name == "roots-5000") {
                for &arm in arm_list(out) {
                    let path = out.join(arm).join("selection-deals.json");
                    if !path.is_file() {
                        let idx: Index = data::jsonfile(&dev)?;
                        let curve = Judge::deal_curve(
                            &idx,
                            &base.join("selection-catalog.json"),
                            &grade,
                            &out.join(arm).join("complete.json"),
                        )?;
                        record(&path, &curve)?;
                    }
                }
            }
        }
    }
    let [supplement, confirmation] = supplements(cache, runs)?;
    let edge = cache.join(supplement);
    let edgegrade = edge.join("grade-catalog.json");
    let pending: Vec<_> = jobs
        .iter()
        .filter(|(out, _)| {
            out.join("readout.json").is_file()
                && !out.join(format!("{supplement}-readout.json")).exists()
        })
        .collect();
    if !edgegrade.is_file() || pending.is_empty() {
        return Ok(());
    }
    let idx = runs.join(format!("{supplement}-index.json"));
    let select = edge.join("selection-catalog.json");
    index(k, &select, runs, supplement, &idx)?;
    let index_data: Index = data::jsonfile(&idx)?;
    let judge = Judge::load(&index_data, &select, &edgegrade)?;
    let edgegames = judge.games();
    let edge_ids: HashSet<_> = index_data.entries.iter().map(|e| &e.identity).collect();
    for split in ["confirmation", confirmation] {
        let sealed = runs.join(format!("{split}-index.json"));
        if sealed.try_exists()? {
            let i: Index = data::jsonfile(&sealed)?;
            ensure!(
                i.entries
                    .iter()
                    .all(|e| !edgegames.contains(&e.game) && !edge_ids.contains(&e.identity)),
                "development supplement overlaps sealed panel"
            );
        }
    }
    let other: Index = data::jsonfile(&dev)?;
    ensure!(
        other
            .entries
            .iter()
            .all(|e| !edgegames.contains(&e.game) && !edge_ids.contains(&e.identity))
    );
    for (out, train) in pending {
        let idx: Index = data::jsonfile(train)?;
        ensure!(
            idx.entries
                .iter()
                .all(|e| !edgegames.contains(&e.game) && !edge_ids.contains(&e.identity))
        );
        let mut epochs = vec![];
        for &arm in arm_list(out) {
            let dir = out.join(arm);
            let done: Value = data::jsonfile(&dir.join("complete.json"))?;
            for i in 0..=done["last_epoch"].as_u64().unwrap() {
                let p = dir.join(format!("epoch-{i}.{supplement}.json"));
                if !p.exists() {
                    record(
                        &p,
                        &judge
                            .evaluate(gpu(Network::load(&dir.join(format!("epoch-{i}.ema"))))?)?,
                    )?;
                }
                let row: Value = data::jsonfile(&p)?;
                epochs.push(json!({"arm":arm,"epoch":i,"depths":row["depths"],"policies":row["policies"],"split":supplement}));
            }
        }
        record(
            &out.join(format!("{supplement}-readout.json")),
            &json!({"epochs":epochs,"grade_sha256":factual::digest(&edgegrade)?}),
        )?;
    }
    Ok(())
}
pub(super) fn run(k: &Path, cache: &Path, runs: &Path) -> Result<()> {
    fs::create_dir_all(runs)?;
    let mut opts = OpenOptions::new();
    opts.create(true).write(true);
    #[cfg(windows)]
    {
        use std::os::windows::fs::OpenOptionsExt;
        opts.share_mode(0);
    }
    let _lock = opts.open(runs.join("consumer.lock"))?;
    let dev = cache.join("dev");
    let select = dev.join("selection-catalog.json");
    wait_file(&select);
    let di = runs.join("dev-index.json");
    index(k, &select, runs, "dev", &di)?;
    // Pilot approval unlocks generation irrespective of the learning curves.
    let release = cache.join("pilot-release.json");
    wait_file(&release);
    let pilot: Value = data::jsonfile(&release)?;
    let p = cache.join("pilot").join(
        pilot["catalog"]
            .as_str()
            .ok_or_else(|| anyhow::anyhow!("missing pilot catalog"))?,
    );
    ensure!(factual::digest(&p)? == pilot["sha256"]);
    let approval = cache.join("consumer-step-zero.json");
    if !approval.exists() {
        data::step_zero(k, &p, &approval, true)?;
    }
    let ok: Value = data::jsonfile(&approval)?;
    ensure!(ok["passed"] == true && ok["pilot_sha256"] == pilot["sha256"]);
    println!("Producer released on {}", pilot["sha256"]);
    let pi = runs.join("pilot-index.json");
    index(k, &p, runs, "pilot", &pi)?;
    let mut jobs = vec![(runs.join("pilot-confirmed"), pi)];
    warm_arms(&jobs[0].0, &jobs[0].1, &di)?;
    project_cost(runs, &pilot)?;
    grade_available(k, cache, runs, &jobs)?;
    let current = cache.join("train/current.json");
    for roots in VOLUME {
        let dir = runs.join(format!("roots-{roots}"));
        fs::create_dir_all(&dir)?;
        let snapshot = dir.join("feed.json");
        let indexpath = dir.join("index.json");
        if !snapshot.exists() {
            loop {
                grade_available(k, cache, runs, &jobs)?;
                if !current.is_file() {
                    std::thread::sleep(Duration::from_secs(10));
                    continue;
                }
                let immutable = cache.join(format!("train/milestone-{roots}.json"));
                let bytes = fs::read(if immutable.is_file() {
                    &immutable
                } else {
                    &current
                })?;
                let v: Value = serde_json::from_slice(&bytes)?;
                if v["roots"].as_u64().unwrap_or(0) >= roots as u64 {
                    let tmp = snapshot.with_extension(format!("{}.tmp", std::process::id()));
                    fs::File::create_new(&tmp)?.write_all(&bytes)?;
                    fs::rename(tmp, &snapshot)?;
                    break;
                }
                std::thread::sleep(Duration::from_secs(20));
            }
        }
        if !indexpath.exists() {
            // Batch refs resolve relative to the producer's split directory.
            // Pin the feed bytes locally, then use the authenticated batch list.
            let all = corpus::prepare_at(
                k,
                &snapshot,
                &cache.join("train"),
                runs,
                "train",
                &dir.join("available.json"),
            )?;
            ensure!(all.entries.len() >= roots);
            let i = Index {
                source: all.source,
                split: all.split,
                entries: all.entries.into_iter().take(roots).collect(),
            };
            let bands = i.entries.iter().fold([0usize; 3], |mut b, e| {
                b[data::band(e.bag)] += 1;
                b
            });
            ensure!(
                bands == [2 * roots / 5, 2 * roots / 5, roots / 5],
                "unexpected training band mix"
            );
            record(&indexpath, &serde_json::to_value(&i)?)?;
        }
        if !dev.join("grade-catalog.json").is_file() {
            warm_arms(&dir, &indexpath, &di)?;
        }
        jobs.push((dir, indexpath));
        grade_available(k, cache, runs, &jobs)?;
    }
    finish(k, cache, runs, &jobs)
}
