//! Hold the exposure, compute and absolute outcome targets fixed while varying
//! how frequently a true sibling comparison contributes to the trunk gradient.
use super::*;
use crate::confirm;
use crab_arena::stream_siblings;

#[derive(Deserialize)]
struct Source {
    file: PathBuf,
    sha256: String,
}

#[derive(Deserialize)]
struct Protocol {
    initializer: Source,
    catalog: Source,
    targets: Source,
    historical_release: Source,
    exclusions: Source,
    fields: PathBuf,
    settlements: PathBuf,
    replay: PathBuf,
    first_seed: u64,
    new_roots: usize,
}

struct Example {
    seed: u64,
    id: [u8; 32],
    field: supervised::Field,
}

fn gap_enabled(group: usize, active: usize) -> bool {
    (group + 1) * active / 4096 != group * active / 4096
}

fn directions(
    model: &Model,
    rows: &[Example],
    order: &[usize],
    plan: &Protocol,
    active: usize,
    ema: &str,
    out: &Path,
) -> Result<()> {
    let mut facts = Replay::new(&plan.replay, 16384, 671126)?;
    let mut samples = vec![];
    for (i, group) in order.chunks_exact(32).enumerate() {
        let (fx, fy, _) = facts.batch(32)?;
        if i % 16 != 7 {
            continue;
        }
        for (j, ids) in group.chunks_exact(8).enumerate() {
            let fields = ids
                .iter()
                .map(|&k| (&rows[k].field, transpose(&rows[k].id, 1)))
                .collect::<Vec<_>>();
            let b = supervised::field_batch(&fields);
            let gap = f32::from(u8::from(gap_enabled(2048 + i * 4 + j, active)));
            for &paired in if j == 3 {
                &[true, false][..]
            } else {
                &[true][..]
            } {
                let maps = [[255; 900]; 32];
                let facts = (!paired).then_some((fx.as_slice(), fy.as_slice(), maps.as_slice()));
                let terms: BTreeMap<_, _> = model
                    .rolling_objective_products(
                        facts, &b.obs, &b.labels, &b.gaps, &b.widths, None, gap,
                    )
                    .map_err(anyhow::Error::msg)?
                    .into_iter()
                    .collect();
                samples.push(
                    json!({"update":2561+i*5+j+usize::from(!paired),"siblings":paired,
                    "gap_enabled":paired&&gap>0.,"products":terms}),
                );
            }
        }
    }
    write_atomic(
        out,
        &serde_json::to_vec(&json!({"ema":ema,"batches":samples}))?,
    )
}

fn cohort(plan: &Protocol, lex: &Kwg, klv: &Klv) -> Result<Vec<Example>> {
    let excluded = exclusions(&plan.replay, &plan.exclusions.file)?;
    let ledger = read_targets(&plan.targets.file)?;
    let catalog =
        stream_siblings::Catalog::open(&plan.catalog.file, &plan.catalog.sha256, "train")?;
    let mut result = vec![];
    let mut fresh_ids = HashSet::new();
    for shard in catalog
        .shards
        .iter()
        .filter(|s| s.source() == "d6" && s.seed_range().end > plan.first_seed)
    {
        for f in shard.read(lex, klv, &excluded.seeds, &mut fresh_ids)? {
            let (seed, id) = (f.seed, f.identity);
            if seed < plan.first_seed || excluded.ids.binary_search(&id).is_ok() {
                continue;
            }
            let Some(&(seen, signature)) = ledger.get(&id) else {
                continue;
            };
            if seen != seed {
                continue;
            }
            let field = supervised::Field::new(f)?;
            ensure!(field.signature == signature, "dense sibling target changed");
            result.push(Example { seed, id, field });
        }
    }
    ensure!(
        result.len() == plan.new_roots && plan.new_roots == 2500,
        "expected exactly the 2500 consumed dense targets"
    );
    result.sort_by_key(|r| (r.seed, r.id));
    let release: serde_json::Value =
        serde_json::from_slice(&fs::read(&plan.historical_release.file)?)?;
    let rows = confirm::targets(&plan.fields, &plan.settlements, "train", &release)?;
    ensure!(rows.len() == 16384);
    let mut historic = rows.into_iter();
    let mut used = result.iter().map(|r| r.id).collect::<HashSet<_>>();
    for part in release["parts"].as_array().context("historical parts")? {
        let path = plan
            .settlements
            .join("train")
            .join(part["file"].as_str().context("historical part path")?);
        let raw = fs::read(path)?;
        ensure!(
            part["sha256"] == format!("{:x}", Sha256::digest(&raw))
                && release["plan"]["worlds"] == 16
        );
        for row in raw.chunks_exact(44 + 16 * 4 * 9) {
            let targets = historic.next().context("extra historical row")?;
            let id: [u8; 32] = row[8..40].try_into()?;
            let seed = u64::from_le_bytes(row[..8].try_into()?);
            ensure!(
                seed < plan.first_seed && used.insert(id),
                "repeated training identity"
            );
            let gaps = confirm::replicated_gaps(&targets);
            let actions = targets.into_iter().map(|a| (a.obs, a.labels)).collect();
            result.push(Example {
                seed,
                id,
                field: supervised::Field::from_parts(actions, gaps),
            });
            if result.len() == 16384 {
                return Ok(result);
            }
        }
    }
    anyhow::bail!("incomplete frequency-study cohort")
}

pub(crate) fn run(k: &Path, l: &Path, registration: &Path, out: &Path) -> Result<()> {
    let plan: Protocol = serde_json::from_slice(&fs::read(registration)?)?;
    ensure!(factual::digest(k)? == factual::GRAPH);
    for item in [
        &plan.initializer,
        &plan.historical_release,
        &plan.targets,
        &plan.exclusions,
    ] {
        ensure!(factual::digest(&item.file)? == item.sha256);
    }
    let lex = Kwg::from_bytes(&fs::read(k)?).map_err(anyhow::Error::msg)?;
    let klv = Klv::from_bytes(&fs::read(l)?).map_err(anyhow::Error::msg)?;
    let rows = cohort(&plan, &lex, &klv)?;
    let mut hash = Sha256::new();
    for r in &rows {
        hash.update(r.seed.to_le_bytes());
        hash.update(r.id);
        hash.update(r.field.signature);
    }
    let hash = format!("{:x}", hash.finalize());
    let dev = SettlementPanel::searched(&plan.replay)?;
    for (name, active) in [("rare", 220usize), ("frequent", 4096usize)] {
        let dir = out.join(name);
        fs::create_dir_all(&dir)?;
        let protocol = factual::digest(registration)?;
        if dir.join("result.json").is_file() {
            let done: serde_json::Value =
                serde_json::from_slice(&fs::read(dir.join("result.json"))?)?;
            ensure!(
                done["protocol"] == protocol
                    && done["pool"] == hash
                    && done["ema"] == factual::digest(&dir.join("final.bin"))?
            );
            continue;
        }
        let mut model =
            Model::load_afterfield(&plan.initializer.file).map_err(anyhow::Error::msg)?;
        let mut opt = model.optimizer().map_err(anyhow::Error::msg)?;
        model.retain_allocations().map_err(anyhow::Error::msg)?;
        let monitor = Sampler::start(&dir.join(format!("gpu-{}.csv", std::process::id())))?;
        let mut rng = StdRng::seed_from_u64(671123);
        let mut order = (0..rows.len()).collect::<Vec<_>>();
        let mut visits = vec![0u8; rows.len()];
        let mut order_hash = Sha256::new();
        let mut step = 0;
        let mut groups = 0;
        let mut enabled = 0;
        let mut metrics = vec![];
        for epoch in 1..=2 {
            order.shuffle(&mut rng);
            let mut facts = Replay::new(&plan.replay, 16384, 671124 + epoch)?;
            let start = unix_ms();
            for (index, ids) in order.chunks_exact(8).enumerate() {
                let mut field = vec![];
                for &id in ids {
                    ensure!(visits[id] == epoch as u8 - 1);
                    field.push((&rows[id].field, transpose(&rows[id].id, visits[id])));
                    order_hash.update(rows[id].id);
                    order_hash.update([visits[id]]);
                    visits[id] += 1;
                }
                let batch = supervised::field_batch(&field);
                let has_gap = gap_enabled(groups, active);
                model
                    .train_weighted_sibling_gaps(
                        &mut opt,
                        &batch.obs,
                        &batch.labels,
                        &[[255; 900]; 32],
                        &batch.gaps,
                        &batch.widths,
                        f32::from(u8::from(has_gap)),
                        rate(step),
                    )
                    .map_err(anyhow::Error::msg)?;
                groups += 1;
                enabled += usize::from(has_gap);
                step += 1;
                if index % 4 == 3 {
                    let (x, y, _) = facts.batch(32)?;
                    model
                        .train_settled_field(&mut opt, &x, &y, &[[255; 900]; 32], rate(step))
                        .map_err(anyhow::Error::msg)?;
                    step += 1;
                }
            }
            model.synchronize().map_err(anyhow::Error::msg)?;
            let (gpu, mib, n) = monitor.window(start, unix_ms());
            model.exchange_ema(&mut opt).map_err(anyhow::Error::msg)?;
            let grade = dev.grade(&model)?;
            model.exchange_ema(&mut opt).map_err(anyhow::Error::msg)?;
            metrics.push(
                json!({"epoch":epoch,"gpu":gpu,"peak_mib":mib,"gpu_samples":n,"searched":grade}),
            );
        }
        ensure!(step == 5120 && enabled == active && visits.iter().all(|n| *n == 2));
        model
            .save(&dir.join("final.bin"), Some(&opt))
            .map_err(anyhow::Error::msg)?;
        let ema = factual::digest(&dir.join("final.bin"))?;
        model.exchange_ema(&mut opt).map_err(anyhow::Error::msg)?;
        directions(
            &model,
            &rows,
            &order,
            &plan,
            active,
            &ema,
            &dir.join("gradient-products.json"),
        )?;
        let receipt = json!({"protocol":protocol,"pool":hash,"ema":ema,
            "rows":rows.len(),"new_roots":plan.new_roots,"new_seeds":rows[..plan.new_roots].iter().map(|r|r.seed).collect::<HashSet<_>>().len(),
            "updates":step,"sibling_source_batches":groups,"sibling_difference_batches":enabled,
            "root_order_and_exposure_sha256":format!("{:x}",order_hash.finalize()),"maximum_exposures":2,
            "footprint_weight":0,"spread_weight":1,"gap_weight_when_enabled":1,"epochs":metrics});
        write_atomic(
            &dir.join("result.json"),
            &serde_json::to_vec_pretty(&receipt)?,
        )?;
    }
    Ok(())
}

fn rate(step: usize) -> f32 {
    let ramp = ((step + 1) as f32 / 256.).min(1.);
    let t = step.saturating_sub(256) as f32 / 4864.;
    0.000025 * ramp * (0.1 + 0.45 * (1. + (std::f32::consts::PI * t).cos()))
}
