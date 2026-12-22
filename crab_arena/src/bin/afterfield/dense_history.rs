//! Sample the realized minibatch schedule across a dense lineage. The last
//! transaction alone may represent just a few rows arriving at a shard boundary.
use super::*;
use crab_arena::stream_siblings;

fn read(path: &Path) -> Result<serde_json::Value> {
    Ok(serde_json::from_slice(&fs::read(path)?)?)
}

pub(crate) fn run(
    k: &Path,
    l: &Path,
    base: &Path,
    index: &Path,
    parent: &Path,
    lineage: &Path,
    stride: usize,
    out: &Path,
) -> Result<()> {
    ensure!(stride > 0);
    let parent_state: State = serde_json::from_slice(&fs::read(parent.join("current.json"))?)?;
    let state: State = serde_json::from_slice(&fs::read(lineage.join("current.json"))?)?;
    let config = read(&lineage.join("config.json"))?;
    let fork = read(&lineage.join("parent.json"))?;
    let first = state.dense_first_seed.context("expected a dense lineage")?;
    ensure!(fork["ema"] == parent_state.files["actor.bin"] && fork["first_dense_seed"] == first);
    ensure!(
        config["optimizer_restart_after"] == parent_state.updates
            && config["factual_rows_per_sibling"] == 1
            && config["excluded_seed_index"] == factual::digest(index)?
            && state.transaction > parent_state.transaction
    );
    let window = config["window_rows"].as_u64().context("window rows")? as usize;
    let source = Path::new(config["catalog_file"].as_str().context("source catalog")?)
        .parent()
        .context("catalog directory")?;
    let mut targets = supervised::Targets::new(k, l)?;
    let excluded = exclusions(base, index)?;
    let parent_slot = parent.join(format!("slot-{}", parent_state.transaction % 2));
    verify(&parent_slot, &parent_state)?;
    let mut ledger = read_exposures(&parent_slot.join("exposures.bin"))?;
    let mut bound = read_targets(&parent_slot.join("targets.bin"))?;
    let actor = lineage
        .join("actors")
        .join(format!("{}.bin", state.files["actor.bin"]));
    ensure!(factual::digest(&actor)? == state.files["actor.bin"]);
    let net = Model::load_afterfield(&actor).map_err(anyhow::Error::msg)?;
    net.retain_allocations().map_err(anyhow::Error::msg)?;
    let mut updates = parent_state.updates as usize;
    let mut n_fields = 0;
    let mut cached = None::<(String, Window)>;
    let mut rows = Vec::new();
    let mut sibling_batches = 0;
    let mut all_batches = 0;
    let mut orders = vec![];
    for tx in parent_state.transaction + 1..=state.transaction {
        let r = read(&lineage.join(format!("transaction-{tx:06}.json")))?;
        let hash = r["catalog_sha256"].as_str().context("catalog SHA")?;
        ensure!(hash.len() == 64 && hash.bytes().all(|c| c.is_ascii_hexdigit()));
        if cached.as_ref().is_none_or(|(h, _)| h != hash) {
            let snapshot = lineage.join("catalogs").join(format!("{hash}.json"));
            let catalog = Catalog::open(&snapshot, &[], &[], 0)?;
            ensure!(catalog.digest == hash && r["revision"] == catalog.revision);
            targets.read_catalog(
                stream_siblings::Catalog::open_snapshot(&snapshot, hash, "train", source)?,
                "d6",
                &excluded,
            )?;
            cached = Some((
                hash.into(),
                Window::open(source, &catalog, window, "d6", &excluded, &bound)?,
            ));
        }
        let data = &cached.as_ref().unwrap().1;
        let limit = r["dense_distinct_limit"]
            .as_u64()
            .context("training root limit")? as usize;
        let budget = r["selection_budget"].as_u64().context("update budget")? as usize;
        let batches = transaction_batches(
            data,
            &ledger,
            Some(&targets),
            Some((
                first,
                limit.checked_sub(n_fields).context("field limit")?,
                1,
            )),
            budget,
            tx - 1,
        )?;
        let refs: Vec<_> = batches
            .iter()
            .filter(|(paired, _)| *paired)
            .map(|(_, xs)| xs)
            .collect();
        ensure!(!refs.is_empty() && r["updates"] == updates + batches.len());
        let mut order = Sha256::new();
        let mut ordinary = 0;
        let before = ledger.clone();
        for (paired, ids) in &batches {
            let i = updates - parent_state.updates as usize;
            let reference = if *paired {
                ids
            } else {
                refs[ordinary % refs.len()]
            };
            if i % stride == stride / 2 {
                let products = geometry::batch_products(
                    &net, data, &targets, &before, *paired, ids, reference,
                )?;
                rows.push(json!({"update":updates+1,"siblings":paired,"roots":ids.len(),"products":products}));
            }
            ordinary += usize::from(!paired);
            sibling_batches += usize::from(*paired);
            all_batches += 1;
            order.update([u8::from(*paired), ids.len() as u8]);
            for &j in ids {
                let a = &data.rows[j];
                let count = ledger.entry(a.id).or_default();
                ensure!(*count < 2);
                order.update(a.id);
                order.update([*count]);
                n_fields += usize::from(*paired && *count == 0);
                let signature = if *paired {
                    targets
                        .field(a)
                        .context("missing searched field")?
                        .signature
                } else {
                    target_signature(crab_inference::lane::terminal_target(
                        a.label,
                        targets.proof(a)?,
                    ))
                };
                bind_target(&mut bound, a.id, a.seed, *count, signature)?;
                *count += 1;
            }
            updates += 1;
        }
        let digest = format!("{:x}", order.finalize());
        ensure!(
            r["input_order_sha256"] == digest && r["distinct_dense_siblings"] == n_fields,
            "transaction {tx} did not reproduce its actual inputs"
        );
        orders.push(digest);
    }
    let slot = lineage.join(format!("slot-{}", state.transaction % 2));
    ensure!(updates == state.updates as usize && n_fields == state.distinct_dense_siblings);
    verify(&slot, &state)?;
    ensure!(
        ledger == read_exposures(&slot.join("exposures.bin"))?
            && bound == read_targets(&slot.join("targets.bin"))?
    );
    write_atomic(
        out,
        &serde_json::to_vec(&json!({"schema":"af02-dense-history-products-v1",
        "ema":state.files["actor.bin"],"origin":parent_state.updates,"updates":updates,"stride":stride,
        "sibling_batches":sibling_batches,"factual_batches":all_batches-sibling_batches,"distinct_siblings":n_fields,
        "transaction_order_hashes":orders,"batches":rows}))?,
    )
}
