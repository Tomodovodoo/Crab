//! Replay a committed optimizer transaction without updating the checkpoint.
use super::*;

pub(crate) fn run(
    k: &Path,
    l: &Path,
    catalog_path: &Path,
    base: &Path,
    index: &Path,
    lineage: &Path,
    out: &Path,
) -> Result<()> {
    let state: State = serde_json::from_slice(&fs::read(lineage.join("current.json"))?)?;
    ensure!(state.transaction > 1);
    let conf: serde_json::Value = serde_json::from_slice(&fs::read(lineage.join("config.json"))?)?;
    ensure!(
        conf["joint_targets"].is_object()
            && conf["source_filter"] == "d6"
            && conf["excluded_seed_index"] == factual::digest(index)?
    );
    let tx = state.transaction;
    let receipt: serde_json::Value = serde_json::from_slice(&fs::read(
        lineage.join(format!("transaction-{tx:06}.json")),
    )?)?;
    ensure!(
        receipt["files"] == json!(state.files)
            && receipt["updates"] == state.updates
            && receipt["revision"] == state.revision
    );
    let previous: serde_json::Value = serde_json::from_slice(&fs::read(
        lineage.join(format!("transaction-{:06}.json", tx - 1)),
    )?)?;
    let remaining = (i64::from(state.updates)
        - previous["updates"].as_i64().context("previous updates")?) as usize;
    ensure!((1..=512).contains(&remaining));
    let slot = |i| lineage.join(format!("slot-{}", i % 2));
    let prior = slot(tx - 1);
    for name in ["exposures.bin", "targets.bin"] {
        ensure!(previous["files"][name] == factual::digest(&prior.join(name))?);
    }
    verify(&slot(tx), &state)?;
    let current_targets = slot(tx).join("targets.bin");
    ensure!(state.files["targets.bin"] == factual::digest(&current_targets)?);
    let expected_bound = read_targets(&current_targets)?;
    let ledger = read_exposures(&prior.join("exposures.bin"))?;
    let bound = read_targets(&prior.join("targets.bin"))?;
    let c = Catalog::open(catalog_path, &[], &[], 0)?;
    ensure!(state.catalog_sha256.as_ref() == Some(&c.digest) && state.revision == c.revision);
    let excluded = exclusions(base, index)?;
    let mut targets = supervised::Targets::new(k, l)?;
    targets.refresh(catalog_path, &c.digest, "d6", &excluded)?;
    let window = usize::try_from(conf["window_rows"].as_u64().context("window size")?)?;
    let data = Window::open(
        catalog_path.parent().context("catalog directory")?,
        &c,
        window,
        "d6",
        &excluded,
        &bound,
    )?;
    let dense = if let Some(first) = state.dense_first_seed {
        let before = previous["distinct_dense_siblings"].as_u64().unwrap_or(0) as usize;
        let limit = if let Some(v) = receipt["dense_distinct_limit"].as_u64() {
            usize::try_from(v)?
        } else {
            // Pre-release dense receipts used the immutable fork registration.
            let parent: serde_json::Value =
                serde_json::from_slice(&fs::read(lineage.join("parent.json"))?)?;
            ensure!(parent["first_dense_seed"] == first);
            parent["milestones"]
                .as_array()
                .context("missing dense milestones")?
                .iter()
                .filter_map(|m| m.as_u64())
                .find(|&n| n > before as u64)
                .context("missing dense limit")? as usize
        };
        Some((
            first,
            limit
                .checked_sub(before)
                .context("dense limit precedes parent")?,
            conf["factual_rows_per_sibling"].as_u64().unwrap_or(4) as usize,
        ))
    } else {
        None
    };
    let budget = receipt["selection_budget"]
        .as_u64()
        .map(usize::try_from)
        .transpose()?
        .unwrap_or(if dense.is_some() { 512 } else { remaining });
    ensure!((remaining..=512).contains(&budget));
    let batches = transaction_batches(&data, &ledger, Some(&targets), dense, budget, tx - 1)?;
    ensure!(batches.len() == remaining);
    let mut reproduced = ledger.clone();
    let mut order_digest = Sha256::new();
    for (paired, ids) in &batches {
        order_digest.update([u8::from(*paired), ids.len() as u8]);
        for &i in ids {
            let r = &data.rows[i];
            order_digest.update(r.id);
            let seen = reproduced.entry(r.id).or_default();
            order_digest.update([*seen]);
            let signature = if *paired {
                targets.field(r).context("missing field")?.signature
            } else {
                target_signature(crab_inference::lane::terminal_target(
                    r.label,
                    targets.proof(r)?,
                ))
            };
            ensure!(*seen < 2 && expected_bound.get(&r.id) == Some(&(r.seed, signature)));
            *seen += 1;
        }
    }
    ensure!(
        reproduced == read_exposures(&slot(tx).join("exposures.bin"))?,
        "replayed transaction differs from committed exposure ledger"
    );
    let digest = format!("{:x}", order_digest.finalize());
    ensure!(
        receipt["input_order_sha256"].is_null() || receipt["input_order_sha256"] == digest,
        "replayed minibatch order differs from the committed order"
    );
    let refs: Vec<_> = batches
        .iter()
        .filter(|(paired, _)| *paired)
        .map(|(_, ids)| ids)
        .collect();
    ensure!(!refs.is_empty(), "no searched siblings in this transaction");
    let net = Model::load_afterfield(&slot(tx).join("actor.bin")).map_err(anyhow::Error::msg)?;
    net.retain_allocations().map_err(anyhow::Error::msg)?;
    let mut records = vec![];
    let mut ordinary = 0;
    for (i, (paired, ids)) in batches.iter().enumerate() {
        let reference = if *paired {
            ids
        } else {
            refs[ordinary % refs.len()]
        };
        ordinary += usize::from(!paired);
        let terms = batch_products(&net, &data, &targets, &ledger, *paired, ids, reference)?;
        records.push(json!({"update":state.updates as usize - remaining + i + 1,
                            "siblings":paired,"roots":ids.len(),"products":terms}));
    }
    fs::write(
        out,
        serde_json::to_vec(&json!({"schema":"af02-stream-objective-products-v1",
      "ema":state.files["actor.bin"],"updates":state.updates,"transaction":tx,
      "catalog":c.digest,"input_order_sha256":digest,"exposures":state.files["exposures.bin"],
      "confirmed_target_ledger":state.files["targets.bin"],"factual_batches":ordinary,
      "sibling_batches":refs.len(),"batches":records,
      "products":["squared_norm","dot_gap","squared_gap","dot_full","squared_full"],
      "cosine_reference":"own sibling update, or cycle through searched minibatches for ordinary updates",
      "absent_losses":["teacher_kl","short_search_value"]}))?,
    )?;
    Ok(())
}

pub(super) fn batch_products(
    net: &Model,
    data: &Window,
    targets: &supervised::Targets,
    ledger: &Exposures,
    paired: bool,
    ids: &[usize],
    reference: &[usize],
) -> Result<BTreeMap<&'static str, [f64; 5]>> {
    let materialize = |ids: &[usize]| -> Result<_> {
        let fields: Result<Vec<_>> = ids
            .iter()
            .map(|&i| {
                let r = &data.rows[i];
                Ok((
                    targets.field(r).context("missing searched field")?,
                    transpose(&r.id, ledger.get(&r.id).copied().unwrap_or(0)),
                ))
            })
            .collect();
        Ok(supervised::field_batch(&fields?))
    };
    let b = materialize(reference)?;
    let mut x = vec![];
    let mut y = vec![];
    let mut heat = vec![];
    if !paired {
        for &j in ids {
            let r = &data.rows[j];
            let tr = transpose(&r.id, ledger.get(&r.id).copied().unwrap_or(0));
            x.push(if tr {
                r.obs.transposed()
            } else {
                r.obs.clone()
            });
            y.push(crab_inference::lane::terminal_target(
                r.label,
                targets.proof(r)?,
            ));
            heat.push(maps(&r.next, tr));
        }
    }
    let terms = net
        .rolling_objective_products(
            (!paired).then_some((&x, &y, &heat)),
            &b.obs,
            &b.labels,
            &b.gaps,
            &b.widths,
            None,
            1.,
        )
        .map_err(anyhow::Error::msg)?;
    let terms: BTreeMap<_, _> = terms.into_iter().collect();
    Ok(terms)
}
