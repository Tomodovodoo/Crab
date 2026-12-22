use super::*;

/// Keep complete sibling sets and pair the legacy and terminal objectives by root.
pub(super) fn run(
    fields: &Path,
    searched: &Path,
    teacher: &Path,
    weights: &Path,
    out: &Path,
) -> Result<()> {
    let source = fields.join("dev");
    let mut menus = fit::load(&source, "dev")?;
    fit::attach_teacher(&source, &teacher.join("dev"), &mut menus, true)?;
    let manifest = confirm::target_manifest(searched, "dev", false)?;
    let targets = confirm::targets(fields, searched, "dev", &manifest)?;
    ensure!(targets.len() == menus.len() && !targets.is_empty());
    let net = Model::load_afterfield(weights).map_err(anyhow::Error::msg)?;
    let mut order = (0..menus.len()).collect::<Vec<_>>();
    order.shuffle(&mut StdRng::seed_from_u64(0x7304ae15));
    let mut records = vec![];
    let mut totals = BTreeMap::<&str, [f64; 3]>::new();
    let mut edges = 0;
    for batch in order.chunks(2) {
        let mut rows = vec![];
        let mut labels = vec![];
        let mut maps = vec![];
        let mut gaps = vec![];
        let mut full = vec![];
        let mut legacy = vec![];
        for &i in batch {
            let t = &targets[i];
            let pair = confirm::replicated_gaps(t);
            edges += pair.iter().filter(|&&g| g != 0.).count();
            for left in t {
                rows.push(left.obs.clone());
                labels.push(left.labels);
                maps.push(left.maps);
            }
            gaps.push(pair);
            let end = (full.len() + menus[i].rows.len()) as f32;
            for r in &menus[i].rows {
                let mut l = r.label;
                l[0] = end;
                legacy.push(l);
                full.push(r.obs.clone());
            }
        }
        let products = net
            .square_objective_products(&rows, &labels, &maps, &gaps, &full, &legacy)
            .map_err(anyhow::Error::msg)?;
        let mut terms = BTreeMap::new();
        for (name, v) in products {
            let total = totals.entry(name).or_default();
            for (s, x) in total.iter_mut().zip(v) {
                *s += x;
            }
            terms.insert(name, v);
        }
        records.push(json!({"indices":batch,"seeds":batch.iter().map(|&i|menus[i].seed).collect::<Vec<_>>(),"products":terms}));
    }
    let pooled: BTreeMap<_, _> = totals
        .into_iter()
        .map(|(name, [aa, ab, bb])| {
            (
                name,
                json!({"rms_batch_l2":(aa/records.len() as f64).sqrt(),
            "cosine":(aa*bb > 0.).then(||ab/(aa*bb).sqrt())}),
            )
        })
        .collect();
    fs::write(
        out,
        serde_json::to_vec_pretty(&json!({
            "checkpoint":factual::digest(weights)?,"fields":factual::digest(&source.join("manifest.json"))?,
            "teacher":factual::digest(&teacher.join("dev/manifest.json"))?,
            "terminal":factual::digest(&searched.join("dev/manifest.json"))?,
            "roots":targets.len(),"confirmed_pairs":edges,"parameters":"stem, eight axial blocks, per-block FiLM",
            "reference":"centered within-root terminal blend residual plus replicated signed sibling differences",
            "aggregation":"concatenate equal size minibatch gradients across the panel; raw pre-Adam derivatives with training loss scaling removed",
            "terms":pooled,"batches":records
        }))?,
    )?;
    Ok(())
}
