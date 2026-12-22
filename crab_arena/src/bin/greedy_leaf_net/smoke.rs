use super::{data::*, *};
pub(super) fn model(arm: &str) -> Result<Network> {
    match arm {
        "pooled" => Ok(gpu(LeafModel::new(1152, 81923))?.into()),
        "fast" => gpu(Network::axial(96, 2, 81923)),
        "axial128" => gpu(Network::axial(128, 4, 81923)),
        "large" => gpu(Network::axial(160, 8, 81923)),
        _ => anyhow::bail!("expected fast, pooled, axial128 or large"),
    }
}
pub(super) fn measure(k: &Path, dir: &Path, out: &Path) -> Result<()> {
    ensure!(factual::digest(k)? == factual::GRAPH);
    let lex = gpu(Kwg::from_bytes(&fs::read(k)?))?;
    let _ = rows(dir)?;
    let fields: Vec<Field> = jsonfile(&dir.join("fields.json"))?;
    let mut r = BufReader::new(fs::File::open(dir.join("cells.bin"))?);
    let mut groups = vec![];
    for f in &fields {
        groups.extend(read_field(&mut r, f, &lex, true)?.groups);
    }
    fs::create_dir(out)?;
    let monitor = gpu_samples::Sampler::start(&out.join("gpu.csv"))?;
    for arm in ["fast", "large", "pooled"] {
        let mut m = model(arm)?;
        let mut opt = gpu(m.optimizer())?;
        let mut count = 0;
        let mut nsteps = 0;
        let start = gpu_samples::unix_ms();
        let wall = Instant::now();
        for g in groups.chunks(4) {
            let x: Vec<_> = g.iter().flatten().map(|r| r.leaf.clone()).collect();
            let y: Vec<_> = g.iter().flatten().map(|r| r.target.clone()).collect();
            let exposure = y.iter().filter(|t| t.exposed).count();
            if exposure == 0 {
                continue;
            }
            let n: Vec<_> = g.iter().map(|s| s.len()).collect();
            gpu(m.train(&mut opt, &x, &y, &n, 0.0001))?;
            count += exposure;
            nsteps += 1;
        }
        gpu(m.synchronize())?;
        let seconds = wall.elapsed().as_secs_f64();
        let samples = monitor.window(start, gpu_samples::unix_ms());
        let row = json!({"arm":arm,"exposures":count,"updates":nsteps,"seconds":seconds,"exposures_per_s":count as f64/seconds,"gpu_mean_peak_mib_samples":samples,"shard":factual::digest(&dir.join("cells.bin"))?});
        fs::File::create_new(out.join(format!("{arm}.json")))?
            .write_all(&serde_json::to_vec(&row)?)?;
        println!("{row}");
    }
    Ok(())
}
pub(super) fn run(k: &Path, dir: &Path, out: &Path) -> Result<()> {
    ensure!(factual::digest(k)? == factual::GRAPH);
    let lex = gpu(Kwg::from_bytes(&fs::read(k)?))?;
    let _ = rows(dir)?;
    let fields: Vec<Field> = jsonfile(&dir.join("fields.json"))?;
    let mut reader = BufReader::new(fs::File::open(dir.join("cells.bin"))?);
    let mut groups = vec![];
    for f in &fields {
        let field = read_field(&mut reader, f, &lex, true)?;
        groups.extend(field.groups);
    }
    let good = groups
        .iter()
        .find(|g| {
            g.iter().all(|r| r.target.learnable)
                && g.iter().any(|r| r.target.terminal_spread > 0)
                && g.iter().any(|r| r.target.terminal_spread < 0)
        })
        .ok_or_else(|| anyhow::anyhow!("need a mixed-outcome sibling group"))?;
    let leaves = good.iter().map(|s| s.leaf.clone()).collect::<Vec<_>>();
    let targets = good.iter().map(|s| s.target.clone()).collect::<Vec<_>>();
    fs::create_dir_all(out)?;
    for arm in ["fast", "large", "pooled"] {
        let mut m = model(arm)?;
        let (error, derivs) = gpu(m.audit_gradients(&leaves, &targets))?;
        drop(m);
        let mut m = model(arm)?;
        let mut opt = gpu(m.optimizer())?;
        let mut steps = vec![];
        for chunk in groups[..12].chunks(4) {
            let x = chunk
                .iter()
                .flatten()
                .map(|r| r.leaf.clone())
                .collect::<Vec<_>>();
            let y = chunk
                .iter()
                .flatten()
                .map(|r| r.target.clone())
                .collect::<Vec<_>>();
            let n = chunk.iter().map(|r| r.len()).collect::<Vec<_>>();
            let r = gpu(m.train(&mut opt, &x, &y, &n, 0.0001))?;
            steps.push(json!({"abs_norm":r.absolute_norm,"contrast_norm":r.contrast_norm,"mixed_norm":r.combined_norm,"share":r.contrast_share,"weight":r.contrast_weight,"wdl":r.wdl_ce,"spread":r.spread_ce}));
        }
        ensure!(
            steps[1..]
                .iter()
                .all(|r| (0.10..=0.20).contains(&r["share"].as_f64().unwrap()))
        );
        let path = out.join(format!("{arm}.ema"));
        gpu(m.save_ema(&opt, &path))?;
        let state = out.join(format!("{arm}.state"));
        let roundtrip = out.join(format!("{arm}-restored.state"));
        gpu(m.save_training(&opt, &state))?;
        let mut fresh = model(arm)?;
        let mut moments = gpu(fresh.optimizer())?;
        ensure!(gpu(fresh.restore_training(&mut moments, &state))? == steps.len());
        gpu(fresh.save_training(&moments, &roundtrip))?;
        ensure!(
            factual::digest(&roundtrip)? == factual::digest(&state)?,
            "AdamW restart mismatch"
        );
        drop(fresh);
        drop(moments);
        drop(m);
        drop(opt);
        let mut scorer = gpu(LeafScorer::new(gpu(Network::load(&path))?, 32))?;
        let parity = gpu(scorer.audit_graph(&leaves))?;
        let receipt = json!({"arm":arm,"max_objective_error":error,"parameter_gradient_analytic_and_numeric":derivs,"max_eager_graph_error":parity,"training":steps,"shard":factual::digest(&dir.join("cells.bin"))?});
        fs::File::create_new(out.join(format!("{arm}.json")))?
            .write_all(&serde_json::to_vec(&receipt)?)?;
        println!("{receipt}");
    }
    Ok(())
}
