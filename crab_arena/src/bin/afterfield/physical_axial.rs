use super::*;
use crab_inference::lane::Model;

pub(crate) fn fit(train: &Path, dev: &Path, out: &Path, roots: usize, epochs: usize) -> Result<()> {
    let manifests: Vec<Value> = [train, dev]
        .iter()
        .map(|path| -> Result<_> {
            Ok(serde_json::from_slice(&fs::read(
                path.join("manifest.json"),
            )?)?)
        })
        .collect::<Result<_>>()?;
    ensure!(manifests[0]["split"] == "train" && manifests[1]["split"] == "dev");
    let train = Data::open(train)?;
    let dev = Data::open(dev)?;
    ensure!(train.seeds.is_disjoint(&dev.seeds) && train.identities.is_disjoint(&dev.identities));
    ensure!(
        epochs == 2
            && roots == train.identities.len()
            && roots == train.complete.len()
            && dev.identities.len() == dev.complete.len(),
        "D4 requires every field including native boundary branches, with two exposures"
    );
    for manifest in &manifests {
        ensure!(manifest["depth"] == 4 && manifest["fixed_boundaries"] == true);
    }
    fs::create_dir(out)?;
    let mut log = fs::File::create_new(out.join("epochs.jsonl"))?;
    let mut rng = StdRng::seed_from_u64(5953281);
    let mut ids: Vec<_> = (0..train.complete.len()).collect();
    ids.shuffle(&mut rng);
    ids.truncate(roots);
    let mut model = Model::physical_axial(128, 4, 780931).map_err(anyhow::Error::msg)?;
    model.retain_allocations().map_err(anyhow::Error::msg)?;
    let mut opt = model.optimizer().map_err(anyhow::Error::msg)?;
    let sampler = Sampler::start(&out.join("gpu.csv"))?;
    let mut step = 0usize;
    let steps = epochs * roots;
    let warm = 100.min((steps / 8).max(1));
    let mut eval: Vec<_> = (0..dev.complete.len()).collect();
    eval.shuffle(&mut StdRng::seed_from_u64(28423));

    for epoch in 0..=epochs {
        let start = unix_ms();
        if epoch > 0 {
            ids.shuffle(&mut rng);
            for page in ids.chunks(64) {
                let resident = model
                    .axial_fields(&packed_fields(&train, page))
                    .map_err(anyhow::Error::msg)?;
                for field in 0..page.len() {
                    step += 1;
                    let phase = step.saturating_sub(warm) as f32 / (steps - warm) as f32;
                    let lr = 0.00015
                        * (step as f32 / warm as f32).min(1.)
                        * (0.55 + 0.45 * (std::f32::consts::PI * phase).cos());
                    model
                        .train_axial_field(&mut opt, &resident, field, lr)
                        .map_err(anyhow::Error::msg)?;
                }
            }
        }
        model.synchronize().map_err(anyhow::Error::msg)?;
        let end = unix_ms();
        model.exchange_ema(&mut opt).map_err(anyhow::Error::msg)?;
        let mut metric = [0.; 4];
        for page in eval.chunks(32) {
            let raw = packed_fields(&dev, page);
            let resident = model.axial_fields(&raw).map_err(anyhow::Error::msg)?;
            for (f, bytes) in raw.chunks_exact(64 * STRIDE).enumerate() {
                let pred = model
                    .predict_axial_field(&resident, f)
                    .map_err(anyhow::Error::msg)?;
                let mut means = [[[0.; 4]; 2]; 3];
                for (j, pair) in bytes.chunks_exact(STRIDE).enumerate() {
                    let ordinal = j / 2;
                    let order = [[0, 1, 2, 3], [0, 2, 1, 3], [0, 3, 1, 2]][ordinal % 3];
                    for (k, row) in pair[8..].chunks_exact(4 + PhysicalInput::BYTES).enumerate() {
                        let truth = points(f32::from_le_bytes(row[..4].try_into()?));
                        let input = PhysicalInput::unpack(&row[4..]);
                        let native = input.native_probability();
                        let i = 4 * (2 * j + k);
                        if epoch == 0 {
                            ensure!(pred[i] == pred[i + 1], "nonzero step-zero correction");
                        }
                        let p = if input.is_boundary() {
                            native
                        } else {
                            (native + f64::from(pred[i] - pred[i + 1])).clamp(0., 1.)
                        };
                        ensure!(p.is_finite());
                        metric[0] += (p - truth).powi(2) / 128.;
                        for (m, v) in [truth, native, p].into_iter().enumerate() {
                            means[m][ordinal % 2][order[2 * (j % 2) + k]] += (1. - v) / 16.;
                        }
                    }
                }
                for half in 0..2 {
                    let truth = means[0][1 - half];
                    let pick = |arm: usize| {
                        let values = means[arm][half];
                        let top = values.into_iter().fold(f64::NEG_INFINITY, f64::max);
                        let ties: Vec<_> = (0..4).filter(|&a| values[a] == top).collect();
                        ties.iter().map(|&a| truth[a]).sum::<f64>() / ties.len() as f64
                    };
                    metric[1] += 50. * (pick(2) - pick(1));
                    for arm in [1, 2] {
                        let e = std::array::from_fn::<_, 4, _>(|a| means[arm][half][a] - truth[a]);
                        let center = e.iter().sum::<f64>() / 4.;
                        metric[arm + 1] += e.iter().map(|v| (v - center).powi(2)).sum::<f64>() / 8.;
                    }
                }
            }
        }
        let m = metric.map(|v| v / eval.len() as f64);
        if epoch == 0 {
            ensure!(
                m[1] == 0. && m[2] == m[3],
                "step-zero changed a held-out choice or gap"
            );
        }
        model
            .save(&out.join(format!("ema-{epoch}.bin")), None)
            .map_err(anyhow::Error::msg)?;
        model.exchange_ema(&mut opt).map_err(anyhow::Error::msg)?;
        let (util, mib, samples) = sampler.window(start, end);
        let sec = (end - start) as f64 / 1000.;
        let result = json!({"epoch":epoch,"parameters":model.parameters(),"fields":roots,"updates":step,"seconds":sec,"rows_s":if epoch>0 {Some(128.*roots as f64/sec)} else {None},"gpu_mean":util,"samples":samples,"peak_mib":mib,"dev_fields":eval.len(),"brier":m[0],"mp100":m[1],"native_centered_mse":m[2],"centered_mse":m[3]});
        writeln!(log, "{result}")?;
        log.flush()?;
        println!("{result}");
    }
    Ok(())
}

pub(crate) fn parity(src: &Path, out: &Path) -> Result<()> {
    let data = Data::open(src)?;
    ensure!(!data.complete.is_empty());
    fs::create_dir(out)?;
    let raw = packed_fields(&data, &[0]);
    fs::write(out.join("field.bin"), &raw)?;
    let mut net = Model::physical_axial(32, 2, 780931).map_err(anyhow::Error::msg)?;
    let resident = net.axial_fields(&raw).map_err(anyhow::Error::msg)?;
    let mut opt = net.optimizer().map_err(anyhow::Error::msg)?;
    net.train_axial_field(&mut opt, &resident, 0, 0.0005)
        .map_err(anyhow::Error::msg)?;
    net.save(&out.join("model.bin"), None)
        .map_err(anyhow::Error::msg)?;
    net.axial_gradient_dump(&resident, &out.join("grad.bin"))
        .map_err(anyhow::Error::msg)?;
    fs::write(
        out.join("forecast.json"),
        serde_json::to_vec(
            &net.predict_axial_field(&resident, 0)
                .map_err(anyhow::Error::msg)?,
        )?,
    )?;
    Ok(())
}

pub(crate) fn forecast(src: &Path, roster: &Path, weights: &Path, out: &Path) -> Result<()> {
    let manifest: Value = serde_json::from_slice(&fs::read(src.join("manifest.json"))?)?;
    let plan: Value = serde_json::from_slice(&fs::read(roster)?)?;
    ensure!(
        (manifest["split"] == "dev"
            || (manifest["split"] == "test"
                && plan["schema"] == "searched-physical-axial-d4-confirmation-v1"
                && plan["split"] == "test"
                && manifest["catalog"] == plan["catalog_sha256"]))
            && manifest["depth"] == 4
            && manifest["fixed_boundaries"] == true
    );
    let data = Data::open(src)?;
    let mut groups = std::collections::HashMap::new();
    let mut i = 0;
    for part in manifest["parts"].as_array().context("parts")? {
        for g in part["groups"].as_array().context("groups")? {
            ensure!(g[4] == 64, "re-export missing boundary branches");
            groups.insert(
                serde_json::from_value::<[u8; 32]>(g[3].clone())?,
                (i, &g[0], &g[2]),
            );
            i += 1;
        }
    }
    let net = Model::load(weights).map_err(anyhow::Error::msg)?;
    net.retain_allocations().map_err(anyhow::Error::msg)?;
    let mut rows = Vec::new();
    for root in plan["rows"].as_array().context("roster rows")? {
        let key = serde_json::from_value::<[u8; 32]>(root["identity"].clone())?;
        let &(j, seed, ply) = groups.get(&key).context("missing complete field")?;
        ensure!(seed == &root["seed"] && ply == &root["ply"]);
        let raw = packed_fields(&data, &[j]);
        let field = net.axial_fields(&raw).map_err(anyhow::Error::msg)?;
        let result = net
            .predict_axial_field(&field, 0)
            .map_err(anyhow::Error::msg)?;
        let mut sums = [[[0.; 4]; 2]; 2];
        for (pair_index, pair) in raw.chunks_exact(STRIDE).enumerate() {
            let ordinal = pair_index / 2;
            let order = [[0, 1, 2, 3], [0, 2, 1, 3], [0, 3, 1, 2]][ordinal % 3];
            for (k, bytes) in pair[8..].chunks_exact(4 + PhysicalInput::BYTES).enumerate() {
                let input = PhysicalInput::unpack(&bytes[4..]);
                let native = input.native_probability();
                let p = 4 * (pair_index * 2 + k);
                let mp = if input.is_boundary() {
                    native
                } else {
                    (native + f64::from(result[p] - result[p + 1])).clamp(0., 1.)
                };
                ensure!(mp.is_finite());
                for (a, v) in [native, mp].into_iter().enumerate() {
                    sums[a][ordinal % 2][order[(pair_index % 2) * 2 + k]] += 1. - v;
                }
            }
        }
        let values = sums
            .map(|halves| std::array::from_fn::<_, 4, _>(|i| (halves[0][i] + halves[1][i]) / 32.));
        rows.push(json!({"identity":key.as_slice(),"seed":seed,"ply":ply,"bag":root["bag"],"native":values[0],"values":values[1]}));
    }
    fs::File::create_new(out)?.write_all(&serde_json::to_vec(&json!({"roster_sha256":factual::digest(roster)?,"weights_sha256":factual::digest(weights)?,"rows":rows}))?)?;
    Ok(())
}

pub(crate) fn zero(src: &Path, out: &Path) -> Result<()> {
    let m: Value = serde_json::from_slice(&fs::read(src.join("manifest.json"))?)?;
    ensure!(m["split"] == "dev" && m["depth"] == 4 && m["fixed_boundaries"] == true);
    let data = Data::open(src)?;
    ensure!(!data.complete.is_empty() && data.complete.len() == data.identities.len());
    let net = Model::physical_axial(128, 4, 780931).map_err(anyhow::Error::msg)?;
    net.retain_allocations().map_err(anyhow::Error::msg)?;
    let mut fixed = 0;
    let ids: Vec<_> = (0..data.complete.len()).collect();
    for page in ids.chunks(32) {
        let raw = packed_fields(&data, page);
        let resident = net.axial_fields(&raw).map_err(anyhow::Error::msg)?;
        for (j, bytes) in raw.chunks_exact(64 * STRIDE).enumerate() {
            let pred = net
                .predict_axial_field(&resident, j)
                .map_err(anyhow::Error::msg)?;
            for (k, row) in bytes
                .chunks_exact(STRIDE)
                .flat_map(|pair| pair[8..].chunks_exact(4 + PhysicalInput::BYTES))
                .enumerate()
            {
                let x = PhysicalInput::unpack(&row[4..]);
                fixed += usize::from(x.is_boundary());
                ensure!(pred[4 * k].is_finite() && pred[4 * k] == pred[4 * k + 1]);
                let native = x.native_probability();
                ensure!(native + f64::from(pred[4 * k] - pred[4 * k + 1]) == native);
            }
        }
    }
    fs::File::create_new(out)?.write_all(&serde_json::to_vec(&json!({"fields":ids.len(),"branches":ids.len()*128,"fixed":fixed,"delta_mp100":0.0,"different_branch_values":0,"same_depth":4,"parameters":net.parameters(),"input_manifest":factual::digest(&src.join("manifest.json"))?}))?)?;
    Ok(())
}
