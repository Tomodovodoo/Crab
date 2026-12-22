use super::*;
use crab_inference::lane::{PhysicalInput, PhysicalLines};
use memmap2::Mmap;
use physical_lines::STRIDE;
use serde_json::Value;
use std::path::PathBuf;

/// An index is a complete common deal and two siblings. Immutable shards can
/// be paged by the system while batches are shuffled across the entire split.
struct Data {
    maps: Vec<Mmap>,
    complete: Vec<(usize, usize)>,
    index: Vec<(usize, usize)>,
    seeds: HashSet<u64>,
    identities: HashSet<[u8; 32]>,
}

impl Data {
    fn open(dir: &Path) -> Result<Self> {
        let doc: Value = serde_json::from_slice(&fs::read(dir.join("manifest.json"))?)?;
        ensure!(
            matches!(
                doc["schema"].as_str(),
                Some("physical-lines-searched-two-v1" | "physical-lines-searched-four-v1")
            ) && doc["stride"] == STRIDE
                && doc["sampled_ctx127"] == 1
        );
        let mut data = Self {
            maps: vec![],
            complete: vec![],
            index: vec![],
            seeds: HashSet::new(),
            identities: HashSet::new(),
        };
        for part in doc["parts"].as_array().context("parts")? {
            let path = dir.join(part["file"].as_str().context("file")?);
            ensure!(part["sha256"] == factual::digest(&path)?);
            let file = fs::File::open(path)?;
            let mut size = 0;
            let mut ranges = Vec::new();
            for group in part["groups"].as_array().context("groups")? {
                let seed = group[0].as_u64().context("physical seed")?;
                data.seeds.insert(seed);
                ensure!(
                    data.identities
                        .insert(serde_json::from_value(group[3].clone())?)
                );
                let count = group[4].as_u64().context("group worlds")? as usize;
                if count == 64 {
                    data.complete.push((data.maps.len(), size));
                }
                ranges.push((size, count, seed));
                size += count;
            }
            ensure!(file.metadata()?.len() == (size * STRIDE) as u64);
            if size > 0 {
                let id = data.maps.len();
                let map = unsafe { Mmap::map(&file)? };
                for (first, count, seed) in ranges {
                    for pair in map[first * STRIDE..(first + count) * STRIDE].chunks_exact(STRIDE) {
                        ensure!(
                            pair[..8] == seed.to_le_bytes(),
                            "physical seed disagrees with position manifest"
                        );
                    }
                }
                data.maps.push(map);
                data.index.extend((0..size).map(|j| (id, j)));
            }
        }
        ensure!(data.index.len() == doc["pairs"].as_u64().context("pairs")? as usize);
        Ok(data)
    }
    fn batch(&self, ids: &[usize]) -> (Vec<PhysicalInput>, Vec<f32>) {
        let mut obs = Vec::with_capacity(2 * ids.len());
        let mut scores = Vec::with_capacity(2 * ids.len());
        for &i in ids {
            let (part, j) = self.index[i];
            let row = &self.maps[part][j * STRIDE..(j + 1) * STRIDE];
            for input in row[8..].chunks_exact(4 + PhysicalInput::BYTES) {
                scores.push(f32::from_le_bytes(input[..4].try_into().unwrap()));
                obs.push(PhysicalInput::unpack(&input[4..]));
            }
        }
        (obs, scores)
    }
}
fn points(s: f32) -> f64 {
    if s > 0. {
        1.
    } else if s < 0. {
        0.
    } else {
        0.5
    }
}
fn metrics(data: &Data, net: &PhysicalLines, batch: usize, limit: usize) -> Result<Value> {
    let mut totals = [[0.; 3]; 2];
    let mut se = 0.;
    let mut n = 0;
    let ids: Vec<_> = (0..data.index.len().min(limit)).collect();
    for chunk in ids.chunks(batch) {
        let (x, y) = data.batch(chunk);
        let v = net.predict(&x).map_err(anyhow::Error::msg)?;
        for j in (0..x.len()).step_by(2) {
            let truth = [points(y[j]), points(y[j + 1])];
            let probs = std::array::from_fn::<_, 2, _>(|k| {
                [
                    x[j + k].native_probability(),
                    net.match_points(&x[j + k], v[j + k]),
                ]
            });
            for arm in 0..2 {
                for k in 0..2 {
                    let p = probs[k][arm].clamp(1e-9, 1. - 1e-9);
                    totals[arm][0] += -truth[k] * p.ln() - (1. - truth[k]) * (1. - p).ln();
                    totals[arm][1] += (p - truth[k]).powi(2);
                }
                totals[arm][2] +=
                    2. * ((probs[0][arm] - probs[1][arm]) - (truth[0] - truth[1])).powi(2);
            }
            for k in 0..2 {
                se += (f64::from(v[j + k][2] - y[j + k])).powi(2);
            }
            n += 2;
        }
    }
    ensure!(n > 0);
    let a = totals.map(|row| row.map(|v| v / n as f64));
    Ok(
        json!({"rows":n,"native":a[0],"physical_lines":a[1],"columns":["wdl_nll","brier","common_world_gap_mse"],"spread_rmse":(se/n as f64).sqrt(),"sampled_ctx127":1}),
    )
}
pub(super) fn fit(
    train: &Path,
    dev: &Path,
    out: &Path,
    batch: usize,
    epochs: usize,
    cap: usize,
) -> Result<()> {
    ensure!(
        batch > 0 && (2..=4).contains(&epochs) && cap > 0 && !out.join("epochs.jsonl").exists()
    );
    fs::create_dir_all(out)?;
    let recipe: Value = serde_json::from_slice(&fs::read(train.join("manifest.json"))?)?;
    ensure!(
        recipe["split"] == "train"
            && recipe["source"] == "generation-one D6, four siblings"
            && recipe["full_replays"].as_u64().unwrap_or(0) > 0
    );
    let train = Data::open(train)?;
    let dev = Data::open(dev)?;
    ensure!(train.seeds.is_disjoint(&dev.seeds) && train.identities.is_disjoint(&dev.identities));
    let mut model = PhysicalLines::new(780931).map_err(anyhow::Error::msg)?;
    let mut opt = model.optimizer().map_err(anyhow::Error::msg)?;
    let mut rng = StdRng::seed_from_u64(5953281);
    let mut order: Vec<_> = (0..train.index.len()).collect();
    order.shuffle(&mut rng);
    order.truncate(cap.saturating_mul(2).min(order.len()));
    ensure!(order.len() >= 2);
    let mut log = fs::File::create(out.join("epochs.jsonl"))?;
    let mut step = 0usize;
    let mut best = f64::INFINITY;
    let steps = epochs * order.len().div_ceil(2).div_ceil(batch);
    writeln!(
        log,
        "{}",
        json!({"epoch":0,"dev":metrics(&dev,&model,batch,usize::MAX)?,"training_roots":train.identities.len(),"train_seeds":train.seeds.len(),"dev_seeds":dev.seeds.len(),"used_world_pairs":order.len(),"peak_lr":0.0005,"max_pair_exposures":epochs.div_ceil(2)})
    )?;
    for epoch in 0..epochs {
        let mut samples: Vec<_> = order.iter().skip(epoch % 2).step_by(2).copied().collect();
        samples.shuffle(&mut rng);
        let started = Instant::now();
        let clock = unix_ms();
        let sampler = Sampler::start(&out.join(format!("gpu-{}.csv", epoch + 1)))?;
        let mut segments = vec![];
        let mut active_start = clock;
        for ids in samples.chunks(batch) {
            if out.join("PAUSE").is_file() {
                segments.push((active_start, unix_ms()));
                model.synchronize().map_err(anyhow::Error::msg)?;
                fs::write(out.join("parked"), b"completed minibatch")?;
                while out.join("PAUSE").is_file() {
                    std::thread::sleep(std::time::Duration::from_millis(250));
                }
                fs::remove_file(out.join("parked"))?;
                active_start = unix_ms();
            }
            let (x, y) = train.batch(ids);
            step += 1;
            let warm = 100.min((steps / 8).max(1));
            let progress = step.saturating_sub(warm) as f32 / (steps - warm).max(1) as f32;
            let lr = 0.0005
                * ((step as f32 / warm as f32).min(1.))
                * (0.1 + 0.9 * (0.5 + 0.5 * (std::f32::consts::PI * progress).cos()));
            model
                .train(&mut opt, &x, &y, lr)
                .map_err(anyhow::Error::msg)?;
        }
        let weights: PathBuf = out.join(format!("epoch-{}.bin", epoch + 1));
        model
            .save(&weights, Some(&opt))
            .map_err(anyhow::Error::msg)?;
        let wall = started.elapsed().as_secs_f64();
        segments.push((active_start, unix_ms()));
        let seconds = segments
            .iter()
            .map(|(s, e)| (e - s) as f64 / 1000.)
            .sum::<f64>();
        let samples_gpu = segments
            .iter()
            .map(|&(s, e)| sampler.window(s, e))
            .collect::<Vec<_>>();
        let count = samples_gpu.iter().map(|p| p.2).sum::<usize>();
        let util = samples_gpu
            .iter()
            .map(|p| p.0.unwrap_or(0.) * p.2 as f64)
            .sum::<f64>()
            / count.max(1) as f64;
        let telemetry = json!({"active_mean_utilization":util,"samples":count,"wall_seconds":wall,
            "peak_mib":samples_gpu.iter().map(|p|p.1).fold(0f64,f64::max)});
        drop(sampler);
        let ema = PhysicalLines::load(&weights).map_err(anyhow::Error::msg)?;
        let score = metrics(&dev, &ema, batch, usize::MAX)?;
        let mse = score["physical_lines"][2].as_f64().context("gap loss")?;
        if mse < best {
            best = mse;
            fs::copy(&weights, out.join("selected.bin"))?;
        }
        let r = json!({"epoch":epoch+1,"updates":step,"seconds":seconds,"rows_per_second":2.*samples.len() as f64/seconds,"gpu":telemetry,"sha256":factual::digest(&weights)?,"dev":score});
        writeln!(log, "{r}")?;
        log.flush()?;
        println!("{r}");
    }
    Ok(())
}
pub(super) fn parity(src: &Path, out: &Path) -> Result<()> {
    fs::create_dir_all(out)?;
    let data = Data::open(src)?;
    let (x, y) = data.batch(&[0, 1, 2, 3]);
    let net = PhysicalLines::new(780931).map_err(anyhow::Error::msg)?;
    net.save(&out.join("model.bin"), None)
        .map_err(anyhow::Error::msg)?;
    let mut bytes = Vec::new();
    for (r, s) in x.iter().zip(&y) {
        bytes.extend(s.to_le_bytes());
        r.pack(&mut bytes);
    }
    fs::write(out.join("inputs.bin"), bytes)?;
    net.dump_gradient(&x, &y, &out.join("grad.bin"))
        .map_err(anyhow::Error::msg)?;
    fs::write(
        out.join("forecast.json"),
        serde_json::to_vec(&net.predict(&x).map_err(anyhow::Error::msg)?)?,
    )?;
    Ok(())
}

fn packed_fields(data: &Data, roots: &[usize]) -> Vec<u8> {
    let mut packed = Vec::with_capacity(roots.len() * 64 * STRIDE);
    for &i in roots {
        let (part, first) = data.complete[i];
        packed.extend_from_slice(&data.maps[part][first * STRIDE..(first + 64) * STRIDE]);
    }
    packed
}

pub(super) fn field_fit(train_dir: &Path, dev_dir: &Path, out: &Path, weight: f32) -> Result<()> {
    fit_fields(train_dir, dev_dir, out, weight, false)
}

pub(super) fn residual_fit(train_dir: &Path, dev_dir: &Path, out: &Path) -> Result<()> {
    fit_fields(train_dir, dev_dir, out, 8., true)
}

fn fit_fields(
    train_dir: &Path,
    dev_dir: &Path,
    out: &Path,
    weight: f32,
    residual: bool,
) -> Result<()> {
    ensure!(matches!(weight, 0. | 8.) && !out.join("epochs.jsonl").exists());
    let train_manifest: Value =
        serde_json::from_slice(&fs::read(train_dir.join("manifest.json"))?)?;
    let dev_manifest: Value = serde_json::from_slice(&fs::read(dev_dir.join("manifest.json"))?)?;
    for (m, s) in [(&train_manifest, "train"), (&dev_manifest, "dev")] {
        ensure!(
            m["split"] == s
                && m["source"] == "generation-one D6, four siblings"
                && m["full_replays"].as_u64().unwrap_or(0) > 0
        );
    }
    ensure!(
        train_manifest["catalog"] == dev_manifest["catalog"]
            && train_manifest["schema"] == dev_manifest["schema"]
    );
    let train = Data::open(train_dir)?;
    let dev = Data::open(dev_dir)?;
    ensure!(train.seeds.is_disjoint(&dev.seeds) && train.identities.is_disjoint(&dev.identities));
    let mut order: Vec<_> = (0..train.complete.len()).collect();
    ensure!(order.len() >= 8);
    let mut rng = StdRng::seed_from_u64(59214923);
    order.shuffle(&mut rng);
    let mut net = if residual {
        PhysicalLines::new_residual(780931)
    } else {
        PhysicalLines::new(780931)
    }
    .map_err(anyhow::Error::msg)?;
    let mut optimizer = net.optimizer().map_err(anyhow::Error::msg)?;
    fs::create_dir_all(out)?;
    if residual {
        let baseline = metrics(&dev, &net, 512, usize::MAX)?;
        ensure!(
            baseline["native"] == baseline["physical_lines"],
            "step-zero native branch values changed"
        );
        net.save(&out.join("initial.bin"), None)
            .map_err(anyhow::Error::msg)?;
        fs::write(out.join("initial.json"), serde_json::to_vec(&baseline)?)?;
    }
    let mut log = fs::File::create(out.join("epochs.jsonl"))?;
    let steps = 2 * (order.len().div_ceil(2).div_ceil(8) + (order.len() / 2).div_ceil(8));
    let warm = 100.min((steps / 8).max(1));
    writeln!(
        log,
        "{}",
        json!({"epoch":0,"train_roots":order.len(),"native_residual":residual,"skipped_incomplete":train.identities.len()-order.len(),"dev_complete":dev.complete.len(),"train_catalog":train_manifest["catalog"],"field_weight":weight,"max_field_exposures":2,"half_draws":16,"planned_updates":steps,"batch_fields":8,"first_lr":0.0005/warm as f64,"peak_lr":0.0005,"sampled_ctx127":1})
    )?;
    let mut step = 0usize;
    let sampler = Sampler::start(&out.join("gpu.csv"))?;
    for epoch in 0..4 {
        let mut roots: Vec<_> = order.iter().skip(epoch % 2).step_by(2).copied().collect();
        roots.shuffle(&mut rng);
        let start = unix_ms();
        let mut compute = 0f64;
        // The page is bounded at 228 MB; this also supports a corpus larger
        // than device memory. On-device gathers preserve the matching order.
        for page in roots.chunks(512) {
            let raw = packed_fields(&train, page);
            let device = net.upload_fields(&raw).map_err(anyhow::Error::msg)?;
            net.synchronize().map_err(anyhow::Error::msg)?;
            let clock = Instant::now();
            for k in (0..page.len()).step_by(8) {
                let batch: Vec<_> = (k..(k + 8).min(page.len())).map(|i| i as u32).collect();
                step += 1;
                let progress = step.saturating_sub(warm) as f32 / (steps - warm) as f32;
                let lr = 0.0005
                    * (step as f32 / warm as f32).min(1.)
                    * (0.1 + 0.9 * (0.5 + 0.5 * (std::f32::consts::PI * progress).cos()));
                net.train_fields(&mut optimizer, &device, &batch, weight, lr)
                    .map_err(anyhow::Error::msg)?;
            }
            net.synchronize().map_err(anyhow::Error::msg)?;
            compute += clock.elapsed().as_secs_f64();
        }
        let end = unix_ms();
        let weights = out.join(format!("epoch-{}.bin", epoch + 1));
        net.save(&weights, Some(&optimizer))
            .map_err(anyhow::Error::msg)?;
        let (util, mib, samples) = sampler.window(start, end);
        let ema = PhysicalLines::load(&weights).map_err(anyhow::Error::msg)?;
        let scored = metrics(&dev, &ema, 512, usize::MAX)?;
        let result = json!({"epoch":epoch+1,"updates":step,"rows":128*roots.len(),"training_seconds":(end-start) as f64/1000.,"device_seconds":compute,"gpu_mean":util,"samples":samples,"peak_mib":mib,"weights":factual::digest(&weights)?,"dev":scored});
        writeln!(log, "{result}")?;
        log.flush()?;
        println!("{result}");
    }
    ensure!(step == steps);
    Ok(())
}

pub(super) fn field_parity(src: &Path, out: &Path, residual: bool) -> Result<()> {
    let data = Data::open(src)?;
    ensure!(!data.complete.is_empty());
    fs::create_dir_all(out)?;
    let raw = packed_fields(&data, &[0]);
    let mut net = if residual {
        PhysicalLines::new_residual(780931)
    } else {
        PhysicalLines::new(780931)
    }
    .map_err(anyhow::Error::msg)?;
    let page = net.upload_fields(&raw).map_err(anyhow::Error::msg)?;
    if residual {
        // One update makes the zero output matrix transmit a nonzero trunk gradient.
        let mut optimizer = net.optimizer().map_err(anyhow::Error::msg)?;
        net.train_fields(&mut optimizer, &page, &[0], 8., 0.0005)
            .map_err(anyhow::Error::msg)?;
    }
    net.dump_field_gradient(&page, &out.join("grad.bin"))
        .map_err(anyhow::Error::msg)?;
    net.save(&out.join("model.bin"), None)
        .map_err(anyhow::Error::msg)?;
    let mut inputs = vec![];
    let mut packed = vec![];
    let mut scores = vec![];
    for pair in raw.chunks_exact(STRIDE) {
        for row in pair[8..].chunks_exact(4 + PhysicalInput::BYTES) {
            packed.extend_from_slice(row);
            scores.push(f32::from_le_bytes(row[..4].try_into()?));
            inputs.push(PhysicalInput::unpack(&row[4..]));
        }
    }
    net.dump_gradient(&inputs, &scores, &out.join("control-grad.bin"))
        .map_err(anyhow::Error::msg)?;
    fs::write(out.join("inputs.bin"), packed)?;
    fs::write(
        out.join("forecast.json"),
        serde_json::to_vec(&net.predict(&inputs).map_err(anyhow::Error::msg)?)?,
    )?;
    Ok(())
}
#[path = "physical_axial.rs"]
pub(crate) mod axial;
