//! Train on complete policy fields and shuffled, disjoint settled game shards.
use super::*;
use rand::Rng;
#[path = "stream.rs"]
pub(super) mod stream;

const BATCH: usize = 32;
struct Sample {
    seed: u64,
    id: [u8; 32],
    obs: Observation,
    label: [f32; 3],
    next: [u8; settled::TRAIL],
}
#[derive(serde::Deserialize)]
struct Part {
    file: String,
    sha256: String,
    rows: usize,
}
#[derive(serde::Deserialize)]
struct Corpus {
    schema: String,
    split: String,
    rows: usize,
    physical_seeds: usize,
    factual_rows: usize,
    static_rows: usize,
    #[serde(default)]
    searched_rows: usize,
    parts: Vec<Part>,
}
fn manifest(dir: &Path, split: &str) -> Result<Corpus> {
    let m: Corpus = serde_json::from_slice(&fs::read(dir.join(split).join("manifest.json"))?)?;
    ensure!(
        m.schema == "afterfield-settled-v1"
            && m.split == split
            && m.parts.iter().map(|p| p.rows).sum::<usize>() == m.rows
    );
    Ok(m)
}
fn read_part(dir: &Path, part: &Part, split: &str) -> Result<Vec<Sample>> {
    read_samples(&dir.join(split).join(&part.file), part, split)
}

/// Searched trajectories are the final partition of each settlement release.
/// Keep both sources represented in a bounded profile, including when either
/// partition crosses the profile limit by itself.
fn validation_rows<T>(rows: &mut Vec<T>, searched: usize, profile: bool) -> Result<usize> {
    let start = rows
        .len()
        .checked_sub(searched)
        .context("invalid searched validation count")?;
    if !profile {
        return Ok(start);
    }
    let prefix = start.min(256 - searched.min(128));
    rows.drain(prefix..start);
    rows.truncate(256);
    Ok(prefix)
}

fn read_samples(path: &Path, part: &Part, split: &str) -> Result<Vec<Sample>> {
    use sha2::{Digest, Sha256};
    let bytes = fs::read(path)?;
    ensure!(
        bytes.len() == part.rows * settled::SIZE
            && format!("{:x}", Sha256::digest(&bytes)) == part.sha256
    );
    bytes
        .chunks_exact(settled::SIZE)
        .map(|row| {
            let seed = u64::from_le_bytes(row[..8].try_into()?);
            ensure!(if split == "train" {
                seed % 10 < 8
            } else {
                seed % 10 == 8
            });
            let end = 40 + Observation::PACKED;
            let obs = Observation::unpack(&row[40..end]).map_err(anyhow::Error::msg)?;
            let label = std::array::from_fn(|i| {
                f32::from_le_bytes(row[end + i * 4..end + i * 4 + 4].try_into().unwrap())
            });
            let next = row[end + 12..].try_into()?;
            Ok(Sample {
                seed,
                id: row[8..40].try_into()?,
                obs,
                label,
                next,
            })
        })
        .collect()
}
fn maps(next: &[u8; 16], transpose: bool) -> [u8; 900] {
    let mut maps = [255; 900];
    for turn in 0..2 {
        let a = &next[turn * 8..turn * 8 + 8];
        if a[0] == 0 {
            continue;
        }
        for sq in maps.chunks_exact_mut(4) {
            sq[turn] = 0;
            sq[2 + turn] = 0;
        }
        for &s in a[1..].iter().take_while(|&&s| s != 0) {
            let q = usize::from(s) - 1;
            let i = if transpose { q % 15 * 15 + q / 15 } else { q };
            maps[4 * i + turn] = 32;
            if a[7] != 0 {
                maps[4 * i + 2 + turn] = 32;
            }
        }
    }
    maps
}

/// Equal historical and static outcome replay for a searched-value update.
/// Read whole authenticated shards and take rows within each source range.
pub(super) struct Replay {
    rows: std::vec::IntoIter<Sample>,
    rng: StdRng,
}
impl Replay {
    pub(super) fn new(dir: &Path, count: usize, seed: u64) -> Result<Self> {
        let m = manifest(dir, "train")?;
        ensure!(
            m.rows == m.factual_rows + m.static_rows
                && m.factual_rows >= count / 2
                && m.static_rows >= count.div_ceil(2)
        );
        let mut rng = StdRng::seed_from_u64(seed);
        let mut offsets = vec![0usize];
        for p in &m.parts {
            offsets.push(offsets.last().unwrap() + p.rows);
        }
        let mut rows = Vec::with_capacity(count);
        for (domain, need) in [
            (0..m.factual_rows, count / 2),
            (m.factual_rows..m.rows, count - count / 2),
        ] {
            let mut shards = (0..m.parts.len())
                .filter(|&i| offsets[i] < domain.end && offsets[i + 1] > domain.start)
                .collect::<Vec<_>>();
            shards.shuffle(&mut rng);
            let end = rows.len() + need;
            for i in shards {
                if rows.len() == end {
                    break;
                }
                let start = domain.start.saturating_sub(offsets[i]);
                let length = domain.end.min(offsets[i + 1]) - offsets[i] - start;
                let mut part = read_part(dir, &m.parts[i], "train")?
                    .into_iter()
                    .skip(start)
                    .take(length)
                    .collect::<Vec<_>>();
                part.shuffle(&mut rng);
                rows.extend(part.into_iter().take(end - rows.len()));
            }
            ensure!(rows.len() == end);
        }
        rows.shuffle(&mut rng);
        Ok(Self {
            rows: rows.into_iter(),
            rng,
        })
    }
    pub(super) fn train_batch(
        &mut self,
        net: &mut Model,
        opt: &mut crab_inference::lane::Optimizer,
        n: usize,
        lr: f32,
    ) -> Result<()> {
        let (x, y, space) = self.batch(n)?;
        net.train_settled_field(opt, &x, &y, &space, lr)
            .map_err(anyhow::Error::msg)
    }
    pub(super) fn batch(
        &mut self,
        n: usize,
    ) -> Result<(Vec<Observation>, Vec<[f32; 3]>, Vec<[u8; 900]>)> {
        let mut x = Vec::with_capacity(n);
        let mut y = Vec::with_capacity(n);
        let mut space = Vec::with_capacity(n);
        for r in (&mut self.rows).take(n) {
            let tr = self.rng.gen_bool(0.5);
            x.push(if tr { r.obs.transposed() } else { r.obs });
            y.push(r.label);
            space.push(maps(&r.next, tr));
        }
        ensure!(x.len() == n);
        Ok((x, y, space))
    }
}
pub(super) struct SettlementPanel(Vec<Sample>);
impl SettlementPanel {
    pub(super) fn searched(dir: &Path) -> Result<Self> {
        let m = manifest(dir, "dev")?;
        ensure!(m.factual_rows == m.rows && m.rows > 0);
        let mut rows = Vec::with_capacity(m.rows);
        for p in &m.parts {
            rows.extend(read_part(dir, p, "dev")?);
        }
        Ok(Self(rows))
    }
    pub(super) fn grade(&self, net: &Model) -> Result<serde_json::Value> {
        settled_grade(net, &self.0)
    }
}
fn settled_grade(net: &Model, rows: &[Sample]) -> Result<serde_json::Value> {
    let (mut brier, mut anchor, mut nll, mut hist_nll, mut hits) = (0., 0., 0., 0., 0usize);
    for batch in rows.chunks(BATCH) {
        let obs = batch.iter().map(|r| r.obs.clone()).collect::<Vec<_>>();
        let raw = net.predict(&obs).map_err(anyhow::Error::msg)?;
        ensure!(raw.iter().all(|v| v.is_finite()));
        for (r, y) in batch.iter().zip(raw.chunks_exact(OUTPUT)) {
            let [logit, margin, spread] = r.label.map(f64::from);
            let t = (spread.signum() + 1.) / 2.;
            let t = if spread == 0. { 0.5 } else { t };
            let p = f64::from(crab_inference::lane::square_match_points(
                y,
                r.label[0],
                margin as i32,
            ));
            brier += (p - t).powi(2);
            anchor += (1. / (1. + (-logit).exp()) - t).powi(2);
            let odds = p.clamp(1e-7, 1. - 1e-7);
            nll -= t * odds.ln() + (1. - t) * (-odds).ln_1p();
            hits += usize::from((p > 0.5) == (t > 0.5));
            let bin = ((spread - margin) / 10. + 19.5).clamp(0., 39.);
            let peak = y[8..].iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64;
            let norm = y[8..]
                .iter()
                .map(|&v| (f64::from(v) - peak).exp())
                .sum::<f64>()
                .ln()
                + peak;
            hist_nll += norm
                - y[8..]
                    .iter()
                    .enumerate()
                    .map(|(k, &v)| (1. - (bin - k as f64).abs()).max(0.) * f64::from(v))
                    .sum::<f64>();
        }
    }
    let n = rows.len() as f64;
    Ok(
        json!({"rows":rows.len(),"brier":brier/n,"anchor_brier":anchor/n,"wdl_nll":nll/n,"spread_nll":hist_nll/n,"wins_classified":hits}),
    )
}

/// Export per-seed forecasts to compare learning across searched and static
/// games with the observations, sign convention and blend used by the trainer.
pub(super) fn domain_eval(
    searched: &Path,
    statics: &Path,
    weights: &str,
    out: &Path,
) -> Result<()> {
    let net = if weights == "initial" {
        Model::square_field(256, 8, 671122)
    } else {
        Model::load_afterfield(weights.as_ref())
    }
    .map_err(anyhow::Error::msg)?;
    let checkpoint = if weights == "initial" {
        "CRABAF02-256x8-seed671122".to_owned()
    } else {
        factual::digest(weights.as_ref())?
    };
    let mut writer = BufWriter::new(fs::File::create_new(out)?);
    for (label, dir) in [("searched", searched), ("static", statics)] {
        let m = manifest(dir, "dev")?;
        ensure!(if label == "searched" {
            m.factual_rows == m.rows
        } else {
            m.static_rows == m.rows
        });
        let hash = factual::digest(&dir.join("dev/manifest.json"))?;
        for part in &m.parts {
            let rows = read_part(dir, part, "dev")?;
            for batch in rows.chunks(BATCH) {
                let x = batch.iter().map(|r| r.obs.clone()).collect::<Vec<_>>();
                let raw = net.predict(&x).map_err(anyhow::Error::msg)?;
                for (r, y) in batch.iter().zip(raw.chunks_exact(OUTPUT)) {
                    let [anchor, margin, spread] = r.label;
                    let blend = crab_inference::lane::square_match_points(y, anchor, margin as i32);
                    let direct = 1. / (1. + (-anchor - y[3]).exp());
                    ensure!(blend.is_finite() && direct.is_finite());
                    writeln!(
                        writer,
                        "{}",
                        json!({"source":label,"source_manifest":hash,"checkpoint":checkpoint,"seed":r.seed,"id":r.id,"spread":spread,"direct":direct,"blend":blend,"margin":margin,"histogram_mp":(margin.abs()<190.).then_some(2.*blend-direct)})
                    )?;
                }
            }
        }
    }
    writer.flush()?;
    Ok(())
}

pub(super) fn train(
    base: &Path,
    teachers: &Path,
    outcomes: &Path,
    pair_dir: Option<&Path>,
    initial: Option<&Path>,
    out: &Path,
    epochs: usize,
    profile: bool,
) -> Result<()> {
    use rand::seq::SliceRandom;
    let training = manifest(outcomes, "train")?;
    let valid = manifest(outcomes, "dev")?;
    ensure!(
        epochs >= 2
            && (profile
                || (initial.is_none()
                    && training.rows >= 1_000_000
                    && training.physical_seeds >= 40000)
                || (initial.is_some()
                    && ((training.searched_rows >= 50_000 && valid.searched_rows > 0)
                        || (training.factual_rows >= 50_000
                            && training.static_rows > training.factual_rows))))
    );
    let mut dev = fit::load(&base.join("dev"), "dev")?;
    let mut fields = fit::load(&base.join("train"), "train")?;
    ensure!(fields.len() >= 50000);
    let pair_targets = pair_dir
        .map(|dir| pairs::load(&base.join("train"), &dir.join("train"), &fields))
        .transpose()?;
    let dev_targets = pair_dir
        .map(|dir| pairs::load(&base.join("dev"), &dir.join("dev"), &dev))
        .transpose()?;
    fit::attach_teacher(
        &base.join("train"),
        &teachers.join("train"),
        &mut fields,
        true,
    )?;
    fit::attach_teacher(&base.join("dev"), &teachers.join("dev"), &mut dev, true)?;
    let mut settled_dev = vec![];
    for part in &valid.parts {
        settled_dev.extend(read_part(outcomes, part, "dev")?);
    }
    if profile {
        dev.truncate(32);
    }
    let searched_start = validation_rows(&mut settled_dev, valid.searched_rows, profile)?;
    fs::create_dir(out)?;
    let mut net = if let Some(path) = initial {
        use std::io::Read;
        let mut header = [0u8; 16];
        fs::File::open(path)?.read_exact(&mut header)?;
        ensure!(
            &header[..8] == b"CRABAF02"
                && header[8..12] == 256u32.to_le_bytes()
                && header[12..16] == 8u32.to_le_bytes()
        );
        Model::load_afterfield(path)
    } else {
        Model::square_field(256, 8, 671122)
    }
    .map_err(anyhow::Error::msg)?;
    let mut optimizer = net.optimizer().map_err(anyhow::Error::msg)?;
    net.retain_allocations().map_err(anyhow::Error::msg)?;
    let mut field_order = (0..fields.len()).collect::<Vec<_>>();
    let mut part_order = (0..training.parts.len()).collect::<Vec<_>>();
    let rebalance = initial.is_some()
        && training.static_rows > training.factual_rows
        && training.searched_rows == 0;
    let mut offset = 0usize;
    let quotas = training
        .parts
        .iter()
        .map(|p| {
            let start = offset;
            offset += p.rows;
            if !rebalance {
                return (p.rows, 0);
            }
            let lo = start.saturating_sub(training.factual_rows);
            let hi = offset.saturating_sub(training.factual_rows);
            let historical = p.rows - (hi - lo);
            let static_count = (hi * training.factual_rows) / training.static_rows
                - (lo * training.factual_rows) / training.static_rows;
            (historical, static_count)
        })
        .collect::<Vec<_>>();
    let mut rng = StdRng::seed_from_u64(671122);
    let config = json!({"architecture":"CRABAF02","width":256,"blocks":8,"parameters":net.parameters(),
        "train_rows":training.rows,"historical_factual_rows":training.factual_rows,"static_factual_rows":training.static_rows,"train_physical_seeds":training.physical_seeds,"field_roots":fields.len(),"validation_roots":dev.len(),"settled_validation_rows":settled_dev.len(),"epochs":epochs,
        "batch":BATCH,"diagonal_augmentation":true,"profile":profile,"selector":"lowest EMA live blended WDL development NLL",
        "outcome_manifest":factual::digest(&outcomes.join("train/manifest.json"))?,"field_manifest":factual::digest(&base.join("train/manifest.json"))?,"teacher_manifest":factual::digest(&teachers.join("train/manifest.json"))?,
        "initial":initial.map(factual::digest).transpose()?,"equal_historical_static_sampling":rebalance,"searched_afterboards":training.searched_rows,"searched_dev_afterboards":settled_dev.len()-searched_start,
        "confirmed_d3_train":pair_dir.map(|dir|factual::digest(&dir.join("train/manifest.json"))).transpose()?,
        "confirmed_d3_dev":pair_dir.map(|dir|factual::digest(&dir.join("dev/manifest.json"))).transpose()?,
        "dev_confirmed_pairs":dev_targets.as_ref().map(|rs|rs.iter().flatten().flatten().filter(|&&g|g>0.).count()),
        "binary":factual::digest(&std::env::current_exe()?)?});
    fs::write(out.join("config.json"), serde_json::to_vec_pretty(&config)?)?;
    let mut log = fs::File::create_new(out.join("epochs.jsonl"))?;
    let mut progress_log = fs::File::create_new(out.join("progress.jsonl"))?;
    let sampler = Sampler::start(&out.join("gpu.csv"))?;
    let mut best = f64::INFINITY;
    for epoch in 0..=epochs {
        let t0 = unix_ms();
        let start = Instant::now();
        let (mut actions, mut settled, mut field_cursor) = (0, 0usize, 0usize);
        if epoch > 0 {
            part_order.shuffle(&mut rng);
            field_order.shuffle(&mut rng);
            let parts = if profile {
                &part_order[..2.min(part_order.len())]
            } else {
                &part_order
            };
            let field_limit = if profile {
                64.min(fields.len())
            } else {
                fields.len()
            };
            let total = parts
                .iter()
                .map(|&i| quotas[i].0 + quotas[i].1)
                .sum::<usize>();
            for (part_index, &i) in parts.iter().enumerate() {
                let mut rows = read_part(outcomes, &training.parts[i], "train")?;
                if rebalance {
                    let (history, statics) = quotas[i];
                    rows[history..].shuffle(&mut rng);
                    rows.truncate(history + statics);
                }
                rows.shuffle(&mut rng);
                for batch in rows.chunks(BATCH) {
                    let progress =
                        ((epoch - 1) as f32 + settled as f32 / total as f32) / epochs as f32;
                    let step = (actions + settled) / BATCH;
                    let ramp = if epoch == 1 {
                        ((step + 1) as f32 / 500.).min(1.)
                    } else {
                        1.
                    };
                    let lr = 0.00008
                        * ramp
                        * (0.1 + 0.45 * (1. + (progress * std::f32::consts::PI).cos()));
                    let mut x = Vec::with_capacity(batch.len());
                    let mut y = Vec::with_capacity(batch.len());
                    let mut space = Vec::with_capacity(batch.len());
                    for r in batch {
                        let tr = rng.gen_bool(0.5);
                        x.push(if tr {
                            r.obs.transposed()
                        } else {
                            r.obs.clone()
                        });
                        y.push(r.label);
                        space.push(maps(&r.next, tr));
                    }
                    net.train_settled_field(&mut optimizer, &x, &y, &space, lr)
                        .map_err(anyhow::Error::msg)?;
                    settled += batch.len();
                    // Complete groups remain contiguous. Each epoch visits every
                    // training field and underlying factual example exactly once.
                    while field_cursor < field_limit && field_cursor * total < settled * field_limit
                    {
                        x.clear();
                        let mut labels = vec![];
                        let mut heat = vec![];
                        let mut gaps = vec![];
                        for &j in &field_order
                            [field_cursor..field_limit.min(field_cursor + BATCH / FIELD)]
                        {
                            let tr = rng.gen_bool(0.5);
                            let group = &fields[j].rows;
                            if let Some(targets) = &pair_targets {
                                gaps.extend_from_slice(&targets[j]);
                            }
                            let end = (x.len() + group.len()) as f32;
                            for row in group {
                                x.push(if tr {
                                    row.obs.transposed()
                                } else {
                                    row.obs.clone()
                                });
                                let mut target = row.label;
                                target[0] = end;
                                labels.push(target);
                                heat.push(if tr {
                                    std::array::from_fn(|q| row.heat[q % 15 * 15 + q / 15])
                                } else {
                                    row.heat
                                });
                            }
                        }
                        net.train_afterfield_pairs(&mut optimizer, &x, &labels, &heat, &gaps, lr)
                            .map_err(anyhow::Error::msg)?;
                        actions += x.len();
                        field_cursor = (field_cursor + BATCH / FIELD).min(field_limit);
                    }
                }
                if part_index % 32 == 0 {
                    writeln!(
                        progress_log,
                        "{}",
                        json!({"epoch":epoch,"completed_parts":part_index+1,"parts":parts.len(),"settled":settled,"field_actions":actions,"seconds":start.elapsed().as_secs_f64()})
                    )?;
                }
            }
            ensure!(field_cursor == field_limit && settled == total);
            net.synchronize().map_err(anyhow::Error::msg)?;
        }
        let seconds = start.elapsed().as_secs_f64();
        let (gpu, mem, n) = sampler.window(t0, unix_ms());
        net.exchange_ema(&mut optimizer)
            .map_err(anyhow::Error::msg)?;
        let field = fit::grade(&net, &dev)?;
        let factual = settled_grade(&net, &settled_dev)?;
        let searched = if searched_start == settled_dev.len() {
            None
        } else {
            Some(settled_grade(&net, &settled_dev[searched_start..])?)
        };
        net.exchange_ema(&mut optimizer)
            .map_err(anyhow::Error::msg)?;
        let line = json!({"epoch":epoch,"field_roots":field_cursor,"field_afterboards":actions,"factual_afterboards":settled,
            "seconds":seconds,"examples_s":(actions+settled) as f64/seconds,"gpu":gpu,"gpu_samples":n,"peak_mib":mem,"field":field,"factual":factual,"searched_outcomes":searched});
        writeln!(log, "{line}")?;
        println!("{line}");
        let loss = factual["wdl_nll"].as_f64().context("invalid WDL loss")?;
        if (epoch > 0 || initial.is_some()) && loss < best {
            net.save(&out.join("best.bin"), Some(&optimizer))
                .map_err(anyhow::Error::msg)?;
            best = loss;
        }
        if epoch > 0 && epoch < epochs && out.join("PAUSE").exists() {
            // A decision gate compares completed EMAs even if its selector's
            // absolute outcome loss chose an earlier checkpoint.
            net.save(&out.join(format!("epoch-{epoch}.bin")), Some(&optimizer))
                .map_err(anyhow::Error::msg)?;
            net.trim_allocations().map_err(anyhow::Error::msg)?;
            fs::write(out.join("paused-epoch"), epoch.to_string())?;
            while out.join("PAUSE").exists() {
                std::thread::sleep(std::time::Duration::from_secs(1));
            }
            fs::remove_file(out.join("paused-epoch"))?;
        }
    }
    Ok(())
}

pub(super) fn audit(kwg: &Path, source: &Path) -> Result<()> {
    ensure!(factual::digest(kwg)? == factual::GRAPH);
    let lex = Kwg::from_bytes(&fs::read(kwg)?).map_err(anyhow::Error::msg)?;
    let roots = fit::load(source, "dev")?;
    for r in roots.iter().step_by(7) {
        for row in &r.rows {
            let mut original = vec![];
            row.obs.pack(&mut original);
            let words = original
                .chunks_exact(12)
                .take(225)
                .map(|a| u32::from_le_bytes(a[..4].try_into().unwrap()))
                .collect::<Vec<_>>();
            let child = std::array::from_fn(|q| (words[q % 15 * 15 + q / 15] & 255) as u8);
            let parent = std::array::from_fn(|q| {
                if words[q % 15 * 15 + q / 15] & 256 == 0 {
                    child[q]
                } else {
                    0
                }
            });
            let expected = afterboard::cells(&lex, &child, &parent);
            let transpose = row.obs.transposed();
            let mut actual = vec![];
            transpose.pack(&mut actual);
            ensure!(
                actual[..2700]
                    .chunks_exact(4)
                    .zip(expected.as_flattened())
                    .all(|(a, &v)| a == v.to_le_bytes()),
                "transpose differs from lexical regeneration"
            );
            actual.clear();
            transpose.transposed().pack(&mut actual);
            ensure!(actual == original);
        }
    }
    let rows = roots
        .iter()
        .flat_map(|r| r.rows.iter().map(|r| r.obs.clone()))
        .take(129)
        .collect::<Vec<_>>();
    let mut net = Model::square_field(32, 2, 94).map_err(anyhow::Error::msg)?;
    net.audit(&rows[..1]).map_err(anyhow::Error::msg)?;
    net.audit_afterfield_loss().map_err(anyhow::Error::msg)?;
    net.audit_replicated_pairs().map_err(anyhow::Error::msg)?;
    net.audit_confirmed_field().map_err(anyhow::Error::msg)?;
    net.audit_square_field(&rows[0])
        .map_err(anyhow::Error::msg)?;
    net.set_spread_footprint_weight(0.5)
        .map_err(anyhow::Error::msg)?;
    net.audit_square_field(&rows[0])
        .map_err(anyhow::Error::msg)?;
    net.audit_confirmed_field().map_err(anyhow::Error::msg)?;
    net.set_spread_footprint_weight(1.)
        .map_err(anyhow::Error::msg)?;
    let temp = tempfile::tempdir()?;
    let path = temp.path().join("square.bin");
    let mut opt = net.optimizer().map_err(anyhow::Error::msg)?;
    for r in rows.iter().take(2) {
        net.train_settled_field(
            &mut opt,
            std::slice::from_ref(r),
            &[[0.1, 21., 18.]],
            &[[255; 900]],
            0.001,
        )
        .map_err(anyhow::Error::msg)?;
    }
    let raw = net.predict(&rows[..2]).map_err(anyhow::Error::msg)?;
    net.save(&path, Some(&opt)).map_err(anyhow::Error::msg)?;
    net.exchange_ema(&mut opt).map_err(anyhow::Error::msg)?;
    let ema = net.predict(&rows[..2]).map_err(anyhow::Error::msg)?;
    ensure!(ema != raw, "EMA equals instantaneous fit after two updates");
    let mut frozen =
        crab_inference::lane::SearchedScorer::load_afterfield(&path).map_err(anyhow::Error::msg)?;
    let mut eager = vec![];
    for batch in rows.chunks(32) {
        eager.extend(net.predict(batch).map_err(anyhow::Error::msg)?);
    }
    let mut graph = vec![];
    frozen
        .predict(&rows, &mut graph)
        .map_err(anyhow::Error::msg)?;
    let diff = eager
        .iter()
        .zip(&graph)
        .map(|(a, b)| (a - b).abs())
        .fold(0., f32::max);
    ensure!(graph.len() == eager.len() && graph.iter().all(|v| v.is_finite()) && diff < 0.0001);
    net.exchange_ema(&mut opt).map_err(anyhow::Error::msg)?;
    ensure!(
        raw == net.predict(&rows[..2]).map_err(anyhow::Error::msg)?,
        "EMA restore changed weights"
    );
    let train_file = temp.path().join("train.bin");
    let moments = temp.path().join("moments.bin");
    net.save(&train_file, None).map_err(anyhow::Error::msg)?;
    net.save_moments(&opt, &moments)
        .map_err(anyhow::Error::msg)?;
    let mut resumed = Model::load_afterfield(&train_file).map_err(anyhow::Error::msg)?;
    let mut resumed_opt = resumed
        .restore_optimizer(&moments, &path, 2)
        .map_err(anyhow::Error::msg)?;
    let restored = temp.path().join("restored.bin");
    resumed
        .save_moments(&resumed_opt, &restored)
        .map_err(anyhow::Error::msg)?;
    ensure!(factual::digest(&moments)? == factual::digest(&restored)?);
    for (original, ema) in [(&train_file, None), (&path, Some(&resumed_opt))] {
        resumed.save(&restored, ema).map_err(anyhow::Error::msg)?;
        ensure!(factual::digest(original)? == factual::digest(&restored)?);
    }
    for (m, o) in [(&mut net, &mut opt), (&mut resumed, &mut resumed_opt)] {
        m.train_settled_field(o, &rows[2..3], &[[0.1, 21., 18.]], &[[255; 900]], 0.001)
            .map_err(anyhow::Error::msg)?;
    }
    let expected = net.predict(&rows[..2]).map_err(anyhow::Error::msg)?;
    let actual = resumed.predict(&rows[..2]).map_err(anyhow::Error::msg)?;
    ensure!(
        expected
            .iter()
            .zip(actual)
            .all(|(a, b)| (a - b).abs() < 1e-4),
        "resumed optimizer changed next update"
    );
    println!("full_square_capture_max_abs={diff} rows={}", rows.len());
    Ok(())
}
