use super::*;
use crab_inference::{
    fixture::Rng,
    lane::{OUTPUT, Observation, decode, settled_mp},
};
use serde_json::json;
use std::{
    io::{BufRead, BufReader, Write},
    process::{Child, Command, Stdio},
    sync::{Arc, Mutex},
    time::{SystemTime, UNIX_EPOCH},
};
type Example = (Observation, i32);
type Pair = [Example; 2];

pub(super) fn now() -> u128 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_millis()
}
pub(super) struct Telemetry {
    child: Child,
    samples: Arc<Mutex<Vec<(u128, f64)>>>,
}
impl Drop for Telemetry {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}
impl Telemetry {
    pub(super) fn start(dir: &Path) -> Res<Self> {
        let mut cmd = Command::new("nvidia-smi");
        cmd.args([
            "-i",
            "0",
            "--query-gpu=timestamp,utilization.gpu,power.draw,memory.used",
            "--format=csv,noheader,nounits",
            "-lms",
            "500",
        ]);
        #[cfg(windows)]
        {
            use std::os::windows::process::CommandExt;
            cmd.creation_flags(0x08000000);
        }
        let mut child = cmd.stdout(Stdio::piped()).spawn()?;
        let pipe = child.stdout.take().unwrap();
        let samples = Arc::new(Mutex::new(Vec::new()));
        let writer = Arc::clone(&samples);
        let mut file = fs::File::create(dir.join("gpu.csv"))?;
        writeln!(file, "utc_ms,nvidia_local_time,util_percent,watts,used_mib")?;
        std::thread::spawn(move || {
            for line in BufReader::new(pipe).lines().map_while(Result::ok) {
                let t = now();
                if let Some(v) = line
                    .split(',')
                    .nth(1)
                    .and_then(|v| v.trim().parse::<f64>().ok())
                {
                    if writeln!(file, "{t},{line}").is_err() {
                        break;
                    }
                    writer.lock().unwrap().push((t, v));
                }
            }
        });
        Ok(Self { child, samples })
    }
    pub(super) fn mean(&self, start: u128, end: u128) -> Res<f64> {
        let lock = self.samples.lock().unwrap();
        let s: Vec<_> = lock
            .iter()
            .filter(|(t, _)| *t >= start && *t <= end)
            .collect();
        if s.is_empty()
            || s[0].0 - start > 2000
            || end - s.last().unwrap().0 > 2000
            || s.windows(2).any(|w| w[1].0 - w[0].0 > 2000)
        {
            return Err("incomplete GPU telemetry".into());
        }
        Ok(s.iter().map(|x| x.1).sum::<f64>() / s.len() as f64)
    }
}
pub(super) fn fold(seed: u64) -> u64 {
    let mut r = Rng::new(seed ^ 0x5721643);
    r.next() % 20
}
fn metrics(model: Option<&Model>, pairs: &[Pair]) -> Res<[f64; 5]> {
    let mut sum = [0.; 5];
    for group in pairs.chunks(32) {
        let obs: Vec<_> = group.iter().flatten().map(|(o, _)| o.clone()).collect();
        let y = if let Some(m) = model {
            m.predict(&obs)?
        } else {
            vec![0.; obs.len() * OUTPUT]
        };
        let mut err = [0.; 2];
        let mut se = [0.; 2];
        for (i, ((o, s), z)) in group
            .iter()
            .flatten()
            .zip(y.chunks_exact(OUTPUT))
            .enumerate()
        {
            let pred = decode(o, z);
            let p = f64::from(pred.expected_mp).clamp(1e-7, 1. - 1e-7);
            let t = f64::from(settled_mp(*s));
            let e = p - t;
            let d = f64::from(pred.spread) - f64::from(*s);
            sum[0] -= t * p.ln() + (1. - t) * (-p).ln_1p();
            sum[1] += e * e;
            sum[2] += d * d;
            err[i % 2] = e;
            se[i % 2] = d;
            if i % 2 == 1 {
                sum[3] += (err[0] - err[1]).powi(2);
                sum[4] += (se[0] - se[1]).powi(2);
            }
        }
    }
    for (i, x) in sum.iter_mut().enumerate() {
        *x /= pairs.len() as f64 * if i < 3 { 2. } else { 1. };
    }
    Ok(sum)
}
fn score(m: [f64; 5]) -> f64 {
    m[0] + m[3] + 0.1 * (m[2] + m[4]) / 1024.
}
pub(super) fn pack(base: &Path, kwg: &Kwg, klv: &Klv, path: &Path) -> Res<()> {
    let mut tmp = tempfile::NamedTempFile::new_in(path.parent().ok_or("pack path")?)?;
    let mut out = std::io::BufWriter::new(tmp.as_file_mut());
    out.write_all(b"CRABPAIR")?;
    let mut buf = Vec::new();
    let mut append = |seed: u64, pair: Pair| -> Res<()> {
        buf.clear();
        buf.extend(seed.to_le_bytes());
        for (o, s) in pair {
            o.pack(&mut buf);
            buf.extend(s.to_le_bytes());
        }
        out.write_all(&buf)?;
        Ok(())
    };
    let began = Instant::now();
    for (_, (seed, rows)) in integrated_data::corpus(base)? {
        let [a, b] = rows.map(|(r, s)| SampledLeaf::encode(kwg, &r).map(|x| (x.0, s)));
        append(seed, [a?, b?])?;
    }
    for (seed, pair) in integrated_data::root_pairs(base, kwg, klv)? {
        append(seed, pair)?
    }
    out.flush()?;
    drop(out);
    tmp.persist_noclobber(path)?;
    let digest = crab_arena::factual::digest(path)?;
    fs::write(path.with_extension("sha256"), &digest)?;
    println!(
        "packed 76513 cutoff and 55551 root pairs sha256 {digest} in {:.2}s",
        began.elapsed().as_secs_f64()
    );
    Ok(())
}
pub(super) fn run(path: &Path, dir: &Path, continuations: Option<&Path>, arm: &str) -> Res<()> {
    fs::create_dir(dir)?;
    let mut trace = fs::File::create(dir.join("epochs.jsonl"))?;
    let raw = unsafe { memmap2::Mmap::map(&fs::File::open(path)?)? };
    let digest = data::hash(&raw);
    if digest != "53ce5b58f5bfe89686c53e9f51bcd798f8364e6e9a797b71017e56ca1093ac11"
        || digest != fs::read_to_string(path.with_extension("sha256"))?
        || !raw.starts_with(b"CRABPAIR")
    {
        return Err("invalid packed corpus".into());
    }
    let width = Observation::PACKED + 4;
    let mut train = Vec::new();
    let mut val = Vec::new();
    let mut confirm = Vec::new();
    let mut cutoff_counts = [0; 3];
    if raw.len() != 8 + (76513 + 55551) * (8 + 2 * width) {
        return Err("packed corpus size".into());
    }
    for (i, row) in raw[8..].chunks_exact(8 + 2 * width).enumerate() {
        if i == 76513 {
            cutoff_counts = [train.len(), val.len(), confirm.len()]
        }
        let seed = u64::from_le_bytes(row[..8].try_into()?);
        let mut pair = row[8..].chunks_exact(width).map(|b| -> Res<_> {
            Ok((
                Observation::unpack(&b[..width - 4])?,
                i32::from_le_bytes(b[width - 4..].try_into()?),
            ))
        });
        match fold(seed) {
            0 => &mut val,
            1 => &mut confirm,
            _ => &mut train,
        }
        .push([pair.next().unwrap()?, pair.next().unwrap()?]);
    }
    assert_eq!(cutoff_counts, [68908, 3812, 3793]);
    assert_eq!(
        [train.len(), val.len(), confirm.len()],
        [119033, 6613, 6418]
    );
    drop(raw);
    println!(
        "authenticated {digest} paired observations train {} validation {} confirmation {}",
        train.len(),
        val.len(),
        confirm.len()
    );
    let build = match arm {
        "patch-query-fit" => Model::patch_query,
        "patch-fit" => Model::patch,
        _ => Model::integrated,
    };
    let patch = matches!(arm, "patch-query-fit" | "patch-fit");
    let mut audit = build(64, 2, 771931)?;
    audit.audit_pair_loss(&train[0])?;
    audit.audit_pair_loss(train.last().unwrap())?;
    audit.audit(std::slice::from_ref(&train[0][0].0))?;
    drop(audit);
    let mut model = if patch {
        build(192, 4, 771931)?
    } else {
        build(128, 4, 771931)?
    };
    println!("training {} parameters", model.parameters());
    model.retain_allocations()?;
    let mut opt = model.optimizer()?;
    let typed_metrics = |model: Option<&Model>, all: &[Pair], split: usize| -> Res<[[f64; 5]; 3]> {
        let leaf = metrics(model, &all[..split])?;
        let root = metrics(model, &all[split..])?;
        let pooled = std::array::from_fn(|i| {
            (leaf[i] * split as f64 + root[i] * (all.len() - split) as f64) / all.len() as f64
        });
        Ok([pooled, leaf, root])
    };
    let native = typed_metrics(None, &val, cutoff_counts[1])?;
    let initial = typed_metrics(Some(&model), &val, cutoff_counts[1])?;
    let passes = |x: [[f64; 5]; 3], refx: [[f64; 5]; 3]| {
        x[0][0] + 0.002 < refx[0][0]
            && x[0][3] < 0.995 * refx[0][3]
            && x[1][0] < refx[1][0]
            && x[1][3] < refx[1][3]
    };
    writeln!(
        trace,
        "{}",
        json!({"epoch":0,"native":native,"initial":initial,"metric_order":["mp_logloss","mp_brier","spread_mse","mp_gap_mse","spread_gap_mse"]})
    )?;
    let exe = crab_arena::factual::digest(&std::env::current_exe()?)?;
    writeln!(
        trace,
        "{}",
        json!({"binary_sha256":exe,"pack_sha256":digest,"train_pairs":train.len(),"dev_pairs":val.len(),"confirmation_pairs":confirm.len(),"cutoff_counts":cutoff_counts,"initialization_seed":771931,"shuffle_seed":4321987,"metric_groups":["combined","cutoff","root"]})
    )?;
    let telemetry = Telemetry::start(dir)?;
    let mut best = score(initial[0]);
    let mut best_epoch = 0;
    let mut rng = Rng::new(4321987);
    let train_count = train.len();
    let mut corpus = model.upload_pairs(&train)?;
    if let Some(path) = continuations {
        let bytes = fs::read(path)?;
        let digest = data::hash(&bytes);
        let draws = match digest.as_str() {
            "1c9a7db2f9053f903196d03084404f70127397ae30c734398b25a02b825abbd8" => 4,
            "ea79904a32632de74f53fdfe9f430109887389d659fda45bf9c60c2e517d8bf2" => 16,
            _ => return Err("unrecognized training continuation release".into()),
        };
        if bytes.len() != train.len() * 2 * draws * 4 {
            return Err("continuation release does not match training split".into());
        }
        let scores = bytes
            .chunks_exact(4)
            .map(|x| i32::from_le_bytes(x.try_into().unwrap()))
            .collect::<Vec<_>>();
        model.set_continuations(&mut corpus, &scores)?;
        writeln!(
            trace,
            "{}",
            json!({"training_continuations_sha256":digest,"completed_outcomes_per_row":1 + draws})
        )?;
    }
    drop(train);
    let mut ids: Vec<_> = (0..train_count as u32).collect();
    let mut high_epochs = 0;
    for epoch in 1..=32 {
        let start = now();
        for i in (1..ids.len()).rev() {
            ids.swap(i, rng.next() as usize % (i + 1));
        }
        for (step, batch) in ids.chunks(32).enumerate() {
            let lr = 0.0005 / (1. + (epoch - 1) as f32 * 0.12);
            model.fit_pairs(&mut opt, &mut corpus, batch, lr)?;
            if (step + 1) % 256 == 0 {
                model.synchronize()?;
                println!(
                    "epoch {epoch} step {}/{} wall {:.1}s",
                    step + 1,
                    ids.len().div_ceil(32),
                    (now() - start) as f64 / 1000.
                );
            }
        }
        let (loss, norm) = model.epoch_stats(&mut corpus)?;
        let valid = typed_metrics(Some(&model), &val, cutoff_counts[1])?;
        let improved = score(valid[0]) + 0.0005 < best;
        if improved {
            let tmp = tempfile::NamedTempFile::new_in(dir)?;
            model.save(tmp.path(), None)?;
            tmp.persist_noclobber(dir.join(format!("epoch-{epoch}.bin")))?;
            best = score(valid[0]);
            best_epoch = epoch;
        }
        let end = now();
        let util = telemetry.mean(start, end)?;
        let seconds = (end - start) as f64 / 1000.;
        let record = json!({"epoch":epoch,"start_ms":start,"end_ms":end,"seconds":seconds,"examples_per_second":(train_count*2) as f64/seconds,"mean_gpu_util":util,"mean_grad_norm":norm,"loss":loss,"validation":valid,"best_epoch":best_epoch});
        println!("{record}");
        writeln!(trace, "{record}")?;
        trace.flush()?;
        high_epochs = if util > 80. { high_epochs + 1 } else { 0 };
        if epoch >= 4 && epoch - best_epoch >= 3 {
            if best_epoch == 0 {
                return Err("validation did not improve".into());
            }
            let selected = Model::load(&dir.join(format!("epoch-{best_epoch}.bin")))?;
            let v = typed_metrics(Some(&selected), &val, cutoff_counts[1])?;
            let legacy_gate = passes(v, initial) && passes(v, native);
            writeln!(
                trace,
                "{}",
                json!({"epoch_selected":best_epoch,"single_settlement_gate":legacy_gate})
            )?;
            if patch {
                if high_epochs < 2 {
                    return Err("training utilization below 80 percent".into());
                }
                println!(
                    "Selected epoch {best_epoch}; grade the independent repeated-decision panel"
                );
                return Ok(());
            }
            if high_epochs < 2 || !legacy_gate {
                return Err("development gates missed; inspect epochs before confirmation".into());
            }
            let reference = typed_metrics(None, &confirm, cutoff_counts[2])?;
            let result = typed_metrics(Some(&selected), &confirm, cutoff_counts[2])?;
            writeln!(
                trace,
                "{}",
                json!({"confirmation":result,"native":reference,"epoch_selected":best_epoch})
            )?;
            if !passes(result, reference) {
                return Err("independent confirmation gate missed".into());
            }
            return Ok(());
        }
    }
    Err("patience criterion not reached".into())
}

pub(super) fn graph_audit(path: &Path, checkpoint: &Path) -> Res<()> {
    use crab_inference::lane::Frozen;
    let model = Model::load_integrated(checkpoint)?;
    let frozen = Frozen::new(Model::load_integrated(checkpoint)?)?;
    let raw = unsafe { memmap2::Mmap::map(&fs::File::open(path)?)? };
    if data::hash(&raw) != "53ce5b58f5bfe89686c53e9f51bcd798f8364e6e9a797b71017e56ca1093ac11" {
        return Err("unrecognized corpus".into());
    }
    let width = Observation::PACKED + 4;
    let mut rows = Vec::new();
    let stride = 8 + 2 * width;
    let (cutoff, root) = raw[8..].split_at(76513 * stride);
    let samples = |bytes: &[u8]| -> Res<Vec<Observation>> {
        bytes
            .chunks_exact(stride)
            .filter(|r| fold(u64::from_le_bytes(r[..8].try_into().unwrap())) >= 2)
            .take(64)
            .map(|r| Ok(Observation::unpack(&r[8..8 + Observation::PACKED])?))
            .collect()
    };
    for (leaf, after) in samples(cutoff)?.into_iter().zip(samples(root)?) {
        rows.extend([leaf, after]);
    }
    if rows.len() != 128 {
        return Err("incomplete graph audit sample".into());
    }
    let shift = model.audit_score_translation(&rows)?;
    println!("score translation max absolute raw location/scale head change {shift}");
    if shift > 5e-4 {
        return Err("score shift changed distribution head".into());
    }
    let mut reference = Vec::new();
    for group in rows.chunks(64) {
        let out = model.predict(group)?;
        reference.extend(
            group
                .iter()
                .zip(out.chunks_exact(OUTPUT))
                .map(|(o, z)| decode(o, z).expected_mp),
        );
    }
    let mut actual = Vec::with_capacity(128);
    let mut max = 0f32;
    for batch in [1, 32, 33, 128, 17, 64] {
        rows[..batch].reverse();
        reference[..batch].reverse();
        frozen.mp(&rows[..batch], &mut actual)?;
        if actual.len() != batch {
            return Err("incomplete graph output".into());
        }
        for (a, b) in actual.drain(..).zip(&reference) {
            if !a.is_finite() || !b.is_finite() {
                return Err("non-finite graph comparison".into());
            }
            max = max.max((a - b).abs());
        }
    }
    println!("graph vs eager NWL23 batch and permutation max absolute MP difference {max}");
    if max > 1e-4 {
        return Err("graph differs from eager predictions".into());
    }
    // Pre-encoded scorer cost. The arena separately charges move generation,
    // rollout encoding, admission and waiting on real turns.
    for batch in [4, 16, 32, 64, 128] {
        let start = std::time::Instant::now();
        for _ in 0..128 {
            actual.clear();
            frozen.mp(&rows[..batch], &mut actual)?;
            std::hint::black_box(&actual);
        }
        println!(
            "preencoded_graph batch={batch} rows_per_second={:.0}",
            (128 * batch) as f64 / start.elapsed().as_secs_f64()
        );
    }
    Ok(())
}
