use super::*;

pub(super) struct Row {
    pub(super) obs: Observation,
    pub(super) equity: f32,
    pub(super) margin: i32,
    pub(super) halves: [f32; 2],
    pub(super) heat: [u8; 225],
    // End of group is filled in when assembling a training batch.
    pub(super) label: [f32; 12],
}
pub(super) struct Root {
    pub(super) seed: u64,
    pub(super) identity: [u8; 32],
    pub(super) rows: Vec<Row>,
}

pub(super) fn load(dir: &Path, split: &str) -> Result<Vec<Root>> {
    load_prefix(dir, split, None)
}

pub(super) fn load_prefix(dir: &Path, split: &str, limit: Option<usize>) -> Result<Vec<Root>> {
    let manifest: serde_json::Value =
        serde_json::from_slice(&fs::read(dir.join("manifest.json"))?)?;
    ensure!(
        manifest["schema"] == "afterfield-v1"
            && manifest["split"] == split
            && manifest["draws"] == DRAWS
    );
    let mut roots = vec![];
    let mut seen = HashSet::new();
    for (index, part) in manifest["parts"]
        .as_array()
        .context("parts")?
        .iter()
        .enumerate()
    {
        let path = dir.join(format!("part-{index:04}.bin"));
        ensure!(part["sha256"] == factual::digest(&path)?);
        let raw = fs::read(path)?;
        let mut bytes = raw.as_slice();
        let before = roots.len();
        while !bytes.is_empty() {
            ensure!(bytes.len() >= 41);
            let seed = u64::from_le_bytes(bytes[..8].try_into()?);
            ensure!(if split == "train" {
                seed % 10 < 8
            } else {
                seed % 10 == 8
            });
            let id: [u8; 32] = bytes[8..40].try_into()?;
            ensure!(seen.insert(id));
            let n = usize::from(bytes[40]);
            bytes = &bytes[41..];
            ensure!((2..=FIELD).contains(&n));
            let mut rows = Vec::with_capacity(n);
            for j in 0..n {
                ensure!(bytes.len() >= Observation::PACKED + 245);
                let obs = Observation::unpack(&bytes[..Observation::PACKED])
                    .map_err(anyhow::Error::msg)?;
                // Packed observations store 675 cell words followed by public context.
                let get = |s: &[u8], k: usize| {
                    f32::from_le_bytes(s[4 * k..4 * k + 4].try_into().unwrap())
                };
                let ctx = &bytes[675 * 4..];
                let score = get(ctx, 85) * 64.;
                let margin = ((get(ctx, 83) - get(ctx, 84)) * 400.).round() - score;
                let bag = (get(ctx, 81) * 86.).round() as usize;
                let after_bag = bag.saturating_sub(get(ctx, 91) as usize);
                bytes = &bytes[Observation::PACKED..];
                let [eq, a, b, reply, term] = std::array::from_fn(|k| get(bytes, k));
                let [bias, slope] = match_expectation::coefficients(after_bag, 1);
                let anchor = bias as f32 + slope as f32 * (margin + eq) / 50.;
                let heat: [u8; 225] = bytes[20..245].try_into()?;
                ensure!(
                    (0.0..=1.).contains(&a)
                        && (0.0..=1.).contains(&b)
                        && ((j < 2 && (0.0..=1.).contains(&term)) || (j >= 2 && term == -1.))
                        && heat.iter().all(|&v| usize::from(v) <= DRAWS)
                );
                rows.push(Row {
                    obs,
                    equity: eq,
                    margin: (margin + score) as i32,
                    halves: [a, b],
                    heat,
                    label: [
                        0.,
                        eq / 5.,
                        anchor,
                        (a + b) * 0.5,
                        reply,
                        term,
                        if j == 0 { 1. } else { 0. },
                        -1.,
                        0.,
                        0.,
                        0.,
                        -1.,
                    ],
                });
                bytes = &bytes[245..];
            }
            roots.push(Root {
                seed,
                identity: id,
                rows,
            });
        }
        ensure!(part["roots"] == roots.len() - before);
        if let Some(n) = limit
            && roots.len() >= n
        {
            ensure!(
                manifest["roots"]
                    .as_u64()
                    .is_some_and(|total| total >= roots.len() as u64)
            );
            roots.truncate(n);
            return Ok(roots);
        }
    }
    ensure!(limit.is_none() && manifest["roots"] == roots.len());
    Ok(roots)
}

fn sig(z: f32) -> f32 {
    1. / (1. + (-z).exp())
}
/// Export unselected forecasts too, so menu selection and calibration can be
/// graded independently on the same held-out physical positions.
pub(super) fn predictions(
    source: &Path,
    model: &Path,
    out: &Path,
    parent_masks: Option<&Path>,
) -> Result<()> {
    use std::io::Read;
    let mut header = [0; 8];
    fs::File::open(model)?.read_exact(&mut header)?;
    let full_square = &header == b"CRABAF02";
    let lex = parent_masks
        .map(|path| -> Result<Kwg> {
            ensure!(full_square && factual::digest(path)? == factual::GRAPH);
            Kwg::from_bytes(&fs::read(path)?).map_err(anyhow::Error::msg)
        })
        .transpose()?;
    let dev = load(source, "dev")?;
    let mut net =
        crab_inference::lane::SearchedScorer::load_afterfield(model).map_err(anyhow::Error::msg)?;
    let mut file = BufWriter::new(fs::File::create_new(out)?);
    let mut raw = Vec::new();
    for group in dev.chunks(8) {
        let mut changed = Vec::new();
        let inputs = group
            .iter()
            .flat_map(|r| &r.rows)
            .map(|a| match &lex {
                Some(lex) => {
                    let (observation, n) = a.obs.with_parent_permissions(lex);
                    changed.push(n);
                    observation
                }
                None => a.obs.clone(),
            })
            .collect::<Vec<_>>();
        raw.clear();
        net.predict(&inputs, &mut raw).map_err(anyhow::Error::msg)?;
        ensure!(raw.len() == inputs.len() * OUTPUT && raw.iter().all(|v| v.is_finite()));
        let mut logits = raw.chunks_exact(OUTPUT);
        let mut changed = changed.as_slice();
        for r in group {
            let mut blended = Vec::new();
            let heads = r
                .rows
                .iter()
                .map(|a| {
                    let y = logits.next().unwrap();
                    let anchor = a.label[2];
                    if full_square {
                        blended.push(crab_inference::lane::square_match_points(
                            y, anchor, a.margin,
                        ));
                    }
                    [
                        a.label[1] + y[0],
                        sig(anchor + y[1]),
                        sig(anchor + y[3]),
                        sig(anchor + y[4]),
                    ]
                })
                .collect::<Vec<_>>();
            let mut row = json!({"seed":r.seed,"identity":r.identity,"heads":heads});
            if lex.is_some() {
                let (counts, rest) = changed.split_at(r.rows.len());
                row["changed_empty_permissions"] = json!(counts);
                changed = rest;
            }
            if full_square {
                row["blended"] = json!(blended);
                row["equities"] = json!(r.rows.iter().map(|a| a.equity).collect::<Vec<_>>());
            }
            writeln!(file, "{}", row)?;
        }
    }
    file.flush()?;
    Ok(())
}
pub(super) fn grade(net: &Model, dev: &[Root]) -> Result<serde_json::Value> {
    let mut nll = 0.;
    let mut teacher_error = 0.;
    let mut teacher_count = 0;
    let mut teacher_rank_kl = 0.;
    let mut teacher_agreements = 0;
    let mut teacher_roots = 0;
    let mut hit = 0;
    let mut brier = 0.;
    let mut bias = 0.;
    let mut error = 0.;
    let mut actions = 0;
    let (mut proposed_count, mut proposed_error, mut proposed_gain) = (0usize, 0., 0.);
    let mut search_delta = BTreeMap::<u64, (f64, usize)>::new();
    for group in dev.chunks(4) {
        let x = group
            .iter()
            .flat_map(|r| r.rows.iter().map(|r| r.obs.clone()))
            .collect::<Vec<_>>();
        let raw = net.predict(&x).map_err(anyhow::Error::msg)?;
        ensure!(raw.iter().all(|v| v.is_finite()));
        let mut raw = raw.chunks_exact(OUTPUT);
        for r in group {
            let mut ranks = vec![];
            let mut terms = vec![];
            let mut forecast = vec![];
            let mut teacher_logits = vec![];
            let mut student_logits = vec![];
            for row in &r.rows {
                let y = raw.next().unwrap();
                let [_, prior, anchor, d3, _, term, _, teacher, _, _, _, _] = row.label;
                ranks.push(f64::from(prior + y[0]));
                if teacher >= 0. {
                    teacher_count += 1;
                    teacher_error += f64::from(sig(anchor + y[4]) - teacher).powi(2);
                    let p = f64::from(teacher.clamp(0.0025, 0.9975));
                    teacher_logits.push((p / (1. - p)).ln() / 0.18);
                    student_logits.push(f64::from(anchor + y[4]) / 0.18);
                }
                let p = sig(anchor + y[1]);
                forecast.push(p);
                error += f64::from(p - d3).powi(2);
                actions += 1;
                if term >= 0. {
                    let t = f64::from(sig(anchor + y[3]));
                    terms.push(t);
                    brier += f64::from(term) * (1. - t).powi(2) + (1. - f64::from(term)) * t * t;
                }
            }
            if !teacher_logits.is_empty() {
                let normalize = |xs: &mut [f64]| {
                    let peak = xs.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                    let log_sum = peak + xs.iter().map(|x| (x - peak).exp()).sum::<f64>().ln();
                    for x in xs {
                        *x -= log_sum;
                    }
                };
                normalize(&mut teacher_logits);
                normalize(&mut student_logits);
                teacher_rank_kl += teacher_logits
                    .iter()
                    .zip(&student_logits)
                    .map(|(t, s)| t.exp() * (t - s))
                    .sum::<f64>();
                let leader = |xs: &[f64]| {
                    (0..xs.len())
                        .max_by(|&a, &b| xs[a].total_cmp(&xs[b]).then(b.cmp(&a)))
                        .unwrap()
                };
                teacher_agreements +=
                    usize::from(leader(&teacher_logits) == leader(&student_logits));
                teacher_roots += 1;
            }
            let best = (0..ranks.len())
                .max_by(|&a, &b| ranks[a].total_cmp(&ranks[b]).then(b.cmp(&a)))
                .unwrap();
            let max = ranks[best];
            hit += usize::from(best == 0);
            nll += max - ranks[0] + ranks.iter().map(|s| (s - max).exp()).sum::<f64>().ln();
            let picked = (0..forecast.len())
                .max_by(|&a, &b| forecast[a].total_cmp(&forecast[b]).then(b.cmp(&a)))
                .unwrap();
            bias += f64::from(forecast[picked] - r.rows[picked].label[3]);
            let (count, gap_mse, gain) = pairs::grade(r, &forecast);
            proposed_count += count;
            proposed_error += gap_mse;
            proposed_gain += gain;
            let native = usize::from(r.rows[1].label[1] > r.rows[0].label[1]);
            let model = usize::from(terms[1] > terms[0]);
            let cluster = search_delta.entry(r.seed).or_default();
            cluster.0 += f64::from(r.rows[model].label[5] - r.rows[native].label[5]);
            cluster.1 += 1;
        }
    }
    let n = dev.len() as f64;
    let delta = search_delta.values().map(|s| s.0).sum::<f64>() / n;
    let k = search_delta.len() as f64;
    let se = (k / (k - 1.)
        * search_delta
            .values()
            .map(|s| (s.0 - s.1 as f64 * delta).powi(2))
            .sum::<f64>())
    .sqrt()
        / n;
    Ok(
        json!({"teacher_mp_rmse":(teacher_count>0).then(||(teacher_error/teacher_count as f64).sqrt()),
            "teacher_field_kl":(teacher_roots>0).then(||teacher_rank_kl/teacher_roots as f64),
            "teacher_field_agreements":(teacher_roots>0).then_some(teacher_agreements),
            "proposed_d3_pairs":proposed_count,"proposed_d3_cross_half_gap_mse":proposed_error/n,"proposed_d3_gain_vs_equity_mp100":100.*proposed_gain/n,
            "field_nll":nll/n,"field_top1":hit,"roots":dev.len(),"d3_mse":error/actions as f64,"max_d3_bias":bias/n,"terminal_brier":brier/(2.*n),"terminal_sibling_mp100":100.*delta,"cluster_se":100.*se}),
    )
}

/// Mix the recorded searched choice with the transformer policy over the entire
/// sampled field. Sidecar rows are tied to the exact packed corpus by digest.
pub(super) fn attach_teacher(
    source: &Path,
    teacher: &Path,
    roots: &mut [Root],
    separate: bool,
) -> Result<()> {
    const PIN: &str = "14e9dc41f2f5a245409d8e222569747d5b9db0f7a1dd329b3dfd423aa56cee52";
    let plan: serde_json::Value =
        serde_json::from_slice(&fs::read(teacher.join("manifest.json"))?)?;
    let manifest: serde_json::Value =
        serde_json::from_slice(&fs::read(source.join("manifest.json"))?)?;
    ensure!(
        plan["schema"] == "afterfield-teacher-v1"
            && plan["teacher"] == PIN
            && plan["source"] == factual::digest(&source.join("manifest.json"))?
    );
    let mut offset = 0;
    let parts = manifest["parts"].as_array().context("missing parts")?;
    ensure!(plan["parts"].as_array().context("teacher parts")?.len() == parts.len());
    for (i, part) in parts.iter().enumerate() {
        let labels = &plan["parts"][i];
        ensure!(labels["file"] == part["file"]);
        let path = teacher.join(format!("part-{i:04}.bin"));
        ensure!(labels["sha256"] == factual::digest(&path)?);
        let bytes = fs::read(path)?;
        let mut scores = bytes.chunks_exact(16);
        ensure!(scores.remainder().is_empty() && labels["rows"] == scores.len());
        let end = offset + part["roots"].as_u64().context("shard roots")? as usize;
        for r in roots.get_mut(offset..end).context("shard boundary")? {
            let mut logits = vec![];
            for row in &mut r.rows {
                let y = scores.next().context("teacher truncated")?;
                let [value, spread, bingo, score] = std::array::from_fn(|i| {
                    f32::from_le_bytes(y[4 * i..4 * i + 4].try_into().unwrap())
                });
                ensure!(
                    [value, spread, bingo, score].iter().all(|v| v.is_finite())
                        && (0.0..=1.).contains(&bingo)
                );
                row.label[7..11].copy_from_slice(&[(value + 1.) * 0.5, spread, bingo, score]);
                ensure!((-1.0..=1.).contains(&value));
                let p = ((1. + value) * 0.5).clamp(0.0025, 0.9975);
                logits.push((p / (1. - p)).ln() / 0.18);
            }
            let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let den = logits.iter().map(|v| (v - max).exp()).sum::<f32>();
            for (j, (row, z)) in r.rows.iter_mut().zip(logits).enumerate() {
                let mass = (z - max).exp() / den;
                if separate {
                    row.label[11] = mass;
                } else {
                    row.label[6] = 0.75 * mass + if j == 0 { 0.25 } else { 0. };
                }
            }
        }
        ensure!(scores.next().is_none());
        offset = end;
    }
    ensure!(offset == roots.len());
    Ok(())
}

pub(super) fn fit(
    source: &Path,
    out: &Path,
    epochs: usize,
    teachers: Option<&Path>,
    separate: bool,
) -> Result<()> {
    let mut dev = load(&source.join("dev"), "dev")?;
    let mut train = load(&source.join("train"), "train")?;
    if let Some(teacher) = teachers {
        attach_teacher(
            &source.join("train"),
            &teacher.join("train"),
            &mut train,
            separate,
        )?;
        attach_teacher(
            &source.join("dev"),
            &teacher.join("dev"),
            &mut dev,
            separate,
        )?;
    }
    ensure!(train.len() >= 50000 && dev.len() >= 512 && epochs >= 2);
    fs::create_dir(out)?;
    let mut model = Model::afterfield(192, 4, 671122).map_err(anyhow::Error::msg)?;
    let config = json!({"architecture":"CRABAF01","parameters":model.parameters(),"width":192,"blocks":4,
        "train_sha256":factual::digest(&source.join("train/manifest.json"))?,"dev_sha256":factual::digest(&source.join("dev/manifest.json"))?,
        "teacher_sha256":teachers.map(|p|factual::digest(&p.join("train/manifest.json"))).transpose()?,
        "training_binary_sha256":factual::digest(&std::env::current_exe()?)?,"batch_roots":8,
        "separate_teacher_ranking":separate,"epochs":epochs,"seed":671122,"selection":"lowest development field NLL"});
    fs::write(out.join("config.json"), serde_json::to_vec_pretty(&config)?)?;
    let mut opt = model.optimizer().map_err(anyhow::Error::msg)?;
    model.retain_allocations().map_err(anyhow::Error::msg)?;
    let sampler = Sampler::start(&out.join("gpu.csv"))?;
    let mut log = fs::File::create_new(out.join("epochs.jsonl"))?;
    let mut rng = StdRng::seed_from_u64(671122);
    let mut order = (0..train.len()).collect::<Vec<_>>();
    let mut best = f64::INFINITY;
    let mut steps = 0;
    for epoch in 0..=epochs {
        let start = Instant::now();
        let t0 = unix_ms();
        let mut actions = 0;
        if epoch > 0 {
            order.shuffle(&mut rng);
            for part in order.chunks(8) {
                let mut x = Vec::with_capacity(128);
                let mut y = Vec::with_capacity(128);
                let mut squares = Vec::with_capacity(128);
                for &i in part {
                    let r = &train[i];
                    let end = x.len() + r.rows.len();
                    for row in &r.rows {
                        x.push(row.obs.clone());
                        let mut label = row.label;
                        label[0] = end as f32;
                        y.push(label);
                        squares.push(row.heat);
                    }
                }
                steps += 1;
                actions += x.len();
                let phase = steps as f32 / (epochs * train.len().div_ceil(8)) as f32;
                let lr = 0.00015
                    * (steps as f32 / 350.).min(1.)
                    * (0.1 + 0.45 * (1. + (phase * std::f32::consts::PI).cos()));
                model
                    .train_afterfield(&mut opt, &x, &y, &squares, lr)
                    .map_err(anyhow::Error::msg)?;
            }
            model.synchronize().map_err(anyhow::Error::msg)?;
        }
        let sec = start.elapsed().as_secs_f64();
        let (gpu, mem, samples) = sampler.window(t0, unix_ms());
        let metrics = grade(&model, &dev)?;
        let line = json!({"epoch":epoch,"training_s":sec,"examples_s":actions as f64/sec,"gpu":gpu,"gpu_samples":samples,"peak_mib":mem,"validation":metrics});
        println!("{line}");
        writeln!(log, "{line}")?;
        let loss = metrics["field_nll"].as_f64().context("invalid NLL")?;
        if epoch > 0 && loss < best {
            model
                .save(&out.join("best.bin"), None)
                .map_err(anyhow::Error::msg)?;
            best = loss;
        }
    }
    Ok(())
}

pub(super) fn audit(source: &Path) -> Result<()> {
    let rows = load(source, "dev")?;
    let mut model = Model::afterfield(32, 2, 94).map_err(anyhow::Error::msg)?;
    model
        .audit(std::slice::from_ref(&rows[0].rows[0].obs))
        .map_err(anyhow::Error::msg)?;
    model.audit_afterfield_loss().map_err(anyhow::Error::msg)?;
    let dir = tempfile::tempdir()?;
    let path = dir.path().join("verified.bin");
    model.save(&path, None).map_err(anyhow::Error::msg)?;
    let mut frozen =
        crab_inference::lane::SearchedScorer::load_afterfield(&path).map_err(anyhow::Error::msg)?;
    let inputs = rows
        .iter()
        .flat_map(|r| r.rows.iter().map(|r| r.obs.clone()))
        .take(129)
        .collect::<Vec<_>>();
    let mut eager = vec![];
    for batch in inputs.chunks(64) {
        eager.extend(model.predict(batch).map_err(anyhow::Error::msg)?);
    }
    let mut y = vec![];
    frozen
        .predict(&inputs, &mut y)
        .map_err(anyhow::Error::msg)?;
    let error = eager
        .iter()
        .zip(&y)
        .map(|(v, w)| (v - w).abs())
        .fold(0., f32::max);
    ensure!(
        y.len() == eager.len() && y.iter().all(|v| v.is_finite()) && error < 0.0001,
        "captured forward mismatch {error}"
    );
    println!("capture_max_abs={error} rows={}", inputs.len());
    Ok(())
}
