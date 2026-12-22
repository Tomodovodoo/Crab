use super::*;
use crab_inference::spatial::distribution::OutcomeInput;
use std::collections::HashSet;

struct Row {
    inputs: [OutcomeInput; 2],
    targets: [[f32; 6]; 2],
    replies: Option<Box<[[f32; 227]; 2]>>,
    seed: u64,
    identity: [u8; 32],
}

fn frame(lex: &Kwg, root: &Path, split: &str, heat: bool) -> Result<Vec<Row>> {
    let mut rows = vec![];
    let plan = searched_root::read(&root.join(split), |g| {
        let (view, pair) = g.view_and_candidates()?;
        let inputs = pair.each_ref().map(|c| OutcomeInput::new(lex, &view, c));
        let targets = std::array::from_fn(|i| {
            let s = &g.siblings[i];
            let mut y = [0.; 6];
            for ((&spread, h), r) in s.settled_spreads.iter().zip(&s.four).zip(&s.replies) {
                let z = (spread as f32 - inputs[i].baseline) / 64.;
                y[0] += z;
                y[1] += z * z;
                y[2] += (spread.signum() + 1) as f32 * 0.5;
                y[3] += h.native_mp;
                y[4] += (h.margin - inputs[i].baseline) / 64.;
                y[5] += r.score as f32 / 32. - 1.;
            }
            y.map(|v| v / s.settled_spreads.len() as f32)
        });
        let replies = if heat {
            let mut mass = Box::new([[0.; 227]; 2]);
            for (k, s) in g.siblings.iter().enumerate() {
                let w = 1. / s.replies.len() as f32;
                for r in &s.replies {
                    match &r.action {
                        Key::Place(tiles) => {
                            let used = tiles.iter().take_while(|&&s| s != 0).count();
                            ensure!(used > 0);
                            for tile in &tiles[..used] {
                                let cell = usize::from(tile >> 6);
                                ensure!((1..=225).contains(&cell) && s.board[cell - 1] == 0);
                                mass[k][cell - 1] += w / used as f32;
                            }
                        }
                        Key::Exchange(_) => mass[k][225] += w,
                        Key::Pass => mass[k][226] += w,
                    }
                }
            }
            Some(mass)
        } else {
            None
        };
        rows.push(Row {
            inputs,
            targets,
            replies,
            seed: g.seed,
            identity: g.identity,
        });
        Ok(())
    })?;
    ensure!(
        plan["split"] == split
            && plan["candidate_policy"] == "eligible played plus strongest distinct classical"
            && plan["teacher"] == "searched-top4-2ply-both-seats-to-terminal-v1"
            && plan["inner"] == 8
            && plan["nodes"] == 8192
    );
    Ok(rows)
}

fn validate(net: &mut Net, rows: &[Row], batch: usize) -> Result<serde_json::Value> {
    let (mut error, mut zero, mut mp_mse, mut horizon, mut mean_mse, mut var_nll) =
        (0., 0., 0., 0., 0., 0.);
    let mut nll = 0.;
    for chunk in rows.chunks(batch) {
        let inputs: Vec<_> = chunk.iter().flat_map(|r| &r.inputs).collect();
        let heat: Vec<_> = chunk
            .iter()
            .filter_map(|r| r.replies.as_ref())
            .flat_map(|m| m.iter().copied())
            .collect();
        let (pred, loss) =
            text(net.outcome_with_replies(&inputs, None, (!heat.is_empty()).then_some(&heat)))?;
        if let Some(loss) = loss {
            ensure!(loss.is_finite());
            nll += f64::from(loss) * chunk.len() as f64;
        }
        ensure!(
            pred.iter().flatten().all(|x| x.is_finite()),
            "nonfinite predictions"
        );
        for (r, p) in chunk.iter().zip(pred.chunks_exact(2)) {
            let gap = |k: usize| f64::from(r.targets[0][k] - r.targets[1][k]);
            let target = gap(2) - gap(3);
            let correction = f64::from((p[0][3] - p[0][2]) - (p[1][3] - p[1][2]));
            error += (target - correction).powi(2);
            zero += target * target;
            for (i, p) in p.iter().enumerate() {
                let y = r.targets[i];
                let pred_z = f64::from((p[0] - r.inputs[i].baseline) / 64.);
                let sd = f64::from(p[1] / 64.);
                let d = pred_z - f64::from(y[0]);
                mean_mse += (64. * d).powi(2);
                var_nll += sd.ln()
                    + 0.5 * (d * d + (f64::from(y[1]) - f64::from(y[0]).powi(2)).max(0.))
                        / (sd * sd);
                mp_mse += f64::from(p[3] - y[2]).powi(2);
                horizon += f64::from(p[4] - r.inputs[i].baseline - y[4] * 64.).powi(2);
            }
        }
    }
    let n = rows.len() as f64;
    Ok(
        json!({"reply_nll":rows[0].replies.is_some().then_some(nll/n),"correction_gap_mse":error/n,"zero_correction_mse":zero/n,"mp_mean_mse":mp_mse/(2.*n),"spread_mean_mse":mean_mse/(2.*n),"gaussian_nll_normalized":var_nll/(2.*n),"four_reply_mse":horizon/(2.*n)}),
    )
}
pub fn run(args: &[String], heat: bool) -> Result<()> {
    let [kwg, release, out, spec, epochs, batch] = args else {
        anyhow::bail!("distribution KWG SEARCHED_RELEASE NEW_DIR SPEC EPOCHS PAIR_BATCH")
    };
    let (epochs, batch): (usize, usize) = (epochs.parse()?, batch.parse()?);
    ensure!(epochs > 0 && (1..=256).contains(&batch));
    ensure!(factual::digest(kwg.as_ref())? == factual::GRAPH);
    let lex = text(Kwg::from_bytes(&fs::read(kwg)?))?;
    let root = Path::new(release);
    let spec = text(Spec::parse(spec))?;
    ensure!(spec.head == Head::Distribution);
    let train = frame(&lex, root, "train", heat)?;
    let dev = frame(&lex, root, "dev", heat)?;
    let seeds: HashSet<_> = train.iter().map(|r| r.seed).collect();
    let identities: HashSet<_> = train.iter().map(|r| r.identity).collect();
    ensure!(
        identities.len() >= 50000
            && !dev.is_empty()
            && dev
                .iter()
                .all(|r| !seeds.contains(&r.seed) && !identities.contains(&r.identity))
    );
    let out = Path::new(out);
    fs::create_dir(out)?;
    let manifest = json!({
        "schema":"searched-distribution-fit-v1","reply_heat":heat, "seed":193071, "pair_batch":batch,
        "epochs":epochs, "spec":spec.text(), "train_release":factual::digest(&root.join("train/release.json"))?,
        "dev_release":factual::digest(&root.join("dev/release.json"))?,
        "executable":factual::digest(&std::env::current_exe()?)?,
        "criterion":"minimum validation correction-gap MSE among trained epochs"
    });
    fs::write(out.join("run.json"), serde_json::to_vec_pretty(&manifest)?)?;
    let mut log = fs::File::create_new(out.join("epochs.jsonl"))?;
    let sampler = Sampler::start(&out.join("gpu.csv"))?;
    let mut net = text(Net::new(&spec, 193071, Precision::F16))?;
    let mut order: Vec<_> = (0..train.len()).collect();
    let mut rng = StdRng::seed_from_u64(193071);
    let mut best = f64::INFINITY;
    let mut steps = 0;
    for epoch in 0..=epochs {
        let t0 = unix_ms();
        let start = Instant::now();
        if epoch > 0 {
            order.shuffle(&mut rng);
            for chunk in order.chunks(batch) {
                steps += 1;
                let inputs: Vec<_> = chunk.iter().flat_map(|&j| &train[j].inputs).collect();
                let targets: Vec<_> = chunk.iter().flat_map(|&j| train[j].targets).collect();
                let lr = 0.00015 * (steps as f32 / 100.).min(1.);
                let heat_labels: Vec<_> = chunk
                    .iter()
                    .filter_map(|&j| train[j].replies.as_ref())
                    .flat_map(|m| m.iter().copied())
                    .collect();
                text(net.outcome_with_replies(
                    &inputs,
                    Some((&targets, lr)),
                    heat.then_some(heat_labels.as_slice()),
                ))?;
            }
            text(net.synchronize())?;
        }
        let sec = start.elapsed().as_secs_f64();
        let (util, peak, samples) = sampler.window(t0, unix_ms());
        let grade = validate(&mut net, &dev, batch)?;
        let score = grade["correction_gap_mse"]
            .as_f64()
            .context("invalid validation")?;
        let row = json!({"epoch":epoch,"train_roots":train.len(),"dev_roots":dev.len(),"parameters":spec.parameters(),"spec":spec.text(),"afterboards_s":(epoch>0).then(||2.*train.len() as f64/sec),"seconds":sec,"util_pct":util,"peak_mib":peak,"gpu_samples":samples,"validation":grade});
        println!("{row}");
        writeln!(log, "{row}")?;
        if epoch > 0 && score < best {
            text(net.save(&out.join("best.bin")))?;
            best = score;
        }
    }
    Ok(())
}

// Keep the mean and mixture shape supplied by native search. Change only the
// standard deviation, then integrate the same native worlds at the new threshold.
pub fn risk(args: &[String]) -> Result<()> {
    use crab_core::{klv::Klv, player::searched_settlement::Deals};
    use rand::RngCore;
    let [kwg, leaves, release, checkpoint, worlds, out] = args else {
        anyhow::bail!("distribution-risk KWG KLV SEARCHED_DEV CHECKPOINT WORLDS NEW_JSONL")
    };
    let worlds: usize = worlds.parse()?;
    ensure!(worlds >= 2);
    let root = Path::new(release);
    ensure!(factual::digest(kwg.as_ref())? == factual::GRAPH);
    let plan: serde_json::Value = serde_json::from_slice(&fs::read(root.join("plan.json"))?)?;
    ensure!(plan["split"] == "dev" && plan["klv"] == factual::digest(leaves.as_ref())?);
    let lex = text(Kwg::from_bytes(&fs::read(kwg)?))?;
    let klv = text(Klv::from_bytes(&fs::read(leaves)?))?;
    let mut net = text(Net::load(checkpoint.as_ref(), Precision::F16))?;
    let mut log = std::io::BufWriter::new(fs::File::create_new(out)?);
    writeln!(
        log,
        "{}",
        json!({"schema":"searched-distribution-risk-v2","roots":plan["roots"],"checkpoint":factual::digest(checkpoint.as_ref())?,"release":factual::digest(&root.join("release.json"))?,"worlds":worlds,"columns":["native","variance_only","predicted_sd","native_sd","searched_grade","four_reply_shift","terminal_mean_shift"]})
    )?;
    searched_root::read(root, |g| {
        let (v, pair) = g.view_and_candidates()?;
        let inputs = pair.each_ref().map(|c| OutcomeInput::new(&lex, &v, c));
        let pred = text(net.outcome_batch(&inputs.each_ref(), None))?;
        let mut rng = StdRng::seed_from_u64(
            g.seed ^ (u64::from(g.ply) << 32) ^ 193075 ^ (u64::from(g.leg) << 63),
        );
        let deals = Deals::new(&lex, &v);
        let mut samples = [vec![], vec![]];
        let tail = |(loc, scale, _): (f64, f64, f64), threshold: f64| {
            if scale == 0. {
                if loc == threshold {
                    0.5
                } else {
                    f64::from(loc > threshold)
                }
            } else {
                1. / (1. + ((threshold - loc) / scale).exp())
            }
        };
        for k in 0..worlds {
            let fork = deals.fork(&deals.sample(rng.next_u64()));
            for (i, c) in pair.iter().enumerate() {
                let f = fork.play(c);
                let law = f.cutoff_logistic(&klv, 4);
                if k == 0 {
                    ensure!(
                        (tail(law, 0.) - f.cutoff(&klv, 4)).abs() < 1e-8,
                        "native law mismatch"
                    );
                }
                samples[i].push(law);
            }
        }
        let mut arms = vec![];
        for i in 0..2 {
            let native = &samples[i];
            let mean = native.iter().map(|s| s.0).sum::<f64>() / worlds as f64;
            let sd = (native
                .iter()
                .map(|&(m, s, _)| (m - mean).powi(2) + s * s * std::f64::consts::PI.powi(2) / 3.)
                .sum::<f64>()
                / worlds as f64)
                .sqrt();
            let pred_sd = f64::from(pred[i][1]);
            ensure!(pred_sd > 0. && pred_sd.is_finite());
            let p = native.iter().filter(|s| s.1 > 0.).count() as f64 / worlds as f64;
            let open_mean = if p > 0. {
                native.iter().filter(|s| s.1 > 0.).map(|s| s.0).sum::<f64>() / (p * worlds as f64)
            } else {
                0.
            };
            let fixed_var = native
                .iter()
                .map(|s| {
                    if s.1 == 0. {
                        (s.0 - mean).powi(2)
                    } else {
                        (open_mean - mean).powi(2)
                    }
                })
                .sum::<f64>()
                / worlds as f64;
            let open_var = sd * sd - fixed_var;
            let factor = if open_var > 0. {
                ((pred_sd * pred_sd - fixed_var).max(0.) / open_var).sqrt()
            } else {
                1.
            };
            let mp = |factor: f64, mean_shift: f64| {
                native
                    .iter()
                    .map(|&law| {
                        if law.1 == 0. {
                            return tail(law, 0.);
                        }
                        let center = open_mean + mean_shift / p;
                        if factor == 0. {
                            return tail((center, 0., center), 0.);
                        }
                        tail(law, open_mean - center / factor)
                    })
                    .sum::<f64>()
                    / worlds as f64
            };
            let raw_margin = native.iter().map(|s| s.2).sum::<f64>() / worlds as f64;
            let spreads = &g.siblings[i].settled_spreads;
            let target = spreads
                .iter()
                .map(|x| (x.signum() + 1) as f64 * 0.5)
                .sum::<f64>()
                / spreads.len() as f64;
            arms.push([
                mp(1., 0.),
                mp(factor, 0.),
                pred_sd,
                sd,
                target,
                mp(1., f64::from(pred[i][4]) - raw_margin),
                mp(1., f64::from(pred[i][0]) - mean),
            ]);
        }
        writeln!(
            log,
            "{}",
            json!({"seed":g.seed,"id":g.identity,"arms":arms})
        )?;
        Ok(())
    })?;
    log.flush()?;
    Ok(())
}

/// Measure the work a distribution actor must finish before its first world.
pub fn price(args: &[String]) -> Result<()> {
    use crab_core::klv::Klv;
    let [kwg, leaves, release, admission, checkpoint, out] = args else {
        anyhow::bail!("distribution-price KWG KLV SEARCHED_DEV ADMISSION CHECKPOINT NEW_JSONL")
    };
    let mut views = vec![];
    let plan = searched_root::read(release.as_ref(), |g| {
        if views.len() < 129 {
            views.push((g.view_and_candidates()?.0, usize::from(g.bag), g.identity));
        }
        Ok(())
    })?;
    ensure!(
        views.len() > 1
            && plan["split"] == "dev"
            && plan["klv"] == factual::digest(leaves.as_ref())?
            && factual::digest(kwg.as_ref())? == factual::GRAPH
    );
    let lex = text(Kwg::from_bytes(&fs::read(kwg)?))?;
    lex.word_map();
    let klv = text(Klv::from_bytes(&fs::read(leaves)?))?;
    let policy = text(Net::load(admission.as_ref(), Precision::F16))?;
    let mut net = text(Net::load(checkpoint.as_ref(), Precision::F16))?;
    let mut log = std::io::BufWriter::new(fs::File::create_new(out)?);
    writeln!(
        log,
        "{}",
        json!({"roots":views.len()-1,"admission":factual::digest(admission.as_ref())?,"distribution":factual::digest(checkpoint.as_ref())?,"release":factual::digest(&Path::new(release).join("release.json"))?})
    )?;
    for (i, (v, bag, id)) in views.into_iter().enumerate() {
        let start = Instant::now();
        let field = crab_arena::policy_search::root_field(&policy, &lex, &klv, &v, bag)?.0;
        let generated = Instant::now();
        let rows: Vec<_> = field
            .iter()
            .map(|c| OutcomeInput::new(&lex, &v, c))
            .collect();
        let packed = Instant::now();
        let predictions = text(net.outcome_batch(&rows.iter().collect::<Vec<_>>(), None))?;
        let end = Instant::now();
        ensure!(predictions.iter().flatten().all(|x| x.is_finite()));
        if i > 0 {
            writeln!(
                log,
                "{}",
                json!({"id":id,"width":field.len(),"generate_admit_ms":(generated-start).as_secs_f64()*1000.,"afterboard_ms":(packed-generated).as_secs_f64()*1000.,"score_transfer_ms":(end-packed).as_secs_f64()*1000.,"total_ms":(end-start).as_secs_f64()*1000.})
            )?;
        }
    }
    log.flush()?;
    Ok(())
}
