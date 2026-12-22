use super::*;
use crab_inference::lane::{OUTPUT, Observation};
use serde_json::{Value, json};
use std::{collections::BTreeSet, io::Write};

const FIXTURE_SHA: &str = "dd8d03ff6671aa1c3bad3cbab7b12c1c7c1510e93812f2e69c77298ae74262c5";

struct Split {
    inputs: Vec<Observation>,
    targets: Vec<[f32; 4]>,
}

fn vector<'a>(row: &'a Value, key: &str) -> Res<&'a Vec<Value>> {
    row[key]
        .as_array()
        .ok_or_else(|| "expected JSON array".into())
}

fn board(v: &Value) -> Res<[u8; 225]> {
    let tiles: Vec<u8> = serde_json::from_value(v.clone())?;
    tiles
        .try_into()
        .map_err(|_| "expected a 225-square board".into())
}

fn read(kwg: &Kwg, file: &Path) -> Res<[Split; 2]> {
    let raw = fs::read(file)?;
    if data::hash(&raw) != FIXTURE_SHA {
        return Err("unknown searched fixture".into());
    }
    let mut splits = std::array::from_fn(|_| Split {
        inputs: Vec::new(),
        targets: Vec::new(),
    });
    let mut seeds = BTreeSet::new();
    for line in raw.split(|&b| b == b'\n').filter(|v| !v.is_empty()) {
        let row: Value = serde_json::from_slice(line)?;
        let seed = row["seed"].as_u64().ok_or("seed")?;
        let f = match row["split"].as_str() {
            Some("train") => 0,
            Some("dev") => 1,
            _ => return Err("invalid split".into()),
        };
        let before = board(&row["before"])?;
        let siblings = vector(&row, "siblings")?;
        if !seeds.insert(seed) || siblings.len() != 2 || vector(&row, "world_seeds")?.len() != 4 {
            return Err("invalid searched game group".into());
        }
        let mut spreads = [[0; 4]; 2];
        for (a, s) in siblings.iter().enumerate() {
            let after = board(&s["board"])?;
            let values: Vec<f32> = serde_json::from_value(s["context"].clone())?;
            let context: [f32; 128] = values
                .try_into()
                .map_err(|_| "invalid public context length")?;
            let cells = crab_inference::afterboard::cells(kwg, &after, &before);
            if splits[f].inputs.is_empty() {
                let mut leaked = context;
                leaked[96] = 0.25;
                if Observation::public_afterboard(cells, leaked).is_ok() {
                    return Err(
                        "a sampled opponent tile entered a searched root observation".into(),
                    );
                }
            }
            let obs = Observation::public_afterboard(cells, context)?;
            spreads[a] = serde_json::from_value::<[i32; 4]>(s["settled_spreads"].clone())?;
            let margin = s["after_margin"].as_i64().ok_or("margin")? as f32;
            let mean = spreads[a].iter().map(|&s| s as f32).sum::<f32>() / 4.;
            let mp = spreads[a]
                .iter()
                .map(|&s| f32::from(s > 0) + 0.5 * f32::from(s == 0))
                .sum::<f32>()
                / 4.;
            let var = spreads[a]
                .iter()
                .map(|&s| ((s as f32 - mean) / 32.).powi(2))
                .sum::<f32>()
                / 3.;
            splits[f].inputs.push(obs);
            splits[f]
                .targets
                .push([(mean - margin) / 32., mp, (var + 0.0625).ln() * 0.5, 0.]);
        }
        let rank = spreads[0]
            .iter()
            .zip(spreads[1])
            .map(|(&a, b)| f32::from(a > b) + 0.5 * f32::from(a == b))
            .sum::<f32>()
            / 4.;
        let n = splits[f].targets.len();
        splits[f].targets[n - 2][3] = rank;
        splits[f].targets[n - 1][3] = 1. - rank;
    }
    if splits.iter().any(|f| f.inputs.len() != 64) {
        return Err("expected 32 searched roots in each split".into());
    }
    Ok(splits)
}

// The smoke objective exercises the same public logits and sibling ordering
// as the producer. Target selection for a production fit belongs to the trainer.
fn derivatives(y: &[f32], targets: &[[f32; 4]]) -> Vec<f32> {
    let mut dy = vec![0.; y.len()];
    let norm = 1. / targets.len() as f32;
    for (i, t) in targets.iter().enumerate() {
        let p = &y[i * OUTPUT..][..OUTPUT];
        let g = &mut dy[i * OUTPUT..][..OUTPUT];
        let peer = (i ^ 1) * OUTPUT;
        let own = p[0] - t[0];
        let sibling = y[peer] - targets[i ^ 1][0];
        let sigmoid = |v: f32| 1. / (1. + (-v).exp());
        g[0] = norm * (own.tanh() + 0.5 * (own - sibling).tanh());
        g[1] = norm * 0.25 * (sigmoid(p[1]) - t[1]);
        g[2] = norm * 0.125 * (p[2] - t[2]).tanh();
        g[3] = norm * 0.5 * (sigmoid(p[3] - y[peer + 3]) - t[3]);
    }
    dy
}

fn measures(net: &Model, split: &Split) -> Res<[f64; 3]> {
    let mut sums = [0.; 3];
    for (boards, goals) in split.inputs.chunks(16).zip(split.targets.chunks(16)) {
        let values = net.predict(boards)?;
        let error: Vec<_> = values
            .chunks_exact(OUTPUT)
            .zip(goals)
            .map(|(p, t)| {
                let mp = 1. / (1. + (-f64::from(p[1])).exp());
                sums[1] += (mp - f64::from(t[1])).powi(2);
                f64::from(p[0] - t[0])
            })
            .collect();
        sums[0] += error.iter().map(|v| v * v).sum::<f64>();
        sums[2] += error
            .chunks_exact(2)
            .map(|v| 2. * (v[0] - v[1]).powi(2))
            .sum::<f64>();
    }
    Ok(sums.map(|v| v / split.inputs.len() as f64))
}

fn max_difference(a: &[f32], b: &[f32]) -> Res<f32> {
    if a.len() != b.len() || !a.iter().chain(b).all(|v| v.is_finite()) {
        return Err("nonfinite or mismatched predictions".into());
    }
    Ok(a.iter()
        .zip(b)
        .map(|(x, y)| (x - y).abs())
        .fold(0., f32::max))
}

// Regenerate each real root and identify its two searched moves before
// pricing the public encodings and the host-to-host graph call.
fn price_roots(
    kwg: &Kwg,
    fixture: &Path,
    scorer: &mut crab_inference::lane::SearchedScorer,
) -> Res<()> {
    use crab_core::movegen::{Action, generate};
    let raw = fs::read(fixture)?;
    let mut measured = 0;
    let mut out = Vec::with_capacity(2 * OUTPUT);
    for line in raw.split(|&b| b == b'\n').filter(|l| !l.is_empty()) {
        let r: Value = serde_json::from_slice(line)?;
        if r["split"] != "dev" {
            continue;
        }
        let before = board(&r["before"])?;
        let mut alternatives = Vec::new();
        let mut parent_rack = None;
        for s in vector(&r, "siblings")? {
            let after = board(&s["board"])?;
            let context: [f32; 128] = serde_json::from_value::<Vec<f32>>(s["context"].clone())?
                .try_into()
                .map_err(|_| "context length")?;
            let mut rack = std::array::from_fn::<_, 27, _>(|t| (4. * context[t]).round() as u8);
            let mut slots = [0u16; 7];
            let mut used = 0;
            for q in 0..225 {
                if before[q] == after[q] {
                    continue;
                }
                let letter = after[q] & 127;
                if before[q] != 0 || !(1..=26).contains(&letter) || used == 7 {
                    return Err("invalid searched placement".into());
                }
                rack[if after[q] & 128 != 0 {
                    26
                } else {
                    usize::from(letter - 1)
                }] += 1;
                slots[used] = ((q as u16 + 1) << 6)
                    | u16::from(letter - 1)
                    | u16::from((after[q] & 128) >> 2);
                used += 1;
            }
            if parent_rack.replace(rack).is_some_and(|prior| prior != rack) {
                return Err("sibling root racks differ".into());
            }
            alternatives.push((after, context, Action::Place(slots)));
        }
        let bag = (86. * alternatives[0].1[81]).round() as usize;
        out.clear();
        let start = Instant::now();
        let legal = generate(
            kwg,
            &before,
            &[parent_rack.ok_or("missing root rack")?],
            bag,
        );
        let generated = start.elapsed();
        let mut inputs = Vec::with_capacity(2);
        for (after, context, action) in &alternatives {
            let expected_score = (context[85] * 64.).round() as i32;
            if !legal
                .iter()
                .any(|m| m.action == *action && m.score == expected_score)
            {
                return Err("searched candidate missing after scalar regeneration".into());
            }
            inputs.push(Observation::public_afterboard(
                crab_inference::afterboard::cells(kwg, after, &before),
                *context,
            )?);
        }
        let encoded = start.elapsed();
        scorer.predict(&inputs, &mut out)?;
        println!(
            "{}",
            json!({"seed":r["seed"],"legal":legal.len(),"searched_candidates":inputs.len(),"generate_us":generated.as_micros(),"encode_and_find_us":(encoded-generated).as_micros(),"inclusive_us":start.elapsed().as_micros()})
        );
        measured += 1;
        if measured == 12 {
            break;
        }
    }
    Ok(())
}

pub(super) fn run(kwg: &Kwg, fixture: &Path, dir: &Path) -> Res<()> {
    let [train, dev] = read(kwg, fixture)?;
    fs::create_dir(dir)?;
    let mut small = Model::searched(32, 2, 9501)?;
    small.audit(&train.inputs[..1])?;
    small.audit_accumulation(&train.inputs[..7])?;
    drop(small);

    let mut net = Model::searched(256, 6, 9501)?;
    net.retain_allocations()?;
    let mut optimizer = net.optimizer()?;
    let mut acc = net.accumulator()?;
    let prior = net.predict(&dev.inputs[..8])?;
    let reversed: Vec<_> = dev.inputs[..8].iter().rev().cloned().collect();
    let peers: Vec<_> = net
        .predict(&reversed)?
        .chunks_exact(OUTPUT)
        .rev()
        .flatten()
        .copied()
        .collect();
    let perm = max_difference(&prior, &peers)?;
    let peer = max_difference(&prior[..OUTPUT], &net.predict(&dev.inputs[..1])?)?;
    if perm > 0.0003 || peer > 0.0003 {
        return Err(format!("batch dependence: permutation {perm}, peer {peer}").into());
    }
    println!(
        "{}",
        json!({"parameters":net.parameters(),"board_tokens":225,"batch_permutation":perm,"single_row_difference":peer,"fixture":FIXTURE_SHA})
    );
    let before = measures(&net, &train)?;
    let initial_dev = measures(&net, &dev)?;
    let mut rows = fs::File::create_new(dir.join("epochs.jsonl"))?;
    writeln!(
        rows,
        "{}",
        json!({"epoch":0,"train":before,"dev":initial_dev})
    )?;
    let telemetry = integrated::Telemetry::start(dir)?;
    let mut rng = crab_inference::fixture::Rng::new(361997);
    let mut order: Vec<usize> = (0..32).collect();
    for epoch in 1..=12 {
        for j in (1..order.len()).rev() {
            order.swap(j, rng.below(j + 1));
        }
        let start = integrated::now();
        for roots in order.chunks(8) {
            let indices: Vec<_> = roots.iter().flat_map(|&i| [2 * i, 2 * i + 1]).collect();
            let boards: Vec<_> = indices.iter().map(|&i| train.inputs[i].clone()).collect();
            let targets: Vec<_> = indices.iter().map(|&i| train.targets[i]).collect();
            net.accumulate(&mut acc, &boards, |y| derivatives(y, &targets))?;
            net.step(&mut optimizer, &mut acc, 0.00015)?;
        }
        net.synchronize()?;
        let end = integrated::now();
        let elapsed = (end - start) as f64 / 1000.;
        let tr = measures(&net, &train)?;
        let dv = measures(&net, &dev)?;
        let record = json!({"epoch":epoch,"examples_s":64./elapsed,"train_seconds":elapsed,
           "gpu_util":telemetry.mean(start,end).ok(),"train":tr,"dev":dv});
        println!("{record}");
        writeln!(rows, "{record}")?;
        rows.flush()?;
    }
    let last = measures(&net, &train)?;
    if last[0] >= before[0] || last[2] >= before[2] {
        return Err(
            "searched smoke failed to reduce its training spread and paired gap error".into(),
        );
    }
    let batch = &dev.inputs[..8];
    let final_values = net.predict(batch)?;
    let path = dir.join("smoke.crabax");
    net.save(&path, None)?;
    let start = integrated::now();
    let mut consumed = 0usize;
    while integrated::now() - start < 30_000 {
        let at = consumed % train.inputs.len();
        let goals = &train.targets[at..at + 32];
        net.accumulate(&mut acc, &train.inputs[at..at + 32], |y| {
            derivatives(y, goals)
        })?;
        net.step(&mut optimizer, &mut acc, 0.0001)?;
        consumed += 32;
    }
    net.synchronize()?;
    let end = integrated::now();
    let seconds = (end - start) as f64 / 1000.;
    println!(
        "{}",
        json!({"training_batch_boards":32,"training_boards":consumed,"seconds":seconds,"boards_s":consumed as f64/seconds,"mean_gpu_utilization":telemetry.mean(start,end)?})
    );
    drop(telemetry);
    drop((net, optimizer, acc));
    let loaded = Model::load(&path)?;
    let replay = max_difference(&final_values, &loaded.predict(batch)?)?;
    if replay > 0.00001 {
        return Err(format!("checkpoint replay error {replay}").into());
    }
    let capture = Instant::now();
    let mut frozen = crab_inference::lane::SearchedScorer::load(&path)?;
    let capture_ms = capture.elapsed().as_secs_f64() * 1000.;
    let mut buffer = Vec::with_capacity(64 * OUTPUT);
    let mut timing = Vec::new();
    for count in [1, 4, 7, 16, 24, 32, 33, 64] {
        let inputs = &dev.inputs[..count];
        let reference = loaded.predict(inputs)?;
        let mut elapsed = Vec::new();
        let mut max = 0f32;
        for _ in 0..8 {
            buffer.clear();
            let start = Instant::now();
            frozen.predict(inputs, &mut buffer)?;
            elapsed.push(start.elapsed().as_secs_f64() * 1000.);
            max = max.max(max_difference(&reference, &buffer)?);
        }
        if max > 0.0005 {
            return Err(format!("captured {count}-board predictions differ by {max}").into());
        }
        elapsed.sort_by(f64::total_cmp);
        timing.push(json!({"boards":count,"median_ms":(elapsed[3]+elapsed[4])/2.,"max_ms":elapsed[7],"max_abs":max}));
    }
    println!(
        "{}",
        json!({"graph_capture_ms":capture_ms,"pinned_input_to_host_output":timing})
    );
    println!(
        "{}",
        json!({"checkpoint_sha256":data::hash(&fs::read(path)?),"reload_max":replay,"train":last})
    );
    price_roots(kwg, fixture, &mut frozen)?;
    Ok(())
}
