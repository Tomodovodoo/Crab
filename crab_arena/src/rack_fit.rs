use anyhow::{Context, Result, ensure};
use crab_arena::{factual, searched_root::Group};
use crab_core::movegen::{Kwg, Prepared};
use crab_inference::{
    searched_reply::Query,
    spatial::{
        Precision,
        rack_bank::{RackCritic, private_query},
    },
};
use serde::Deserialize;
use serde_json::{Value, json};
use std::{
    collections::HashSet,
    fs,
    io::{BufRead, BufReader},
    path::Path,
    time::{Duration, Instant},
};

type Board = [[u32; 3]; 225];
#[derive(Deserialize)]
struct Observation {
    rack: [u8; 27],
    sums: [[i64; 4]; 2],
}
#[derive(Deserialize)]
struct Label {
    identity: [u8; 32],
    seed: u64,
    leg: u8,
    ply: u16,
    queries: Vec<Observation>,
}
struct Example {
    seed: u64,
    id: [u8; 32],
    cells: [Board; 2],
    inputs: Vec<[f32; 128]>,
    masks: Vec<u32>,
    targets: Vec<[f32; 2]>,
}

fn load(
    source: &Path,
    labels: &Path,
    split: &Value,
    dev: bool,
    blind: bool,
    lex: &Kwg,
) -> Result<Vec<Example>> {
    let valid: HashSet<u64> = serde_json::from_value(split["validation_seeds"].clone())?;
    let section = &split[if dev { "validation" } else { "fit" }];
    let dir = labels.join(if dev { "pilot-validation" } else { "train" });
    let release: Value = serde_json::from_slice(&fs::read(source.join("release.json"))?)?;
    let mut examples = Vec::new();
    let mut seen = HashSet::new();
    for (name, digest) in section["files"].as_object().context("split files")? {
        let file = dir.join(name);
        ensure!(factual::digest(&file)? == *digest);
        let mut lines = BufReader::new(fs::File::open(file)?).lines();
        let header: Value = serde_json::from_str(&lines.next().context("header")??)?;
        let part = header["part"].as_u64().context("part")? as usize;
        let entry = &release["parts"][part];
        ensure!(
            header["plan"] == release["plan"]
                && entry["receipt"] == header["receipt"]
                && header["draws"] == 64
                && header["racks"] == if dev { 8 } else { 2 }
        );
        let partdir = source.join(format!("part-{part:04}"));
        let receipt = partdir.join("receipt.json");
        ensure!(factual::digest(&receipt)? == entry["receipt"]);
        let hash: Value = serde_json::from_slice(&fs::read(receipt)?)?;
        let groups = partdir.join("groups.jsonl");
        ensure!(hash["sha256"] == factual::digest(&groups)?);
        let mut source_rows = BufReader::new(fs::File::open(groups)?).lines();
        for line in lines {
            let g: Group =
                serde_json::from_str(&source_rows.next().context("missing source row")??)?;
            let l: Label = serde_json::from_str(&line?)?;
            ensure!((g.identity, g.seed, g.leg, g.ply) == (l.identity, l.seed, l.leg, l.ply));
            if valid.contains(&g.seed) != dev {
                continue;
            }
            ensure!(seen.insert(l.identity));
            let mut ex = Example {
                seed: g.seed,
                id: g.identity,
                cells: [[[0; 3]; 225]; 2],
                inputs: vec![],
                masks: vec![],
                targets: vec![],
            };
            ensure!(l.queries.len() == if dev { 8 } else { 2 });
            for (j, s) in g.siblings.into_iter().enumerate() {
                let board: [u8; 225] = s
                    .board
                    .try_into()
                    .map_err(|_| anyhow::anyhow!("board size"))?;
                let context: [f32; 128] = s
                    .context
                    .try_into()
                    .map_err(|_| anyhow::anyhow!("context size"))?;
                ex.cells[j] = Query::public_cells(&Prepared::new(lex, &board), &board);
                let baseline = s.after_margin as f32 + s.static_equity - s.score as f32;
                for obs in &l.queries {
                    let (input, mask) = private_query(context, &obs.rack, blind);
                    let [a, b, c, d] = obs.sums[j];
                    ensure!((0..=64).contains(&c) && (0..=64).contains(&d));
                    ex.inputs.push(input);
                    ex.masks.push(mask);
                    ex.targets.push([
                        (c + d) as f32 / 128.,
                        ((a + b) as f32 / 64. - baseline) / 32.,
                    ]);
                }
            }
            examples.push(ex);
        }
    }
    ensure!(section["roots"] == examples.len());
    Ok(examples)
}

#[derive(Default)]
struct Batch {
    cells: Vec<Board>,
    inputs: Vec<[f32; 128]>,
    masks: Vec<u32>,
    targets: Vec<[f32; 2]>,
}
fn pack(data: &[Example], indices: &[usize]) -> Batch {
    let mut b = Batch::default();
    for &i in indices {
        let x = &data[i];
        b.cells.extend(x.cells);
        b.inputs.extend_from_slice(&x.inputs);
        b.masks.extend_from_slice(&x.masks);
        b.targets.extend_from_slice(&x.targets);
    }
    b
}
fn evaluate(m: &RackCritic, data: &[Example]) -> Result<(f64, Value, Vec<Value>)> {
    let mut brier = 0.;
    let mut entropy = 0.;
    let mut gap = 0.;
    let mut centered = 0.;
    let mut count = 0;
    let mut receipts = Vec::new();
    for ids in (0..data.len()).collect::<Vec<_>>().chunks(24) {
        let b = pack(data, ids);
        let y = m
            .predict_rows(&b.cells, &b.inputs, &b.masks)
            .map_err(anyhow::Error::msg)?;
        ensure!(y.iter().all(|v| v.is_finite()));
        for (&i, p) in ids.iter().zip(y.chunks_exact(32)) {
            let x = &data[i];
            let mut diffs = [0.; 8];
            let mut pred = [[0.; 8]; 2];
            let mut target = [[0.; 8]; 2];
            for s in 0..2 {
                for r in 0..8 {
                    let j = s * 8 + r;
                    let z = f64::from(p[2 * j]);
                    let mp = 1. / (1. + (-z).exp());
                    let t = f64::from(x.targets[j][0]);
                    brier += (mp - t).powi(2);
                    entropy += z.max(0.) - t * z + (-z.abs()).exp().ln_1p();
                    count += 1;
                    pred[s][r] = mp;
                    target[s][r] = t;
                }
            }
            for r in 0..8 {
                diffs[r] = pred[0][r] - pred[1][r] - (target[0][r] - target[1][r]);
            }
            let mean = diffs.iter().sum::<f64>() / 8.;
            gap += diffs.iter().map(|e| e * e).sum::<f64>();
            centered += diffs.iter().map(|e| (e - mean).powi(2)).sum::<f64>();
            receipts.push(json!({"seed":x.seed,"identity":x.id,"pred":pred,"target":target}));
        }
    }
    let n = count as f64;
    Ok((
        brier / n,
        json!({"brier":brier/n,"logloss":entropy/n,"gap_mse":2.*gap/n,"centered_gap_mse":2.*centered/n}),
        receipts,
    ))
}

pub fn run(args: &[String]) -> Result<()> {
    let [source, labels, split, graph, spec, mode, seconds, out] = args else {
        anyhow::bail!("rack-fit SOURCE LABELS SPLIT KWG SPEC aware|blind SECONDS NEW_OUT")
    };
    ensure!(
        matches!(mode.as_str(), "aware" | "blind")
            && factual::digest(graph.as_ref())? == factual::GRAPH
    );
    let seconds: u64 = seconds.parse()?;
    ensure!(seconds > 0);
    let out = Path::new(out);
    fs::create_dir(out)?;
    let lex = Kwg::from_bytes(&fs::read(graph)?).map_err(anyhow::Error::msg)?;
    let split: Value = serde_json::from_slice(&fs::read(split)?)?;
    let blind = mode == "blind";
    let train = load(source.as_ref(), labels.as_ref(), &split, false, blind, &lex)?;
    let dev = load(source.as_ref(), labels.as_ref(), &split, true, blind, &lex)?;
    ensure!(train.len() >= 4096 && !dev.is_empty());
    let mut m = RackCritic::new(spec, Precision::F16).map_err(anyhow::Error::msg)?;
    let mut ord: Vec<_> = (0..train.len()).collect();
    let mut rng = crab_inference::fixture::Rng::new(77055);
    let mut best = f64::INFINITY;
    let start = Instant::now();
    let limit = Duration::from_secs(seconds);
    for epoch in 0.. {
        let begin = Instant::now();
        if epoch > 0 {
            for j in (1..ord.len()).rev() {
                ord.swap(j, (rng.next() % (j + 1) as u64) as usize);
            }
            for ids in ord.chunks(24) {
                if start.elapsed() >= limit {
                    return Ok(());
                }
                let b = pack(&train, ids);
                m.train(&b.cells, &b.inputs, &b.masks, &b.targets, 0.0003)
                    .map_err(anyhow::Error::msg)?;
            }
            m.synchronize().map_err(anyhow::Error::msg)?;
        }
        let train_s = begin.elapsed().as_secs_f64();
        let (score, metrics, receipts) = evaluate(&m, &dev)?;
        let wall = start.elapsed();
        let eligible = wall <= limit && epoch > 0;
        println!(
            "{}",
            json!({"epoch":epoch,"elapsed":wall.as_secs_f64(),"train_seconds":train_s,"roots_per_second":if epoch==0{0.}else{train.len() as f64/train_s},"validation":metrics,"eligible":eligible})
        );
        if eligible && score < best {
            best = score;
            m.save(&out.join("best.crabrk"), blind)
                .map_err(anyhow::Error::msg)?;
            fs::write(
                out.join("selected.json"),
                serde_json::to_vec(&json!({"epoch":epoch,"metrics":metrics,"rows":receipts}))?,
            )?;
        }
        if wall >= limit {
            break;
        }
    }
    Ok(())
}
