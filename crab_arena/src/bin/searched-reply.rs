use anyhow::{Context, Result, ensure};
use crab_arena::factual;
use crab_core::movegen::{Action, Kwg};
use crab_inference::searched_reply::{Example, Model, Query};
use rand::{SeedableRng, rngs::StdRng, seq::SliceRandom};
use rayon::prelude::*;
use std::{path::Path, time::Instant};

#[path = "searched_reply/grade.rs"]
mod grade;

const INITIALIZATION_SEED: u64 = 982347;
const SUBSET_SEED: u64 = 0x736561726368;
const SHUFFLE_SEED: u64 = 77102;

fn load(dir: &Path, split: &str, limit: usize, lex: &Kwg, audit: bool) -> Result<Vec<Example>> {
    let mut roots = Vec::new();
    factual::read(dir, split, |r| {
        if r.eligible && r.input.bag > 0 {
            roots.push(r);
        }
        Ok(())
    })?;
    roots.shuffle(&mut StdRng::seed_from_u64(SUBSET_SEED));
    ensure!(
        limit <= roots.len(),
        "requested {limit} eligible {split} roots, found {}",
        roots.len()
    );
    roots.truncate(limit);
    let bingos = std::sync::atomic::AtomicUsize::new(0);
    let examples = roots
        .into_par_iter()
        .map(|r| {
            let i = r.input;
            let v = i.view();
            let query = Query::new(lex, &v);
            if audit {
                let checked = query.audit_bingos(lex, &v).map_err(anyhow::Error::msg)?;
                bingos.fetch_add(checked, std::sync::atomic::Ordering::Relaxed);
            }
            Ok(Example {
                query,
                slots: match r.played {
                    Action::Place(s) => s,
                    _ => [0; 7],
                },
                score: r.score,
                twice_mp: (r.wdl + 1) as u8,
            })
        })
        .collect::<Result<Vec<_>>>()?;
    if audit {
        let bingos = bingos.into_inner();
        ensure!(bingos > 0, "geometry sample has no legal bingos");
        eprintln!("covered {bingos} legal bingos across {limit} NWL23 positions");
    }
    Ok(examples)
}
const TEACHER_FIELDS: [&str; 6] = ["factual", "kwg", "klv", "worlds", "inner", "nodes"];

/// A release can be one shard or a directory of separately published shards.
/// Order batches by their source offsets even when producers finish out of order.
fn forks(dir: &Path, split: &str, lex: &Kwg) -> Result<(Vec<Example>, serde_json::Value)> {
    use std::{
        collections::HashSet,
        fs,
        io::{BufRead, BufReader},
    };
    let mut paths = Vec::new();
    if dir.join("manifest.json").is_file() {
        paths.push(dir.to_owned());
    } else {
        for entry in fs::read_dir(dir)? {
            let entry = entry?;
            if entry.file_type()?.is_dir() {
                paths.push(entry.path());
            }
        }
    }
    let mut shards = Vec::new();
    for path in paths {
        let file = path.join("manifest.json");
        let manifest: serde_json::Value = serde_json::from_slice(&fs::read(&file)?)?;
        ensure!(
            manifest["schema"] == "searched-forks-v1"
                && manifest["split"] == split
                && manifest["kwg"] == factual::GRAPH,
            "wrong shard schema, split or lexicon"
        );
        let offset = manifest["offset"]
            .as_u64()
            .context("missing shard offset")?;
        shards.push((offset, path, manifest));
    }
    ensure!(!shards.is_empty(), "no searched shards");
    shards.sort_by_key(|s| s.0);
    let mut source = serde_json::Map::new();
    for key in TEACHER_FIELDS {
        source.insert(key.to_owned(), shards[0].2[key].clone());
    }
    let mut roots = HashSet::new();
    let mut out = Vec::new();
    let mut skipped = 0;
    let mut end = 0;
    let mut receipts = Vec::new();
    for (offset, path, manifest) in shards {
        let count = manifest["roots"].as_u64().context("missing shard count")?;
        ensure!(
            offset >= end && count > 0,
            "overlapping or empty searched shards"
        );
        end = offset.checked_add(count).context("shard range overflow")?;
        ensure!(
            TEACHER_FIELDS.iter().all(|k| manifest[*k] == source[*k]),
            "incompatible searched shards"
        );
        let file = path.join("groups.jsonl");
        ensure!(
            manifest["rows_sha256"] == factual::digest(&file)?,
            "searched rows checksum"
        );
        let before = roots.len();
        for line in BufReader::new(fs::File::open(file)?).lines() {
            let group: crab_arena::searched_forks::Group = serde_json::from_str(&line?)?;
            ensure!(
                roots.insert((group.seed, group.leg, group.ply))
                    && group.leg < 2
                    && if split == "train" {
                        group.seed % 10 < 8
                    } else {
                        group.seed % 10 == 8
                    },
                "duplicate root or incorrect physical-seed partition"
            );
            let mut deals = HashSet::new();
            ensure!(manifest["worlds"] == group.worlds.len());
            for world in group.worlds {
                ensure!(deals.insert(world.deal), "duplicate physical deal");
                if world.branches.len() != 2 || world.branches.iter().any(|b| b.reply.is_none()) {
                    skipped += 1;
                    continue;
                }
                ensure!(world.branches[0].legal_row != world.branches[1].legal_row);
                for branch in world.branches {
                    let r = branch.reply.unwrap();
                    ensure!(r.mover_spread == -branch.spread);
                    out.push(Example {
                        query: Query::new(lex, &r.view()?),
                        slots: r.slots,
                        score: r.score.try_into()?,
                        twice_mp: (1 + r.mover_spread.signum()) as u8,
                    });
                }
            }
        }
        ensure!(
            (roots.len() - before) as u64 == count,
            "searched shard count"
        );
        receipts.push(factual::digest(&path.join("manifest.json"))?);
    }
    source.insert("shards".into(), serde_json::json!(receipts));
    eprintln!(
        "{split} {} roots, {} paired replies, {skipped} unpaired worlds",
        roots.len(),
        out.len()
    );
    Ok((out, source.into()))
}
fn main() -> Result<()> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    if args.first().is_some_and(|mode| mode == "grade") {
        return grade::run(&args[1..]);
    }
    let (bingo_spans, args) =
        if let Some(tail) = args.strip_prefix(&[String::from("--bingo-spans")]) {
            (true, tail)
        } else {
            (false, args.as_slice())
        };
    if let [mode, dir, graph] = args
        && mode == "audit"
    {
        ensure!(factual::digest(Path::new(graph))? == factual::GRAPH);
        let lex = Kwg::from_bytes(&std::fs::read(graph)?).map_err(anyhow::Error::msg)?;
        let examples = load(Path::new(dir), "dev", 16, &lex, true)?;
        let mut model = Model::new(INITIALIZATION_SEED, bingo_spans).map_err(anyhow::Error::msg)?;
        let mut placements = examples.iter().filter(|x| x.slots[0] != 0);
        model
            .audit([
                placements.next().context("audit placement")?,
                placements.next().context("second audit placement")?,
            ])
            .map_err(anyhow::Error::msg)?;
        return Ok(());
    }
    let (mode, args) = if args.first().is_some_and(|s| s == "finetune") {
        (true, &args[1..])
    } else {
        (false, args)
    };
    let [dir, graph, ntrain, ndev, batch, epochs, out] = args else {
        anyhow::bail!(
            "FACTUAL_DIR KWG TRAIN_COUNT DEV_COUNT BATCH EPOCHS OUT, or finetune CHECKPOINT KWG TRAIN_FORKS DEV_FORKS BATCH EPOCHS OUT"
        )
    };
    ensure!(factual::digest(Path::new(graph))? == factual::GRAPH);
    let lex = Kwg::from_bytes(&std::fs::read(graph)?).map_err(anyhow::Error::msg)?;
    let batch: usize = batch.parse()?;
    let epochs: usize = epochs.parse()?;
    ensure!((1..=512).contains(&batch) && epochs > 0 && (!mode || batch % 2 == 0));
    ensure!(
        !(mode && bingo_spans),
        "finetune inherits the checkpoint feature layout"
    );
    let out = Path::new(out);
    ensure!(!out.exists(), "new output directory required");
    let (train, dev, source) = if mode {
        let (train, m) = forks(ntrain.as_ref(), "train", &lex)?;
        let (dev, n) = forks(ndev.as_ref(), "dev", &lex)?;
        ensure!(
            TEACHER_FIELDS.iter().all(|k| m[*k] == n[*k]),
            "incompatible teachers"
        );
        let source = serde_json::json!({
            "checkpoint": factual::digest(dir.as_ref())?,
            "train":m, "dev":n,
        });
        (train, dev, source)
    } else {
        (
            load(dir.as_ref(), "train", ntrain.parse()?, &lex, false)?,
            load(dir.as_ref(), "dev", ndev.parse()?, &lex, false)?,
            serde_json::json!({"factual":factual::digest(&Path::new(dir).join("manifest.json"))?,
                "subset_seed":SUBSET_SEED,"initialization_seed":INITIALIZATION_SEED,"bingo_spans":bingo_spans}),
        )
    };
    ensure!(!train.is_empty() && !dev.is_empty());
    let group_size = if mode { 2 } else { 1 };
    let mut groups: Vec<_> = (0..train.len() as i32 / group_size).collect();
    let validation: Vec<_> = dev.iter().collect();
    let mut rng = StdRng::seed_from_u64(SHUFFLE_SEED);
    let mut model = if mode {
        Model::load(dir.as_ref())
    } else {
        Model::new(INITIALIZATION_SEED, bingo_spans)
    }
    .map_err(anyhow::Error::msg)?;
    let resident = model.upload(&train).map_err(anyhow::Error::msg)?;
    std::fs::create_dir(out).context("new output directory required")?;
    let run = serde_json::json!({"schema":"searched-reply-training-v1", "source":source,
        "kwg":factual::GRAPH, "paired":mode, "shuffle_seed":SHUFFLE_SEED, "epochs":epochs,
        "batch":batch, "train_examples":train.len(), "dev_examples":dev.len()});
    std::fs::write(out.join("run.json"), serde_json::to_vec_pretty(&run)?)?;
    for epoch in 0..=epochs {
        let start = Instant::now();
        if epoch > 0 {
            groups.shuffle(&mut rng);
            let order: Vec<_> = groups
                .iter()
                .flat_map(|g| g * group_size..(g + 1) * group_size)
                .collect();
            for chunk in order.chunks(batch) {
                model
                    .train(
                        &resident,
                        chunk,
                        (if mode { 0.0001 } else { 0.001 })
                            * (0.15
                                + 0.85
                                    * (1.
                                        + (std::f32::consts::PI * (epoch - 1) as f32
                                            / epochs as f32)
                                            .cos())
                                    / 2.),
                        mode,
                    )
                    .map_err(anyhow::Error::msg)?;
            }
        }
        model.synchronize().map_err(anyhow::Error::msg)?;
        let seconds = start.elapsed().as_secs_f64();
        let mut sums = [0.; 4];
        let mut places = 0;
        let mut gap_loss = 0.;
        for chunk in validation.chunks(batch) {
            let predictions = model.evaluate(chunk).map_err(anyhow::Error::msg)?;
            if mode {
                for (pair, y) in chunk.chunks_exact(2).zip(predictions.chunks_exact(2)) {
                    let target = (f64::from(pair[0].twice_mp) - f64::from(pair[1].twice_mp)) * 0.5;
                    gap_loss += (f64::from(y[0][2]) - f64::from(y[1][2]) - target).powi(2);
                }
            }
            for (ex, pred) in chunk.iter().zip(predictions) {
                ensure!(
                    pred.iter().all(|v| v.is_finite()),
                    "nonfinite validation predictions"
                );
                let bingo = ex.slots[6] != 0;
                sums[0] += (f64::from(pred[0]) * 64. - f64::from(ex.score)).powi(2);
                sums[1] += (f64::from(pred[1]) - f64::from(bingo)).powi(2);
                sums[2] += (f64::from(pred[2]) - f64::from(ex.twice_mp) * 0.5).powi(2);
                if ex.slots[0] != 0 {
                    sums[3] += f64::from(pred[3]);
                    places += 1;
                }
            }
        }
        ensure!(places > 0);
        let n = dev.len() as f64;
        println!(
            "{}",
            serde_json::json!({"epoch":epoch,"pair_gap_mse":mode.then_some(2.*gap_loss/n),"train":train.len(),"dev":dev.len(),"train_seconds":seconds,"examples_s":if epoch>0 {train.len() as f64/seconds}else{0.},"score_rmse":(sums[0]/n).sqrt(),"bingo_brier":sums[1]/n,"match_brier":sums[2]/n,"square_nll":sums[3]/places as f64})
        );
        if epoch > 0 {
            model
                .save(&out.join(format!("epoch-{epoch}.bin")))
                .map_err(anyhow::Error::msg)?;
        }
    }
    Ok(())
}
