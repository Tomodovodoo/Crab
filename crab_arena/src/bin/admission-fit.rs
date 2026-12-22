//! Pilot a single before-board encoding on replicated, common-world reply scores.
#[path = "admission_fit/bench.rs"]
mod bench;
#[path = "admission_fit/labels.rs"]
mod labels;
use anyhow::{Context, Result, ensure};
use crab_arena::factual;
use crab_core::{
    movegen::{Action, Kwg},
    player::View,
};
use crab_inference::searched_reply::{
    Query,
    admission::{Admission, Pair},
};
use rand::{SeedableRng, rngs::StdRng, seq::SliceRandom};
use serde::Deserialize;
use std::{
    fs,
    io::{BufRead, BufReader},
    path::Path,
    time::Instant,
};

#[derive(Deserialize)]
struct Candidate {
    action: Vec<serde_json::Value>,
}
impl Candidate {
    fn action(&self) -> Result<Action> {
        Ok(match self.action.as_slice() {
            [kind, slots] if kind == "place" => {
                Action::Place(serde_json::from_value(slots.clone())?)
            }
            [kind, rack] if kind == "exchange" => {
                Action::Exchange(serde_json::from_value(rack.clone())?)
            }
            [kind] if kind == "pass" => Action::Pass,
            _ => anyhow::bail!("invalid dense-reply action"),
        })
    }
}
#[derive(Deserialize)]
struct Moment {
    mean: f32,
    n: usize,
}
#[derive(Deserialize)]
struct Target {
    reply_score: Moment,
    no_reply_worlds: usize,
}
#[derive(Deserialize)]
struct Row {
    schema: String,
    seed: u64,
    leg: u8,
    ply: u16,
    policy_eligible: bool,
    bag: usize,
    scoreless: u8,
    board: Vec<u8>,
    rack: [u8; 27],
    scores: [i32; 2],
    candidates: [Candidate; 2],
    targets: [Target; 2],
}
fn load(path: &Path, lex: &Kwg) -> Result<(Vec<Pair>, Vec<Pair>)> {
    let mut train = vec![];
    let mut dev = vec![];
    let mut seen = std::collections::HashSet::new();
    for line in BufReader::new(fs::File::open(path)?).lines() {
        let row: Row = serde_json::from_str(&line?)?;
        ensure!(
            row.schema == "dense-pair-target-v1" && row.policy_eligible,
            "ineligible source"
        );
        if row.bag < 8 || row.scoreless >= 5 {
            continue;
        }
        ensure!(seen.insert((row.seed, row.leg, row.ply)), "duplicate root");
        ensure!(
            row.targets.iter().all(|t| t.no_reply_worlds == 0
                && t.reply_score.n == 128
                && t.reply_score.mean.is_finite()),
            "incomplete reply target"
        );
        let board = row
            .board
            .try_into()
            .map_err(|_| anyhow::anyhow!("board length"))?;
        let mut unseen = [0; 27];
        for t in crab_inference::fixture::unseen(&board, &row.rack) {
            unseen[t as usize] += 1;
        }
        let size = unseen
            .iter()
            .copied()
            .map(usize::from)
            .sum::<usize>()
            .checked_sub(row.bag)
            .context("bag")?;
        ensure!(size <= 7);
        let v = View {
            board,
            rack: row.rack,
            unseen,
            opponent_rack_size: size,
            scores: row.scores,
            scoreless: row.scoreless,
            last: None,
        };
        let actions = [row.candidates[0].action()?, row.candidates[1].action()?];
        let pair = Pair {
            board: Query::new(lex, &v),
            actions,
            gap: row.targets[0].reply_score.mean - row.targets[1].reply_score.mean,
        };
        if row.seed % 5 == 0 {
            dev.push(pair);
        } else {
            train.push(pair);
        }
    }
    ensure!(!train.is_empty() && !dev.is_empty());
    Ok((train, dev))
}
fn main() -> Result<()> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    if let [cmd, dir, graph, checkpoint] = args.as_slice()
        && matches!(cmd.as_str(), "bench-root" | "bench-racks")
    {
        return bench::run(cmd, dir.as_ref(), graph.as_ref(), checkpoint.as_ref());
    }
    if let [cmd, dir, graph, checkpoint] = args.as_slice()
        && cmd == "grade"
    {
        ensure!(factual::digest(graph.as_ref())? == factual::GRAPH);
        let lex = Kwg::from_bytes(&fs::read(graph)?).map_err(anyhow::Error::msg)?;
        let model = Admission::load(checkpoint.as_ref()).map_err(anyhow::Error::msg)?;
        return labels::grade(dir.as_ref(), &lex, &model);
    }
    if let [cmd, dir, graph, leaves, worlds, out] = args.as_slice()
        && cmd == "labels"
    {
        return labels::generate(
            dir.as_ref(),
            graph.as_ref(),
            leaves.as_ref(),
            worlds.parse()?,
            out.as_ref(),
        );
    }
    let [kwg, release, dest, epochs, batch, sidecars @ ..] = args.as_slice() else {
        anyhow::bail!("KWG RELEASE NEW_OUTPUT EPOCHS BATCH [TRAIN_LABELS DEV_LABELS]")
    };
    let epochs: usize = epochs.parse()?;
    let batch: usize = batch.parse()?;
    ensure!(epochs > 0 && (1..=512).contains(&batch));
    let dir = Path::new(release);
    ensure!(factual::digest(kwg.as_ref())? == factual::GRAPH);
    let lex = Kwg::from_bytes(&fs::read(kwg)?).map_err(anyhow::Error::msg)?;
    let (train, dev, digest) = match sidecars {
        [] => {
            let manifest: serde_json::Value =
                serde_json::from_slice(&fs::read(dir.join("manifest.json"))?)?;
            let file = "replication-targets.jsonl";
            let digest = factual::digest(&dir.join(file))?;
            ensure!(manifest["files"][file]["sha256"] == digest);
            let (train, dev) = load(&dir.join(file), &lex)?;
            (train, dev, serde_json::json!(digest))
        }
        [train, dev] => (
            labels::load(&dir.join("train"), train.as_ref(), &lex, "train")?,
            labels::load(&dir.join("dev"), dev.as_ref(), &lex, "dev")?,
            serde_json::json!([
                factual::digest(train.as_ref())?,
                factual::digest(dev.as_ref())?
            ]),
        ),
        _ => anyhow::bail!("expected train and development sidecars"),
    };
    let mut rng = StdRng::seed_from_u64(869231);
    let mut order: Vec<_> = train.iter().collect();
    let valid: Vec<_> = dev.iter().collect();
    let mut model = Admission::new(869231).map_err(anyhow::Error::msg)?;
    Admission::audit(
        train
            .iter()
            .find(|p| p.gap.abs() > 1.)
            .context("no decisive pair")?,
    )
    .map_err(anyhow::Error::msg)?;
    fs::create_dir(dest)?;
    let baseline = dev.iter().map(|p| f64::from(p.gap).powi(2)).sum::<f64>() / dev.len() as f64;
    println!(
        "{}",
        serde_json::json!({"target_sha256":digest,"train":train.len(),"dev":dev.len(),"zero_gap_mse":baseline,"batch":batch})
    );
    // Keep collecting the learning curve after the common checkpoint deadline.
    let budget: Option<f64> = std::env::var("CRAB_ADMISSION_SELECT_SECONDS")
        .ok()
        .map(|value| value.parse())
        .transpose()?;
    ensure!(budget.is_none_or(|s| s.is_finite() && s > 0.));
    let mut fit_start = None;
    let mut best = baseline;
    for epoch in 0..=epochs {
        let start = Instant::now();
        if epoch == 1 {
            fit_start = Some(start);
        }
        let start_ms = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)?
            .as_millis();
        if epoch > 0 {
            order.shuffle(&mut rng);
            for chunk in order.chunks(batch) {
                model
                    .batch(chunk, Some(0.0003))
                    .map_err(anyhow::Error::msg)?;
            }
            model.synchronize().map_err(anyhow::Error::msg)?;
        }
        let end_ms = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)?
            .as_millis();
        let elapsed = start.elapsed().as_secs_f64();
        let mut sse = 0.;
        for chunk in valid.chunks(batch) {
            let pred = model.batch(chunk, None).map_err(anyhow::Error::msg)?;
            for (p, y) in chunk.iter().zip(pred) {
                sse += f64::from(p.gap - y).powi(2);
            }
        }
        let mse = sse / dev.len() as f64;
        ensure!(mse.is_finite());
        let validated_s = fit_start.map(|start| start.elapsed().as_secs_f64());
        println!(
            "{}",
            serde_json::json!({"epoch":epoch,"validated_s":validated_s,"train_s":elapsed,"train_start_unix_ms":start_ms,"train_end_unix_ms":end_ms,"examples_per_s":(epoch>0).then(||train.len() as f64/elapsed),"dev_gap_mse":mse})
        );
        let within_budget = budget.is_none_or(|limit| validated_s.unwrap_or_default() <= limit);
        if (epoch == 0 && budget.is_some()) || (epoch > 0 && mse < best && within_budget) {
            best = mse;
            let temp = tempfile::NamedTempFile::new_in(dest)?;
            model.save(temp.path()).map_err(anyhow::Error::msg)?;
            temp.persist(Path::new(dest).join("best.crabad"))?;
        }
    }
    Ok(())
}
