use anyhow::{Context, Result, ensure};
use crab_arena::{factual, searched_root::Group};
use crab_core::{
    klv::Klv,
    movegen::Kwg,
    player::searched_settlement::{Deals, Policy},
};
use crab_inference::net2;
use rayon::prelude::*;
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::{
    collections::HashSet,
    fs,
    io::{BufRead, BufReader},
    path::Path,
    time::{Duration, Instant},
};

/// Matched-clock development replay. Selection only reads the frozen pilot validation shards.
pub fn run(args: &[String]) -> Result<()> {
    let [source, split, kwg, klv, q50k, weights, roots, ms] = args else {
        anyhow::bail!("rack-replay TRAIN_SOURCE PILOT_SPLIT KWG KLV Q50K CRITIC ROOTS TURN_MS")
    };
    let n: usize = roots.parse()?;
    let ms: u64 = ms.parse()?;
    ensure!(n > 0 && n % 3 == 0 && ms > 0);
    ensure!(
        factual::digest(kwg.as_ref())? == factual::GRAPH
            && factual::digest(q50k.as_ref())?
                == "172465f36b0b2cbd644995984268a9c5e4c7c0642d9ed2d896fbbc69e8028c4e"
            && factual::digest(klv.as_ref())?
                == "8ff8db0d2eacf3482041e6dd51957bdc0ccc777184f91ea29d868c253c45fa03"
    );
    let lex = Kwg::from_bytes(&fs::read(kwg)?).map_err(anyhow::Error::msg)?;
    let klv = Klv::from_bytes(&fs::read(klv)?).map_err(anyhow::Error::msg)?;
    let net = net2::Net::from_bytes(&fs::read(q50k)?).map_err(anyhow::Error::msg)?;
    let arms = [
        super::rack_placement::Placement::new(None, 12)?,
        super::rack_placement::Placement::new(Some(weights.as_ref()), 12)?,
    ];
    let plan: Value = serde_json::from_slice(&fs::read(split)?)?;
    let valid: HashSet<u64> = serde_json::from_value(plan["validation_seeds"].clone())?;
    let dir = Path::new(source);
    let release: Value = serde_json::from_slice(&fs::read(dir.join("release.json"))?)?;
    let mut counts = [0usize; 3];
    let mut seen = HashSet::new();
    let grader = rayon::ThreadPoolBuilder::new().num_threads(12).build()?;
    for name in plan["validation"]["files"]
        .as_object()
        .context("split")?
        .keys()
    {
        let part = name.strip_suffix(".jsonl").context("part suffix")?;
        let i: usize = part.strip_prefix("part-").context("part prefix")?.parse()?;
        let receipt = dir.join(part).join("receipt.json");
        ensure!(factual::digest(&receipt)? == release["parts"][i]["receipt"]);
        let hashes: Value = serde_json::from_slice(&fs::read(receipt)?)?;
        let path = dir.join(part).join("groups.jsonl");
        ensure!(hashes["sha256"] == factual::digest(&path)?);
        for line in BufReader::new(fs::File::open(path)?).lines() {
            let g: Group = serde_json::from_str(&line?)?;
            let stratum = match g.bag {
                8..=15 => 0,
                16..=30 => 1,
                31.. => 2,
                _ => continue,
            };
            if !valid.contains(&g.seed) || counts[stratum] >= n / 3 || !seen.insert(g.seed) {
                continue;
            }
            counts[stratum] += 1;
            let (view, _) = g.view_and_candidates()?;
            let mut prefix = Sha256::new();
            prefix.update(b"rack-replay-256-v1");
            prefix.update(g.identity);
            let draw = |i: u64| {
                let mut h = prefix.clone();
                h.update(i.to_le_bytes());
                u64::from_le_bytes(h.finalize()[..8].try_into().unwrap())
            };
            let seed = draw(0);
            let mut picks = vec![None, None];
            let mut traces = [Value::Null, Value::Null];
            for arm in if seen.len() % 2 == 0 { [1, 0] } else { [0, 1] } {
                let start = Instant::now();
                let (field, _) = super::crab::q50k_field(&lex, &klv, &net, &view, g.bag.into(), 16);
                let (choice, prior) = arms[arm].choose(
                    &lex,
                    &klv,
                    &view,
                    field,
                    seed,
                    start + Duration::from_millis(ms),
                )?;
                let wall = start.elapsed();
                traces[arm] = json!({"elapsed_us":wall.as_micros(),"rounds":choice.rounds,"candidate_worlds":choice.candidates.iter().map(|c|c.samples).sum::<u64>(),"prior":prior});
                picks[arm] = Some(choice.candidates[0].clone());
            }
            let a = picks[0].take().unwrap();
            let b = picks[1].take().unwrap();
            let changed = a.action != b.action;
            let twice_delta = if changed {
                let deals = Deals::new(&lex, &view);
                grader.install(|| {
                    (1..=256)
                        .into_par_iter()
                        .map(|j| -> Result<i32> {
                            let world = deals.fork(&deals.sample(draw(j)));
                            let settle = |c| {
                                world
                                    .play(c)
                                    .settle(&klv, Policy::Greedy, 1, 1)
                                    .map(|s| s.spread.signum())
                                    .map_err(anyhow::Error::msg)
                            };
                            Ok(settle(&b)? - settle(&a)?)
                        })
                        .sum::<Result<i32>>()
                })?
            } else {
                0
            };
            println!(
                "{}",
                json!({"seed":g.seed,"leg":g.leg,"ply":g.ply,"bag":g.bag,"changed":changed,"twice_delta":twice_delta,"deals":256,"turn_ms":ms,"traces":traces})
            );
        }
    }
    ensure!(seen.len() == n, "insufficient roots in requested strata");
    Ok(())
}
