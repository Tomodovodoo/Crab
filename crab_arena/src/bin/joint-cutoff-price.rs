use anyhow::{Result, ensure};
use crab_arena::{factual, joint_shard::Shard};
use crab_core::movegen::{Kwg, Prepared};
use crab_inference::{
    joint_cutoff::{JointModel, private_inputs},
    searched_reply::Query,
    spatial::Precision,
};
use serde_json::json;
use std::{collections::HashMap, fs, path::Path, time::Instant};

fn main() -> Result<()> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    let [checkpoint, graph, dev, reps] = args.as_slice() else {
        anyhow::bail!("joint-cutoff-price CHECKPOINT KWG DEV_SHARD REPETITIONS")
    };
    let reps: usize = reps.parse()?;
    let shard = Shard::open(dev.as_ref(), "dev")?;
    ensure!(
        reps > 0
            && shard.rows().len() >= 256
            && factual::digest(Path::new(graph))? == factual::GRAPH
    );
    let kwg = Kwg::from_bytes(&fs::read(graph)?).map_err(anyhow::Error::msg)?;
    let net = JointModel::load(checkpoint.as_ref(), Precision::F16).map_err(anyhow::Error::msg)?;
    for n in [16, 64, 256] {
        let mut samples = Vec::new();
        for rep in 0..=reps {
            let start = Instant::now();
            let offset = rep * n % (shard.rows().len() - n + 1);
            let rows = &shard.rows()[offset..offset + n];
            let mut map = HashMap::new();
            let mut cells = Vec::new();
            let mut idx = Vec::new();
            let mut private = Vec::new();
            for leaf in rows {
                let index = map.entry(&leaf.board).or_insert_with(|| {
                    let i = cells.len() as i32;
                    let prepared = Prepared::new(&kwg, &leaf.board);
                    cells.push(Query::public_cells(&prepared, &leaf.board));
                    i
                });
                idx.push(*index);
                private.push(private_inputs(leaf));
            }
            let encoded = start.elapsed();
            let bank = if net.reusable_board_bank() {
                Some(net.bank(&cells).map_err(anyhow::Error::msg)?)
            } else {
                None
            };
            let pred = match &bank {
                Some(b) => b.query(&idx, &private),
                None => net.predict(&cells, &idx, &private),
            }
            .map_err(anyhow::Error::msg)?;
            net.synchronize().map_err(anyhow::Error::msg)?;
            let elapsed = start.elapsed();
            ensure!(pred.iter().all(|v| v.is_finite()));
            let cached_us = if let Some(bank) = bank {
                let read_start = Instant::now();
                let repeated = bank.query(&idx, &private).map_err(anyhow::Error::msg)?;
                net.synchronize().map_err(anyhow::Error::msg)?;
                ensure!(pred == repeated);
                Some(read_start.elapsed().as_micros())
            } else {
                None
            };
            if rep > 0 {
                samples.push(
                    json!({"boards":cells.len(),"prepare_us":encoded.as_micros(),
                    "cold_total_us":elapsed.as_micros(),"resident_requery_us":cached_us}),
                );
            }
        }
        println!("{}", json!({"rows":n,"repetitions":samples}));
    }
    Ok(())
}
