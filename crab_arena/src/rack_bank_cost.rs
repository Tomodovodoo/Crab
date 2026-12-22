use anyhow::{Result, ensure};
use crab_arena::{factual, searched_root::root_input};
use crab_core::{
    klv::Klv,
    movegen::{self, Kwg},
    player::searched_settlement::Deals,
};
use crab_inference::{
    net2,
    searched_reply::Query,
    spatial::{Precision, rack_bank::RackCritic},
};
use std::{
    collections::HashSet,
    fs,
    io::{BufReader, Read},
    time::Instant,
};

pub fn run(args: &[String]) -> Result<()> {
    if matches!(args,[mode] if mode=="audit") {
        println!(
            "{}",
            serde_json::to_string(
                &crab_inference::spatial::rack_bank::audit().map_err(anyhow::Error::msg)?
            )?
        );
        return Ok(());
    }
    let [rows, graph, leaves, checkpoint, spec] = args else {
        anyhow::bail!("rack-bank-cost TRAIN_ROWS KWG KLV Q50K SPEC")
    };
    ensure!(factual::digest(graph.as_ref())? == factual::GRAPH);
    ensure!(
        factual::digest(checkpoint.as_ref())?
            == "172465f36b0b2cbd644995984268a9c5e4c7c0642d9ed2d896fbbc69e8028c4e"
    );
    ensure!(
        factual::digest(leaves.as_ref())?
            == "8ff8db0d2eacf3482041e6dd51957bdc0ccc777184f91ea29d868c253c45fa03"
    );
    let lex = Kwg::from_bytes(&fs::read(graph)?).map_err(anyhow::Error::msg)?;
    let klv = Klv::from_bytes(&fs::read(leaves)?).map_err(anyhow::Error::msg)?;
    let net = net2::Net::from_bytes(&fs::read(checkpoint)?).map_err(anyhow::Error::msg)?;
    let critic = RackCritic::new(spec, Precision::F16).map_err(anyhow::Error::msg)?;
    let mut reader = BufReader::new(fs::File::open(rows)?);
    let mut seeds = HashSet::new();
    let mut strata = [0usize; 3];
    while seeds.len() < 12 {
        let mut raw = [0; factual::WIDTH];
        reader.read_exact(&mut raw)?;
        let row = factual::decode(&raw)?;
        let i = &row.input;
        let stratum = match i.bag {
            8..=15 => 0,
            16..=30 => 1,
            31.. => 2,
            _ => continue,
        };
        if !row.eligible
            || row.seed % 10 >= 8
            || i.scoreless >= 5
            || strata[stratum] >= 4
            || !seeds.insert(row.seed)
        {
            continue;
        }
        strata[stratum] += 1;
        let view = i.view();
        for turn in 0..3 {
            let racks = [64, 128, 512][(seeds.len() + turn) % 3];
            let start = Instant::now();
            let (field, legal) = super::crab::q50k_field(&lex, &klv, &net, &view, i.bag.into(), 16);
            let shortlist = start.elapsed();
            let mut boards = Vec::new();
            let mut contexts = Vec::new();
            for candidate in &field {
                let (board, context, _) = root_input(i, candidate.action, candidate.score)?;
                boards.push(Query::public_cells(
                    &movegen::Prepared::new(&lex, &board),
                    &board,
                ));
                contexts.push(context);
            }
            let deals = Deals::new(&lex, &view);
            let sampled: Vec<_> = (0..racks)
                .map(|j| deals.sample(row.seed.wrapping_add(j as u64)).responder)
                .collect();
            let packed = start.elapsed();
            let pred = critic
                .predict(&boards, &contexts, &sampled)
                .map_err(anyhow::Error::msg)?;
            ensure!(pred.len() == field.len() * racks * 2 && pred.iter().all(|v| v.is_finite()));
            let choice = pred
                .chunks_exact(racks * 2)
                .map(|v| {
                    v.chunks_exact(2)
                        .map(|p| 1. / (1. + (-p[0]).exp()))
                        .sum::<f32>()
                })
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(&b.1))
                .unwrap()
                .0;
            let wall = start.elapsed();
            println!(
                "{}",
                serde_json::json!({"seed":row.seed,"ply":row.ply,"bag":i.bag,"candidates":field.len(),"legal":legal,"racks":racks,"shortlist_us":shortlist.as_micros(),"pack_us":(packed-shortlist).as_micros(),"predict_and_reduce_us":(wall-packed).as_micros(),"wall_us":wall.as_micros(),"synthetic_choice":choice})
            );
        }
    }
    Ok(())
}
