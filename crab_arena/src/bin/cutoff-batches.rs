//! Measure the batch shape and exact-board reuse of the six-ply rollout.
use anyhow::{Result, ensure};
use crab_arena::factual;
use crab_core::{
    klv::Klv,
    movegen::Kwg,
    player::cutoff::{
        Allocation, Evaluation, RolloutSchedule, deep_candidates, search_batched_waves,
    },
};
use serde_json::json;
use std::{
    collections::{HashMap, HashSet},
    fs::{self, File},
    io::{BufReader, Read},
    path::Path,
    time::{Duration, Instant},
};

fn main() -> Result<()> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    let [path, graph, leaves, roots, worlds, workers] = args.as_slice() else {
        anyhow::bail!("cutoff-batches FACTUAL_ROWS NWL23_KWG NWL23_KLV ROOTS WORLDS WORKERS");
    };
    let roots: usize = roots.parse()?;
    let worlds: u64 = worlds.parse()?;
    let workers: usize = workers.parse()?;
    ensure!(
        roots > 0 && roots % 3 == 0 && worlds > 0 && workers > 0,
        "root count must divide evenly among bag strata"
    );
    ensure!(factual::digest(Path::new(graph))? == factual::GRAPH);
    ensure!(
        factual::digest(Path::new(leaves))?
            == "8ff8db0d2eacf3482041e6dd51957bdc0ccc777184f91ea29d868c253c45fa03"
    );
    let kwg = Kwg::from_bytes(&fs::read(graph)?).map_err(anyhow::Error::msg)?;
    let klv = Klv::from_bytes(&fs::read(leaves)?).map_err(anyhow::Error::msg)?;
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(workers)
        .build()?;
    let mut reader = BufReader::new(File::open(path)?);
    let mut seeds = HashSet::new();
    let mut by_bag = [0usize; 3];
    while seeds.len() < roots {
        let mut bytes = [0; factual::WIDTH];
        reader.read_exact(&mut bytes)?;
        let r = factual::decode(&bytes)?;
        let stratum = match r.input.bag {
            8..=15 => 0,
            16..=30 => 1,
            31.. => 2,
            _ => continue,
        };
        if !r.eligible
            || r.input.scoreless >= 5
            || by_bag[stratum] >= roots / 3
            || !seeds.insert(r.seed)
        {
            continue;
        }
        by_bag[stratum] += 1;
        let view = r.input.view();
        let start = Instant::now();
        let field = deep_candidates(&kwg, &klv, &view);
        let arms = field.len();
        let mut boards = HashMap::new();
        let mut queries = HashSet::new();
        let mut cross_wave = 0;
        let mut batches = Vec::new();
        let choice = search_batched_waves(
            &kwg,
            &klv,
            &view,
            field,
            r.seed,
            start + Duration::from_secs(300),
            worlds,
            &pool,
            RolloutSchedule {
                batch_size: 64,
                total_plies: 6,
                allocation: Allocation::SuccessiveHalving,
            },
            Evaluation::Learned,
            |leaf, p| {
                (
                    leaf,
                    crab_inference::searched_reply::Query::public_cells(p, &leaf.board),
                )
            },
            |rows, _, mp, wave| {
                let mut batch = HashSet::new();
                for (row, packed) in rows {
                    batch.insert(packed);
                    let prior_wave = boards.entry(*packed).or_insert(wave);
                    if *prior_wave < wave {
                        cross_wave += 1;
                    }
                    queries.insert((
                        row.board,
                        row.kept,
                        row.unseen,
                        row.scores,
                        row.bag,
                        row.scoreless,
                        row.next,
                        row.baseline.to_bits(),
                    ));
                    mp.push(row.corrected_mp(Default::default()) as f32);
                }
                batches.push((wave, rows.len(), batch.len()));
                true
            },
        );
        ensure!(choice.rounds == worlds, "incomplete fixed-work search");
        println!(
            "{}",
            json!({"seed":r.seed,"leg":r.leg,"ply":r.ply,"bag":r.input.bag,
            "arms":arms,"worlds":worlds,"wave_rows_unique_public_inputs":batches,"distinct_private_queries":queries.len(),"rows_reusing_prior_wave":cross_wave,
            "distinct_boards":boards.len(),"seconds_with_diagnostics":start.elapsed().as_secs_f64()})
        );
    }
    Ok(())
}
