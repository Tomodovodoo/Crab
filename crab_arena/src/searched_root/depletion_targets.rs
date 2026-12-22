//! Proof-backed afterboard distributions when a placement empties a two-tile
//! bag. Both actors know both racks after the draw. Each solved terminal spread
//! can be shifted to a new scoreboard without repeating the minimax search.
use crate::{cf_shard::Key, factual};
use anyhow::{Result, ensure};
use crab_core::{
    klv::Klv,
    lanes::apply_place,
    movegen::{Action, Kwg},
    player::{
        View, endgame,
        searched_settlement::{Deals, Policy},
        shortlist,
    },
};
use rand::{SeedableRng, rngs::StdRng, seq::SliceRandom};
use rayon::prelude::*;
use serde_json::json;
use std::{
    collections::HashSet,
    fs,
    io::{BufWriter, Write},
    path::Path,
    time::{Duration, Instant},
};

pub fn run(args: &[String]) -> Result<()> {
    let (args, first) = match args {
        [args @ .., flag, index] if flag == "--from-index" => (args, index.parse::<usize>()?),
        args => (args, 0),
    };
    let [kwg, leaves, facts, split, count, cap, threads, out] = args else {
        anyhow::bail!(
            "depletion-targets KWG KLV FACTUAL SPLIT ROOTS NODES_PER_DRAW|wdl:NODES|d6 WORKERS NEW_JSONL [--from-index N]"
        )
    };
    let count: usize = count.parse()?;
    let match_cap = cap.strip_prefix("wdl:");
    let cap = if cap == "d6" {
        None
    } else {
        Some(match_cap.unwrap_or(cap).parse::<u64>()?)
    };
    let threads: usize = threads.parse()?;
    ensure!(
        first < count
            && cap != Some(0)
            && threads > 0
            && factual::digest(kwg.as_ref())? == factual::GRAPH
    );
    let lex = Kwg::from_bytes(&fs::read(kwg)?).map_err(anyhow::Error::msg)?;
    let klv = Klv::from_bytes(&fs::read(leaves)?).map_err(anyhow::Error::msg)?;
    let mut roots = vec![];
    factual::read(facts.as_ref(), split, |r| {
        if r.eligible && r.input.bag == 2 && r.input.scoreless < 5 && r.input.opponent_count > 0 {
            roots.push(r);
        }
        Ok(())
    })?;
    roots.shuffle(&mut StdRng::seed_from_u64(193076));
    let mut seeds = HashSet::new();
    let mut identities = HashSet::new();
    let mut positions = vec![];
    for r in roots {
        if seeds.contains(&r.seed) {
            continue;
        }
        let v = r.input.view();
        let pair: Vec<_> = shortlist(&lex, &klv, &v, 16)
            .into_iter()
            .filter(|c| {
                matches!(c.action, Action::Place(_))
                    && c.action.consumed().iter().sum::<u8>() >= 2
                    && c.score > 0
            })
            .take(2)
            .collect();
        if pair.len() == 2 && identities.insert(r.input.identity()) {
            seeds.insert(r.seed);
            positions.push((r, pair));
            if positions.len() == count {
                break;
            }
        }
    }
    ensure!(positions.len() == count);
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(threads)
        .build()?;
    let mut log = BufWriter::new(fs::File::create_new(out)?);
    let schema = if match_cap.is_some() {
        "bag-two-proved-wdl-v1"
    } else if cap.is_some() {
        "bag-two-proved-distribution-v1"
    } else {
        "bag-two-native-d6-v1"
    };
    writeln!(
        log,
        "{}",
        json!({"schema":schema,"roots":count,"first_index":first,"split":split,"node_cap":cap,"facts":factual::digest(&Path::new(facts).join("manifest.json"))?,"klv":factual::digest(leaves.as_ref())?,"binary":factual::digest(&std::env::current_exe()?)?})
    )?;
    for (r, pair) in positions.into_iter().skip(first) {
        let v = r.input.view();
        let mut draws = vec![];
        for a in 0..27 {
            for b in a..27 {
                let (na, nb) = (u32::from(v.unseen[a]), u32::from(v.unseen[b]));
                let mass = if a == b {
                    na * na.saturating_sub(1) / 2
                } else {
                    na * nb
                };
                if mass > 0 {
                    draws.push((a, b, mass));
                }
            }
        }
        let unseen = v.opponent_rack_size + 2;
        ensure!(draws.iter().map(|d| d.2 as usize).sum::<usize>() == unseen * (unseen - 1) / 2);
        let start = Instant::now();
        let mut arms = vec![];
        let deals = cap.is_none().then(|| Deals::new(&lex, &v));
        for candidate in pair {
            let action = candidate.action;
            let score = candidate.score;
            let prior = candidate.prior;
            if let Some(deals) = &deals {
                let mut outcomes = vec![];
                let margin = f64::from(v.scores[0] - v.scores[1]);
                for &(a, b, mass) in &draws {
                    let deal = deals
                        .final_order(&[a as u8, b as u8])
                        .expect("positive draw mass");
                    let fork = deals.fork(&deal).play(&candidate);
                    let (location, scale, _) = fork.cutoff_logistic(&klv, 5);
                    let mp = if scale == 0. {
                        if location > 0. {
                            1.
                        } else if location < 0. {
                            0.
                        } else {
                            0.5
                        }
                    } else {
                        1. / (1. + (-location / scale).exp())
                    };
                    ensure!(
                        (mp - fork.cutoff(&klv, 5)).abs() < 1e-12,
                        "native D6 parity"
                    );
                    let settled = fork
                        .settle(&klv, Policy::Greedy, 1, 1)
                        .map_err(anyhow::Error::msg)?;
                    outcomes.push((
                        a,
                        b,
                        mass,
                        location - margin,
                        scale,
                        settled.spread - (v.scores[0] - v.scores[1]),
                    ));
                }
                arms.push(json!({"action":Key::from(action),"score":score,"equity":prior,"draws":outcomes}));
                continue;
            }
            let cap = cap.expect("proof run");
            let Action::Place(slots) = action else {
                unreachable!()
            };
            let board = apply_place(&v.board, &slots);
            let used = action.consumed();
            let keep: crab_core::Rack = std::array::from_fn(|i| v.rack[i] - used[i]);
            let outcomes = pool.install(|| {
                draws
                    .par_iter()
                    .map(|&(a, b, mass)| -> Result<_> {
                        let mut opp = v.unseen;
                        let mut mine = keep;
                        for tile in [a, b] {
                            opp[tile] -= 1;
                            mine[tile] += 1;
                        }
                        let child = View {
                            board,
                            rack: opp,
                            unseen: mine,
                            opponent_rack_size: mine.iter().map(|&x| x as usize).sum(),
                            scores: [v.scores[1], v.scores[0] + score],
                            scoreless: 0,
                            last: None,
                        };
                        let deadline = Instant::now() + Duration::from_secs(600);
                        if match_cap.is_some() {
                            let proof = endgame::solve_match_capped(&lex, &child, deadline, cap);
                            ensure!(
                                Instant::now() < deadline,
                                "wall guard invalidated WDL solve"
                            );
                            let mover = proof.outcome.map(|v| v.reverse() as i32);
                            return Ok((a, b, mass, mover, proof.nodes));
                        }
                        let solved = endgame::solve_capped(&lex, &child, deadline, cap);
                        ensure!(
                            Instant::now() < deadline,
                            "wall guard invalidated node-capped solve"
                        );
                        // Store the root mover's terminal spread relative to the PRE-move
                        // score margin. This includes the points from the forced play.
                        let swing = solved
                            .solved
                            .then_some(-solved.spread - (v.scores[0] - v.scores[1]));
                        Ok((a, b, mass, swing, solved.nodes))
                    })
                    .collect::<Result<Vec<_>>>()
            })?;
            arms.push(
                json!({"action":Key::from(action),"score":score,"equity":prior,"draws":outcomes}),
            );
        }
        writeln!(
            log,
            "{}",
            json!({"seed":r.seed,"leg":r.leg,"ply":r.ply,"identity":factual::identity(&v.board,&v.rack,r.input.scores,r.input.bag,r.input.scoreless),"before_margin":v.scores[0]-v.scores[1],"arms":arms,"seconds":start.elapsed().as_secs_f64()})
        )?;
        log.flush()?;
    }
    Ok(())
}
