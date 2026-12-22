use super::{Match, game_with_observer};
use anyhow::{Context, Result, ensure};
use crab_arena::{factual, policy_search};
use crab_core::{
    klv::Klv,
    movegen::Kwg,
    player::{
        Candidate, View, cutoff,
        searched_settlement::{Deals, Policy},
        shortlist,
    },
};
use crab_inference::spatial::{Net, Precision};
use rand::{RngCore, SeedableRng, rngs::StdRng};
use rayon::prelude::*;
use serde_json::json;
use std::{
    collections::HashSet,
    fs,
    io::Write,
    path::Path,
    time::{Duration, Instant},
};

/// Replay one randomly indexed eligible Crab decision per archived physical
/// pair. All selectors see the same recorded deadline and fresh appraisal tape.
pub(super) fn run(args: &[String], move_value: bool) -> Result<()> {
    let [kwg, leaves, weights, out, threads, worlds, paths @ ..] = args else {
        anyhow::bail!("policy-panel KWG KLV WEIGHTS NEW_JSONL THREADS WORLDS PAIR_JSON...")
    };
    let (threads, worlds): (usize, usize) = (threads.parse()?, worlds.parse()?);
    ensure!(threads > 0 && worlds > 0 && paths.len() >= 2);
    let graph = factual::digest(kwg.as_ref())?;
    ensure!(graph == factual::GRAPH);
    let lex = Kwg::from_bytes(&fs::read(kwg)?).map_err(anyhow::Error::msg)?;
    let klv = Klv::from_bytes(&fs::read(leaves)?).map_err(anyhow::Error::msg)?;
    enum Model {
        Admission(Net),
        Value(crab_inference::spatial::rack_bank::move_value::MoveValue),
    }
    let net = if move_value {
        Model::Value(
            crab_inference::spatial::rack_bank::move_value::MoveValue::load(
                Path::new(weights),
                Precision::F16,
            )
            .map_err(anyhow::Error::msg)?,
        )
    } else {
        Model::Admission(Net::load(Path::new(weights), Precision::F16).map_err(anyhow::Error::msg)?)
    };
    let learned_arm = if move_value {
        "two_ply_move_value"
    } else {
        "searched_policy_union"
    };
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(threads)
        .build()?;
    lex.word_map();
    let mut log = fs::File::create_new(out)?;
    let mut seeds = HashSet::new();
    writeln!(
        log,
        "{}",
        json!({"executable":factual::digest(&std::env::current_exe()?)?,"checkpoint":factual::digest(weights.as_ref())?,"roots":paths.len(),"worlds":worlds,"threads":threads,"arms":["native64","width_matched_static",learned_arm],"judges":["greedy","searched"],"klv":factual::digest(leaves.as_ref())?})
    )?;
    let mut grading = Vec::new();
    for (ordinal, path) in paths.iter().enumerate() {
        let pair: Match = serde_json::from_slice(&fs::read(path)?)?;
        ensure!(
            pair.kwg_sha256 == graph
                && seeds.insert(pair.seed)
                && pair.clock_ns == 12_000_000_000
                && pair.players[0].starts_with("crab")
                && matches!(pair.players[1].as_str(), "macondo" | "magpie")
        );
        let leg = (pair.seed % 2) as usize;
        let game = &pair.games[leg];
        let mut panel_rng = StdRng::seed_from_u64(pair.seed ^ 0xa2693487);
        let eligible: Vec<_> = game
            .turns
            .iter()
            .enumerate()
            .filter(|(_, t)| {
                t.actor == 0
                    && t.bag_count >= if move_value { 22 } else { 8 }
                    && (!move_value
                        || t.cgp
                            .split_whitespace()
                            .nth(3)
                            .and_then(|s| s.parse::<u8>().ok())
                            .is_some_and(|n| n < 4))
                    && t.row.is_some()
                    && t.budget_ms.is_some_and(|x| x > 0)
            })
            .map(|(ply, _)| ply)
            .collect();
        ensure!(!eligible.is_empty());
        let pick = eligible[panel_rng.next_u64() as usize % eligible.len()];
        let mut position = None;
        let mut ply = 0;
        game_with_observer(&pair, leg, &lex, None, Some(game), |obs, _, _| {
            if ply == pick {
                position = Some(View::of(obs));
            }
            ply += 1;
            Ok(())
        })?;
        let v = position.context("unreplayed turn")?;
        let t = &game.turns[pick];
        ensure!(v.scoreless < 5);
        // Warm before the three timed arms. The width control gets the exact
        // neural union cardinality for free. The playing arm pays for selection.
        let neural_field = match &net {
            Model::Admission(net) => policy_search::root_field(net, &lex, &klv, &v, t.bag_count)?.0,
            Model::Value(net) => {
                crab_arena::move_value_search::root_field(net, &lex, &klv, &v, t.bag_count)?.0
            }
        };
        let width = neural_field.len();
        let static_field = shortlist(&lex, &klv, &v, width);
        let new_actions: Vec<_> = neural_field
            .iter()
            .filter(|c| !static_field.iter().any(|s| s.action == c.action))
            .map(|c| c.action)
            .collect();
        let duration = Duration::from_millis(t.budget_ms.unwrap());
        let seed = panel_rng.next_u64();
        let mut picks = [None; 3];
        let mut work = [(0., 0, 0); 3];
        for j in 0..3 {
            let arm = (ordinal + j) % 3;
            let start = Instant::now();
            let until = start + duration;
            let choice = if arm == 2 {
                match &net {
                    Model::Value(net) => crab_arena::move_value_search::turn(
                        net,
                        &lex,
                        &klv,
                        &v,
                        t.bag_count,
                        seed,
                        until,
                        u64::MAX,
                        &pool,
                    )?,
                    Model::Admission(net) => {
                        policy_search::turn(
                            net,
                            &lex,
                            &klv,
                            &v,
                            t.bag_count,
                            false,
                            seed,
                            until,
                            u64::MAX,
                            &pool,
                        )?
                        .0
                    }
                }
            } else {
                let field = shortlist(&lex, &klv, &v, if arm == 0 { 64 } else { width });
                cutoff::search_deep_field(&lex, &klv, &v, field, seed, until, u64::MAX, &pool)
            };
            work[arm] = (
                start.elapsed().as_secs_f64() * 1000.,
                choice.rounds,
                choice.candidates.iter().map(|c| c.samples).sum::<u64>(),
            );
            picks[arm] = Some((choice.action, choice.score));
        }
        let picks = picks.map(Option::unwrap);
        let mut unique = picks.to_vec();
        unique.sort_unstable();
        unique.dedup();
        let outer: Vec<_> = (0..worlds).map(|_| panel_rng.next_u64()).collect();
        let row = json!({"transcript":factual::digest(path.as_ref())?,"seed":pair.seed,"opponent":pair.players[1],"leg":leg,"ply":pick,"bag":t.bag_count,"ms":t.budget_ms,"width":width,"outside_static_width":new_actions.len(),"selected_outside_static_width":new_actions.contains(&picks[2].0),"work":work,"outer":outer,"picks":picks.map(|(a,s)|(format!("{a:?}"),s)),"pick_indices":picks.map(|a|unique.iter().position(|x|*x==a))});
        grading.push((v, unique, outer, row));
    }
    eprintln!(
        "finished timed choices for {} physical seeds",
        grading.len()
    );
    for (v, unique, outer, mut row) in grading {
        let deals = Deals::new(&lex, &v);
        let outcomes: Result<Vec<_>> = pool.install(|| {
            outer
                .par_iter()
                .map(|&w| {
                    if unique.len() == 1 {
                        return Ok(vec![]);
                    }
                    let fork = deals.fork(&deals.sample(w));
                    unique
                        .iter()
                        .map(|&(action, score)| {
                            let f = fork.play(&Candidate {
                                action,
                                score,
                                prior: 0.,
                                mean: 0.,
                                samples: 0,
                            });
                            let mut spread = [0; 2];
                            for (s, policy) in
                                spread.iter_mut().zip([Policy::Greedy, Policy::Searched])
                            {
                                *s = f
                                    .settle(&klv, policy, 8, 8192)
                                    .map_err(anyhow::Error::msg)?
                                    .spread;
                            }
                            Ok(spread)
                        })
                        .collect::<Result<Vec<_>>>()
                })
                .collect()
        });
        row["settled_spreads"] = json!(outcomes?);
        writeln!(log, "{row}")?;
        log.flush()?;
    }
    Ok(())
}
