//! Price the CPU q50k root and check the played move against the live union.
use super::{Action, Kwg, Match, crab, game_with_observer, hash};
use anyhow::{Context, Result, ensure};
use crab_core::{
    klv::Klv,
    movegen,
    player::{Candidate, FixedObjective, View, search_fixed_scored},
};
use crab_inference::net2;
use serde_json::json;
use std::{fs, time::Instant};

pub(super) fn run(
    graph: &str,
    leaves: &str,
    checkpoint: &str,
    paths: &[String],
    horizons: bool,
) -> Result<()> {
    let graph = fs::read(graph)?;
    let graph_hash = hash(&graph);
    let lex = Kwg::from_bytes(&graph).map_err(anyhow::Error::msg)?;
    let weights = fs::read(checkpoint)?;
    let net_hash = hash(&weights);
    let net = net2::Net::from_bytes(&weights).map_err(anyhow::Error::msg)?;
    let leaves = fs::read(leaves)?;
    let leaves_hash = hash(&leaves);
    let klv = Klv::from_bytes(&leaves).map_err(anyhow::Error::msg)?;
    for path in paths {
        let raw = fs::read(path)?;
        let transcript = hash(&raw);
        let pair: Match = serde_json::from_slice(&raw)?;
        ensure!(pair.kwg_sha256 == graph_hash, "lexicon mismatch at {path}");
        for (leg, game) in pair.games.iter().enumerate() {
            let target = game
                .turns
                .iter()
                .enumerate()
                .skip(6)
                .find(|(_, t)| t.actor == 1 && t.bag_count >= 8 && t.row.is_some())
                .map(|(ply, _)| ply);
            let mut ply = 0;
            game_with_observer(&pair, leg, &lex, None, Some(game), |obs, played, score| {
                let index = ply;
                ply += 1;
                if obs.bag_size < 8
                    || (horizons && (leg != (pair.seed % 2) as usize || Some(index) != target))
                {
                    return Ok(());
                }
                let view = View::of(obs);
                let start = Instant::now();
                let moves = movegen::generate(&lex, &view.board, &[view.rack], obs.bag_size);
                let gen_ns = start.elapsed().as_nanos();
                let start_net = Instant::now();
                let private = net2::private_features(
                    &view.rack,
                    &view.unseen,
                    obs.bag_size,
                    view.opponent_rack_size,
                    view.scores,
                    view.scoreless,
                    true,
                );
                let logits: Vec<_> = net2::Reference::new(&net, &view.board, &moves)
                    .logits(&moves, &view.rack, &private, 0)
                    .into_iter()
                    .map(|(_, v)| v)
                    .collect();
                let net_ns = start_net.elapsed().as_nanos();
                let union = crab::shortlist(&klv, &view.rack, &moves, &logits, &logits, 16);
                let inclusive_ns = start.elapsed().as_nanos();
                let m = moves
                    .iter()
                    .find(|m| m.score == score && Action::try_from(m.action).as_ref() == Ok(played))
                    .with_context(|| {
                        format!("missing played action at {path} leg {leg} ply {index}")
                    })?;
                let slot = union.iter().position(|c| c.action == m.action);
                if horizons {
                    let seed = pair.seed ^ 0x4a2be935f762134d;
                    let arms = [
                        (2, FixedObjective::MatchExpectation),
                        (5, FixedObjective::MatchExpectation),
                        (2, FixedObjective::StateExpectation),
                    ];
                    let mut choices = vec![Candidate {
                        action: m.action,
                        score: m.score,
                        prior: 0.,
                        samples: 0,
                        mean: 0.,
                    }];
                    for (depth, objective) in arms {
                        let result = search_fixed_scored(
                            &lex,
                            &klv,
                            &view,
                            32,
                            depth,
                            seed,
                            union.clone(),
                            objective,
                        );
                        choices.push(result.candidates[0].clone());
                    }
                    // Grade one row per selector on the same deals. Even a unanimous
                    // panel needs outcomes; search skips work on singleton menus.
                    let grade = search_fixed_scored(
                        &lex,
                        &klv,
                        &view,
                        128,
                        usize::MAX,
                        seed ^ 0xae7962170e5090cb,
                        choices.clone(),
                        FixedObjective::MatchExpectation,
                    );
                    ensure!(
                        grade.candidates.iter().all(|row| row.samples == 128),
                        "incomplete terminal grade for seed {} leg {leg} ply {index}",
                        pair.seed
                    );
                    let values: Vec<_> = choices
                        .iter()
                        .map(|c| {
                            let row = grade
                                .candidates
                                .iter()
                                .find(|v| v.action == c.action)
                                .unwrap();
                            json!({"move":crab::render_row(c.action,c.score,""),"mp":row.mean})
                        })
                        .collect();
                    println!(
                        "{}",
                        json!({"seed":pair.seed,"leg":leg,"ply":index,"transcript_sha256":transcript,
                        "opponent":pair.players[1],"net_sha256":net_hash,"klv_sha256":leaves_hash,
                        "terminal_worlds":grade.rounds,"external":values[0],"depth2":values[1],"depth5":values[2],"state2":values[3]})
                    );
                    return Ok(());
                }
                println!(
                    "{}",
                    json!({"transcript_sha256":transcript,"net_sha256":net_hash,
                    "klv_sha256":leaves_hash,"seed":pair.seed,"leg":leg,"ply":index,
                    "actor":game.seats[obs.public.turn],"opponent":pair.players[1],"bag":obs.bag_size,
                    "score":score,"bingo":matches!(played,Action::Place(_)) && m.consumed.iter().sum::<u8>()==7,
                    "bingo_available":moves.iter().any(|m| matches!(m.action,movegen::Action::Place(_)) && m.consumed.iter().sum::<u8>()==7),
                    "static16":slot.is_some_and(|i| i<16),"union":slot.is_some(),"legal":moves.len(),
                    "admitted":union.len(),"gen_ns":gen_ns,"reference_ns":net_ns,"inclusive_ns":inclusive_ns})
                );
                Ok(())
            })?;
        }
    }
    Ok(())
}
