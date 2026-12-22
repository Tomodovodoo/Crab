use super::{
    Action, Match,
    crab::{Crab, integrated_actor::Placement},
    game_with_observer, hash, turn_search_seed,
};
use anyhow::{Context, Result, ensure};
use crab_core::{
    movegen,
    movegen::Kwg,
    player::{Candidate, View, cutoff::joint::settle_deal, match_expectation},
};
use serde_json::json;
use sha2::{Digest, Sha256};
use std::{
    fs,
    path::Path,
    time::{Duration, Instant},
};

/// One preselected midgame root per archived seat-pair. All placements pay for
/// their own generation, admission, search and transfer on the recorded clock.
pub(super) fn run(
    graph: &str,
    table: &str,
    manifest: &str,
    reply: Option<&str>,
    paths: &[String],
) -> Result<()> {
    let bytes = fs::read(graph)?;
    let digest = hash(&bytes);
    let lex = Kwg::from_bytes(&bytes).map_err(anyhow::Error::msg)?;
    lex.word_map();
    let engine = Crab::integrated(Path::new(table), Path::new(manifest))?.configure(1, false)?;
    let klv = crab_core::klv::Klv::from_bytes(&fs::read(table)?).map_err(anyhow::Error::msg)?;
    let reply = reply
        .map(|path| Crab::from_reply_pair(Path::new(table), Path::new(path), true))
        .transpose()?;
    #[derive(Clone, Copy)]
    enum Arm {
        D3(Placement),
        Adaptive,
        FirstReply,
    }
    for path in paths {
        let raw = fs::read(path)?;
        let pair: Match = serde_json::from_slice(&raw)?;
        ensure!(digest == pair.kwg_sha256, "unexpected graph");
        let (_, leg, ply) = pair
            .games
            .iter()
            .enumerate()
            .flat_map(|(leg, g)| {
                g.turns
                    .iter()
                    .enumerate()
                    .map(move |(ply, t)| (leg, ply, t))
            })
            .filter(|(_, _, t)| {
                matches!(pair.players[t.actor].as_str(), "macondo" | "magpie")
                    && (22..=74).contains(&t.bag_count)
                    && t.budget_ms.is_some()
            })
            .map(|(leg, ply, _)| {
                (
                    Sha256::digest(format!("placement-switch-v1/{}/{leg}/{ply}", pair.seed)),
                    leg,
                    ply,
                )
            })
            .min()
            .context("no eligible external turn")?;
        let saved = &pair.games[leg];
        let turn = &saved.turns[ply];
        let budget = Duration::from_millis(turn.budget_ms.context("missing recorded clock")?);
        let mut index = 0;
        game_with_observer(&pair, leg, &lex, None, Some(saved), |obs, played, score| {
            index += 1;
            if index != ply + 1 {
                return Ok(());
            }
            let view = View::of(obs);
            let actual = movegen::generate(&lex, &view.board, &[view.rack], obs.bag_size)
                .into_iter()
                .find(|m| m.score == score && Action::try_from(m.action).as_ref() == Ok(played))
                .context("played move missing")?;
            let mut actions = vec![Candidate {
                action: actual.action,
                score,
                prior: 0.,
                samples: 0,
                mean: 0.,
            }];
            let mut choices = Vec::new();
            let mut union = None;
            let key = turn_search_seed(
                &pair.players,
                pair.policy_seed.context("missing search seed")?,
                ply,
                turn.actor,
            );
            let mut arms = vec![
                Arm::D3(Placement::Native),
                Arm::D3(Placement::Cutoff),
                Arm::D3(Placement::RootPrior),
                Arm::D3(Placement::SampledResidual),
            ];
            if reply.is_some() {
                arms.extend([Arm::Adaptive, Arm::FirstReply]);
            }
            let rotation = pair.seed as usize % arms.len();
            arms.rotate_left(rotation);
            for arm in arms {
                let start = Instant::now();
                let (choice, name, trace) = match arm {
                    Arm::D3(p) => {
                        let (choice, trace) = engine.placement_choice(
                            p,
                            &lex,
                            &view,
                            obs.bag_size,
                            key,
                            start + budget,
                        )?;
                        (choice, format!("{p:?}"), trace)
                    }
                    Arm::Adaptive | Arm::FirstReply => {
                        let first = matches!(arm, Arm::FirstReply);
                        let choice = reply
                            .as_ref()
                            .context("missing reply actor")?
                            .searched_placement(
                                &lex,
                                &view,
                                obs.bag_size,
                                key,
                                start + budget,
                                first,
                            )?;
                        let name = if first { "FirstReply" } else { "Adaptive" };
                        (choice, name.to_owned(), String::new())
                    }
                };
                let elapsed = start.elapsed();
                let mut admitted: Vec<_> = choice.candidates.iter().map(|c| c.action).collect();
                admitted.sort();
                if let Some(prior) = &union {
                    ensure!(prior == &admitted, "shortlists differ")
                } else {
                    union = Some(admitted)
                }
                let slot = if let Some(i) = actions.iter().position(|c| c.action == choice.action) {
                    i
                } else {
                    actions.push(
                        choice
                            .candidates
                            .iter()
                            .find(|c| c.action == choice.action)
                            .context("chosen action outside union")?
                            .clone(),
                    );
                    actions.len() - 1
                };
                choices.push(json!({"placement":name,"slot":slot,"rounds":choice.rounds,
                    "seconds":elapsed.as_secs_f64(),"trace":trace}));
            }
            let mut points = vec![0.; actions.len()];
            for world in 0..512 {
                let bytes = Sha256::digest(format!(
                    "placement-settle-v1/{}/{leg}/{ply}/{world}",
                    pair.seed
                ));
                let deal = u64::from_le_bytes(bytes[..8].try_into()?);
                for (mp, (_, _, s)) in points
                    .iter_mut()
                    .zip(settle_deal(&lex, &klv, &view, &actions, deal))
                {
                    *mp += match_expectation::value(f64::from(s[0] - s[1]), 0, 0, true) / 512.;
                }
            }
            println!(
                "{}",
                json!({"seed":pair.seed,"leg":leg,"ply":ply,"external":pair.players[turn.actor],
                "transcript_sha256":hash(&raw),"budget_ms":budget.as_millis(),"external_admitted":union.unwrap().contains(&actual.action),
                "actions":actions.iter().map(|c|format!("{:?}",c.action)).collect::<Vec<_>>(),"terminal_mp":points,"choices":choices})
            );
            Ok(())
        })?;
    }
    Ok(())
}

/// Grade the exact recorded choices again with searched first responses.
/// Every branch sees the same deal and a separate common policy RNG stream.
pub(super) fn searched_labels(
    graph: &str,
    table: &str,
    choices: &str,
    paths: &[String],
) -> Result<()> {
    use crab_core::player::cutoff::joint::settle_with_replies;
    let graph = fs::read(graph)?;
    let digest = hash(&graph);
    let lex = Kwg::from_bytes(&graph).map_err(anyhow::Error::msg)?;
    lex.word_map();
    let klv = crab_core::klv::Klv::from_bytes(&fs::read(table)?).map_err(anyhow::Error::msg)?;
    let mut decisions = std::collections::BTreeMap::new();
    for line in fs::read_to_string(choices)?.lines() {
        let row: serde_json::Value = serde_json::from_str(line)?;
        let seed = row["seed"].as_u64().context("missing seed")?;
        ensure!(decisions.insert(seed, row).is_none(), "duplicated seed");
    }
    for path in paths {
        let raw = fs::read(path)?;
        let pair: Match = serde_json::from_slice(&raw)?;
        let row = decisions.remove(&pair.seed).context("unmatched pair")?;
        ensure!(
            digest == pair.kwg_sha256 && row["transcript_sha256"] == hash(&raw),
            "transcript or graph mismatch"
        );
        let leg = row["leg"].as_u64().context("missing leg")? as usize;
        let ply = row["ply"].as_u64().context("missing ply")? as usize;
        let saved = pair.games.get(leg).context("missing game")?;
        ensure!(ply < saved.turns.len(), "missing turn");
        let mut index = 0;
        game_with_observer(&pair, leg, &lex, None, Some(saved), |obs, _, _| {
            index += 1;
            if index != ply + 1 {
                return Ok(());
            }
            let view = View::of(obs);
            let moves = movegen::generate(&lex, &view.board, &[view.rack], obs.bag_size);
            let legal: std::collections::BTreeMap<_, _> = moves
                .iter()
                .map(|m| (format!("{:?}", m.action), m))
                .collect();
            let actions = row["actions"]
                .as_array()
                .context("missing actions")?
                .iter()
                .map(|a| -> Result<_> {
                    let m = legal
                        .get(a.as_str().context("invalid action")?)
                        .context("illegal recorded choice")?;
                    Ok(Candidate {
                        action: m.action,
                        score: m.score,
                        prior: 0.,
                        samples: 0,
                        mean: 0.,
                    })
                })
                .collect::<Result<Vec<_>>>()?;
            let mut points = vec![0.; actions.len()];
            for world in 0..512 {
                let seed = |domain: &str| -> u64 {
                    let h = Sha256::digest(format!("{domain}/{}/{leg}/{ply}/{world}", pair.seed));
                    u64::from_le_bytes(h[..8].try_into().unwrap())
                };
                let settled = settle_with_replies(
                    &lex,
                    &klv,
                    &view,
                    &actions,
                    seed("placement-settle-v1"),
                    Some(seed("placement-reply-policy-v1")),
                );
                for (mp, (_, _, s)) in points.iter_mut().zip(settled) {
                    *mp += match_expectation::value(f64::from(s[0] - s[1]), 0, 0, true) / 512.;
                }
            }
            println!(
                "{}",
                json!({"seed":pair.seed,"leg":leg,"ply":ply,"searched_mp":points,"worlds":512})
            );
            Ok(())
        })?;
    }
    ensure!(decisions.is_empty(), "unused decisions");
    Ok(())
}
