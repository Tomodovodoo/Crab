use super::{Action, Kwg, Match, action, crab, game_with_observer, hash};
use anyhow::{Context, Result, ensure};
use crab_core::{
    klv::Klv,
    movegen,
    player::{Candidate, Config, View, cutoff::joint::settle_deal, static_choice},
};
use crab_inference::net2;
use serde::Deserialize;
use serde_json::json;
use sha2::{Digest, Sha256};
use std::{collections::BTreeMap, fs};

#[derive(Deserialize)]
struct Panel {
    transcript_sha256: String,
    positions: Vec<Position>,
}

#[derive(Deserialize)]
struct Position {
    leg: usize,
    ply: usize,
    rows: BTreeMap<String, String>,
}

/// Compare the played action, two static-table winners and externally proposed
/// actions. Every branch gets the same fresh hidden deal and continuation policy.
pub(super) fn run(
    graph: &str,
    leaves: &str,
    alt: &str,
    path: &str,
    panel: &str,
    worlds: u32,
) -> Result<()> {
    let graph = fs::read(graph)?;
    let raw = fs::read(path)?;
    let pair: Match = serde_json::from_slice(&raw)?;
    let panel: Panel = serde_json::from_slice(&fs::read(panel)?)?;
    ensure!(
        hash(&raw) == panel.transcript_sha256 && hash(&graph) == pair.kwg_sha256,
        "input hash mismatch"
    );
    ensure!(
        pair.players[0] == "crab-q50k-expect" && worlds > 0,
        "expected a q50k transcript and positive world count"
    );
    let lex = Kwg::from_bytes(&graph).map_err(anyhow::Error::msg)?;
    lex.word_map();
    let leaves = fs::read(leaves)?;
    let alt = fs::read(alt)?;
    let tables = [hash(&leaves), hash(&alt)];
    let klv = Klv::from_bytes(&leaves).map_err(anyhow::Error::msg)?;
    let alternate = Klv::from_bytes(&alt).map_err(anyhow::Error::msg)?;
    let checkpoint = fs::read(&pair.args[6])?;
    ensure!(
        hash(&checkpoint) == pair.builds_sha256[0],
        "checkpoint changed"
    );
    let net = net2::Net::from_bytes(&checkpoint).map_err(anyhow::Error::msg)?;
    let mut positions = BTreeMap::new();
    for p in panel.positions {
        ensure!(
            positions.insert((p.leg, p.ply), p.rows).is_none(),
            "duplicate position"
        );
    }
    for (leg, game) in pair.games.iter().enumerate() {
        let mut next = 0;
        game_with_observer(&pair, leg, &lex, None, Some(game), |obs, played, score| {
            let ply = next;
            next += 1;
            let Some(rows) = positions.remove(&(leg, ply)) else {
                return Ok(());
            };
            ensure!(
                game.seats[obs.public.turn] == 0 && obs.bag_size > 0,
                "expected nonempty Crab turn"
            );
            let view = View::of(obs);
            let moves = movegen::generate(&lex, &view.board, &[view.rack], obs.bag_size);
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
            let union = crab::shortlist(
                &klv,
                &view.rack,
                &moves,
                &logits,
                &logits,
                Config::default().candidates,
            );
            let mut actions = vec![("played".to_owned(), played.clone(), score)];
            for (label, table) in [("static", &klv), ("alternate", &alternate)] {
                let best = static_choice(&lex, table, &view);
                actions.push((
                    label.into(),
                    Action::try_from(best.action).map_err(anyhow::Error::msg)?,
                    best.score,
                ));
            }
            for (label, row) in rows {
                let (mv, raw_score) = action(&row, &obs.public.board, false)?;
                actions.push((label, mv, raw_score));
            }
            let mut slots = BTreeMap::new();
            let mut candidates: Vec<Candidate> = Vec::new();
            for (label, mv, raw_score) in actions {
                let m = moves
                    .iter()
                    .find(|m| {
                        m.score == raw_score && Action::try_from(m.action).as_ref() == Ok(&mv)
                    })
                    .with_context(|| format!("illegal proposal {label} at {leg}/{ply}"))?;
                let slot = candidates
                    .iter()
                    .position(|c| c.action == m.action)
                    .unwrap_or_else(|| {
                        candidates.push(Candidate {
                            action: m.action,
                            score: m.score,
                            prior: 0.,
                            samples: 0,
                            mean: 0.,
                        });
                        candidates.len() - 1
                    });
                ensure!(
                    slots.insert(label, slot).is_none(),
                    "duplicate proposal label"
                );
            }
            let mut totals = vec![0_u64; candidates.len()];
            for world in 0..worlds {
                let key =
                    Sha256::digest(format!("clock-grade-v1/{}/{leg}/{ply}/{world}", pair.seed));
                let seed = u64::from_le_bytes(key[..8].try_into()?);
                for (sum, (_, _, scores)) in
                    totals
                        .iter_mut()
                        .zip(settle_deal(&lex, &klv, &view, &candidates, seed))
                {
                    *sum += (1 + scores[0].cmp(&scores[1]) as i8) as u64;
                }
            }
            let moves: Vec<_> = candidates.iter().map(|c| json!({
                "row":crab::render_row(c.action,c.score,""), "in_union":union.iter().any(|u| u.action==c.action)
            })).collect();
            println!(
                "{}",
                json!({"seed":pair.seed,"leg":leg,"ply":ply,"bag":obs.bag_size,"slots":slots,"moves":moves,
                "worlds":worlds,"twice_points":totals,"klv_sha256":tables,"transcript_sha256":panel.transcript_sha256})
            );
            Ok(())
        })?;
    }
    ensure!(positions.is_empty(), "unvisited proposal positions");
    Ok(())
}
