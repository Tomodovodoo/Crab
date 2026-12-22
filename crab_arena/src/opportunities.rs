//! Reconstruct both racks for retrospective bingo and kept-leave accounting.
use super::{Action, Kwg, Match, game_with_observer, hash};
use anyhow::{Context, Result, ensure};
use crab_core::{klv::Klv, movegen, player::View};
use serde_json::json;
use std::fs;

pub(super) fn run(graph: &str, leaves: &str, paths: &[String]) -> Result<()> {
    let bytes = fs::read(graph)?;
    let digest = hash(&bytes);
    let lex = Kwg::from_bytes(&bytes).map_err(anyhow::Error::msg)?;
    let klv = Klv::from_bytes(&fs::read(leaves)?).map_err(anyhow::Error::msg)?;
    for path in paths {
        let raw = fs::read(path)?;
        let transcript_sha = hash(&raw);
        let pair: Match = serde_json::from_slice(&raw)?;
        ensure!(pair.kwg_sha256 == digest, "lexicon mismatch at {path}");
        for (leg, game) in pair.games.iter().enumerate() {
            let mut ply = 0;
            let mut rows = Vec::new();
            game_with_observer(&pair, leg, &lex, None, Some(game), |obs, played, score| {
                let index = ply;
                ply += 1;
                let view = View::of(obs);
                let actor = game.seats[obs.public.turn];
                let other =
                    super::belief::parse_rack(&game.turns[index].racks[1 - obs.public.turn])?;
                let moves = movegen::generate(&lex, &view.board, &[view.rack, other], obs.bag_size);
                let available = |world| {
                    moves.iter().any(|row| {
                        row.worlds & (1u64 << world) != 0u64
                            && matches!(row.action, movegen::Action::Place(_))
                            && row.consumed.iter().sum::<u8>() == 7
                    })
                };
                let chosen = moves
                    .iter()
                    .filter(|m| m.worlds & 1 != 0 && m.score == score)
                    .find(|m| Action::try_from(m.action).as_ref() == Ok(played))
                    .context("played action missing from scalar move list")?;
                let field_rank = if obs.bag_size >= 8 {
                    crab_core::player::cutoff::deep_candidates(&lex, &klv, &view)
                        .iter()
                        .position(|c| c.action == chosen.action)
                        .map(|i| i + 1)
                } else {
                    None
                };
                let mut kept = view.rack;
                for (held, used) in kept.iter_mut().zip(chosen.consumed) {
                    *held -= used;
                }
                rows.push(json!({"transcript_sha256": transcript_sha, "seed":pair.seed, "leg":leg, "ply":index, "actor":actor,
                    "bag":obs.bag_size, "margin":view.scores[0]-view.scores[1],
                    "bingo_available":available(0), "opponent_bingo_before":available(1),
                    "played_bingo":matches!(played, Action::Place(_)) && chosen.consumed.iter().sum::<u8>() == 7,
                    "kept_leave":klv.leave_value(&kept), "score":score,
                    "classical64_rank":field_rank}));
                Ok(())
            })?;
            for row in rows {
                println!("{row}");
            }
        }
    }
    Ok(())
}
