//! Grade one outcome-independent archived midgame choice per actor and leg.
use super::{Action, Kwg, Match, game_with_observer, hash};
use anyhow::{Context, Result, ensure};
use crab_core::{
    klv::Klv,
    movegen,
    player::{Candidate, View, cutoff::joint::settle_deal, match_expectation, static_choice},
};
use serde_json::json;
use sha2::{Digest, Sha256};
use std::fs;

pub(super) fn run(graph: &str, leaves: &str, paths: &[String]) -> Result<()> {
    let bytes = fs::read(graph)?;
    let digest = hash(&bytes);
    let lex = Kwg::from_bytes(&bytes).map_err(anyhow::Error::msg)?;
    lex.word_map();
    let klv = Klv::from_bytes(&fs::read(leaves)?).map_err(anyhow::Error::msg)?;
    for path in paths {
        let raw = fs::read(path)?;
        let transcript_sha = hash(&raw);
        let pair: Match = serde_json::from_slice(&raw)?;
        ensure!(pair.kwg_sha256 == digest, "lexicon mismatch at {path}");
        for (leg, game) in pair.games.iter().enumerate() {
            let selected = [0, 1].map(|actor| {
                game.turns
                    .iter()
                    .enumerate()
                    .filter(|(_, t)| {
                        t.actor == actor && t.row.is_some() && (22..=74).contains(&t.bag_count)
                    })
                    .min_by_key(|(i, _)| {
                        Sha256::digest(format!("archive-root-v1/{}/{leg}/{actor}/{i}", pair.seed))
                    })
                    .map(|(i, _)| i)
            });
            let mut ply = 0;
            let mut results = Vec::new();
            game_with_observer(&pair, leg, &lex, None, Some(game), |obs, played, score| {
                let i = ply;
                ply += 1;
                if !selected.contains(&Some(i)) {
                    return Ok(());
                }
                let seat = obs.public.turn;
                let actor = game.seats[seat];
                let view = View::of(obs);
                let action = movegen::generate(&lex, &view.board, &[view.rack], obs.bag_size)
                    .into_iter()
                    .find(|m| m.score == score && Action::try_from(m.action).as_ref() == Ok(played))
                    .context("played action absent")?
                    .action;
                let mut candidates = vec![Candidate {
                    action,
                    score,
                    prior: 0.,
                    samples: 0,
                    mean: 0.,
                }];
                let best = static_choice(&lex, &klv, &view);
                let same = best.action == action;
                if !same {
                    candidates.extend(best.candidates);
                }
                let mut cutoff = [0.; 2];
                let mut terminal = [0.; 2];
                let worlds = 128;
                for world in 0..worlds {
                    let key =
                        Sha256::digest(format!("archive-deal-v1/{}/{leg}/{i}/{world}", pair.seed));
                    let seed = u64::from_le_bytes(key[..8].try_into()?);
                    for (k, (leaf, settled_at_cutoff, scores)) in settle_deal(&lex, &klv, &view, &candidates, seed)
                        .into_iter()
                        .enumerate()
                    {
                        let end =
                            match_expectation::value(f64::from(scores[0] - scores[1]), 0, 0, true);
                        let value = match leaf {
                            Some(l) => match_expectation::value(
                                l.baseline,
                                l.bag.into(),
                                l.next.into(),
                                false,
                            ),
                            None => {
                                // Starting with >=22 bag tiles guarantees tiles remain after three actions.
                                // Six consecutive scoreless turns can nevertheless end the game.
                                ensure!(settled_at_cutoff, "missing nonterminal cutoff");
                                end
                            }
                        };
                        cutoff[k] += value / f64::from(worlds);
                        terminal[k] += end / f64::from(worlds);
                    }
                }
                if same {
                    cutoff[1] = cutoff[0];
                    terminal[1] = terminal[0];
                }
                let actual = match game.expired_actor {
                    Some(expired) => f64::from(actor != expired),
                    None => match_expectation::value(
                        f64::from(game.score[seat] - game.score[1 - seat]),
                        0,
                        0,
                        true,
                    ),
                };
                results.push(
                    json!({"transcript_sha256":transcript_sha,"seed":pair.seed,"leg":leg,"ply":i,"actor":actor,"same":same,
                    "worlds":worlds,"actual":actual,"cutoff":cutoff,"static_terminal":terminal}),
                );
                Ok(())
            })?;
            for row in results {
                println!("{row}");
            }
        }
    }
    Ok(())
}
