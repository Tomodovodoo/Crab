//! Grade recorded empty-bag choices when exact values are available.
use super::{Kwg, Match, game_with_observer, hash};
use anyhow::{Result, ensure};
use crab_core::player::{View, endgame};
use serde_json::json;
use std::{
    fs,
    time::{Duration, Instant},
};

pub(super) fn run(kwg: &str, ms: u64, pairs: &[String], match_play: bool) -> Result<()> {
    ensure!(ms > 0, "positive search budget required");
    let mut pairs = pairs;
    let mut workers = 1;
    let mut verify = None;
    while let [flag, n, rest @ ..] = pairs {
        match flag.as_str() {
            "--threads" => {
                workers = n.parse()?;
                ensure!(
                    match_play && (1..=12).contains(&workers),
                    "expected 1 to 12 match workers"
                );
            }
            "--verify-ms" => {
                let ms: u64 = n.parse()?;
                ensure!(ms > 0, "positive verification budget required");
                verify = Some(Duration::from_millis(ms));
            }
            _ => break,
        }
        pairs = rest;
    }
    ensure!(!pairs.is_empty(), "missing recorded pairs");
    let bytes = fs::read(kwg)?;
    let digest = hash(&bytes);
    let lex = Kwg::from_bytes(&bytes).map_err(anyhow::Error::msg)?;
    for path in pairs {
        let raw = fs::read(path)?;
        let transcript_sha = hash(&raw);
        let pair: Match = serde_json::from_slice(&raw)?;
        ensure!(
            pair.kwg_sha256 == digest && pair.games.len() == 2,
            "pair or lexicon mismatch"
        );
        for (leg, game) in pair.games.iter().enumerate() {
            let mut rows = Vec::new();
            let mut ply = 0;
            game_with_observer(&pair, leg, &lex, None, Some(game), |obs, played, _| {
                if obs.bag_size == 0 {
                    let view = View::of(obs);
                    let start = Instant::now();
                    if match_play {
                        let result = endgame::solve_match_parallel(
                            &lex,
                            &view,
                            start + Duration::from_millis(ms),
                            workers,
                        );
                        let elapsed = start.elapsed();
                        let mut report = json!({"transcript_sha256": transcript_sha,"seed":pair.seed,"leg":leg,"ply":ply,"depth":result.depth,
                            "best":super::crab::render_row(result.best.0,result.best.1,""),
                            "outcome":result.outcome.map(|v| v as i8),"nodes":result.nodes,
                            "elapsed_us":elapsed.as_micros() as u64});
                        if let Some(allowance) = verify {
                            let me = obs.public.turn;
                            let mut game = crab_core::referee::Referee::sample_hidden(
                                obs.public,
                                obs.own.rack,
                                0,
                                0,
                            )
                            .map_err(anyhow::Error::msg)?;
                            let action = super::Action::try_from(result.best.0)
                                .map_err(anyhow::Error::msg)?;
                            let score = game
                                .play(action, |w| lex.contains_word(w))
                                .map_err(anyhow::Error::msg)?;
                            ensure!(score == result.best.1, "witness score mismatch");
                            let next = game.observation(if me == 0 {
                                crab_core::Seat::Second
                            } else {
                                crab_core::Seat::First
                            });
                            let actual = if next.public.terminal {
                                Some(next.public.scores[me].cmp(&next.public.scores[1 - me]))
                            } else {
                                endgame::solve_match(
                                    &lex,
                                    &View::of(&next),
                                    Instant::now() + allowance,
                                )
                                .outcome
                                .map(|v| v.reverse())
                            };
                            ensure!(
                                actual.zip(result.outcome).is_none_or(|(a, b)| a == b),
                                "witness changed a certified outcome"
                            );
                            report["action_outcome"] = json!(actual.map(|v| v as i8));
                        }
                        println!("{report}");
                        ply += 1;
                        return Ok(());
                    }
                    let search = endgame::solve(&lex, &view, start + Duration::from_millis(ms));
                    let elapsed = start.elapsed();
                    if verify.is_some() && search.solved {
                        let me = obs.public.turn;
                        let mut game = crab_core::referee::Referee::sample_hidden(
                            obs.public,
                            obs.own.rack,
                            0,
                            0,
                        )
                        .map_err(anyhow::Error::msg)?;
                        for &(row, score) in &search.pv {
                            let action =
                                super::Action::try_from(row).map_err(anyhow::Error::msg)?;
                            ensure!(
                                game.play(action, |w| lex.contains_word(w)) == Ok(score),
                                "illegal exact PV"
                            );
                        }
                        let end = game.observation(crab_core::Seat::First).public;
                        ensure!(
                            end.terminal && end.scores[me] - end.scores[1 - me] == search.spread,
                            "PV failed to settle at its exact spread"
                        );
                    }
                    let same = super::Action::try_from(search.pv[0].0)
                        .map_err(anyhow::Error::msg)?
                        == *played;
                    rows.push((ply, obs.public.turn, search, same, elapsed));
                }
                ply += 1;
                Ok(())
            })?;
            for (i, (ply, seat, result, same, elapsed)) in rows.iter().enumerate() {
                let value = result.solved.then_some(result.spread);
                // Values already include the current scoreboard. Adjacent turns
                // have opposite perspectives, including a turn following a pass.
                let played_value = if result.solved && *same {
                    value
                } else if let Some((_, _, next, _, _)) = rows.get(i + 1) {
                    next.solved.then_some(-next.spread)
                } else if game.expired_actor.is_none() {
                    Some(game.score[*seat] - game.score[1 - seat])
                } else {
                    None
                };
                let regret = value.zip(played_value).map(|(v, p)| v - p);
                ensure!(
                    regret.is_none_or(|r| r >= 0),
                    "negative exact regret at {} leg {leg} ply {ply}",
                    pair.seed
                );
                println!(
                    "{}",
                    json!({"seed":pair.seed,"leg":leg,"ply":ply,"actor":pair.players[game.seats[*seat]],"exact_spread":value,"played_spread":played_value,"regret":regret,"depth":result.depth,"nodes":result.nodes,"elapsed_us":elapsed.as_micros() as u64})
                );
            }
        }
    }
    Ok(())
}
