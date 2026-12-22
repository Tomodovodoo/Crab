//! Price the recorded action and the full legal field on every bag-one turn.
use super::{Action, Kwg, Match, Referee, Seat, crab::render_row, game_with_observer, hash};
use anyhow::{Context, Result, ensure};
use crab_core::{
    klv::Klv,
    player::{View, last_draw, shortlist},
};
use serde_json::json;
use std::{
    fs,
    time::{Duration, Instant},
};

// A fixed player's static policy guarantees at least the minimum terminal MP
// over every legal opponent response. Any unfinished branch contributes zero.
fn guaranteed(
    state: &Referee,
    fixed: usize,
    lex: &Kwg,
    klv: &Klv,
    deadline: Instant,
) -> Result<i32> {
    let public = state.observation(Seat::First).public;
    if public.terminal {
        return Ok(1 + (public.scores[fixed] - public.scores[1 - fixed]).signum());
    }
    if Instant::now() >= deadline {
        return Ok(0);
    }
    let seat = if public.turn == 0 {
        Seat::First
    } else {
        Seat::Second
    };
    let view = View::of(&state.observation(seat));
    let width = if public.turn == fixed { 1 } else { usize::MAX };
    let mut lower = 2;
    for m in shortlist(lex, klv, &view, width) {
        if Instant::now() >= deadline {
            return Ok(0);
        }
        let mut next = state.clone();
        let action = Action::try_from(m.action).map_err(anyhow::Error::msg)?;
        ensure!(
            next.play(action, |w| lex.contains_word(w)) == Ok(m.score),
            "illegal child"
        );
        lower = lower.min(guaranteed(&next, fixed, lex, klv, deadline)?);
        if lower == 0 {
            break;
        }
    }
    Ok(lower)
}

pub(super) fn run(graph: &str, table: &str, ms: u64, pairs: &[String], one: bool) -> Result<()> {
    ensure!(ms > 0, "each search needs a positive budget");
    let bytes = fs::read(graph)?;
    let graph_hash = hash(&bytes);
    let lex = Kwg::from_bytes(&bytes).map_err(anyhow::Error::msg)?;
    lex.word_map();
    let klv = Klv::from_bytes(&fs::read(table)?).map_err(anyhow::Error::msg)?;
    let allowance = Duration::from_millis(ms);
    for file in pairs {
        let raw = fs::read(file)?;
        let pair: Match = serde_json::from_slice(&raw)?;
        let transcript = hash(&raw);
        ensure!(
            pair.kwg_sha256 == graph_hash && pair.games.len() == 2,
            "pair or lexicon mismatch"
        );
        for (leg, game) in pair.games.iter().enumerate() {
            let mut ply = 0;
            game_with_observer(&pair, leg, &lex, None, Some(game), |obs, played, score| {
                let turn = ply;
                ply += 1;
                if obs.bag_size != usize::from(one) {
                    return Ok(());
                }
                if !one {
                    let me = obs.public.turn;
                    let root = Referee::sample_hidden(obs.public, obs.own.rack, 0, 0)
                        .map_err(anyhow::Error::msg)?;
                    let lower = guaranteed(&root, me, &lex, &klv, Instant::now() + allowance)?;
                    let upper =
                        2 - guaranteed(&root, 1 - me, &lex, &klv, Instant::now() + allowance)?;
                    ensure!(lower <= upper, "inconsistent policy bounds");
                    println!(
                        "{}",
                        json!({"seed":pair.seed,"leg":leg,"ply":turn,
                        "transcript_sha256":transcript, "optimal_bounds":[lower,upper]})
                    );
                    return Ok(());
                }
                let view = View::of(obs);
                let candidate = shortlist(&lex, &klv, &view, usize::MAX)
                    .into_iter()
                    .find(|m| Action::try_from(m.action).as_ref() == Ok(played) && m.score == score)
                    .context("recorded action absent from legal field")?;
                let played_action = candidate.action;
                let mut fixed =
                    last_draw::evaluate(&lex, &klv, &view, Instant::now() + allowance, candidate);
                let d = last_draw::choose(&lex, &klv, &view, Instant::now() + allowance, 1);
                let same = d.row.0 == played_action;
                if same {
                    fixed[0] = fixed[0].max(d.value[0]);
                    fixed[1] = fixed[1].min(d.value[1]);
                }
                let optimum = [fixed[0].max(d.optimal[0]), d.optimal[1]];
                fixed[1] = fixed[1].min(optimum[1]);
                let regret = if same && d.action_proved {
                    [0; 2]
                } else {
                    [(optimum[0] - fixed[1]).max(0), optimum[1] - fixed[0]]
                };
                ensure!(
                    fixed[0] <= fixed[1] && optimum[0] <= optimum[1] && regret[0] <= regret[1],
                    "inconsistent value bounds"
                );
                println!(
                    "{}",
                    json!({
                        "seed": pair.seed, "leg": leg, "ply": turn, "transcript_sha256": transcript,
                        "actor": pair.players[game.seats[obs.public.turn]], "legal": d.legal,
                        "played": render_row(played_action, score, ""), "witness": render_row(d.row.0, d.row.1, ""),
                        "units_per_mp": 2*d.mass, "played_bounds": fixed, "optimal_bounds": optimum,
                        "regret_bounds": regret, "witness_proved": d.action_proved
                    })
                );
                Ok(())
            })?;
        }
    }
    Ok(())
}
