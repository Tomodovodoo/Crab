//! Replay the prespecified sample of archived q50k turns on one CPU worker.
use super::{Match, game_with_observer, hash};
use anyhow::{Context, Result, ensure};
use crab_core::{
    klv::Klv,
    movegen::{Kwg, generate},
    player::{Config, View, search_shortlist},
};
use crab_inference::net2;
use std::{
    fs,
    path::Path,
    time::{Duration, Instant},
};

pub fn run(series: &Path) -> Result<()> {
    for index in (0..100).step_by(10) {
        let seed = 861000 + index;
        let pair: Match =
            serde_json::from_slice(&fs::read(series.join(format!("pair-{seed}.json")))?)?;
        ensure!(
            pair.seed == seed && pair.players[0] == "crab-gpu",
            "unexpected series"
        );
        let bytes = fs::read(&pair.args[2])?;
        ensure!(hash(&bytes) == pair.kwg_sha256, "lexicon mismatch");
        let lex = Kwg::from_bytes(&bytes).map_err(anyhow::Error::msg)?;
        lex.word_map();
        let model = fs::read(&pair.args[6])?;
        ensure!(hash(&model) == pair.builds_sha256[0], "checkpoint mismatch");
        let net = net2::Net::from_bytes(&model).map_err(anyhow::Error::msg)?;
        let klv = Klv::from_bytes(&fs::read(&pair.args[8])?).map_err(anyhow::Error::msg)?;
        let leg = (index / 10 % 2) as usize;
        let g = &pair.games[leg];
        let eligible: Vec<_> = g
            .turns
            .iter()
            .enumerate()
            .filter(|(_, t)| {
                t.actor == 0
                    && t.bag_count > 1
                    && t.row.is_some()
                    && t.elapsed_ns < 900_000 * t.budget_ms.unwrap_or(0)
            })
            .collect();
        if eligible.is_empty() {
            println!("seed={seed} leg={leg} no eligible turn");
            continue;
        }
        let (target, t) = eligible[(eligible.len() - 1) * (index as usize / 10 % 3) / 2];
        let mut ply = 0;
        game_with_observer(&pair, leg, &lex, None, Some(g), |obs, played, _| {
            if ply == target {
                let budget = t.budget_ms.context("missing budget")?;
                let start = Instant::now();
                let view = View::of(obs);
                let moves = generate(&lex, &view.board, &[view.rack], obs.bag_size);
                let x = net2::private_features(
                    &view.rack,
                    &view.unseen,
                    obs.bag_size,
                    view.opponent_rack_size,
                    view.scores,
                    view.scoreless,
                    true,
                );
                let logits: Vec<_> = net2::Reference::new(&net, &view.board, &moves)
                    .logits(&moves, &view.rack, &x, 0)
                    .into_iter()
                    .map(|(_, x)| x)
                    .collect();
                let candidates =
                    super::crab::shortlist(&klv, &view.rack, &moves, &logits, &logits, 16);
                let result = search_shortlist(
                    &lex,
                    &klv,
                    &view,
                    &Config::default(),
                    start + Duration::from_millis(budget),
                    pair.policy_seed.context("missing policy seed")? ^ ((ply as u64) << 1),
                    candidates,
                );
                let trace = result.challenge.as_ref().map_or_else(
                    || format!("crab-rounds={}", result.rounds),
                    |c| {
                        format!(
                            "crab-rounds={} deep-pairs={} rival-delta={:.2} switched={}",
                            result.rounds, c.pairs, c.advantage, c.switched
                        )
                    },
                );
                let row = super::crab::render_row(result.action, result.score, &trace);
                let elapsed = start.elapsed();
                let (returned, score) = super::action(&row, &obs.public.board, false)?;
                ensure!(
                    score == result.score
                        && returned
                            == super::Action::try_from(result.action)
                                .map_err(anyhow::Error::msg)?,
                    "row mismatch"
                );
                let forced = result.candidates.len() == 1;
                let same =
                    super::Action::try_from(result.action).map_err(anyhow::Error::msg)? == *played;
                let (pairs, extra, switched) = result.challenge.map_or((0, 0.0, false), |c| {
                    (c.pairs, c.elapsed.as_secs_f64() * 1000., c.switched)
                });
                println!(
                    "seed={seed} leg={leg} ply={ply} bag={} budget_ms={budget} archived_ms={:.2} total_ms={:.2} extra_ms={extra:.2} pairs={pairs} forced={forced} switched={switched} equals_archived={same}",
                    obs.bag_size,
                    t.elapsed_ns as f64 / 1e6,
                    elapsed.as_secs_f64() * 1000.
                );
            }
            ply += 1;
            Ok(())
        })?;
    }
    Ok(())
}
