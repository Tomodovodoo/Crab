use super::{Action, Kwg, Match, game_with_observer, hash};
use anyhow::{Context, Result, ensure};
use crab_core::{
    klv::Klv,
    movegen,
    player::{
        Candidate, View,
        searched_settlement::{Deals, Policy},
        static_choice,
    },
};
use rayon::prelude::*;
use serde_json::json;
use sha2::{Digest, Sha256};
use std::fs;

/// The first move where the two players chose differently on the same deal.
/// Return the Crab leg and the external action. Only the public view of the
/// common position reaches the settlement judge.
fn first_disagreement(pair: &Match, lex: &Kwg) -> Result<Option<(usize, usize, Action, i32)>> {
    ensure!(
        pair.games[0].seats == [0, 1] && pair.games[1].seats == [1, 0],
        "expected seat-swapped games"
    );
    let mut lines = [Vec::new(), Vec::new()];
    for (leg, line) in lines.iter_mut().enumerate() {
        let game = &pair.games[leg];
        game_with_observer(pair, leg, lex, None, Some(game), |_, played, score| {
            line.push((played.clone(), score));
            Ok(())
        })?;
    }
    for (ply, (a, b)) in lines[0].iter().zip(&lines[1]).enumerate() {
        let t = &pair.games[0].turns[ply];
        let u = &pair.games[1].turns[ply];
        ensure!(
            t.actor != u.actor
                && t.cgp == u.cgp
                && t.racks == u.racks
                && t.bag_count == u.bag_count,
            "nonidentical paired root at ply {ply}"
        );
        if a != b {
            let leg = usize::from(t.actor != 0);
            let (action, score) = &lines[1 - leg][ply];
            return Ok(Some((leg, ply, action.clone(), *score)));
        }
    }
    ensure!(
        lines[0].len() == lines[1].len(),
        "paired trajectories ended at different plies"
    );
    Ok(None)
}

pub(super) fn run(args: &[String]) -> Result<()> {
    #[cfg(feature = "searched-reply")]
    if let [flag, rest @ ..] = args
        && flag == "--opponent-replies"
    {
        return opponent_replies(rest);
    }
    #[cfg(feature = "searched-reply")]
    let (model, args) = if let [flag, path, tail @ ..] = args
        && flag == "--checkpoint"
    {
        let digest = hash(&fs::read(path)?);
        (
            Some((
                crab_inference::searched_reply::Model::load(path.as_ref())
                    .map_err(anyhow::Error::msg)?,
                digest,
            )),
            tail,
        )
    } else {
        (None, args)
    };
    let paired = args.first().is_some_and(|s| s == "--paired-choice");
    let args = if paired { &args[1..] } else { args };
    let horizons = args.first().is_some_and(|s| s == "--horizons");
    let args = if horizons { &args[1..] } else { args };
    let mechanisms = args.first().is_some_and(|s| s == "--mechanisms");
    let args = if mechanisms { &args[1..] } else { args };
    #[cfg(feature = "searched-reply")]
    ensure!(
        !(mechanisms || horizons) || model.is_none(),
        "--mechanisms and --horizons use the native policies"
    );
    let (turn, args) = match args {
        [flag, leg, ply, rest @ ..] if flag == "--turn" => {
            (Some((leg.parse::<usize>()?, ply.parse::<usize>()?)), rest)
        }
        _ => (None, args),
    };
    let (alternative, args) = match args {
        [flag, row, rest @ ..] if flag == "--alternative" => {
            ensure!(turn.is_some(), "--alternative requires --turn LEG PLY");
            (Some(row), rest)
        }
        _ => (None, args),
    };
    let [graph, leaves, worlds, rest @ ..] = args else {
        anyhow::bail!(
            "expected [--horizons | --paired-choice | --mechanisms] [--turn LEG PLY [--alternative ROW]] KWG KLV WORLDS [INNER_WORLDS ENDGAME_NODES] PAIR..."
        )
    };
    ensure!(!mechanisms || (alternative.is_some() && !horizons && !paired),
        "--mechanisms needs a specific turn and alternative");
    let worlds: usize = worlds.parse()?;
    let (judge, files) = if horizons {
        (None, rest)
    } else if let [inner, nodes, files @ ..] = rest {
        let (inner, nodes) = (inner.parse()?, nodes.parse()?);
        ensure!(inner > 0 && nodes > 0, "positive judge budgets required");
        (Some((inner, nodes)), files)
    } else {
        anyhow::bail!("expected INNER_WORLDS ENDGAME_NODES PAIR...");
    };
    ensure!(
        worlds > 0 && !files.is_empty(),
        "positive deal count and pairs required"
    );
    ensure!(
        turn.is_none() || files.len() == 1,
        "--turn needs one transcript"
    );
    ensure!(
        !paired || (!horizons && turn.is_none()),
        "--paired-choice selects its own roots"
    );
    let bytes = fs::read(graph)?;
    let digest = hash(&bytes);
    let lex = Kwg::from_bytes(&bytes).map_err(anyhow::Error::msg)?;
    let bytes = fs::read(leaves)?;
    let klv_digest = hash(&bytes);
    let klv = Klv::from_bytes(&bytes).map_err(anyhow::Error::msg)?;
    let mut seen = std::collections::HashSet::new();
    for path in files {
        let raw = fs::read(path)?;
        let pair: Match = serde_json::from_slice(&raw)?;
        ensure!(
            pair.kwg_sha256 == digest && pair.games.len() == 2 && seen.insert(pair.seed),
            "duplicate seed, lexicon or pair mismatch"
        );
        let mut rows = Vec::new();
        let opponent_move = if paired {
            let Some(choice) = first_disagreement(&pair, &lex)? else {
                continue;
            };
            Some(choice)
        } else {
            None
        };
        let turn = opponent_move
            .as_ref()
            .map(|(leg, ply, _, _)| (*leg, *ply))
            .or(turn);
        if let Some((leg, ply)) = turn {
            ensure!(
                pair.games
                    .get(leg)
                    .and_then(|g| g.turns.get(ply))
                    .is_some_and(|t| t.row.is_some()),
                "no played action at leg {leg} ply {ply}"
            );
        }
        for (leg, game) in pair.games.iter().enumerate() {
            if turn.is_some_and(|(selected, _)| selected != leg) {
                continue;
            }
            let mut ply = 0;
            let mut choices = Vec::new();
            let mut selected_alternative = None;
            game_with_observer(&pair, leg, &lex, None, Some(game), |obs, played, score| {
                let v = View::of(obs);
                let margin = v.scores[0] - v.scores[1];
                if turn.map_or(
                    (8..=35).contains(&obs.bag_size) && margin.abs() <= 60,
                    |(_, selected)| selected == ply,
                ) {
                    if let Some(row) = alternative {
                        selected_alternative = Some(super::action(row, &obs.public.board, false)?);
                    }
                    let key = Sha256::digest(format!("searched-gap-v1/{}/{leg}/{ply}", pair.seed));
                    choices.push((key, ply, obs.bag_size, v, played.clone(), score));
                }
                ply += 1;
                Ok(())
            })?;
            let Some((_, ply, bag, v, played, score)) = choices.into_iter().min_by_key(|r| r.0)
            else {
                continue;
            };
            let moves = movegen::generate(&lex, &v.board, &[v.rack], bag);
            let recorded = moves
                .iter()
                .find(|m| m.score == score && Action::try_from(m.action).as_ref() == Ok(&played))
                .context("recorded action missing")?;
            let mut candidates = vec![Candidate {
                action: recorded.action,
                score,
                prior: 0.,
                samples: 0,
                mean: 0.,
            }];
            let comparison = selected_alternative
                .as_ref()
                .map(|(a, s)| (a, s))
                .or_else(|| opponent_move.as_ref().map(|(_, _, a, s)| (a, s)));
            if let Some((action, points)) = comparison {
                let other = moves
                    .iter()
                    .find(|m| {
                        m.score == *points && Action::try_from(m.action).as_ref() == Ok(action)
                    })
                    .context("opposing action absent at shared root")?;
                candidates.push(Candidate {
                    action: other.action,
                    score: other.score,
                    prior: 0.,
                    samples: 0,
                    mean: 0.,
                });
            } else {
                let greedy = static_choice(&lex, &klv, &v);
                if recorded.action != greedy.action {
                    candidates.extend(greedy.candidates);
                }
            }
            let deals = Deals::new(&lex, &v);
            if mechanisms {
                let (inner, nodes) = judge.context("mechanisms require a searched settlement")?;
                let c = &candidates[1];
                let used = c.action.consumed();
                let leave = std::array::from_fn(|i| v.rack[i] - used[i]);
                let rank = crab_core::player::shortlist(&lex, &klv, &v, 64)
                    .iter()
                    .position(|r| r.action == c.action)
                    .map(|i| i + 1);
                let bingo_score = |board: &[u8; 225], rack: crab_core::Rack, tiles: usize| {
                    movegen::generate(&lex, board, &[rack], tiles)
                        .iter()
                        .filter(|m| matches!(m.action, movegen::Action::Place(s) if s[6] != 0))
                        .map(|m| m.score)
                        .max()
                };
                let tape = (0..worlds).into_par_iter().map(|repeat| -> Result<_> {
                    let key = Sha256::digest(format!("opponent-mechanism-deal-v1/{}/{leg}/{ply}/{repeat}", pair.seed));
                    let seed = u64::from_le_bytes(key[..8].try_into()?);
                    let deal = deals.sample(seed);
                    let before = bingo_score(&v.board, deal.responder, bag);
                    let after = deals.fork(&deal).play(c);
                    let post = after.reply_view();
                    let remaining = post.as_ref().map(|r| r.unseen.iter().map(|&n| usize::from(n)).sum::<usize>() - r.opponent_rack_size);
                    let bingo = post.as_ref().zip(remaining).and_then(|(r, n)| bingo_score(&r.board, r.rack, n));
                    let mut outcomes = Vec::new();
                    for policy in [Policy::Greedy, Policy::StaticFirst, Policy::Searched, Policy::SearchedWide] {
                        let r = after.settle(&klv, policy, inner, nodes).map_err(anyhow::Error::msg)?;
                        let reply = r.first_reply.map(|(a, s)| super::crab::render_row(a, s, ""));
                        outcomes.push(json!({"spread":r.spread,"first_reply":reply,
                            "first_empty_proved":r.empty_proved,"four_ply_margin":r.reply_four.margin}));
                    }
                    Ok(json!({"deal":seed,"bag_after":remaining,"best_bingo_before":before,
                        "best_bingo_after":bingo,"policies":outcomes}))
                }).collect::<Result<Vec<_>>>()?;
                rows.push(json!({"seed":pair.seed,"leg":leg,"ply":ply,"bag":bag,"scores":v.scores,
                    "transcript":hash(&raw),"kwg":digest,"klv":klv_digest,"inner_worlds":inner,"node_cap":nodes,
                    "action":super::crab::render_row(c.action,c.score,""),"score":c.score,"classical64_rank":rank,
                    "legal_moves":moves.len(),"leave":super::rack(leave),
                    "leave_klv":klv.leave_value(&leave),"policies":["greedy","static-first","searched","searched-wide"],"worlds":tape}));
                continue;
            }
            let Some((inner, nodes)) = judge else {
                let mut sums = vec![[0.; 4]; candidates.len()];
                for repeat in 0..worlds {
                    let key = Sha256::digest(format!(
                        "classical12-horizon-v1/{}/{leg}/{ply}/{repeat}",
                        pair.seed
                    ));
                    let world = deals.fork(&deals.sample(u64::from_le_bytes(key[..8].try_into()?)));
                    for (sum, candidate) in sums.iter_mut().zip(&candidates) {
                        let after = world.play(candidate);
                        let values = after.cutoff_panel(&klv);
                        if repeat == 0 {
                            for (&value, replies) in values.iter().zip([1, 5, 7]) {
                                ensure!(
                                    value == after.cutoff(&klv, replies),
                                    "native horizon parity failure"
                                );
                            }
                        }
                        for (s, value) in sum.iter_mut().zip(values) {
                            *s += value;
                        }
                    }
                }
                for sum in sums.iter_mut().flatten() {
                    *sum /= worlds as f64;
                }
                rows.push(json!({"version":"classical12-horizon-v1","seed":pair.seed,"leg":leg,"ply":ply,
                    "sha256":hash(&raw),"kwg":digest,"klv":klv_digest,"worlds":worlds,
                    "actions":candidates.iter().map(|c|super::crab::render_row(c.action,c.score,"")).collect::<Vec<_>>(),
                    "means_d2_d6_d8_smooth6":sums}));
                continue;
            };
            #[cfg(feature = "searched-reply")]
            let forecast = if let Some((model, checksum)) = &model {
                let mut values = Vec::new();
                for candidate in &candidates {
                    let mut queries = Vec::new();
                    let mut points = 0.;
                    for repeat in 0..64 {
                        let key = Sha256::digest(format!(
                            "reply-forecast-v1/{}/{leg}/{ply}/{repeat}",
                            pair.seed
                        ));
                        let deal = u64::from_le_bytes(key[..8].try_into()?);
                        let after = deals.fork(&deals.sample(deal)).play(candidate);
                        if let Some(reply) = after.reply_view() {
                            queries.push(reply);
                        } else {
                            points +=
                                0.5 * f64::from(1 + after.terminal_spread().unwrap().signum());
                        }
                    }
                    if !queries.is_empty() {
                        let predicted = model
                            .predict_racks(&lex, &[queries])
                            .map_err(anyhow::Error::msg)?;
                        points += predicted.iter().map(|p| 1. - f64::from(p[2])).sum::<f64>();
                    }
                    values.push(points / 64.);
                }
                Some(json!({"sha256":checksum,"values":values,"deals":64}))
            } else {
                None
            };
            let outcomes = (0..worlds)
                .into_par_iter()
                .map(|repeat| -> Result<_> {
                    let key = Sha256::digest(format!(
                        "searched-gap-deal-v1/{}/{leg}/{ply}/{repeat}",
                        pair.seed
                    ));
                    let deal = u64::from_le_bytes(key[..8].try_into()?);
                    let world = deals.fork(&deals.sample(deal));
                    let mut actions = Vec::new();
                    for candidate in &candidates {
                        let after = world.play(candidate);
                        let mut arms = Vec::new();
                        for policy in [Policy::Greedy, Policy::Endgame, Policy::Searched] {
                            let r = after
                                .settle(&klv, policy, inner, nodes)
                                .map_err(anyhow::Error::msg)?;
                            arms.push(json!({
                                "spread":r.spread,"first_empty_exact":r.empty_proved,
                                "empty_nodes":r.empty_nodes,"searched_changes":r.reply_changes
                            }));
                        }
                        actions.push(arms);
                    }
                    Ok(json!({"deal":deal,"actions":actions}))
                })
                .collect::<Result<Vec<_>>>()?;
            let actor = game.turns[ply].actor;
            rows.push(json!({"version":"searched-gap-v1","sha256":hash(&raw),"kwg":digest,"klv":klv_digest,"seed":pair.seed,"leg":leg,"ply":ply,"actor":pair.players[actor],"bag":bag,"scores":v.scores,"cgp":game.turns[ply].cgp,"inner_worlds":inner,"node_cap":nodes,"actions":candidates.iter().map(|c|super::crab::render_row(c.action,c.score,"")).collect::<Vec<_>>(),"worlds":outcomes}));
            if paired {
                rows.last_mut().unwrap()["version"] = json!("paired-choice-v1");
                rows.last_mut().unwrap()["challenger"] = json!(pair.players[1]);
            }
            #[cfg(feature = "searched-reply")]
            if let Some(f) = forecast {
                rows.last_mut().unwrap()["forecast"] = f;
            }
        }
        ensure!(turn.is_none() || rows.len() == 1, "requested turn absent");
        for row in rows {
            println!("{row}");
        }
    }
    Ok(())
}

/// Compare the trained response distribution to actual 12-worker opponent
/// choices. Replay exposes only the moving player's observation to the model.
#[cfg(feature = "searched-reply")]
fn opponent_replies(args: &[String]) -> Result<()> {
    use crab_inference::searched_reply::{Model, Query};
    let [checkpoint, graph, leaves, files @ ..] = args else {
        anyhow::bail!("--opponent-replies CHECKPOINT KWG KLV STRONG_12_PAIR...");
    };
    ensure!(!files.is_empty());
    let kwg = fs::read(graph)?;
    let kwg_sha = hash(&kwg);
    ensure!(kwg_sha == crab_arena::factual::GRAPH);
    let lex = Kwg::from_bytes(&kwg).map_err(anyhow::Error::msg)?;
    let klv = Klv::from_bytes(&fs::read(leaves)?).map_err(anyhow::Error::msg)?;
    let model = Model::load(checkpoint.as_ref()).map_err(anyhow::Error::msg)?;
    let checkpoint_sha = crab_arena::factual::digest(checkpoint.as_ref())?;
    let mut seen = std::collections::HashSet::new();
    for file in files {
        let bytes = fs::read(file)?;
        let pair: Match = serde_json::from_slice(&bytes)?;
        ensure!(
            pair.kwg_sha256 == kwg_sha
                && pair.games.len() == 2
                && seen.insert(pair.seed)
                && pair.args.len() >= 12
                && super::strong_mode(&pair.args[10])
                && super::strong_threads(&pair.args[11])? == [12, 12]
                && pair.second_clock_ns.unwrap_or(pair.clock_ns) == pair.clock_ns,
            "expected an equal-clock 12/12 pair"
        );
        let mut queries = Vec::new();
        let mut replies = Vec::new();
        for (leg, game) in pair.games.iter().enumerate() {
            let mut ply = 0;
            game_with_observer(&pair, leg, &lex, None, Some(game), |obs, action, score| {
                let seat = obs.public.turn;
                let actor = game.seats[seat];
                let opponent = &pair.players[actor];
                if matches!(opponent.as_str(), "macondo" | "magpie") && obs.bag_size >= 8 {
                    let v = View::of(obs);
                    let greedy = static_choice(&lex, &klv, &v);
                    let a = Action::try_from(greedy.action).map_err(anyhow::Error::msg)?;
                    let bingo =
                        |mv: &Action| matches!(mv, Action::Place(tiles) if tiles.len() == 7);
                    queries.push(Query::new(&lex, &v));
                    replies.push(
                        json!({"leg":leg,"ply":ply,"player":opponent,"bag":obs.bag_size,
                        "score":score,"bingo":bingo(action),"static_score":greedy.score,
                        "static_bingo":bingo(&a),"same_static_action":a == *action}),
                    );
                }
                ply += 1;
                Ok(())
            })?;
        }
        let mut predictions = Vec::new();
        for chunk in queries.chunks(512) {
            predictions.extend(
                model
                    .predict(&chunk.iter().collect::<Vec<_>>())
                    .map_err(anyhow::Error::msg)?,
            );
        }
        ensure!(!replies.is_empty() && replies.len() == predictions.len());
        for (r, p) in replies.iter_mut().zip(predictions) {
            r["forecast_score"] = json!(p[0]);
            r["forecast_bingo"] = json!(p[1]);
        }
        println!(
            "{}",
            json!({"seed":pair.seed,"archive":hash(&bytes),"checkpoint":checkpoint_sha,
            "clock_ns":pair.clock_ns,"requested_roots":files.len(),"opponent_replies":replies})
        );
    }
    Ok(())
}
