//! Replay recorded native-D6 bag-one turns through the certified wiring.
//! Each turn runs today's move (one_tile on the recorded budget), then the v2
//! guard on whatever time is left before that same deadline, and reports
//! whether the move departed, its certificate and the wall time used.
use super::*;
use crab_core::{klv::Klv, player::View};

pub(super) fn run(args: &[String]) -> Result<()> {
    if let [flag, rest @ ..] = args
        && flag == "--empty"
    {
        return run_empty(rest);
    }
    if let [flag, rest @ ..] = args
        && flag == "--v2"
    {
        return run_v2(rest);
    }
    if let [flag, rest @ ..] = args
        && flag == "--exact"
    {
        return run_exact(rest);
    }
    let (args, pass_replies) = match args {
        [flag, n, rest @ ..] if flag == "--pass-replies" => (rest, n.parse::<usize>()?),
        _ => (args, 0),
    };
    let [leaves, threads, pairs @ ..] = args else {
        anyhow::bail!("certified-replay [--empty | --v2 | --pass-replies N] KLV THREADS PAIRS...")
    };
    let threads: usize = threads.parse()?;
    let klv = Klv::from_bytes(&fs::read(leaves)?).map_err(anyhow::Error::msg)?;
    for path in pairs {
        let m: Match = serde_json::from_slice(&fs::read(path)?)?;
        let kwg = fs::read(&m.args[2])?;
        ensure!(m.kwg_sha256 == hash(&kwg), "archived KWG differs");
        let lex = Kwg::from_bytes(&kwg).map_err(anyhow::Error::msg)?;
        lex.word_map();
        let cpu = m.players.iter().position(|p| p == "crab-deep").context("missing native Crab")?;
        for (leg, game) in m.games.iter().enumerate() {
            let mut ply = 0usize;
            game_with_observer(&m, leg, &lex, None, Some(game), |obs, played, score| {
                let turn = &game.turns[ply];
                ply += 1;
                if turn.actor != cpu || turn.bag_count != 1 {
                    return Ok(());
                }
                let view = View::of(obs);
                let budget = Duration::from_millis(turn.budget_ms.context("missing budget")?);
                let start = Instant::now();
                let deadline = start + budget;
                // As the certified player: the one-tile search leaves the teardown reserve.
                let search_deadline = crab::bag_one_search_deadline(deadline);
                let today = if pass_replies > 0 {
                    crab_core::player::one_tile::choose_parallel_pass_replies(&lex, &klv, &view, search_deadline, threads, pass_replies)
                } else {
                    crab_core::player::one_tile::choose_parallel(&lex, &klv, &view, search_deadline, threads, true)
                };
                let today_us = start.elapsed().as_micros();
                let mut cleanup = Default::default();
                let (chosen, s, trace) =
                    crab::certified_bag_one(&lex, &klv, &view, deadline, threads, &today, None, &mut cleanup);
                let total_us = start.elapsed().as_micros();
                drop(cleanup);
                let row = |a: crab_core::movegen::Action, s: i32| crab::render_row(a, s, "").split(" [").next().unwrap_or("").to_string();
                let same_as_archive = super::action(&row(today.action, today.score), &obs.public.board, false)
                    .is_ok_and(|parsed| parsed == (played.clone(), score));
                println!("{}", serde_json::json!({
                    "seed": m.seed, "leg": leg, "ply": ply - 1, "budget_us": budget.as_micros(),
                    "today_us": today_us, "total_us": total_us,
                    "archived": turn.row.as_deref().and_then(|r| r.split(" [").next()), "today": row(today.action, today.score),
                    "today_matches_archive": same_as_archive,
                    "played": row(chosen, s), "departed": chosen != today.action, "trace": trace.trim(),
                    "mass": view.opponent_rack_size + 1, "phases_us": today.phases_us,
                    "late_jobs": today.late_jobs, "max_job_overshoot_us": today.max_job_overshoot_us,
                    "max_job_start_after_until_us": today.max_job_start_after_until_us,
                    "batches_done_us": today.batches_done_us,
                    "screened": today.screened, "postdraw_states": today.postdraw_states,
                }));
                Ok(())
            })?;
        }
    }
    Ok(())
}

/// Empty-bag turns: today's v1 match solve on the recorded budget, then the
/// exact-spread follow-up on the time left. For a departure, the played
/// move's own exact final spread is solved afterwards (outside the clock) so
/// the spread gained is a certified difference.
fn run_empty(args: &[String]) -> Result<()> {
    let [_leaves, threads, pairs @ ..] = args else {
        anyhow::bail!("certified-replay --empty KLV THREADS PAIRS...")
    };
    let threads: usize = threads.parse()?;
    for path in pairs {
        let m: Match = serde_json::from_slice(&fs::read(path)?)?;
        let kwg = fs::read(&m.args[2])?;
        ensure!(m.kwg_sha256 == hash(&kwg), "archived KWG differs");
        let lex = Kwg::from_bytes(&kwg).map_err(anyhow::Error::msg)?;
        lex.word_map();
        let cpu = m.players.iter().position(|p| p == "crab-deep").context("missing native Crab")?;
        for (leg, game) in m.games.iter().enumerate() {
            let mut ply = 0usize;
            game_with_observer(&m, leg, &lex, None, Some(game), |obs, played, score| {
                let turn = &game.turns[ply];
                ply += 1;
                if turn.actor != cpu || turn.bag_count != 0 {
                    return Ok(());
                }
                let view = View::of(obs);
                let budget = Duration::from_millis(turn.budget_ms.context("missing budget")?);
                let start = Instant::now();
                let deadline = start + budget;
                let workers = if budget < Duration::from_millis(100) { 1 } else { threads };
                let end = crab_core::player::endgame::solve_match_parallel(&lex, &view, deadline, workers);
                let today_us = start.elapsed().as_micros();
                let (chosen, s, trace) = crab::certify_empty_spread(&lex, obs, &view, deadline, end.outcome, end.best);
                let total_us = start.elapsed().as_micros();
                let row = |a: crab_core::movegen::Action, s: i32| crab::render_row(a, s, "").split(" [").next().unwrap_or("").to_string();
                let same_as_archive = super::action(&row(end.best.0, end.best.1), &obs.public.board, false)
                    .is_ok_and(|parsed| parsed == (played.clone(), score));
                // Exact final spread after today's move, from the mover's side.
                let mut today_spread = None;
                if chosen != end.best.0 {
                    let mut after = Referee::sample_hidden(obs.public, obs.own.rack, 0, 0).map_err(anyhow::Error::msg)?;
                    let (mv, sc) = super::action(&row(end.best.0, end.best.1), &obs.public.board, false)?;
                    ensure!(after.play(mv, |w| lex.contains_word(w)) == Ok(sc), "replayed move illegal");
                    let next = after.observation(if obs.public.turn == 0 { Seat::Second } else { Seat::First });
                    if next.public.terminal {
                        let p = next.public.scores;
                        today_spread = Some(if obs.public.turn == 0 { p[0] - p[1] } else { p[1] - p[0] });
                    } else {
                        let r = crab_core::player::endgame::v2::solve_spread(&lex, &View::of(&next), Instant::now() + Duration::from_secs(30), u64::MAX);
                        today_spread = r.spread.map(|x| -x);
                    }
                }
                println!("{}", serde_json::json!({
                    "seed": m.seed, "leg": leg, "ply": ply - 1, "budget_us": budget.as_micros(),
                    "today_us": today_us, "total_us": total_us, "outcome": format!("{:?}", end.outcome),
                    "archived": turn.row.as_deref().and_then(|r| r.split(" [").next()), "today": row(end.best.0, end.best.1),
                    "today_matches_archive": same_as_archive, "played": row(chosen, s),
                    "departed": chosen != end.best.0, "today_exact_spread": today_spread, "trace": trace.trim(),
                }));
                Ok(())
            })?;
        }
    }
    Ok(())
}

/// Exact final spread, from the mover's side, after `row` at an empty bag;
/// solved off the clock. None if the proof does not finish in 30 s.
fn exact_after(lex: &Kwg, obs: &crab_core::Observation<'_, Public, Vec<crab_core::referee::Draw>>, row: &str) -> Result<Option<i32>> {
    let mut after = Referee::sample_hidden(obs.public, obs.own.rack, 0, 0).map_err(anyhow::Error::msg)?;
    let (mv, sc) = super::action(row, &obs.public.board, false)?;
    ensure!(after.play(mv, |w| lex.contains_word(w)) == Ok(sc), "replayed move illegal");
    let next = after.observation(if obs.public.turn == 0 { Seat::Second } else { Seat::First });
    if next.public.terminal {
        let p = next.public.scores;
        return Ok(Some(if obs.public.turn == 0 { p[0] - p[1] } else { p[1] - p[0] }));
    }
    let r = crab_core::player::endgame::v2::solve_spread(lex, &View::of(&next), Instant::now() + Duration::from_secs(30), u64::MAX);
    Ok(r.spread.map(|x| -x))
}

/// `crab-deep-v2` against `crab-deep-certified` on every recorded D6
/// empty-bag turn (bag one is the same certified path in both), each on the
/// recorded budget. `--clock-only` runs v2 alone and skips the exact solves (v2 first, on one
/// table kept across the run as the player keeps it). At an empty bag, both
/// moves' exact final spreads are then solved off the clock, so a differing
/// pair is compared exactly where both proofs finish, and v2's claimed spread
/// is checked against the referee.
fn run_v2(args: &[String]) -> Result<()> {
    let (clock_only, args) = match args {
        [flag, rest @ ..] if flag == "--clock-only" => (true, rest),
        _ => (false, args),
    };
    let [leaves, threads, pairs @ ..] = args else {
        anyhow::bail!("certified-replay --v2 [--clock-only] KLV THREADS PAIRS...")
    };
    let threads: usize = threads.parse()?;
    let klv = Klv::from_bytes(&fs::read(leaves)?).map_err(anyhow::Error::msg)?;
    let state: crab::V2State = (crab_core::player::endgame::v2::Table::new(1 << 20), Default::default());
    for path in pairs {
        let m: Match = serde_json::from_slice(&fs::read(path)?)?;
        let kwg = fs::read(&m.args[2])?;
        ensure!(m.kwg_sha256 == hash(&kwg), "archived KWG differs");
        let lex = Kwg::from_bytes(&kwg).map_err(anyhow::Error::msg)?;
        lex.word_map();
        let cpu = m.players.iter().position(|p| p == "crab-deep").context("missing native Crab")?;
        for (leg, game) in m.games.iter().enumerate() {
            let mut ply = 0usize;
            game_with_observer(&m, leg, &lex, None, Some(game), |obs, _played, _score| {
                let turn = &game.turns[ply];
                ply += 1;
                if turn.actor != cpu || turn.bag_count != 0 {
                    return Ok(());
                }
                let view = View::of(obs);
                let budget = Duration::from_millis(turn.budget_ms.context("missing budget")?);
                let row = |a: crab_core::movegen::Action, s: i32| crab::render_row(a, s, "").split(" [").next().unwrap_or("").to_string();
                let start = Instant::now();
                let (va, vs, vtrace) = crab::v2_late(&state, &lex, &klv, &view, turn.bag_count, start + budget, threads);
                let v2_us = start.elapsed().as_micros();
                if clock_only {
                    println!("{}", serde_json::json!({
                        "seed": m.seed, "leg": leg, "ply": ply - 1, "bag": 0, "budget_us": budget.as_micros(),
                        "v2_us": v2_us, "v2": row(va, vs), "v2_trace": vtrace.trim(),
                    }));
                    return Ok(());
                }
                let start = Instant::now();
                let deadline = start + budget;
                let mut cleanup = Default::default();
                let (ca, cs, ctrace) = if turn.bag_count == 0 {
                    let workers = if budget < Duration::from_millis(100) { 1 } else { threads };
                    let end = crab_core::player::endgame::solve_match_parallel(&lex, &view, deadline, workers);
                    let (a, s, t) = crab::certify_empty_spread(&lex, obs, &view, deadline, end.outcome, end.best);
                    (a, s, format!("{t}endgame-match={:?}", end.outcome))
                } else {
                    let search_deadline = crab::bag_one_search_deadline(deadline);
                    let today = crab_core::player::one_tile::choose_parallel(&lex, &klv, &view, search_deadline, threads, true);
                    crab::certified_bag_one(&lex, &klv, &view, deadline, threads, &today, None, &mut cleanup)
                };
                let certified_us = start.elapsed().as_micros();
                drop(cleanup);
                let (v2_row, cert_row) = (row(va, vs), row(ca, cs));
                let claimed: Option<i32> = vtrace.split(" spread=").nth(1).and_then(|t| t.split(' ').next()).and_then(|t| t.parse().ok());
                let (mut v2_exact, mut cert_exact) = (None, None);
                if turn.bag_count == 0 && (claimed.is_some() || va != ca) {
                    v2_exact = exact_after(&lex, obs, &v2_row)?;
                    if let (Some(c), Some(x)) = (claimed, v2_exact) {
                        ensure!(c == x, "v2 claimed spread {c} but its move settles at {x}: seed {} leg {leg} ply {}", m.seed, ply - 1);
                    }
                    if va != ca {
                        cert_exact = exact_after(&lex, obs, &cert_row)?;
                    }
                }
                println!("{}", serde_json::json!({
                    "seed": m.seed, "leg": leg, "ply": ply - 1, "bag": turn.bag_count, "budget_us": budget.as_micros(),
                    "v2_us": v2_us, "certified_us": certified_us,
                    "v2": v2_row, "certified": cert_row, "differs": va != ca,
                    "v2_exact": v2_exact, "certified_exact": cert_exact,
                    "v2_trace": vtrace.trim(), "certified_trace": ctrace.trim(),
                }));
                Ok(())
            })?;
        }
    }
    Ok(())
}

/// `--exact SECONDS PAIR LEG PLY ROW...`: the exact final spread, from the
/// mover's side, after each ROW at a recorded empty-bag turn, each solved for
/// up to SECONDS (single thread, fresh table). Prints null when unproved.
fn run_exact(args: &[String]) -> Result<()> {
    let [seconds, pair, leg, ply, rows @ ..] = args else {
        anyhow::bail!("certified-replay --exact SECONDS PAIR LEG PLY ROW...")
    };
    let (seconds, leg, ply): (u64, usize, usize) = (seconds.parse()?, leg.parse()?, ply.parse()?);
    let m: Match = serde_json::from_slice(&fs::read(pair)?)?;
    let kwg = fs::read(&m.args[2])?;
    ensure!(m.kwg_sha256 == hash(&kwg), "archived KWG differs");
    let lex = Kwg::from_bytes(&kwg).map_err(anyhow::Error::msg)?;
    lex.word_map();
    let game = m.games.get(leg).context("leg absent")?;
    let mut at = 0usize;
    game_with_observer(&m, leg, &lex, None, Some(game), |obs, _, _| {
        if at == ply {
            ensure!(obs.bag_size == 0, "not an empty-bag turn");
            for row in rows {
                let start = Instant::now();
                let x = exact_within(&lex, obs, row, Duration::from_secs(seconds))?;
                println!("{}", serde_json::json!({"pair": pair, "leg": leg, "ply": ply, "row": row,
                    "exact": x, "secs": start.elapsed().as_secs_f64()}));
            }
        }
        at += 1;
        Ok(())
    })?;
    Ok(())
}

fn exact_within(lex: &Kwg, obs: &crab_core::Observation<'_, Public, Vec<crab_core::referee::Draw>>, row: &str, limit: Duration) -> Result<Option<i32>> {
    let mut after = Referee::sample_hidden(obs.public, obs.own.rack, 0, 0).map_err(anyhow::Error::msg)?;
    let (mv, sc) = super::action(row, &obs.public.board, false)?;
    ensure!(after.play(mv, |w| lex.contains_word(w)) == Ok(sc), "replayed move illegal");
    let next = after.observation(if obs.public.turn == 0 { Seat::Second } else { Seat::First });
    if next.public.terminal {
        let p = next.public.scores;
        return Ok(Some(if obs.public.turn == 0 { p[0] - p[1] } else { p[1] - p[0] }));
    }
    let r = crab_core::player::endgame::v2::solve_spread(lex, &View::of(&next), Instant::now() + limit, u64::MAX);
    Ok(r.spread.map(|x| -x))
}
