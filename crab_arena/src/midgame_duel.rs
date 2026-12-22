//! Hold both legal moves fixed to measure continuation error independently of
//! root admission, successive halving and the clock-dependent number of samples.
use super::{Action, Kwg, action};
use anyhow::{Context, Result, ensure};
use crab_core::{
    Observation,
    klv::Klv,
    movegen,
    player::{
        Candidate, View, midgame,
        searched_settlement::{Deals, Policy},
    },
    referee::{Draw, Public},
};
use rayon::prelude::*;
use std::{
    fs,
    time::{Duration, Instant},
};

/// Compare the original four finalists and a separate nomination on the same
/// complete terminal worlds. Both choices use the recorded actor's search seed.
pub(super) fn nomination(
    lex: &Kwg,
    klv: &Klv,
    v: &View,
    seed: u64,
    rounds: u64,
    threads: usize,
) -> Result<()> {
    ensure!(rounds >= 8 && (1..=12).contains(&threads));
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(threads)
        .build()?;
    let start = Instant::now();
    let until = start + Duration::from_secs(600);
    let native = crab_core::player::cutoff::search_deep(lex, klv, v, seed, until, rounds, &pool);
    let rows = &native.candidates;
    let mut field = rows[..4.min(rows.len())].to_vec();
    let screen_end = Instant::now();
    let nominee = if rows.len() > 4 {
        ensure!(native.rounds == rounds, "incomplete D6 admission field");
        let i = midgame::nominate(lex, klv, v, rows, seed, until, &pool)
            .context("incomplete nomination")?;
        field.push(rows[i].clone());
        Some(i)
    } else {
        None
    };
    let nomination_end = Instant::now();
    let race = midgame::refine(lex, klv, v, &field, seed, rounds, until, &pool);
    ensure!(
        field.len() == 1 || race.worlds == rounds,
        "incomplete terminal field"
    );
    let expanded_end = Instant::now();
    // Fixed-work decisions use every arm on every ordinal. Adding a row at
    // the end cannot change the winner unless that row wins.
    let four = if race.rank == 4 {
        let control = midgame::refine(lex, klv, v, &field[..4], seed, rounds, until, &pool);
        ensure!(
            control.worlds == rounds,
            "incomplete four-candidate control"
        );
        control.rank
    } else {
        race.rank
    };
    let actions: Vec<_> = field
        .iter()
        .map(|c| super::crab::render_row(c.action, c.score, ""))
        .collect();
    println!(
        "{}",
        serde_json::json!({
            "actions":actions, "native_field":rows.len(), "nominee_d6_rank":nominee.map(|i| i+1),
            "four":four, "expanded":race.rank, "gaps":race.gaps, "se":race.errors,
            "controls":race.controls.iter().map(super::crab::control_summary).collect::<Vec<_>>(),
            "worlds":race.worlds, "seed":seed, "nomination_ms":(nomination_end-screen_end).as_millis(),
            "expanded_ms":(expanded_end-start).as_millis(), "elapsed_ms":start.elapsed().as_millis(),
        })
    );
    Ok(())
}

/// Use the same D6 field and outer tape for both continuation policies.
pub(super) fn fidelity(
    lex: &Kwg,
    klv: &Klv,
    v: &View,
    seed: u64,
    screen: u64,
    rounds: u64,
    threads: usize,
) -> Result<()> {
    ensure!(screen > 0 && rounds >= 8 && (1..=12).contains(&threads));
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(threads)
        .build()?;
    let until = Instant::now() + Duration::from_secs(3600);
    let native = crab_core::player::cutoff::search_deep(lex, klv, v, seed, until, screen, &pool);
    let field = &native.candidates[..4.min(native.candidates.len())];
    ensure!(field.len() == 1 || native.rounds == screen);
    let evaluate = |policy| -> Result<_> {
        let start = Instant::now();
        let race =
            midgame::refine_with_policy(lex, klv, v, field, seed, rounds, until, &pool, policy);
        ensure!(field.len() == 1 || race.worlds == rounds);
        Ok(
            serde_json::json!({"rank":race.rank,"gaps":race.gaps, "se":race.errors,
            "worlds":race.worlds, "empty":race.empty, "unresolved":race.unresolved,
            "elapsed_ms":start.elapsed().as_millis()}),
        )
    };
    let actions: Vec<_> = field
        .iter()
        .map(|c| super::crab::render_row(c.action, c.score, ""))
        .collect();
    let narrow = evaluate(midgame::ReplySearch::Narrow)?;
    let strong = evaluate(midgame::ReplySearch::SearchedWide)?;
    println!(
        "{}",
        serde_json::json!({"actions":actions,"seed":seed,"screen":screen,"narrow":narrow,"strong":strong})
    );
    Ok(())
}

/// Retrospectively score the predictive rack distribution. The recorded rack
/// first enters the calculation after the observer's two filters are built.
pub(super) fn rack_grade(
    lex: &Kwg,
    leaves: &str,
    obs: &Observation<'_, Public, Vec<Draw>>,
    truth: crab_core::Rack,
    position: (u64, usize, usize),
) -> Result<()> {
    use crab_core::belief::{
        Settings,
        history::{self, Filter, History},
        physical_probability,
    };
    let klv = Klv::from_bytes(&fs::read(leaves)?).map_err(anyhow::Error::msg)?;
    let seed = 0x4c40555d19f104ddu64;
    let until = Instant::now() + Duration::from_secs(600);
    let past = history::observations(obs).map_err(anyhow::Error::msg)?;
    let last = past
        .last()
        .context("a previous opponent move is required")?;
    let settings = Settings::default();
    let mut history = History::new(settings, seed);
    let carried = history
        .posterior(lex, &klv, obs, until)
        .map_err(anyhow::Error::msg)?
        .context("incomplete carried rack estimate")?;
    let projected = history
        .projection(lex, &klv, obs, until)
        .map_err(anyhow::Error::msg)?
        .context("incomplete projected rack estimate")?;
    let mut filter = Filter::default();
    let single = filter.update(
        lex,
        &klv,
        last,
        &settings,
        until,
        seed.wrapping_add((past.len() - 1) as u64),
    );
    let prior = physical_probability(&obs.unseen, &truth);
    ensure!(prior > 0. && (single.enumerated || single.racks == settings.max_racks));
    let single_projection = filter
        .projection(&obs.unseen)
        .context("incomplete seven-tile pool")?;
    let probabilities = [
        single.rack_probability(&truth),
        carried.rack_probability(&truth),
    ]
    .map(|p| p.unwrap_or(prior));
    println!(
        "{}",
        serde_json::json!({"position":position,"bag":obs.bag_size,
        "observations":past.len(),"uniform":prior,"single":probabilities[0],"carried":probabilities[1],
        "single_projected":single_projection.probability(&truth),
        "carried_projected":projected.probability(&truth),
        "ess":[single.effective,carried.effective],"racks":[single.racks,carried.racks]})
    );
    Ok(())
}

pub(super) fn forced_field<'a>(
    lex: &Kwg,
    obs: &Observation<'_, Public, Vec<Draw>>,
    view: &View,
    rows: impl IntoIterator<Item = &'a String>,
) -> Result<Vec<Candidate>> {
    let legal = movegen::generate(lex, &view.board, &[view.rack], obs.bag_size);
    let mut field = Vec::new();
    for row in rows {
        let (mv, score) = action(row, &obs.public.board, false)?;
        let m = legal
            .iter()
            .find(|m| m.score == score && Action::try_from(m.action).as_ref() == Ok(&mv))
            .context("forced action missing from legal field")?;
        ensure!(
            !field.iter().any(|c: &Candidate| c.action == m.action),
            "duplicate forced action"
        );
        field.push(Candidate {
            action: m.action,
            score,
            prior: 0.,
            mean: 0.,
            samples: 0,
        });
    }
    Ok(field)
}

pub(super) fn run(
    mode: &str,
    lex: &Kwg,
    leaves: &str,
    obs: &Observation<'_, Public, Vec<Draw>>,
    position: (u64, usize, usize),
    args: &[String],
    recorded_responder: Option<crab_core::Rack>,
) -> Result<()> {
    let [n, threads, tape, a, b, profiles @ ..] = args else {
        anyhow::bail!("expected WORLDS THREADS SEED and two quoted action rows");
    };
    let wdl = matches!(profiles, [_, kind] if kind == "wdl");
    let endgame_nodes = match (mode, profiles) {
        ("settlement-rack-duel", [n, _]) if wdl => n.parse::<u64>()?,
        ("settlement-rack-duel", [n]) => n.parse::<u64>()?,
        ("prefix-duel", _) | (_, []) => 32_768,
        _ => anyhow::bail!("unexpected continuation profile"),
    };
    ensure!(endgame_nodes > 0);
    ensure!(recorded_responder.is_some() == (mode == "settlement-rack-duel"));
    let n: u64 = n.parse()?;
    let tape: u64 = tape.parse()?;
    let threads = threads.parse()?;
    ensure!(
        (obs.bag_size >= 8 || (recorded_responder.is_some() && obs.bag_size > 0))
            && n > 1
            && (1..=12).contains(&threads)
    );
    let view = View::of(obs);
    let field = forced_field(lex, obs, &view, [a, b])?;
    let klv = Klv::from_bytes(&fs::read(leaves)?).map_err(anyhow::Error::msg)?;
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(threads)
        .build()?;
    let start = Instant::now();
    if mode == "boundary-duel" {
        let result = crab_core::player::boundary::witness(
            lex, &klv, &view, &field, tape, n, &pool).context("incomplete boundary witness")?;
        println!("{}",serde_json::json!({"mode":mode,"position":position,"seed":tape,"actions":[a,b],
            "worlds":n,"means":result.means,"se":result.standard_errors,
            "residual_se":result.residual_errors,"counts":result.settlement_work,
            "response":result.response,"response_work":result.response_work,
            "elapsed_ms":start.elapsed().as_millis()}));
        return Ok(());
    }
    if mode == "prefix-duel" {
        let [front, tail] = profiles else {
            anyhow::bail!("expected first-four and later reply policies");
        };
        let policy = |s: &str| {
            Ok(match s {
                "static" => midgame::ReplySearch::Static,
                "narrow" => midgame::ReplySearch::Narrow,
                "strong" => midgame::ReplySearch::SearchedWide,
                "counter" => midgame::ReplySearch::Counterplay,
                _ => anyhow::bail!("expected static, narrow, strong or counter"),
            })
        };
        let result = midgame::prefix::compare(
            lex,
            &klv,
            &view,
            &field,
            None,
            tape,
            n,
            start + Duration::from_secs(3600),
            &pool,
            policy(front)?,
            policy(tail)?,
            None,
        );
        ensure!(result.worlds == n, "incomplete prefix comparison");
        println!(
            "{}",
            serde_json::json!({"mode":mode,"position":position,"seed":tape,"actions":[a,b],
            "first":front,"tail":tail,"worlds":n,"gaps":result.gaps[1],"errors":result.errors[1],
            "work_us":result.work.map(|t|t.as_micros()),"empty":result.empty,"unresolved":result.unresolved,
            "elapsed_ms":start.elapsed().as_millis()})
        );
        return Ok(());
    }
    if mode == "refill-duel" {
        let (means, errors) = midgame::refill_duel(
            lex,
            &klv,
            &view,
            &field,
            tape,
            n,
            start + Duration::from_secs(3600),
            &pool,
        )
        .context("refill duel exhausted wall guard")?;
        println!(
            "{}",
            serde_json::json!({"mode":mode,"position":position,"actions":[a,b],
            "seed":tape,"worlds":n,"gap":means,"se":errors,"elapsed_ms":start.elapsed().as_millis()})
        );
        return Ok(());
    }
    let mut unresolved_by_arm = [0usize; 2];
    let (gap, se, empty, unresolved) = if matches!(mode, "nested-duel" | "nested-wide-duel") {
        let policy = if mode == "nested-wide-duel" {
            midgame::ReplySearch::SearchedWide
        } else {
            midgame::ReplySearch::Narrow
        };
        let race = midgame::refine_with_policy(
            lex,
            &klv,
            &view,
            &field,
            tape,
            n,
            start + Duration::from_secs(3600),
            &pool,
            policy,
        );
        ensure!(race.worlds == n, "incomplete fixed duel");
        (
            race.gaps[1],
            race.errors[1].unwrap(),
            race.empty,
            race.unresolved,
        )
    } else {
        let deals = Deals::new(lex, &view);
        let rows = pool.install(|| {
            (0..n)
                .into_par_iter()
                .map(|i| -> Result<_> {
                    let seed = tape.wrapping_add(i);
                    let deal = recorded_responder.map_or_else(
                        || deals.sample(seed),
                        |rack| deals.with_responder(rack, seed),
                    );
                    if mode == "native-confirm-duel" {
                        let fork = deals.fork(&deal);
                        let gap = fork.play(&field[1]).cutoff(&klv, 5)
                            - fork.play(&field[0]).cutoff(&klv, 5);
                        return Ok((gap, gap * gap, 0, [0; 2]));
                    }
                    let mut values = [0.; 2];
                    let mut empty = 0;
                    let mut unresolved = [0; 2];
                    for (j, c) in field.iter().enumerate() {
                        let fork = deals.fork(&deal).play(c);
                        let (value, proved) = if wdl {
                            fork.searched_prefix(16)
                                .wide_match_grade(&klv, endgame_nodes)
                                .map_err(anyhow::Error::msg)?
                        } else {
                            let settled = fork
                                .settle(&klv, Policy::SearchedWide, 16, endgame_nodes)
                                .map_err(anyhow::Error::msg)?;
                            (
                                0.5 * f64::from(1 + settled.spread.signum()),
                                settled.empty_proved,
                            )
                        };
                        values[j] = value;
                        empty += usize::from(proved.is_some());
                        unresolved[j] = usize::from(proved == Some(false));
                    }
                    let gap = values[1] - values[0];
                    Ok((gap, gap * gap, empty, unresolved))
                })
                .collect::<Result<Vec<_>>>()
        })?;
        let (sum, squares, empty, unresolved) = rows
            .into_iter()
            .fold((0., 0., 0, [0; 2]), |(s, q, e, u), (x, y, f, v)| {
                (s + x, q + y, e + f, [u[0] + v[0], u[1] + v[1]])
            });
        unresolved_by_arm = unresolved;
        let size = n as f64;
        let gap = sum / size;
        (
            gap,
            ((squares / size - gap * gap).max(0.) / (size - 1.)).sqrt(),
            empty,
            unresolved.iter().sum(),
        )
    };
    println!(
        "{}",
        serde_json::json!({"position":position, "actions":[a,b], "mode":mode,
        "seed":tape, "worlds":n, "gap":gap, "se":se, "empty":empty,
        "unresolved":unresolved,"unresolved_by_arm":recorded_responder.map(|_|unresolved_by_arm),"endgame_nodes":endgame_nodes,"wdl":wdl, "elapsed_ms":start.elapsed().as_millis()})
    );
    Ok(())
}

/// Native valuation control for a learned four-ply witness. All other inputs
/// match the learned search, including the hidden deal and public reply seeds.
pub(super) fn native_cutoff(
    lex: &Kwg,
    klv: &Klv,
    obs: &Observation<'_, Public, Vec<Draw>>,
    args: &[String],
) -> Result<()> {
    use crab_core::{
        belief::{Settings, history::History},
        player::cutoff::{self, Allocation, PublicReplies, RolloutSchedule},
    };
    let [seed, n, threads, rows @ ..] = args else {
        anyhow::bail!("expected a tape seed, world count, workers and forced actions");
    };
    let seed = seed.parse()?;
    let n = n.parse()?;
    let threads = threads.parse()?;
    ensure!(
        (8..=86).contains(&obs.bag_size)
            && n > 1
            && (1..=64).contains(&rows.len())
            && (1..=12).contains(&threads)
    );
    let view = View::of(obs);
    let field = forced_field(lex, obs, &view, rows)?;
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(threads)
        .build()?;
    let until = Instant::now() + Duration::from_secs(3600);
    let posterior = History::new(Settings::default(), 0x4c40555d19f104dd)
        .posterior(lex, klv, obs, until)
        .map_err(anyhow::Error::msg)?;
    let mut arms = vec![];
    for (prior, belief) in [("uniform", None), ("carried", posterior.as_deref())] {
        for (policy_name, policy) in [
            ("static", midgame::ReplySearch::Static),
            ("counterplay", midgame::ReplySearch::Counterplay),
        ] {
            let x = cutoff::search_optional_afterboards(
                lex,
                klv,
                &view,
                field.clone(),
                seed,
                until,
                n,
                &pool,
                RolloutSchedule {
                    total_plies: 4,
                    batch_size: 128,
                    allocation: Allocation::Confidence,
                },
                Some(PublicReplies { policy, belief }),
                |_, _, _, _| None::<()>,
                |rows, _, _| {
                    assert!(rows.is_empty());
                    true
                },
            );
            ensure!(x.rounds == n && x.candidates.iter().all(|c| c.samples == n));
            let ranked: Vec<_> = x
                .candidates
                .iter()
                .map(|c| (super::crab::render_row(c.action, c.score, ""), c.mean))
                .collect();
            arms.push(serde_json::json!({"prior":prior,"policy":policy_name,"ranked":ranked}));
        }
    }
    println!(
        "{}",
        serde_json::json!({"worlds":n,"seed":seed,"bag":obs.bag_size,"arms":arms})
    );
    Ok(())
}

/// Vary only the number of inner deals, keeping Narrow's field and payoff.
/// The second large tape prices choices made on independent deals.
pub(super) fn precision(
    lex: &Kwg,
    klv: &Klv,
    view: &View,
    seed: u64,
    threads: usize,
) -> Result<()> {
    use crab_core::player::{FixedObjective, search_fixed_scored, shortlist};
    ensure!((1..=12).contains(&threads));
    let field = shortlist(lex, klv, view, 4);
    let measure = |n, tape| {
        let choice = search_fixed_scored(
            lex,
            klv,
            view,
            n,
            2,
            tape,
            field.clone(),
            FixedObjective::MatchExpectation,
        );
        let index = field
            .iter()
            .position(|c| c.action == choice.action)
            .unwrap();
        let mut means = vec![0.; field.len()];
        for c in choice.candidates {
            means[field.iter().position(|a| a.action == c.action).unwrap()] = c.mean;
        }
        (index, means)
    };
    let workers = rayon::ThreadPoolBuilder::new()
        .num_threads(threads)
        .build()?;
    let until = Instant::now() + Duration::from_secs(3600);
    let low = workers.install(|| {
        (0..64)
            .into_par_iter()
            .map(|i| -> Result<_> {
                let tape = seed.wrapping_add(i);
                let (pick, means) = measure(4, tape);
                let actual =
                    midgame::decision(lex, klv, view, tape, until, midgame::ReplySearch::Narrow)
                        .context("live narrow decision expired")?;
                ensure!(
                    actual == (field[pick].action, field[pick].score),
                    "fixed and live narrow choices differ"
                );
                Ok((pick, means))
            })
            .collect::<Result<Vec<_>>>()
    })?;
    let high = measure(512, seed ^ 0xaa207a5f7982a310);
    let independent = measure(512, seed ^ 0x7db1654ac71f10d0);
    let rows: Vec<_> = field
        .iter()
        .map(|c| super::crab::render_row(c.action, c.score, ""))
        .collect();
    println!(
        "{}",
        serde_json::json!({"seed":seed,"actions":rows,"low":low,"high":high,"independent":independent})
    );
    Ok(())
}

/// Exercise the simulated decision policy directly on an archived public rack.
pub(super) fn decisions(
    lex: &Kwg,
    klv: &Klv,
    view: &View,
    n: u64,
    seed: u64,
    threads: usize,
    policy: midgame::ReplySearch,
) -> Result<()> {
    ensure!(n > 0 && (1..=12).contains(&threads));
    ensure!(view.unseen.iter().map(|&c| c as usize).sum::<usize>() > view.opponent_rack_size);
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(threads)
        .build()?;
    let until = Instant::now() + Duration::from_secs(3600);
    let picks = pool.install(|| {
        (0..n)
            .into_par_iter()
            .map(|i| {
                let (a, s) = midgame::decision(lex, klv, view, seed.wrapping_add(i), until, policy)
                    .context("reply policy exhausted wall guard")?;
                Ok(super::crab::render_row(a, s, ""))
            })
            .collect::<Result<Vec<_>>>()
    })?;
    let mut counts = std::collections::BTreeMap::new();
    for row in picks {
        *counts.entry(row).or_insert(0) += 1;
    }
    println!(
        "{}",
        serde_json::json!({"seed":seed,"draws":n,"choices":counts})
    );
    Ok(())
}

/// Couple policy seeds across the two selectors, then settle their moves on
/// an independent outer deal. Each physical position remains the unit for a
/// panel interval. Agreement contributes a zero gap without playing the game.
pub(super) fn grade(
    lex: &Kwg,
    klv: &Klv,
    v: &View,
    n: u64,
    seed: u64,
    threads: usize,
    policy: midgame::ReplySearch,
) -> Result<()> {
    use midgame::ReplySearch;
    ensure!(n > 1 && (1..=12).contains(&threads));
    let bag = v.unseen.iter().map(|&c| c as usize).sum::<usize>() - v.opponent_rack_size;
    ensure!(bag > 0 && (matches!(policy, ReplySearch::Narrow) || bag <= 14));
    let control = if matches!(policy, ReplySearch::Narrow) {
        ReplySearch::Static
    } else {
        ReplySearch::Narrow
    };
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(threads)
        .build()?;
    let until = Instant::now() + Duration::from_secs(3600);
    let deals = Deals::new(lex, v);
    let rows = pool.install(|| {
        (0..n)
            .into_par_iter()
            .map(|i| -> Result<_> {
                let policy_seed = seed.wrapping_add(i);
                let select = |policy| {
                    midgame::decision(lex, klv, v, policy_seed, until, policy)
                        .context("reply selector exhausted wall guard")
                };
                let old = select(control)?;
                let new = select(policy)?;
                if old == new {
                    return Ok((false, 0, 0, 0));
                }
                let deal = deals.sample(policy_seed ^ 0x74ba82e0a24a817e);
                let settle = |(action, score)| {
                    let c = Candidate {
                        action,
                        score,
                        prior: 0.,
                        samples: 0,
                        mean: 0.,
                    };
                    deals
                        .fork(&deal)
                        .play(&c)
                        .settle(klv, Policy::SearchedWide, 16, 32768)
                        .map_err(anyhow::Error::msg)
                };
                let a = settle(old)?;
                let b = settle(new)?;
                let flags = [a.empty_proved, b.empty_proved];
                Ok((
                    true,
                    b.spread.signum() - a.spread.signum(),
                    flags.iter().filter(|s| s.is_some()).count(),
                    flags.iter().filter(|s| **s == Some(false)).count(),
                ))
            })
            .collect::<Result<Vec<_>>>()
    })?;
    let mut counts = [0; 5];
    let (mut changed, mut empty, mut unresolved) = (0, 0, 0);
    for (switched, delta, e, u) in rows {
        changed += usize::from(switched);
        counts[(2 + delta) as usize] += 1;
        empty += e;
        unresolved += u;
    }
    println!(
        "{}",
        serde_json::json!({"seed":seed,"worlds":n,"changes":changed,"twice_mp_counts":counts,
                                     "empty":empty,"unresolved":unresolved})
    );
    Ok(())
}
