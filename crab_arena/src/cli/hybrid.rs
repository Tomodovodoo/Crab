//! Infinite analysis for the neural hybrid (`--engine hybrid`): its own turn
//! search run again and again with a doubling budget (0.5 s, 1 s, 2 s, ...,
//! up to a minute) and a fresh seed, each finished search reported as a
//! level. The hybrid searches the classical top 64 with the value net at the
//! rollout leaf, so the table is its root candidates by match points.
//!
//! It honours time, `stop` and the progress interval only; the engine sends
//! every other request (moves, iterations, a threshold, a width, a level, a
//! depth, known opponent tiles) to the classical analyser instead. Its turn
//! search reports match points per candidate and nothing about spread, so
//! a line's spread and every SE are NaN: unknown, and written as unknown.
//!
//! The job always ends with one final report. `stop` answers at once with
//! the last finished search, or the best static move before the first one
//! finishes; a search still running holds its player until it ends and is
//! joined as an orphan, so the next search on that player waits for it.
use super::{Engine, Request, position::Position};
#[cfg(feature = "spatial")]
use anyhow::Context;
use anyhow::{Result, ensure};
use crab_core::player::analysis::{Line, Phase, Report};
use std::{
    sync::{Arc, Mutex, atomic::{AtomicBool, Ordering}, mpsc},
    time::{Duration, Instant},
};

/// A line no world has valued: the static fallback (a spread gain of its
/// static equity, an even chance), `worlds` 0.
fn unvalued(pos: &Position, action: crab_core::movegen::Action, score: i32, equity: f32) -> Line {
    let mut leave = pos.racks()[0];
    for (k, u) in leave.iter_mut().zip(action.consumed()) {
        *k = k.saturating_sub(u);
    }
    Line {
        action, score, leave, equity, worlds: 0, win: 0.5, win_se: 0., gap_se: 0.,
        spread: f64::from(pos.scores[0] - pos.scores[1]) + f64::from(equity), spread_se: 0.,
        endgames: 0, proved: 0, exact: false, depth: 0, pv: Vec::new(), plies: Vec::new(),
    }
}

/// Before the first search finishes: the hybrid's field (the static top 64),
/// every line unvalued.
pub(super) fn opening(data: &super::Data, pos: &Position, start: Instant) -> Report {
    let lines = pos.view().map(|v| crab_core::player::static_field(&data.kwg, &data.klv, &v, 64)).unwrap_or_default()
        .into_iter().map(|c| unvalued(pos, c.action, c.score, c.prior)).collect::<Vec<_>>();
    let mut r = super::static_report(data, pos, start, "stop");
    if !lines.is_empty() {
        r.lines = lines;
    }
    r.stop = None;
    r
}

/// One finished search. `work` is rollouts (a world applied to a candidate),
/// summed over every search so far; `plies` the actor's playing depth.
fn report(choice: &crab_core::player::Choice, pos: &Position, level: usize, work: u64, plies: usize, start: Instant, stop: Option<&'static str>) -> Report {
    let mut cands = choice.candidates.clone();
    // The chosen move first, then by mean among the searched.
    cands.sort_by(|a, b| {
        (b.action == choice.action).cmp(&(a.action == choice.action))
            .then((b.samples > 0).cmp(&(a.samples > 0)))
            .then(b.mean.total_cmp(&a.mean))
    });
    let lines = cands
        .iter()
        .map(|c| {
            if c.samples == 0 || !c.mean.is_finite() {
                return unvalued(pos, c.action, c.score, c.prior);
            }
            // Match points only: the search measures no spread and no SE.
            Line { win: c.mean, worlds: c.samples, win_se: f64::NAN, gap_se: f64::NAN, spread: f64::NAN, spread_se: f64::NAN, ..unvalued(pos, c.action, c.score, c.prior) }
        })
        .collect();
    Report {
        phase: Phase::Midgame, level, plies, node_cap: 0, lines, work, nodes: 0, elapsed: start.elapsed(),
        done: false, complete_field: false, stop, rack_approximate: false, belief_impossible: false, summary: None,
    }
}

pub fn start(e: &mut Engine, req: Request, source: super::Source, sink: impl FnMut(&Report, &Position, &(String, String)) + Send + 'static) -> Result<()> {
    let pos = e.position()?.clone();
    ensure!(pos.bag()? >= 8, "bad-position the hybrid searches bags 8 and up; use the classical analysis below that");
    let threads = req.threads.unwrap_or(e.threads);
    let model = req.rack_model.unwrap_or(e.rack_model);
    let data = e.data()?;
    let orphans = e.orphans.clone();
    let stop = Arc::new(AtomicBool::new(false));
    let done = Arc::new(AtomicBool::new(false));
    let (flag, finished) = (stop.clone(), done.clone());
    debug_assert!(!req.classical_only());
    let limited = req.limited();
    let interval = Duration::from_millis(req.interval_ms.clamp(50, 60_000));
    let sink = Arc::new(Mutex::new(sink));
    let handle = std::thread::spawn(move || {
        let start = req.start;
        // Who analyses: the hybrid once its player is known; until then
        // (a job stopped while the player builds) nothing but the static
        // field, the anytime analysis's placeholder.
        let who = Mutex::new((super::ANALYSER.to_string(), String::new()));
        let answer = |r: &Report| {
            if r.stop.is_some() {
                finished.store(true, Ordering::Release);
            }
            let w = who.lock().unwrap_or_else(|p| p.into_inner()).clone();
            let mut s = sink.lock().unwrap_or_else(|p| p.into_inner());
            (*s)(r, &pos, &w);
        };
        let until = req.until();
        // Why the job ends now, if it does.
        let ended = || {
            if flag.load(Ordering::Relaxed) {
                Some("stop")
            } else if until.is_some_and(|u| Instant::now() >= u) {
                Some("movetime")
            } else {
                None
            }
        };
        let mut last_report = start;
        // The final report: the last finished search, or the unvalued field
        // (as shown on the interval) when none finished.
        let finish = |last: Option<Report>, first: &Report, reason: &'static str| {
            let mut r = last.unwrap_or_else(|| first.clone());
            r.stop = Some(reason);
            r.elapsed = start.elapsed();
            answer(&r);
        };
        let mut budget = Duration::from_millis(500);
        let mut last: Option<Report> = None;
        // Shown on the interval until the first search finishes.
        let mut first = opening(&data, &pos, start);
        let mut work = 0u64;
        // The last finished search again on the interval, or the unvalued
        // field before the first one: in every wait.
        let tick = |last: &mut Option<Report>, first: &mut Report, last_report: &mut Instant| {
            if last_report.elapsed() >= interval {
                let r = last.as_mut().unwrap_or(first);
                *last_report = Instant::now();
                r.elapsed = start.elapsed();
                answer(r);
            }
        };
        // crab-deep-v2's analysis on the time that is left, where there is no
        // GPU to search with.
        let classically = |last: Option<Report>, first: &Report| {
            let ran = super::classical(&data, &pos, &req, Vec::new(), 64, model, threads, &flag, start, None, &mut |r: &Report| answer(r));
            if let Err(err) = ran {
                eprintln!("crab: error: x-crab-internal search failed: {err:#}");
                finish(last, first, "error");
            }
        };
        // The player, waited for here (never on the reader) while the field
        // shows on the interval and `stop` and the time are watched.
        let player = match source {
            Ok((p, actual)) => {
                *who.lock().unwrap_or_else(|p| p.into_inner()) = actual;
                p
            }
            Err((builder, key)) => loop {
                if let Some(reason) = ended() {
                    return finish(None, &first, reason);
                }
                let next = last_report + interval;
                let until_tick = until.map_or(next, |u| u.min(next));
                // Precise only when the time limit comes before the tick.
                let precise = until.is_some_and(|u| u <= next);
                match builder.wait(&key, Some(until_tick), Some(&flag), precise) {
                    Some(Ok((p, actual))) => {
                        *who.lock().unwrap_or_else(|p| p.into_inner()) = super::runs_as(actual.clone());
                        if !super::runs_hybrid(&actual) {
                            return classically(None, &first);
                        }
                        break p;
                    }
                    Some(Err(err)) => {
                        eprintln!("crab: error: {}", format!("{err:#}").replace('\n', "; "));
                        return finish(None, &first, "error");
                    }
                    None if Instant::now() < until_tick && ended().is_none() => {
                        eprintln!("crab: error: x-crab-internal the player build was replaced");
                        return finish(None, &first, "error");
                    }
                    None => tick(&mut last, &mut first, &mut last_report),
                }
            },
        };
        for level in 0.. {
            if let Some(reason) = ended() {
                return finish(last, &first, reason);
            }
            let deadline = until.map_or(Instant::now() + budget, |u| u.min(Instant::now() + budget));
            // A stopped search still holds the player: wait for it, within
            // this level's budget and watching `stop`, before taking it.
            let mut free = false;
            while Instant::now() < deadline && ended().is_none() {
                let wake = deadline.min(last_report + interval);
                let wait = if until.is_some_and(|u| u <= wake) { super::wait_until } else { super::wait_coarse };
                if wait(Some(wake), Some(&flag), || orphans.lock().expect("orphans").iter().all(std::thread::JoinHandle::is_finished).then_some(())).is_some() {
                    free = true;
                    break;
                }
                tick(&mut last, &mut first, &mut last_report);
            }
            if !free {
                budget = (budget * 2).min(Duration::from_secs(60));
                continue;
            }
            let (tx, rx) = mpsc::channel();
            let (player, data, pos2) = (player.clone(), data.clone(), pos.clone());
            let seed = req.seed.wrapping_add(level as u64);
            let child = std::thread::spawn(move || {
                let ran = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    #[cfg(test)]
                    {
                        let mock = *crate::crab::MOCK_SEARCH.lock().unwrap_or_else(|p| p.into_inner());
                        if let Some(mock) = mock {
                            return mock(deadline);
                        }
                    }
                    let public = pos2.public();
                    let own = crab_core::Player { rack: pos2.racks()[0], private_history: Vec::new() };
                    let obs = pos2.observation(&public, &own)?;
                    let mut p = player.lock().unwrap_or_else(|p| p.into_inner());
                    p.rack_belief = model;
                    #[cfg(feature = "spatial")]
                    { p.spatial_choice(&data.kwg, &obs, seed, deadline)?.context("x-crab-internal the hybrid does not search this bag") }
                    #[cfg(not(feature = "spatial"))]
                    { let _ = (&p, &data, obs, seed, deadline); anyhow::bail!("x-crab-weights-unavailable no neural player in this build") }
                }));
                let result: Result<(crab_core::player::Choice, String, usize)> =
                    ran.unwrap_or_else(|p| Err(anyhow::anyhow!("x-crab-internal {}", super::panic_text(&*p))));
                // Here, so that a search nobody waits for any more does it too.
                if let Err(err) = &result {
                    crate::crab::retire_gpu(err);
                }
                // Stamped when it completed: a result after the time limit
                // is dropped, as a turn's is.
                let _ = tx.send((result, Instant::now()));
            });
            loop {
                // Until the search's result, the next report, the time limit
                // or a stop, precisely.
                let next = last_report + interval;
                let wake = until.map_or(next, |u| u.min(next));
                // Precise only toward the time limit; a report tick or an
                // unlimited search sleeps.
                let wait = if until.is_some_and(|u| u <= next) { super::wait_until } else { super::wait_coarse };
                let got = wait(Some(wake), Some(&flag), || match rx.try_recv() {
                    Err(mpsc::TryRecvError::Empty) => None,
                    Ok(r) => Some(Ok(r)),
                    Err(mpsc::TryRecvError::Disconnected) => Some(Err(mpsc::RecvTimeoutError::Disconnected)),
                })
                .unwrap_or(Err(mpsc::RecvTimeoutError::Timeout));
                match got {
                    Ok((Err(_), _)) => {
                        let _ = child.join();
                        let mut w = who.lock().unwrap_or_else(|p| p.into_inner());
                        *w = super::runs_as(w.clone());
                        drop(w);
                        return match ended() {
                            Some(reason) => finish(last, &first, reason),
                            None => classically(last, &first),
                        };
                    }
                    Ok((_, at)) if until.is_some_and(|u| at > u) => {
                        let _ = child.join();
                        return finish(last, &first, "movetime");
                    }
                    Ok((Ok((choice, _trace, plies)), _)) => {
                        let _ = child.join();
                        // A search the deadline ended before its first round
                        // has nothing to report.
                        if choice.rounds > 0 {
                            work += choice.candidates.iter().map(|c| c.samples).sum::<u64>();
                            let r = report(&choice, &pos, level, work, plies, start, None);
                            answer(&r);
                            last_report = Instant::now();
                            last = Some(r);
                        }
                        tick(&mut last, &mut first, &mut last_report);
                        break;
                    }
                    Err(mpsc::RecvTimeoutError::Timeout) => {
                        if let Some(reason) = ended() {
                            orphans.lock().expect("orphans").push(child);
                            return finish(last, &first, reason);
                        }
                        tick(&mut last, &mut first, &mut last_report);
                    }
                    Err(mpsc::RecvTimeoutError::Disconnected) => {
                        let _ = child.join();
                        return finish(last, &first, "error");
                    }
                }
            }
            budget = (budget * 2).min(Duration::from_secs(60));
        }
    });
    e.running = Some(super::Running { stop, done, handle, limited });
    Ok(())
}
