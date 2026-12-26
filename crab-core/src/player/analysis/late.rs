//! The analysis with one to fourteen tiles in the bag, by the searches a turn
//! has there. With one to four that is the pre-endgame solver
//! ([`pre_endgame`]): every legal move against every rack the opponent can
//! hold, until the best one is proved.
use super::{Limits, Line, Phase, Reach, Report, Settings, Wake, Watch, leave_of, playout};
use crate::{
    klv::Klv,
    movegen::{Action, Kwg},
    player::{Candidate, View, count, late_mid, pre_endgame, shortlist},
};
use std::{
    collections::HashMap,
    sync::{atomic::{AtomicBool, Ordering}, mpsc::channel},
    time::{Duration, Instant},
};

/// How far a win rate may still be from the truth after each of the solver's
/// levels, in match points in an even game: static play-outs, searched
/// replies with growing node caps, then every reply. Guesses, like the
/// sampled analysis's drifts. A line's proved bounds always cap them.
const DRIFT: [f64; 9] = [0.12, 0.08, 0.05, 0.03, 0.02, 0.01, 0.005, 0., 0.];

/// How long the solver may work without a word of it: a fiftieth of its time
/// between these two.
const NEWS: [Duration; 2] = [Duration::from_millis(20), Duration::from_millis(200)];

#[allow(clippy::too_many_arguments)]
pub(super) fn run(
    kwg: &Kwg,
    klv: &Klv,
    view: &View,
    settings: &Settings,
    limits: &Limits,
    field: &[Candidate],
    whole: bool,
    start: Instant,
    report: &mut dyn FnMut(&Report),
) -> Report {
    let racks = settings.racks.map_or_else(|| crate::belief::late::RackWeights::uniform(view).racks().len(), |r| r.racks().len());
    let physical = settings.racks.is_none_or(|r| r.is_uniform());
    let told = |r: &pre_endgame::Report, stop: Option<&'static str>| {
        let error = |l: &pre_endgame::Line| {
            let looked = (l.priced * racks as f64).max(1.);
            let unseen = l.win * (1. - l.win) * (1. - l.priced) / looked;
            let deeper = DRIFT[l.level.min(DRIFT.len() - 1)] * playout::scale(l.win);
            (unseen + deeper * deeper).sqrt().min(l.bounds[1] - l.bounds[0])
        };
        let top = error(r.best());
        let lines = r.lines.iter().enumerate().filter_map(|(rank, l)| {
            let c = field.iter().find(|c| c.action == l.action)?;
            let worlds = (l.priced * racks as f64).round() as u64;
            let (win, spread) = if worlds == 0 {
                (0.5, f64::from(view.scores[0] - view.scores[1]) + f64::from(c.prior))
            } else {
                (l.win, l.spread)
            };
            Some(Line {
                action: l.action,
                score: l.score,
                leave: leave_of(&view.rack, l.action),
                equity: c.prior,
                worlds,
                win,
                win_se: if worlds == 0 { 0. } else { error(l) },
                gap_se: if rank == 0 || worlds == 0 { 0. } else { top.hypot(error(l)) },
                spread,
                spread_se: f64::NAN,
                // The share of its result that is proved, in racks.
                endgames: worlds,
                proved: ((1. - (l.bounds[1] - l.bounds[0])) * racks as f64 + 1e-9).floor().min(worlds as f64) as u64,
                exact: physical && l.exact(),
                win_exact: physical && l.exact(),
                // The proofs are of the win. The mean of what the draws were
                // priced at is an estimate, also where the win is proved.
                spread_exact: false,
                no_better: false,
                depth: 0,
                pv: Vec::new(),
                plies: Vec::new(),
            })
        }).collect();
        Report {
            phase: Phase::PreEndgame,
            level: r.passes,
            plies: 0,
            node_cap: 0,
            // Every line is played to the end, and a reply searched over
            // every rack its player could be up against.
            reach: Reach { moves: r.lines.iter().filter(|l| l.priced > 0.).count(), plies: usize::MAX, ..Reach::default() },
            lines,
            work: r.playouts + r.solves,
            nodes: r.nodes,
            elapsed: start.elapsed(),
            done: r.proved && physical,
            complete_field: whole,
            stop,
            rack_approximate: false,
            belief_impossible: false,
            summary: None,
        }
    };
    let news = limits.until.map_or(NEWS[1], |u| (u.saturating_duration_since(start) / 50).clamp(NEWS[0], NEWS[1]));
    let last = beside(settings, limits, start, &told, report, |over, passed| {
        let asked = pre_endgame::Settings {
            threads: settings.threads.max(1),
            deadline: limits.until.map(Into::into),
            stop: Some(over),
            racks: settings.racks,
            only: settings.moves.iter().map(|m| m.0).collect(),
            news: Some(news),
            ..Default::default()
        };
        pre_endgame::solve(kwg, klv, view, &asked, passed)
    });
    let last = match last {
        Ok(answered) => return answered,
        Err(last) => last,
    };
    // Proved, though under a belief only for that belief: `done` tells.
    let why = if last.proved {
        "exact"
    } else if last.unsettled() {
        "unsettled"
    } else if last.finished {
        "depth"
    } else {
        limits.reason(0).unwrap_or("stop")
    };
    let last = told(&last, Some(why));
    report(&last);
    last
}

/// Runs `solve` beside this thread, which reports the first pass as it ends,
/// so that a caller on a short clock holds an answer from then on, and the
/// latest one on the interval or as [`Settings::at_once`] asks. `solve` gets
/// the flag that ends it. The report already answered with when it came too late,
/// or else what it returned.
fn beside<R: Clone + Send>(
    settings: &Settings, limits: &Limits, start: Instant,
    told: &dyn Fn(&R, Option<&'static str>) -> Report,
    report: &mut dyn FnMut(&Report),
    solve: impl FnOnce(&AtomicBool, &mut dyn FnMut(&R)) -> R + Send,
) -> Result<Report, R> {
    /// Ends `solve` however this thread ends.
    struct End<'o>(&'o AtomicBool);
    impl Drop for End<'_> {
        fn drop(&mut self) {
            self.0.store(true, Ordering::Relaxed);
        }
    }
    let over = &AtomicBool::new(false);
    std::thread::scope(|scope| {
        let _end = End(over);
        let (send, passes) = channel();
        let solver = scope.spawn(move || solve(over, &mut |r: &R| {
            let _ = send.send(r.clone());
        }));
        let mut shown: Option<R> = None;
        let mut watch = Watch::of(limits, settings, start);
        watch.over = Some(over);
        let mut answered = None;
        loop {
            match watch.wait(&passes) {
                Wake::Got(r) => {
                    if watch.news() || shown.is_none() {
                        watch.tell(|| report(&told(&r, None)));
                    }
                    shown = Some(r);
                }
                Wake::Report => {
                    if let Some(r) = &shown {
                        report(&told(r, None));
                    }
                }
                Wake::Over => break,
                Wake::Late(reason) => {
                    // With no pass finished there is nothing to answer yet.
                    if let Some(r) = &shown {
                        let r = told(r, Some(reason));
                        report(&r);
                        answered = Some(r);
                    }
                    while passes.recv().is_ok() {}
                    break;
                }
            }
        }
        let last = solver.join().unwrap_or_else(|p| std::panic::resume_unwind(p));
        answered.ok_or(last)
    })
}

/// A run of this long looks at every legal move.
const LONG: Duration = Duration::from_secs(5);

/// Five to fourteen tiles in the bag: the search a turn has there
/// ([`late_mid`]), without its end and with more levels.
#[allow(clippy::too_many_arguments)]
pub(super) fn middle(
    kwg: &Kwg, klv: &Klv, view: &View, settings: &Settings, limits: &Limits, start: Instant, report: &mut dyn FnMut(&Report),
) -> Report {
    let every = shortlist(kwg, klv, view, usize::MAX >> 1);
    let only: Vec<Action> = if settings.moves.is_empty() && !settings.widen {
        every.iter().take(settings.width.max(1)).map(|c| c.action).collect()
    } else {
        settings.moves.iter().map(|m| m.0).collect()
    };
    let every: HashMap<Action, f32> = every.into_iter().map(|c| (c.action, c.prior)).collect();
    let bag = count(&view.unseen) - view.opponent_rack_size;
    // A short run has no time to go through thousands of moves.
    let long = limits.until.is_none_or(|u| u.saturating_duration_since(start) >= LONG);
    let told = |r: &late_mid::Report, stop: Option<&'static str>| {
        let lines: Vec<Line> = r.lines.iter().filter_map(|l| {
            let equity = *every.get(&l.action)?;
            let looked = l.cells[0] > 0;
            Some(Line {
                action: l.action,
                score: l.score,
                leave: leave_of(&view.rack, l.action),
                equity,
                worlds: l.cells.iter().sum::<usize>() as u64,
                win: if looked { l.win } else { 0.5 },
                win_se: if looked { l.se } else { 0. },
                gap_se: if looked { l.gap_se } else { 0. },
                spread: if looked { l.spread } else { f64::from(view.scores[0] - view.scores[1]) + f64::from(equity) },
                spread_se: f64::NAN,
                endgames: 0,
                proved: 0,
                exact: false,
                win_exact: false,
                spread_exact: false,
                no_better: false,
                depth: 0,
                pv: Vec::new(),
                plies: Vec::new(),
            })
        }).collect();
        let level = r.best().cells.iter().rposition(|&n| n > 0).unwrap_or(0);
        Report {
            phase: if bag <= 7 { Phase::PreEndgame } else { Phase::Midgame },
            level,
            plies: 0,
            node_cap: late_mid::care(level).2,
            reach: Reach {
                moves: lines.iter().filter(|l| l.worlds > 0).count(), plies: usize::MAX, replies: late_mid::care(level).0, deals: late_mid::care(level).1,
            },
            complete_field: lines.len() == every.len(),
            lines,
            work: r.playouts + r.solves,
            nodes: r.nodes,
            elapsed: start.elapsed(),
            done: false,
            stop,
            rack_approximate: false,
            belief_impossible: false,
            summary: None,
        }
    };
    let last = beside(settings, limits, start, &told, report, move |over, passed| {
        let asked = late_mid::Settings {
            threads: settings.threads.max(1),
            stop: Some(over),
            racks: settings.racks,
            endless: true,
            only,
            whole: long,
            seed: settings.seed,
            ..Default::default()
        };
        late_mid::solve(kwg, klv, view, &asked, passed)
    });
    last.unwrap_or_else(|last| {
        let last = told(&last, Some(limits.reason(0).unwrap_or("stop")));
        report(&last);
        last
    })
}
