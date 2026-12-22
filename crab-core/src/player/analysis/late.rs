//! The analysis with one to four tiles in the bag: the pre-endgame solver
//! ([`pre_endgame`]), every legal move against every rack the opponent can
//! hold, until the best one is proved.
use super::{Limits, Line, Phase, Report, Settings, Wake, Watch, leave_of, playout};
use crate::{
    klv::Klv,
    movegen::Kwg,
    player::{Candidate, View, pre_endgame},
};
use std::{sync::mpsc::channel, time::Instant};

/// How far a win rate may still be from the truth after each of the solver's
/// levels, in match points in an even game: static play-outs, searched
/// replies with growing node caps, then every reply. Guesses, like the
/// sampled analysis's drifts. A line's proved bounds always cap them.
const DRIFT: [f64; 9] = [0.12, 0.08, 0.05, 0.03, 0.02, 0.01, 0.005, 0., 0.];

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
    let asked = pre_endgame::Settings {
        threads: settings.threads.max(1),
        deadline: limits.until.map(Into::into),
        stop: Some(limits.stop),
        racks: settings.racks,
        only: settings.moves.iter().map(|m| m.0).collect(),
        ..Default::default()
    };
    // The solver runs beside this thread, which reports every pass as it
    // ends, so that a caller on a short clock holds an answer from the first
    // on, and between passes, which may take minutes, on the interval.
    let last = std::thread::scope(|scope| {
        let (send, passes) = channel();
        let asked = &asked;
        let solver = scope.spawn(move || pre_endgame::solve(kwg, klv, view, asked, |r| {
            let _ = send.send(r.clone());
        }));
        let mut shown: Option<pre_endgame::Report> = None;
        let mut watch = Watch::new(limits, settings.interval, start);
        let mut answered = None;
        loop {
            match watch.wait(&passes) {
                Wake::Got(r) => {
                    report(&told(&r, None));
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
    });
    let last = match last {
        Ok(answered) => return answered,
        Err(last) => last,
    };
    // Proved, though under a belief only for that belief: `done` tells.
    let why = if last.proved {
        "exact"
    } else if last.finished {
        "depth"
    } else {
        limits.reason(0).unwrap_or("stop")
    };
    let last = told(&last, Some(why));
    report(&last);
    last
}
