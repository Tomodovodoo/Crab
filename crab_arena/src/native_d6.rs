//! The native player of `crab-deep-v2` at fixed work, as `fixed-pair` runs
//! it. Bags of two and above: the 64 best score-plus-leave roots, six-ply
//! rollouts, flat coverage of the same `worlds` deals for every root. Bag one:
//! the v2 last-draw search under a node cap. Empty bag: the v2 solver under
//! the same node cap. `fixed-pair` and the neutral referee both call these
//! functions, so the referee's continuation is the pinned D6 path itself.
use anyhow::{Context, Result, ensure};
use crab_core::{
    Rack,
    klv::Klv,
    movegen::{Action, Kwg},
    player::{View, cutoff, endgame::v2, last_draw},
};
use std::time::Instant;

/// Worlds per root in every registered gate.
pub const PINNED_WORLDS: u64 = 1024;
/// Rollout plies of `cutoff::DEEP`.
pub const PLIES: usize = 6;

/// Empty bag: the v2 win-draw-loss search, then a spread search on what is
/// left of the cap when the result is proved and the spread is not.
pub fn empty(table: &v2::Table, lex: &Kwg, v: &View, until: Instant, cap: u64) -> Result<(Action, i32, String)> {
    let w = v2::fixed_in(table, lex, v, until, cap, false);
    let mut used = w.nodes;
    let mut best = w.best;
    if let Some(result) = w.wdl && w.spread.is_none() && used < cap {
        let s = v2::fixed_in(table, lex, v, until, cap - used, true);
        used += s.nodes;
        if s.pv_complete && s.spread.is_some_and(|x| x.cmp(&0) == result) {
            best = s.best;
        }
    }
    ensure!(used <= cap, "empty-bag node cap exceeded");
    Ok((best.0, best.1, format!("phase=empty work-unit=nodes cap={cap} used={used} wdl-proved={} wdl-nodes={}",
        u8::from(w.wdl.is_some()), w.nodes)))
}

/// Bag one: the v2 last-draw search on the full field.
pub fn last_draw(table: &v2::Table, lex: &Kwg, klv: &Klv, v: &View, until: Instant, cap: u64)
    -> Result<(Action, i32, String)> {
    let sol = last_draw::choose_fixed_v2(table, lex, klv, v, until, cap);
    ensure!(sol.nodes <= cap, "last-draw node cap exceeded");
    Ok((sol.row.0, sol.row.1, format!(
        "phase=last-draw work-unit=nodes cap={cap} used={} searches={} leaves-proved={} action-proved={}",
        sol.nodes, sol.searches, sol.leaves_proved, u8::from(sol.action_proved))))
}

/// Bags of two and above. Flat coverage must reach `worlds` deals on every
/// root; pruned halving stops a root early and the turn once one is left.
#[allow(clippy::too_many_arguments)]
pub fn deep(lex: &Kwg, klv: &Klv, v: &View, seed: u64, until: Instant, worlds: u64,
    workers: &rayon::ThreadPool, pruned: bool, known: Option<Rack>) -> Result<(Action, i32, String)> {
    ensure!(worlds > 0, "a native search needs at least one world");
    let choice = cutoff::search_deep_known(lex, klv, v, seed, until, worlds, workers, pruned, known);
    let samples = choice.candidates.iter().map(|candidate| candidate.samples);
    let min_samples = samples.clone().min().context("empty native candidate field")?;
    let max_samples = samples.max().context("empty native candidate field")?;
    ensure!(if pruned { (1..=worlds).contains(&choice.rounds) && max_samples == choice.rounds }
            else { choice.rounds == worlds && min_samples == worlds && max_samples == worlds },
            "incomplete native world coverage: rounds={} range={min_samples}..={max_samples}", choice.rounds);
    Ok((choice.action, choice.score, format!(
        "allocator={} work-unit=worlds cap={worlds} used={} field={} min_samples={min_samples} max_samples={max_samples}",
        if pruned { "native-pruned" } else { "native" }, choice.rounds, choice.candidates.len())))
}

/// One fixed-work native turn at any bag size, flat coverage above bag one.
/// The caller owns the v2 table and clears it between games.
#[allow(clippy::too_many_arguments)]
pub fn choose(table: &v2::Table, lex: &Kwg, klv: &Klv, v: &View, bag: usize, seed: u64, until: Instant,
    worlds: u64, late_nodes: u64, workers: &rayon::ThreadPool) -> Result<(Action, i32, String)> {
    match bag {
        0 => empty(table, lex, v, until, late_nodes),
        1 => last_draw(table, lex, klv, v, until, late_nodes),
        _ => deep(lex, klv, v, seed, until, worlds, workers, false, None),
    }
}
