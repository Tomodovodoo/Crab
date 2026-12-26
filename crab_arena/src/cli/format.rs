//! How an analysis report is written in each mode.
use super::position::{Position, gcg_move, rack_text, siu_move};
use crab_core::player::analysis::{Line, Phase, Report};
use serde_json::json;

fn phase_name(p: Phase) -> &'static str {
    match p {
        Phase::Midgame => "sim",
        Phase::PreEndgame => "peg-mc",
        Phase::Endgame => "endgame",
    }
}

fn pv_text(line: &Line, pos: &Position) -> String {
    // The solved line after the move, on the board after it.
    let mut after = pos.play(line.action, line.score);
    let mut out = Vec::new();
    for &(a, s) in &line.pv {
        out.push(siu_move(a, &after.board));
        after = after.play(a, s);
    }
    out.join(" ")
}

/// The mover's spread now: SIU's `eq` is the expected change from it.
fn spread_now(pos: &Position) -> f64 {
    f64::from(pos.scores[0] - pos.scores[1])
}

/// ` key value` with three decimals, or nothing when the value is unknown
/// (the hybrid reports no spread and no SE).
fn known(key: &str, x: f64) -> String {
    if x.is_finite() { format!(" {key} {x:.3}") } else { String::new() }
}

/// An empty-bag line's depth on the wire: plies of its deepest finished
/// search, 0 when no search has finished.
fn depth(l: &Line) -> usize {
    if l.worlds > 0 { l.depth + 1 } else { 0 }
}

/// How far the analysis has gone, for a table's head: all of it grows for as
/// long as it runs.
fn reach_text(r: &Report) -> String {
    let c = r.reach;
    let lines = if c.plies == usize::MAX { "lines to the end of the game".into() } else { format!("lines of {} plies", c.plies) };
    let replies = if c.replies == 0 { String::new() } else { format!(", replies tried {} on {} deals", c.replies, c.deals) };
    format!("{} moves, {lines}{replies}", c.moves)
}

/// Plies as the protocols write them: 0 for whole games.
fn wire_plies(plies: usize) -> usize {
    if plies == usize::MAX { 0 } else { plies }
}

/// The first line is proved the best move: none of the legal moves is worth
/// more, however the hidden tiles lie.
fn ranking_proved(r: &Report) -> bool {
    r.best_proved()
}

/// SIU progress: `info progress ...` and the `info sim move ...` set, or an
/// endgame's best line so far. `pick(line, rank)` says which lines to show.
pub fn siu(r: &Report, pos: &Position, pick: &dyn Fn(&Line, usize) -> bool) -> String {
    let ms = r.elapsed.as_millis().max(1);
    let best = &r.lines[0];
    if r.phase == Phase::Endgame {
        return format!(
            "info progress time {ms} nodes {} nps {} depth {} spread {} best {}\n{}",
            r.nodes, r.nodes as u128 * 1000 / ms, depth(best), (best.spread - spread_now(pos)).round() as i64, siu_move(best.action, &pos.board),
            endgame_line(best, r, pos, None)
        );
    }
    let mut s = format!(
        "info progress time {ms} nodes {} nps {} iters {} wp {:.3}{} best {} x-crab-moves {} x-crab-plies {} x-crab-replies {} x-crab-deals {} x-crab-level {}{}\n",
        r.work, r.work as u128 * 1000 / ms, best.worlds, best.win * 100., known("eq", best.spread - spread_now(pos)), siu_move(best.action, &pos.board),
        r.reach.moves, wire_plies(r.reach.plies), r.reach.replies, r.reach.deals, r.level,
        if r.node_cap > 0 { format!(" x-crab-nodecap {}", r.node_cap) } else { String::new() }
    );
    for (rank, l) in r.lines.iter().enumerate() {
        if pick(l, rank) {
            s += &sim_line(l, r, pos);
        }
    }
    s
}

/// `info endgame [rank <k>] [x-crab-stop <reason>] depth <d> move <m> spread <n> exact <0|1> nodes <n> time <ms> x-crab-field <all|partial> x-crab-ranking <proved|partial> line ...`.
/// `spread` is the change in the mover's spread from now to the game's end
/// and `depth` the plies this move's deepest finished search reached (0:
/// none finished, and `spread` is the static fallback). `exact 1` says this
/// move's own value is proved. `x-crab-field all` says every legal move is
/// in the list and was searched; `x-crab-ranking proved` that the first line
/// is the best of all legal moves, whether or not the others are solved.
/// The reason may be the word `exact` or `depth`, and Macondo takes the last
/// such word for the key, so both keys come after it.
fn endgame_line(l: &Line, r: &Report, pos: &Position, rank: Option<usize>) -> String {
    let mut line = siu_move(l.action, &pos.board);
    let rest = pv_text(l, pos);
    if !rest.is_empty() {
        line = format!("{line} {rest}");
    }
    let all = r.complete_field && r.lines.iter().all(|l| l.worlds > 0);
    format!(
        "info endgame {}{}depth {} move {} spread {} exact {} nodes {} time {} x-crab-field {} x-crab-ranking {}{} line {}\n",
        rank.map_or(String::new(), |k| format!("rank {k} ")),
        r.stop.map_or(String::new(), |why| format!("x-crab-stop {why} ")), depth(l), siu_move(l.action, &pos.board), (l.spread - spread_now(pos)).round() as i64, u8::from(l.exact), r.nodes,
        r.elapsed.as_millis(), if all { "all" } else { "partial" }, if ranking_proved(r) { "proved" } else { "partial" },
        marks(l), line
    )
}

/// An endgame's final lines: the best line, then ranked lines when more
/// than one move is asked for.
pub fn siu_endgame_final(r: &Report, pos: &Position, pick: &dyn Fn(&Line, usize) -> bool) -> String {
    let mut s = endgame_line(&r.lines[0], r, pos, None);
    if r.lines.iter().enumerate().filter(|(k, l)| pick(l, *k)).count() > 1 {
        for (k, l) in r.lines.iter().enumerate() {
            if pick(l, k) {
                s += &endgame_line(l, r, pos, Some(k + 1));
            }
        }
    }
    s
}

/// What is solved of a line: who wins, and by how much.
fn marks(l: &Line) -> String {
    let mark = |on: bool, name: &str| if on { format!(" {name} 1") } else { String::new() };
    mark(l.win_exact, "x-crab-winexact") + &mark(l.spread_exact, "x-crab-spreadexact")
}

/// `eq` is the expected spread gain from now (Macondo's sim equity);
/// `x-crab-spread` the expected final or cutoff spread itself.
pub fn sim_line(l: &Line, r: &Report, pos: &Position) -> String {
    let mut s = format!(
        "info sim move {} score {} leave {} wp {:.3}{}{}{}{} iters {}{} x-crab-level {}",
        siu_move(l.action, &pos.board), l.score, super::siu::leave_text(&l.leave), l.win * 100., known("wpse", l.win_se * 100.),
        known("eq", l.spread - spread_now(pos)), known("eqse", l.spread_se), known("x-crab-spread", l.spread), l.worlds,
        known("x-crab-gapse", l.gap_se * 100.), r.level
    );
    // No world has valued it yet: wp and eq are the static fallback.
    if l.worlds == 0 {
        s += " x-crab-unvalued 1";
    }
    if l.endgames > 0 {
        s += &format!(" endgames {} x-crab-endgamesproved {}", l.endgames, l.proved);
    }
    s += &marks(l);
    // Per ply after the move (1: the reply), up to the last any rollout
    // reached.
    for p in &l.plies {
        let k = p.ply;
        s += &format!(" ply{k}score {:.3} ply{k}sd {:.3} ply{k}bingo {:.3} ply{k}iters {}", p.score, p.sd, p.bingo, p.iters);
    }
    s.push('\n');
    s
}

/// A table cell: the number, or `-` when it was not measured.
fn cell(x: f64, width: usize) -> String {
    if x.is_finite() { format!("{x:>width$.2}") } else { format!("{:>width$}", "-") }
}

/// The REPL's table: the best `top` lines, then the `also` moves outside them.
pub fn table(r: &Report, pos: &Position, top: usize, also: &[crab_core::movegen::Action]) -> String {
    let mut s = format!(
        "{} level {} {}{}  {:.1}s  {} {}\n",
        phase_name(r.phase),
        r.level,
        if r.reach.moves > 0 && r.phase != Phase::Endgame { reach_text(r) } else if r.plies > 0 { format!("plies {}", r.plies) } else if r.phase != Phase::Endgame { "whole games".into() } else { String::new() },
        if r.node_cap > 0 { format!(", node cap {}", r.node_cap) } else { String::new() },
        r.elapsed.as_secs_f64(),
        r.work,
        if r.phase == Phase::Endgame { "solves" } else { "rollouts" },
    );
    s += "  #  move                 score leave      win%    ±se   spread    ±se   worlds  proof\n";
    for (i, l) in r.lines.iter().enumerate().filter(|(i, l)| *i < top.max(1) || also.contains(&l.action)) {
        let proof = if l.worlds == 0 {
            "unvalued (static)".to_string()
        } else if r.phase == Phase::Endgame {
            if l.exact { "exact".to_string() } else { format!("{}depth {}{}", if l.win_exact { "win exact, " } else { "" }, l.depth + 1, if l.no_better { ", no better" } else { "" }) }
        } else if l.win_exact {
            // The win is proved. By how much is another question.
            if l.spread_exact { "exact" } else { "win exact" }.to_string()
        } else if l.endgames > 0 {
            format!("{:.0}% of {}", 100. * l.proved as f64 / l.endgames as f64, l.endgames)
        } else {
            String::new()
        };
        let se = if i == 0 { l.win_se } else { l.gap_se };
        s += &format!(
            "{:>3}  {:<20} {:>5} {:<8} {} {} {} {} {:>8}  {}\n",
            i + 1, gcg_move(l.action, &pos.board), l.score, rack_text(&l.leave), cell(l.win * 100., 6), cell(se * 100., 6),
            cell(l.spread, 8), cell(l.spread_se, 6), l.worlds, proof
        );
        if r.phase == Phase::Endgame && !l.pv.is_empty() && i == 0 {
            s += &format!("     line: {}\n", pv_text(l, pos));
        }
    }
    if r.phase == Phase::Endgame && ranking_proved(r) {
        s += if r.lines.iter().all(|l| l.exact) {
            "every legal move solved exactly: the first is the best move\n"
        } else {
            "proved: no legal move is better than the first\n"
        };
    }
    if r.phase == Phase::PreEndgame && ranking_proved(r) {
        s += "proved: no legal move wins more often than the first, whatever the opponent holds\n";
    }
    if let Some(stop) = r.stop {
        s += &format!("stopped: {stop}\n");
    }
    s
}

/// A number as JSON may carry it: never NaN or infinite.
pub fn finite(x: f64) -> f64 {
    if x.is_finite() { x } else { 0. }
}

/// A measured number, or `null` when the search did not measure it (the
/// hybrid's spread and SEs).
fn measured(x: f64) -> serde_json::Value {
    if x.is_finite() { json!(x) } else { serde_json::Value::Null }
}

/// NDJSON v1's `info` / `bestmove` body: the best `top` lines, then the
/// `also` moves not among them.
pub fn json_report(r: &Report, pos: &Position, top: usize, also: &[crab_core::movegen::Action], kind: &str) -> serde_json::Value {
    let now = spread_now(pos);
    let lines: Vec<_> = r
        .lines
        .iter()
        .enumerate()
        .filter(|(i, l)| *i < top.max(1) || also.contains(&l.action))
        .map(|(i, l)| {
            let mut pv = Vec::new();
            let mut after = pos.play(l.action, l.score);
            for &(a, s) in &l.pv {
                pv.push(siu_move(a, &after.board));
                after = after.play(a, s);
            }
            json!({
                "rank": i + 1,
                "move": siu_move(l.action, &pos.board),
                "gcg": gcg_move(l.action, &pos.board),
                "score": l.score,
                "leave": rack_text(&l.leave),
                "static_equity": finite(f64::from(l.equity)),
                "win": finite(l.win).clamp(0., 1.),
                "win_se": measured(l.win_se),
                "gap_se": measured(l.gap_se),
                "spread_gain": measured(l.spread - now),
                "final_spread": measured(l.spread),
                "spread_se": measured(l.spread_se),
                "iterations": l.worlds,
                // False: no world or solve has valued it yet, and win and
                // spread_gain are the static fallback.
                "valued": l.worlds > 0,
                "endgames": l.endgames,
                "proved": l.proved,
                "exact": l.exact,
                "win_exact": l.win_exact,
                "spread_exact": l.spread_exact,
                // Phase endgame: proved no better than the first line, its
                // own value still an estimate.
                "no_better": l.no_better,
                // Phase endgame: the plies of the deepest finished search,
                // 0 for none, as SIU writes it.
                "depth": if r.phase == Phase::Endgame { depth(l) } else { l.depth },
                "pv": pv,
                // Sampled bag: each ply after the move (1: the reply) that a
                // rollout reached.
                "plies": l.plies.iter().map(|p| json!({
                    "ply": p.ply, "iters": p.iters, "score": p.score, "sd": p.sd, "bingo": p.bingo,
                })).collect::<Vec<_>>(),
            })
        })
        .collect();
    json!({
        "type": kind,
        "phase": phase_name(r.phase),
        "level": r.level,
        "plies": r.plies,
        "node_cap": r.node_cap,
        "reach": { "moves": r.reach.moves, "plies": wire_plies(r.reach.plies), "replies": r.reach.replies, "deals": r.reach.deals },
        "elapsed_ms": r.elapsed.as_millis() as u64,
        "work": r.work,
        "nodes": r.nodes,
        "done": r.done,
        "complete_field": r.complete_field,
        // Every legal move was compared and none is worth more: `best` is
        // the best move, not only the best of a list.
        "best_proved": ranking_proved(r),
        "stop": r.stop.map(|s| if s == "worlds" { "iterations" } else { s }),
        "best": siu_move(r.lines[0].action, &pos.board),
        "lines": lines,
        // The pinned rack model estimated some split masses (or fell back)
        // instead of summing them exactly.
        "rack_approximate": r.rack_approximate,
    })
}
