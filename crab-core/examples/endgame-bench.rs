//! Empty-bag solver benchmark on exported positions (`crab-arena endgame-export`).
//!
//! endgame-bench KWG POSITIONS.jsonl --solver old|v2 --mode wdl|spread
//!     [--ms 50,150,500] [--threads 2] [--verify-ms 2000] [--limit N]
//!
//! One JSON line per position and budget. Every certificate is checked on the
//! referee: a spread certificate replays its principal variation to settlement
//! at the claimed spread; a WDL certificate plays its best move and compares
//! the child's terminal result or the reference solver's child proof.
use crab_core::{
    Seat,
    movegen::{Action, Kwg},
    player::{View, endgame},
    referee::{Public, Referee, Tile},
};
use serde_json::{Value, json};
use std::{
    cmp::Ordering,
    fs,
    time::{Duration, Instant},
};

struct Args {
    kwg: String,
    positions: String,
    solver: String,
    mode: String,
    ms: Vec<u64>,
    threads: usize,
    verify: Option<Duration>,
    limit: usize,
    nodes: u64,
    klv: Option<String>,
    guard: bool,
}

fn parse() -> Args {
    let raw: Vec<String> = std::env::args().skip(1).collect();
    let mut a = Args {
        kwg: raw[0].clone(),
        positions: raw[1].clone(),
        solver: "old".into(),
        mode: "wdl".into(),
        ms: vec![50, 150, 500],
        threads: 2,
        verify: None,
        limit: usize::MAX,
        nodes: u64::MAX,
        klv: None,
        guard: false,
    };
    let mut i = 2;
    while i + 1 < raw.len() {
        let v = &raw[i + 1];
        match raw[i].as_str() {
            "--solver" => a.solver = v.clone(),
            "--mode" => a.mode = v.clone(),
            "--ms" => a.ms = v.split(',').map(|x| x.parse().unwrap()).collect(),
            "--threads" => a.threads = v.parse().unwrap(),
            "--verify-ms" => a.verify = Some(Duration::from_millis(v.parse().unwrap())),
            "--limit" => a.limit = v.parse().unwrap(),
            "--nodes" => a.nodes = v.parse().unwrap(),
            "--klv" => a.klv = Some(v.clone()),
            "--guard" => a.guard = v == "1",
            f => panic!("unknown flag {f}"),
        }
        i += 2;
    }
    a
}

fn rack(v: &Value) -> [u8; 27] {
    std::array::from_fn(|i| v[i].as_u64().unwrap() as u8)
}

fn view_of(p: &Value) -> View {
    let unseen = rack(&p["unseen"]);
    View {
        board: std::array::from_fn(|i| p["board"][i].as_u64().unwrap() as u8),
        rack: rack(&p["rack"]),
        unseen,
        opponent_rack_size: unseen.iter().map(|&n| n as usize).sum::<usize>()
            - p["bag"].as_u64().unwrap_or(0) as usize,
        scores: [
            p["scores"][0].as_i64().unwrap() as i32,
            p["scores"][1].as_i64().unwrap() as i32,
        ],
        scoreless: p["scoreless"].as_u64().unwrap() as u8,
        last: None,
    }
}

/// A full-information referee with the actor to move as First.
fn referee(view: &View) -> Referee {
    let board = view.board.map(|b| {
        (b != 0).then(|| Tile {
            letter: (b & 127) - 1,
            blank: b & 128 != 0,
        })
    });
    let public = Public {
        board,
        scores: view.scores,
        turn: 0,
        scoreless: view.scoreless,
        terminal: false,
        history: vec![],
    };
    let game = Referee::sample_hidden(&public, view.rack, 0, 0).expect("exported position");
    let world = game.observation(Seat::Second);
    assert_eq!(
        world.own.rack, view.unseen,
        "opponent rack must be the unseen tiles"
    );
    game
}

fn play(game: &mut Referee, lex: &Kwg, action: Action, score: i32) -> Result<(), String> {
    let a = crab_core::referee::Action::try_from(action).map_err(str::to_string)?;
    let got = game
        .play(a, |w| lex.contains_word(w))
        .map_err(str::to_string)?;
    (got == score)
        .then_some(())
        .ok_or(format!("score {got} != claimed {score}"))
}

fn render(action: Action, score: i32) -> String {
    format!("{action:?} {score}")
}

/// Mover-relative WDL of the position after `action`, by the reference solver.
fn child_outcome(
    lex: &Kwg,
    view: &View,
    action: Action,
    score: i32,
    allowance: Duration,
) -> Result<Option<Ordering>, String> {
    let mut game = referee(view);
    play(&mut game, lex, action, score)?;
    let next = game.observation(Seat::Second);
    if next.public.terminal {
        return Ok(Some(next.public.scores[0].cmp(&next.public.scores[1])));
    }
    let child = View::of(&next);
    Ok(
        endgame::solve_match(lex, &child, Instant::now() + allowance)
            .outcome
            .map(Ordering::reverse),
    )
}

fn main() {
    let args = parse();
    let lex = Kwg::from_bytes(&fs::read(&args.kwg).unwrap()).unwrap();
    // Built once outside the timed region; v2 uses it when present.
    lex.word_map();
    let klv = args
        .klv
        .as_ref()
        .map(|path| crab_core::klv::Klv::from_bytes(&fs::read(path).unwrap()).unwrap());
    let text = fs::read_to_string(&args.positions).unwrap();
    for line in text
        .lines()
        .filter(|l| !l.trim().is_empty())
        .take(args.limit)
    {
        let p: Value = serde_json::from_str(line).unwrap();
        let view = view_of(&p);
        let margin = view.scores[0] - view.scores[1];
        for &ms in &args.ms {
            let start = Instant::now();
            let deadline = start + Duration::from_millis(ms);
            let mut row = json!({"seed": p["seed"], "leg": p["leg"], "ply": p["ply"], "margin": margin,
                "solver": args.solver, "mode": args.mode, "ms": ms, "threads": args.threads});
            let mut problems = Vec::new();
            match (args.solver.as_str(), args.mode.as_str()) {
                ("old", "wdl") => {
                    let r = endgame::solve_match_parallel(&lex, &view, deadline, args.threads);
                    let us = start.elapsed().as_micros() as u64;
                    row["us"] = json!(us);
                    row["nodes"] = json!(r.nodes);
                    row["wdl"] = json!(r.outcome.map(|o| o as i8));
                    row["best"] = json!(render(r.best.0, r.best.1));
                    row["depth"] = json!(r.depth);
                    if let (Some(allow), Some(claim)) = (args.verify, r.outcome) {
                        match child_outcome(&lex, &view, r.best.0, r.best.1, allow) {
                            Ok(Some(actual)) => {
                                row["verified"] = json!(actual == claim);
                                if actual != claim {
                                    problems.push(format!(
                                        "best move reaches {actual:?}, claimed {claim:?}"
                                    ));
                                }
                            }
                            Ok(None) => row["verified"] = Value::Null,
                            Err(e) => problems.push(e),
                        }
                    } else if args.verify.is_some() {
                        // An unresolved turn must still return a legal action.
                        let mut game = referee(&view);
                        if let Err(e) = play(&mut game, &lex, r.best.0, r.best.1) {
                            problems.push(format!("illegal fallback: {e}"));
                        }
                    }
                }
                ("old", "spread") => {
                    let r = endgame::solve(&lex, &view, deadline);
                    let us = start.elapsed().as_micros() as u64;
                    row["us"] = json!(us);
                    row["nodes"] = json!(r.nodes);
                    row["solved"] = json!(r.solved);
                    row["spread"] = json!(r.spread);
                    row["depth"] = json!(r.depth);
                    row["best"] = json!(render(r.pv[0].0, r.pv[0].1));
                    row["wdl"] = json!(r.solved.then(|| r.spread.cmp(&0) as i8));
                    if r.solved && args.verify.is_some() {
                        let mut game = referee(&view);
                        let mut ok = true;
                        for &(a, s) in &r.pv {
                            if let Err(e) = play(&mut game, &lex, a, s) {
                                problems.push(format!("PV: {e}"));
                                ok = false;
                                break;
                            }
                        }
                        let end = game.observation(Seat::First).public;
                        if ok && !(end.terminal && end.scores[0] - end.scores[1] == r.spread) {
                            problems.push(format!(
                                "PV settles at {:?}, claimed {}",
                                end.scores, r.spread
                            ));
                        }
                        row["verified"] = json!(problems.is_empty());
                    }
                }
                ("v2", mode @ ("wdl" | "spread")) => {
                    let cap = args.nodes;
                    let r = if mode == "wdl" {
                        endgame::v2::solve_wdl_threads(&lex, &view, deadline, cap, args.threads)
                    } else {
                        endgame::v2::solve_spread(&lex, &view, deadline, cap)
                    };
                    let us = start.elapsed().as_micros() as u64;
                    row["us"] = json!(us);
                    row["nodes"] = json!(r.nodes);
                    row["leaves"] = json!(r.leaves);
                    row["wdl"] = json!(r.wdl.map(|o| o as i8));
                    row["spread"] = json!(r.spread);
                    row["solved"] = json!(r.spread.is_some());
                    row["estimate"] = json!(r.estimate);
                    row["depth"] = json!(r.depth);
                    row["exhausted"] = json!(r.exhausted);
                    row["best"] = json!(render(r.best.0, r.best.1));
                    // The best action must be legal whatever was certified.
                    let mut game = referee(&view);
                    if let Err(e) = play(&mut game, &lex, r.best.0, r.best.1) {
                        problems.push(format!("illegal best: {e}"));
                    }
                    row["pv_complete"] = json!(r.pv_complete);
                    row["stats"] = json!(r.stats);
                    if let Some(spread) = r.spread.filter(|_| r.pv_complete) {
                        let mut game = referee(&view);
                        let mut ok = true;
                        for &(a, sc) in &r.pv {
                            if let Err(e) = play(&mut game, &lex, a, sc) {
                                problems.push(format!("PV: {e}"));
                                ok = false;
                                break;
                            }
                        }
                        let end = game.observation(Seat::First).public;
                        if ok && !(end.terminal && end.scores[0] - end.scores[1] == spread) {
                            problems
                                .push(format!("PV settles at {:?}, claimed {spread}", end.scores));
                        }
                    }
                    if let (Some(allow), Some(claim)) = (args.verify, r.wdl) {
                        match child_outcome(&lex, &view, r.best.0, r.best.1, allow) {
                            Ok(Some(actual)) => {
                                // On a proved loss any move loses; a win or draw must be kept.
                                let kept = actual == claim;
                                row["verified"] = json!(kept);
                                if !kept {
                                    problems.push(format!(
                                        "best move reaches {actual:?}, claimed {claim:?}"
                                    ));
                                }
                            }
                            Ok(None) => row["verified"] = Value::Null,
                            Err(e) => problems.push(e),
                        }
                    }
                }
                (solver @ ("old" | "v2"), "lastdraw") => {
                    // Full-field last-draw bounds (uniform physical prior, fixed
                    // observation-only policy after a pass).
                    let klv = klv.as_ref().expect("--klv required for lastdraw");
                    let played = p["played_slots"].as_array().map(|a| {
                        let mut slots = [0u16; 7];
                        for (s, x) in slots.iter_mut().zip(a) {
                            *s = x.as_u64().unwrap() as u16;
                        }
                        Action::Place(slots)
                    });
                    let d = if solver == "v2" && args.guard {
                        // Find the generator's own encoding of the played move.
                        let field = crab_core::player::shortlist(&lex, klv, &view, usize::MAX);
                        let key = |a: Action| match a {
                            Action::Place(s) => {
                                let mut v: Vec<u16> = s.into_iter().filter(|&x| x != 0).collect();
                                v.sort_unstable();
                                Some(v)
                            }
                            _ => None,
                        };
                        let target = played.and_then(key);
                        let found = field
                            .iter()
                            .find(|c| key(c.action) == target)
                            .map(|c| c.action)
                            .unwrap_or(Action::Pass);
                        row["played_found"] = json!(target.is_none() || found != Action::Pass);
                        crab_core::player::last_draw::guard_v2(
                            &lex,
                            klv,
                            &view,
                            deadline,
                            args.threads,
                            found,
                        )
                    } else if solver == "v2" {
                        crab_core::player::last_draw::choose_v2(
                            &lex,
                            klv,
                            &view,
                            deadline,
                            args.threads,
                        )
                    } else {
                        crab_core::player::last_draw::choose(
                            &lex,
                            klv,
                            &view,
                            deadline,
                            args.threads,
                        )
                    };
                    row["us"] = json!(start.elapsed().as_micros() as u64);
                    row["nodes"] = json!(d.nodes);
                    row["best"] = json!(render(d.row.0, d.row.1));
                    row["proved"] = json!(d.action_proved);
                    row["value"] = json!(d.value);
                    row["optimal"] = json!(d.optimal);
                    row["legal"] = json!(d.legal);
                    row["visited"] = json!(d.visited);
                    row["leaves_proved"] = json!(d.leaves_proved);
                    row["searches"] = json!(d.searches);
                    row["blockers"] = json!(d.blockers);
                    row["regret"] = json!(d.regret);
                    row["played_bounds"] = json!(d.incumbent_bounds);
                    row["mass"] = json!(d.mass);
                    row["wdl"] = json!(d.action_proved.then_some(0));
                }
                ("both", "peg") => {
                    // Bags 2-7: one fixed shallow baseline (96 rounds, six
                    // finalists), then the depletion refinement with v1 and
                    // with v2 empty-bag leaves under the same budget.
                    let klv = klv.as_ref().expect("--klv required for peg");
                    let cfg = crab_core::player::Config {
                        max_rounds: 96,
                        threads: args.threads,
                        ..Default::default()
                    };
                    let far = Instant::now() + Duration::from_secs(60);
                    let baseline = crab_core::player::choose(&lex, klv, &view, &cfg, far, 0x5eed);
                    for leaf in ["old", "v2"] {
                        let t0 = Instant::now();
                        let until = t0 + Duration::from_millis(ms);
                        let d = if leaf == "v2" {
                            crab_core::player::depletion::refine_replies_v2(
                                &lex,
                                klv,
                                &view,
                                baseline.clone(),
                                0x5eed,
                                until,
                                args.threads,
                                6,
                                false,
                            )
                        } else {
                            crab_core::player::depletion::refine_replies(
                                &lex,
                                klv,
                                &view,
                                &crab_core::belief::late::RackWeights::uniform(&view),
                                baseline.clone(),
                                0x5eed,
                                until,
                                args.threads,
                                6,
                                false,
                            )
                        };
                        row[leaf] = json!({"us": t0.elapsed().as_micros() as u64, "solves": d.solves, "proofs": d.proofs,
                            "witnesses": d.witnesses, "cache_hits": d.cache_hits, "nodes": d.nodes, "completed": d.completed,
                            "bounds": d.bounds, "pairs": d.total_pairs, "best": render(d.action, d.score), "switched": d.switched});
                    }
                    row["us"] = json!(0);
                    row["nodes"] = json!(0);
                }
                (s, m) => panic!("unsupported solver {s} mode {m}"),
            }
            if !problems.is_empty() {
                row["problems"] = json!(problems);
                eprintln!("STOP: {row}");
            }
            println!("{row}");
        }
    }
}
