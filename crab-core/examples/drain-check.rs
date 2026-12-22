//! Replay finite PEG certificates.
//! In settle mode MS is per fresh empty-bag solve. Timeout leaves the cell open.
#[path = "drain-check/defense.rs"]
mod defense;
#[path = "drain-check/floor.rs"]
mod floor;

use crab_core::{
    Rack,
    lanes::apply_place,
    movegen::{Action, Kwg, generate},
    player::{Candidate, Choice, View, depletion::compare_draining_finalists, endgame},
    referee::DISTRIBUTION,
};
use rayon::prelude::*;
use serde::Deserialize;
use std::{
    collections::BTreeMap,
    fs,
    time::{Duration, Instant},
};

#[derive(Deserialize)]
struct Fixture {
    kwg_sha256: String,
    klv_sha256: String,
    roots: Vec<Root>,
}
#[derive(Deserialize)]
struct Root {
    seed: u64,
    board: String,
    rack: String,
    bag: usize,
    score: [i32; 2],
    scoreless: u8,
    arms: [Arm; 2],
    classes: Vec<Class>,
}
#[derive(Deserialize)]
struct Arm {
    name: String,
    score: i32,
    slots: Vec<u16>,
}
#[derive(Deserialize)]
struct Class {
    held: String,
    mass: i64,
    half_points: [Option<i64>; 2],
    #[serde(default)]
    floor: Vec<(usize, i64)>,
}

fn rack(tiles: &str) -> Rack {
    let mut r = [0; 27];
    for c in tiles.bytes() {
        r[if c == b'?' { 26 } else { usize::from(c - b'A') }] += 1;
    }
    r
}
fn view(root: &Root) -> View {
    let mut board = [0; 225];
    let mut unseen = DISTRIBUTION;
    assert_eq!(root.board.split('/').count(), 15);
    for (i, row) in root.board.split('/').enumerate() {
        let (mut col, mut blanks) = (0usize, 0usize);
        for c in row.bytes() {
            if c.is_ascii_digit() {
                blanks = blanks * 10 + usize::from(c - b'0');
                continue;
            }
            col += std::mem::take(&mut blanks);
            let t = c.to_ascii_uppercase() - b'A';
            board[15 * i + col] = t + 1 | if c.is_ascii_lowercase() { 128 } else { 0 };
            unseen[if c.is_ascii_lowercase() {
                26
            } else {
                usize::from(t)
            }] -= 1;
            col += 1;
        }
        assert_eq!(col + blanks, 15);
    }
    let own = rack(&root.rack);
    for (n, used) in unseen.iter_mut().zip(own) {
        *n -= used;
    }
    let available: usize = unseen.iter().map(|&t| usize::from(t)).sum();
    View {
        board,
        rack: own,
        unseen,
        scores: root.score,
        scoreless: root.scoreless,
        opponent_rack_size: available - root.bag,
        last: None,
    }
}

fn main() {
    let args: Vec<_> = std::env::args().collect();
    let [_, graph, leaves, fixture, mode, ms, workers, extra @ ..] = args.as_slice() else {
        panic!("drain-check KWG KLV ROOTS race|settle|defense|boundary|floor MS WORKERS [DEFENSE]");
    };
    let defense = match (mode.as_str(), extra) {
        ("defense" | "boundary", [file]) => {
            Some(serde_json::from_slice::<defense::Defense>(&fs::read(file).unwrap()).unwrap())
        }
        ("race" | "settle" | "floor", []) => None,
        _ => panic!("provide a defense file only for defense or boundary mode"),
    };
    use sha2::{Digest, Sha256};
    let data: Fixture = serde_json::from_slice(&fs::read(fixture).unwrap()).unwrap();
    let graph = fs::read(graph).unwrap();
    let leaves = fs::read(leaves).unwrap();
    assert_eq!(format!("{:x}", Sha256::digest(&graph)), data.kwg_sha256);
    assert_eq!(format!("{:x}", Sha256::digest(&leaves)), data.klv_sha256);
    let lex = Kwg::from_bytes(&graph).unwrap();
    let klv = crab_core::klv::Klv::from_bytes(&leaves).unwrap();
    lex.word_map();
    let roots = data.roots;
    assert!(
        defense
            .as_ref()
            .is_none_or(|d| roots.iter().any(|r| r.seed == d.seed))
    );
    let time = Duration::from_millis(ms.parse().unwrap());
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(workers.parse().unwrap())
        .build()
        .unwrap();
    for root in roots {
        let v = view(&root);
        let moves = generate(&lex, &v.board, &[v.rack], root.bag);
        let candidates = root.arms.each_ref().map(|arm| {
            let mut slots = [0; 7];
            slots[..arm.slots.len()].copy_from_slice(&arm.slots);
            let action = Action::Place(slots);
            assert!(mode == "floor" || arm.slots.len() >= root.bag);
            assert!(
                moves
                    .iter()
                    .any(|m| m.action == action && m.score == arm.score),
                "{}",
                arm.name
            );
            Candidate {
                action,
                score: arm.score,
                prior: 0.,
                mean: 0.,
                samples: 0,
            }
        });
        let tiles: Vec<_> = v
            .unseen
            .iter()
            .enumerate()
            .flat_map(|(t, &n)| std::iter::repeat_n(t, usize::from(n)))
            .collect();
        let mut groups = BTreeMap::new();
        for mask in (0usize..1 << tiles.len()).filter(|m| m.count_ones() as usize == root.bag) {
            let mut held = v.unseen;
            for (i, &t) in tiles.iter().enumerate() {
                if mask & (1 << i) != 0 {
                    held[t] -= 1;
                }
            }
            *groups.entry(held).or_insert(0i64) += 1;
        }
        let mut expected = [[0; 2]; 2];
        let mut population = 0;
        for c in &root.classes {
            assert_eq!(groups.remove(&rack(&c.held)), Some(c.mass));
            population += c.mass;
            for (j, w) in c.half_points.iter().enumerate() {
                assert!(w.is_none_or(|half| (0..=2).contains(&half)));
                expected[j][0] += c.mass * w.unwrap_or(0);
                expected[j][1] += c.mass * w.unwrap_or(2);
            }
        }
        assert!(groups.is_empty());
        match mode.as_str() {
            "floor" => floor::check(&lex, &klv, &root, &v, &candidates, &pool, time),
            "defense" | "boundary" => {
                let proof = defense.as_ref().unwrap();
                if root.seed == proof.seed {
                    if mode == "defense" {
                        defense::check(&lex, &root, &v, proof, &pool, time);
                    } else {
                        defense::race(
                            &lex,
                            &klv,
                            &root,
                            &v,
                            proof,
                            &pool,
                            time,
                            &candidates[1],
                            expected[1],
                        );
                    }
                }
            }
            "race" => {
                let screen = Choice {
                    action: candidates[0].action,
                    score: candidates[0].score,
                    candidates: candidates.to_vec(),
                    rounds: 1,
                    belief: None,
                    challenge: None,
                };
                let start = Instant::now();
                let r = compare_draining_finalists(&lex, &klv, &v, &screen, 2, &pool, start + time)
                    .unwrap();
                assert_eq!(r.denominator, 2 * population);
                for j in 0..2 {
                    assert!(r.bounds[j][0] <= expected[j][1] && r.bounds[j][1] >= expected[j][0]);
                }
                println!(
                    "{} {:?}/{} selected={} classes={} nodes={} us={}",
                    root.seed,
                    r.bounds,
                    r.denominator,
                    root.arms[r.selected_rank].name,
                    r.settled_classes,
                    r.nodes,
                    start.elapsed().as_micros()
                );
            }
            "settle" => {
                let (solved, open) = pool.install(|| {
                    root.classes
                        .par_iter()
                        .map(|c| {
                            let held = rack(&c.held);
                            let mut n = 0;
                            for (j, arm) in candidates.iter().enumerate() {
                                let Action::Place(slots) = arm.action else {
                                    unreachable!()
                                };
                                let used = arm.action.consumed();
                                let filled = std::array::from_fn(|t| {
                                    v.rack[t] - used[t] + (v.unseen[t] - held[t])
                                });
                                let next = View {
                                    board: apply_place(&v.board, &slots),
                                    rack: held,
                                    unseen: filled,
                                    opponent_rack_size: filled
                                        .iter()
                                        .map(|&n| usize::from(n))
                                        .sum(),
                                    scores: [v.scores[1], v.scores[0] + arm.score],
                                    scoreless: if arm.score == 0 { v.scoreless + 1 } else { 0 },
                                    last: None,
                                };
                                assert!(next.scoreless < 6, "fixture expects a live postdraw");
                                let r = endgame::solve_match(&lex, &next, Instant::now() + time);
                                if let Some(w) = r.outcome {
                                    let half = 1 + w.reverse() as i64;
                                    if let Some(expected) = c.half_points[j] {
                                        assert_eq!(
                                            half, expected,
                                            "{} {} {}",
                                            root.seed, c.held, j
                                        );
                                    }
                                    n += 1;
                                }
                            }
                            (n, 2 - n)
                        })
                        .reduce(|| (0, 0), |(s, o), (t, p)| (s + t, o + p))
                });
                println!(
                    "{} independent solved={} open={} expected={:?}/{}",
                    root.seed,
                    solved,
                    open,
                    expected,
                    2 * population
                );
            }
            _ => panic!("expected race or settle"),
        }
    }
}
