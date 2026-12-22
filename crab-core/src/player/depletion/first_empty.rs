//! Price two frozen placements on the same deals at the native six-action horizon
//! and at first depletion under the same greedy continuation.
use super::{Position, utility};
use crate::{
    klv::Klv,
    movegen::{Kwg, Prepared},
    player::{Candidate, DrawBag, Rng, State, View, best, cutoff, endgame, match_expectation},
};
use rayon::prelude::*;
use std::{
    collections::HashMap,
    time::{Duration, Instant},
};

pub struct Pair {
    pub native: [f64; 2],
    pub empty: [Option<f64>; 2],
    pub same: bool,
}

enum End {
    Settled(f64),
    Depleted(usize),
}

/// Each distinct first-empty state gets its own fresh search table. Duplicate
/// states reuse the finished result, including an exhausted node budget.
pub fn compare(
    kwg: &Kwg,
    klv: &Klv,
    view: &View,
    moves: [&Candidate; 2],
    seed: u64,
    worlds: usize,
    node_cap: u64,
    pool: &rayon::ThreadPool,
) -> Vec<Pair> {
    let prepared = Prepared::new(kwg, &view.board);
    let mut stock: Vec<_> = view
        .unseen
        .iter()
        .enumerate()
        .flat_map(|(t, &n)| std::iter::repeat_n(t as u8, n.into()))
        .collect();
    let mut rng = Rng::new(seed);
    let mut indices = HashMap::new();
    let mut trajectories = Vec::with_capacity(worlds);
    for _ in 0..worlds {
        let (held, bag, common) = cutoff::next_deal(&mut rng, &mut stock, view.opponent_rack_size);
        trajectories.push(moves.map(|c| {
            let mut s = State {
                kwg,
                board: view.board,
                prepared: prepared.clone(),
                racks: [view.rack, held],
                bag: DrawBag::new(bag),
                scores: view.scores,
                turn: 0,
                scoreless: view.scoreless,
                terminal: false,
            };
            let mut draws = Rng::new(common);
            let mut kept = [[0; 27]; 2];
            let mut end = None;
            let mut native = None;
            for ply in 1.. {
                let (action, score) = if ply == 1 {
                    (c.action, c.score)
                } else {
                    best(kwg, klv, &s)
                };
                let seat = s.turn;
                kept[seat] = s.play(action, score, &mut draws);
                if end.is_none() {
                    if s.terminal {
                        end = Some(End::Settled(utility(s.scores[0] - s.scores[1])));
                    } else if s.bag.is_empty() {
                        let next = indices.len();
                        end = Some(End::Depleted(
                            *indices.entry(Position::of(&s)).or_insert(next),
                        ));
                    }
                }
                if native.is_none() && (ply == cutoff::DEEP.total_plies || s.terminal) {
                    native = Some(match_expectation::value(
                        s.value(klv, 0, &kept),
                        s.bag.len(),
                        s.turn,
                        s.terminal,
                    ));
                }
                if let (Some(value), Some(_)) = (native, &end) {
                    return (value, end.unwrap());
                }
            }
            unreachable!()
        }));
    }
    let mut values = vec![None; indices.len()];
    let solved: Vec<_> = pool.install(|| {
        indices
            .into_par_iter()
            .map(|(p, index)| {
                let stop = Instant::now() + Duration::from_secs(60);
                let table = endgame::v2::Table::new(1 << 14);
                let r = endgame::v2::solve_wdl_in(&table, kwg, &p.view(), stop, node_cap);
                assert!(
                    Instant::now() < stop,
                    "leaf exceeded the fixed-work clock guard"
                );
                (
                    index,
                    r.wdl.map(|w| {
                        (1. + f64::from(if p.turn == 0 { w } else { w.reverse() } as i8)) / 2.
                    }),
                )
            })
            .collect()
    });
    for (index, v) in solved {
        values[index] = v;
    }
    trajectories
        .into_iter()
        .map(|arms| {
            let same =
                matches!((&arms[0].1, &arms[1].1), (End::Depleted(a), End::Depleted(b)) if a == b);
            Pair {
                native: arms.each_ref().map(|a| a.0),
                empty: arms.map(|(_, end)| match end {
                    End::Settled(v) => Some(v),
                    End::Depleted(i) => values[i],
                }),
                same,
            }
        })
        .collect()
}
