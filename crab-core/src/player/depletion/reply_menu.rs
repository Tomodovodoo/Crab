//! Fixed-work comparison of two public first-reply menus on shared hidden deals.
use super::{Position, decode};
use crate::{
    Rack,
    klv::Klv,
    movegen::{Action, Kwg, Prepared},
    player::{Candidate, DrawBag, Rng, State, View, best, count, endgame, shortlist},
};
use rayon::prelude::*;
use std::{
    collections::BTreeMap,
    time::{Duration, Instant},
};

const OUTER: usize = 64;
const INNER: usize = 8;
type Play = (Action, i32);

pub struct ReplyMenuEstimate {
    pub means: [f64; 2],
    pub errors: [f64; 2],
    pub switch: [bool; 2],
    pub information_sets: usize,
    pub two_classes: usize,
    pub reply_changes: usize,
    pub proved_leaves: usize,
    pub incomplete_leaves: usize,
}

#[derive(Default)]
struct Counts {
    sets: usize,
    two_classes: usize,
    changes: usize,
    proved: usize,
    incomplete: usize,
}

struct Deal {
    held: Rack,
    draw: Vec<u8>,
    exchanges: u64,
}

fn sample(v: &View, n: usize, seed: u64) -> Vec<Deal> {
    let stock: Vec<_> = v
        .unseen
        .iter()
        .enumerate()
        .flat_map(|(i, &k)| std::iter::repeat_n(i as u8, usize::from(k)))
        .collect();
    let bag = stock.len() - v.opponent_rack_size;
    let size = (0..bag).map(|i| stock.len() - i).product();
    let mut rng = Rng::new(seed);
    (0..n)
        .map(|_| {
            let (held, draw) = decode(rng.below(size), &stock, bag);
            Deal {
                held,
                draw,
                exchanges: rng.next(),
            }
        })
        .collect()
}

fn state<'k>(lex: &'k Kwg, prepared: &Prepared<'k>, view: &View, deal: &Deal) -> State<'k> {
    State {
        kwg: lex,
        board: view.board,
        prepared: prepared.clone(),
        racks: [view.rack, deal.held],
        bag: DrawBag::new(&deal.draw),
        scores: view.scores,
        turn: 0,
        scoreless: view.scoreless,
        terminal: false,
    }
}

// Return match points to the player who held seat zero when the deal was made.
fn settle(mut s: State<'_>, klv: &Klv, draws: &mut Rng, counts: &mut Counts) -> f64 {
    while !s.terminal && !s.bag.is_empty() {
        let (a, score) = best(s.kwg, klv, &s);
        s.play(a, score, draws);
    }
    if !s.terminal {
        // Keep the 768-node policy independent of which menu or outer world
        // happened to visit this leaf first. The clock is a failure guard.
        let stop = Instant::now() + Duration::from_secs(60);
        let table = endgame::v2::Table::new(1 << 12);
        let r = endgame::v2::solve_wdl_in(&table, s.kwg, &Position::of(&s).view(), stop, 768);
        assert!(
            Instant::now() < stop,
            "wall guard invalidated a fixed-work leaf"
        );
        if let Some(wdl) = r.wdl {
            counts.proved += 1;
            return (1.
                + f64::from(if s.turn == 0 {
                    wdl as i8
                } else {
                    wdl.reverse() as i8
                }))
                / 2.;
        }
        counts.incomplete += 1;
        if r.depth > 0 {
            s.play(r.best.0, r.best.1, draws);
        }
        while !s.terminal {
            let (a, score) = best(s.kwg, klv, &s);
            s.play(a, score, draws);
        }
    }
    f64::from(1 + (s.scores[0] - s.scores[1]).signum()) / 2.
}

// Both menus price an identical action only once. Rank order supplies the
// static tie-break. All inner deals come from the respondent's observation.
fn public_replies(lex: &Kwg, klv: &Klv, v: &View, seed: u64, counts: &mut Counts) -> [Play; 2] {
    counts.sets += 1;
    let bag = count(&v.unseen) - v.opponent_rack_size;
    let field = shortlist(lex, klv, v, usize::MAX);
    let drains =
        |c: &Candidate| matches!(c.action, Action::Place(_)) && count(&c.action.consumed()) >= bag;
    let ordinary = [0, usize::from(field.len() > 1)];
    let contrasted = match (
        field.iter().position(drains),
        field.iter().position(|c| !drains(c)),
    ) {
        (Some(d), Some(n)) => {
            counts.two_classes += 1;
            [d.min(n), d.max(n)]
        }
        _ => ordinary,
    };
    let mut ranks = vec![ordinary[0], ordinary[1], contrasted[0], contrasted[1]];
    ranks.sort_unstable();
    ranks.dedup();
    let mut totals = vec![0.; ranks.len()];
    let prep = Prepared::new(lex, &v.board);
    for deal in sample(v, INNER, seed) {
        let start = state(lex, &prep, v, &deal);
        for (total, &rank) in totals.iter_mut().zip(&ranks) {
            let mut s = start.clone();
            let mut draws = Rng::new(deal.exchanges);
            s.play(field[rank].action, field[rank].score, &mut draws);
            *total += settle(s, klv, &mut draws, counts);
        }
    }
    let chosen = [ordinary, contrasted].map(|[a, b]| {
        let rank = if totals[ranks.binary_search(&b).unwrap()]
            > totals[ranks.binary_search(&a).unwrap()]
        {
            b
        } else {
            a
        };
        (field[rank].action, field[rank].score)
    });
    counts.changes += usize::from(chosen[0] != chosen[1]);
    chosen
}

/// Both nominated placements must leave at least two tiles in the bag.
pub fn compare_reply_menus(
    lex: &Kwg,
    klv: &Klv,
    v: &View,
    moves: [&Candidate; 2],
    seed: u64,
    pool: &rayon::ThreadPool,
) -> ReplyMenuEstimate {
    let bag = count(&v.unseen) - v.opponent_rack_size;
    assert!((2..=7).contains(&bag));
    assert!(moves.iter().all(|c| matches!(c.action, Action::Place(_)) && count(&c.action.consumed()) + 2 <= bag));
    let outer = sample(v, OUTER, seed ^ 0x7d7a45e12fb47623);
    let mut by_rack = BTreeMap::<Rack, Vec<usize>>::new();
    for (i, deal) in outer.iter().enumerate() {
        by_rack.entry(deal.held).or_default().push(i);
    }
    let groups: Vec<_> = by_rack.into_values().collect();
    let priced: Vec<_> = pool.install(|| {
        groups
            .par_iter()
            .map(|ids| {
                let prep = Prepared::new(lex, &v.board);
                let mut counts = Counts::default();
                let mut diffs = vec![[0.; 2]; ids.len()];
                for (arm, c) in moves.iter().enumerate() {
                    let mut fixed = None;
                    for (row, &id) in diffs.iter_mut().zip(ids) {
                        let deal = &outer[id];
                        let mut s = state(lex, &prep, v, deal);
                        let mut draws = Rng::new(deal.exchanges);
                        s.play(c.action, c.score, &mut draws);
                        let returns = if s.terminal {
                            [f64::from(1 + (s.scores[0] - s.scores[1]).signum()) / 2.; 2]
                        } else {
                            // For a fixed placement and opposing rack the public state
                            // is identical under all orders of the post-root bag.
                            let plays = *fixed.get_or_insert_with(|| {
                                public_replies(
                                    lex,
                                    klv,
                                    &Position::of(&s).view(),
                                    seed ^ 0xbef591abbcf603f7,
                                    &mut counts,
                                )
                            });
                            // Root placements and the reply have fewer than seven
                            // tiles left: neither move can exchange or consume RNG.
                            let mut values = [0.; 2];
                            for j in 0..2 {
                                if j == 1 && plays[0] == plays[1] {
                                    values[1] = values[0];
                                } else {
                                    let mut branch = s.clone();
                                    let mut tape = Rng::new(deal.exchanges);
                                    branch.play(plays[j].0, plays[j].1, &mut tape);
                                    values[j] = settle(branch, klv, &mut tape, &mut counts);
                                }
                            }
                            values
                        };
                        for j in 0..2 {
                            row[j] += if arm == 0 { -returns[j] } else { returns[j] };
                        }
                    }
                }
                (diffs, counts)
            })
            .collect()
    });
    let mut sums = [0.; 2];
    let mut squares = [0.; 2];
    let mut totals = Counts::default();
    for (diffs, c) in priced {
        totals.sets += c.sets;
        totals.two_classes += c.two_classes;
        totals.changes += c.changes;
        totals.proved += c.proved;
        totals.incomplete += c.incomplete;
        for diff in diffs {
            for j in 0..2 {
                sums[j] += diff[j];
                squares[j] += diff[j] * diff[j];
            }
        }
    }
    let n = OUTER as f64;
    let means = sums.map(|s| s / n);
    let errors: [f64; 2] = std::array::from_fn(|j| {
        ((squares[j] - sums[j] * means[j]).max(0.) / (n * (n - 1.))).sqrt()
    });
    ReplyMenuEstimate {
        means,
        errors,
        switch: std::array::from_fn(|j| means[j] > 0.01 + 2. * errors[j]),
        information_sets: totals.sets,
        two_classes: totals.two_classes,
        reply_changes: totals.changes,
        proved_leaves: totals.proved,
        incomplete_leaves: totals.incomplete,
    }
}
