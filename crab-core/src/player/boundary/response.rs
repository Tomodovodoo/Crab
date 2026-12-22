//! A responder sees the same rack and board across all hidden refills of a
//! particular root move. Search its public decision once, then integrate its
//! effect over multiple bag orders. The independent unit is a responder rack.
use super::{Candidate, Deals, Klv, Kwg, Rng, Tally, View, Work, empty_pair};
use crate::movegen::Action;
use crate::player::{Config, FixedObjective, count, search, shortlist};
use rayon::prelude::*;
use std::time::Instant;

#[derive(Default)]
pub(super) struct Correction {
    pub gap: Tally,
    pub refills: u64,
    pub menus: u64,
    pub replacements: u64,
    pub unchanged_pairs: u64,
}

const REFILLS: u64 = 8;

struct Intervention {
    static_reply: Candidate,
    searched_reply: Candidate,
}

fn candidate(action: Action, score: i32) -> Candidate {
    Candidate {
        action,
        score,
        prior: 0.,
        mean: 0.,
        samples: 0,
    }
}

fn intervention(
    lex: &Kwg,
    klv: &Klv,
    view: Option<View>,
    seed: u64,
    deadline: Instant,
    work: &mut Correction,
) -> Option<Option<Intervention>> {
    let Some(v) = view else {
        return Some(None);
    };
    // The reference already enumerates the responder's final one or two bag tiles.
    let bag = count(&v.unseen) - v.opponent_rack_size;
    if bag <= 2 {
        return Some(None);
    }
    let board = crate::movegen::Prepared::new(lex, &v.board);
    let top = crate::movegen::words::best_klv(&board, &v.rack, bag, klv);
    let incumbent = candidate(top.action, top.score);
    let field = shortlist(lex, klv, &v, 8);
    work.menus += 1;
    let search_menu = |field: Vec<Candidate>, rounds, plies, tape| {
        search(
            lex,
            klv,
            &v,
            &Config {
                plies,
                max_rounds: rounds,
                ..Config::default()
            },
            Some(deadline),
            tape,
            field,
            None,
            FixedObjective::MatchExpectation,
            &[],
        )
    };
    let mut tapes = Rng::new(seed);
    let scout = search_menu(field, 64, 4, tapes.next());
    if Instant::now() >= deadline {
        return None;
    }
    if scout.action == incumbent.action {
        return Some(None);
    }
    // A separate D6 tape prices only the proposed response and the incumbent.
    let confirm = search_menu(
        vec![incumbent.clone(), candidate(scout.action, scout.score)],
        128,
        5,
        tapes.next(),
    );
    if Instant::now() >= deadline {
        return None;
    }
    if confirm.action == incumbent.action {
        return Some(None);
    }
    work.replacements += 1;
    Some(Some(Intervention {
        static_reply: incumbent,
        searched_reply: candidate(confirm.action, confirm.score),
    }))
}

fn rack(
    lex: &Kwg,
    klv: &Klv,
    deals: &Deals<'_>,
    pair: &[&Candidate; 2],
    tape: u64,
    deadline: Instant,
) -> Option<Correction> {
    let mut streams = Rng::new(tape);
    let fixed = deals.sample(streams.next());
    let same_inner = streams.next();
    let mut work = Correction::default();
    let interventions = [
        intervention(
            lex,
            klv,
            deals.fork(&fixed).play(pair[0]).reply_view(),
            same_inner,
            deadline,
            &mut work,
        )?,
        intervention(
            lex,
            klv,
            deals.fork(&fixed).play(pair[1]).reply_view(),
            same_inner,
            deadline,
            &mut work,
        )?,
    ];
    if interventions.iter().all(Option::is_none) {
        work.unchanged_pairs = 1;
        work.gap.observe(0.);
        return (Instant::now() < deadline).then_some(work);
    }
    let mut sum = 0.;
    for _ in 0..REFILLS {
        if Instant::now() >= deadline {
            return None;
        }
        let deal = fixed.resample_bag(streams.next());
        let mut effect = [0.; 2];
        for j in 0..2 {
            if let Some(change) = &interventions[j] {
                let child = deals.fork(&deal).play(pair[j]);
                let mut w = Work::default();
                let reference =
                    empty_pair(child.play(&change.static_reply), klv, deadline, &mut w)?[1];
                let searched =
                    empty_pair(child.play(&change.searched_reply), klv, deadline, &mut w)?[1];
                effect[j] = searched - reference;
            }
        }
        sum += effect[1] - effect[0];
    }
    work.refills = REFILLS;
    work.gap.observe(sum / REFILLS as f64);
    (Instant::now() < deadline).then_some(work)
}

pub(super) fn correction(
    lex: &Kwg,
    klv: &Klv,
    v: &View,
    pair: &[&Candidate; 2],
    seed: u64,
    limit: u64,
    deadline: Instant,
    pool: &rayon::ThreadPool,
) -> Correction {
    let deals = Deals::new(lex, v);
    let mut result = Correction::default();
    while result.gap.n < limit && Instant::now() < deadline {
        let first = result.gap.n;
        let count = (limit - first).min(pool.current_num_threads() as u64);
        let wave: Vec<_> = pool.install(|| {
            (0..count)
                .into_par_iter()
                .map(|i| {
                    rack(
                        lex,
                        klv,
                        &deals,
                        pair,
                        seed.wrapping_add(first + i),
                        deadline,
                    )
                })
                .collect()
        });
        for row in wave.into_iter().map_while(|r| r) {
            result.gap.observe(row.gap.mean());
            result.menus += row.menus;
            result.replacements += row.replacements;
            result.refills += row.refills;
            result.unchanged_pairs += row.unchanged_pairs;
        }
        if result.gap.n != first + count {
            break;
        }
    }
    result
}
