//! Offline value of knowing the responding rack at one recorded decision.
use super::{Kwg, midgame_duel::forced_field};
use anyhow::{Result, ensure};
use crab_core::{
    Observation, Rack,
    klv::Klv,
    player::{View, searched_settlement::Deals},
    referee::{Draw, Public},
};
use rayon::prelude::*;
use std::{
    collections::BTreeMap,
    time::{Duration, Instant},
};

/// A diagnostic intervention at the root only. Both arms share the phase
/// policy, turn grant and seed. Alternate their order across physical seeds.
pub(super) fn oracle(
    kwg: &Kwg,
    klv: &Klv,
    obs: &Observation<'_, Public, Vec<Draw>>,
    truth: crab_core::Rack,
    ms: u64,
    threads: usize,
    seed: u64,
) -> Result<()> {
    use crab_core::player::{cutoff, depletion, one_tile};
    ensure!(ms > 0 && (1..=12).contains(&threads) && obs.bag_size > 0);
    let view = View::of(obs);
    let workers = rayon::ThreadPoolBuilder::new()
        .num_threads(threads)
        .build()?;
    let mut results = Vec::new();
    for oracle in [seed % 2 == 0, seed % 2 != 0] {
        let start = Instant::now();
        let until = start + Duration::from_millis(ms);
        let (action, score, details) = if obs.bag_size == 1 {
            let d = if oracle {
                one_tile::choose_conditioned(kwg, klv, &view, until, threads, truth)
            } else {
                one_tile::choose_parallel(kwg, klv, &view, until, threads, true)
            };
            (
                d.action,
                d.score,
                serde_json::json!({"worlds":d.worlds,"finalists":d.candidates.len(),
                "solved":d.solved_leaves,"states":d.postdraw_states,"ordering_proved":d.ordering_proved}),
            )
        } else {
            let peg = obs.bag_size <= 7;
            let first = if peg {
                start + (until - start) / 2
            } else {
                until
            };
            let deals = oracle.then(|| Deals::conditioned(kwg, &view, truth));
            let (c, _) = cutoff::search_deep_traced_with_deals(
                kwg,
                klv,
                &view,
                seed,
                first,
                u64::MAX,
                &workers,
                None,
                deals.as_ref(),
            );
            let rounds = c.rounds;
            if peg {
                let d = depletion::refine_conditioned(
                    kwg,
                    klv,
                    &view,
                    c,
                    seed,
                    until,
                    threads,
                    6,
                    false,
                    oracle.then_some(truth),
                );
                (
                    d.action,
                    d.score,
                    serde_json::json!({"rounds":rounds,"peg_pairs":d.total_pairs,
                    "solves":d.solves,"proofs":d.proofs,"rank":d.selected_rank,"bounds":d.bounds}),
                )
            } else {
                (c.action, c.score, serde_json::json!({"rounds":rounds}))
            }
        };
        results.push(
            serde_json::json!({"oracle":oracle,"action":super::crab::render_row(action,score,""),
            "elapsed_us":start.elapsed().as_micros(),"detail":details}),
        );
    }
    println!(
        "{}",
        serde_json::json!({"bag":obs.bag_size,"ms":ms,"threads":threads,"seed":seed,"arms":results})
    );
    Ok(())
}

/// All distinct orders of a known last bag have the same physical
/// multiplicity (the product of the factorials of its tile counts).
fn orders(stock: &mut Rack, left: usize, prefix: &mut Vec<u8>, visit: &mut impl FnMut(&[u8])) {
    if left == 0 {
        visit(prefix);
        return;
    }
    for t in 0..27 {
        if stock[t] == 0 {
            continue;
        }
        stock[t] -= 1;
        prefix.push(t as u8);
        orders(stock, left - 1, prefix, visit);
        prefix.pop();
        stock[t] += 1;
    }
}

fn refill_classes(mut stock: Rack, size: usize, drawn: usize) -> BTreeMap<Vec<u8>, usize> {
    let split = size.saturating_sub(drawn);
    let mut classes = BTreeMap::new();
    orders(&mut stock, size, &mut Vec::new(), &mut |order| {
        let mut key = order.to_vec();
        key[split..].sort_unstable();
        *classes.entry(key).or_insert(0) += 1;
    });
    classes
}

/// The only unknown chance event is the order of the bag. Group permutations
/// giving the same unordered first refill and the same ordered suffix per arm.
pub(super) fn order_grade(
    kwg: &Kwg,
    klv: &Klv,
    obs: &Observation<'_, Public, Vec<Draw>>,
    rack: Rack,
    threads: usize,
    nodes: u64,
    actions: [&String; 2],
) -> Result<()> {
    ensure!((1..=6).contains(&obs.bag_size) && nodes > 0 && (1..=12).contains(&threads));
    let view = View::of(obs);
    let field = forced_field(kwg, obs, &view, actions)?;
    let deals = Deals::new(kwg, &view);
    let workers = rayon::ThreadPoolBuilder::new()
        .num_threads(threads)
        .build()?;
    let mut arms = Vec::new();
    for c in field {
        let drawn: usize = c.action.consumed().iter().map(|&n| usize::from(n)).sum();
        let stock = std::array::from_fn(|t| view.unseen[t] - rack[t]);
        let classes = refill_classes(stock, obs.bag_size, drawn);
        let worlds: usize = classes.values().sum();
        let count = classes.len();
        let rows = workers.install(|| {
            classes
                .into_par_iter()
                .map(|(order, mass)| -> Result<_> {
                    let deal = deals
                        .no_exchange_order(&order)
                        .expect("enumerated physical draw");
                    ensure!(deal.responder == rack);
                    let (mp, proof) = deals
                        .fork(&deal)
                        .play(&c)
                        .searched_prefix(16)
                        .wide_match_grade(klv, nodes)
                        .map_err(anyhow::Error::msg)?;
                    Ok((mass, (2. * mp) as usize, proof == Some(false)))
                })
                .collect::<Result<Vec<_>>>()
        })?;
        let mut score = 0;
        let mut lower = 0;
        let mut unresolved = 0;
        for (mass, half_points, open) in rows {
            score += mass * half_points;
            if open {
                unresolved += mass;
            } else {
                lower += mass * half_points;
            }
        }
        arms.push(serde_json::json!({"orders":worlds,"classes":count,"half_points":score,
          "bounds":[lower,lower+2*unresolved],"denominator":2*worlds,"unresolved_orders":unresolved}));
    }
    println!(
        "{}",
        serde_json::json!({"actions":actions,"nodes":nodes,"arms":arms})
    );
    Ok(())
}
