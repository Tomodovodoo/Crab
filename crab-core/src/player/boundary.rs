//! Correct a completed D6 race at bags 8–14. The inexpensive level plays
//! through settlement. The expensive level enumerates the final public draws
//! before depletion and solves WDL after both racks become public.
//! Independent common deals confirm one nominated challenger.
mod response;
mod settlement;
use settlement::empty_pair;

use super::{
    Candidate, Choice, Rng, Tally, View,
    searched_settlement::{Deals, Fork},
};
use crate::{klv::Klv, movegen::Kwg};
use rayon::prelude::*;
use std::time::{Duration, Instant};

#[derive(Default)]
pub struct Decision {
    pub rank: usize,
    pub nominee: usize,
    pub shortlisted: Vec<usize>,
    pub worlds: [u64; 4],
    pub elapsed: [Duration; 4],
    /// Native gap, change from playing to settlement, change from WDL play.
    pub contributions: [f64; 3],
    pub residual_se: Option<f64>,
    pub native_se: Option<f64>,
    pub native_confirmation: u64,
    pub native_elapsed: Duration,
    pub native_only_rank: usize,
    pub depletion_only_rank: usize,
    pub response_gap: Option<f64>,
    pub response_se: Option<f64>,
    pub response_racks: u64,
    pub response_menus: u64,
    pub response_changes: u64,
    pub response_refills: u64,
    pub response_zero_pairs: u64,
    pub response_time: Duration,
    pub raw_se: Option<f64>,
    pub empty_entries: u64,
    pub first_proved: u64,
    pub nodes: u64,
    pub last_draw_decisions: u64,
    pub last_draw_changes: u64,
    pub inner_games: u64,
}

#[derive(Default)]
struct Work {
    entries: u64,
    first_proved: u64,
    nodes: u64,
    last_draw_decisions: u64,
    last_draw_changes: u64,
    inner_games: u64,
}

/// Price a forced action through the final public draws and bounded empty-bag play.
/// Returns settled root MP, empty positions entered and first-entry WDL proofs.
/// An interrupted continuation has no value.
pub fn depletion_value(child: Fork<'_>, klv: &Klv, deadline: Instant) -> Option<(f64, u64, u64)> {
    let mut work = Work::default();
    let [_, mp] = empty_pair(child, klv, deadline, &mut work)?;
    Some((mp, work.entries, work.first_proved))
}

struct Prices {
    residual: Vec<Tally>,
    high: Vec<Tally>,
    work: Work,
    elapsed: Duration,
}

#[derive(Clone, Copy)]
enum Level {
    Native,
    GreedySettlement,
    SearchedSettlement,
}

fn price(
    klv: &Klv,
    deals: &Deals<'_>,
    field: &[&Candidate],
    level: Level,
    seed: u64,
    limit: u64,
    deadline: Instant,
    pool: &rayon::ThreadPool,
) -> Prices {
    let start = Instant::now();
    let mut result = Prices {
        residual: vec![Tally::default(); field.len()],
        high: vec![Tally::default(); field.len()],
        work: Work::default(),
        elapsed: Duration::ZERO,
    };
    let lanes = pool.current_num_threads();
    let mut ordinal = 0;
    while ordinal < limit && Instant::now() < deadline {
        let count = (limit - ordinal).min(lanes as u64) as usize;
        let batch: Vec<_> = pool.install(|| {
            (0..count)
                .into_par_iter()
                .map(|i| {
                    let deal = deals.sample(seed.wrapping_add(ordinal + i as u64));
                    let root = deals.fork(&deal);
                    let mut work = Work::default();
                    let values = field
                        .iter()
                        .map(|c| {
                            let child = root.play(c);
                            match level {
                                Level::Native => {
                                    if Instant::now() >= deadline {
                                        return None;
                                    }
                                    Some([0., child.cutoff(klv, 5)])
                                }
                                Level::GreedySettlement => child.greedy_pair(klv, deadline),
                                Level::SearchedSettlement => {
                                    empty_pair(child, klv, deadline, &mut work)
                                }
                            }
                        })
                        .collect::<Option<Vec<_>>>()?;
                    (Instant::now() < deadline).then_some((values, work))
                })
                .collect()
        });
        // Keep a complete ordered prefix of physical deals, regardless of
        // which worker returned first or which sibling was most expensive.
        for (values, work) in batch.into_iter().map_while(|v| v) {
            let [base_low, base_high] = values[0];
            for (i, [low, high]) in values.into_iter().enumerate() {
                let gap = high - base_high;
                result.high[i].observe(gap);
                result.residual[i].observe(gap - (low - base_low));
            }
            result.work.entries += work.entries;
            result.work.first_proved += work.first_proved;
            result.work.nodes += work.nodes;
            result.work.last_draw_decisions += work.last_draw_decisions;
            result.work.last_draw_changes += work.last_draw_changes;
            result.work.inner_games += work.inner_games;
        }
        ordinal += count as u64;
        if result.high[0].n != ordinal {
            break;
        }
    }
    result.elapsed = start.elapsed();
    result
}

pub fn refine(
    lex: &Kwg,
    klv: &Klv,
    view: &View,
    native: &Choice,
    seed: u64,
    limit: u64,
    until: Instant,
    pool: &rayon::ThreadPool,
) -> Decision {
    let mut decision = Decision::default();
    let roots = &native.candidates[..native.candidates.len().min(12)];
    let start = Instant::now();
    if roots.len() < 2 || native.rounds == 0 || start >= until {
        return decision;
    }
    let budget = until.saturating_duration_since(start);
    let end = |fraction| {
        if limit == u64::MAX {
            start + budget.mul_f64(fraction)
        } else {
            until
        }
    };
    let mut seeds = Rng::new(seed ^ 0x2186e6cf48abd9);
    let deals = Deals::new(lex, view);
    let field: Vec<_> = roots.iter().collect();
    let low = price(
        klv,
        &deals,
        &field,
        Level::GreedySettlement,
        seeds.next(),
        limit.saturating_mul(2).min(256),
        end(0.10),
        pool,
    );
    decision.worlds[0] = low.high[0].n;
    decision.elapsed[0] = low.elapsed;
    if decision.worlds[0] < 4 {
        return decision;
    }
    let coarse = |i: usize| low.high[i].mean();
    let mut order: Vec<_> = (1..roots.len()).collect();
    order.sort_by(|&a, &b| coarse(b).total_cmp(&coarse(a)));
    let mut ranks = vec![0, 1];
    for i in order.into_iter().take(2) {
        if !ranks.contains(&i) {
            ranks.push(i);
        }
    }
    let pilot_field: Vec<_> = ranks.iter().map(|&i| &roots[i]).collect();
    let pilot = price(
        klv,
        &deals,
        &pilot_field,
        Level::SearchedSettlement,
        seeds.next(),
        (limit / 2).clamp(4, 32),
        end(0.20),
        pool,
    );
    decision.worlds[1] = pilot.high[0].n;
    decision.elapsed[1] = pilot.elapsed;
    decision.shortlisted = ranks.clone();
    if decision.worlds[1] < 4 {
        return decision;
    }
    let score = |j: usize| coarse(ranks[j]) + pilot.residual[j].mean();
    let picked = (1..ranks.len())
        .max_by(|&a, &b| score(a).total_cmp(&score(b)))
        .unwrap();
    let i = ranks[picked];
    decision.nominee = i;
    let pair = [&roots[0], &roots[i]];
    // The pair is locked before its three independent confirmation tapes.
    // The original race used its observations to select and sometimes prune
    // these actions. Reusing those sample means would bias the comparison.
    let anchor = price(
        klv,
        &deals,
        &pair,
        Level::Native,
        seeds.next(),
        limit.saturating_mul(32),
        end(0.30),
        pool,
    );
    decision.native_confirmation = anchor.high[0].n;
    decision.native_elapsed = anchor.elapsed;
    if decision.native_confirmation < 8 {
        return decision;
    }
    let native_se = anchor.high[1].standard_error();
    decision.native_se = Some(native_se);
    if anchor.high[1].mean() > native_se {
        decision.native_only_rank = i;
    }
    let confirm = price(
        klv,
        &deals,
        &pair,
        Level::GreedySettlement,
        seeds.next(),
        limit.saturating_mul(8),
        end(0.40),
        pool,
    );
    decision.worlds[2] = confirm.high[0].n;
    decision.elapsed[2] = confirm.elapsed;
    if decision.worlds[2] < 8 {
        return decision;
    }
    let fine = price(
        klv,
        &deals,
        &pair,
        Level::SearchedSettlement,
        seeds.next(),
        limit,
        end(0.55),
        pool,
    );
    decision.worlds[3] = fine.high[0].n;
    decision.elapsed[3] = fine.elapsed;
    decision.empty_entries = fine.work.entries;
    decision.first_proved = fine.work.first_proved;
    decision.nodes = fine.work.nodes;
    decision.last_draw_decisions = fine.work.last_draw_decisions;
    decision.last_draw_changes = fine.work.last_draw_changes;
    decision.inner_games = fine.work.inner_games;
    if decision.worlds[3] < 8 {
        return decision;
    }
    decision.contributions = [
        anchor.high[1].mean(),
        confirm.residual[1].mean(),
        fine.residual[1].mean(),
    ];
    let se = confirm.residual[1]
        .standard_error()
        .hypot(fine.residual[1].standard_error());
    decision.residual_se = Some(se);
    decision.raw_se = Some(fine.high[1].standard_error());
    // Independent confirmation protects the native move from a lucky scout.
    // This empirical switch rule is not a sequential confidence certificate.
    let base = decision.contributions.iter().sum::<f64>();
    let base_se = native_se.hypot(se);
    if base > base_se {
        decision.depletion_only_rank = i;
    }
    let begin = Instant::now();
    let response =
        response::correction(lex, klv, view, &pair, seeds.next(), limit / 2, until, pool);
    decision.response_time = begin.elapsed();
    decision.response_racks = response.gap.n;
    decision.response_menus = response.menus;
    decision.response_changes = response.replacements;
    decision.response_refills = response.refills;
    decision.response_zero_pairs = response.unchanged_pairs;
    if response.gap.n >= 8 {
        let effect = response.gap.mean();
        let error = response.gap.standard_error();
        decision.response_gap = Some(effect);
        decision.response_se = Some(error);
        if base + effect > base_se.hypot(error) {
            decision.rank = i;
        }
    }
    decision
}

/// All gaps use challenger minus incumbent, in match points per deal.
pub struct Witness {
    /// D6, greedy terminal, and public depletion policy.
    pub means: [f64; 3],
    pub standard_errors: [f64; 3],
    pub residual_errors: [f64; 2],
    /// Empty entries, first proofs, public last-draw menus, changes and inner games.
    pub settlement_work: [u64; 5],
    /// Mean correction from replacing the first response, and its across-rack SE.
    pub response: [f64; 2],
    /// Independent racks, public menus, changes, priced refills and exact zero pairs.
    pub response_work: [u64; 5],
}

/// Price two forced root actions on the same deals. Cross-check the D6 and
/// the unconstrained greedy terminal arms against their independent entry points.
pub fn witness(
    lex: &Kwg,
    klv: &Klv,
    view: &View,
    field: &[Candidate],
    seed: u64,
    count: u64,
    pool: &rayon::ThreadPool,
) -> Option<Witness> {
    assert_eq!(field.len(), 2);
    let deals = Deals::new(lex, view);
    let until = Instant::now() + Duration::from_secs(3600);
    let rows: Vec<_> = pool.install(|| {
        (0..count)
            .into_par_iter()
            .map(|i| {
                let physical = deals.sample(seed.wrapping_add(i));
                let root = deals.fork(&physical);
                let mut work = Work::default();
                let mut values = [[0.; 3]; 2];
                for (j, c) in field.iter().enumerate() {
                    let native = root.play(c).cutoff(klv, 5);
                    let [d6, greedy] = root.play(c).greedy_pair(klv, until)?;
                    let [reference, searched] = empty_pair(root.play(c), klv, until, &mut work)?;
                    assert_eq!(d6, native, "native D6 mismatch");
                    assert_eq!(greedy, reference, "greedy settlement mismatch");
                    values[j] = [native, greedy, searched];
                }
                Some((values, work))
            })
            .collect()
    });
    let mut gaps = [Tally::default(); 3];
    let mut residuals = [Tally::default(); 2];
    let mut counts = [0; 5];
    for row in rows {
        let ([a, b], w) = row?;
        let diff: [f64; 3] = std::array::from_fn(|k| b[k] - a[k]);
        for (t, v) in gaps.iter_mut().zip(diff) {
            t.observe(v);
        }
        for k in 0..2 {
            residuals[k].observe(diff[k + 1] - diff[k]);
        }
        for (n, v) in counts.iter_mut().zip([
            w.entries,
            w.first_proved,
            w.last_draw_decisions,
            w.last_draw_changes,
            w.inner_games,
        ]) {
            *n += v;
        }
    }
    let r = response::correction(
        lex,
        klv,
        view,
        &[&field[0], &field[1]],
        seed ^ 0xf70e9924cf3,
        count.div_ceil(8),
        until,
        pool,
    );
    Some(Witness {
        means: gaps.map(|t| t.mean()),
        standard_errors: gaps.map(|t| t.standard_error()),
        residual_errors: residuals.map(|t| t.standard_error()),
        settlement_work: counts,
        response: [r.gap.mean(), r.gap.standard_error()],
        response_work: [
            r.gap.n,
            r.menus,
            r.replacements,
            r.refills,
            r.unchanged_pairs,
        ],
    })
}
