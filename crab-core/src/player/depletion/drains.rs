//! Match-point bounds for a draining challenger and an incumbent that leaves at most one tile.
use super::{Candidate, Choice, Rng, View, count, endgame};
use crate::{
    belief::late::RackWeights,
    klv::Klv,
    movegen::{Action, Kwg},
};
use std::time::{Duration, Instant};

pub struct DrainComparison {
    /// Rank in the original shallow field. A change from the nominee needs a strict proof.
    pub selected_rank: usize,
    pub rival_rank: usize,
    /// Each physical refill is worth two units for a win and one for a tie.
    pub denominator: i64,
    pub bounds: [[i64; 2]; 2],
    pub settled_classes: usize,
    pub nodes: u64,
}

/// Compare the shallow winner with its highest-ranked draining rival.
/// A partial solve may still prove the order if the intervals are disjoint.
pub fn compare_draining_finalists(
    lex: &Kwg,
    klv: &Klv,
    v: &View,
    screen: &Choice,
    limit: usize,
    pool: &rayon::ThreadPool,
    deadline: Instant,
) -> Option<DrainComparison> {
    compare_with_incumbent(lex, klv, v, screen, limit, 0, pool, deadline)
}

fn draining_rival(v: &View, screen: &Choice, limit: usize, protected: usize) -> Option<usize> {
    let bag = count(&v.unseen).checked_sub(v.opponent_rack_size)?;
    if !(2..=7).contains(&bag) || screen.rounds == 0 {
        return None;
    }
    let nominee = screen.candidates.get(protected)?;
    let Action::Place(slots) = nominee.action else {
        return None;
    };
    let places = slots.iter().take_while(|&&slot| slot != 0).count();
    if places + 1 < bag || (places < bag && v.scoreless == 5 && nominee.score == 0) {
        return None;
    }
    screen
        .candidates
        .iter()
        .take(limit)
        .enumerate()
        .find_map(|(rank, c)| {
            (rank != protected && matches!(c.action, Action::Place(s) if s[bag - 1] != 0))
                .then_some(rank)
        })
}

/// Reserve a quarter of the remaining time (at most two seconds) for the
/// native PEG policy to nominate a move. Compare its strongest draining
/// challenger only when a rigorous comparison was already feasible at entry.
pub fn compare_peg_nominee(
    lex: &Kwg,
    klv: &Klv,
    v: &View,
    screen: &Choice,
    limit: usize,
    seed: u64,
    pool: &rayon::ThreadPool,
    search_replies: bool,
    deadline: Instant,
) -> Option<(super::Decision, Option<DrainComparison>)> {
    draining_rival(v, screen, limit, 0)?;
    let now = Instant::now();
    if now >= deadline {
        return None;
    }
    let pilot_end = now + ((deadline - now) / 4).min(Duration::from_secs(2));
    let nominee = super::refine_replies(
        lex,
        klv,
        v,
        &RackWeights::uniform(v),
        screen.clone(),
        seed,
        pilot_end,
        pool.current_num_threads(),
        limit,
        search_replies,
    );
    let proof = compare_with_incumbent(
        lex,
        klv,
        v,
        screen,
        limit,
        nominee.selected_rank,
        pool,
        deadline,
    );
    Some((nominee, proof))
}

fn compare_with_incumbent(
    lex: &Kwg,
    klv: &Klv,
    v: &View,
    screen: &Choice,
    limit: usize,
    protected: usize,
    pool: &rayon::ThreadPool,
    deadline: Instant,
) -> Option<DrainComparison> {
    let rival_rank = draining_rival(v, screen, limit, protected)?;
    if Instant::now() >= deadline {
        return None;
    }
    let incumbent = &screen.candidates[protected];
    let rival = &screen.candidates[rival_rank];
    let (denominator, bounds, settled_classes, nodes) =
        compare(lex, klv, v, [incumbent, rival], pool, deadline);
    Some(DrainComparison {
        selected_rank: if bounds[1][0] > bounds[0][1] {
            rival_rank
        } else {
            protected
        },
        rival_rank,
        denominator,
        bounds,
        settled_classes,
        nodes,
    })
}

/// Compare both moves on the same physical bags. If the incumbent leaves one tile,
/// each opposing rack uses one public reply across all its possible last tiles.
fn compare(
    lex: &Kwg,
    klv: &Klv,
    v: &View,
    arms: [&Candidate; 2],
    pool: &rayon::ThreadPool,
    deadline: Instant,
) -> (i64, [[i64; 2]; 2], usize, u64) {
    use rayon::prelude::*;
    use std::sync::atomic::{AtomicI64, Ordering::Relaxed};
    let start = Instant::now();
    let guard = (deadline.saturating_duration_since(start) / 4)
        .clamp(Duration::from_millis(8), Duration::from_millis(150));
    let deadline = deadline.checked_sub(guard).unwrap_or(start);
    let cancel = std::sync::atomic::AtomicBool::new(false);
    let bag = count(&v.unseen) - v.opponent_rack_size;
    let mut bags = super::parallel::draining_deals(v);
    let mut rng = Rng::new(7173);
    for i in (1..bags.len()).rev() {
        let j = rng.below(i + 1);
        bags.swap(i, j);
    }
    bags.sort_by_key(|d| std::cmp::Reverse(d.2));
    let leaves_one = count(&arms[0].action.consumed()) + 1 == bag;
    let last_tiles = if leaves_one { bag as i64 } else { 1 };
    let den = 2 * last_tiles * bags.iter().map(|d| d.2).sum::<i64>();
    let totals = std::array::from_fn::<_, 2, _>(|_| [AtomicI64::new(0), AtomicI64::new(den)]);
    let bounds = || {
        std::array::from_fn::<_, 2, _>(|j| {
            std::array::from_fn::<_, 2, _>(|k| totals[j][k].load(Relaxed))
        })
    };
    // The board, kept rack and scoreboard are identical across refills of a move.
    let after = arms.map(|c| {
        let Action::Place(slots) = c.action else {
            unreachable!()
        };
        let used = c.action.consumed();
        debug_assert!(count(&used) + 1 >= bag);
        let keep = std::array::from_fn(|t| v.rack[t] - used[t]);
        View {
            board: crate::lanes::apply_place(&v.board, &slots),
            rack: [0; 27],
            unseen: keep,
            opponent_rack_size: count(&keep) + bag.min(count(&used)),
            scores: [v.scores[1], v.scores[0] + c.score],
            scoreless: if c.score == 0 { v.scoreless + 1 } else { 0 },
            last: None,
        }
    });
    let jobs = 2 * bags.len();
    let lanes = pool.current_num_threads().min(jobs);
    if Instant::now() >= deadline {
        return (den, bounds(), 0, 0);
    }
    let (proved, nodes) = pool.install(|| {
        (0..lanes)
            .into_par_iter()
            .map(|id| {
                let mut search = endgame::Search::new(lex, deadline);
                search.cancel_on(&cancel);
                let mut boards = [search.root(after[0].board), search.root(after[1].board)];
                let mut views = after.clone();
                // Rotate deal-to-worker assignment between the two arms so even
                // counts of workers still see both kinds of settlement.
                let mut todo: Vec<_> = (0..jobs)
                    .filter(|&j| (j / 2 + j % 2) % lanes == id)
                    .map(|j| (j, 0i32))
                    .collect();
                let mut defenses = std::collections::HashMap::new();
                let mut done = 0;
                let mut nodes = 0u64;
                for (round, cap) in [128, 512, 2048, 8192, 32768, 131072, 524288, 2097152]
                    .into_iter()
                    .enumerate()
                {
                    todo.sort_by_key(|&(j, h)| {
                        let arm = j % 2;
                        let weight = bags[j / 2].2;
                        // The incumbent's losses and the rival's wins supply the
                        // endpoints of a certificate for a switch.
                        (
                            std::cmp::Reverse(weight),
                            std::cmp::Reverse(if arm == 0 { -h } else { h }),
                        )
                    });
                    todo.retain_mut(|(index, h)| {
                        let arm = *index % 2;
                        let (draw, held, mass) = &bags[*index / 2];
                        let b = bounds();
                        let now = Instant::now();
                        if now >= deadline || b[1][0] > b[0][1] || b[1][1] <= b[0][0] {
                            return true;
                        }
                        let slice = Duration::from_micros(1500 * (1u64 << (2 * round)));
                        let slice_end = deadline.min(now + slice);
                        search.set_deadline(slice_end);
                        let child = &mut views[arm];
                        child.rack = *held;
                        child.unseen = after[arm].unseen;
                        for &tile in draw {
                            child.unseen[usize::from(tile)] += 1;
                        }
                        if arm == 0 && leaves_one {
                            let (defense, upper) = defenses.entry(*index).or_insert_with(|| {
                                (super::last_refill::Defense::new(12), 2 * last_tiles)
                            });
                            let (new_upper, work) = defense.tighten(
                                lex,
                                klv,
                                child,
                                draw,
                                &mut search,
                                cap,
                                (1usize << round).min(12),
                                slice_end,
                                *upper,
                            );
                            nodes += work;
                            totals[0][1].fetch_sub(mass * (*upper - new_upper), Relaxed);
                            *upper = new_upper;
                            let b = bounds();
                            if b[1][0] > b[0][1] || b[1][1] <= b[0][0] {
                                cancel.store(true, Relaxed);
                            }
                            done += usize::from(new_upper == 0);
                            return new_upper > 0;
                        }
                        let (out, estimate, n) = if child.scoreless == 6 {
                            let m = child.scores[0]
                                - child.scores[1]
                                - crate::player::points(&child.rack)
                                + crate::player::points(&child.unseen);
                            (Some(m.cmp(&0)), m, 0)
                        } else if round == 0 {
                            let r = search.postdraw_on(
                                &mut boards[arm],
                                child,
                                cap,
                                false,
                                lex.cached_word_map(),
                            );
                            (r.outcome, r.spread_estimate, r.nodes)
                        } else {
                            let r = search.prove_on(&mut boards[arm], child, cap);
                            (r.outcome, r.spread_estimate, r.nodes)
                        };
                        *h = -estimate;
                        nodes += n;
                        if let Some(w) = out {
                            let v = 1 + w.reverse() as i64;
                            totals[arm][0].fetch_add(mass * last_tiles * v, Relaxed);
                            totals[arm][1].fetch_sub(mass * last_tiles * (2 - v), Relaxed);
                            let now = bounds();
                            if now[1][0] > now[0][1] || now[1][1] <= now[0][0] {
                                cancel.store(true, Relaxed);
                            }
                            done += 1;
                            false
                        } else {
                            true
                        }
                    });
                    let b = bounds();
                    if todo.is_empty()
                        || Instant::now() >= deadline
                        || b[1][0] > b[0][1]
                        || b[1][1] <= b[0][0]
                    {
                        break;
                    }
                }
                (done, nodes)
            })
            .reduce(|| (0, 0), |(a, b), (c, d)| (a + c, b + d))
    });
    (den, bounds(), proved, nodes)
}
