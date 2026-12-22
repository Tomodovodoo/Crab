//! Rank a fixed root field by games played with a searched policy in both seats.
//! The inner policy draws a new rack and bag from the acting seat's information.
//! Its RNG stream is independent of the deal used to settle the actual branch.
use super::{Candidate, Rng, View, searched_settlement::Deals};
use crate::{
    klv::Klv,
    movegen::{Action, Kwg},
};
mod policy;
pub mod prefix;
pub use policy::{ReplySearch, decision};
mod admission;
mod race;
mod refill;
mod trajectory;
pub use admission::nominate;
mod diagnostics;
pub use diagnostics::{ControlDiagnostics, Estimate};
use rayon::prelude::*;
use std::time::Instant;
use trajectory::{Step, Trajectory};

pub struct Contest {
    /// Index into the supplied field. Ties favor the incumbent.
    pub rank: usize,
    pub worlds: u64,
    pub common_with_incumbent: Vec<u64>,
    pub survivors: Vec<bool>,
    pub controls: Vec<ControlDiagnostics>,
    /// (Joint worlds, adjusted MP gap, paired SE) against the selected arm.
    /// These counts can exceed common_with_incumbent after it is eliminated.
    pub against_winner: Vec<(u64, f64, Option<f64>)>,
    /// Paired terminal MP relative to the first candidate, adjusted by D6.
    pub gaps: Vec<f64>,
    /// Conditional on the D6 screen. Undefined for fewer than two worlds.
    pub errors: Vec<Option<f64>>,
    pub empty: usize,
    /// First empty entries without a completed WDL proof.
    pub unresolved: usize,
}

/// One acting seat at a simulated decision, in mover-first orientation.
struct PublicDecision {
    pub view: View,
    pub seed: u64,
}

/// D6 supplies the initial field. Every completed outer ordinal
/// evaluates every surviving arm on a fresh common deal. Only a complete ordinal prefix
/// participates, so slow games cannot be overtaken by cheap terminal returns.
pub fn refine(
    lex: &Kwg,
    klv: &Klv,
    v: &View,
    field: &[Candidate],
    seed: u64,
    max_worlds: u64,
    deadline: Instant,
    pool: &rayon::ThreadPool,
) -> Contest {
    refine_with_policy(
        lex,
        klv,
        v,
        field,
        seed,
        max_worlds,
        deadline,
        pool,
        ReplySearch::Narrow,
    )
}

/// Hold the deal tape, settlement rules and racing procedure fixed while
/// changing the public CPU policy at every subsequent nonempty-bag decision.
pub fn refine_with_policy(
    lex: &Kwg,
    klv: &Klv,
    v: &View,
    field: &[Candidate],
    seed: u64,
    max_worlds: u64,
    deadline: Instant,
    pool: &rayon::ThreadPool,
    policy: ReplySearch,
) -> Contest {
    run_race(
        lex,
        klv,
        v,
        field,
        seed,
        max_worlds,
        deadline,
        pool,
        2 * pool.current_num_threads(),
        false,
        |requests, until| {
            pool.install(|| {
                requests
                    .par_iter()
                    .map(|q| decision(lex, klv, &q.view, q.seed, until, policy))
                    .collect()
            })
        },
    )
}

/// Legal afterboard proposals for one simulated decision maker. For each move
/// the pre-refill leave is the mover's rack minus the consumed physical tiles.
pub struct ReplyMenu<'a> {
    pub view: &'a View,
    pub seed: u64,
    pub moves: Vec<crate::movegen::PackedMove>,
}

/// Select one legal row per public view. Each selection depends only on its
/// own menu and seed. Other rows in a batch are independent player decisions.
/// Returning None discards all incomplete common deals.
pub fn refine_batched(
    lex: &Kwg,
    klv: &Klv,
    v: &View,
    field: &[Candidate],
    seed: u64,
    max_worlds: u64,
    deadline: Instant,
    pool: &rayon::ThreadPool,
    batch_size: usize,
    mut select: impl FnMut(&[ReplyMenu<'_>], Instant) -> Option<Vec<usize>>,
) -> Contest {
    run_race(
        lex,
        klv,
        v,
        field,
        seed,
        max_worlds,
        deadline,
        pool,
        batch_size,
        true,
        |requests, until| {
            let menus = pool.install(|| {
                requests
                    .par_iter()
                    .map(|q| {
                        if Instant::now() >= until {
                            return None;
                        }
                        let v = &q.view;
                        let bag = super::count(&v.unseen) - v.opponent_rack_size;
                        Some(ReplyMenu {
                            view: v,
                            seed: q.seed,
                            moves: crate::movegen::generate(lex, &v.board, &[v.rack], bag),
                        })
                    })
                    .collect::<Option<Vec<_>>>()
            })?;
            if Instant::now() >= until {
                return None;
            }
            let picks = select(&menus, until)?;
            assert_eq!(picks.len(), menus.len(), "one selection per legal menu");
            Some(
                menus
                    .iter()
                    .zip(picks)
                    .map(|(m, i)| {
                        let choice = &m.moves[i];
                        (choice.action, choice.score)
                    })
                    .collect(),
            )
        },
    )
}

fn run_race(
    lex: &Kwg,
    klv: &Klv,
    v: &View,
    field: &[Candidate],
    seed: u64,
    max_worlds: u64,
    deadline: Instant,
    pool: &rayon::ThreadPool,
    batch_size: usize,
    include_last: bool,
    mut choose: impl FnMut(&[PublicDecision], Instant) -> Option<Vec<(Action, i32)>>,
) -> Contest {
    assert!(!field.is_empty() && batch_size > 0);
    let mut result = Contest {
        worlds: 0,
        common_with_incumbent: vec![0; field.len()],
        survivors: vec![true; field.len()],
        controls: vec![ControlDiagnostics::default(); field.len()],
        against_winner: vec![(0, 0., None); field.len()],
        rank: 0,
        gaps: vec![0.; field.len()],
        errors: vec![None; field.len()],
        empty: 0,
        unresolved: 0,
    };
    if field.len() < 2 || Instant::now() >= deadline {
        return result;
    }
    let deals = Deals::new(lex, v);
    // The D6 screen selected these arms on its own tape. Using its winning
    // means as known expectations would feed selection error back into the
    // terminal objective. On live fields estimate the control expectation
    // with three independent low-cost deals per expensive common deal.
    let controlled = field.iter().all(|c| c.samples > 0);
    let timed = max_worlds == u64::MAX;
    let mut race = race::Race::new(field.len());
    while race.worlds < max_worlds && Instant::now() < deadline {
        let active: Vec<_> = (0..field.len()).filter(|&i| race.live[i]).collect();
        let width = (batch_size / active.len()).max(1) as u64;
        let stop = race.worlds.saturating_add(width).min(max_worlds);
        let tapes: Vec<_> = (race.worlds..stop)
            .map(|i| {
                let mut rng = Rng::new((seed ^ 0xab543c830f1791d2).wrapping_add(i));
                let deal = deals.sample(rng.next());
                let policy = rng.next();
                let extra = controlled
                    .then(|| std::array::from_fn::<_, 3, _>(|_| deals.sample(rng.next())));
                (deal, policy, extra)
            })
            .collect();
        let paths = pool.install(|| {
            (0..tapes.len() * active.len())
                .into_par_iter()
                .map(|i| {
                    if Instant::now() >= deadline {
                        return None;
                    }
                    let c = &field[active[i % active.len()]];
                    let (deal, policy, extra) = &tapes[i / active.len()];
                    let mut correction = 0.;
                    let d6 = if let Some(extra) = extra {
                        let low = deals.fork(deal).play(c).cutoff(klv, 5);
                        for other in extra {
                            if Instant::now() >= deadline {
                                return None;
                            }
                            correction += deals.fork(other).play(c).cutoff(klv, 5);
                        }
                        correction = 0.5 * (correction / 3. - low);
                        Some(low)
                    } else {
                        None
                    };
                    Some((
                        Trajectory::new(deals.fork(deal), c, klv, *policy, None),
                        correction,
                        d6,
                    ))
                })
                .collect::<Option<Vec<_>>>()
        });
        let Some(mut paths) = paths else {
            break;
        };
        'frontier: loop {
            let steps: Vec<_> = pool.install(|| {
                paths
                    .par_iter_mut()
                    .map(|(p, _, _)| p.next(klv, deadline, include_last))
                    .collect()
            });
            let mut requests = Vec::new();
            let mut slots = Vec::new();
            let mut interrupted = false;
            for (i, step) in steps.into_iter().enumerate() {
                match step {
                    Step::Query(q) => {
                        requests.push(q);
                        slots.push(i);
                    }
                    Step::Complete => (),
                    Step::Interrupted => interrupted = true,
                }
            }
            if requests.is_empty() || interrupted {
                break;
            }
            for (batch, indices) in requests.chunks(batch_size).zip(slots.chunks(batch_size)) {
                if Instant::now() >= deadline {
                    break 'frontier;
                }
                let Some(actions) = choose(batch, deadline) else {
                    break 'frontier;
                };
                assert_eq!(
                    actions.len(),
                    batch.len(),
                    "one legal action per public decision"
                );
                for (&slot, action) in indices.iter().zip(actions) {
                    paths[slot].0.play(action, klv);
                }
            }
        }
        for world in paths.chunks_exact(active.len()) {
            if world.iter().any(|(p, _, _)| p.outcome.is_none()) {
                break;
            }
            let mut row = vec![None; field.len()];
            for (&i, (p, correction, d6)) in active.iter().zip(world) {
                let end = p.outcome.unwrap();
                row[i] = Some(race::Return {
                    mp: end.mp,
                    adjusted: end.mp + correction,
                    d6: *d6,
                    empty: end.empty,
                });
            }
            race.observe(&row, timed);
        }
        if timed {
            race.prune();
            if race.live.iter().filter(|&&on| on).count() == 1 {
                break;
            }
        }
        if race.worlds < stop {
            break;
        }
    }
    result.worlds = race.worlds;
    result.empty = race.empty;
    result.unresolved = race.unresolved;
    result.rank = race.winner();
    for i in 0..field.len() {
        result.against_winner[i] = race.gap(i, result.rank);
        result.controls[i] = race.diagnostics[i].report();
        (
            result.common_with_incumbent[i],
            result.gaps[i],
            result.errors[i],
        ) = race.gap(i, 0);
    }
    result.survivors = race.live;
    result
}

/// Raw and refill-adjusted paired returns on exactly the same outer games.
/// A scalar control may inspect the ordered bag only after the action is fixed.
pub fn refill_duel(
    lex: &Kwg,
    klv: &Klv,
    v: &View,
    field: &[Candidate],
    seed: u64,
    n: u64,
    deadline: Instant,
    pool: &rayon::ThreadPool,
) -> Option<([f64; 2], [f64; 2])> {
    assert_eq!(field.len(), 2);
    assert!(n > 1);
    let deals = Deals::new(lex, v);
    let rows: Vec<_> = pool.install(|| {
        (0..n)
            .into_par_iter()
            .map(|i| {
                let mut stream = Rng::new((seed ^ 0xab543c830f1791d2).wrapping_add(i));
                let deal = deals.sample(stream.next());
                let policy = stream.next();
                let auxiliary = stream.next();
                let mut gap = [0.; 2];
                for (j, c) in field.iter().enumerate() {
                    let path = Trajectory::new(deals.fork(&deal), c, klv, policy, Some(auxiliary));
                    let values = path.controlled_return(klv, deadline)?;
                    let sign = if j == 1 { 1. } else { -1. };
                    for (sum, value) in gap.iter_mut().zip(values) {
                        *sum += sign * value;
                    }
                }
                Some(gap)
            })
            .collect::<Option<Vec<_>>>()
    })?;
    let mut stats = [super::Tally::default(); 2];
    for row in rows {
        for (t, x) in stats.iter_mut().zip(row) {
            t.observe(x);
        }
    }
    Some((stats.map(|t| t.mean()), stats.map(|t| t.standard_error())))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Seat, player::shortlist, referee::Referee};
    use std::time::Duration;

    #[test]
    #[ignore = "requires CRAB_KWG and CRAB_KLV"]
    fn legal_menu_batches_preserve_world_order_and_discard_partial_deals() {
        let load = |name| std::fs::read(std::env::var(name).unwrap()).unwrap();
        let lex = Kwg::from_bytes(&load("CRAB_KWG")).unwrap();
        let klv = Klv::from_bytes(&load("CRAB_KLV")).unwrap();
        let mut game = Referee::new(47131);
        let filter = || {
            crate::belief::history::History::new(
                crate::belief::Settings {
                    max_racks: 16,
                    ..Default::default()
                },
                72,
            )
        };
        let mut incremental = filter();
        let until = Instant::now() + Duration::from_secs(60);
        for ply in 0..8 {
            let obs = game.observation(if ply % 2 == 0 {
                Seat::First
            } else {
                Seat::Second
            });
            let v = View::of(&obs);
            let a = super::super::static_choice(&lex, &klv, &v);
            let other = || {
                if ply % 2 == 0 {
                    Seat::Second
                } else {
                    Seat::First
                }
            };
            let before = game.observation(other());
            let rewind = (v.board, before.unseen, before.bag_size);
            assert_eq!(
                game.play(a.action.try_into().unwrap(), |w| lex.contains_word(w)),
                Ok(a.score)
            );
            let last = View::of(&game.observation(other())).last.unwrap();
            assert_eq!((last.board, last.unseen, last.bag), rewind);
            if ply % 2 == 1 {
                incremental
                    .posterior(&lex, &klv, &game.observation(Seat::First), until)
                    .unwrap()
                    .unwrap();
            }
        }
        let obs = game.observation(Seat::First);
        let cached = incremental
            .posterior(&lex, &klv, &obs, until)
            .unwrap()
            .unwrap();
        let cold = filter()
            .posterior(&lex, &klv, &obs, until)
            .unwrap()
            .unwrap();
        let (mut a, mut b) = (Rng::new(47), Rng::new(47));
        for _ in 0..32 {
            assert_eq!(cached.sample(&mut a), cold.sample(&mut b));
        }
        let v = View::of(&obs);
        let field = shortlist(&lex, &klv, &v, 3);
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(3)
            .build()
            .unwrap();
        let replay = |limit, abort| {
            let mut batches = 0;
            let result = refine_batched(
                &lex,
                &klv,
                &v,
                &field,
                83,
                4,
                until,
                &pool,
                limit,
                |menus, _| {
                    assert!(!menus.is_empty() && menus.len() <= limit);
                    batches += 1;
                    if abort && batches == 2 {
                        return None;
                    }
                    Some(
                        menus
                            .iter()
                            .map(|m| {
                                // Score all generated rows from this seat's own observations.
                                let equity = |i: usize| {
                                    let row = &m.moves[i];
                                    let kept =
                                        std::array::from_fn(|j| m.view.rack[j] - row.consumed[j]);
                                    row.score as f32 + klv.leave_value(&kept)
                                };
                                (0..m.moves.len())
                                    .max_by(|&i, &j| {
                                        equity(i)
                                            .total_cmp(&equity(j))
                                            .then_with(|| m.moves[j].action.cmp(&m.moves[i].action))
                                    })
                                    .unwrap()
                            })
                            .collect(),
                    )
                },
            );
            (result, batches)
        };
        let (one, n1) = replay(1, false);
        let (many, n2) = replay(9, false);
        assert!(n2 < n1 && one.worlds == 4 && many.worlds == 4);
        assert_eq!(
            (one.gaps, one.errors, one.unresolved),
            (many.gaps, many.errors, many.unresolved)
        );
        let (interrupted, _) = replay(1, true);
        assert_eq!((interrupted.rank, interrupted.worlds), (0, 0));

        let price = |subtract| {
            prefix::compare(
                &lex,
                &klv,
                &v,
                &field,
                None,
                83,
                4,
                until,
                &pool,
                ReplySearch::Static,
                ReplySearch::Static,
                subtract,
            )
        };
        let raw = price(None);
        let scalar = refine_with_policy(
            &lex,
            &klv,
            &v,
            &field,
            83,
            4,
            until,
            &pool,
            ReplySearch::Static,
        );
        assert_eq!(raw.worlds, 4);
        for (i, m) in raw.gaps.iter().enumerate() {
            assert_eq!(m[2], scalar.gaps[i]);
        }
        let identical = price(Some(ReplySearch::Static));
        assert_eq!(identical.gaps, vec![[0.; 3]; field.len()]);

        // Exchanging different physical letters of the same size must give
        // the responder identical observations, including the last move.
        let bag = super::super::count(&v.unseen) - v.opponent_rack_size;
        let exchanges: Vec<_> = crate::movegen::generate(&lex, &v.board, &[v.rack], bag)
            .into_iter()
            .filter(|row| matches!(row.action, Action::Exchange(tiles) if tiles.iter().sum::<u8>() == 1))
            .take(2)
            .map(|row| Candidate { action: row.action, score: row.score, prior: 0., samples: 0, mean: 0. })
            .collect();
        assert_eq!(exchanges.len(), 2);
        let mut batches = 0;
        let _ = refine_batched(
            &lex,
            &klv,
            &v,
            &exchanges,
            42,
            1,
            until,
            &pool,
            2,
            |menus, _| {
                batches += 1;
                assert_eq!(menus.len(), 2);
                let [a, b] = [menus[0].view, menus[1].view];
                assert_eq!(
                    (a.rack, a.unseen, a.scores, a.board),
                    (b.rack, b.unseen, b.scores, b.board)
                );
                for m in menus {
                    let last = m.view.last.as_ref().unwrap();
                    assert_eq!(last.seen, crate::belief::Seen::Exchange(1));
                    assert_eq!(
                        (last.board, last.unseen, last.bag),
                        (v.board, m.view.unseen, bag)
                    );
                }
                None
            },
        );
        assert_eq!(batches, 1);
    }
}
