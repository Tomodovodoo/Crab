//! One-tile search over every last tile, each weighed by the opponent rack
//! it leaves (`RackWeights`; the physical count when uniform). Values are for a
//! bounded root shortlist and a deterministic static policy until the last
//! draw. After the draw, both racks are deducible and negamax is applicable.
use super::{Config, Rng, State, View, count, endgame, evaluate, points, shortlist};
use crate::{
    Rack,
    belief::late::RackWeights,
    klv::Klv,
    movegen::{Action, Kwg},
};
use std::{collections::HashMap, time::Instant};

#[derive(Debug)]
pub struct Decision {
    pub action: Action,
    pub score: i32,
    /// None when the deadline prevented even one full-mass evaluation.
    pub expected_spread: Option<f64>,
    pub match_points: Option<f64>,
    /// Weighted utilities for each fully evaluated root action.
    pub candidates: Vec<ActionValue>,
    pub worlds: usize,
    /// Physical last tiles behind the worlds.
    pub mass: usize,
    pub screened: usize,
    pub searched_leaves: usize,
    pub solved_leaves: usize,
    pub postdraw_states: usize,
    /// Drop-in WDL proofs at a single scoreboard offset.
    pub outcome_proofs: usize,
    /// The selected action's lower bound, over the draws as weighed, meets
    /// every rival's upper bound among the retained plans under the fixed
    /// pre-draw policy.
    pub ordering_proved: bool,
    /// Time from entering search to the first observed finalist-order certificate.
    pub certificate_elapsed: Option<std::time::Duration>,
    /// Microseconds from the start of the search to the end of: shortlist
    /// generation, plan construction, ranking, negamax, and final selection.
    pub phases_us: [u64; 5],
    /// Post-draw negamax jobs: how many finished after their own `until`,
    /// the largest such overshoot, and the job's start delay past `until`.
    pub late_jobs: usize,
    pub max_job_overshoot_us: u64,
    pub max_job_start_after_until_us: u64,
    /// Microseconds from the search start to the end of the last negamax
    /// batch, before worker threads (and their solver caches) are torn down.
    pub batches_done_us: u64,
}

#[derive(Debug)]
pub struct ActionValue {
    pub action: Action,
    pub expected_spread: f64,
    pub match_points: f64,
}

pub(super) fn deals(unseen: Rack) -> impl Iterator<Item = (u8, u8, Rack)> {
    unseen
        .into_iter()
        .enumerate()
        .filter(|&(_, n)| n > 0)
        .map(move |(tile, n)| {
            let mut opponent = unseen;
            opponent[tile] -= 1;
            (tile as u8, n, opponent)
        })
}

// All still-hidden continuations here have the same board (only passes
// preserve the bag). This fixed policy uses just that board and its own rack.
fn hidden_reply(kwg: &Kwg, klv: &Klv, board: &[u8; 225], rack: Rack) -> (Action, i32) {
    let mut best = (Action::Pass, 0, f32::NEG_INFINITY);
    evaluate(kwg, klv, board, &rack, 1, None, |a, s, e| {
        if e > best.2 || (e == best.2 && a < best.0) {
            best = (a, s, e);
        }
    });
    (best.0, best.1)
}

/// The opponent's `n` best static-equity replies (placements and exchanges).
fn hidden_replies(kwg: &Kwg, klv: &Klv, board: &[u8; 225], rack: Rack, n: usize) -> Vec<(Action, i32)> {
    let mut all = Vec::new();
    evaluate(kwg, klv, board, &rack, 1, None, |a, s, e| all.push((e, a, s)));
    all.sort_by(|x, y| y.0.total_cmp(&x.0).then_with(|| x.1.cmp(&y.1)));
    all.into_iter().take(n).map(|(_, a, s)| (a, s)).collect()
}

/// Play `next` and then the static hidden-reply policy until the game ends
/// or the bag empties. None when the deadline passes first.
#[allow(clippy::too_many_arguments)]
fn settle<'k>(
    mut state: State<'k>,
    mut next: (Action, i32),
    kwg: &'k Kwg,
    klv: &Klv,
    deadline: Instant,
    replies: &mut HashMap<Rack, (Action, i32)>,
    indices: &mut HashMap<Postdraw, usize>,
    states: &mut Vec<Postdraw>,
    swings: &mut Vec<Evaluation>,
) -> Option<Leaf> {
    loop {
        state.play(next.0, next.1, &mut Rng(0));
        if state.terminal || state.bag.is_empty() {
            break;
        }
        if Instant::now() >= deadline {
            return None;
        }
        let own = state.racks[state.turn];
        next = *replies
            .entry(own)
            .or_insert_with(|| hidden_reply(kwg, klv, &state.board, own));
    }
    Some(settled_leaf(&state, indices, states, swings))
}

fn settled_leaf(
    state: &State<'_>,
    indices: &mut HashMap<Postdraw, usize>,
    states: &mut Vec<Postdraw>,
    swings: &mut Vec<Evaluation>,
) -> Leaf {
    let spread = state.scores[0] - state.scores[1];
    if state.terminal {
        return Leaf::Terminal(spread);
    }
    let turn = state.turn;
    let key = Postdraw {
        board: state.board,
        own: state.racks[turn],
        other: state.racks[1 - turn],
        scoreless: state.scoreless,
    };
    let index = *indices.entry(key.clone()).or_insert_with(|| {
        let index = states.len();
        swings.push(Evaluation {
            swing: points(&key.other) - points(&key.own),
            spread_exact: false,
            wdl: None,
        });
        states.push(key);
        index
    });
    Leaf::Postdraw {
        index,
        spread,
        sign: if turn == 0 { 1 } else { -1 },
    }
}

#[derive(Hash, PartialEq, Eq, Clone)]
struct Postdraw {
    board: [u8; 225],
    own: Rack,
    other: Rack,
    scoreless: u8,
}

enum Leaf {
    Terminal(i32),
    /// The opponent answers a root pass with whichever of several replies is
    /// worst for the root mover.
    Min(Vec<Leaf>),
    // Root-relative scoreboard plus the continuation's spread swing.
    Postdraw {
        index: usize,
        spread: i32,
        sign: i32,
    },
}
struct Plan {
    action: Action,
    score: i32,
    /// Each last tile's weight (`RackWeights::units`) and leaf.
    leaves: Vec<(i64, Leaf)>,
}

#[derive(Clone, Copy)]
struct Evaluation {
    swing: i32,
    spread_exact: bool,
    // Mover-relative result, applicable when this state has one score offset.
    wdl: Option<i32>,
}

impl Leaf {
    fn each_postdraw(&self, f: &mut impl FnMut(usize, i32, i32)) {
        match *self {
            Leaf::Terminal(_) => {}
            Leaf::Min(ref children) => children.iter().for_each(|c| c.each_postdraw(f)),
            Leaf::Postdraw { index, spread, sign } => f(index, spread, sign),
        }
    }

    fn price(&self, eval: &[Evaluation]) -> (i32, Option<i32>) {
        match *self {
            Leaf::Terminal(s) => (s, Some(s.signum())),
            Leaf::Min(ref children) => {
                // Worst child by (result, spread). The minimum is proved when
                // every child is proved, or when some child is a proved loss.
                let priced: Vec<_> = children.iter().map(|c| c.price(eval)).collect();
                let (value, _) = *priced
                    .iter()
                    .min_by_key(|(v, p)| (p.unwrap_or(v.signum()), *v))
                    .expect("at least one reply");
                let proved = if priced.iter().all(|(_, p)| p.is_some()) {
                    priced.iter().map(|(_, p)| p.unwrap()).min()
                } else if priced.iter().any(|(_, p)| *p == Some(-1)) {
                    Some(-1)
                } else {
                    None
                };
                (value, proved)
            }
            Leaf::Postdraw {
                index,
                spread,
                sign,
            } => {
                let e = eval[index];
                let spread = spread + sign * e.swing;
                (
                    spread,
                    e.wdl
                        .map(|w| sign * w)
                        .or_else(|| e.spread_exact.then(|| spread.signum())),
                )
            }
        }
    }
}

impl Plan {
    fn utility(&self, eval: &[Evaluation]) -> ((i64, i64), [i64; 2]) {
        let mut wins2 = 0;
        let mut total = 0;
        let mut bounds = [0; 2];
        for &(w, ref leaf) in &self.leaves {
            let (value, proved) = leaf.price(eval);
            wins2 += w * i64::from(proved.unwrap_or(value.signum()) + 1);
            bounds[0] += w * i64::from(proved.unwrap_or(-1) + 1);
            bounds[1] += w * i64::from(proved.unwrap_or(1) + 1);
            total += w * i64::from(value);
        }
        ((wins2, total), bounds)
    }
}

pub fn choose(kwg: &Kwg, klv: &Klv, v: &View, deadline: Instant) -> Decision {
    search(kwg, klv, v, deadline, None)
}

pub(super) fn search(
    kwg: &Kwg,
    klv: &Klv,
    v: &View,
    deadline: Instant,
    node_cap: Option<u64>,
) -> Decision {
    search_workers(kwg, klv, v, &RackWeights::uniform(v), deadline, node_cap, 1, false, false, None, None, 0)
}

/// `choose_parallel` with every last tile weighed by the opponent rack it
/// leaves, and a root pass priced against the worst of the opponent's
/// `pass_replies` best static replies (0: the best one alone).
#[allow(clippy::too_many_arguments)]
pub fn choose_weighed(
    kwg: &Kwg, klv: &Klv, v: &View, racks: &RackWeights, deadline: Instant, workers: usize, pass_replies: usize,
) -> Decision {
    search_workers(kwg, klv, v, racks, deadline, None, workers, true, true, None, None, pass_replies)
}

pub fn choose_parallel(
    kwg: &Kwg,
    klv: &Klv,
    v: &View,
    deadline: Instant,
    workers: usize,
    outcome_search: bool,
) -> Decision {
    search_workers(
        kwg,
        klv,
        v,
        &RackWeights::uniform(v),
        deadline,
        None,
        workers,
        outcome_search,
        true,
        None,
        None,
        0,
    )
}

/// `choose_parallel` with a root pass priced against the worst of the
/// opponent's `replies` best static replies instead of only the best one.
pub fn choose_parallel_pass_replies(
    kwg: &Kwg,
    klv: &Klv,
    v: &View,
    deadline: Instant,
    workers: usize,
    replies: usize,
) -> Decision {
    choose_weighed(kwg, klv, v, &RackWeights::uniform(v), deadline, workers, replies)
}

/// Root-relative results of a placement after each distinct physical draw.
pub(super) struct DrawPrice {
    pub tile: u8,
    pub outcome: Option<i32>,
    pub margin: i32,
}
pub(super) type Evidence = Vec<(Action, Vec<DrawPrice>)>;

pub(super) fn seed(
    kwg: &Kwg,
    klv: &Klv,
    v: &View,
    until: Instant,
    workers: usize,
) -> (Decision, Evidence) {
    let mut evidence = Vec::new();
    let choice = search_workers(
        kwg,
        klv,
        v,
        &RackWeights::uniform(v),
        until,
        None,
        workers,
        true,
        true,
        Some(&mut evidence),
        None,
        0,
    );
    (choice, evidence)
}
/// Same finalist search with the single final tile implied by a known
/// responding rack. Used by the retrospective information-value replay.
pub fn choose_conditioned(
    kwg: &Kwg,
    klv: &Klv,
    v: &View,
    until: Instant,
    workers: usize,
    held: Rack,
) -> Decision {
    search_workers(
        kwg,
        klv,
        v,
        &RackWeights::uniform(v),
        until,
        None,
        workers,
        true,
        true,
        None,
        Some(held),
        0,
    )
}

#[allow(clippy::too_many_arguments)]
/// The bag-one search's leader, posted for a caller answering by a deadline
/// (player::published): a certified winner (proven), else the plan with the
/// best weighted result and spread on the leaves valued so far. Read only.
///
/// Never a pass. The shipped player (`certified_bag_one`) replaces a pass
/// with its best non-pass and plays a pass only where the last-draw guard
/// proves it strictly better, which this search does not know. So the post
/// is the best non-pass plan, proven only when the certified winner is one,
/// and under a rack belief only when it wins on every last tile: a lead in
/// expectation is then the belief's word, not a proof.
fn post_plans(v: &View, racks: &RackWeights, plans: &[Plan], eval: &[Evaluation], winner: Option<Action>, searched: usize) {
    if !crate::player::published::wanted() {
        return;
    }
    let placed = || plans.iter().filter(|p| p.action != Action::Pass);
    let certified = winner.filter(|&a| a != Action::Pass).and_then(|a| placed().find(|p| p.action == a));
    let Some(p) = certified.or_else(|| placed().max_by_key(|p| p.utility(eval).0)) else { return };
    let ((wins2, _), [least, _]) = p.utility(eval);
    let all: i64 = p.leaves.iter().map(|(w, _)| 2 * w).sum();
    crate::player::published::post(v, crate::player::published::Leader {
        action: p.action, score: p.score, source: "one-tile", rounds: searched as u64, samples: 0,
        mean: wins2 as f64, proven: certified.is_some() && (racks.is_uniform() || least == all),
    });
}

fn search_workers(
    kwg: &Kwg,
    klv: &Klv,
    v: &View,
    racks: &RackWeights,
    deadline: Instant,
    node_cap: Option<u64>,
    workers: usize,
    outcome_search: bool,
    race: bool,
    mut evidence: Option<&mut Evidence>,
    fixed_rack: Option<Rack>,
    pass_replies: usize,
) -> Decision {
    let started = Instant::now();
    let mass = count(&v.unseen);
    assert_eq!(
        mass,
        v.opponent_rack_size + 1,
        "requires exactly one tile in the bag"
    );
    let worlds: Vec<_> = deals(v.unseen)
        .filter(|(_, _, rack)| fixed_rack.is_none_or(|r| r == *rack))
        .collect();
    assert!(!worlds.is_empty(), "infeasible known rack");
    let mass = worlds.iter().map(|(_, n, _)| usize::from(*n)).sum();
    let weights: Vec<i64> = worlds.iter().map(|(_, _, rack)| racks.units(rack)).collect();
    let whole = weights.iter().sum::<i64>() as f64;
    let mut result = Decision {
        action: Action::Pass,
        score: 0,
        expected_spread: None,
        match_points: None,
        candidates: Vec::new(),
        worlds: worlds.len(),
        mass,
        screened: 0,
        searched_leaves: 0,
        solved_leaves: 0,
        postdraw_states: 0,
        outcome_proofs: 0,
        ordering_proved: false,
        certificate_elapsed: None,
        phases_us: [0; 5],
        late_jobs: 0,
        max_job_overshoot_us: 0,
        max_job_start_after_until_us: 0,
        batches_done_us: 0,
    };
    // Set once the caller has answered the turn without this search.
    let answered = super::published::answered_flag();
    let over = || Instant::now() >= deadline || answered.as_ref().is_some_and(|a| a.load(std::sync::atomic::Ordering::Relaxed));
    if over() {
        return result;
    }
    let mut moves: Vec<_> = shortlist(
        kwg,
        klv,
        v,
        if node_cap.is_some() {
            2
        } else {
            Config::default().candidates
        },
    )
    .into_iter()
    .map(|c| (c.action, c.score))
    .collect();
    (result.action, result.score) = moves[0];
    if !moves.iter().any(|m| m.0 == Action::Pass) {
        moves.push((Action::Pass, 0));
    }

    result.phases_us[0] = started.elapsed().as_micros() as u64;
    let prepared = crate::movegen::Prepared::new(kwg, &v.board);
    let mut replies = HashMap::new();
    let mut indices = HashMap::new();
    let mut states = Vec::new();
    let mut swings = Vec::new();
    let mut plans = Vec::new();
    for (action, score) in moves {
        let mut leaves = Vec::with_capacity(worlds.len());
        'worlds: for (&(tile, _, opponent), &weight) in worlds.iter().zip(&weights) {
            if over() {
                break;
            }
            let mut state = State {
                kwg,
                board: v.board,
                prepared: prepared.clone(),
                racks: [v.rack, opponent],
                bag: super::DrawBag::new(&[tile]),
                scores: v.scores,
                turn: 0,
                terminal: false,
                scoreless: v.scoreless,
            };
            let leaf = if action == Action::Pass && pass_replies > 0 {
                state.play(Action::Pass, 0, &mut Rng(0));
                if state.terminal || state.bag.is_empty() {
                    settled_leaf(&state, &mut indices, &mut states, &mut swings)
                } else {
                    let own = state.racks[state.turn];
                    let mut children = Vec::new();
                    for reply in hidden_replies(kwg, klv, &state.board, own, pass_replies) {
                        let Some(child) = settle(state.clone(), reply, kwg, klv, deadline, &mut replies,
                            &mut indices, &mut states, &mut swings) else { break 'worlds };
                        children.push(child);
                    }
                    if children.is_empty() {
                        break 'worlds;
                    }
                    Leaf::Min(children)
                }
            } else {
                let Some(leaf) = settle(state, (action, score), kwg, klv, deadline, &mut replies,
                    &mut indices, &mut states, &mut swings) else { break 'worlds };
                leaf
            };
            leaves.push((weight, leaf));
        }
        if leaves.len() != worlds.len() {
            break;
        }
        plans.push(Plan {
            action,
            score,
            leaves,
        });
    }
    result.phases_us[1] = started.elapsed().as_micros() as u64;
    result.screened = plans.len();
    if !states.is_empty() {
        // First rank all complete action distributions. Budget about 4 ms
        // per distinct last tile before admitting another action to negamax.
        // Pass always competes, including its still-hidden continuations.
        plans.sort_by_cached_key(|p| std::cmp::Reverse(p.utility(&swings).0));
        let remaining = deadline.saturating_duration_since(Instant::now());
        let placements = if node_cap.is_some() {
            1
        } else {
            (remaining.as_millis() / (4 * worlds.len() as u128)).max(1)
        };
        let mut taken = 0;
        plans.retain(|p| {
            if p.action == Action::Pass {
                return true;
            }
            taken += 1;
            taken <= placements
        });
    }
    let mut needed = vec![false; states.len()];
    let mut offsets = vec![None; states.len()];
    let mut multiple = vec![false; states.len()];
    for p in &plans {
        for (_, leaf) in &p.leaves {
            leaf.each_postdraw(&mut |index, spread, sign| {
                needed[index] = true;
                let offset = spread * sign;
                multiple[index] |= offsets[index].is_some_and(|s| s != offset);
                offsets[index] = Some(offset);
            });
        }
    }
    result.postdraw_states = needed.iter().filter(|&&n| n).count();
    let solve = |solver: &mut endgame::Search<'_>, i: usize, until| {
        if Instant::now() >= until {
            return None;
        }
        let state = &states[i];
        solver.set_deadline(until);
        let mut view = View {
            last: None,
            board: state.board,
            rack: state.own,
            unseen: state.other,
            opponent_rack_size: count(&state.other),
            scores: [0, 0],
            scoreless: state.scoreless,
        };
        if outcome_search && !multiple[i] {
            let offset = offsets[i].expect("scheduled last-draw state");
            view.scores[0] = offset;
            let solved = solver.postdraw(&view, u64::MAX, true);
            return (solved.depth > 0 || solved.outcome.is_some()).then_some(Evaluation {
                swing: solved.spread_estimate - offset,
                spread_exact: false,
                wdl: solved.outcome.map(|w| w as i32),
            });
        }
        let solved = match node_cap {
            Some(cap) => solver.iterations::<true>(&view, cap, false).0,
            None => solver.iterations::<false>(&view, u64::MAX, false).0,
        };
        (solved.depth > 0).then_some(Evaluation {
            swing: solved.spread,
            spread_exact: solved.solved,
            wdl: None,
        })
    };
    // Finish the most promising plans first. A full-mass certificate is
    // sufficient even when every unscheduled rival could still win every deal.
    let certified = |eval: &[Evaluation]| {
        if !race || plans.len() < 2 {
            return None;
        }
        // Highest lower bound first. With equal floors only the widest
        // interval could strictly exceed that floor, so check it first.
        let mut best = None;
        for p in &plans {
            let (estimate, [lo, hi]) = p.utility(eval);
            let key = (lo, hi, estimate);
            if best.is_none_or(|(prior, _)| key > prior) {
                best = Some((key, p.action));
            }
        }
        let ((floor, _, _), action) = best?;
        plans
            .iter()
            .all(|p| p.action == action || p.utility(eval).1[1] <= floor)
            .then_some(action)
    };
    result.phases_us[2] = started.elapsed().as_micros() as u64;
    let mut winner = certified(&swings);
    post_plans(v, racks, &plans, &swings, winner, 0);
    result.certificate_elapsed = winner.map(|_| started.elapsed());
    let late = std::sync::atomic::AtomicUsize::new(0);
    let overshoot = std::sync::atomic::AtomicU64::new(0);
    let start_late = std::sync::atomic::AtomicU64::new(0);
    let batches_done = std::sync::atomic::AtomicU64::new(0);
    let timed = |solver: &mut endgame::Search<'_>, i: usize, until: Instant| {
        use std::sync::atomic::Ordering::Relaxed;
        let began = Instant::now();
        start_late.fetch_max(began.saturating_duration_since(until).as_micros() as u64, Relaxed);
        let value = solve(solver, i, until);
        let over = Instant::now().saturating_duration_since(until).as_micros() as u64;
        if over > 0 {
            late.fetch_add(1, Relaxed);
            overshoot.fetch_max(over, Relaxed);
        }
        value
    };
    let fresh = || {
        let mut solver = endgame::Search::new(kwg, deadline);
        if let Some(flag) = answered.as_deref() {
            solver.cancel_on(flag);
        }
        solver
    };
    if winner.is_none() && result.postdraw_states > 0 {
        let workers = workers.clamp(1, result.postdraw_states);
        let mut schedule =
            |batch: &mut dyn FnMut(&[(usize, Instant)]) -> Vec<(usize, Option<Evaluation>)>| {
                let mut remaining = result.postdraw_states;
                let mut lower = 0;
                for p in &plans {
                    let bounds = p.utility(&swings).1;
                    if race && bounds[1] < lower {
                        continue;
                    }
                    let mut jobs = Vec::with_capacity(p.leaves.len());
                    let now = Instant::now();
                    if over() {
                        break;
                    }
                    let parallelism = workers.min(p.leaves.len());
                    let waves = remaining.div_ceil(parallelism).max(1);
                    let slice = (deadline - now) / waves as u32;
                    let mut pending = Vec::new();
                    for (_, leaf) in &p.leaves {
                        leaf.each_postdraw(&mut |index, _, _| pending.push(index));
                    }
                    for index in pending {
                        if std::mem::take(&mut needed[index]) {
                            // Queue at most one plan. Give each leaf its own
                            // slice measured from the start of its worker wave.
                            let wave = jobs.len() / workers + 1;
                            let until = if node_cap.is_some() {
                                deadline
                            } else {
                                (now + slice * wave as u32).min(deadline)
                            };
                            jobs.push((index, until));
                        }
                    }
                    for (index, value) in batch(&jobs) {
                        if let Some(value) = value {
                            swings[index] = value;
                            result.searched_leaves += 1;
                            result.solved_leaves += usize::from(value.spread_exact);
                            result.outcome_proofs += usize::from(value.wdl.is_some());
                        }
                    }
                    remaining -= jobs.len();
                    let bounds = p.utility(&swings).1;
                    lower = lower.max(bounds[0]);
                    winner = certified(&swings);
                    post_plans(v, racks, &plans, &swings, winner, result.searched_leaves);
                    if winner.is_some() {
                        result.certificate_elapsed = Some(started.elapsed());
                        break;
                    }
                }
            };
        if workers == 1 {
            let mut solver = fresh();
            schedule(&mut |jobs| {
                jobs.iter()
                    .map(|&(i, until)| (i, timed(&mut solver, i, until)))
                    .collect()
            });
        } else {
            std::thread::scope(|scope| {
                let (send, jobs) = crossbeam_channel::unbounded::<(usize, Instant)>();
                let (done, results) = crossbeam_channel::unbounded();
                for _ in 0..workers {
                    let (jobs, done, timed, fresh) = (jobs.clone(), done.clone(), &timed, &fresh);
                    scope.spawn(move || {
                        let mut solver = fresh();
                        for (i, until) in jobs {
                            done.send((i, timed(&mut solver, i, until))).unwrap();
                        }
                    });
                }
                drop(done);
                drop(jobs);
                schedule(&mut |batch| {
                    for &job in batch {
                        send.send(job).unwrap();
                    }
                    (0..batch.len()).map(|_| results.recv().unwrap()).collect()
                });
                batches_done.store(started.elapsed().as_micros() as u64, std::sync::atomic::Ordering::Relaxed);
                drop(send);
            });
        }
    }
    result.late_jobs = late.into_inner();
    result.max_job_overshoot_us = overshoot.into_inner();
    result.max_job_start_after_until_us = start_late.into_inner();
    result.batches_done_us = batches_done.into_inner();
    result.phases_us[3] = started.elapsed().as_micros() as u64;
    // Compare integer weighted W/D/L first, then expected terminal spread.
    let mut best = None;
    let mut intervals = Vec::new();
    for plan in plans {
        if let Some(list) = evidence.as_deref_mut()
            && matches!(plan.action, Action::Place(_))
        {
            let cells = plan
                .leaves
                .iter()
                .zip(&worlds)
                .map(|((_, leaf), &(tile, _, _))| {
                    let (margin, wdl) = leaf.price(&swings);
                    DrawPrice {
                        tile,
                        outcome: wdl,
                        margin,
                    }
                })
                .collect();
            list.push((plan.action, cells));
        }
        let ((wins2, total), bounds) = plan.utility(&swings);
        intervals.push((plan.action, bounds));
        let match_points = wins2 as f64 / (2. * whole);
        let expected_spread = total as f64 / whole;
        result.candidates.push(ActionValue {
            action: plan.action,
            expected_spread,
            match_points,
        });
        if winner.is_none_or(|a| a == plan.action) && best.is_none_or(|b| (wins2, total) > b) {
            best = Some((wins2, total));
            result.action = plan.action;
            result.score = plan.score;
            result.match_points = Some(match_points);
            result.expected_spread = Some(expected_spread);
        }
    }
    if let Some((_, selected)) = intervals
        .iter()
        .find(|(action, _)| *action == result.action)
    {
        result.ordering_proved = intervals.len() >= 2
            && intervals
                .iter()
                .all(|(action, b)| *action == result.action || selected[0] >= b[1]);
    }
    result.phases_us[4] = started.elapsed().as_micros() as u64;
    result
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::{fs, time::Duration};

    #[test]
    fn stops_on_a_certified_win_in_both_leaf_modes() {
        // AA is the only word. The DAWG reads AA and the GADDAG reads
        // AA or A|A. A one-entry, zero-valued leave table keeps rankings flat.
        let bytes = |words: &[u32]| {
            words
                .iter()
                .flat_map(|n| n.to_le_bytes())
                .collect::<Vec<_>>()
        };
        let end = 1 << 22;
        let accept = 1 << 23;
        let a = 1 << 24;
        let kwg = Kwg::from_bytes(&bytes(&[
            2,
            4,
            a | end | 3,
            a | end | accept,
            a | end | 5,
            3,
            a | end | accept,
        ]))
        .unwrap();
        let klv = Klv::from_bytes(&bytes(&[2, 1, a | end | accept, 1, 0])).unwrap();
        let mut v = View {
            last: None,
            board: [0; 225],
            rack: [0; 27],
            unseen: [0; 27],
            opponent_rack_size: 1,
            scores: [0; 2],
            scoreless: 0,
        };
        v.rack[0] = 2;
        v.unseen[9] = 1;
        v.unseen[16] = 1;
        for workers in [1, 3] {
            for outcome in [false, true] {
                let d = choose_parallel(
                    &kwg,
                    &klv,
                    &v,
                    Instant::now() + Duration::from_secs(2),
                    workers,
                    outcome,
                );
                // AA scores four. J and Q have no reply, giving settled
                // spreads of two and six across the two physical last tiles.
                assert!(matches!(d.action, Action::Place(_)));
                assert_eq!(d.match_points, Some(1.0));
                assert!(d.ordering_proved);
                assert!(d.certificate_elapsed.is_some());
                assert_eq!(d.solved_leaves + d.outcome_proofs, 2);
                assert!(d.searched_leaves < d.postdraw_states);
            }
        }
    }

    #[test]
    fn the_posted_leader_is_never_a_pass() {
        // certified_bag_one replaces a certified pass with its best non-pass
        // unless the last-draw guard proves the pass, so a deadline answer
        // must not play one either: post the best placement, not proven.
        use crate::player::published::{Board, with};
        use std::sync::Arc;
        let v = View {
            last: None,
            board: [0; 225],
            rack: [0; 27],
            unseen: [0; 27],
            opponent_rack_size: 1,
            scores: [0; 2],
            scoreless: 0,
        };
        let place = Action::Place([1, 0, 0, 0, 0, 0, 0]);
        let uniform = RackWeights::uniform(&v);
        let plans = [
            Plan { action: Action::Pass, score: 0, leaves: Vec::new() },
            Plan { action: place, score: 4, leaves: Vec::new() },
        ];
        for winner in [Some(Action::Pass), None] {
            let board = Arc::new(Board::for_root(&v));
            with(&board, || post_plans(&v, &uniform, &plans, &[], winner, 1));
            let l = board.latest().expect("a placement is posted");
            assert_eq!((l.action, l.proven), (place, false));
        }
        let board = Arc::new(Board::for_root(&v));
        with(&board, || post_plans(&v, &uniform, &plans, &[], Some(place), 1));
        let l = board.latest().expect("the certified placement is posted");
        assert_eq!((l.action, l.proven), (place, true));
        let board = Arc::new(Board::for_root(&v));
        with(&board, || post_plans(&v, &uniform, &plans[..1], &[], Some(Action::Pass), 1));
        assert!(board.latest().is_none(), "a lone pass is not posted");
    }

    #[test]
    #[ignore = "set CRAB_KWG and CRAB_KLV to the NWL23 files"]
    fn enumerate_last_draw() {
        let kwg = Kwg::from_bytes(&fs::read(std::env::var("CRAB_KWG").unwrap()).unwrap()).unwrap();
        let klv = Klv::from_bytes(&fs::read(std::env::var("CRAB_KLV").unwrap()).unwrap()).unwrap();
        // Built before any clock starts: it takes a debug build seconds.
        kwg.word_map();
        let mut v = View {
            last: None,
            board: [0; 225],
            rack: [0; 27],
            unseen: [0; 27],
            opponent_rack_size: 2,
            scores: [0, 0],
            scoreless: 5,
        };
        v.board[112] = 129; // Existing blank A. A second blank scores zero in any legal hook.
        v.rack[26] = 1;
        v.unseen[0] = 2;
        v.unseen[16] = 1;
        let run = |v: &View| choose(&kwg, &klv, v, Instant::now() + Duration::from_secs(1));
        let worlds: Vec<_> = deals(v.unseen).collect();
        assert_eq!((worlds[0].0, worlds[0].1, worlds[0].2[16]), (0, 2, 1));
        assert_eq!((worlds[1].0, worlds[1].1, worlds[1].2[0]), (16, 1, 2));
        let decision = run(&v);
        assert_eq!(
            (decision.worlds, decision.mass, decision.action),
            (2, 3, Action::Pass)
        );
        assert_eq!(decision.postdraw_states, 0);
        assert!(decision.candidates.len() > 1);
        for c in decision.candidates {
            if c.action == Action::Pass {
                // Pass keeps the blank: +11 twice or +2 once.
                assert_eq!((c.expected_spread, c.match_points), (8., 1.));
            } else {
                // Placing the blank refills before the sixth-scoreless settlement:
                // A gives +10 twice; Q gives -8 once.
                assert_eq!((c.expected_spread, c.match_points), (4., 2. / 3.));
            }
        }
        // Q in the bag three times as likely as its one physical tile: the
        // pass draws, by the same results, 2 and 3 parts of 5.
        let racks = RackWeights::given(&v, |r| if r[16] == 0 { 3. } else { 1. });
        let skewed = choose_weighed(&kwg, &klv, &v, &racks, Instant::now() + Duration::from_secs(1), 1, 0);
        for c in skewed.candidates {
            let want = if c.action == Action::Pass { (0.4 * 11. + 0.6 * 2., 1.) } else { (0.4 * 10. - 0.6 * 8., 0.4) };
            assert!((c.expected_spread - want.0).abs() < 1e-3 && (c.match_points - want.1).abs() < 1e-4, "{c:?} {want:?}");
        }
        // Two worlds with single-tile racks. No one can open, so the
        // same root rack must pass again after either hidden reply.
        v.board[112] = 0;
        v.scoreless = 0;
        v.rack = [0; 27];
        v.rack[16] = 1;
        v.opponent_rack_size = 1;
        v.unseen = [0; 27];
        v.unseen[0] = 1;
        v.unseen[25] = 1;
        let decision = run(&v);
        assert_eq!(decision.expected_spread, Some(-4.5));
        assert_eq!(decision.match_points, Some(0.25));
        assert_eq!(decision.postdraw_states, 0);
        // AA is the only opening. In either physical deal the two racks
        // become J and Q, neither of which can hook AA in NWL23. Passes
        // settle the racks: 4 + 10 - 8 or 4 + 8 - 10, both wins.
        v.rack = [0; 27];
        v.rack[0] = 2;
        v.unseen = [0; 27];
        v.unseen[9] = 1;
        v.unseen[16] = 1;
        let decision = run(&v);
        assert!(decision.postdraw_states > 0);
        assert_eq!(decision.postdraw_states, decision.solved_leaves);
        let placements: Vec<_> = decision
            .candidates
            .iter()
            .filter(|c| matches!(c.action, Action::Place(_)))
            .collect();
        assert_eq!(placements.len(), 4);
        for c in placements {
            assert_eq!((c.expected_spread, c.match_points), (4., 1.));
        }
        for workers in [1, 3] {
            let outcome = choose_parallel(
                &kwg,
                &klv,
                &v,
                Instant::now() + Duration::from_secs(1),
                workers,
                true,
            );
            assert!(outcome.ordering_proved);
            assert!(outcome.outcome_proofs > 0);
            assert!(outcome.searched_leaves < outcome.postdraw_states);
            let reference = decision
                .candidates
                .iter()
                .find(|r| r.action == outcome.action)
                .unwrap();
            assert_eq!(outcome.match_points, Some(reference.match_points));
        }
        let expired = choose(&kwg, &klv, &v, Instant::now());
        assert_eq!(expired.action, Action::Pass);
        assert!(expired.candidates.is_empty() && expired.expected_spread.is_none());
    }
}
