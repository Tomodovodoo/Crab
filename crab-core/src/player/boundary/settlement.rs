//! Public last-draw decisions and known-rack endgame settlement.
use super::{Candidate, Deals, Fork, Klv, Kwg, Rng, View, Work};
use crate::player::{State, best, endgame};
use std::time::Instant;

fn points(state: &State<'_>) -> f64 {
    0.5 * f64::from(1 + (state.scores[0] - state.scores[1]).signum())
}

fn greedy(state: &mut State<'_>, klv: &Klv, draws: &mut Rng) {
    let (action, score) = best(state.kwg, klv, state);
    state.play(action, score, draws);
}

fn greedy_end(mut state: State<'_>, klv: &Klv, mut draws: Rng, until: Instant) -> Option<f64> {
    while !state.terminal {
        if Instant::now() >= until {
            return None;
        }
        greedy(&mut state, klv, &mut draws);
    }
    Some(points(&state))
}

/// Rank the static alternatives under every physically possible final bag
/// ordering, including multiplicity. Before choosing, this function has only
/// the current mover's information. No samples are maximized over.
fn final_draw_choice(
    lex: &Kwg,
    klv: &Klv,
    view: &View,
    default: (crate::movegen::Action, i32),
    until: Instant,
    work: &mut Work,
) -> Option<(crate::movegen::Action, i32)> {
    let pool: Vec<_> = view
        .unseen
        .iter()
        .enumerate()
        .flat_map(|(t, &n)| std::iter::repeat_n(t as u8, n as usize))
        .collect();
    let size = pool.len() - view.opponent_rack_size;
    debug_assert!((1..=2).contains(&size));
    let total = (0..size).map(|j| pool.len() - j).product::<usize>();
    let mut weights = std::collections::BTreeMap::new();
    for k in 0..total {
        let (_, order) = crate::player::depletion::decode(k, &pool, size);
        *weights.entry(order).or_insert(0usize) += 1;
    }
    let deals = Deals::new(lex, view);
    let orders: Vec<_> = weights
        .into_iter()
        .map(|(bag, n)| (deals.final_order(&bag).expect("feasible physical bag"), n))
        .collect();
    let mut field = crate::player::shortlist(lex, klv, view, 6);
    field.retain(|c| c.action != default.0);
    field.insert(
        0,
        Candidate {
            action: default.0,
            score: default.1,
            prior: 0.,
            mean: 0.,
            samples: 0,
        },
    );
    let mut chosen = default;
    let mut best_total = 0usize;
    for candidate in field {
        let mut accrued = 0;
        let mut remaining = total;
        for (deal, weight) in &orders {
            let (state, draws) = deals.fork(deal).play(&candidate).into_state();
            let mp = greedy_end(state, klv, draws, until)?;
            work.inner_games += 1;
            accrued += (2. * mp) as usize * weight;
            remaining -= weight;
            if accrued + 2 * remaining <= best_total {
                break;
            }
        }
        if accrued > best_total {
            best_total = accrued;
            chosen = (candidate.action, candidate.score);
            if accrued == 2 * total {
                break;
            }
        }
    }
    Some(chosen)
}

/// The WDL solver sees its opponent's rack only after the bag is empty.
/// If the first search is inconclusive, play its best completed move and
/// solve the shorter game. A proved endpoint and a completed rollout both
/// have a match score, but only the former certifies the first empty board.
pub(super) fn empty_pair(
    child: Fork<'_>,
    klv: &Klv,
    deadline: Instant,
    work: &mut Work,
) -> Option<[f64; 2]> {
    let (mut state, mut draws) = child.into_state();
    let mut original = None;
    let mut considered = false;
    while !state.bag.is_empty() && !state.terminal {
        if Instant::now() >= deadline {
            return None;
        }
        let default = best(state.kwg, klv, &state);
        let action = if !considered && state.bag.len() <= 2 {
            considered = true;
            work.last_draw_decisions += 1;
            let selected =
                final_draw_choice(state.kwg, klv, &state.reply_view(), default, deadline, work)?;
            if selected != default {
                work.last_draw_changes += 1;
                original = Some(greedy_end(state.clone(), klv, Rng::new(draws.0), deadline)?);
            }
            selected
        } else {
            default
        };
        state.play(action.0, action.1, &mut draws);
    }
    if state.terminal {
        let terminal = points(&state);
        return Some([original.unwrap_or(terminal), terminal]);
    }
    let low = match original {
        Some(value) => value,
        None => greedy_end(state.clone(), klv, Rng::new(draws.0), deadline)?,
    };
    let mut solver = endgame::Search::new(state.kwg, deadline);
    work.entries += 1;
    let mut first = true;
    while !state.terminal {
        if Instant::now() >= deadline {
            return None;
        }
        let proof = solver.match_run::<true>(&state.reply_view(), 256);
        if Instant::now() >= deadline {
            return None;
        }
        work.nodes += proof.nodes;
        if let Some(wdl) = proof.outcome {
            work.first_proved += u64::from(first);
            let value = if state.turn == 0 { wdl } else { wdl.reverse() };
            return Some([low, 0.5 * f64::from(1 + value as i32)]);
        }
        first = false;
        let (action, score) = if proof.depth > 0 {
            proof.best
        } else {
            best(state.kwg, klv, &state)
        };
        state.play(action, score, &mut draws);
    }
    Some([low, points(&state)])
}
