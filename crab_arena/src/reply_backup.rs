//! A searched-settlement estimate before the first response. A public board is
//! encoded once for all sampled responder racks and all exchanges sharing it.
use anyhow::{Context, Result, ensure};
use crab_core::{
    Rack,
    klv::Klv,
    movegen::{Action, Kwg, Prepared, generate, words::best_klv},
    player::{Candidate, Choice, View, cutoff, searched_settlement::Deals},
};
use crab_inference::{
    searched_reply::Query,
    spatial::rack_bank::move_value::{MoveQuery, ReplyApprentice, ReplyBoard},
};
use rayon::prelude::*;
use std::{collections::HashMap, time::Instant};

fn cuda<T>(result: Result<T, String>) -> Result<T> {
    result.map_err(anyhow::Error::msg)
}

pub fn state_query(
    v: &View,
    board: &Prepared,
    bag: usize,
    klv: &Klv,
    keep: &Rack,
    leave: f32,
) -> Result<MoveQuery> {
    let m = best_klv(board, &v.rack, bag, klv);
    let c = Candidate {
        action: m.action,
        score: m.score,
        prior: m.equity,
        samples: 0,
        mean: 0.,
    };
    Ok(cuda(MoveQuery::new(v, &c))?.cutoff(keep, leave, remaining_bag(bag, c.action)))
}

pub fn remaining_bag(bag: usize, action: Action) -> usize {
    let n = match action {
        Action::Place(s) => s.iter().take_while(|&&p| p != 0).count(),
        _ => 0,
    };
    bag.saturating_sub(n)
}

struct Arm {
    view: View,
    off_board: Rack,
    keep: Rack,
    leave: f32,
    bag: usize,
    board: usize,
}

struct Board<'k, 'm> {
    prepared: Prepared<'k>,
    encoded: ReplyBoard<'m>,
}

/// Inputs depending on a root action and on the responding rack factor exactly:
/// root refills never affect the responding player's public view. Take one real
/// fork to capture exchange returns, blank tiles, score and bag semantics.
pub struct Field<'k, 'm> {
    boards: Vec<Board<'k, 'm>>,
    arms: Vec<Arm>,
}
impl<'k, 'm> Field<'k, 'm> {
    pub fn new(
        lex: &'k Kwg,
        klv: &Klv,
        v: &View,
        deals: &Deals,
        moves: &[Candidate],
        model: &'m ReplyApprentice,
        until: Instant,
    ) -> Result<Option<Self>> {
        let mut lookup = HashMap::new();
        let mut boards = Vec::new();
        let mut arms = Vec::new();
        let template = deals.fork(&deals.sample(7));
        for c in moves {
            if Instant::now() >= until {
                return Ok(None);
            }
            let next = template
                .play(c)
                .reply_view()
                .context("cannot encode a terminal forced move")?;
            let off_board: Rack = std::array::from_fn(|i| next.unseen[i] + next.rack[i]);
            let bag = next.unseen.iter().map(|&k| usize::from(k)).sum::<usize>()
                - next.opponent_rack_size;
            ensure!(bag > 0);
            let board = if let Some(&idx) = lookup.get(&next.board) {
                idx
            } else {
                let prepared = Prepared::new(lex, &next.board);
                let encoded = cuda(model.board(&Query::public_cells(&prepared, &next.board)))?;
                let idx = boards.len();
                lookup.insert(next.board, idx);
                boards.push(Board { prepared, encoded });
                idx
            };
            let used = c.action.consumed();
            let keep = std::array::from_fn(|i| v.rack[i] - used[i]);
            arms.push(Arm {
                view: next,
                off_board,
                keep,
                leave: klv.leave_value(&keep),
                bag,
                board,
            });
        }
        Ok(Some(Self { boards, arms }))
    }
    /// Arbitrary legal responder racks from the root's public unseen pool.
    /// The value query additionally knows the tiles the root player retained.
    pub fn wave(
        &self,
        klv: &Klv,
        racks: &[Rack],
        workers: &rayon::ThreadPool,
        until: Instant,
    ) -> Result<Option<Vec<f64>>> {
        let mut sums = Vec::with_capacity(self.arms.len());
        for arm in &self.arms {
            if Instant::now() >= until {
                return Ok(None);
            }
            let board = &self.boards[arm.board];
            let prepared = &board.prepared;
            let rows = workers.install(|| {
                racks
                    .par_iter()
                    .map(|&rack| {
                        let mut v = arm.view.clone();
                        v.rack = rack;
                        v.unseen = std::array::from_fn(|i| arm.off_board[i] - v.rack[i]);
                        state_query(&v, prepared, arm.bag, klv, &arm.keep, arm.leave)
                    })
                    .collect::<Result<Vec<_>>>()
            })?;
            let y = cuda(board.encoded.predict(&rows))?;
            sums.push(
                y.iter()
                    .map(|&[_, _, _, responder_delta]| -f64::from(responder_delta))
                    .sum(),
            );
        }
        Ok((Instant::now() < until).then_some(sums))
    }
}

#[derive(Default)]
pub struct Work {
    pub legal: usize,
    pub admitted: usize,
    pub added: usize,
    pub guard_worlds: u64,
    pub correction_worlds: u64,
    pub fallback: bool,
}

pub fn turn(
    model: &ReplyApprentice,
    lex: &Kwg,
    klv: &Klv,
    view: &View,
    bag: usize,
    seed: u64,
    until: Instant,
    max_worlds: u64,
    workers: &rayon::ThreadPool,
) -> Result<(Choice, Work)> {
    ensure!(bag >= 8 && view.scoreless < 4);
    let start = Instant::now();
    let timed = max_worlds == u64::MAX;
    let budget = until.saturating_duration_since(start);
    let guard = cutoff::search_deep(
        lex,
        klv,
        view,
        seed,
        if timed { start + budget / 4 } else { until },
        max_worlds.min(64),
        workers,
    );
    let mut work = Work {
        guard_worlds: guard.rounds,
        ..Work::default()
    };
    if max_worlds < 8 || Instant::now() >= until {
        work.fallback = true;
        return Ok((guard, work));
    }
    let rank_deadline = if timed {
        (Instant::now() + budget / 4).min(until)
    } else {
        until
    };
    let raw = generate(lex, &view.board, &[view.rack], bag);
    work.legal = raw.len();
    let eq = crate::root_field::root_equity(klv, &view.rack, &raw);
    let cells = Query::public_cells(&Prepared::new(lex, &view.board), &view.board);
    let cache = cuda(model.board(&cells))?;
    let mut ranks = Vec::with_capacity(raw.len());
    for (chunk, priors) in raw.chunks(512).zip(eq.chunks(512)) {
        if Instant::now() >= rank_deadline {
            break;
        }
        let rows = chunk
            .iter()
            .zip(priors)
            .map(|(m, &prior)| {
                cuda(MoveQuery::new(
                    view,
                    &Candidate {
                        action: m.action,
                        score: m.score,
                        prior,
                        mean: 0.,
                        samples: 0,
                    },
                ))
            })
            .collect::<Result<Vec<_>>>()?;
        ranks.extend(cuda(cache.predict(&rows))?.into_iter().map(|p| p[0]));
    }
    if ranks.len() != eq.len() || Instant::now() >= rank_deadline {
        work.fallback = true;
        let extra = cutoff::search_deep(lex, klv, view, seed, until, max_worlds, workers);
        return Ok((
            if extra.rounds > guard.rounds {
                extra
            } else {
                guard
            },
            work,
        ));
    }
    let mut moves = crate::root_field::shortlist_by_equity(&raw, &eq, &eq, &ranks, 16);
    work.added = crate::root_field::include_native_finalists(&mut moves, &guard.candidates);
    work.admitted = moves.len();
    let deals = Deals::new(lex, view);
    let correction_deadline = if timed {
        Instant::now() + until.saturating_duration_since(Instant::now()) / 3
    } else {
        until
    };
    let Some(evaluator) = Field::new(lex, klv, view, &deals, &moves, model, correction_deadline)?
    else {
        work.fallback = true;
        return Ok((guard, work));
    };
    let mut native_racks = cutoff::common_racks(view, seed);
    let mut rounds = 0;
    let limit = (max_worlds / 8).clamp(1, 128);
    let mut sums = vec![0.; moves.len()];
    while rounds < limit && Instant::now() < correction_deadline {
        let size = (limit - rounds).min(32);
        let racks: Vec<_> = native_racks.by_ref().take(size as usize).collect();
        let Some(wave) = evaluator.wave(klv, &racks, workers, correction_deadline)? else {
            break;
        };
        for (sum, value) in sums.iter_mut().zip(wave) {
            *sum += value;
        }
        rounds += size;
    }
    if rounds == 0 {
        work.fallback = true;
        return Ok((guard, work));
    }
    work.correction_worlds = rounds;
    let delta: Vec<_> = sums
        .into_iter()
        .map(|s| (s / rounds as f64) as f32)
        .collect();
    let native_worlds = if timed {
        max_worlds
    } else {
        max_worlds.saturating_sub(limit).max(1)
    };
    let chosen = cutoff::search_batched(
        lex,
        klv,
        view,
        moves,
        seed,
        until,
        native_worlds,
        workers,
        cutoff::DEEP,
        cutoff::Evaluation::RootCorrection(&delta),
        |_, _| (),
        |_, _, _| unreachable!(),
    );
    if chosen.rounds == 0 {
        work.fallback = true;
        return Ok((guard, work));
    }
    Ok((chosen, work))
}
