//! Two-ply imperfect-information search. Each simulated responder chooses from
//! its own rack and public board. Values are averaged across common root deals.
use anyhow::{Result, ensure};
use crab_core::{
    klv::Klv,
    lanes::apply_place,
    movegen::{Action, Kwg, Prepared, generate},
    player::{
        Candidate, Choice, View,
        cutoff::{self, Allocation, RolloutSchedule},
        shortlist,
    },
};
use crab_inference::{
    searched_reply::Query,
    spatial::rack_bank::move_value::{MoveBoard, MoveQuery, MoveValue},
};
use std::{collections::HashMap, time::Instant};

pub fn encode<'a>(model: &'a MoveValue, lex: &Kwg, board: &[u8; 225]) -> Result<MoveBoard<'a>> {
    model
        .board(&Query::public_cells(&Prepared::new(lex, board), board))
        .map_err(anyhow::Error::msg)
}

pub fn queries(v: &View, moves: &[Candidate]) -> Result<Vec<MoveQuery>> {
    moves
        .iter()
        .map(|c| MoveQuery::new(v, c).map_err(anyhow::Error::msg))
        .collect()
}

pub fn best(logits: &[[f32; 2]], moves: &[Candidate]) -> usize {
    (0..moves.len())
        .max_by(|&a, &b| {
            logits[a][0]
                .total_cmp(&logits[b][0])
                .then(moves[b].action.cmp(&moves[a].action))
        })
        .expect("legal reply")
}
pub fn root_field(
    model: &MoveValue,
    lex: &Kwg,
    klv: &Klv,
    v: &View,
    bag: usize,
) -> Result<(Vec<Candidate>, Action, usize)> {
    let moves = generate(lex, &v.board, &[v.rack], bag);
    let eq = crate::root_field::root_equity(klv, &v.rack, &moves);
    let field = moves
        .iter()
        .zip(&eq)
        .map(|(m, &prior)| Candidate {
            action: m.action,
            score: m.score,
            prior,
            samples: 0,
            mean: 0.,
        })
        .collect::<Vec<_>>();
    let board = encode(model, lex, &v.board)?;
    let logits = board
        .logits(&queries(v, &field)?)
        .map_err(anyhow::Error::msg)?;
    let first = field[best(&logits, &field)].action;
    let rank = logits.iter().map(|y| y[0]).collect::<Vec<_>>();
    Ok((
        crate::root_field::shortlist_by_equity(&moves, &eq, &eq, &rank, 16),
        first,
        moves.len(),
    ))
}

pub fn turn(
    model: &MoveValue,
    lex: &Kwg,
    klv: &Klv,
    v: &View,
    bag: usize,
    seed: u64,
    until: Instant,
    max_rounds: u64,
    workers: &rayon::ThreadPool,
) -> Result<Choice> {
    // Both plays must remain in the learned domain even if both use seven tiles.
    ensure!(bag >= 22 && v.scoreless < 4);
    let (field, _, _) = root_field(model, lex, klv, v, bag)?;
    let mut indices = HashMap::new();
    let mut boards = Vec::new();
    for c in &field {
        let b = match c.action {
            Action::Place(s) => apply_place(&v.board, &s),
            _ => v.board,
        };
        if let std::collections::hash_map::Entry::Vacant(entry) = indices.entry(b) {
            entry.insert(boards.len());
            boards.push(b);
        }
    }
    let mut caches = (0..boards.len()).map(|_| None).collect::<Vec<_>>();
    struct Replies {
        board: usize,
        moves: Vec<MoveQuery>,
    }
    let mut error = None;
    let choice = cutoff::search_public_afterboards(
        lex,
        klv,
        v,
        field,
        seed,
        until,
        max_rounds,
        workers,
        RolloutSchedule {
            batch_size: 256,
            total_plies: 2,
            allocation: Allocation::SuccessiveHalving,
        },
        |reply, _, _, _| {
            let field = shortlist(lex, klv, reply, 16);
            queries(reply, &field).map(|moves| Replies {
                board: indices[&reply.board],
                moves,
            })
        },
        |rows, deadline, out| {
            let mut score = || -> Result<bool> {
                let mut grouped = vec![vec![]; boards.len()];
                for (i, r) in rows.iter().enumerate() {
                    let r = r.as_ref().map_err(|e| anyhow::anyhow!("{e}"))?;
                    grouped[r.board].push((i, r));
                }
                let missing: Vec<_> = grouped
                    .iter()
                    .enumerate()
                    .filter(|(i, rows)| !rows.is_empty() && caches[*i].is_none())
                    .map(|(i, _)| i)
                    .collect();
                for indices in missing.chunks(16) {
                    if Instant::now() >= deadline {
                        return Ok(false);
                    }
                    let packed: Vec<_> = indices
                        .iter()
                        .map(|&i| Query::public_cells(&Prepared::new(lex, &boards[i]), &boards[i]))
                        .collect();
                    let encoded = model.boards(&packed).map_err(anyhow::Error::msg)?;
                    for (&idx, board) in indices.iter().zip(encoded) {
                        caches[idx] = Some(board);
                    }
                }
                let mut values = vec![0.; rows.len()];
                for (idx, group) in grouped
                    .into_iter()
                    .enumerate()
                    .filter(|(_, g)| !g.is_empty())
                {
                    if Instant::now() >= deadline {
                        return Ok(false);
                    }
                    let cache = caches[idx].as_ref().unwrap();
                    let queries = group
                        .iter()
                        .flat_map(|(_, r)| r.moves.iter().cloned())
                        .collect::<Vec<_>>();
                    let scores = cache.logits(&queries).map_err(anyhow::Error::msg)?;
                    let mut start = 0;
                    for (i, r) in group {
                        let end = start + r.moves.len();
                        let odds = scores[start..end]
                            .iter()
                            .map(|y| y[0])
                            .max_by(f32::total_cmp)
                            .unwrap();
                        values[i] = 1. / (1. + (-odds).exp());
                        start = end;
                    }
                }
                out.extend(values);
                Ok(true)
            };
            match score() {
                Ok(done) => done,
                Err(e) => {
                    error = Some(e);
                    false
                }
            }
        },
    );
    if let Some(e) = error {
        return Err(e);
    }
    Ok(choice)
}
