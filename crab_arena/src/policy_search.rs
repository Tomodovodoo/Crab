//! Encode every public root afterboard once and gather move scores from it
//! throughout the common-world race. Only the first opponent policy changes.
use anyhow::Result;
use crab_core::{
    klv::Klv,
    lanes::apply_place,
    movegen::{Action, Kwg, Prepared, words},
    player::{
        Candidate, Choice, View,
        cutoff::{self, Allocation, Evaluation, RolloutSchedule},
    },
};
use crab_inference::{searched_reply::Query, spatial::Net};
use std::time::Instant;

fn cached_replies(
    net: &Net,
    lex: &Kwg,
    klv: &Klv,
    view: &View,
    field: Vec<Candidate>,
    seed: u64,
    until: Instant,
    max_rounds: u64,
    pool: &rayon::ThreadPool,
) -> Result<Choice> {
    let boards: Vec<_> = field
        .iter()
        .map(|c| {
            let after = match c.action {
                Action::Place(s) => apply_place(&view.board, &s),
                _ => view.board,
            };
            Query::public_cells(&Prepared::new(lex, &after), &after)
        })
        .collect();
    let maps = net.public_move_maps(&boards).map_err(anyhow::Error::msg)?;
    let reply = |i: usize, p: &Prepared<'_>, rack: &crab_core::Rack, bag: usize| {
        // Limit the influence of a noisy student to three equity points either
        // way. Adding three to every cost gives an admissible static bound.
        let best = words::best_penalized_klv(p, rack, bag, klv, 3., |action| {
            (maps[i].danger(action) + 3.).clamp(0., 6.)
        });
        (best.action, best.score)
    };
    Ok(cutoff::search_batched(
        lex,
        klv,
        view,
        field,
        seed,
        until,
        max_rounds,
        pool,
        RolloutSchedule {
            batch_size: 256,
            total_plies: 6,
            allocation: Allocation::SuccessiveHalving,
        },
        Evaluation::FirstReply(&reply),
        |_, _| (),
        |_: &[()], _, _| unreachable!(),
    ))
}

/// Root selection and the timed race, shared by the playing actor and position judge.
pub fn turn(
    net: &Net,
    lex: &Kwg,
    klv: &Klv,
    v: &View,
    bag: usize,
    cached: bool,
    seed: u64,
    until: Instant,
    max_rounds: u64,
    workers: &rayon::ThreadPool,
) -> Result<(Choice, [(Action, i32); 2])> {
    let (field, direct) = root_field(net, lex, klv, v, bag)?;
    let choice = if cached {
        cached_replies(net, lex, klv, v, field, seed, until, max_rounds, workers)?
    } else {
        cutoff::search_deep_field(lex, klv, v, field, seed, until, max_rounds, workers)
    };
    Ok((choice, direct))
}

/// Ordered union and each selector's first move.
pub fn root_field(
    net: &Net,
    lex: &Kwg,
    klv: &Klv,
    v: &View,
    bag: usize,
) -> Result<(Vec<Candidate>, [(Action, i32); 2])> {
    let moves = crab_core::movegen::generate(lex, &v.board, &[v.rack], bag);
    let eq = crate::root_field::root_equity(klv, &v.rack, &moves);
    let actions: Vec<_> = moves.iter().map(|m| m.action).collect();
    let danger = net
        .dangers(&Query::new(lex, v), &actions)
        .map_err(anyhow::Error::msg)?;
    let score: Vec<_> = eq.iter().zip(danger).map(|(a, b)| a - b).collect();
    anyhow::ensure!(score.iter().all(|x| x.is_finite()));
    let field = crate::root_field::shortlist_by_equity(&moves, &eq, &eq, &score, 16);
    let neural = (0..moves.len())
        .max_by(|&a, &b| {
            score[a]
                .total_cmp(&score[b])
                .then(actions[b].cmp(&actions[a]))
        })
        .expect("legal field");
    let direct = [
        (field[0].action, field[0].score),
        (moves[neural].action, moves[neural].score),
    ];
    Ok((field, direct))
}

/// Price a distributional correction once for each move in the union, then
/// rank on the native four-reply mean plus the predicted change under search.
pub fn distribution_turn(
    admission: &Net,
    outcome: Option<&mut Net>,
    lex: &Kwg,
    klv: &Klv,
    v: &View,
    bag: usize,
    seed: u64,
    until: Instant,
    max_rounds: u64,
    workers: &rayon::ThreadPool,
) -> Result<(Choice, [(Action, i32); 2])> {
    use crab_inference::spatial::distribution::OutcomeInput;
    let (field, direct) = root_field(admission, lex, klv, v, bag)?;
    let delta = if let Some(net) = outcome {
        let rows: Vec<_> = field.iter().map(|c| OutcomeInput::new(lex, v, c)).collect();
        let refs: Vec<_> = rows.iter().collect();
        let outputs = net.score_afterboards(&refs).map_err(anyhow::Error::msg)?;
        outputs.iter().map(|p| p.searched_mp - p.native_mp).collect()
    } else {
        vec![0.; field.len()]
    };
    let choice = cutoff::search_batched(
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
            total_plies: 5,
            allocation: Allocation::SuccessiveHalving,
        },
        Evaluation::RootCorrection(&delta),
        |_, _| (),
        |_: &[()], _, _| unreachable!(),
    );
    Ok((choice, direct))
}
