//! One placement leaves the last tile. Expose it to the opponent, enumerate
//! every legal response, and count unresolved continuations against the mover.
use super::*;
use crab_core::{
    klv::Klv,
    movegen::{Prepared, best::exhaustive},
};

fn wdl(lex: &Kwg, child: &View, time: Duration, root_turn: bool) -> Option<i64> {
    let result = endgame::solve_match_capped(lex, child, Instant::now() + time, 1_048_576);
    result
        .outcome
        .map(|w| 1 + if root_turn { w } else { w.reverse() } as i64)
}

pub(super) fn check(
    lex: &Kwg,
    klv: &Klv,
    root: &Root,
    v: &View,
    arms: &[Candidate; 2],
    pool: &rayon::ThreadPool,
    time: Duration,
) {
    let [waiting, draining] = arms;
    assert_eq!(root.arms[0].slots.len() + 1, root.bag);
    assert!(root.arms[1].slots.len() >= root.bag);
    // Both root moves reset the pass count, so no response can end the game on six zeros.
    assert!(waiting.score > 0 && draining.score > 0);
    let Action::Place(wait_slots) = waiting.action else {
        unreachable!()
    };
    let Action::Place(drain_slots) = draining.action else {
        unreachable!()
    };
    let after = apply_place(&v.board, &wait_slots);
    let directly_empty = apply_place(&v.board, &drain_slots);
    let prepared = Prepared::new(lex, &after);
    let (claimed_lo, fresh_lo, claimed_hi, fresh_hi, population) = pool.install(|| {
        root.classes
            .par_iter()
            .map(|class| {
                let held = rack(&class.held);
                let bag: Rack = std::array::from_fn(|t| v.unseen[t] - held[t]);
                let filled = |c: &Candidate| {
                    let used = c.action.consumed();
                    std::array::from_fn(|t| v.rack[t] - used[t] + bag[t])
                };
                let direct_hand: Rack = filled(draining);
                let empty = View {
                    board: directly_empty,
                    rack: held,
                    unseen: direct_hand,
                    opponent_rack_size: direct_hand.iter().map(|&k| usize::from(k)).sum(),
                    scores: [v.scores[1], v.scores[0] + draining.score],
                    scoreless: 0,
                    last: None,
                };
                let recorded = class.half_points[1];
                let solved = wdl(lex, &empty, time, false);
                if let (Some(a), Some(b)) = (recorded, solved) {
                    assert_eq!(a, b);
                }
                let mut lower = 0;
                let mut claimed = 0;
                let moves = generate(lex, &after, &[held], 1);
                assert!(moves.iter().any(|r| r.action == Action::Pass));
                let mut seen = [false; 27];
                for &(tile, target) in &class.floor {
                    assert!((1..=2).contains(&target) && bag[tile] > 0 && !seen[tile]);
                    seen[tile] = true;
                    let mut hand = filled(waiting);
                    hand[tile] -= 1;
                    // After a pass the mover still cannot see the last tile. Its
                    // response is a function only of its own rack and public board.
                    let after_pass = exhaustive(&prepared, &hand, 1, |kept| klv.leave_value(kept));
                    let mut minimum = 2;
                    for row in &moves {
                        let (actor, opponent, mv, scores, root_turn) = match row.action {
                            Action::Pass => (
                                hand,
                                held,
                                after_pass.action,
                                [v.scores[1], v.scores[0] + waiting.score + after_pass.score],
                                false,
                            ),
                            Action::Place(_) => (
                                held,
                                hand,
                                row.action,
                                [v.scores[0] + waiting.score, v.scores[1] + row.score],
                                true,
                            ),
                            Action::Exchange(_) => unreachable!("no exchanges with one tile left"),
                        };
                        let Action::Place(slots) = mv else {
                            minimum = 0;
                            break;
                        };
                        let used = mv.consumed();
                        let mut refilled: Rack = std::array::from_fn(|t| actor[t] - used[t]);
                        refilled[tile] += 1;
                        let child = View {
                            board: apply_place(&after, &slots),
                            rack: opponent,
                            unseen: refilled,
                            opponent_rack_size: refilled.iter().map(|&k| usize::from(k)).sum(),
                            scores,
                            scoreless: if root_turn {
                                u8::from(row.score == 0)
                            } else {
                                2 * u8::from(after_pass.score == 0)
                            },
                            last: None,
                        };
                        if let Some(w) = wdl(lex, &child, time, root_turn) {
                            assert!(
                                w >= target,
                                "rack {} tile {tile} reply {:?}",
                                class.held,
                                row.action
                            );
                            minimum = minimum.min(w);
                        } else {
                            minimum = 0;
                            break;
                        }
                    }
                    let mass = class.mass * i64::from(bag[tile]);
                    lower += mass * minimum;
                    claimed += mass * target;
                }
                (
                    claimed,
                    lower,
                    class.mass * recorded.unwrap_or(2),
                    class.mass * solved.unwrap_or(2),
                    class.mass,
                )
            })
            .reduce(
                || (0, 0, 0, 0, 0),
                |a, b| (a.0 + b.0, a.1 + b.1, a.2 + b.2, a.3 + b.3, a.4 + b.4),
            )
    });
    let scale = root.bag as i64;
    let den = 2 * population * scale;
    assert!(claimed_lo > claimed_hi * scale);
    println!(
        "{} stored >= {claimed_lo} vs <= {} / {den}; fresh >= {fresh_lo} vs <= {} / {den}; separated={}",
        root.seed,
        claimed_hi * scale,
        fresh_hi * scale,
        fresh_lo > fresh_hi * scale
    );
}
