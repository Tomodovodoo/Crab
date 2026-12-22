//! A single public reply for every possible last tile of one opposing rack.
use super::{View, count, endgame};
use crate::{
    klv::Klv,
    movegen::{Action, Kwg},
};
use std::time::Instant;

struct Response {
    slots: [u16; 7],
    score: i32,
    // Root-player half points. The sentinel leaves both outcomes possible.
    half: [Option<i8>; 27],
}

pub(in crate::player) struct Defense {
    field: usize,
    responses: Option<Vec<Response>>,
}
impl Defense {
    pub(in crate::player) fn new(field: usize) -> Self {
        Self {
            field,
            responses: None,
        }
    }

    pub(in crate::player) fn tighten(
        &mut self,
        lex: &Kwg,
        klv: &Klv,
        v: &View,
        bag: &[u8],
        search: &mut endgame::Search<'_>,
        cap: u64,
        width: usize,
        until: Instant,
        mut upper: i64,
    ) -> (i64, u64) {
        if upper == 0 || Instant::now() >= until {
            return (upper, 0);
        }
        let responses = self.responses.get_or_insert_with(|| {
            crate::player::shortlist(lex, klv, v, self.field)
                .into_iter()
                .filter_map(|c| {
                    let Action::Place(slots) = c.action else {
                        return None;
                    };
                    Some(Response {
                        slots,
                        score: c.score,
                        half: [None; 27],
                    })
                })
                .collect()
        });
        let mut nodes = 0;
        for r in responses.iter_mut().take(width) {
            if upper == 0 || Instant::now() >= until {
                break;
            }
            // Known root wins and ties are unavoidable even if all open cells lose.
            if bag
                .iter()
                .map(|&t| i64::from(r.half[t as usize].unwrap_or(0)))
                .sum::<i64>()
                >= upper
            {
                continue;
            }
            let board = crate::lanes::apply_place(&v.board, &r.slots);
            let mut prepared = search.root(board);
            let used = Action::Place(r.slots).consumed();
            for (i, &last) in bag.iter().enumerate() {
                if Instant::now() >= until {
                    break;
                }
                let t = usize::from(last);
                if (i > 0 && bag[i - 1] == last) || r.half[t].is_some() {
                    continue;
                }
                let mut own = v.unseen;
                own[t] -= 1;
                let mut other = std::array::from_fn(|k| v.rack[k] - used[k]);
                other[t] += 1;
                let child = View {
                    board,
                    rack: own,
                    unseen: other,
                    opponent_rack_size: count(&other),
                    scores: [v.scores[1], v.scores[0] + r.score],
                    scoreless: if r.score == 0 { v.scoreless + 1 } else { 0 },
                    last: None,
                };
                let outcome = if child.scoreless == 6 {
                    let spread = child.scores[0] - child.scores[1] - crate::player::points(&own)
                        + crate::player::points(&other);
                    Some(spread.cmp(&0))
                } else {
                    let result = search.prove_on(&mut prepared, &child, cap);
                    nodes += result.nodes;
                    result.outcome
                };
                r.half[t] = outcome.map(|w| 1 + w as i8);
            }
            // Minimize only after averaging the same reply over every physical last tile.
            let bound = bag
                .iter()
                .map(|&t| i64::from(r.half[t as usize].unwrap_or(2)))
                .sum();
            upper = upper.min(bound);
        }
        (upper, nodes)
    }
}
