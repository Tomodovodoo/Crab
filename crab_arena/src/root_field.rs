//! Shared classical and neural admission over a legally generated move field.
use crab_core::{klv::Klv, player::Candidate};

/// Extend the neural/classical union with up to four distinct native finalists.
/// Native samples belong to a different search and must not enter the new backup.
pub fn include_native_finalists(field: &mut Vec<Candidate>, ranked: &[Candidate]) -> usize {
    let before = field.len();
    for c in ranked.iter().take(4) {
        if !field.iter().any(|m| m.action == c.action) {
            field.push(Candidate {
                samples: 0,
                mean: 0.,
                ..c.clone()
            });
        }
    }
    field.len() - before
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[ignore = "requires CRAB_KWG and CRAB_KLV"]
    fn all_native_finalists_survive_with_fresh_statistics() {
        use crab_core::{
            Seat,
            movegen::Kwg,
            player::{View, cutoff},
            referee::Referee,
        };
        use std::time::{Duration, Instant};
        let read = |env| std::fs::read(std::env::var(env).unwrap()).unwrap();
        let lex = Kwg::from_bytes(&read("CRAB_KWG")).unwrap();
        let klv = Klv::from_bytes(&read("CRAB_KLV")).unwrap();
        let game = Referee::new(55256);
        let view = View::of(&game.observation(Seat::First));
        let workers = rayon::ThreadPoolBuilder::new()
            .num_threads(1)
            .build()
            .unwrap();
        let reference = cutoff::search_deep(
            &lex,
            &klv,
            &view,
            211,
            Instant::now() + Duration::from_secs(60),
            4,
            &workers,
        );
        assert_eq!(reference.rounds, 4);
        let ranked = &reference.candidates;
        let mut field = vec![ranked[1].clone(), ranked[4].clone()];
        assert_eq!(include_native_finalists(&mut field, ranked), 3);
        assert_eq!(include_native_finalists(&mut field, ranked), 0);
        assert_eq!(field[0].action, ranked[1].action);
        assert_eq!(field[1].action, ranked[4].action);
        assert_eq!(field[2].action, reference.action);
        assert!(ranked[..4].iter().all(|c| {
            field
                .iter()
                .any(|m| m.action == c.action && m.score == c.score)
        }));
        assert!(field[2..].iter().all(|c| c.samples == 0 && c.mean == 0.));
    }
}

pub fn root_equity(
    klv: &Klv,
    rack: &crab_core::Rack,
    moves: &[crab_core::movegen::PackedMove],
) -> Vec<f32> {
    let mut equity = klv
        .packed_leave_values(rack, 0, moves)
        .expect("root rows are legal for the acting rack");
    for (value, m) in equity.iter_mut().zip(moves) {
        *value += m.score as f32;
    }
    equity
}

pub fn shortlist_by_equity(
    moves: &[crab_core::movegen::PackedMove],
    equity: &[f32],
    logits: &[f32],
    admit: &[f32],
    k: usize,
) -> Vec<Candidate> {
    let top = |values: &[f32]| {
        let mut indices: Vec<_> = (0..values.len()).collect();
        let rank = |a: &usize, b: &usize| {
            values[*b]
                .total_cmp(&values[*a])
                .then_with(|| moves[*a].action.cmp(&moves[*b].action))
        };
        if indices.len() > k {
            indices.select_nth_unstable_by(k, rank);
            indices.truncate(k);
        }
        indices.sort_unstable_by(rank);
        indices
    };
    // If time expires before one full round, keep the equity leader.
    // Both rankings contribute their entire top K to the same search.
    let mut indices = top(equity);
    for row in top(admit) {
        if !indices.contains(&row) {
            indices.push(row);
        }
    }
    indices
        .into_iter()
        .map(|i| {
            let m = &moves[i];
            Candidate {
                action: m.action,
                score: m.score,
                prior: logits[i],
                samples: 0,
                mean: 0.0,
            }
        })
        .collect()
}
