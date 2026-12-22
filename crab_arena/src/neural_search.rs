use crab_core::{
    Observation, Seat,
    movegen::{Action, Kwg, PackedMove},
    player::{Candidate, Choice},
    referee::{Draw, Public, Referee, scalar_board},
};
use crab_inference::{
    gpu::{Afterboard, Client, Submit},
    net2,
};
use rand::{RngCore, SeedableRng, rngs::StdRng};
use std::{
    sync::Arc,
    time::{Duration, Instant},
};

const WORLDS: usize = 8;

/// The value head observes the next player. Winning for them is losing for the root.
fn root_points(logits: [f32; 3]) -> f64 {
    let max = logits.into_iter().fold(f32::NEG_INFINITY, f32::max);
    let [w, d, l] = logits.map(|x| f64::from(x - max).exp());
    (l + 0.5 * d) / (w + d + l)
}

/// Score the same eight deals for every candidate. A value-only leaf needs
/// the board and private query; pass provides one legal packed row shared by
/// every world, independent of the rack. Its policy score is unused.
pub fn choose(
    client: &Client,
    lex: &Kwg,
    obs: &Observation<'_, Public, Vec<Draw>>,
    deadline: Instant,
    seed: u64,
    mut candidates: Vec<Candidate>,
) -> Choice {
    let actor = obs.public.turn;
    let mut rng = StdRng::seed_from_u64(seed);
    let mut worlds_seen = 0;
    let mut batch_cost = Duration::ZERO;
    while candidates.len() > 1 && deadline.saturating_duration_since(Instant::now()) > batch_cost {
        let start = Instant::now();
        let worlds: Vec<_> = (0..WORLDS)
            .map(|_| {
                Referee::sample_hidden(obs.public, obs.own.rack, obs.bag_size, rng.next_u64())
                    .expect("valid actor view")
            })
            .collect();
        let mut points = vec![0.0; candidates.len()];
        let mut pending = Vec::new();
        let mut finished = true;
        for (i, candidate) in candidates.iter().enumerate() {
            if Instant::now() >= deadline {
                finished = false;
                break;
            }
            let mut board = None;
            let mut racks = Vec::with_capacity(WORLDS);
            let mut features = Vec::with_capacity(WORLDS);
            let action =
                crab_core::referee::Action::try_from(candidate.action).expect("legal root action");
            for world in &worlds {
                let mut child = world.clone();
                child
                    .play(action.clone(), |w| lex.contains_word(w))
                    .expect("generated move");
                let next_seat = if actor == 0 {
                    Seat::Second
                } else {
                    Seat::First
                };
                let next = child.observation(next_seat);
                let p = next.public;
                if p.terminal {
                    points[i] += match p.scores[actor].cmp(&p.scores[1 - actor]) {
                        std::cmp::Ordering::Greater => 1.0,
                        std::cmp::Ordering::Equal => 0.5,
                        std::cmp::Ordering::Less => 0.0,
                    };
                    continue;
                }
                board.get_or_insert_with(|| scalar_board(&p.board));
                racks.push(next.own.rack);
                features.push(net2::private_features(
                    &next.own.rack,
                    &next.unseen,
                    next.bag_size,
                    next.opponent_rack_size,
                    [p.scores[1 - actor], p.scores[actor]],
                    p.scoreless,
                    true,
                ));
            }
            if let Some(board) = board {
                let row = PackedMove {
                    action: Action::Pass,
                    score: 0,
                    consumed: [0; 27],
                    worlds: (1u64 << racks.len()) - 1,
                };
                let request = client
                    .submit_observed(
                        &Arc::new(Afterboard {
                            board,
                            moves: vec![row],
                        }),
                        &Arc::new(racks),
                        &Arc::new(features),
                        Submit {
                            heads: true,
                            flush: true,
                            dispatch_by: Some(deadline),
                            ..Default::default()
                        },
                    )
                    .expect("GPU engine closed");
                pending.push((i, request));
            }
        }
        for (i, reply) in pending {
            for h in reply.wait().heads {
                points[i] += root_points(h.wdl);
            }
        }
        if !finished {
            break;
        }
        for (candidate, sum) in candidates.iter_mut().zip(points) {
            let old = candidate.samples as f64 * candidate.mean;
            candidate.samples += WORLDS as u64;
            candidate.mean = (old + sum) / candidate.samples as f64;
        }
        worlds_seen += WORLDS as u64;
        batch_cost = start.elapsed();
    }
    // Stable sorting preserves the root ranking for exact ties and expired budgets.
    candidates.sort_by(|a, b| b.mean.total_cmp(&a.mean));
    Choice {
        action: candidates[0].action,
        score: candidates[0].score,
        candidates,
        rounds: worlds_seen,
        challenge: None,
        belief: None,
    }
}
