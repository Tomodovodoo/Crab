//! Common physical draw orders for the last two or three tiles.
//!
//! Exchanges are illegal throughout this subtree. Once the ordered bag and
//! the root move are fixed, every native reply is deterministic. Repeated
//! physical copies count at full mass, but their continuations need only one
//! evaluation. Tiles refilled together on the root move are unordered.
use super::{Candidate, DrawBag, FixedObjective, Rng, State, View, count, depletion, shortlist};
use crate::{
    Rack,
    klv::Klv,
    movegen::{Action, Kwg, Prepared},
};
use rayon::prelude::*;
use std::{collections::HashMap, time::Instant};

struct World {
    opponent: Rack,
    bag: DrawBag,
}
struct Classes {
    deals: Vec<World>,
    physical: Vec<usize>,
    mass: Vec<usize>,
}
fn populations(view: &View, size: usize, seed: u64) -> Vec<Classes> {
    let pool: Vec<_> = view
        .unseen
        .iter()
        .enumerate()
        .flat_map(|(t, &n)| std::iter::repeat_n(t as u8, usize::from(n)))
        .collect();
    let population = (0..size).map(|i| pool.len() - i).product();
    let mut order: Vec<_> = (0..population).collect();
    let mut rng = Rng::new(seed);
    for i in (1..order.len()).rev() {
        let j = rng.below(i + 1);
        order.swap(i, j);
    }
    let raw: Vec<_> = (0..population)
        .map(|id| depletion::decode(id, &pool, size))
        .collect();
    // Drawing zero or one tile preserves the entire order.
    (1..=size)
        .map(|drawn| {
            let mut ids = HashMap::new();
            let mut deals = Vec::new();
            let mut physical = Vec::with_capacity(population);
            for (opponent, tiles) in &raw {
                let mut key = [0u8; 3];
                key[..size].copy_from_slice(tiles);
                key[size - drawn..size].sort_unstable();
                let id = *ids.entry(key).or_insert_with(|| {
                    deals.push(World {
                        opponent: *opponent,
                        bag: DrawBag::new(&key[..size]),
                    });
                    deals.len() - 1
                });
                physical.push(id);
            }
            let mut mass = vec![0; deals.len()];
            for &id in &physical {
                mass[id] += 1;
            }
            let physical = order.iter().map(|&i| physical[i]).collect();
            Classes {
                deals,
                physical,
                mass,
            }
        })
        .collect()
}

struct Arm<'k> {
    row: Candidate,
    board: [u8; 225],
    prepared: Prepared<'k>,
    used: Rack,
    class: usize,
    values: Vec<Option<f64>>,
    total: f64,
}

pub struct Forecast {
    pub candidates: Vec<Candidate>,
    pub rounds: usize,
    pub population: usize,
    pub evaluations: usize,
}

/// The returned means all use precisely the same completed physical prefix.
/// A full prefix integrates the six-ply policy over every possible order.
pub fn search(
    kwg: &Kwg,
    klv: &Klv,
    view: &View,
    seed: u64,
    until: Instant,
    workers: &rayon::ThreadPool,
) -> Forecast {
    search_field(
        kwg,
        klv,
        view,
        seed,
        until,
        workers,
        shortlist(kwg, klv, view, 64),
    )
}
fn search_field(
    kwg: &Kwg,
    klv: &Klv,
    view: &View,
    seed: u64,
    until: Instant,
    workers: &rayon::ThreadPool,
    field: Vec<Candidate>,
) -> Forecast {
    let size = count(&view.unseen) - view.opponent_rack_size;
    assert!((2..=3).contains(&size));
    let classes = populations(view, size, seed);
    let population = classes[0].physical.len();
    let root = Prepared::new(kwg, &view.board);
    let mut arms: Vec<_> = field
        .into_iter()
        .map(|row| {
            let used = row.action.consumed();
            let class = count(&used).clamp(1, size) - 1;
            let mut prepared = root.clone();
            let mut board = view.board;
            if let Action::Place(slots) = row.action {
                State::place(kwg, &mut board, &mut prepared, &slots);
            }
            Arm {
                row,
                used,
                class,
                board,
                prepared,
                values: vec![None; classes[class].deals.len()],
                total: 0.,
            }
        })
        .collect();
    let mut rounds = 0;
    while rounds < population && Instant::now() < until {
        let end = if rounds == 0 {
            1
        } else {
            (rounds + 8).min(population)
        };
        let complete = workers.install(|| {
            arms.par_iter_mut().all(|arm| {
                let group = &classes[arm.class];
                for &id in &group.physical[rounds..end] {
                    if arm.values[id].is_some() {
                        continue;
                    }
                    if Instant::now() >= until {
                        return false;
                    }
                    let d = &group.deals[id];
                    let mut state = State {
                        kwg,
                        racks: [view.rack, d.opponent],
                        bag: d.bag,
                        board: arm.board,
                        prepared: arm.prepared.clone(),
                        scores: view.scores,
                        turn: 0,
                        scoreless: view.scoreless,
                        terminal: false,
                    };
                    let mut draws = Rng::new(0);
                    let kept = state.advance(arm.row.action, arm.row.score, arm.used, &mut draws);
                    let Some(mp) = state.finish_rollout(
                        klv,
                        [kept, d.opponent],
                        &mut draws,
                        5,
                        Some(until),
                        None,
                        FixedObjective::MatchExpectation,
                    ) else {
                        return false;
                    };
                    arm.values[id] = Some(mp);
                }
                true
            })
        });
        if !complete || Instant::now() >= until {
            break;
        }
        for arm in &mut arms {
            for &id in &classes[arm.class].physical[rounds..end] {
                arm.total += arm.values[id].unwrap();
            }
        }
        rounds = end;
    }
    let evaluations = arms.iter().map(|a| a.values.iter().flatten().count()).sum();
    let mut candidates: Vec<_> = arms
        .into_iter()
        .map(|mut a| {
            a.row.samples = rounds as u64;
            if rounds == population {
                // All complete searches use the same summation order regardless of
                // which physical prefix got sampled first.
                a.row.mean = a
                    .values
                    .iter()
                    .zip(&classes[a.class].mass)
                    .map(|(v, &n)| v.unwrap() * n as f64)
                    .sum::<f64>()
                    / population as f64;
            } else if rounds != 0 {
                a.row.mean = a.total / rounds as f64
            }
            a.row
        })
        .collect();
    candidates.sort_by(|a, b| b.mean.total_cmp(&a.mean));
    Forecast {
        candidates,
        rounds,
        population,
        evaluations,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn repeated_physical_tiles_keep_their_mass() {
        let mut unseen = [0; 27];
        unseen[0] = 2;
        unseen[1] = 1;
        let view = View {
            board: [0; 225],
            rack: [0; 27],
            unseen,
            opponent_rack_size: 1,
            scores: [0, 0],
            scoreless: 0,
            last: None,
        };
        let groups = populations(&view, 2, 5);
        assert_eq!(groups[0].mass, vec![2, 2, 2]);
        let mut masses = groups[1].mass.clone();
        masses.sort_unstable();
        assert_eq!(masses, vec![2, 4]);
        for (serial, &ordered) in groups[0].physical.iter().enumerate() {
            let together = groups[1].physical[serial];
            assert_eq!(
                groups[0].deals[ordered].opponent,
                groups[1].deals[together].opponent
            );
            let mut tiles = groups[0].deals[ordered].bag.to_vec();
            tiles.sort_unstable();
            assert_eq!(tiles.as_slice(), &*groups[1].deals[together].bag);
        }
    }
    #[test]
    #[ignore = "requires CRAB_KWG and CRAB_KLV English NWL23 assets"]
    fn two_tile_means_match_every_ordered_physical_pair() {
        let read = |name| std::fs::read(std::env::var(name).unwrap()).unwrap();
        let kwg = Kwg::from_bytes(&read("CRAB_KWG")).unwrap();
        let klv = Klv::from_bytes(&read("CRAB_KLV")).unwrap();
        let board=*b"OUTWeAR0000000J00000HEADFUL00O00COXA0REE0000L000PI00CERIA00T0000000U00FEODs00000ZEALS000000000000TI0000000000000EN00000000Q0GRADED000000VOGIE00NO0000000P0GIES0T0000000HM000KAY0000000SI000EW000000000R000A0000000VOMIT00N0000000";
        let board = board.map(|c| match c {
            b'0' => 0,
            _ => (c.to_ascii_uppercase() - b'A' + 1) | (u8::from(c.is_ascii_lowercase()) << 7),
        });
        let mut rack = [0; 27];
        for &c in b"BBILNRU" {
            rack[if c == b'?' { 26 } else { usize::from(c - b'A') }] += 1;
        }
        let mut unseen = crate::referee::DISTRIBUTION;
        for &c in &board {
            if c != 0 {
                unseen[if c & 128 != 0 { 26 } else { usize::from(c - 1) }] -= 1;
            }
        }
        for (n, k) in unseen.iter_mut().zip(rack) {
            *n -= k;
        }
        let v = View {
            board,
            rack,
            unseen,
            opponent_rack_size: 7,
            scores: [409, 302],
            scoreless: 0,
            last: None,
        };
        let pool: Vec<_> = unseen
            .iter()
            .enumerate()
            .flat_map(|(t, &n)| std::iter::repeat_n(t as u8, usize::from(n)))
            .collect();
        assert_eq!(pool.len(), 9);
        let mut field = shortlist(&kwg, &klv, &v, 64);
        if !field.iter().any(|m| m.action == Action::Pass) {
            field.push(Candidate {
                action: Action::Pass,
                score: 0,
                prior: 0.,
                samples: 0,
                mean: 0.,
            });
        }
        assert!(field.iter().any(|r| count(&r.action.consumed()) == 1));
        let until = Instant::now() + std::time::Duration::from_secs(30);
        let workers = rayon::ThreadPoolBuilder::new()
            .num_threads(2)
            .build()
            .unwrap();
        let a = search_field(&kwg, &klv, &v, 3, until, &workers, field.clone());
        let b = search_field(&kwg, &klv, &v, 5487, until, &workers, field.clone());
        assert_eq!((a.rounds, b.rounds, a.population), (72, 72, 72));
        let root = Prepared::new(&kwg, &v.board);
        let mut sums = vec![0.; field.len()];
        for (i, &x) in pool.iter().enumerate() {
            for (j, &y) in pool.iter().enumerate() {
                if i == j {
                    continue;
                }
                let mut other = unseen;
                other[x as usize] -= 1;
                other[y as usize] -= 1;
                let state = State {
                    kwg: &kwg,
                    board,
                    prepared: root.clone(),
                    racks: [rack, other],
                    bag: DrawBag::new(&[x, y]),
                    scores: v.scores,
                    turn: 0,
                    scoreless: v.scoreless,
                    terminal: false,
                };
                for (sum, m) in sums.iter_mut().zip(&field) {
                    let mut state = state.clone();
                    let mut rng = Rng::new((9 * i + j) as u64);
                    let me = state.play(m.action, m.score, &mut rng);
                    *sum += state
                        .finish_rollout(
                            &klv,
                            [me, other],
                            &mut rng,
                            5,
                            None,
                            None,
                            FixedObjective::MatchExpectation,
                        )
                        .unwrap();
                }
            }
        }
        for (x, y) in a.candidates.iter().zip(&b.candidates) {
            let slot = field
                .iter()
                .position(|m| m.action == x.action && m.score == x.score)
                .unwrap();
            assert_eq!(
                (x.action, x.score, x.mean.to_bits()),
                (y.action, y.score, y.mean.to_bits())
            );
            assert!((x.mean - sums[slot] / 72.).abs() < 1e-12);
        }
        assert!(a.evaluations < 72 * field.len());
        let short = search_field(&kwg, &klv, &v, 3, Instant::now(), &workers, field.clone());
        assert_eq!(short.rounds, 0);
        assert_eq!(short.candidates[0].action, field[0].action);
    }
}
