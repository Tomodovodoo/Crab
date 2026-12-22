//! Paired late-game forecasts on a sampled opponent rack and bag order.
//! Before depletion the sampled tree looks two moves ahead at the three best
//! static actions per seat. Its minimax values are perfect-information
//! estimates on that deal. Only the empty-bag solver can certify a leaf.
use super::{Choice, DrawBag, FixedObjective, Rng, State, View, best, endgame};
use crate::{
    Rack,
    klv::Klv,
    movegen::{Action, Kwg, Prepared, words},
};
use rayon::prelude::*;
use std::{collections::HashMap, time::Instant};

const FINALISTS: usize = 4;
const DEALS_PER_WORKER: usize = 64;

#[derive(Hash, PartialEq, Eq)]
struct EmptyPosition {
    board: [u8; 225],
    racks: [Rack; 2],
    margin: i32,
    scoreless: u8,
    turn: usize,
}

struct Worker<'k> {
    solver: endgame::Search<'k>,
    empty: HashMap<EmptyPosition, f64>,
    deadline: Instant,
}

fn terminal(state: &State<'_>) -> f64 {
    0.5 * f64::from(1 + (state.scores[0] - state.scores[1]).signum())
}

impl Worker<'_> {
    fn depleted(&mut self, state: &State<'_>, klv: &Klv) -> Option<f64> {
        let key = EmptyPosition {
            board: state.board,
            racks: state.racks,
            margin: state.scores[0] - state.scores[1],
            scoreless: state.scoreless,
            turn: state.turn,
        };
        if let Some(&value) = self.empty.get(&key) {
            return Some(value);
        }
        let mut end = state.clone();
        let mut draws = Rng::new(0);
        let value = loop {
            let result = self.solver.match_run::<true>(&end.reply_view(), 256);
            if Instant::now() >= self.deadline {
                return None;
            }
            if let Some(wdl) = result.outcome {
                let root = if end.turn == 0 { wdl } else { wdl.reverse() };
                break 0.5 * f64::from(1 + root as i32);
            }
            let (action, score) = if result.depth > 0 {
                result.best
            } else {
                best(end.kwg, klv, &end)
            };
            end.play(action, score, &mut draws);
            if end.terminal {
                break terminal(&end);
            }
        };
        if self.empty.len() < 8192 {
            self.empty.insert(key, value);
        }
        Some(value)
    }

    fn tree(
        &mut self,
        mut state: State<'_>,
        klv: &Klv,
        mut draws: Rng,
        depth: u8,
        mut alpha: f64,
        mut beta: f64,
    ) -> Option<f64> {
        loop {
            if Instant::now() >= self.deadline {
                return None;
            }
            if state.terminal {
                return Some(terminal(&state));
            }
            if state.bag.is_empty() {
                return self.depleted(&state, klv);
            }
            if depth > 0 {
                break;
            }
            let (action, score) = best(state.kwg, klv, &state);
            state.play(action, score, &mut draws);
        }
        let moves = words::top_k(
            &state.prepared,
            state.kwg.word_map(),
            &state.racks[state.turn],
            state.bag.len(),
            |rack| klv.leave_value(rack),
            3,
        );
        let maximize = state.turn == 0;
        let mut value = if maximize { 0.0_f64 } else { 1.0_f64 };
        for row in moves {
            let mut child = state.clone();
            let mut branch_draws = Rng::new(draws.0);
            child.play(row.action, row.score, &mut branch_draws);
            let next = self.tree(child, klv, branch_draws, depth - 1, alpha, beta)?;
            if maximize {
                value = value.max(next);
                alpha = alpha.max(value);
            } else {
                value = value.min(next);
                beta = beta.min(value);
            }
            if alpha >= beta {
                break;
            }
        }
        Some(value)
    }
}

struct Afterboard<'k> {
    board: [u8; 225],
    prepared: Prepared<'k>,
    action: Action,
    score: i32,
    used: Rack,
}

struct Contest<'a, 'k> {
    lex: &'k Kwg,
    klv: &'a Klv,
    root: &'a View,
    arms: Vec<Afterboard<'k>>,
    tiles: Vec<u8>,
    seed: u64,
}

impl Contest<'_, '_> {
    fn sample(&self, worker: &mut Worker<'_>, serial: usize) -> Option<[f64; FINALISTS]> {
        let mut rng = Rng::new((self.seed ^ 0xac04f182a4).wrapping_add(serial as u64));
        let mut pool = self.tiles.clone();
        rng.shuffle(&mut pool);
        let (held, order) = pool.split_at(self.root.opponent_rack_size);
        let mut opponent = [0; 27];
        for &tile in held {
            opponent[usize::from(tile)] += 1;
        }
        let exchange_seed = rng.next();
        let mut row = [0.; FINALISTS];
        for (i, arm) in self.arms.iter().enumerate() {
            let mut state = State {
                kwg: self.lex,
                board: arm.board,
                prepared: arm.prepared.clone(),
                racks: [self.root.rack, opponent],
                bag: DrawBag::new(order),
                scores: self.root.scores,
                turn: 0,
                scoreless: self.root.scoreless,
                terminal: false,
            };
            let mut draws = Rng::new(exchange_seed);
            let kept = state.advance(arm.action, arm.score, arm.used, &mut draws);
            let high = worker.tree(state.clone(), self.klv, Rng::new(draws.0), 2, 0., 1.)?;
            let low = state.finish_rollout(
                self.klv,
                [kept, opponent],
                &mut draws,
                5,
                Some(worker.deadline),
                None,
                FixedObjective::MatchExpectation,
            )?;
            row[i] = high - 0.5 * low;
        }
        Some(row)
    }
}

/// The index is in the incumbent's ranked field. Every credited world
/// includes all finalists. The difference is measured in root match points.
pub struct Estimate {
    pub rank: usize,
    pub worlds: usize,
    pub difference: f64,
}

/// Use the six-ply means from the broad race as a control variate for the
/// difference of two terminal forecasts. Twelve prior observations stabilize
/// a short refinement. Keep the incumbent on a tie or an interrupted pilot.
pub fn refine(
    lex: &Kwg,
    klv: &Klv,
    view: &View,
    incumbent: &Choice,
    seed: u64,
    deadline: Instant,
    max_worlds: usize,
    pool: &rayon::ThreadPool,
) -> Estimate {
    let roots = &incumbent.candidates[..FINALISTS.min(incumbent.candidates.len())];
    let mut result = Estimate {
        rank: 0,
        worlds: 0,
        difference: 0.,
    };
    if incumbent.rounds == 0 || roots.len() < 2 || Instant::now() >= deadline {
        return result;
    }
    let root = Prepared::new(lex, &view.board);
    let arms = roots
        .iter()
        .map(|row| {
            let mut board = view.board;
            let mut prepared = root.clone();
            if let Action::Place(slots) = row.action {
                State::place(lex, &mut board, &mut prepared, &slots);
            }
            Afterboard {
                board,
                prepared,
                action: row.action,
                score: row.score,
                used: row.action.consumed(),
            }
        })
        .collect();
    let tiles = view
        .unseen
        .iter()
        .enumerate()
        .flat_map(|(t, &count)| std::iter::repeat_n(t as u8, usize::from(count)))
        .collect();
    let contest = Contest {
        lex,
        klv,
        root: view,
        arms,
        tiles,
        seed,
    };
    // Capped empty searches reuse a worker's transposition table. Give fixed
    // replay one deterministic table history independent of its pool size.
    let threads = if max_worlds == usize::MAX {
        pool.current_num_threads()
    } else {
        1
    };
    let mut gaps = [0.; FINALISTS];
    // Keep the same serial prefix even when one rack with blanks costs more
    // than its neighbors. Each worker shares one endgame table across its deals and finalists.
    'waves: while result.worlds < max_worlds && Instant::now() < deadline {
        let start = result.worlds;
        let batch = (max_worlds - start).div_ceil(threads).min(DEALS_PER_WORKER);
        let wave: Vec<Vec<_>> = pool.install(|| {
            (0..threads)
                .into_par_iter()
                .map(|id| {
                    let mut worker = Worker {
                        solver: endgame::Search::new(lex, deadline),
                        empty: HashMap::new(),
                        deadline,
                    };
                    (0..batch)
                        .map(|i| start + id + i * threads)
                        .take_while(|&serial| serial < max_worlds)
                        .map_while(|serial| contest.sample(&mut worker, serial))
                        .collect()
                })
                .collect()
        });
        for i in 0..batch {
            for lane in &wave {
                let Some(row) = lane.get(i) else { break 'waves };
                for j in 1..roots.len() {
                    gaps[j] += row[j] - row[0];
                }
                result.worlds += 1;
            }
        }
    }
    if result.worlds >= 4 {
        let n = result.worlds as f64;
        for (j, row) in roots.iter().enumerate().skip(1) {
            let prior = row.mean - roots[0].mean;
            let difference = (gaps[j] + (0.5 * n + 12.) * prior) / (n + 12.);
            if difference > result.difference {
                result.rank = j;
                result.difference = difference;
            }
        }
    }
    result
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;

    #[test]
    #[ignore = "requires CRAB_KWG and CRAB_KLV"]
    fn exposed_rack_values_follow_the_root_seat() {
        let read = |key| std::fs::read(std::env::var(key).unwrap()).unwrap();
        let lex = Kwg::from_bytes(&read("CRAB_KWG")).unwrap();
        let klv = Klv::from_bytes(&read("CRAB_KLV")).unwrap();
        lex.word_map();

        // A forms AA with the center tile and goes out against Q. Its seat
        // receives the same win even if the physical seat to play is swapped.
        let mut board = [0; 225];
        board[112] = 1;
        let mut a = [0; 27];
        a[0] = 1;
        let mut q = [0; 27];
        q[16] = 1;
        let until = Instant::now() + Duration::from_secs(5);
        let mut worker = Worker {
            solver: endgame::Search::new(&lex, until),
            empty: HashMap::new(),
            deadline: until,
        };
        for (turn, racks, expected) in [(0, [a, q], 1.), (1, [q, a], 0.)] {
            let state = State {
                kwg: &lex,
                board,
                prepared: Prepared::new(&lex, &board),
                racks,
                bag: DrawBag::new(&[]),
                scores: [0; 2],
                scoreless: 0,
                terminal: false,
                turn,
            };
            assert_eq!(
                worker.tree(state.clone(), &klv, Rng::new(7), 2, 0., 1.),
                Some(expected)
            );
            assert_eq!(worker.depleted(&state, &klv), Some(expected));
        }
        assert_eq!(worker.empty.len(), 2);
    }
}
