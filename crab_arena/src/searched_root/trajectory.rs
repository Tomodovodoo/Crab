//! Screen a policy/equity union on common native worlds, then compare close
//! finalists after one greedy opponent reply on fresh common deals.
use super::scorer::rollout_observation;
use anyhow::{Result, ensure};
use crab_core::{
    klv::Klv,
    movegen::Kwg,
    player::{Candidate, Choice, View, cutoff},
};
use crab_inference::lane::{OUTPUT, SearchedScorer, trajectory::match_points};
use std::{
    path::Path,
    time::{Duration, Instant},
};

#[derive(Default)]
pub struct Work {
    pub finalists: usize,
    pub worlds: u64,
    pub rows: usize,
    pub batches: usize,
    pub scoring: Duration,
    pub native_rank: usize,
}

pub struct Scorer {
    model: SearchedScorer,
    raw: Vec<f32>,
    // Compare like-sized submissions across turns, including host staging and readback.
    batch_cost: [Duration; 6],
}

impl Scorer {
    pub fn load(path: &Path) -> Result<Self> {
        Ok(Self {
            model: SearchedScorer::load_trajectory(path).map_err(anyhow::Error::msg)?,
            raw: Vec::new(),
            batch_cost: [Duration::ZERO; 6],
        })
    }

    pub fn search(
        &mut self,
        lex: &Kwg,
        klv: &Klv,
        v: &View,
        field: Vec<Candidate>,
        seed: u64,
        deadline: Instant,
        rounds: u64,
        workers: &rayon::ThreadPool,
    ) -> Result<(Choice, Work)> {
        let mut work = Work {
            native_rank: 1,
            ..Work::default()
        };
        let now = Instant::now();
        let screen_until = if rounds == u64::MAX {
            now + deadline.saturating_duration_since(now) / 2
        } else {
            deadline
        };
        let screen_rounds = rounds.min(24);
        let mut screen = cutoff::search_deep_field(
            lex,
            klv,
            v,
            field,
            seed,
            screen_until,
            screen_rounds,
            workers,
        );
        ensure!(
            rounds == u64::MAX || screen.rounds == screen_rounds,
            "incomplete fixed-work screen"
        );
        let leader = &screen.candidates[0];
        let finalists: Vec<_> = screen
            .candidates
            .iter()
            .take(4)
            .take_while(|c| leader.mean - c.mean <= 0.04)
            .cloned()
            .collect();
        if finalists.len() < 2 || screen.rounds == 0 {
            return Ok((screen, work));
        }
        if Instant::now() >= deadline {
            ensure!(rounds == u64::MAX, "fixed-work finalist budget expired");
            return Ok((screen, work));
        }
        work.finalists = finalists.len();
        let mut error = None;
        let refined = cutoff::search_public_afterboards(
            lex,
            klv,
            v,
            finalists,
            seed ^ 0xca4b_2062,
            deadline,
            rounds,
            workers,
            cutoff::RolloutSchedule {
                batch_size: 32,
                total_plies: 2,
                allocation: cutoff::Allocation::Confidence,
            },
            |v, a, s, board| {
                (
                    rollout_observation(v, a, s, board).expect("legal finalist reply"),
                    v.scores[0] + s - v.scores[1],
                )
            },
            |rows, until, output| {
                let start = Instant::now();
                let bucket = rows.len().next_power_of_two().ilog2() as usize;
                if until.saturating_duration_since(start) <= self.batch_cost[bucket] {
                    return false;
                }
                let obs: Vec<_> = rows.iter().map(|(obs, _)| obs.clone()).collect();
                self.raw.clear();
                if let Err(e) = self.model.predict(&obs, &mut self.raw) {
                    error = Some(anyhow::anyhow!(e));
                    return false;
                }
                if self.raw.len() != rows.len() * OUTPUT || !self.raw.iter().all(|v| v.is_finite())
                {
                    error = Some(anyhow::anyhow!("invalid trajectory logits"));
                    return false;
                }
                output.extend(
                    self.raw
                        .chunks_exact(OUTPUT)
                        .zip(rows)
                        .map(|(y, (_, margin))| match_points(y, *margin)),
                );
                let elapsed = start.elapsed();
                self.batch_cost[bucket] = elapsed;
                work.rows += rows.len();
                work.batches += 1;
                work.scoring += elapsed;
                Instant::now() < until
            },
        );
        if let Some(e) = error {
            return Err(e);
        }
        work.worlds = refined.rounds;
        ensure!(
            rounds == u64::MAX || refined.rounds == rounds,
            "incomplete fixed-work finalist replay"
        );
        // Keep the native winner on partial or very short comparisons.
        if refined.rounds >= 4 && work.rows > 0 {
            let winner = screen
                .candidates
                .iter()
                .position(|c| c.action == refined.action)
                .unwrap();
            work.native_rank = winner + 1;
            screen.candidates[..=winner].rotate_right(1);
            screen.action = refined.action;
            screen.score = refined.score;
        }
        Ok((screen, work))
    }
}
