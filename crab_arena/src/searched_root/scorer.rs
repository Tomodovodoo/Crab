//! Full-resolution root estimates for candidates already admitted by the engine.
use super::root_input;
use crate::factual::Input;
use anyhow::{Context, Result, ensure};
use crab_core::{
    klv::Klv,
    movegen::{self, Action, Kwg, PackedMove, Prepared},
    player::{Candidate, Choice, View, cutoff},
};
use crab_inference::{
    afterboard,
    lane::{OUTPUT, Observation, SearchedScorer},
};
use std::{
    path::Path,
    time::{Duration, Instant},
};

pub fn observation(lex: &Kwg, before: &[u8], after: &[u8], context: &[f32]) -> Result<Observation> {
    let before = before.try_into().context("before squares")?;
    let after = after.try_into().context("after squares")?;
    Observation::public_afterboard(afterboard::cells(lex, after, before), context.try_into()?)
        .map_err(anyhow::Error::msg)
}

pub struct Estimate {
    pub match_points: f64,
    pub terminal_margin: f64,
    pub terminal_sigma: f64,
    pub rank: f64,
    pub four_reply_margin: f64,
    /// Add to the CPU's four-greedy-reply match-point mean in the same perspective.
    pub native_correction: f64,
}

pub struct RootScorer {
    model: SearchedScorer,
    raw: Vec<f32>,
}
pub(super) fn public_input(view: &View) -> Result<Input> {
    let input = afterboard_input(view)?;
    ensure!(
        input.bag >= 8 && view.scoreless < 5,
        "outside searched root corpus"
    );
    Ok(input)
}

pub(super) fn afterboard_input(view: &View) -> Result<Input> {
    let unseen = view.unseen.iter().map(|&v| usize::from(v)).sum::<usize>();
    let bag = unseen
        .checked_sub(view.opponent_rack_size)
        .context("invalid unseen count")?;
    Ok(Input {
        board: view.board,
        rack: view.rack,
        unseen: view.unseen,
        bag: bag.try_into()?,
        opponent_count: view.opponent_rack_size.try_into()?,
        scores: [view.scores[0].try_into()?, view.scores[1].try_into()?],
        scoreless: view.scoreless,
    })
}

pub(super) fn candidate_observation(
    lex: &Kwg,
    input: &Input,
    action: Action,
    score: i32,
    parent: &Prepared<'_>,
) -> Result<Observation> {
    let (after, ctx, _) = root_input(input, action, score)?;
    let mut child = parent.clone();
    if let Action::Place(slots) = action {
        crab_core::lanes::update_cells(lex, &after, &mut child.cells, &slots);
    }
    Observation::public_afterboard(afterboard::prepared_cells(&child, &input.board), ctx)
        .map_err(anyhow::Error::msg)
}

pub fn rollout_observation(
    v: &View,
    a: Action,
    s: i32,
    board: &Prepared<'_>,
) -> Result<Observation> {
    let (_, ctx, _) = root_input(&public_input(v)?, a, s)?;
    Observation::public_afterboard(afterboard::prepared_cells(board, &v.board), ctx)
        .map_err(anyhow::Error::msg)
}

#[derive(Default)]
pub struct BatchWork {
    pub root_rows: usize,
    pub root_complete: bool,
    pub batches: usize,
    pub rows: usize,
    pub largest: usize,
    pub elapsed: Duration,
}

fn deep_union(legal: &[PackedMove], equity: &[f32], ranks: &[f32]) -> Vec<Candidate> {
    assert_eq!((equity.len(), ranks.len()), (legal.len(), legal.len()));
    let order = |values: &[f32]| {
        let mut rows: Vec<_> = (0..legal.len()).collect();
        rows.sort_unstable_by(|&a, &b| {
            values[b]
                .total_cmp(&values[a])
                .then_with(|| legal[a].action.cmp(&legal[b].action))
        });
        rows
    };
    let mut admitted: Vec<_> = order(ranks).into_iter().take(16).collect();
    for i in order(equity) {
        if admitted.len() == 64 {
            break;
        }
        if !admitted.contains(&i) {
            admitted.push(i);
        }
    }
    admitted
        .into_iter()
        .map(|i| Candidate {
            action: legal[i].action,
            score: legal[i].score,
            prior: equity[i],
            samples: 0,
            mean: 0.,
        })
        .collect()
}

impl RootScorer {
    pub fn load(path: &Path) -> Result<Self> {
        Ok(Self {
            model: SearchedScorer::load(path).map_err(anyhow::Error::msg)?,
            raw: vec![],
        })
    }
    pub fn load_deep(path: &Path) -> Result<Self> {
        Ok(Self {
            model: SearchedScorer::load_deep(path).map_err(anyhow::Error::msg)?,
            raw: vec![],
        })
    }

    pub fn deep_search(
        &mut self,
        lex: &Kwg,
        klv: &Klv,
        v: &View,
        seed: u64,
        deadline: Instant,
        rounds: u64,
        workers: &rayon::ThreadPool,
    ) -> Result<(Choice, BatchWork)> {
        let mut work = BatchWork::default();
        let mut error = None;
        let start = Instant::now();
        let root_until = if rounds == u64::MAX {
            start + deadline.saturating_duration_since(start) / 6
        } else {
            deadline
        };
        let native = || cutoff::search_deep(lex, klv, v, seed, deadline, rounds, workers);
        if v.scoreless >= 5 || start >= root_until {
            return Ok((native(), work));
        }
        let input = public_input(v)?;
        let legal = movegen::generate(lex, &v.board, &[v.rack], usize::from(input.bag));
        let parent = Prepared::new(lex, &v.board);
        let mut ranks = Vec::with_capacity(legal.len());
        let mut per_row = Duration::ZERO;
        // First measure a small batch. If the complete legal ranking won't
        // fit its allocation, give the rest of the turn to the native racer.
        while ranks.len() < legal.len() {
            let left = legal.len() - ranks.len();
            if root_until.saturating_duration_since(Instant::now()) <= per_row * left as u32 {
                ensure!(
                    rounds == u64::MAX,
                    "fixed-work legal admission exceeded the replay deadline"
                );
                return Ok((native(), work));
            }
            let n = left.min(if ranks.is_empty() { 16 } else { 128 });
            let chunk = &legal[ranks.len()..ranks.len() + n];
            let begin = Instant::now();
            use rayon::prelude::*;
            let obs = workers.install(|| {
                chunk
                    .par_iter()
                    .map(|m| candidate_observation(lex, &input, m.action, m.score, &parent))
                    .collect::<Result<Vec<_>>>()
            })?;
            self.raw.clear();
            self.model
                .predict(&obs, &mut self.raw)
                .map_err(anyhow::Error::msg)?;
            ensure!(
                self.raw.len() == n * OUTPUT
                    && self.raw.chunks_exact(OUTPUT).all(|y| y[3].is_finite()),
                "invalid neural admission ranks"
            );
            ranks.extend(self.raw.chunks_exact(OUTPUT).map(|y| y[3]));
            work.root_rows = ranks.len();
            per_row = begin.elapsed() / n as u32;
            work.elapsed = start.elapsed();
        }
        work.root_complete = true;
        let mut equity = klv
            .packed_leave_values(&v.rack, 0, &legal)
            .map_err(anyhow::Error::msg)?;
        for (v, m) in equity.iter_mut().zip(&legal) {
            *v += m.score as f32;
        }
        let candidates = deep_union(&legal, &equity, &ranks);
        let choice = cutoff::search_deep_afterboards(
            lex,
            klv,
            v,
            candidates,
            seed,
            deadline,
            rounds,
            workers,
            |v, a, s, board| rollout_observation(v, a, s, board).expect("legal rollout candidate"),
            |rows, until, output| {
                work.largest = work.largest.max(rows.len());
                for chunk in rows.chunks(128) {
                    if until.saturating_duration_since(Instant::now())
                        <= per_row * chunk.len() as u32
                    {
                        return false;
                    }
                    let start = Instant::now();
                    self.raw.clear();
                    if let Err(e) = self.model.predict(chunk, &mut self.raw) {
                        error = Some(anyhow::anyhow!(e));
                        return false;
                    }
                    if self.raw.len() != chunk.len() * OUTPUT
                        || !self.raw.chunks_exact(OUTPUT).all(|y| y[1].is_finite())
                    {
                        error = Some(anyhow::anyhow!("invalid terminal match-point outputs"));
                        return false;
                    }
                    output.extend(
                        self.raw
                            .chunks_exact(OUTPUT)
                            .map(|y| super::loss::sigmoid(f64::from(y[1])) as f32),
                    );
                    work.batches += 1;
                    work.rows += chunk.len();
                    let elapsed = start.elapsed();
                    work.elapsed += elapsed;
                    per_row = elapsed / chunk.len() as u32;
                }
                true
            },
        );
        if let Some(e) = error {
            return Err(e);
        }
        Ok((choice, work))
    }
    pub fn predict(
        &mut self,
        lex: &Kwg,
        view: &View,
        candidates: &[Candidate],
    ) -> Result<Vec<Estimate>> {
        ensure!(!candidates.is_empty(), "empty candidate field");
        let input = public_input(view)?;
        let mut rows = Vec::with_capacity(candidates.len());
        let mut margins = Vec::with_capacity(candidates.len());
        for c in candidates {
            let (after, context, margin) = root_input(&input, c.action, c.score)?;
            rows.push(observation(lex, &view.board, &after, &context)?);
            margins.push(f64::from(margin));
        }
        self.raw.clear();
        self.model
            .predict(&rows, &mut self.raw)
            .map_err(anyhow::Error::msg)?;
        ensure!(
            self.raw.len() == candidates.len() * OUTPUT && self.raw.iter().all(|v| v.is_finite()),
            "invalid searched outputs"
        );
        Ok(self
            .raw
            .chunks_exact(OUTPUT)
            .zip(margins)
            .map(|(y, margin)| Estimate {
                match_points: super::loss::sigmoid(f64::from(y[1])),
                terminal_margin: margin + 32. * f64::from(y[0]),
                terminal_sigma: 32. * (3. * (f64::from(y[2]) / 3.).tanh()).exp(),
                rank: f64::from(y[3]),
                four_reply_margin: margin + 32. * f64::from(y[4]),
                native_correction: f64::from(y[5]),
            })
            .collect())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crab_core::{Seat, referee::Referee};

    #[test]
    #[ignore = "requires CRAB_KWG and CRAB_KLV"]
    fn six_ply_public_rows_match_training_bytes_and_mover_perspective() {
        let read = |name| std::fs::read(std::env::var(name).unwrap()).unwrap();
        let lex = Kwg::from_bytes(&read("CRAB_KWG")).unwrap();
        let klv = Klv::from_bytes(&read("CRAB_KLV")).unwrap();
        let game = Referee::new(55256);
        let v = View::of(&game.observation(Seat::First));
        let field = cutoff::deep_candidates(&lex, &klv, &v);
        let legal = movegen::generate(&lex, &v.board, &[v.rack], 86);
        let mut equity = klv.packed_leave_values(&v.rack, 0, &legal).unwrap();
        for (x, m) in equity.iter_mut().zip(&legal) {
            *x += m.score as f32;
        }
        let mut ranks = vec![-1.; legal.len()];
        let outsiders: Vec<_> = legal
            .iter()
            .enumerate()
            .filter(|(_, m)| field.iter().all(|c| c.action != m.action))
            .take(16)
            .collect();
        assert_eq!(outsiders.len(), 16);
        for &(i, _) in &outsiders {
            ranks[i] = 1.;
        }
        let union = deep_union(&legal, &equity, &ranks);
        assert_eq!(union.len(), 64);
        assert!(
            outsiders
                .iter()
                .all(|(_, m)| union.iter().any(|c| c.action == m.action))
        );
        assert!(
            field[..16]
                .iter()
                .all(|m| union.iter().any(|c| c.action == m.action))
        );
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(2)
            .build()
            .unwrap();
        let until = Instant::now() + Duration::from_secs(120);
        let mut batches = vec![];
        let public = cutoff::search_deep_afterboards(
            &lex,
            &klv,
            &v,
            field.clone(),
            71,
            until,
            5,
            &pool,
            |v, a, s, board| {
                let (after, ctx, margin) = root_input(&public_input(v).unwrap(), a, s).unwrap();
                let mut actual = vec![];
                let mut expected = vec![];
                rollout_observation(v, a, s, board)
                    .unwrap()
                    .pack(&mut actual);
                observation(&lex, &v.board, &after, &ctx)
                    .unwrap()
                    .pack(&mut expected);
                assert_eq!(actual, expected);
                if margin > 0 { 0.75 } else { 0.25 }
            },
            |rows, _, out| {
                batches.push(rows.len());
                out.extend_from_slice(rows);
                true
            },
        );
        assert_eq!(batches, [64, 256]);
        let joint = cutoff::search_batched(
            &lex,
            &klv,
            &v,
            field,
            71,
            until,
            5,
            &pool,
            cutoff::RolloutSchedule {
                batch_size: 256,
                total_plies: 6,
                allocation: cutoff::Allocation::SuccessiveHalving,
            },
            cutoff::Evaluation::Learned,
            |j, _| {
                if j.scores[1] > j.scores[0] {
                    0.25
                } else {
                    0.75
                }
            },
            |rows, _, out| {
                out.extend_from_slice(rows);
                true
            },
        );
        for (a, b) in public.candidates.iter().zip(&joint.candidates) {
            assert_eq!(
                (a.action, a.samples, a.mean.to_bits()),
                (b.action, b.samples, b.mean.to_bits())
            );
        }
    }
}
