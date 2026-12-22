//! Score the entire admitted union on shared multi-ply deals. Both the public
//! afterboard forecast and its signed spread distribution belong to the last
//! mover. The native race owns perspective, settled branches and complete waves.
use super::*;
use anyhow::Context;

impl Scorer {
    /// Evaluate an admitted legal field with the ordinary rollout policy.
    pub fn cutoff_field(
        &mut self,
        lex: &Kwg,
        klv: &Klv,
        view: &View,
        field: Vec<Candidate>,
        seed: u64,
        until: Instant,
        rounds: u64,
        workers: &rayon::ThreadPool,
        work: &mut Work,
    ) -> Result<Choice> {
        self.counterplay_field(
            lex, klv, view, field, seed, until, rounds, workers, work, None,
        )
    }

    pub fn counterplay_field(
        &mut self,
        lex: &Kwg,
        klv: &Klv,
        view: &View,
        field: Vec<Candidate>,
        seed: u64,
        until: Instant,
        rounds: u64,
        workers: &rayon::ThreadPool,
        work: &mut Work,
        replies: Option<cutoff::PublicReplies<'_>>,
    ) -> Result<Choice> {
        ensure!(self.continuation == Continuation::WideCutoff && !field.is_empty());
        if let Some(greedy) = self.greedy.as_mut() {
            ensure!(replies.is_none(), "greedy-leaf checkpoint requires native greedy replies");
            return greedy.search(lex, klv, view, field, seed, until, rounds, workers,
                self.cutoff_batch, work);
        }
        if let Some(net)=&self.physical {
            ensure!(replies.is_none(),"physical critic requires its trained public eight-world searched reply");
            return super::physical_search::search(net,lex,klv,view,field,seed,until,rounds,workers,self.cutoff_batch,self.low_bag_refills,work);
        }
        if self.root_value_only() {
            let mut field = field;
            let bag = view.unseen.iter().map(|&n| usize::from(n)).sum::<usize>()
                - view.opponent_rack_size;
            // With at least eight tiles in the bag and fewer than five
            // scoreless turns, no legal next move can end the game. Before
            // refill its public afterboard is identical across all deals.
            let mut complete = false;
            if rounds > 0 && bag >= 8 && view.scoreless < 5 && Instant::now() < until {
                let start = Instant::now();
                let values = self.square_values(lex, view, &field)?;
                work.scoring_us += start.elapsed().as_micros() as u64;
                work.reply_rows += values.len();
                complete = Instant::now() < until;
                if complete {
                    for (c, p) in field.iter_mut().zip(values) {
                        c.samples = 1;
                        c.mean = f64::from(p);
                    }
                    field.sort_by(|a, b| b.mean.total_cmp(&a.mean));
                    work.committed_neural = field.len() as u64;
                }
            }
            if !complete {
                for c in &mut field {
                    c.samples = 0;
                    c.mean = 0.;
                }
            }
            work.cutoff_samples = field.iter().map(|c| c.samples).collect();
            work.corrected = u64::from(complete);
            return Ok(Choice {
                action: field[0].action,
                score: field[0].score,
                candidates: field,
                rounds: u64::from(complete),
                challenge: None,
                belief: None,
            });
        }
        let mut failure = None;
        let mut per_row = Duration::ZERO;
        let batch = self.cutoff_batch;
        let sampled = self.sampled_responder;
        let counts = cutoff::PipelineTiming::default();
        let choice = cutoff::search_sampled_afterboards(
            lex,
            klv,
            view,
            field,
            seed,
            until,
            rounds,
            workers,
            cutoff::RolloutSchedule {
                total_plies: self.cutoff_plies,
                batch_size: batch,
                allocation: cutoff::Allocation::Confidence,
            },
            replies,
            Some(&counts),
            |v, action, score, board, rack| {
                Some(encode_leaf(
                    klv,
                    v,
                    action,
                    score,
                    board,
                    sampled.then_some(rack),
                ))
            },
            |rows, end, out| {
                for chunk in rows.chunks(batch) {
                    if end.saturating_duration_since(Instant::now()) <= per_row * chunk.len() as u32
                    {
                        return false;
                    }
                    let start = Instant::now();
                    let result = (|| -> Result<()> {
                        let refs = chunk
                            .iter()
                            .map(|r| r.as_ref().map_err(|e| anyhow::anyhow!("{e:#}")))
                            .collect::<Result<Vec<_>>>()?;
                        let obs = refs.iter().map(|(o, _, _)| o.clone()).collect::<Vec<_>>();
                        let scores = if sampled {
                            self.raw.clear();
                            self.model
                                .predict_sampled(&obs, &mut self.raw)
                                .map_err(anyhow::Error::msg)?;
                            ensure!(
                                self.raw.len() == obs.len() * OUTPUT
                                    && self.raw.iter().all(|v| v.is_finite())
                            );
                            self.raw.as_slice()
                        } else {
                            self.scores(&obs)?
                        };
                        for (y, (_, anchor, margin)) in scores.chunks_exact(OUTPUT).zip(refs) {
                            out.push(crab_inference::lane::square_match_points(
                                y, *anchor, *margin,
                            ));
                        }
                        Ok(())
                    })();
                    if let Err(e) = result {
                        failure = Some(e);
                        return false;
                    }
                    work.reply_rows += chunk.len();
                    let elapsed = start.elapsed();
                    work.scoring_us += elapsed.as_micros() as u64;
                    per_row = elapsed / chunk.len() as u32;
                }
                true
            },
        );
        if let Some(error) = failure {
            return Err(error);
        }
        work.corrected = choice.rounds;
        use std::sync::atomic::Ordering::Relaxed;
        work.committed_neural = counts.committed_neural.load(Relaxed);
        work.committed_settlements = counts.committed_terminal.load(Relaxed);
        let branches = choice.candidates.iter().map(|c| c.samples).sum::<u64>();
        work.cutoff_samples = choice.candidates.iter().map(|c| c.samples).collect();
        work.native_bypasses = branches
            .checked_sub(work.committed_neural + work.committed_settlements)
            .context("cutoff branch accounting")?;
        ensure!(work.committed_neural <= work.reply_rows as u64);
        work.generation_us = counts.generation_us.load(Relaxed);
        work.producer_wait_us = counts.sender_wait_us.load(Relaxed);
        work.consumer_wait_us = counts.receiver_wait_us.load(Relaxed);
        Ok(choice)
    }
}

fn encode_leaf(
    klv: &Klv,
    view: &View,
    action: crab_core::movegen::Action,
    score: i32,
    board: &Prepared<'_>,
    sampled: Option<&crab_core::Rack>,
) -> Result<(Observation, f32, i32)> {
    let (observation, anchor, margin) = super::square_leaf(klv, view, action, score, board)?;
    let Some(rack) = sampled else {
        return Ok((observation, anchor, margin));
    };
    let conditioned = condition_on_responder(&observation, klv, view, action, board, rack)?;
    Ok((conditioned, anchor, margin))
}

pub(crate) fn condition_on_responder(
    observation: &Observation,
    klv: &Klv,
    view: &View,
    action: crab_core::movegen::Action,
    board: &Prepared<'_>,
    rack: &crab_core::Rack,
) -> Result<Observation> {
    let mut bag =
        view.unseen.iter().map(|&n| usize::from(n)).sum::<usize>() - view.opponent_rack_size;
    if let crab_core::movegen::Action::Place(_) = action {
        bag = bag.saturating_sub(action.consumed().iter().map(|&n| usize::from(n)).sum());
    }
    let best = crab_core::movegen::words::best_klv(board, rack, bag, klv);
    let used = best.action.consumed();
    let kept = std::array::from_fn(|i| rack[i] - used[i]);
    let placed = if matches!(best.action, crab_core::movegen::Action::Place(_)) {
        used.iter().sum()
    } else {
        0
    };
    observation
        .with_sampled_responder(rack, best.score, klv.leave_value(&kept), placed)
        .map_err(anyhow::Error::msg)
}
