mod packing;
use packing::{Ordered, Packet, Packets};
use super::{Candidate, InFlight, PipelineTiming, Rack};
use crate::player::cutoff::prior::{self, Statics};
use crate::movegen::words::CommonReplies;
use crate::player::cutoff::top_two::{Evidence, Options, Report, SCOUT, Stop};
use crate::player::{
    DrawBag, Pairs,
    cutoff::{Branch, timed_batch_op},
};
use rayon::prelude::*;
use std::{
    collections::{HashMap, VecDeque},
    sync::{atomic::Ordering::Relaxed, mpsc},
    time::Instant,
};

pub(in crate::player::cutoff) type Deal = (Rack, DrawBag, u64, bool);

#[derive(Clone, Copy)]
enum Outcome {
    Native(f64),
    Neural(f64),
    Settled(f64, bool),
    Empty(f64, bool),
}

impl Outcome {
    fn value(self) -> f64 {
        match self {
            Self::Native(p) | Self::Neural(p) | Self::Settled(p, _) | Self::Empty(p, _) => p,
        }
    }
}

/// Accept returns in deal/arm order. An interrupted last deal never changes a move's mean.
struct Ledger<'a> {
    arms: &'a [usize],
    field: &'a mut [Candidate],
    partial: Vec<Outcome>,
    rounds: u64,
    counts: [u64; 4],
    evidence: Option<&'a mut Evidence>,
    pairs: Option<&'a mut Pairs>,
    world: Vec<Option<f64>>,
    /// Each completed world's values by arm, kept for the stage's weights.
    kept: Option<Vec<Vec<Option<f64>>>>,
}

impl Ledger<'_> {
    fn push(&mut self, result: Outcome) {
        self.partial.push(result);
        if self.partial.len() == self.arms.len() {
            if let Some(evidence) = &mut self.evidence {
                evidence.observe(self.arms, |i| self.partial[i].value());
            }
            for (&i, outcome) in self.arms.iter().zip(self.partial.drain(..)) {
                let arm = &mut self.field[i];
                if self.pairs.is_some() || self.kept.is_some() {
                    self.world[i] = Some(outcome.value());
                }
                arm.samples += 1;
                arm.mean += (outcome.value() - arm.mean) / arm.samples as f64;
                let k = match outcome {
                    Outcome::Native(_) => continue,
                    Outcome::Neural(_) => 0,
                    Outcome::Settled(_, true) => 1,
                    Outcome::Empty(_, true) => 2,
                    Outcome::Empty(_, false) => 3,
                    Outcome::Settled(_, false) => unreachable!("every greedy cutoff has a row"),
                };
                self.counts[k] += 1;
            }
            if let Some(pairs) = &mut self.pairs {
                pairs.add(&self.world);
            }
            if let Some(kept) = &mut self.kept {
                kept.push(std::mem::replace(&mut self.world, vec![None; self.field.len()]));
            }
            self.rounds += 1;
        }
    }
}

struct Pending {
    slot: usize,
    device_rows: usize,
    branches: Vec<(usize, Outcome)>,
}

type RackCache = HashMap<Rack, CommonReplies>;

/// Live SNIS over a streamed search. The producer draws traced worlds and
/// queues their new leaves on the scorer pool; a stage's completed worlds
/// take their weights at its end, before any cut or look reads a mean.
pub(in crate::player::cutoff) struct Snis<'w, 'a> {
    pub weigher: &'w crate::belief::snis::Weigher<'a>,
    /// This stage's traced draws in deal order. Draws past the last
    /// completed world are dropped with it.
    pub traces: &'w std::sync::Mutex<Vec<crate::belief::snis::TracedLeave>>,
    pub book: crate::belief::snis::WorldBook,
    pub weighted: Vec<crate::belief::snis::Weighted>,
}

impl Snis<'_, '_> {
    /// Weigh a stage's completed worlds, settle gamma and the cap, and,
    /// from the first weight other than one, set every mean to its
    /// weighted value. While every weight is one the ledger's plain means
    /// stand, so `snis-unit` is `racknet` bit for bit.
    fn settle(&mut self, kept: Vec<Vec<Option<f64>>>, field: &mut [Candidate]) {
        let drawn = std::mem::take(&mut *self.traces.lock().expect("snis traces"));
        let done = &drawn[..kept.len()];
        let log_w = self.weigher.settle_weights(done);
        let ids = self.book.record(done, &log_w);
        for (id, world) in ids.zip(&kept) {
            for (i, v) in world.iter().enumerate() {
                if let Some(x) = *v {
                    self.weighted[i].add(&self.book, id, x);
                }
            }
        }
        if self.book.settle() {
            self.weighted.iter_mut().for_each(|w| w.replay(&self.book));
        }
        self.weigher.cap(&mut self.book);
        if !self.book.unit() {
            for (c, w) in field.iter_mut().zip(&self.weighted) {
                if w.samples() > 0 {
                    c.mean = w.mean;
                }
            }
        }
    }
}

/// One cache per pool worker for this root and KLV. Drop the rack entries
/// after 64 branches, bounding both retained racks and per-rack lane proofs.
/// A nested Rayon call may re-enter the worker while its cache is checked out.
#[derive(Default)]
struct WorkerCache {
    racks: RackCache,
    branches: usize,
}

struct WorkerCaches(Vec<std::sync::Mutex<Option<WorkerCache>>>);

impl WorkerCaches {
    fn new(workers: &rayon::ThreadPool) -> Self {
        Self((0..workers.current_num_threads()).map(|_| Default::default()).collect())
    }

    fn with<R>(&self, count: usize, work: impl FnOnce(&mut RackCache) -> R) -> R {
        let slot = &self.0[rayon::current_thread_index().expect("rollout on the supplied pool")];
        let mut cache = slot.lock().unwrap().take().unwrap_or_default();
        if cache.branches + count > 64 {
            cache.racks.clear();
            cache.branches = 0;
        }
        cache.branches += count;
        let result = work(&mut cache.racks);
        *slot.lock().unwrap() = Some(cache);
        result
    }
}

fn chunk_size(branches: usize, workers: &rayon::ThreadPool) -> usize {
    branches.div_ceil(2 * workers.current_num_threads()).clamp(1, 8)
}

pub(in crate::player::cutoff) fn run_top_two<T: Send>(
    mut pipe: Option<&mut InFlight<'_, T>>, field: &mut [Candidate], limit: u64, batch: usize,
    workers: &rayon::ThreadPool, until: Instant, options: Options<'_>, timing: &PipelineTiming,
    mut deal: impl FnMut() -> Deal + Send,
    rollout: impl Fn(&Deal, usize, Instant, &mut RackCache) -> Option<Branch<T>> + Sync,
) -> Result<Report, String> {
    let mut report = Report::default();
    let all: Vec<_> = (0..field.len()).collect();
    let mut evidence = Evidence::new(field.len());
    let mut challenged = vec![false; field.len()];
    let native_caches = pipe.is_none().then(|| WorkerCaches::new(workers));
    let mut seconds_per_branch = 0.;
    let packet = options.packet.get() as u64;
    loop {
        let rounds = report.full_deals + report.pair_deals;
        if rounds == limit { report.stop = Stop::DealLimit; break; }
        let start = Instant::now();
        if start >= until { break; }
        let pair;
        let (arms, n) = if report.full_deals < SCOUT {
            let n = if rounds == 0 { 1 } else { SCOUT - rounds };
            (all.as_slice(), n.min(limit - rounds))
        } else {
            let mut n = packet.min(limit - rounds);
            if options.clock.is_some() && seconds_per_branch > 0. {
                let seconds_left = until.duration_since(start).as_secs_f64();
                let affordable = (seconds_left / (2. * seconds_per_branch)) as u64;
                n = n.min(affordable.max(1));
            }
            let cost = options.clock.and_then(|c| c.packet_cost(start, 2. * n as f64 * seconds_per_branch));
            pair = match evidence.select(rounds, n, cost) {
                Ok(pair) => pair,
                Err(stop) => { report.stop = stop; break; }
            };
            report.extension_packets += u64::from(cost.is_some());
            (pair.as_slice(), n)
        };
        let scout = report.full_deals < SCOUT;
        let mut ledger = Ledger { arms, field, partial: Vec::with_capacity(arms.len()),
            counts: [0; 4], rounds: 0, evidence: Some(&mut evidence), pairs: None, world: Vec::new(), kept: None };
        if let Some(p) = pipe.as_deref_mut() {
            p.stage(&mut ledger, n, rounds == 0, batch, false, workers, until, timing, &mut deal, &rollout)?;
        } else {
            let worlds: Vec<_> = (0..n).map(|_| deal()).collect();
            let branches = arms.len() * worlds.len();
            let mut rows = vec![None; branches];
            let caches = native_caches.as_ref().expect("native scorer caches");
            let chunk = chunk_size(branches, workers);
            timed_batch_op(Some(&timing.generation_us), || workers.install(|| {
                rows.par_chunks_mut(chunk).enumerate().for_each(|(block, rows)| {
                    caches.with(rows.len(), |cache| {
                        for (offset, row) in rows.iter_mut().enumerate() {
                            let job = chunk * block + offset;
                            if Instant::now() >= until { break; }
                            match rollout(&worlds[job / arms.len()], arms[job % arms.len()], until, cache) {
                                Some(Branch::Settled(mp, _)) if Instant::now() < until => *row = Some(mp),
                                None | Some(Branch::Settled(_, _)) => break,
                                _ => unreachable!("native allocator accepts scalar returns"),
                            }
                        }
                    })
                })
            }));
            for value in rows.into_iter().map_while(|row| row) {
                ledger.push(Outcome::Native(value));
            }
        }
        let [neural, terminal, proof, native] = ledger.counts;
        timing.committed_neural.fetch_add(neural, Relaxed);
        timing.committed_terminal.fetch_add(terminal, Relaxed);
        timing.committed_empty_proof.fetch_add(proof, Relaxed);
        timing.committed_empty_native.fetch_add(native, Relaxed);
        let complete = ledger.rounds;
        if !scout && complete > 0 && !challenged[arms[1]] {
            challenged[arms[1]] = true;
            report.challengers += 1;
        }
        evidence.prune(arms);
        if scout { report.full_deals += complete; } else { report.pair_deals += complete; }
        // The leader after this packet (player::published). Read only.
        crate::player::published::post_best_here("race", report.full_deals + report.pair_deals, field, arms.iter().copied());
        report.packets += 1;
        if complete < n { break; } // Never skip an interrupted deal and continue.
        if arms.len() == 1 { report.stop = Stop::OnlyCandidate; break; }
        let observed = start.elapsed().as_secs_f64() / (complete as f64 * arms.len() as f64);
        seconds_per_branch = if rounds == 0 { observed } else { (observed + seconds_per_branch) * 0.5 };
    }
    if report.full_deals > 0 {
        let order = evidence.order();
        report.closest_rival = evidence.comparison(order[0]);
        let ranked: Vec<_> = order.iter().map(|&i| field[i].clone()).collect();
        field.clone_from_slice(&ranked);
    }
    Ok(report)
}

impl<T: Send> InFlight<'_, T> {
    fn finish(
        &mut self,
        batch: Pending,
        ordered: &mut Ordered,
        ledger: &mut Ledger<'_>,
        out: &mut Vec<f32>,
        until: Instant,
        timing: &PipelineTiming,
    ) -> Result<bool, String> {
        if batch.device_rows > 0 {
            if !timed_batch_op(Some(&timing.receiver_wait_us), || {
                self.drain(batch.slot, until, out)
            })? {
                return Ok(false);
            }
            if out.len() != batch.device_rows {
                return Err("leaf batch length mismatch".into());
            }
        }
        let mut next = out.iter();
        for (index, branch) in batch.branches {
            if ledger.evidence.is_some() && ledger.partial.len() + 1 == ledger.arms.len()
                && Instant::now() >= until {
                return Ok(false);
            }
            let outcome = match branch {
                Outcome::Neural(base) => {
                    let p = *next.next().unwrap();
                    if !(0. ..=1.).contains(&p) {
                        return Err("invalid leaf match points".into());
                    }
                    // Both supported horizons end on the opponent. Preserve the exact f64
                    // scalar if the diagnostic scorer returned its f32 native anchor.
                    Outcome::Neural(if p == (1. - base) as f32 {
                        base
                    } else {
                        1. - f64::from(p)
                    })
                }
                fixed => fixed,
            };
            ordered.record(index, outcome, |v| ledger.push(v));
        }
        Ok(true)
    }

    pub(in crate::player::cutoff) fn run(
        &mut self,
        field: &mut [Candidate],
        active: &mut [bool],
        limit: u64,
        leaf_cap: Option<u64>,
        batch_size: usize,
        pack: bool,
        workers: &rayon::ThreadPool,
        until: Instant,
        timing: &PipelineTiming,
        mut pairs: Option<&mut Pairs>,
        statics: Option<&Statics>,
        mut snis: Option<&mut Snis<'_, '_>>,
        mut deal: impl FnMut() -> Deal + Send,
        rollout: impl Fn(&Deal, usize, Instant, &mut HashMap<Rack, CommonReplies>) -> Option<Branch<T>>
        + Sync,
    ) -> Result<u64, String> {
        let timed = limit == u64::MAX;
        let mut rounds = 0;
        let mut branches = 0;
        let stage_end = |arms: usize| {
            let now = Instant::now().min(until);
            if timed && arms > 2 {
                now + until.duration_since(now) / arms.next_power_of_two().ilog2()
            } else {
                until
            }
        };
        let mut deadline = stage_end(active.iter().filter(|&&on| on).count());
        let mut next_look = 24;
        while rounds < limit && Instant::now() < until && !crate::player::published::answered() {
            let mut arms: Vec<_> = (0..field.len()).filter(|&i| active[i]).collect();
            let remaining = if let Some(cap) = leaf_cap {
                if arms.len() == 1 { 1 } else {
                    let stages = u64::from(arms.len().next_power_of_two().ilog2());
                    (cap - branches) / stages / arms.len() as u64
                }
            } else if timed && arms.len() == 1 {
                1
            } else if pairs.is_some() {
                next_look - rounds
            } else {
                limit - rounds
            };
            if remaining == 0 { return Err("halving budget cannot cover the field".into()); }
            let mut ledger = Ledger {
                world: if pairs.is_some() || snis.is_some() {
                    vec![None; field.len()]
                } else {
                    Vec::new()
                },
                kept: snis.is_some().then(Vec::new),
                pairs: pairs.as_deref_mut(),
                arms: &arms,
                field,
                partial: Vec::with_capacity(arms.len()),
                rounds: 0,
                counts: [0; 4],
                evidence: None,
            };
            self.stage(
                &mut ledger,
                remaining,
                rounds == 0,
                batch_size,
                pack,
                workers,
                deadline,
                timing,
                &mut deal,
                &rollout,
            )?;
            let completed = ledger.rounds;
            rounds += completed;
            branches += completed * arms.len() as u64;
            let [neural, terminal, proof, native] = ledger.counts;
            if let Some(kept) = ledger.kept.take() {
                snis.as_deref_mut().expect("kept worlds belong to a weighted search").settle(kept, field);
            }
            let worlds = rounds as f64 * snis.as_deref().map_or(1., |s| prior::trust(&s.book));
            let value = |i: usize| statics.map_or(field[i].mean, |s| s.estimate(i, field[i].mean, worlds));
            // The leader after this stage, for a caller answering by a
            // deadline (player::published). Read only. Under SNIS the means
            // are the weighted ones settled above.
            if rounds > 0 && let Some(i) = prior::best(arms.iter().copied(), value) {
                crate::player::published::post_here("race", rounds, &field[i]);
            }
            timing.committed_neural.fetch_add(neural, Relaxed);
            timing.committed_terminal.fetch_add(terminal, Relaxed);
            timing.committed_empty_proof.fetch_add(proof, Relaxed);
            timing.committed_empty_native.fetch_add(native, Relaxed);
            if leaf_cap.is_some() && completed != remaining {
                return Err("incomplete fixed halving stage".into());
            }
            if (!timed && leaf_cap.is_none()) || arms.len() == 1 {
                break;
            }
            if pairs.is_some() && rounds == next_look {
                let look = (next_look / 24).ilog2();
                let leader = prior::best(arms.iter().copied(), value).unwrap();
                let evidence = pairs.as_deref().unwrap();
                let old_stages = arms.len().next_power_of_two().ilog2();
                let k = field.len();
                let weighted = snis.as_deref().map(|s| (&s.book, s.weighted.as_slice()));
                arms.retain(|&i| {
                    active[i] = i == leader || !crate::player::race_separated(k, weighted, evidence, leader, i, look, 0.);
                    active[i]
                });
                if arms.len() == 1 {
                    break;
                }
                let stake: f64 = arms.iter().filter(|&&i| i != leader).map(|&i| {
                    let (_, _, se) = evidence.gap(leader, i);
                    prior::at_stake(value(leader) - value(i), se * (rounds as f64 / worlds).sqrt())
                }).sum();
                if rounds >= prior::SETTLING_WORLDS && stake < prior::STAKE {
                    break;
                }
                if arms.len().next_power_of_two().ilog2() < old_stages {
                    // Separation has already done the work of one or more
                    // timed cuts. Give the surviving field its remaining stages.
                    deadline = deadline.max(stage_end(arms.len()));
                }
                next_look *= 2;
                if Instant::now() < deadline {
                    continue;
                }
            }
            if (deadline == until && leaf_cap.is_none()) || arms.len() <= 2 {
                break;
            }
            arms.sort_by(|&a, &b| value(b).total_cmp(&value(a)));
            for &i in &arms[arms.len().div_ceil(2)..] {
                active[i] = false;
            }
            let keep = arms.len().div_ceil(2);
            if keep == 1 {
                break;
            }
            deadline = stage_end(keep);
        }
        Ok(rounds)
    }

    /// The producer runs continuously on the rollout pool up to an actual field change.
    /// A bounded host queue permits generation during either device wait or submission.
    /// The coordinator owns CUDA and retires submitted blocks in physical deal order.
    fn stage(
        &mut self,
        ledger: &mut Ledger<'_>,
        limit: u64,
        first_deal: bool,
        batch: usize,
        pack: bool,
        workers: &rayon::ThreadPool,
        deadline: Instant,
        timing: &PipelineTiming,
        deal: &mut (impl FnMut() -> Deal + Send),
        rollout: &(
             impl Fn(&Deal, usize, Instant, &mut HashMap<Rack, CommonReplies>) -> Option<Branch<T>>
             + Sync
         ),
    ) -> Result<(), String> {
        crate::profile_scope!(K1, Tree);
        let arms = ledger.arms;
        workers.in_place_scope(|scope| {
            let pack = pack && self.scorer.can_pack_by_shape();
            let (tx, rx) = mpsc::sync_channel(if pack { 4 } else { 1 });
            scope.spawn(move |_| {
                crate::profile_scope!(K1, Tree);
                let mut world = deal();
                let (mut number, mut arm) = (0u64, 0);
                let mut jobs = Vec::with_capacity(batch);
                // Each shard owns its table across CPU blocks. CommonReplies holds
                // previous winners, so retire entries when moving to another deal.
                let parallelism = workers.current_num_threads();
                let mut caches: Vec<_> = (0..parallelism)
                    .map(|_| (None, HashMap::new()))
                    .collect();
                while number < limit && Instant::now() < deadline {
                    jobs.clear();
                    while jobs.len() < batch && number < limit {
                        jobs.push((number, world, arms[arm]));
                        arm += 1;
                        if arm == arms.len() {
                            arm = 0;
                            number += 1;
                            if number < limit {
                                world = deal();
                            }
                            // Price one whole initial deal promptly, including small fields.
                            if first_deal && number == 1 {
                                break;
                            }
                        }
                    }
                    let mut block: Vec<_> = (0..jobs.len()).map(|_| None).collect();
                    let per_worker = jobs.len().div_ceil(parallelism);
                    let chunk_len = if arms.len() <= per_worker {
                        per_worker.div_ceil(arms.len()) * arms.len()
                    } else {
                        per_worker
                    };
                    let complete = timed_batch_op(Some(&timing.generation_us), || {
                        crate::profile_scope!(WaitPool);
                        block
                            .par_chunks_mut(chunk_len)
                            .zip(jobs.par_chunks(chunk_len))
                            .zip(caches.par_iter_mut())
                            .all(|((dst, chunk), (cached_deal, replies))| {
                                crate::profile_scope!(K1, Tree);
                                dst.iter_mut().zip(chunk).all(|(result, (ordinal, w, i))| {
                                    if *cached_deal != Some(*ordinal) {
                                        replies.clear();
                                        *cached_deal = Some(*ordinal);
                                    }
                                    *result = rollout(w, *i, deadline, replies);
                                    result.is_some()
                                })
                            })
                    });
                    if !complete {
                        break;
                    }
                    if timed_batch_op(Some(&timing.sender_wait_us), || crate::profiled!(WaitConsumer, tx.send(block))).is_err() {
                        break;
                    }
                }
            });
            let slot_count = self.busy.len();
            let mut pending = VecDeque::with_capacity(slot_count);
            let mut returned = Vec::with_capacity(batch);
            let mut packets = Packets::new(pack, batch);
            let mut ordered = Ordered::default();
            let mut slot = 0;
            while Instant::now() < deadline {
                if pending.len() == slot_count
                    && !self.finish(
                        pending.pop_front().unwrap(),
                        &mut ordered,
                        ledger,
                        &mut returned,
                        deadline,
                        timing,
                    )?
                {
                    // Every younger block follows the missing physical return.
                    return Ok(());
                }
                while packets.ready.is_empty() {
                    let received = timed_batch_op(Some(&timing.producer_wait_us), || {
                        crate::profile_scope!(WaitProducer);
                        rx.recv_timeout(deadline.saturating_duration_since(Instant::now()))
                    });
                    match received {
                        Ok(block) => packets.add(block),
                        Err(_) => {
                            packets.flush();
                            break;
                        }
                    }
                }
                let Some(Packet { rows, branches }) = packets.ready.pop_front() else { break };
                if !rows.is_empty() {
                    // A slot can still contain work from an expired stage or a preceding turn.
                    if !timed_batch_op(Some(&timing.receiver_wait_us), || {
                        self.drain(slot, deadline, &mut returned)
                    })? {
                        break;
                    }
                    if Instant::now() >= deadline {
                        break;
                    }
                    timed_batch_op(Some(&timing.submit_us), || self.submit(slot, &rows))?;
                    timing
                        .submitted_neural
                        .fetch_add(rows.len() as u64, Relaxed);
                    timing.submitted_batches.fetch_add(1, Relaxed);
                }
                pending.push_back(Pending {
                    slot,
                    device_rows: rows.len(),
                    branches,
                });
                slot = (slot + 1) % slot_count;
            }
            drop(rx); // Release a blocked producer before the scoped join.
            for block in pending {
                if !self.finish(block, &mut ordered, ledger, &mut returned, deadline, timing)? {
                    break;
                }
            }
            Ok(())
        })
    }
}
