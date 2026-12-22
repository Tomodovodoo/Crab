//! Use the native greedy rollout field and keep CUDA's pinned buffers across turns.
use super::*;
use crab_core::player::cutoff::greedy;
use crab_inference::lane::greedy_leaf::{Forecast, Leaf, LeafScorer, Network};

mod timing;

struct Device {
    net: LeafScorer,
    forecasts: Vec<Forecast>,
}

impl greedy::Scorer<Leaf> for Device {
    fn submit(&mut self, slot: usize, rows: &[Leaf]) -> Result<(), String> {
        self.net.submit(slot, rows)
    }
    fn ready(&mut self, slot: usize) -> Result<bool, String> {
        self.net.ready(slot)
    }
    fn wait_ready(&mut self, slot: usize, until: Instant) -> Result<bool, String> {
        self.net.wait_ready(slot, until)
    }
    fn collect(&mut self, slot: usize, out: &mut Vec<f32>) -> Result<(), String> {
        self.forecasts.clear();
        self.net.collect(slot, &mut self.forecasts)?;
        out.extend(self.forecasts.iter().map(|y| y.mp));
        Ok(())
    }
}

pub(super) struct DeviceSearch {
    slots: greedy::Slots<Device>,
    empty_nodes: u64,
    horizon: greedy::Horizon,
}

impl DeviceSearch {
    pub(super) fn load(
        path: &Path,
        batch: usize,
        empty_nodes: u64,
        horizon: greedy::Horizon,
        half_trunk: Option<bool>,
        count: usize,
        event_wait: bool,
    ) -> Result<Self> {
        let model = Network::load(path).map_err(anyhow::Error::msg)?;
        let net = LeafScorer::with_options(model, batch, count, half_trunk)
            .map_err(anyhow::Error::msg)?;
        let device = Device {
            net,
            forecasts: Vec::with_capacity(batch),
        };
        Ok(Self {
            slots: greedy::Slots::with_slots(device, count, event_wait)
                .map_err(anyhow::Error::msg)?,
            empty_nodes,
            horizon,
        })
    }

    pub(super) fn search(
        &mut self,
        lex: &Kwg,
        klv: &Klv,
        view: &View,
        field: Vec<Candidate>,
        seed: u64,
        until: Instant,
        rounds: u64,
        workers: &rayon::ThreadPool,
        batch: usize,
        work: &mut Work,
    ) -> Result<Choice> {
        use std::sync::atomic::Ordering::Relaxed;
        let counts = cutoff::PipelineTiming::default();
        let start = Instant::now();
        let choice = greedy::search(
            lex,
            klv,
            view,
            field,
            seed,
            until,
            rounds,
            workers,
            self.horizon,
            batch,
            greedy::Valuation::Model {
                empty_nodes: self.empty_nodes,
            },
            &mut self.slots,
            &counts,
            |r| {
                Leaf::from_prepared(
                    r.board,
                    r.prepared,
                    &r.kept,
                    &r.unassigned,
                    r.margin,
                    r.bag,
                    r.scoreless,
                    r.native_mp,
                    r.native_spread,
                )
            },
        )
        .map_err(anyhow::Error::msg)?;
        let bag =
            view.unseen.iter().map(|&n| usize::from(n)).sum::<usize>() - view.opponent_rack_size;
        work.greedy_depth = self.horizon.plies(bag);
        work.rollout_input_wait_us = counts.producer_wait_us.load(Relaxed);
        work.producer_wait_us = counts.sender_wait_us.load(Relaxed);
        work.leaf_search_us = start.elapsed().as_micros() as u64;
        work.leaf_batches = counts.submitted_batches.load(Relaxed);
        let proved = counts.committed_empty_proof.load(Relaxed);
        work.committed_neural = counts.committed_neural.load(Relaxed);
        work.committed_settlements = counts.committed_terminal.load(Relaxed) + proved;
        work.native_bypasses = counts.committed_empty_native.load(Relaxed);
        work.empty_entries = (proved + work.native_bypasses) as usize;
        work.unresolved_entries = work.native_bypasses as usize;
        work.cutoff_samples = choice.candidates.iter().map(|c| c.samples).collect();
        ensure!(
            work.cutoff_samples.iter().sum::<u64>()
                == work.committed_neural + work.committed_settlements + work.native_bypasses
        );
        work.reply_rows = counts.submitted_neural.load(Relaxed) as usize;
        work.generation_us = counts.generation_us.load(Relaxed);
        work.consumer_wait_us = counts.receiver_wait_us.load(Relaxed);
        work.corrected = choice.rounds;
        Ok(choice)
    }
}
