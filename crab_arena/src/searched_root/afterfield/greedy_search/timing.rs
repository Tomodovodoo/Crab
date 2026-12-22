use super::*;
use anyhow::Context;
use crab_core::player::cutoff::greedy::{HostEvent, HostOperation};
use serde_json::{Value, json};

impl Scorer {
    /// Pricing only. A guard fallback can skip the leaf search, so start the trace
    /// before admission and clear the preceding turn even if no rows are sent.
    pub fn begin_leaf_timing(&mut self) -> Result<()> {
        let device = self
            .greedy
            .as_mut()
            .context("expected greedy leaf scorer")?;
        device.slots.trace_host_events();
        device
            .slots
            .scorer_mut()
            .net
            .begin_turn_timing()
            .map_err(anyhow::Error::msg)
    }

    /// Called after stopping the turn timer. Each timeline entry holds the slot,
    /// rows (zero for collection), and host begin/end nanoseconds from cutoff entry.
    pub fn leaf_timing(&self) -> Value {
        let device = self
            .greedy
            .as_ref()
            .expect("begin_leaf_timing requires greedy scorer");
        let events = device.slots.host_events();
        let hw = device.slots.scorer().net.turn_timing();
        let per_slot: Vec<_> = hw
            .iter()
            .map(|s| {
                let mut stats = host_slot(events, s.slot);
                stats["cuda"] = json!({
                    "reuse_count":s.reuse_count,"completion_to_upload_us":s.completion_to_upload_us,
                    "max_completion_to_upload_us":s.max_completion_to_upload_us,
                    "compute_gap_count":s.compute_gap_count,"compute_gap_us":s.compute_gap_us,
                    "max_compute_gap_us":s.max_compute_gap_us
                });
                stats
            })
            .collect();
        let timeline: Vec<_> = events
            .iter()
            .map(|e| {
                let rows = match e.operation {
                    HostOperation::Submit(n) => n,
                    HostOperation::Collect => 0,
                };
                (e.slot, rows, e.begin_ns, e.end_ns)
            })
            .collect();
        json!({"per_slot":per_slot, "host_events":timeline})
    }
}

fn host_slot(events: &[HostEvent], slot: usize) -> Value {
    let mut submitted = false;
    let mut observed: Option<u64> = None;
    let (mut submits, mut observations, mut gap_count) = (0, 0, 0);
    let (mut submit_ns, mut collect_ns, mut gap_ns, mut max_gap_ns) = (0, 0, 0, 0);
    for e in events.iter().filter(|e| e.slot == slot) {
        match e.operation {
            HostOperation::Submit(_) => {
                if let Some(ready) = observed.take() {
                    let gap = e.begin_ns - ready;
                    gap_ns += gap;
                    max_gap_ns = gap.max(max_gap_ns);
                    gap_count += 1;
                }
                submitted = true;
                submits += 1;
                submit_ns += e.end_ns - e.begin_ns;
            }
            HostOperation::Collect => {
                // Only a submission from this turn can start a reuse measurement.
                if submitted {
                    observed = Some(e.begin_ns);
                }
                submitted = false;
                observations += 1;
                collect_ns += e.end_ns - e.begin_ns;
            }
        }
    }
    json!({"slot":slot,"submits":submits,"observations":observations,
        "submit_ns":submit_ns,"collect_ns":collect_ns,"reuse_count":gap_count,
        "observed_to_submit_ns":gap_ns,"max_observed_to_submit_ns":max_gap_ns})
}
