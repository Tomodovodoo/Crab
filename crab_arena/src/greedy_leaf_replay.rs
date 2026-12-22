//! Check the leaf producer on the arena's referee-replayed external positions.
use anyhow::{Result, ensure};
use crab_core::{
    klv::Klv,
    movegen::Kwg,
    player::{
        View,
        cutoff::{self, greedy},
    },
};
use serde_json::json;
use std::{
    sync::atomic::Ordering::Relaxed,
    time::{Duration, Instant},
};

#[derive(Default)]
struct Scalar([Vec<f32>; 4]);
impl greedy::Scorer<f32> for Scalar {
    fn submit(&mut self, slot: usize, rows: &[f32]) -> Result<(), String> {
        assert!(self.0[slot].is_empty());
        self.0[slot].extend_from_slice(rows);
        Ok(())
    }
    fn ready(&mut self, slot: usize) -> Result<bool, String> {
        Ok(!self.0[slot].is_empty())
    }
    fn wait_ready(&mut self, slot: usize, until: Instant) -> Result<bool, String> {
        Ok(Instant::now() < until && self.ready(slot)?)
    }
    fn collect(&mut self, slot: usize, out: &mut Vec<f32>) -> Result<(), String> {
        std::mem::swap(&mut self.0[slot], out);
        Ok(())
    }
}

pub(super) fn run(kwg: &Kwg, klv: &Klv, view: &View, seed: u64, args: &[String]) -> Result<()> {
    let (fixed, args) = match args.split_first() {
        Some((flag, rest)) if flag == "--ms" => (false, rest),
        _ => (true, args),
    };
    let [amount, threads, batch, tail @ ..] = args else {
        anyhow::bail!("expected [--ms] AMOUNT WORKERS BATCH [SLOTS poll|event]")
    };
    let (slot_count, event_wait) = match tail {
        [] => (2, false),
        [n, mode] if matches!(mode.as_str(), "poll" | "event") => (n.parse()?, mode == "event"),
        _ => anyhow::bail!("expected SLOTS poll|event"),
    };
    let worlds = amount.parse::<u64>()?;
    let threads = threads.parse::<usize>()?;
    let batch = batch.parse::<usize>()?;
    ensure!(worlds > 0 && (1..=12).contains(&threads) && batch > 0);
    let workers = rayon::ThreadPoolBuilder::new()
        .num_threads(threads)
        .build()?;
    let field = cutoff::deep_candidates(kwg, klv, view);
    let priors = vec![None; field.len()];
    let deadline = || Instant::now() + Duration::from_secs(120);
    let mut slots = greedy::Slots::with_slots(Scalar::default(), slot_count, event_wait)
        .map_err(anyhow::Error::msg)?;
    if !fixed {
        for depth in [2, 4] {
            let timing = cutoff::PipelineTiming::default();
            let start = Instant::now();
            let search = greedy::search(
                kwg,
                klv,
                view,
                field.clone(),
                seed,
                start + Duration::from_millis(worlds),
                u64::MAX,
                &workers,
                if depth == 2 {
                    greedy::Horizon::Two
                } else {
                    greedy::Horizon::FourFromBag(0)
                },
                batch,
                greedy::Valuation::Model { empty_nodes: 128 },
                &mut slots,
                &timing,
                |r| r.native_mp,
            )
            .map_err(anyhow::Error::msg)?;
            let elapsed = start.elapsed();
            let leaves = timing.committed_neural.load(Relaxed);
            let settled = timing.committed_terminal.load(Relaxed);
            let proved = timing.committed_empty_proof.load(Relaxed);
            let empty = timing.committed_empty_native.load(Relaxed);
            let samples: Vec<_> = search.candidates.iter().map(|c| c.samples).collect();
            ensure!(samples.iter().sum::<u64>() == leaves + settled + proved + empty);
            println!(
                "{}",
                json!({"slots":slot_count,"event_wait":event_wait,"depth":depth,"grant_ms":worlds,"elapsed_ms":elapsed.as_millis(),
                "common_worlds":search.rounds,"samples":samples,"committed_leaves":leaves,
                "submitted":timing.submitted_neural.load(Relaxed),"batches":timing.submitted_batches.load(Relaxed),
                "actual_terminal":settled,"empty_proved":proved,"empty_native":empty,"workers":threads,"seed":seed,
                "generation_us":timing.generation_us.load(Relaxed),"device_wait_us":timing.receiver_wait_us.load(Relaxed),
                "action":super::crab::render_row(search.action,search.score,"")})
            );
        }
        return Ok(());
    }
    for horizon in [2, 4, 6] {
        let native = cutoff::search_batched(
            kwg,
            klv,
            view,
            field.clone(),
            seed,
            deadline(),
            worlds,
            &workers,
            cutoff::RolloutSchedule {
                batch_size: batch,
                total_plies: horizon,
                allocation: cutoff::Allocation::SuccessiveHalving,
            },
            cutoff::Evaluation::Native { root_mp: &priors },
            |_, _| (),
            |_, _, _| unreachable!(),
        );
        ensure!(native.rounds == worlds);
        for depth in [2, 4].into_iter().filter(|&d| d == horizon || horizon == 6) {
            let timing = cutoff::PipelineTiming::default();
            let start = Instant::now();
            let search = greedy::search(
                kwg,
                klv,
                view,
                field.clone(),
                seed,
                deadline(),
                worlds,
                &workers,
                if depth == 2 {
                    greedy::Horizon::Two
                } else {
                    greedy::Horizon::FourFromBag(0)
                },
                batch,
                greedy::Valuation::NativeReference {
                    total_plies: horizon,
                },
                &mut slots,
                &timing,
                |leaf| {
                    debug_assert_eq!(
                        leaf.prepared.cells[0]
                            .iter()
                            .map(|s| s.tile)
                            .collect::<Vec<_>>(),
                        leaf.board
                    );
                    leaf.native_mp
                },
            )
            .map_err(anyhow::Error::msg)?;
            let elapsed = start.elapsed();
            ensure!(
                search.rounds == worlds
                    && native.action == search.action
                    && search.candidates.len() == native.candidates.len()
            );
            for (a, b) in native.candidates.iter().zip(&search.candidates) {
                ensure!(
                    a.action == b.action
                        && a.mean.to_bits() == b.mean.to_bits()
                        && a.samples == b.samples,
                    "native scalar parity at depth {depth} horizon {horizon}: {} vs {}",
                    a.mean,
                    b.mean
                );
            }
            let leaves = timing.committed_neural.load(Relaxed);
            let terminal = timing.committed_terminal.load(Relaxed);
            let empty = timing.committed_empty_native.load(Relaxed);
            ensure!(leaves + terminal + empty == field.len() as u64 * worlds);
            println!(
                "{}",
                json!({"slots":slot_count,"event_wait":event_wait,"depth":depth,"native_horizon":horizon,"field":field.len(),"worlds":worlds,
                "scalar_leaves":leaves,"scalar_leaves_per_s":leaves as f64 / elapsed.as_secs_f64(),
                "settled":terminal,"incomplete_empty_native":empty,"elapsed_us":elapsed.as_micros(),
                "generation_us":timing.generation_us.load(Relaxed),"workers":threads,"seed":seed,
                "action":super::crab::render_row(search.action, search.score, "")})
            );
        }
    }
    Ok(())
}

#[cfg(feature = "searched-axial")]
pub(super) fn device(kwg: &Kwg, klv: &Klv, view: &View, seed: u64, args: &[String]) -> Result<()> {
    use crab_arena::searched_root::afterfield::Scorer;
    use std::path::Path;
    let [bundle, grant_ms, threads, batch, tail @ ..] = args else {
        anyhow::bail!("expected GREEDY_LEAF_BUNDLE TURN_MS WORKERS ROWS_PER_SLOT")
    };
    let (repetitions, trace_slots) = match tail {
        [] => (1, false),
        [count] => (count.parse::<usize>()?, false),
        [count, flag] if flag == "trace" => (count.parse::<usize>()?, true),
        _ => anyhow::bail!("expected [REPETITIONS [trace]]"),
    };
    ensure!(repetitions > 0);
    let fixed = grant_ms
        .strip_prefix("fixed:")
        .map(str::parse::<u64>)
        .transpose()?;
    let ms = if let Some(rounds) = fixed {
        ensure!((1..u64::MAX).contains(&rounds), "invalid fixed work");
        120_000 // wall guard for the fixed-work replay
    } else {
        grant_ms.parse()?
    };
    let n = threads.parse::<usize>()?;
    let batch = batch.parse::<usize>()?;
    ensure!(ms > 0 && (1..=12).contains(&n) && (1..=1024).contains(&batch));
    let workers = rayon::ThreadPoolBuilder::new().num_threads(n).build()?;
    if bundle == "--native" {
        ensure!(
            !trace_slots && fixed.is_none(),
            "slot diagnostics require a device scorer"
        );
        for repetition in 0..repetitions {
            let start = Instant::now();
            let (choice, trace) = cutoff::search_deep_traced(
                kwg,
                klv,
                view,
                seed,
                start + Duration::from_millis(ms),
                u64::MAX,
                &workers,
                None,
            );
            println!(
                "{}",
                json!({"repetition":repetition,"seed":seed,"grant_ms":ms,"workers":n,"native":true,
            "elapsed_us":start.elapsed().as_micros(),"stop":format!("{:?}",trace.stop),
            "common_worlds":choice.rounds,"field":choice.candidates.len(),
            "candidate_worlds":choice.candidates.iter().map(|c|c.samples).sum::<u64>(),
            "action":super::crab::render_row(choice.action,choice.score,"")})
            );
        }
        return Ok(());
    }
    let spec: serde_json::Value = serde_json::from_slice(&std::fs::read(bundle)?)?;
    ensure!(spec["schema"] == "greedy-leaf-cutoff-v1");
    let mut model = Scorer::load_cutoff_wave(Path::new(bundle), 64, batch)?;
    for repetition in 0..repetitions {
        if trace_slots {
            model.begin_leaf_timing()?;
        }
        let start = Instant::now();
        let (choice, w) = model.search(
            kwg,
            klv,
            view,
            seed,
            start + Duration::from_millis(ms),
            fixed.unwrap_or(u64::MAX),
            &workers,
        )?;
        let elapsed = start.elapsed();
        let mut report = json!({"repetition":repetition,"seed":seed,"grant_ms":ms,"workers":n,"batch_capacity":batch,
        "elapsed_us":elapsed.as_micros(),"cutoff_us":w.leaf_search_us,
        "committed_leaves_per_turn_s": w.committed_neural as f64 / elapsed.as_secs_f64(),
        "cutoff_leaves_per_s": (w.leaf_search_us > 0).then(|| 1e6*w.committed_neural as f64/w.leaf_search_us as f64),
        "common_worlds":choice.rounds,"submitted":w.reply_rows,"batches":w.leaf_batches,
        "committed":w.committed_neural,"settlements":w.committed_settlements,
        "empty_entries":w.empty_entries,"unresolved_empty":w.unresolved_entries,
        "depth":w.greedy_depth,"generation_us":w.generation_us,"wait_us":w.consumer_wait_us,
        "producer_blocked_us":w.producer_wait_us,"coordinator_wait_for_cpu_us":w.rollout_input_wait_us,"guard_worlds":w.native_guard_worlds,
        "slots":spec["in_flight_slots"].as_u64().unwrap_or(2),"event_wait":spec["event_wait"].as_bool().unwrap_or(false),
        "slot_timing": trace_slots.then(|| model.leaf_timing()),
        "fallback":w.native_guard_fallback,"device_error":w.greedy_error,"field":choice.candidates.len(),
        "action":super::crab::render_row(choice.action,choice.score,"")});
        if let Some(rounds) = fixed {
            ensure!(
                choice.rounds == rounds
                    && !w.native_guard_fallback
                    && w.greedy_error.is_none()
                    && choice.candidates.iter().all(|c| c.samples == rounds),
                "incomplete fixed-work leaf search"
            );
            report["fixed_field"] = json!(
                choice
                    .candidates
                    .iter()
                    .map(|c| (
                        super::crab::render_row(c.action, c.score, ""),
                        c.samples,
                        format!("{:016x}", c.mean.to_bits())
                    ))
                    .collect::<Vec<_>>()
            );
        }
        println!("{report}");
    }
    Ok(())
}
