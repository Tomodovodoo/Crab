//! Device cost of the leaf forward at one physical shape, on synthetic rows.
//!
//! leaf-bench CHECKPOINT [--capacity 128|256] [--shape N] [--iters N] [--traces N]
//!
//! Prints one JSON object: host submit time, serial and two-slot pipelined
//! wall per batch, and per-operation device milliseconds from stream events
//! (minimum and median over the traced forwards). On a shared card the minimum
//! estimates the unshared cost. The run stops when CRAB_CARD_STOP_FILE appears
//! (tools/card_slot.py creates it; the driver's own memory figure is per process on Windows).
use crab_core::player::cutoff::greedy::Scorer;
use crab_inference::spatial::{
    Precision,
    leaf::{LeafCritic, LeafCriticInput, LeafSlots},
};
use std::{collections::BTreeMap, path::Path, time::Instant};

type Res<T> = Result<T, String>;

fn flag(args: &[String], name: &str, default: usize) -> Res<usize> {
    match args.iter().position(|a| a == name) {
        Some(i) => args.get(i + 1).ok_or(format!("{name} needs a value"))?.parse().map_err(|e| format!("{name}: {e}")),
        None => Ok(default),
    }
}

fn stats(values: &mut [f64]) -> (f64, f64, f64) {
    values.sort_by(f64::total_cmp);
    let mean = values.iter().sum::<f64>() / values.len() as f64;
    (values[0], values[values.len() / 2], mean)
}

fn main() -> Res<()> {
    let args: Vec<String> = std::env::args().collect();
    let checkpoint = args.get(1).ok_or("usage: leaf-bench CHECKPOINT [--capacity N] [--shape N] [--iters N] [--traces N]")?;
    let capacity = flag(&args, "--capacity", 128)?;
    let shape = flag(&args, "--shape", capacity)?;
    let iters = flag(&args, "--iters", 200)?;
    let traces = flag(&args, "--traces", 40)?;
    let stop = std::env::var_os("CRAB_CARD_STOP_FILE").map(std::path::PathBuf::from);
    if shape == 0 || shape > capacity {
        return Err("shape must be in 1..=capacity".into());
    }
    let model = LeafCritic::load(Path::new(checkpoint), Precision::F16)?;
    let mut slots = LeafSlots::new(model, capacity)?;
    let rows: Vec<_> = (0..shape as u64).map(|i| LeafCriticInput::synthetic(i + 1)).collect();
    let guard = |slots: &LeafSlots| -> Res<usize> {
        if stop.as_ref().is_some_and(|p| p.exists()) {
            return Err("stopped by the card slot guard".into());
        }
        Ok(slots.card_memory()?.0)
    };
    let before = guard(&slots)?;
    let mut out = Vec::with_capacity(capacity);
    for _ in 0..10 {
        slots.submit_physical(0, &rows, shape)?;
        out.clear();
        slots.collect(0, &mut out)?;
    }
    let warm = guard(&slots)?;
    let checksum: f64 = out.iter().map(|&v| f64::from(v)).sum();

    let (mut submit, mut serial) = (Vec::new(), Vec::new());
    for i in 0..iters {
        let start = Instant::now();
        slots.submit_physical(0, &rows, shape)?;
        submit.push(start.elapsed().as_secs_f64() * 1e3);
        out.clear();
        slots.collect(0, &mut out)?;
        serial.push(start.elapsed().as_secs_f64() * 1e3);
        if i % 32 == 0 {
            guard(&slots)?;
        }
    }
    // The broker's pattern: the next batch is uploaded and queued while the previous one runs.
    let start = Instant::now();
    slots.submit_physical(0, &rows, shape)?;
    let mut slot = 0;
    for i in 0..iters {
        slots.submit_physical(slot ^ 1, &rows, shape)?;
        out.clear();
        slots.collect(slot, &mut out)?;
        slot ^= 1;
        if i % 32 == 0 {
            guard(&slots)?;
        }
    }
    out.clear();
    slots.collect(slot, &mut out)?;
    let pipelined = start.elapsed().as_secs_f64() * 1e3 / (iters + 1) as f64;

    let mut order: Vec<String> = Vec::new();
    let mut by_position: Vec<Vec<f64>> = Vec::new();
    for _ in 0..traces {
        let trace = slots.trace_forward(&rows, shape)?;
        if by_position.is_empty() {
            order = trace.iter().map(|(label, _)| label.clone()).collect();
            by_position = vec![Vec::new(); trace.len()];
        }
        if trace.len() != order.len() {
            return Err("operation sequence changed between forwards".into());
        }
        for (slot, (_, ms)) in by_position.iter_mut().zip(&trace) {
            slot.push(f64::from(*ms));
        }
    }
    let mut ops: BTreeMap<String, (u64, f64, f64)> = BTreeMap::new();
    let (mut total_min, mut total_median) = (0., 0.);
    let mut sequence = Vec::new();
    for (label, values) in order.iter().zip(&mut by_position) {
        let (min, median, _) = stats(values);
        let entry = ops.entry(label.clone()).or_default();
        entry.0 += 1;
        entry.1 += min;
        entry.2 += median;
        total_min += min;
        total_median += median;
        sequence.push(serde_json::json!([label, (min * 1e4).round() / 1e4]));
    }
    let mut table: Vec<_> = ops.into_iter().collect();
    table.sort_by(|a, b| b.1.1.total_cmp(&a.1.1));
    let peak = guard(&slots)?;
    let (submit_min, submit_median, submit_mean) = stats(&mut submit);
    let (serial_min, serial_median, serial_mean) = stats(&mut serial);
    let kernel = |name: &str| crab_inference::spatial::live_kernel(name);
    println!("{}", serde_json::json!({
        "checkpoint": checkpoint, "capacity": capacity, "shape": shape, "iters": iters, "traces": traces,
        "live_kernels": {"CRAB_AXIAL_LANES": kernel("CRAB_AXIAL_LANES"), "CRAB_RESIDUAL_NORM": kernel("CRAB_RESIDUAL_NORM"), "CRAB_PACKED_OPS": kernel("CRAB_PACKED_OPS")},
        "fp16_sum_groups": crab_inference::spatial::acc16_groups(),
        "cudnn_conv": slots.cudnn_conv(),
        "cudnn_version": slots.cudnn_use().map(|u| u.0), "cudnn_calls": slots.cudnn_use().map(|u| u.1),
        "process_view_mib": {"before": before >> 20, "warm": warm >> 20, "end": peak >> 20},
        "checksum": checksum,
        "host_submit_ms": {"min": submit_min, "median": submit_median, "mean": submit_mean},
        "serial_ms": {"min": serial_min, "median": serial_median, "mean": serial_mean},
        "pipelined_ms_per_batch": pipelined,
        "launches": order.len(),
        "device_ms_min_sum": total_min, "device_ms_median_sum": total_median,
        "ops": table.iter().map(|(label, (calls, min, median))| serde_json::json!({
            "op": label, "calls": calls, "min_ms": (min * 1e4).round() / 1e4, "median_ms": (median * 1e4).round() / 1e4,
            "share_of_min": (min / total_min * 1e4).round() / 1e4})).collect::<Vec<_>>(),
        "sequence": sequence,
    }));
    Ok(())
}
