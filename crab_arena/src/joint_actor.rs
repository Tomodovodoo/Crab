use crab_core::{
    klv::Klv,
    movegen::Kwg,
    player::{
        Candidate, Choice, View,
        cutoff::{self, Allocation, Evaluation, RolloutSchedule},
    },
};
use crab_inference::{
    joint_cutoff::{JointModel, private_inputs, root_mp},
    searched_reply::Query,
};
use std::{
    collections::HashMap,
    time::{Duration, Instant},
};

pub fn search(
    model: &JointModel,
    kwg: &Kwg,
    klv: &Klv,
    view: &View,
    seed: u64,
    until: Instant,
    worlds: u64,
    pool: &rayon::ThreadPool,
) -> Result<(Choice, String), String> {
    let start = Instant::now();
    let candidates = cutoff::deep_candidates(kwg, klv, view);
    let field_us = start.elapsed().as_micros();
    let (choice, trace) =
        search_field(model, kwg, klv, view, candidates, seed, until, worlds, pool)?;
    Ok((
        choice,
        format!(
            "{trace} field-us={field_us} total-us={}",
            start.elapsed().as_micros()
        ),
    ))
}

pub fn search_field(
    model: &JointModel,
    kwg: &Kwg,
    klv: &Klv,
    view: &View,
    candidates: Vec<Candidate>,
    seed: u64,
    until: Instant,
    worlds: u64,
    pool: &rayon::ThreadPool,
) -> Result<(Choice, String), String> {
    let (choice, trace, _) = search_field_bounded(
        model,
        kwg,
        klv,
        view,
        candidates,
        seed,
        until,
        worlds,
        pool,
        usize::MAX,
        Duration::ZERO,
    )?;
    Ok((choice, trace))
}

pub fn search_field_bounded(
    model: &JointModel,
    kwg: &Kwg,
    klv: &Klv,
    view: &View,
    candidates: Vec<Candidate>,
    seed: u64,
    until: Instant,
    worlds: u64,
    pool: &rayon::ThreadPool,
    max_batches: usize,
    minimum_gpu_time: Duration,
) -> Result<(Choice, String, usize), String> {
    let mut batches = Vec::new();
    let mut elapsed = Duration::ZERO;
    let mut last_gpu_time = Duration::ZERO;
    let mut native_rows = 0;
    let mut error = None;
    let timing = cutoff::PipelineTiming::default();
    let choice = cutoff::search_batched_timed(
        kwg,
        klv,
        view,
        candidates,
        seed,
        until,
        worlds,
        pool,
        RolloutSchedule {
            batch_size: 64,
            total_plies: 6,
            allocation: Allocation::SuccessiveHalving,
        },
        Evaluation::Learned,
        Some(&timing),
        |leaf, prepared| (leaf, Query::public_cells(prepared, &leaf.board)),
        |rows, deadline, out, _wave| {
            if Instant::now() >= deadline {
                return false;
            }
            let t = Instant::now();
            if rows.len() < 16
                || batches.len() >= max_batches
                || deadline.saturating_duration_since(t) <= last_gpu_time.max(minimum_gpu_time)
            {
                native_rows += rows.len();
                out.extend(
                    rows.iter()
                        .map(|(leaf, _)| leaf.corrected_mp(Default::default()) as f32),
                );
                return true;
            }
            let mut map = HashMap::new();
            let mut cells = Vec::new();
            let mut index = Vec::with_capacity(rows.len());
            let mut inputs = Vec::with_capacity(rows.len());
            for (leaf, packed) in rows {
                let i = *map.entry(&leaf.board).or_insert_with(|| {
                    let i = cells.len() as i32;
                    cells.push(*packed);
                    i
                });
                index.push(i);
                inputs.push(private_inputs(leaf));
            }
            let result = model.predict(&cells, &index, &inputs);
            let pred = match result {
                Ok(p) if p.iter().all(|x| x.is_finite()) => p,
                Ok(_) => {
                    error = Some("nonfinite joint prediction".into());
                    return false;
                }
                Err(e) => {
                    error = Some(e);
                    return false;
                }
            };
            for ((leaf, _), p) in rows.iter().zip(pred.chunks_exact(2)) {
                out.push(root_mp(leaf, p[1]));
            }
            last_gpu_time = t.elapsed();
            elapsed += last_gpu_time;
            batches.push((
                rows.len(),
                if model.reusable_board_bank() {
                    cells.len()
                } else {
                    rows.len()
                },
            ));
            Instant::now() < deadline
        },
    );
    if let Some(e) = error {
        return Err(e);
    }
    let rows: usize = batches.iter().map(|(n, _)| n).sum();
    let encodings: usize = batches.iter().map(|(_, n)| n).sum();
    let trace = format!(
        "search=deep-joint plies=6 crab-rounds={} candidates={} candidate-worlds={} scored-rows={rows} native-query-rows={native_rows} board-encodings={encodings} batches={} scorer-us={} rollout-generation-us={} producer-send-us={} consumer-receive-us={}",
        choice.rounds,
        choice.candidates.len(),
        choice.candidates.iter().map(|c| c.samples).sum::<u64>(),
        batches.len(),
        elapsed.as_micros(),
        timing.generation_us.into_inner(),
        timing.sender_wait_us.into_inner(),
        timing.receiver_wait_us.into_inner()
    );
    Ok((choice, trace, batches.len()))
}
