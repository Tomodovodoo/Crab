use super::*;
use anyhow::ensure;
use crab_core::{
    klv::Klv,
    player::{
        Candidate, Choice,
        cutoff::{self, Allocation, Evaluation, RolloutSchedule},
    },
};
use crab_inference::spatial::response::{ReplyQuery, ResponseBank, SampledRacks};
use std::{collections::HashMap, sync::atomic::Ordering::Relaxed, time::Duration};

/// Estimate the sampling error of a native prefix on the same sequence of
/// deals. All D6 outcomes and all simulated replies come from the native actor.
pub(super) fn race(
    net: &Net,
    bank: &ResponseBank<'_>,
    lex: &Kwg,
    klv: &Klv,
    v: &View,
    field: Vec<Candidate>,
    public: &[&ReplyQuery],
    seed: u64,
    end: Instant,
    workers: &rayon::ThreadPool,
) -> Result<(Choice, serde_json::Value)> {
    let estimates = cutoff::WorldControl::default();
    let draw_counts: Vec<_> = field.iter().map(|c| c.action.consumed()).collect();
    let keeps: Vec<_> = draw_counts
        .iter()
        .map(|used| std::array::from_fn::<_, 27, _>(|t| v.rack[t] - used[t]))
        .collect();
    let counts: Vec<_> = draw_counts
        .iter()
        .map(|used| used.iter().map(|&n| usize::from(n)).sum::<usize>())
        .collect();
    let mut prefix = vec![vec![0f64]; field.len()];
    let mut samples = 0;
    let mut gpu = Duration::ZERO;
    let mut generation = Duration::ZERO;
    let mut batches = 0;
    let choice = std::thread::scope(|scope| -> Result<_> {
        let race = scope.spawn(|| {
            cutoff::search_batched(
                lex,
                klv,
                v,
                field.clone(),
                seed,
                end,
                u64::MAX,
                workers,
                RolloutSchedule {
                    batch_size: 256,
                    total_plies: 6,
                    allocation: Allocation::SuccessiveHalving,
                },
                Evaluation::WorldControl(&estimates),
                |_, _| (),
                |_, _, _| unreachable!(),
            )
        });
        let setup = Instant::now();
        let matrix = text(bank.control_matrix(public))?;
        text(net.synchronize())?;
        gpu += setup.elapsed();
        let mut tape = cutoff::common_openings(v, seed);
        let mut anagrams = HashMap::new();
        let mut count_words = |rack| {
            *anagrams
                .entry(rack)
                .or_insert_with(|| lex.word_map().seven_letter_words(&rack))
        };
        let mut reserve = Duration::from_millis(8);
        let per_batch = 32;
        while samples < 512
            && !race.is_finished()
            && end.saturating_duration_since(Instant::now()) > reserve
        {
            let begin = Instant::now();
            let mut q = Vec::with_capacity(per_batch * field.len());
            for _ in 0..per_batch {
                let (opponent, refill) = tape.next().unwrap();
                let other = count_words(opponent);
                for (i, &kept) in keeps.iter().enumerate() {
                    let mut mover = kept;
                    for &tile in refill[..counts[i]].iter().flatten() {
                        mover[usize::from(tile)] += 1;
                    }
                    q.push(SampledRacks::new(
                        mover,
                        opponent,
                        [count_words(mover), other],
                    ));
                }
            }
            generation += begin.elapsed();
            if end.saturating_duration_since(Instant::now()) <= reserve {
                break;
            }
            let start = Instant::now();
            let pred = text(matrix.predict(&q))?;
            text(net.synchronize())?;
            let elapsed = start.elapsed();
            reserve = Duration::from_millis(3) + elapsed * 2;
            gpu += elapsed;
            ensure!(pred.len() == q.len());
            for scores in pred.chunks_exact(field.len()) {
                for (p, &score) in prefix.iter_mut().zip(scores) {
                    p.push(p.last().unwrap() + 2. * f64::from(score - 0.5));
                }
            }
            samples += per_batch;
            batches += 1;
            estimates.publish(prefix.clone());
        }
        Ok(race.join().expect("native control race panicked"))
    })?;
    Ok((
        choice,
        json!({"boards":1,"samples":samples,"queries":samples*field.len(),"batches":batches,"gpu_us":gpu.as_micros(),
        "generation_us":generation.as_micros(),"halving_uses":estimates.halving_uses.load(Relaxed),"final_used":estimates.final_used.load(Relaxed)}),
    ))
}
