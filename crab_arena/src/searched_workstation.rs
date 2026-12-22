//! Full-workstation price of a responder-rack control variate on deep finalists.
//! For each pair, X is the native four-reply gap, Y the cheap match-head gap.
//! Both methods observe exactly the same expensive worlds in the same order.
use anyhow::{Context, Result, ensure};
use crab_core::{
    klv::Klv,
    movegen::Kwg,
    player::{
        Candidate, Config, FixedObjective, View, search_timed_scored, searched_settlement::Deals,
    },
};
use crab_inference::searched_reply::{Model, Query};
use rayon::{ThreadPool, prelude::*};
use serde_json::{Value, json};
use std::time::{Duration, Instant};

const EXPENSIVE: usize = 64;
const CHEAP: usize = 256;

/// Include root nomination in the reported elapsed time. The following replay
/// isolates the cost of reducing variance for its two leading actions.
pub(super) fn price(
    pool: &ThreadPool,
    model: &Model,
    lex: &Kwg,
    klv: &Klv,
    v: &View,
    candidates: Vec<Candidate>,
    start: Instant,
    budget: Duration,
    waves: usize,
    seed: u64,
) -> Result<Value> {
    ensure!(pool.current_num_threads() == 12 && waves > 1 && candidates.len() >= 2);
    let admission = start.elapsed();
    let config = Config {
        threads: 12,
        ..Config::default()
    };
    let native = search_timed_scored(
        lex,
        klv,
        v,
        &config,
        start + budget,
        seed,
        candidates,
        FixedObjective::MatchExpectation,
    );
    ensure!(native.rounds > 0, "nomination timed out before one round");
    let nomination = start.elapsed();
    let finalists = &native.candidates[..2];
    let prep = Instant::now();
    let deals = Deals::new(lex, v);
    let probe = deals.fork(&deals.sample(!seed));
    let templates = finalists
        .iter()
        .map(|c| {
            probe
                .play(c)
                .reply_view()
                .context("terminal finalist in rack probe")
        })
        .collect::<Result<Vec<_>>>()?;
    let bank = model
        .prepare_boards(lex, &templates.iter().collect::<Vec<_>>())
        .map_err(anyhow::Error::msg)?;
    model.synchronize().map_err(anyhow::Error::msg)?;
    let preparation = prep.elapsed();
    // Check full reference views for independent allocations, including
    // their score perspectives and post-exchange complementary inventories.
    for j in 0..3 {
        let d = deals.sample(seed.wrapping_add(j));
        let world = deals.fork(&d);
        let queries = finalists
            .iter()
            .map(|c| {
                world
                    .play(c)
                    .reply_view()
                    .map(|v| Query::new(lex, &v))
                    .context("terminal probe")
            })
            .collect::<Result<Vec<_>>>()?;
        let full = model
            .predict(&queries.iter().collect::<Vec<_>>())
            .map_err(anyhow::Error::msg)?;
        let shared = bank
            .common_racks(&[d.responder])
            .map_err(anyhow::Error::msg)?;
        ensure!(
            full.iter()
                .flatten()
                .zip(shared.iter().flatten())
                .all(|(a, b)| (a - b).abs() < 2e-4 * (1. + a.abs())),
            "cached board/rack mismatch"
        );
    }
    let mut records = Vec::with_capacity(waves);
    for wave in 0..waves {
        let sample =
            |i: usize| {
                deals.sample(seed.wrapping_add(
                    0x9e3779b97f4a7c15u64.wrapping_mul((wave * CHEAP + i + 1) as u64),
                ))
            };
        let cpu = |draws: &[crab_core::player::searched_settlement::Deal]| {
            pool.install(|| {
                draws
                    .par_iter()
                    .map(|d| {
                        let world = deals.fork(d);
                        let left = world.play(&finalists[0]).cutoff(klv, 4);
                        let right = world.play(&finalists[1]).cutoff(klv, 4);
                        right - left
                    })
                    .collect::<Vec<_>>()
            })
        };
        let native_wave = || {
            let tick = Instant::now();
            let draws = (0..EXPENSIVE).map(sample).collect::<Vec<_>>();
            let exact = cpu(&draws);
            (tick.elapsed(), exact)
        };
        let hybrid_wave = || -> Result<_> {
            let tick = Instant::now();
            let draws = (0..CHEAP).map(sample).collect::<Vec<_>>();
            let (costly, forecast) = std::thread::scope(|scope| -> Result<_> {
                let worker = scope.spawn(|| cpu(&draws[..EXPENSIVE]));
                let racks = draws.iter().map(|d| d.responder).collect::<Vec<_>>();
                let forecast = bank.common_racks(&racks).map_err(anyhow::Error::msg)?;
                Ok((worker.join().expect("native finalist workers"), forecast))
            })?;
            // All three differences use the rival-minus-incumbent sign of X.
            // A larger opponent score or win probability on the incumbent
            // afterboard favors the rival. Use the training scale for score.
            let cheap = forecast
                .chunks_exact(2)
                .map(|p| {
                    [
                        f64::from(p[0][2]) - f64::from(p[1][2]),
                        (f64::from(p[0][0]) - f64::from(p[1][0])) / 64.,
                        f64::from(p[0][1]) - f64::from(p[1][1]),
                    ]
                })
                .collect::<Vec<_>>();
            Ok((tick.elapsed(), costly, cheap))
        };
        let ((plain_time, x), (combined_time, duplicate, y)) = if wave % 2 == 0 {
            (native_wave(), hybrid_wave()?)
        } else {
            let combined = hybrid_wave()?;
            (native_wave(), combined)
        };
        ensure!(
            x == duplicate,
            "native outcomes differed between timed arms"
        );
        records.push(json!({"native_us":plain_time.as_micros(),"combined_us":combined_time.as_micros(),"native":x,
            "forecast":y.iter().map(|p|p[0]).collect::<Vec<_>>(),
            "reply_score":y.iter().map(|p|p[1]).collect::<Vec<_>>(),
            "reply_bingo":y.iter().map(|p|p[2]).collect::<Vec<_>>() }));
    }
    Ok(
        json!({"seed":seed,"threads":12,"admission_us":admission.as_micros(),"nomination_us":nomination.as_micros(),
          "nomination_ms":budget.as_millis(),"nomination_rounds":native.rounds,"nomination_deep_pairs":native.challenge.as_ref().map(|c|c.pairs),"union":native.candidates.len(),
          "candidates":finalists.iter().map(|c|super::crab::render_row(c.action,c.score,"")).collect::<Vec<_>>(),
          "gpu_setup_us":preparation.as_micros(),"expensive":EXPENSIVE,"cheap":CHEAP,"waves":records}),
    )
}
