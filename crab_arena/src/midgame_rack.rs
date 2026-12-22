//! Compare two public rack priors on the same physical D6 returns. The
//! simulator receives hidden tiles only after both priors have been formed.
use anyhow::{Context, Result, ensure};
use crab_core::{
    Observation,
    belief::{
        Settings,
        history::{History, RackProjection},
        physical_probability,
    },
    klv::Klv,
    movegen::Kwg,
    player::{Candidate, Rng, View, cutoff, searched_settlement::Deals},
    referee::{Draw, Public},
};
use rayon::prelude::*;
use std::time::{Duration, Instant};

struct Prices {
    means: Vec<[f64; 2]>,
    effective: [f64; 2],
}

fn price(
    deals: &Deals<'_>,
    klv: &Klv,
    view: &View,
    projection: &RackProjection,
    field: &[Candidate],
    rounds: usize,
    seed: u64,
    workers: &rayon::ThreadPool,
) -> Prices {
    let tape = workers.install(|| {
        (0..rounds)
            .into_par_iter()
            .map(|i| {
                let ordinal = seed.wrapping_add(i as u64);
                let world = if i % 2 == 0 {
                    deals.sample(ordinal)
                } else {
                    let mut racks = Rng::new(ordinal ^ 0x3f4708cebf10c1aa);
                    deals.with_responder(projection.sample(&mut racks), ordinal)
                };
                let u = physical_probability(&view.unseen, &world.responder);
                let p = projection.probability(&world.responder);
                let weights = [2. * u / (u + p), 2. * p / (u + p)];
                let root = deals.fork(&world);
                let returns = field
                    .iter()
                    .map(|c| root.play(c).cutoff(klv, 5))
                    .collect::<Vec<_>>();
                (weights, returns)
            })
            .collect::<Vec<_>>()
    });
    let mut sums = [0.; 2];
    let mut squares = [0.; 2];
    let mut means = vec![[0.; 2]; field.len()];
    for (w, values) in tape {
        for j in 0..2 {
            sums[j] += w[j];
            squares[j] += w[j] * w[j];
            for (m, x) in means.iter_mut().zip(&values) {
                m[j] += w[j] * x;
            }
        }
    }
    for m in &mut means {
        for j in 0..2 {
            m[j] /= sums[j];
        }
    }
    Prices {
        means,
        effective: std::array::from_fn(|j| sums[j] * sums[j] / squares[j]),
    }
}

fn ranking(prices: &Prices, arm: usize) -> Vec<usize> {
    let mut ranks: Vec<_> = (0..prices.means.len()).collect();
    ranks.sort_by(|&i, &j| prices.means[j][arm].total_cmp(&prices.means[i][arm]));
    ranks
}

pub(super) fn run(
    lex: &Kwg,
    klv: &Klv,
    obs: &Observation<'_, Public, Vec<Draw>>,
    position: (u64, usize, usize),
    seed: u64,
    threads: usize,
) -> Result<()> {
    ensure!((8..=86).contains(&obs.bag_size) && (1..=12).contains(&threads));
    let mut history = History::new(Settings::default(), 0x4c40555d19f104dd);
    let projection = history
        .projection(lex, klv, obs, Instant::now() + Duration::from_secs(600))
        .map_err(anyhow::Error::msg)?
        .context("expected a completed public rack projection")?;
    let workers = rayon::ThreadPoolBuilder::new()
        .num_threads(threads)
        .build()?;
    let view = View::of(obs);
    let deals = Deals::new(lex, &view);
    let broad = cutoff::deep_candidates(lex, klv, &view);
    let screen = price(&deals, klv, &view, &projection, &broad, 64, seed, &workers);
    let mut admitted = Vec::new();
    for arm in 0..2 {
        for i in ranking(&screen, arm).into_iter().take(8) {
            if !admitted.contains(&i) {
                admitted.push(i);
            }
        }
    }
    let field: Vec<_> = admitted.iter().map(|&i| broad[i].clone()).collect();
    let final_prices = price(
        &deals,
        klv,
        &view,
        &projection,
        &field,
        192,
        seed ^ 0x46f5dd13fe6242c8,
        &workers,
    );
    let rows: Vec<_> = field
        .iter()
        .map(|c| super::crab::render_row(c.action, c.score, ""))
        .collect();
    let winners = [0, 1].map(|arm| &rows[ranking(&final_prices, arm)[0]]);
    println!(
        "{}",
        serde_json::json!({"position":position,"seed":seed,"bag":obs.bag_size,
        "broad":broad.len(),"admitted":admitted,"actions":rows,"winners":winners,
        "screen_ess":screen.effective,"final_ess":final_prices.effective,"means":final_prices.means})
    );
    Ok(())
}
