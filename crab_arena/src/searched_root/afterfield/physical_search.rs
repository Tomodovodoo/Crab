//! Directly value complete common worlds after the opponent's public searched
//! reply. The scorer sees both physical racks only after that choice is fixed.
use super::*;
use crab_core::player::searched_settlement::SearchedPrefix;
use crab_inference::lane::{PhysicalInput, PhysicalLines};
use rand::{RngCore, SeedableRng, rngs::StdRng};
use std::time::Instant;

enum Leaf {
    Physical(Box<PhysicalInput>),
    Settled(f64),
    Native(f64),
}

fn bypass(prefix: &SearchedPrefix<'_>, lex: &Kwg, klv: &Klv, until: Instant) -> Leaf {
    let (value, resolved) = prefix.boundary_value(lex, klv, until);
    if resolved {
        Leaf::Settled(value)
    } else {
        Leaf::Native(value)
    }
}

fn evaluate(world: &Fork<'_>, c: &Candidate, lex: &Kwg, klv: &Klv, until: Instant) -> Leaf {
    let child = world.play(c);
    let mut prefix = child.searched_prefix(8);
    let before = prefix.next_view();
    if let Some((action, points)) = prefix.advance(klv) {
        if !prefix.is_terminal() && prefix.bag_tiles() > 0 {
            return Leaf::Physical(Box::new(PhysicalInput::from_prefix(
                &prefix, &before, action, points, klv,
            )));
        }
    }
    bypass(&prefix, lex, klv, until)
}

pub(super) fn search(
    net: &PhysicalLines,
    lex: &Kwg,
    klv: &Klv,
    view: &View,
    mut field: Vec<Candidate>,
    seed: u64,
    until: Instant,
    limit: u64,
    pool: &rayon::ThreadPool,
    batch: usize,
    average_refills: bool,
    work: &mut Work,
) -> Result<Choice> {
    let deals = Deals::new(lex, view);
    let width = field.len();
    ensure!(width > 0 && batch > 0);
    let mut active: Vec<_> = (0..width).collect();
    let mut sums = vec![0.; width];
    let mut squares = vec![0.; width * width];
    let mut rng = StdRng::seed_from_u64(seed);
    let mut rounds = 0u64;
    let mut stage = 8u64;
    while rounds < limit && Instant::now() < until {
        let start = rounds;
        let want = (stage - start).min(limit - start) as usize;
        let wave = (batch / active.len()).clamp(1, 8);
        let ids = (0..want).map(|_| rng.next_u64()).collect::<Vec<_>>();
        // Bound prefetch to one wave. Cancellation propagates on drop of rx;
        // a late wave supplies neither a nominee nor a partial world prefix.
        std::thread::scope(|scope| -> Result<()> {
            let (tx, rx) = std::sync::mpsc::sync_channel(1);
            let cohort = &active;
            let candidates = &field;
            let common = &deals;
            let producer = scope.spawn(move || {
                let mut generation_us = 0;
                let mut blocked_us = 0;
                for seeds in ids.chunks(wave) {
                    if Instant::now() >= until {
                        break;
                    }
                    let start = Instant::now();
                    let worlds: Vec<_> = seeds
                        .iter()
                        .map(|&s| common.fork(&common.sample(s)))
                        .collect();
                    let rows = pool.install(|| {
                        (0..worlds.len() * cohort.len())
                            .into_par_iter()
                            .map(|j| {
                                if Instant::now() >= until {
                                    return None;
                                }
                                Some(evaluate(
                                    &worlds[j / cohort.len()],
                                    &candidates[cohort[j % cohort.len()]],
                                    lex,
                                    klv,
                                    until,
                                ))
                            })
                            .collect::<Option<Vec<_>>>()
                    });
                    generation_us += start.elapsed().as_micros() as u64;
                    let Some(rows) = rows else { break };
                    let send = Instant::now();
                    let delivered = tx.send((rows, seeds.to_vec())).is_ok();
                    blocked_us += send.elapsed().as_micros() as u64;
                    if !delivered {
                        break;
                    }
                }
                (generation_us, blocked_us)
            });
            while Instant::now() < until {
                let wait = Instant::now();
                let Ok((rows, world_seeds)) = rx.recv() else {
                    break;
                };
                work.consumer_wait_us += wait.elapsed().as_micros() as u64;
                if Instant::now() >= until {
                    break;
                }
                let mut obs = vec![];
                let mut values = vec![];
                let mut offsets = vec![];
                let mut settled = 0;
                let mut native = 0;
                let mut physical_count = 0;
                let mut denominators = Vec::with_capacity(rows.len());
                let replica_seeds: Vec<_> = if average_refills {
                    world_seeds
                        .iter()
                        .map(|seed| {
                            let mut rng = StdRng::seed_from_u64(seed ^ 0x106b3fa7da21cc83);
                            [rng.next_u64(), rng.next_u64(), rng.next_u64()]
                        })
                        .collect()
                } else {
                    vec![]
                };
                for (j, row) in rows.into_iter().enumerate() {
                    denominators.push(1.);
                    match row {
                        Leaf::Physical(input) => {
                            physical_count += 1;
                            if average_refills && input.context[87] == 1. {
                                for &draw in &replica_seeds[j / cohort.len()] {
                                    offsets.push(values.len());
                                    obs.push(refills::shuffle_refills(
                                        &input,
                                        klv,
                                        draw,
                                        refills::Refill::Last,
                                    ));
                                }
                                denominators[j] = 4.;
                            }
                            offsets.push(values.len());
                            obs.push(*input);
                            values.push(0.);
                        }
                        Leaf::Settled(v) => {
                            values.push(v);
                            settled += 1;
                        }
                        Leaf::Native(v) => {
                            values.push(v);
                            native += 1;
                        }
                    }
                }
                let start = Instant::now();
                for (chunk, at) in obs.chunks(batch).zip(offsets.chunks(batch)) {
                    if Instant::now() >= until {
                        break;
                    }
                    for ((v, input), &i) in net
                        .predict(chunk)
                        .map_err(anyhow::Error::msg)?
                        .iter()
                        .zip(chunk)
                        .zip(at)
                    {
                        ensure!(v.iter().all(|p| p.is_finite()));
                        // At depth two the last mover was the opponent.
                        values[i] += (1. - net.match_points(input, *v)) / denominators[i];
                    }
                    work.reply_rows += chunk.len();
                }
                work.scoring_us += start.elapsed().as_micros() as u64;
                if Instant::now() >= until {
                    break;
                }
                work.committed_neural += physical_count;
                work.native_bypasses += native;
                work.committed_settlements += settled;
                for v in values.chunks_exact(active.len()) {
                    rounds += 1;
                    for (i, &a) in active.iter().enumerate() {
                        sums[a] += v[i];
                        for (j, &b) in active.iter().enumerate() {
                            squares[a * width + b] += (v[i] - v[j]).powi(2);
                        }
                    }
                }
            }
            drop(rx);
            let (generated, blocked) = producer
                .join()
                .map_err(|_| anyhow::anyhow!("searched reply generator panicked"))?;
            work.generation_us += generated;
            work.producer_wait_us += blocked;
            Ok(())
        })?;
        if rounds == start {
            break;
        }
        for &i in &active {
            field[i].samples = rounds;
            field[i].mean = sums[i] / rounds as f64;
        }
        active.sort_by(|&a, &b| field[b].mean.total_cmp(&field[a].mean).then(a.cmp(&b)));
        if rounds >= 16 && active.len() > 2 {
            let leader = active[0];
            let second = active[1];
            let n = rounds as f64;
            active.retain(|&i| {
                let gap = field[leader].mean - field[i].mean;
                let se = ((squares[leader * width + i] / n - gap * gap).max(0.) / (n - 1.)).sqrt();
                i == leader || i == second || gap <= 2.75 * se + 0.002
            });
        }
        stage = stage.saturating_mul(2).min(rounds.saturating_add(256));
    }
    let winner = active[0];
    work.corrected = rounds;
    work.cutoff_samples = field.iter().map(|c| c.samples).collect();
    field.swap(0, winner);
    Ok(Choice {
        action: field[0].action,
        score: field[0].score,
        candidates: field,
        rounds,
        challenge: None,
        belief: None,
    })
}
