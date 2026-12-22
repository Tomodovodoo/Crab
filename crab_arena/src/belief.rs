//! True-leave log loss of last-move inference on recorded games. Each move
//! is seen as its opponent saw it: the board, that player's own rack and the
//! public move. The mover's recorded rack supplies the true leave.
use super::{Action, Kwg, Match, Rack, game_with_observer};
use anyhow::{Context, Result, anyhow, ensure};
use crab_core::{
    belief::{LastMove, Policy, Predictor, Scored, Seen, Settings, proposals, ways},
    klv::Klv,
    player::Rng,
    referee::{DISTRIBUTION, scalar_board},
};
use std::{
    collections::BTreeMap,
    fs,
    sync::atomic::{AtomicUsize, Ordering},
    time::Instant,
};

const TEMPERATURES: [f32; 7] = [1.0, 2.0, 3.0, 4.0, 6.0, 8.0, 16.0];
const FLOORS: [f32; 3] = [0.01, 0.05, 0.2];
const KINDS: [&str; 3] = ["place", "exchange", "pass"];

struct Job {
    engine: String,
    game: usize,
    last: LastMove,
    rack: Rack,
    gone: Rack,
}

struct Scoredjob {
    uniform: f64,
    /// Model log loss per policy.
    model: Vec<f64>,
    /// Expected optimism of the sampled evidence, per policy.
    bias: Vec<f64>,
    effective: f64,
    racks: usize,
    micros: u64,
}

fn count(rack: &Rack) -> usize {
    rack.iter().map(|&n| usize::from(n)).sum()
}

pub(super) fn parse_rack(text: &str) -> Result<Rack> {
    let mut rack = [0; 27];
    for c in text.bytes() {
        let tile = b"ABCDEFGHIJKLMNOPQRSTUVWXYZ?"
            .iter()
            .position(|&t| t == c)
            .context("invalid recorded rack")?;
        rack[tile] += 1;
    }
    Ok(rack)
}

fn jobs(lex: &Kwg, pairs: &[String]) -> Result<(Vec<Job>, usize, usize)> {
    let mut jobs = Vec::new();
    let (mut games, mut known) = (0, 0);
    for path in pairs {
        let pair: Match = serde_json::from_slice(&fs::read(path)?)?;
        for (leg, game) in pair.games.iter().enumerate() {
            ensure!(game.expired_actor.is_none(), "{path}: game expired");
            let mut ply = 0;
            game_with_observer(
                &pair,
                leg,
                lex,
                None,
                Some(game),
                |observation, played, _| {
                    let public = observation.public;
                    let rack = observation.own.rack;
                    let bag = observation.bag_size;
                    let turn = &game.turns[ply];
                    ply += 1;
                    if bag == 0 {
                        // The mover's rack is the whole unseen pool.
                        known += 1;
                        return Ok(());
                    }
                    let board = scalar_board(&public.board);
                    let mut unseen = DISTRIBUTION;
                    let observer = parse_rack(&turn.racks[1 - public.turn])?;
                    for tile in board.iter().filter(|&&cell| cell != 0).map(|&cell| {
                        if cell & 128 != 0 {
                            26
                        } else {
                            usize::from(cell & 127) - 1
                        }
                    }) {
                        unseen[tile] -= 1;
                    }
                    for (n, held) in unseen.iter_mut().zip(observer) {
                        *n -= held;
                    }
                    let (seen, gone) = match played {
                        Action::Place(tiles) => {
                            let seen = Seen::placed(tiles);
                            let Seen::Place(_, used) = seen else {
                                unreachable!()
                            };
                            (seen, used)
                        }
                        Action::Exchange(tiles) => (Seen::Exchange(count(tiles) as u8), *tiles),
                        Action::Pass => (Seen::Pass, [0; 27]),
                    };
                    jobs.push(Job {
                        engine: pair.players[game.seats[public.turn]].clone(),
                        game: games,
                        last: LastMove::new(board, unseen, bag, seen).map_err(|e| anyhow!(e))?,
                        rack,
                        gone,
                    });
                    Ok(())
                },
            )
            .with_context(|| format!("{path} leg {leg}"))?;
            games += 1;
        }
    }
    Ok((jobs, games, known))
}

fn evaluate(
    lex: &Kwg,
    klv: &Klv,
    job: &Job,
    policies: &[Policy],
    racks: usize,
    seed: u64,
) -> Result<Scoredjob> {
    let start = Instant::now();
    let mut rng = Rng::new(seed);
    let predictor = Predictor::new(lex, klv, &job.last);
    let mut scored = Scored::default();
    let k = policies.len();

    // Evidence: the mean of g over uniform physical racks.
    let hypotheses = job.last.hypotheses(racks, &mut rng);
    let (mut sum, mut squares) = (vec![0.0; k], vec![0.0; k]);
    for (rack, proposal) in &hypotheses.racks {
        predictor.score(rack, &mut scored);
        for (i, policy) in policies.iter().enumerate() {
            let g = proposal * scored.weight(policy, rack);
            sum[i] += g;
            squares[i] += g * g;
        }
    }
    let n = hypotheses.racks.len() as f64;

    // g at the truth. A hidden exchange averages over the discards that
    // could have accompanied the true leave.
    let mut leave = job.rack;
    for (kept, gone) in leave.iter_mut().zip(job.gone) {
        *kept -= gone;
    }
    let mut truth = vec![0.0; k];
    if let Seen::Exchange(exchanged) = job.last.seen {
        let mut pool = job.last.unseen;
        for (n, kept) in pool.iter_mut().zip(leave) {
            *n -= kept;
        }
        let exchanged = usize::from(exchanged);
        let discards = proposals(&pool, exchanged, &leave, racks, &mut rng);
        for (rack, proposal) in &discards.racks {
            predictor.score(rack, &mut scored);
            let mut gone = *rack;
            for (n, kept) in gone.iter_mut().zip(leave) {
                *n -= kept;
            }
            let equity = scored
                .seen
                .iter()
                .find(|(tiles, _)| *tiles == gone)
                .context("exchange missing from legal actions")?
                .1;
            for (i, policy) in policies.iter().enumerate() {
                truth[i] +=
                    proposal * policy.probability(&scored.equities, equity) / ways(rack, &gone);
            }
        }
        // Seven choose the count: the evidence sums discards per rack where
        // a uniform physical discard would average them.
        let orders = (0..exchanged).fold(1.0, |c, i| c * (7 - i) as f64 / (i + 1) as f64);
        for t in &mut truth {
            *t *= orders / (discards.mass * discards.racks.len() as f64);
        }
    } else {
        predictor.score(&job.rack, &mut scored);
        ensure!(
            scored.seen.len() == 1,
            "recorded move missing from legal actions"
        );
        for (i, policy) in policies.iter().enumerate() {
            truth[i] = scored.weight(policy, &job.rack);
        }
    }

    let uniform = -job.last.uniform(&leave).ln();
    let mut model = Vec::new();
    let mut bias = Vec::new();
    for i in 0..k {
        let evidence = sum[i] / (hypotheses.mass * n);
        model.push(uniform - (truth[i] / evidence).ln());
        // ln of a sample mean falls short of ln of the mean by about half
        // its squared coefficient of variation.
        bias.push(if hypotheses.enumerated {
            0.0
        } else {
            (n * squares[i] / (sum[i] * sum[i]) - 1.0) / (2.0 * n)
        });
    }
    let star = policies.len() - 1;
    Ok(Scoredjob {
        uniform,
        model,
        bias,
        effective: sum[star] * sum[star] / squares[star],
        racks: hypotheses.racks.len(),
        micros: start.elapsed().as_micros() as u64,
    })
}

pub(super) fn eval(
    kwg: &str,
    klv: &str,
    racks: &str,
    threads: &str,
    pairs: &[String],
) -> Result<()> {
    let lex = Kwg::from_bytes(&fs::read(kwg)?).map_err(anyhow::Error::msg)?;
    let klv = Klv::from_bytes(&fs::read(klv)?).map_err(anyhow::Error::msg)?;
    let racks: usize = racks.parse()?;
    let threads: usize = threads.parse()?;
    ensure!(
        racks > 0 && threads > 0,
        "racks and threads must be positive"
    );
    let mut policies: Vec<Policy> = TEMPERATURES
        .iter()
        .flat_map(|&temperature| FLOORS.map(|floor| Policy { temperature, floor }))
        .collect();
    // The live actor's policy comes last.
    policies.push(Settings::default().policy);
    let (jobs, games, known) = jobs(&lex, pairs)?;
    let next = AtomicUsize::new(0);
    let mut results: Vec<(usize, Scoredjob)> = std::thread::scope(|scope| {
        let workers: Vec<_> = (0..threads)
            .map(|_| {
                scope.spawn(|| -> Result<Vec<(usize, Scoredjob)>> {
                    let mut done = Vec::new();
                    loop {
                        let i = next.fetch_add(1, Ordering::Relaxed);
                        let Some(job) = jobs.get(i) else {
                            return Ok(done);
                        };
                        done.push((i, evaluate(&lex, &klv, job, &policies, racks, i as u64)?));
                    }
                })
            })
            .collect();
        let mut all = Vec::new();
        for worker in workers {
            all.extend(worker.join().expect("worker panicked")?);
        }
        Ok::<_, anyhow::Error>(all)
    })?;
    results.sort_by_key(|r| r.0);
    println!(
        "{} pairs, {games} games, {} moves scored with the bag in play, {known} skipped with an empty bag, up to {racks} racks per move",
        pairs.len(),
        jobs.len()
    );
    let mut engines: Vec<&str> = jobs.iter().map(|j| j.engine.as_str()).collect();
    engines.sort_unstable();
    engines.dedup();
    for engine in engines {
        let rows: Vec<(&Job, &Scoredjob)> = jobs
            .iter()
            .zip(results.iter().map(|r| &r.1))
            .filter(|(j, _)| j.engine == engine)
            .collect();
        let n = rows.len() as f64;
        let uniform = rows.iter().map(|r| r.1.uniform).sum::<f64>() / n;
        println!(
            "\nmover {engine}: {} moves, uniform physical log loss {uniform:.4} nats, mean {:.0} racks, {:.1} effective, {:.1} ms per move",
            rows.len(),
            rows.iter().map(|r| r.1.racks as f64).sum::<f64>() / n,
            rows.iter().map(|r| r.1.effective).sum::<f64>() / n,
            rows.iter().map(|r| r.1.micros as f64).sum::<f64>() / n / 1e3,
        );
        println!(
            "  temperature floor  model loss  gain vs uniform  game-clustered SE  sampling bias"
        );
        for (i, policy) in policies.iter().enumerate() {
            // Standard error from per-game sums of the paired difference.
            let mut by_game: BTreeMap<usize, (f64, f64)> = BTreeMap::new();
            for (job, scored) in &rows {
                let entry = by_game.entry(job.game).or_default();
                entry.0 += scored.uniform - scored.model[i];
                entry.1 += 1.0;
            }
            let gain = by_game.values().map(|g| g.0).sum::<f64>() / n;
            let groups = by_game.len() as f64;
            let error = (by_game
                .values()
                .map(|g| (g.0 - g.1 * gain).powi(2))
                .sum::<f64>()
                * groups
                / (groups - 1.0))
                .sqrt()
                / n;
            println!(
                "  {:>11} {:>5}  {:>10.4}  {:>+15.4}  {:>17.4}  {:>13.4}{}",
                policy.temperature,
                policy.floor,
                uniform - gain,
                gain,
                error,
                rows.iter().map(|r| r.1.bias[i]).sum::<f64>() / n,
                if i + 1 == policies.len() {
                    "  live"
                } else {
                    ""
                }
            );
        }
        let live = policies.len() - 1;
        for (kind, name) in KINDS.iter().enumerate() {
            let of_kind: Vec<_> = rows
                .iter()
                .filter(|(j, _)| {
                    kind == match j.last.seen {
                        Seen::Place(..) => 0,
                        Seen::Exchange(_) => 1,
                        Seen::Pass => 2,
                    }
                })
                .collect();
            if of_kind.is_empty() {
                continue;
            }
            let m = of_kind.len() as f64;
            println!(
                "  live policy on {} {name} moves: uniform {:.4}, model {:.4}",
                of_kind.len(),
                of_kind.iter().map(|r| r.1.uniform).sum::<f64>() / m,
                of_kind.iter().map(|r| r.1.model[live]).sum::<f64>() / m
            );
        }
    }
    Ok(())
}

/// Summarizes what inference cost the searched actors in recorded pairs.
pub(super) fn overhead(pairs: &[String]) -> Result<()> {
    // Turns, budget ms, elapsed ms, worst elapsed minus budget, rounds,
    // inferring turns, racks, effective racks, inference ms.
    let mut by_player: BTreeMap<String, [f64; 9]> = BTreeMap::new();
    let (mut games, mut expired) = (0, 0);
    for path in pairs {
        let pair: Match = serde_json::from_slice(&fs::read(path)?)?;
        for game in &pair.games {
            games += 1;
            expired += usize::from(game.expired_actor.is_some());
            for turn in game.turns.iter().filter(|t| t.bag_count > 0) {
                let (Some(row), Some(budget)) = (&turn.row, turn.budget_ms) else {
                    continue;
                };
                let field = |name: &str| {
                    let (_, rest) = row.split_once(name)?;
                    rest.split([' ', ']']).next()?.parse::<f64>().ok()
                };
                let Some(rounds) = field("crab-rounds=") else {
                    continue;
                };
                let sums = by_player
                    .entry(pair.players[turn.actor].clone())
                    .or_default();
                let elapsed = turn.elapsed_ns as f64 / 1e6;
                sums[0] += 1.0;
                sums[1] += budget as f64;
                sums[2] += elapsed;
                sums[3] = sums[3].max(elapsed - budget as f64);
                sums[4] += rounds;
                if let (Some(racks), Some(effective), Some(micros)) =
                    (field("belief-racks="), field("effective="), field("us="))
                {
                    sums[5] += 1.0;
                    sums[6] += racks;
                    sums[7] += effective;
                    sums[8] += micros / 1e3;
                }
            }
        }
    }
    println!(
        "{} pairs, {games} games, {expired} clock expiries; searched turns with the bag in play:",
        pairs.len()
    );
    for (player, s) in by_player {
        println!(
            "{player}: {} turns, mean budget {:.1} ms, mean elapsed {:.1} ms, worst overrun {:+.1} ms, mean {:.1} rounds",
            s[0],
            s[1] / s[0],
            s[2] / s[0],
            s[3],
            s[4] / s[0]
        );
        if s[5] > 0.0 {
            println!(
                "  inference on {} turns: mean {:.0} racks scored, {:.1} effective, {:.1} ms, {:.1}% of elapsed time",
                s[5],
                s[6] / s[5],
                s[7] / s[5],
                s[8] / s[5],
                100.0 * s[8] / s[2]
            );
        }
    }
    Ok(())
}
