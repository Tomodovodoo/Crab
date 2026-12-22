//! Replay a train-split wave and compare deterministic low-bag allocations.
use anyhow::{Context, Result, ensure};
use crab_arena::{
    gen0::{self, PublicAction, Row},
    stage2_raw::RawGameManifest,
};
use crab_core::{
    Seat,
    klv::Klv,
    movegen::{Action, Kwg},
    player::{self, View, cutoff},
    referee::Referee,
};
use rand::{Rng, SeedableRng, rngs::StdRng};
use serde_json::{Value, json};
use std::{
    fs,
    io::Write,
    path::Path,
    sync::atomic::Ordering::Relaxed,
    time::{Duration, Instant},
};

fn mix(mut x: u64) -> u64 {
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d049bb133111eb);
    x ^ (x >> 31)
}

fn recorded(row: &Row, next: Option<&Row>, view: &View) -> Result<Action> {
    Ok(match row.reply.context("recorded reply")?.action {
        PublicAction::Place(slots) => Action::Place(slots),
        PublicAction::Pass => Action::Pass,
        PublicAction::Exchange(n) => {
            let kept = next.context("next row after exchange")?.kept[0];
            let exchanged: crab_core::Rack = std::array::from_fn(|i| view.rack[i] - kept[i]);
            ensure!(exchanged.iter().sum::<u8>() == n);
            Action::Exchange(exchanged)
        }
    })
}

fn root(dir: &Path, k: &Kwg, seed: u64) -> Result<Option<(View, u64, u16, u8, Action)>> {
    let dir = dir.join(seed.to_string());
    let manifest: RawGameManifest = serde_json::from_slice(&fs::read(dir.join("manifest.json"))?)?;
    ensure!(manifest.seed == seed && manifest.search_seed == seed && manifest.leg == 0);
    let (d, _) = manifest
        .shard
        .read_with_targets(&dir)?
        .pop()
        .context("missing game")?;
    let eligible: Vec<_> = d
        .rows
        .iter()
        .filter(|r| r.depth == 0 && (2..=7).contains(&r.bag))
        .collect();
    if eligible.is_empty() {
        return Ok(None);
    }
    let wanted = eligible[mix(seed ^ 0x731aa4d2) as usize % eligible.len()].ply;
    let turns: Value = serde_json::from_slice(&fs::read(dir.join("turns.json"))?)?;
    let mut game = Referee::with_opening_scores(seed, [0, 0]);
    let mut rng = StdRng::seed_from_u64(seed);
    for ply in 0..=wanted {
        let v = View::of(&game.observation(if ply % 2 == 0 {
            Seat::First
        } else {
            Seat::Second
        }));
        let t = &turns["turns"][usize::from(ply)];
        ensure!(t["ply"].as_u64() == Some(ply.into()));
        let bag = v.unseen.iter().map(|&x| usize::from(x)).sum::<usize>() - v.opponent_rack_size;
        let (a, score) = if bag >= 8 {
            let full = rng.gen_ratio(1, 8);
            let _: u64 = rng.r#gen();
            ensure!(t["kind"] == if full { "full" } else { "fast" });
            (
                crab_arena::stage2_tape::recorded(&t["played"])?.context("missing played move")?,
                t["score"].as_i64().context("missing score")? as i32,
            )
        } else {
            let r = d
                .rows
                .iter()
                .find(|r| r.depth == 0 && r.ply == ply)
                .context("missing factual row")?;
            ensure!(
                r.board == v.board
                    && r.bag as usize == bag
                    && r.scores == [v.scores[1], v.scores[0]]
            );
            let next = d.rows.iter().find(|r| r.depth == 0 && r.ply == ply + 1);
            let a = recorded(r, next, &v)?;
            let tape = rng.r#gen();
            if ply == wanted {
                return Ok(Some((v, tape, ply, r.bag, a)));
            }
            (a, r.reply.unwrap().score)
        };
        let scored = game
            .play(a.try_into().map_err(anyhow::Error::msg)?, |w| {
                k.contains_word(w)
            })
            .map_err(anyhow::Error::msg)?;
        ensure!(scored == score);
    }
    unreachable!()
}

fn cpu_seconds() -> Option<f64> {
    crab_arena::process_time::cpu_ns(None)
        .ok()
        .map(|ns| ns as f64 * 1e-9)
}

fn main() -> Result<()> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    let (args, flat_caps) = match args.split_last() {
        Some((last, rest)) if last == "--flat-caps" => (rest, true),
        _ => (args.as_slice(), false),
    };
    let [graph, klv, raw, start, number, threads, out] = args else {
        anyhow::bail!(
            "late-prune-grade KWG KLV WAVE_DIR ROOT_OFFSET ROOT_COUNT THREADS OUT.jsonl [--flat-caps]"
        )
    };
    ensure!(crab_arena::factual::digest(Path::new(graph))? == crab_arena::factual::GRAPH);
    ensure!(crab_arena::factual::digest(Path::new(klv))? == gen0::KLV_SHA256);
    let k = Kwg::from_bytes(&fs::read(graph)?).map_err(anyhow::Error::msg)?;
    k.word_map();
    let l = Klv::from_bytes(&fs::read(klv)?).map_err(anyhow::Error::msg)?;
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(threads.parse()?)
        .build()?;
    let mut seeds = Vec::new();
    for entry in fs::read_dir(raw)? {
        let p = entry?.path();
        if let Some(seed) = p
            .file_name()
            .and_then(|n| n.to_str())
            .and_then(|s| s.parse::<u64>().ok())
            && gen0::split(seed) == 0
            && p.join("manifest.json").is_file()
        {
            seeds.push(seed);
        }
    }
    seeds.sort_by_key(|s| mix(*s ^ 0x79aafb01));
    let offset: usize = start.parse()?;
    let count: usize = number.parse()?;
    ensure!(count > 0 && offset.checked_add(count).is_some());
    let mut seen = 0;
    let mut file = fs::OpenOptions::new()
        .create_new(true)
        .write(true)
        .open(out)?;
    for seed in seeds {
        let Some((v, tape, ply, bag, played)) = root(Path::new(raw), &k, seed)? else {
            continue;
        };
        seen += 1;
        if seen <= offset {
            continue;
        }
        let admission_start = Instant::now();
        let admission_cpu = cpu_seconds();
        let field = cutoff::deep_candidates(&k, &l, &v);
        let admission_cpu = cpu_seconds().zip(admission_cpu).map(|(b, a)| b - a);
        let admission_wall = admission_start.elapsed().as_secs_f64();
        let run = |pruned, cap, tape, input: Vec<player::Candidate>| {
            let priors = vec![None; input.len()];
            let eval = if pruned {
                cutoff::Evaluation::FixedPrunedNative
            } else {
                cutoff::Evaluation::Native { root_mp: &priors }
            };
            let timing = cutoff::PipelineTiming::default();
            let start = Instant::now();
            let cpu = cpu_seconds();
            let result = cutoff::search_batched_timed(
                &k,
                &l,
                &v,
                input,
                tape,
                start + Duration::from_secs(3600),
                cap,
                &pool,
                cutoff::DEEP,
                eval,
                Some(&timing),
                |_, _| (),
                |_, _, _, _| unreachable!(),
            );
            let used_cpu = cpu_seconds().zip(cpu).map(|(b, a)| b - a);
            let wall = start.elapsed().as_secs_f64();
            let samples: u64 = result.candidates.iter().map(|a| a.samples).sum();
            let info = json!({"wall":wall,"cpu":used_cpu,"worlds":result.rounds,"samples":samples,
               "executed":timing.executed_native_branches.load(Relaxed)});
            (result, info)
        };
        if flat_caps {
            let order = if seen % 2 == 0 {
                [256, 512]
            } else {
                [512, 256]
            };
            let mut costs = json!({});
            let mut nominees = vec![played];
            let mut choices = Vec::new();
            for cap in order {
                let (choice, mut cost) = run(false, cap, tape, field.clone());
                ensure!(choice.rounds == cap);
                cost["agree"] = (choice.action == played).into();
                costs[cap.to_string()] = cost;
                choices.push((cap, choice.action));
                if !nominees.contains(&choice.action) {
                    nominees.push(choice.action);
                }
            }
            if nominees.len() > 1 {
                let finalists = nominees
                    .iter()
                    .map(|&a| field.iter().find(|r| r.action == a).unwrap().clone())
                    .collect();
                let (priced, _) = run(false, 4096, tape ^ 0x88fa40db62539132, finalists);
                ensure!(priced.rounds == 4096);
                let value = |a| {
                    priced
                        .candidates
                        .iter()
                        .find(|r| r.action == a)
                        .unwrap()
                        .mean
                };
                for (cap, action) in choices {
                    costs[cap.to_string()]["fresh_delta"] = (value(action) - value(played)).into();
                }
            } else {
                for cap in order {
                    costs[cap.to_string()]["fresh_delta"] = 0.0.into();
                }
            }
            serde_json::to_writer(
                &mut file,
                &json!({
                    "index":seen-1, "seed":seed, "ply":ply, "bag":bag,
                    "admission_cpu":admission_cpu, "admission_wall":admission_wall, "caps":costs
                }),
            )?;
            writeln!(file)?;
            file.flush()?;
            if seen == offset + count {
                return Ok(());
            }
            continue;
        }
        let flat_search = || run(false, 1024, tape, field.clone());
        let pruned_search = || run(true, 1024, tape, field.clone());
        let ((flat, flat_cost), (pruned, pruned_cost)) = if seen % 2 == 0 {
            (flat_search(), pruned_search())
        } else {
            let first = pruned_search();
            (flat_search(), first)
        };
        ensure!(
            flat.rounds == 1024 && flat.action == played,
            "flat replay mismatch on seed {seed} ply {ply}"
        );
        let agree = flat.action == pruned.action;
        let price = if agree {
            0.
        } else {
            let pair = [flat.candidates[0].clone(), pruned.candidates[0].clone()];
            let (priced, _) = run(false, 4096, tape ^ 0x88fa40db62539132, pair.to_vec());
            ensure!(priced.rounds == 4096);
            let value = |a| {
                priced
                    .candidates
                    .iter()
                    .find(|r| r.action == a)
                    .unwrap()
                    .mean
            };
            value(pruned.action) - value(played)
        };
        serde_json::to_writer(
            &mut file,
            &json!({
                "index": seen - 1,
                "seed": seed,
                "ply": ply,
                "bag": bag,
                "admission_cpu": admission_cpu,
                "admission_wall": admission_wall,
                "selection_seed": tape,
                "field": field.len(),
                "flat": flat_cost,
                "pruned": pruned_cost,
                "flat_move": format!("{played:?}"),
                "pruned_move": format!("{:?}", pruned.action),
                "agree": agree,
                "fresh_delta": price
            }),
        )?;
        writeln!(file)?;
        file.flush()?;
        if seen == offset + count {
            return Ok(());
        }
    }
    anyhow::bail!("insufficient eligible roots")
}
