use super::*;
use crab_core::player::cutoff::greedy::{self, Horizon, teacher};
use crab_inference::spatial::{Precision, leaf::LeafCritic};
use rayon::prelude::*;

/// Reprice only the native screen. The reference move is taken from a completed
/// native turn whose receipt proves 1,024 samples on every candidate.
pub fn recall(args: &[String]) -> Result<()> {
    let [panel, worlds] = args else {
        anyhow::bail!("late-screen-recall PANEL WORLDS|regret");
    };
    let regret = worlds == "regret";
    let worlds: u64 = if regret { 1024 } else { worlds.parse()? };
    ensure!((1..=1024).contains(&worlds));
    let jobs: Vec<[std::path::PathBuf; 2]> = serde_json::from_slice(&fs::read(panel)?)?;
    let first: Request =
        serde_json::from_slice(&fs::read(&jobs.first().context("empty panel")?[0])?)?;
    let lex = Kwg::from_bytes(&first.kwg.read()?).map_err(anyhow::Error::msg)?;
    lex.word_map();
    let klv = Klv::from_bytes(&first.klv.read()?).map_err(anyhow::Error::msg)?;
    crab_arena::gen0::pin_workstation()?;
    let workers = rayon::ThreadPoolBuilder::new().num_threads(12).build()?;
    for [request, result] in jobs {
        let bytes = fs::read(request)?;
        let req: Request = serde_json::from_slice(&bytes)?;
        let r: serde_json::Value = serde_json::from_slice(&fs::read(result)?)?;
        ensure!(
            r["request_sha256"] == arena_record::hash(&bytes)
                && r["seed"] == req.seed
                && req.kwg.sha256 == first.kwg.sha256
                && req.klv.sha256 == first.klv.sha256
        );
        let e = req.entry.as_ref().context("missing recorded entry")?;
        let (mut game, _, seats) = entry::restore(e, &lex)?;
        let turns = r["games"][0]["turns"].as_array().context("missing turns")?;
        for (ply, t) in turns.iter().enumerate().skip(e.ply) {
            let seat = ply % 2;
            let obs = game.observation(if seat == 0 { Seat::First } else { Seat::Second });
            ensure!(
                obs.public.turn == seat
                    && t["actor"] == seats[seat]
                    && t["bag_count"] == obs.bag_size
            );
            let (action, score) = arena_record::action(
                t["row"].as_str().context("missing action")?,
                &obs.public.board,
                false,
            )?;
            if (2..=7).contains(&obs.bag_size) {
                let w = &t["work"];
                ensure!(
                    w["unit"] == "worlds"
                        && w["min_samples"] == 1024
                        && w["max_samples"] == 1024
                        && w["fallback"] == false
                );
                let view = View::of(&obs);
                let seed = turn_seed(req.actors[seats[seat]].policy_seed, 0, ply);
                let start = Instant::now();
                let field = cutoff::deep_candidates(&lex, &klv, &view);
                if regret {
                    let until = start + Duration::from_secs(600);
                    let reference = cutoff::search_deep_field(
                        &lex,
                        &klv,
                        &view,
                        field.clone(),
                        seed,
                        until,
                        1024,
                        &workers,
                    );
                    ensure!(
                        reference.rounds == 1024
                            && reference.candidates.iter().all(|c| c.samples == 1024)
                    );
                    ensure!(
                        crab_core::referee::Action::try_from(reference.action)
                            .map_err(anyhow::Error::msg)?
                            == action,
                        "native reference move differs from recorded move on {}",
                        req.seed
                    );
                    let reference_us = start.elapsed().as_micros();
                    for n in [4, 16, 256] {
                        let time = Instant::now();
                        let shortlist = cutoff::search_deep_field(
                            &lex,
                            &klv,
                            &view,
                            field.clone(),
                            seed,
                            until,
                            n,
                            &workers,
                        );
                        ensure!(shortlist.rounds == n);
                        for k in [4, 6] {
                            let mut best = f64::NEG_INFINITY;
                            let mut included = false;
                            for c in shortlist.candidates.iter().take(k) {
                                let arm = reference
                                    .candidates
                                    .iter()
                                    .find(|r| r.action == c.action)
                                    .context("unknown shortlisted move")?;
                                included |= c.action == reference.action;
                                best = best.max(arm.mean);
                            }
                            println!(
                                "{}",
                                json!({"seed":req.seed,"ply":ply,"seat":seat,"bag":obs.bag_size,"width":k,
                                "worlds":n,"included":included,"regret":reference.candidates[0].mean-best,
                                "screen_us":time.elapsed().as_micros(),"reference_us":reference_us})
                            );
                        }
                    }
                    break;
                }
                let chosen = cutoff::search_batched(
                    &lex,
                    &klv,
                    &view,
                    field,
                    seed,
                    start + Duration::from_secs(240),
                    worlds,
                    &workers,
                    cutoff::DEEP,
                    cutoff::Evaluation::FixedPrunedNative,
                    |_, _| (),
                    |_, _, _| unreachable!(),
                );
                ensure!(chosen.rounds == worlds);
                let rank = chosen.candidates.iter().position(|c| {
                    crab_core::referee::Action::try_from(c.action).ok().as_ref() == Some(&action)
                });
                println!(
                    "{}",
                    json!({"seed":req.seed,"ply":ply,"seat":seat,"bag":obs.bag_size,"rank":rank.map(|i|i+1),
                    "worlds":worlds,"us":start.elapsed().as_micros(),"native_us":t["elapsed_ns"].as_u64().unwrap_or(0)/1000})
                );
                break;
            }
            ensure!(
                game.play(action, |word| lex.contains_word(word))
                    .map_err(anyhow::Error::msg)?
                    == score
            );
        }
    }
    Ok(())
}

pub fn run(args: &[String]) -> Result<()> {
    let [path, mode, budget, width, nodes] = args else {
        anyhow::bail!(
            "late-cutoff-price ENTRY_REQUEST turn|proofs|clock|stages BUDGET ROOT_WIDTH EMPTY_NODES"
        );
    };
    let req: Request = serde_json::from_slice(&fs::read(path)?)?;
    validate(&req)?;
    crab_arena::gen0::pin_workstation()?;
    let lex = Kwg::from_bytes(&req.kwg.read()?).map_err(anyhow::Error::msg)?;
    lex.word_map();
    let klv = Klv::from_bytes(&req.klv.read()?).map_err(anyhow::Error::msg)?;
    let entry = req.entry.as_ref().context("missing entry")?;
    let (game, _, _) = entry::restore(entry, &lex)?;
    let obs = game.observation(if entry.ply % 2 == 0 {
        Seat::First
    } else {
        Seat::Second
    });
    let view = View::of(&obs);
    let config = &req.actors[0];
    validate_actor(config)?;
    let mut reply = config.reply_search()?;
    ensure!(reply.late(obs.bag_size));
    let asset = config.model.as_ref().context("missing checkpoint")?;
    ensure!(crab_arena::factual::digest(&asset.path)? == asset.sha256);
    let workers = rayon::ThreadPoolBuilder::new()
        .num_threads(req.workers)
        .build()?;
    let seed = turn_seed(config.policy_seed, 0, entry.ply);
    let until = Instant::now() + Duration::from_secs(240);
    let field_size = width.parse()?;
    ensure!((1..=64).contains(&field_size));
    if mode == "clock" {
        ensure!(field_size == 64);
        reply.empty_nodes = nodes.parse()?;
        let net = crab_arena::weights::load_model(&asset.path, "the model", |p| LeafCritic::load(p, Precision::F16).map_err(anyhow::Error::msg))?;
        let mut actor = spatial_leaf::Actor::clock_price_model(net, reply)?;
        let limit = Duration::from_millis(budget.parse()?);
        for repeat in 0..3 {
            let start = Instant::now();
            let (_, trace) = actor.turn(
                &lex,
                &klv,
                &view,
                obs.public,
                seed,
                start + limit,
                u64::MAX,
                &workers,
                None,
            )?;
            println!(
                "{}",
                json!({"repeat":repeat,"bag":obs.bag_size,"wall_us":start.elapsed().as_micros(),"trace":trace,"nodes":reply.empty_nodes})
            );
        }
        return Ok(());
    }
    if mode == "turn" || mode == "stages" {
        if mode == "stages" {
            reply.late_stage_worlds = Some(budget.parse()?);
        }
        reply.empty_nodes = nodes.parse()?;
        let mut actor = spatial_leaf::Actor::fixed_model(&asset.path, FIXED_BATCH, true)?;
        let options = spatial_leaf::FixedSearch {
            budget: budget.parse()?,
            depth: 4,
            top_two: false,
            field_size,
            score_empty: true,
            known_opponent: None,
        };
        let start = Instant::now();
        let cpu = crab_arena::process_time::cpu_ns(None)?;
        let (_, trace) = actor.fixed_with_reply(
            &lex, &klv, &view, obs.public, seed, until, &workers, options, reply, true,
        )?;
        println!(
            "{}",
            json!({"seed":entry.seed,"bag":obs.bag_size,"wall_us":start.elapsed().as_micros(),
            "cpu_us":(crab_arena::process_time::cpu_ns(None)?-cpu)/1000,"trace":trace,"nodes":reply.empty_nodes})
        );
        return Ok(());
    }
    ensure!(mode == "proofs");
    let net = crab_arena::weights::load_model(&asset.path, "the model", |p| LeafCritic::load(p, Precision::F16).map_err(anyhow::Error::msg))?;
    let mut field = cutoff::deep_candidates(&lex, &klv, &view);
    field.truncate(field_size);
    reply.empty_nodes = 0;
    let mut empty = Vec::new();
    teacher::reply_worlds(
        &lex,
        &klv,
        &view,
        &field,
        [0; 27],
        seed,
        1,
        Horizon::FourFromBag(0),
        spatial_leaf::exchanges(obs.public),
        reply,
        &workers,
        until,
        |leaf: greedy::Leaf<'_, '_>| {
            let at_empty = (!leaf.public_choice && leaf.bag == 0).then(|| View {
                board: *leaf.board,
                rack: leaf.kept[1],
                unseen: leaf.kept[0],
                opponent_rack_size: leaf.kept[0].iter().map(|&n| usize::from(n)).sum(),
                scores: [leaf.scores[1], leaf.scores[0]],
                scoreless: leaf.scoreless,
                last: None,
            });
            (LeafCriticInput::from_leaf(leaf), at_empty)
        },
        |rows| {
            let mut values = Vec::new();
            for chunk in rows.chunks(FIXED_BATCH) {
                let inputs = chunk.iter().map(|(r, _)| r.clone()).collect::<Vec<_>>();
                let predictions = net.predict(&inputs).map_err(|e| e.to_string())?;
                for ((_, view), p) in chunk.iter().zip(predictions) {
                    if let Some(v) = view {
                        empty.push((v.clone(), 1. - p.mp, -p.spread));
                    }
                    values.push(f64::from(p.mp));
                }
            }
            Ok(values)
        },
        |p| *p,
    )
    .map_err(anyhow::Error::msg)?;
    ensure!(!empty.is_empty());
    for cap in [64, 512, 4096] {
        let start = Instant::now();
        let cpu = crab_arena::process_time::cpu_ns(None)?;
        let results: Vec<_> = workers.install(|| {
            empty
                .par_iter()
                .map(|(v, mp, spread)| {
                    let table = v2::Table::new(4096);
                    let sol = v2::fixed_in(&table, &lex, v, until, cap, true);
                    (
                        sol.nodes,
                        sol.spread.filter(|_| sol.pv_complete).map(|s| {
                            let proved_mp = (s.signum() + 1) as f32 * 0.5;
                            ((mp - proved_mp).abs(), (spread - s as f32).abs())
                        }),
                    )
                })
                .collect()
        });
        ensure!(Instant::now() < until);
        let proofs: Vec<_> = results.iter().filter_map(|(_, p)| *p).collect();
        let n = proofs.len() as f32;
        println!(
            "{}",
            json!({"seed":entry.seed,"bag":obs.bag_size,"cap":cap,"attempts":empty.len(),
            "proved":proofs.len(),"nodes":results.iter().map(|(n,_)|n).sum::<u64>(),
            "mp_mae":if n>0. {Some(proofs.iter().map(|p|p.0).sum::<f32>()/n)} else {None},
            "spread_mae":if n>0. {Some(proofs.iter().map(|p|p.1).sum::<f32>()/n)} else {None},
            "wall_us":start.elapsed().as_micros(),"cpu_us":(crab_arena::process_time::cpu_ns(None)?-cpu)/1000})
        );
    }
    Ok(())
}
