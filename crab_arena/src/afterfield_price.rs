//! Replay real turn grants with both root admission and cutoff work on the clock.
use super::{Match, game_with_observer};
use anyhow::{Context, Result, ensure};
use crab_arena::{factual, searched_root::afterfield::Scorer};
use crab_core::{klv::Klv, movegen::Kwg, player::View};
use std::{
    fs,
    io::Write,
    time::{Duration, Instant},
};

pub(super) fn run(args: &[String], duel: bool) -> Result<()> {
    let [kwg, klv, checkpoint, out, workers, wave, batch, paths @ ..] = args else {
        anyhow::bail!(
            "afterfield-price KWG KLV BUNDLE_OR_native OUTPUT_JSONL THREADS GPU_WAVE CPU_BATCH PAIR_JSON..."
        )
    };
    ensure!(!duel || checkpoint != "native", "nominee pricing requires a bundle");
    let threads: usize = workers.parse()?;
    let wave: usize = wave.parse()?;
    let batch: usize = batch.parse()?;
    ensure!(threads > 0 && !paths.is_empty() && factual::digest(kwg.as_ref())? == factual::GRAPH);
    let lex = Kwg::from_bytes(&fs::read(kwg)?).map_err(anyhow::Error::msg)?;
    let leaves = Klv::from_bytes(&fs::read(klv)?).map_err(anyhow::Error::msg)?;
    lex.word_map();
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(threads)
        .build()?;
    let mut scorer = (checkpoint != "native")
        .then(|| Scorer::load_cutoff_wave(checkpoint.as_ref(), wave, batch))
        .transpose()?;
    let mut log = fs::File::create_new(out)?;
    let cp = if scorer.is_some() {
        factual::digest(checkpoint.as_ref())?
    } else {
        "native-d6".into()
    };
    let exe = factual::digest(&std::env::current_exe()?)?;
    let mut parity = None;
    for path in paths {
        let source = factual::digest(path.as_ref())?;
        let pair: Match = serde_json::from_slice(&fs::read(path)?)?;
        ensure!(
            pair.kwg_sha256 == factual::GRAPH
                && pair.cap_ms.is_none()
                && matches!(pair.clock_ns, 12_000_000_000 | 60_000_000_000 | 600_000_000_000)
        );
        for (leg, g) in pair.games.iter().enumerate() {
            let mut ply = 0;
            game_with_observer(&pair, leg, &lex, None, Some(g), |obs, _, _| {
                let t = &g.turns[ply];
                let current = ply;
                ply += 1;
                if t.actor != 0 || t.bag_count < 8 || t.row.is_none() || obs.public.scoreless >= 5 {
                    return Ok(());
                }
                let ms = t.budget_ms.context("missing dispatch budget")?;
                let view = View::of(obs);
                let start = Instant::now();
                let seed = pair.seed ^ current as u64;
                let until = start + Duration::from_millis(ms);
                let Some(scorer) = scorer.as_mut() else {
                    let c = crab_core::player::cutoff::search_deep(
                        &lex,
                        &leaves,
                        &view,
                        seed,
                        until,
                        u64::MAX,
                        &pool,
                    );
                    writeln!(
                        log,
                        "{}",
                        serde_json::json!({"pair":source,"physical_seed":pair.seed,"leg":leg,"ply":current,
                        "bag":t.bag_count,"per_side_seconds":pair.clock_ns/1_000_000_000,"grant_ms":ms,"wall_s":start.elapsed().as_secs_f64(),"checkpoint":cp,
                        "binary":exe,"threads":threads,"completed_worlds":c.rounds,"rounds_per_candidate":c.candidates.iter().map(|a|a.samples).collect::<Vec<_>>() })
                    )?;
                    return Ok(());
                };
                let (choice, work, trace) = if duel {
                    let (c, w, t) = scorer.search_nominees(&lex, &leaves, &view, seed, until, &pool)?;
                    (c, w, Some(t))
                } else {
                    let (c, w) = scorer.search(&lex, &leaves, &view, seed, until, u64::MAX, &pool)?;
                    (c, w, None)
                };
                let seconds = start.elapsed().as_secs_f64();
                let fallback = work.root_rows != work.legal || work.native_guard_fallback;
                let mut receipt = serde_json::json!({"pair":source,"physical_seed":pair.seed,"leg":leg,"ply":current,"bag":t.bag_count,
                    "per_side_seconds":pair.clock_ns/1_000_000_000,"grant_ms":ms,"wall_s":seconds,"checkpoint":cp,"binary":exe,"threads":threads,
                    "gpu_wave":wave,"cpu_batch":batch,"legal":work.legal,"admission_rows":work.root_rows,"cpu_fallback":fallback,
                    "public_root_value_only":scorer.root_value_only(),
                    "completed_worlds":work.corrected,"rounds_per_candidate":work.cutoff_samples,"value_leaves":work.reply_rows,"leaves_per_turn_second":work.reply_rows as f64/seconds,
                    "native_guard_worlds":work.native_guard_worlds,"native_guard_us":work.native_guard_us,"native_guard_additions":work.native_guard_additions,"native_guard_fallback":work.native_guard_fallback,
                    "committed_value_rows":work.committed_neural,"settled_branches":work.committed_settlements,"native_bypasses":work.native_bypasses,
                    "generation_us":work.generation_us,"producer_wait_us":work.producer_wait_us,"consumer_wait_us":work.consumer_wait_us,"scoring_us":work.scoring_us});
                if let Some(trace) = trace {
                    if parity.is_none() && trace.means.is_some() && work.committed_neural > 0 {
                        parity = Some((view, seed, source.clone(), leg, current, choice.candidates.clone()));
                    }
                    receipt["duel"] = serde_json::to_value(trace)?;
                    receipt["choice"] = serde_json::json!([crab_arena::cf_shard::Key::from(choice.action), choice.score]);
                }
                writeln!(log, "{receipt}")?;
                Ok(())
            })?;
        }
    }
    // Run one independent comparison after every registered timer has stopped.
    if let Some((view, seed, source, leg, ply, nominees)) = parity {
        let (field, _) = scorer.as_mut().context("missing duel scorer")?.search(
            &lex, &leaves, &view, seed, Instant::now() + Duration::from_secs(15), 64, &pool)?;
        let mut differences = Vec::new();
        for nominee in nominees {
            let full = field.candidates.iter().find(|c| c.action == nominee.action && c.score == nominee.score)
                .context("priced nominee missing from full guarded field")?;
            ensure!(nominee.samples == 64 && full.samples == 64);
            differences.push((nominee.mean - full.mean).abs());
        }
        println!("{}", serde_json::json!({"pair":source,"leg":leg,"ply":ply,"ordinal_count":64,
            "full_field_size":field.candidates.len(),"absolute_errors":differences}));
        ensure!(differences.iter().all(|&v| v < 1e-4), "paired means differ from the full fixed field");
    }
    Ok(())
}
