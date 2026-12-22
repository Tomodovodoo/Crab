//! Compare a frozen trajectory actor and native D6 on two already admitted
//! moves. MAGPIE settlements are read only by the separate offline grader.
use super::{Kwg, hash};
use anyhow::{Context, Result, ensure};
use crab_arena::searched_root::trajectory::Scorer;
use crab_core::{
    Rack,
    klv::Klv,
    movegen::{Action, generate},
    player::{Candidate, View, cutoff},
};
use serde::Deserialize;
use serde_json::json;
use std::{
    fs,
    path::Path,
    time::{Duration, Instant},
};

#[derive(Deserialize)]
struct Arm {
    legal_row: usize,
    score: i32,
    action: serde_json::Value,
}

#[derive(Deserialize)]
struct Root {
    seed: u64,
    rack: Rack,
    unseen: Rack,
    opponent_count: usize,
    bag: usize,
    board: Vec<u8>,
    scoreless: u8,
    scores: [i32; 2],
    candidates: [Arm; 2],
}

/// Count exact spatial feature packs and whole public observations per root.
/// Fixed work keeps every common deal regardless of the dummy score.
fn census(
    lex: &Kwg,
    klv: &Klv,
    view: &View,
    field: Vec<Candidate>,
    seed: u64,
    pool: &rayon::ThreadPool,
) -> Result<serde_json::Value> {
    use crab_inference::lane::Observation;
    use std::collections::HashSet;
    let mut boards = HashSet::new();
    let mut full = HashSet::new();
    let mut rows = 0;
    let choice = cutoff::search_public_afterboards(
        lex,
        klv,
        view,
        field,
        seed,
        Instant::now() + Duration::from_secs(120),
        64,
        pool,
        cutoff::RolloutSchedule {
            total_plies: 2,
            batch_size: 32,
            allocation: cutoff::Allocation::Confidence,
        },
        |v, a, s, prepared| {
            crab_arena::searched_root::scorer::rollout_observation(v, a, s, prepared)
                .expect("legal public reply")
        },
        |batch, _, out| {
            for obs in batch {
                let mut packed = Vec::with_capacity(Observation::PACKED);
                obs.pack(&mut packed);
                boards.insert(packed[..225 * 12].to_vec());
                full.insert(packed);
                out.push(0.5);
            }
            rows += batch.len();
            true
        },
    );
    ensure!(choice.rounds == 64, "incomplete census");
    Ok(json!({"rows":rows,"boards":boards.len(),"observations":full.len(),"worlds":choice.rounds}))
}

enum Model {
    Afterfield(crab_arena::searched_root::afterfield::Scorer),
    Trajectory(Scorer),
    #[cfg(feature = "spatial")]
    Physical {
        net: crab_inference::spatial::rack_bank::RackCritic,
        launch_budget: Duration,
    },
}

#[cfg(feature = "spatial")]
fn physical_search(
    model: &crab_inference::spatial::rack_bank::RackCritic,
    lex: &Kwg,
    klv: &Klv,
    view: &View,
    field: Vec<Candidate>,
    seed: u64,
    end: Instant,
    pool: &rayon::ThreadPool,
    plies: usize,
    launch_budget: &mut Duration,
) -> Result<(crab_core::player::Choice, usize, serde_json::Value)> {
    use crab_inference::{searched_reply::Query, spatial::rack_bank::SettlementQuery};
    use std::sync::atomic::Ordering::Relaxed;
    let timing = cutoff::PipelineTiming::default();
    let mut batches = 0;
    let mut queries_scored = 0;
    let mut inference = Duration::ZERO;
    let mut error = None;
    let choice = cutoff::search_physical_afterboards(
        lex,
        klv,
        view,
        field,
        seed,
        end,
        pool,
        cutoff::RolloutSchedule {
            batch_size: 32,
            total_plies: plies,
            allocation: cutoff::Allocation::Confidence,
        },
        &timing,
        |s| {
            let mut q =
                SettlementQuery::new(klv, s.racks, s.kept.map(Some), s.margin, s.bag, s.scoreless);
            let reply = crab_core::movegen::words::best_klv(s.prepared, &s.racks[1], s.bag, klv);
            q.include_reply(reply.equity, klv.leave_value(&s.kept[1]));
            (Query::public_cells(s.prepared, s.board), q)
        },
        |rows, until, output| {
            let start = Instant::now();
            if until.saturating_duration_since(start) <= *launch_budget {
                return false;
            }
            let cells = rows.iter().map(|r| r.0).collect::<Vec<_>>();
            let queries = rows.iter().map(|r| &r.1).collect::<Vec<_>>();
            let values = model.predict_settled(&cells, &queries);
            let elapsed = start.elapsed();
            inference += elapsed;
            // Batches have at most 32 rows. Retain the measured cold-call
            // cost for the next launch and a floor for later warm batches.
            *launch_budget = elapsed.max(Duration::from_millis(3)) + Duration::from_millis(1);
            match values {
                Ok(v) => output.extend(v.into_iter().map(|y| y[0] as f32)),
                Err(e) => {
                    error = Some(anyhow::anyhow!(e));
                    return false;
                }
            }
            batches += 1;
            queries_scored += rows.len();
            Instant::now() < until
        },
    );
    if let Some(e) = error {
        return Err(e);
    }
    Ok((
        choice,
        queries_scored,
        json!({"batches":batches,"inference_us":inference.as_micros(),
        "generation_us":timing.generation_us.load(Relaxed),"sender_wait_us":timing.sender_wait_us.load(Relaxed),
        "receiver_wait_us":timing.receiver_wait_us.load(Relaxed)}),
    ))
}

pub(super) fn run(args: &[String], mode: &str) -> Result<()> {
    let physical=mode=="physical-finalists";
    let [kwg, leaves, checkpoint, panel, millis, threads, tail @ ..] = args else {
        anyhow::bail!("expected KWG KLV CHECKPOINT PANEL MS WORKERS and optional physical horizon");
    };
    let horizon = match tail {
        [] => 2,
        [s] if physical => s.parse::<usize>()?,
        _ => anyhow::bail!("only physical-finalists accepts a horizon"),
    };
    ensure!(matches!(horizon, 2 | 4 | 6), "expected two, four or six plies");
    let raw = fs::read(panel)?;
    ensure!(hash(&raw) == "460d4c0954ed4de5d0923844cfafabd091fda6f86d68e153f31bbe170d1d49fc");
    let bytes = fs::read(kwg)?;
    ensure!(hash(&bytes) == crab_arena::factual::GRAPH);
    let kwg = Kwg::from_bytes(&bytes).map_err(anyhow::Error::msg)?;
    let bytes = fs::read(leaves)?;
    ensure!(hash(&bytes) == "8ff8db0d2eacf3482041e6dd51957bdc0ccc777184f91ea29d868c253c45fa03");
    let klv = Klv::from_bytes(&bytes).map_err(anyhow::Error::msg)?;
    let mut model = if checkpoint == "--reuse" && !physical {
        None
    } else {
        let scorer = if matches!(mode,"afterfield-finalists"|"afterfield-nested-finalists"|"afterfield-terminal-finalists") {
            use crab_arena::searched_root::afterfield::Scorer;
            Model::Afterfield(match mode {
                "afterfield-nested-finalists" => Scorer::load_nested(checkpoint.as_ref())?,
                "afterfield-terminal-finalists" => Scorer::load_terminal(checkpoint.as_ref())?,
                _ => Scorer::load(checkpoint.as_ref())?,
            })
        } else if physical {
            #[cfg(feature = "spatial")]
            {
                use crab_inference::spatial::{Precision, rack_bank::RackCritic};
                let net = RackCritic::load_settled(checkpoint.as_ref(), Precision::F16)
                    .map_err(anyhow::Error::msg)?;
                ensure!(
                    net.uses_reply(),
                    "expected an exact-reply cutoff checkpoint"
                );
                // The first cold CUDA readback took 47.8 ms on the 3070 Ti.
                Model::Physical { net, launch_budget: Duration::from_millis(60) }
            }
            #[cfg(not(feature = "spatial"))]
            anyhow::bail!("physical-finalists needs trajectory and spatial");
        } else {
            Model::Trajectory(Scorer::load(checkpoint.as_ref())?)
        };
        Some((scorer, crab_arena::factual::digest(Path::new(checkpoint))?))
    };
    let budget = Duration::from_millis(millis.parse()?);
    let n = threads.parse()?;
    ensure!(n > 0 && !budget.is_zero());
    let pool = rayon::ThreadPoolBuilder::new().num_threads(n).build()?;
    kwg.word_map();
    for (i, line) in std::str::from_utf8(&raw)?.lines().enumerate() {
        let root: Root = serde_json::from_str(line)?;
        let view = View {
            board: root.board.as_slice().try_into()?,
            rack: root.rack,
            unseen: root.unseen,
            opponent_rack_size: root.opponent_count,
            scores: root.scores,
            scoreless: root.scoreless,
            last: None,
        };
        let seed = root.seed ^ 0xfb03105107;
        for neural in [i % 2 != 0, i % 2 == 0] {
            let start = Instant::now();
            let legal = generate(&kwg, &view.board, &[view.rack], root.bag);
            let mut field = Vec::new();
            for c in &root.candidates {
                let m = legal
                    .get(c.legal_row)
                    .context("missing recorded candidate")?;
                let key = match m.action {
                    Action::Place(s) => json!({"place":s}),
                    Action::Exchange(r) => json!({"exchange":r}),
                    Action::Pass => json!({"pass":true}),
                };
                ensure!(key == c.action && m.score == c.score);
                field.push(Candidate {
                    action: m.action,
                    score: m.score,
                    prior: m.score as f32
                        + klv.leave_value(&std::array::from_fn(|t| view.rack[t] - m.consumed[t])),
                    samples: 0,
                    mean: 0.,
                });
            }
            let Some((model, net_hash)) = model.as_mut() else {
                let counts = census(&kwg, &klv, &view, field, seed, &pool)?;
                println!("{}", json!({"root":i,"seed":root.seed,"counts":counts}));
                break;
            };
            let second = field[1].action;
            let end = start + budget;
            let (picked, worlds, leaf_rows, refined_worlds, pipeline): (
                _,
                _,
                _,
                _,
                Option<serde_json::Value>,
            ) = if neural {
                match model {
                    Model::Afterfield(m)=>{
                        let screen_until=start+budget*2/3;
                        let mut c=cutoff::search_deep_field(&kwg,&klv,&view,field,seed,screen_until,u64::MAX,&pool);
                        let mut w=crab_arena::searched_root::afterfield::Work::default();
                        m.refine(&kwg,&klv,&view,&mut c,seed,end,u64::MAX,&pool,&mut w)?;
                        (c.action,c.rounds,w.reply_rows+w.inner_rows,w.corrected,Some(json!({"actor":mode,"switches":w.switches,"empty":w.empty_entries,"unresolved":w.unresolved_entries})))
                    }
                    Model::Trajectory(m) => {
                        let (c, w) =
                            m.search(&kwg, &klv, &view, field, seed, end, u64::MAX, &pool)?;
                        (c.action, c.rounds, w.rows, w.worlds, None)
                    }
                    #[cfg(feature = "spatial")]
                    Model::Physical { net, launch_budget } => {
                        let (c, rows, times) = physical_search(
                            net, &kwg, &klv, &view, field, seed, end, &pool, horizon, launch_budget,
                        )?;
                        (c.action, 0, rows, c.rounds, Some(times))
                    }
                }
            } else {
                let c =
                    cutoff::search_deep_field(&kwg, &klv, &view, field, seed, end, u64::MAX, &pool);
                (c.action, c.rounds, 0, 0, None)
            };
            println!(
                "{}",
                json!({"root":i,"seed":root.seed,"neural":neural,"pick":usize::from(picked==second),
                "screen_worlds":worlds,"refined_worlds":refined_worlds,"rows":leaf_rows,
                "elapsed_us":start.elapsed().as_micros(),"budget_ms":budget.as_millis(),"workers":n,"checkpoint":net_hash,
                "pipeline":pipeline,"physical_plies":physical.then_some(horizon)})
            );
        }
    }
    Ok(())
}
