use anyhow::{Result, ensure};
use crab_arena::{factual, joint_actor, searched_root};
use crab_core::{
    klv::Klv,
    movegen::Kwg,
    player::{
        Candidate, Choice, View,
        cutoff::{self, Allocation, Evaluation, RolloutSchedule},
    },
};
use crab_inference::{
    joint_cutoff::{Conditioning, JointModel},
    spatial::Precision,
};
use serde_json::json;
use std::{
    collections::HashSet,
    fs,
    path::Path,
    time::{Duration, Instant},
};

fn four(
    kwg: &Kwg,
    klv: &Klv,
    view: &View,
    field: Vec<Candidate>,
    seed: u64,
    until: Instant,
    worlds: u64,
    pool: &rayon::ThreadPool,
) -> Choice {
    let priors = vec![None; field.len()];
    cutoff::search_batched(
        kwg,
        klv,
        view,
        field,
        seed,
        until,
        worlds,
        pool,
        RolloutSchedule {
            batch_size: 64,
            total_plies: 4,
            allocation: Allocation::SuccessiveHalving,
        },
        Evaluation::Native { root_mp: &priors },
        |_, _| (),
        |_, _, _| unreachable!(),
    )
}
fn main() -> Result<()> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    let [release, graph, leaves, weights, roots] = args.as_slice() else {
        anyhow::bail!("joint-finalist-price RELEASE KWG KLV untrained|CHECKPOINT ROOTS")
    };
    let dir = Path::new(release);
    let plan: serde_json::Value = serde_json::from_slice(&fs::read(dir.join("plan.json"))?)?;
    ensure!(
        plan["split"] == "dev"
            && plan["kwg"] == factual::digest(graph.as_ref())?
            && plan["klv"] == factual::digest(leaves.as_ref())?
    );
    let kwg = Kwg::from_bytes(&fs::read(graph)?).map_err(anyhow::Error::msg)?;
    let klv = Klv::from_bytes(&fs::read(leaves)?).map_err(anyhow::Error::msg)?;
    let roots: usize = roots.parse()?;
    ensure!(roots > 0 && roots % 3 == 0);
    let model = if weights == "untrained" {
        JointModel::new(
            "w192e4;sq;c3,m,a,m,g,m,a,m;channels",
            Conditioning::Film,
            77051,
            Precision::F16,
        )
    } else {
        JointModel::load(weights.as_ref(), Precision::F16)
    }
    .map_err(anyhow::Error::msg)?;
    ensure!(!model.reusable_board_bank());
    let pool = rayon::ThreadPoolBuilder::new().num_threads(12).build()?;
    let mut selected = HashSet::new();
    let mut counts = [0; 3];
    let mut warm = false;
    searched_root::read(dir, |g| {
        let stratum = match g.bag {
            8..=15 => 0,
            16..=30 => 1,
            31.. => 2,
            _ => return Ok(()),
        };
        if counts[stratum] == roots / 3 || selected.contains(&g.seed) || g.scoreless >= 5 {
            return Ok(());
        }
        let (view, archive) = g.view_and_candidates()?;
        let seed = u64::from_le_bytes(g.identity[..8].try_into()?) ^ 0x7d4a395b4a241cab;
        if !warm && g.bag >= 40 {
            let start = Instant::now();
            joint_actor::search_field(
                &model,
                &kwg,
                &klv,
                &view,
                archive.to_vec(),
                seed,
                start + Duration::from_secs(30),
                16,
                &pool,
            )
            .map_err(anyhow::Error::msg)?;
            println!(
                "{}",
                json!({"warmup_us":start.elapsed().as_micros(),"seed":g.seed})
            );
            warm = true;
            return Ok(());
        }
        if !warm {
            return Ok(());
        }
        selected.insert(g.seed);
        counts[stratum] += 1;
        let mut baseline_times = Vec::new();
        let mut baseline_action = None;
        for _ in 0..3 {
            let start = Instant::now();
            let field = cutoff::deep_candidates(&kwg, &klv, &view);
            let c = four(
                &kwg,
                &klv,
                &view,
                field,
                seed,
                start + Duration::from_secs(30),
                64,
                &pool,
            );
            baseline_times.push(start.elapsed());
            ensure!(c.rounds == 64);
            if let Some(action) = baseline_action {
                ensure!(action == c.action)
            }
            baseline_action = Some(c.action);
        }
        baseline_times.sort();
        let budget = baseline_times[1];
        let start = Instant::now();
        let until = start + budget;
        let field = cutoff::deep_candidates(&kwg, &klv, &view);
        let field_len = field.len();
        let eligible = g.bag >= 16 && budget >= Duration::from_millis(32);
        let allowance = if eligible {
            budget.mul_f64(0.85).min(budget - Duration::from_millis(8))
        } else {
            budget
        };
        let head = four(
            &kwg,
            &klv,
            &view,
            field,
            seed,
            start + allowance,
            if eligible { 48 } else { 64 },
            &pool,
        );
        let screen_us = start.elapsed().as_micros();
        let finalists: Vec<_> = head.candidates.iter().take(2).cloned().collect();
        let mut selected_action = head.action;
        let mut work = String::new();
        let mut batches = 0;
        let mut deep_worlds = 0;
        let mut short_worlds = 0;
        let mut fallback = if eligible { "screen" } else { "native-route" };
        let refinement_seed = seed ^ 0x57def124b9823801;
        if eligible
            && head.rounds >= 24
            && finalists.len() == 2
            && until.saturating_duration_since(Instant::now()) >= Duration::from_millis(8)
        {
            let short = four(
                &kwg,
                &klv,
                &view,
                finalists.clone(),
                refinement_seed,
                until,
                16,
                &pool,
            );
            short_worlds = short.rounds;
            if short.rounds == 16 {
                let (deep, trace, n) = joint_actor::search_field_bounded(
                    &model,
                    &kwg,
                    &klv,
                    &view,
                    finalists.clone(),
                    refinement_seed,
                    until,
                    16,
                    &pool,
                    1,
                    Duration::from_millis(8),
                )
                .map_err(anyhow::Error::msg)?;
                batches = n;
                deep_worlds = deep.rounds;
                work = trace;
                if deep.rounds == 16 && n == 1 && Instant::now() < until {
                    let corrected = |c: &Candidate| {
                        let mean = |result: &Choice| {
                            result
                                .candidates
                                .iter()
                                .find(|r| r.action == c.action)
                                .unwrap()
                                .mean
                        };
                        c.mean + mean(&deep) - mean(&short)
                    };
                    let winner = usize::from(corrected(&finalists[1]) > corrected(&finalists[0]));
                    if Instant::now() < until {
                        selected_action = finalists[winner].action;
                        fallback = "none";
                    } else {
                        fallback = "correction_timeout";
                    }
                } else {
                    fallback = "incomplete_or_no_gpu"
                }
            }
        }
        let elapsed = start.elapsed();
        let covered = |a| archive.iter().any(|c| c.action == a);
        println!(
            "{}",
            json!({"seed":g.seed,"leg":g.leg,"ply":g.ply,"bag":g.bag,"field":field_len,"native_worlds":64,
            "control_us":baseline_times.iter().map(Duration::as_micros).collect::<Vec<_>>(),"budget_us":budget.as_micros(),"elapsed_us":elapsed.as_micros(),"deadline_miss":elapsed>budget,
            "eligible":eligible,"screen_us":screen_us,"screen_worlds":head.rounds,"control_action":format!("{:?}",baseline_action.unwrap()),
            "finalists":finalists.iter().map(|c|format!("{:?}",c.action)).collect::<Vec<_>>(),"finalists_covered":finalists.iter().all(|c|covered(c.action)),
            "screen_action":format!("{:?}",head.action),"selected_action":format!("{selected_action:?}"),"deep_worlds":deep_worlds,"short_worlds":short_worlds,
            "gpu_batches":batches,"fallback":fallback,"work":work})
        );
        Ok(())
    })?;
    ensure!(
        counts.iter().sum::<usize>() == roots,
        "incomplete root coverage"
    );
    Ok(())
}
