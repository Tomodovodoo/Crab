//! Compare static, native four/six-ply and joint six-ply choices on the same
//! two moves. Independent searched continuations supply the realized MP grade.
use anyhow::{Context, Result, ensure};
use crab_arena::{factual, joint_actor, searched_root};
use crab_core::{
    klv::Klv,
    movegen::Kwg,
    player::cutoff::{self, Allocation, Evaluation, RolloutSchedule},
};
use crab_inference::{joint_cutoff::JointModel, spatial::Precision};
use serde_json::json;
use std::{
    fs,
    path::Path,
    time::{Duration, Instant},
};

fn main() -> Result<()> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    let [release, graph, leaves, weights, worlds, workers] = args.as_slice() else {
        anyhow::bail!("joint-cutoff-grade SEARCHED_DEV KWG KLV CHECKPOINT WORLDS WORKERS")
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
    let model = JointModel::load(weights.as_ref(), Precision::F16).map_err(anyhow::Error::msg)?;
    let worlds: u64 = worlds.parse()?;
    let workers: usize = workers.parse()?;
    ensure!(worlds >= 32 && workers > 0);
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(workers)
        .build()?;
    let mut roots = 0;
    let mut regret = [0.; 4];
    let mut seeds = std::collections::BTreeMap::<u64, (u64, [f64; 3])>::new();
    searched_root::read(dir, |g| {
        let (view, field) = g.view_and_candidates()?;
        let seed = u64::from_le_bytes(g.identity[..8].try_into()?) ^ 0x57380eda52cbd319;
        ensure!(!g.world_seeds.contains(&seed));
        let mp = g.siblings.each_ref().map(|s| {
            s.settled_spreads
                .iter()
                .map(|n| f64::from(n.signum() + 1) * 0.5)
                .sum::<f64>()
                / s.settled_spreads.len() as f64
        });
        let mut picks = [usize::from(field[1].prior > field[0].prior); 4];
        let mut times = [0.; 3];
        let mut work = String::new();
        for (i, depth) in [4, 6, 6].into_iter().enumerate() {
            let start = Instant::now();
            let until = start + Duration::from_secs(60);
            let choice = if i == 2 {
                let (choice, trace) = joint_actor::search_field(
                    &model,
                    &kwg,
                    &klv,
                    &view,
                    field.to_vec(),
                    seed,
                    until,
                    worlds,
                    &pool,
                )
                .map_err(anyhow::Error::msg)?;
                work = trace;
                choice
            } else {
                cutoff::search_batched(
                    &kwg,
                    &klv,
                    &view,
                    field.to_vec(),
                    seed,
                    until,
                    worlds,
                    &pool,
                    RolloutSchedule {
                        batch_size: 64,
                        total_plies: depth,
                        allocation: Allocation::SuccessiveHalving,
                    },
                    Evaluation::Native {
                        root_mp: &[None; 2],
                    },
                    |_, _| (),
                    |_, _, _| unreachable!(),
                )
            };
            times[i] = start.elapsed().as_secs_f64();
            ensure!(choice.rounds == worlds, "incomplete fixed-work observation");
            picks[i + 1] = usize::from(choice.action == field[1].action);
        }
        for (sum, pick) in regret.iter_mut().zip(picks) {
            *sum += mp[0].max(mp[1]) - mp[pick];
        }
        let entry = seeds.entry(g.seed).or_default();
        entry.0 += 1;
        for (i, s) in entry.1.iter_mut().enumerate() {
            *s += mp[picks[3]] - mp[picks[i]];
        }
        roots += 1;
        println!(
            "{}",
            json!({"seed":g.seed,"leg":g.leg,"ply":g.ply,"ordinal":g.ordinal,
            "teacher_mp":mp,"picks_static_native4_native6_joint6":picks,"seconds":times,"joint_work":work})
        );
        Ok(())
    })?;
    ensure!(roots == plan["roots"].as_u64().context("root count")?);
    ensure!(seeds.len() > 1);
    let comparisons: [_; 3] = std::array::from_fn(|i| {
        let gain = (regret[i] - regret[3]) / roots as f64;
        let n = seeds.len() as f64;
        let se = (n / (n - 1.)
            * seeds
                .values()
                .map(|(count, sums)| (sums[i] - *count as f64 * gain).powi(2))
                .sum::<f64>())
        .sqrt()
            / roots as f64;
        json!({"gain_mp_per_100":100.*gain,"seed_cluster_95":[100.*(gain-1.96*se),100.*(gain+1.96*se)]})
    });
    println!(
        "{}",
        json!({"roots":roots,"worlds":worlds,"physical_seeds":seeds.len(),
            "regret_mp_per_100":regret.map(|x|100.*x/roots as f64),"joint_vs_static_native4_native6":comparisons})
    );
    Ok(())
}
