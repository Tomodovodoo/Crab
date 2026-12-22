//! Diagnostic: share of pre-clip gradient norm by loss term on real batches
//! of an already admitted wave, at the recipe's parent weights. No update.
use anyhow::{Context, Result, ensure};
use crab_arena::{
    draw_returns::{ReturnInbox, gradient_shares},
    gen0,
};
use crab_core::{klv::Klv, movegen::Kwg};
use crab_inference::spatial::{Precision, leaf::LeafCritic};
use rand::{SeedableRng, rngs::StdRng, seq::SliceRandom};
use serde_json::{Value, json};
use std::{fs, path::PathBuf};

fn main() -> Result<()> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    let [plan, batches, physical] = args.as_slice() else {
        anyhow::bail!("target-gradients RECIPE.json BATCHES PHYSICAL_ROWS [CHECKPOINT via CRAB_GRADIENT_MODEL]")
    };
    let (batches, physical): (usize, usize) = (batches.parse()?, physical.parse()?);
    let r: Value = serde_json::from_slice(&fs::read(plan)?)?;
    let path = |key: &str| r[key].as_str().map(PathBuf::from).context("recipe path");
    let k = Kwg::from_bytes(&fs::read(path("kwg")?)?).map_err(anyhow::Error::msg)?;
    let l = Klv::from_bytes(&fs::read(path("klv")?)?).map_err(anyhow::Error::msg)?;
    let model = std::env::var_os("CRAB_GRADIENT_MODEL").map_or(path("parent")?, PathBuf::from);
    let mut net = LeafCritic::load(&model, Precision::F16).map_err(anyhow::Error::msg)?;
    let inbox = ReturnInbox::new(path("ledger")?);
    let cohort = &r["cohorts"][0];
    let raw = PathBuf::from(cohort["raw"].as_str().context("raw")?).join(cohort["wave"].to_string());
    let first = cohort["first"].as_u64().context("first")?;
    let games = cohort["games"].as_u64().context("games")?;
    let mut rng = StdRng::seed_from_u64(0x6772_6164);
    let mut seeds: Vec<_> = (first..first + games).filter(|&s| gen0::split(s) == 0).collect();
    seeds.shuffle(&mut rng);
    let mut out = Vec::new();
    // Mix positions across 64 games per group, as the fit does.
    for chunk in seeds.chunks(64) {
        let decoded = chunk
            .iter()
            .map(|s| inbox.read(&raw.join(s.to_string())))
            .collect::<Result<Vec<_>>>()?;
        let mut units: Vec<_> = decoded.iter().flat_map(|g| g.units(true).map(|u| (u, false))).collect();
        units.shuffle(&mut rng);
        let mut batch = &units[..];
        while !batch.is_empty() && out.len() < batches {
            let mut n = 0;
            let take = batch
                .iter()
                .take_while(|(u, _)| {
                    if n + u.rows() > 256 {
                        return false;
                    }
                    n += u.rows();
                    true
                })
                .count();
            ensure!(take > 0);
            if n == 256 || n + 1 == 256 {
                out.push(gradient_shares(&mut net, &batch[..take], &k, &l, physical)?);
            }
            batch = &batch[take..];
        }
        if out.len() >= batches {
            break;
        }
    }
    ensure!(!out.is_empty(), "no full batch");
    let mean = |f: &dyn Fn(&crab_arena::draw_returns::GradientShares) -> f64| {
        out.iter().map(f).sum::<f64>() / out.len() as f64
    };
    println!(
        "{}",
        serde_json::to_string_pretty(&json!({"checkpoint":model,"batches":out.len(),
            "mean_rows":mean(&|g| g.rows as f64),"mean_sibling_roots":mean(&|g| g.sibling_roots as f64),
            "mean_value_norm":mean(&|g| g.value_norm),"mean_auxiliary_norm":mean(&|g| g.auxiliary_norm),
            "mean_sibling_norm":mean(&|g| g.sibling_norm),"mean_total_norm":mean(&|g| g.total_norm),
            "mean_sibling_to_value_norm_ratio":mean(&|g| g.sibling_norm / g.value_norm),
            "mean_value_sibling_cosine":mean(&|g| g.value_sibling_cosine),
            "per_batch":out}))?
    );
    Ok(())
}
