//! Evaluate frozen public value heads on the four logged dense dev siblings.
use super::*;
use crab_arena::stream_siblings::{Catalog, SiblingField};
use crab_inference::lane::{SearchedScorer, square_match_points};
use serde::Deserialize;
use std::path::PathBuf;

#[derive(Deserialize)]
struct Plan {
    schema: String,
    catalog: PathBuf,
    sha256: String,
    first_seed: u64,
    split: String,
}

fn forecasts(
    net: &mut SearchedScorer,
    roots: &[SiblingField],
    weights: &str,
    catalog: &str,
    output: &mut impl Write,
) -> Result<()> {
    let mut logits = vec![];
    for batch in roots.chunks(32) {
        let observations = batch
            .iter()
            .flat_map(|r| r.actions.iter().map(|a| a.observation.clone()))
            .collect::<Vec<_>>();
        logits.clear();
        net.predict(&observations, &mut logits)
            .map_err(anyhow::Error::msg)?;
        ensure!(
            logits.len() == observations.len() * OUTPUT && logits.iter().all(|x| x.is_finite())
        );
        let mut ys = logits.chunks_exact(OUTPUT);
        for r in batch {
            ensure!(r.actions.len() == 4 && r.draws.len() == 32);
            let mp = r
                .actions
                .iter()
                .map(|a| square_match_points(ys.next().unwrap(), a.anchor, a.post_action_margin))
                .collect::<Vec<_>>();
            writeln!(
                output,
                "{}",
                json!({"seed":r.seed,"ply":r.ply,"identity":r.identity,"bag":r.input.bag,
                "catalog":catalog,"weights":weights,"blend":mp,
                "keys":r.actions.iter().map(|a|crab_arena::cf_shard::Key::from(a.action)).collect::<Vec<_>>(),
                "twice_half_points":r.actions.iter().map(|a|a.twice_half_points).collect::<Vec<_>>()})
            )?;
        }
    }
    Ok(())
}

pub(super) fn run(k: &Path, l: &Path, plan: &Path, model: &Path, out: &Path) -> Result<()> {
    let plan: Plan = serde_json::from_slice(&fs::read(plan)?)?;
    ensure!(plan.schema == "afterfield-dense-menu-eval-v1" && plan.split == "dev");
    ensure!(
        factual::digest(k)? == factual::GRAPH
            && factual::digest(l)?
                == "8ff8db0d2eacf3482041e6dd51957bdc0ccc777184f91ea29d868c253c45fa03"
    );
    let lex = Kwg::from_bytes(&fs::read(k)?).map_err(anyhow::Error::msg)?;
    lex.word_map();
    let klv = Klv::from_bytes(&fs::read(l)?).map_err(anyhow::Error::msg)?;
    let catalog = Catalog::open(&plan.catalog, &plan.sha256, &plan.split)?;
    let mut roots = vec![];
    let mut seen = HashSet::new();
    for s in catalog
        .shards
        .iter()
        .filter(|s| s.seed_range().end > plan.first_seed)
    {
        ensure!(s.source() == "d6" && s.generation() == 1);
        roots.extend(
            s.read(&lex, &klv, &HashSet::new(), &mut seen)?
                .into_iter()
                .filter(|f| f.seed >= plan.first_seed),
        );
    }
    ensure!(!roots.is_empty());
    let sha = factual::digest(model)?;
    let mut scorer = SearchedScorer::load_afterfield(model).map_err(anyhow::Error::msg)?;
    let mut tmp = tempfile::NamedTempFile::new_in(out.parent().context("output directory")?)?;
    forecasts(&mut scorer, &roots, &sha, &plan.sha256, tmp.as_file_mut())?;
    tmp.persist_noclobber(out)?;
    Ok(())
}
