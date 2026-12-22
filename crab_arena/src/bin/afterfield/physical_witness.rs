use super::*;
use crab_inference::lane::{PhysicalInput, PhysicalLines};
use searched_root::afterfield::{Scorer, Work};
use std::time::Duration;

/// Compare the production pipeline to signed scalar reconstruction on the
/// same words, racks and exchange stream. Warmup and parity are fixed work.
pub(super) fn run(k: &Path, l: &Path, bundle: &Path, source: &Path, out: &Path) -> Result<()> {
    let cfg: serde_json::Value = serde_json::from_slice(&fs::read(bundle)?)?;
    ensure!(cfg["schema"] == "physical-lines-cutoff-v1");
    let weights = bundle
        .parent()
        .context("bundle directory")?
        .join(cfg["value"]["file"].as_str().context("value")?);
    let model = PhysicalLines::load(&weights).map_err(anyhow::Error::msg)?;
    let mut actor = Scorer::load_cutoff(bundle)?;
    let lex = Kwg::from_bytes(&fs::read(k)?).map_err(anyhow::Error::msg)?;
    let klv = Klv::from_bytes(&fs::read(l)?).map_err(anyhow::Error::msg)?;
    let mut group = None;
    searched_root::read(source, |g| {
        if group.is_none() && g.bag >= 40 {
            group = Some(g);
        }
        Ok(())
    })?;
    let g = group.context("nonempty physical prefix witness")?;
    let (view, field) = g.view_and_candidates()?;
    let seed = 239079186;
    let rounds = 9;
    let pool = rayon::ThreadPoolBuilder::new().num_threads(2).build()?;
    let mut work = Work::default();
    let choice = actor.cutoff_field(
        &lex,
        &klv,
        &view,
        field.to_vec(),
        seed,
        Instant::now() + Duration::from_secs(90),
        rounds,
        &pool,
        &mut work,
    )?;
    ensure!(
        choice.rounds == rounds
            && work.committed_neural == rounds * 2
            && work.committed_settlements == 0
    );
    let mut rng = StdRng::seed_from_u64(seed);
    let deals = Deals::new(&lex, &view);
    let mut totals = [0.; 2];
    let mut symmetry = 0f64;
    for _ in 0..rounds {
        let world = deals.fork(&deals.sample(rng.next_u64()));
        for (i, c) in field.iter().enumerate() {
            let child = world.play(c);
            let mut p = child.searched_prefix(8);
            let before = p.next_view();
            let (action, score) = p.advance(&klv).context("searched reply")?;
            let row = PhysicalInput::from_prefix(&p, &before, action, score, &klv);
            let transposed = row.transposed();
            let a = model
                .predict(std::slice::from_ref(&transposed))
                .map_err(anyhow::Error::msg)?[0];
            let b = model
                .predict(std::slice::from_ref(&row))
                .map_err(anyhow::Error::msg)?[0];
            let value = model.match_points(&row, b);
            symmetry = symmetry.max((value - model.match_points(&transposed, a)).abs());
            totals[i] += 1. - value;
        }
    }
    let scalar = totals.map(|s| s / rounds as f64);
    let actual = field.each_ref().map(|c| {
        choice
            .candidates
            .iter()
            .find(|m| m.action == c.action)
            .unwrap()
            .mean
    });
    let delta = (scalar[0] - actual[0])
        .abs()
        .max((scalar[1] - actual[1]).abs());
    ensure!(delta < 0.00025 && symmetry < 0.00025);
    let mut stopped = Work::default();
    let expired = actor.cutoff_field(
        &lex,
        &klv,
        &view,
        field.to_vec(),
        seed,
        Instant::now(),
        rounds,
        &pool,
        &mut stopped,
    )?;
    ensure!(expired.rounds == 0 && expired.candidates.iter().all(|c| c.samples == 0));
    let r = json!({"schema":"physical-search-real-position-witness-v1","seed":g.seed,"identity":g.identity,"worlds":rounds,"scalar_root_mp":scalar,"batched_root_mp":actual,"max_abs":delta,"maximum_transpose_mp_delta":symmetry,"value_rows":work.committed_neural,"expired_committed":expired.rounds,"sampled_ctx127":1,"features":"actual two hands and two pre-refill leaves","bundle":factual::digest(bundle)?});
    fs::write(out, serde_json::to_vec_pretty(&r)?)?;
    println!("{r}");
    Ok(())
}
