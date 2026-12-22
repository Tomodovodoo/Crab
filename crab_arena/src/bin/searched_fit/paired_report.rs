//! Matched searched errors for the selected checkpoint, its parent and the warm start.
use super::*;

pub const GEN0_SHA: &str = "60b3a2d5ff07476d75a8b0b32d1c52e111a0d0c9fd202d6d46737862a3667548";

fn score(path: &Path, dev: &[Root]) -> Result<Dev> {
    let mut net = LeafCritic::load(path, Precision::F16).map_err(anyhow::Error::msg)?;
    net.set_return_batch_limit(PHYSICAL_BATCH)
        .map_err(anyhow::Error::msg)?;
    evaluate(&mut net, dev, None, false)
}

pub fn gen0(r: &Recipe, dev: &[Root]) -> Result<Option<Dev>> {
    if r.teacher.is_none() || r.parent_sha256 == GEN0_SHA {
        return Ok(None);
    }
    let path = r
        .gen0_checkpoint
        .as_ref()
        .context("missing gen0 reference checkpoint")?;
    ensure!(
        factual::digest(path)? == GEN0_SHA,
        "wrong gen0 reference checkpoint"
    );
    Ok(Some(score(path, dev)?))
}

pub fn summary(
    parent: &Dev,
    gen0: Option<&Dev>,
    selected: &Dev,
    parent_sha: &str,
    include_gen0: bool,
) -> Result<Value> {
    let reference_gain = |reference: &Dev| -> Result<Gain> {
        ensure!(
            reference.by_game.len() == selected.by_game.len(),
            "different searched game count"
        );
        for (seed, (_, rows)) in &reference.by_game {
            ensure!(
                *rows > 0 && selected.by_game.get(seed).is_some_and(|(_, n)| n == rows),
                "different searched rows on game {seed}"
            );
        }
        Ok(mse_gain(reference, selected, 0))
    };
    let parent_gain = reference_gain(parent)?;
    let warm = match (include_gen0, gen0) {
        (false, _) => None,
        (true, Some(d)) => Some(d),
        (true, None) => {
            ensure!(parent_sha == GEN0_SHA, "gen0 predictions missing");
            Some(parent)
        }
    };
    let gen0_gain = warm.map(reference_gain).transpose()?;
    let games: Vec<_> = selected.by_game.iter().map(|(seed, (s,n))|
        json!({"seed":seed,"rows":n,"selected_sse":s[0],"parent_sse":parent.by_game[seed].0[0],"gen0_sse":warm.map(|g|g.by_game[seed].0[0])})).collect();
    let mut bands = BTreeMap::<&str,Vec<Value>>::new();
    for (&(band,seed), &(sse,rows)) in &selected.searched_by_band_game {
        let reference=parent.searched_by_band_game.get(&(band,seed)).context("missing parent band")?;
        ensure!(rows==reference.1);
        let warm_sse=warm.map(|g|g.searched_by_band_game[&(band,seed)].0);
        bands.entry(band).or_default().push(json!({"seed":seed,"rows":rows,"selected_sse":sse,"parent_sse":reference.0,"gen0_sse":warm_sse}));
    }
    Ok(
        json!({"parent_sha256":parent_sha,"gen0_sha256":warm.map(|_|GEN0_SHA),"vs_parent":parent_gain,"vs_gen0":gen0_gain,"games":games,"by_band_games":bands}),
    )
}

pub fn rescore(plan: &Path, fit_dir: &Path, output: &Path) -> Result<()> {
    let r: Recipe = serde_json::from_slice(&fs::read(plan)?)?;
    let receipt_path = fit_dir.join("fit.json");
    let fit: Value = serde_json::from_slice(&fs::read(&receipt_path)?)?;
    let ema = fit_dir.join("ema.bin");
    ensure!(
        r.teacher.is_some()
            && fit["recipe_sha256"] == factual::digest(plan)?
            && fit["ema_sha256"] == factual::digest(&ema)?
            && fit["parent_sha256"] == r.parent_sha256
            && factual::digest(&r.parent)? == r.parent_sha256
            && factual::digest(&r.kwg)? == factual::GRAPH
            && factual::digest(&r.klv)? == gen0::KLV_SHA256,
        "fit identity mismatch"
    );
    let kwg = Kwg::from_bytes(&fs::read(&r.kwg)?).map_err(anyhow::Error::msg)?;
    let klv = Klv::from_bytes(&fs::read(&r.klv)?).map_err(anyhow::Error::msg)?;
    let (_, dev, _, _, cohorts) = load(&r, &kwg, &klv, true)?;
    let prior = fit["cohorts"].as_array().context("missing cohort roster")?;
    ensure!(
        prior.len() == cohorts.len()
            && prior
                .iter()
                .zip(&cohorts)
                .all(|(p, c)| ["wave", "manifest_roster_sha256", "dev"]
                    .iter()
                    .all(|k| p[*k] == c[*k])),
        "different cohort or dev roster"
    );
    let seeds = dev.iter().map(|root| root.seed).collect::<BTreeSet<_>>();
    ensure!(
        fit["dev_seeds"] == json!(seeds) && fit["dev_roots"] == dev.len(),
        "different held-out roots"
    );
    let parent = score(&r.parent, &dev)?;
    let warm = gen0(&r, &dev)?;
    let selected = score(&ema, &dev)?;
    for (saved, observed) in [
        (&fit["parent"], &parent),
        (&fit["gen0"], warm.as_ref().unwrap_or(&parent)),
        (&fit["selected"]["dev"], &selected),
    ] {
        ensure!(
            saved["pooled"]["searched_rows"] == observed.pooled.searched_rows
                && (saved["pooled"]["searched_mse"]
                    .as_f64()
                    .context("missing recorded searched error")?
                    - observed.pooled.searched_mse)
                    .abs()
                    < 1e-6,
            "scored values disagree with original fit"
        );
    }
    let report = json!({"schema":"searched-paired-report-v1","fit_sha256":factual::digest(&receipt_path)?,"ema_sha256":fit["ema_sha256"],"scorer_sha256":factual::digest(&std::env::current_exe()?)?,"paired_searched_error":summary(&parent,warm.as_ref(),&selected,&r.parent_sha256,true)?});
    let mut temp = tempfile::NamedTempFile::new_in(
        output
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .unwrap_or(Path::new(".")),
    )?;
    serde_json::to_writer_pretty(temp.as_file_mut(), &report)?;
    temp.persist_noclobber(output)?;
    Ok(())
}
