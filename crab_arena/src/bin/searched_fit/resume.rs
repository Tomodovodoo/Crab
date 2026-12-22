//! Restore completed cells only. A partial cell restarts at its parent because
//! the inference EMA omits AdamW moments. Resume never mutates the source.
use super::*;

pub fn prefix(
    mut rows: Vec<Value>,
    decays: &[Option<usize>],
    passes: usize,
    examples: usize,
) -> Result<Vec<Value>> {
    ensure!(
        rows.len() <= passes * RATES.len() * ANCHORS.len() * decays.len(),
        "extra prior grid trials"
    );
    for (i, t) in rows.iter().enumerate() {
        let cell = i / passes;
        let decay = decays[cell / (RATES.len() * ANCHORS.len())];
        ensure!(
            t["pass"] == i % passes + 1
                && t["lr"] == json!(RATES[cell % RATES.len()])
                && t["outcome_anchor"] == json!(ANCHORS[(cell / RATES.len()) % ANCHORS.len()])
                && t["decay"] == json!(decay.map(|j| chain::DECAYS[j]))
                && t["examples"] == examples,
            "prior trial {i} does not match the grid or corpus"
        );
    }
    rows.truncate(rows.len() / passes * passes);
    Ok(rows)
}

pub fn read(
    stdout: &Path,
    grid: &Path,
    identity: &Value,
    decays: &[Option<usize>],
    passes: usize,
    examples: usize,
) -> Result<Vec<Value>> {
    let source = grid.join("identity.json");
    if source.is_file() {
        let old: Value = serde_json::from_slice(&fs::read(source)?)?;
        ensure!(old == *identity, "resume corpus, recipe, or grid changed");
    } else {
        // Original wave-one executions stamp their recipe and binary outside
        // the scratch grid. Never use these receipts for a combined corpus.
        let dir = stdout.parent().context("missing prior trial directory")?;
        ensure!(
            grid.parent() == Some(dir)
                && identity["cohorts"].as_array().is_some_and(|c| c.len() == 1),
            "legacy fit cannot establish this cohort's identity"
        );
        let pin: Value = serde_json::from_slice(&fs::read(dir.join("fit-executor.json"))?)?;
        let command: Vec<PathBuf> =
            serde_json::from_slice(&fs::read(stdout.with_extension("command.json"))?)?;
        ensure!(
            command.len() == 3
                && pin["recipe_sha256"] == identity["recipe_sha256"]
                && pin["recipe_sha256"] == factual::digest(&command[1])?
                && pin["sha256"] == factual::digest(&command[0])?,
            "prior fit recipe or executor mismatch"
        );
    }
    let bytes = fs::read(stdout)?;
    let records: Vec<Value> = bytes
        .split_inclusive(|&b| b == b'\n')
        .filter(|line| line.ends_with(b"\n"))
        .map(serde_json::from_slice::<Value>)
        .collect::<std::result::Result<Vec<_>, _>>()?;
    let mut records = records;
    let base_count = passes * RATES.len() * ANCHORS.len() * decays.len();
    // Extra anchors depend on the base winner. Recompute them from that
    // checkpoint selection even when the previous run finished one of them.
    if records.len() > base_count && records[base_count..].iter().all(|t|
        t["outcome_anchor"].as_f64().is_some_and(|a|(a-0.3).abs()<1e-6 || a==1.0)) {
        records.truncate(base_count);
    }
    prefix(records, decays, passes, examples)
}

pub fn score(t: &Value, trial: usize) -> Result<TrialScore> {
    let m = &t["dev"]["pooled"];
    Ok(TrialScore {
        trial,
        target_mse: m["target_mse"]
            .as_f64()
            .context("missing prior target MSE")?,
        played_brier: m["outcome_brier"].as_f64().context("missing prior Brier")?,
        played_nll: m["outcome_nll"].as_f64().context("missing prior NLL")?,
    })
}
pub fn completed(grid: &Path, group: usize, index: usize) -> PathBuf {
    grid.join(format!("complete-{group}-{index}.bin"))
}
