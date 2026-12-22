use super::{read, record};
use anyhow::{Context, Result, ensure};
use serde_json::{Value, json};
use std::{fs, process::Command};

/// One coordinator owns this series. The external comparer supplies decisions
/// after reading the diff and the complete randomly labelled report.
pub fn run(args: &[String]) -> Result<()> {
    let [operation, assets, root, bank, driver, extra @ ..] = args else {
        anyhow::bail!(
            "series run|keep|revert|confirm|anchor|reject-anchor ASSETS.json LINEAGE BANK selfplay_gate.py [REVIEW_FILE]"
        )
    };
    ensure!(matches!(
        operation.as_str(),
        "run" | "keep" | "revert" | "confirm" | "anchor" | "reject-anchor"
    ));
    ensure!(
        extra.len() == usize::from(!matches!(operation.as_str(), "run" | "confirm")),
        "a decision needs its independent review file"
    );
    let root = std::path::absolute(root)?;
    let series = root.join("series");
    fs::create_dir_all(&series)?;
    let lock = fs::OpenOptions::new()
        .create(true)
        .truncate(false)
        .read(true)
        .write(true)
        .open(series.join("lock"))?;
    lock.try_lock().context("series already running")?;
    let exe = std::env::current_exe()?;
    let arena = exe.with_file_name(format!("crab-arena{}", std::env::consts::EXE_SUFFIX));
    let gate = |mode: &str, w: u32, k: u32| -> Result<()> {
        ensure!(
            Command::new("python")
                .arg(driver)
                .arg(mode)
                .arg(assets)
                .arg(&root)
                .arg(&arena)
                .arg(bank)
                .arg(w.to_string())
                .arg(k.to_string())
                .status()?
                .success(),
            "fixed-pair {mode} failed"
        );
        Ok(())
    };
    let report = |mode: &str, w: u32, k: u32| {
        root.join("comparisons")
            .join(format!("{mode}-{w}-{k}"))
            .join("blind-report.json")
    };
    let (mut current, mut kept, mut keeps, mut losses) = (0u32, 0u32, 0u32, 0u32);
    let mut last_confirmed = 0;
    for wave in 1u32.. {
        let dir = root.join("waves").join(wave.to_string());
        let finished = dir.join("wave.json");
        if !finished.is_file() {
            ensure!(
                operation == "run",
                "no completed comparison awaits this decision"
            );
            let result = Command::new(&exe)
                .arg(assets)
                .arg(&root)
                .arg(wave.to_string())
                .arg(current.to_string())
                .status()?;
            ensure!(result.success(), "wave {wave} failed");
        }
        let receipt = read(&finished)?;
        ensure!(
            receipt["parent_wave"] == current && receipt["wave"] == wave,
            "wave lineage mismatch at {wave}"
        );
        current = wave;
        // A banked screen may be replayed historically, but new generation
        // comparisons require four corrected-label waves and a priced direct match.
        let decision = dir.join("screen-decision.json");
        let direct = report("direct", wave, kept);
        let historical = report("screen", wave, kept);
        let blind = if direct.is_file() {
            direct
        } else if decision.is_file() {
            historical
        } else {
            continue;
        };
        let blind_sha = crab_arena::factual::digest(&blind)?;
        let mut submitted = false;
        if !decision.is_file() {
            if operation == "run" {
                println!(
                    "Independent comparison decision pending for {}",
                    blind.display()
                );
                return Ok(());
            }
            ensure!(
                matches!(operation.as_str(), "keep" | "revert"),
                "screen needs keep or revert"
            );
            let review = review_text(&extra[0])?;
            let report_dir = blind.parent().context("screen directory")?;
            let private = read(&report_dir.join("coordinator-only.json"))?;
            let result = read(&blind)?;
            let label = private["candidate_label"]
                .as_str()
                .context("candidate label")?;
            ensure!(
                matches!(label, "A" | "B")
                    && result["mode"] == "direct"
                    && result["primary"] == "circle"
                    && result["pairs"] == 150
            );
            let raw = result["raw"]["mean"].as_f64().context("raw match points")?;
            let adjusted = result["circle"]["mean"]
                .as_f64()
                .context("adjusted match points")?;
            let probability = candidate_probability(&result, label)?;
            if operation == "keep" {
                ensure!(
                    probability.is_some_and(|p| p >= 0.75),
                    "candidate misses three-to-one odds"
                );
            }
            record(
                &decision,
                &json!({"decision":operation,"blind_sha256":blind_sha,
                "review":review,"candidate_label":label,"candidate_probability":probability,
                "primary":"circle","raw_A_minus_B":raw,"adjusted_A_minus_B":adjusted}),
            )?;
            submitted = true;
        }
        let ruling = read(&decision)?;
        ensure!(ruling["blind_sha256"] == blind_sha);
        match ruling["decision"].as_str() {
            Some("keep") => {
                let advanced = dir.join("screen-window-advanced.json");
                if ruling["primary"] != "circle" && !advanced.is_file() {
                    gate("keep", wave, kept)?;
                    record(
                        &advanced,
                        &json!({"decision_sha256":crab_arena::factual::digest(&decision)?}),
                    )?;
                }
                kept = wave;
                keeps += 1;
                losses = 0;
            }
            Some("revert") => {
                // Direct comparisons choose the anchor. Generation continues from the fit.
                if ruling["primary"] != "circle" {
                    current = kept;
                }
                losses += 1;
            }
            _ => anyhow::bail!("invalid verdict"),
        }
        if losses == 2 {
            println!("Two consecutive failed comparisons. The hill is closed.");
            return Ok(());
        }
        if keeps == 4 {
            let confirmation = report("confirmation", kept, 0);
            let accepted = dir.join("confirmation-decision.json");
            if !confirmation.is_file() {
                let price = report("confirmation-price", kept, 0).with_file_name("price.json");
                if !price.is_file() {
                    if submitted {
                        return Ok(());
                    }
                    ensure!(
                        operation == "run",
                        "price the confirmation before scheduling"
                    );
                    gate("price-confirmation", kept, 0)?;
                }
                let quote = read(&price)?;
                ensure!(quote["cap"] == 8192 && quote["pairs"] == 600);
                if operation != "confirm" {
                    println!(
                        "Awaiting coordinator scheduling for 600 pairs at 8,192 leaves, {:.2} projected playing hours.",
                        quote["projected_play_hours"]
                            .as_f64()
                            .context("confirmation hours")?
                    );
                    return Ok(());
                }
                gate("confirmation", kept, 0)?;
            }
            let hash = crab_arena::factual::digest(&confirmation)?;
            if !accepted.is_file() {
                if matches!(operation.as_str(), "anchor" | "reject-anchor") {
                    let review = review_text(&extra[0])?;
                    record(
                        &accepted,
                        &json!({"decision":operation,"blind_sha256":hash,"review":review,
                        "last_confirmed":last_confirmed}),
                    )?;
                    return Ok(());
                }
                println!(
                    "Completed D6 confirmation awaits coordinator review at {}",
                    confirmation.display()
                );
                return Ok(());
            }
            let ruling = read(&accepted)?;
            ensure!(ruling["blind_sha256"] == hash);
            match ruling["decision"].as_str() {
                Some("anchor") => last_confirmed = kept,
                Some("reject-anchor") => {
                    kept = last_confirmed;
                    current = last_confirmed;
                }
                _ => anyhow::bail!("unknown confirmation decision"),
            }
            keeps = 0;
        }
        if submitted {
            return Ok(());
        }
    }
    anyhow::bail!("wave ID space exhausted")
}

fn review_text(path: &str) -> Result<String> {
    let text = fs::read_to_string(path)?;
    ensure!(!text.trim().is_empty(), "empty independent review");
    Ok(text)
}

fn candidate_probability(result: &Value, label: &str) -> Result<Option<f64>> {
    let field = &result["circle"]["flat_prior_probability_A_better"];
    if field.is_null() {
        return Ok(None);
    }
    let p = field.as_f64().context("invalid adjusted result")?;
    ensure!((0.0..=1.0).contains(&p));
    match label {
        "A" => Ok(Some(p)),
        "B" => Ok(Some(1. - p)),
        _ => anyhow::bail!("invalid candidate label"),
    }
}
