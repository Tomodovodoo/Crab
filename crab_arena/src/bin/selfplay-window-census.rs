//! Count the factual and sibling training exposures in a published fit window.
use anyhow::{Context, Result, ensure};
use crab_arena::{gen0, stage2_raw::RawGameManifest};
use serde::Deserialize;
use serde_json::json;
use std::{fs, path::PathBuf};

#[derive(Deserialize)]
struct Cohort {
    wave: u32,
    first: u64,
    games: u64,
    raw: PathBuf,
}
#[derive(Deserialize)]
struct Recipe {
    wave: u32,
    cohorts: Vec<Cohort>,
}
#[derive(Deserialize)]
struct Fit {
    window_waves: u32,
    siblings_from_wave: u32,
    passes: u64,
    epochs: Vec<Epoch>,
}
#[derive(Deserialize)]
struct Epoch {
    examples: u64,
}

fn main() -> Result<()> {
    let dir = PathBuf::from(std::env::args_os().nth(1).context("fit directory")?);
    let r: Recipe = serde_json::from_slice(&fs::read(dir.join("recipe.json"))?)?;
    let f: Fit = serde_json::from_slice(&fs::read(dir.join("fit.json"))?)?;
    ensure!(f.window_waves > 0);
    let mut bands = [0u64; 6];
    let (mut games, mut recovered_empty, mut arms) = (0, 0, 0);
    for c in r
        .cohorts
        .iter()
        .filter(|c| r.wave - c.wave < f.window_waves)
    {
        let times = if c.wave == r.wave { f.passes } else { 1 };
        for seed in (c.first..c.first + c.games).filter(|s| gen0::split(*s) == 0) {
            let path = c.raw.join(c.wave.to_string()).join(seed.to_string());
            let m: RawGameManifest =
                serde_json::from_slice(&fs::read(path.join("manifest.json"))?)?;
            let (d, side) = m
                .shard
                .read_with_targets(&path)?
                .pop()
                .context("missing game")?;
            ensure!(d.seed == seed && m.generation == c.wave);
            games += times;
            for row in d.rows.iter().filter(|row| row.depth != 1) {
                let band = match row.bag {
                    0 if row.proof_ply == Some(row.ply) => 0,
                    0 => 1,
                    1..=7 => 2,
                    8..=14 => 3,
                    15..=30 => 4,
                    _ => 5,
                };
                bands[band] += times;
                if c.wave < f.siblings_from_wave && band == 1 {
                    recovered_empty += times;
                }
            }
            if c.wave >= f.siblings_from_wave {
                for group in side.context("missing sibling targets")?.siblings {
                    arms += times * group.arms.len() as u64;
                }
            }
        }
    }
    ensure!(
        bands.iter().sum::<u64>() + arms == f.epochs.iter().map(|e| e.examples).sum::<u64>(),
        "exposure total differs from optimizer receipt"
    );
    println!(
        "{}",
        json!({"wave":r.wave,"game_exposures":games,"factual_band_exposures":bands,
        "band_order":["empty_proved","empty_played","1-7","8-14","15-30","31+"],
        "recovered_played_empty_exposures":recovered_empty,"sibling_arm_exposures":arms})
    );
    Ok(())
}
