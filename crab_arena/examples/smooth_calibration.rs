//! Fit and grade the smooth cutoff on disjoint physical seeds with settled outcomes.
#[path = "smooth_calibration/six.rs"]
mod six;

use anyhow::{Context, Result, ensure};
use crab_arena::cf_leaf::{self, Manifest, Record3};
use crab_core::{klv::Klv, player::match_expectation};
use serde::Deserialize;
use sha2::{Digest, Sha256};
use std::collections::BTreeSet;
use std::{
    fs,
    io::{BufRead, BufReader},
    path::Path,
};
#[derive(Deserialize)]
struct End {
    game: String,
    ply: u32,
    seed: u64,
    world: usize,
    world_seed: u64,
    pick: usize,
    row: u32,
    seat: usize,
    spread: i32,
    terminal: i32,
    scores: [i32; 2],
}
type Ends = [[i32; 4]; 16];
fn read_parts(
    root: &Path,
    split: &str,
    parts: usize,
    hash: &str,
    mut visit: impl FnMut(Record3, Ends) -> Result<()>,
) -> Result<()> {
    for n in 0..parts {
        let part = root.join(format!("{split}-{n:02}.cfc3"));
        let m: Manifest = cf_leaf::load3(&part.join("manifest"))?;
        ensure!(
            m.header.split == split
                && m.header.horizon == 4
                && m.header.worlds == 16
                && m.header.klv_sha256 == hash
                && m.header.records == cf_leaf::load3::<u32>(&part.join("complete"))?,
            "shard provenance"
        );
        let mut lines = BufReader::new(fs::File::open(part.join("terminal.jsonl"))?).lines();
        for i in 0..m.header.records {
            let record: Record3 = cf_leaf::load3(&cf_leaf::part3(&part, i))?;
            let r = &record.horizon.root;
            let mut ends = [[0; 4]; 16];
            for (w, quartet) in ends.iter_mut().enumerate() {
                for (j, spread) in quartet.iter_mut().enumerate() {
                    let e: End =
                        serde_json::from_str(&lines.next().context("missing terminal label")??)?;
                    ensure!(
                        e.game == r.game_id
                            && e.seed == r.game_seed
                            && e.ply == r.ply
                            && e.seat == r.seat as usize
                            && e.world == w
                            && e.world_seed == r.worlds[w].seed
                            && e.pick == j
                            && e.row == r.picks[j].id,
                        "unpaired labels"
                    );
                    *spread = e.scores[e.seat] - e.scores[1 - e.seat];
                    ensure!(
                        e.spread == r.scores[e.seat] - r.scores[1 - e.seat]
                            && *spread == e.spread + e.terminal,
                        "terminal score mismatch"
                    );
                }
            }
            visit(record, ends)?;
        }
        ensure!(lines.next().is_none(), "extra terminal labels");
    }
    Ok(())
}

struct Sample {
    x: [f64; 20],
    y: f64,
    native: f64,
}

fn samples(
    root: &Path,
    split: &str,
    parts: usize,
    klv: &Klv,
    hash: &str,
) -> Result<(Vec<Sample>, BTreeSet<u64>)> {
    let mut rows = Vec::new();
    let mut seeds = BTreeSet::new();
    read_parts(root, split, parts, hash, |rec, ends| {
        let r = &rec.horizon.root;
        seeds.insert(r.game_seed);
        let seat = r.seat as usize;
        for (w, quartet) in ends.iter().enumerate() {
            for (j, &settled) in quartet.iter().enumerate() {
                if r.worlds[w].outcomes[j].terminal {
                    continue;
                }
                let l = &rec.horizon.leaves[w][j];
                let turn = l.turn as usize;
                let sign = if turn == seat { 1. } else { -1. };
                let m = sign
                    * (f64::from(r.scores[seat] - r.scores[1 - seat])
                        + f64::from(rec.target(w, j, klv)));
                rows.push(Sample {
                    x: match_expectation::state_features(
                        m,
                        l.bag as usize,
                        &l.racks[turn],
                        &l.racks[1 - turn],
                        l.board.as_slice().try_into()?,
                    ),
                    y: (1. + sign * f64::from(settled.signum())) / 2.,
                    native: match_expectation::value(m, l.bag as usize, 0, false),
                });
            }
        }
        Ok(())
    })?;
    ensure!(!rows.is_empty(), "empty cutoff sample");
    Ok((rows, seeds))
}

fn predict(x: &[f64; 20], w: &[f64; 20]) -> f64 {
    let z = x.iter().zip(w).map(|(x, w)| x * w).sum::<f64>();
    1. / (1. + (-z).exp())
}

// Newton step for ridge logistic regression. The ridge makes the normal
// matrix positive definite even when some bag knots are absent in a shard.
fn fit(rows: &[Sample]) -> Result<[f64; 20]> {
    let mut w = [0.; 20];
    for _ in 0..30 {
        let mut h = [[0.; 20]; 20];
        let mut g = w.map(|v| -0.2 * v);
        for (i, row) in h.iter_mut().enumerate() {
            row[i] = 0.2;
        }
        for row in rows {
            let p = predict(&row.x, &w);
            for (j, &x) in row.x.iter().enumerate().filter(|(_, x)| **x != 0.) {
                g[j] += x * (row.y - p);
                let scale = x * p * (1. - p);
                for k in 0..=j {
                    h[j][k] += scale * row.x[k];
                }
            }
        }
        // Cholesky factorization and triangular solves.
        for j in 0..20 {
            for k in 0..=j {
                let v = h[j][k] - (0..k).map(|i| h[j][i] * h[k][i]).sum::<f64>();
                h[j][k] = if k == j { v.sqrt() } else { v / h[k][k] };
            }
            g[j] = (g[j] - (0..j).map(|i| h[j][i] * g[i]).sum::<f64>()) / h[j][j];
        }
        for j in (0..20).rev() {
            g[j] = (g[j] - (j + 1..20).map(|k| h[k][j] * g[k]).sum::<f64>()) / h[j][j];
            w[j] += g[j];
        }
        if g.iter().all(|v| v.abs() < 1e-8) {
            return Ok(w);
        }
    }
    anyhow::bail!("cutoff fit did not converge")
}

fn main() -> Result<()> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    if args.first().is_some_and(|s| s == "six") {
        return six::run(&args[1..]);
    }
    let [root, klv, train_parts, validation_parts] = args.as_slice() else {
        anyhow::bail!("ROOT KLV2 TRAIN_PARTS VALIDATION_PARTS")
    };
    let bytes = fs::read(klv)?;
    let klv = Klv::from_bytes(&bytes).map_err(anyhow::Error::msg)?;
    let hash = format!("{:x}", Sha256::digest(&bytes));
    let (train, train_seeds) =
        samples(Path::new(root), "train", train_parts.parse()?, &klv, &hash)?;
    let (validation, val_seeds) = samples(
        Path::new(root),
        "validation",
        validation_parts.parse()?,
        &klv,
        &hash,
    )?;
    ensure!(train_seeds.is_disjoint(&val_seeds), "physical seed overlap");
    let weights = fit(&train)?;
    println!(
        "training {} rows / {} seeds; validation {} rows / {} seeds",
        train.len(),
        train_seeds.len(),
        validation.len(),
        val_seeds.len()
    );
    println!("weights {weights:?}");
    for calibrated in [false, true] {
        let mut loss = 0.;
        let mut brier = 0.;
        for r in &validation {
            let p = if calibrated {
                predict(&r.x, &weights)
            } else {
                r.native
            };
            let q = p.clamp(1e-15, 1. - 1e-15);
            loss -= r.y * q.ln() + (1. - r.y) * (-q).ln_1p();
            brier += (p - r.y).powi(2);
        }
        println!(
            "smooth={calibrated} log_loss={:.8} brier={:.8}",
            loss / validation.len() as f64,
            brier / validation.len() as f64
        );
    }
    Ok(())
}
