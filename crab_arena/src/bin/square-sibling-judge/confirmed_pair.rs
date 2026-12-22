use super::{Move, Roster, domain_draw, publish, settle_draws};
use anyhow::{Context, Result, ensure};
use crab_arena::{factual, seed_domains, stream_siblings::SiblingField};
use crab_core::{klv::Klv, movegen::Kwg};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::{
    collections::{HashMap, HashSet},
    fs,
    path::Path,
    time::Instant,
};

const DOMAIN: &[u8] = b"crab-low-bag-refill-confirmation-v1";
const DEALS: u32 = 512;
// The panel's first seed is private: see `crab_arena::seed_domains`.
const FIRST: &str = "square-sibling-judge/low-bag-confirmation";

#[derive(Deserialize)]
struct Picks {
    roster_sha256: String,
    catalog_sha256: String,
    rows: Vec<Pick>,
}

#[derive(Deserialize)]
struct Pick {
    identity: [u8; 32],
    seed: u64,
    ply: u16,
    bag: u8,
    native: [f64; 4],
    #[serde(alias = "refill")]
    candidate: [f64; 4],
    native_index: usize,
    #[serde(alias = "refill_index")]
    candidate_index: usize,
}

fn tied_choice(values: &[f64; 4], index: usize) -> Result<bool> {
    ensure!(values.iter().all(|v| (0.0..=1.0).contains(v)));
    let max = values.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    ensure!(
        values.iter().position(|&x| x == max) == Some(index),
        "nominee differs from first argmax"
    );
    Ok(values.iter().filter(|&&v| v == max).count() > 1)
}

#[derive(Serialize, Deserialize)]
struct SignedPair {
    roster_sha256: String,
    picks_sha256: String,
    identity: [u8; 32],
    seed: u64,
    ply: u16,
    bag: u8,
    indices: [usize; 2],
    actions: [Move; 2],
    draws: Vec<u64>,
    spreads: Vec<[i32; 2]>,
}

pub(super) fn run(
    lex: &Kwg,
    klv: &Klv,
    roster: &Roster,
    roster_sha: &str,
    fields: &[SiblingField],
    selector_draws: &HashSet<u64>,
    picks_path: &Path,
    picks_sha: &str,
    out: &Path,
    pool: &rayon::ThreadPool,
) -> Result<()> {
    let started = Instant::now();
    let raw = fs::read(picks_path)?;
    ensure!(
        format!("{:x}", Sha256::digest(&raw)) == picks_sha,
        "joint picks digest"
    );
    let picks: Picks = serde_json::from_slice(&raw)?;
    ensure!(picks.catalog_sha256 == roster.catalog_sha256 && picks.roster_sha256 == roster_sha);
    ensure!(picks.rows.len() == roster.rows.len());
    let axial = roster.split == "test";
    let (schema, domain, arm) = if axial {
        (
            "signed-axial-d4-confirmation-v1",
            b"crab-axial-d4-confirm-deals-v1".as_slice(),
            "axial",
        )
    } else {
        ("signed-low-bag-confirmation-v1", DOMAIN, "refill")
    };
    let by_id: HashMap<_, _> = picks.rows.iter().map(|p| (p.identity, p)).collect();
    ensure!(by_id.len() == fields.len());
    let mut seen_draws = HashSet::new();
    let mut distinct_games = HashSet::new();
    let mut game_bands = HashSet::new();
    let mut ties = [0usize; 2];
    let mut menus = Vec::new();

    // Validate every proposal, seed and independent ordinal before settlement.
    let first = if axial { 0 } else { seed_domains::get(FIRST)? };
    for row in &roster.rows {
        let p = by_id.get(&row.identity).context("missing forecast")?;
        ensure!((p.seed, p.ply, p.bag) == (row.seed, row.ply, row.bag));
        if axial {
            let band = match row.bag {
                8..=14 => "8-14",
                15..=30 => "15-30",
                31.. => "31+",
                _ => anyhow::bail!("unsupported confirmation bag"),
            };
            ensure!(row.seed % 10 == 9 && row.band == band && game_bands.insert((row.seed, band)));
            distinct_games.insert(row.seed);
        } else {
            ensure!(row.band == "8-14" && (8..=14).contains(&row.bag));
            ensure!((first..first + 3840).contains(&row.seed) && (row.seed - first) % 10 == 0);
            ensure!(distinct_games.insert(row.seed));
        }
        ties[0] += usize::from(tied_choice(&p.native, p.native_index)?);
        ties[1] += usize::from(tied_choice(&p.candidate, p.candidate_index)?);
        let mut draws = vec![];
        if p.native_index != p.candidate_index {
            for ordinal in 0..DEALS {
                let draw = domain_draw(domain, &row.identity, ordinal);
                ensure!(!selector_draws.contains(&draw) && seen_draws.insert(draw));
                draws.push(draw);
            }
        }
        menus.push(([p.native_index, p.candidate_index], draws));
    }
    ensure!(!axial || (distinct_games.len() == 134 && game_bands.len() == 402));
    let mut contract = json!({"schema":schema,"roster_sha256":roster_sha,
        "picks_sha256":picks_sha,"catalog_sha256":roster.catalog_sha256,"workers":pool.current_num_threads(),
        "executable_sha256":factual::digest(&std::env::current_exe()?)?, "domain":std::str::from_utf8(domain)?,
        "arm_order":["native",arm],"deals":DEALS,"inner_worlds":8,"empty_nodes":8192,
        "denominator":fields.len(),"top_ties":ties});
    let run_path = out.join("run.json");
    if run_path.exists() {
        ensure!(serde_json::from_slice::<Value>(&fs::read(&run_path)?)? == contract);
    } else {
        publish(&run_path, &contract)?;
    }
    let priced = pool.install(|| {
        fields
            .par_iter()
            .zip(&menus)
            .enumerate()
            .map(|(i, (field, (indices, draws)))| -> Result<_> {
                let row = &roster.rows[i];
                let path = out.join(format!("{i:03}.json"));
                let actions = || {
                    indices.map(|j| Move {
                        key: field.actions[j].action.into(),
                        score: field.actions[j].score,
                    })
                };
                let block: SignedPair = if path.exists() {
                    serde_json::from_slice(&fs::read(&path)?)?
                } else {
                    let block = SignedPair {
                        roster_sha256: roster_sha.to_owned(),
                        picks_sha256: picks_sha.to_owned(),
                        identity: field.identity,
                        seed: field.seed,
                        ply: field.ply,
                        bag: row.bag,
                        indices: *indices,
                        actions: actions(),
                        draws: draws.clone(),
                        spreads: if draws.is_empty() {
                            Vec::new()
                        } else {
                            settle_draws(field, draws, *indices, lex, klv)?
                        },
                    };
                    publish(&path, &block)?;
                    block
                };
                ensure!(block.roster_sha256 == roster_sha && block.picks_sha256 == picks_sha);
                ensure!(
                    block.identity == row.identity
                        && (block.seed, block.ply, block.bag) == (row.seed, row.ply, row.bag)
                );
                ensure!(
                    block.indices == *indices
                        && block.actions == actions()
                        && block.draws == *draws
                        && block.spreads.len() == draws.len()
                );
                let diff2: i32 = block
                    .spreads
                    .iter()
                    .map(|[n, r]| r.signum() - n.signum())
                    .sum();
                Ok((factual::digest(&path)?, diff2, draws.len()))
            })
            .collect::<Result<Vec<_>>>()
    })?;
    let count = priced.iter().filter(|r| r.2 > 0).count();
    let delta2: i32 = priced.iter().map(|r| r.1).sum();
    contract["disagreements"] = count.into();
    contract["agreements"] = (fields.len() - count).into();
    contract["signed_continuations"] = (count * 2 * DEALS as usize).into();
    let mp100 = 100. * f64::from(delta2) / (2. * f64::from(DEALS) * fields.len() as f64);
    contract[format!("{arm}_minus_native_mp100")] = mp100.into();
    contract["block_sha256_by_roster_index"] =
        json!(priced.iter().map(|x| &x.0).collect::<Vec<_>>());
    let output = out.join("receipt.json");
    if output.exists() {
        let mut published: Value = serde_json::from_slice(&fs::read(&output)?)?;
        published
            .as_object_mut()
            .context("invalid receipt")?
            .remove("wall_seconds");
        ensure!(published == contract);
    } else {
        contract["wall_seconds"] = started.elapsed().as_secs_f64().into();
        publish(&output, &contract)?;
    }
    println!(
        "{count}/{} disagree, {mp100} searched MP/100",
        fields.len()
    );
    Ok(())
}
