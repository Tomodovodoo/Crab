//! Materialize joint cutoff rows on the released searched sibling identities.
use anyhow::{Context, Result, ensure};
use crab_arena::{factual, joint_shard::Identity, searched_root};
use crab_core::{
    klv::Klv,
    movegen::Kwg,
    player::cutoff::joint::{JointLeaf, joint_samples},
};
use rayon::prelude::*;
use serde_json::json;
use std::{
    fs::{self, File},
    io::{BufWriter, Write},
    path::Path,
};

fn put(
    rows: &mut impl Write,
    scores: &mut impl Write,
    index: &mut impl Write,
    r: &JointLeaf,
    settled: [i32; 2],
    id: Identity,
) -> Result<()> {
    rows.write_all(&r.board)?;
    rows.write_all(r.kept.as_flattened())?;
    rows.write_all(&r.unseen)?;
    rows.write_all(&r.present)?;
    rows.write_all(&[r.next, r.scoreless, r.bag, 0])?;
    for score in r.scores {
        rows.write_all(&score.to_le_bytes())?;
    }
    rows.write_all(&r.baseline.to_le_bytes())?;
    for score in settled {
        scores.write_all(&score.to_le_bytes())?;
    }
    index.write_all(&id.seed.to_le_bytes())?;
    index.write_all(&id.deal.to_le_bytes())?;
    index.write_all(&id.ply.to_le_bytes())?;
    index.write_all(&id.rank.to_le_bytes())?;
    index.write_all(&[id.leg, id.seat, 1, 3])?;
    index.write_all(&id.source.to_le_bytes())?;
    index.write_all(&id.ordinal.to_le_bytes())?;
    Ok(())
}
fn main() -> Result<()> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    let [release, graph, leaves, deals, workers, output] = args.as_slice() else {
        anyhow::bail!(
            "six-ply-joint-shard SEARCHED_RELEASE KWG KLV OUTER_DEALS WORKERS NEW_DIRECTORY"
        );
    };
    let dir = Path::new(release);
    let dest = Path::new(output);
    let plan: serde_json::Value = serde_json::from_slice(&fs::read(dir.join("plan.json"))?)?;
    let name = plan["split"].as_str().context("missing split")?;
    ensure!(matches!(name, "train" | "dev") && !dest.exists());
    ensure!(
        plan["kwg"] == factual::digest(graph.as_ref())?
            && plan["klv"] == factual::digest(leaves.as_ref())?
    );
    let kwg = Kwg::from_bytes(&fs::read(graph)?).map_err(anyhow::Error::msg)?;
    let klv = Klv::from_bytes(&fs::read(leaves)?).map_err(anyhow::Error::msg)?;
    let deals: usize = deals.parse()?;
    let workers: usize = workers.parse()?;
    ensure!((1..=1024).contains(&deals) && workers > 0);
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(workers)
        .build()?;
    let temp = tempfile::TempDir::new_in(
        dest.parent()
            .filter(|p| !p.as_os_str().is_empty())
            .unwrap_or(Path::new(".")),
    )?;
    let path = |ext: &str| temp.path().join(format!("{name}.{ext}"));
    let file = |ext: &str| File::create(path(ext)).map(BufWriter::new);
    let (mut rows, mut scores, mut index) = (file("rows")?, file("scores")?, file("index")?);
    let (mut count, mut roots, mut terminal, mut empty) = (0u64, 0u64, 0u64, 0u64);
    searched_root::read(dir, |g| {
        let (view, field) = g.view_and_candidates()?;
        let base = u64::from_le_bytes(g.identity[..8].try_into()?);
        let worlds = pool.install(|| {
            (0..deals)
                .into_par_iter()
                .map(|i| {
                    let seed = base ^ (i as u64 + 1).wrapping_mul(0x829dc0c8320ee50b);
                    (
                        seed,
                        joint_samples(&kwg, &klv, &view, &field, seed, None, 6),
                    )
                })
                .collect::<Vec<_>>()
        });
        let before = count;
        for (seed, branches) in worlds {
            for (rank, (leaf, end, settled)) in branches.into_iter().enumerate() {
                if let Some(r) = leaf {
                    ensure!(r.next == 0 && !end);
                    put(
                        &mut rows,
                        &mut scores,
                        &mut index,
                        &r,
                        settled,
                        Identity {
                            seed: g.seed,
                            deal: seed,
                            ply: g.ply,
                            rank: rank as u16,
                            leg: g.leg,
                            seat: (g.ply % 2) as u8,
                            source: 0,
                            ordinal: g.ordinal.try_into()?,
                        },
                    )?;
                    count += 1;
                } else if end {
                    terminal += 1;
                } else {
                    empty += 1;
                }
            }
        }
        roots += u64::from(count > before);
        Ok(())
    })?;
    rows.flush()?;
    scores.flush()?;
    index.flush()?;
    drop((rows, scores, index));
    let mut hashes = json!({});
    for (ext, size) in [("index", 32), ("rows", 328), ("scores", 8)] {
        ensure!(fs::metadata(path(ext))?.len() == size * count);
        hashes[ext] = json!(factual::digest(&path(ext))?);
    }
    let mut manifest = json!({"schema":"joint-teacher-v1","abi":"d5ae320","kind":"six-ply-native",
        "kwg":plan["kwg"],"klv":plan["klv"],"source_release_sha256":factual::digest(&dir.join("release.json"))?,
        "total_plies":6,"outer_deals":deals,"terminal_at_cutoff":terminal,"empty_bag":empty});
    manifest[name] = json!({"roots":roots,"rows":count,"sha256":hashes});
    fs::write(
        temp.path().join("manifest.json"),
        serde_json::to_vec_pretty(&manifest)?,
    )?;
    fs::rename(temp.path(), dest)?;
    println!("{manifest}");
    Ok(())
}
