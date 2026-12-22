//! Conditional terminal supervision on authenticated JointLeaf rows.
use anyhow::{Context, Result, ensure};
use crab_arena::{
    factual,
    joint_shard::{Identity, Shard},
};
use crab_core::{klv::Klv, movegen::Kwg, player::cutoff::joint::settle_common_refills};
use rayon::prelude::*;
use serde_json::json;
use sha2::{Digest, Sha256};
use std::{
    fs,
    io::{BufWriter, Write},
    path::Path,
};

// Exclude rank and source ordinal: siblings in an outer deal need the same tape.
fn tape(id: Identity, replicate: usize, salt: u64) -> u64 {
    let mut h = Sha256::new();
    h.update(b"joint-common-refills-v1");
    h.update(salt.to_le_bytes());
    h.update(id.seed.to_le_bytes());
    h.update([id.leg, id.seat]);
    h.update(id.ply.to_le_bytes());
    h.update(id.deal.to_le_bytes());
    h.update((replicate as u64).to_le_bytes());
    u64::from_le_bytes(h.finalize()[..8].try_into().unwrap())
}

fn main() -> Result<()> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    let [
        parent,
        split,
        graph,
        leaves,
        first,
        count,
        draws,
        salt,
        workers,
        out,
    ] = args.as_slice()
    else {
        anyhow::bail!(
            "cutoff-refills SHARD train|dev KWG KLV FIRST COUNT EVEN_DRAWS SALT WORKERS OUTPUT"
        );
    };
    ensure!(matches!(split.as_str(), "train" | "dev"));
    let first: usize = first.parse()?;
    let count: usize = count.parse()?;
    let draws: usize = draws.parse()?;
    let salt: u64 = salt.parse()?;
    let workers: usize = workers.parse()?;
    ensure!(count > 0 && (2..=4096).contains(&draws) && draws % 2 == 0 && workers > 0);
    let out = Path::new(out);
    ensure!(!out.exists(), "output already exists");
    let parent = Path::new(parent);
    let source = factual::digest(&parent.join("manifest.json"))?;
    let shard = Shard::open(parent, split)?;
    let end = first.checked_add(count).context("range overflow")?;
    ensure!(end <= shard.rows().len(), "range exceeds partition");
    let graph_digest = factual::digest(Path::new(graph))?;
    let leaves_digest = factual::digest(Path::new(leaves))?;
    ensure!(
        graph_digest == factual::GRAPH
            && leaves_digest == "8ff8db0d2eacf3482041e6dd51957bdc0ccc777184f91ea29d868c253c45fa03"
    );
    let kwg = Kwg::from_bytes(&fs::read(graph)?).map_err(anyhow::Error::msg)?;
    let klv = Klv::from_bytes(&fs::read(leaves)?).map_err(anyhow::Error::msg)?;
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(workers)
        .build()?;
    let mut file = tempfile::NamedTempFile::new_in(
        out.parent()
            .filter(|p| !p.as_os_str().is_empty())
            .unwrap_or(Path::new(".")),
    )?;
    {
        let mut w = BufWriter::new(file.as_file_mut());
        let mut prefixes: Vec<_> = [4, 16, 32].into_iter().filter(|&n| n < draws).collect();
        prefixes.push(draws);
        writeln!(
            w,
            "{}",
            json!({"schema":"joint-common-refills-v1","source_manifest_sha256":source,"prefix_draws":prefixes,
            "partition":split,"first":first,"count":count,"draws":draws,"salt":salt,
            "graph":graph_digest,"leaves":leaves_digest,
            "columns":["spread_sum_even","spread_sum_odd","twice_mp_sum_even","twice_mp_sum_odd"]})
        )?;
        for start in (first..end).step_by(256) {
            let rows = pool.install(|| {
                (start..end.min(start + 256))
                    .into_par_iter()
                    .map(|i| {
                        let ex = shard.get(i);
                        let mut sums = [0i64; 4];
                        let mut snapshots = Vec::with_capacity(prefixes.len());
                        for k in 0..draws {
                            let scores =
                                settle_common_refills(&kwg, &klv, &ex.leaf, tape(ex.id, k, salt));
                            let spread = i64::from(scores[0]) - i64::from(scores[1]);
                            sums[k % 2] += spread;
                            sums[2 + k % 2] += 1 + spread.signum();
                            if prefixes.contains(&(k + 1)) {
                                snapshots.push(sums);
                            }
                        }
                        snapshots
                    })
                    .collect::<Vec<_>>()
            });
            for row in rows {
                serde_json::to_writer(&mut w, &row)?;
                writeln!(w)?;
            }
        }
        w.flush()?;
    }
    file.persist_noclobber(out)?;
    Ok(())
}
