//! Export factual root forecasts in the last mover's orientation for offline paired evaluation.
use anyhow::{Context, Result, ensure};
use crab_arena::{draw_returns::pack, gen0, stage2_raw::RawGameManifest};
use crab_core::{klv::Klv, movegen::Kwg};
use crab_inference::spatial::{Precision, leaf::LeafCritic};
use serde_json::{Value, json};
use std::{
    fs,
    io::{BufWriter, Write},
    path::Path,
};

fn main() -> Result<()> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    let [kwg, klv, checkpoint, raw, first, count, scope, out] = args.as_slice() else {
        anyhow::bail!("KWG KLV MODEL RAW_WAVE FIRST COUNT heldout|all OUTPUT");
    };
    let k = Kwg::from_bytes(&fs::read(kwg)?).map_err(anyhow::Error::msg)?;
    let l = Klv::from_bytes(&fs::read(klv)?).map_err(anyhow::Error::msg)?;
    let net =
        LeafCritic::load(Path::new(checkpoint), Precision::F16).map_err(anyhow::Error::msg)?;
    let mut writer = BufWriter::new(fs::File::create_new(out)?);
    let first = first.parse::<u64>()?;
    ensure!(scope == "heldout" || scope == "all");
    for seed in first..first + count.parse::<u64>()? {
        if scope == "heldout" && gen0::split(seed) == 0 {
            continue;
        }
        let dir = Path::new(raw).join(seed.to_string());
        let manifest: RawGameManifest =
            serde_json::from_slice(&fs::read(dir.join("manifest.json"))?)?;
        let (deal, side) = manifest
            .shard
            .read_with_targets(&dir)?
            .pop()
            .context("missing game")?;
        ensure!(deal.seed == seed && manifest.seed == seed);
        let side = side.context("missing refill trace")?;
        let log: Value = serde_json::from_slice(&fs::read(dir.join("turns.json"))?)?;
        let rows: Vec<_> = deal.rows.iter().filter(|r| r.depth == 0).collect();
        let mut values = Vec::new();
        for batch in rows.chunks(64) {
            let inputs = batch
                .iter()
                .map(|r| pack(r, false, &k, &l).map(|p| p.0))
                .collect::<Result<Vec<_>>>()?;
            for (r, p) in batch
                .iter()
                .zip(net.predict(&inputs).map_err(anyhow::Error::msg)?)
            {
                let t = &log["turns"][usize::from(r.ply)];
                let choice = t["root_values"]["arms"]
                    .as_array()
                    .and_then(|arms| arms.iter().find(|a| a["chosen"] == true));
                if let Some(a) = choice {
                    ensure!(a["action"] == t["played"] && t["ply"] == r.ply)
                }
                let center = p.pmf.len() / 2;
                let teacher_mp = p.pmf[center] / 2.0 + p.pmf[center + 1..].iter().sum::<f32>();
                values.push(json!({"ply":r.ply,"bag":r.bag,"spread":r.spread,"proof":r.proof_ply,
                    "unassigned":r.unassigned.iter().map(|&v|u32::from(v)).sum::<u32>(),
                    "static":p.mp,"pmf_mp":teacher_mp,"native":1.0/(1.0+(-r.baseline(&l)/40.0).exp()),
                    "kind":t["kind"],"branch_leaves":t["branch_leaves"],"search":choice.map(|a|&a["selection_mp"])}));
            }
        }
        writeln!(
            writer,
            "{}",
            json!({"seed":seed,"wave":manifest.generation,"split":gen0::split(seed),
            "refill":side.refill_counts,"rows":values})
        )?;
    }
    writer.flush()?;
    Ok(())
}
