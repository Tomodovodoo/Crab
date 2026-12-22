//! Reuse a frozen D6 training cohort with the responder actually dealt each rack.
use super::*;
use crab_arena::stream_siblings::Catalog;
use serde_json::Value;
use std::collections::HashMap;

pub(super) fn materialize(
    kwg: &Path,
    leaves: &Path,
    source: &Path,
    source_sha: &str,
    cohort: &Path,
    cohort_sha: &str,
    out: &Path,
) -> Result<()> {
    ensure!(factual::digest(kwg)? == factual::GRAPH && factual::digest(cohort)? == cohort_sha);
    let release = Catalog::open(source, source_sha, "train")?;
    let mut catalog: Value = serde_json::from_slice(&fs::read(cohort)?)?;
    let entries = catalog["batches"]
        .as_array()
        .context("missing cohort entries")?;
    ensure!(catalog["schema"] == "square-stream-v1" && entries.len() == 1);
    let batch = &entries[0];
    ensure!(
        batch["source"] == "d6"
            && batch["split"] == "train"
            && batch["manifest"] == "train/manifest.json"
    );
    let dir = cohort
        .parent()
        .context("missing cohort directory")?
        .join("train");
    let manifest_path = dir.join("manifest.json");
    ensure!(batch["sha256"] == factual::digest(&manifest_path)?);
    let mut manifest: Value = serde_json::from_slice(&fs::read(manifest_path)?)?;
    ensure!(manifest["kwg"] == factual::GRAPH && manifest["split"] == "train");
    let lex = Kwg::from_bytes(&fs::read(kwg)?).map_err(anyhow::Error::msg)?;
    lex.word_map();
    let klv = Klv::from_bytes(&fs::read(leaves)?).map_err(anyhow::Error::msg)?;
    let mut worlds = HashMap::new();
    for shard in &release.shards {
        ensure!(shard.source() == "d6");
        for w in shard.read_factual_worlds(&lex, &klv, &HashSet::new(), &mut HashSet::new())? {
            ensure!(worlds.insert((w.seed, w.identity), w).is_none());
        }
    }
    let parent = out.parent().context("missing output parent")?;
    ensure!(!out.exists());
    let staged = tempfile::tempdir_in(parent)?;
    let train = staged.path().join("train");
    fs::create_dir(&train)?;
    let mut rows = 0;
    let end = 40 + Observation::PACKED;
    for part in manifest["parts"]
        .as_array_mut()
        .context("no cohort parts")?
    {
        let name = part["file"].as_str().context("no part file")?;
        ensure!(matches!(
            Path::new(name).components().collect::<Vec<_>>().as_slice(),
            [std::path::Component::Normal(_)]
        ));
        let path = dir.join(name);
        ensure!(part["sha256"] == factual::digest(&path)?);
        let mut bytes = fs::read(&path)?;
        ensure!(bytes.len() % settled::SIZE == 0 && part["rows"] == bytes.len() / settled::SIZE);
        let mut packed = Vec::with_capacity(Observation::PACKED);
        for row in bytes.chunks_exact_mut(settled::SIZE) {
            let seed = u64::from_le_bytes(row[..8].try_into()?);
            let id: [u8; 32] = row[8..40].try_into()?;
            let world = worlds
                .remove(&(seed, id))
                .context("cohort row lacks a unique physical game")?;
            let spread = f32::from_le_bytes(row[end + 8..end + 12].try_into()?);
            ensure!(seed % 10 < 8 && world.spread as f32 == spread);
            packed.clear();
            world.public.pack(&mut packed);
            ensure!(
                packed == row[40..end],
                "child board or public context differs"
            );
            packed.clear();
            world.conditioned.pack(&mut packed);
            row[40..end].copy_from_slice(&packed);
            rows += 1;
        }
        let dest = train.join(name);
        fs::write(&dest, bytes)?;
        part["sha256"] = json!(factual::digest(&dest)?);
    }
    ensure!(manifest["rows"] == rows && batch["rows"] == rows);
    manifest["sampled_responder"] = json!({"world_catalog":source_sha,"public_cohort":cohort_sha,
        "klv":factual::digest(leaves)?,"binary":factual::digest(&std::env::current_exe()?)?});
    let path = train.join("manifest.json");
    fs::write(&path, serde_json::to_vec_pretty(&manifest)?)?;
    catalog["batches"][0]["sha256"] = json!(factual::digest(&path)?);
    fs::write(
        staged.path().join("catalog.json"),
        serde_json::to_vec_pretty(&catalog)?,
    )?;
    fs::rename(staged.path(), out)?;
    println!(
        "conditioned_rows={rows} catalog={}",
        factual::digest(&out.join("catalog.json"))?
    );
    Ok(())
}
