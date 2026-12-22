use super::*;
use crab_arena::greedy_leaf::selection::{self, RootId};
use serde_json::Value;
use serde_json::value::RawValue;
use std::collections::{BTreeMap, HashSet};

#[derive(Serialize, Deserialize)]
struct Acquisition {
    game: u64,
    source_receipt_sha256: String,
    source_roster_sha256: String,
    source_indices: Vec<usize>,
    projected_roster_sha256: String,
}

#[derive(Serialize, Deserialize)]
struct Plan {
    schema: String,
    acquisitions: Vec<Acquisition>,
    selected: Vec<(u64, usize, String)>,
}

fn read(path: &Path) -> Result<Value> {
    Ok(serde_json::from_slice(
        &fs::read(path).with_context(|| path.display().to_string())?,
    )?)
}

pub(super) fn prepare(source: &Path, first: u64, batches: u64, out: &Path) -> Result<()> {
    ensure!(first >= TRAIN && (first - TRAIN) % 48 == 0 && batches > 0);
    let end = first
        .checked_add(batches.checked_mul(48).context("batch count")?)
        .context("game range")?;
    ensure!(end <= TRAIN + 100_000_000);
    ensure!(!out.exists(), "selection workspace already exists");
    let parent = out
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    let tmp = tempfile::tempdir_in(parent)?;
    let mut plan = Plan {
        schema: "greedy-leaf-selection-v1".into(),
        acquisitions: vec![],
        selected: vec![],
    };
    let mut seen = HashSet::new();
    for batch in (first..end).step_by(48) {
        let mut rosters = Vec::new();
        let mut identities = Vec::new();
        let mut provenance = Vec::new();
        for game in batch..batch + 48 {
            let dir = source.join(format!("{game}-acquire"));
            let receipt = dir.join("receipt.json");
            let receipt_bytes =
                fs::read(&receipt).with_context(|| receipt.display().to_string())?;
            let r: Value = serde_json::from_slice(&receipt_bytes)?;
            let bytes = fs::read(dir.join("roots.json"))?;
            let sha = format!("{:x}", Sha256::digest(&bytes));
            let rows: Vec<Root> = serde_json::from_slice(&bytes)?;
            ensure!(
                r["schema"] == "greedy-leaf-v1"
                    && r["mode"] == "acquire"
                    && r["split"] == "train"
                    && r["game"] == game
                    && r["roots"] == rows.len()
                    && r["root_sha256"] == sha
                    && r["files"]["roots.json"]["sha256"] == sha
                    && r["files"]["roots.json"]["bytes"] == bytes.len(),
                "acquisition mismatch for {game}"
            );
            ensure!(
                rows.iter()
                    .all(|row| row.game == game && row.split == "train")
            );
            identities.push(
                rows.iter()
                    .map(|r| RootId {
                        identity: r.identity,
                        bag: r.bag,
                    })
                    .collect(),
            );
            // Copy complete source entries, including metadata outside the pricing schema.
            rosters.push(serde_json::from_slice::<Vec<Box<RawValue>>>(&bytes)?);
            provenance.push((format!("{:x}", Sha256::digest(&receipt_bytes)), sha));
        }
        let selection = selection::select(batch, &identities)?;
        let mut positions = vec![BTreeMap::new(); 48];
        for (g, i, id) in &selection.selected {
            ensure!(seen.insert(id.clone()), "duplicate selected identity {id}");
            positions[(g - batch) as usize].insert(*i, 0);
        }
        for (offset, (map, (receipt, source_sha))) in
            positions.iter_mut().zip(provenance).enumerate()
        {
            let game = batch + offset as u64;
            let mut projected = Vec::new();
            for (compact, (source_index, index)) in map.iter_mut().enumerate() {
                *index = compact;
                projected.push(&rosters[offset][*source_index]);
            }
            let bytes = serde_json::to_vec(&projected)?;
            let dir = tmp.path().join(format!("{game}-acquire"));
            fs::create_dir(&dir)?;
            fs::write(dir.join("roots.json"), &bytes)?;
            plan.acquisitions.push(Acquisition {
                game,
                source_receipt_sha256: receipt,
                source_roster_sha256: source_sha,
                source_indices: map.keys().copied().collect(),
                projected_roster_sha256: format!("{:x}", Sha256::digest(&bytes)),
            });
        }
        for (g, i, id) in selection.selected {
            plan.selected
                .push((g, positions[(g - batch) as usize][&i], id));
        }
    }
    fs::write(
        tmp.path().join("selection-plan.json"),
        serde_json::to_vec(&plan)?,
    )?;
    fs::rename(tmp.path(), out)?;
    Ok(())
}

pub(super) fn finish(out: &Path, writer: &Path, engine: Option<(&Kwg, &Klv)>) -> Result<()> {
    let path = out.join("selection-plan.json");
    let plan: Plan = serde_json::from_slice(&fs::read(&path)?)?;
    ensure!(plan.schema == "greedy-leaf-selection-v1" && !plan.selected.is_empty());
    let exe = factual::digest(writer)?;
    let mut expected = BTreeMap::new();
    for (g, i, id) in &plan.selected {
        ensure!(expected.insert((*g, *i), id).is_none());
    }
    let mut shards = Vec::new();
    let mut bag_counts = BTreeMap::<u8, usize>::new();
    let mut band_roots = [0usize; 3];
    let mut band_games: [HashSet<u64>; 3] = Default::default();
    for item in plan.acquisitions {
        let g = item.game;
        let roster = out.join(format!("{g}-acquire/roots.json"));
        ensure!(factual::digest(&roster)? == item.projected_roster_sha256);
        let ids: Vec<RootId> = serde_json::from_slice(&fs::read(&roster)?)?;
        ensure!(ids.len() == item.source_indices.len());
        for (i, row) in ids.iter().enumerate() {
            let h: String = row.identity.iter().map(|v| format!("{v:02x}")).collect();
            ensure!(
                expected.remove(&(g, i)) == Some(&h),
                "selected identity mismatch"
            );
            let b = band(row.bag);
            band_roots[b] += 1;
            band_games[b].insert(g);
            *bag_counts.entry(row.bag).or_default() += 1;
        }
        if ids.is_empty() {
            continue;
        }
        let dir = out.join(format!("{g}-train"));
        if !dir.exists() {
            let (k, l) = engine.with_context(|| format!("missing priced shard for {g}"))?;
            write_game(k, l, "train", "train", g, out)?;
        }
        let r = read(&dir.join("receipt.json"))?;
        ensure!(
            r["schema"] == "greedy-leaf-v1"
                && r["game"] == g
                && r["split"] == "train"
                && r["mode"] == "train"
                && r["exe_sha256"] == exe
                && r["root_sha256"] == item.projected_roster_sha256
                && r["roots"] == ids.len(),
            "incompatible existing shard for {g}"
        );
        for name in ["cells.bin", "fields.json"] {
            ensure!(r["files"][name]["sha256"] == factual::digest(&dir.join(name))?);
        }
        shards.push(json!({"game":g,"path":format!("{g}-train/receipt.json"),"sha256":factual::digest(&dir.join("receipt.json"))?}));
    }
    ensure!(expected.is_empty(), "selection plan is missing a roster");
    let bytes = serde_json::to_vec(
        &json!({"schema":"greedy-leaf-catalog-v1","split":"train","executable":exe,
        "selection_plan_sha256":factual::digest(&path)?,"shards":shards,"selected":plan.selected,
        "band_roots":band_roots,"band_games":band_games.map(|set|set.len()),"bag_counts":bag_counts}),
    )?;
    let dest = out.join("catalog.json");
    if dest.exists() {
        ensure!(fs::read(dest)? == bytes, "existing catalog differs");
    } else {
        let mut tmp = tempfile::NamedTempFile::new_in(out)?;
        tmp.write_all(&bytes)?;
        tmp.persist_noclobber(dest)?;
    }
    Ok(())
}
