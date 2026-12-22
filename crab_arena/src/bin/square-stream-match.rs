//! Freeze equal-size static and searched outcome shards on the same (seed, ply)
//! positions. The join uses no move, score or outcome to choose the panel.
use anyhow::{Context, Result, ensure};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::{
    collections::{BTreeMap, HashSet},
    fs,
    path::Path,
};
const WIDTH: usize = 3296;
type Key = (u64, u16);
type Rows = BTreeMap<Key, Vec<u8>>;
fn sha(bytes: &[u8]) -> String {
    format!("{:x}", Sha256::digest(bytes))
}
fn verified(p: &Path, h: &Value) -> Result<Vec<u8>> {
    let b = fs::read(p)?;
    ensure!(
        Some(sha(&b).as_str()) == h.as_str(),
        "bad hash {}",
        p.display()
    );
    Ok(b)
}
fn path(v: &Value) -> Result<&Path> {
    Ok(Path::new(v.as_str().context("missing file")?))
}
fn load(catalog: &Path, source: &str) -> Result<(Rows, String)> {
    let raw = fs::read(catalog)?;
    let m: Value = serde_json::from_slice(&raw)?;
    ensure!(m["schema"] == "square-stream-v1");
    let root = catalog.parent().context("catalog parent")?;
    let mut result = Rows::new();
    let mut ids = HashSet::new();
    for batch in m["batches"]
        .as_array()
        .context("batches")?
        .iter()
        .filter(|v| v["split"] == "train" && v["source"] == source)
    {
        let p = root.join(path(&batch["manifest"])?);
        let manifest: Value = serde_json::from_slice(&verified(&p, &batch["sha256"])?)?;
        let dir = p.parent().context("manifest parent")?;
        let game_dir = dir.parent().context("batch parent")?;
        let history = m["history"]
            .as_array()
            .context("history")?
            .iter()
            .find(|h| h["directory"].as_str().map(|s| root.join(s)).as_deref() == Some(game_dir))
            .context("unpublished game batch")?;
        let receipt: Value = serde_json::from_slice(&verified(
            &game_dir.join("receipt.json"),
            &history["receipt_sha256"],
        )?)?;
        let targets = verified(&game_dir.join("targets.jsonl"), &receipt["target_sha256"])?;
        let mut keys = Vec::new();
        for line in targets
            .split(|&x| x == b'\n')
            .filter(|line| !line.is_empty())
        {
            let v: Value = serde_json::from_slice(line)?;
            if v["packed"] == true && v["split"] == "train" {
                keys.push((
                    (
                        v["seed"].as_u64().context("seed")?,
                        v["ply"].as_u64().context("ply")?.try_into()?,
                    ),
                    serde_json::from_value::<[u8; 32]>(v["identity"].clone())?,
                ));
            }
        }
        let mut keys = keys.into_iter();
        for part in manifest["parts"].as_array().context("parts")? {
            let bytes = verified(&dir.join(path(&part["file"])?), &part["sha256"])?;
            ensure!(bytes.len() == WIDTH * part["rows"].as_u64().context("rows")? as usize);
            for row in bytes.chunks_exact(WIDTH) {
                let ((seed, ply), id) = keys.next().context("missing identity")?;
                ensure!(
                    seed % 10 < 8
                        && row[..8] == seed.to_le_bytes()
                        && row[8..40] == id
                        && ids.insert(id)
                );
                ensure!(result.insert((seed, ply), row.to_vec()).is_none());
            }
        }
        ensure!(keys.next().is_none());
    }
    Ok((result, sha(&raw)))
}
fn write(root: &Path, source: &str, keys: &[Key], rows: &Rows, source_hash: &str) -> Result<()> {
    let dir = root.join(source).join("train");
    fs::create_dir_all(&dir)?;
    let mut parts = vec![];
    for (i, chunk) in keys.chunks(2048).enumerate() {
        let mut bytes = Vec::with_capacity(WIDTH * chunk.len());
        let mut ids = Sha256::new();
        for k in chunk {
            let row = &rows[k];
            bytes.extend(row);
            ids.update(&row[8..40]);
        }
        let file = format!("part-{i:05}.bin");
        fs::write(dir.join(&file), &bytes)?;
        parts.push(json!({"file":file,"rows":chunk.len(),"sha256":sha(&bytes),"identities":format!("{:x}",ids.finalize())}));
    }
    let manifest = json!({"schema":"afterfield-settled-v1","split":"train","row_width":WIDTH,"kwg":crab_arena::factual::GRAPH,
        "physical_seeds":keys.iter().map(|k|k.0).collect::<HashSet<_>>().len(),"rows":keys.len(),"static_rows":if source=="static"{keys.len()}else{0},
        "searched_rows":if source=="d6"{keys.len()}else{0},"factual_rows":0,"source_catalog":source_hash,"parts":parts});
    let bytes = serde_json::to_vec_pretty(&manifest)?;
    fs::write(dir.join("manifest.json"), &bytes)?;
    let catalog = json!({"schema":"square-stream-v1","revision":1,"max_exposures":2,"batches":[{"generation":1,"source":source,
        "split":"train","manifest":"train/manifest.json","sha256":sha(&bytes),"rows":keys.len()}]});
    fs::write(
        dir.parent().unwrap().join("catalog.json"),
        serde_json::to_vec_pretty(&catalog)?,
    )?;
    Ok(())
}
fn exclude_seen(
    dir: &Path,
    raw: &[u8],
    seeds: &HashSet<u64>,
    candidates: &HashSet<[u8; 32]>,
    banned: &mut HashSet<[u8; 32]>,
) -> Result<()> {
    let m: Value = serde_json::from_slice(raw)?;
    ensure!(m["row_width"] == WIDTH && m["schema"] == "afterfield-settled-v1");
    let mut total = 0;
    for part in m["parts"].as_array().context("settled parts")? {
        let bytes = verified(&dir.join(path(&part["file"])?), &part["sha256"])?;
        let count = part["rows"].as_u64().context("rows")? as usize;
        ensure!(bytes.len() == WIDTH * count);
        total += count;
        for row in bytes.chunks_exact(WIDTH) {
            let seed = u64::from_le_bytes(row[..8].try_into()?);
            ensure!(
                !seeds.contains(&seed),
                "previously used physical seed {seed}"
            );
            let id: [u8; 32] = row[8..40].try_into()?;
            if candidates.contains(&id) {
                banned.insert(id);
            }
        }
    }
    ensure!(m["rows"].as_u64() == Some(total as u64));
    Ok(())
}
fn exclude_pair_dev(
    file: &Path,
    seeds: &HashSet<u64>,
    candidates: &HashSet<[u8; 32]>,
    banned: &mut HashSet<[u8; 32]>,
) -> Result<Value> {
    let raw = fs::read(file)?;
    let m: Value = serde_json::from_slice(&raw)?;
    ensure!(m["schema"] == "afterfield-pairs-v1" && m["split"] == "dev");
    let dir = file.parent().context("pair release directory")?;
    let mut heldout_seeds = HashSet::new();
    let mut ids = HashSet::new();
    let mut overlaps = 0;
    for (i, part) in m["parts"]
        .as_array()
        .context("pair parts")?
        .iter()
        .enumerate()
    {
        ensure!(part["file"] == format!("part-{i:04}.bin"));
        let bytes = verified(&dir.join(path(&part["file"])?), &part["sha256"])?;
        let mut cursor = bytes.as_slice();
        for _ in 0..part["roots"].as_u64().context("pair roots")? {
            let header = cursor.get(..41).context("truncated pair header")?;
            let seed = u64::from_le_bytes(header[..8].try_into()?);
            let id: [u8; 32] = header[8..40].try_into()?;
            let n = usize::from(header[40]);
            ensure!((2..=16).contains(&n) && ids.insert(id));
            ensure!(
                !seeds.contains(&seed),
                "held-out pair field physical seed {seed}"
            );
            heldout_seeds.insert(seed);
            if candidates.contains(&id) {
                banned.insert(id);
                overlaps += 1;
            }
            cursor = cursor.get(41 + n * 12..).context("truncated pair field")?;
        }
        ensure!(cursor.is_empty());
    }
    ensure!(m["roots"] == ids.len() && m["physical_seeds"] == heldout_seeds.len());
    Ok(
        json!({"manifest_sha256":sha(&raw),"roots":ids.len(),"physical_seeds":heldout_seeds.len(),"excluded_identities":overlaps}),
    )
}

fn main() -> Result<()> {
    let args = std::env::args().skip(1).collect::<Vec<_>>();
    let [d6, statics, old, n, out, prior @ ..] = args.as_slice() else {
        anyhow::bail!(
            "square-stream-match D6_CATALOG STATIC_CATALOG OLD_OUTCOME_CORPUS ROWS NEW_DIR [EARLIER_MATCHED_DIR | PAIR_DEV_MANIFEST ...]"
        )
    };
    let n: usize = n.parse()?;
    let out = Path::new(out);
    ensure!(n > 0 && !out.exists());
    let (a, ah) = load(Path::new(d6), "d6")?;
    let (b, bh) = load(Path::new(statics), "static")?;
    let mut keys: Vec<_> = a.keys().filter(|k| b.contains_key(k)).copied().collect();
    ensure!(
        keys.len() >= n,
        "only {} common eligible (seed, ply) keys for {n} rows",
        keys.len()
    );
    let mut banned = HashSet::<[u8; 32]>::new();
    let candidate_ids: HashSet<[u8; 32]> = keys
        .iter()
        .flat_map(|k| [&a[k], &b[k]])
        .map(|r| r[8..40].try_into().unwrap())
        .collect();
    let seeds: HashSet<_> = keys.iter().map(|k| k.0).collect();
    let mut previous = Vec::new();
    let mut pair_dev = Vec::new();
    for stage in prior {
        if Path::new(stage).is_file() {
            pair_dev.push(exclude_pair_dev(
                Path::new(stage),
                &seeds,
                &candidate_ids,
                &mut banned,
            )?);
            continue;
        }
        for source in ["d6", "static"] {
            let dir = Path::new(stage).join(source);
            let raw = fs::read(dir.join("catalog.json"))?;
            let catalog: Value = serde_json::from_slice(&raw)?;
            ensure!(catalog["schema"] == "square-stream-v1");
            let batches = catalog["batches"]
                .as_array()
                .context("earlier matched batches")?;
            ensure!(batches.len() == 1);
            let batch = &batches[0];
            ensure!(batch["source"] == source && batch["split"] == "train");
            let file = dir.join(path(&batch["manifest"])?);
            let raw_manifest = verified(&file, &batch["sha256"])?;
            exclude_seen(
                file.parent().context("manifest directory")?,
                &raw_manifest,
                &seeds,
                &candidate_ids,
                &mut banned,
            )?;
            previous.push(json!({"source":source,"catalog_sha256":sha(&raw)}));
        }
    }
    let mut old_hashes = vec![];
    for split in ["dev", "train"] {
        let dir = Path::new(old).join(split);
        let raw = fs::read(dir.join("manifest.json"))?;
        exclude_seen(&dir, &raw, &seeds, &candidate_ids, &mut banned)?;
        old_hashes.push(sha(&raw));
    }
    keys.retain(|k| {
        [&a[k], &b[k]]
            .iter()
            .all(|r| !banned.contains(<&[u8; 32]>::try_from(&r[8..40]).unwrap()))
    });
    ensure!(keys.len() >= n, "too few pairs after lineage exclusion");
    keys.sort_by_cached_key(|(seed, ply)| {
        let mut h = Sha256::new();
        h.update(b"crab-gen1-matched-ply-v1");
        h.update(seed.to_le_bytes());
        h.update(ply.to_le_bytes());
        let v: [u8; 32] = h.finalize().into();
        v
    });
    keys.truncate(n);
    let tmp = tempfile::tempdir_in(out.parent().context("output parent")?)?;
    write(tmp.path(), "d6", &keys, &a, &ah)?;
    write(tmp.path(), "static", &keys, &b, &bh)?;
    let receipt = json!({"schema":"square-stream-matched-v1","outcome_target":"factual_spread","rows":n,"d6_catalog":ah,"static_catalog":bh,"old_corpora":old_hashes,
        "earlier_matched_catalogs":previous,"heldout_pair_fields":pair_dev,"excluded_old_identities":banned.len(),"selection":"SHA256(crab-gen1-matched-ply-v1, LE u64 seed, LE u16 ply)","keys":keys});
    fs::write(
        tmp.path().join("receipt.json"),
        serde_json::to_vec(&receipt)?,
    )?;
    fs::rename(tmp.path(), out)?;
    println!("published {n} matched positions per arm");
    Ok(())
}
