use super::{data::*, *};
use crab_inference::lane::greedy_leaf::Target;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::{
    collections::{HashMap, HashSet},
    io::{Cursor, Read, Seek, SeekFrom},
    path::PathBuf,
};

#[derive(Clone, Serialize, Deserialize)]
pub(super) struct Entry {
    pub game: u64,
    pub bag: u8,
    pub identity: String,
    pub path: PathBuf,
    pub source: String,
}
#[derive(Serialize, Deserialize)]
pub(super) struct Index {
    pub split: String,
    pub source: String,
    pub entries: Vec<Entry>,
}
fn save_packed(path: &Path, f: &PackedField) -> Result<()> {
    let mut buf = Vec::new();
    buf.extend(b"CRABLF02");
    buf.extend((f.width as u32).to_le_bytes());
    buf.extend((f.groups.len() as u32).to_le_bytes());
    for g in &f.groups {
        for s in g {
            s.leaf.write_packed(&mut buf)?;
            let t = &s.target;
            buf.extend(t.terminal_spread.to_le_bytes());
            buf.extend([t.root_sign as u8, s.flags]);
            buf.extend(t.native_mp.to_le_bytes());
            buf.extend(s.fixed_spread.to_le_bytes());
        }
    }
    let digest = Sha256::digest(&buf);
    buf.extend(digest);
    let tmp = path.with_extension(format!("{}.tmp", std::process::id()));
    fs::File::create_new(&tmp)?.write_all(&buf)?;
    fs::rename(tmp, path)?;
    Ok(())
}
pub(super) fn load_packed(e: &Entry) -> Result<PackedField> {
    let raw = fs::read(&e.path)?;
    ensure!(raw.len() >= 48 && &raw[..8] == b"CRABLF02");
    let data = &raw[..raw.len() - 32];
    ensure!(
        Sha256::digest(data)[..] == raw[raw.len() - 32..],
        "corrupt packed field"
    );
    let width = u32::from_le_bytes(raw[8..12].try_into()?) as usize;
    let n = u32::from_le_bytes(raw[12..16].try_into()?) as usize;
    ensure!((8..=12).contains(&width) && matches!(n, 64 | 256));
    let mut r = Cursor::new(&data[16..]);
    let mut groups = Vec::with_capacity(n);
    for _ in 0..n {
        let mut group = Vec::with_capacity(width);
        for _ in 0..width {
            let leaf = Leaf::read_packed(&mut r)?;
            let mut b = [0; 12];
            r.read_exact(&mut b)?;
            let flags = b[3];
            let native_mp = f32::from_le_bytes(b[4..8].try_into()?);
            let target = Target {
                terminal_spread: i16::from_le_bytes(b[..2].try_into()?),
                root_sign: b[2] as i8,
                exposed: flags & 16 == 0,
                learnable: flags & 3 == 0,
                native_mp,
            };
            group.push(Sample {
                leaf,
                target,
                flags,
                fixed_spread: f32::from_le_bytes(b[8..12].try_into()?),
            });
        }
        groups.push(group);
    }
    ensure!(r.position() as usize == data.len() - 16);
    Ok(PackedField { width, groups })
}

pub(super) fn prepare(
    k: &Path,
    source: &Path,
    cache: &Path,
    split: &str,
    out: &Path,
) -> Result<Index> {
    prepare_at(k, source, source.parent().unwrap(), cache, split, out)
}
pub(super) fn prepare_at(
    k: &Path,
    source: &Path,
    base: &Path,
    cache: &Path,
    split: &str,
    out: &Path,
) -> Result<Index> {
    ensure!(factual::digest(k)? == factual::GRAPH);
    let lex = gpu(Kwg::from_bytes(&fs::read(k)?))?;
    let digest = factual::digest(source)?;
    let v: Value = jsonfile(source)?;
    let mut batches = Vec::new();
    if v["schema"] == "greedy-leaf-feed-v1" {
        let judge_policy = base.parent().unwrap().join("policy.json");
        let train_policy = base.parent().unwrap().join("training-policy.json");
        let policy = if train_policy.exists() {
            let p: Value = jsonfile(&train_policy)?;
            ensure!(p["judge_policy_sha256"] == factual::digest(&judge_policy)?);
            train_policy
        } else {
            judge_policy
        };
        ensure!(
            split == "train"
                && v["split"] == "train"
                && v["policy_sha256"] == factual::digest(&policy)?
        );
        for item in v["batches"]
            .as_array()
            .ok_or_else(|| anyhow::anyhow!("missing batch catalogs"))?
        {
            let p = base.join(item["path"].as_str().unwrap_or(""));
            ensure!(item["sha256"] == factual::digest(&p)?);
            batches.push(p);
        }
    } else {
        batches.push(source.to_owned());
    }
    let train = matches!(split, "pilot" | "train");
    ensure!(
        train || judge_quota(split).is_some(),
        "unknown catalog split {split}"
    );
    let folder = cache.join("packed-v2").join(split);
    fs::create_dir_all(&folder)?;
    let mut entries = Vec::new();
    let mut seen = HashSet::new();
    let mut seen_games = HashSet::new();
    for batch in batches {
        let c = read_catalog(&batch, split)?;
        let first = entries.len();
        let ids: HashMap<_, _> = c.selected.iter().map(|(g, i, h)| ((*g, *i), h)).collect();
        ensure!(!train || !ids.is_empty());
        for s in &c.shards {
            ensure!(
                seen_games.insert(s.game),
                "game duplicated across batch catalogs"
            );
            let (dir, fields) = field_dir(base, &c, s, if train { "train" } else { "selection" })?;
            let mut r = BufReader::new(fs::File::open(dir.join("cells.bin"))?);
            for (i, f) in fields.iter().enumerate() {
                let identity = format_digest(&f.identity);
                if train {
                    let Some(key) = ids.get(&(s.game, i)) else {
                        continue;
                    };
                    ensure!(**key == identity);
                }
                ensure!(seen.insert(identity.clone()), "duplicate physical root");
                let path = folder.join(format!("{}-{}.bin", s.sha256, identity));
                if !path.exists() {
                    r.seek(SeekFrom::Start(f.offset as u64))?;
                    save_packed(&path, &read_field(&mut r, f, &lex, train)?)?;
                }
                entries.push(Entry {
                    game: s.game,
                    bag: f.bag,
                    identity,
                    path,
                    source: s.sha256.clone(),
                });
            }
        }
        if train {
            let order: HashMap<_, _> = c
                .selected
                .iter()
                .enumerate()
                .map(|(i, (_, _, id))| (id.as_str(), i))
                .collect();
            ensure!(order.len() == c.selected.len() && entries.len() - first == order.len());
            entries[first..].sort_by_key(|e| order[e.identity.as_str()]);
        }
    }
    if v["schema"] == "greedy-leaf-feed-v1" {
        ensure!(v["roots"] == entries.len());
    }
    ensure!(!entries.is_empty());
    let index = Index {
        source: digest,
        split: split.to_owned(),
        entries,
    };
    let bytes = serde_json::to_vec(&index)?;
    if out.exists() {
        ensure!(fs::read(out)? == bytes, "different source already indexed");
    } else {
        let tmp = out.with_extension(format!("{}.tmp", std::process::id()));
        fs::File::create_new(&tmp)?.write_all(&bytes)?;
        fs::rename(tmp, out)?;
    }
    Ok(index)
}
