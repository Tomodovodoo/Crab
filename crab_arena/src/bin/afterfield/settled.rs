//! Pack completed games for streaming full-square training. New static self-play
//! contributes outcomes only. A mixed-cap future action must itself be eligible
//! before its placements can supervise a spatial head.
use super::*;
use crab_core::warm;
use std::collections::HashMap;

pub(super) const TRAIL: usize = 16;
pub(super) const SIZE: usize = 8 + 32 + Observation::PACKED + 12 + TRAIL;
const SHARD: usize = 2048;
type Next = HashMap<(u64, u8, u16), Action>;

fn footprint(actions: &Next, r: &factual::Record) -> [u8; TRAIL] {
    let mut next = [0; TRAIL];
    if !r.eligible {
        return next;
    }
    for k in 0..2 {
        if let Some(a) = actions.get(&(r.seed, r.leg, r.ply + k as u16 + 1)) {
            next[k * 8] = 1;
            if let Action::Place(slots) = a {
                for (j, &slot) in slots.iter().take_while(|&&s| s != 0).enumerate() {
                    next[k * 8 + j + 1] = (slot >> 6) as u8;
                }
            }
        }
    }
    next
}

pub(super) use crab_arena::stream_siblings::observation;

pub(super) struct Shards<'a> {
    dir: &'a Path,
    next: Vec<(factual::Record, [u8; TRAIL], [u8; 32])>,
    parts: Vec<serde_json::Value>,
    rows: usize,
    seeds: HashSet<u64>,
}
impl<'a> Shards<'a> {
    pub(super) fn new(dir: &'a Path) -> Result<Self> {
        fs::create_dir_all(dir)?;
        Ok(Self {
            dir,
            next: Vec::with_capacity(SHARD),
            parts: vec![],
            rows: 0,
            seeds: HashSet::new(),
        })
    }
    pub(super) fn push(
        &mut self,
        r: factual::Record,
        mask: [u8; TRAIL],
        id: [u8; 32],
        lex: &Kwg,
        klv: &Klv,
    ) -> Result<()> {
        self.seeds.insert(r.seed);
        self.next.push((r, mask, id));
        if self.next.len() == SHARD {
            self.flush(lex, klv)?;
        }
        Ok(())
    }
    fn flush(&mut self, lex: &Kwg, klv: &Klv) -> Result<()> {
        if self.next.is_empty() {
            return Ok(());
        }
        use sha2::{Digest, Sha256};
        let name = format!("part-{:05}.bin", self.parts.len());
        let path = self.dir.join(&name);
        let receipt = path.with_extension("json");
        let mut keyed = Sha256::new();
        for (_, _, id) in &self.next {
            keyed.update(id);
        }
        let identities = format!("{:x}", keyed.finalize());
        if receipt.exists() {
            let part: serde_json::Value = serde_json::from_slice(&fs::read(&receipt)?)?;
            ensure!(
                part["identities"] == identities
                    && part["rows"] == self.next.len()
                    && part["sha256"] == factual::digest(&path)?
            );
            self.rows += self.next.len();
            self.next.clear();
            self.parts.push(part);
            return Ok(());
        }
        let encoded = self
            .next
            .par_iter()
            .map(|(r, next, id)| -> Result<Vec<u8>> {
                let (obs, anchor, margin) = observation(lex, klv, &r.input, r.played, r.score)?;
                let mut bytes = Vec::with_capacity(SIZE);
                bytes.extend(r.seed.to_le_bytes());
                bytes.extend(id);
                obs.pack(&mut bytes);
                for v in [anchor, margin as f32, f32::from(r.spread)] {
                    bytes.extend(v.to_le_bytes());
                }
                bytes.extend(next);
                ensure!(bytes.len() == SIZE);
                Ok(bytes)
            })
            .collect::<Result<Vec<_>>>()?;
        let mut file = tempfile::NamedTempFile::new_in(self.dir)?;
        {
            let mut out = BufWriter::new(file.as_file_mut());
            for bytes in &encoded {
                out.write_all(bytes)?;
            }
            out.flush()?;
        }
        let digest = factual::digest(file.path())?;
        if path.exists() {
            ensure!(factual::digest(&path)? == digest);
        } else {
            file.persist_noclobber(&path)?;
        }
        let part =
            json!({"file":name,"rows":encoded.len(),"identities":identities,"sha256":digest});
        let mut tmp = tempfile::NamedTempFile::new_in(self.dir)?;
        tmp.write_all(&serde_json::to_vec(&part)?)?;
        tmp.persist_noclobber(receipt)?;
        self.parts.push(part);
        self.rows += encoded.len();
        self.next.clear();
        Ok(())
    }
    pub(super) fn finish(
        mut self,
        lex: &Kwg,
        klv: &Klv,
        split: &str,
        source: &str,
        warm_source: &str,
        counts: [usize; 3],
    ) -> Result<()> {
        self.flush(lex, klv)?;
        let mut manifest = json!({"schema":"afterfield-settled-v1","split":split,"kwg":factual::GRAPH,"factual":source,"static":warm_source,"rows":self.rows,"physical_seeds":self.seeds.len(),"factual_rows":counts[0],"static_rows":counts[1],"row_width":SIZE,"parts":self.parts});
        if counts[2] > 0 {
            manifest["static"] = serde_json::Value::Null;
            manifest["searched"] = json!(warm_source);
            manifest["searched_rows"] = json!(counts[2]);
        }
        let path = self.dir.join("manifest.json");
        if path.exists() {
            ensure!(serde_json::from_slice::<serde_json::Value>(&fs::read(path)?)? == manifest);
        } else {
            let mut tmp = tempfile::NamedTempFile::new_in(self.dir)?;
            tmp.write_all(&serde_json::to_vec_pretty(&manifest)?)?;
            tmp.persist_noclobber(path)?;
        }
        Ok(())
    }
}

pub(super) fn build(
    kwg: &Path,
    leaves: &Path,
    factual_dir: &Path,
    games: Option<&Path>,
    out: &Path,
) -> Result<()> {
    ensure!(factual::digest(kwg)? == factual::GRAPH);
    let source = factual::digest(&factual_dir.join("manifest.json"))?;
    let mut manifest = serde_json::Value::Null;
    let mut warm_hash = String::from("profile: historical factual sample only");
    let mut searched = false;
    if let Some(games) = games {
        manifest = serde_json::from_slice(&fs::read(games.join("manifest.json"))?)?;
        searched = manifest["schema"] == "afterfield-d6-trajectories-v1"
            && manifest["config"]["policy"] == "native D6 fixed-work value trajectories";
        ensure!(
            (searched
                || (manifest["schema"] == "CRABWRM1"
                    && manifest["config"]["policy"] == "Crab static_choice NWL23 KLV2"))
                && manifest["kwg_sha256"] == factual::GRAPH
                && manifest["config"]["klv_sha256"] == factual::digest(leaves)?
        );
        warm_hash = factual::digest(&games.join("manifest.json"))?;
    }
    ensure!(
        factual::digest(leaves)?
            == "8ff8db0d2eacf3482041e6dd51957bdc0ccc777184f91ea29d868c253c45fa03"
    );
    let lex = Kwg::from_bytes(&fs::read(kwg)?).map_err(anyhow::Error::msg)?;
    let klv = Klv::from_bytes(&fs::read(leaves)?).map_err(anyhow::Error::msg)?;
    fs::create_dir_all(out)?;
    let mut registration = json!({"schema":"afterfield-settled-v1","factual":source,"static":warm_hash,"graph":factual::GRAPH});
    if searched {
        registration["static"] = serde_json::Value::Null;
        registration["searched"] = json!(warm_hash);
    }
    let protocol = out.join("protocol.json");
    if protocol.exists() {
        ensure!(serde_json::from_slice::<serde_json::Value>(&fs::read(protocol)?)? == registration);
    } else {
        ensure!(fs::read_dir(out)?.next().is_none());
        let mut tmp = tempfile::NamedTempFile::new_in(out)?;
        tmp.write_all(&serde_json::to_vec(&registration)?)?;
        tmp.persist_noclobber(protocol)?;
    }
    let mut protected = HashSet::new();
    let mut seen = HashSet::new();
    let mut historical = HashSet::new();
    for split in ["dev", "train"] {
        let mut actions = Next::new();
        factual::read(factual_dir, split, |r| {
            historical.insert(r.seed);
            if split == "dev" {
                protected.insert(r.input.identity());
            }
            if r.eligible {
                actions.insert((r.seed, r.leg, r.ply), r.played);
            }
            Ok(())
        })?;
        let directory = out.join(split);
        let mut writer = Shards::new(&directory)?;
        let mut counts = [0usize; 3];
        factual::read(factual_dir, split, |r| {
            if games.is_none() && counts[0] >= (if split == "dev" { 1024 } else { 8192 }) {
                return Ok(());
            }
            if r.input.bag < 8 || r.input.scoreless >= 5 {
                return Ok(());
            }
            // Fix a deterministic held-out terminal panel, protecting the entire
            // historical development partition from train duplicates regardless.
            let id = r.input.identity();
            if split == "dev" && id[0] >= 32 {
                return Ok(());
            }
            if split == "train" && protected.contains(&id) {
                return Ok(());
            }
            ensure!(seen.insert(id), "duplicate factual position");
            let next = footprint(&actions, &r);
            writer.push(r, next, id, &lex, &klv)?;
            counts[0] += 1;
            Ok(())
        })?;
        if let Some(games) = games.filter(|_| split == "train" || searched) {
            let partition = if split == "train" { 0 } else { 1 };
            for item in manifest["shards"].as_array().context("static shards")? {
                let path = games.join(item["file"].as_str().context("static shard name")?);
                ensure!(factual::digest(&path)? == item["sha256"]);
                for row in warm::read_observers(&path)?
                    .into_iter()
                    .filter(|r| r.to_move && r.split == partition && r.bag >= 8 && r.scoreless < 5)
                {
                    ensure!(
                        (if partition == 0 {
                            row.seed % 10 < 8
                        } else {
                            row.seed % 10 == 8
                        }) && !historical.contains(&row.seed),
                        "trajectory split mismatch or seed intersects historical data"
                    );
                    let r = factual::decode(&factual::encode(&row, 0)?)?;
                    let id = r.input.identity();
                    if protected.contains(&id) || !seen.insert(id) {
                        continue;
                    }
                    if partition == 1 {
                        protected.insert(id);
                    }
                    writer.push(r, [0; TRAIL], id, &lex, &klv)?;
                    counts[if searched { 2 } else { 1 }] += 1;
                }
            }
        }
        writer.finish(&lex, &klv, split, &source, &warm_hash, counts)?;
    }
    Ok(())
}

/// One unseen completed static game position per deal. Exclude identities
/// in either partition of the production corpus before freezing the panel.
pub(super) fn static_dev(
    kwg: &Path,
    leaves: &Path,
    games: &Path,
    production: &Path,
    out: &Path,
    limit: usize,
) -> Result<()> {
    use sha2::{Digest, Sha256};
    ensure!(limit > 0 && factual::digest(kwg)? == factual::GRAPH);
    let src = games.join("manifest.json");
    let m: serde_json::Value = serde_json::from_slice(&fs::read(&src)?)?;
    ensure!(
        m["kwg_sha256"] == factual::GRAPH
            && m["config"]["policy"] == "Crab static_choice NWL23 KLV2"
            && m["config"]["klv_sha256"] == factual::digest(leaves)?
    );
    let mut chosen = BTreeMap::new();
    for p in m["shards"].as_array().context("static games")? {
        let path = games.join(p["file"].as_str().context("missing game file")?);
        ensure!(p["sha256"] == factual::digest(&path)?);
        for row in warm::read_observers(&path)?
            .into_iter()
            .filter(|r| r.to_move && r.split == 1 && r.bag >= 8 && r.scoreless < 5)
        {
            ensure!(row.seed % 10 == 8);
            let r = factual::decode(&factual::encode(&row, 0)?)?;
            let id = r.input.identity();
            let key: [u8; 32] = Sha256::digest(
                [
                    b"afterfield/static-dev".as_slice(),
                    &r.seed.to_le_bytes(),
                    &id,
                ]
                .concat(),
            )
            .into();
            let slot = chosen.entry(r.seed).or_insert_with(|| None);
            if slot.as_ref().is_none_or(|(old, _, _)| key < *old) {
                *slot = Some((key, id, r));
            }
        }
    }
    let mut remaining = chosen
        .values()
        .flatten()
        .map(|(_, id, _)| *id)
        .collect::<HashSet<_>>();
    for split in ["train", "dev"] {
        let dir = production.join(split);
        let p: serde_json::Value = serde_json::from_slice(&fs::read(dir.join("manifest.json"))?)?;
        ensure!(p["split"] == split && p["row_width"] == SIZE);
        for item in p["parts"].as_array().context("outcome parts")? {
            let path = dir.join(item["file"].as_str().context("missing outcome file")?);
            let bytes = fs::read(path)?;
            ensure!(
                format!("{:x}", Sha256::digest(&bytes)) == item["sha256"]
                    && bytes.len() % SIZE == 0
            );
            for row in bytes.chunks_exact(SIZE) {
                let id: &[u8; 32] = (&row[8..40]).try_into()?;
                remaining.remove(id);
            }
        }
    }
    let mut ordered = chosen.into_values().flatten().collect::<Vec<_>>();
    ordered.sort_by_key(|r| r.0);
    let lex = Kwg::from_bytes(&fs::read(kwg)?).map_err(anyhow::Error::msg)?;
    let klv = Klv::from_bytes(&fs::read(leaves)?).map_err(anyhow::Error::msg)?;
    let dir = out.join("dev");
    let mut writer = Shards::new(&dir)?;
    let mut count = 0;
    for (_, id, r) in ordered {
        if remaining.remove(&id) {
            writer.push(r, [0; TRAIL], id, &lex, &klv)?;
            count += 1;
            if count == limit {
                break;
            }
        }
    }
    ensure!(count == limit);
    writer.finish(
        &lex,
        &klv,
        "dev",
        &factual::digest(&production.join("train/manifest.json"))?,
        &factual::digest(&src)?,
        [0, count, 0],
    )
}
