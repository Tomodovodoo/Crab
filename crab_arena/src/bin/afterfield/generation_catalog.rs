use super::*;
use std::fs::{File, OpenOptions};

pub(super) fn lock(root: &Path) -> Result<File> {
    let f = OpenOptions::new()
        .create(true)
        .write(true)
        .truncate(false)
        .open(root.join("producer.lock"))?;
    f.try_lock().context("another producer owns this catalog")?;
    Ok(f)
}

#[derive(Serialize, Deserialize)]
struct Entry {
    generation: u32,
    source: String,
    split: String,
    manifest: String,
    sha256: String,
    rows: usize,
}
#[derive(Serialize, Deserialize)]
struct Published {
    directory: String,
    first_seed: u64,
    games: usize,
    config: String,
    receipt_sha256: String,
}
#[derive(Serialize, Deserialize)]
pub(super) struct Catalog {
    schema: String,
    revision: u64,
    max_exposures: u8,
    batches: Vec<Entry>,
    retired: Vec<Entry>,
    history: Vec<Published>,
}

fn hash(path: &Path, expected: &Value) -> Result<()> {
    ensure!(
        expected.as_str() == Some(factual::digest(path)?.as_str()),
        "{} digest mismatch",
        path.display()
    );
    Ok(())
}
pub(super) fn read_ids(dir: &Path, info: &Value, ids: &mut HashSet<[u8; 32]>) -> Result<()> {
    let file = dir.join("ids.bin");
    hash(&file, &info["ids_sha256"])?;
    let bytes = fs::read(file)?;
    ensure!(Some((bytes.len() / 32) as u64) == info["rows"].as_u64() && bytes.len() % 32 == 0);
    for id in bytes.chunks_exact(32) {
        ensure!(ids.insert(id.try_into()?), "repeated factual identity");
    }
    Ok(())
}
impl Catalog {
    pub(super) fn load(root: &Path) -> Result<Self> {
        let file = root.join("catalog.json");
        if !file.exists() {
            return Ok(Self {
                schema: "square-stream-v1".into(),
                revision: 0,
                max_exposures: 2,
                batches: vec![],
                retired: vec![],
                history: vec![],
            });
        }
        let c: Self = serde_json::from_slice(&fs::read(file)?)?;
        ensure!(
            c.schema == "square-stream-v1"
                && c.max_exposures == 2
                && c.history.len() as u64 == c.revision
        );
        Ok(c)
    }
    pub(super) fn ids(&self, root: &Path) -> Result<HashSet<[u8; 32]>> {
        let mut seen = HashSet::new();
        for p in &self.history {
            let d = root.join(&p.directory);
            let receipt = d.join("receipt.json");
            ensure!(factual::digest(&receipt)? == p.receipt_sha256);
            read_ids(&d, &serde_json::from_slice(&fs::read(receipt)?)?, &mut seen)?;
        }
        Ok(seen)
    }
    pub(super) fn has(&self, name: &str, cfg: &str) -> Result<bool> {
        if let Some(p) = self.history.iter().find(|p| p.directory == name) {
            ensure!(p.config == cfg, "published batch configuration differs");
            return Ok(true);
        }
        Ok(false)
    }
    pub(super) fn check_seeds(&self, first: u64, n: usize) -> Result<()> {
        ensure!(self.history.iter().all(|p|first+n as u64<=p.first_seed || first>=p.first_seed+p.games as u64),"physical seed range overlaps an earlier batch");
        Ok(())
    }
    pub(super) fn publish(
        &mut self,
        root: &Path,
        name: &str,
        info: &Value,
        cap: usize,
    ) -> Result<()> {
        let dir = root.join(name);
        for (file, key) in [
            ("games.crabwarm", "game_sha256"),
            ("proofs.jsonl", "proof_sha256"),
            ("targets.jsonl", "target_sha256"),
        ] {
            hash(&dir.join(file), &info[key])?;
        }
        let generation = info["generation"]
            .as_u64()
            .context("generation")?
            .try_into()?;
        ensure!(
            self.batches.iter().all(|b| b.generation <= generation),
            "out-of-order generation"
        );
        for part in info["parts"].as_array().context("part list")? {
            let split = part["split"].as_str().context("split")?;
            let d = dir.join(split);
            let file = d.join("manifest.json");
            hash(&file, &part["manifest_sha256"])?;
            hash(&d.join("siblings.jsonl"), &part["sibling_meta"])?;
            hash(&d.join("siblings.bin"), &part["sibling_obs"])?;
            if let Some(prefix) = part.get("prefix_tape") {
                hash(&d.join(prefix_tape::FILE), &prefix["sha256"])?;
            }
            let manifest: Value = serde_json::from_slice(&fs::read(file)?)?;
            ensure!(manifest["split"] == split && manifest["rows"] == part["rows"]);
            for b in manifest["parts"].as_array().context("settled parts")? {
                hash(&d.join(b["file"].as_str().context("file")?), &b["sha256"])?;
            }
            let rows = part["rows"].as_u64().context("rows")?.try_into()?;
            if split == "test" || rows == 0 {
                continue;
            }
            ensure!(split == "train" || split == "dev");
            self.batches.push(Entry {
                generation,
                source: info["source"].as_str().context("source")?.into(),
                split: split.into(),
                manifest: format!("{name}/{split}/manifest.json"),
                sha256: part["manifest_sha256"].as_str().context("sha")?.into(),
                rows,
            });
        }
        let mut train_rows = self
            .batches
            .iter()
            .filter(|b| b.split == "train")
            .map(|b| b.rows)
            .sum::<usize>();
        while train_rows > cap {
            let (i, b) = self
                .batches
                .iter()
                .enumerate()
                .filter(|(_, b)| b.split == "train")
                .min_by_key(|(_, b)| (b.source != "static", b.generation))
                .context("empty window")?;
            ensure!(
                b.rows < train_rows,
                "window smaller than one immutable batch"
            );
            train_rows -= b.rows;
            self.retired.push(self.batches.remove(i));
        }
        self.history.push(Published {
            directory: name.into(),
            first_seed: info["first_seed"].as_u64().context("seed")?,
            games: info["games"].as_u64().context("games")?.try_into()?,
            config: info["config"].as_str().context("config")?.into(),
            receipt_sha256: factual::digest(&dir.join("receipt.json"))?,
        });
        self.revision += 1;
        let mut tmp = tempfile::NamedTempFile::new_in(root)?;
        tmp.write_all(&serde_json::to_vec_pretty(self)?)?;
        tmp.as_file().sync_all()?;
        tmp.persist(root.join("catalog.json"))?;
        Ok(())
    }
}
