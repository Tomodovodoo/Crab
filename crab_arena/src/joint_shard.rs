//! Mapped reader for immutable, manifest-committed little-endian JointLeaf v1 shards.
use anyhow::{Context, Result, ensure};
use crab_core::player::cutoff::joint::JointLeaf;
use memmap2::Mmap;
use serde_json::Value;
use sha2::{Digest, Sha256};
use std::{
    fs::{self, File},
    path::Path,
};
#[path = "joint_prefetch.rs"]
mod ordered;
pub use ordered::prefetch;

pub struct Shard {
    rows: Mmap,
    scores: Mmap,
    index: Mmap,
    manifest_digest: String,
    partition: String,
}
#[derive(Clone, Copy, Debug)]
pub struct Identity {
    pub seed: u64,
    pub deal: u64,
    pub ply: u16,
    pub rank: u16,
    pub leg: u8,
    pub seat: u8,
    pub source: u32,
    pub ordinal: u32,
}
#[derive(Clone, Copy)]
pub struct Example {
    pub leaf: JointLeaf,
    pub scores: [i32; 2],
    pub id: Identity,
}
impl Shard {
    pub fn open(dir: &Path, name: &str) -> Result<Self> {
        ensure!(
            cfg!(target_endian = "little"),
            "joint ABI requires little endian"
        );
        let raw = fs::read(dir.join("manifest.json"))?;
        let m: Value = serde_json::from_slice(&raw)?;
        ensure!(m["schema"] == "joint-teacher-v1" && m["abi"] == "d5ae320");
        let count = usize::try_from(m[name]["rows"].as_u64().context("partition missing")?)?;
        let open = |ext: &str, stride: usize| -> Result<Mmap> {
            let f = File::open(dir.join(format!("{name}.{ext}")))?;
            ensure!(
                usize::try_from(f.metadata()?.len())?
                    == count.checked_mul(stride).context("length overflow")?
            );
            // Writers publish by directory rename and never mutate a published shard.
            let map = unsafe { Mmap::map(&f)? };
            ensure!(
                format!("{:x}", Sha256::digest(&map[..]))
                    == m[name]["sha256"][ext].as_str().context("digest missing")?,
                "invalid {ext} digest"
            );
            Ok(map)
        };
        let s = Self {
            rows: open("rows", 328)?,
            scores: open("scores", 8)?,
            index: open("index", 32)?,
            manifest_digest: format!("{:x}", Sha256::digest(raw)),
            partition: name.to_owned(),
        };
        ensure!((s.rows.as_ptr() as usize) % align_of::<JointLeaf>() == 0);
        ensure!(
            s.index.chunks_exact(32).all(|r| r[22] == 1 && r[23] == 3),
            "unsupported target kind or mask"
        );
        Ok(s)
    }
    pub fn rows(&self) -> &[JointLeaf] {
        // repr(C), size/alignment checked, all field bit patterns valid.
        unsafe { std::slice::from_raw_parts(self.rows.as_ptr().cast(), self.rows.len() / 328) }
    }
    pub fn get(&self, i: usize) -> Example {
        let idx = &self.index[32 * i..32 * (i + 1)];
        let id = Identity {
            seed: u64::from_le_bytes(idx[0..8].try_into().unwrap()),
            deal: u64::from_le_bytes(idx[8..16].try_into().unwrap()),
            ply: u16::from_le_bytes(idx[16..18].try_into().unwrap()),
            rank: u16::from_le_bytes(idx[18..20].try_into().unwrap()),
            leg: idx[20],
            seat: idx[21],
            source: u32::from_le_bytes(idx[24..28].try_into().unwrap()),
            ordinal: u32::from_le_bytes(idx[28..32].try_into().unwrap()),
        };
        let scores = std::array::from_fn(|seat| {
            let j = i * 8 + seat * 4;
            i32::from_le_bytes(self.scores[j..j + 4].try_into().unwrap())
        });
        Example {
            leaf: self.rows()[i],
            scores,
            id,
        }
    }
}

/// Independent terminal draws from the uniform hidden-refill teacher. Each
/// target belongs to the same row index in the authenticated parent partition.
pub struct UniformSettlements(Mmap);
impl UniformSettlements {
    pub fn open(dir: &Path, parent: &Shard) -> Result<Self> {
        let m: Value = serde_json::from_slice(&fs::read(dir.join("manifest.json"))?)?;
        ensure!(
            m["kind"] == "uniform-refill-conditional-settlement"
                && m["samples_per_row"] == 4
                && m["source_manifest_sha256"] == parent.manifest_digest
        );
        let name = &parent.partition;
        let f = File::open(dir.join(format!("{name}.uniform4")))?;
        ensure!(f.metadata()?.len() == u64::try_from(parent.rows().len())? * 32);
        // Same immutable publication contract as the parent.
        let map = unsafe { Mmap::map(&f)? };
        ensure!(format!("{:x}", Sha256::digest(&map[..])) == m[name]["sha256"]);
        Ok(Self(map))
    }
    pub fn get(&self, i: usize) -> [[i32; 2]; 4] {
        let bytes = &self.0[32 * i..32 * (i + 1)];
        std::array::from_fn(|k| {
            std::array::from_fn(|s| {
                let j = 8 * k + 4 * s;
                i32::from_le_bytes(bytes[j..j + 4].try_into().unwrap())
            })
        })
    }
}
