use super::{data::*, *};
use crab_arena::factual;
use crab_core::player::cutoff::joint::JointLeaf;
use crab_inference::lane::RootAfterboard;
use memmap2::Mmap;
use serde_json::Value;
use std::{
    collections::HashMap,
    fs::File,
    io::{BufWriter, Write},
};

pub const NAMES: [&str; 6] = ["factual", "mixed", "d3", "d5", "finalists", "historical"];
pub const QUOTA: [usize; 6] = [40, 40, 12, 12, 8, 4]; // groups for the two paired sources
const LEDGER: &str = "92a9844a30a42fb38b0cc403d6f434eab016ad6a07f53e2997026bbddab65016";
pub fn number(j: &Value, name: &str) -> Res<usize> {
    Ok(j[name]
        .as_u64()
        .ok_or(format!("missing {name}"))?
        .try_into()?)
}
fn manifest(dir: &Path) -> Res<Value> {
    Ok(serde_json::from_slice(&fs::read(
        dir.join("manifest.json"),
    )?)?)
}
fn map(path: &Path, digest: &Value) -> Res<Mmap> {
    // The data owner publishes immutable, content-addressed files.
    let m = unsafe { Mmap::map(&File::open(path)?)? };
    if digest.as_str() != Some(&hash(&m)) {
        return Err(format!("digest mismatch {}", path.display()).into());
    }
    Ok(m)
}
fn le64(x: &[u8]) -> u64 {
    u64::from_le_bytes(x[..8].try_into().unwrap())
}
fn le32(x: &[u8]) -> u32 {
    u32::from_le_bytes(x[..4].try_into().unwrap())
}
fn le16(x: &[u8]) -> u16 {
    u16::from_le_bytes(x[..2].try_into().unwrap())
}
fn physical(k: &[u8]) -> (u64, u8, u8, u16) {
    (le64(k), k[8], k[9], le16(&k[10..]))
}
fn fit(k: &[u8]) -> bool {
    k[13] == 1 && allowed(le64(k), false)
}
fn learnable(r: &factual::Record) -> bool {
    r.input.bag > 0 && !(r.input.scoreless >= 5 && r.score == 0)
}

/// Disk-backed ordinal list. Construct sequentially, then shuffle positions in
/// the compact eligible domain. No encoded example cache or fixed pool limit.
pub struct Index(Mmap);
impl Index {
    fn build(n: usize, mut eligible: impl FnMut(usize) -> Res<bool>) -> Res<Self> {
        let mut f = tempfile::tempfile()?;
        let mut w = BufWriter::new(&mut f);
        for i in 0..n {
            if eligible(i)? {
                w.write_all(&u32::try_from(i)?.to_le_bytes())?;
            }
        }
        w.flush()?;
        drop(w);
        Ok(Self(unsafe { Mmap::map(&f)? }))
    }
    pub fn len(&self) -> usize {
        self.0.len() / 4
    }
    pub fn get(&self, i: usize) -> usize {
        le32(&self.0[4 * i..]) as usize
    }
}
struct Depth {
    rows: Mmap,
    scores: Mmap,
    ids: Mmap,
}
#[derive(Clone)]
struct Group {
    ordinal: Option<usize>,
    file: usize,
    range: std::ops::Range<usize>,
    mask: u8,
    seed: u64,
}
pub struct Corpus<'a> {
    raw: Mmap,
    pub joint: &'a Shard,
    depths: [Depth; 2],
    group_files: Vec<Mmap>,
    groups: [Vec<Group>; 2],
    pub indices: Vec<Index>,
    pub raw_counts: [usize; 6],
    pub payload_bytes: [usize; 6],
    pub kwg: &'a Kwg,
    pub klv: &'a Klv,
    pub factual_keys: Mmap,
    pub joint_cal: Index,
}
fn historical_view(r: &Value) -> Res<crab_core::player::View> {
    let board: [u8; 225] = serde_json::from_value::<Vec<u8>>(r["board"].clone())?
        .try_into()
        .map_err(|_| "board size")?;
    let rack = serde_json::from_value(r["rack"].clone())?;
    let mut unseen = [0; 27];
    for t in crab_inference::fixture::unseen(&board, &rack) {
        unseen[t as usize] += 1;
    }
    Ok(crab_core::player::View {
        board,
        rack,
        unseen,
        opponent_rack_size: unseen.iter().map(|&x| usize::from(x)).sum::<usize>()
            - number(r, "bag")?,
        scores: serde_json::from_value(r["scores"].clone())?,
        scoreless: number(r, "scoreless")?.try_into()?,
        last: None,
    })
}
impl<'a> Corpus<'a> {
    pub fn open(base: &Path, kwg: &'a Kwg, klv: &'a Klv, joint: &'a Shard) -> Res<Self> {
        let ld = base.join("dual-root-key-ledger-v1");
        assert_eq!(factual::digest(&ld.join("manifest.json"))?, LEDGER);
        let lm = manifest(&ld)?;
        let keys = |n: &str| map(&ld.join(n), &lm["files"][n]["sha256"]);
        let fk = keys("factual.keys")?;
        let jk = keys("joint.keys")?;
        let hk = keys("finalists.keys")?;
        let fd = base.join("dual-root-v1");
        let hd = base.join("dual-finalists-train-v1");
        for (i, d) in [&fd, &base.join("joint-teacher-v1/mixed"), &hd]
            .into_iter()
            .enumerate()
        {
            assert_eq!(lm["parents"][i], factual::digest(&d.join("manifest.json"))?);
        }
        let raw = map(&fd.join("train.rows"), &manifest(&fd)?["train"]["sha256"])?;
        let hm = manifest(&hd)?;
        let file = |n: &str| map(&hd.join(n), &hm["files"][n]);
        let depth = |d: usize| -> Res<Depth> {
            Ok(Depth {
                rows: file(&format!("d{d}.rows"))?,
                scores: file(&format!("d{d}.scores"))?,
                ids: file(&format!("d{d}.index"))?,
            })
        };
        let depths = [depth(3)?, depth(5)?];
        let mut indices = vec![];
        assert_eq!(fk.len() / 48, raw.len() / factual::WIDTH);
        indices.push(Index::build(fk.len() / 48, |i| {
            let k = &fk[i * 48..];
            let r = factual_record(&raw, i)?;
            assert_eq!(physical(k), (r.seed, r.leg, r.seat, r.ply));
            Ok(fit(k) && learnable(&r))
        })?);
        // The producer emits all branches for one source observer contiguously.
        let joint_index = |mask: u8| -> Res<Index> {
            let mut parent = 0usize;
            let mut prev = None;
            let idx = Index::build(joint.rows().len(), |i| {
                let id = joint.get(i).id;
                let key = (id.seed, id.leg, id.seat, id.ply);
                if prev.is_some_and(|p| p != key) {
                    parent += 1;
                }
                prev = Some(key);
                let k = &jk[parent * 48..];
                assert_eq!(physical(k), key);
                assert_eq!(k[12], 1);
                Ok(k[13] == mask && allowed(id.seed, mask == 2))
            })?;
            assert_eq!((parent + 1) * 48, jk.len());
            Ok(idx)
        };
        indices.push(joint_index(1)?);
        let joint_cal = joint_index(2)?;
        for d in &depths {
            let n = d.rows.len() / 328;
            assert_eq!(
                (d.rows.len(), d.ids.len(), d.scores.len()),
                (n * 328, n * 32, n * 8)
            );
            indices.push(Index::build(n, |i| {
                let id = &d.ids[i * 32..];
                let k = &fk[48 * le32(&id[28..]) as usize..];
                assert_eq!(physical(k), (le64(id), id[20], id[21], le16(&id[16..])));
                assert_eq!(k[12], 1);
                Ok(fit(k))
            })?);
        }
        let mut hard = vec![];
        let gb = file("groups.jsonl")?;
        for (i, line) in std::str::from_utf8(&gb)?.lines().enumerate() {
            let g: Value = serde_json::from_str(line)?;
            let k = &hk[i * 48..];
            let ordinal = number(&g, "factual_ordinal")?;
            assert_eq!(&k[..48], &fk[ordinal * 48..ordinal * 48 + 48]);
            assert_eq!(k[12], 1);
            assert_eq!(g["policy_eligible"], true);
            assert_eq!(
                physical(k),
                (
                    number(&g, "seed")? as u64,
                    number(&g, "leg")? as u8,
                    number(&g, "seat")? as u8,
                    number(&g, "ply")? as u16
                )
            );
            let start = line.as_ptr() as usize - gb.as_ptr() as usize;
            hard.push(Group {
                ordinal: Some(ordinal),
                file: 0,
                range: start..start + line.len(),
                mask: k[13],
                seed: le64(k),
            });
        }
        assert_eq!(hard.len() * 48, hk.len());
        let dir = base.join("root-afterboard-v1");
        let manifest_bytes = fs::read(dir.join("train-manifest.json"))?;
        assert_eq!(
            hash(&manifest_bytes),
            "4f557419f2146e2d397ac632995d02e124bf62fb915af39828864fecf5216772"
        );
        let hm: Value = serde_json::from_slice(&manifest_bytes)?;
        let hard_bytes = gb.len();
        let mut group_files = vec![gb];
        let mut history = vec![];
        let mut hist_keys = HashMap::new();
        let mut hist_bytes = 0;
        for f in hm["files"].as_array().ok_or("missing historical files")? {
            let bytes = map(&dir.join(f["file"].as_str().unwrap()), &f["sha256"])?;
            hist_bytes += bytes.len();
            for line in std::str::from_utf8(&bytes)?.lines() {
                let g: Value = serde_json::from_str(line)?;
                let r = &g["root"];
                let v = historical_view(r)?;
                assert_eq!(r["policy_eligible"], true);
                assert_eq!(r["split"], 0);
                let key = factual::identity(
                    &v.board,
                    &v.rack,
                    v.scores.map(|x| x as i16),
                    number(r, "bag")? as u8,
                    v.scoreless,
                );
                let i = history.len();
                hist_keys.entry(key).or_insert_with(Vec::new).push(i);
                let start = line.as_ptr() as usize - bytes.as_ptr() as usize;
                history.push(Group {
                    ordinal: None,
                    seed: number(r, "seed")? as u64,
                    mask: 0,
                    file: group_files.len(),
                    range: start..start + line.len(),
                });
            }
            group_files.push(bytes);
        }
        // Unmatched historical roots have no evidence of partition purity.
        for k in fk.chunks_exact(48).chain(jk.chunks_exact(48)) {
            let key: [u8; 32] = k[16..48].try_into()?;
            if let Some(ids) = hist_keys.get(&key) {
                for &i in ids {
                    history[i].mask |= k[13];
                }
            }
        }
        let reserved: Vec<u64> = serde_json::from_value(manifest(&fd)?["reserved_seeds"].clone())?;
        let groups = [hard, history];
        for gs in &groups {
            indices.push(Index::build(gs.len(), |i| {
                Ok(
                    gs[i].mask == 1
                        && allowed(gs[i].seed, false)
                        && !reserved.contains(&gs[i].seed),
                )
            })?);
        }
        let raw_counts = [
            fk.len() / 48,
            joint.rows().len(),
            depths[0].rows.len() / 328,
            depths[1].rows.len() / 328,
            groups[0].len(),
            groups[1].len(),
        ];
        let payload_bytes = [
            raw.len(),
            raw_counts[1] * 368,
            raw_counts[2] * 368,
            raw_counts[3] * 368,
            hard_bytes,
            hist_bytes,
        ];
        Ok(Self {
            raw,
            joint,
            kwg,
            klv,
            indices,
            depths,
            group_files,
            groups,
            raw_counts,
            payload_bytes,
            factual_keys: fk,
            joint_cal,
        })
    }
    pub fn sample(&self, s: usize, id: usize, alternate: u64) -> Res<Vec<Example>> {
        if s == 0 {
            let r = factual_record(&self.raw, id)?;
            return Ok(vec![Example::new(
                RootAfterboard::encode(
                    self.kwg,
                    self.klv,
                    &view(&r),
                    &packed(r.played, r.score.into()),
                )?
                .0,
                &[r.spread.into()],
            )]);
        }
        if s == 1 {
            let e = self.joint.get(id);
            return Ok(vec![Example::new(
                SampledLeaf::encode(self.kwg, &e.leaf)?.0,
                &[e.scores[0] - e.scores[1]],
            )]);
        }
        if s <= 3 {
            let d = &self.depths[s - 2];
            let off = 328 * id;
            // Authenticated repr(C) leaf. All bit patterns are valid.
            let l = unsafe { d.rows[off..].as_ptr().cast::<JointLeaf>().read_unaligned() };
            let a = &d.scores[id * 8..];
            return Ok(vec![Example::new(
                SampledLeaf::encode_at(self.kwg, &l, 2 * s - 1)?.0,
                &[(le32(a) as i32) - (le32(&a[4..]) as i32)],
            )]);
        }
        let g = &self.groups[s - 4][id];
        let parsed: Value = serde_json::from_slice(&self.group_files[g.file][g.range.clone()])?;
        let j = &parsed;
        let (v, cs) = if let Some(ord) = g.ordinal {
            (view(&factual_record(&self.raw, ord)?), &j["candidates"])
        } else {
            (historical_view(&j["root"])?, &j["root"]["candidates"])
        };
        let n = cs.as_array().ok_or("candidates")?.len();
        [0, 1 + (alternate as usize % (n - 1))]
            .into_iter()
            .map(|i| {
                let c = &cs[i];
                let m = packed(
                    action(&c["action"])?,
                    c["score"].as_i64().ok_or("score")? as i32,
                );
                let scores = if s == 4 {
                    world_spreads(j, "train", i)?
                } else {
                    serde_json::from_value(j["labels"][i]["terminal_spread"].clone())?
                };
                if scores.len() != 32 {
                    return Err("expected paired 32-deal labels".into());
                }
                Ok(Example::new(
                    RootAfterboard::encode(self.kwg, self.klv, &v, &m)?.0,
                    &scores,
                ))
            })
            .collect()
    }
    pub fn cal_factual(&self, i: usize) -> Res<bool> {
        let k = &self.factual_keys[48 * i..];
        Ok(k[13] == 2 && allowed(le64(k), true) && learnable(&factual_record(&self.raw, i)?))
    }
}
pub fn world_spreads(g: &Value, domain: &str, i: usize) -> Res<Vec<i32>> {
    g["domains"][domain]["worlds"]
        .as_array()
        .ok_or("worlds")?
        .iter()
        .map(|w| {
            let a: [i32; 2] = serde_json::from_value(w["scores"][i].clone())?;
            Ok(a[0] - a[1])
        })
        .collect()
}
