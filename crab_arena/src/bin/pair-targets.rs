//! Stream confirmed sibling preferences alongside the existing square-field inputs.
use anyhow::{Context, Result, ensure};
use crab_arena::factual;
use serde::Deserialize;
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::{collections::HashSet, fs, io::Write, path::Path};

const OBS: usize = (225 * 3 + 128) * 4 + 16;
const STRIDE: usize = OBS + 5 * 4 + 225;

#[derive(Deserialize)]
struct Manifest {
    schema: String,
    split: String,
    roots: usize,
    draws: usize,
    release: String,
    parts: Vec<Part>,
}
#[derive(Deserialize)]
struct Part {
    file: String,
    sha256: String,
    roots: usize,
}

// The proposal field is fixed by public static equity, before either D3 half.
fn compare(rows: &[[f32; 3]]) -> (Vec<u8>, usize, usize) {
    let n = rows.len();
    let mut order: Vec<_> = (0..n).collect();
    order.sort_by(|&i, &j| rows[j][0].total_cmp(&rows[i][0]).then(i.cmp(&j)));
    let mut rank = [0usize; 16];
    for (r, &i) in order.iter().enumerate() {
        rank[i] = r;
    }
    let mut eligible = [0u16; 16];
    let mut beats = [0u16; 16];
    let (mut proposed, mut confirmed) = (0, 0);
    for i in 0..n {
        for j in i + 1..n {
            if !(rank[i].abs_diff(rank[j]) <= 2 || rank[i].max(rank[j]) < 8 || (i, j) == (0, 1)) {
                continue;
            }
            eligible[i] |= 1 << j;
            eligible[j] |= 1 << i;
            proposed += 1;
            let [_eq, a, b] = rows[i];
            let [_other, c, d] = rows[j];
            if a > c && b > d {
                beats[i] |= 1 << j;
            } else if a < c && b < d {
                beats[j] |= 1 << i;
            } else {
                continue;
            }
            confirmed += 1;
        }
    }
    let mut bytes = Vec::with_capacity(n * 12);
    for i in 0..n {
        bytes.extend(eligible[i].to_le_bytes());
        bytes.extend(beats[i].to_le_bytes());
        bytes.extend(rows[i][1].to_le_bytes());
        bytes.extend(rows[i][2].to_le_bytes());
    }
    (bytes, proposed, confirmed)
}

fn publish(path: &Path, bytes: &[u8]) -> Result<()> {
    if path.exists() {
        ensure!(
            fs::read(path)? == bytes,
            "incompatible existing file {}",
            path.display()
        );
    } else {
        let mut tmp = tempfile::NamedTempFile::new_in(path.parent().context("output parent")?)?;
        tmp.write_all(bytes)?;
        tmp.persist_noclobber(path)?;
    }
    Ok(())
}

fn split(
    fields: &Path,
    searched: &Path,
    factual_dir: &Path,
    dest: &Path,
    name: &str,
    seen: &mut HashSet<[u8; 32]>,
) -> Result<Value> {
    let src = fields.join(name);
    let mpath = src.join("manifest.json");
    let manifest: Manifest = serde_json::from_slice(&fs::read(&mpath)?)?;
    ensure!(manifest.schema == "afterfield-v1" && manifest.split == name && manifest.draws == 32);
    let source = searched.join(name);
    let release: Value = serde_json::from_slice(&fs::read(source.join("release.json"))?)?;
    let plan: Value = serde_json::from_slice(&fs::read(source.join("plan.json"))?)?;
    ensure!(
        manifest.release == factual::digest(&source.join("release.json"))?
            && release["roots"] == manifest.roots
            && release["plan"] == factual::digest(&source.join("plan.json"))?
            && plan["split"] == name
            && plan["kwg"] == factual::GRAPH
            && plan["candidate_policy"] == "eligible played plus strongest distinct classical"
            && plan["factual"] == factual::digest(&factual_dir.join("manifest.json"))?
    );
    let mut eligible_roots = HashSet::new();
    factual::read(factual_dir, name, |r| {
        if r.eligible {
            eligible_roots.insert((r.seed, r.input.identity()));
        }
        Ok(())
    })?;
    let dir = dest.join(name);
    fs::create_dir_all(&dir)?;
    let mut seeds = HashSet::new();
    let (mut roots, mut active, mut proposed, mut confirmed) = (0, 0, 0, 0);
    let mut parts = Vec::new();
    for (i, part) in manifest.parts.iter().enumerate() {
        ensure!(part.file == format!("part-{i:04}.bin"));
        let raw = fs::read(src.join(&part.file))?;
        ensure!(format!("{:x}", Sha256::digest(&raw)) == part.sha256);
        let mut bytes = raw.as_slice();
        let mut paired = Vec::new();
        for _ in 0..part.roots {
            let header = bytes.get(..41).context("truncated field header")?;
            let seed = u64::from_le_bytes(header[..8].try_into()?);
            let id: [u8; 32] = header[8..40].try_into()?;
            let n = usize::from(header[40]);
            ensure!(
                (2..=16).contains(&n) && eligible_roots.contains(&(seed, id)) && seen.insert(id),
                "ineligible or duplicate field {seed}"
            );
            seeds.insert(seed);
            let end = 41 + n * STRIDE;
            let data = bytes.get(41..end).context("truncated afterfield")?;
            let mut rows = Vec::with_capacity(n);
            for sample in data.chunks_exact(STRIDE) {
                let values: [f32; 3] = std::array::from_fn(|k| {
                    f32::from_le_bytes(sample[OBS + 4 * k..OBS + 4 * k + 4].try_into().unwrap())
                });
                ensure!(
                    values[0].is_finite() && values[1..].iter().all(|v| (0.0..=1.0).contains(v))
                );
                rows.push(values);
            }
            let (targets, p, c) = compare(&rows);
            paired.extend(header);
            paired.extend(targets);
            proposed += p;
            confirmed += c;
            active += usize::from(c > 0);
            roots += 1;
            bytes = &bytes[end..];
        }
        ensure!(bytes.is_empty());
        let sha = format!("{:x}", Sha256::digest(&paired));
        publish(&dir.join(&part.file), &paired)?;
        parts.push(json!({"file":part.file,"sha256":sha,"source_file":part.file,"source_sha256":part.sha256,"roots":part.roots}));
    }
    ensure!(roots == manifest.roots && (name != "train" || roots >= 50000));
    let summary = json!({"schema":"afterfield-pairs-v1","split":name,"roots":roots,"physical_seeds":seeds.len(),
        "roots_with_confirmed_pairs":active,"eligible_pairs":proposed,"confirmed_pairs":confirmed,
        "worlds_per_half":16,"source_manifest":factual::digest(&mpath)?,"searched_release":manifest.release,
        "orientations":["identity","transpose"],"transpose":"apply Observation::transposed to all field rows together; retain row indices and masks",
        "objective":"D3 match expectation with two static replies; even and odd disjoint common draws",
        "parts":parts});
    publish(&dir.join("manifest.json"), &serde_json::to_vec(&summary)?)?;
    Ok(
        json!({"split":name,"roots":roots,"active":active,"proposed":proposed,"confirmed":confirmed,
        "sha256":factual::digest(&dir.join("manifest.json"))?}),
    )
}

fn main() -> Result<()> {
    let args = std::env::args().skip(1).collect::<Vec<_>>();
    let [fields, searched, factual_dir, dest] = args.as_slice() else {
        anyhow::bail!("pair-targets AFTERFIELDS SEARCHED_ROOTS FACTUAL_DIR OUTPUT_DIR")
    };
    let mut seen = HashSet::new();
    let mut splits = Vec::new();
    for name in ["train", "dev"] {
        splits.push(split(
            fields.as_ref(),
            searched.as_ref(),
            factual_dir.as_ref(),
            dest.as_ref(),
            name,
            &mut seen,
        )?);
    }
    let result = json!({"schema":"afterfield-pairs-v1","splits":splits});
    publish(
        &Path::new(dest).join("release.json"),
        &serde_json::to_vec_pretty(&result)?,
    )?;
    println!("{result}");
    Ok(())
}
