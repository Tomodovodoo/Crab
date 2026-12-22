use super::*;
use crab_arena::greedy_leaf::{
    CARRIED, EMPTY, PROVED_AT_LEAF, TAIL_FIRST_EMPTY_PROVED, TERMINAL, UNLABELLED,
};
use crab_inference::lane::greedy_leaf::Target;
use serde::Deserialize;
use std::{
    collections::{HashMap, HashSet},
    io::Read,
    path::PathBuf,
};

#[derive(Deserialize, Clone)]
pub(super) struct Field {
    pub seed: u64,
    pub bag: u8,
    pub identity: [u8; 32],
    pub draws: Vec<u64>,
    pub moves: Vec<Value>,
    pub offset: usize,
    pub bytes: usize,
}
#[derive(Deserialize)]
pub(super) struct Shard {
    pub game: u64,
    pub path: PathBuf,
    pub sha256: String,
}
#[derive(Deserialize)]
pub(super) struct Catalog {
    pub schema: String,
    pub split: String,
    pub executable: String,
    pub shards: Vec<Shard>,
    #[serde(default)]
    pub selected: Vec<(u64, usize, String)>,
}
pub(super) fn judge_quota(split: &str) -> Option<[usize; 3]> {
    match split {
        "dev" | "confirmation" | "dev-edge" | "confirmation-edge" => Some([40; 3]),
        "dev-extension" | "confirmation-extension" => {
            Some(crab_arena::greedy_leaf::EXTENSION_GAMES)
        }
        _ => None,
    }
}
pub(super) fn band(bag: u8) -> usize {
    if bag <= 14 {
        0
    } else if bag <= 30 {
        1
    } else {
        2
    }
}
pub(super) fn jsonfile<T: serde::de::DeserializeOwned>(p: &Path) -> Result<T> {
    Ok(serde_json::from_slice(&fs::read(p)?)?)
}
pub(super) fn read_catalog(path: &Path, split: &str) -> Result<Catalog> {
    let c: Catalog = jsonfile(path)?;
    ensure!(
        c.schema == "greedy-leaf-catalog-v1" && c.split == split && !c.shards.is_empty(),
        "wrong catalog split"
    );
    ensure!(
        c.shards
            .iter()
            .map(|s| s.game)
            .collect::<HashSet<_>>()
            .len()
            == c.shards.len(),
        "duplicate parent game"
    );
    Ok(c)
}
pub(super) fn field_dir(
    base: &Path,
    c: &Catalog,
    s: &Shard,
    mode: &str,
) -> Result<(PathBuf, Vec<Field>)> {
    let dir = base.join(format!("{}-{mode}", s.game));
    ensure!(s.path == PathBuf::from(format!("{}-{mode}/receipt.json", s.game)));
    let p = dir.join("receipt.json");
    ensure!(factual::digest(&p)? == s.sha256);
    let r: Value = jsonfile(&p)?;
    ensure!(
        r["split"] == c.split
            && r["mode"] == mode
            && r["schema"] == "greedy-leaf-v1"
            && r["game"] == s.game
            && r["exe_sha256"] == c.executable
    );
    let root = base.join(format!("{}-acquire/roots.json", s.game));
    ensure!(r["root_sha256"] == factual::digest(&root)?);
    for f in ["fields.json", "cells.bin"] {
        ensure!(
            r["files"][f]["sha256"] == factual::digest(&dir.join(f))?
                && r["files"][f]["bytes"] == dir.join(f).metadata()?.len()
        );
    }
    let fields: Vec<Field> = jsonfile(&dir.join("fields.json"))?;
    let roots: Vec<Value> = jsonfile(&root)?;
    ensure!(r["roots"] == fields.len() && fields.len() == roots.len());
    let deals = match mode {
        "selection" => 128,
        "grade" => 512,
        "train" => 32,
        _ => anyhow::bail!("unknown tape mode"),
    };
    let mut offset = 0;
    for (field, root) in fields.iter().zip(roots) {
        ensure!(
            field.seed == s.game
                && root["identity"] == json!(field.identity)
                && root["moves"] == json!(field.moves)
                && root["bag"] == field.bag
        );
        ensure!(
            field.bag >= 8
                && field.draws.len() == deals
                && field.draws.iter().collect::<HashSet<_>>().len() == deals
                && (8..=12).contains(&field.moves.len())
        );
        ensure!(
            field.offset == offset
                && field.bytes
                    == deals * field.moves.len() * if mode == "grade" { 3 } else { 2 * ROW_BYTES }
        );
        offset += field.bytes;
    }
    ensure!(dir.join("cells.bin").metadata()?.len() == offset as u64);
    Ok((dir, fields))
}

pub(super) struct Sample {
    pub leaf: Leaf,
    pub target: Target,
    pub fixed_spread: f32,
    pub flags: u8,
}
fn sample(row: &Row, lex: &Kwg) -> Sample {
    let fixed = row.flags & (TERMINAL | EMPTY) != 0;
    Sample {
        leaf: make(row, &Prepared::new(lex, &row.input.board)),
        target: Target {
            terminal_spread: row.target,
            root_sign: if row.last == 0 { 1 } else { -1 },
            learnable: !fixed,
            exposed: row.flags & CARRIED == 0,
            native_mp: row.native_mp,
        },
        fixed_spread: row.native_spread,
        flags: row.flags,
    }
}
pub(super) struct PackedField {
    pub width: usize,
    pub groups: Vec<Vec<Sample>>,
}
pub(super) fn read_field(
    input: &mut impl Read,
    field: &Field,
    lex: &Kwg,
    train: bool,
) -> Result<PackedField> {
    let width = field.moves.len();
    let mut groups = Vec::with_capacity(field.draws.len() * 2);
    for _ in &field.draws {
        let mut depth = [Vec::with_capacity(width), Vec::with_capacity(width)];
        for _ in &field.moves {
            let d2 = Row::read(input)?;
            let d4 = Row::read(input)?;
            ensure!(d2.requested == 2 && d4.requested == 4 && d2.flags & CARRIED == 0);
            for row in [&d2, &d4] {
                ensure!((row.target != UNLABELLED) == train && row.flags & !31 == 0);
                ensure!((row.input.bag == 0) == (row.flags & EMPTY != 0));
                ensure!(
                    row.flags & PROVED_AT_LEAF == 0
                        || row.flags & (EMPTY | TAIL_FIRST_EMPTY_PROVED)
                            == (EMPTY | TAIL_FIRST_EMPTY_PROVED)
                );
                if train && row.flags & (PROVED_AT_LEAF | TERMINAL) != 0 {
                    ensure!(
                        row.native_spread == f32::from(row.target)
                            && row.native_mp == 0.5 * f32::from(row.target.signum() + 1),
                        "incorrect fixed target"
                    );
                }
            }
            let stopped = d2.flags & (EMPTY | TERMINAL) != 0;
            ensure!((d4.flags & CARRIED != 0) == stopped);
            if stopped {
                let mut a = Vec::new();
                let mut b = Vec::new();
                d2.write(&mut a)?;
                d4.write(&mut b)?;
                a[0] = 4;
                a[3] |= CARRIED;
                ensure!(a == b, "carry changed the branch");
            }
            depth[0].push(sample(&d2, lex));
            depth[1].push(sample(&d4, lex));
        }
        groups.extend(depth);
    }
    Ok(PackedField { width, groups })
}

pub(super) fn step_zero(k: &Path, catalog: &Path, out: &Path, pilot: bool) -> Result<()> {
    ensure!(factual::digest(k)? == factual::GRAPH);
    let lex = gpu(Kwg::from_bytes(&fs::read(k)?))?;
    let split = if pilot { "pilot" } else { "dev" };
    let c = read_catalog(catalog, split)?;
    let base = catalog.parent().unwrap();
    if pilot {
        ensure!(c.shards.len() == 48 && !c.selected.is_empty());
    }
    let mut scorer = gpu(LeafScorer::new(gpu(Network::axial(96, 2, 17))?, 128))?;
    let mut counts = [0u64; 6];
    let mut fields_seen = HashMap::new();
    let mut by_band = [0usize; 3];
    for s in &c.shards {
        let (dir, fields) = field_dir(base, &c, s, if pilot { "train" } else { "selection" })?;
        let mut r = BufReader::new(fs::File::open(dir.join("cells.bin"))?);
        for (idx, f) in fields.iter().enumerate() {
            ensure!(
                fields_seen
                    .insert((s.game, idx), (f.identity, band(f.bag)))
                    .is_none()
            );
            let field = read_field(&mut r, f, &lex, pilot)?;
            let mut native = vec![0f64; field.width * 2];
            let mut predicted = native.clone();
            for (chunkindex, chunk) in field.groups.chunks(8).enumerate() {
                let mut leaves = Vec::new();
                for v in chunk.iter().flatten() {
                    if v.target.learnable {
                        leaves.push(v.leaf.clone())
                    }
                }
                let mut predictions = Vec::new();
                if !leaves.is_empty() {
                    gpu(scorer.submit(0, &leaves))?;
                    gpu(scorer.collect(0, &mut predictions))?;
                }
                let mut it = predictions.iter();
                for (h, g) in chunk.iter().enumerate() {
                    for (m, v) in g.iter().enumerate() {
                        let t = &v.target;
                        counts[0] += 1;
                        counts[1] += u64::from(t.learnable);
                        counts[2] += u64::from(v.flags & PROVED_AT_LEAF != 0);
                        counts[3] += u64::from(v.flags & TERMINAL != 0);
                        counts[4] += u64::from(!t.exposed);
                        counts[5] += u64::from(t.exposed);
                        let p = if t.learnable {
                            let p = it
                                .next()
                                .ok_or_else(|| anyhow::anyhow!("missing GPU forecast"))?;
                            ensure!(
                                p.mp.to_bits() == t.native_mp.to_bits()
                                    && p.spread == v.fixed_spread,
                                "step-zero branch parity"
                            );
                            p.mp
                        } else {
                            t.native_mp
                        };
                        let root = |x: f32| {
                            if t.root_sign == 1 {
                                f64::from(x)
                            } else {
                                1. - f64::from(x)
                            }
                        };
                        let a = ((chunkindex * 8 + h) % 2) * field.width + m;
                        native[a] += root(t.native_mp);
                        predicted[a] += root(p);
                    }
                }
                ensure!(it.next().is_none());
            }
            ensure!(native == predicted, "whole-field step-zero parity");
        }
    }
    let mut ids = HashSet::new();
    for (g, idx, key) in &c.selected {
        let (identity, band) = fields_seen
            .get(&(*g, *idx))
            .ok_or_else(|| anyhow::anyhow!("selected root missing"))?;
        ensure!(format_digest(identity) == *key && ids.insert(identity));
        by_band[*band] += 1;
    }
    ensure!(counts[0] == counts[4] + counts[5] && counts[1] > 0 && counts[2] > 0 && counts[4] > 0);
    if pilot {
        ensure!(by_band[0] == 2 * by_band[2] && by_band[1] == by_band[0] && by_band[2] > 0);
    }
    let receipt = json!({"schema":"greedy-leaf-step-zero-v1","passed":true,"split":split,"pilot_sha256":factual::digest(catalog)?,"games":c.shards.len(),"generated_fields":fields_seen.len(),"selected":c.selected.len(),"selected_bands":by_band,"rows":counts[0],"gpu_nonempty":counts[1],"proved":counts[2],"terminal":counts[3],"carried_zero_exposure":counts[4],"exposed":counts[5],"max_mp_error":0,"max_spread_error":0});
    let temp = out.with_extension(format!("{}.tmp", std::process::id()));
    fs::File::create_new(&temp)?.write_all(&serde_json::to_vec(&receipt)?)?;
    ensure!(!out.exists());
    fs::rename(temp, out)?;
    println!("{receipt}");
    Ok(())
}
pub(super) fn format_digest(bytes: &[u8; 32]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}
