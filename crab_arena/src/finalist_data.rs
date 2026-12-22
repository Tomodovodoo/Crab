use crate::factual::{self, Record, digest};
use anyhow::{Context, Result, ensure};
use crab_core::{Rack, movegen::Action, referee};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::{
    collections::{BTreeMap, HashMap, HashSet},
    fs,
    io::{BufRead, BufReader, Read, Seek, SeekFrom},
    path::{Path, PathBuf},
};

#[derive(Clone, Copy, Debug, Deserialize, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum Physical {
    Place([u16; 7]),
    Exchange(Rack),
    Pass(bool),
}
impl Physical {
    pub fn unpack(self) -> Result<Action> {
        Ok(match self {
            Self::Place(x) => Action::Place(x),
            Self::Exchange(x) => Action::Exchange(x),
            Self::Pass(true) => Action::Pass,
            Self::Pass(false) => anyhow::bail!("invalid pass"),
        })
    }
}
#[derive(Deserialize)]
pub struct Candidate {
    pub legal_row: usize,
    pub action: Physical,
    pub score: i32,
    pub admission_mean_mp: f64,
}
#[derive(Deserialize)]
pub struct World {
    pub deal: u64,
    pub scores: Vec<[i32; 2]>,
}
#[derive(Deserialize)]
pub struct Contrast {
    pub mean: f64,
    pub sample_variance: f64,
}
#[derive(Deserialize)]
pub struct Outcomes {
    pub worlds: Vec<World>,
    pub mp_minus_first: Vec<Contrast>,
}
#[derive(Deserialize)]
struct Group {
    seed: u64,
    leg: u8,
    ply: u16,
    seat: u8,
    source: u32,
    factual_ordinal: u32,
    policy_eligible: bool,
    candidates: Vec<Candidate>,
    domains: BTreeMap<String, Outcomes>,
}
pub struct Example {
    pub root: Record,
    pub ordinal: u32,
    pub candidates: Vec<Candidate>,
    pub settled: Outcomes,
}
pub struct Train {
    pub groups: Vec<Example>,
    directory: PathBuf,
    manifest: Value,
}
fn points(s: [i32; 2]) -> f64 {
    (f64::from((s[0] - s[1]).signum()) + 1.) / 2.
}
impl Train {
    /// Load only the physically keyed TRAIN groups. Validate the common deals,
    /// booleans, ties and centered MP contrasts against settled absolute scores.
    pub fn open(dir: &Path, factual_dir: &Path) -> Result<Self> {
        let manifest: Value = serde_json::from_slice(&fs::read(dir.join("manifest.json"))?)?;
        let f = factual_dir.join("manifest.json");
        ensure!(
            manifest["schema"] == "dual-finalists-v1"
                && manifest["split"] == "train"
                && manifest["kwg"] == factual::GRAPH
                && manifest["factual_manifest_sha256"] == digest(&f)?
        );
        let fm: Value = serde_json::from_slice(&fs::read(f)?)?;
        let path = factual_dir.join("train.rows");
        ensure!(digest(&path)? == fm["train"]["sha256"]);
        let mut rows = fs::File::open(path)?;
        let groups_path = dir.join("groups.jsonl");
        ensure!(digest(&groups_path)? == manifest["files"]["groups.jsonl"]);
        let mut groups = vec![];
        let mut seeds = HashSet::new();
        for line in BufReader::new(fs::File::open(groups_path)?).lines() {
            let mut g: Group = serde_json::from_str(&line?)?;
            ensure!(
                g.seed % 10 < 8
                    && seeds.insert(g.seed)
                    && g.policy_eligible
                    && g.domains.len() == 1
            );
            rows.seek(SeekFrom::Start(
                u64::from(g.factual_ordinal) * factual::WIDTH as u64,
            ))?;
            let mut raw = [0; factual::WIDTH];
            rows.read_exact(&mut raw)?;
            let r = factual::decode(&raw)?;
            ensure!(
                r.seed == g.seed
                    && r.leg == g.leg
                    && r.ply == g.ply
                    && r.seat == g.seat
                    && r.source == g.source
                    && r.eligible
            );
            ensure!(fm["sources"][r.source as usize]["version"] == "mixed-cap-match-v1");
            ensure!((2..=4).contains(&g.candidates.len()));
            let n = g.candidates.len();
            let mut actions = HashSet::new();
            let mut ids = HashSet::new();
            for (i, c) in g.candidates.iter().enumerate() {
                let a = c.action.unpack()?;
                r.input.after(a)?;
                ensure!(
                    actions.insert(a)
                        && ids.insert(c.legal_row)
                        && (0.0..=1.0).contains(&c.admission_mean_mp)
                );
                if i == 0 {
                    ensure!(a == r.played && c.score == i32::from(r.score))
                } else {
                    ensure!(g.candidates[i - 1].admission_mean_mp >= c.admission_mean_mp);
                }
            }
            let o = g
                .domains
                .remove("train")
                .context("expected TRAIN outcomes")?;
            ensure!(o.worlds.len() == 32 && o.mp_minus_first.len() == n);
            let mut deals = HashSet::new();
            for w in &o.worlds {
                ensure!(w.scores.len() == n && deals.insert(w.deal));
            }
            for (i, c) in o.mp_minus_first.iter().enumerate() {
                let ds: Vec<_> = o
                    .worlds
                    .iter()
                    .map(|w| points(w.scores[i]) - points(w.scores[0]))
                    .collect();
                let mean = ds.iter().sum::<f64>() / 32.;
                let var = ds.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / 31.;
                ensure!((c.mean - mean).abs() < 1e-12 && (c.sample_variance - var).abs() < 1e-12);
            }
            groups.push(Example {
                root: r,
                ordinal: g.factual_ordinal,
                candidates: g.candidates,
                settled: o,
            });
        }
        ensure!(
            !groups.is_empty()
                && groups.len() as u64 == manifest["roots"].as_u64().context("root count")?
        );
        Ok(Self {
            groups,
            directory: dir.to_owned(),
            manifest,
        })
    }
    /// Callback receives group, physical candidate, common deal, JointLeaf bytes,
    /// and settlement on that exact branch. Nonterminal, nonempty-bag rows only.
    pub fn cutoffs(
        &self,
        depth: u8,
        mut f: impl FnMut(&Example, usize, u64, &[u8; 328], [i32; 2]) -> Result<()>,
    ) -> Result<usize> {
        ensure!(matches!(depth, 3 | 5));
        let n = self.manifest[format!("d{depth}_rows")]
            .as_u64()
            .context("rows")?;
        let open = |ext: &str, width: u64| -> Result<BufReader<fs::File>> {
            let name = format!("d{depth}.{ext}");
            let p = self.directory.join(&name);
            ensure!(
                digest(&p)? == self.manifest["files"][name]
                    && fs::metadata(&p)?.len() == n.checked_mul(width).context("length")?
            );
            Ok(BufReader::new(fs::File::open(p)?))
        };
        let mut rows = open("rows", 328)?;
        let mut ids = open("index", 32)?;
        let mut scores = open("scores", 8)?;
        let lookup: HashMap<_, _> = self.groups.iter().map(|g| (g.root.seed, g)).collect();
        let mut seen = HashSet::new();
        for _ in 0..n {
            let (mut id, mut row, mut score) = ([0; 32], [0; 328], [0; 8]);
            ids.read_exact(&mut id)?;
            rows.read_exact(&mut row)?;
            scores.read_exact(&mut score)?;
            let seed = u64::from_le_bytes(id[..8].try_into()?);
            let deal = u64::from_le_bytes(id[8..16].try_into()?);
            let g = lookup.get(&seed).context("unknown physical seed")?;
            let rank = usize::from(u16::from_le_bytes(id[18..20].try_into()?));
            ensure!(
                u16::from_le_bytes(id[16..18].try_into()?) == g.root.ply
                    && id[20..24] == [g.root.leg, g.root.seat, 1, 3]
                    && id[24..28] == g.root.source.to_le_bytes()
                    && id[28..] == g.ordinal.to_le_bytes()
            );
            let w = g
                .settled
                .worlds
                .iter()
                .find(|w| w.deal == deal)
                .context("unknown common deal")?;
            let final_scores = [
                i32::from_le_bytes(score[..4].try_into()?),
                i32::from_le_bytes(score[4..].try_into()?),
            ];
            ensure!(w.scores.get(rank) == Some(&final_scores) && seen.insert((seed, deal, rank)));
            ensure!(
                row[306..309] == [1, 1, 1]
                    && row[309] < 6
                    && row[310] > 0
                    && row[311] == 0
                    && f64::from_le_bytes(row[320..].try_into()?).is_finite()
            );
            let mut pool = [0u16; 27];
            for t in row[..225].iter().copied().filter(|t| *t != 0) {
                ensure!((1..=26).contains(&(t & 127)));
                pool[if t & 128 != 0 { 26 } else { usize::from(t - 1) }] += 1;
            }
            for (i, c) in pool.iter_mut().enumerate() {
                *c += u16::from(row[225 + i]) + u16::from(row[252 + i]) + u16::from(row[279 + i]);
            }
            ensure!(pool == referee::DISTRIBUTION.map(u16::from));
            f(g, rank, deal, &row, final_scores)?;
        }
        Ok(n.try_into()?)
    }
}
