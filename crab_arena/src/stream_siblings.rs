//! Read immutable searched sibling fields for an AF02 training lineage.
#[path = "stream_prefix_tape.rs"]
pub mod prefix_tape;
#[path = "stream_proofs.rs"]
mod proofs;
pub use proofs::ProofOverlay;
#[path = "stream_worlds.rs"]
mod worlds;
pub use worlds::WorldAfterboard;

use crate::{cf_shard::Key, factual, searched_root::root_input};
use anyhow::{Context, Result, ensure};
use crab_core::{
    Rack,
    klv::Klv,
    movegen::{Action, Kwg, generate},
    player::match_expectation,
    warm,
};
use crab_inference::{afterboard, lane::Observation};
use rand::{RngCore, SeedableRng, rngs::StdRng};
use serde::Deserialize;
use sha2::{Digest, Sha256};
use std::{
    collections::{HashMap, HashSet},
    fs,
    path::{Component, Path, PathBuf},
};

pub fn observation(
    lex: &Kwg,
    klv: &Klv,
    input: &factual::Input,
    action: Action,
    score: i16,
) -> Result<(Observation, f32, i32)> {
    let (board, ctx, margin) = root_input(input, action, score.into())?;
    let kept = std::array::from_fn(|i| (ctx[i] * 4.).round() as u8);
    let equity = f32::from(score) + klv.leave_value(&kept);
    let remaining = input.bag.saturating_sub(ctx[91] as u8);
    let [bias, slope] = match_expectation::coefficients(remaining.into(), 1);
    let anchor = (bias
        + slope * (f64::from(input.scores[0]) - f64::from(input.scores[1]) + f64::from(equity))
            / 50.) as f32;
    let cells = afterboard::cells(lex, &board, &input.board);
    let obs = Observation::public_afterboard(cells, ctx).map_err(anyhow::Error::msg)?;
    Ok((obs, anchor, margin))
}

pub fn rng(seed: u64, domain: &[u8], ply: usize) -> StdRng {
    let mut h = Sha256::new();
    h.update(b"crab-square-stream-v1");
    h.update(seed.to_le_bytes());
    h.update((ply as u64).to_le_bytes());
    h.update(domain);
    StdRng::from_seed(h.finalize().into())
}

pub fn terminal_draws(seed: u64, ply: usize, half: usize) -> Vec<u64> {
    let mut streams = [
        rng(seed, b"proposal-tape", ply),
        rng(seed, b"confirmation-tape", ply),
    ];
    (0..half * 2).map(|i| streams[i % 2].next_u64()).collect()
}

pub struct SiblingAction {
    pub action: Action,
    pub score: i32,
    pub observation: Observation,
    pub anchor: f32,
    pub post_action_margin: i32,
    pub twice_half_points: [i32; 2],
    pub confirmed_beats: Vec<usize>,
}

pub struct SiblingField {
    pub seed: u64,
    pub ply: u16,
    pub identity: [u8; 32],
    pub input: factual::Input,
    pub actions: Vec<SiblingAction>,
    pub draws: Vec<u64>,
    /// Mover-relative settled spread, indexed by physical deal, then action.
    pub spreads: Vec<Vec<i32>>,
}

#[derive(Deserialize)]
struct CatalogData {
    schema: String,
    revision: u64,
    max_exposures: u8,
    history: Vec<Publication>,
    batches: Vec<Entry>,
}
#[derive(Deserialize)]
struct Publication {
    directory: String,
    first_seed: u64,
    games: usize,
    config: String,
    receipt_sha256: String,
}
#[derive(Deserialize)]
struct Entry {
    generation: u32,
    source: String,
    split: String,
    manifest: PathBuf,
    sha256: String,
    rows: usize,
}
#[derive(Deserialize)]
struct Receipt {
    config: String,
    first_seed: u64,
    games: usize,
    generation: u32,
    source: String,
    target_sha256: String,
    game_sha256: String,
    proof_sha256: String,
    proof_node_limit: Option<u64>,
    parts: Vec<SplitReceipt>,
}
#[derive(Deserialize, Clone)]
struct SplitReceipt {
    split: String,
    rows: usize,
    groups: usize,
    manifest_sha256: String,
    sibling_meta: String,
    sibling_obs: String,
    prefix_tape: Option<prefix_tape::PrefixReceipt>,
}
#[derive(Deserialize)]
struct Target {
    seed: u64,
    ply: u16,
    split: String,
    identity: [u8; 32],
    packed: bool,
    policy_eligible: bool,
    factual_spread: i32,
    conditional_exact_spread: Option<i32>,
    proof_ply: Option<u16>,
    terminal: bool,
}
#[derive(Deserialize)]
struct FieldData {
    schema: String,
    seed: u64,
    ply: u16,
    identity: [u8; 32],
    policy_eligible: bool,
    board: Vec<u8>,
    rack: Rack,
    unseen: Rack,
    opponent_count: u8,
    scores: [i16; 2],
    bag: u8,
    scoreless: u8,
    obs_offset: usize,
    obs_stride: usize,
    actions: Vec<ActionData>,
    draws: Vec<u64>,
    spreads: Vec<Vec<i32>>,
}
#[derive(Deserialize)]
struct ActionData {
    key: Key,
    score: i32,
    twice_half_points: [i32; 2],
    confirmed_beats: Vec<usize>,
}

/// Active shards in catalog order. Pin the SHA before selecting a revision.
pub struct Catalog {
    pub revision: u64,
    pub shards: Vec<Shard>,
}
pub struct Shard {
    directory: PathBuf,
    split: String,
    publication: Publication,
    entry: Entry,
}
impl Shard {
    /// The receipt also binds the field metadata and observation bytes.
    pub fn digest(&self) -> &str {
        &self.publication.receipt_sha256
    }
    pub fn generation(&self) -> u32 {
        self.entry.generation
    }
    pub fn source(&self) -> &str {
        &self.entry.source
    }
    /// Physical games authenticated by the catalog publication.
    pub fn seed_range(&self) -> std::ops::Range<u64> {
        self.publication.first_seed..self.publication.first_seed + self.publication.games as u64
    }
}

fn checked(path: &Path, expected: &str) -> Result<Vec<u8>> {
    let raw = fs::read(path).with_context(|| path.display().to_string())?;
    ensure!(
        format!("{:x}", Sha256::digest(&raw)) == expected,
        "digest mismatch {}",
        path.display()
    );
    Ok(raw)
}
fn lines<T: for<'a> Deserialize<'a>>(bytes: &[u8]) -> impl Iterator<Item = Result<T>> + '_ {
    bytes
        .split(|&c| c == b'\n')
        .filter(|s| !s.is_empty())
        .map(|s| Ok(serde_json::from_slice(s)?))
}
impl Catalog {
    pub fn open(path: &Path, sha256: &str, split: &str) -> Result<Self> {
        Self::open_snapshot(
            path,
            sha256,
            split,
            path.parent().context("catalog directory")?,
        )
    }

    /// Archived catalog bytes use the same authenticated relative shard names
    /// as the live publication, even when the snapshot lives in a lineage.
    pub fn open_snapshot(path: &Path, sha256: &str, split: &str, root: &Path) -> Result<Self> {
        ensure!(matches!(split, "train" | "dev"));
        Self::load(path, sha256, split, root)
    }

    /// Resolve held-out publications for offline replay. Training catalogs expose train and dev.
    pub fn open_test_replay(path: &Path, sha256: &str) -> Result<Self> {
        Self::load(
            path,
            sha256,
            "test",
            path.parent().context("catalog directory")?,
        )
    }

    fn load(path: &Path, sha256: &str, split: &str, root: &Path) -> Result<Self> {
        let raw: CatalogData = serde_json::from_slice(&checked(path, sha256)?)?;
        ensure!(
            raw.schema == "square-stream-v1"
                && raw.revision == raw.history.len() as u64
                && raw.max_exposures == 2
        );
        let mut history = HashMap::new();
        let mut intervals = Vec::with_capacity(raw.history.len());
        for p in raw.history {
            ensure!(p.games > 0);
            intervals.push((
                p.first_seed,
                p.first_seed
                    .checked_add(p.games.try_into()?)
                    .context("seed interval overflow")?,
            ));
            let mut components = Path::new(&p.directory).components();
            ensure!(
                matches!(components.next(), Some(Component::Normal(_)))
                    && components.next().is_none()
            );
            ensure!(
                history.insert(p.directory.clone(), p).is_none(),
                "duplicate publication"
            );
        }
        intervals.sort_unstable();
        ensure!(
            intervals.windows(2).all(|pair| pair[0].1 <= pair[1].0),
            "overlapping physical seed intervals"
        );
        let mut entries = raw.batches;
        if split == "test" {
            // Test publications are kept outside the trainer's active batch list.
            // Resolve them from authenticated history without exposing them to training.
            entries.clear();
            let mut published: Vec<_> = history.values().collect();
            published.sort_by_key(|p| p.first_seed);
            for p in published {
                let receipt: Receipt = serde_json::from_slice(&checked(
                    &root.join(&p.directory).join("receipt.json"),
                    &p.receipt_sha256,
                )?)?;
                if let Some(part) = receipt
                    .parts
                    .iter()
                    .find(|s| s.split == "test" && s.groups > 0)
                {
                    entries.push(Entry {
                        generation: receipt.generation,
                        source: receipt.source.clone(),
                        split: split.into(),
                        manifest: Path::new(&p.directory).join(split).join("manifest.json"),
                        sha256: part.manifest_sha256.clone(),
                        rows: part.rows,
                    });
                }
            }
        }
        let mut shards = Vec::new();
        for entry in entries.into_iter().filter(|b| b.split == split) {
            ensure!(matches!(entry.source.as_str(), "static" | "d6" | "neural"));
            let directory = entry
                .manifest
                .components()
                .next()
                .context("missing batch directory")?;
            let directory = directory
                .as_os_str()
                .to_str()
                .context("invalid directory")?;
            let publication = history
                .remove(directory)
                .context("missing or repeated split publication")?;
            ensure!(entry.manifest == Path::new(directory).join(split).join("manifest.json"));
            shards.push(Shard {
                directory: root.join(directory),
                split: split.into(),
                publication,
                entry,
            });
        }
        Ok(Self {
            revision: raw.revision,
            shards,
        })
    }
}

impl FieldData {
    fn decode(
        self,
        lex: &Kwg,
        klv: &Klv,
        record: factual::Record,
        packed: &[u8],
        cursor: &mut usize,
    ) -> Result<SiblingField> {
        let input = record.input;
        ensure!(
            self.schema == "square-stream-siblings-v1" && self.policy_eligible && record.eligible
        );
        ensure!(
            self.seed == record.seed && self.ply == record.ply && self.identity == input.identity()
        );
        ensure!(
            self.board.as_slice() == input.board
                && self.rack == input.rack
                && self.unseen == input.unseen
                && self.bag == input.bag
                && self.opponent_count == input.opponent_count
                && self.scores == input.scores
                && self.scoreless == input.scoreless,
            "sibling public view differs from the played replay"
        );
        ensure!(
            self.obs_offset == *cursor && self.obs_stride == Observation::PACKED + 8,
            "invalid sibling offset"
        );
        let n = self.actions.len();
        let half = self.draws.len() / 2;
        ensure!(
            (2..=4).contains(&n)
                && (2..=128).contains(&half)
                && self.draws == terminal_draws(self.seed, self.ply.into(), half)
                && self.draws.iter().collect::<HashSet<_>>().len() == self.draws.len(),
            "invalid sibling field width or physical draw tape"
        );
        ensure!(
            self.spreads.len() == self.draws.len() && self.spreads.iter().all(|s| s.len() == n),
            "terminal spread matrix does not match the recorded actions and deals"
        );
        let mut halves = vec![[0; 2]; n];
        for (t, world) in self.spreads.iter().enumerate() {
            for (h, v) in halves.iter_mut().zip(world) {
                h[t % 2] += v.signum() + 1;
            }
        }
        let legal = generate(lex, &input.board, &[input.rack], usize::from(input.bag));
        let mut actions = Vec::<SiblingAction>::with_capacity(n);
        let mut encoded = Vec::with_capacity(self.obs_stride);
        for (i, a) in self.actions.into_iter().enumerate() {
            let m = legal
                .iter()
                .find(|m| Key::from(m.action) == a.key && m.score == a.score)
                .context("illegal sibling action or score")?;
            ensure!(
                actions.iter().all(|p| p.action != m.action),
                "duplicate sibling action"
            );
            ensure!(
                i != 0 || (record.played == m.action && i32::from(record.score) == m.score),
                "nominee differs from recorded mover"
            );
            let wins = (0..n)
                .filter(|&j| halves[i][0] > halves[j][0] && halves[i][1] > halves[j][1])
                .collect::<Vec<_>>();
            ensure!(
                a.twice_half_points == halves[i] && a.confirmed_beats == wins,
                "invalid split-half preferences"
            );
            let (observation, anchor, post_action_margin) =
                observation(lex, klv, &input, m.action, m.score.try_into()?)?;
            encoded.clear();
            observation.pack(&mut encoded);
            encoded.extend(anchor.to_le_bytes());
            encoded.extend((post_action_margin as f32).to_le_bytes());
            let end = cursor
                .checked_add(self.obs_stride)
                .context("offset overflow")?;
            ensure!(
                packed.get(*cursor..end) == Some(encoded.as_slice()),
                "sibling pre-refill observation differs from the replay"
            );
            *cursor = end;
            actions.push(SiblingAction {
                action: m.action,
                score: m.score,
                observation,
                anchor,
                post_action_margin,
                twice_half_points: halves[i],
                confirmed_beats: wins,
            });
        }
        Ok(SiblingField {
            seed: self.seed,
            ply: self.ply,
            identity: self.identity,
            input,
            actions,
            draws: self.draws,
            spreads: self.spreads,
        })
    }
}

#[derive(Deserialize)]
struct SettledManifest {
    schema: String,
    kwg: String,
    row_width: usize,
    rows: usize,
    split: String,
    parts: Vec<SettledPart>,
}
#[derive(Deserialize)]
struct SettledPart {
    file: String,
    rows: usize,
    sha256: String,
}

struct BoundRow {
    target: Target,
    nominee: Option<Vec<u8>>,
    afterboard_sha256: [u8; 32],
}
struct BoundSplit {
    receipt: Receipt,
    split: SplitReceipt,
    rows: Vec<BoundRow>,
}
impl Shard {
    fn bind(&self, excluded_seeds: &HashSet<u64>) -> Result<BoundSplit> {
        let dir = &self.directory;
        let published = &self.publication;
        let receipt: Receipt = serde_json::from_slice(&checked(
            &dir.join("receipt.json"),
            &published.receipt_sha256,
        )?)?;
        ensure!(
            receipt.first_seed == published.first_seed
                && receipt.games == published.games
                && receipt.config == published.config
                && receipt.generation == self.entry.generation
                && receipt.source == self.entry.source
        );
        let end = receipt
            .first_seed
            .checked_add(receipt.games.try_into()?)
            .context("invalid seed interval")?;
        let split_dir = dir.join(&self.split);
        let mut splits = receipt.parts.iter().filter(|p| p.split == self.split);
        let part = splits.next().context("missing sibling split")?;
        ensure!(
            splits.next().is_none()
                && part.manifest_sha256 == self.entry.sha256
                && part.rows == self.entry.rows
        );
        let manifest: SettledManifest = serde_json::from_slice(&checked(
            &split_dir.join("manifest.json"),
            &part.manifest_sha256,
        )?)?;
        const ROW: usize = 3296;
        ensure!(
            manifest.schema == "afterfield-settled-v1"
                && manifest.row_width == ROW
                && manifest.rows == part.rows
                && manifest.split == self.split
                && manifest.kwg == factual::GRAPH
                && manifest.parts.iter().map(|p| p.rows).sum::<usize>() == part.rows
        );
        let target_bytes = checked(&dir.join("targets.jsonl"), &receipt.target_sha256)?;
        let mut targets = Vec::new();
        for t in lines::<Target>(&target_bytes) {
            let t = t?;
            if t.split == self.split && t.packed {
                ensure!(
                    !excluded_seeds.contains(&t.seed),
                    "excluded physical seed {}",
                    t.seed
                );
                ensure!(
                    (receipt.first_seed..end).contains(&t.seed)
                        && if self.split == "train" {
                            t.seed % 10 < 8
                        } else {
                            t.seed % 10 == if self.split == "dev" { 8 } else { 9 }
                        }
                );
                targets.push(t);
            }
        }
        ensure!(targets.len() == manifest.rows);
        let mut rows = Vec::with_capacity(part.rows);
        let mut ordered = targets.into_iter();
        for (i, file) in manifest.parts.into_iter().enumerate() {
            ensure!(file.file == format!("part-{i:05}.bin"));
            let raw = checked(&split_dir.join(file.file), &file.sha256)?;
            ensure!(raw.len() == file.rows.checked_mul(ROW).context("bad settled size")?);
            for row in raw.chunks_exact(ROW) {
                let t = ordered.next().context("unbound factual row")?;
                ensure!(row[..8] == t.seed.to_le_bytes() && row[8..40] == t.identity);
                const FACTUAL: usize = 40 + Observation::PACKED + 8;
                let spread = f32::from_le_bytes(row[FACTUAL..FACTUAL + 4].try_into()?);
                ensure!(
                    spread == t.factual_spread as f32,
                    "packed outcome differs from factual target"
                );
                let nominee = t.policy_eligible.then(|| row[40..FACTUAL].to_vec());
                let afterboard_sha256 = Sha256::digest(&row[40..40 + Observation::PACKED]).into();
                rows.push(BoundRow {
                    target: t,
                    nominee,
                    afterboard_sha256,
                });
            }
        }
        ensure!(
            ordered.next().is_none()
                && rows.iter().filter(|r| r.target.policy_eligible).count() == part.groups
        );
        ensure!(receipt.source != "static" || part.groups == 0);
        Ok(BoundSplit {
            split: part.clone(),
            receipt,
            rows,
        })
    }
}

impl Shard {
    /// Verify a whole shard before adding any newly seen public field identities.
    /// The caller may retain shards by (split, digest) across catalog revisions.
    pub fn read(
        &self,
        lex: &Kwg,
        klv: &Klv,
        excluded_seeds: &HashSet<u64>,
        seen: &mut HashSet<[u8; 32]>,
    ) -> Result<Vec<SiblingField>> {
        let bound = self.bind(excluded_seeds)?;
        let part = bound.split;
        let receipt = bound.receipt;
        let dir = &self.directory;
        let split_dir = dir.join(&self.split);
        let mut expected = HashMap::new();
        for row in bound.rows {
            if let Some(nominee) = row.nominee {
                let t = row.target;
                ensure!(
                    expected
                        .insert((t.seed, t.ply), (t.identity, nominee))
                        .is_none()
                );
            }
        }
        let meta = checked(&split_dir.join("siblings.jsonl"), &part.sibling_meta)?;
        let packed = checked(&split_dir.join("siblings.bin"), &part.sibling_obs)?;
        let warm_path = dir.join("games.crabwarm");
        let mut roots = HashMap::new();
        if !expected.is_empty() {
            ensure!(factual::digest(&warm_path)? == receipt.game_sha256);
            for r in warm::read_observers(&warm_path)?
                .into_iter()
                .filter(|r| r.to_move && expected.contains_key(&(r.seed, r.ply)))
            {
                ensure!(
                    r.policy_eligible
                        && r.budget_worlds == 128
                        && r.policy
                            == if receipt.source == "d6" {
                                warm::CRAB_V0_SEARCH
                            } else {
                                warm::CHECKPOINT_A
                            }
                        && r.leg == 0
                        && r.fork_ply.is_none()
                        && r.split
                            == match self.split.as_str() {
                                "train" => 0,
                                "dev" => 1,
                                "test" => 2,
                                _ => unreachable!(),
                            }
                );
                let record = factual::decode(&factual::encode(&r, 0)?)?;
                ensure!(record.input.identity() == expected[&(r.seed, r.ply)].0);
                ensure!(roots.insert((r.seed, r.ply), record).is_none());
            }
            ensure!(roots.len() == expected.len());
        }
        let mut cursor = 0usize;
        let mut fields = Vec::with_capacity(part.groups);
        let mut shard_ids = HashSet::new();
        for f in lines::<FieldData>(&meta) {
            let f = f?;
            let k = (f.seed, f.ply);
            let record = roots
                .remove(&k)
                .context("sibling absent from eligible warm replay")?;
            let (id, nominee) = expected
                .remove(&k)
                .context("field absent from factual shard")?;
            ensure!(
                id == f.identity && !seen.contains(&id) && shard_ids.insert(id),
                "repeated or mismatched sibling identity"
            );
            ensure!(
                packed.get(
                    cursor
                        ..cursor
                            .checked_add(nominee.len())
                            .context("nominee offset overflow")?
                ) == Some(nominee.as_slice())
            );
            fields.push(f.decode(lex, klv, record, &packed, &mut cursor)?);
        }
        ensure!(
            fields.len() == part.groups
                && cursor == packed.len()
                && expected.is_empty()
                && roots.is_empty()
        );
        seen.extend(shard_ids);
        Ok(fields)
    }
}
