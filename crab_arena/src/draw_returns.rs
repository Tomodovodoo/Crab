//! Detached, once-per-game training targets for completed D2 self-play.
use crate::{
    cf_shard, factual,
    gen0::{self, Deal, PublicAction, Row, Stage2TargetsV1},
};
use anyhow::{Context, Result, ensure};
use crab_core::{
    klv::Klv,
    movegen::{Kwg, Prepared},
};
use crab_inference::spatial::{
    Precision,
    leaf::{BINS, LeafCritic, LeafCriticInput, LeafMove, LeafTarget, ReturnLabel},
};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::{
    fs,
    io::Write,
    path::{Path, PathBuf},
};
mod trajectory;

/// Publish without replacement. Flush the bytes and the name before allowing
/// the trainer to consume the label or refer to its EMA checkpoint.
fn publish_file(file: tempfile::NamedTempFile, dest: &Path) -> std::io::Result<()> {
    file.as_file().sync_all()?;
    #[cfg(windows)]
    {
        use std::{io, os::windows::ffi::OsStrExt};
        use windows_sys::Win32::Storage::FileSystem::{
            FILE_ATTRIBUTE_NORMAL, MOVEFILE_WRITE_THROUGH, MoveFileExW, SetFileAttributesW,
        };
        let wide = |p: &Path| -> io::Result<Vec<u16>> {
            let mut s: Vec<_> = p.as_os_str().encode_wide().collect();
            if s.contains(&0) {
                return Err(io::Error::from(io::ErrorKind::InvalidInput));
            }
            s.push(0);
            Ok(s)
        };
        let from = wide(file.path())?;
        let to = wide(dest)?;
        // Both UTF-16 paths remain alive through these calls. Leaving out
        // REPLACE_EXISTING preserves the winner on concurrent publication.
        unsafe {
            if SetFileAttributesW(from.as_ptr(), FILE_ATTRIBUTE_NORMAL) == 0 {
                return Err(io::Error::last_os_error());
            }
            if MoveFileExW(from.as_ptr(), to.as_ptr(), MOVEFILE_WRITE_THROUGH) == 0 {
                return Err(io::Error::last_os_error());
            }
        }
    }
    #[cfg(not(windows))]
    {
        file.persist_noclobber(dest).map_err(|e| e.error)?;
        fs::File::open(dest.parent().unwrap())?.sync_all()?;
    }
    Ok(())
}
pub fn pack(row: &Row, transpose: bool, k: &Kwg, l: &Klv) -> Result<(LeafCriticInput, LeafTarget)> {
    pack_searched(row, transpose, k, l, None)
}

fn leaf_history(row: &Row) -> [LeafMove; 2] {
    row.history.map(|h| match h {
        None => LeafMove::Missing,
        Some(e) => match e.action {
            PublicAction::Place(p) => LeafMove::Place(p, e.score),
            PublicAction::Pass => LeafMove::Pass,
            PublicAction::Exchange(n) => LeafMove::Exchange(n),
        },
    })
}

pub fn pack_searched(row: &Row, transpose: bool, k: &Kwg, l: &Klv, last_refill: Option<u8>) -> Result<(LeafCriticInput, LeafTarget)> {
    let mut oriented;
    let r = if transpose {
        oriented = row.clone();
        oriented.transpose();
        &oriented
    } else {
        row
    };
    let board = &r.board;
    let history = leaf_history(r);
    let prepared = Prepared::new(k, board);
    let input = if let Some(draw) = last_refill {
        ensure!(r.bag == 0, "last refill requires empty bag");
        LeafCriticInput::last_refill_afterboard(&prepared, board, r.kept, r.unassigned,
            r.scores, draw, r.scoreless, history, r.exchanges).map_err(anyhow::Error::msg)?
    } else if r.bag == 0 {
        // Proved at this ply, or played out by the late solver. Either way
        // both racks are complete and nothing is left to draw.
        ensure!(r.unassigned == [0; 27], "empty row without both racks");
        LeafCriticInput::empty_afterboard(
            &prepared,
            board,
            r.kept,
            r.scores,
            r.scoreless,
            history,
            r.exchanges,
            r.baseline(l) as f32,
        )
        .map_err(anyhow::Error::msg)?
    } else {
        LeafCriticInput::new(
            &prepared,
            board,
            r.kept,
            r.unassigned,
            r.scores,
            r.bag,
            r.scoreless,
            history,
            r.exchanges,
            r.baseline(l) as f32,
        )
    };
    Ok((
        input,
        LeafTarget {
            reply2: r.reply2.map(|e| (e.squares(), e.score)),
            spread: r.spread,
            reply: r.reply.map(|e| (e.squares(), e.score)),
        },
    ))
}

/// Project a played afterstate into the replying mover's view, as in
/// `greedy::reply::chooser_row`. Continuous games skip bag one, and their
/// bag-zero roots contain post-refill racks. Exclude terminal scoreless turns.
/// A move *draining* the bag still has a public pre-refill view.
pub fn pack_public(
    row: &Row,
    transpose: bool,
    k: &Kwg,
    l: &Klv,
    root_bag: u8,
) -> Result<Option<LeafCriticInput>> {
    use crab_core::player::{cutoff::{greedy::Leaf, joint::JointLeaf}, points};
    use crab_inference::spatial::leaf::{diagonal, transpose_history};

    if root_bag < 2 || row.scoreless >= 6 {
        return Ok(None);
    }
    let kept = row.kept[0];
    let mut history = leaf_history(row);
    let (used, placed) = match history[1] {
        LeafMove::Place(p, _) => (p.iter().filter(|&&s| s != 0).count(), true),
        LeafMove::Exchange(n) => (usize::from(n), false),
        LeafMove::Pass => (0, false),
        LeafMove::Missing => anyhow::bail!("missing mover action for public row"),
    };
    ensure!(used + kept.iter().map(|&n| usize::from(n)).sum::<usize>() == 7,
        "public row requires the mover's pre-refill leave");
    let drawn = if placed { root_bag.min(used as u8) } else { 0 };
    ensure!(root_bag <= 86 && root_bag - drawn == row.bag, "public row bag mismatch");

    // Reconstruct from public inventory alone. Neither the opposing keep
    // nor its contribution to the physical spread prior may reach this input.
    let board = if transpose {
        history = transpose_history(history);
        diagonal(&row.board)
    } else {
        row.board
    };
    let public = JointLeaf::pack(
        board, [Some(kept), None], 1, row.scores, row.scoreless, usize::from(row.bag), 0.,
    );
    let margin = row.scores[0] - row.scores[1];
    let spread = f64::from(margin) + if row.bag == 0 {
        // The entire last draw and the next player's rack are still pooled.
        let n = public.unseen.iter().map(|&v| usize::from(v)).sum::<usize>();
        ensure!(n == 7 + usize::from(drawn), "invalid last draw in public row");
        let mean = f64::from(points(&public.unseen)) / n as f64;
        7. * mean - f64::from(points(&kept)) - f64::from(drawn) * mean
    } else {
        f64::from(l.leave_value(&kept))
    };
    Ok(Some(LeafCriticInput::from_leaf(Leaf {
        public_choice: true,
        scores: row.scores,
        history,
        exchanges: row.exchanges,
        board: &board,
        prepared: &Prepared::new(k, &board),
        kept: public.kept,
        unassigned: public.unseen,
        margin: margin.try_into()?,
        bag: row.bag,
        scoreless: row.scoreless,
        native_spread: spread as f32,
        native_mp: 0., // The encoder takes the spread prior only.
    })))
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub struct TeacherRevision {
    pub generation: u32,
    pub optimizer_update: u64,
    pub checkpoint_sha256: String,
}

/// A short-lived immutable scoring copy. Construct it on the broker's CUDA
/// thread at a batch boundary. Drop it before resuming optimizer updates.
pub struct IngestionTeacher<'student> {
    model: LeafCritic,
    revision: TeacherRevision,
    // Keep the live optimizer borrowed until this admission window closes.
    student: std::marker::PhantomData<&'student mut LeafCritic>,
}

impl<'student> IngestionTeacher<'student> {
    pub fn snapshot(
        student: &'student mut LeafCritic,
        generation: u32,
        restored_updates: u64,
        checkpoint_dir: &Path,
    ) -> Result<Self> {
        ensure!(student.is_v2(), "draw returns require LeafV2");
        fs::create_dir_all(checkpoint_dir)?;
        let tmp = tempfile::NamedTempFile::new_in(checkpoint_dir)?;
        student.save_ema(tmp.path()).map_err(anyhow::Error::msg)?;
        let hash = factual::digest(tmp.path())?;
        let file = checkpoint_dir.join(format!("{hash}.bin"));
        match publish_file(tmp, &file) {
            Ok(_) => (),
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => {
                ensure!(factual::digest(&file)? == hash, "conflicting EMA snapshot");
            }
            Err(e) => return Err(e.into()),
        }
        let revision = TeacherRevision {
            generation,
            optimizer_update: restored_updates
                .checked_add(student.optimizer_updates())
                .context("optimizer update overflow")?,
            checkpoint_sha256: hash,
        };
        Ok(Self {
            model: LeafCritic::load(&file, Precision::F16).map_err(anyhow::Error::msg)?,
            revision,
            student: std::marker::PhantomData,
        })
    }
}

/// Admission schema. The weight on continuing past the next factual row
/// counts the tiles first shown by the step that leaves it.
pub const SCHEMA: &str = "draw-returns-revealed-v1";
/// Entries frozen under the first schema counted the tiles drawn by the
/// intervening action. Their stored labels are read as written.
const FROZEN_ACTION_SCHEMA: &str = "draw-returns-v1";

#[derive(Default, Clone, Copy)]
pub struct TrainingSwitches {
    pub use_draw_return: bool,
    pub spread_changes: bool,
    pub sibling_differences: bool,
}

#[derive(Clone, Copy)]
enum Unit {
    Position(usize),
    Siblings(usize),
}

/// A sampler may batch across games. A group is indivisible, so its root's
/// alternatives share physical orientation and a single student forward pass.
#[derive(Clone, Copy)]
pub struct TrainingUnit<'a> {
    game: &'a ReadyGame,
    unit: Unit,
}
impl ReadyGame {
    pub fn units(&self, siblings: bool) -> impl Iterator<Item = TrainingUnit<'_>> {
        self.deal
            .rows
            .iter()
            .enumerate()
            .filter(|(_, r)| r.depth != 1)
            .map(|(i, _)| Unit::Position(i))
            .chain(
                (0..if siblings {
                    self.side.siblings.len()
                } else {
                    0
                })
                    .map(Unit::Siblings),
            )
            .map(|unit| TrainingUnit { game: self, unit })
    }
}
impl TrainingUnit<'_> {
    pub fn rows(&self) -> usize {
        match self.unit {
            Unit::Position(_) => 1,
            Unit::Siblings(i) => self.game.side.siblings[i].arms.len(),
        }
    }
}

/// Diagnostic only. Squared norms of the pre-clip gradient of one logical
/// batch split by loss term, at the student's current weights. `value` is the
/// spread distribution, match-point and location terms of the factual rows,
/// `auxiliary` their reply and spread-change heads, `sibling` the common-world
/// contrast. Parts are computed in small physical pieces and summed on the host.
#[derive(Debug, Serialize)]
pub struct GradientShares {
    pub rows: usize,
    pub sibling_roots: usize,
    pub value_norm: f64,
    pub auxiliary_norm: f64,
    pub sibling_norm: f64,
    pub total_norm: f64,
    pub value_sibling_cosine: f64,
}

pub fn gradient_shares(
    student: &mut LeafCritic,
    units: &[(TrainingUnit<'_>, bool)],
    k: &Kwg,
    l: &Klv,
    physical: usize,
) -> Result<GradientShares> {
    let opt = TrainingSwitches { use_draw_return: true, spread_changes: true, sibling_differences: true };
    let batch = pack_cached_batch(units, k, l, opt)?;
    let (x, y, labels, roots) = (batch.inputs, batch.targets, batch.labels, batch.coverage.sibling_roots);
    let n = x.len();
    student.enable_change_heads().map_err(anyhow::Error::msg)?;
    let mut sum = |keep: &dyn Fn(usize) -> bool, value_only: bool| -> Result<Vec<f64>> {
        let mut total: Vec<f64> = Vec::new();
        let chosen: Vec<_> = (0..n).filter(|&i| keep(i)).collect();
        let mut first = 0;
        while first < chosen.len() {
            let mut end = (first + physical).min(chosen.len());
            // Never split a sibling group across two physical pieces.
            while end < chosen.len()
                && labels[chosen[end]].sibling.is_some_and(|(start, _, _)| start != chosen[end])
            {
                end -= 1;
            }
            ensure!(end > first, "sibling group exceeds the physical piece");
            let part = &chosen[first..end];
            let rows: Vec<_> = part.iter().map(|&i| x[i].clone()).collect();
            let targets: Vec<_> = part
                .iter()
                .map(|&i| LeafTarget {
                    spread: y[i].spread,
                    reply: if value_only { None } else { y[i].reply },
                    reply2: if value_only { None } else { y[i].reply2 },
                })
                .collect();
            let returns: Vec<_> = part
                .iter()
                .map(|&i| {
                    let mut t = labels[i].clone();
                    if value_only {
                        t.change = [None, None];
                    }
                    if let Some((start, _, _)) = &mut t.sibling {
                        *start = part.iter().position(|&j| j == *start).expect("whole group");
                    }
                    t
                })
                .collect();
            let g = student
                .return_gradient(&rows, &targets, &returns, n, roots)
                .map_err(anyhow::Error::msg)?;
            if total.is_empty() {
                total = vec![0.; g.len()];
            }
            ensure!(total.len() == g.len());
            for (a, b) in total.iter_mut().zip(g) {
                *a += f64::from(b);
            }
            first = end;
        }
        Ok(total)
    };
    let factual = sum(&|i| labels[i].sibling.is_none(), false)?;
    let value = sum(&|i| labels[i].sibling.is_none(), true)?;
    let sibling = sum(&|i| labels[i].sibling.is_some(), false)?;
    let dot = |a: &[f64], b: &[f64]| a.iter().zip(b).map(|(x, y)| x * y).sum::<f64>();
    let norm = |a: &[f64]| dot(a, a).sqrt();
    let auxiliary: Vec<_> = factual.iter().zip(&value).map(|(a, b)| a - b).collect();
    let total: Vec<_> = if sibling.is_empty() {
        factual.clone()
    } else {
        factual.iter().zip(&sibling).map(|(a, b)| a + b).collect()
    };
    Ok(GradientShares {
        rows: n,
        sibling_roots: roots,
        value_norm: norm(&value),
        auxiliary_norm: norm(&auxiliary),
        sibling_norm: norm(&sibling),
        total_norm: norm(&total),
        value_sibling_cosine: if sibling.is_empty() {
            0.
        } else {
            dot(&value, &sibling) / (norm(&value) * norm(&sibling)).max(1e-30)
        },
    })
}

pub fn train_cached_batch(
    student: &mut LeafCritic,
    units: &[(TrainingUnit<'_>, bool)],
    k: &Kwg,
    l: &Klv,
    opt: TrainingSwitches,
    lr: f32,
) -> Result<BatchCoverage> {
    pack_cached_batch(units, k, l, opt)?.train(student, lr)
}

pub struct PackedReturnBatch {
    inputs: Vec<LeafCriticInput>,
    targets: Vec<LeafTarget>,
    labels: Vec<ReturnLabel>,
    coverage: BatchCoverage,
    switches: TrainingSwitches,
}

/// Packing uses only immutable game data and may run ahead of CUDA dispatch.
pub fn pack_cached_batch(units: &[(TrainingUnit<'_>, bool)], k: &Kwg, l: &Klv,
    opt: TrainingSwitches) -> Result<PackedReturnBatch> {
    let n = units.iter().map(|(u, _)| u.rows()).sum::<usize>();
    let sibling_roots = units
        .iter()
        .filter(|(u, _)| matches!(u.unit, Unit::Siblings(_)))
        .count();
    ensure!((1..=256).contains(&n), "expected 1..256 cached afterstates");
    let mut x = Vec::with_capacity(n);
    let mut y = Vec::with_capacity(n);
    let mut labels = Vec::with_capacity(n);
    for &(u, transpose) in units {
        let start = x.len();
        let mut append = |i: usize, sibling: Option<(usize, usize, f32)>| -> Result<()> {
            let r = &u.game.deal.rows[i];
            let (input, mut target) = pack(r, transpose, k, l)?;
            let cached = &u.game.labels[i];
            let mut label = if opt.use_draw_return {
                cached.clone()
            } else {
                ReturnLabel::settled(r.spread)
            };
            label.change = if opt.spread_changes {
                cached.change
            } else {
                [None, None]
            };
            label.sibling = sibling;
            if sibling.is_some() {
                target.reply = None;
                target.reply2 = None;
                label.change = [None, None];
            }
            x.push(input);
            y.push(target);
            labels.push(label);
            Ok(())
        };
        match u.unit {
            Unit::Position(i) => append(i, None)?,
            Unit::Siblings(i) => {
                ensure!(
                    opt.sibling_differences,
                    "sampler supplied a disabled sibling group"
                );
                let arms = &u.game.side.siblings[i].arms;
                for a in arms {
                    append(
                        a.row_index as usize,
                        Some((start, arms.len(), a.root_mp as f32)),
                    )?;
                }
            }
        }
    }
    Ok(PackedReturnBatch {
        inputs: x, targets: y, labels, switches: opt,
        coverage: BatchCoverage { factual_or_cutoff_rows: units.len()-sibling_roots, sibling_roots,
            sibling_arms: n-(units.len()-sibling_roots) },
    })
}

impl PackedReturnBatch {
    pub fn train(self, student: &mut LeafCritic, lr: f32) -> Result<BatchCoverage> {
        let opt = self.switches;
        if opt.spread_changes {
            student.enable_change_heads().map_err(anyhow::Error::msg)?;
        }
        if opt.use_draw_return || opt.spread_changes || opt.sibling_differences {
            student.enqueue_returns(&self.inputs, &self.targets, &self.labels, lr)
        } else {
            student.enqueue_train(&self.inputs, &self.targets, lr)
        }.map_err(anyhow::Error::msg)?;
        if opt.sibling_differences && self.coverage.sibling_roots == 0 {
            static FIRST: std::sync::Once = std::sync::Once::new();
            FIRST.call_once(|| eprintln!("sibling_differences=true batch_sibling_roots=0; this batch applied no sibling loss"));
        }
        Ok(self.coverage)
    }
}

/// Sum these in the trainer's reporting window before attributing an effect
/// to the sibling objective; enabling the switch does not create contrasts.
#[derive(Debug, Serialize)]
pub struct BatchCoverage {
    pub factual_or_cutoff_rows: usize,
    pub sibling_roots: usize,
    pub sibling_arms: usize,
}

// Hash the entire original manifest as well as the frame. Equal row bytes
// produced by a different actor or search seed are different evidence.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct Admission {
    pub schema: String,
    pub generation: u32,
    pub seed: u64,
    pub leg: u8,
    pub manifest_sha256: String,
    pub raw_sha256: String,
    pub teacher: TeacherRevision,
    pub half_life: f32,
    pub scoring_seed: u64,
}

#[derive(Serialize, Deserialize)]
struct StoredLabel {
    pmf: Vec<f32>,
    location: f32,
    change: [Option<f32>; 2],
}

pub struct ReadyGame {
    pub admission: Admission,
    deal: Deal,
    side: Stage2TargetsV1,
    labels: Vec<ReturnLabel>,
}

struct RawGame {
    manifest: crate::stage2_raw::RawGameManifest,
    manifest_sha256: String,
    deal: Deal,
    side: Stage2TargetsV1,
}

fn sha(bytes: &[u8]) -> String {
    format!("{:x}", Sha256::digest(bytes))
}

impl RawGame {
    fn open(dir: &Path) -> Result<Self> {
        let bytes = fs::read(dir.join("manifest.json"))?;
        let m: crate::stage2_raw::RawGameManifest = serde_json::from_slice(&bytes)?;
        ensure!(
            m.schema == "stage2-raw-game-v1"
                && m.leg == 0
                && m.shard.games == 1
                && m.shard.first == m.seed
                && m.shard.stage2_targets_v1
                && m.shard.second_events
                && m.kwg_sha256 == factual::GRAPH
                && m.klv_sha256 == gen0::KLV_SHA256,
            "incompatible self-play publication"
        );
        ensure!(
            dir.ends_with(PathBuf::from(m.generation.to_string()).join(m.seed.to_string())),
            "raw path and game identity disagree"
        );
        ensure!(
            gen0::split(m.seed) == 0,
            "held-out game cannot enter the training ledger"
        );
        let (deal, side) = m
            .shard
            .read_with_targets(dir)?
            .pop()
            .context("missing game")?;
        ensure!(
            deal.factual_turns > 0 && !deal.rows.is_empty(),
            "empty self-play game"
        );
        Ok(Self {
            manifest: m,
            manifest_sha256: sha(&bytes),
            deal,
            side: side.context("missing refill trace")?,
        })
    }
    fn eligible_path(&self, ledger: &Path) -> PathBuf {
        ledger
            .join(self.manifest.generation.to_string())
            .join(format!(
                "{}-{}.returns",
                self.manifest.seed, self.manifest.leg
            ))
    }
    fn read_admission(self, path: &Path) -> Result<ReadyGame> {
        let (mut raw, labels, a) = self.read_frozen(path)?;
        let m = &raw.manifest;
        let eligible = m.policy_eligible.as_deref().unwrap_or(&[]);
        ensure!(m.policy_eligible.is_none() || eligible.len() == raw.deal.factual_turns as usize);
        for row in &mut raw.deal.rows {
            let ply = usize::from(row.ply);
            if eligible.get(ply) != Some(&true) { row.reply = None; }
            if eligible.get(ply + 1) != Some(&true) { row.reply2 = None; }
        }
        Ok(ReadyGame {
            admission: a,
            deal: raw.deal,
            side: raw.side,
            labels,
        })
    }

    /// The stored labels beside the unmasked published rows.
    fn read_frozen(self, path: &Path) -> Result<(Self, Vec<ReturnLabel>, Admission)> {
        let mut bytes = fs::read(path)?;
        ensure!(bytes.len() >= 32, "truncated target cache");
        let checksum = bytes.split_off(bytes.len() - 32);
        ensure!(
            Sha256::digest(&bytes)[..] == checksum[..],
            "target cache checksum"
        );
        let mut reader = &bytes[..];
        let a: Admission = cf_shard::read(&mut reader)?;
        let m = &self.manifest;
        ensure!(
            [SCHEMA, FROZEN_ACTION_SCHEMA].contains(&a.schema.as_str())
                && (a.generation, a.seed, a.leg) == (m.generation, m.seed, m.leg)
                && a.manifest_sha256 == self.manifest_sha256
                && a.raw_sha256 == m.shard.sha256,
            "conflicting raw identity or lineage for eligible game"
        );
        let mut labels = Vec::with_capacity(self.deal.rows.len());
        for _ in &self.deal.rows {
            let t: StoredLabel = cf_shard::read(&mut reader)?;
            let pmf: [f32; BINS] = t
                .pmf
                .try_into()
                .map_err(|_| anyhow::anyhow!("target PMF width"))?;
            ensure!(
                pmf.iter().all(|v| v.is_finite() && *v >= 0.)
                    && (pmf.iter().sum::<f32>() - 1.).abs() < 1e-4
                    && t.location.is_finite()
                    && t.change.iter().flatten().all(|x| x.is_finite()),
                "invalid cached label"
            );
            labels.push(ReturnLabel {
                pmf,
                location: t.location,
                change: t.change,
                sibling: None,
                searched: None,
            });
        }
        ensure!(reader.is_empty(), "target cache row count");
        Ok((self, labels, a))
    }
}

/// The durable file is both target and eligibility record. Its name is unique
/// for the lifetime of the trainer lineage. Never prune it with the sampling
/// window. Failed scoring or a partial temporary file exposes no game.
pub struct ReturnInbox {
    ledger: PathBuf,
}

fn score_factual(
    deal: &Deal,
    mut score_batch: impl FnMut(&[&Row]) -> Result<Vec<ReturnLabel>>,
) -> Result<Vec<ReturnLabel>> {
    let rows: Vec<_> = deal.rows.iter().filter(|r| r.depth == 0).collect();
    let mut preds = Vec::with_capacity(rows.len());
    for batch in rows.chunks(64) {
        let scored = score_batch(batch)?;
        ensure!(
            scored.len() == batch.len(),
            "teacher batch lost factual row alignment"
        );
        preds.extend(scored);
    }
    Ok(preds)
}
impl ReturnInbox {
    pub fn new(ledger: PathBuf) -> Self {
        Self { ledger }
    }
    pub fn read(&self, raw_dir: &Path) -> Result<ReadyGame> {
        let raw = RawGame::open(raw_dir)?;
        let path = raw.eligible_path(&self.ledger);
        raw.read_admission(&path)
    }

    pub fn admit(
        &self,
        raw_dir: &Path,
        teacher: &IngestionTeacher<'_>,
        k: &Kwg,
        l: &Klv,
        half_life: f32,
    ) -> Result<ReadyGame> {
        self.admit_with(raw_dir, &teacher.revision, half_life, |deal| {
            score_factual(deal, |batch| {
                let x = batch
                    .iter()
                    .map(|r| pack(r, false, k, l).map(|p| p.0))
                    .collect::<Result<Vec<_>>>()?;
                let predictions = teacher.model.predict(&x).map_err(anyhow::Error::msg)?;
                ensure!(predictions.len() == x.len());
                Ok(predictions
                    .into_iter()
                    .map(|p| ReturnLabel {
                        pmf: p.pmf,
                        location: p.spread,
                        change: [None; 2],
                        sibling: None,
                        searched: None,
                    })
                    .collect())
            })
        })
    }

    /// Carry a frozen admission over to a republished copy of the same game
    /// whose only difference is added played empty-bag rows. Every original
    /// label is copied unchanged under the original teacher revision. A played
    /// empty row gets the point mass at its recorded settlement, which is what
    /// the reader assigns it without consulting a teacher. Both the source
    /// ledger and the source game stay as they are.
    pub fn carry_over(&self, old_raw: &Path, new_raw: &Path, target: &ReturnInbox) -> Result<ReadyGame> {
        let old = RawGame::open(old_raw)?;
        let frozen = old.eligible_path(&self.ledger);
        let old = old.read_frozen(&frozen)?;
        let new = RawGame::open(new_raw)?;
        let (a, b) = (&old.0.manifest, &new.manifest);
        ensure!(
            (a.generation, a.seed, a.leg, &a.actor_checkpoint_sha256, &a.producer_binary_sha256, a.search_seed)
                == (b.generation, b.seed, b.leg, &b.actor_checkpoint_sha256, &b.producer_binary_sha256, b.search_seed)
                && a.policy_eligible == b.policy_eligible
                && old.0.side.refill_counts == new.side.refill_counts,
            "republished game has a different lineage"
        );
        let bytes = |r: &Row| -> Result<Vec<u8>> { Ok(bincode::serialize(&(r, r.reply2))?) };
        let played = |r: &Row| r.depth == 0 && r.bag == 0 && r.proof_ply != Some(r.ply);
        let mut source = old.0.deal.rows.iter().zip(&old.1);
        let mut labels = Vec::with_capacity(new.deal.rows.len());
        let mut index = Vec::with_capacity(old.0.deal.rows.len());
        for (i, r) in new.deal.rows.iter().enumerate() {
            if played(r) {
                labels.push(ReturnLabel::settled(r.spread));
                continue;
            }
            let (before, label) = source.next().context("republished game lost a row")?;
            ensure!(bytes(before)? == bytes(r)?, "republished game changed a row");
            index.push(i as u32);
            labels.push(label.clone());
        }
        ensure!(source.next().is_none(), "republished game lost a row");
        // Sibling arms may only have moved with their rows.
        ensure!(
            old.0.side.siblings.len() == new.side.siblings.len()
                && old.0.side.siblings.iter().zip(&new.side.siblings).all(|(x, y)| {
                    (x.root_ply, x.root_seat, x.common_worlds) == (y.root_ply, y.root_seat, y.common_worlds)
                        && x.arms.len() == y.arms.len()
                        && x.arms.iter().zip(&y.arms).all(|(p, q)| {
                            index[p.row_index as usize] == q.row_index
                                && p.root_mp.to_bits() == q.root_mp.to_bits()
                        })
                }),
            "republished game changed a sibling group"
        );
        let admission = Admission {
            manifest_sha256: new.manifest_sha256.clone(),
            raw_sha256: new.manifest.shard.sha256.clone(),
            ..old.2
        };
        let path = new.eligible_path(&target.ledger);
        if !path.try_exists()? {
            write_admission(&path, &admission, labels)?;
        }
        new.read_admission(&path)
    }

    fn admit_with(
        &self,
        raw_dir: &Path,
        teacher: &TeacherRevision,
        half_life: f32,
        score: impl FnOnce(&Deal) -> Result<Vec<ReturnLabel>>,
    ) -> Result<ReadyGame> {
        ensure!(half_life.is_finite() && half_life > 0.);
        let raw = RawGame::open(raw_dir)?;
        let path = raw.eligible_path(&self.ledger);
        if path.try_exists()? {
            return raw.read_admission(&path);
        }
        let predictions = score(&raw.deal)?;
        for p in &predictions {
            ensure!(
                p.location.is_finite()
                    && p.pmf.iter().all(|&v| v.is_finite() && v >= 0.)
                    && (p.pmf.iter().sum::<f32>() - 1.).abs() < 1e-4,
                "invalid teacher output"
            );
        }
        let labels = trajectory::trajectory(
            &raw.deal,
            Some(&predictions),
            Some(&raw.side.refill_counts),
            half_life,
        )?;
        let m = &raw.manifest;
        let admission = Admission {
            schema: SCHEMA.into(),
            generation: m.generation,
            seed: m.seed,
            leg: m.leg,
            raw_sha256: m.shard.sha256.clone(),
            manifest_sha256: raw.manifest_sha256.clone(),
            teacher: teacher.clone(),
            half_life,
            scoring_seed: 0,
        }; // Deterministic untransposed inference.
        write_admission(&path, &admission, labels)?;
        raw.read_admission(&path)
    }
}

fn write_admission(path: &Path, admission: &Admission, labels: Vec<ReturnLabel>) -> Result<()> {
    let mut bytes = Vec::new();
    cf_shard::frame(&mut bytes, admission)?;
    for t in labels {
        cf_shard::frame(
            &mut bytes,
            &StoredLabel {
                pmf: t.pmf.to_vec(),
                location: t.location,
                change: t.change,
            },
        )?;
    }
    let digest = Sha256::digest(&bytes);
    let parent = path.parent().unwrap();
    fs::create_dir_all(parent)?;
    let mut tmp = tempfile::NamedTempFile::new_in(parent)?;
    tmp.write_all(&bytes)?;
    tmp.write_all(&digest)?;
    match publish_file(tmp, path) {
        Ok(_) => Ok(()),
        Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => Ok(()),
        Err(e) => Err(e.into()),
    }
}

#[cfg(test)]
mod tests;
