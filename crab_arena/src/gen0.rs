//! Physical Gen-0 afterboards. Each record belongs to one original deal.
//! Scores, kept leaves, exchange counts and the signed target are last-mover first.
use crate::{cf_shard, factual, seed_domains};
use anyhow::{Context, Result, ensure};
use crab_core::{Rack, klv::Klv, movegen::Action};
use serde::{Deserialize, Serialize};
use std::{
    fs,
    io::{BufReader, Read, Write},
    path::Path,
};

pub const SCHEMA: &str = "gen0-physical-v1";
pub const KLV_SHA256: &str = "8ff8db0d2eacf3482041e6dd51957bdc0ccc777184f91ea29d868c253c45fa03";
pub const PRICE_SEED: u64 = 6_450_100_000_000_000_000;
pub const TRAIN_SEED: u64 = 6_450_200_000_000_000_000;
pub const STAGE15_SEED: u64 = 6_450_250_000_000_000_000;
pub const STAGE15_GAMES: usize = 500_000;
// The gate and held-out seeds are private (`crate::seed_domains`): "gen0/match" for
// gate 1, "gen0/screen" for the gate screen and "gen0/final" for the final panel.
pub const FINAL_DEALS: usize = 4096;

pub fn match_seed() -> Result<u64> {
    seed_domains::get("gen0/match")
}

pub fn screen_seed() -> Result<u64> {
    seed_domains::get("gen0/screen")
}

pub fn require_final_seed() -> Result<u64> {
    seed_domains::get("gen0/final")
}

/// The held-out final panel's first seed, when this machine holds the private file.
/// Without it there is no final panel to protect.
pub fn final_seed() -> Option<u64> {
    static FINAL: std::sync::OnceLock<Option<u64>> = std::sync::OnceLock::new();
    *FINAL.get_or_init(|| require_final_seed().ok())
}

pub fn in_final(seed: u64) -> bool {
    final_seed().is_some_and(|f| (f..f + FINAL_DEALS as u64).contains(&seed))
}
pub const SCHEMA_V2: &str = "leaf-physical-v2";

pub fn pin_workstation() -> Result<()> {
    #[cfg(windows)]
    {
        use windows_sys::Win32::System::Threading::{GetCurrentProcess, SetProcessAffinityMask};
        if unsafe { SetProcessAffinityMask(GetCurrentProcess(), 0x555555) } == 0 {
            return Err(std::io::Error::last_os_error().into());
        }
        Ok(())
    }
    #[cfg(not(windows))]
    anyhow::bail!("registered windows use the pinned 12-core workstation")
}

pub fn split(seed: u64) -> usize {
    if in_final(seed) {
        return 2;
    }
    match seed % 10 {
        8 => 1,
        9 => 2,
        _ => 0,
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum PublicAction {
    Place([u16; 7]),
    Exchange(u8),
    Pass,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Event {
    pub action: PublicAction,
    pub score: i32,
}

impl Event {
    pub fn new(action: Action, score: i32) -> Self {
        Self {
            action: match action {
                Action::Place(p) => PublicAction::Place(p),
                Action::Exchange(r) => PublicAction::Exchange(r.iter().sum()),
                Action::Pass => PublicAction::Pass,
            },
            score,
        }
    }

    fn transpose(&mut self) {
        if let PublicAction::Place(slots) = &mut self.action {
            let n = slots.iter().take_while(|s| **s != 0).count();
            for slot in &mut slots[..n] {
                let q = (*slot >> 6) - 1;
                *slot = ((q % 15 * 15 + q / 15 + 1) << 6) | (*slot & 63);
            }
            slots[..n].sort_unstable();
        }
    }

    pub fn squares(&self) -> [u8; 225] {
        let mut y = [0; 225];
        if let PublicAction::Place(slots) = self.action {
            for s in slots.into_iter().take_while(|&s| s != 0) {
                y[usize::from((s >> 6) - 1)] = 1;
            }
        }
        y
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Row {
    pub ply: u16,
    /// Zero for a factual game, otherwise the sampled D4/D6 depth.
    pub depth: u8,
    #[serde(with = "board_sequence")]
    pub board: [u8; 225],
    pub kept: [Rack; 2],
    pub unassigned: Rack,
    pub scores: [i32; 2],
    pub bag: u8,
    pub scoreless: u8,
    pub history: [Option<Event>; 2],
    pub exchanges: [u16; 2],
    pub reply: Option<Event>,
    // A separate frame carries the optional second events in v2 shards.
    #[serde(skip)]
    pub reply2: Option<Event>,
    /// The single source of truth for both value heads, before augmentation.
    pub spread: i32,
    /// Absolute ply count reached at the first subsequent replayed certificate.
    pub proof_ply: Option<u16>,
}

// Both shard versions encode the board as a length-prefixed sequence.
mod board_sequence {
    use serde::{Deserialize, Deserializer, Serialize, Serializer};

    pub fn serialize<S: Serializer>(board: &[u8; 225], s: S) -> Result<S::Ok, S::Error> {
        board.as_slice().serialize(s)
    }

    pub fn deserialize<'de, D: Deserializer<'de>>(d: D) -> Result<[u8; 225], D::Error> {
        Vec::<u8>::deserialize(d)?.try_into().map_err(|v: Vec<u8>| {
            serde::de::Error::invalid_length(v.len(), &"225 board squares")
        })
    }
}

impl Row {
    pub fn transpose(&mut self) {
        for r in 0..15 {
            for c in 0..r {
                self.board.swap(15 * r + c, 15 * c + r);
            }
        }
        for event in self
            .history
            .iter_mut()
            .chain([&mut self.reply, &mut self.reply2])
            .flatten()
        {
            event.transpose();
        }
    }

    pub fn baseline(&self, klv: &Klv) -> f64 {
        if self.bag == 0 {
            use crab_core::player::points;
            return f64::from(
                self.scores[0] - self.scores[1] + points(&self.kept[1]) - points(&self.kept[0]),
            );
        }
        f64::from(self.scores[0] - self.scores[1]) + f64::from(klv.leave_value(&self.kept[0]))
            - f64::from(klv.leave_value(&self.kept[1]))
    }
}

#[derive(Serialize, Deserialize)]
pub struct Deal {
    pub seed: u64,
    pub handicap: i32,
    pub rows: Vec<Row>,
    /// Replayed exact spread, WDL only, incomplete.
    pub proofs: [u32; 3],
    pub explored_turns: u32,
    pub factual_turns: u32,
}

#[derive(Debug, Serialize, Deserialize)]
pub struct Stage2TargetsV1 {
    pub refill_counts: Vec<u8>,
    pub siblings: Vec<SiblingGroupV1>,
}

#[derive(Debug, Serialize, Deserialize)]
pub struct SiblingGroupV1 {
    pub root_ply: u16,
    pub root_seat: u8,
    pub common_worlds: u32,
    pub independent_of_selection: bool,
    pub arms: Vec<SiblingArmV1>,
}

#[derive(Debug, Serialize, Deserialize)]
pub struct SiblingArmV1 {
    pub row_index: u32,
    pub root_mp: f64,
}

impl Stage2TargetsV1 {
    pub fn validate(&self, deal: &Deal) -> Result<()> {
        ensure!(self.refill_counts.len() == deal.factual_turns as usize
            && self.refill_counts.iter().all(|&n| n <= 7), "invalid refill counts");
        let mut roots = std::collections::BTreeSet::new();
        let mut used = vec![false; deal.rows.len()];
        for g in &self.siblings {
            ensure!(roots.insert(g.root_ply) && u32::from(g.root_ply) < deal.factual_turns
                && g.root_seat == (g.root_ply % 2) as u8 && g.common_worlds > 0
                && g.independent_of_selection && (2..=4).contains(&g.arms.len()), "invalid sibling group");
            for arm in &g.arms {
                let idx = arm.row_index as usize;
                let row = deal.rows.get(idx).context("invalid sibling reference")?;
                ensure!(row.depth == 1 && row.ply.checked_sub(1) == Some(g.root_ply)
                    && !used[idx] && (0.0..=1.0).contains(&arm.root_mp), "invalid sibling arm");
                used[idx] = true;
            }
        }
        ensure!(deal.rows.iter().zip(used).all(|(r,u)| (r.depth == 1) == u), "orphan sibling row");
        Ok(())
    }
}

#[derive(Serialize, Deserialize)]
pub struct Shard {
    #[serde(default)]
    pub second_events: bool,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub stage2_targets_v1: bool,
    pub first: u64,
    pub games: usize,
    pub rows: [usize; 3],
    pub sha256: String,
}

impl Shard {
    pub fn name(first: u64) -> String {
        format!("deal-{first}.bin")
    }

    pub fn read(&self, dir: &Path) -> Result<Vec<Deal>> {
        ensure!(!self.stage2_targets_v1, "Stage 2 shards require read_with_targets");
        Ok(self.read_with_targets(dir)?.into_iter().map(|(d, _)| d).collect())
    }

    pub fn read_with_targets(&self, dir: &Path) -> Result<Vec<(Deal, Option<Stage2TargetsV1>)>> {
        let path = dir.join(Self::name(self.first));
        ensure!(
            factual::digest(&path)? == self.sha256,
            "shard hash {}",
            self.first
        );
        let mut reader = BufReader::new(fs::File::open(path)?);
        let mut counts = [0; 3];
        let mut deals = Vec::with_capacity(self.games);
        for i in 0..self.games {
            let mut d: Deal = cf_shard::read(&mut reader)?;
            if self.second_events {
                let events: Vec<Option<Event>> = cf_shard::read(&mut reader)?;
                ensure!(events.len() == d.rows.len(), "second-event count");
                for (row, event) in d.rows.iter_mut().zip(events) {
                    row.reply2 = event;
                }
            }
            ensure!(d.seed == self.first + i as u64, "deal ordering");
            counts[split(d.seed)] += d.rows.len();
            let targets = if self.stage2_targets_v1 {
                let t: Stage2TargetsV1 = cf_shard::read(&mut reader)?;
                t.validate(&d)?;
                Some(t)
            } else { None };
            deals.push((d, targets));
        }
        ensure!(
            counts == self.rows && reader.read(&mut [0])? == 0,
            "shard length"
        );
        Ok(deals)
    }
}

pub fn write_game(w: &mut impl Write, d: &Deal, second_events: bool) -> Result<()> {
    write_game_with_targets(w, d, second_events, None)
}

pub fn write_game_with_targets(w: &mut impl Write, d: &Deal, second_events: bool,
    targets: Option<&Stage2TargetsV1>) -> Result<()> {
    if let Some(t) = targets { t.validate(d)?; }
    cf_shard::frame(w, d)?;
    if second_events {
        cf_shard::frame(w, &d.rows.iter().map(|r| r.reply2).collect::<Vec<_>>())?;
    }
    if let Some(t) = targets { cf_shard::frame(w, t)?; }
    Ok(())
}

#[derive(Clone, Copy, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct ProducerOptions {
    pub include_d2: bool,
    pub cutoff_top: Option<usize>,
    pub clean_opening_percent: u8,
    pub clean: bool,
    pub empty: bool,
    pub reply2: bool,
}

impl ProducerOptions {
    pub fn stage15(&self) -> bool {
        self.clean && self.empty && self.reply2 && self.include_d2 && self.cutoff_top == Some(16)
    }
}

#[derive(Serialize, Deserialize)]
pub struct Corpus {
    pub schema: String,
    #[serde(default)]
    pub options: ProducerOptions,
    pub first: u64,
    pub games: usize,
    pub kwg: String,
    pub klv: String,
    pub producer: String,
    pub shards: Vec<Shard>,
}

impl Corpus {
    pub fn warm_start(&self) -> bool {
        self.first == STAGE15_SEED && (100_000..=101_000).contains(&self.games)
            && self.options.stage15() && self.schema == SCHEMA_V2
    }

    pub fn open(dir: &Path, klv: &Path, pricing: bool) -> Result<Self> {
        let c: Self = serde_json::from_slice(&fs::read(dir.join("manifest.json"))?)?;
        ensure!(
            (c.schema == SCHEMA || c.schema == SCHEMA_V2)
                && c.kwg == factual::GRAPH
                && c.klv == KLV_SHA256
                && c.klv == factual::digest(klv)?,
            "incompatible corpus"
        );
        if pricing {
            ensure!(
                c.first == PRICE_SEED && (c.games == 1024 || (c.games == 3072 && c.options.stage15())),
                "expected Stage 1A pricing corpus"
            );
        } else {
            ensure!(
                (c.first == TRAIN_SEED && (200_000..=250_000).contains(&c.games))
                    || (c.first == STAGE15_SEED && (c.games == STAGE15_GAMES || c.warm_start())
                        && c.schema == SCHEMA_V2 && c.options.stage15()
                        && c.shards.iter().all(|s| s.second_events)),
                "production deals"
            );
        }
        let mut next = c.first;
        let mut rows = 0usize;
        for s in &c.shards {
            ensure!(
                (s.first == next || (c.warm_start() && s.first >= next)) && (1..=64).contains(&s.games),
                "noncontiguous shard"
            );
            next = s.first
                .checked_add(s.games as u64)
                .context("deal interval overflow")?;
            rows += s.rows[0];
        }
        ensure!(
            c.shards.iter().map(|s| s.games).sum::<usize>() == c.games &&
            (if c.warm_start() { next <= STAGE15_SEED + STAGE15_GAMES as u64 && rows > 0 }
             else { next == c.first + c.games as u64 && (pricing || rows >= 3_000_000) }),
            "incomplete corpus"
        );
        Ok(c)
    }
}

/// Publish intact dual-event shards after an operator-requested producer stop.
/// The receipt distinguishes a truncated worker's last frame from malformed data.
pub fn publish_warm(staging: &Path, sample: &Path, producer: &Path, out: &Path) -> Result<()> {
    use std::io::Cursor;
    ensure!(!out.exists());
    let mut corpus: Corpus = serde_json::from_slice(&fs::read(sample.join("manifest.json"))?)?;
    ensure!(corpus.first == PRICE_SEED && corpus.options.stage15()
        && corpus.producer == factual::digest(producer)?);
    corpus.first = STAGE15_SEED;
    corpus.games = 0;
    corpus.shards.clear();
    let temp = tempfile::tempdir_in(out.parent().context("missing parent")?)?;
    let mut proofs = [0u64;3];
    let mut proof_rows = 0usize;
    let mut empty_rows = 0usize;
    let mut splits = [0usize;3];
    let mut incomplete = vec![];
    let mut paths: Vec<_> = fs::read_dir(staging)?.map(|e| e.map(|e| e.path())).collect::<std::io::Result<_>>()?;
    paths.sort();
    for path in paths {
        let name = path.file_name().and_then(|n| n.to_str()).context("shard filename")?;
        let first: u64 = name.strip_prefix("deal-").and_then(|s| s.strip_suffix(".bin")).context("unexpected file")?.parse()?;
        ensure!(first >= STAGE15_SEED && first+64 <= STAGE15_SEED+STAGE15_GAMES as u64 && (first-STAGE15_SEED)%64==0);
        let data = fs::read(&path)?;
        let mut reader = Cursor::new(data.as_slice());
        let mut rows = [0usize;3];
        let mut shard_proofs = [0u64;3];
        let mut exact_rows = 0;
        let mut empty = 0;
        let mut games = 0;
        for i in 0..64 {
            let pair = (|| -> Result<(Deal,Vec<Option<Event>>)> {
                Ok((cf_shard::read(&mut reader)?, cf_shard::read(&mut reader)?))
            })();
            let (d, events) = match pair {
                Ok(pair) => pair,
                Err(e) if e.downcast_ref::<std::io::Error>().is_some_and(|v| v.kind()==std::io::ErrorKind::UnexpectedEof) => break,
                Err(e) => return Err(e.context(path.display().to_string())),
            };
            ensure!(d.seed == first+i && events.len() == d.rows.len());
            rows[split(d.seed)] += d.rows.len();
            for (p,n) in shard_proofs.iter_mut().zip(d.proofs) { *p += u64::from(n); }
            exact_rows += d.rows.iter().filter(|r| r.proof_ply.is_some()).count();
            empty += d.rows.iter().filter(|r| r.bag==0 && r.proof_ply==Some(r.ply)).count();
            games += 1;
        }
        if games < 64 {
            incomplete.push((first,games));
            continue;
        }
        ensure!(reader.position() == data.len() as u64);
        fs::copy(&path, temp.path().join(name))?;
        let sha256 = factual::digest(&temp.path().join(name))?;
        corpus.shards.push(Shard {second_events:true,stage2_targets_v1:false,first,games,rows,sha256});
        corpus.games += games;
        for (sum,n) in splits.iter_mut().zip(rows) { *sum += n; }
        for (sum,n) in proofs.iter_mut().zip(shard_proofs) { *sum += n; }
        proof_rows += exact_rows;
        empty_rows += empty;
    }
    ensure!(corpus.warm_start() && incomplete.len()<=12);
    let manifest = temp.path().join("manifest.json");
    fs::write(&manifest,serde_json::to_vec_pretty(&corpus)?)?;
    let receipt = serde_json::json!({"games":corpus.games,"physical_rows_train_dev_test":splits,
        "exact_wdl_only_incomplete":proofs,"rows_with_verified_proof":proof_rows,"exact_empty_rows":empty_rows,
        "proof_deadline_ms":150,"proof_timeouts":null,"proof_timeouts_upper_bound":proofs[1]+proofs[2],
        "partial_shards_and_complete_deals_excluded":incomplete,"manifest_sha256":factual::digest(&manifest)?});
    fs::write(temp.path().join("generation.json"),serde_json::to_vec_pretty(&receipt)?)?;
    fs::rename(temp.path(),out)?;
    println!("{receipt}");
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crab_core::movegen::{Kwg, generate};

    #[test]
    #[ignore = "requires an archived Stage 1 corpus"]
    fn legacy_shard_has_no_second_reply() -> Result<()> {
        let dir = std::path::PathBuf::from(std::env::var("CRAB_AUDIT_LEGACY_CORPUS")?);
        let corpus: Corpus = serde_json::from_slice(&std::fs::read(dir.join("manifest.json"))?)?;
        let shard = &corpus.shards[0];
        ensure!(!shard.second_events);
        let deals = shard.read(&dir)?;
        let rows: Vec<_> = deals.iter().flat_map(|d| &d.rows).collect();
        ensure!(rows.iter().any(|r| r.reply.is_some()));
        ensure!(rows.iter().all(|r| r.reply2.is_none()));
        println!("{} legacy rows, reply2 absent", rows.len());
        Ok(())
    }

    /// Recorded cross-tables:55256 opening, also replayed in the core referee tests.
    #[test]
    #[ignore = "requires CRAB_KWG pointing at NWL23"]
    fn regenerate_diagonal_and_rejoin_the_scored_reply() -> Result<()> {
        let path = std::env::var("CRAB_KWG")?;
        ensure!(factual::digest(Path::new(&path))? == factual::GRAPH);
        let lex = Kwg::from_bytes(&fs::read(path)?).map_err(anyhow::Error::msg)?;
        let mut board = [0u8; 225];
        for (q, ch) in [97, 112, 127, 142].into_iter().zip(*b"GABY") {
            board[q] = ch - b'A' + 1;
        }
        let mut rack = [0; 27];
        for ch in b"AEFHUUY" {
            rack[usize::from(*ch - b'A')] += 1;
        }
        let mut expected = [0u16; 7];
        for (i, (q, ch)) in [95u16, 96, 98, 99].into_iter().zip(*b"FUUE").enumerate() {
            expected[i] = ((q + 1) << 6) | u16::from(ch - b'A');
        }
        let mut reply = Event::new(Action::Place(expected), 11);
        for _ in 0..2 {
            let PublicAction::Place(slots) = reply.action else {
                unreachable!()
            };
            assert!(
                generate(&lex, &board, &[rack], 82)
                    .into_iter()
                    .any(|m| m.action == Action::Place(slots) && m.score == reply.score)
            );
            let mask = reply.squares();
            board = std::array::from_fn(|q| board[(q % 15) * 15 + q / 15]);
            reply.transpose();
            assert_eq!(
                reply.squares(),
                std::array::from_fn(|q| mask[(q % 15) * 15 + q / 15])
            );
        }
        let PublicAction::Place(slots) = reply.action else {
            unreachable!()
        };
        assert_eq!(slots, expected);
        Ok(())
    }
}
