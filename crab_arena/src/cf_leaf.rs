//! CFC2 stores private horizon state for offline labels only.
use crate::cf_shard::{Header, Outcome, Record, frame, read, validate};
use anyhow::{Result, ensure};
use crab_core::{
    Rack,
    klv::Klv,
    movegen::{Kwg, PackedMove},
};
use serde::{Deserialize, Serialize, de::DeserializeOwned};
use std::{
    fs,
    io::{BufReader, BufWriter, Read, Write},
    path::{Path, PathBuf},
};

#[derive(Debug, Serialize, Deserialize)]
pub struct Leaf {
    pub board: Vec<u8>,
    pub racks: [Rack; 2],
    pub scores: [i32; 2],
    pub turn: u8,
    pub bag: u8,
    pub scoreless: u8,
}
impl Leaf {
    /// Residual predicts additional future spread, in root-seat points.
    pub fn bootstrapped(
        &self,
        o: &Outcome,
        root: usize,
        residual: impl FnOnce(&Self, usize) -> f32,
    ) -> f32 {
        let raw = o.delta as f32;
        if o.terminal {
            raw
        } else {
            raw + residual(self, root)
        }
    }
    /// A trained actor predicts future spread change for the seat to move.
    /// Only publicly inferable unseen counts and the actor's own rack enter the view.
    pub fn actor_target(
        &self,
        o: &Outcome,
        root: usize,
        predict: impl FnOnce(&crab_core::player::View) -> f32,
    ) -> f32 {
        self.bootstrapped(o, root, |s, root| {
            let me = s.turn as usize;
            let board: [u8; 225] = s.board.as_slice().try_into().expect("verified leaf board");
            let mut unseen = crab_core::referee::DISTRIBUTION;
            for &c in board.iter().filter(|&&c| c != 0) {
                unseen[if c & 128 != 0 { 26 } else { (c - 1) as usize }] -= 1;
            }
            for (n, held) in unseen.iter_mut().zip(s.racks[me]) {
                *n -= held;
            }
            let view = crab_core::player::View {
                board,
                rack: s.racks[me],
                unseen,
                opponent_rack_size: unseen.iter().map(|&n| n as usize).sum::<usize>()
                    - s.bag as usize,
                scores: [s.scores[me], s.scores[1 - me]],
                scoreless: s.scoreless,
                last: None,
            };
            let value = predict(&view);
            if root == me { value } else { -value }
        })
    }
    pub fn klv_target(&self, o: &Outcome, root: usize, klv: &Klv) -> f32 {
        self.bootstrapped(o, root, |s, i| {
            klv.leave_value(&s.racks[i]) - klv.leave_value(&s.racks[1 - i])
        })
    }
}
#[derive(Debug, Serialize, Deserialize)]
pub struct Record2 {
    pub root: Record,
    pub leaves: Vec<[Leaf; 4]>,
}
impl Record2 {
    pub fn verify(&self, h: &Header, lex: &Kwg) -> Result<()> {
        self.verify_with_moves(h, lex).map(|_| ())
    }
    fn verify_with_moves(&self, h: &Header, lex: &Kwg) -> Result<[PackedMove; 4]> {
        let moves = validate(&self.root, h, lex)?;
        ensure!(self.leaves.len() == self.root.worlds.len(), "leaf count");
        let seat = self.root.seat as usize;
        let start = self.root.scores[seat] - self.root.scores[1 - seat];
        for (world, leaves) in self.root.worlds.iter().zip(&self.leaves) {
            for (o, l) in world.outcomes.iter().zip(leaves) {
                ensure!(
                    l.board.len() == 225 && l.turn as usize == (seat + usize::from(o.plies)) % 2,
                    "leaf board/turn"
                );
                ensure!(
                    l.scores[seat] - l.scores[1 - seat] - start == o.delta,
                    "leaf spread mismatch"
                );
                let mut counts = crab_core::referee::DISTRIBUTION;
                for &c in l.board.iter().filter(|&&c| c != 0) {
                    ensure!((1..=26).contains(&(c & 127)), "bad leaf tile");
                    let i = if c & 128 != 0 { 26 } else { (c - 1) as usize };
                    counts[i] = counts[i]
                        .checked_sub(1)
                        .ok_or(anyhow::anyhow!("board inventory"))?;
                }
                for r in &l.racks {
                    ensure!(
                        r.iter().map(|&x| x as usize).sum::<usize>() <= 7,
                        "oversized rack"
                    );
                    for (n, k) in counts.iter_mut().zip(r) {
                        *n = n.checked_sub(*k).ok_or(anyhow::anyhow!("rack inventory"))?;
                    }
                }
                ensure!(
                    counts.iter().map(|&x| x as usize).sum::<usize>() == l.bag as usize,
                    "bag inventory"
                );
            }
        }
        Ok(moves)
    }
}
pub fn publish<T: Serialize>(path: &Path, value: &T) -> Result<()> {
    publish_version(path, value, b"CFC2")
}
fn publish_version<T: Serialize>(path: &Path, value: &T, magic: &[u8; 4]) -> Result<()> {
    let mut tmp = tempfile::NamedTempFile::new_in(path.parent().unwrap())?;
    {
        let mut w = BufWriter::new(tmp.as_file_mut());
        w.write_all(magic)?;
        frame(&mut w, value)?;
        w.flush()?;
    }
    tmp.as_file().sync_all()?;
    tmp.persist_noclobber(path)?;
    Ok(())
}
pub fn load<T: DeserializeOwned>(path: &Path) -> Result<T> {
    load_version(path, b"CFC2")
}
fn load_version<T: DeserializeOwned>(path: &Path, expected: &[u8; 4]) -> Result<T> {
    let mut r = BufReader::new(fs::File::open(path)?);
    let mut magic = [0; 4];
    r.read_exact(&mut magic)?;
    ensure!(&magic == expected, "bad leaf shard magic");
    let v = read(&mut r)?;
    ensure!(r.read(&mut [0u8])? == 0, "trailing bytes");
    Ok(v)
}
#[derive(Serialize, Deserialize, Debug)]
pub struct Manifest {
    pub header: Header,
    pub corpus_sha256: String,
    pub balanced: bool,
}
pub fn part(dir: &Path, index: u32) -> PathBuf {
    dir.join(format!("root-{index:08}.cfc2"))
}
pub struct Reader2 {
    dir: PathBuf,
    pub manifest: Manifest,
    next: u32,
}
impl Reader2 {
    pub fn open(dir: &Path, split: &str) -> Result<Self> {
        let manifest: Manifest = load(&dir.join("manifest"))?;
        let completed: u32 = load(&dir.join("complete"))?;
        ensure!(
            manifest.header.split == split && completed == manifest.header.records,
            "split or completion mismatch"
        );
        Ok(Self {
            dir: dir.into(),
            manifest,
            next: 0,
        })
    }
    pub fn next_record(&mut self, lex: &Kwg) -> Result<Option<Record2>> {
        if self.next == self.manifest.header.records {
            return Ok(None);
        }
        let r: Record2 = load(&part(&self.dir, self.next))?;
        r.verify(&self.manifest.header, lex)?;
        self.next += 1;
        Ok(Some(r))
    }
}
/// Last post-play, pre-refill rack for each absolute seat; None means that
/// seat had no move before termination. Full after-refill racks stay in Leaf.
pub type Kept = [Option<Rack>; 2];
#[derive(Debug, Serialize, Deserialize)]
pub struct Record3 {
    pub horizon: Record2,
    pub kept: Vec<[Kept; 4]>,
}
impl Record3 {
    pub fn verify(&self, h: &Header, lex: &Kwg) -> Result<()> {
        self.verify_with_moves(h, lex).map(|_| ())
    }
    fn verify_with_moves(&self, h: &Header, lex: &Kwg) -> Result<[PackedMove; 4]> {
        let moves = self.horizon.verify_with_moves(h, lex)?;
        ensure!(
            self.kept.len() == self.horizon.leaves.len(),
            "kept world count"
        );
        for ((world, leaves), kepts) in self
            .horizon
            .root
            .worlds
            .iter()
            .zip(&self.horizon.leaves)
            .zip(&self.kept)
        {
            for ((o, l), kept) in world.outcomes.iter().zip(leaves).zip(kepts) {
                for (seat, k) in kept.iter().enumerate() {
                    if let Some(k) = k {
                        ensure!(
                            k.iter().zip(l.racks[seat]).all(|(a, b)| *a <= b),
                            "kept rack exceeds full rack"
                        );
                    } else {
                        ensure!(
                            o.plies == 1 && seat != self.horizon.root.seat as usize,
                            "missing kept rack"
                        );
                    }
                }
                ensure!(
                    o.terminal || l.bag == 0 || kept.iter().all(Option::is_some),
                    "need two nonterminal plies"
                );
            }
        }
        Ok(moves)
    }
    pub fn target(&self, world: usize, pick: usize, klv: &Klv) -> f32 {
        let r = &self.horizon.root;
        let s = r.seat as usize;
        let o = &r.worlds[world].outcomes[pick];
        let leaf = &self.horizon.leaves[world][pick];
        leaf.bootstrapped(o, s, |l, i| {
            if l.bag == 0 {
                let points = |rack: &Rack| {
                    rack.iter()
                        .zip(crab_core::referee::VALUES)
                        .map(|(&n, v)| n as i32 * v as i32)
                        .sum::<i32>()
                };
                (points(&l.racks[1 - i]) - points(&l.racks[i])) as f32
            } else {
                let kept = &self.kept[world][pick];
                klv.leave_value(kept[i].as_ref().unwrap())
                    - klv.leave_value(kept[1 - i].as_ref().unwrap())
            }
        })
    }
}
pub fn publish3<T: Serialize>(path: &Path, value: &T) -> Result<()> {
    publish_version(path, value, b"CFC3")
}
pub fn load3<T: DeserializeOwned>(path: &Path) -> Result<T> {
    load_version(path, b"CFC3")
}
pub fn part3(dir: &Path, index: u32) -> PathBuf {
    dir.join(format!("root-{index:08}.cfc3"))
}
pub struct Reader3 {
    dir: PathBuf,
    pub manifest: Manifest,
    next: u32,
}
impl Reader3 {
    pub fn open(dir: &Path, split: &str) -> Result<Self> {
        let manifest: Manifest = load3(&dir.join("manifest"))?;
        ensure!(
            manifest.header.split == split
                && load3::<u32>(&dir.join("complete"))? == manifest.header.records,
            "split or completion mismatch"
        );
        Ok(Self {
            dir: dir.into(),
            manifest,
            next: 0,
        })
    }
    /// Return the full-terminal continuation paired with the first sampled world, when scheduled.
    pub fn calibration(
        &self,
        index: u32,
        record: &Record3,
    ) -> Result<Option<crate::cf_shard::World>> {
        let root = &record.horizon.root;
        let path = part3(&self.dir, index).with_extension("terminal.cfc3");
        if !root.game_id.starts_with("warm-klv/") || root.selection_seed % 32 != 0 {
            ensure!(!path.exists(), "unexpected terminal calibration");
            return Ok(None);
        }
        let full: crate::cf_shard::World = load3(&path)?;
        let short = &root.worlds[0];
        ensure!(
            full.seed == short.seed,
            "terminal calibration world mismatch"
        );
        for (final_value, truncated) in full.outcomes.iter().zip(&short.outcomes) {
            ensure!(
                final_value.terminal && final_value.plies >= truncated.plies,
                "incomplete terminal calibration"
            );
            ensure!(
                !truncated.terminal || final_value == truncated,
                "terminal outcome changed after game end"
            );
        }
        Ok(Some(full))
    }
    pub fn next_record(&mut self, lex: &Kwg) -> Result<Option<Record3>> {
        Ok(self.next_with_moves(lex)?.map(|(r, _)| r))
    }
    pub fn next_with_moves(&mut self, lex: &Kwg) -> Result<Option<(Record3, [PackedMove; 4])>> {
        if self.next == self.manifest.header.records {
            return Ok(None);
        }
        let r: Record3 = load3(&part3(&self.dir, self.next))?;
        let moves = r.verify_with_moves(&self.manifest.header, lex)?;
        self.calibration(self.next, &r)?;
        self.next += 1;
        Ok(Some((r, moves)))
    }
}
