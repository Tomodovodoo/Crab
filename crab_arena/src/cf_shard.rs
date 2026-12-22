//! CFC1 little-endian, length-prefixed bincode records. Reader requires the intended split.
use anyhow::{Context, Result, ensure};
use bincode::Options;
use crab_core::{
    Rack,
    movegen::{Action, Kwg, PackedMove, generate},
};
use serde::{Deserialize, Serialize, de::DeserializeOwned};
use std::io::{Read, Write};

#[derive(Serialize, Deserialize, Debug)]
pub struct Header {
    pub split: String,
    pub checkpoint_sha256: String,
    pub kwg_sha256: String,
    pub klv_sha256: String,
    pub continuation: String,
    pub horizon: u16,
    pub worlds: u16,
    pub records: u32,
}
#[derive(Serialize, Deserialize, Debug, PartialEq, Eq)]
pub enum Key {
    Place([u16; 7]),
    Exchange(Rack),
    Pass,
}
impl From<Action> for Key {
    fn from(a: Action) -> Self {
        match a {
            Action::Place(s) => Self::Place(s),
            Action::Exchange(r) => Self::Exchange(r),
            Action::Pass => Self::Pass,
        }
    }
}
#[derive(Serialize, Deserialize, Debug, PartialEq)]
pub struct Pick {
    pub id: u32,
    pub key: Key,
    pub raw_score: i32,
    pub logit: f32,
    pub conditional_probability: f64,
}
#[derive(Serialize, Deserialize, Debug, PartialEq)]
pub struct Outcome {
    pub delta: i32,
    pub plies: u16,
    pub terminal: bool,
}
#[derive(Serialize, Deserialize, Debug, PartialEq)]
pub struct World {
    pub seed: u64,
    pub outcomes: [Outcome; 4],
}
#[derive(Serialize, Deserialize, Debug)]
pub struct Record {
    pub game_id: String,
    pub transcript_sha256: String,
    pub game_seed: u64,
    pub ply: u32,
    pub board: Vec<u8>,
    pub rack: Rack,
    pub seat: u8,
    pub bag: u8,
    pub scores: [i32; 2],
    pub scoreless: u8,
    pub selection_seed: u64,
    pub legal_count: u32,
    pub requested_route: String,
    pub selected_route: String,
    pub picks: [Pick; 4],
    pub worlds: Vec<World>,
}

const MAX: u64 = 16 << 20;
pub(crate) fn frame<T: Serialize>(w: &mut impl Write, t: &T) -> Result<()> {
    let bytes = bincode::DefaultOptions::new()
        .with_limit(MAX)
        .serialize(t)?;
    w.write_all(&(bytes.len() as u32).to_le_bytes())?;
    w.write_all(&bytes)?;
    Ok(())
}
pub fn read<T: DeserializeOwned>(r: &mut impl Read) -> Result<T> {
    let mut n = [0; 4];
    r.read_exact(&mut n)?;
    let n = u32::from_le_bytes(n) as usize;
    ensure!(n <= MAX as usize, "oversized frame");
    let mut b = vec![0; n];
    r.read_exact(&mut b)?;
    Ok(bincode::DefaultOptions::new()
        .with_limit(MAX)
        .deserialize(&b)?)
}
pub fn write_header(w: &mut impl Write, h: &Header) -> Result<()> {
    w.write_all(b"CFC1")?;
    frame(w, h)
}
pub fn write_record(w: &mut impl Write, r: &Record) -> Result<()> {
    frame(w, r)
}

pub struct Reader<R> {
    input: R,
    pub header: Header,
    remaining: u32,
}
impl<R: Read> Reader<R> {
    pub fn open(mut input: R, split: &str) -> Result<Self> {
        let mut magic = [0; 4];
        input.read_exact(&mut magic)?;
        ensure!(&magic == b"CFC1", "unknown shard");
        let header: Header = read(&mut input)?;
        ensure!(header.split == split, "split mismatch");
        ensure!(
            header.horizon > 0 && header.worlds > 0 && header.records > 0,
            "empty shard dimensions"
        );
        Ok(Self {
            remaining: header.records,
            header,
            input,
        })
    }
    pub fn next_record(&mut self, lex: &Kwg) -> Result<Option<Record>> {
        Ok(self.next_with_moves(lex)?.map(|(record, _)| record))
    }
    pub fn next_with_moves(&mut self, lex: &Kwg) -> Result<Option<(Record, [PackedMove; 4])>> {
        if self.remaining == 0 {
            ensure!(self.input.read(&mut [0u8])? == 0, "trailing shard bytes");
            return Ok(None);
        }
        let r: Record = read(&mut self.input)?;
        let selected = validate(&r, &self.header, lex)?;
        self.remaining -= 1;
        Ok(Some((r, selected)))
    }
}
pub(crate) fn validate(r: &Record, h: &Header, lex: &Kwg) -> Result<[PackedMove; 4]> {
    let board: &[u8; 225] = r.board.as_slice().try_into().context("board length")?;
    ensure!(
        r.seat < 2 && r.worlds.len() == h.worlds as usize,
        "world count or seat"
    );
    let legal = generate(lex, board, &[r.rack], r.bag as usize);
    ensure!(
        legal.len() == r.legal_count as usize,
        "legal count mismatch"
    );
    for (i, p) in r.picks.iter().enumerate() {
        let m = legal.get(p.id as usize).context("invalid selected id")?;
        ensure!(
            Key::from(m.action) == p.key && m.score == p.raw_score && p.logit.is_finite(),
            "action mismatch"
        );
        ensure!(
            p.conditional_probability > 0.
                && p.conditional_probability <= 1.
                && !r.picks[..i].iter().any(|q| q.id == p.id),
            "bad selection"
        );
    }
    let mut seeds = std::collections::HashSet::new();
    for w in &r.worlds {
        ensure!(seeds.insert(w.seed), "duplicate world seed");
        for o in &w.outcomes {
            ensure!(
                o.plies > 0 && o.plies <= h.horizon && (o.terminal || o.plies == h.horizon),
                "invalid horizon"
            );
        }
    }
    Ok(std::array::from_fn(|j| {
        legal[r.picks[j].id as usize].clone()
    }))
}

impl From<&Key> for Action {
    fn from(key: &Key) -> Self {
        match key {
            Key::Place(p) => Self::Place(*p),
            Key::Exchange(r) => Self::Exchange(*r),
            Key::Pass => Self::Pass,
        }
    }
}
