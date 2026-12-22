use super::*;
use crab_arena::factual;
use crab_core::{
    movegen::{Action, PackedMove},
    player::View,
};
use crab_inference::lane::{BINS, Observation, settled_mp};
use serde_json::Value;
use sha2::{Digest, Sha256};

#[derive(Clone)]
pub struct Example {
    pub x: Observation,
    pub mp: f32,
    pub spread: f32,
    pub bins: [f32; BINS],
}
impl Example {
    pub fn new(x: Observation, spreads: &[i32]) -> Self {
        assert!(!spreads.is_empty());
        let inv = 1. / spreads.len() as f32;
        let mut bins = [0.; BINS];
        for &s in spreads {
            bins[((s as f32 / 10.).round() as i32 + 20).clamp(0, 40) as usize] += inv;
        }
        Self {
            x,
            mp: spreads.iter().map(|&s| settled_mp(s)).sum::<f32>() * inv,
            spread: spreads.iter().sum::<i32>() as f32 * inv,
            bins,
        }
    }
}
pub fn action(v: &Value) -> Res<Action> {
    if let Some(x) = v.get("place") {
        Ok(Action::Place(serde_json::from_value(x.clone())?))
    } else if let Some(x) = v.get("exchange") {
        Ok(Action::Exchange(serde_json::from_value(x.clone())?))
    } else if v["pass"] == true {
        Ok(Action::Pass)
    } else {
        Err(format!("invalid canonical action {v}").into())
    }
}
pub fn packed(a: Action, score: i32) -> PackedMove {
    let mut consumed = [0; 27];
    match a {
        Action::Exchange(x) => consumed = x,
        Action::Pass => {}
        Action::Place(slots) => {
            for s in slots.into_iter().take_while(|&s| s != 0) {
                consumed[if s & 32 != 0 { 26 } else { usize::from(s & 31) }] += 1;
            }
        }
    }
    PackedMove {
        action: a,
        score,
        consumed,
        worlds: 1,
    }
}
pub fn view(r: &factual::Record) -> View {
    let i = &r.input;
    View {
        board: i.board,
        rack: i.rack,
        unseen: i.unseen,
        opponent_rack_size: i.opponent_count.into(),
        scoreless: i.scoreless,
        scores: i.scores.map(i32::from),
        last: None,
    }
}
pub fn factual_record(raw: &[u8], i: usize) -> Res<factual::Record> {
    Ok(factual::decode(
        raw[i * factual::WIDTH..(i + 1) * factual::WIDTH].try_into()?,
    )?)
}
pub fn hash(bytes: &[u8]) -> String {
    format!("{:x}", Sha256::digest(bytes))
}
pub fn factual_bytes(base: &Path, split: &str) -> Res<Vec<u8>> {
    let p = base.join("dual-root-v1");
    let m: Value = serde_json::from_slice(&fs::read(p.join("manifest.json"))?)?;
    let bytes = fs::read(p.join(format!("{split}.rows")))?;
    assert_eq!(hash(&bytes), m[split]["sha256"]);
    Ok(bytes)
}
pub fn allowed(seed: u64, calib: bool) -> bool {
    seed % 10 < 8 && (seed % 100 == 77) == calib
}
