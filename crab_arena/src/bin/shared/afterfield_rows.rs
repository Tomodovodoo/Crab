use anyhow::{Result, ensure};
use crab_core::{movegen::Action, player::Candidate};
use serde::Deserialize;
use sha2::{Digest, Sha256};
use std::{fs, path::Path};

pub const DEV: &str = "880237fa45ef75739337cfccf83d0258fc068b89642e394cde24fbe975b55725";
pub const STRIDE: usize = 3228 + 20 + 225;
#[derive(Deserialize)]
pub struct Part {
    pub file: String,
    pub roots: usize,
    pub sha256: String,
}
#[derive(Deserialize)]
pub struct Plan {
    pub split: String,
    pub parts: Vec<Part>,
    pub roots: usize,
    pub schema: String,
}
pub fn read_checked(path: &Path, expected: &str) -> Result<Vec<u8>> {
    let bytes = fs::read(path)?;
    ensure!(
        format!("{:x}", Sha256::digest(&bytes)) == expected,
        "digest mismatch {}",
        path.display()
    );
    Ok(bytes)
}
pub fn decode(sample: &[u8]) -> Result<Candidate> {
    let word = |q: usize| u32::from_le_bytes(sample[q * 12..q * 12 + 4].try_into().unwrap());
    let ctx = |j: usize| f32::from_le_bytes(sample[2700 + 4 * j..2704 + 4 * j].try_into().unwrap());
    let action = if ctx(87) == 1. {
        let mut slots = [0; 7];
        let mut n = 0;
        for q in 0..225 {
            let w = word(q);
            if w & 256 != 0 {
                ensure!(n < 7 && (1..=26).contains(&(w & 127)));
                slots[n] =
                    (((q + 1) << 6) as u16) | (((w & 127) - 1) as u16) | (((w & 128) >> 2) as u16);
                n += 1;
            }
        }
        ensure!(n > 0);
        Action::Place(slots)
    } else if ctx(88) == 1. {
        Action::Exchange(std::array::from_fn(|t| (4. * ctx(54 + t)) as u8))
    } else {
        ensure!(ctx(89) == 1.);
        Action::Pass
    };
    Ok(Candidate {
        action,
        score: (64. * ctx(85)) as i32,
        prior: f32::from_le_bytes(sample[3228..3232].try_into()?),
        mean: 0.,
        samples: 0,
    })
}
