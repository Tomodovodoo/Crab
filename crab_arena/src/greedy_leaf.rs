//! Greedy-leaf-v1. One fixed-size row per (outer deal, menu index, D2/D4).
//! All signed quantities are from the actual last mover's seat.
use anyhow::{Context, Result, ensure};
use crab_core::Rack;
use std::io::{Read, Write};
use std::path::Path;

pub mod selection;

pub const EXTENSION_DEV: u64 = 6401000000010000000;
/// The confirmation extension domain is private: see `crate::seed_domains`.
pub const EXTENSION_CONFIRMATION: &str = "greedy-leaf/confirmation-extension";
pub const EXTENSION_SEEDS: u64 = 1_000_000;
/// A frozen greedy-leaf registration, read at run time from
/// `tools/fixtures/greedy-leaf`. The registrations name confirmation seed
/// domains, so they stay in the private tree and out of the binary.
pub fn registration(name: &str) -> Result<String> {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("../tools/fixtures/greedy-leaf").join(name);
    std::fs::read_to_string(&path).with_context(|| format!("greedy-leaf registration {}", path.display()))
}
pub const EXTENSION_GAMES: [usize; 3] = [40, 80, 120];
pub fn extension_band(offset: u64) -> usize {
    [0, 1, 2, 1, 2, 2][(offset % 6) as usize]
}

pub const ROW_BYTES: usize = 324;
pub const TERMINAL: u8 = 1;
pub const EMPTY: u8 = 2;
pub const PROVED_AT_LEAF: u8 = 4;
pub const TAIL_FIRST_EMPTY_PROVED: u8 = 8;
pub const CARRIED: u8 = 16;
pub const UNLABELLED: i16 = i16::MIN;

/// Only these quantities enter the scorer. Unassigned includes BOTH refills and the bag.
pub struct Input {
    pub board: [u8; 225],
    pub kept: [Rack; 2], // last mover, other seat
    pub unassigned: Rack,
    pub margin: i16,
    pub bag: u8,
    pub scoreless: u8,
}
pub struct Row {
    pub input: Input,
    pub requested: u8,
    pub actual: u8,
    pub last: u8, // 0 is the forced root mover
    pub flags: u8,
    pub native_mp: f32,
    pub native_spread: f32,
    pub target: i16, // W/D/L is sign(target); selection tapes use UNLABELLED
}
impl Row {
    pub fn write(&self, w: &mut impl Write) -> Result<()> {
        let i = &self.input;
        w.write_all(&[
            self.requested,
            self.actual,
            self.last,
            self.flags,
            i.bag,
            i.scoreless,
        ])?;
        w.write_all(&i.margin.to_le_bytes())?;
        w.write_all(&self.native_mp.to_le_bytes())?;
        w.write_all(&self.native_spread.to_le_bytes())?;
        w.write_all(&self.target.to_le_bytes())?;
        w.write_all(&i.board)?;
        for k in &i.kept {
            w.write_all(k)?;
        }
        w.write_all(&i.unassigned)?;
        Ok(())
    }
    pub fn read(r: &mut impl Read) -> Result<Self> {
        let mut b = [0; ROW_BYTES];
        r.read_exact(&mut b)?;
        let input = Input {
            bag: b[4],
            scoreless: b[5],
            margin: i16::from_le_bytes(b[6..8].try_into()?),
            board: b[18..243].try_into()?,
            kept: [b[243..270].try_into()?, b[270..297].try_into()?],
            unassigned: b[297..324].try_into()?,
        };
        let row = Self {
            requested: b[0],
            actual: b[1],
            last: b[2],
            flags: b[3],
            input,
            native_mp: f32::from_le_bytes(b[8..12].try_into()?),
            native_spread: f32::from_le_bytes(b[12..16].try_into()?),
            target: i16::from_le_bytes(b[16..18].try_into()?),
        };
        ensure!(
            matches!(row.requested, 2 | 4)
                && (1..=row.requested).contains(&row.actual)
                && row.last == (row.actual - 1) % 2
                && (0.0..=1.0).contains(&row.native_mp)
                && row.native_spread.is_finite()
        );
        ensure!(inventory(&row.input.board, &row.input.kept)? == row.input.unassigned);
        Ok(row)
    }
}
pub fn inventory(board: &[u8; 225], kept: &[Rack; 2]) -> Result<Rack> {
    let mut pool = crab_core::referee::DISTRIBUTION;
    for &tile in board.iter().filter(|&&x| x != 0) {
        ensure!((1..=26).contains(&(tile & 127)));
        let t = if tile & 128 != 0 {
            26
        } else {
            usize::from(tile - 1)
        };
        pool[t] = pool[t]
            .checked_sub(1)
            .ok_or_else(|| anyhow::anyhow!("board inventory"))?;
    }
    for k in kept {
        for (n, d) in pool.iter_mut().zip(k) {
            *n = n
                .checked_sub(*d)
                .ok_or_else(|| anyhow::anyhow!("kept inventory"))?;
        }
    }
    Ok(pool)
}
