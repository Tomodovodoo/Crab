use anyhow::{Result, bail, ensure};
use serde::Deserialize;
use std::collections::{BTreeMap, HashSet};

#[derive(Deserialize)]
pub struct RootId {
    pub identity: [u8; 32],
    pub bag: u8,
}

pub struct Selection {
    pub selected: Vec<(u64, usize, String)>,
    pub bag_counts: BTreeMap<u8, usize>,
    pub band_roots: [usize; 3],
    pub band_games: [usize; 3],
}

/// The published 40/40/20 selection, in exposure order.
pub fn select(first: u64, rosters: &[Vec<RootId>]) -> Result<Selection> {
    ensure!(rosters.len() == 48, "expected 48 acquisition rosters");
    let mut bands: [Vec<_>; 3] = Default::default();
    for i in 0..rosters.iter().map(Vec::len).max().unwrap_or(0) {
        for (offset, rows) in rosters.iter().enumerate() {
            if let Some(root) = rows.get(i) {
                let band = match root.bag {
                    8..=14 => 0,
                    15..=30 => 1,
                    31..=86 => 2,
                    _ => bail!("unsupported root bag"),
                };
                bands[band].push((first + offset as u64, i, root));
            }
        }
    }
    let unit = (bands[0].len() / 2)
        .min(bands[1].len() / 2)
        .min(bands[2].len());
    ensure!(unit > 0, "batch cannot supply all three bag bands");
    let mut selected = Vec::with_capacity(unit * 5);
    let mut bag_counts = BTreeMap::new();
    let mut games: [HashSet<u64>; 3] = Default::default();
    for j in 0..unit {
        for (b, i) in [
            (0, 2 * j),
            (1, 2 * j),
            (2, j),
            (0, 2 * j + 1),
            (1, 2 * j + 1),
        ] {
            let (g, k, root) = bands[b][i];
            let hex = root.identity.iter().map(|v| format!("{v:02x}")).collect();
            selected.push((g, k, hex));
            games[b].insert(g);
            *bag_counts.entry(root.bag).or_insert(0) += 1;
        }
    }
    Ok(Selection {
        selected,
        bag_counts,
        band_roots: [2 * unit, 2 * unit, unit],
        band_games: games.map(|set| set.len()),
    })
}
