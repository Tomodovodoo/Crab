//! Export recorded empty-bag positions as solver inputs.
//! Without `--plies`, each leg contributes its first empty-bag turn, or with
//! `--bag N` its first turn with N tiles in the bag (first flag).
//! With `--plies TSV`, the (seed, leg, ply) columns of that file select turns.
use super::{Kwg, Match, game_with_observer, hash};
use anyhow::{Result, ensure};
use crab_core::player::View;
use serde_json::json;
use std::{collections::HashSet, fs};

pub(super) fn run(kwg: &str, args: &[String]) -> Result<()> {
    let mut pairs = args;
    let mut wanted: Option<HashSet<(u64, usize, usize)>> = None;
    let mut bag = 0usize;
    if let [flag, n, rest @ ..] = pairs
        && flag == "--bag"
    {
        bag = n.parse()?;
        pairs = rest;
    }
    if let [flag, tsv, rest @ ..] = pairs
        && flag == "--plies"
    {
        let text = fs::read_to_string(tsv)?;
        let mut set = HashSet::new();
        for line in text.lines().skip(1).filter(|l| !l.trim().is_empty()) {
            let mut cols = line.split('\t');
            let mut next = || cols.next().unwrap_or("");
            set.insert((next().parse()?, next().parse()?, next().parse()?));
        }
        wanted = Some(set);
        pairs = rest;
    }
    ensure!(!pairs.is_empty(), "missing recorded pairs");
    let bytes = fs::read(kwg)?;
    let digest = hash(&bytes);
    let lex = Kwg::from_bytes(&bytes).map_err(anyhow::Error::msg)?;
    let mut emitted = 0usize;
    for path in pairs {
        let raw = fs::read(path)?;
        let transcript_sha = hash(&raw);
        let pair: Match = serde_json::from_slice(&raw)?;
        ensure!(
            pair.kwg_sha256 == digest && pair.games.len() == 2,
            "pair or lexicon mismatch"
        );
        for (leg, game) in pair.games.iter().enumerate() {
            let mut ply = 0usize;
            let mut first = true;
            game_with_observer(&pair, leg, &lex, None, Some(game), |obs, played, score| {
                if obs.bag_size == bag {
                    let keep = match &wanted {
                        Some(set) => set.contains(&(pair.seed, leg, ply)),
                        None => first,
                    };
                    first = false;
                    if keep {
                        let v = View::of(obs);
                        println!(
                            "{}",
                            json!({"seed": pair.seed, "leg": leg, "ply": ply, "actor": obs.public.turn,
                                "transcript_sha256": transcript_sha,
                                "board": v.board.to_vec(), "rack": v.rack.to_vec(), "unseen": v.unseen.to_vec(),
                                "scores": v.scores, "scoreless": v.scoreless, "bag": bag,
                                "played": format!("{played:?} {score}"),
                                "played_slots": slots_of(played), "played_score": score})
                        );
                        emitted += 1;
                    }
                }
                ply += 1;
                Ok(())
            })?;
        }
    }
    if let Some(set) = &wanted {
        ensure!(
            emitted == set.len(),
            "selected {emitted} of {} requested turns",
            set.len()
        );
    }
    eprintln!("exported {emitted} positions");
    Ok(())
}

/// Generator slots of a recorded placement, in square order (null otherwise).
fn slots_of(action: &super::Action) -> Option<Vec<u16>> {
    let super::Action::Place(tiles) = action else {
        return None;
    };
    let mut slots: Vec<u16> = tiles
        .iter()
        .map(|p| {
            ((u16::from(p.square) + 1) << 6)
                | if p.tile.blank { 32 } else { 0 }
                | u16::from(p.tile.letter)
        })
        .collect();
    slots.sort_unstable();
    Some(slots)
}
