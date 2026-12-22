//! Fresh fixed-work NWL23 prefixes for an independent midgame decision panel.
use anyhow::{Context, Result, ensure};
use crab_core::{
    Seat,
    klv::Klv,
    movegen::Kwg,
    player::{FixedObjective, View, search_fixed_scored, shortlist},
    referee::Referee,
};
use serde_json::json;
use sha2::{Digest, Sha256};
use std::{
    fs,
    io::{BufWriter, Write},
    path::Path,
};

fn main() -> Result<()> {
    let args = std::env::args().skip(1).collect::<Vec<_>>();
    if let [mode, warm, out] = args.as_slice()
        && mode == "--warm"
    {
        return from_games(Path::new(warm), Path::new(out));
    }
    let [graph, leaves, start, count, out] = args.as_slice() else {
        anyhow::bail!("value-panel KWG KLV FIRST_SEED ROOTS NEW_JSONL")
    };
    let graph = fs::read(graph)?;
    let leaves = fs::read(leaves)?;
    ensure!(
        format!("{:x}", Sha256::digest(&graph))
            == "950492fe8d4c75ad5e595c756d10c5ec671a711fe5b21a5dd05eef63b21d688f"
    );
    ensure!(
        format!("{:x}", Sha256::digest(&leaves))
            == "8ff8db0d2eacf3482041e6dd51957bdc0ccc777184f91ea29d868c253c45fa03"
    );
    let kwg = Kwg::from_bytes(&graph).map_err(anyhow::Error::msg)?;
    let klv = Klv::from_bytes(&leaves).map_err(anyhow::Error::msg)?;
    kwg.word_map();
    let count: usize = count.parse()?;
    ensure!(count > 0);
    let mut seed: u64 = start.parse()?;
    let dest = Path::new(out);
    ensure!(!dest.exists());
    let mut tmp = tempfile::NamedTempFile::new_in(dest.parent().context("output parent")?)?;
    let mut writer = BufWriter::new(tmp.as_file_mut());
    let mut written = 0;
    while written < count {
        let mut key = Sha256::new();
        key.update(b"crab-independent-value-panel-v1");
        key.update(seed.to_le_bytes());
        let key = key.finalize();
        let target = 4 + u32::from_le_bytes(key[..4].try_into()?) % 13;
        let prefix_seed = u64::from_le_bytes(key[8..16].try_into()?);
        let mut game = Referee::new(seed);
        for ply in 0..=target {
            let public = game.observation(Seat::First).public;
            if public.terminal {
                break;
            }
            let seat = if public.turn == 0 {
                Seat::First
            } else {
                Seat::Second
            };
            let obs = game.observation(seat);
            if obs.bag_size < 15 {
                break;
            }
            let view = View::of(&obs);
            if ply == target {
                if view.scoreless >= 4 {
                    break;
                }
                writeln!(
                    writer,
                    "{}",
                    json!({"seed":seed,"ply":ply,"view":{"board":view.board.as_slice(),
                    "rack":view.rack,"unseen":view.unseen,"scores":view.scores,
                    "opponent_count":view.opponent_rack_size,"scoreless":view.scoreless}})
                )?;
                written += 1;
                break;
            }
            let field = shortlist(&kwg, &klv, &view, 4);
            let choice = search_fixed_scored(
                &kwg,
                &klv,
                &view,
                8,
                2,
                prefix_seed ^ u64::from(ply),
                field,
                FixedObjective::MatchExpectation,
            );
            let scored = game
                .play(choice.action.try_into().map_err(anyhow::Error::msg)?, |w| {
                    kwg.contains_word(w)
                })
                .map_err(anyhow::Error::msg)?;
            ensure!(scored == choice.score, "invalid prefix score");
        }
        seed = seed.checked_add(1).context("seed overflow")?;
    }
    writer.flush()?;
    drop(writer);
    tmp.persist_noclobber(dest)?;
    println!(
        "{}",
        json!({"roots":written,"next_seed":seed,"sha256":format!("{:x}",Sha256::digest(fs::read(dest)?))})
    );
    Ok(())
}

/// Select one supported board per physical game and bag band before reading any choices.
fn from_games(warm: &Path, out: &Path) -> Result<()> {
    use std::collections::BTreeMap;
    let rows = crab_core::warm::read_observers(warm)?;
    let mut picks = BTreeMap::new();
    for r in rows
        .iter()
        .filter(|r| r.to_move && r.bag >= 8 && r.scoreless < 5)
    {
        let band = match r.bag {
            8..=14 => 0,
            15..=30 => 1,
            _ => 2,
        };
        let rank = Sha256::new()
            .chain_update(b"d6-ordinary-turn-v1")
            .chain_update(r.seed.to_le_bytes())
            .chain_update(r.ply.to_le_bytes())
            .finalize();
        let best = picks.entry((r.seed, band)).or_insert((rank, r));
        if rank < best.0 {
            *best = (rank, r);
        }
    }
    ensure!(!picks.is_empty());
    let mut file = tempfile::NamedTempFile::new_in(out.parent().context("output directory")?)?;
    for ((game, _), (rank, r)) in picks {
        let seed = u64::from_le_bytes(rank[..8].try_into()?);
        writeln!(
            file,
            "{}",
            json!({"seed":seed,"physical_seed":game,"ply":r.ply,"bag":r.bag,
            "view":{"board":r.board.as_slice(),"rack":r.rack,"unseen":r.unseen,"scores":r.scores,
            "opponent_count":r.opponent_rack_size,"scoreless":r.scoreless}})
        )?;
    }
    file.persist_noclobber(out)?;
    Ok(())
}
