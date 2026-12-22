//! Rebuild a published generation the way a patched producer would have
//! written it, without replaying any search. The source is never modified.
//! Adds the played empty-bag rows that the producer emits.
//! With an old and a new ledger directory it also carries each frozen
//! admission over to the republished game without rescoring anything.
use anyhow::{Context, Result, ensure};
use crab_arena::{
    draw_returns::ReturnInbox,
    factual,
    gen0::{self, Deal, Event},
    stage2_raw::{self, RawGameManifest},
    stage2_tape::{self, oriented},
};
use crab_core::{Seat, klv::Klv, movegen::Kwg};
use std::{fs, path::Path};

fn main() -> Result<()> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    let (graph, leaves, raw, out, ledgers) = match args.as_slice() {
        [k, l, raw, out] => (k, l, raw, out, None),
        [k, l, raw, out, old, new] => (
            k,
            l,
            raw,
            out,
            Some((ReturnInbox::new(old.into()), ReturnInbox::new(new.into()))),
        ),
        _ => anyhow::bail!("target-augment KWG KLV RAW_GENERATION_DIR NEW_RAW_ROOT [OLD_LEDGER NEW_LEDGER]"),
    };
    ensure!(
        factual::digest(Path::new(graph))? == factual::GRAPH
            && factual::digest(Path::new(leaves))? == gen0::KLV_SHA256
    );
    let k = Kwg::from_bytes(&fs::read(graph)?).map_err(anyhow::Error::msg)?;
    k.word_map();
    let l = Klv::from_bytes(&fs::read(leaves)?).map_err(anyhow::Error::msg)?;
    let mut dirs: Vec<_> = fs::read_dir(raw)?
        .filter_map(|e| e.ok())
        .map(|e| e.path())
        .filter(|p| p.join("manifest.json").is_file())
        .collect();
    dirs.sort();
    let (mut games, mut copied, mut added, mut carried, mut unadmitted) = (0, 0, 0, 0, 0);
    // Only train-split games ever enter a ledger.
    let mut carry = |old: &Path, new: &Path, seed: u64| -> Result<()> {
        let Some((from, to)) = &ledgers else { return Ok(()) };
        if gen0::split(seed) != 0 {
            return Ok(());
        }
        match from.carry_over(old, new, to) {
            Ok(_) => carried += 1,
            Err(e) if e.downcast_ref::<std::io::Error>().is_some_and(|e| e.kind() == std::io::ErrorKind::NotFound) => {
                unadmitted += 1
            }
            Err(e) => return Err(e.context(format!("carry-over of {seed}"))),
        }
        Ok(())
    };
    for dir in &dirs {
        let m: RawGameManifest = serde_json::from_slice(&fs::read(dir.join("manifest.json"))?)?;
        let turns: serde_json::Value = serde_json::from_slice(&fs::read(dir.join("turns.json"))?)?;
        let publish = |deal: &Deal, side: &gen0::Stage2TargetsV1| {
            stage2_raw::publish_with_turns(
                Path::new(out),
                m.generation,
                deal,
                side,
                &m.actor_checkpoint_sha256,
                &m.producer_binary_sha256,
                m.search_seed,
                Some(&turns),
            )
        };
        games += 1;
        let g = match stage2_tape::replay(dir, &k, &l) {
            Ok(g) => g,
            Err(e) if format!("{e:#}").contains("late exchange") => {
                // The exchanged tiles are not logged. Keep the game as published.
                let (deal, side) = m.shard.read_with_targets(dir)?.pop().context("missing game")?;
                let new = publish(&deal, &side.context("missing targets")?)?;
                carry(dir, &new, m.seed)?;
                copied += 1;
                continue;
            }
            Err(e) => return Err(e.context(format!("{}", dir.display()))),
        };
        let mut rows = g.deal.rows.clone();
        let certificate = match g.certificate {
            Some(ply) => {
                let row = rows.pop().context("certificate row")?;
                ensure!(row.depth == 0 && row.bag == 0 && row.ply == ply && row.proof_ply == Some(ply));
                Some(row)
            }
            None => None,
        };
        ensure!(rows.iter().all(|r| r.bag > 0), "source already has played empty rows");
        let events: Vec<_> = g.steps.iter().map(|s| Event::new(s.action, s.score)).collect();
        for (ply, s) in g.steps.iter().enumerate().filter(|(_, s)| s.unproved_empty) {
            let turn = s.before.observation(Seat::First).public.turn;
            let mut row = s.tape.empty_row(&s.before, ply as u16);
            row.reply = events.get(ply).copied();
            row.reply2 = events.get(ply + 1).copied();
            row.spread = oriented(g.spread, 1 - turn);
            row.proof_ply = g.certificate;
            rows.push(row);
            added += 1;
        }
        rows.extend(certificate);
        let deal = Deal {
            seed: g.deal.seed,
            handicap: g.deal.handicap,
            rows,
            proofs: g.deal.proofs,
            explored_turns: g.deal.explored_turns,
            factual_turns: g.deal.factual_turns,
        };
        let new = publish(&deal, &g.side)?;
        carry(dir, &new, m.seed)?;
    }
    println!(
        "{}",
        serde_json::json!({"games":games,"copied_unchanged":copied,"played_empty_rows_added":added,
            "admissions_carried_over":carried,"train_games_without_admission":unadmitted})
    );
    Ok(())
}
