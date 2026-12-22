//! One completed self-play game, published outside the trainer's eligible set.
use crate::{
    factual,
    gen0::{self, Deal, Shard, Stage2TargetsV1},
};
use anyhow::{Result, ensure};
use serde::{Deserialize, Serialize};
use std::{
    fs,
    io::{BufWriter, Write},
    path::{Path, PathBuf},
};

pub fn allocators(halving: bool) -> serde_json::Value {
    serde_json::json!({"fast":"top-two","full":if halving {"halving"} else {"top-two"}})
}

pub fn late_policy(prune: bool) -> &'static str {
    if prune { "paired-halving-1024" } else { "flat-1024" }
}

#[derive(Serialize, Deserialize)]
pub struct RawGameManifest {
    pub schema: String,
    pub generation: u32,
    pub seed: u64,
    pub leg: u8,
    pub actor_checkpoint_sha256: String,
    pub producer_binary_sha256: String,
    pub search_seed: u64,
    /// Missing on legacy flat-1,024 producer games.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub late_policy: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub allocators: Option<serde_json::Value>,
    pub kwg_sha256: String,
    pub klv_sha256: String,
    /// One flag per played action. Train a reply only when its own search qualified.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub policy_eligible: Option<Vec<bool>>,
    /// How sibling labels were priced: absent or "public" for worlds drawn
    /// from the root mover's unseen pool, "opponent-keep" when every label
    /// world gave the opponent its actual kept leave.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sibling_pricing: Option<String>,
    pub shard: Shard,
}

/// Publish a single finished game. A nonempty published directory cannot
/// be replaced by rename. A retry verifies both lineage and on-disk bytes.
pub fn publish(
    raw: &Path,
    generation: u32,
    deal: &Deal,
    targets: &Stage2TargetsV1,
    actor_hash: &str,
    producer_hash: &str,
    search_seed: u64,
) -> Result<PathBuf> {
    publish_with_turns(
        raw,
        generation,
        deal,
        targets,
        actor_hash,
        producer_hash,
        search_seed,
        None,
    )
}

pub fn publish_with_turns(
    raw: &Path,
    generation: u32,
    deal: &Deal,
    targets: &Stage2TargetsV1,
    actor_hash: &str,
    producer_hash: &str,
    search_seed: u64,
    turns: Option<&serde_json::Value>,
) -> Result<PathBuf> {
    ensure!(deal.factual_turns > 0, "empty game");
    for h in [actor_hash, producer_hash] {
        ensure!(
            h.len() == 64
                && h.bytes()
                    .all(|c| c.is_ascii_hexdigit() && !c.is_ascii_uppercase()),
            "invalid SHA-256"
        );
    }
    let parent = raw.join(generation.to_string());
    fs::create_dir_all(&parent)?;
    let dir = parent.join(deal.seed.to_string());
    let stage = tempfile::Builder::new()
        .prefix(".pending-")
        .tempdir_in(&parent)?;
    let filename = Shard::name(deal.seed);
    let path = stage.path().join(&filename);
    let mut file = BufWriter::new(fs::File::create_new(&path)?);
    gen0::write_game_with_targets(&mut file, deal, true, Some(targets))?;
    file.flush()?;
    file.get_ref().sync_all()?;
    drop(file);
    let mut rows = [0; 3];
    rows[gen0::split(deal.seed)] = deal.rows.len();
    let policy_eligible = turns.map(|tape| -> Result<Vec<bool>> {
        let entries = tape["turns"].as_array().ok_or_else(|| anyhow::anyhow!("missing turn log"))?;
        ensure!(tape["seed"] == deal.seed && tape["leg"] == 0 && entries.len() == deal.factual_turns as usize);
        entries.iter().enumerate().map(|(ply, turn)| {
            ensure!(turn["ply"] == ply);
            if turn["kind"] == "late" { return Ok(false); }
            turn["policy_eligible"].as_bool().ok_or_else(|| anyhow::anyhow!("missing search eligibility at {ply}"))
        }).collect()
    }).transpose()?;
    let manifest = RawGameManifest {
        schema: "stage2-raw-game-v1".into(),
        generation,
        seed: deal.seed,
        leg: 0,
        actor_checkpoint_sha256: actor_hash.into(),
        producer_binary_sha256: producer_hash.into(),
        search_seed,
        allocators: turns.and_then(|t| t.get("allocators")).cloned(),
        late_policy: turns.and_then(|t| t["late_policy"].as_str()).map(str::to_owned),
        kwg_sha256: factual::GRAPH.into(),
        klv_sha256: gen0::KLV_SHA256.into(),
        policy_eligible,
        sibling_pricing: turns
            .and_then(|tape| tape["sibling_pricing"].as_str())
            .filter(|&kind| kind != "public")
            .map(String::from),
        shard: Shard {
            second_events: true,
            stage2_targets_v1: true,
            first: deal.seed,
            games: 1,
            rows,
            sha256: factual::digest(&path)?,
        },
    };
    if let Some(turns) = turns {
        let mut f = fs::File::create_new(stage.path().join("turns.json"))?;
        serde_json::to_writer(&mut f, turns)?;
        f.sync_all()?;
    }
    let mut f = fs::File::create_new(stage.path().join("manifest.json"))?;
    serde_json::to_writer(&mut f, &manifest)?;
    f.sync_all()?;
    drop(f);
    if let Err(e) = fs::rename(stage.path(), &dir) {
        if !dir.is_dir() {
            return Err(e.into());
        }
        let existing: RawGameManifest =
            serde_json::from_slice(&fs::read(dir.join("manifest.json"))?)?;
        ensure!(
            serde_json::to_value(existing)? == serde_json::to_value(&manifest)?
                && factual::digest(&dir.join(filename))? == manifest.shard.sha256,
            "raw game ID conflict"
        );
    }
    Ok(dir)
}

/// Append the draw for events[ply] immediately after the referee accepts it.
/// Initial rack draws are outside the played-action sequence.
pub fn record_refill(counts: &mut Vec<u8>, game: &crab_core::referee::Referee) -> Result<()> {
    use crab_core::Seat;
    let public = game.observation(Seat::First).public;
    ensure!(
        public.history.len() == counts.len() + 1,
        "refill event out of sequence"
    );
    let mover = if public.turn == 1 {
        Seat::First
    } else {
        Seat::Second
    };
    let obs = game.observation(mover);
    let draw = obs
        .own
        .private_history
        .last()
        .ok_or_else(|| anyhow::anyhow!("missing draw"))?;
    counts.push(draw.drawn.iter().sum());
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crab_core::{
        Seat,
        referee::{Action, Referee},
    };

    #[test]
    fn refill_indices_follow_the_played_actions() -> Result<()> {
        let mut game = Referee::new(73);
        let mut counts = Vec::new();
        let initial_bag = game.observation(Seat::First).bag_size;
        for (seat, n) in [(Seat::First, 2), (Seat::Second, 5)] {
            let rack = game.observation(seat).own.rack;
            let mut left = n;
            let discard = rack.map(|k| {
                let take = k.min(left);
                left -= take;
                take
            });
            assert_eq!(left, 0);
            game.play(Action::Exchange(discard), |_| true).unwrap();
            record_refill(&mut counts, &game)?;
            assert_eq!(game.observation(Seat::First).bag_size, initial_bag);
        }
        game.play(Action::Pass, |_| true).unwrap();
        record_refill(&mut counts, &game)?;
        assert_eq!(counts, [2, 5, 0]);
        assert!(record_refill(&mut counts, &game).is_err());
        Ok(())
    }
}
