//! A single recorded actor decision, with a second move played to settlement
//! from exactly the same state. Training data only. No policy or reply targets.
use crate::{
    factual,
    gen0::{self, PublicAction, Row},
    greedy_leaf,
};
use anyhow::{Context, Result, ensure};
use crab_core::{Rack, movegen::Action, player::View, referee};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::{fs, path::Path};

pub const SCHEMA: &str = "actor-siblings-v1";
pub const PAIR_FILE: &str = "actor-siblings.jsonl";
pub const RIVAL_FILE: &str = "actor-rival-turns.jsonl";

/// Same permanent split as continuous_selfplay.py for loop-native sources.
pub fn is_train(source: u64) -> bool {
    let h = Sha256::digest(format!("continuous-split:{source}"));
    u32::from_be_bytes(h[..4].try_into().unwrap()) % 100 >= 5
}

pub fn check_split(source: u64, split: &str, training: bool) -> Result<()> {
    ensure!(
        is_train(source) == training && split == if training { "train" } else { "holdout" },
        "source {source} has the wrong permanent split"
    );
    Ok(())
}

/// Drawn before the opening, independently of the referee and actor RNGs.
/// The first crossing from above 8 cannot jump directly to a bag below 2.
pub fn assignment(seed: u64) -> (u8, bool) {
    let h = Sha256::digest(format!("continuous-fork-v1:{seed}"));
    let threshold = 8 + u32::from_be_bytes(h[..4].try_into().unwrap()) % 78;
    (threshold as u8, h[4] < 128)
}

pub fn root_identity(v: &View, seat: usize, bag: usize) -> String {
    let mut sha = Sha256::new();
    sha.update(v.board);
    sha.update(v.rack);
    sha.update(v.unseen);
    for s in v.scores {
        sha.update(s.to_le_bytes());
    }
    sha.update([
        seat as u8,
        bag as u8,
        v.opponent_rack_size as u8,
        v.scoreless,
    ]);
    format!("{:x}", sha.finalize())
}

/// The last tape event, followed by work *after* the shared decision.
/// End spreads in the tape are in the seat-to-move frame at that ply.
#[derive(Debug, Deserialize, Serialize)]
pub struct Finish {
    pub ply: u16,
    pub exact_spread: Option<i32>,
    pub terminal_spread: Option<i32>,
    pub net_evaluations: u64,
    pub rollouts: u64,
    pub first_reply_seed: Option<u64>,
}

#[derive(Debug, Deserialize, Serialize)]
pub struct ActorPair {
    pub schema: String,
    pub split: String,
    pub block: u32,
    pub checkpoint: String,
    pub source: u64,
    pub seed: u64,
    pub threshold: u8,
    pub root_ply: u16,
    pub root_seat: usize,
    pub root_bag: u8,
    pub root_identity: String,
    pub rack: Rack,
    pub scoreless: u8,
    /// Shared selection. Native late turns have no net budget or rank.
    pub cap: u64,
    pub selection_world_seed: Option<u64>,
    pub ranks: Option<[usize; 2]>,
    /// Recorded move first, forced alternative second, both last-mover first.
    pub rows: [Row; 2],
    pub finishes: [Finish; 2],
    pub worlds: usize,
    pub spreads: [[i32; 2]; 1],
}

impl ActorPair {
    pub fn validate(&self) -> Result<()> {
        check_split(self.source, &self.split, true)?;
        ensure!(self.schema == SCHEMA && self.seed == self.source && self.worlds == 1);
        ensure!(
            self.checkpoint.len() == 64 && self.checkpoint.bytes().all(|c| c.is_ascii_hexdigit())
        );
        ensure!(
            self.root_ply > 0
                && self.root_seat == usize::from(self.root_ply % 2)
                && self.threshold == assignment(self.seed).0
                && (2..=self.threshold).contains(&self.root_bag)
        );
        if self.root_bag >= 8 {
            ensure!(
                self.cap > 0
                    && self.selection_world_seed.is_some()
                    && self.ranks.is_some_and(|[a, b]| a != b && a < 4 && b < 4)
            );
        } else {
            ensure!(self.cap == 0 && self.selection_world_seed.is_none() && self.ranks.is_none());
        }
        let [a, b] = &self.rows;
        ensure!(
            a.board != b.board || a.kept[0] != b.kept[0],
            "duplicate action"
        );
        ensure!(a.kept[1] == b.kept[1] && a.history[0] == b.history[0]);
        for (i, (row, end)) in self.rows.iter().zip(&self.finishes).enumerate() {
            ensure!(
                row.ply.checked_sub(1) == Some(self.root_ply)
                    && row.depth == 1
                    && row.spread == self.spreads[0][i]
                    && end.ply >= row.ply
            );
            let final_value = end
                .exact_spread
                .xor(end.terminal_spread)
                .context("missing or ambiguous settlement")?;
            ensure!(row.proof_ply == end.exact_spread.map(|_| end.ply));
            let sign = if end.ply % 2 == self.root_ply % 2 {
                1
            } else {
                -1
            };
            ensure!(
                final_value.checked_mul(sign) == Some(row.spread),
                "settlement in wrong frame"
            );
            self.check_row(row)?;
        }
        Ok(())
    }

    /// Undo the public move and verify that both rows encode the same source
    /// position. In particular neither post-refill rack belongs in the row.
    fn check_row(&self, row: &Row) -> Result<()> {
        ensure!(greedy_leaf::inventory(&row.board, &row.kept)? == row.unassigned);
        let mut board = row.board;
        let event = row.history[1].context("missing sibling action")?;
        let mut used = [0; 27];
        for ((n, count), held) in used.iter_mut().zip(self.rack).zip(row.kept[0]) {
            *n = count.checked_sub(held).context("kept an undrawn tile")?;
        }
        let mut bag = self.root_bag;
        match event.action {
            PublicAction::Place(slots) => {
                let action = Action::Place(slots);
                let referee::Action::Place(ts) =
                    referee::Action::try_from(action).map_err(anyhow::Error::msg)?
                else {
                    unreachable!()
                };
                ensure!(used == action.consumed());
                bag = bag.saturating_sub(ts.len() as u8);
                for t in ts {
                    let tile = &mut board[usize::from(t.square)];
                    ensure!(*tile == (t.tile.letter + 1) | (u8::from(t.tile.blank) << 7));
                    *tile = 0;
                }
            }
            PublicAction::Exchange(n) => {
                ensure!(bag >= 7 && n > 0 && used.iter().sum::<u8>() == n && event.score == 0)
            }
            PublicAction::Pass => ensure!(used == [0; 27] && event.score == 0),
        }
        ensure!(
            self.scoreless < 6
                && row.bag == bag
                && row.scoreless
                    == if event.score == 0 {
                        self.scoreless + 1
                    } else {
                        0
                    }
        );
        let unseen = greedy_leaf::inventory(&board, &[self.rack, [0; 27]])?;
        ensure!(
            self.rack.iter().sum::<u8>() == 7 && unseen.iter().sum::<u8>() == self.root_bag + 7
        );
        let scores = [
            row.scores[0]
                .checked_sub(event.score)
                .context("score overflow")?,
            row.scores[1],
        ];
        let v = View {
            board,
            rack: self.rack,
            unseen,
            opponent_rack_size: 7,
            scores,
            scoreless: self.scoreless,
            last: None,
        };
        ensure!(
            root_identity(&v, self.root_seat, self.root_bag.into()) == self.root_identity,
            "sibling root differs"
        );
        Ok(())
    }

    /// The manifest and both logs were published in the same game-directory
    /// rename. An older game has neither side file. Fail closed on a partial pair.
    pub fn read(dir: &Path) -> Result<Option<Self>> {
        let path = dir.join(PAIR_FILE);
        let rival = dir.join(RIVAL_FILE);
        let m: serde_json::Value = serde_json::from_slice(&fs::read(dir.join("manifest.json"))?)?;
        if m.get("actor_pair_sha256").is_none() {
            ensure!(
                !path.try_exists()?
                    && !rival.try_exists()?
                    && m.get("rival_turns_sha256").is_none(),
                "uncommitted actor pair"
            );
            return Ok(None);
        }
        let bytes = fs::read(path)?;
        ensure!(m["actor_pair_sha256"] == format!("{:x}", Sha256::digest(&bytes)));
        let pair: Self = serde_json::from_slice(&bytes)?;
        pair.validate()?;
        ensure!(
            m["schema"] == "continuous-outcome-v1"
                && m["target"] == "settled-outcome"
                && m.get("entry").is_none()
                && m["seed"] == pair.seed
                && m["checkpoint"] == pair.checkpoint
                && m["generation"] == pair.block
                && m["graph"] == factual::GRAPH
                && m["klv"] == gen0::KLV_SHA256
                && m["turns_sha256"] == factual::digest(&dir.join("turns.jsonl"))?
                && m["rival_turns_sha256"] == factual::digest(&rival)?,
            "actor pair provenance mismatch"
        );
        Ok(Some(pair))
    }
}

#[test]
fn relabeling_a_holdout_does_not_make_it_trainable() {
    // Frozen buffer buckets 0 and 33, respectively.
    let held = 7_300_000_000_939_009;
    let train = 7_300_000_001_009_695;
    assert!(check_split(held, "holdout", false).is_ok());
    assert!(check_split(held, "train", true).is_err());
    assert!(check_split(train, "train", true).is_ok());
    assert!(check_split(train, "holdout", false).is_err());
}
