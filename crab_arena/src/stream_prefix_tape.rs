use super::{Key, Receipt, Shard, SiblingField, checked};
use anyhow::{Context, Result, ensure};
use crab_core::{
    klv::Klv,
    movegen::{Action, Kwg, generate},
    player::{
        Candidate,
        searched_settlement::{Deals, ReplyTape},
    },
};
use serde::{Deserialize, Serialize};
use std::io::Cursor;

pub const FILE: &str = "searched-prefix.bin";
pub const INNER: u64 = 8;
pub const NODES: u64 = 8192;

#[derive(Serialize, Deserialize, Clone, PartialEq, Eq)]
pub struct PrefixReceipt {
    schema: String,
    policy: String,
    inner_worlds: u64,
    empty_nodes: u64,
    max_replies: u8,
    sha256: String,
}

impl PrefixReceipt {
    pub fn new(sha256: String) -> Self {
        Self {
            schema: "searched-prefix-v1".into(),
            policy: "Searched".into(),
            inner_worlds: INNER,
            empty_nodes: NODES,
            max_replies: 3,
            sha256,
        }
    }
}

#[derive(Serialize, Deserialize)]
pub struct PrefixCell {
    pub replies: Vec<(Key, i32)>,
    /// Number of replies AFTER the forced move to the first terminal/empty-bag state.
    /// Offline three-reply reconstruction uses u64::MAX when the boundary is beyond the tape.
    pub stop_ply: u64,
    pub terminal_at_stop: bool,
    /// Sampled draw ordinal zero, states after the forced action and each saved reply.
    pub fingerprints: Option<Vec<[u8; 32]>>,
}

impl TryFrom<ReplyTape> for PrefixCell {
    type Error = anyhow::Error;
    fn try_from(tape: ReplyTape) -> Result<Self> {
        let (stop_ply, terminal_at_stop) = tape.stop.context("missing settlement boundary")?;
        Ok(Self {
            replies: tape
                .replies
                .into_iter()
                .map(|(a, s)| (a.into(), s))
                .collect(),
            stop_ply,
            terminal_at_stop,
            fingerprints: tape.fingerprints,
        })
    }
}

#[derive(Serialize, Deserialize)]
pub struct FieldTape {
    pub identity: [u8; 32],
    pub draws: Vec<u64>,
    pub actions: Vec<(Key, i32)>,
    /// Ordered by draw ordinal then sibling action index, exactly like spreads.
    pub worlds: Vec<Vec<PrefixCell>>,
}

impl FieldTape {
    /// Rebuild sampled states by legal move replay without searching a reply.
    pub fn verify_sample(&self, field: &SiblingField, lex: &Kwg, klv: &Klv) -> Result<()> {
        let view = field.input.view();
        let deals = Deals::new(lex, &view);
        let root = deals.fork(&deals.sample(self.draws[0]));
        for (cell, a) in self.worlds[0].iter().zip(&field.actions) {
            let mut state = root
                .play(&Candidate {
                    action: a.action,
                    score: a.score,
                    prior: 0.,
                    samples: 0,
                    mean: 0.,
                })
                .searched_prefix(INNER);
            let hashes = cell
                .fingerprints
                .as_ref()
                .context("missing sampled state digests")?;
            ensure!(state.physical_digest() == hashes[0]);
            for ((key, score), expected) in cell.replies.iter().zip(&hashes[1..]) {
                ensure!(!state.is_terminal() && state.bag_tiles() > 0);
                let v = state.next_view();
                let legal = generate(lex, &v.board, &[v.rack], state.bag_tiles());
                let chosen = legal
                    .iter()
                    .find(|m| Key::from(m.action) == *key && m.score == *score)
                    .context("illegal recorded reply or score")?;
                state.play_recorded((chosen.action, *score), klv);
                ensure!(
                    state.physical_digest() == *expected,
                    "physical prefix digest mismatch"
                );
            }
            let stopped = state.is_terminal() || state.bag_tiles() == 0;
            ensure!(stopped == (cell.stop_ply <= 3));
            if stopped {
                ensure!(cell.terminal_at_stop == state.is_terminal());
            }
        }
        Ok(())
    }
}

impl Shard {
    /// Supply this shard's fields from Shard::read in order. Old shards return None.
    pub fn read_prefix_tapes(&self, fields: &[SiblingField]) -> Result<Option<Vec<FieldTape>>> {
        let receipt: Receipt = serde_json::from_slice(&checked(
            &self.directory.join("receipt.json"),
            self.digest(),
        )?)?;
        let part = receipt
            .parts
            .iter()
            .find(|p| p.split == self.split)
            .context("missing split")?;
        let Some(meta) = &part.prefix_tape else {
            return Ok(None);
        };
        ensure!(*meta == PrefixReceipt::new(meta.sha256.clone()) && fields.len() == part.groups);
        let raw = checked(&self.directory.join(&self.split).join(FILE), &meta.sha256)?;
        Ok(Some(FieldTape::decode_all(&raw, fields)?))
    }
}

impl FieldTape {
    pub fn decode_all(raw: &[u8], fields: &[SiblingField]) -> Result<Vec<Self>> {
        let mut cursor = Cursor::new(raw);
        let mut tapes = Vec::with_capacity(fields.len());
        for field in fields {
            let tape: FieldTape = bincode::deserialize_from(&mut cursor)?;
            ensure!(
                field.identity == tape.identity
                    && field.draws == tape.draws
                    && tape.worlds.len() == field.draws.len()
            );
            ensure!(
                tape.actions.len() == field.actions.len()
                    && tape
                        .actions
                        .iter()
                        .zip(&field.actions)
                        .all(|((key, s), a)| *key == Key::from(a.action) && *s == a.score)
            );
            for (ordinal, world) in tape.worlds.iter().enumerate() {
                ensure!(world.len() == field.actions.len());
                for cell in world {
                    ensure!(cell.replies.len() as u64 == cell.stop_ply.min(3));
                    ensure!(
                        cell.fingerprints.as_ref().map(Vec::len)
                            == (ordinal == 0).then_some(cell.replies.len() + 1)
                    );
                }
            }
            tapes.push(tape);
        }
        ensure!(
            cursor.position() == raw.len() as u64,
            "trailing prefix bytes"
        );
        Ok(tapes)
    }
}
