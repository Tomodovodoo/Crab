use crate::factual::{self, Record};
use anyhow::{Context, Result, ensure};
use crab_core::{
    klv::Klv,
    movegen::{self, Action, Kwg},
    player::{
        Candidate, View,
        searched_settlement::{Deals, Policy},
    },
};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::{
    fs,
    io::{BufWriter, Write},
    path::Path,
};

#[derive(Serialize, Deserialize)]
pub struct Reply {
    pub board: Vec<u8>,
    pub rack: [u8; 27],
    pub unseen: [u8; 27],
    pub scores: [i32; 2],
    pub bag: usize,
    pub opponent: usize,
    pub scoreless: u8,
    pub slots: [u16; 7],
    pub score: i32,
    pub mover_spread: i32,
}
impl Reply {
    pub fn view(&self) -> Result<View> {
        let board: [u8; 225] = self
            .board
            .as_slice()
            .try_into()
            .context("reply board length")?;
        ensure!(self.scoreless < 6 && self.opponent <= 7);
        let mut inventory = [0_u16; 27];
        for tile in board.into_iter().filter(|&t| t != 0) {
            let letter = tile & 127;
            ensure!((1..=26).contains(&letter), "invalid board tile");
            inventory[if tile & 128 != 0 {
                26
            } else {
                usize::from(letter - 1)
            }] += 1;
        }
        for (t, n) in inventory.iter().enumerate() {
            ensure!(
                n + u16::from(self.rack[t]) + u16::from(self.unseen[t])
                    == u16::from(crab_core::referee::DISTRIBUTION[t]),
                "reply tile inventory"
            );
        }
        let count = |rack: &crab_core::Rack| rack.iter().map(|&n| usize::from(n)).sum::<usize>();
        ensure!(count(&self.rack) <= 7 && count(&self.unseen) == self.bag + self.opponent);
        Ok(View {
            board,
            rack: self.rack,
            unseen: self.unseen,
            opponent_rack_size: self.opponent,
            scores: self.scores,
            scoreless: self.scoreless,
            last: None,
        })
    }
}
#[derive(Serialize, Deserialize)]
pub struct FirstReplyControl {
    pub changed: bool,
    pub greedy_score: i32,
    pub greedy_bingo: bool,
    /// Settled spread for the original root mover.
    pub greedy_spread: i32,
}
#[derive(Serialize, Deserialize)]
pub struct Branch {
    pub legal_row: usize,
    pub spread: i32,
    pub first_empty_exact: Option<bool>,
    pub reply: Option<Reply>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub first_reply_control: Option<FirstReplyControl>,
}
#[derive(Serialize, Deserialize)]
pub struct World {
    pub deal: u64,
    pub branches: Vec<Branch>,
}
#[derive(Serialize, Deserialize)]
pub struct Group {
    pub seed: u64,
    pub leg: u8,
    pub ply: u16,
    pub ordinal: usize,
    pub worlds: Vec<World>,
}

pub(crate) fn forced_pair(
    lex: &Kwg,
    klv: &Klv,
    r: &Record,
) -> Result<(Vec<movegen::PackedMove>, Vec<usize>)> {
    let i = &r.input;
    let v = i.view();
    let moves = movegen::generate(lex, &v.board, &[v.rack], i.bag.into());
    let chosen = moves
        .iter()
        .position(|m| m.action == r.played && m.score == i32::from(r.score))
        .context("teacher action missing")?;
    let mut alternate = None;
    for (row, m) in moves.iter().enumerate().filter(|(j, _)| *j != chosen) {
        let kept = std::array::from_fn(|t| v.rack[t] - m.consumed[t]);
        let eq = m.score as f32 + klv.leave_value(&kept);
        if alternate.is_none_or(|(_, score)| eq > score) {
            alternate = Some((row, eq));
        }
    }
    let picks: Vec<_> = std::iter::once(chosen)
        .chain(alternate.map(|(j, _)| j))
        .collect();
    Ok((moves, picks))
}

fn group(
    lex: &Kwg,
    klv: &Klv,
    r: &Record,
    ordinal: usize,
    worlds: usize,
    inner: u64,
    nodes: u64,
    reply_control: bool,
) -> Result<Group> {
    let v = r.input.view();
    let (moves, picks) = forced_pair(lex, klv, r)?;
    let deals = Deals::new(lex, &v);
    let mut samples = Vec::with_capacity(worlds);
    for repeat in 0..worlds {
        let digest = Sha256::digest(format!(
            "searched-forks-v1/{}/{}/{}/{repeat}",
            r.seed, r.leg, r.ply
        ));
        let deal = u64::from_le_bytes(digest[..8].try_into()?);
        let root = deals.fork(&deals.sample(deal));
        let mut branches = Vec::new();
        for &j in &picks {
            let m = &moves[j];
            let after = root.play(&Candidate {
                action: m.action,
                score: m.score,
                prior: 0.,
                samples: 0,
                mean: 0.,
            });
            let result = after
                .settle(klv, Policy::Searched, inner, nodes)
                .map_err(anyhow::Error::msg)?;
            let first_reply_control = if reply_control && let Some(chosen) = result.first_reply {
                let greedy = after.static_reply(klv).context("missing static reply")?;
                let changed = chosen != greedy;
                let greedy_spread = if changed {
                    after
                        .settle(klv, Policy::StaticFirst, inner, nodes)
                        .map_err(anyhow::Error::msg)?
                        .spread
                } else {
                    result.spread
                };
                Some(FirstReplyControl {
                    changed,
                    greedy_score: greedy.1,
                    greedy_bingo: matches!(greedy.0, Action::Place(slots) if slots[6] != 0),
                    greedy_spread,
                })
            } else {
                None
            };
            let reply = match (after.reply_view(), result.first_reply) {
                (Some(s), Some((a, score))) => Some(Reply {
                    board: s.board.to_vec(),
                    rack: s.rack,
                    unseen: s.unseen,
                    scores: s.scores,
                    opponent: s.opponent_rack_size,
                    bag: s.unseen.iter().map(|&n| usize::from(n)).sum::<usize>()
                        - s.opponent_rack_size,
                    scoreless: s.scoreless,
                    slots: if let Action::Place(slots) = a {
                        slots
                    } else {
                        [0; 7]
                    },
                    score,
                    mover_spread: -result.spread,
                }),
                (None, None) => None,
                _ => anyhow::bail!("missing reply"),
            };
            branches.push(Branch {
                legal_row: j,
                spread: result.spread,
                first_empty_exact: result.empty_proved,
                reply,
                first_reply_control,
            });
        }
        samples.push(World { deal, branches });
    }
    Ok(Group {
        seed: r.seed,
        leg: r.leg,
        ply: r.ply,
        ordinal,
        worlds: samples,
    })
}
pub fn generate(args: &[String]) -> Result<()> {
    let reply_control = args.first().is_some_and(|s| s == "--reply-control");
    let args = if reply_control { &args[1..] } else { args };
    let [
        dir,
        graph,
        leaves,
        split,
        offset,
        count,
        worlds,
        inner,
        nodes,
        output,
    ] = args
    else {
        anyhow::bail!(
            "FACTUAL_DIR KWG KLV train|dev OFFSET ROOTS WORLDS INNER_WORLDS NODES NEW_DIR"
        )
    };
    let dir = Path::new(dir);
    let output = Path::new(output);
    let offset: usize = offset.parse()?;
    let count: usize = count.parse()?;
    let worlds: usize = worlds.parse()?;
    let inner = inner.parse()?;
    let nodes = nodes.parse()?;
    ensure!(count > 0 && worlds > 0 && nodes > 0 && inner > 0 && !output.exists());
    ensure!(factual::digest(graph.as_ref())? == factual::GRAPH);
    let lex = Kwg::from_bytes(&fs::read(graph)?).map_err(anyhow::Error::msg)?;
    let klv = Klv::from_bytes(&fs::read(leaves)?).map_err(anyhow::Error::msg)?;
    let mut roots = Vec::new();
    let mut ordinal = 0;
    factual::read(dir, split, |r| {
        if r.eligible && r.input.bag >= 8 {
            let key = Sha256::digest(format!("searched-forks-v1/{}/{}/{}", r.seed, r.leg, r.ply));
            roots.push((key, ordinal, r));
        }
        ordinal += 1;
        Ok(())
    })?;
    roots.sort_unstable_by_key(|r| r.0);
    let roots = roots
        .get(offset..offset.checked_add(count).context("range overflow")?)
        .context("requested roots unavailable")?;
    let tmp = tempfile::tempdir_in(output.parent().context("output parent")?)?;
    let rows = tmp.path().join("groups.jsonl");
    let mut out = BufWriter::new(fs::File::create(&rows)?);
    for chunk in roots.chunks(64) {
        let groups = chunk
            .par_iter()
            .map(|(_, ordinal, r)| {
                group(&lex, &klv, r, *ordinal, worlds, inner, nodes, reply_control)
            })
            .collect::<Result<Vec<_>>>()?;
        for group in groups {
            serde_json::to_writer(&mut out, &group)?;
            out.write_all(b"\n")?;
        }
    }
    out.flush()?;
    drop(out);
    let manifest = serde_json::json!({"schema":"searched-forks-v1","factual":factual::digest(&dir.join("manifest.json"))?,"kwg":factual::GRAPH,"klv":factual::digest(leaves.as_ref())?,"split":split,"offset":offset,"roots":count,"worlds":worlds,"inner":inner,"nodes":nodes,"first_reply_control":reply_control,"rows_sha256":factual::digest(&rows)?});
    fs::write(
        tmp.path().join("manifest.json"),
        serde_json::to_vec_pretty(&manifest)?,
    )?;
    fs::rename(tmp.path(), output)?;
    Ok(())
}
