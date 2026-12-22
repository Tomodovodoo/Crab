//! Paired public afterboards for the searched root value and allocation heads.
//! A group stores two root observations once. Common hidden deals belong to
//! the targets and never to the root network's input.
use crate::{
    cf_shard::Key,
    factual::{self, Record},
    searched_forks::forced_pair,
};
use anyhow::{Context, Result, ensure};
use crab_core::{
    klv::Klv,
    movegen::{Action, Kwg},
    player::{
        Candidate,
        searched_settlement::{Deals, Policy},
    },
};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::{
    collections::HashSet,
    fs,
    io::{BufRead, BufReader, BufWriter, Write},
    path::Path,
};
pub mod loss;
pub mod diagnostics;
pub mod native_duel;
pub mod rack_refills;
pub mod reply_advantage;
pub mod contests;
pub mod depletion_targets;
#[cfg(feature = "searched-axial")]
pub mod scorer;
#[cfg(feature = "searched-axial")]
pub mod afterfield;
#[cfg(feature = "trajectory")]
pub mod trajectory;

const SCHEMA: &str = "searched-root-afterboard-v1";

#[derive(Serialize, Deserialize)]
pub struct Four {
    pub margin: f32,
    pub plies: u8,
    pub terminal: bool,
    /// Native match estimate on the same physical deal with four greedy replies.
    pub native_mp: f32,
}
#[derive(Serialize, Deserialize)]
pub struct Response {
    pub action: Key,
    pub score: i32,
}
#[derive(Serialize, Deserialize)]
pub struct Sibling {
    pub board: Vec<u8>,
    pub context: Vec<f32>,
    pub after_margin: i32,
    pub settled_spreads: Vec<i32>,
    pub four: Vec<Four>,
    pub replies: Vec<Response>,
    pub first_empty_exact: Vec<Option<bool>>,
    pub legal_row: usize,
    pub action: Key,
    pub score: i32,
    pub static_equity: f32,
}
#[derive(Serialize, Deserialize)]
pub struct Group {
    pub seed: u64,
    pub leg: u8,
    pub ply: u16,
    pub ordinal: usize,
    pub identity: [u8; 32],
    pub before: Vec<u8>,
    pub rack: crab_core::Rack,
    pub scores: [i16; 2],
    pub bag: u8,
    pub scoreless: u8,
    pub opponent_count: u8,
    pub siblings: [Sibling; 2],
    pub world_seeds: Vec<u64>,
    /// Privileged supervision for a responder query, separate from root inputs.
    pub responder_racks: Vec<crab_core::Rack>,
}

impl Group {
    pub fn view_and_candidates(&self) -> Result<(crab_core::player::View, [Candidate; 2])> {
        let board = self.before.as_slice().try_into()?;
        let mut unseen = [0; 27];
        for tile in crab_inference::fixture::unseen(&board, &self.rack) {
            unseen[tile as usize] += 1;
        }
        let view = crab_core::player::View {
            board,
            rack: self.rack,
            unseen,
            scores: self.scores.map(i32::from),
            opponent_rack_size: self.opponent_count.into(),
            scoreless: self.scoreless,
            last: None,
        };
        let field = self.siblings.each_ref().map(|s| Candidate {
            action: match &s.action {
                Key::Place(a) => Action::Place(*a),
                Key::Exchange(r) => Action::Exchange(*r),
                Key::Pass => Action::Pass,
            },
            score: s.score,
            prior: s.static_equity,
            samples: 0,
            mean: 0.,
        });
        Ok((view, field))
    }
}

/// Construct the root's observation before revealing a single refill tile.
/// For exchanges the returned tiles and the original unseen pool stay separate:
/// the returned tiles cannot be drawn as replacements for this exchange.
pub fn root_input(
    r: &factual::Input,
    action: Action,
    score: i32,
) -> Result<([u8; 225], [f32; 128], i32)> {
    let (board, kept) = r.after(action)?;
    let mut c = [0.; 128];
    for t in 0..27 {
        c[t] = f32::from(kept[t]) / 4.;
        c[27 + t] = f32::from(r.unseen[t]) / 8.;
        if let Action::Exchange(returned) = action {
            c[54 + t] = f32::from(returned[t]) / 4.;
        }
    }
    let scores = [i32::from(r.scores[0]) + score, i32::from(r.scores[1])];
    c[81] = f32::from(r.bag) / 86.;
    c[82] = f32::from(r.opponent_count) / 7.;
    c[83] = scores[0] as f32 / 400.;
    c[84] = scores[1] as f32 / 400.;
    c[85] = score as f32 / 64.;
    c[86] = if score == 0 {
        f32::from(r.scoreless + 1) / 6.
    } else {
        0.
    };
    match action {
        Action::Place(slots) => {
            c[87] = 1.;
            c[91] = slots.iter().take_while(|&&v| v != 0).count() as f32;
        }
        Action::Exchange(_) => c[88] = 1.,
        Action::Pass => c[89] = 1.,
    }
    c[93] = 1.;
    c[94] = 1.;
    Ok((board, c, scores[0] - scores[1]))
}

fn group(
    lex: &Kwg,
    klv: &Klv,
    r: &Record,
    ordinal: usize,
    worlds: usize,
    inner: u64,
    nodes: u64,
) -> Result<Group> {
    let v = r.input.view();
    let (legal, rows) = forced_pair(lex, klv, r)?;
    let rows: [usize; 2] = rows
        .try_into()
        .map_err(|_| anyhow::anyhow!("two distinct root actions required"))?;
    let make = |j: usize| -> Result<Sibling> {
        let m = &legal[j];
        let (board, context, after_margin) = root_input(&r.input, m.action, m.score)?;
        Ok(Sibling {
            board: board.to_vec(),
            context: context.to_vec(),
            after_margin,
            legal_row: j,
            action: m.action.into(),
            score: m.score,
            static_equity: m.score as f32
                + klv.leave_value(&std::array::from_fn(|t| r.input.rack[t] - m.consumed[t])),
            settled_spreads: Vec::with_capacity(worlds),
            four: Vec::with_capacity(worlds),
            replies: Vec::with_capacity(worlds),
            first_empty_exact: Vec::with_capacity(worlds),
        })
    };
    let mut siblings = [make(rows[0])?, make(rows[1])?];
    let candidates = rows.map(|j| Candidate {
        action: legal[j].action,
        score: legal[j].score,
        prior: 0.,
        samples: 0,
        mean: 0.,
    });
    let deals = Deals::new(lex, &v);
    let mut world_seeds = Vec::with_capacity(worlds);
    let mut responder_racks = Vec::with_capacity(worlds);
    for repeat in 0..worlds {
        let hash = Sha256::digest(format!(
            "searched-forks-v1/{}/{}/{}/{repeat}",
            r.seed, r.leg, r.ply
        ));
        let seed = u64::from_le_bytes(hash[..8].try_into()?);
        let d = deals.sample(seed);
        world_seeds.push(seed);
        responder_racks.push(d.responder);
        let root = deals.fork(&d);
        for (s, c) in siblings.iter_mut().zip(&candidates) {
            let after = root.play(c);
            let native_mp = after.cutoff(klv, 4) as f32;
            let outcome = after
                .settle(klv, Policy::Searched, inner, nodes)
                .map_err(anyhow::Error::msg)?;
            let (action, score) = outcome
                .first_reply
                .context("eligible root ended immediately")?;
            let h = outcome.reply_four;
            ensure!(
                h.margin.is_finite()
                    && (1..=4).contains(&h.plies)
                    && (!h.terminal || h.margin == f64::from(outcome.spread)),
                "invalid searched horizon"
            );
            s.settled_spreads.push(outcome.spread);
            s.four.push(Four {
                margin: h.margin as f32,
                plies: h.plies,
                terminal: h.terminal,
                native_mp,
            });
            s.replies.push(Response {
                action: action.into(),
                score,
            });
            s.first_empty_exact.push(outcome.empty_proved);
        }
    }
    let i = &r.input;
    Ok(Group {
        seed: r.seed,
        leg: r.leg,
        ply: r.ply,
        ordinal,
        identity: factual::identity(&i.board, &i.rack, i.scores, i.bag, i.scoreless),
        before: i.board.to_vec(),
        rack: i.rack,
        scores: i.scores,
        bag: i.bag,
        scoreless: i.scoreless,
        opponent_count: i.opponent_count,
        siblings,
        world_seeds,
        responder_racks,
    })
}

impl Group {
    /// Reconstruct the public unseen pool from physical inventory, then replay
    /// both moves. A misplaced blank or post-draw rack fails this check.
    fn check_public_inputs(&self) -> Result<factual::Input> {
        let board: [u8; 225] = self.before.as_slice().try_into()?;
        let mut unseen = crab_core::referee::DISTRIBUTION;
        for cell in board.into_iter().filter(|&tile| tile != 0) {
            let letter = cell & 127;
            ensure!((1..=26).contains(&letter), "invalid board letter");
            let t = if cell & 128 != 0 {
                26
            } else {
                usize::from(letter - 1)
            };
            unseen[t] = unseen[t]
                .checked_sub(1)
                .context("board exceeds inventory")?;
        }
        for (n, held) in unseen.iter_mut().zip(self.rack) {
            *n = n
                .checked_sub(held)
                .context("rack exceeds remaining inventory")?;
        }
        let count = |r: &crab_core::Rack| r.iter().map(|&v| usize::from(v)).sum::<usize>();
        ensure!(
            self.bag >= 8
                && self.scoreless < 5
                && self.opponent_count <= 7
                && count(&self.rack) <= 7
                && count(&unseen) == usize::from(self.bag) + usize::from(self.opponent_count)
        );
        ensure!(
            self.identity
                == factual::identity(&board, &self.rack, self.scores, self.bag, self.scoreless)
        );
        for r in &self.responder_racks {
            ensure!(
                count(r) == usize::from(self.opponent_count)
                    && r.iter().zip(unseen).all(|(&a, b)| a <= b)
            );
        }
        let public = factual::Input {
            board,
            rack: self.rack,
            scores: self.scores,
            bag: self.bag,
            scoreless: self.scoreless,
            opponent_count: self.opponent_count,
            unseen,
        };
        ensure!(self.siblings[0].action != self.siblings[1].action);
        for sibling in &self.siblings {
            let action = match &sibling.action {
                Key::Pass => Action::Pass,
                Key::Exchange(x) => Action::Exchange(*x),
                Key::Place(x) => Action::Place(*x),
            };
            let (board, context, margin) = root_input(&public, action, sibling.score)?;
            ensure!(
                sibling.board.as_slice() == board
                    && sibling.context.as_slice() == context
                    && sibling.after_margin == margin,
                "afterboard, kept leave or scoreboard differs from public replay"
            );
        }
        Ok(public)
    }
}

fn write_json_new(path: &Path, value: &Value) -> Result<()> {
    let mut tmp = tempfile::NamedTempFile::new_in(path.parent().context("output parent")?)?;
    serde_json::to_writer_pretty(&mut tmp, value)?;
    tmp.flush()?;
    tmp.persist_noclobber(path)?;
    Ok(())
}

pub fn produce(args: &[String]) -> Result<()> {
    let [
        parent,
        graph,
        leaves,
        split,
        roots,
        worlds,
        inner,
        nodes,
        shard,
        output,
    ] = args
    else {
        anyhow::bail!(
            "produce FACTUAL KWG KLV train|dev ROOTS WORLDS INNER NODES ROOTS_PER_SHARD OUTPUT"
        );
    };
    let (n, worlds, inner, nodes, shard): (usize, usize, u64, u64, usize) = (
        roots.parse()?,
        worlds.parse()?,
        inner.parse()?,
        nodes.parse()?,
        shard.parse()?,
    );
    ensure!(
        n > 0
            && worlds >= 2
            && inner > 0
            && nodes > 0
            && shard > 0
            && matches!(split.as_str(), "train" | "dev")
    );
    let output = Path::new(output);
    fs::create_dir_all(output)?;
    let lock = fs::OpenOptions::new()
        .create(true)
        .truncate(false)
        .write(true)
        .open(output.join("producer.lock"))?;
    lock.try_lock()
        .context("another producer holds this partition")?;
    ensure!(factual::digest(graph.as_ref())? == factual::GRAPH);
    let lex = Kwg::from_bytes(&fs::read(graph)?).map_err(anyhow::Error::msg)?;
    let klv = Klv::from_bytes(&fs::read(leaves)?).map_err(anyhow::Error::msg)?;
    let parent = Path::new(parent);
    let plan = json!({"schema":SCHEMA,"factual":factual::digest(&parent.join("manifest.json"))?,
        "kwg":factual::GRAPH,"klv":factual::digest(leaves.as_ref())?,"producer":factual::digest(&std::env::current_exe()?)?,
        "split":split,"roots":n,"worlds":worlds,"inner":inner,"nodes":nodes,"shard":shard,
        "candidate_policy":"eligible played plus strongest distinct classical","teacher":"searched-top4-2ply-both-seats-to-terminal-v1"});
    let plan_path = output.join("plan.json");
    if plan_path.is_file() {
        ensure!(
            serde_json::from_slice::<Value>(&fs::read(&plan_path)?)? == plan,
            "resume plan differs"
        );
    } else {
        write_json_new(&plan_path, &plan)?;
    }
    let plan_sha = factual::digest(&plan_path)?;
    let mut available = Vec::new();
    let mut ordinal = 0;
    factual::read(parent, split, |r| {
        if r.eligible && r.input.bag >= 8 && r.input.scoreless < 5 {
            let rank = Sha256::digest(format!("searched-forks-v1/{}/{}/{}", r.seed, r.leg, r.ply));
            available.push((rank, ordinal, r));
        }
        ordinal += 1;
        Ok(())
    })?;
    ensure!(
        available.len() >= n,
        "only {} eligible positions for {n} requested",
        available.len()
    );
    available.sort_unstable_by_key(|g| g.0);
    let mut identities = HashSet::new();
    available.retain(|(_, _, r)| {
        let i = &r.input;
        identities.insert(factual::identity(
            &i.board,
            &i.rack,
            i.scores,
            i.bag,
            i.scoreless,
        ))
    });
    ensure!(
        available.len() >= n,
        "too few distinct eligible positions: {}",
        available.len()
    );
    available.truncate(n);
    let mut parts = Vec::new();
    let physical = available
        .iter()
        .map(|g| g.2.seed)
        .collect::<HashSet<_>>()
        .len();
    for (number, chunk) in available.chunks(shard).enumerate() {
        let name = format!("part-{number:04}");
        let dir = output.join(&name);
        let rows = dir.join("groups.jsonl");
        if !dir.exists() {
            let tmp = tempfile::tempdir_in(output)?;
            let file = tmp.path().join("groups.jsonl");
            let mut writer = BufWriter::new(fs::File::create(&file)?);
            for block in chunk.chunks(32) {
                let groups = block
                    .par_iter()
                    .map(|(_, o, r)| group(&lex, &klv, r, *o, worlds, inner, nodes))
                    .collect::<Result<Vec<_>>>()?;
                for g in groups {
                    serde_json::to_writer(&mut writer, &g)?;
                    writer.write_all(b"\n")?;
                }
            }
            writer.flush()?;
            drop(writer);
            let receipt = json!({"plan":plan_sha,"offset":number*shard,"roots":chunk.len(),"sha256":factual::digest(&file)?});
            write_json_new(&tmp.path().join("receipt.json"), &receipt)?;
            fs::rename(tmp.path(), &dir)?;
        }
        let receipt: Value = serde_json::from_slice(&fs::read(dir.join("receipt.json"))?)?;
        ensure!(
            receipt["plan"] == plan_sha
                && receipt["offset"] == number * shard
                && receipt["roots"] == chunk.len()
                && receipt["sha256"] == factual::digest(&rows)?,
            "invalid previously published shard"
        );
        parts.push(json!({"directory":name,"receipt":factual::digest(&dir.join("receipt.json"))?}));
        eprintln!(
            "{} {}/{} roots published",
            split,
            number * shard + chunk.len(),
            n
        );
    }
    let manifest = json!({"schema":SCHEMA,"plan":plan_sha,"parts":parts,"distinct_train_positions":if split=="train"{n}else{0},
        "distinct_seeds":physical,"roots":n,"action_worlds":n as u64*worlds as u64*2});
    let final_path = output.join("release.json");
    if final_path.is_file() {
        ensure!(serde_json::from_slice::<Value>(&fs::read(final_path)?)? == manifest);
    } else {
        write_json_new(&final_path, &manifest)?;
    }
    Ok(())
}

pub fn read(dir: &Path, mut visit: impl FnMut(Group) -> Result<()>) -> Result<Value> {
    let release: Value = serde_json::from_slice(&fs::read(dir.join("release.json"))?)?;
    let plan_path = dir.join("plan.json");
    let plan: Value = serde_json::from_slice(&fs::read(&plan_path)?)?;
    ensure!(
        plan["schema"] == SCHEMA
            && release["schema"] == SCHEMA
            && plan["kwg"] == factual::GRAPH
            && release["plan"] == factual::digest(&plan_path)?
    );
    let split = plan["split"].as_str().context("split")?;
    ensure!(matches!(split, "train" | "dev"));
    let mut seen = HashSet::new();
    let mut seeds = HashSet::new();
    let mut count = 0usize;
    for (i, part) in release["parts"]
        .as_array()
        .context("parts")?
        .iter()
        .enumerate()
    {
        let name = format!("part-{i:04}");
        ensure!(part["directory"] == name);
        let path = dir.join(name);
        let receipt = path.join("receipt.json");
        ensure!(part["receipt"] == factual::digest(&receipt)?);
        let p: Value = serde_json::from_slice(&fs::read(receipt)?)?;
        let file = path.join("groups.jsonl");
        ensure!(
            p["plan"] == release["plan"]
                && p["offset"] == count
                && p["sha256"] == factual::digest(&file)?
        );
        let before = count;
        for line in BufReader::new(fs::File::open(file)?).lines() {
            let g: Group = serde_json::from_str(&line?)?;
            g.check_public_inputs()?;
            let w = g.world_seeds.len();
            ensure!(
                plan["worlds"] == w
                    && w >= 2
                    && g.before.len() == 225
                    && g.responder_racks.len() == w
                    && seen.insert(g.identity)
                    && g.leg < 2
                    && if split == "train" {
                        g.seed % 10 < 8
                    } else {
                        g.seed % 10 == 8
                    }
            );
            ensure!(
                g.world_seeds.iter().collect::<HashSet<_>>().len() == w
                    && g.siblings[0].legal_row != g.siblings[1].legal_row
            );
            for s in &g.siblings {
                ensure!(
                    s.board.len() == 225
                        && s.context.len() == 128
                        && s.context.iter().all(|v| v.is_finite())
                        && s.static_equity.is_finite()
                        && s.settled_spreads.len() == w
                        && s.four.len() == w
                        && s.replies.len() == w
                        && s.first_empty_exact.len() == w
                );
                for (h, spread) in s.four.iter().zip(&s.settled_spreads) {
                    ensure!(
                        h.margin.is_finite()
                            && (0.0..=1.0).contains(&h.native_mp)
                            && (1..=4).contains(&h.plies)
                            && (h.plies == 4 || h.terminal)
                            && (!h.terminal || h.margin == *spread as f32)
                    );
                }
            }
            seeds.insert(g.seed);
            count += 1;
            visit(g)?;
        }
        ensure!(p["roots"] == count - before);
    }
    ensure!(
        count > 0
            && plan["roots"] == count
            && release["roots"] == count
            && release["distinct_seeds"] == seeds.len()
            && release["distinct_train_positions"] == if split == "train" { count } else { 0 }
    );
    Ok(plan)
}

pub fn verify(args: &[String]) -> Result<()> {
    let [dir] = args else {
        anyhow::bail!("verify RELEASE_DIR");
    };
    let mut samples = 0;
    let mut discordant = 0;
    let plan = read(dir.as_ref(), |g| {
        for (a, b) in g.siblings[0]
            .settled_spreads
            .iter()
            .zip(&g.siblings[1].settled_spreads)
        {
            samples += 1;
            discordant += usize::from(a.signum() != b.signum());
        }
        Ok(())
    })?;
    println!(
        "{}",
        json!({"roots":plan["roots"],"worlds":samples,"terminal_discordant":discordant,
        "split":plan["split"],"release_sha256":factual::digest(&Path::new(dir).join("release.json"))?})
    );
    Ok(())
}
