//! Confirm two public nominees on fresh common D6 deals. The terminal
//! grading tape and its outcomes never enter this search.
use super::{Key, read};
use crate::factual;
use anyhow::{Context, Result, ensure};
use crab_core::{
    klv::Klv,
    movegen::{Action, Kwg, generate},
    player::{Candidate, cutoff::search_deep_field},
};
use serde::Deserialize;
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::{
    fs,
    io::{BufRead, BufReader, BufWriter, Write},
    path::Path,
    time::{Duration, Instant},
};

#[derive(Deserialize)]
struct Nominee {
    identity: [u8; 32],
    seed: u64,
    bag: u8,
    search_seed: u64,
    choice: (Key, i32, f32),
    run: Source,
}

#[derive(Deserialize)]
struct Source {
    source: String,
}

impl Nominee {
    fn candidate(&self) -> Candidate {
        let (key, score, prior) = &self.choice;
        let action = match key {
            Key::Place(tiles) => Action::Place(*tiles),
            Key::Exchange(tiles) => Action::Exchange(*tiles),
            Key::Pass => Action::Pass,
        };
        Candidate {
            action,
            score: *score,
            prior: *prior,
            samples: 0,
            mean: 0.0,
        }
    }
}

pub fn run(args: &[String]) -> Result<()> {
    let [source, graph, table, incumbent, proposal, rounds, output] = args else {
        anyhow::bail!(
            "native-duel RELEASE KWG KLV INCUMBENT_JSONL PROPOSAL_JSONL WORLDS NEW_JSONL"
        );
    };
    let rounds: u64 = rounds.parse()?;
    ensure!(
        rounds > 0 && rounds < u64::MAX,
        "expected finite fixed work"
    );
    let source = Path::new(source);
    let source_hash = factual::digest(&source.join("release.json"))?;
    let plan: Value = serde_json::from_slice(&fs::read(source.join("plan.json"))?)?;
    ensure!(
        plan["kwg"] == factual::digest(graph.as_ref())?
            && plan["klv"] == factual::digest(table.as_ref())?
    );
    let lex = Kwg::from_bytes(&fs::read(graph)?).map_err(anyhow::Error::msg)?;
    let klv = Klv::from_bytes(&fs::read(table)?).map_err(anyhow::Error::msg)?;
    lex.word_map();
    let pool = rayon::ThreadPoolBuilder::new().num_threads(1).build()?;
    let lines = |p: &str| -> Result<_> { Ok(BufReader::new(fs::File::open(p)?).lines()) };
    let mut left = lines(incumbent)?;
    let mut right = lines(proposal)?;
    let out = Path::new(output);
    ensure!(!out.exists(), "output already exists");
    let mut temp = tempfile::NamedTempFile::new_in(
        out.parent()
            .filter(|p| !p.as_os_str().is_empty())
            .unwrap_or(Path::new(".")),
    )?;
    let run = json!({"source": source_hash, "binary": factual::digest(&std::env::current_exe()?)?,
        "inputs": [factual::digest(incumbent.as_ref())?, factual::digest(proposal.as_ref())?],
        "worlds": rounds, "domain": "midgame/native-duel-v1"});
    let mut writer = BufWriter::new(temp.as_file_mut());
    read(source, |g| {
        let a: Nominee = serde_json::from_str(&left.next().context("incomplete incumbent")??)?;
        let b: Nominee = serde_json::from_str(&right.next().context("incomplete proposal")??)?;
        let mut hash = Sha256::new();
        hash.update(b"midgame/native-duel-v1");
        hash.update(g.identity);
        let seed = u64::from_le_bytes(hash.finalize()[..8].try_into()?);
        for pick in [&a, &b] {
            ensure!(
                pick.identity == g.identity
                    && pick.seed == g.seed
                    && pick.bag == g.bag
                    && pick.run.source == source_hash
                    && pick.search_seed != seed
                    && pick.choice.2.is_finite()
            );
        }
        ensure!(g.bag >= 8);
        let view = g.view_and_candidates()?.0;
        let legal = generate(&lex, &view.board, &[view.rack], g.bag.into());
        let pair = [a.candidate(), b.candidate()];
        ensure!(pair.iter().all(|c| {
            legal
                .iter()
                .any(|m| m.action == c.action && m.score == c.score)
        }));
        let mut means = Vec::new();
        let mut challenger = false;
        let mut search_us = 0;
        if pair[0].action != pair[1].action {
            let start = Instant::now();
            let choice = search_deep_field(
                &lex,
                &klv,
                &view,
                pair.to_vec(),
                seed,
                start + Duration::from_secs(300),
                rounds,
                &pool,
            );
            search_us = start.elapsed().as_micros();
            ensure!(
                choice.rounds == rounds && choice.candidates.iter().all(|c| c.samples == rounds)
            );
            for original in &pair {
                means.push(
                    choice
                        .candidates
                        .iter()
                        .find(|c| c.action == original.action)
                        .context("nominee missing after search")?
                        .mean,
                );
            }
            challenger = means[1] > means[0];
        }
        let choice = if challenger { &b } else { &a };
        serde_json::to_writer(
            &mut writer,
            &json!({"run": run, "identity": g.identity, "seed": g.seed,
            "bag": g.bag, "search_seed": seed, "means": means, "choice": choice.choice, "search_us": search_us}),
        )?;
        writeln!(writer)?;
        Ok(())
    })?;
    ensure!(
        left.next().is_none() && right.next().is_none(),
        "extra nomination rows"
    );
    writer.flush()?;
    drop(writer);
    temp.persist_noclobber(out)?;
    Ok(())
}
