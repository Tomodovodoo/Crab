//! Conditional terminal labels for a ply-one afterboard queried with a sampled rack.
use super::{Group, Key, SCHEMA};
use crate::factual;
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
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::{
    fs,
    io::{BufRead, BufReader, BufWriter, Write},
    path::Path,
};

const TEACHER: &str = "ply-one-conditional-terminal-v1";

fn label(g: Group, lex: &Kwg, klv: &Klv, racks: usize, draws: usize, salt: u64) -> Result<Value> {
    let view = g.check_public_inputs()?.view();
    let deals = Deals::new(lex, &view);
    let candidates = g.siblings.each_ref().map(|s| Candidate {
        action: match s.action {
            Key::Place(x) => Action::Place(x),
            Key::Exchange(x) => Action::Exchange(x),
            Key::Pass => Action::Pass,
        },
        score: s.score,
        prior: 0.,
        samples: 0,
        mean: 0.,
    });
    let mut queries = Vec::with_capacity(racks);
    for q in 0..racks {
        let mut h = Sha256::new();
        h.update(TEACHER);
        h.update(salt.to_le_bytes());
        h.update(g.identity);
        h.update((q as u64).to_le_bytes());
        let seed = |k: usize| {
            let mut h = h.clone();
            h.update((k as u64).to_le_bytes());
            u64::from_le_bytes(h.finalize()[..8].try_into().unwrap())
        };
        let deal = deals.sample(seed(0));
        let mut sums = [[0i64; 4]; 2];
        for k in 0..draws {
            let world = deals.fork(&deal.resample_bag(seed(k + 1)));
            for (s, candidate) in sums.iter_mut().zip(&candidates) {
                let spread = world
                    .play(candidate)
                    .settle(klv, Policy::Greedy, 1, 1)
                    .map_err(anyhow::Error::msg)?
                    .spread;
                s[k % 2] += i64::from(spread);
                s[2 + k % 2] += i64::from(1 + spread.signum());
            }
        }
        queries.push(json!({"rack":deal.responder,"sums":sums}));
    }
    Ok(json!({"identity":g.identity,"seed":g.seed,"leg":g.leg,"ply":g.ply,"queries":queries}))
}

pub fn run(args: &[String]) -> Result<()> {
    let [
        source,
        graph,
        leaves,
        part,
        count,
        racks,
        draws,
        salt,
        workers,
        output,
    ] = args
    else {
        anyhow::bail!(
            "rack-refills RELEASE KWG KLV PART PREFIX_ROOTS RACKS EVEN_DRAWS SALT WORKERS OUTPUT"
        );
    };
    let (part, count, racks, draws, salt, workers): (usize, usize, usize, usize, u64, usize) = (
        part.parse()?,
        count.parse()?,
        racks.parse()?,
        draws.parse()?,
        salt.parse()?,
        workers.parse()?,
    );
    ensure!(
        count > 0
            && (1..=512).contains(&racks)
            && (2..=4096).contains(&draws)
            && draws % 2 == 0
            && workers > 0
    );
    let output = Path::new(output);
    ensure!(!output.exists(), "output exists");
    let root = Path::new(source);
    let load = |p| -> Result<Value> { Ok(serde_json::from_slice(&fs::read(p)?)?) };
    let plan = load(root.join("plan.json"))?;
    let release = load(root.join("release.json"))?;
    ensure!(
        plan["schema"] == SCHEMA
            && release["schema"] == SCHEMA
            && release["plan"] == factual::digest(&root.join("plan.json"))?
    );
    ensure!(
        plan["kwg"] == factual::GRAPH
            && plan["kwg"] == factual::digest(graph.as_ref())?
            && plan["klv"] == factual::digest(leaves.as_ref())?
    );
    let parts = release["parts"].as_array().context("missing parts")?;
    let entry = parts.get(part).context("invalid part")?;
    let name = format!("part-{part:04}");
    ensure!(entry["directory"] == name);
    let dir = root.join(name);
    let receipt = load(dir.join("receipt.json"))?;
    let rows = dir.join("groups.jsonl");
    ensure!(
        entry["receipt"] == factual::digest(&dir.join("receipt.json"))?
            && receipt["plan"] == release["plan"]
            && receipt["sha256"] == factual::digest(&rows)?
    );
    ensure!(count as u64 <= receipt["roots"].as_u64().context("missing roots")?);
    let groups: Vec<Group> = BufReader::new(fs::File::open(rows)?)
        .lines()
        .take(count)
        .map(|line| Ok(serde_json::from_str(&line?)?))
        .collect::<Result<_>>()?;
    ensure!(groups.len() == count);
    let lex = Kwg::from_bytes(&fs::read(graph)?).map_err(anyhow::Error::msg)?;
    let klv = Klv::from_bytes(&fs::read(leaves)?).map_err(anyhow::Error::msg)?;
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(workers)
        .build()?;
    let mut tmp = tempfile::NamedTempFile::new_in(
        output
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .unwrap_or(Path::new(".")),
    )?;
    {
        let mut w = BufWriter::new(tmp.as_file_mut());
        writeln!(
            w,
            "{}",
            json!({"schema":TEACHER,"plan":release["plan"],"part":part,"receipt":entry["receipt"],"split":plan["split"],"roots":count,"racks":racks,"draws":draws,"salt":salt,"columns":["spread_even","spread_odd","twice_mp_even","twice_mp_odd"]})
        )?;
        let result = pool.install(|| {
            groups
                .into_par_iter()
                .map(|g| label(g, &lex, &klv, racks, draws, salt))
                .collect::<Result<Vec<_>>>()
        })?;
        for row in result {
            serde_json::to_writer(&mut w, &row)?;
            writeln!(w)?;
        }
        w.flush()?;
    }
    tmp.persist_noclobber(output)?;
    Ok(())
}
