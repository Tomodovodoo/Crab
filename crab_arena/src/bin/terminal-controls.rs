//! Replay the exact public candidates and physical draw tape of the four-action
//! searched settlement release. An independent larger native tape estimates
//! the expectation of the control without feeding in the terminal outcome.
use anyhow::{Context, Result, ensure};
use rand::{SeedableRng, rngs::StdRng};
use serde_json::json;
use sha2::{Digest, Sha256};
use std::{collections::HashMap, fs, io::Write, path::Path};
#[path = "shared/afterfield_rows.rs"]
mod rows;
use crab_arena::{factual, searched_root};
use crab_core::{
    klv::Klv,
    movegen::{Kwg, generate},
    player::{
        Candidate,
        searched_settlement::{Deals, Policy},
    },
};
use rand::RngCore;
use rows::{DEV, Plan, STRIDE, decode, read_checked};
type Id = [u8; 32];
struct Record {
    seed: u64,
    indices: [u8; 4],
    spread: [[i16; 4]; 32],
}
fn main() -> Result<()> {
    let args = std::env::args().skip(1).collect::<Vec<_>>();
    let args = args.as_slice();
    let [graph, leaves, source, fields, confirmed, out] = args else {
        anyhow::bail!("terminal-controls KWG KLV SEARCHED_DEV FIELDS_DEV CONFIRMED_DEV NEW_JSONL")
    };
    let lex = Kwg::from_bytes(&read_checked(graph.as_ref(), factual::GRAPH)?)
        .map_err(anyhow::Error::msg)?;
    let klv = Klv::from_bytes(&read_checked(
        leaves.as_ref(),
        "8ff8db0d2eacf3482041e6dd51957bdc0ccc777184f91ea29d868c253c45fa03",
    )?)
    .map_err(anyhow::Error::msg)?;
    let confirmed = Path::new(confirmed);
    let fields = Path::new(fields);
    let source = Path::new(source);
    let release: serde_json::Value = serde_json::from_slice(&read_checked(
        &confirmed.join("manifest.json"),
        "5bd18fe3698f1ad2cf32d859d47b4cdaa27dd2af501432d65e24e313b321e907",
    )?)?;
    let protocol = &release["plan"];
    ensure!(
        protocol["field"] == DEV
            && protocol["searched"] == factual::digest(&source.join("release.json"))?
            && protocol["worlds"] == 32
            && protocol["inner"] == 8
            && protocol["empty_nodes"] == 8192
    );
    let mut targets = HashMap::<Id, Record>::new();
    for part in release["parts"].as_array().context("parts")? {
        let bytes = read_checked(
            &confirmed.join(part["file"].as_str().context("file")?),
            part["sha256"].as_str().context("digest")?,
        )?;
        let stride = 44 + 32 * 36;
        ensure!(bytes.len() == part["roots"].as_u64().unwrap() as usize * stride);
        for r in bytes.chunks_exact(stride) {
            let spread = std::array::from_fn(|w| {
                std::array::from_fn(|c| {
                    let i = 44 + 36 * w + 9 * c;
                    i16::from_le_bytes(r[i..i + 2].try_into().unwrap())
                })
            });
            ensure!(
                targets
                    .insert(
                        r[8..40].try_into()?,
                        Record {
                            seed: u64::from_le_bytes(r[..8].try_into()?),
                            indices: r[40..44].try_into()?,
                            spread
                        }
                    )
                    .is_none()
            );
        }
    }
    let plan: Plan = serde_json::from_slice(&read_checked(&fields.join("manifest.json"), DEV)?)?;
    ensure!(plan.schema == "afterfield-v1" && plan.split == "dev" && plan.roots == targets.len());
    let mut prices = HashMap::<Id, Vec<Candidate>>::new();
    for part in plan.parts {
        let bytes = read_checked(&fields.join(part.file), &part.sha256)?;
        let mut rem = bytes.as_slice();
        for _ in 0..part.roots {
            let key: Id = rem[8..40].try_into()?;
            let n = rem[40] as usize;
            let r = targets.get(&key).context("terminal identity")?;
            ensure!(r.seed == u64::from_le_bytes(rem[..8].try_into()?));
            let mut field = Vec::new();
            for &i in &r.indices {
                ensure!((i as usize) < n);
                let start = 41 + i as usize * STRIDE;
                field.push(decode(&rem[start..start + STRIDE])?);
            }
            ensure!(prices.insert(key, field).is_none());
            rem = &rem[41 + n * STRIDE..];
        }
        ensure!(rem.is_empty());
    }
    let mut dst = fs::File::create_new(out)?;
    let mut count = 0;
    searched_root::read(source, |g| {
        let r = targets
            .remove(&g.identity)
            .context("missing terminal row")?;
        let field = prices.remove(&g.identity).context("missing field")?;
        let (v, siblings) = g.view_and_candidates()?;
        ensure!(g.seed == r.seed && (0..2).all(|i| field[i].action == siblings[i].action));
        let legal = generate(&lex, &v.board, &[v.rack], g.bag as usize);
        ensure!(field.iter().all(|c| {
            legal
                .iter()
                .any(|m| m.action == c.action && m.score == c.score)
        }));
        let deals = Deals::new(&lex, &v);
        let stream =
            |tag: &[u8]| StdRng::from_seed(Sha256::digest([tag, &g.identity].concat()).into());
        let mut shared = stream(b"afterfield/confirmed-terminal-v1");
        let mut extra = stream(b"line-policy/control-expectation/v1");
        let mut cheap = Vec::new();
        for w in 0..32 {
            let deal = deals.sample(shared.next_u64());
            let mut values = [0.; 4];
            for (j, c) in field.iter().enumerate() {
                let child = deals.fork(&deal).play(c);
                values[j] = child.cutoff(&klv, 5);
                if count % 32 == 0 && w == 0 {
                    let replay = child
                        .settle(&klv, Policy::Searched, 8, 8192)
                        .map_err(anyhow::Error::msg)?;
                    ensure!(
                        replay.spread == i32::from(r.spread[w][j]),
                        "physical settlement replay mismatch"
                    );
                }
            }
            cheap.push(values);
        }
        // Independent expectations for both split-half measurements.
        let mut expectation = [[0.; 4]; 2];
        for w in 0..128 {
            let deal = deals.sample(extra.next_u64());
            for (j, c) in field.iter().enumerate() {
                expectation[w % 2][j] += deals.fork(&deal).play(c).cutoff(&klv, 5) / 64.;
            }
        }
        writeln!(
            dst,
            "{}",
            json!({"seed":g.seed,"id":g.identity,"bag":g.bag,"cheap":cheap,
            "spread":r.spread,"expectation":expectation,"equity":field.iter().map(|c|c.prior).collect::<Vec<_>>()})
        )?;
        count += 1;
        Ok(())
    })?;
    ensure!(count == 512 && targets.is_empty() && prices.is_empty());
    Ok(())
}
