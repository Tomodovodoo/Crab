use super::labels;
use anyhow::{Context, Result, ensure};
use crab_arena::{factual, searched_root};
use crab_core::{
    movegen::{self, Kwg},
    player::{Candidate, searched_settlement::Deals},
};
use crab_inference::searched_reply::{Model, Query, admission::Admission};
use serde_json::json;
use std::{fs, path::Path, time::Instant};

pub fn run(mode: &str, dir: &Path, graph: &Path, checkpoint: &Path) -> Result<()> {
    ensure!(factual::digest(graph)? == factual::GRAPH);
    ensure!(
        factual::digest(&dir.join("release.json"))?
            == "c822f23ef910bb3c3668a963e7fe5efcfdfc0ba931fcb9d5abdd3aca7d49dfbc"
    );
    let lex = Kwg::from_bytes(&fs::read(graph)?).map_err(anyhow::Error::msg)?;
    let mut groups = Vec::new();
    searched_root::read(dir, |g| {
        if groups.len() < 8 {
            groups.push(g);
        }
        Ok(())
    })?;
    if mode == "bench-root" {
        let model = Admission::load(checkpoint).map_err(anyhow::Error::msg)?;
        for g in groups {
            let v = labels::view(&g)?;
            for rep in 0..11 {
                let start = Instant::now();
                let moves = movegen::generate(&lex, &v.board, &[v.rack], usize::from(g.bag));
                let actions: Vec<_> = moves.iter().map(|m| m.action).collect();
                let before_score = Instant::now();
                let result = model
                    .dangers(&Query::new(&lex, &v), &actions)
                    .map_err(anyhow::Error::msg)?;
                let end = Instant::now();
                ensure!(result.len() == actions.len() && result.iter().all(|x| x.is_finite()));
                if rep > 0 {
                    println!(
                        "{}",
                        json!({"seed":g.seed,"leg":g.leg,"ply":g.ply,"rep":rep,"batch":1,
                        "legal":moves.len(),"generate_and_score_us":(end-start).as_secs_f64()*1e6,
                        "scorer_us":(end-before_score).as_secs_f64()*1e6})
                    );
                }
            }
        }
    } else {
        let model = Model::load(checkpoint).map_err(anyhow::Error::msg)?;
        for g in groups {
            let v = labels::view(&g)?;
            let deals = Deals::new(&lex, &v);
            let seed = u64::from_le_bytes(g.identity[..8].try_into()?);
            let racks: Vec<_> = (0..128)
                .map(|i| deals.sample(seed.wrapping_add(i)).responder)
                .collect();
            let world = deals.fork(&deals.sample(seed));
            let views = g
                .siblings
                .iter()
                .map(|s| {
                    world
                        .play(&Candidate {
                            action: labels::action(&s.action),
                            score: s.score,
                            prior: s.static_equity,
                            samples: 0,
                            mean: 0.,
                        })
                        .reply_view()
                        .context("terminal sibling")
                })
                .collect::<Result<Vec<_>>>()?;
            let views: Vec<_> = views.iter().collect();
            for batch in [16, 32, 64, 256] {
                for rep in 0..11 {
                    let start = Instant::now();
                    let bank = model
                        .prepare_boards(&lex, &views)
                        .map_err(anyhow::Error::msg)?;
                    model.synchronize().map_err(anyhow::Error::msg)?;
                    let ready = Instant::now();
                    let output = bank
                        .common_racks(&racks[..batch / 2])
                        .map_err(anyhow::Error::msg)?;
                    let end = Instant::now();
                    ensure!(
                        output.len() == batch && output.iter().flatten().all(|x| x.is_finite())
                    );
                    if rep > 0 {
                        println!(
                            "{}",
                            json!({"seed":g.seed,"leg":g.leg,"ply":g.ply,"rep":rep,"batch":batch,
                            "board_and_rack_us":(end-start).as_secs_f64()*1e6,
                            "resident_rack_us":(end-ready).as_secs_f64()*1e6})
                        );
                    }
                }
            }
        }
    }
    Ok(())
}
