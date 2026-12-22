//! Price frozen sibling fields on nested prefixes of a common native D6 deal tape.
use anyhow::{Result, ensure};
#[path = "d6_clock/price.rs"]
mod price;
#[path = "d6_clock/tactical.rs"]
mod tactical;
use crab_arena::cf_shard::Key;
use crab_core::{
    klv::Klv,
    movegen::{Action, Kwg},
    player::{
        Candidate, View,
        searched_settlement::{Deals, Policy},
    },
};
use rand::{RngCore, SeedableRng, rngs::StdRng};
use rayon::prelude::*;
use serde::Deserialize;
use std::{
    fs,
    io::{BufRead, BufReader, BufWriter, Write},
};

#[derive(Deserialize)]
struct Row {
    seed: u64,
    identity: [u8; 32],
    board: Vec<u8>,
    rack: [u8; 27],
    unseen: [u8; 27],
    opponent_count: usize,
    scores: [i32; 2],
    scoreless: u8,
    bag: usize,
    actions: Vec<Move>,
    prices: Option<[f64; 4]>,
}
#[derive(Deserialize)]
struct Move {
    key: Key,
    score: i32,
}

fn main() -> Result<()> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    let [graph, leaves, input, mode, plies, worlds, output] = args.as_slice() else {
        anyhow::bail!(
            "d6-clock KWG KLV FIELDS.jsonl fit|choose|price|early|reply|native-field|tactical|grade EVEN_PLIES_OR_FIRST_ORDINAL WORLDS NEW.jsonl"
        )
    };
    ensure!(matches!(
        mode.as_str(),
        "fit" | "choose" | "price" | "early" | "reply" | "native-field" | "tactical" | "grade"
    ));
    let plies: usize = plies.parse()?;
    ensure!(mode == "grade" || (plies >= 2 && plies % 2 == 0));
    let worlds: usize = worlds.parse()?;
    ensure!(worlds > 0);
    let lex = Kwg::from_bytes(&fs::read(graph)?).map_err(anyhow::Error::msg)?;
    let klv = Klv::from_bytes(&fs::read(leaves)?).map_err(anyhow::Error::msg)?;
    lex.word_map();
    let mut out = BufWriter::new(fs::File::create_new(output)?);
    let screen_pool = matches!(mode.as_str(), "native-field" | "tactical")
        .then(|| {
            rayon::ThreadPoolBuilder::new()
                .num_threads(rayon::current_num_threads())
                .build()
        })
        .transpose()?;
    for line in BufReader::new(fs::File::open(input)?).lines() {
        let row: Row = serde_json::from_str(&line?)?;
        let view = View {
            board: row
                .board
                .try_into()
                .map_err(|_| anyhow::anyhow!("board length"))?,
            rack: row.rack,
            unseen: row.unseen,
            opponent_rack_size: row.opponent_count,
            scores: row.scores,
            scoreless: row.scoreless,
            last: None,
        };
        let field: Vec<_> = row
            .actions
            .into_iter()
            .map(|m| Candidate {
                action: match m.key {
                    Key::Place(s) => Action::Place(s),
                    Key::Exchange(r) => Action::Exchange(r),
                    Key::Pass => Action::Pass,
                },
                score: m.score,
                prior: 0.,
                samples: 0,
                mean: 0.,
            })
            .collect();
        ensure!(
            if mode == "grade" {
                field.len() >= 2
            } else {
                field.len() == 4
            },
            "unexpected field size"
        );
        ensure!(
            view.unseen.iter().map(|&n| usize::from(n)).sum::<usize>()
                == row.bag + view.opponent_rack_size,
            "bag mismatch"
        );
        let legal = crab_core::movegen::generate(&lex, &view.board, &[view.rack], row.bag);
        for (i, candidate) in field.iter().enumerate() {
            ensure!(
                legal
                    .iter()
                    .any(|m| m.action == candidate.action && m.score == candidate.score)
                    && !field[..i].iter().any(|m| m.action == candidate.action),
                "invalid or repeated sibling on seed {}",
                row.seed
            );
        }
        let deals = Deals::new(&lex, &view);
        if mode == "tactical" {
            ensure!(plies == 6 && row.bag > 7 && worlds >= 2);
            let result = tactical::compare(
                &lex,
                &klv,
                &view,
                row.identity,
                &deals,
                worlds,
                screen_pool.as_ref().unwrap(),
            )?;
            serde_json::to_writer(&mut out, &result)?;
            writeln!(out)?;
            out.flush()?;
            continue;
        }
        if mode == "grade" {
            let first = u32::try_from(plies)?;
            let stop = first
                .checked_add(u32::try_from(worlds)?)
                .ok_or_else(|| anyhow::anyhow!("grade ordinal overflow"))?;
            let spans = price::grade(&klv, &deals, row.identity, &field, None, first..stop)?;
            serde_json::to_writer(
                &mut out,
                &serde_json::json!({"identity":row.identity,"first":first,"spreads":spans}),
            )?;
            writeln!(out)?;
            continue;
        }
        let mut rng = StdRng::seed_from_u64(
            u64::from_le_bytes(row.identity[..8].try_into()?) ^ 0xb7b9483c9713e85f,
        );
        let seeds: Vec<_> = (0..worlds).map(|_| rng.next_u64()).collect();
        if let Some(pool) = &screen_pool {
            ensure!(plies == 6 && worlds == 1024);
            let result =
                price::native_field(&lex, &klv, &view, row.identity, &deals, &seeds, pool)?;
            serde_json::to_writer(&mut out, &result)?;
            writeln!(out)?;
            out.flush()?;
            continue;
        }
        if matches!(mode.as_str(), "price" | "early" | "reply") {
            ensure!(plies == 6 && worlds == 1024);
            let result = price::run(
                &lex,
                &klv,
                &view,
                &field,
                row.identity,
                row.prices
                    .ok_or_else(|| anyhow::anyhow!("missing native means"))?,
                &deals,
                &seeds,
                mode,
            )?;
            serde_json::to_writer(&mut out, &result)?;
            writeln!(out)?;
            out.flush()?;
            continue;
        }
        let samples: Vec<_> = seeds
            .par_iter()
            .map(|&seed| -> Result<Vec<_>> {
                let fork = deals.fork(&deals.sample(seed));
                field
                    .iter()
                    .map(|c| {
                        let child = fork.play(c);
                        let (margin, bag, turn, terminal) = child.cutoff_margin(&klv, plies - 1);
                        ensure!(terminal || turn == 0);
                        if seed == seeds[0] {
                            let native = crab_core::player::match_expectation::value(
                                margin, bag, turn, terminal,
                            );
                            ensure!(
                                native == child.cutoff(&klv, plies - 1),
                                "cutoff replay mismatch"
                            );
                        }
                        let phase = if terminal {
                            4
                        } else {
                            match bag {
                                0 => 0,
                                1..=7 => 1,
                                8..=30 => 2,
                                _ => 3,
                            }
                        };
                        let spread = if mode == "fit" {
                            Some(
                                child
                                    .settle(&klv, Policy::Greedy, 1, 1)
                                    .map_err(anyhow::Error::msg)?
                                    .spread,
                            )
                        } else {
                            None
                        };
                        Ok((phase, margin, spread))
                    })
                    .collect()
            })
            .collect::<Result<_>>()?;
        serde_json::to_writer(
            &mut out,
            &serde_json::json!({"seed":row.seed,"id":row.identity,"bag":row.bag,"samples":samples}),
        )?;
        writeln!(out)?;
    }
    out.flush()?;
    Ok(())
}
