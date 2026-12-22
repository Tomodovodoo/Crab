use crate::{cf_shard::Key, factual};
use anyhow::{Result, ensure};
use crab_core::movegen::Kwg;
use crab_core::{
    klv::Klv,
    player::{
        Candidate,
        searched_settlement::{Deals, Policy},
        shortlist,
    },
};
use rand::RngCore;
use rand::{SeedableRng, rngs::StdRng, seq::SliceRandom};
use rayon::prelude::*;
use serde_json::json;
use std::collections::HashSet;
use std::{fs, io::Write, path::Path};

/// Select without inspecting outcomes. The retained-blank pair changes draw
/// count near depletion. The exchange pair holds the board fixed farther out.
pub fn run(args: &[String]) -> Result<()> {
    let [
        kwg,
        leaves,
        facts,
        split,
        cohort,
        limit,
        worlds,
        threads,
        out,
    ] = args
    else {
        anyhow::bail!(
            "contests KWG KLV FACTUAL SPLIT retained-blank|exchange ROOTS EVEN_DEALS THREADS NEW_JSONL"
        )
    };
    let exchanges = match cohort.as_str() {
        "retained-blank" => false,
        "exchange" => true,
        _ => anyhow::bail!("unknown contest cohort"),
    };
    let limit: usize = limit.parse()?;
    let worlds: usize = worlds.parse()?;
    let threads: usize = threads.parse()?;
    ensure!(limit > 0 && worlds >= 2 && worlds % 2 == 0 && threads > 0);
    ensure!(factual::digest(kwg.as_ref())? == factual::GRAPH);
    let lex = Kwg::from_bytes(&fs::read(kwg)?).map_err(anyhow::Error::msg)?;
    let klv = Klv::from_bytes(&fs::read(leaves)?).map_err(anyhow::Error::msg)?;
    let mut roots = vec![];
    factual::read(facts.as_ref(), split, |r| {
        if r.eligible
            && (if exchanges {
                r.input.bag >= 16
            } else {
                (8..=15).contains(&r.input.bag) && r.input.rack[26] > 0
            })
            && r.input.scoreless < 5
        {
            roots.push(r);
        }
        Ok(())
    })?;
    roots.shuffle(&mut StdRng::seed_from_u64(193073));
    let mut seeds = HashSet::new();
    let mut identities = HashSet::new();
    let mut field = vec![];
    let used = |c: &Candidate| c.action.consumed().iter().sum::<u8>();
    for r in roots {
        if seeds.contains(&r.seed) {
            continue;
        }
        let menu = shortlist(&lex, &klv, &r.input.view(), 32);
        let Some(a) = menu.first() else {
            continue;
        };
        let eligible = |c: &Candidate| {
            if exchanges {
                matches!(c.action, crab_core::movegen::Action::Exchange(_))
            } else {
                c.action.consumed()[26] == 0
            }
        };
        if !eligible(a) {
            continue;
        }
        if let Some(b) = menu
            .iter()
            .skip(1)
            .find(|b| eligible(b) && (exchanges || used(b) != used(a)) && a.prior - b.prior <= 12.)
        {
            if !identities.insert(r.input.identity()) {
                continue;
            }
            seeds.insert(r.seed);
            field.push((r, [a.clone(), b.clone()]));
            if field.len() == limit {
                break;
            }
        }
    }
    ensure!(
        field.len() == limit,
        "only {} qualifying distinct seeds",
        field.len()
    );
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(threads)
        .build()?;
    let mut log = std::io::BufWriter::new(fs::File::create_new(out)?);
    writeln!(
        log,
        "{}",
        json!({"schema":"searched-contests-v1","cohort":cohort,"split":split,"roots":limit,"worlds":worlds,"inner":8,"nodes":8192,"klv":factual::digest(leaves.as_ref())?,"facts":factual::digest(&Path::new(facts).join("manifest.json"))?,"binary":factual::digest(&std::env::current_exe()?)?,"columns":["native_four_fresh","greedy_settled_spread","searched_settled_spread"]})
    )?;
    for (r, pair) in field {
        let v = r.input.view();
        let deals = Deals::new(&lex, &v);
        let mut rng = StdRng::seed_from_u64(r.seed ^ 0xe3ae19d924262);
        let tape: Vec<_> = (0..worlds)
            .map(|_| (rng.next_u64(), rng.next_u64()))
            .collect();
        let samples = pool.install(|| {
            tape.par_iter()
                .map(|&(inner, outer)| {
                    let native = deals.fork(&deals.sample(inner));
                    let grade = deals.fork(&deals.sample(outer));
                    pair.iter()
                        .map(|c| {
                            let f = grade.play(c);
                            Ok((
                                native.play(c).cutoff(&klv, 4),
                                f.settle(&klv, Policy::Greedy, 1, 1)
                                    .map_err(anyhow::Error::msg)?
                                    .spread,
                                f.settle(&klv, Policy::Searched, 8, 8192)
                                    .map_err(anyhow::Error::msg)?
                                    .spread,
                            ))
                        })
                        .collect::<Result<Vec<_>>>()
                })
                .collect::<Result<Vec<_>>>()
        })?;
        writeln!(
            log,
            "{}",
            json!({"seed":r.seed,"leg":r.leg,"ply":r.ply,"bag":r.input.bag,"identity":factual::identity(&v.board,&v.rack,r.input.scores,r.input.bag,r.input.scoreless),"pair":pair.each_ref().map(|c|(Key::from(c.action),c.score,c.prior,used(c))),"samples":samples})
        )?;
        log.flush()?;
    }
    Ok(())
}
