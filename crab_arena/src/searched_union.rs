use anyhow::{Context, Result, ensure};
use crab_arena::factual;
use crab_core::{
    klv::Klv,
    movegen::{self, Kwg},
    player::{
        FixedObjective, search_fixed_scored,
        searched_settlement::{Deals, Policy},
    },
};
use crab_inference::{net2, searched_reply::Model};
use rayon::prelude::*;
use serde_json::json;
use sha2::{Digest, Sha256};
use std::{collections::HashSet, fs, path::Path, time::Instant};

pub(super) fn run(args: &[String]) -> Result<()> {
    let (workstation, args) = if let [flag, ms, tail @ ..] = args
        && flag == "--max12"
    {
        let budget = std::time::Duration::from_millis(ms.parse()?);
        ensure!(!budget.is_zero());
        let mask = super::headroom::pin_workstation()?;
        let pool = rayon::ThreadPoolBuilder::new().num_threads(12).build()?;
        (Some((budget, mask, pool)), tail)
    } else {
        (None, args)
    };
    let [dir, graph, leaves, q50k, checkpoint, n, draws] = args else {
        anyhow::bail!("FACTUAL_DIR KWG KLV Q50K CHECKPOINT ROOTS GRADE_DRAWS")
    };
    let n: usize = n.parse()?;
    let draws: usize = draws.parse()?;
    ensure!(n > 0 && draws > 0);
    let bytes = fs::read(graph)?;
    ensure!(super::hash(&bytes) == factual::GRAPH);
    let lex = Kwg::from_bytes(&bytes).map_err(anyhow::Error::msg)?;
    let klv = Klv::from_bytes(&fs::read(leaves)?).map_err(anyhow::Error::msg)?;
    let bytes = fs::read(q50k)?;
    ensure!(
        super::hash(&bytes) == "172465f36b0b2cbd644995984268a9c5e4c7c0642d9ed2d896fbbc69e8028c4e",
        "q50k digest"
    );
    let net = net2::Net::from_bytes(&bytes).map_err(anyhow::Error::msg)?;
    let model = Model::load(Path::new(checkpoint)).map_err(anyhow::Error::msg)?;
    let checkpoint_sha = factual::digest(checkpoint.as_ref())?;
    let mut roots = Vec::new();
    factual::read(Path::new(dir), "dev", |r| {
        if r.eligible
            && (workstation.is_none() || r.input.scoreless < 5)
            && (8..=35).contains(&r.input.bag)
            && (r.input.scores[0] - r.input.scores[1]).abs() <= 60
        {
            roots.push((
                Sha256::digest(format!("searched-union-v1/{}/{}/{}", r.seed, r.leg, r.ply)),
                r,
            ));
        }
        Ok(())
    })?;
    roots.sort_unstable_by_key(|e| e.0);
    let mut seen = HashSet::new();
    roots.retain(|(_, r)| seen.insert(r.seed));
    ensure!(roots.len() >= n);
    let mut jobs = Vec::new();
    for (_, r) in roots.into_iter().take(n) {
        let i = r.input;
        let v = i.view();
        let start = Instant::now();
        let moves = movegen::generate(&lex, &v.board, &[v.rack], i.bag.into());
        let private = net2::private_features(
            &v.rack,
            &v.unseen,
            i.bag.into(),
            v.opponent_rack_size,
            v.scores,
            v.scoreless,
            true,
        );
        let logits = net2::Reference::new(&net, &v.board, &moves)
            .logits(&moves, &v.rack, &private, 0)
            .into_iter()
            .map(|(_, logit)| logit)
            .collect::<Vec<_>>();
        let candidates = super::crab::shortlist(&klv, &v.rack, &moves, &logits, &logits, 16);
        let admission = start.elapsed();
        let seed = |purpose: &str, repeat: usize| {
            let h = Sha256::digest(format!(
                "searched-union-v1/{purpose}/{}/{}/{}/{repeat}",
                r.seed, r.leg, r.ply
            ));
            u64::from_le_bytes(h[..8].try_into().unwrap())
        };
        if let Some((budget, mask, pool)) = &workstation {
            let mut result = super::searched_workstation::price(
                pool,
                &model,
                &lex,
                &klv,
                &v,
                candidates,
                start,
                *budget,
                draws,
                seed("max12", 0),
            )?;
            result["physical_seed"] = json!(r.seed);
            result["leg"] = json!(r.leg);
            result["ply"] = json!(r.ply);
            result["affinity"] = json!(mask);
            result["checkpoint"] = json!(checkpoint_sha);
            result["requested_roots"] = json!(n);
            println!("{result}");
            continue;
        }
        let deals = Deals::new(&lex, &v);
        let mut values = vec![0.; candidates.len()];
        let mut early = vec![0.; candidates.len()];
        let mut native8 = vec![0.; candidates.len()];
        let mut forecast_ord = vec![Vec::new(); candidates.len()];
        let mut correction_time = std::time::Duration::ZERO;
        let mut views = vec![Vec::new(); candidates.len()];
        for repeat in 0..16 {
            let world = deals.fork(&deals.sample(seed("forecast", repeat)));
            for (j, c) in candidates.iter().enumerate() {
                let after = world.play(c);
                if repeat < 8 {
                    let clock = Instant::now();
                    native8[j] += after.cutoff(&klv, 2) / 8.;
                    correction_time += clock.elapsed();
                }
                if let Some(reply) = after.reply_view() {
                    forecast_ord[j].push(repeat);
                    views[j].push(reply);
                } else {
                    let p = 0.5 * f64::from(1 + after.terminal_spread().unwrap().signum());
                    values[j] += p;
                    if repeat < 8 {
                        early[j] += p;
                    }
                }
            }
        }
        let active: Vec<_> = views
            .iter()
            .enumerate()
            .filter(|(_, g)| !g.is_empty())
            .map(|(j, _)| j)
            .collect();
        let views = views
            .into_iter()
            .filter(|v| !v.is_empty())
            .collect::<Vec<_>>();
        if !views.is_empty() {
            let predicted = model
                .predict_racks(&lex, &views)
                .map_err(anyhow::Error::msg)?;
            let mut predictions = predicted.iter();
            for (j, group) in active.into_iter().zip(&views) {
                for (&repeat, p) in forecast_ord[j]
                    .iter()
                    .zip(predictions.by_ref().take(group.len()))
                {
                    let mp = 1. - f64::from(p[2]);
                    values[j] += mp;
                    if repeat < 8 {
                        early[j] += mp;
                    }
                }
            }
        }
        let combined_cost = start.elapsed();
        let neural_cost = combined_cost - correction_time;
        let best = |v: &[f64]| {
            v.iter()
                .enumerate()
                .max_by(|(i, a), (j, b)| a.total_cmp(b).then(j.cmp(i)))
                .unwrap()
                .0
        };
        let pick = best(&values);
        let half = best(&native8);
        let corrected = best(
            &(0..values.len())
                .map(|j| native8[j] + values[j] / 16. - early[j] / 8.)
                .collect::<Vec<_>>(),
        );
        let control_start = Instant::now();
        let control = search_fixed_scored(
            &lex,
            &klv,
            &v,
            16,
            2,
            seed("native", 0),
            candidates.clone(),
            FixedObjective::MatchExpectation,
        );
        let control_cost = control_start.elapsed() + admission;
        let native = candidates
            .iter()
            .position(|c| c.action == control.action)
            .context("native action missing")?;
        let deals = (0..draws)
            .map(|repeat| seed("grade", repeat))
            .collect::<Vec<_>>();
        let metadata = json!({"seed":r.seed,"leg":r.leg,"ply":r.ply,"bag":i.bag,"candidates":candidates.len(),"checkpoint":checkpoint_sha,"requested_roots":n,
            "hybrid":corrected,"native8":half,"combined_us":combined_cost.as_micros(),"pick":pick,"native":native,"admission_us":admission.as_micros(),"neural_us":neural_cost.as_micros(),"native_us":control_cost.as_micros()});
        jobs.push((
            metadata,
            v,
            candidates,
            [pick, native, half, corrected],
            deals,
        ));
    }
    drop(model);
    eprintln!("released GPU after scoring {} roots", jobs.len());
    for (mut metadata, v, candidates, choices, seeds) in jobs {
        let deals = Deals::new(&lex, &v);
        let [pick, native, half, corrected] = choices;
        let settlements = seeds
            .into_par_iter()
            .map(|deal| -> Result<_> {
                let mut mp = std::collections::HashMap::new();
                let world = deals.fork(&deals.sample(deal));
                if choices.iter().all(|v| *v == native) {
                    return Ok([0.; 3]);
                }
                for &j in &choices {
                    if let std::collections::hash_map::Entry::Vacant(entry) = mp.entry(j) {
                        let r = world
                            .play(&candidates[j])
                            .settle(&klv, Policy::Searched, 8, 8192)
                            .map_err(anyhow::Error::msg)?;
                        entry.insert(0.5 * f64::from(1 + r.spread.signum()));
                    }
                }
                Ok([
                    mp[&pick] - mp[&native],
                    mp[&corrected] - mp[&native],
                    mp[&corrected] - mp[&half],
                ])
            })
            .collect::<Result<Vec<_>>>()?;
        metadata["contrasts"] = json!(settlements);
        println!("{metadata}");
    }
    Ok(())
}
