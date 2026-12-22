//! D6's own paired value of its recorded move against a surveyed rival move.
//! Each replicate runs the six-ply deep race on exactly the two moves with
//! common worlds; the gap is rival minus Crab in D6's root units.
use super::*;
use crab_core::{
    klv::Klv,
    player::{View, cutoff, shortlist},
};

/// Replay the fixed-work control, the same field plus one omitted action, and
/// the smallest common static width covering the registered omission panel.
pub(super) fn injection(
    kwg: &Kwg, klv: &Klv, view: &View, board: &Board, rank: usize, rival: &str,
    seed: u64, budget_ms: u64, ordinal: usize,
) -> Result<()> {
    let workers = rayon::ThreadPoolBuilder::new().num_threads(12).build()?;
    let wide = 102;
    ensure!((65..=wide).contains(&rank));
    let rival_action = action(rival, board, false)?;
    let widths = if ordinal % 2 == 0 { [64, 65, wide] } else { [wide, 65, 64] };
    let mut fixed = std::collections::BTreeMap::new();
    let mut times = serde_json::Map::new();
    for width in widths {
        let start = Instant::now();
        let mut field = shortlist(kwg, klv, view, if width == 65 { rank } else { width });
        if width == 65 {
            let nominee = field.get(rank-1).context("omission rank absent")?.clone();
            ensure!(action(&crab::render_row(nominee.action, nominee.score, ""), board, false)? == rival_action);
            field.truncate(64);
            field.push(nominee);
        }
        let n = field.len();
        let result = cutoff::search_deep_field(kwg, klv, view, field, seed,
            start + Duration::from_secs(120), 1024, &workers);
        times.insert(width.to_string(), serde_json::json!(start.elapsed().as_secs_f64()*1000.));
        ensure!(result.rounds == 1024 && result.candidates.len() == n && result.candidates.iter().all(|c| c.samples == 1024));
        fixed.insert(width, result.candidates);
    }
    for c in &fixed[&65] {
        let sibling = fixed[&wide].iter().find(|r| r.action == c.action).context("wide field omitted injected sibling")?;
        ensure!(sibling.mean.to_bits() == c.mean.to_bits(), "common-deal value changed");
    }
    for c in &fixed[&64] {
        ensure!(fixed[&65].iter().any(|r| r.action == c.action && r.mean.to_bits() == c.mean.to_bits()));
    }
    let mut timed = serde_json::Map::new();
    for width in widths.into_iter().filter(|&w| w != 65) {
        let start = Instant::now();
        let field = shortlist(kwg, klv, view, width);
        let result = cutoff::search_deep_field(kwg, klv, view, field, seed,
            start + Duration::from_micros(budget_ms * 500), u64::MAX, &workers);
        timed.insert(width.to_string(), serde_json::json!({"ms":start.elapsed().as_secs_f64()*1000.,
            "rounds":result.rounds,"candidate_worlds":result.candidates.iter().map(|c| c.samples).sum::<u64>()}));
    }
    let row = |w| {
        let c = &fixed[&w][0];
        crab::render_row(c.action, c.score, "").trim_end_matches(" []").to_owned()
    };
    let nominee = fixed[&65].iter().find(|c|
        !fixed[&64].iter().any(|r| r.action == c.action)).context("missing injected action")?;
    println!("{}", serde_json::json!({"control":row(64), "injected":row(65), "wide":row(wide),
        "width":fixed[&wide].len(), "seed":seed, "gap":nominee.mean-fixed[&64][0].mean,
        "fixed_ms":times, "timed":timed, "budget_ms":budget_ms}));
    Ok(())
}

pub(super) fn widths(kwg: &Kwg, klv: &Klv, view: &View, seed: u64) -> Result<()> {
    let workers = rayon::ThreadPoolBuilder::new().num_threads(12).build()?;
    let screen = |width| -> Result<_> {
        let field = shortlist(kwg, klv, view, width);
        let result = cutoff::search_deep_field(kwg, klv, view, field, seed,
            Instant::now() + Duration::from_secs(120), 1024, &workers);
        ensure!(result.rounds == 1024 && result.candidates.iter().all(|c| c.samples == 1024));
        Ok(result.candidates)
    };
    let base = screen(64)?;
    let wide = screen(102)?;
    for c in &base {
        ensure!(wide.iter().any(|r| r.action == c.action && r.mean.to_bits() == c.mean.to_bits()),
            "shared move differs on the common tape");
    }
    let render = |c: &crab_core::player::Candidate| crab::render_row(c.action, c.score, "").trim_end_matches(" []").to_owned();
    let gap = wide[0].mean - base[0].mean;
    ensure!(gap >= 0.);
    println!("{}", serde_json::json!({"control":render(&base[0]),"wide":render(if gap > 0. { &wide[0] } else { &base[0] }),
        "seed":seed, "widths":[base.len(),wide.len()], "gap":gap, "rounds":1024}));
    Ok(())
}

pub(super) fn run(args: &[String]) -> Result<()> {
    let [leaves, threads, replicates, worlds, survey, pairs @ ..] = args else {
        anyhow::bail!("decision-gap KLV THREADS REPLICATES WORLDS SURVEY_JSONL PAIRS...")
    };
    let (threads, replicates, worlds): (usize, u64, u64) =
        (threads.parse()?, replicates.parse()?, worlds.parse()?);
    let klv = Klv::from_bytes(&fs::read(leaves)?).map_err(anyhow::Error::msg)?;
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(threads)
        .build()?;
    let mut wanted = std::collections::HashMap::new();
    for line in fs::read_to_string(survey)?
        .lines()
        .filter(|l| !l.trim().is_empty())
    {
        let r: serde_json::Value = serde_json::from_str(line)?;
        if r["agree"] == false {
            let key = (
                r["seed"].as_u64().context("seed")?,
                r["leg"].as_u64().context("leg")? as usize,
                r["ply"].as_u64().context("ply")? as usize,
            );
            wanted.insert(key, r["rival"].as_str().context("rival")?.to_string());
        }
    }
    for path in pairs {
        let m: Match = serde_json::from_slice(&fs::read(path)?)?;
        let kwg = fs::read(&m.args[2])?;
        ensure!(m.kwg_sha256 == hash(&kwg), "archived KWG differs");
        let lex = Kwg::from_bytes(&kwg).map_err(anyhow::Error::msg)?;
        lex.word_map();
        for (leg, game) in m.games.iter().enumerate() {
            let mut ply = 0usize;
            game_with_observer(&m, leg, &lex, None, Some(game), |obs, played, score| {
                ply += 1;
                let Some(rival) = wanted.get(&(m.seed, leg, ply - 1)) else {
                    return Ok(());
                };
                let board = &obs.public.board;
                let target = [(played.clone(), score), action(rival, board, false)?];
                let v = View::of(obs);
                let all = shortlist(&lex, &klv, &v, 1 << 20);
                let mut picked = [None, None];
                for (rank, c) in all.iter().enumerate() {
                    let row = crab::render_row(c.action, c.score, "");
                    let row = row.split(" [").next().unwrap_or(&row);
                    let Ok(parsed) = action(row, board, false) else {
                        continue;
                    };
                    for k in 0..2 {
                        if picked[k].is_none() && parsed == target[k] {
                            picked[k] = Some((rank, c.clone()));
                        }
                    }
                }
                let ranks = picked.each_ref().map(|p| p.as_ref().map(|(r, _)| *r));
                let mut gaps = Vec::new();
                let mut samples = Vec::new();
                if let [Some((_, a)), Some((_, b))] = &picked {
                    for r in 0..replicates {
                        let seed = m.seed
                            ^ ((leg as u64) << 40)
                            ^ ((ply as u64) << 48)
                            ^ r.wrapping_mul(0x9e37_79b9_7f4a_7c15);
                        let until = Instant::now() + Duration::from_secs(120);
                        let choice = cutoff::search_deep_field(
                            &lex,
                            &klv,
                            &v,
                            vec![a.clone(), b.clone()],
                            seed,
                            until,
                            worlds,
                            &pool,
                        );
                        let find = |x: &crab_core::player::Candidate| {
                            choice
                                .candidates
                                .iter()
                                .find(|c| c.action == x.action)
                                .map(|c| (c.mean, c.samples))
                        };
                        let (Some((ma, sa)), Some((mb, sb))) = (find(a), find(b)) else {
                            anyhow::bail!("lost candidate")
                        };
                        gaps.push(mb - ma);
                        samples.push([sa, sb]);
                    }
                }
                println!(
                    "{}",
                    serde_json::json!({"seed": m.seed, "leg": leg, "ply": ply - 1,
                    "bag": obs.bag_size, "legal": all.len(), "crab_rank": ranks[0], "rival_rank": ranks[1],
                    "gaps": gaps, "samples": samples})
                );
                Ok(())
            })?;
        }
    }
    Ok(())
}
