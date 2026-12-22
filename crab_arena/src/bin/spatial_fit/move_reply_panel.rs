use super::*;
use crab_core::{
    klv::Klv,
    player::{
        searched_settlement::{Deals, Fork},
        shortlist,
    },
};
use crab_inference::spatial::rack_bank::move_value::{MoveBoard, MoveValue};
use rayon::prelude::*;
use sha2::{Digest, Sha256};

use crab_arena::move_value_search::{best, encode, queries, root_field};
/// Score replies from the responder's view and reuse a root candidate's board
/// across every physical rack. Greedy D6 acts as a fixed-work paired control.
fn branches(
    model: &MoveBoard,
    lex: &Kwg,
    klv: &Klv,
    forks: &[Fork],
    pool: &rayon::ThreadPool,
) -> Result<(usize, [f64; 3])> {
    let pending = pool.install(|| {
        forks
            .par_iter()
            .map(|f| -> Result<_> {
                let v = f.reply_view().context("expected nonterminal midgame")?;
                let moves = shortlist(lex, klv, &v, 16);
                let qs = queries(&v, &moves)?;
                Ok((moves, qs))
            })
            .collect::<Result<Vec<_>>>()
    })?;
    let mut moves = Vec::new();
    let mut qs = Vec::new();
    for (field, mut q) in pending {
        moves.push(field);
        qs.append(&mut q);
    }
    let y = text(model.logits(&qs))?;
    let mut start = 0;
    let rows: Vec<_> = moves
        .iter()
        .map(|field| {
            let range = start..start + field.len();
            start = range.end;
            let eval = &y[range];
            let pick = best(eval, field);
            (
                field[pick].action,
                field[pick].score,
                pick,
                1. / (1. + f64::from(eval[pick][0]).exp()),
            )
        })
        .collect();
    let scores: Vec<_> = pool.install(|| {
        forks
            .par_iter()
            .zip(&rows)
            .map(|(f, &(a, s, i, value))| {
                let native = f.cutoff(klv, 5);
                let forced = if i == 0 {
                    native
                } else {
                    f.cutoff_with_reply(klv, 5, Some((a, s)))
                };
                [native, forced, value]
            })
            .collect()
    });
    let sum =
        std::array::from_fn(|i| scores.iter().map(|s| s[i]).sum::<f64>() / scores.len() as f64);
    Ok((rows.iter().filter(|r| r.2 != 0).count(), sum))
}

pub fn run(args: &[String]) -> Result<()> {
    let [kwg, leaves, dev, weights, worlds, workers, out] = args else {
        anyhow::bail!("move-reply-panel KWG KLV DEV_RELEASE WEIGHTS WORLDS WORKERS NEW_JSONL")
    };
    let worlds: usize = worlds.parse()?;
    let workers: usize = workers.parse()?;
    ensure!(
        (1..=512).contains(&worlds)
            && workers > 0
            && factual::digest(kwg.as_ref())? == factual::GRAPH
    );
    let dir = Path::new(dev);
    let plan: serde_json::Value = serde_json::from_slice(&fs::read(dir.join("plan.json"))?)?;
    ensure!(plan["split"] == "dev" && plan["klv"] == factual::digest(leaves.as_ref())?);
    let lex = text(Kwg::from_bytes(&fs::read(kwg)?))?;
    let klv = text(Klv::from_bytes(&fs::read(leaves)?))?;
    let model = text(MoveValue::load(weights.as_ref(), Precision::F16))?;
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(workers)
        .build()?;
    let mut log = std::io::BufWriter::new(fs::File::create_new(out)?);
    writeln!(
        log,
        "{}",
        json!({"schema":"move-reply-panel-v1","release":factual::digest(&dir.join("release.json"))?,"weights":factual::digest(weights.as_ref())?,"worlds":worlds,"workers":workers,"root":"legal neural 16 union classical 16","reply":"classical top 16","search":["native_d6","neural_first_reply_d6","neural_two_ply"]})
    )?;
    searched_root::read(dir, |g| {
        if g.bag < 15 || g.scoreless >= 4 {
            return Ok(());
        }
        let (v, cs) = g.view_and_candidates()?;
        let start = Instant::now();
        let (union, neural, legal) = root_field(&model, &lex, &klv, &v, g.bag.into())?;
        let played = cs[0].action;
        let root_us = start.elapsed().as_micros();
        let deals = Deals::new(&lex, &v);
        let draws: Vec<_> = (0..worlds)
            .map(|i| {
                let mut h = Sha256::new();
                h.update(b"move-reply-panel-v1");
                h.update(g.identity);
                h.update((i as u64).to_le_bytes());
                deals.sample(u64::from_le_bytes(h.finalize()[..8].try_into().unwrap()))
            })
            .collect();
        let mut estimates = vec![];
        let mut switches = 0;
        for (s, c) in g.siblings.iter().zip(&cs) {
            let forks = draws
                .iter()
                .map(|d| deals.fork(d).play(c))
                .collect::<Vec<_>>();
            let board = encode(&model, &lex, s.board.as_slice().try_into()?)?;
            let (sw, scores) = branches(&board, &lex, &klv, &forks, &pool)?;
            switches += sw;
            estimates.push(scores);
        }
        let mp = g.siblings.each_ref().map(|s| {
            s.settled_spreads
                .iter()
                .map(|v| f64::from(v.signum() + 1) * 0.5)
                .sum::<f64>()
                / s.settled_spreads.len() as f64
        });
        writeln!(
            log,
            "{}",
            json!({"seed":g.seed,"id":g.identity,"legal":legal,"static_hit":union[0].action==played,"neural_hit":neural==played,"union_hit":union.iter().any(|c|c.action==played),"union_size":union.len(),"root_us":root_us,"scores":estimates,"terminal_mp":mp,"tie_rows":g.siblings.each_ref().map(|s|s.legal_row),"reply_changes":switches,"panel_us":start.elapsed().as_micros()})
        )?;
        Ok(())
    })?;
    log.flush()?;
    Ok(())
}
