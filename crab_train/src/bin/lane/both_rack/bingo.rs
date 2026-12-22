//! Matched legal afterboards. Fix the opposing rack before examining the
//! boards. Select by verified bingo availability only, before model scoring.
use super::*;
use crab_core::movegen::{Action, generate, words::best_klv};
use crab_core::player::{Candidate, searched_settlement::Policy};
use std::collections::BTreeMap;

pub(crate) fn run(base: &Path, lex: &Kwg, klv: &Klv, checkpoint: &Path) -> Res<()> {
    let net = RackCritic::load_settled(checkpoint, Precision::F16)?;
    let dir = base.join("strong-trajectory-v1");
    let m: Value = serde_json::from_slice(&fs::read(dir.join("manifest.json"))?)?;
    let bytes = fs::read(dir.join("train.rows"))?;
    if m["kwg"] != factual::GRAPH
        || m["schema"] != "strong-trajectory-v1"
        || m["width"] != factual::WIDTH
        || m["splits"]["train"]["sha256"] != data::hash(&bytes)
        || m["splits"]["train"]["rows"] != bytes.len() / factual::WIDTH
        || bytes.len() % factual::WIDTH != 0
    {
        return Err("wrong training release".into());
    }
    lex.word_map();
    for raw in bytes.chunks_exact(factual::WIDTH) {
        let r = factual::decode(raw.try_into()?)?;
        if r.seed % 10 >= 8 {
            return Err("training deal mismatch".into());
        }
        let x = &r.input;
        if !(20..=60).contains(&x.bag) || x.scoreless >= 4 {
            continue;
        }
        let v = x.view();
        let deals = Deals::new(lex, &v);
        let deal = deals.sample(0x48a5);
        let mut groups = BTreeMap::new();
        for mv in generate(lex, &v.board, &[v.rack], x.bag.into()) {
            if matches!(mv.action, Action::Place(_)) {
                groups
                    .entry((mv.score, mv.consumed))
                    .or_insert_with(Vec::new)
                    .push(mv);
            }
        }
        // Higher scoring equivalent plays first. Exact same tile multiset
        // and score ensure equal kept leave, margin, refill count and bag.
        for ((score, used), moves) in groups.into_iter().rev().filter(|(_, g)| g.len() >= 2) {
            let mut selected = [None, None];
            for mv in moves {
                let (b, kept) = x.after(mv.action)?;
                let prepared = Prepared::new(lex, &b);
                let n: usize = used.into_iter().map(usize::from).sum();
                let bag = usize::from(x.bag) - n;
                let reply = best_klv(&prepared, &deal.responder, bag, klv);
                let length: usize = reply.action.consumed().into_iter().map(usize::from).sum();
                let bingo = matches!(reply.action, Action::Place(_)) && length == 7;
                // A lower-scoring bingo might still exist. Certify its
                // complete absence on the blocked arm, including ties.
                if !bingo
                    && (selected[0].is_some()
                        || generate(lex, &b, &[deal.responder], bag).iter().any(|m| {
                            matches!(m.action, Action::Place(_))
                                && m.consumed.iter().sum::<u8>() == 7
                        }))
                {
                    continue;
                }
                selected[usize::from(bingo)].get_or_insert((
                    mv,
                    Query::public_cells(&prepared, &b),
                    kept,
                    reply,
                ));
                if let [Some(blocked), Some(open)] = &selected {
                    let alternatives = [blocked, open];
                    let mut queries = Vec::new();
                    let draws = (0..32)
                        .map(|w| deal.resample_bag(0x24d28f + 7919 * w))
                        .collect::<Vec<_>>();
                    let mut outcomes = [Vec::new(), Vec::new()];
                    for (i, (m, _, leave, reply)) in alternatives.iter().enumerate() {
                        let c = Candidate {
                            action: m.action,
                            score,
                            prior: 0.,
                            samples: 0,
                            mean: 0.,
                        };
                        for d in &draws {
                            let mut q = SettlementQuery::new(
                                klv,
                                d.refilled_racks(*leave, n),
                                [Some(*leave), None],
                                v.scores[0] + score - v.scores[1],
                                bag,
                                0,
                            );
                            if net.uses_reply() {
                                q.include_reply(reply.equity, 0.);
                            }
                            queries.push(q);
                            outcomes[i].push(
                                deals
                                    .fork(d)
                                    .play(&c)
                                    .settle(klv, Policy::Searched, 8, 64)?
                                    .spread,
                            );
                        }
                    }
                    let y = net.predict_settled(
                        &[blocked.1, open.1],
                        &queries.iter().collect::<Vec<_>>(),
                    )?;
                    let avg = |rows: &[[f64; 2]], k: usize| {
                        rows.iter().map(|a| a[k]).sum::<f64>() / rows.len() as f64
                    };
                    let forecast = y
                        .chunks_exact(32)
                        .map(|arm| [avg(arm, 0), avg(arm, 1)])
                        .collect::<Vec<_>>();
                    println!(
                        "{}",
                        json!({"seed":r.seed,"leg":r.leg,"ply":r.ply,"score":score,
                        "root_tiles":used,"responder":deal.responder,"bag":bag,"kept":kept,
                        "actions":alternatives.map(|(m,_,_,_)|format!("{:?}",m.action)),
                        "best_reply_scores":[blocked.3.score,open.3.score],
                        "best_reply_actions":alternatives.map(|a|format!("{:?}",a.3.action)),
                        "predictions_blocked_open":forecast,"settled_spreads_blocked_open":outcomes})
                    );
                    return Ok(());
                }
            }
        }
    }
    Err("no matched bingo witness".into())
}
