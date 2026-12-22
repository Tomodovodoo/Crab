//! Compare three purchases of additional search on the same contested four-action field.
use super::*;
use anyhow::Context;
use crab_arena::process_time::cpu_ns;
use crab_core::player::{boundary::depletion_value, shortlist};
use crab_core::player::{
    midgame::{ReplySearch, decision},
    searched_settlement::Fork,
};
use sha2::{Digest, Sha256};
use std::time::{Duration, Instant};

#[derive(Clone, Copy)]
enum Continuation {
    FirstReply,
    Depletion,
    EarlyDepletion,
}

/// The first public seat holding 8–14 bag tiles searches through depletion.
/// The policy seed depends only on ply. The outer hidden deal settles its choice.
fn early_depletion(
    mut child: Fork<'_>,
    lex: &Kwg,
    klv: &Klv,
    until: Instant,
) -> Result<(f64, u64, u64, u64)> {
    let mut ply = 0;
    let mut searched = 0;
    while let Some(view) = child.reply_view() {
        let bag =
            view.unseen.iter().map(|&n| usize::from(n)).sum::<usize>() - view.opponent_rack_size;
        if bag <= 7 {
            break;
        }
        let (action, score) = if bag <= 14 {
            searched = 1;
            decision(
                lex,
                klv,
                &view,
                0x650d12b947f36a20 ^ ply,
                until,
                ReplySearch::ThroughDepletion,
            )
            .context("early depletion decision deadline")?
        } else {
            child.static_reply(klv).context("missing static reply")?
        };
        child = child.play(&Candidate {
            action,
            score,
            prior: 0.,
            mean: 0.,
            samples: 0,
        });
        if searched > 0 {
            break;
        }
        ply += 1;
    }
    let (value, entries, proofs) =
        depletion_value(child, klv, until).context("depletion deadline")?;
    Ok((value, entries, proofs, searched))
}

#[allow(clippy::too_many_arguments)]
fn compare_pair(
    lex: &Kwg,
    klv: &Klv,
    field: &[Candidate],
    id: [u8; 32],
    means: &[f64; 4],
    deals: &Deals<'_>,
    inc: usize,
    rival: usize,
    method: Continuation,
) -> Result<serde_json::Value> {
    let start = cpu_ns(None)?;
    let until = Instant::now() + Duration::from_secs(3600);
    let seed = u64::from_le_bytes(id[..8].try_into()?);
    let rows = (0..64u64)
        .into_par_iter()
        .map(|i| -> Result<_> {
            let root = deals.fork(&deals.sample(seed ^ 0xba04260e8ac318efu64.wrapping_add(i)));
            let mut residual = [0.; 2];
            let mut counts = [0; 3];
            for (j, k) in [inc, rival].into_iter().enumerate() {
                let child = root.play(&field[k]);
                let native = child.cutoff(klv, 5);
                let (value, entries, proofs, early) = match method {
                    Continuation::FirstReply => {
                        let reply = child.searched_prefix(8).advance(klv);
                        (child.cutoff_with_reply(klv, 5, reply), 0, 0, 0)
                    }
                    Continuation::Depletion => {
                        let (mp, e, p) =
                            depletion_value(child, klv, until).context("depletion deadline")?;
                        (mp, e, p, 0)
                    }
                    Continuation::EarlyDepletion => early_depletion(child, lex, klv, until)?,
                };
                residual[j] = value - native;
                for (sum, count) in counts.iter_mut().zip([entries, proofs, early]) {
                    *sum += count;
                }
            }
            Ok((residual[1] - residual[0], counts))
        })
        .collect::<Result<Vec<_>>>()?;
    let n = rows.len() as f64;
    let mean = rows.iter().map(|r| r.0).sum::<f64>() / n;
    let se = (rows.iter().map(|r| (r.0 - mean).powi(2)).sum::<f64>() / (n * (n - 1.))).sqrt();
    let pick = if means[rival] - means[inc] + mean > se {
        rival
    } else {
        inc
    };
    let totals: [u64; 3] = std::array::from_fn(|k| rows.iter().map(|r| r.1[k]).sum());
    Ok(
        serde_json::json!({"pick":pick,"correction":mean,"se":se,"entries":totals[0],
        "first_proofs":totals[1],"early_decisions":totals[2],"cpu_ns":cpu_ns(None)?-start}),
    )
}

pub(super) fn run(
    lex: &Kwg,
    klv: &Klv,
    view: &View,
    field: &[Candidate],
    id: [u8; 32],
    means: [f64; 4],
    deals: &Deals<'_>,
    seeds: &[u64],
    mode: &str,
) -> Result<serde_json::Value> {
    let mut order = [0, 1, 2, 3];
    order.sort_by(|&a, &b| means[b].total_cmp(&means[a]));
    let [inc, rival, ..] = order;
    let compare = |method| compare_pair(lex, klv, field, id, &means, deals, inc, rival, method);
    if mode == "reply" {
        return Ok(
            serde_json::json!({"identity":id, "inc":inc, "reply":compare(Continuation::FirstReply)?}),
        );
    }
    if mode == "early" {
        return Ok(
            serde_json::json!({"identity":id, "inc": inc, "early": compare(Continuation::EarlyDepletion)?}),
        );
    }
    let mut extra = Vec::new();
    let start = cpu_ns(None)?;
    for c in shortlist(lex, klv, view, 8) {
        if !field.iter().any(|a| a.action == c.action) {
            extra.push(c);
        }
        if extra.len() == 4 {
            break;
        }
    }
    let mut wide_means = means.to_vec();
    wide_means.extend(native_means(&extra, deals, seeds, klv));
    let wide = (0..wide_means.len())
        .reduce(|a, b| if wide_means[b] > wide_means[a] { b } else { a })
        .unwrap();
    let widen_ns = cpu_ns(None)? - start;
    let reply = compare(Continuation::FirstReply)?;
    let peg = compare(Continuation::Depletion)?;
    // The judge has already priced the original four. Include its incumbent on
    // ordinal zero to check identity, orientation and the continuation policy.
    let graded = grade(klv, deals, id, &extra, Some(&field[inc]), 0..512)?;
    let extra_actions: Vec<_> = extra
        .into_iter()
        .map(|c| (Key::from(c.action), c.score))
        .collect();
    Ok(
        serde_json::json!({"identity":id,"inc":inc,"rival":rival,"means":wide_means,"extra":extra_actions,
        "wide":wide,"widen_cpu_ns":widen_ns,"reply":reply,"peg":peg,"graded":graded}),
    )
}

pub(super) fn grade(
    klv: &Klv,
    deals: &Deals<'_>,
    id: [u8; 32],
    extra: &[Candidate],
    check: Option<&Candidate>,
    ordinals: std::ops::Range<u32>,
) -> Result<Vec<Vec<i32>>> {
    ordinals
        .into_par_iter()
        .map(|i| -> Result<_> {
            let mut h = Sha256::new();
            h.update(b"crab-independent-deep-judge-v1");
            h.update(id);
            h.update(i.to_le_bytes());
            let seed = u64::from_le_bytes(h.finalize()[..8].try_into()?);
            let root = deals.fork(&deals.sample(seed));
            let mut returns = Vec::new();
            for c in extra.iter().chain(check.filter(|_| i == 0)) {
                returns.push(
                    root.play(c)
                        .settle(klv, Policy::Searched, 8, 8192)
                        .map_err(anyhow::Error::msg)?
                        .spread,
                );
            }
            Ok(returns)
        })
        .collect()
}

fn native_means(extra: &[Candidate], deals: &Deals<'_>, seeds: &[u64], klv: &Klv) -> Vec<f64> {
    let other: Vec<Vec<f64>> = seeds
        .par_iter()
        .map(|&s| {
            let root = deals.fork(&deals.sample(s));
            extra.iter().map(|c| root.play(c).cutoff(klv, 5)).collect()
        })
        .collect();
    let mut result = Vec::new();
    for i in 0..extra.len() {
        result.push(other.iter().map(|v| v[i]).sum::<f64>() / seeds.len() as f64);
    }
    result
}

/// Repeat the widening comparison with the actual full-field D6 screen.
pub(super) fn native_field(
    lex: &Kwg,
    klv: &Klv,
    view: &View,
    id: [u8; 32],
    deals: &Deals<'_>,
    seeds: &[u64],
    workers: &rayon::ThreadPool,
) -> Result<serde_json::Value> {
    let seed = u64::from_le_bytes(id[..8].try_into()?) ^ 0xa29d71049b2685ce;
    let until = Instant::now() + Duration::from_secs(3600);
    let race = crab_core::player::cutoff::search_deep(lex, klv, view, seed, until, 1024, workers);
    ensure!(
        race.rounds == 1024 && race.candidates.len() >= 8,
        "incomplete native screen"
    );
    let top = &race.candidates[..8];
    let keys: Vec<_> = top.iter().map(|c| (Key::from(c.action), c.score)).collect();
    let screen: Vec<_> = top.iter().map(|c| c.mean).collect();
    if screen[0] - screen[1] > 0.02 {
        return Ok(serde_json::json!({"identity": id, "actions": keys, "screen": screen}));
    }
    let mut means = native_means(&top[..4], deals, seeds, klv);
    let start = cpu_ns(None)?;
    means.extend(native_means(&top[4..], deals, seeds, klv));
    let cpu = cpu_ns(None)? - start;
    let graded = grade(klv, deals, id, top, None, 0..512)?;
    Ok(
        serde_json::json!({"identity": id, "actions": keys, "screen": screen,
        "means": means, "widen_cpu_ns": cpu, "graded": graded}),
    )
}
