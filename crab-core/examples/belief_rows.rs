//! How well does the static read of an opponent's move tell what they kept?
//!
//! belief_rows KWG KLV RACKNET RACKS THREADS < moves.jsonl > rows.jsonl
//!
//! One line a placement: the board before it, the tiles its opponent could
//! not see, the bag, the tiles placed, the tiles kept and the mover's lead.
//! After a line with the temperatures, it writes for each what
//! `tools/tune.py` needs to price any temperature, uniform share and mixture
//! with RackNet: the likelihood of the move from the rack really held, and
//! its mean over the racks that could have been.
//! With t a temperature and f the share of moves that ignore equity, a rack
//! makes the move with (1 - f) s(t) + f / (legal moves), each over the
//! ways the rack holds the tiles placed.
//!
//! A line may also name whole reads as `reads`: [temperature, share that
//! ignores equity, share of the static read, 1 to count tiles placed]. For
//! each it writes the log probability the search's worlds would give the
//! leave really kept when their weights are flattened to an effective share
//! of at least each of `FLOORS`, and the exponent that took.
use crab_core::{
    Rack,
    belief::{LastMove, Policy, Predictor, Scored, Seen, multiset, physical_probability, single::{minus, plus}, ways},
    klv::Klv,
    movegen::Kwg,
    player::Rng,
    referee::{Placed, Tile},
};
use rayon::prelude::*;
use serde_json::{Value, json};
use std::{collections::HashMap, io::{BufRead, Write}};

const FLOORS: [f64; 5] = [0., 0.02, 0.05, 0.1, 0.25];
const TEMPERATURES: [f32; 12] = [0.7, 0.85, 1., 1.25, 1.5, 1.8, 2.2, 2.6, 3., 3.7, 4.5, 6.];

fn tiles(v: &Value) -> Rack {
    let mut r = [0; 27];
    for (r, v) in r.iter_mut().zip(v.as_array().unwrap()) {
        *r = v.as_u64().unwrap() as u8;
    }
    r
}

/// The move's likelihood at each temperature, and one over the legal moves.
fn likelihood(predictor: &Predictor, rack: &Rack, used: &Rack, scored: &mut Scored) -> ([f64; TEMPERATURES.len()], f64) {
    predictor.score(rack, scored);
    let split = ways(rack, used);
    let peak = scored.equities.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let at = |t: f32| {
        let Some((_, seen)) = scored.seen.first() else { return 0. };
        let total: f32 = scored.equities.iter().map(|&e| ((e - peak) / t).exp()).sum();
        f64::from(((seen - peak) / t).exp()) / f64::from(total) / split
    };
    (TEMPERATURES.map(at), if scored.seen.is_empty() { 0. } else { 1. / scored.equities.len() as f64 / split })
}

/// One read as `snis` applies it. `field` holds each leave's probability
/// under the proposal and its prior over its proposal probability.
fn tempered(predictor: &Predictor, read: &Value, field: &[(Rack, f64, f64)], truth: (&Rack, f64, f64), used: &Rack) -> Value {
    let of = |i: usize| read[i].as_f64().unwrap();
    let (policy, share) = (Policy { temperature: of(0) as f32, floor: of(1) as f32 }, of(2));
    let mut scored = Scored::default();
    let mut weight = |leave: &Rack, prior: f64| {
        let rack = plus(leave, used);
        predictor.score(&rack, &mut scored);
        prior * scored.weight(&policy, &rack)
    };
    let all: Vec<(f64, f64)> = field.iter().map(|(l, q, prior)| (*q, weight(l, *prior))).collect();
    let own = weight(truth.0, truth.2);
    let total: f64 = all.iter().map(|a| a.0).sum();
    let mean = |g: f64| all.iter().map(|&(q, w)| q * w.powf(g)).sum::<f64>() / total;
    let kept = |g: f64| {
        let r = mean(g).powi(2) / mean(2. * g);
        1. / (share * share / r + 1. - share * share)
    };
    FLOORS.iter().map(|&floor| {
        let (mut lo, mut hi) = (0., 1.);
        if kept(1.) >= floor { lo = 1. } else {
            for _ in 0..30 {
                let mid = 0.5 * (lo + hi);
                if kept(mid) >= floor { lo = mid } else { hi = mid }
            }
        }
        json!([truth.1 + (share * own.powf(lo) / mean(lo) + 1. - share).ln(), lo])
    }).collect()
}

fn row(kwg: &Kwg, klv: &Klv, racks: usize, line: &str) -> Value {
    let v: Value = serde_json::from_str(line).unwrap();
    let mut board = [0u8; 225];
    board.iter_mut().zip(v["board"].as_array().unwrap()).for_each(|(b, v)| *b = v.as_u64().unwrap() as u8);
    let placed: Vec<Placed> = v["placed"].as_array().unwrap().iter().map(|p| Placed {
        square: p[0].as_u64().unwrap() as u8,
        tile: Tile { letter: p[1].as_u64().unwrap() as u8, blank: p[2].as_u64().unwrap() == 1 },
    }).collect();
    let kept = tiles(&v["kept"]);
    let last = LastMove::new(board, tiles(&v["pool"]), v["bag"].as_u64().unwrap() as usize, Seen::placed(&placed)).unwrap();
    let (used, pool) = (last.placed(), minus(&last.unseen, &last.placed()).unwrap());
    let law = multiset::Law::predict(kwg, klv, &last, v["lead"].as_i64().unwrap() as i32, None).expect("weights for this lexicon");
    let mut rng = Rng::new(v["id"].as_u64().unwrap() ^ 0x6265_6c69);
    // Every leave where few exist, else draws from the search's own proposal,
    // each weighing its physical over its proposal probability.
    let all = last.hypotheses(racks, &mut rng);
    let mut field: HashMap<Rack, (f64, f64)> = HashMap::new();
    if all.enumerated {
        for (rack, w) in &all.racks {
            field.insert(minus(rack, &used).unwrap(), (w / (all.mass * all.racks.len() as f64), 0.));
        }
    } else {
        for i in 0..racks {
            let leave = if i % 20 == 0 { minus(&all.racks[i].0, &used).unwrap() } else { law.sample(&mut rng).0 };
            let w = physical_probability(&pool, &leave) / law.log_q_mix(&leave).exp() / racks as f64;
            let e = field.entry(leave).or_default();
            (e.0, e.1) = (e.0 + w, e.1 + w * w);
        }
    }
    if let Some(reads) = v["reads"].as_array() {
        let list: Vec<(Rack, f64, f64)> = field.iter().map(|(l, &(w, _))| {
            let (q, p) = (law.log_q_mix(l).exp(), physical_probability(&pool, l));
            // Sampled leaves stand for the proposal as often as they came up.
            (*l, if all.enumerated { q } else { w * q / p }, p / q)
        }).collect();
        let own = (&kept, law.log_q_mix(&kept), physical_probability(&pool, &kept) / law.log_q_mix(&kept).exp());
        let out: Vec<Value> = reads.iter().map(|r| {
            let p = Predictor::new(kwg, klv, &last);
            tempered(&if r[3] == 1 { p.with_placed() } else { p }, r, &list, own, &used)
        }).collect();
        return json!({"id": v["id"], "racks": field.len(), "all": all.enumerated, "reads": out});
    }
    let mut scored = Scored::default();
    let read = |predictor: Predictor, scored: &mut Scored| {
        let (truth, each) = likelihood(&predictor, &plus(&kept, &used), &used, scored);
        assert!(each > 0., "the recorded move is not legal: {line}");
        // Means over the racks, then the sums of squares that say how noisy
        // the sampled means are: ss, s/n and 1/n^2 for each temperature.
        let (mut mean, mut noise, mut even, mut evens) = ([0.; TEMPERATURES.len()], [[0.; 2]; TEMPERATURES.len()], 0., 0.);
        for (leave, &(w, w2)) in &field {
            let (s, n) = likelihood(&predictor, &plus(leave, &used), &used, scored);
            (even, evens) = (even + w * n, evens + w2 * n * n);
            for t in 0..s.len() {
                mean[t] += w * s[t];
                noise[t][0] += w2 * s[t] * s[t];
                noise[t][1] += w2 * s[t] * n;
            }
        }
        json!({"truth": truth, "truth_even": each, "mean": mean, "noise": noise, "even": even, "evens": evens})
    };
    json!({"id": v["id"], "racks": field.len(), "all": all.enumerated,
        "net": law.log_q_mix(&kept), "physical": physical_probability(&pool, &kept).ln(),
        "plain": read(Predictor::new(kwg, klv, &last), &mut scored),
        "placed": read(Predictor::new(kwg, klv, &last).with_placed(), &mut scored)})
}

fn main() {
    let a: Vec<String> = std::env::args().skip(1).collect();
    let kwg = Kwg::from_bytes(&std::fs::read(&a[0]).unwrap()).unwrap();
    let klv = Klv::from_bytes(&std::fs::read(&a[1]).unwrap()).unwrap();
    static NET: std::sync::OnceLock<String> = std::sync::OnceLock::new();
    NET.set(a[2].clone()).unwrap();
    multiset::set_loader(|| std::fs::read(NET.get().unwrap()).map(|b| (b, NET.get().unwrap().clone())).map_err(|e| e.to_string()));
    eprintln!("racknet {}", multiset::load().expect("RackNet V2 weights"));
    let racks = a[3].parse().unwrap();
    rayon::ThreadPoolBuilder::new().num_threads(a[4].parse().unwrap()).build_global().unwrap();
    let lines: Vec<String> = std::io::stdin().lock().lines().map(Result::unwrap).collect();
    let mut out = std::io::stdout().lock();
    writeln!(out, "{}", json!({"temperatures": TEMPERATURES, "floors": FLOORS})).unwrap();
    for part in lines.chunks(512) {
        for r in part.par_iter().map(|l| row(&kwg, &klv, racks, l)).collect::<Vec<_>>() {
            writeln!(out, "{r}").unwrap();
        }
    }
}
