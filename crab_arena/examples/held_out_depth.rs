#[path = "held_out_depth/late_target.rs"]
mod late_target;
use anyhow::{Result, ensure};
use crab_arena::{
    draw_returns,
    gen0::{Event, PublicAction, Row},
    stage2_tape::{play, seat},
};
use crab_core::{
    Rack,
    klv::Klv,
    movegen::{Action, Kwg},
    player::{
        Candidate, View,
        cutoff::greedy::{Horizon, reply::ReplySearch, teacher},
        searched_settlement::{Deals, Policy},
    },
    referee::Referee,
};
use crab_inference::spatial::{
    Precision,
    leaf::{LeafCritic, LeafCriticInput, LeafSlots},
};
use rand::{Rng, SeedableRng, rngs::StdRng, seq::SliceRandom};
use rayon::prelude::*;
use serde::Deserialize;
use std::{
    fs,
    io::{BufRead, BufReader, Write},
    path::PathBuf,
    time::{Duration, Instant},
};
#[derive(Deserialize)]
struct Act {
    #[serde(flatten)]
    e: Event,
    exchanged_tiles: Option<Rack>,
}
impl Act {
    fn mv(&self) -> Action {
        match self.e.action {
            PublicAction::Place(p) => Action::Place(p),
            PublicAction::Pass => Action::Pass,
            PublicAction::Exchange(_) => Action::Exchange(self.exchanged_tiles.unwrap()),
        }
    }
}
#[derive(Deserialize)]
struct Root {
    seed: u64,
    ply: usize,
    bag: usize,
    prefix: Vec<Act>,
    arms: Vec<Act>,
    rows: Vec<Row>,
}
fn mp(s: i32) -> f64 {
    if s > 0 {
        1.
    } else if s == 0 {
        0.5
    } else {
        0.
    }
}
fn main() -> Result<()> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    ensure!(
        matches!(args.as_slice(), [mode, _] if mode == "cpu" || mode == "exact40")
            || matches!(args.as_slice(), [mode, _, _] if mode == "gpu" || mode == "late-gpu"),
        "expected cpu OUT or gpu OUT MODEL"
    );
    let mode = &args[0];
    let out = PathBuf::from(&args[1]);
    let k = Kwg::from_bytes(&fs::read(std::env::var("CRAB_KWG")?)?).map_err(anyhow::Error::msg)?;
    let l = Klv::from_bytes(&fs::read(std::env::var("CRAB_KLV")?)?).map_err(anyhow::Error::msg)?;
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(if mode != "gpu" && mode != "late-gpu" {
            10
        } else {
            4
        })
        .build()?;
    let device = if mode == "gpu" || mode == "late-gpu" {
        let m = LeafCritic::load(std::path::Path::new(&args[2]), Precision::F16)
            .map_err(anyhow::Error::msg)?;
        let mut d = LeafSlots::new(m, 128).map_err(anyhow::Error::msg)?;
        d.use_fixed_shape();
        Some(d)
    } else {
        None
    };
    let stops = std::env::var_os("CRAB_SCORER_STOP_FILE").map(PathBuf::from);
    let evaluations = std::cell::Cell::new(0usize);
    let score = |rows: &[LeafCriticInput]| -> std::result::Result<Vec<f32>, String> {
        evaluations.set(evaluations.get() + rows.len());
        let mut a = vec![];
        for c in rows.chunks(128) {
            if stops.as_ref().is_some_and(|p| p.exists()) {
                return Err("stop requested".into());
            }
            a.extend(
                device
                    .as_ref()
                    .unwrap()
                    .predict_distributions(c)?
                    .iter()
                    .map(|p| p.mp),
            );
        }
        Ok(a)
    };
    let path = out.join(format!("{mode}.jsonl"));
    let mut file = fs::OpenOptions::new()
        .create_new(true)
        .write(true)
        .open(path)?;
    let limit = if mode == "exact40" { 40 } else { usize::MAX };
    for line in BufReader::new(fs::File::open(out.join("sample.jsonl"))?).lines().take(limit) {
        let r: Root = serde_json::from_str(&line?)?;
        let mut game = Referee::with_opening_scores(r.seed, [0, 0]);
        let mut ex = [0; 2];
        for a in &r.prefix {
            let who = game.observation(seat(0)).public.turn;
            ex[who] += u16::from(matches!(a.mv(), Action::Exchange(_)));
            play(&k, &mut game, a.mv(), a.e.score)?;
        }
        let who = game.observation(seat(0)).public.turn;
        let obs = game.observation(seat(who));
        ensure!(obs.bag_size == r.bag);
        let v = View::of(&obs);
        let arms = r
            .arms
            .iter()
            .map(|a| Candidate {
                action: a.mv(),
                score: a.e.score,
                prior: 0.,
                samples: 0,
                mean: 0.,
            })
            .collect::<Vec<_>>();
        ensure!(arms.len() == 4 && r.rows.len() == 4 && r.prefix.len() == r.ply);
        let known = r.rows[0].kept[1];
        ensure!(r.rows.iter().all(|row| row.kept[1] == known));
        let seed = r.seed.rotate_left(21) ^ r.ply as u64 ^ 2026120701;
        let mut data = serde_json::json!({"seed":r.seed,"ply":r.ply,"bag":r.bag});
        if mode == "exact40" {
            ensure!((8..=14).contains(&r.bag));
            let start = late_target::cpu_seconds();
            let values = teacher::greedy_exact_worlds(&k, &l, &v, &arms, known, seed, 64, &pool)
                .map_err(anyhow::Error::msg)?;
            let mut sums = [0.; 4];
            let mut counts = [0usize; 4];
            for (i, p) in values.iter().enumerate() {
                if let Some(p) = p {
                    sums[i % 4] += p;
                    counts[i % 4] += 1;
                }
            }
            data["exact"] = serde_json::json!({"values":sums.iter().zip(counts).map(|(s,n)|s/n as f64).collect::<Vec<_>>(),
                "worlds":64,"completed":counts,"cpu":late_target::cpu_seconds()-start,"evaluations":0});
        } else if mode == "cpu" {
            let start = late_target::cpu_seconds();
            let deals = Deals::new(&k, &v);
            let tiles: Vec<u8> = (0..27)
                .flat_map(|i| std::iter::repeat_n(i as u8, (v.unseen[i] - known[i]) as usize))
                .collect();
            let scores = pool.install(|| {
                (0..256u64)
                    .into_par_iter()
                    .map(|w| -> Result<[f64; 4]> {
                        let mut rng = StdRng::seed_from_u64(
                            seed ^ 0xcc753a51 ^ w.wrapping_mul(0x9e3779b97f4a7c15),
                        );
                        let mut rack = known;
                        for &t in tiles.choose_multiple(
                            &mut rng,
                            v.opponent_rack_size - known.iter().map(|&n| n as usize).sum::<usize>(),
                        ) {
                            rack[t as usize] += 1;
                        }
                        let deal = deals.with_responder(rack, rng.r#gen());
                        let fork = deals.fork(&deal);
                        let mut s = [0.; 4];
                        for (i, a) in arms.iter().enumerate() {
                            s[i] = mp(fork
                                .play(a)
                                .settle(&l, Policy::Searched, 8, 2000)
                                .map_err(anyhow::Error::msg)?
                                .spread);
                        }
                        Ok(s)
                    })
                    .collect::<Result<Vec<_>>>()
            })?;
            data["cpu"] = serde_json::json!(late_target::cpu_seconds() - start);
            data["reference_draws"] = serde_json::json!(
                (0..4).map(|i| scores.iter().filter(|s| s[i] == 0.5).count()).collect::<Vec<_>>()
            );
            data["reference"] = serde_json::json!(
                (0..4)
                    .map(|i| scores.iter().map(|s| s[i]).sum::<f64>() / 256.)
                    .collect::<Vec<_>>()
            );
        } else {
            let start = late_target::cpu_seconds();
            let raw = r
                .rows
                .iter()
                .map(|row| draw_returns::pack(row, false, &k, &l).map(|p| p.0))
                .collect::<Result<Vec<_>>>()?;
            data["d0"] = serde_json::json!(score(&raw).map_err(anyhow::Error::msg)?);
            if mode == "late-gpu" {
                data["raw_cpu"] = serde_json::json!(late_target::cpu_seconds() - start);
                late_target::price(
                    &k,
                    &l,
                    &v,
                    &arms,
                    known,
                    seed,
                    [ex[who], ex[1 - who]],
                    &pool,
                    &score,
                    &evaluations,
                    &mut data,
                )?;
                writeln!(file, "{data}")?;
                file.flush()?;
                continue;
            }
            for (name, h) in [("d2", Horizon::Two), ("d4", Horizon::FourFromBag(0))] {
                let set = ReplySearch::new(4, "every")
                    .and_then(|s| s.with_later_k(Some(2)))
                    .map_err(anyhow::Error::msg)?;
                let before = evaluations.get();
                let ret = teacher::reply_worlds(
                    &k,
                    &l,
                    &v,
                    &arms,
                    known,
                    seed,
                    64,
                    h,
                    [ex[who], ex[1 - who]],
                    set,
                    &pool,
                    Instant::now() + Duration::from_secs(3600),
                    LeafCriticInput::from_leaf,
                    &score,
                    |p| f64::from(*p),
                )
                .map_err(anyhow::Error::msg)?;
                let mut s = [0.; 4];
                for (i, val) in ret.into_iter().enumerate() {
                    s[i % 4] += match val {
                        teacher::Return::Settled(n) => mp(n),
                        teacher::Return::Leaf {
                            input,
                            last_is_root,
                        } => {
                            if last_is_root {
                                f64::from(input)
                            } else {
                                1. - f64::from(input)
                            }
                        }
                    } / 64.;
                }
                data[name] = serde_json::json!(s);
                if name == "d2" {
                    let budget = evaluations.get() - before;
                    ensure!(budget > 0, "two-ply arm used no evaluations");
                    let mut n = 64.max(budget.div_ceil(4));
                    let returns = loop {
                        let outcomes = teacher::worlds(
                            &k,
                            &l,
                            &v,
                            &arms,
                            known,
                            seed,
                            n,
                            Horizon::Two,
                            [ex[who], ex[1 - who]],
                            &pool,
                            LeafCriticInput::from_leaf,
                        )
                        .map_err(anyhow::Error::msg)?;
                        let leaves = outcomes
                            .iter()
                            .filter(|o| matches!(o, teacher::Return::Leaf { .. }))
                            .count();
                        if leaves >= budget {
                            break outcomes;
                        }
                        ensure!(leaves > 0, "no greedy leaves for matched pricing");
                        n += (budget - leaves).div_ceil(4).max(16);
                    };
                    let mut inputs = Vec::new();
                    let mut outcomes = Vec::new();
                    let mut used = 0;
                    for outcome in returns {
                        let result = match outcome {
                            teacher::Return::Settled(s) => Ok(mp(s)),
                            teacher::Return::Leaf {
                                input,
                                last_is_root,
                            } => {
                                let index = inputs.len();
                                inputs.push(input);
                                used += 1;
                                Err((index, last_is_root))
                            }
                        };
                        outcomes.push(result);
                        if used >= budget && outcomes.len() >= 64 * 4 {
                            break;
                        }
                    }
                    let scores = score(&inputs).map_err(anyhow::Error::msg)?;
                    let mut sums = [0.; 4];
                    let mut counts = [0usize; 4];
                    let mut charged = 0;
                    for (i, outcome) in outcomes.into_iter().enumerate() {
                        let value = match outcome {
                            Ok(value) => value,
                            Err((index, root)) => {
                                charged += 1;
                                let v = f64::from(scores[index]);
                                if root { v } else { 1. - v }
                            }
                        };
                        sums[i % 4] += value;
                        counts[i % 4] += 1;
                        let means =
                            || std::array::from_fn::<_, 4, _>(|j| sums[j] / counts[j] as f64);
                        if i + 1 == 64 * 4 {
                            data["greedy_common"] = serde_json::json!(means());
                        }
                        if charged == budget && data.get("greedy_equal").is_none() {
                            ensure!(counts.iter().all(|n| *n > 0));
                            data["greedy_equal"] = serde_json::json!(means());
                            data["greedy_equal_samples"] = serde_json::json!(counts);
                        }
                    }
                    data["d2_evaluations"] = serde_json::json!(budget);
                }
            }
        }
        writeln!(file, "{data}")?;
        file.flush()?;
    }
    Ok(())
}
