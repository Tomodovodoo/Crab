//! Train interchangeable board trunks on the replicated reply-score gap and
//! price them at equal wall-clock against the PR 74 admission encoder.
#[path = "spatial_fit/engine.rs"]
mod engine;
#[path = "spatial_fit/move_reply_panel.rs"]
mod move_reply_panel;
#[path = "spatial_fit/move_distill.rs"]
mod move_distill;
#[path = "spatial_fit/response_control.rs"]
mod response_control;
#[path = "spatial_fit/response_search.rs"]
mod response_search;
#[path = "spatial_fit/response.rs"]
mod response;
#[path = "spatial_fit/policy.rs"]
mod policy;
#[path = "spatial_fit/distribution.rs"]
mod distribution;
#[path = "spatial_fit/backup.rs"]
mod backup;
#[path = "spatial_fit/contest_grade.rs"]
mod contest_grade;
use anyhow::{Context, Result, ensure};
use crab_arena::{
    cf_shard::Key,
    factual,
    searched_root::{self, Group},
};
use crab_core::{
    movegen::{Action, Kwg, generate},
    player::View,
};
use crab_inference::{
    searched_reply::{
        Query,
        admission::{Admission, Pair},
    },
    spatial::{Dataset, Head, Net, Precision, Root, Spec, roofline},
};
use rand::{SeedableRng, rngs::StdRng, seq::SliceRandom};
use serde::Deserialize;
use serde_json::json;
use std::{
    collections::BTreeMap,
    fs,
    io::{BufRead, BufReader, Write},
    path::Path,
    time::Instant,
};

#[derive(Deserialize)]
struct Labels {
    schema: String,
    split: String,
    source: String,
    graph: String,
    worlds: usize,
    rows: Vec<([u8; 32], [i32; 2])>,
}
/// One split of the authenticated roots with its replicated targets.
struct Frame {
    views: Vec<View>,
    bag: Vec<usize>,
    before: Vec<Query>,
    after: Vec<[Query; 2]>,
    actions: Vec<[Action; 2]>,
    gap: Vec<f32>,
    /// Variance of the 64-deal mean, estimated from its two interleaved halves.
    noise: f64,
    seed: Vec<u64>,
    equity: Vec<[f32; 2]>,
    mp: Vec<[f64; 2]>,
}
fn action(k: &Key) -> Action {
    match k {
        Key::Place(s) => Action::Place(*s),
        Key::Exchange(r) => Action::Exchange(*r),
        Key::Pass => Action::Pass,
    }
}
fn view(g: &Group) -> Result<View> {
    let board = g.before.as_slice().try_into()?;
    let mut unseen = [0; 27];
    for tile in crab_inference::fixture::unseen(&board, &g.rack) {
        unseen[tile as usize] += 1;
    }
    Ok(View {
        board,
        rack: g.rack,
        unseen,
        opponent_rack_size: usize::from(g.opponent_count),
        scores: g.scores.map(i32::from),
        scoreless: g.scoreless,
        last: None,
    })
}
/// The mover's public view after a candidate, before any refill.
fn after_view(g: &Group, sibling: usize) -> Result<View> {
    let mut v = view(g)?;
    let s = &g.siblings[sibling];
    v.board = s.board.as_slice().try_into()?;
    match &s.action {
        Key::Place(slots) => {
            for &slot in slots.iter().take_while(|&&s| s != 0) {
                let tile = if slot & 32 != 0 { 26 } else { usize::from(slot & 31) };
                v.rack[tile] = v.rack[tile].checked_sub(1).context("placed tile")?;
            }
        }
        Key::Exchange(tiles) => {
            for (held, gone) in v.rack.iter_mut().zip(tiles) {
                *held = held.checked_sub(*gone).context("exchanged tile")?;
            }
        }
        Key::Pass => {}
    }
    v.scores[0] += s.score;
    Ok(v)
}
/// Rows and columns exchange. Scrabble's rules and premiums are symmetric under it.
fn transposed(mut v: View) -> View {
    let board = v.board;
    for q in 0..225 {
        v.board[q % 15 * 15 + q / 15] = board[q];
    }
    v
}
fn transposed_action(a: Action) -> Action {
    let Action::Place(mut slots) = a else { return a };
    for slot in slots.iter_mut().filter(|s| **s != 0) {
        let q = (*slot >> 6) - 1;
        *slot = ((q % 15 * 15 + q / 15 + 1) << 6) | (*slot & 63);
    }
    Action::Place(slots)
}
/// With `transpose`, every root is followed by its mirrored twin.
fn load(
    dir: &Path,
    sidecar: &Path,
    lex: &Kwg,
    split: &str,
    afterboards: bool,
    transpose: bool,
) -> Result<Frame> {
    let labels: Labels = serde_json::from_reader(BufReader::new(fs::File::open(sidecar)?))?;
    ensure!(
        labels.schema == "root-reply-score-v1"
            && labels.source == factual::digest(&dir.join("release.json"))?
            && labels.graph == factual::GRAPH
            && labels.split == split
            && labels.worlds == 64
    );
    let mut f = Frame {
        views: vec![],
        bag: vec![],
        before: vec![],
        after: vec![],
        actions: vec![],
        gap: vec![],
        noise: 0.,
        seed: vec![],
        equity: vec![],
        mp: vec![],
    };
    let (mut rows, mut noise) = (0usize, 0f64);
    let plan = searched_root::read(dir, |g| {
        let (id, sums) = labels.rows.get(rows).context("missing target")?;
        ensure!(id == &g.identity);
        let gap = (sums[0] + sums[1]) as f32 / 64.;
        noise += f64::from(sums[0] - sums[1]).powi(2) / (64. * 64.);
        rows += 1;
        let actions = g.siblings.each_ref().map(|s| action(&s.action));
        let mp = g.siblings.each_ref().map(|s| {
            s.settled_spreads
                .iter()
                .map(|x| f64::from(x.signum() + 1) * 0.5)
                .sum::<f64>()
                / s.settled_spreads.len() as f64
        });
        for mirror in [false, true] {
            if mirror && !transpose {
                break;
            }
            let turn = |v: View| if mirror { transposed(v) } else { v };
            let v = turn(view(&g)?);
            f.before.push(Query::new(lex, &v));
            if afterboards {
                f.after.push([
                    Query::new(lex, &turn(after_view(&g, 0)?)),
                    Query::new(lex, &turn(after_view(&g, 1)?)),
                ]);
            }
            f.views.push(v);
            f.bag.push(usize::from(g.bag));
            f.actions.push(if mirror { actions.map(transposed_action) } else { actions });
            f.gap.push(gap);
            f.seed.push(g.seed);
            f.equity.push(g.siblings.each_ref().map(|s| s.static_equity));
            f.mp.push(mp);
        }
        Ok(())
    })?;
    ensure!(plan["split"] == split && labels.rows.len() == rows);
    f.noise = noise / rows as f64;
    Ok(f)
}

enum Learner {
    Net { net: Net, sets: [Dataset; 2] },
    Old { model: Admission, sets: [Vec<Pair>; 2] },
}
fn text<T>(r: std::result::Result<T, String>) -> Result<T> {
    r.map_err(anyhow::Error::msg)
}
impl Learner {
    fn new(arm: &str, frames: [&Frame; 2], seed: u64, precision: Precision) -> Result<Self> {
        if arm == "incumbent" {
            let sets = frames.map(|f| {
                (0..f.gap.len())
                    .map(|i| Pair {
                        board: f.before[i].clone(),
                        actions: f.actions[i],
                        gap: f.gap[i],
                    })
                    .collect()
            });
            return Ok(Self::Old {
                model: text(Admission::new(seed))?,
                sets,
            });
        }
        let spec = text(Spec::parse(arm))?;
        let net = text(Net::new(&spec, seed, precision))?;
        let upload = |f: &Frame| {
            let roots: Vec<_> = (0..f.gap.len())
                .map(|i| Root {
                    boards: if spec.head == Head::Boards {
                        &f.after[i][..]
                    } else {
                        std::slice::from_ref(&f.before[i])
                    },
                    actions: f.actions[i],
                    gap: f.gap[i],
                })
                .collect();
            text(net.upload(&roots))
        };
        let sets = [upload(frames[0])?, upload(frames[1])?];
        Ok(Self::Net { net, sets })
    }
    fn train(&mut self, order: &[i32], lr: f32) -> Result<()> {
        match self {
            Self::Net { net, sets } => text(net.train(&sets[0], order, lr)),
            Self::Old { model, sets } => {
                let batch: Vec<_> = order.iter().map(|&i| &sets[0][i as usize]).collect();
                text(model.batch(&batch, Some(lr))).map(|_| ())
            }
        }
    }
    fn predict(&mut self, set: usize, order: &[i32], batch: usize) -> Result<Vec<f32>> {
        let mut out = Vec::with_capacity(order.len());
        for chunk in order.chunks(batch) {
            out.extend(match self {
                Self::Net { net, sets } => text(net.predict(&sets[set], chunk))?,
                Self::Old { model, sets } => {
                    let batch: Vec<_> = chunk.iter().map(|&i| &sets[set][i as usize]).collect();
                    text(model.batch(&batch, None))?
                }
            });
        }
        Ok(out)
    }
    fn sync(&self) -> Result<()> {
        match self {
            Self::Net { net, .. } => text(net.synchronize()),
            Self::Old { model, .. } => text(model.synchronize()),
        }
    }
    /// Exchange trained and averaged weights. The incumbent keeps no average.
    fn average(&mut self) -> bool {
        match self {
            Self::Net { net, .. } => {
                net.swap_average().expect("refresh averaged weights");
                true
            }
            Self::Old { .. } => false,
        }
    }
    fn dangers(&self, query: &Query, actions: &[Action]) -> Result<Vec<f32>> {
        match self {
            Self::Net { net, .. } => text(net.dangers(query, actions)),
            Self::Old { model, .. } => text(model.dangers(query, actions)),
        }
    }
    fn save(&self, path: &Path) -> Result<()> {
        match self {
            Self::Net { net, .. } => text(net.save(path)),
            Self::Old { model, .. } => text(model.save(path)),
        }
    }
}

/// Error against the 64-deal target, then the sibling grade on searched settlements.
fn metrics(f: &Frame, order: &[i32], pred: &[f32]) -> serde_json::Value {
    let mut sse = 0.;
    let (mut signed, mut sign_hits) = (0usize, 0usize);
    let (mut decisive, mut hits, mut classical_hits, mut changed) = (0usize, 0usize, 0usize, 0usize);
    let mut total = 0.;
    let mut clusters = BTreeMap::<u64, (usize, f64)>::new();
    for (&i, &p) in order.iter().zip(pred) {
        let i = i as usize;
        sse += f64::from(f.gap[i] - p).powi(2);
        if f.gap[i].abs() >= 1. {
            signed += 1;
            sign_hits += usize::from((p > 0.) == (f.gap[i] > 0.));
        }
        let [a, b] = f.equity[i];
        let tie = f.actions[i][1] < f.actions[i][0];
        let pick = |margin: f32| usize::from(margin > 0. || (margin == 0. && tie));
        let (classical, model) = (pick(b - a), pick(b - a + p));
        changed += usize::from(classical != model);
        let mp = f.mp[i];
        if mp[0] != mp[1] {
            decisive += 1;
            hits += usize::from(mp[model] > mp[1 - model]);
            classical_hits += usize::from(mp[classical] > mp[1 - classical]);
        }
        let delta = mp[model] - mp[classical];
        total += delta;
        let entry = clusters.entry(f.seed[i]).or_default();
        entry.0 += 1;
        entry.1 += delta;
    }
    let n = order.len() as f64;
    let mean = total / n;
    let k = clusters.len() as f64;
    let se = (k / (k - 1.)
        * clusters
            .values()
            .map(|&(m, s)| (s - m as f64 * mean).powi(2))
            .sum::<f64>())
    .sqrt()
        / n;
    json!({"roots":order.len(),"gap_mse":sse/n,"sign_accuracy":sign_hits as f64/signed.max(1) as f64,
        "decisive":decisive,"correct":hits,"static_correct":classical_hits,"changed":changed,
        "settled_delta_pp":100.*mean,"seed_cluster_se_pp":100.*se})
}

#[path = "shared/gpu_samples.rs"]
mod gpu_samples;
use gpu_samples::{Sampler, unix_ms};

struct Config {
    seconds: f64,
    batch: usize,
    lr: f32,
    cosine: bool,
    precision: Precision,
    sealed: bool,
    seed: u64,
    decay: f32,
    ema: f32,
    latency: bool,
    transpose: bool,
}
/// The wall budget and the best score validated inside it. Wall time runs from the
/// first training step and includes every validation.
struct Selector {
    budget: f64,
    best: f64,
}
impl Selector {
    /// Whether another epoch may start once the last one was validated at `wall`.
    fn open(&self, wall: f64) -> bool {
        wall < self.budget
    }
    fn within(&self, validated_wall: f64) -> bool {
        validated_wall <= self.budget
    }
    /// `Some(use_average)` when the epoch validated at `validated_wall` becomes the
    /// saved checkpoint. A late or weaker epoch leaves the previous checkpoint in place.
    fn offer(&mut self, validated_wall: f64, raw: f64, averaged: Option<f64>) -> Option<bool> {
        let use_average = averaged.is_some_and(|a| a < raw);
        let score = if use_average { averaged.unwrap() } else { raw };
        (self.within(validated_wall) && score < self.best).then(|| {
            self.best = score;
            use_average
        })
    }
}
/// A seed-disjoint twentieth of the training roots, used only for selection.
fn held_out(seed: u64) -> bool {
    (seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) >> 40) % 20 == 0
}
fn median(mut v: Vec<f64>) -> f64 {
    v.sort_by(f64::total_cmp);
    v[v.len() / 2]
}
/// Live root admission on real legal fields, then fixed-batch root throughput.
fn latency(l: &mut Learner, lex: &Kwg, dev: &Frame) -> Result<serde_json::Value> {
    let mut live = Vec::new();
    let mut encode = Vec::new();
    let mut fields = Vec::new();
    // An afterboard readout scores two boards per root and has no live move field.
    let boards = matches!(&*l, Learner::Net { net, .. } if net.spec().head == Head::Boards);
    let picks: Vec<usize> = if boards { vec![] } else { (0..dev.gap.len()).step_by(8).collect() };
    for i in picks {
        let v = &dev.views[i];
        let legal: Vec<Action> = generate(lex, &v.board, &[v.rack], dev.bag[i])
            .into_iter()
            .map(|p| p.action)
            .collect();
        let start = Instant::now();
        let query = Query::new(lex, v);
        encode.push(start.elapsed().as_secs_f64() * 1e3);
        let start = Instant::now();
        let out = l.dangers(&query, &legal)?;
        live.push(start.elapsed().as_secs_f64() * 1e3);
        ensure!(out.len() == legal.len() && out.iter().all(|d| d.is_finite()));
        fields.push(legal.len() as f64);
    }
    let mut batches = Vec::new();
    for b in [1usize, 16, 32, 64, 256] {
        let order: Vec<i32> = (0..b as i32).collect();
        l.predict(1, &order, b)?;
        l.sync()?;
        let repeats = (2048 / b).clamp(8, 256);
        let start = Instant::now();
        for _ in 0..repeats {
            l.predict(1, &order, b)?;
        }
        l.sync()?;
        let ms = start.elapsed().as_secs_f64() * 1e3 / repeats as f64;
        batches.push(json!({"roots":b,"ms":ms,"roots_per_s":b as f64*1e3/ms}));
    }
    if boards {
        return Ok(json!({"boards_per_root":2,"batches":batches}));
    }
    live.sort_by(f64::total_cmp);
    Ok(json!({"live_roots":live.len(),"median_legal_moves":median(fields),
        "median_query_encode_ms":median(encode),"median_score_ms":live[live.len() / 2],
        "p95_score_ms":live[live.len() * 95 / 100],"batches":batches}))
}

fn fit(arm: &str, cfg: &Config, lex: &Kwg, train: &Frame, dev: &Frame, out: &Path) -> Result<()> {
    let name: String = arm
        .chars()
        .map(|c| if c.is_ascii_alphanumeric() { c } else { '_' })
        .collect();
    let mut log = fs::File::create_new(out.join(format!("{name}.jsonl")))?;
    let mut emit = |v: serde_json::Value| -> Result<()> {
        println!("{v}");
        writeln!(log, "{v}")?;
        Ok(())
    };
    let mut l = Learner::new(arm, [train, dev], cfg.seed, cfg.precision)?;
    if let Learner::Net { net, .. } = &mut l {
        net.weight_decay = cfg.decay;
        net.ema = cfg.ema;
        let (dense, mix) = net.spec().flops();
        emit(json!({"arm":arm,"parameters":net.spec().parameters(),"dense_mflop_per_board":dense/1e6,
            "mixing_mflop_per_board":mix/1e6,"precision":format!("{:?}",cfg.precision)}))?;
    }
    let all: Vec<i32> = (0..train.gap.len() as i32).collect();
    let (val, mut order): (Vec<i32>, Vec<i32>) = if cfg.sealed {
        (vec![], all)
    } else {
        all.into_iter().partition(|&i| held_out(train.seed[i as usize]))
    };
    let dev_order: Vec<i32> = (0..dev.gap.len() as i32).collect();
    let seeds = |f: &Frame, roots: &[i32]| -> std::collections::BTreeSet<u64> {
        roots.iter().map(|&i| f.seed[i as usize]).collect()
    };
    let (fit_seeds, val_seeds, dev_seeds) =
        (seeds(train, &order), seeds(train, &val), seeds(dev, &dev_order));
    emit(json!({"arm":arm,"train":order.len(),"validation":val.len(),"dev":dev.gap.len(),
        "train_seeds":fit_seeds.len(),"validation_seeds":val_seeds.len(),"dev_seeds":dev_seeds.len(),
        "seeds_shared_train_validation":fit_seeds.intersection(&val_seeds).count(),
        "seeds_shared_train_dev":fit_seeds.intersection(&dev_seeds).count(),
        "seeds_shared_validation_dev":val_seeds.intersection(&dev_seeds).count(),
        "batch":cfg.batch,"lr":cfg.lr,"cosine":cfg.cosine,"seconds":cfg.seconds,"sealed":cfg.sealed,
        "seed":cfg.seed,"weight_decay":cfg.decay,"ema":cfg.ema,"transpose":cfg.transpose,
        "dev_label_noise_mse":dev.noise,"train_label_noise_mse":train.noise}))?;
    // Metrics, then the dev and validation predictions they were computed from.
    let evaluate = |l: &mut Learner| -> Result<(serde_json::Value, [Vec<f32>; 2])> {
        let on_dev = l.predict(1, &dev_order, cfg.batch)?;
        let mut out = json!({"dev":metrics(dev, &dev_order, &on_dev)});
        let mut on_val = Vec::new();
        if !val.is_empty() {
            on_val = l.predict(0, &val, cfg.batch)?;
            out["validation"] = metrics(train, &val, &on_val);
        }
        Ok((out, [on_dev, on_val]))
    };
    let sampler = Sampler::start(&out.join(format!("{name}-gpu.csv")))?;
    let mut rng = StdRng::seed_from_u64(cfg.seed);
    let (mut row, _) = evaluate(&mut l)?;
    row["arm"] = json!(arm);
    row["epoch"] = json!(0);
    emit(row)?;
    let mut windows = Vec::new();
    let (mut elapsed, mut steps, mut epoch) = (0f64, 0usize, 0usize);
    let mut selector = Selector {
        budget: cfg.seconds,
        best: f64::INFINITY,
    };
    let wall = Instant::now();
    // No epoch starts after the deadline has passed. The check reads the clock, so
    // time spent saving and logging the previous epoch counts.
    while selector.open(wall.elapsed().as_secs_f64()) {
        epoch += 1;
        order.shuffle(&mut rng);
        let (start, start_ms) = (Instant::now(), unix_ms());
        let mut lr = cfg.lr;
        for chunk in order.chunks(cfg.batch) {
            steps += 1;
            let progress = (wall.elapsed().as_secs_f64() / cfg.seconds).min(1.);
            lr = cfg.lr * (steps as f32 / 50.).min(1.);
            if cfg.cosine {
                lr *= 0.05 + 0.95 * 0.5 * (1. + (std::f64::consts::PI * progress).cos()) as f32;
            }
            l.train(chunk, lr)?;
        }
        l.sync()?;
        let seconds = start.elapsed().as_secs_f64();
        let end_ms = unix_ms();
        elapsed += seconds;
        let trained_wall = wall.elapsed().as_secs_f64();
        let (mut row, mut predictions) = evaluate(&mut l)?;
        let mut averaged_predictions = None;
        if l.average() {
            let (metrics, predictions) = evaluate(&mut l)?;
            row["average"] = metrics;
            averaged_predictions = Some(predictions);
            l.average();
        }
        // Every prediction above has been read back from the device.
        let validated_wall = wall.elapsed().as_secs_f64();
        windows.push((epoch, start_ms, end_ms));
        let select = |r: &serde_json::Value| {
            r[if cfg.sealed { "dev" } else { "validation" }]["gap_mse"].as_f64().unwrap()
        };
        let (raw, averaged) = (select(&row), row.get("average").map(select));
        // An epoch validated after the budget is reported but never selected or saved.
        row["train_end_wall_s"] = json!(trained_wall);
        row["validated_wall_s"] = json!(validated_wall);
        row["within_budget"] = json!(selector.within(validated_wall));
        if let Some(use_average) = selector.offer(validated_wall, raw, averaged) {
            if use_average {
                l.average();
            }
            l.save(&out.join(format!("{name}.best")))?;
            if use_average {
                l.average();
                predictions = averaged_predictions.take().unwrap();
            }
            // Per-root predictions of the selected checkpoint, for paired comparisons.
            fs::write(
                out.join(format!("{name}.predictions.json")),
                serde_json::to_vec(&json!({"arm":arm,"epoch":epoch,"dev":predictions[0],
                    "validation_roots":val,"validation":predictions[1]}))?,
            )?;
            row["saved"] = json!(if use_average { "average" } else { "raw" });
        }
        for (k, v) in [
            ("arm", json!(arm)),
            ("epoch", json!(epoch)),
            ("steps", json!(steps)),
            ("epoch_s", json!(seconds)),
            ("train_s", json!(elapsed)),
            ("train_start_unix_ms", json!(start_ms as u64)),
            ("train_end_unix_ms", json!(end_ms as u64)),
            ("examples_per_s", json!(order.len() as f64 / seconds)),
            ("lr", json!(lr)),
        ] {
            row[k] = v;
        }
        emit(row)?;
    }
    // The sampler lags the device by up to one period, so read it once training is over.
    std::thread::sleep(std::time::Duration::from_millis(450));
    let (mut total, mut count, mut peak) = (0., 0usize, 0f64);
    let mut epochs = Vec::new();
    for (epoch, start, end) in windows {
        let (util, memory, samples) = sampler.window(start, end + 200);
        total += util.unwrap_or(0.) * samples as f64;
        count += samples;
        peak = peak.max(memory);
        epochs.push(json!({"epoch":epoch,"gpu_util_pct":util,"gpu_samples":samples}));
    }
    emit(json!({"arm":arm,"training_gpu_util_pct":(count > 0).then(|| total / count as f64),
        "training_gpu_samples":count,"gpu_memory_peak_mib":peak,"epoch_utilization":epochs}))?;
    drop(sampler);
    if cfg.latency {
        let mut row = latency(&mut l, lex, dev)?;
        row["arm"] = json!(arm);
        emit(row)?;
    }
    Ok(())
}

fn audit(lex: &Kwg, dir: &Path, sidecar: &Path, specs: &[String]) -> Result<()> {
    let dev = load(dir, sidecar, lex, "dev", true, false)?;
    let pick: Vec<usize> = (0..dev.gap.len())
        .filter(|&i| dev.gap[i].abs() > 1. && dev.actions[i].iter().all(|a| matches!(a, Action::Place(_))))
        .take(2)
        .collect();
    ensure!(pick.len() == 2);
    for text_spec in specs {
        let spec = text(Spec::parse(text_spec))?;
        let roots: Vec<_> = pick
            .iter()
            .map(|&i| Root {
                boards: if spec.head == Head::Boards {
                    &dev.after[i][..]
                } else {
                    std::slice::from_ref(&dev.before[i])
                },
                actions: dev.actions[i],
                gap: dev.gap[i],
            })
            .collect();
        for (precision, tolerance) in [(Precision::F32, 2e-3), (Precision::Tf32, 0.05), (Precision::F16, 0.08)] {
            let start = Instant::now();
            let mut net = text(Net::new(&spec, 869231, precision))?;
            let report = text(net.audit(&roots, tolerance))
                .with_context(|| format!("{text_spec} {precision:?}"))?;
            println!(
                "{}",
                json!({"spec":text_spec,"precision":format!("{precision:?}"),"tolerance":tolerance,
                    "tensors":report.tensors,"probes":report.probes,"forward_max_abs_points":report.forward,
                    "worst_error_over_tolerance":report.worst,"seconds":start.elapsed().as_secs_f64()})
            );
            if spec.square {
                // The external-readout path with a per-board stem offset.
                let queries: Vec<Query> = pick.iter().map(|&i| dev.before[i].clone()).collect();
                let report = text(net.audit_stem_offset(&queries, tolerance))
                    .with_context(|| format!("{text_spec} {precision:?} stem offset"))?;
                println!(
                    "{}",
                    json!({"spec":text_spec,"precision":format!("{precision:?}"),"audit":"stem offset",
                        "tolerance":tolerance,"probes":report.probes,"forward_max_abs_channel":report.forward,
                        "worst_error_over_tolerance":report.worst,"zero_offset":"exact","board_isolation":"exact"})
                );
            }
        }
    }
    Ok(())
}

/// Per-operation device time for training steps at one batch size.
fn profile(lex: &Kwg, dir: &Path, sidecar: &Path, batch: usize, precision: Precision, specs: &[String]) -> Result<()> {
    let dev = load(dir, sidecar, lex, "dev", specs.iter().any(|s| s.ends_with("boards")), false)?;
    for arm in specs {
        let mut l = Learner::new(arm, [&dev, &dev], 1, precision)?;
        let order: Vec<i32> = (0..batch as i32).collect();
        let Learner::Net { net, sets } = &mut l else {
            anyhow::bail!("profile needs a trunk specification")
        };
        for _ in 0..3 {
            text(net.train(&sets[0], &order, 1e-5))?;
        }
        text(net.synchronize())?;
        let start = Instant::now();
        for _ in 0..10 {
            text(net.train(&sets[0], &order, 1e-5))?;
        }
        text(net.synchronize())?;
        let free = start.elapsed().as_secs_f64() / 10.;
        net.profile(true);
        for _ in 0..5 {
            text(net.train(&sets[0], &order, 1e-5))?;
        }
        let mut table = net.profile(false);
        table.sort_by(|a, b| b.1.total_cmp(&a.1));
        let total: f64 = table.iter().map(|r| r.1).sum();
        println!(
            "{}",
            json!({"arm":arm,"batch":batch,"precision":format!("{precision:?}"),"train_step_ms":free*1e3,
                "profiled_step_ms":total/5.*1e3,
                "operations":table.iter().map(|(k,t,n)|json!({"op":k,"ms_per_step":t/5.*1e3,"calls_per_step":*n as f64/5.})).collect::<Vec<_>>()})
        );
    }
    Ok(())
}

fn measure() -> Result<()> {
    let [queued, waited] = text(roofline::launch_overhead(2000))?;
    println!(
        "{}",
        json!({"measure":"kernel launch","queued_us":queued*1e6,"synchronized_us":waited*1e6})
    );
    for p in [Precision::F32, Precision::Tf32, Precision::F16] {
        let name = format!("{p:?}");
        let bench = text(roofline::Bench::new(p))?;
        text(bench.warm())?;
        if p == Precision::F32 {
            for n in [1usize << 16, 1 << 20, 1 << 24, 1 << 26] {
                let rate = text(bench.bandwidth(n, 0.2))?;
                println!("{}", json!({"measure":"copy","floats":n,"gb_per_s":rate/1e9}));
            }
            // A small product after the card has idled, as in live play between turns.
            for gap in [0u64, 2, 10, 50, 200, 1000] {
                let seconds = text(bench.wake(std::time::Duration::from_millis(gap), 15))?;
                println!("{}", json!({"measure":"wake","idle_ms":gap,"product_us":seconds*1e6}));
            }
            text(bench.warm())?;
        }
        // Token projections at 225 squares per board.
        for boards in [1usize, 16, 32, 64, 256] {
            let shapes = [
                (128usize, 128usize),
                (128, 512),
                (256, 256),
                (256, 1024),
                (512, 512),
                (1152, 128),
                (216, 128),
            ];
            for (inner, cols) in shapes {
                let rows = boards * 225;
                let seconds = text(bench.gemm(rows, inner, cols, 0.2))?;
                let flops = 2. * (rows * inner * cols) as f64;
                println!(
                    "{}",
                    json!({"measure":"gemm","precision":name,"boards":boards,"rows":rows,
                        "inner":inner,"cols":cols,"us":seconds*1e6,"tflops":flops/seconds/1e12})
                );
            }
        }
        if p == Precision::Tf32 {
            continue;
        }
        for boards in [1usize, 16, 32, 64, 256] {
            for heads in [4usize, 8] {
                let count = boards * heads;
                let [products, softmax] = text(bench.attention(count, 0.2))?;
                let flops = 4. * count as f64 * 225. * 225. * 32.;
                println!(
                    "{}",
                    json!({"measure":"full attention","precision":name,"half_scores":bench.half_attention(),
                        "boards":boards,"heads":heads,"products_us":products*1e6,"softmax_us":softmax*1e6,
                        "product_tflops":flops/products/1e12,"us_per_board":(products+softmax)*1e6/boards as f64})
                );
            }
        }
    }
    Ok(())
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let lexicon = |path: &String| -> Result<Kwg> {
        ensure!(factual::digest(path.as_ref())? == factual::GRAPH);
        Kwg::from_bytes(&fs::read(path)?).map_err(anyhow::Error::msg)
    };
    let precision = |name: &str| match name {
        "f32" => Ok(Precision::F32),
        "tf32" => Ok(Precision::Tf32),
        "f16" => Ok(Precision::F16),
        _ => anyhow::bail!("precision is f32, tf32 or f16"),
    };
    match args.first().map(String::as_str) {
        Some("engine-audit" | "engine-bench" | "engine-shapes" | "engine-allocation-audit") => engine::run(&args),
        Some("response-audit") => { println!("{:?}", text(crab_inference::spatial::response::audit())?); Ok(()) },
        Some("response-fit") => response::fit(&args[1..]),
        Some("response-trunk-audit") => response::trunk_audit(&args[1..]),
        Some("response-control-grade") => response::control_grade(&args[1..]),
        Some("response-witnesses") => response::witnesses(&args[1..]),
        Some("response-terminal-witnesses") => response::terminal_witnesses(&args[1..]),
        Some("response-labels" | "response-terminal" | "response-coupled-terminal" | "response-worlds" | "response-refills") => response::labels(&args[1..], &args[0]),
        Some("policy-map-audit") => policy::map_audit(&args[1..]),
        Some("policy-regrade") => policy::regrade(&args[1..]),
        Some("policy-screen") => policy::screen(&args[1..], None),
        Some("distribution-screen") => {
            let (weights, tail) = args[1..].split_first().context("missing distribution checkpoint")?;
            policy::screen(tail, Some(weights.as_ref()))
        }
        Some("move-structure") => move_distill::structure(&args[1..]),
        Some("move-witness") => move_distill::witnesses(&args[1..]),
        Some("move-reply-panel") => move_reply_panel::run(&args[1..]),
        Some("move-distill-audit") => {
            println!("{}",json!(text(crab_inference::spatial::rack_bank::audit_moves())?)); Ok(())
        }
        Some("move-distill") => move_distill::run(&args[1..]),
        Some("distribution-backup") => backup::run(&args[1..]),
        Some("distribution-contests") => contest_grade::run(&args[1..]),
        Some("distribution-price") => distribution::price(&args[1..]),
        Some("distribution-risk") => distribution::risk(&args[1..]),
        Some("distribution" | "distribution-heat") => distribution::run(&args[1..],args[0]=="distribution-heat"),
        Some("policy") => policy::run(&args[1..]),
        Some("roofline") => measure(),
        Some("audit") => {
            let [_, kwg, roots, labels, specs @ ..] = args.as_slice() else {
                anyhow::bail!("audit KWG ROOTS DEV_LABELS SPEC...")
            };
            audit(&lexicon(kwg)?, &Path::new(roots).join("dev"), labels.as_ref(), specs)
        }
        Some("profile") => {
            let [_, kwg, roots, labels, batch, p, specs @ ..] = args.as_slice() else {
                anyhow::bail!("profile KWG ROOTS DEV_LABELS BATCH PRECISION SPEC...")
            };
            profile(
                &lexicon(kwg)?,
                &Path::new(roots).join("dev"),
                labels.as_ref(),
                batch.parse()?,
                precision(p)?,
                specs,
            )
        }
        Some("fit") => {
            let [_, kwg, roots, train, dev, out, rest @ ..] = args.as_slice() else {
                anyhow::bail!("fit KWG ROOTS TRAIN_LABELS DEV_LABELS NEW_OUTPUT [OPTIONS] ARM...")
            };
            let mut cfg = Config {
                seconds: 8.,
                batch: 256,
                lr: 3e-4,
                cosine: false,
                precision: Precision::Tf32,
                sealed: false,
                seed: 869231,
                decay: 0.01,
                ema: 0.99,
                latency: false,
                transpose: false,
            };
            let mut arms = Vec::new();
            let mut it = rest.iter();
            while let Some(a) = it.next() {
                let mut value = || it.next().context("option value");
                match a.as_str() {
                    "--seconds" => cfg.seconds = value()?.parse()?,
                    "--batch" => cfg.batch = value()?.parse()?,
                    "--lr" => cfg.lr = value()?.parse()?,
                    "--seed" => cfg.seed = value()?.parse()?,
                    "--decay" => cfg.decay = value()?.parse()?,
                    "--ema" => cfg.ema = value()?.parse()?,
                    "--precision" => cfg.precision = precision(value()?)?,
                    "--cosine" => cfg.cosine = true,
                    "--sealed" => cfg.sealed = true,
                    "--latency" => cfg.latency = true,
                    "--transpose" => cfg.transpose = true,
                    _ => arms.push(a.clone()),
                }
            }
            ensure!(!arms.is_empty() && (1..=512).contains(&cfg.batch) && cfg.seconds > 0.);
            let lex = lexicon(kwg)?;
            let boards = arms.iter().any(|a| a.ends_with("boards"));
            let start = Instant::now();
            let dir = Path::new(roots);
            let train = load(&dir.join("train"), train.as_ref(), &lex, "train", boards, cfg.transpose)?;
            let dev = load(&dir.join("dev"), dev.as_ref(), &lex, "dev", boards, false)?;
            fs::create_dir(out)?;
            // Targets and physical seeds in frame order, for paired readouts of saved predictions.
            fs::write(
                Path::new(out).join("frame.json"),
                serde_json::to_vec(&json!({"dev_gap":dev.gap,"dev_seed":dev.seed,
                    "train_gap":train.gap,"train_seed":train.seed}))?,
            )?;
            println!(
                "{}",
                json!({"loaded_s":start.elapsed().as_secs_f64(),"train":train.gap.len(),"dev":dev.gap.len(),
                    "dev_zero_gap_mse":dev.gap.iter().map(|g|f64::from(*g).powi(2)).sum::<f64>()/dev.gap.len() as f64})
            );
            for arm in &arms {
                fit(arm, &cfg, &lex, &train, &dev, out.as_ref())?;
            }
            Ok(())
        }
        _ => anyhow::bail!("roofline | audit | profile | fit"),
    }
}

#[cfg(test)]
mod tests {
    use super::Selector;

    /// Replays the trainer's epoch loop with scripted validation times and scores.
    /// Returns the epochs started and the saved (epoch, used average, score).
    fn replay(budget: f64, epochs: &[(f64, f64, Option<f64>)]) -> (usize, Option<(usize, bool, f64)>) {
        let mut selector = Selector {
            budget,
            best: f64::INFINITY,
        };
        let (mut wall, mut started, mut saved) = (0., 0, None);
        for (i, &(validated, raw, averaged)) in epochs.iter().enumerate() {
            if !selector.open(wall) {
                break;
            }
            started += 1;
            wall = validated;
            if let Some(use_average) = selector.offer(validated, raw, averaged) {
                saved = Some((i + 1, use_average, selector.best));
            }
        }
        (started, saved)
    }

    #[test]
    fn deadline_crossing_keeps_the_last_eligible_checkpoint() {
        // Epoch 4 starts at 7.9 s, validates at 8.01 s with the best score, and is refused.
        let epochs = [
            (2.5, 16.0, Some(17.0)),
            (5.07, 15.0, Some(14.5)),
            (7.9, 14.8, Some(14.9)),
            (8.01, 13.0, Some(12.0)),
            (10.5, 1.0, Some(1.0)),
        ];
        assert_eq!(replay(8., &epochs), (4, Some((2, true, 14.5))));
        // The raw weights are kept when they validate better than the average.
        assert_eq!(replay(8., &epochs[..1]), (1, Some((1, false, 16.0))));
        // Validation ending exactly on the deadline is inside it, and nothing starts after.
        assert_eq!(replay(8., &[(8.0, 15.0, None), (9.0, 1.0, None)]), (1, Some((1, false, 15.0))));
        // A first epoch validated late saves nothing.
        assert_eq!(replay(8., &[(8.29, 15.1, Some(15.8))]), (1, None));
    }
}
