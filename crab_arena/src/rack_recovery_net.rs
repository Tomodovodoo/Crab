//! Held-out rack recovery of a choice model scored by the leaf net, on the
//! jobs of `rack-recovery`.
//!
//! Each job is one public move by an external engine. The inference in
//! `crab_core::belief::valued` reads the job's `turn` and nothing else: for
//! each hypothetical rack it values the afterstates of the best static moves
//! and of the seen move with the leaf net and takes a softmax. One net pass
//! per job serves the whole grid of temperatures, field sizes and mix
//! weights with the static softmax.
//!
//! Two losses grade each grid point against the mover's rack at the
//! observer's next turn:
//!
//!   belief   `Belief::rack_probability` of the particles a root sampler
//!            would draw from. Exact when every feasible leave was valued,
//!            and zero whenever no valued leave fits inside the true rack.
//!   density  the measure of `rack-recovery`: the model's probability of the
//!            true rack summed over its own leaves, over the evidence
//!            estimated from the hypotheses. It needs the true rack's leaves
//!            valued too, which is a second, smaller net pass kept out of
//!            the inference and out of its timing.
//!
//! The static softmax is graded the same two ways from every static-scored
//! candidate, so both models meet on the same hypotheses.
use super::rack_recovery::{FLOORS, Job, TEMPERATURES, band, jobs};
use anyhow::{Context, Result, anyhow, ensure};
use crab_core::{
    Rack,
    belief::{
        Seen, physical_probability,
        single::{containing_mass, distinct, draw, draw_entropy, leaves, minus, plus},
        valued::{Appraisal, Inference, Model, Policy, PublicTurn, REFERENCE, STATIC_TEMPERATURES, Settings, select},
        ways,
    },
    klv::Klv,
    movegen::{Action, Kwg},
    player::{Rng, cutoff::greedy::Scorer},
};
use crab_inference::spatial::{
    Precision,
    leaf::{LeafCritic, LeafCriticInput, LeafSlots},
};
use rayon::prelude::*;
use sha2::{Digest, Sha256};
use std::{
    cell::Cell,
    collections::{HashMap, VecDeque},
    fs,
    io::Write,
    path::PathBuf,
    sync::{
        Mutex,
        atomic::{AtomicUsize, Ordering},
        mpsc,
    },
    time::Instant,
};

/// Temperatures of the value softmax in match points. Log odds use four
/// times each, which is the same softness at an even score.
const NET_TEMPERATURES: [f64; 8] = [0.003, 0.005, 0.008, 0.012, 0.018, 0.027, 0.04, 0.08];
const LOG_ODDS_SCALE: f64 = 4.;
const TOPS: [usize; 3] = [8, 16, 32];
const WEIGHTS: [f64; 5] = [0., 0.25, 0.5, 0.75, 1.];
/// Static policies offered to the mix: temperature index and floor.
const STATICS: [(usize, f64); 4] = [(2, 0.005), (2, 0.02), (1, 0.05), (3, 0.02)];
const CELLS: usize = 2 * NET_TEMPERATURES.len() * TOPS.len() * WEIGHTS.len() * STATICS.len();
const POLICIES: usize = TEMPERATURES.len() * FLOORS.len();
/// Discard multisets per leave of the true rack when they cannot all be listed.
const DISCARDS: usize = 128;
/// The grid point whose loss is recomputed through `Belief::rack_probability`.
const CHECK: usize = CELLS / 2 + 137;

fn policy(cell: usize) -> Policy {
    let s = cell % STATICS.len();
    let w = cell / STATICS.len() % WEIGHTS.len();
    let k = cell / (STATICS.len() * WEIGHTS.len()) % TOPS.len();
    let t = cell / (STATICS.len() * WEIGHTS.len() * TOPS.len()) % NET_TEMPERATURES.len();
    let log_odds = cell / (CELLS / 2) == 1;
    Policy {
        log_odds,
        temperature: NET_TEMPERATURES[t] * if log_odds { LOG_ODDS_SCALE } else { 1. },
        top: TOPS[k],
        weight: WEIGHTS[w],
        static_temperature: STATICS[s].0,
        floor: STATICS[s].1,
    }
}

fn count(rack: &Rack) -> usize {
    rack.iter().map(|&n| usize::from(n)).sum()
}

/// The mixed probability of every seen action at every grid point, laid out
/// as `cell * seen + action`. The arithmetic is that of `Appraisal::parts`.
fn cells(a: &Appraisal) -> Vec<f64> {
    let n = a.seen.len();
    let mut out = vec![0.; CELLS * n];
    let fixed: Vec<[f64; STATICS.len()]> =
        a.seen.iter().map(|m| STATICS.map(|(t, f)| a.static_q(t, f, m.equity).ln())).collect();
    let mut logs = Vec::new();
    for cell in (0..CELLS).step_by(WEIGHTS.len() * STATICS.len()) {
        let p = policy(cell);
        a.net_logs(p.log_odds, p.temperature, p.top, &mut logs);
        for (w, weight) in WEIGHTS.into_iter().enumerate() {
            for s in 0..STATICS.len() {
                let at = (cell + w * STATICS.len() + s) * n;
                for i in 0..n {
                    out[at + i] = (weight * logs[i] + (1. - weight) * fixed[i][s]).exp();
                }
            }
        }
    }
    out
}

fn static_q(a: &Appraisal, p: usize, equity: f32) -> f64 {
    a.static_q(p / FLOORS.len(), FLOORS[p % FLOORS.len()], equity)
}

struct Request {
    rows: Vec<LeafCriticInput>,
    reply: mpsc::Sender<Result<Vec<f32>, String>>,
}

/// Owns the card: loads the net and serves batches, two in flight.
fn device(checkpoint: PathBuf, requests: mpsc::Receiver<Request>, ready: mpsc::Sender<Result<(), String>>) {
    let open = || -> Result<LeafSlots, String> {
        let net = LeafCritic::load(&checkpoint, Precision::F16)?;
        let mut slots = LeafSlots::new(net, 128)?;
        slots.prime_workspace()?;
        Ok(slots)
    };
    let mut slots = match open() {
        Ok(slots) => {
            let _ = ready.send(Ok(()));
            slots
        }
        Err(e) => {
            let _ = ready.send(Err(e));
            return;
        }
    };
    let mut free = vec![1usize, 0];
    let mut flight: VecDeque<(usize, mpsc::Sender<Result<Vec<f32>, String>>)> = VecDeque::new();
    loop {
        while let Some(&slot) = free.last() {
            let request = if flight.is_empty() {
                match requests.recv() {
                    Ok(request) => request,
                    Err(_) => return,
                }
            } else {
                match requests.try_recv() {
                    Ok(request) => request,
                    Err(_) => break,
                }
            };
            match slots.submit(slot, &request.rows) {
                Ok(()) => {
                    free.pop();
                    flight.push_back((slot, request.reply));
                }
                Err(e) => {
                    let _ = request.reply.send(Err(e));
                }
            }
        }
        if let Some((slot, reply)) = flight.pop_front() {
            let mut out = Vec::new();
            let result = slots.collect(slot, &mut out).map(|()| out);
            free.push(slot);
            let _ = reply.send(result);
        }
    }
}

/// The inference call. Its only view of a job is the public turn.
fn infer<'a>(
    lex: &'a Kwg,
    klv: &'a Klv,
    turn: &'a PublicTurn,
    settings: Settings,
    score: &mut impl FnMut(&[LeafCriticInput]) -> Result<Vec<f32>, String>,
) -> Result<(Model<'a>, Inference)> {
    let model = Model::new(lex, klv, turn, settings);
    let inference = model.infer(&LeafCriticInput::from_leaf, score).map_err(|e| anyhow!(e))?;
    Ok((model, inference))
}

fn losses(num: &[f64], z: &[f64]) -> Vec<serde_json::Value> {
    num.iter()
        .zip(z)
        .map(|(n, z)| {
            let loss = -(n / z).ln();
            if loss.is_finite() { ((loss * 1e4).round() / 1e4).into() } else { serde_json::Value::Null }
        })
        .collect()
}

fn evaluate(
    lex: &Kwg,
    klv: &Klv,
    job: &Job,
    settings: Settings,
    score: &mut impl FnMut(&[LeafCriticInput]) -> Result<Vec<f32>, String>,
    waited: &Cell<u64>,
) -> Result<Option<serde_json::Value>> {
    let last = &job.turn.last;
    let (gone, exchange) = match &last.seen {
        Seen::Place(_, used) => (count(used), false),
        Seen::Exchange(n) => (usize::from(*n), true),
        Seen::Pass => return Ok(None),
    };
    let k = 7 - gone;
    if k == 0 {
        return Ok(None);
    }
    let start = Instant::now();
    waited.set(0);
    let (model, inference) = infer(lex, klv, &job.turn, settings, score)?;
    let micros = start.elapsed().as_micros() as u64;
    let device_micros = waited.replace(0);

    // Grading starts here. Nothing above saw the true rack.
    let truth = &job.truth;
    let unseen = last.unseen;
    let placed = last.placed();
    let after = minus(&unseen, &placed).context("placed tiles outside the pool")?;
    let bag_after = count(&after) - 7;
    let uniform = -physical_probability(&after, truth).ln();
    ensure!(uniform.is_finite(), "true rack outside the unseen pool");
    let h_rack = draw_entropy(&after, 7);
    let draws = last.draws();
    // What `Belief::rack_probability` credits one particle.
    let hit = |leave: &Rack, pool: &Rack| match minus(truth, leave) {
        Some(drawn) if count(&drawn) == draws => physical_probability(pool, &drawn),
        _ => 0.,
    };
    let leave_of = |a: &Appraisal, action: Action| minus(&a.rack, &action.consumed()).expect("action outside its rack");

    let mut z = vec![0.; CELLS];
    let mut hits = vec![0.; CELLS];
    for &(i, w) in &inference.scored {
        let a = &inference.candidates[i];
        let n = a.seen.len();
        if n == 0 {
            continue;
        }
        let grid = cells(a);
        let pool = minus(&unseen, &a.rack).context("hypothesis outside the pool")?;
        for (j, m) in a.seen.iter().enumerate() {
            let h = hit(&leave_of(a, m.action), &pool);
            for cell in 0..CELLS {
                let g = w * grid[cell * n + j];
                z[cell] += g;
                hits[cell] += g * h;
            }
        }
    }
    let mut static_z = vec![0.; POLICIES];
    let mut static_hits = vec![0.; POLICIES];
    for (a, &w) in inference.candidates.iter().zip(&inference.prior) {
        let pool = minus(&unseen, &a.rack).context("hypothesis outside the pool")?;
        for m in &a.seen {
            let h = hit(&leave_of(a, m.action), &pool);
            for p in 0..POLICIES {
                let g = w * static_q(a, p, m.equity);
                static_z[p] += g;
                static_hits[p] += g * h;
            }
        }
    }
    // The grid arithmetic above is a shortcut. At one grid point, build the
    // belief a sampler would use and ask it directly. The belief differences
    // cumulative weights, which costs it digits when thousands of particles
    // span many orders of magnitude, so the two agree to 1e-4 nats, the
    // precision of a row, and not to the last bit.
    let direct = inference.belief(&policy(CHECK)).rack_probability(truth).unwrap_or(0.);
    let short = hits[CHECK] / z[CHECK];
    ensure!(
        (direct - short).abs() <= 1e-4 * direct.max(short),
        "belief shortcut {short} disagrees with rack_probability {direct}"
    );

    let mut num = vec![0.; CELLS];
    let mut static_num = vec![0.; POLICIES];
    let (class, info, qfree, graded);
    let encode = LeafCriticInput::from_leaf;
    if exchange {
        class = format!("exchange-{gone}");
        info = h_rack - draw_entropy(&minus(&unseen, &job.kept).context("kept outside pool")?, gone);
        qfree = uniform;
        // A discard returns after the draw, so it shares no tile with the
        // draw: propose discards from the unseen pool less the true rack.
        let rest = minus(&unseen, truth).context("true rack outside the pool")?;
        let all = distinct(&rest, gone) <= DISCARDS as u64;
        let mut rng = Rng::new(settings.seed ^ 0x9e3779b97f4a7c15);
        let mut index: HashMap<Rack, usize> = HashMap::new();
        let mut racks: Vec<Rack> = Vec::new();
        // Rack, discard and weight in physical subsets times the refill probability.
        let mut pairs: Vec<(usize, Rack, f64)> = Vec::new();
        for l in leaves(truth, k) {
            let drawn = minus(truth, &l).unwrap();
            let discards: Vec<(Rack, f64)> = if all {
                leaves(&rest, gone).into_iter().map(|d| (d, 1.)).collect()
            } else {
                (0..DISCARDS)
                    .map(|_| {
                        let d = draw(&rest, gone, &mut rng);
                        (d, 1. / (physical_probability(&rest, &d) * DISCARDS as f64))
                    })
                    .collect()
            };
            for (d, scale) in discards {
                let rack = plus(&l, &d);
                let Some(bag) = minus(&unseen, &rack) else { continue };
                let refilled = physical_probability(&bag, &drawn);
                if refilled == 0. {
                    continue;
                }
                let at = *index.entry(rack).or_insert_with(|| {
                    racks.push(rack);
                    racks.len() - 1
                });
                pairs.push((at, d, ways(&unseen, &rack) * refilled * scale));
            }
        }
        let mut appraised: Vec<Appraisal> = racks.par_iter().map(|rack| model.appraise(rack)).collect();
        let mut found = Vec::with_capacity(pairs.len());
        let mut mass = Vec::with_capacity(pairs.len());
        for (at, d, w) in &pairs {
            let a = &appraised[*at];
            let i = a.seen.iter().position(|m| m.action == Action::Exchange(*d)).context("discard missing from its rack's exchanges")?;
            for p in 0..POLICIES {
                static_num[p] += w * static_q(a, p, a.seen[i].equity);
            }
            found.push(i);
            mass.push(w * a.static_q(REFERENCE.0, REFERENCE.1, a.seen[i].equity).sqrt());
        }
        let chosen = select(&mass, settings.exact, settings.leaves, &mut rng);
        let mut which: Vec<usize> = chosen.iter().map(|&(i, _)| pairs[i].0).collect();
        which.sort_unstable();
        which.dedup();
        graded = model.value(&mut appraised, &which, &encode, score).map_err(|e| anyhow!(e))?;
        let grids: HashMap<usize, Vec<f64>> = which.iter().map(|&r| (r, cells(&appraised[r]))).collect();
        for (i, factor) in chosen {
            let (at, _, w) = pairs[i];
            let n = appraised[at].seen.len();
            let grid = &grids[&at];
            for cell in 0..CELLS {
                num[cell] += factor * w * grid[cell * n + found[i]];
            }
        }
    } else {
        class = format!("place-k{k}");
        info = h_rack - draw_entropy(&minus(&after, &job.kept).context("kept outside pool")?, gone);
        // The true rack's mass sums over its possible leaves.
        let mut weights = Vec::new();
        let mut appraised = Vec::new();
        for l in leaves(truth, k) {
            let bag = minus(&after, &l).context("true rack outside the pool")?;
            let rack = plus(&placed, &l);
            weights.push(ways(&unseen, &rack) * physical_probability(&bag, &minus(truth, &l).unwrap()));
            appraised.push(model.appraise(&rack));
        }
        ensure!(appraised.iter().all(|a| a.seen.len() == 1), "recorded placement missing from its rack's legal moves");
        let which: Vec<usize> = (0..appraised.len()).collect();
        graded = model.value(&mut appraised, &which, &encode, score).map_err(|e| anyhow!(e))?;
        for (a, w) in appraised.iter().zip(&weights) {
            let grid = cells(a);
            for cell in 0..CELLS {
                num[cell] += w * grid[cell];
            }
            for p in 0..POLICIES {
                static_num[p] += w * static_q(a, p, a.seen[0].equity);
            }
        }
        qfree = -(weights.iter().sum::<f64>() / containing_mass(&unseen, &placed, k)).ln();
    }
    waited.set(0);
    let round = |x: f64| (x * 1e4).round() / 1e4;
    Ok(Some(serde_json::json!({
        "opponent": job.opponent, "held_out": job.held_out, "deal": job.deal.to_string(),
        "class": class, "kept": k, "bag_before": last.bag, "bag_after": bag_after, "band": band(bag_after),
        "h_rack": round(h_rack), "info": round(info), "uniform": round(uniform), "qfree": round(qfree),
        "static": losses(&static_num, &static_z), "static_belief": losses(&static_hits, &static_z),
        "net": losses(&num, &z), "belief": losses(&hits, &z),
        "candidates": inference.candidates.len(), "scored": inference.scored.len(),
        "listed": inference.listed, "enumerated": inference.enumerated,
        "rows": inference.tally.rows, "native_rows": inference.tally.native, "grade_rows": graded.rows,
        "micros": micros, "device_micros": device_micros, "total_micros": start.elapsed().as_micros() as u64,
    })))
}

/// `rack-recovery-net KWG KLV CHECKPOINT THREADS MANIFEST OUT [key=value ...]`
/// with keys `candidates`, `exact`, `leaves`, `top`, `discards`, `limit`
/// (jobs) and `seconds` (start no job after this long).
/// One JSON row per job in OUT, written as each job finishes, and the grid
/// in OUT.meta.json. A job that fails is logged and left out.
pub(super) fn run(args: &[String]) -> Result<()> {
    let [kwg, klv, checkpoint, threads, manifest, out, options @ ..] = args else {
        anyhow::bail!("rack-recovery-net KWG KLV CHECKPOINT THREADS MANIFEST OUT [key=value ...]")
    };
    ensure!(TEMPERATURES == STATIC_TEMPERATURES, "static temperature grids differ");
    let mut settings = Settings::default();
    let mut limit = usize::MAX;
    let mut budget = u64::MAX;
    for option in options {
        let (key, value) = option.split_once('=').context("options are key=value")?;
        let value: usize = value.parse()?;
        match key {
            "candidates" => settings.candidates = value,
            "exact" => settings.exact = value,
            "leaves" => settings.leaves = value,
            "seconds" => budget = value as u64,
            "top" => settings.top = value,
            "discards" => settings.discards = value,
            "limit" => limit = value,
            _ => anyhow::bail!("unknown option {key}"),
        }
    }
    ensure!(settings.top >= TOPS[TOPS.len() - 1], "top must cover the largest field in the grid");
    let lex = Kwg::from_bytes(&fs::read(kwg)?).map_err(anyhow::Error::msg)?;
    let klv = Klv::from_bytes(&fs::read(klv)?).map_err(anyhow::Error::msg)?;
    let threads: usize = threads.parse()?;
    ensure!(threads > 0);
    let start = Instant::now();
    let mut jobs = jobs(&lex, manifest)?;
    jobs.truncate(limit);
    eprintln!("{} jobs in {:.1} s", jobs.len(), start.elapsed().as_secs_f64());
    let (requests, served) = mpsc::sync_channel::<Request>(4);
    let (ready, opened) = mpsc::channel();
    let path = PathBuf::from(checkpoint);
    let card = std::thread::spawn(move || device(path, served, ready));
    opened.recv().context("device thread stopped")?.map_err(|e| anyhow!(e))?;
    let scoring = Instant::now();
    let next = AtomicUsize::new(0);
    let (written, failed) = (AtomicUsize::new(0), AtomicUsize::new(0));
    let file = Mutex::new(std::io::BufWriter::new(fs::File::create(out)?));
    std::thread::scope(|scope| -> Result<()> {
        let workers: Vec<_> = (0..threads)
            .map(|_| {
                let requests = requests.clone();
                let (jobs, lex, klv, next, file, written, failed) = (&jobs, &lex, &klv, &next, &file, &written, &failed);
                scope.spawn(move || -> Result<()> {
                    let waited = Cell::new(0u64);
                    let mut score = |batch: &[LeafCriticInput]| -> Result<Vec<f32>, String> {
                        let sent = Instant::now();
                        let (reply, answer) = mpsc::channel();
                        requests
                            .send(Request { rows: batch.to_vec(), reply })
                            .map_err(|_| "device thread stopped".to_string())?;
                        let values = answer.recv().map_err(|_| "device thread dropped a batch".to_string())?;
                        waited.set(waited.get() + sent.elapsed().as_micros() as u64);
                        values
                    };
                    loop {
                        if scoring.elapsed().as_secs() >= budget {
                            return Ok(());
                        }
                        let i = next.fetch_add(1, Ordering::Relaxed);
                        let Some(job) = jobs.get(i) else { return Ok(()) };
                        let settings = Settings { seed: 0x5eed ^ i as u64, ..settings };
                        match evaluate(lex, klv, job, settings, &mut score, &waited) {
                            Ok(Some(mut row)) => {
                                row["job"] = i.into();
                                let mut file = file.lock().unwrap();
                                writeln!(file, "{row}")?;
                                file.flush()?;
                                written.fetch_add(1, Ordering::Relaxed);
                            }
                            Ok(None) => {}
                            Err(e) => {
                                eprintln!("job {i} failed: {:?}: {e:#}", job.turn.last.seen);
                                failed.fetch_add(1, Ordering::Relaxed);
                            }
                        }
                        if i % 100 == 0 {
                            eprintln!("job {i} at {:.0} s", scoring.elapsed().as_secs_f64());
                        }
                    }
                })
            })
            .collect();
        for w in workers {
            w.join().expect("worker panicked")?;
        }
        Ok(())
    })?;
    drop(requests);
    card.join().expect("device thread panicked");
    file.into_inner().unwrap().flush()?;
    let (rows, failed) = (written.into_inner(), failed.into_inner());
    let seconds = scoring.elapsed().as_secs_f64();
    let meta = serde_json::json!({
        "checkpoint": checkpoint,
        "checkpoint_sha256": format!("{:x}", Sha256::digest(fs::read(checkpoint)?)),
        "klv_sha256": format!("{:x}", Sha256::digest(fs::read(&args[1])?)),
        "manifest": manifest, "threads": threads, "jobs": jobs.len(), "started": next.into_inner().min(jobs.len()),
        "rows": rows, "failed": failed, "seconds": seconds,
        "settings": {"candidates": settings.candidates, "exact": settings.exact, "leaves": settings.leaves, "top": settings.top,
            "discards": settings.discards, "batch": settings.batch},
        "grid": {"net_temperatures": NET_TEMPERATURES, "log_odds_scale": LOG_ODDS_SCALE, "tops": TOPS,
            "weights": WEIGHTS, "statics": STATICS.map(|(t, f)| (STATIC_TEMPERATURES[t], f)),
            "order": ["log_odds", "net_temperature", "top", "weight", "static"]},
        "static_grid": {"temperatures": TEMPERATURES, "floors": FLOORS},
        "check_cell": CHECK,
    });
    fs::write(format!("{out}.meta.json"), serde_json::to_vec_pretty(&meta)?)?;
    eprintln!("{rows} rows and {failed} failed jobs in {seconds:.1} s");
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Two jobs share everything public and differ in the hidden rack. The
    /// inference takes `job.turn` alone, so it cannot tell them apart.
    #[test]
    #[ignore = "requires CRAB_KWG and CRAB_KLV"]
    fn the_true_rack_cannot_reach_the_inference() {
        use crab_core::{belief::LastMove, player::cutoff::greedy::LeafMove, referee::DISTRIBUTION};
        let read = |key| fs::read(std::env::var(key).unwrap()).unwrap();
        let lex = Kwg::from_bytes(&read("CRAB_KWG")).unwrap();
        let klv = Klv::from_bytes(&read("CRAB_KLV")).unwrap();
        let rack = |text: &str| {
            let mut r = [0u8; 27];
            for c in text.bytes() {
                r[if c == b'?' { 26 } else { usize::from(c - b'A') }] += 1;
            }
            r
        };
        // CARE across the center, the observer holds DEINORS, the opponent exchanges three.
        let mut board = [0u8; 225];
        board[110..114].copy_from_slice(&[3, 1, 18, 5]);
        let unseen = minus(&minus(&DISTRIBUTION, &rack("CARE")).unwrap(), &rack("DEINORS")).unwrap();
        let turn = PublicTurn {
            last: LastMove::new(board, unseen, count(&unseen) - 7, Seen::Exchange(3)).unwrap(),
            scores: [0, 12],
            scoreless: 0,
            exchanges: [0, 0],
            previous: LeafMove::Place([(111 << 6) | 2, 112 << 6, (113 << 6) | 17, (114 << 6) | 4, 0, 0, 0], 12),
        };
        let job = |truth: &str, kept: &str| Job {
            opponent: "test".into(),
            held_out: true,
            deal: 1,
            turn: turn.clone(),
            truth: rack(truth),
            kept: rack(kept),
        };
        let settings = Settings { candidates: 48, exact: 8, leaves: 8, seed: 11, ..Settings::default() };
        let run = |job: &Job| {
            let mut calls = 0u32;
            // A stand-in for the card: values that depend only on the batch position.
            let mut score = |rows: &[LeafCriticInput]| -> Result<Vec<f32>, String> {
                calls += 1;
                Ok((0..rows.len()).map(|i| 0.2 + ((i as u32 * 7 + calls) % 13) as f32 / 26.).collect())
            };
            let (_, inference) = infer(&lex, &klv, &job.turn, settings, &mut score).unwrap();
            assert!(inference.tally.rows > 0);
            (inference.posterior(&policy(CHECK)), inference.belief(&policy(CHECK)).rack_probability(&rack("AEINRST")))
        };
        let (a, b) = (run(&job("AEINRST", "AEIN")), run(&job("QUVWXYZ", "QUVW")));
        assert!(!a.0.is_empty() && (a.0.iter().map(|x| x.1).sum::<f64>() - 1.).abs() < 1e-12);
        assert_eq!(a, b);
    }
}
