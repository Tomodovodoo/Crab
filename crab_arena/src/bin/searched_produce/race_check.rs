//! Offline check of paired-SE racing, two-ended draws and bucketed injection against
//! the current halving allocation, on banked continuous-loop positions.
//!
//! Every arm of a position searches the same selection worlds. A deep-8192 halving
//! reference searches separate worlds, and one more fresh set prices the reference's
//! move and every arm's move on common worlds, so regret is paired per position.
//!
//! searched-produce --race-check KWG KLV MODEL OUT ROSTER WORKERS BATCH [--late N] [--other N] [--price-worlds N] [--threads N]
use super::*;
use crab_core::player::cutoff::inject;

#[derive(Clone)]
struct Position {
    seed: u64,
    ply: u16,
    bag: usize,
    view: View,
    exchanges: [u16; 2],
    /// The mover's previous searched root MP in the source game.
    last_mp: Option<f64>,
}

/// Every whole-game position at bag 8 or more, with the mover's previous root MP.
fn positions(k: &Kwg, path: &Path) -> Result<Vec<Position>> {
    let m: Value = serde_json::from_slice(&fs::read(path.join("manifest.json"))?)?;
    ensure!(m.get("entry").is_none(), "race check uses whole games");
    let seed = m["seed"].as_u64().context("missing seed")?;
    let mut game = Referee::with_opening_scores(seed, [0, 0]);
    let mut tape = Tape::default();
    let mut last_mp: [Option<f64>; 2] = [None, None];
    let mut out = Vec::new();
    for (ply, line) in fs::read_to_string(path.join("turns.jsonl"))?.lines().enumerate() {
        let t: Value = serde_json::from_str(line)?;
        let obs = game.observation(Seat::First);
        if obs.public.terminal || obs.bag_size < 8 {
            break;
        }
        let mover = obs.public.turn;
        ensure!(t["ply"] == ply && t["bag"] == obs.bag_size && t["seat"] == mover, "turn record differs");
        let view = View::of(&game.observation(seat(mover)));
        out.push(Position {
            seed,
            ply: ply as u16,
            bag: obs.bag_size,
            view,
            exchanges: [tape.exchanges[mover], tape.exchanges[1 - mover]],
            last_mp: last_mp[mover],
        });
        last_mp[mover] = t["finalist_means"].get(0).and_then(Value::as_f64);
        let a: ActionRecord = serde_json::from_value(t["action"].clone())?;
        let action = a.action()?;
        play(k, &mut game, action, a.event.score)?;
        tape.push(mover, action, a.event.score);
    }
    Ok(out)
}

fn draw(seed: u64, ply: u16, salt: &[u8]) -> u64 {
    use sha2::{Digest, Sha256};
    let mut h = Sha256::new();
    h.update(salt);
    h.update(seed.to_le_bytes());
    h.update(ply.to_le_bytes());
    u64::from_le_bytes(h.finalize()[..8].try_into().unwrap())
}

/// Raced classes: name, net evaluations, candidates.
const CLASSES: [(&str, u64, usize); 3] = [("semideep-2048", 2048, 24), ("deep-4096", 4096, 32), ("deep-8192", 8192, 64)];

struct Run {
    action: Action,
    score: i32,
    evaluations: u64,
    wall_us: u64,
    race: Option<greedy::RaceReport>,
}

pub(super) fn run(args: &[String]) -> Result<()> {
    let [graph, klv, checkpoint, out, roster, workers, batch, rest @ ..] = args else {
        anyhow::bail!("searched-produce --race-check KWG KLV MODEL OUT ROSTER WORKERS BATCH [--late N] [--other N] [--price-worlds N] [--threads N]")
    };
    ensure!(rest.len() % 2 == 0, "expected flag and value pairs");
    let flag = |name: &str| rest.chunks(2).find(|p| p[0] == name).map(|p| p[1].as_str());
    for p in rest.chunks(2) {
        ensure!(matches!(p[0].as_str(), "--late" | "--other" | "--price-worlds" | "--threads" | "--list"), "unknown flag {}", p[0]);
    }
    let late: usize = flag("--late").unwrap_or("170").parse()?;
    let other: usize = flag("--other").unwrap_or("30").parse()?;
    let price_worlds: u64 = flag("--price-worlds").unwrap_or("32").parse()?;
    let threads: usize = flag("--threads").unwrap_or("12").parse()?;
    let workers: usize = workers.parse()?;
    let batch: usize = batch.parse()?;
    ensure!(
        factual::digest(Path::new(graph))? == factual::GRAPH && factual::digest(Path::new(klv))? == gen0::KLV_SHA256
    );
    let k = Kwg::from_bytes(&fs::read(graph)?).map_err(anyhow::Error::msg)?;
    k.word_map();
    let l = Klv::from_bytes(&fs::read(klv)?).map_err(anyhow::Error::msg)?;
    let sources: Vec<std::path::PathBuf> = serde_json::from_slice(&fs::read(roster)?)?;
    // Deterministic sample: every position at bags 8-14 up to `late`, then about
    // `other` positions from bags 15 and up, in roster order.
    let mut late_pos = Vec::new();
    let mut other_pos = Vec::new();
    for p in &sources {
        for pos in positions(&k, p)? {
            if pos.bag <= inject::MAX_BAG {
                late_pos.push(pos);
            } else if draw(pos.seed, pos.ply, b"race-check-other") % 20 == 0 {
                other_pos.push(pos);
            }
        }
        if late_pos.len() >= late && other_pos.len() >= other {
            break;
        }
    }
    late_pos.truncate(late);
    other_pos.truncate(other);
    let out = Path::new(out);
    fs::create_dir_all(out)?;
    // Resume: skip positions an earlier, stopped run already wrote.
    let rows_path = out.join("race-check.jsonl");
    let done: std::collections::HashSet<(u64, u64)> = fs::read_to_string(&rows_path)
        .unwrap_or_default()
        .lines()
        .filter_map(|l| serde_json::from_str::<Value>(l).ok())
        .filter_map(|v| Some((v["seed"].as_u64()?, v["ply"].as_u64()?)))
        .collect();
    let todo: Vec<Position> = late_pos
        .into_iter()
        .chain(other_pos)
        .filter(|p| !done.contains(&(p.seed, u64::from(p.ply))))
        .collect();
    // A fixed shuffle, so a run cut short still mixes bands and classes.
    let mut todo = todo;
    todo.sort_by_key(|p| draw(p.seed, p.ply, b"race-check-order"));
    eprintln!("race check: {} positions to run, {} already done", todo.len(), done.len());
    if flag("--list") == Some("true") {
        let late_n = todo.iter().filter(|p| p.bag <= inject::MAX_BAG).count();
        let with_mp = todo.iter().filter(|p| p.last_mp.is_some()).count();
        println!("{}", json!({"positions":todo.len(),"bag_8_14":late_n,"other":todo.len() - late_n,"with_previous_mp":with_mp}));
        return Ok(());
    }
    // Between positions, wait while CRAB_RACE_PAUSE_FILE exists, and take no new
    // position once CRAB_RACE_DRAIN_FILE or CRAB_SCORER_STOP_FILE exists. The stop
    // file also halts the broker before its next batch.
    let pause = std::env::var_os("CRAB_RACE_PAUSE_FILE").map(std::path::PathBuf::from);
    let stop = std::env::var_os("CRAB_SCORER_STOP_FILE").map(std::path::PathBuf::from);
    let drain = std::env::var_os("CRAB_RACE_DRAIN_FILE").map(std::path::PathBuf::from);
    let stopped = || stop.iter().chain(&drain).any(|p| p.exists());
    let hold = || {
        while pause.as_ref().is_some_and(|p| p.exists()) && !stopped() {
            std::thread::sleep(Duration::from_secs(2));
        }
        !stopped()
    };
    let reply = |kk: usize, two_ended: bool| -> Result<ReplySearch> {
        Ok(ReplySearch::new(kk, "every")
            .and_then(|r| r.with_later_k(Some(2)))
            .map_err(anyhow::Error::msg)?
            .with_two_ended(two_ended))
    };
    let pool = rayon::ThreadPoolBuilder::new().num_threads(threads).build()?;
    let (broker, clients) = Broker::new(workers, batch).map_err(anyhow::Error::msg)?;
    let net = LeafCritic::load(Path::new(checkpoint), Precision::F16).map_err(anyhow::Error::msg)?;
    ensure!(net.is_v2());
    let mut device = LeafSlots::new(net, batch).map_err(anyhow::Error::msg)?;
    device.use_fixed_shape();
    device.prime_workspace().map_err(anyhow::Error::msg)?;
    eprintln!("race check: device primed");
    let next = AtomicUsize::new(0);
    let rows = std::sync::Mutex::new(BufWriter::new(fs::OpenOptions::new().create(true).append(true).open(&rows_path)?));
    let start = Instant::now();
    let serving = std::thread::scope(|scope| -> Result<_> {
        let mut handles = Vec::new();
        for client in clients {
            let (k, l, pool, todo, next, rows, reply, hold) = (&k, &l, &pool, &todo, &next, &rows, &reply, &hold);
            handles.push(scope.spawn(move || -> Result<()> {
                let mut slots = Slots::with_slots(client, 2, true).map_err(anyhow::Error::msg)?;
                let timing = cutoff::PipelineTiming::default();
                while hold() && let Some(pos) = todo.get(next.fetch_add(1, Ordering::Relaxed)) {
                    // Half semideep, a quarter each deep class: the cheap class gets the most positions.
                    let class = [0, 0, 1, 2][(draw(pos.seed, pos.ply, b"race-check-class") % 4) as usize];
                    let (name, cap, width) = CLASSES[class];
                    slots.root_exchanges = pos.exchanges;
                    let ranked = cutoff::deep_candidates(k, l, &pos.view);
                    let top: Vec<Candidate> = ranked.iter().take(width).cloned().collect();
                    let selection = draw(pos.seed, pos.ply, b"race-check-selection");
                    let mut search = |field: Vec<Candidate>, seed: u64, budget: greedy::ReplyBudget, settings: ReplySearch| -> Result<Run> {
                        let rows0 = slots.scorer().submitted_rows();
                        let t = Instant::now();
                        let c = greedy::search_reply_halving(
                            k, l, &pos.view, field, seed, Instant::now() + Duration::from_secs(3600), budget, pool,
                            Horizon::FourFromBag(0), batch, greedy::Valuation::ModelWithEmptyLeaves, &mut slots, &timing,
                            LeafCriticInput::from_leaf, settings,
                        )
                        .map_err(anyhow::Error::msg)?;
                        Ok(Run {
                            action: c.action,
                            score: c.score,
                            evaluations: slots.scorer().submitted_rows() - rows0,
                            wall_us: t.elapsed().as_micros() as u64,
                            race: slots.race,
                        })
                    };
                    let rule = greedy::RaceRule::self_play(cap);
                    let halving = search(top.clone(), selection, greedy::ReplyBudget::Evaluations(cap), reply(4, false)?)?;
                    // One-ended warmup only: enough for the paired-variance comparison.
                    let warmup = greedy::RaceRule { max_rounds: Some(1), ..rule };
                    let race_one = search(top.clone(), selection, greedy::ReplyBudget::Race(warmup), reply(4, false)?)?;
                    let race_two = search(top.clone(), selection, greedy::ReplyBudget::Race(rule), reply(4, true)?)?;
                    // Injection, on its trigger only.
                    let (win_prob, source) = match pos.last_mp {
                        Some(m) => (m, "previous-root"),
                        None => (inject::static_win_prob(pos.view.scores[0] - pos.view.scores[1], pos.bag), "static-spread"),
                    };
                    let stance = (pos.bag <= inject::MAX_BAG).then(|| inject::Stance::of(win_prob)).flatten();
                    let mut injection = Value::Null;
                    let mut injected_run = None;
                    if let Some(stance) = stance {
                        let t = Instant::now();
                        let wide = crab_core::player::shortlist(k, l, &pos.view, inject::WIDE);
                        ensure!(wide.iter().zip(&top).all(|(a, b)| a.action == b.action), "wide shortlist prefix differs");
                        let mut field = top.clone();
                        let added = inject::inject(&pos.view, &wide, &mut field, stance);
                        let generate_us = t.elapsed().as_micros() as u64;
                        let r = search(field, selection, greedy::ReplyBudget::Race(rule), reply(4, true)?)?;
                        let won = added.contains(&r.action);
                        injection = json!({"stance":stance.name(),"win_prob":win_prob,"source":source,"injected":added.len(),
                            "injected_won":won,"generate_us":generate_us,"evaluations":r.evaluations,"wall_us":r.wall_us,
                            "race":r.race,"action":ActionRecord::new(r.action, r.score)});
                        injected_run = Some(r);
                    }
                    // Reference: current deep-8192 halving on separate worlds.
                    let reference = search(
                        ranked.clone(),
                        draw(pos.seed, pos.ply, b"race-check-reference"),
                        greedy::ReplyBudget::Evaluations(8192),
                        reply(4, false)?,
                    )?;
                    // Price every distinct choice on one more fresh common set.
                    let mut priced: Vec<Candidate> = Vec::new();
                    for (a, s) in [(reference.action, reference.score), (halving.action, halving.score), (race_two.action, race_two.score)]
                        .into_iter()
                        .chain(injected_run.as_ref().map(|r| (r.action, r.score)))
                    {
                        if !priced.iter().any(|c| c.action == a) {
                            priced.push(Candidate { action: a, score: s, prior: 0., samples: 0, mean: 0. });
                        }
                    }
                    let value = if priced.len() > 1 {
                        let c = greedy::search_reply_halving(
                            k, l, &pos.view, priced.clone(), draw(pos.seed, pos.ply, b"race-check-price"),
                            Instant::now() + Duration::from_secs(3600), greedy::ReplyBudget::Worlds(price_worlds), pool,
                            Horizon::FourFromBag(0), batch, greedy::Valuation::ModelWithEmptyLeaves, &mut slots, &timing,
                            LeafCriticInput::from_leaf, reply(4, false)?,
                        )
                        .map_err(anyhow::Error::msg)?;
                        c.candidates
                    } else {
                        priced
                    };
                    let mp = |a: Action| value.iter().find(|c| c.action == a).map_or(0., |c| c.mean);
                    let regret = |a: Action| if a == reference.action { 0. } else { mp(reference.action) - mp(a) };
                    let arm = |r: &Run| json!({"action":ActionRecord::new(r.action, r.score),"evaluations":r.evaluations,"wall_us":r.wall_us,
                        "race":r.race,"agrees":r.action == reference.action,"regret":regret(r.action)});
                    let row = json!({"seed":pos.seed,"ply":pos.ply,"bag":pos.bag,"class":name,"cap":cap,"candidates":width,
                        "halving":arm(&halving),"race_one_warmup":{"evaluations":race_one.evaluations,"wall_us":race_one.wall_us,"race":race_one.race},"race_two_ended":arm(&race_two),
                        "injection":if let Some(r) = &injected_run { let mut v = injection; v["agrees"] = (r.action == reference.action).into(); v["regret"] = regret(r.action).into(); v } else { Value::Null },
                        "reference":{"action":ActionRecord::new(reference.action, reference.score),"evaluations":reference.evaluations,"wall_us":reference.wall_us},
                        "price_worlds":price_worlds});
                    let mut w = rows.lock().unwrap();
                    writeln!(w, "{row}")?;
                    w.flush()?;
                }
                Ok(())
            }));
        }
        let serving = broker.serve_leaf(&mut device).map_err(anyhow::Error::msg)?;
        for h in handles {
            h.join().map_err(|_| anyhow::anyhow!("race-check worker panicked"))??;
        }
        Ok(serving)
    })?;
    let report = json!({"schema":"race-check-v1","positions":todo.len(),"elapsed_seconds":start.elapsed().as_secs_f64(),
        "checkpoint":factual::digest(Path::new(checkpoint))?,"binary":factual::digest(&std::env::current_exe()?)?,"broker":serving,
        "workers":workers,"batch":batch,"threads":threads,"price_worlds":price_worlds});
    write_json(&out.join("race-check-receipt.json"), &report)?;
    println!("{report}");
    Ok(())
}
