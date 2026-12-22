//! Run both legs of a fixed pair, or a single restored suffix, on independent
//! game threads. Each checkpoint has one CUDA owner and one queue.
use super::*;
use crab_arena::stage2_broker::{Broker, Client};
use crab_inference::spatial::{Precision, leaf::LeafCritic};
use std::{
    collections::{BTreeMap, BTreeSet},
    sync::{
        Mutex,
        atomic::{AtomicBool, AtomicUsize, Ordering},
        mpsc,
    },
    thread,
};

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Batch {
    games_in_flight: usize,
    rollout_workers: Option<usize>,
    jobs: Vec<Files>,
    /// Requests to play a second time into their own outputs. Each must repeat
    /// a job's request, and the two receipts must agree outside their timings.
    #[serde(default)]
    canaries: Vec<Files>,
    /// Allows a rollout pool that differs from the request's worker count.
    #[serde(default)]
    qualification: bool,
    #[serde(default)]
    resume: bool,
    /// Seconds a turn may run before its game is rejected, for a batch that
    /// shares the machine at low priority. Stamped on every receipt it changes.
    watchdog_seconds: Option<u64>,
}

#[derive(Clone, PartialEq, serde::Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Files {
    request: PathBuf,
    output: PathBuf,
}

struct Job {
    req: Request,
    digest: String,
    output: PathBuf,
    games: Mutex<Vec<Option<Game>>>,
}

struct AbortOnPanic<'a>(&'a AtomicBool);

impl Drop for AbortOnPanic<'_> {
    fn drop(&mut self) {
        if thread::panicking() {
            self.0.store(true, Ordering::Release);
        }
    }
}

fn read_job(files: Files) -> Result<Job> {
    let data = fs::read(&files.request)?;
    let req: Request = serde_json::from_slice(&data)?;
    validate(&req)?;
    // A named model that is not there, or not the pinned file, is exit 4,
    // before the batch reads anything else.
    for actor in &req.actors {
        validate_actor(actor)?;
        if let Some(model) = &actor.model {
            crab_arena::weights::verified_model(&model.path, &model.sha256, "the actor's model")?;
        }
    }
    let games = (0..leg_count(&req)).map(|_| None).collect();
    Ok(Job {
        req,
        games: Mutex::new(games),
        digest: arena_record::hash(&data),
        output: files.output,
    })
}

fn receipt_without_times(path: &Path) -> Result<serde_json::Value> {
    let mut r: serde_json::Value = serde_json::from_slice(&fs::read(path)?)?;
    for game in r["games"].as_array_mut().context("missing games")? {
        game.as_object_mut().context("game")?.remove("wall_ns");
        for turn in game["turns"].as_array_mut().context("missing turns")? {
            let t = turn.as_object_mut().context("turn")?;
            for key in ["elapsed_ns", "cpu_ns", "dispatch_unix_ms"] {
                t.remove(key);
            }
        }
    }
    Ok(r)
}

/// Job order with the repeats spread among the primary games. A repeat keeps
/// its receipt index, `primary + i`.
fn spread_repeats(primary: usize, repeats: usize) -> Vec<usize> {
    let mut order: Vec<_> = (0..primary).collect();
    for i in (0..repeats).rev() {
        let after = ((i + 1) * primary).div_ceil(repeats + 1);
        order.insert(after, primary + i);
    }
    order
}

pub fn run(args: &[String]) -> Result<()> {
    let [input, output] = args else {
        anyhow::bail!("fixed-pair-batch MANIFEST.json SERVING.json");
    };
    let start = Instant::now();
    ensure!(
        !Path::new(output).try_exists()?,
        "serving receipt already exists"
    );
    let batch: Batch = serde_json::from_slice(&fs::read(input)?)?;
    ensure!(
        !batch.jobs.is_empty() && batch.games_in_flight > 0,
        "empty batch"
    );
    let primary = batch.jobs.len();
    let canaries = batch.canaries;
    let canary_indices = canaries
        .iter()
        .map(|c| {
            batch
                .jobs
                .iter()
                .position(|job| job.request == c.request)
                .with_context(|| format!("canary repeats no job: {}", c.request.display()))
        })
        .collect::<Result<Vec<usize>>>()?;
    let jobs = batch
        .jobs
        .into_iter()
        .chain(canaries.iter().cloned())
        .map(read_job)
        .collect::<Result<Vec<_>>>()?;
    let mut execution = execution("broker")?;
    let watchdog = batch.watchdog_seconds.map_or(WATCHDOG, Duration::from_secs);
    ensure!(watchdog >= WATCHDOG, "the work watchdog can only be raised");
    if watchdog != WATCHDOG {
        execution["watchdog_seconds"] = watchdog.as_secs().into();
    }
    let first = &jobs[0].req;
    let lex = Kwg::from_bytes(&first.kwg.read()?).map_err(anyhow::Error::msg)?;
    lex.word_map();
    let klv = Klv::from_bytes(&first.klv.read()?).map_err(anyhow::Error::msg)?;
    let mut verified = BTreeSet::from([
        (&first.kwg.path, &first.kwg.sha256),
        (&first.klv.path, &first.klv.sha256),
    ]);
    let mut models = BTreeMap::new();
    let mut outputs = BTreeSet::from([Path::new(output)]);
    let mut tasks = Vec::new();
    for index in spread_repeats(primary, canaries.len()) {
        let job = &jobs[index];
        ensure!(outputs.insert(&job.output), "duplicate output");
        let req = &job.req;
        ensure!(
            req.workers == first.workers
                && req.kwg.sha256 == first.kwg.sha256
                && req.klv.sha256 == first.klv.sha256,
            "incompatible fixed requests"
        );
        // Verify all supplied paths even when two names claim the same digest.
        // (The models were verified as the jobs were read.)
        for asset in [&req.kwg, &req.klv] {
            if verified.insert((&asset.path, &asset.sha256)) {
                ensure!(
                    crab_arena::factual::digest(&asset.path)? == asset.sha256,
                    "asset digest mismatch: {}",
                    asset.path.display()
                );
            }
        }
        for actor in &req.actors {
            validate_actor(actor)?;
            if let Some(model) = &actor.model {
                models.entry(&model.sha256).or_insert(model);
            }
        }
        if job.output.try_exists()? {
            ensure!(
                batch.resume,
                "pair receipt exists: {}",
                job.output.display()
            );
            let prior: serde_json::Value = serde_json::from_slice(&fs::read(&job.output)?)?;
            ensure!(
                prior["execution"] == execution
                    && prior["request_sha256"] == job.digest
                    && prior["seed"] == req.seed
                    && prior["fallbacks"] == 0
                    && prior["forfeits"] == 0
                    && prior["games"]
                        .as_array()
                        .is_some_and(|g| g.len() == leg_count(req)),
                "resume receipt mismatch: {}",
                job.output.display()
            );
        } else {
            tasks.extend((0..leg_count(req)).map(|leg| (index, leg)));
        }
    }
    ensure!(
        models.len() <= 2,
        "one comparison can load at most two checkpoints"
    );
    let n = batch.games_in_flight.min(tasks.len());
    let rollout_workers = batch.rollout_workers.unwrap_or(first.workers);
    ensure!(
        batch.qualification || rollout_workers == first.workers,
        "production rollout_workers must match the request's workers"
    );
    ensure!(
        (1..=12).contains(&rollout_workers),
        "invalid rollout worker count"
    );
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(rollout_workers)
        .build()?;
    let next = AtomicUsize::new(0);
    let abort = AtomicBool::new(false);
    let game_count = tasks.len();
    let (stats, game_seconds) = if tasks.is_empty() {
        (BTreeMap::new(), 0.0)
    } else {
        thread::scope(|scope| -> Result<_> {
            let mut owners = Vec::new();
            let mut clients: Vec<BTreeMap<&str, (Client<LeafCriticInput>, bool)>> =
                (0..n).map(|_| BTreeMap::new()).collect();
            for (sha, asset) in models {
                let (broker, lanes) = Broker::new(n, FIXED_BATCH).map_err(anyhow::Error::msg)?;
                let (ready, rx) = mpsc::channel();
                owners.push((
                    sha,
                    scope.spawn(move || -> Result<_> {
                        let model = crab_arena::weights::load_model(&asset.path, "the actor's model", |p| {
                            LeafCritic::load(p, Precision::F16).map_err(anyhow::Error::msg)
                        })?;
                        let supports_empty = model.is_v2();
                        let mut device =
                            LeafSlots::new(model, FIXED_BATCH).map_err(anyhow::Error::msg)?;
                        device.use_fixed_shape();
                        device.prime_workspace().map_err(anyhow::Error::msg)?;
                        ready.send(supports_empty)?;
                        broker.serve(&mut device).map_err(anyhow::Error::msg)
                    }),
                ));
                let supports_empty = match rx.recv() {
                    Ok(value) => value,
                    Err(_) => {
                        let (_, owner) = owners.pop().unwrap();
                        owner
                            .join()
                            .map_err(|_| anyhow::anyhow!("scorer startup panicked"))??;
                        anyhow::bail!("scorer disconnected at startup");
                    }
                };
                for (client, set) in lanes.into_iter().zip(&mut clients) {
                    set.insert(sha, (client, supports_empty));
                }
            }
            let game_start = Instant::now();
            let mut games = Vec::new();
            for lanes in clients {
                let (jobs, tasks, next, lex, klv, pool) = (&jobs, &tasks, &next, &lex, &klv, &pool);
                let (abort, execution) = (&abort, &execution);
                games.push(scope.spawn(move || -> Result<()> {
                    let _on_panic = AbortOnPanic(abort);
                    let mut scorers = BTreeMap::new();
                    for (sha, (lane, supports_empty)) in lanes {
                        let actor = spatial_leaf::Actor::brokered(lane, FIXED_BATCH, supports_empty)?;
                        scorers.insert(sha, Rc::new(RefCell::new(actor)));
                    }
                    while !abort.load(Ordering::Acquire)
                        && let Some(&(index, leg)) = tasks.get(next.fetch_add(1, Ordering::Relaxed))
                    {
                        let job = &jobs[index];
                        let play = || -> Result<()> {
                            let make_engine = |config| {
                                Engine::with_model(config, |asset, _, _| {
                                    scorers
                                        .get(asset.sha256.as_str())
                                        .cloned()
                                        .context("missing model broker")
                                })
                            };
                            let [a, b] = job.req.actors.clone();
                            let mut engines = [make_engine(a)?, make_engine(b)?];
                            let game = play_leg(&job.req, leg, lex, klv, pool, &mut engines, watchdog)?;
                            let mut slots = job
                                .games
                                .lock()
                                .map_err(|_| anyhow::anyhow!("game assembly panicked"))?;
                            slots[leg] = Some(game);
                            if slots.iter().all(Option::is_some) {
                                let complete =
                                    slots.iter_mut().map(|g| g.take().unwrap()).collect();
                                publish_games(
                                    &job.output,
                                    &job.req,
                                    &job.digest,
                                    complete,
                                    execution,
                                )?;
                            }
                            Ok(())
                        };
                        if let Err(e) = play() {
                            abort.store(true, Ordering::Release);
                            eprintln!(
                                "fixed-pair-batch failed: seed={} leg={leg} {e:#}",
                                job.req.seed
                            );
                            return Err(e);
                        }
                    }
                    Ok(())
                }));
            }
            // Join every owner even if a game failed so a CUDA error reaches the caller.
            let results = games
                .into_iter()
                .map(|h| {
                    h.join()
                        .map_err(|_| anyhow::anyhow!("game worker panicked"))?
                })
                .collect::<Result<Vec<()>>>();
            let game_seconds = game_start.elapsed().as_secs_f64();
            let mut stats = BTreeMap::new();
            for (sha, handle) in owners {
                stats.insert(
                    sha,
                    handle
                        .join()
                        .map_err(|_| anyhow::anyhow!("scorer panicked"))??,
                );
            }
            results?;
            Ok((stats, game_seconds))
        })?
    };
    for (&i, repeated) in canary_indices.iter().zip(&canaries) {
        ensure!(
            receipt_without_times(&jobs[i].output)? == receipt_without_times(&repeated.output)?,
            "duplicate fixed request disagrees: {}",
            repeated.output.display()
        );
    }
    publish(
        Path::new(output),
        &json!({
            "schema":"crab-fixed-pair-serving-v1","games":game_count,"requests":primary,"canaries":canaries,"resumed":batch.resume,
            "games_in_flight":n,"rollout_workers":rollout_workers,"game_seconds":game_seconds,
            "execution":execution,"elapsed_seconds":start.elapsed().as_secs_f64(),"models":stats,
        }),
    )
}
