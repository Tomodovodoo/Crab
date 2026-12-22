//! One player's move on every panel position, searched through one shared
//! scorer with many positions in flight. Choices are cached per player and
//! panel, one line per position, so the control is searched once and an
//! interrupted run resumes.
use super::*;
use crate::{crab::render_row, spatial_leaf};
use crab_arena::stage2_broker::{Broker, Client};
use crab_inference::spatial::{Precision, leaf::{LeafCritic, LeafCriticInput, LeafSlots}};
use std::{
    collections::BTreeMap,
    io::Write,
    sync::{Mutex, atomic::{AtomicBool, AtomicUsize, Ordering}, mpsc},
    thread,
    time::{Duration, Instant},
};

/// Every fixed-work scorer pads its packets to this many rows.
const FIXED_BATCH: usize = 128;

pub struct Shared<'a> {
    pub panel: &'a Panel,
    pub panel_sha256: &'a str,
    pub kwg_sha256: &'a str,
    pub klv_sha256: &'a str,
    pub lex: &'a Kwg,
    pub klv: &'a Klv,
    pub cache: &'a Path,
    pub binary: &'a str,
    pub accepted: &'a [String],
    pub in_flight: usize,
    pub rollout_workers: usize,
}

#[derive(Clone, Serialize, Deserialize, Debug)]
pub struct Chosen {
    pub id: String,
    pub action: Move,
    pub score: i32,
    pub row: String,
    pub trace: String,
    pub ms: u32,
    pub binary: String,
}

pub struct Run {
    pub key: String,
    pub records: BTreeMap<String, Chosen>,
    /// Positions searched by this call. The rest came from the cache.
    pub searched: usize,
    pub seconds: f64,
    pub device: Option<serde_json::Value>,
    /// Every binary that searched a record this comparison uses.
    pub binaries: Vec<String>,
}

/// What a cached choice depends on. The binary is recorded on each line
/// instead, and checked on reuse.
pub(super) fn settings(player: &PlayerSpec, panel: &str, kwg: &str, klv: &str) -> serde_json::Value {
    let mut settings = json!({"schema": "crab-decision-choices-v1", "panel_sha256": panel, "kwg_sha256": kwg, "klv_sha256": klv,
        "model_sha256": player.model.sha256, "allocator": player.allocator, "field_size": player.field_size,
        "depth": player.depth, "leaves": player.leaves.bands(), "score_empty": player.score_empty,
        "seed_salt": player.seed_salt, "precision": "fp16", "batch": FIXED_BATCH});
    // A greedy-reply player keeps the key it had before reply search existed.
    if player.reply_k != 1 || player.net_budget() {
        settings["reply_k"] = player.reply_k.into();
        settings["reply_plies"] = player.reply_plies.clone().into();
        if let Some(width) = player.reply_later_k.filter(|&k| k != player.reply_k) {
            settings["reply_later_k"] = width.into();
        }
        if player.reply_plies == "tree-low-bag" {
            settings["response_k"] = player.reply().expect("validated player").response_k.into();
        }
        settings["unit"] = if player.net_budget() { "net-evaluations" } else { "branch-leaves" }.into();
    }
    if let Some(ms) = player.wall_ms { settings["wall_ms"] = ms.into(); }
    if let Some(schedule) = player.depth_schedule { settings["depth_schedule"] = json!(schedule); }
    if player.reply_field != "static" {
        settings["reply_field"] = player.reply_field.clone().into();
    }
    settings
}

pub(super) fn key(settings: &serde_json::Value) -> String {
    arena_record::hash(settings.to_string().as_bytes())
}

pub fn choices(shared: &Shared, player: &PlayerSpec) -> Result<Run> {
    let mut settings = settings(player, shared.panel_sha256, shared.kwg_sha256, shared.klv_sha256);
    if player.wall_ms.is_some() {
        settings["in_flight"] = shared.in_flight.into();
        settings["rollout_workers"] = shared.rollout_workers.into();
    }
    let key = key(&settings);
    fs::create_dir_all(shared.cache)?;
    let stamp = shared.cache.join(format!("{key}.settings.json"));
    if !stamp.exists() {
        publish(&stamp, &settings)?;
    }
    let lines = shared.cache.join(format!("{key}.jsonl"));
    let mut records = BTreeMap::new();
    if lines.exists() {
        for line in fs::read_to_string(&lines)?.lines().filter(|l| !l.trim().is_empty()) {
            let row: Chosen = serde_json::from_str(line)?;
            records.insert(row.id.clone(), row);
        }
    }
    let wanted: std::collections::BTreeSet<&str> = shared.panel.positions.iter().map(|p| p.id.as_str()).collect();
    records.retain(|id, _| wanted.contains(id.as_str()));
    for row in records.values() {
        ensure!(row.binary == shared.binary || shared.accepted.contains(&row.binary),
            "cached choices {key} were searched by binary {}: list it in reuse_choices_from_binaries or clear the cache file",
            row.binary);
    }
    let missing: Vec<&Position> = shared.panel.positions.iter().filter(|p| !records.contains_key(&p.id)).collect();
    let (searched, mut seconds, mut device) = (missing.len(), 0., None);
    if !missing.is_empty() {
        let start = Instant::now();
        let (fresh, stats) = search(shared, player, &missing, &lines)?;
        seconds = start.elapsed().as_secs_f64();
        device = Some(stats);
        records.extend(fresh.into_iter().map(|row| (row.id.clone(), row)));
    }
    ensure!(records.len() == shared.panel.positions.len(), "choices do not cover the panel");
    let mut binaries: Vec<String> = records.values().map(|r| r.binary.clone()).collect();
    binaries.sort();
    binaries.dedup();
    Ok(Run { key, records, searched, seconds, device, binaries })
}

struct AbortOnPanic<'a>(&'a AtomicBool);
impl Drop for AbortOnPanic<'_> {
    fn drop(&mut self) {
        if thread::panicking() {
            self.0.store(true, Ordering::Release);
        }
    }
}

pub(super) type Searcher = spatial_leaf::Actor<Client<LeafCriticInput>>;

/// Load `model` on one scorer thread and run `work` on `n` threads, each with
/// its own search actor on that scorer. `work` takes tasks until it runs out
/// or the flag it is given is set, which happens when any thread fails.
/// Returns the scorer's serving statistics.
pub(super) fn with_scorer(model: &Asset, n: usize,
    work: impl Fn(&mut Searcher, &AtomicBool) -> Result<()> + Sync) -> Result<serde_json::Value> {
    for flag in crab_inference::spatial::LIVE_KERNELS {
        ensure!(crab_inference::spatial::live_kernel(flag), "live kernel {flag} must be enabled");
    }
    crab_arena::weights::verified_model(&model.path, &model.sha256, "the checkpoint")?;
    let abort = AtomicBool::new(false);
    thread::scope(|scope| -> Result<_> {
        let (broker, lanes) = Broker::<LeafCriticInput>::new(n, FIXED_BATCH).map_err(anyhow::Error::msg)?;
        let (ready, rx) = mpsc::channel();
        let path = &model.path;
        let owner = scope.spawn(move || -> Result<_> {
            let model = crab_arena::weights::load_model(path, "the checkpoint", |p| LeafCritic::load(p, Precision::F16).map_err(anyhow::Error::msg))?;
            let supports_empty = model.is_v2();
            let mut device = LeafSlots::new(model, FIXED_BATCH).map_err(anyhow::Error::msg)?;
            device.use_fixed_shape();
            device.prime_workspace().map_err(anyhow::Error::msg)?;
            ready.send(supports_empty)?;
            broker.serve(&mut device).map_err(anyhow::Error::msg)
        });
        let supports_empty = match rx.recv() {
            Ok(value) => value,
            Err(_) => {
                owner.join().map_err(|_| anyhow::anyhow!("scorer startup panicked"))??;
                anyhow::bail!("scorer disconnected at startup");
            }
        };
        let mut workers = vec![];
        for lane in lanes {
            let (abort, work) = (&abort, &work);
            workers.push(scope.spawn(move || -> Result<()> {
                let _on_panic = AbortOnPanic(abort);
                let mut actor = spatial_leaf::Actor::brokered(lane, FIXED_BATCH, supports_empty)?;
                let done = work(&mut actor, abort);
                if let Err(e) = &done {
                    abort.store(true, Ordering::Release);
                    eprintln!("decision-ruler: search failed: {e:#}");
                }
                done
            }));
        }
        // Join the owner even if a search failed so a CUDA error reaches the caller.
        let results = workers.into_iter()
            .map(|h| h.join().map_err(|_| anyhow::anyhow!("search worker panicked"))?)
            .collect::<Result<Vec<()>>>();
        let stats = owner.join().map_err(|_| anyhow::anyhow!("scorer panicked"))??;
        results?;
        Ok(serde_json::to_value(stats)?)
    })
}

fn search(shared: &Shared, player: &PlayerSpec, missing: &[&Position], lines: &Path)
    -> Result<(Vec<Chosen>, serde_json::Value)> {
    let n = shared.in_flight.min(missing.len());
    let pool = rayon::ThreadPoolBuilder::new().num_threads(shared.rollout_workers).build()?;
    let log = Mutex::new(fs::OpenOptions::new().create(true).append(true).open(lines)?);
    let next = AtomicUsize::new(0);
    let done = Mutex::new(Vec::with_capacity(missing.len()));
    let stats = with_scorer(&player.model, n, |actor, abort| {
        while !abort.load(Ordering::Acquire)
            && let Some(position) = missing.get(next.fetch_add(1, Ordering::Relaxed))
        {
            let root = Root::restore(position, shared.lex)?;
            let seed = search_seed(shared.panel_sha256, &position.id, player.seed_salt);
            let tick = Instant::now();
            let (choice, trace) = if let Some(ms) = player.wall_ms {
                actor.greedy_clocked(shared.lex, shared.klv, &root.view, &root.public, seed,
                    tick + Duration::from_millis(ms), &pool, player.search(position.band))
            } else {
                actor.fixed_with_reply(shared.lex, shared.klv, &root.view, &root.public, seed,
                    tick + Duration::from_secs(600), &pool, player.search(position.band), player.reply()?, player.net_budget())
            }
                .with_context(|| format!("searching {}", position.id))?;
            let row = Chosen { id: position.id.clone(), action: choice.action.into(), score: choice.score,
                row: render_row(choice.action, choice.score, "").trim_end_matches(" []").to_owned(),
                trace, ms: tick.elapsed().as_millis() as u32, binary: shared.binary.to_owned() };
            let mut line = serde_json::to_string(&row)?;
            line.push('\n');
            log.lock().map_err(|_| anyhow::anyhow!("choice log poisoned"))?.write_all(line.as_bytes())?;
            done.lock().map_err(|_| anyhow::anyhow!("choice list poisoned"))?.push(row);
        }
        Ok(())
    })?;
    log.lock().map_err(|_| anyhow::anyhow!("choice log poisoned"))?.sync_all()?;
    Ok((done.into_inner().map_err(|_| anyhow::anyhow!("choice list poisoned"))?, stats))
}
