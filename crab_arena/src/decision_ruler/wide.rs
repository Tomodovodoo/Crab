//! Price the whole static field at recorded turns with the hybrid's own
//! rollouts: four plies with K4/2/2 replies at bags 15 and above, six greedy
//! plies at 8 to 14. No arm is cut, so every candidate is played on the same
//! worlds and the return of every world is kept.
use super::*;
use crab_arena::stage2_broker::{Broker, Client};
use crab_core::player::{
    Candidate,
    cutoff::{self, greedy::{Horizon, Scorer, reply::ReplyPlies, teacher}},
};
use crab_inference::spatial::{Precision, leaf::{LeafCritic, LeafCriticInput, LeafSlots}};
use std::{
    collections::BTreeSet,
    io::{Seek, SeekFrom, Write},
    sync::{Mutex, atomic::{AtomicBool, AtomicUsize, Ordering}, mpsc},
    time::{Duration, Instant},
};

pub const SCHEMA: &str = "crab-wide-labels-v1";
const FIELD: usize = 64;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Prepare {
    kwg: Asset,
    roots: Vec<Source>,
}

/// A recorded turn, from a clocked pair or from a self-play game.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Source {
    panel: String,
    split: String,
    path: PathBuf,
    sha256: String,
    /// The pair's leg. Self-play has none.
    leg: Option<usize>,
    ply: usize,
    /// Worlds for the whole field, and fresh worlds for the leaders after it.
    worlds: usize,
    refine: usize,
}

#[derive(Serialize, Deserialize, Clone)]
struct Recorded {
    player: String,
    act: Move,
    score: i32,
    /// The search's own counters. Null for self-play turns without them.
    rollouts: Option<u64>,
    rounds: Option<u64>,
    /// Self-play only: zero when the turn played its search leader.
    explore_rank: Option<u64>,
}

#[derive(Serialize, Deserialize, Clone)]
struct Job {
    position: Position,
    panel: String,
    split: String,
    leg: Option<usize>,
    recorded: Recorded,
    worlds: usize,
    refine: usize,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Plan {
    kwg: Asset,
    klv: Asset,
    /// Omit it for the CPU stand-in, which returns the native cutoff value.
    model: Option<Asset>,
    jobs: Asset,
    in_flight: usize,
    workers: usize,
    /// Depth study only: price at this many plies in every band, with the
    /// band's own reply rule. Absent keeps the hybrid's depth.
    #[serde(default)]
    plies: Option<usize>,
    /// Depth study only: a fresh deal stream named by this salt.
    #[serde(default)]
    salt: Option<String>,
}

fn counter(row: &str, name: &str) -> Option<u64> {
    row.split([' ', '[', ']']).find_map(|x| x.strip_prefix(name)?.strip_prefix('=')?.parse().ok())
}

/// The referee lists a placement's tiles in any order. The generator packs
/// them by square, which `prepare_one` checks by playing the result.
fn generator_move(mv: &crab_core::referee::Action) -> Move {
    use crab_core::referee::Action as Played;
    match mv {
        Played::Pass => Move::Pass,
        Played::Exchange(tiles) => Move::Exchange(*tiles),
        Played::Place(tiles) => {
            let mut slots: Vec<u16> = tiles.iter()
                .map(|p| (u16::from(p.square) + 1) << 6 | u16::from(p.tile.letter) | u16::from(p.tile.blank) << 5)
                .collect();
            slots.sort_unstable();
            Move::Place(std::array::from_fn(|i| slots.get(i).copied().unwrap_or(0)))
        }
    }
}

fn prepare_one(s: &Source, lex: &Kwg) -> Result<Job> {
    let data = fs::read(&s.path)?;
    ensure!(arena_record::hash(&data) == s.sha256, "record changed: {}", s.path.display());
    // (move, score, player, counters) up to and including the wanted turn.
    let mut moves: Vec<(Move, i32)> = vec![];
    let (seed, recorded, expected) = if let Some(leg) = s.leg {
        let m: crate::Match = serde_json::from_slice(&data)?;
        let turns = &m.games.get(leg).context("leg missing")?.turns;
        let turn = turns.get(s.ply).context("turn missing")?;
        let mut game = Referee::new(m.seed);
        for t in &turns[..=s.ply] {
            let board = game.observation(Seat::First).public.board;
            let (mv, points) = crate::action(t.row.as_deref().context("missing move")?, &board, false)?;
            moves.push((generator_move(&mv), points));
            ensure!(game.play(mv, |w| lex.contains_word(w)) == Ok(points), "illegal transcript");
        }
        let row = turn.row.as_deref().unwrap();
        let &(act, score) = moves.last().unwrap();
        (m.seed, Recorded { player: m.players[turn.actor].clone(), act, score,
            rollouts: counter(row, "rollouts"), rounds: counter(row, "crab-rounds"), explore_rank: None },
            Some((turn.bag_count, turn.cgp.clone())))
    } else {
        let turns = std::str::from_utf8(&data)?.lines().take(s.ply + 1)
            .map(serde_json::from_str).collect::<Result<Vec<serde_json::Value>, _>>()?;
        ensure!(turns.len() == s.ply + 1);
        for t in &turns {
            moves.push(panel::recorded_move(t)?.context("missing recorded move")?);
        }
        let t = &turns[s.ply];
        let &(act, score) = moves.last().unwrap();
        (t["seed"].as_u64().context("missing seed")?, Recorded { player: "self-play".into(), act, score,
            rollouts: t["selection_rollouts"].as_u64(), rounds: None, explore_rank: t["explore_rank"].as_u64() }, None)
    };
    moves.pop();
    let mut game = Referee::new(seed);
    for &(mv, score) in &moves {
        let mv = crab_core::referee::Action::try_from(Action::from(mv)).map_err(anyhow::Error::msg)?;
        ensure!(game.play(mv, |w| lex.contains_word(w)) == Ok(score), "replay differs");
    }
    let root = Root::of(&game);
    let cgp = arena_record::cgp(&root.public, &arena_record::rack(root.view.rack));
    ensure!(expected.is_none_or(|(bag, text)| bag == root.bag && text == cgp), "restored another turn");
    ensure!(root.bag >= 8 && s.worlds >= 2);
    let id = s.leg.map_or_else(|| format!("{seed}/{}", s.ply), |leg| format!("{seed}/{leg}/{}", s.ply));
    let position = Position { id, game: seed, source: 0, ply: s.ply, bag: root.bag, band: band(root.bag), cgp, prefix: moves };
    Ok(Job { position, panel: s.panel.clone(), split: s.split.clone(), leg: s.leg, recorded, worlds: s.worlds, refine: s.refine })
}

pub fn prepare(request: &Path, out: &Path) -> Result<()> {
    use rayon::prelude::*;
    let req: Prepare = serde_json::from_slice(&fs::read(request)?)?;
    let lex = Kwg::from_bytes(&req.kwg.read()?).map_err(anyhow::Error::msg)?;
    lex.word_map();
    let jobs = req.roots.par_iter()
        .map(|s| prepare_one(s, &lex).with_context(|| format!("{} ply {}", s.path.display(), s.ply)))
        .collect::<Result<Vec<_>>>()?;
    let ids: BTreeSet<_> = jobs.iter().map(|j| &j.position.id).collect();
    ensure!(ids.len() == jobs.len(), "duplicate turns");
    publish(out, &jobs)?;
    println!("{} turns sha256={}", jobs.len(), crab_arena::factual::digest(out)?);
    Ok(())
}

/// One row for the scorer, with the native value kept for the CPU stand-in.
/// Values are in the last mover's orientation.
#[derive(Clone)]
struct Row {
    input: LeafCriticInput,
    /// A reply being chosen. Only match points are needed there.
    reply: bool,
    native: [f32; 2],
}

trait Price {
    fn price(&mut self, rows: &[Row]) -> Result<Vec<[f32; 2]>, String>;
}

struct Native;
impl Price for Native {
    fn price(&mut self, rows: &[Row]) -> Result<Vec<[f32; 2]>, String> {
        Ok(rows.iter().map(|r| r.native).collect())
    }
}

impl Price for Client<LeafCriticInput> {
    fn price(&mut self, rows: &[Row]) -> Result<Vec<[f32; 2]>, String> {
        let inputs: Vec<_> = rows.iter().map(|r| r.input.clone()).collect();
        if rows.iter().any(|r| !r.reply) {
            return Ok(self.predict_distributions(&inputs)?.iter().map(|p| [p.mp, p.spread]).collect());
        }
        // Keep both lanes busy while the replies of one ply are scored.
        let chunks: Vec<_> = inputs.chunks(128).collect();
        let mut out = Vec::with_capacity(rows.len());
        for (i, chunk) in chunks.iter().enumerate() {
            if i >= 2 {
                self.collect(i % 2, &mut out)?;
            }
            self.submit(i % 2, chunk)?;
        }
        for i in chunks.len().saturating_sub(2)..chunks.len() {
            self.collect(i % 2, &mut out)?;
        }
        Ok(out.into_iter().map(|mp| [mp, f32::NAN]).collect())
    }
}

fn rule(bag: usize, plies: Option<usize>) -> (Horizon, ReplySearch) {
    let (depth, reply) = crate::spatial_leaf::hybrid_policy(bag);
    (match (plies, depth) { (Some(n), _) => Horizon::Plies(n), (_, 4) => Horizon::FourFromBag(0), _ => Horizon::Six }, reply)
}

/// World-major returns of `arms` on one deal stream, root mover's orientation.
struct Block {
    worlds: usize,
    arms: usize,
    mp: Vec<f32>,
    spread: Vec<f32>,
}

impl Block {
    fn stats(&self, values: &[f32], arm: usize) -> [f64; 2] {
        let n = self.worlds as f64;
        let column = || values[arm..].iter().step_by(self.arms).map(|&x| f64::from(x));
        let mean = column().sum::<f64>() / n;
        let var = column().map(|x| (x - mean).powi(2)).sum::<f64>() / (n - 1.);
        [mean, (var / n).sqrt()]
    }
}

#[allow(clippy::too_many_arguments)]
fn block(lex: &Kwg, klv: &Klv, root: &Root, arms: &[Candidate], seed: u64, worlds: usize, plies: Option<usize>,
    pool: &rayon::ThreadPool, scorer: &mut dyn Price) -> Result<Block> {
    let (horizon, reply) = rule(root.bag, plies);
    let returns = teacher::reply_worlds(lex, klv, &root.view, arms, [0; 27], seed, worlds, horizon,
        crate::spatial_leaf::exchanges(&root.public), reply, pool, Instant::now() + Duration::from_secs(3600),
        |leaf| Row { reply: leaf.public_choice, native: [leaf.native_mp, leaf.native_spread],
            input: LeafCriticInput::from_leaf(leaf) },
        |rows| scorer.price(rows), |p| f64::from(p[0])).map_err(anyhow::Error::msg)?;
    ensure!(returns.len() == worlds * arms.len());
    let (mut mp, mut spread) = (Vec::with_capacity(returns.len()), Vec::with_capacity(returns.len()));
    for r in returns {
        let [p, s] = match r {
            teacher::Return::Settled(s) => [(s.signum() + 1) as f32 / 2., s as f32],
            teacher::Return::Leaf { input: p, last_is_root: true } => p,
            teacher::Return::Leaf { input: [p, s], last_is_root: false } => [1. - p, -s],
        };
        ensure!((0. ..=1.).contains(&p) && s.is_finite(), "invalid return");
        mp.push(p);
        spread.push(s);
    }
    Ok(Block { worlds, arms: arms.len(), mp, spread })
}

/// The leaders worth a second look, in field order: the ten best means, the
/// best of each static prefix the report asks about and the recorded move.
fn leaders(first: &Block, recorded: Option<usize>) -> Vec<usize> {
    let mean: Vec<f64> = (0..first.arms).map(|i| first.stats(&first.mp, i)[0]).collect();
    let mut order: Vec<usize> = (0..first.arms).collect();
    order.sort_by(|&a, &b| mean[b].total_cmp(&mean[a]).then(a.cmp(&b)));
    let mut keep: BTreeSet<usize> = order.iter().copied().take(10).collect();
    for k in [1, 2, 4, 8, 12, 16, 32] {
        keep.extend(order.iter().copied().find(|&i| i < k));
    }
    keep.extend(recorded);
    keep.into_iter().collect()
}

struct Output {
    values: fs::File,
    index: fs::File,
    at: u64,
}

impl Output {
    /// Finished roots are kept. Values past the last index row came from an
    /// interrupted write and are dropped.
    fn open(dir: &Path) -> Result<(Self, BTreeSet<String>)> {
        fs::create_dir_all(dir)?;
        let open = |name: &str| fs::OpenOptions::new().create(true).truncate(false).read(true).write(true).open(dir.join(name));
        let (mut values, mut index) = (open("values.f32")?, open("index.jsonl")?);
        let text = fs::read_to_string(dir.join("index.jsonl"))?;
        let whole = text.rfind('\n').map_or(0, |i| i + 1);
        let (mut done, mut at) = (BTreeSet::new(), 0);
        for line in text[..whole].lines() {
            let row: serde_json::Value = serde_json::from_str(line)?;
            done.insert(row["id"].as_str().context("index id")?.to_owned());
            at = row["end"].as_u64().context("index end")?;
        }
        ensure!(values.metadata()?.len() >= at, "values are shorter than their index");
        values.set_len(at)?;
        index.set_len(whole as u64)?;
        values.seek(SeekFrom::End(0))?;
        index.seek(SeekFrom::End(0))?;
        Ok((Self { values, index, at }, done))
    }

    fn push(&mut self, blocks: &[(&str, u64, Vec<usize>, Block)], mut row: serde_json::Value) -> Result<()> {
        let mut list = vec![];
        for (name, seed, arms, b) in blocks {
            let bytes: Vec<u8> = b.mp.iter().chain(&b.spread).flat_map(|x| x.to_le_bytes()).collect();
            self.values.write_all(&bytes)?;
            let stats: Vec<_> = (0..b.arms).map(|i| {
                let ([mp, mp_se], [spread, spread_se]) = (b.stats(&b.mp, i), b.stats(&b.spread, i));
                json!({"arm": arms[i], "mp": mp, "mp_se": mp_se, "spread": spread, "spread_se": spread_se})
            }).collect();
            list.push(json!({"stage": name, "deal_seed": seed, "worlds": b.worlds, "arms": stats,
                "mp_offset": self.at, "spread_offset": self.at + 4 * b.mp.len() as u64}));
            self.at += bytes.len() as u64;
        }
        self.values.sync_data()?;
        row["blocks"] = json!(list);
        row["end"] = json!(self.at);
        writeln!(self.index, "{row}")?;
        self.index.flush()?;
        Ok(())
    }
}

struct Assets<'a> {
    lex: &'a Kwg,
    klv: &'a Klv,
    pool: &'a rayon::ThreadPool,
    model: &'a str,
    binary: &'a str,
    plies: Option<usize>,
    salt: Option<&'a str>,
}

fn label(cx: &Assets, job: &Job, scorer: &mut dyn Price, out: &Mutex<Output>) -> Result<()> {
    let start = Instant::now();
    let root = Root::restore(&job.position, cx.lex)?;
    let mut arms = cutoff::deep_candidates(cx.lex, cx.klv, &root.view);
    ensure!(!arms.is_empty() && arms.len() <= FIELD);
    let played = Action::from(job.recorded.act);
    let mut recorded = arms.iter().position(|a| a.action == played);
    // An opening's transpose is already in the field under its other name.
    if recorded.is_none() && root.view.board != [0; 225] {
        arms.push(Candidate { action: played, score: job.recorded.score, prior: f32::NAN, samples: 0, mean: 0. });
        recorded = Some(arms.len() - 1);
    }
    let seed = |stage: &str| match cx.salt {
        None => seed_of(&format!("{SCHEMA}/{}/{stage}", job.position.id)),
        Some(salt) => seed_of(&format!("{SCHEMA}/{}/{stage}/{salt}", job.position.id)),
    };
    let first = block(cx.lex, cx.klv, &root, &arms, seed("all"), job.worlds, cx.plies, cx.pool, scorer)?;
    let mut blocks = vec![];
    if job.refine > 0 && arms.len() > 1 {
        let keep = leaders(&first, recorded);
        let few: Vec<_> = keep.iter().map(|&i| arms[i].clone()).collect();
        let b = block(cx.lex, cx.klv, &root, &few, seed("refine"), job.refine, cx.plies, cx.pool, scorer)?;
        blocks.push(("refine", seed("refine"), keep, b));
    }
    blocks.insert(0, ("all", seed("all"), (0..arms.len()).collect(), first));
    let (horizon, reply) = rule(root.bag, cx.plies);
    let depth = horizon.plies(root.bag);
    ensure!(matches!(reply.plies, ReplyPlies::Every | ReplyPlies::First));
    let history: Vec<_> = root.public.history.iter().rev().take(2).map(|(m, s)| json!([format!("{m:?}"), s])).collect();
    let row = json!({
        "schema": SCHEMA, "id": job.position.id, "panel": job.panel, "split": job.split, "game": job.position.game,
        "leg": job.leg, "ply": job.position.ply, "seat": root.public.turn, "bag": root.bag, "band": BANDS[job.position.band],
        "cgp": job.position.cgp, "rack": root.view.rack, "unseen": root.view.unseen,
        "opponent_rack_size": root.view.opponent_rack_size, "scores": root.view.scores, "scoreless": root.view.scoreless,
        "exchanges": crate::spatial_leaf::exchanges(&root.public), "last_moves": history,
        "recorded": job.recorded, "recorded_arm": recorded, "prefix": job.position.prefix,
        "rule": {"plies": depth, "reply_k": reply.k, "reply_later_k": reply.later_k, "score_empty": true},
        "model_sha256": cx.model, "binary_sha256": cx.binary,
        "arms": arms.iter().map(|a| json!({"act": Move::from(a.action), "score": a.score,
            "equity": a.prior.is_finite().then_some(a.prior)})).collect::<Vec<_>>(),
        "ms": start.elapsed().as_millis() as u64,
    });
    out.lock().map_err(|_| anyhow::anyhow!("output poisoned"))?.push(&blocks, row)
}

pub fn run(request: &Path, dir: &Path) -> Result<()> {
    let plan: Plan = serde_json::from_slice(&fs::read(request)?)?;
    ensure!((1..=64).contains(&plan.in_flight) && plan.workers > 0);
    let lex = Kwg::from_bytes(&plan.kwg.read()?).map_err(anyhow::Error::msg)?;
    lex.word_map();
    let klv = Klv::from_bytes(&plan.klv.read()?).map_err(anyhow::Error::msg)?;
    let jobs: Vec<Job> = serde_json::from_slice(&plan.jobs.read()?)?;
    let pool = rayon::ThreadPoolBuilder::new().num_threads(plan.workers).build()?;
    let binary = crab_arena::factual::digest(&std::env::current_exe()?)?;
    let model = plan.model.as_ref().map_or("native-stand-in", |m| &m.sha256);
    // One directory holds one model and one binary.
    let stamp = dir.join("run.json");
    let mut settings = json!({"schema": SCHEMA, "model_sha256": model, "binary_sha256": binary,
        "kwg_sha256": plan.kwg.sha256, "klv_sha256": plan.klv.sha256});
    if plan.plies.is_some() || plan.salt.is_some() {
        settings["plies"] = json!(plan.plies);
        settings["salt"] = json!(plan.salt);
    }
    if stamp.exists() {
        ensure!(serde_json::from_slice::<serde_json::Value>(&fs::read(&stamp)?)? == settings, "directory holds another run");
    } else {
        publish(&stamp, &settings)?;
    }
    let (output, done) = Output::open(dir)?;
    let jobs: Vec<_> = jobs.iter().filter(|j| !done.contains(&j.position.id)).collect();
    println!("{} turns to label, {} done", jobs.len(), done.len());
    if jobs.is_empty() {
        return Ok(());
    }
    let (output, next, abort) = (Mutex::new(output), AtomicUsize::new(0), AtomicBool::new(false));
    let cx = Assets { lex: &lex, klv: &klv, pool: &pool, model, binary: &binary, plies: plan.plies, salt: plan.salt.as_deref() };
    let work = |scorer: &mut dyn Price| -> Result<()> {
        while !abort.load(Ordering::Acquire) && let Some(job) = jobs.get(next.fetch_add(1, Ordering::Relaxed)) {
            let result = label(&cx, job, scorer, &output).with_context(|| job.position.id.clone());
            if result.is_err() {
                abort.store(true, Ordering::Release);
            }
            result?;
        }
        Ok(())
    };
    let n = plan.in_flight.min(jobs.len());
    let start = Instant::now();
    let stats = std::thread::scope(|scope| -> Result<serde_json::Value> {
        let Some(asset) = &plan.model else {
            let threads: Vec<_> = (0..n).map(|_| scope.spawn(|| work(&mut Native))).collect();
            for t in threads {
                t.join().map_err(|_| anyhow::anyhow!("label worker panicked"))??;
            }
            return Ok(json!(null));
        };
        asset.read()?;
        for flag in crab_inference::spatial::LIVE_KERNELS {
            ensure!(crab_inference::spatial::live_kernel(flag), "live kernel {flag} must be enabled");
        }
        let (broker, lanes) = Broker::<LeafCriticInput>::new(n, 128).map_err(anyhow::Error::msg)?;
        let (ready, rx) = mpsc::channel();
        let owner = scope.spawn(move || -> Result<_> {
            let model = crab_arena::weights::load_model(&asset.path, "the model", |p| LeafCritic::load(p, Precision::F16).map_err(anyhow::Error::msg))?;
            ensure!(model.is_v2(), "labels need a leaf-v2 checkpoint");
            let mut device = LeafSlots::new(model, 128).map_err(anyhow::Error::msg)?;
            device.use_fixed_shape();
            device.prime_workspace().map_err(anyhow::Error::msg)?;
            ready.send(())?;
            broker.serve_leaf(&mut device).map_err(anyhow::Error::msg)
        });
        let mut threads = vec![];
        if rx.recv().is_ok() {
            for mut lane in lanes {
                let work = &work;
                threads.push(scope.spawn(move || work(&mut lane)));
            }
        } else {
            drop(lanes);
        }
        let results: Vec<_> = threads.into_iter().map(|t| t.join()).collect();
        // A device error explains the failed workers, so report it first.
        let stats = owner.join().map_err(|_| anyhow::anyhow!("scorer panicked"))??;
        for r in results {
            r.map_err(|_| anyhow::anyhow!("label worker panicked"))??;
        }
        Ok(serde_json::to_value(stats)?)
    })?;
    println!("{}", json!({"labelled": jobs.len(), "seconds": start.elapsed().as_secs_f64(), "device": stats}));
    Ok(())
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Controls {
    kwg: Asset,
    klv: Asset,
    /// A finished label directory.
    labels: PathBuf,
    workers: usize,
    /// Deals per kept world for the D4 control mean. The live search uses eight.
    multiple: usize,
    /// The label stages to control. The D6 screen always runs.
    stages: Vec<String>,
}

/// CPU pass over finished labels at bags 15 and above: the D6 screen that the
/// live search cuts to 32 with, and the D4 control on the label's own deals.
/// These are covariates. They never replace a label.
pub fn controls(request: &Path, out: &Path) -> Result<()> {
    use cutoff::greedy::{ControlStats, native_field, screen_seed};
    let req: Controls = serde_json::from_slice(&fs::read(request)?)?;
    ensure!(req.workers > 0 && req.multiple > 0);
    let lex = Kwg::from_bytes(&req.kwg.read()?).map_err(anyhow::Error::msg)?;
    lex.word_map();
    let klv = Klv::from_bytes(&req.klv.read()?).map_err(anyhow::Error::msg)?;
    let pool = rayon::ThreadPoolBuilder::new().num_threads(req.workers).build()?;
    let (mut output, done) = Output::open(out)?;
    let text = fs::read_to_string(req.labels.join("index.jsonl"))?;
    for line in text[..text.rfind('\n').map_or(0, |i| i + 1)].lines() {
        let row: serde_json::Value = serde_json::from_str(line)?;
        let id = row["id"].as_str().context("index id")?;
        if done.contains(id) || row["bag"].as_u64() < Some(15) {
            continue;
        }
        let game = row["game"].as_u64().context("game")?;
        let position = Position { id: id.into(), game, source: 0, ply: row["ply"].as_u64().context("ply")? as usize,
            bag: row["bag"].as_u64().context("bag")? as usize, band: 0, cgp: row["cgp"].as_str().context("cgp")?.into(),
            prefix: serde_json::from_value(row["prefix"].clone())? };
        let root = Root::restore(&position, &lex)?;
        let arms = row["arms"].as_array().context("arms")?.iter().map(|a| Ok(Candidate {
            action: Action::from(serde_json::from_value::<Move>(a["act"].clone())?),
            score: a["score"].as_i64().context("score")? as i32, prior: 0., samples: 0, mean: 0.,
        })).collect::<Result<Vec<_>>>()?;
        let price = |arms: &[Candidate], seed, deals, keep, screen|
            native_field(&lex, &klv, &root.view, arms, seed, deals, keep, screen, &pool).map_err(anyhow::Error::msg);
        // The label has no search seed, so the screen gets one of its own.
        let seed = screen_seed(seed_of(&format!("{SCHEMA}/{id}/screen")));
        let screen = price(&arms, seed, ControlStats::SCREEN, 0, true)?;
        let mut blocks = vec![];
        for b in row["blocks"].as_array().context("blocks")? {
            let which = b["arms"].as_array().context("block arms")?.iter()
                .map(|a| Ok(a["arm"].as_u64().context("arm")? as usize)).collect::<Result<Vec<_>>>()?;
            if which.len() <= 2 || !req.stages.iter().any(|s| b["stage"] == s.as_str()) {
                continue;
            }
            let few: Vec<_> = which.iter().map(|&i| arms[i].clone()).collect();
            let (seed, worlds) = (b["deal_seed"].as_u64().context("seed")?, b["worlds"].as_u64().context("worlds")? as usize);
            let f = price(&few, seed, worlds * req.multiple, worlds, false)?;
            let bytes: Vec<u8> = f.kept.iter().flat_map(|p| (p[0] as f32).to_le_bytes()).collect();
            output.values.write_all(&bytes)?;
            blocks.push(json!({"stage": b["stage"], "worlds": worlds, "d4_offset": output.at,
                "d4_mean": f.mean.iter().map(|m| m[0]).collect::<Vec<_>>(), "d6_mean": f.mean.iter().map(|m| m[1]).collect::<Vec<_>>()}));
            output.at += bytes.len() as u64;
        }
        output.values.sync_data()?;
        writeln!(output.index, "{}", json!({"schema": "crab-wide-controls-v1", "id": id, "multiple": req.multiple,
            "screen_d6": screen.mean.iter().map(|m| m[1]).collect::<Vec<_>>(), "blocks": blocks, "end": output.at}))?;
        output.index.flush()?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crab_core::player::cutoff::{PipelineTiming, greedy::{self, Slots, Valuation}};

    /// Returns what it is sent, as the stand-in does.
    #[derive(Default)]
    struct Echo([Vec<f32>; 2]);
    impl Scorer<f32> for Echo {
        fn submit(&mut self, slot: usize, rows: &[f32]) -> Result<(), String> {
            self.0[slot] = rows.to_vec();
            Ok(())
        }
        fn ready(&mut self, _: usize) -> Result<bool, String> { Ok(true) }
        fn collect(&mut self, slot: usize, out: &mut Vec<f32>) -> Result<(), String> {
            out.append(&mut self.0[slot]);
            Ok(())
        }
    }

    /// The stand-in's labels are the playing searches' own means on the same
    /// seed: native D6 at bags 8 to 14, and the K4/2/2 reply search above.
    #[test]
    #[ignore = "requires CRAB_KWG and CRAB_KLV English NWL23"]
    fn labels_match_the_playing_searches_on_the_same_deals() -> Result<()> {
        let read = |key: &str| fs::read(std::env::var(key).unwrap()).unwrap();
        let lex = Kwg::from_bytes(&read("CRAB_KWG")).map_err(anyhow::Error::msg)?;
        lex.word_map();
        let klv = Klv::from_bytes(&read("CRAB_KLV")).map_err(anyhow::Error::msg)?;
        let pool = rayon::ThreadPoolBuilder::new().num_threads(4).build()?;
        let until = Instant::now() + Duration::from_secs(600);
        let (mut upper, mut lower) = (0, 0);
        for seed in [551, 552] {
            let mut game = Referee::new(seed);
            loop {
                let root = Root::of(&game);
                if root.bag < 8 { break }
                let field = cutoff::deep_candidates(&lex, &klv, &root.view);
                let low = root.bag < 15;
                if root.public.history.len() % 4 == 2 || low {
                    let got = block(&lex, &klv, &root, &field, 99, 6, None, &pool, &mut Native)?;
                    let want = if low {
                        lower += 1;
                        cutoff::search_deep_field(&lex, &klv, &root.view, field.clone(), 99, until, 6, &pool)
                    } else {
                        upper += 1;
                        let mut slots = Slots::new(Echo::default());
                        slots.root_exchanges = crate::spatial_leaf::exchanges(&root.public);
                        greedy::search_reply_halving(&lex, &klv, &root.view, field.clone(), 99, until,
                            greedy::ReplyBudget::Worlds(6), &pool, Horizon::FourFromBag(0), 128,
                            Valuation::ModelWithEmptyLeaves, &mut slots, &PipelineTiming::default(),
                            |leaf| leaf.native_mp, rule(root.bag, None).1).map_err(anyhow::Error::msg)?
                    };
                    for (i, arm) in field.iter().enumerate() {
                        let c = want.candidates.iter().find(|c| c.action == arm.action).unwrap();
                        assert_eq!(c.samples, 6);
                        assert!((c.mean - got.stats(&got.mp, i)[0]).abs() < 1e-6, "bag {} arm {i}", root.bag);
                    }
                }
                let mv = crab_core::referee::Action::try_from(field[0].action).map_err(anyhow::Error::msg)?;
                game.play(mv, |w| lex.contains_word(w)).map_err(anyhow::Error::msg)?;
            }
        }
        assert!(upper >= 4 && lower >= 2);
        Ok(())
    }
}
