//! Fixed-work v22 move choice. Only nomination opens a device. Prepare and
//! settle use the same NWL23 referee, move generator and native D6 as the arena.
use super::*;
use crate::spatial_leaf::FixedSearch;
use crab_arena::{native_d6, stage2_tape::play};
use crab_core::{player::{cutoff, endgame::v2, match_expectation}, referee::BagReplay};
use rayon::prelude::*;
use serde_json::Value;
use sha2::{Digest, Sha256};
use std::sync::{Mutex, atomic::{AtomicUsize, Ordering}};
use std::time::{Duration, Instant};

#[derive(Deserialize)]
struct Input {
    kwg: Asset,
    klv: Asset,
    workers: usize,
    #[serde(flatten)]
    task: Task,
}

#[derive(Deserialize)]
#[serde(tag = "task", rename_all = "lowercase")]
enum Task {
    Prepare { jobs: Vec<Source> },
    Nominate { jobs: Vec<Search>, model: Asset, in_flight: usize },
    Settle { jobs: Vec<Payoff>, worlds: u64, late_nodes: u64 },
}

#[derive(Deserialize)]
struct Source {
    dir: PathBuf,
    turns_sha256: String,
    source: u64,
    block: usize,
    ply: usize,
    seat: usize,
    bag: usize,
    root_identity: String,
}

#[derive(Deserialize)]
struct Search {
    position: Position,
    search_seed: u64,
}

#[derive(Deserialize)]
struct Payoff {
    position: Position,
    /// The order is independent of which actor nominated each action.
    moves: Vec<(Move, i32)>,
    deals: [u64; 12],
}

/// The producer's turn_record identifies the acting view, including the rack.
fn identity(root: &Root) -> String {
    let v = &root.view;
    let mut sha = Sha256::new();
    sha.update(v.board);
    sha.update(v.rack);
    sha.update(v.unseen);
    for score in v.scores {
        sha.update(score.to_le_bytes());
    }
    sha.update([root.public.turn as u8, root.bag as u8, v.opponent_rack_size as u8, v.scoreless]);
    format!("{:x}", sha.finalize())
}

/// Only the prefix is passed on to search. The recorded action and value live
/// beside it for the old-path check and held-out top-1 diagnostic.
fn prepare(k: &Kwg, l: &Klv, job: &Source) -> Result<Value> {
    let turns = fs::read(job.dir.join("turns.jsonl"))?;
    ensure!(arena_record::hash(&turns) == job.turns_sha256, "turn log changed");
    let mut game = Referee::new(job.source);
    let mut prefix = Vec::new();
    for (ply, line) in std::str::from_utf8(&turns)?.lines().enumerate() {
        let t: Value = serde_json::from_str(line)?;
        let obs = game.observation(Seat::First);
        ensure!(t["seed"] == job.source && t["ply"] == ply && t["seat"] == obs.public.turn
            && t["bag"] == obs.bag_size, "replay diverged at {}/{ply}", job.source);
        let (mv, score) = panel::recorded_move(&t)?.context("missing played move")?;
        if ply == job.ply {
            let root = Root::of(&game);
            ensure!(ply > 0 && root.bag >= 8 && root.bag == job.bag && root.public.turn == job.seat);
            ensure!(t["root_identity"] == job.root_identity && identity(&root) == job.root_identity,
                "wrong root at {}/{ply}", job.source);
            let position = Position {
                id: format!("{}/{ply}", job.source), game: job.source, source: job.block,
                ply, bag: job.bag, band: band(job.bag), prefix,
                cgp: arena_record::cgp(&root.public, &arena_record::rack(root.view.rack)),
            };
            let leader = cutoff::deep_candidates(k, l, &root.view).into_iter().next().context("empty field")?;
            play(k, &mut game, mv.into(), score)?;
            let top = t["explore_rank"].is_null() || t["explore_rank"] == 0;
            return Ok(json!({
                "position": position, "seat": job.seat, "static": Move::from(leader.action),
                "static_score": leader.score, "played": mv, "played_score": score, "played_top": top,
                "mode": t["search_mode"], "logged_seed": t["selection_world_seed"],
                "logged_means": t["finalist_means"], "logged_evals": t["selection_evaluations"],
                "logged_rollouts": t["selection_rollouts"],
            }));
        }
        play(k, &mut game, mv.into(), score)?;
        prefix.push((mv, score));
    }
    anyhow::bail!("missing selected turn")
}

fn nominate(k: &Kwg, l: &Klv, pool: &rayon::ThreadPool, jobs: &[Search], model: &Asset,
    in_flight: usize) -> Result<(Vec<Value>, Value)> {
    ensure!(!jobs.is_empty() && (1..=64).contains(&in_flight));
    let next = AtomicUsize::new(0);
    let done = Mutex::new(Vec::with_capacity(jobs.len()));
    let reply = ReplySearch::new(2, "every").and_then(|r| r.with_later_k(Some(2)))
        .map_err(anyhow::Error::msg)?.with_two_ended(true);
    let stats = choose::with_scorer(model, in_flight.min(jobs.len()), |actor, abort| {
        while !abort.load(Ordering::Acquire)
            && let Some(job) = jobs.get(next.fetch_add(1, Ordering::Relaxed))
        {
            let root = Root::restore(&job.position, k)?;
            let start = Instant::now();
            let guard = root.bag >= 15;
            actor.protect_static_leader(guard);
            let options = FixedSearch { budget: 512, depth: 4, top_two: false,
                field_size: 12, score_empty: true, known_opponent: None };
            let (choice, trace) = actor.fixed_with_reply(k, l, &root.view, &root.public,
                job.search_seed, start + Duration::from_secs(600), pool, options, reply, true)?;
            let candidates: Vec<_> = choice.candidates.iter().map(|c| json!({
                "act": Move::from(c.action), "score": c.score, "samples": c.samples,
                "mean": c.mean, "bits": format!("{:016x}", c.mean.to_bits()),
            })).collect();
            let row = json!({
                "id": job.position.id, "seat": root.public.turn, "bag": root.bag,
                "model_sha256": model.sha256, "search_seed": job.search_seed, "guard": guard,
                "act": Move::from(choice.action), "score": choice.score, "rounds": choice.rounds,
                "trace": trace, "candidates": candidates, "wall_ms": start.elapsed().as_secs_f64()*1000.,
            });
            done.lock().map_err(|_| anyhow::anyhow!("nomination log poisoned"))?.push(row);
        }
        Ok(())
    })?;
    let rows = done.into_inner().map_err(|_| anyhow::anyhow!("nomination log poisoned"))?;
    ensure!(rows.len() == jobs.len(), "incomplete nomination pass");
    Ok((rows, stats))
}

struct Judge<'a> {
    k: &'a Kwg,
    l: &'a Klv,
    pool: &'a rayon::ThreadPool,
    worlds: u64,
    late_nodes: u64,
}

// Circular refill control. Computed only after a move
// has been chosen. A seven-tile rack averages its seven physical discards.
fn leave(l: &Klv, rack: &Rack) -> f64 {
    if rack.iter().sum::<u8>() < 7 {
        return f64::from(l.leave_value(rack));
    }
    let mut total = 0.;
    for (i, &n) in rack.iter().enumerate() {
        if n != 0 {
            let mut six = *rack;
            six[i] -= 1;
            total += f64::from(n) * f64::from(l.leave_value(&six));
        }
    }
    total / 7.
}

impl Judge<'_> {
    /// A draw's realized forecast minus the mean over the physical bag's
    /// cyclic rotations, in the drawer's frame. The raw referee alone settles.
    fn play(&self, game: &mut Referee, bag: &mut BagReplay, mv: Action, score: i32) -> Result<f64> {
        let actor = game.observation(Seat::First).public.turn;
        let obs = game.observation(seat(actor));
        let used = mv.consumed();
        ensure!(used.iter().zip(obs.own.rack).all(|(&n, have)| n <= have), "rack lacks a played tile");
        let kept: Rack = std::array::from_fn(|i| obs.own.rack[i] - used[i]);
        let tiles = bag.tiles();
        let n = tiles.len();
        ensure!(n == obs.bag_size);
        let k = used.iter().map(|&x| usize::from(x)).sum::<usize>().min(n);
        let exchange = matches!(mv, Action::Exchange(_));
        let circle = if k == 0 || k == n {
            0.
        } else {
            let other = leave(self.l, &game.observation(seat(1 - actor)).own.rack);
            let lead = f64::from(obs.public.scores[actor] - obs.public.scores[1 - actor] + score);
            let next_bag = if exchange { n } else { n - k };
            let forecast = |start: usize| {
                let mut rack = kept;
                for j in 0..k {
                    rack[usize::from(tiles[(start + j) % n])] += 1;
                }
                match_expectation::value(lead + leave(self.l, &rack) - other, next_bag, 1, false)
            };
            forecast(n - k) - (0..n).map(forecast).sum::<f64>() / n as f64
        };
        play(self.k, game, mv, score)?;
        let drawn = bag.draw(k);
        if exchange {
            bag.put_back(&used);
        }
        let after = game.observation(seat(actor));
        ensure!(after.own.rack == std::array::from_fn(|i| kept[i] + drawn[i])
            && after.bag_size == bag.tiles().len(), "refill replay diverged");
        Ok(circle)
    }

    fn branch(&self, mut game: Referee, first: (Move, i32), deal: u64) -> Result<Value> {
        let mover = game.observation(Seat::First).public.turn;
        let obs = game.observation(seat(mover));
        let mut bag = BagReplay::from_unseen(obs.unseen, deal);
        ensure!(bag.draw(obs.opponent_rack_size) == game.observation(seat(1 - mover)).own.rack);
        let mut circle = self.play(&mut game, &mut bag, first.0.into(), first.1)?;
        // A fresh table per branch. No move list or cached proof can cross arms.
        let table = v2::Table::new(1 << 15);
        let until = Instant::now() + Duration::from_secs(600);
        let mut plies = 1;
        loop {
            let public = game.observation(Seat::First).public;
            ensure!(Instant::now() < until, "continuation timed out");
            if public.terminal {
                let spread = public.scores[mover] - public.scores[1 - mover];
                return Ok(json!({"scores": public.scores, "spread": spread, "plies": plies, "circle": circle,
                    "mp": (1. + f64::from(spread.signum())) * 0.5}));
            }
            ensure!(plies < 200, "continuation did not settle");
            let obs = game.observation(seat(public.turn));
            let seed = seed_of(&format!("move-choice-v1/continue/{deal}/{plies}"));
            let (mv, score, _) = native_d6::choose(&table, self.k, self.l, &View::of(&obs),
                obs.bag_size, seed, until, self.worlds, self.late_nodes, self.pool)?;
            let sign = if public.turn == mover { 1. } else { -1. };
            circle += sign * self.play(&mut game, &mut bag, mv, score)?;
            plies += 1;
        }
    }

    fn settle(&self, job: &Payoff) -> Result<Value> {
        let root = Root::restore(&job.position, self.k)?;
        ensure!((1..=2).contains(&job.moves.len()));
        let start = Instant::now();
        let pairs = job.deals.par_iter().map(|&deal| -> Result<_> {
            // The clone includes the opponent rack, ordered bag and exchange RNG.
            let game = Referee::sample_hidden(&root.public, root.view.rack, root.bag, deal)
                .map_err(anyhow::Error::msg)?;
            let branches = job.moves.iter().map(|&mv| self.branch(game.clone(), mv, deal))
                .collect::<Result<Vec<_>>>()?;
            Ok(json!({"deal_seed": deal, "branches": branches}))
        }).collect::<Result<Vec<_>>>()?;
        Ok(json!({"id": job.position.id, "mover": root.public.turn, "moves": job.moves,
            "pairs": pairs, "wall_ms": start.elapsed().as_secs_f64()*1000.}))
    }
}

pub(super) fn run(request: &Path, out: &Path) -> Result<()> {
    let data = fs::read(request)?;
    let input: Input = serde_json::from_slice(&data)?;
    // A named model that is not there, or not the pinned file, is exit 4,
    // before anything is read.
    if let Task::Nominate { model, .. } = &input.task {
        crab_arena::weights::verified_model(&model.path, &model.sha256, "the model")?;
    }
    ensure!((1..=24).contains(&input.workers));
    let k = Kwg::from_bytes(&input.kwg.read()?).map_err(anyhow::Error::msg)?;
    k.word_map();
    let l = Klv::from_bytes(&input.klv.read()?).map_err(anyhow::Error::msg)?;
    let pool = rayon::ThreadPoolBuilder::new().num_threads(input.workers).build()?;
    let start = Instant::now();
    let (rows, device) = match input.task {
        Task::Prepare { jobs } => (pool.install(|| jobs.par_iter()
            .map(|job| prepare(&k, &l, job)).collect::<Result<Vec<_>>>())?, Value::Null),
        Task::Nominate { jobs, model, in_flight } => nominate(&k, &l, &pool, &jobs, &model, in_flight)?,
        Task::Settle { jobs, worlds, late_nodes } => {
            ensure!(worlds > 0 && late_nodes > 0);
            let judge = Judge { k: &k, l: &l, pool: &pool, worlds, late_nodes };
            let rows = pool.install(|| jobs.par_iter().map(|job| judge.settle(job))
                .collect::<Result<Vec<_>>>())?;
            (rows, Value::Null)
        }
    };
    publish(out, &json!({"request_sha256": arena_record::hash(&data), "rows": rows,
        "device": device, "seconds": start.elapsed().as_secs_f64()}))
}
