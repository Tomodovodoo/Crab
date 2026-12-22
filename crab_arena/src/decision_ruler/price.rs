//! Price a disagreement: play both moves on common worlds sampled from the
//! mover's information and finish each game with one reference policy for
//! both seats. The difference is the candidate's move minus the control's, in
//! match points and in spread, from the mover's side.
use super::{choose::{self, Chosen}, *};
use crab_core::player::{Candidate, searched_settlement::{Deals, Fork, Policy}};
use rayon::prelude::*;
use std::{
    collections::BTreeMap,
    sync::{Mutex, atomic::{AtomicU64, AtomicUsize, Ordering}},
    time::{Duration, Instant},
};

pub fn validate(p: &Pricing) -> Result<()> {
    ensure!(p.block > 1 && p.max_worlds >= p.block && p.target_se >= 0. && p.empty_nodes > 0 && p.inner_worlds > 0);
    if p.policy == "neural" {
        p.continuation.as_ref().context("the neural policy needs a continuation player")?.validate()?;
    } else {
        native(&p.policy)?;
        ensure!(p.continuation.is_none(), "a continuation player is set and the policy is {}", p.policy);
    }
    Ok(())
}

fn native(name: &str) -> Result<Policy> {
    Ok(match name {
        "static" => Policy::Endgame,
        "searched" => Policy::Searched,
        "searched-wide" => Policy::SearchedWide,
        other => anyhow::bail!("unknown reference policy {other}"),
    })
}

/// Paired outcomes of two moves over common worlds. Sums are integers, so a
/// total does not depend on the order worlds finish in.
#[derive(Default, Clone, Copy, Debug, PartialEq)]
pub(super) struct Tally {
    pub n: u64,
    /// Twice the match-point difference: sign of the first spread minus sign of the second.
    half: i64,
    half_sq: i64,
    spread: i64,
    spread_sq: i64,
    pub better: u64,
    pub worse: u64,
}

/// Twice the match-point difference and the spread difference of two settled
/// spreads from the mover's side.
fn difference(first: i32, second: i32) -> (i64, i64) {
    (i64::from(first.signum() - second.signum()), i64::from(first - second))
}

impl Tally {
    /// `first` and `second` are settled spreads from the mover's side.
    pub fn add(&mut self, first: i32, second: i32) {
        let (half, spread) = difference(first, second);
        self.push(half, spread);
    }
    fn push(&mut self, half: i64, spread: i64) {
        self.n += 1;
        self.half += half;
        self.half_sq += half * half;
        self.spread += spread;
        self.spread_sq += spread * spread;
        self.better += u64::from(half > 0);
        self.worse += u64::from(half < 0);
    }
    fn moments(n: u64, sum: f64, squares: f64) -> (f64, f64) {
        let n = n as f64;
        let mean = sum / n;
        let variance = if n > 1. { ((squares - n * mean * mean) / (n - 1.)).max(0.) } else { f64::INFINITY };
        (mean, (variance / n).sqrt())
    }
    /// Mean match-point difference and its standard error.
    pub fn mp(&self) -> (f64, f64) {
        Self::moments(self.n, self.half as f64 / 2., self.half_sq as f64 / 4.)
    }
    pub fn spread(&self) -> (f64, f64) {
        Self::moments(self.n, self.spread as f64, self.spread_sq as f64)
    }
}

/// One position's prices. Under a policy other than `static`, the static
/// policy also plays the same worlds, and `shift` holds the policy's
/// difference minus the static one world by world.
#[derive(Default, Clone, Copy, Debug, PartialEq)]
pub(super) struct Prices {
    pub policy: Tally,
    pub fixed: Option<(Tally, Tally)>,
}

impl Prices {
    /// `played` holds the two settled spreads under the pricing policy and
    /// `fixed` the two under the static policy on the same world.
    fn add(&mut self, played: (i32, i32), fixed: Option<(i32, i32)>) {
        self.policy.add(played.0, played.1);
        if let Some((a, b)) = fixed {
            let (same, shift) = self.fixed.get_or_insert_with(Default::default);
            same.add(a, b);
            let ((half, spread), (fixed_half, fixed_spread)) = (difference(played.0, played.1), difference(a, b));
            shift.push(half - fixed_half, spread - fixed_spread);
        }
    }
}

fn as_candidate((action, score): (Action, i32)) -> Candidate {
    Candidate { action, score, prior: 0., samples: 0, mean: 0. }
}

/// Play `first` and `second` from `root` on worlds `0..`, in blocks, until the
/// standard error of the match-point difference is under the target or the cap
/// is reached. World `w` is dealt from `seed(w)` alone: the opponent's rack,
/// the bag order and the exchange stream are the same for both moves.
pub(super) fn price_one(lex: &Kwg, klv: &Klv, root: &Root, first: (Action, i32), second: (Action, i32),
    cfg: &Pricing, seed: impl Fn(u64) -> u64 + Sync) -> Result<Prices> {
    let arm = native(&cfg.policy)?;
    let deals = Deals::new(lex, &root.view);
    let (first, second) = (as_candidate(first), as_candidate(second));
    let mut prices = Prices::default();
    while prices.policy.n < cfg.max_worlds {
        let end = (prices.policy.n + cfg.block).min(cfg.max_worlds);
        let block = (prices.policy.n..end).into_par_iter().map(|w| -> Result<_> {
            let deal = deals.sample(seed(w));
            let fork = deals.fork(&deal);
            let settle = |c: &Candidate, arm: Policy| fork.play(c).settle(klv, arm, cfg.inner_worlds, cfg.empty_nodes)
                .map(|s| s.spread).map_err(anyhow::Error::msg);
            let fixed = if matches!(arm, Policy::Endgame) { None }
                else { Some((settle(&first, Policy::Endgame)?, settle(&second, Policy::Endgame)?)) };
            Ok(((settle(&first, arm)?, settle(&second, arm)?), fixed))
        }).collect::<Result<Vec<_>>>()?;
        for (played, fixed) in block {
            prices.add(played, fixed);
        }
        if prices.policy.mp().1 < cfg.target_se {
            break;
        }
    }
    Ok(prices)
}

/// The static policy's price on the worlds another policy priced, and that
/// policy's price minus it, world by world.
#[derive(Clone, Serialize, Deserialize, Debug)]
pub struct SameWorlds {
    pub static_mp: f64,
    pub static_mp_se: f64,
    pub static_spread: f64,
    pub policy_minus_static_mp: f64,
    pub policy_minus_static_se: f64,
    pub policy_minus_static_spread: f64,
}

#[derive(Clone, Serialize, Deserialize, Debug)]
pub struct Row {
    pub id: String,
    pub game: u64,
    pub band: usize,
    pub bag: usize,
    pub candidate: String,
    pub control: String,
    pub worlds: u64,
    /// Candidate's move minus the control's, match points, mover's side.
    pub mp: f64,
    pub mp_se: f64,
    pub spread: f64,
    pub spread_se: f64,
    /// Worlds where the candidate's move settled a better result, and a worse one.
    pub better: u64,
    pub worse: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub same_worlds: Option<SameWorlds>,
}

impl Row {
    fn new(position: &Position, a: &Chosen, b: &Chosen, prices: &Prices) -> Self {
        let tally = &prices.policy;
        let ((mp, mp_se), (spread, spread_se)) = (tally.mp(), tally.spread());
        let same_worlds = prices.fixed.map(|(fixed, shift)| SameWorlds {
            static_mp: fixed.mp().0, static_mp_se: fixed.mp().1, static_spread: fixed.spread().0,
            policy_minus_static_mp: shift.mp().0, policy_minus_static_se: shift.mp().1,
            policy_minus_static_spread: shift.spread().0,
        });
        Self { id: position.id.clone(), game: position.game, band: position.band, bag: position.bag,
            candidate: a.row.clone(), control: b.row.clone(), worlds: tally.n, mp, mp_se, spread, spread_se,
            better: tally.better, worse: tally.worse, same_worlds }
    }
}

pub struct Priced {
    pub rows: Vec<Row>,
    pub disagreements: usize,
    pub seconds: f64,
    pub playouts: u64,
    /// Search turns, leaves and scorer statistics of a neural continuation.
    pub continuation: serde_json::Value,
}

pub struct Job<'a> {
    pub panel: &'a Panel,
    pub panel_sha256: &'a str,
    pub lex: &'a Kwg,
    pub klv: &'a Klv,
    pub in_flight: usize,
    pub rollout_workers: usize,
}

pub fn run(ctx: &Job, candidate: &BTreeMap<String, Chosen>, control: &BTreeMap<String, Chosen>, cfg: &Pricing)
    -> Result<Priced> {
    let differing: Vec<&Position> = ctx.panel.positions.iter()
        .filter(|p| candidate[&p.id].action != control[&p.id].action).collect();
    let mut chosen = differing.clone();
    if let Some(only) = &cfg.positions {
        let only: std::collections::BTreeSet<&str> = only.iter().map(String::as_str).collect();
        chosen.retain(|p| only.contains(p.id.as_str()));
        ensure!(chosen.len() == only.len(), "a listed position is not a disagreement of this comparison");
    }
    chosen.truncate(cfg.limit.unwrap_or(chosen.len()));
    let start = Instant::now();
    let (prices, continuation) = if cfg.policy == "neural" {
        neural(ctx, &chosen, candidate, control, cfg)?
    } else {
        let pool = rayon::ThreadPoolBuilder::new().num_threads(cfg.threads.unwrap_or_else(thread_count)).build()?;
        let prices = pool.install(|| chosen.par_iter().map(|position| -> Result<Prices> {
            let root = Root::restore(position, ctx.lex)?;
            let (a, b) = (&candidate[&position.id], &control[&position.id]);
            price_one(ctx.lex, ctx.klv, &root, (a.action.into(), a.score), (b.action.into(), b.score), cfg,
                |w| world_seed(ctx.panel_sha256, &position.id, cfg.seed, w))
        }).collect::<Result<Vec<_>>>())?;
        (prices, serde_json::Value::Null)
    };
    let rows: Vec<Row> = chosen.iter().zip(&prices)
        .map(|(p, prices)| Row::new(p, &candidate[&p.id], &control[&p.id], prices)).collect();
    // Two games a world, and two more where the static policy replays it.
    let playouts = prices.iter().map(|p| 2 * p.policy.n + p.fixed.map_or(0, |f| 2 * f.0.n)).sum();
    Ok(Priced { rows, disagreements: differing.len(), seconds: start.elapsed().as_secs_f64(), playouts, continuation })
}

fn thread_count() -> usize {
    std::thread::available_parallelism().map_or(12, |n| n.get())
}

fn tiles(rack: &Rack) -> usize {
    rack.iter().map(|&n| usize::from(n)).sum()
}

/// Whoever plays the rest of a priced game at bags of eight and above. It is
/// given what the seat to move may know and nothing else: its view, both
/// seats' exchange counts with its own first, the bag size and a seed that
/// names the position and the ply. A new continuation engine implements this
/// and nothing else in the pricing changes.
pub(super) trait Continuation {
    fn choose(&mut self, view: &View, exchanged: [u16; 2], bag: usize, seed: u64) -> Result<(Action, i32)>;
}

/// A `PlayerSpec` searching through a shared scorer.
struct Searching<'a> {
    actor: &'a mut choose::Searcher,
    lex: &'a Kwg,
    klv: &'a Klv,
    pool: &'a rayon::ThreadPool,
    player: &'a PlayerSpec,
    /// Search turns and work spent, in the player's unit.
    work: &'a [AtomicU64; 2],
}

impl Continuation for Searching<'_> {
    fn choose(&mut self, view: &View, exchanged: [u16; 2], bag: usize, seed: u64) -> Result<(Action, i32)> {
        let (choice, trace) = self.actor.fixed_from(self.lex, self.klv, view, exchanged, seed,
            Instant::now() + Duration::from_secs(600), self.pool, self.player.search(band(bag)),
            self.player.reply()?, self.player.net_budget())?;
        // The trace states the work in the player's own unit.
        let used = trace.split_whitespace().find_map(|field| field.strip_prefix("used="))
            .context("search trace without its work")?.parse::<u64>()?;
        self.work[0].fetch_add(1, Ordering::Relaxed);
        self.work[1].fetch_add(used, Ordering::Relaxed);
        Ok((choice.action, choice.score))
    }
}

/// Finish one game with `mover` choosing every turn at bag eight and above
/// from the view of the seat to move, and the static policy below that.
/// `turn` is the seat to move with the root mover as seat 0, and `exchanged`
/// counts each seat's exchanges so far. Returns the settled spread from the
/// root mover's side.
pub(super) fn continue_game(mover: &mut impl Continuation, klv: &Klv, mut fork: Fork<'_>, mut turn: usize,
    mut exchanged: [u16; 2], empty_nodes: u64, seed: u64) -> Result<i32> {
    let mut ply = 1u64;
    loop {
        let Some(view) = fork.reply_view() else {
            return fork.terminal_spread().context("a finished game has a spread");
        };
        let bag = tiles(&view.unseen) - view.opponent_rack_size;
        if bag < 8 {
            return Ok(fork.settle(klv, Policy::Endgame, 1, empty_nodes).map_err(anyhow::Error::msg)?.spread);
        }
        // The seed names the position and the ply, never the sampled world,
        // so no hidden tile reaches the mover's search.
        let (action, score) = mover.choose(&view, [exchanged[turn], exchanged[1 - turn]], bag,
            seed ^ ply.wrapping_mul(0x9e3779b97f4a7c15))?;
        if matches!(action, Action::Exchange(_)) {
            exchanged[turn] += 1;
        }
        fork = fork.play(&as_candidate((action, score)));
        turn = 1 - turn;
        ply += 1;
    }
}

/// Price with a searching continuation on the card. Every disagreement gets
/// `max_worlds` worlds: there is no early stop, because a world here costs
/// thousands of leaves. The static policy plays the same worlds beside it.
fn neural(ctx: &Job, chosen: &[&Position], candidate: &BTreeMap<String, Chosen>,
    control: &BTreeMap<String, Chosen>, cfg: &Pricing) -> Result<(Vec<Prices>, serde_json::Value)> {
    let player = cfg.continuation.as_ref().context("missing continuation player")?;
    let roots = chosen.iter().map(|p| Root::restore(p, ctx.lex)).collect::<Result<Vec<_>>>()?;
    let tasks: Vec<(usize, u64)> = (0..cfg.max_worlds).flat_map(|w| (0..chosen.len()).map(move |i| (i, w))).collect();
    if tasks.is_empty() {
        return Ok((vec![], serde_json::Value::Null));
    }
    let prices: Vec<Mutex<Prices>> = chosen.iter().map(|_| Mutex::default()).collect();
    let pool = rayon::ThreadPoolBuilder::new().num_threads(ctx.rollout_workers).build()?;
    let next = AtomicUsize::new(0);
    let work = [AtomicU64::new(0), AtomicU64::new(0)];
    let device = choose::with_scorer(&player.model, ctx.in_flight.min(tasks.len()), |actor, abort| {
        while !abort.load(Ordering::Acquire) && let Some(&(i, w)) = tasks.get(next.fetch_add(1, Ordering::Relaxed)) {
            let (position, root) = (chosen[i], &roots[i]);
            let deals = Deals::new(ctx.lex, &root.view);
            let fork = deals.fork(&deals.sample(world_seed(ctx.panel_sha256, &position.id, cfg.seed, w)));
            let seed = seed_of(&format!("decision-ruler-continuation/{}/{}/{}", ctx.panel_sha256, position.id, cfg.seed));
            let mut mover = Searching { actor: &mut *actor, lex: ctx.lex, klv: ctx.klv, pool: &pool, player, work: &work };
            let mut settle = |c: &Chosen| -> Result<(i32, i32)> {
                let mv = as_candidate((c.action.into(), c.score));
                let mut exchanged = crate::spatial_leaf::exchanges(&root.public);
                if matches!(mv.action, Action::Exchange(_)) {
                    exchanged[0] += 1;
                }
                let after = fork.play(&mv);
                let fixed = after.settle(ctx.klv, Policy::Endgame, 1, cfg.empty_nodes).map_err(anyhow::Error::msg)?.spread;
                Ok((continue_game(&mut mover, ctx.klv, after, 1, exchanged, cfg.empty_nodes, seed)?, fixed))
            };
            let (a, b) = (settle(&candidate[&position.id])?, settle(&control[&position.id])?);
            prices[i].lock().map_err(|_| anyhow::anyhow!("price poisoned"))?.add((a.0, b.0), Some((a.1, b.1)));
        }
        Ok(())
    })?;
    let prices = prices.into_iter().map(|p| p.into_inner().map_err(|_| anyhow::anyhow!("price poisoned")))
        .collect::<Result<Vec<_>>>()?;
    Ok((prices, json!({"player": player, "search_turns": work[0].load(Ordering::Relaxed),
        "work": work[1].load(Ordering::Relaxed),
        "work_unit": if player.net_budget() { "net-evaluations" } else { "branch-leaves" }, "device": device})))
}
