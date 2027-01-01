use anyhow::{Context, Result, ensure};
use crab_core::{
    Observation,
    klv::Klv,
    movegen::{Action, Kwg},
    player::{
        Choice, View,
        clock::Deadline,
        cutoff::{
            self,
            greedy::{self, Horizon, Slots, reply::{ReplyPlies, ReplySearch}},
        },
    },
    referee::{Draw, Public, PublicMove},
};
use crab_inference::spatial::{
    Precision,
    leaf::{LeafCritic, LeafCriticInput, LeafMove, LeafSlots, LeafTarget, REGISTERED_SPECS},
};
use std::{
    path::Path,
    sync::atomic::Ordering::Relaxed,
    time::{Duration, Instant},
};

#[path = "bin/shared/gpu_samples.rs"]
mod gpu_samples;

pub struct Actor<S = LeafSlots> {
    slots: Slots<S>,
    /// The second net of long analyses, once one has asked for it.
    second: Option<Slots<S>>,
    pub rack_model: crab_core::belief::RackBelief,
    /// Whether the last `turn` read its root with the rack model: the
    /// belief was prepared and reached the search.
    pub belief_used: bool,
    reply: ReplySearch,
    batch: usize,
    depth: usize,
    score_empty_leaves: bool,
    top_two: bool,
    clock_price: Option<f64>,
    field_size: usize,
    supports_empty: bool,
    /// Without an explicit depth the actor plays six plies at bags 8-14 and
    /// four above.
    playing_depths: bool,
    /// Only the named hybrid uses the split reply policy and native controls.
    hybrid_sha256: Option<String>,
    /// While set, the root field is restricted to these actions.
    pub(super) finalists: Option<Vec<crab_core::movegen::Action>>,
    pace: Pace,
}
struct Turn {
    allocation: Option<cutoff::top_two::Report>,
    choice: Choice,
    committed: u64,
    submitted: u64,
    timing: cutoff::PipelineTiming,
    admission: Duration,
    native_screen_rounds: Option<u64>,
    fallback: bool,
}

/// What the hybrid's search costs on this machine, in seconds, measured on
/// its own turns. A turn it cannot do justice to is crab-deep-v2's.
#[derive(Clone, Copy, Debug)]
struct Pace {
    /// The whole D6 screen, and one wave of net rollouts, at bags 15 and up.
    screen: f64,
    wave: f64,
    /// One net-valued rollout at bags 8 to 14.
    rollout: f64,
}

/// Two waves at each of the five cuts from 32 moves. In simulation on
/// recorded roots a search of 9 waves loses 0.5 match points a hundred games
/// more to noise than crab-deep-v2 does in the same time, and one of 16
/// loses 0.2. The two played level at 60 seconds.
const LEAST_WAVES: f64 = 10.;
/// A hundred worlds of the whole field.
const LEAST_ROLLOUTS: f64 = 6400.;
/// Fewer rollouts than this do not measure their rate: the first deal goes to
/// the device alone and waits for it. It is a third of what a turn of the net
/// is to have, so that one with fewer was stopped or met a slow device. In 537
/// such turns of a match at 60 seconds the fewest were 3,072.
const COUNTED: u64 = 2048;

/// Twelve threads and a 3070 Ti, until the first turn is measured.
impl Default for Pace {
    fn default() -> Self {
        Self { screen: 0.18, wave: 0.08, rollout: 1. / 20_000. }
    }
}

impl Pace {
    /// The least time in which the hybrid is worth playing. The screen never
    /// takes more than a third of a turn.
    fn least(&self, bag: usize) -> f64 {
        if bag > 14 {
            let waves = LEAST_WAVES * self.wave;
            waves + self.screen.min(waves / 2.)
        } else {
            LEAST_ROLLOUTS * self.rollout
        }
    }

    fn hands_over(&mut self, bag: usize, time: Option<Duration>) -> Option<&'static str> {
        if time.is_none_or(|t| t.as_secs_f64() >= self.least(bag)) {
            return None;
        }
        // A stall must not shut the net out for the rest of a session, so its
        // costs are believed a little less each time a turn is passed over.
        let costs: &mut [&mut f64] = if bag > 14 { &mut [&mut self.screen, &mut self.wave] } else { &mut [&mut self.rollout] };
        for cost in costs {
            **cost *= 0.9;
        }
        Some("short")
    }

    /// Meet a new measurement halfway: one turn can be unlucky. Work that was
    /// cut short says only that the whole of it takes at least this long.
    fn learn(old: &mut f64, seconds: f64, whole: bool) {
        if whole || seconds > *old {
            *old = 0.5 * (*old + seconds);
        }
    }

    /// Learn the cost of a rollout at bags 8 to 14 from a turn's.
    fn learn_rollouts(&mut self, rollouts: u64, seconds: f64) {
        Self::learn(&mut self.rollout, seconds / rollouts.max(COUNTED) as f64, rollouts >= COUNTED);
    }

    /// Learn a controlled search's costs. The clock or a stop can cut its
    /// screen short, or end it before the first wave is back.
    fn learn_controlled(&mut self, c: &greedy::ControlStats) {
        let whole = greedy::ControlStats::SCREEN as f64 / c.screen.max(32) as f64;
        Self::learn(&mut self.screen, c.screen_us as f64 * 1e-6 * whole, c.screen >= greedy::ControlStats::SCREEN);
        Self::learn(&mut self.wave, c.waves_us as f64 * 1e-6 / f64::from(c.waves.max(1)), c.waves > 0);
    }
}

pub struct FixedSearch {
    pub budget: u64,
    pub depth: usize,
    pub top_two: bool,
    pub field_size: usize,
    pub score_empty: bool,
    /// Opponent tiles dealt into every sampled world. A playing actor has
    /// none; the kept-tile oracle reads them from hidden state.
    pub known_opponent: Option<crab_core::Rack>,
}

fn late_counts(t: &cutoff::PipelineTiming, cap: u64, device_us: u64) -> String {
    let ply_us = t.late_ply_us.each_ref().map(|n| n.load(Relaxed).to_string()).join(",");
    format!(" empty-node-cap={cap} empty-attempts={} empty-proofs={} empty-nodes={} reply-gen-us={ply_us} cutoff-us={} scorer-wall-us={} device-us={device_us}", t.late_attempts.load(Relaxed), t.late_proofs.load(Relaxed), t.late_nodes.load(Relaxed), t.late_cutoff_us.load(Relaxed), t.late_scorer_us.load(Relaxed))
}

/// Selective extension receipts: the rule, the branches that reached the base
/// cutoff and the branches that played past it.
fn root_bag(v: &View) -> usize {
    v.unseen.iter().map(|&n| usize::from(n)).sum::<usize>() - v.opponent_rack_size
}

fn extension_counts(rule: cutoff::greedy::reply::Extension, timing: &cutoff::PipelineTiming) -> String {
    format!(" reply-extend={} extension-eligible={} extension-taken={}", rule.name(),
        timing.extension_eligible.load(Relaxed), timing.extension_taken.load(Relaxed))
}

fn reply_plies_name(plies: ReplyPlies) -> &'static str {
    match plies {
        ReplyPlies::TreeLowBag => "tree-low-bag",
        ReplyPlies::First => "first",
        ReplyPlies::EveryLate => "every-late",
        ReplyPlies::EveryLateTaper => "every-late-taper",
        ReplyPlies::Every => "every",
        ReplyPlies::OwnThirdLowBag => "own-third-low-bag",
    }
}

/// Whether the clocked player scores nonterminal empty-bag cutoff leaves with
/// the network (CRAB_SPATIAL_LEAF_SCORE_EMPTY). On by default; "0" is the A/B
/// opt-out and keeps the native cutoff value there. Only a LeafV2 checkpoint
/// takes empty-bag rows, so an older leaf checkpoint stays off when the
/// variable is unset, and "1" on such a checkpoint is refused by `Actor::new`.
pub fn score_empty_leaves(leaf_v2: bool) -> Result<bool> {
    match std::env::var("CRAB_SPATIAL_LEAF_SCORE_EMPTY").as_deref() {
        Err(std::env::VarError::NotPresent) => Ok(leaf_v2),
        Ok("0") => Ok(false),
        Ok("1") => Ok(true),
        _ => anyhow::bail!("CRAB_SPATIAL_LEAF_SCORE_EMPTY must be 0 or 1"),
    }
}

pub fn exchanges(public: &Public) -> [u16; 2] {
    let mut counts = [0; 2];
    // Seat 0 here means the actor on turn, including when it opened second.
    for (back, (action, _)) in public.history.iter().rev().enumerate() {
        if matches!(action, PublicMove::Exchange(_)) {
            counts[1 - back % 2] += 1;
        }
    }
    counts
}

pub(super) fn hybrid_policy(bag: usize) -> (usize, ReplySearch) {
    if bag >= 15 {
        (4, ReplySearch { k: 4, later_k: 2, plies: ReplyPlies::Every, ..ReplySearch::default() })
    } else {
        (6, ReplySearch::default())
    }
}

impl Actor {
    pub fn searches_bag(&self, bag: usize) -> bool { bag >= 8 || self.reply.late(bag) }

    /// Return a device error at once, for a turn whose time left goes to
    /// another player.
    pub fn fail_at_once(&mut self) { self.slots.scorer_mut().explain_resets = false; }

    pub(super) fn clock_price_model(model: LeafCritic, reply: ReplySearch) -> Result<Self> {
        let mut actor = Self::new(model, 4, 128, true)?;
        actor.reply = reply;
        actor.top_two = false;
        actor.slots.scorer_mut().prime_workspace().map_err(anyhow::Error::msg)?;
        Ok(actor)
    }

    pub fn fixed_model(path: &Path,batch:usize,score_empty:bool) -> Result<Self> {
        let model = crab_arena::weights::load_model(path, "the model", |p| LeafCritic::load(p, Precision::F16).map_err(anyhow::Error::msg))?;
        let mut actor=Self::new(model,2,batch,score_empty)?;
        actor.slots.scorer_mut().use_fixed_shape();
        actor.top_two=true;
        actor.clock_price=None;
        actor.slots.scorer_mut().prime_workspace().map_err(anyhow::Error::msg)?;
        Ok(actor)
    }

    pub fn load_hybrid() -> Result<Self> {
        let path = std::env::var_os("CRAB_SPATIAL_LEAF_MODEL").filter(|v| !v.is_empty())
            .ok_or_else(|| crab_arena::weights::Unavailable("CRAB_SPATIAL_LEAF_MODEL is not set".into()))?;
        Self::load_hybrid_from(Path::new(&path))
    }

    /// The hybrid on the checkpoint at `path`.
    pub fn load_hybrid_from(path: &Path) -> Result<Self> {
        let raw = crab_arena::weights::load_model(path, "the hybrid's weights file", |p| Ok(std::fs::read(p)?))?;
        let model = LeafCritic::from_bytes(&raw, Precision::F16).map_err(anyhow::Error::msg)?;
        let mut actor = Self::new(model, 4, 128, true)?;
        ensure!(!actor.top_two && actor.clock_price.is_none(), "hybrid requires halving without a clock price");
        actor.hybrid_sha256 = Some(crab_arena::arena_record::hash(&raw));
        actor.slots.scorer_mut().prime_workspace().map_err(anyhow::Error::msg)?;
        Ok(actor)
    }

    pub fn load() -> Result<Self> {
        let path = std::env::var_os("CRAB_SPATIAL_LEAF_MODEL").filter(|v| !v.is_empty())
            .ok_or_else(|| crab_arena::weights::Unavailable("CRAB_SPATIAL_LEAF_MODEL is not set".into()))?;
        let depth = std::env::var_os("CRAB_SPATIAL_LEAF_DEPTH")
            .map(|s| s.into_string().map_err(|_| anyhow::anyhow!("invalid spatial depth"))?.parse::<usize>().map_err(anyhow::Error::from))
            .transpose()?;
        let batch = std::env::var("CRAB_SPATIAL_LEAF_BATCH")?.parse()?;
        let model = crab_arena::weights::load_model(Path::new(&path), "CRAB_SPATIAL_LEAF_MODEL", |p| LeafCritic::load(p, Precision::F16).map_err(anyhow::Error::msg))?;
        let score_empty = score_empty_leaves(model.is_v2())?;
        let mut actor = Self::new(model, depth.unwrap_or(2), batch, score_empty)?;
        actor.playing_depths = depth.is_none();
        let k = std::env::var("CRAB_SPATIAL_LEAF_REPLY_K").map_or(Ok(1), |s| s.parse())?;
        let plies = std::env::var("CRAB_SPATIAL_LEAF_REPLY_PLIES").unwrap_or_else(|_| "first".into());
        let field = std::env::var("CRAB_SPATIAL_LEAF_REPLY_FIELD").unwrap_or_else(|_| "static".into());
        let later_k = std::env::var("CRAB_SPATIAL_LEAF_REPLY_LATER_K").ok().map(|s| s.parse()).transpose()?;
        // One rule for every band, or three comma-separated rules (`none` for
        // a band without extension) for bags 14 and below, 15-30 and 31+.
        let extend = std::env::var("CRAB_SPATIAL_LEAF_REPLY_EXTEND").ok();
        let bands: Vec<Option<&str>> = extend.as_deref().map_or_else(|| vec![None], |s| s.split(',').map(|r| (r != "none").then_some(r)).collect());
        let bands = match bands[..] { [one] => [one; 3], [a, b, c] => [a, b, c], _ => anyhow::bail!("reply extension needs one rule or three") };
        let setting = ReplySearch::new(k, &plies).and_then(|r| r.with_field(&field)).and_then(|r| r.with_later_k(later_k)).and_then(|r| r.with_extension_by_band(bands)).map_err(anyhow::Error::msg)?;
        let response = std::env::var("CRAB_SPATIAL_LEAF_RESPONSE_K")
            .map_or(Ok(setting.response_k), |s| s.parse())?;
        actor.reply = setting.with_response_k(response).map_err(anyhow::Error::msg)?;
        if let Ok(value) = std::env::var("CRAB_SPATIAL_LEAF_LATE_EMPTY_NODES") {
            actor.reply.empty_nodes = value.parse()?;
            ensure!(actor.reply.late(2) && matches!(actor.reply.empty_nodes, 64|512|4096), "invalid late empty-bag node cap");
        }
        ensure!(!actor.reply.late(2) || actor.supports_empty, "late search requires LeafV2");
        ensure!(k == 1 || !actor.top_two, "value-searched replies require halving");
        actor.slots.scorer_mut().prime_workspace().map_err(anyhow::Error::msg)?;
        Ok(actor)
    }
    fn new(
        model: LeafCritic,
        depth: usize,
        batch: usize,
        score_empty_leaves: bool,
    ) -> Result<Self> {
        ensure!(
            !score_empty_leaves || model.is_v2(),
            "empty-bag evaluation requires a leaf-v2 checkpoint"
        );
        ensure!(matches!(depth, 2 | 4 | 6));
        let supports_empty = model.is_v2();
        let mut slots = Slots::with_slots(
            LeafSlots::new(model, batch).map_err(anyhow::Error::msg)?,
            2,
            true,
        )
        .map_err(anyhow::Error::msg)?;
        slots.paired_stopping = true;
        let clock_price = std::env::var_os("CRAB_SPATIAL_LEAF_CLOCK_PRICE")
            .map(|s| s.to_str().context("clock price must be UTF-8")?.parse::<f64>().context("invalid clock price"))
            .transpose()?;
        ensure!(clock_price.is_none_or(|p| p.is_finite() && p > 0.));
        Ok(Self {
            slots,
            second: None,
            reply: ReplySearch::default(),
            score_empty_leaves,
            clock_price,
            top_two: match std::env::var("CRAB_SPATIAL_LEAF_TOP_TWO").as_deref() {
                Ok("1") => true, Ok("0") | Err(std::env::VarError::NotPresent) => false,
                _ => anyhow::bail!("CRAB_SPATIAL_LEAF_TOP_TWO must be 0 or 1"),
            },
            batch,
            depth,
            field_size: 64,
            supports_empty,
            playing_depths: false, hybrid_sha256: None,
            rack_model: Default::default(), belief_used: false,
            finalists: None,
            pace: Pace::default(),
        })
    }

}

/// The second net of long analyses (`crab-net-2` in weights.json), if its file
/// is here: the one CRAB_SECOND_LEAF_MODEL names, else the verified one in the
/// weights store. If it is not there, it is fetched in the background, and
/// this analysis goes on with one net: the next one has both.
fn second_net(batch: usize) -> Option<Slots<LeafSlots>> {
    let load = || -> Result<Option<Slots<LeafSlots>>> {
        let named = std::env::var_os("CRAB_SECOND_LEAF_MODEL").filter(|v| !v.is_empty()).map(std::path::PathBuf::from);
        let path = match named {
            Some(path) => Some(path),
            None => crab_arena::weights::Store::from_env()?.find("crab-net-2")?,
        };
        let Some(path) = path else {
            if crate::cli::MAY_FETCH.load(Relaxed) {
                crab_arena::weights::fetch_quietly("crab-net-2");
            }
            return Ok(None);
        };
        let model = crab_arena::weights::load_model(&path, "the second net", |p| LeafCritic::load(p, Precision::F16).map_err(anyhow::Error::msg))?;
        ensure!(model.is_v2(), "{} is not a leaf-v2 checkpoint", path.display());
        let mut scorer = LeafSlots::new(model, batch).map_err(anyhow::Error::msg)?;
        scorer.explain_resets = false;
        scorer.prime_workspace().map_err(anyhow::Error::msg)?;
        Ok(Some(Slots::with_slots(scorer, 2, true).map_err(anyhow::Error::msg)?))
    };
    load().unwrap_or_else(|e| {
        eprintln!("crab: this analysis goes on with one net: {}", format!("{e:#}").replace('\n', "; "));
        None
    })
}

impl Actor {
    /// Analyse with the hybrid's replies and depth for this bag, one
    /// accumulating search (`greedy::anytime`) that `limits` end. `ask` is the
    /// rows shown, the seed, when the request came and the moves that keep up
    /// with the leader; `beside` the CPU's side
    /// of a run without an end, if this may become one.
    #[allow(clippy::too_many_arguments)]
    pub fn analyze(&mut self, lex: &Kwg, klv: &Klv, v: &View, public: &Public, opening: &crab_core::player::analysis::Report,
        ask: (usize, u64, Instant, &[Action]), beside: Option<greedy::anytime::Beside>, deals: &greedy::anytime::Deals,
        limits: &crab_core::player::analysis::Limits, workers: &rayon::ThreadPool,
        report: &mut dyn FnMut(&crab_core::player::analysis::Report))
        -> Result<crab_core::player::analysis::Report> {
        let (depth, reply) = hybrid_policy(root_bag(v));
        self.slots.root_exchanges = exchanges(public);
        self.slots.scorer_mut().begin_turn_timing();
        let batch = self.batch;
        let settings = greedy::anytime::Settings {
            opening, multipv: ask.0, seed: ask.1, start: ask.2, matched: ask.3, depth, reply, batch,
            valuation: if self.score_empty_leaves { greedy::Valuation::ModelWithEmptyLeaves } else { greedy::Valuation::Model { empty_nodes: 0 } },
        };
        let (mirror, load) = (|leaf: greedy::Leaf<'_, '_>| LeafCriticInput::mirrored(lex, leaf), || second_net(batch));
        let long = beside.map(|beside| greedy::anytime::Long { beside, mirror: &mirror, second: &mut self.second, load: &load });
        greedy::anytime::analyze(lex, klv, v, &settings, deals, limits, workers, &mut self.slots, encode, long, report)
            .map_err(anyhow::Error::msg)
    }
}

/// A search leaf as the net's input row.
fn encode(row: greedy::Leaf<'_, '_>) -> LeafCriticInput {
    LeafCriticInput::from_leaf(row)
}

impl<S: greedy::Scorer<LeafCriticInput>> Actor<S> {
    /// Match the v22 producer's protected halving cuts in fixed-work replays.
    #[cfg(feature = "stage2")]
    pub(crate) fn protect_static_leader(&mut self, protect: bool) {
        self.slots.leader_guard = protect.then_some(true);
    }

    #[cfg(feature = "stage2")]
    pub fn brokered(scorer: S, batch: usize, supports_empty: bool) -> Result<Self> {
        let mut slots = Slots::with_slots(scorer, 2, true).map_err(anyhow::Error::msg)?;
        slots.paired_stopping = true;
        Ok(Self {
            slots, second: None, reply: ReplySearch::default(), batch, supports_empty, playing_depths: false, hybrid_sha256: None, finalists: None, pace: Pace::default(), depth: 2, top_two: true,
            rack_model: Default::default(), belief_used: false,
            score_empty_leaves: false, clock_price: None, field_size: 64,
        })
    }

    pub fn greedy_clocked(&mut self, lex:&Kwg, klv:&Klv, v:&View, public:&Public, seed:u64,
        deadline:Instant, workers:&rayon::ThreadPool, options:FixedSearch) -> Result<(Choice,String)> {
        self.depth = options.depth;
        self.top_two = false;
        self.field_size = options.field_size;
        ensure!(!options.score_empty || self.supports_empty);
        self.score_empty_leaves = options.score_empty;
        self.reply = ReplySearch::default();
        self.turn(lex, klv, v, public, seed, deadline, u64::MAX, workers)
    }

    pub fn is_hybrid(&self) -> bool { self.hybrid_sha256.is_some() }

    /// Why a game turn at this bag is crab-deep-v2's to search though this
    /// player has a net, or None for a turn of its own. `time` is a clocked
    /// turn's. An analysis does not ask: it searches every bag it supports.
    pub fn hands_over(&mut self, bag: usize, time: Option<Duration>) -> Option<&'static str> {
        if self.is_hybrid() { self.pace.hands_over(bag, time) } else { None }
    }

    /// Plies of the playing search, the root move included.
    pub fn depth(&self) -> usize {
        self.depth
    }

    pub fn set_playing_depth(&mut self, bag: usize) {
        if self.is_hybrid() {
            (self.depth, self.reply) = hybrid_policy(bag);
            self.slots.control = Default::default();
            return;
        }
        if self.playing_depths && bag >= 8 && !self.top_two && self.reply.k == 1 {
            self.depth = if bag <= 14 { 6 } else { 4 };
        }
    }

    pub fn fixed(&mut self, lex:&Kwg, klv:&Klv, v:&View, public:&Public, seed:u64,
        until:Instant, workers:&rayon::ThreadPool, options:FixedSearch) -> Result<(Choice,String)> {
        self.fixed_with_reply(lex, klv, v, public, seed, until, workers, options, ReplySearch::default(), false)
    }

    pub fn fixed_with_reply(&mut self, lex:&Kwg, klv:&Klv, v:&View, public:&Public, seed:u64,
        until:Instant, workers:&rayon::ThreadPool, options:FixedSearch, reply:ReplySearch,
        net_budget:bool) -> Result<(Choice,String)> {
        self.fixed_from(lex, klv, v, exchanges(public), seed, until, workers, options, reply, net_budget)
    }

    /// `fixed_with_reply` for a position reached inside a simulated game,
    /// which has no public history. `exchanged` counts the mover's and then
    /// the opponent's exchanges so far, as `exchanges` reads them from a history.
    pub fn fixed_from(&mut self, lex:&Kwg, klv:&Klv, v:&View, exchanged:[u16;2], seed:u64,
        until:Instant, workers:&rayon::ThreadPool, options:FixedSearch, reply:ReplySearch,
        net_budget:bool) -> Result<(Choice,String)> {
        let FixedSearch { budget, depth, top_two, field_size, score_empty, known_opponent } = options;
        ensure!(reply.k == 1 || net_budget, "value-searched replies require net-evaluation accounting");
        ensure!(!net_budget || !top_two, "net-evaluation budgeting requires halving");
        self.reply=reply;
        ensure!(!(score_empty || reply.late(2)) || self.supports_empty,"empty-bag evaluation requires a leaf-v2 checkpoint");
        self.depth=depth;
        self.top_two=top_two;
        self.field_size=field_size;
        self.score_empty_leaves=score_empty;
        self.slots.known_opponent=known_opponent;
        let t=self.search_with_clock(lex,klv,v,exchanged,seed,until,0,workers,None,Some((budget, net_budget)),None);
        self.slots.known_opponent=None;
        let t=t?;
        let field=t.choice.candidates.len() as u64;
        let rollouts: u64 = t.choice.candidates.iter().map(|c| c.samples).sum();
        let staged = t.native_screen_rounds.and(reply.late_stage_worlds);
        let budget = staged.map_or(budget, |n| 2*n);
        let used = if staged.is_some() { t.choice.rounds } else if net_budget { t.submitted } else { rollouts };
        if let Some(n) = staged {
            ensure!(used == 2*n && t.choice.candidates.iter().all(|c| c.samples == n || c.samples == 2*n));
        }
        ensure!(Instant::now()<until && !t.fallback && used<=budget);
        let (allocator, ledger) = if let Some(a) = t.allocation {
            match a.stop {
                cutoff::top_two::Stop::DealLimit => ensure!(budget-used<2,"unspent fixed branch work"),
                cutoff::top_two::Stop::OnlyCandidate | cutoff::top_two::Stop::Separated => (),
                _ => anyhow::bail!("unexpected finite-work stop {:?}",a.stop),
            }
            let shared = a.closest_rival.map_or(0, |p| p.shared_deals);
            let se = a.closest_rival.and_then(|p| p.standard_error).map_or_else(|| "none".into(), |se| se.to_string());
            ("top-two", format!("full={} paired={} stop={:?} challengers={} closest-shared={shared} closest-se={se}",
                a.full_deals,a.pair_deals,a.stop,a.challengers))
        } else {
            ensure!(!top_two && (net_budget || budget-used<2 || (field==1 && used==1)));
            let samples = t.choice.candidates.iter().map(|c| c.samples.to_string()).collect::<Vec<_>>().join(",");
            let free = t.timing.trailing_free_worlds.load(Relaxed);
            let limit = t.timing.free_world_limit.load(Relaxed);
            let stop = if staged.is_some() { "WorldLimit" } else if field == 1 { "OnlyCandidate" }
                else if limit > 0 && free == limit { "NoEvaluations" }
                else { "DealLimit" };
            let mut stages = format!("samples={samples} stop={stop}");
            if net_budget && staged.is_none() {
                stages.push_str(&format!(" trailing-free-worlds={free} free-world-limit={limit}"));
            }
            ("halving", stages)
        };
        let score_empty = u8::from(self.score_empty_leaves);
        let unit = if staged.is_some() { "late-stage-worlds" } else if net_budget { "net-evaluations" } else { "branch-leaves" };
        let mut trace=format!("allocator={allocator} precision=fp16 score-empty-leaves={score_empty} plies={depth} work-unit={unit} cap={budget} used={used} field={field} {ledger} neural={} submitted={}",t.committed,t.submitted);
        trace.push_str(&format!(" rollouts={rollouts} net-evaluations={} scorer-batches={} reply-k={} reply-plies={}",
            t.submitted,t.timing.submitted_batches.load(Relaxed),reply.k,reply_plies_name(reply.plies)));
        trace.push_str(&format!(" reply-field={}", reply.field.name()));
        let chosen = t.choice.candidates.iter().find(|c| c.action == t.choice.action)
            .context("fixed choice absent from its standings")?;
        trace.push_str(&format!(" chosen-mp={:.12}", chosen.mean));
        if reply.schedule.is_some() {
            trace.push_str(&format!(" depth-rounds={}", serde_json::to_string(&self.slots.depth_rounds)?));
        }
        if let Some(rounds) = t.native_screen_rounds {
            let samples = t.choice.candidates.iter().map(|c| c.samples.to_string()).collect::<Vec<_>>().join(",");
            trace.push_str(&format!(" native-screen-worlds={rounds} native-screen-us={} finalist-samples={samples}", t.admission.as_micros()));
        }
        if reply.plies == ReplyPlies::Every || reply.late(2) { trace.push_str(&format!(" reply-later-k={}", reply.later_k)); }
        if let Some(rule) = reply.extension_at(root_bag(v)) { trace.push_str(&extension_counts(rule, &t.timing)); }
        if reply.late(v.unseen.iter().map(|&n| usize::from(n)).sum::<usize>() - v.opponent_rack_size) { trace.push_str(&late_counts(&t.timing, reply.empty_nodes, self.slots.scorer_mut().turn_device_timing().0)); }
        if reply.plies == ReplyPlies::TreeLowBag { trace.push_str(&format!(" response-k={}",reply.response_k)); }
        if reply.k > 1 { trace.push_str(" reply-view=public-mover"); }
        if let Some(known)=known_opponent {
            trace.push_str(&format!(" opponent-kept={}",known.iter().map(|&n| u32::from(n)).sum::<u32>()));
        }
        Ok((t.choice,trace))
    }

    pub fn price_switches(&mut self, lex:&Kwg, klv:&Klv, view:&View, public:&Public,
        field:Vec<crab_core::player::Candidate>, seed:u64, worlds:u64, workers:&rayon::ThreadPool) -> Result<Choice> {
        self.slots.root_exchanges = exchanges(public);
        let until = Instant::now()+Duration::from_secs(600);
        let choice = greedy::search(lex, klv, view, field, seed, until, worlds, workers, Horizon::Two,
            self.batch, greedy::Valuation::ModelWithEmptyLeaves, &mut self.slots, &cutoff::PipelineTiming::default(),
            LeafCriticInput::from_leaf).map_err(anyhow::Error::msg)?;
        ensure!(Instant::now()<until && choice.candidates.iter().all(|c| c.samples==worlds));
        Ok(choice)
    }
    fn search(
        &mut self,
        lex: &Kwg,
        klv: &Klv,
        v: &View,
        public: &Public,
        seed: u64,
        deadline: Instant,
        worlds: u64,
        workers: &rayon::ThreadPool,
    ) -> Result<Turn> {
        self.search_with_clock(lex, klv, v, exchanges(public), seed, deadline, worlds, workers, None, None, None)
    }
    fn search_with_clock(
        &mut self,
        lex: &Kwg,
        klv: &Klv,
        v: &View,
        exchanged: [u16; 2],
        seed: u64,
        deadline: Instant,
        worlds: u64,
        workers: &rayon::ThreadPool,
        clock: Option<cutoff::top_two::TurnClock>,
        branch_cap: Option<(u64,bool)>,
        native_screen_deadline: Option<Instant>,
    ) -> Result<Turn> {
        self.slots.scorer_mut().begin_turn_timing();
        let admission = Instant::now();
        let mut field = cutoff::deep_candidates(lex, klv, v);
        field.truncate(self.field_size);
        if let Some(keep) = &self.finalists {
            field.retain(|c| keep.contains(&c.action));
        }
        let bag = v.unseen.iter().map(|&n| usize::from(n)).sum::<usize>() - v.opponent_rack_size;
        let native_screen_rounds = if self.reply.late(bag) {
            let screen_worlds = if native_screen_deadline.is_some() { u64::MAX } else { greedy::reply::LATE_SCREEN_WORLDS };
            let (ranked, rounds) = greedy::reply::late_finalists(lex, klv, v, field, seed,
                native_screen_deadline.unwrap_or(deadline), screen_worlds, workers);
            field = ranked;
            Some(rounds)
        } else { None };
        let admission = admission.elapsed();
        let worlds = if let Some((cap,_)) = branch_cap && self.top_two {
            let scout=cutoff::top_two::SCOUT;
            let cost=scout*field.len() as u64;
            ensure!(cap>=cost,"cap cannot complete full-field scout");
            scout + (cap-cost)/2
        } else { worlds };
        let mut allocation=None;
        self.slots.root_exchanges = exchanged;
        let timing = cutoff::PipelineTiming::default();
        let diagnostic = std::env::var_os("CRAB_LEAF_PIPELINE_TRACE").is_some();
        let generated = std::sync::atomic::AtomicU64::default();
        let started = Instant::now();
        let horizon = match self.depth {
            2 => Horizon::Two,
            4 => Horizon::FourFromBag(0),
            6 => Horizon::Six,
            _ => unreachable!(),
        };
        // At bags 8 to 14 the net's lines are crab-deep-v2's own, so both
        // engines judge every one of them.
        let valuation = if self.is_hybrid() && bag < 15 { greedy::Valuation::BothJudges }
                        else if self.score_empty_leaves { greedy::Valuation::ModelWithEmptyLeaves }
                        else { greedy::Valuation::Model { empty_nodes: 0 } };
        let encode = |row: greedy::Leaf<'_, '_>| {
            crab_core::profile_scope!(Encode);
            if diagnostic { generated.fetch_add(1, Relaxed); }
            LeafCriticInput::from_leaf(row)
        };
        let choice = if self.top_two {
            let options = cutoff::top_two::Options { clock, ..cutoff::top_two::Options::for_device(worlds, self.batch) };
            let (choice, report) = greedy::search_top_two(lex, klv, v, field, seed, deadline, worlds,
                workers, horizon, self.batch, valuation, &mut self.slots, &timing, options, encode)
                .map_err(anyhow::Error::msg)?;
            let samples: u64 = choice.candidates.iter().map(|c| c.samples).sum();
            ensure!(samples == choice.candidates.len() as u64 * report.full_deals + 2 * report.pair_deals);
            ensure!(choice.rounds == report.full_deals + report.pair_deals);
            if diagnostic { eprintln!("top_two depth={} packet={} stop={:?} field={} full={} pairs={} samples={}",
                self.depth, options.packet, report.stop, choice.candidates.len(), report.full_deals, report.pair_deals, samples); }
            allocation=Some(report);
            choice
        } else if branch_cap.is_some_and(|(_,net)| net) || self.reply.k > 1 {
            let budget = match branch_cap {
                Some((cap,_)) => self.reply.late_stage_worlds.filter(|_| self.reply.late(bag)).map_or(greedy::ReplyBudget::Evaluations(cap), greedy::ReplyBudget::LateStages),
                None if self.is_hybrid() && bag >= 15 => {
                    let waves_per_cut = if worlds == u64::MAX { None } else {
                        Some(std::num::NonZeroU32::new(worlds.try_into()?).context("zero hybrid waves")?)
                    };
                    greedy::ReplyBudget::Controlled { waves_per_cut }
                }
                None if worlds==u64::MAX => greedy::ReplyBudget::Evaluations(u64::MAX),
                None => greedy::ReplyBudget::Worlds(worlds),
            };
            greedy::search_reply_halving(lex, klv, v, field, seed, deadline,
                budget, workers, horizon, self.batch,
                valuation, &mut self.slots, &timing, encode, self.reply).map_err(anyhow::Error::msg)?
        } else if let Some((cap,_)) = branch_cap {
            greedy::search_fixed_halving(lex, klv, v, field, seed, deadline, cap, workers, horizon, self.batch,
                valuation, &mut self.slots, &timing, encode).map_err(anyhow::Error::msg)?
        } else {
            greedy::search(lex, klv, v, field, seed, deadline, worlds, workers, horizon, self.batch,
                valuation, &mut self.slots, &timing, encode).map_err(anyhow::Error::msg)?
        };
        let committed = timing.committed_neural.load(Relaxed);
        if diagnostic {
            eprintln!("leaf_pipe wall_us={} generation_us={} sender_wait_us={} producer_wait_us={} receiver_wait_us={} generated={} submitted={} committed={} batches={}",
                started.elapsed().as_micros(),timing.generation_us.load(Relaxed),timing.sender_wait_us.load(Relaxed),
                timing.producer_wait_us.load(Relaxed),timing.receiver_wait_us.load(Relaxed),generated.load(Relaxed),
                timing.submitted_neural.load(Relaxed),committed,timing.submitted_batches.load(Relaxed));
        }
        let settled = timing.committed_terminal.load(Relaxed)
            + timing.committed_empty_proof.load(Relaxed)
            + timing.committed_empty_native.load(Relaxed);
        ensure!(
            committed + settled == choice.candidates.iter().map(|c| c.samples).sum::<u64>(),
            "committed common-deal ledger mismatch"
        );
        Ok(Turn {
            allocation,
            fallback: choice.rounds == 0,
            choice,
            committed,
            submitted: timing.submitted_neural.load(Relaxed),
            timing, admission, native_screen_rounds,
        })
    }
    /// Offline replay of one separated playing turn: the timed first search to
    /// `first_deadline`, then the six-ply finalist search at a fixed leaf cap.
    /// Returns the first leader, the deep choice and the deep search's mean
    /// margin of its choice over the first leader (match points).
    #[allow(clippy::too_many_arguments)]
    pub fn deepen_probe(&mut self, lex:&Kwg, klv:&Klv, v:&View, public:&Public, seed:u64,
        first_deadline:Instant, deep_cap:u64, workers:&rayon::ThreadPool)
        -> Result<(crab_core::movegen::Action, crab_core::movegen::Action, f64, u64, u64)> {
        let bag = root_bag(v);
        self.set_playing_depth(bag);
        ensure!(self.depth == 4 && !self.top_two && self.reply.k == 1, "probe needs the playing challenger at bags 15+");
        let t = self.search_with_clock(lex, klv, v, exchanges(public), seed, first_deadline, u64::MAX, workers, None, None, None)?;
        ensure!(!t.fallback, "first search fell back");
        let mut ranked = t.choice.candidates.clone();
        ranked.sort_by(|a, b| b.samples.cmp(&a.samples).then(b.mean.total_cmp(&a.mean)));
        let mut keep = vec![t.choice.action];
        keep.extend(ranked.iter().map(|c| c.action).filter(|&a| a != t.choice.action).take(3));
        self.finalists = Some(keep);
        self.depth = 6;
        let far = Instant::now() + Duration::from_secs(3600);
        let deep = self.search_with_clock(lex, klv, v, exchanges(public), seed ^ 0x6a09_e667_f3bc_c908, far, u64::MAX, workers, None, Some((deep_cap, false)), None);
        self.finalists = None;
        self.depth = 4;
        let deep = deep?;
        let mean = |a| deep.choice.candidates.iter().find(|c| c.action == a).map(|c| c.mean);
        let margin = mean(deep.choice.action).zip(mean(t.choice.action)).map_or(f64::NAN, |(x, y)| x - y);
        Ok((t.choice.action, deep.choice.action, margin, t.choice.rounds, deep.choice.rounds))
    }

    /// Offline replay of one contested playing turn: the same timed search to
    /// `base` and again to `extended`, on the same seed. Returns both choices
    /// and the extended search's mean margin of its choice over the base choice.
    #[allow(clippy::too_many_arguments)]
    pub fn extend_probe(&mut self, lex:&Kwg, klv:&Klv, v:&View, public:&Public, seed:u64,
        base: Duration, extended: Duration, workers:&rayon::ThreadPool)
        -> Result<(crab_core::movegen::Action, crab_core::movegen::Action, f64, u64, u64)> {
        self.set_playing_depth(root_bag(v));
        ensure!(!self.top_two && self.reply.k == 1, "probe needs the playing challenger");
        let a = self.search_with_clock(lex, klv, v, exchanges(public), seed, Instant::now() + base, u64::MAX, workers, None, None, None)?;
        let b = self.search_with_clock(lex, klv, v, exchanges(public), seed, Instant::now() + extended, u64::MAX, workers, None, None, None)?;
        ensure!(!a.fallback && !b.fallback, "search fell back");
        let mean = |x| b.choice.candidates.iter().find(|c| c.action == x).map(|c| c.mean);
        let margin = mean(b.choice.action).zip(mean(a.choice.action)).map_or(f64::NAN, |(x, y)| x - y);
        Ok((a.choice.action, b.choice.action, margin, a.choice.rounds, b.choice.rounds))
    }

    /// The turn on `deadline`: to its target, or to its hard limit under the
    /// top-two clock, which prices every packet past the target itself.
    pub fn turn(
        &mut self,
        lex: &Kwg,
        klv: &Klv,
        v: &View,
        public: &Public,
        seed: u64,
        deadline: impl Into<Deadline>,
        worlds: u64,
        workers: &rayon::ThreadPool,
    ) -> Result<(Choice, String)> {
        let turn: Deadline = deadline.into();
        let clock = self.clock_price.filter(|_| self.top_two).map(|price| cutoff::top_two::TurnClock::new(turn, price));
        let deadline = turn.until(clock.is_some());
        let native_grant = (worlds == u64::MAX && self.reply.late(2)).then(||
            turn.start + deadline.saturating_duration_since(turn.start) / 2);
        // A finite hybrid replay takes whole K4 waves per cut above bag 14
        // and a fixed branch allowance for greedy successive halving below it.
        let cap = (self.is_hybrid() && worlds != u64::MAX && root_bag(v) < 15)
            .then_some((worlds, false));
        // Live SNIS weights reach the hybrid's halving, controls and
        // protection. The other spatial-leaf searches would ignore them.
        ensure!(!self.rack_model.weighted() || (self.is_hybrid() && !self.top_two),
            "--rack-model {} needs the hybrid's successive halving", self.rack_model);
        self.slots.root_belief = crab_core::belief::RootBelief::prepare(
            lex, klv, v, self.rack_model, seed, deadline,
        ).map(std::sync::Arc::new);
        let searched = Instant::now();
        let result = self.search_with_clock(lex, klv, v, exchanges(public), seed, deadline, worlds, workers, clock, cap, native_grant);
        let inferred = self.slots.root_belief.take().is_some();
        self.belief_used = inferred;
        let t = result?;
        if self.is_hybrid() && worlds == u64::MAX {
            if root_bag(v) >= 15 {
                self.pace.learn_controlled(&self.slots.control);
            } else {
                self.pace.learn_rollouts(t.choice.candidates.iter().map(|c| c.samples).sum(), searched.elapsed().as_secs_f64());
            }
        }
        let mut trace = format!(
            "search=spatial-leaf plies={} batch={} spatial-leaf-fallback={} crab-rounds={} committed-leaves={} submitted-leaves={}",
            self.depth,
            self.batch,
            u8::from(t.fallback),
            t.choice.rounds,
            t.committed,
            t.submitted
        );
        trace.push_str(&format!(" score-empty-leaves={}", u8::from(self.score_empty_leaves)));
        if inferred { trace.push_str(&format!(" belief={}", self.rack_model.as_str())); }
        if let Some(snis) = self.slots.snis.take() { trace.push_str(&format!(" {snis}")); }
        let rollouts: u64 = t.choice.candidates.iter().map(|c| c.samples).sum();
        trace.push_str(&format!(" rollouts={rollouts} net-evaluations={} scorer-batches={} reply-k={} reply-plies={}",
            t.submitted,t.timing.submitted_batches.load(Relaxed),self.reply.k,reply_plies_name(self.reply.plies)));
        trace.push_str(&format!(" reply-field={}", self.reply.field.name()));
        if let Some(rule) = self.reply.extension_at(root_bag(v)) { trace.push_str(&extension_counts(rule, &t.timing)); }
        if self.reply.schedule.is_some() {
            trace.push_str(&format!(" depth-rounds={}", serde_json::to_string(&self.slots.depth_rounds)?));
        }
        if let Some(rounds) = t.native_screen_rounds {
            let samples = t.choice.candidates.iter().map(|c| c.samples.to_string()).collect::<Vec<_>>().join(",");
            trace.push_str(&format!(" native-screen-worlds={rounds} native-screen-us={} finalist-samples={samples}", t.admission.as_micros()));
        }
        if self.reply.plies == ReplyPlies::Every || self.reply.late(2) { trace.push_str(&format!(" reply-later-k={}", self.reply.later_k)); }
        if self.reply.late(v.unseen.iter().map(|&n| usize::from(n)).sum::<usize>() - v.opponent_rack_size) { trace.push_str(&late_counts(&t.timing, self.reply.empty_nodes, self.slots.scorer_mut().turn_device_timing().0)); }
        if self.reply.plies == ReplyPlies::TreeLowBag { trace.push_str(&format!(" response-k={}",self.reply.response_k)); }
        if self.reply.k > 1 { trace.push_str(" reply-view=public-mover"); }
        if let Some(sha) = &self.hybrid_sha256 {
            let c = &self.slots.control;
            if c.width > 0 {
                trace.push_str(&format!(" cv-beta={} cv-ratio={} cv-screen={} cv-us={} cv-width={} cv-native={} cpu-worlds={} cpu-rollouts={} deeper-worlds={} net-part={:.3} net-value={:.5} cpu-value={:.5}",
                    greedy::ControlStats::BETA, greedy::ControlStats::MULTIPLE, c.screen, c.screen_us,
                    c.width, c.native_branches, c.cpu_worlds, c.cpu_rollouts, c.deeper_worlds, c.net_part, c.net_value, c.cpu_value));
            }
            let gap_se = if c.width > 0 { c.gap_se } else { f64::from_bits(t.timing.gap_se.load(Relaxed)) };
            trace.push_str(&crate::crab::verdict(&t.choice, gap_se));
            trace.push_str(&format!(" model-sha256={sha}"));
            let (device_us, timed_batches) = self.slots.scorer_mut().turn_device_timing();
            trace.push_str(&format!(" device-us={device_us} timed-batches={timed_batches} scorer-route=direct broker-wait-us=0 generation-us={} sender-wait-us={} producer-wait-us={} return-wait-us={} submit-us={}",
                t.timing.generation_us.load(Relaxed), t.timing.sender_wait_us.load(Relaxed),
                t.timing.producer_wait_us.load(Relaxed), t.timing.receiver_wait_us.load(Relaxed),
                t.timing.submit_us.load(Relaxed)));
        }
        if self.top_two {
            let packet = cutoff::top_two::Options::for_device(worlds, self.batch).packet;
            let a = t.allocation.context("missing clocked allocation")?;
            trace.push_str(&format!(" hard-grant-us={}", deadline.saturating_duration_since(turn.start).as_micros()));
            let candidates = t.choice.candidates.len();
            let branches = candidates as u64 * a.full_deals + 2 * a.pair_deals;
            trace.push_str(&format!(" allocator=top-two packet={packet} stop={:?} candidates={candidates} branch-leaves={branches} full-deals={} pair-deals={} extensions={}",
                a.stop, a.full_deals, a.pair_deals, a.extension_packets));
            let times = &t.timing;
            let (device_us, timed_batches) = self.slots.scorer_mut().turn_device_timing();
            trace.push_str(&format!(" admission-us={} generation-us={} sender-wait-us={} producer-wait-us={} return-wait-us={} submit-us={} device-us={} timed-batches={} submitted-batches={}",
                t.admission.as_micros(), times.generation_us.load(Relaxed), times.sender_wait_us.load(Relaxed),
                times.producer_wait_us.load(Relaxed), times.receiver_wait_us.load(Relaxed), times.submit_us.load(Relaxed),
                device_us, timed_batches, times.submitted_batches.load(Relaxed)));
        }
        Ok((t.choice, trace))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crab_core::{Seat, referee};

    /// The net takes a turn only when this machine's measured pace buys two
    /// waves a cut.
    #[test]
    fn the_net_takes_the_turns_its_measured_pace_can_fill() {
        let ms = |n| Some(Duration::from_millis(n));
        let mut pace = Pace::default();
        for (bag, time, want) in [(40, ms(1500), None), (31, ms(500), Some("short")), (8, ms(1500), None), (14, ms(100), Some("short")),
            (15, ms(1500), None), (30, ms(500), Some("short")), (31, None, None), (14, None, None)] {
            assert_eq!(pace.hands_over(bag, time), want, "bag {bag} {time:?}");
        }
        // A device five times slower moves the crossover, at its own bags.
        let mut pace = Pace::default();
        let slow = greedy::ControlStats { screen: 192, screen_us: 180_000, waves: 8, waves_us: 3_200_000, ..Default::default() };
        for _ in 0..6 { pace.learn_controlled(&slow); }
        assert!((3.5..4.5).contains(&pace.least(40)) && pace.least(10) < 0.5, "{pace:?}");
        // One turn stalled with no wave back is not held against it for good.
        let mut pace = Pace::default();
        pace.learn_controlled(&greedy::ControlStats { screen: 0, screen_us: 330_000, waves: 0, waves_us: 670_000, ..Default::default() });
        let passed = (0..100).take_while(|_| pace.hands_over(40, ms(1500)).is_some()).count();
        assert!((1..20).contains(&passed), "{passed}");
    }

    /// A stop, or a stall, before the device has given much back is no price
    /// for a rollout: taken for one, it kept the net out of the next turns.
    /// A device that is slow in earnest is still found out.
    #[test]
    fn a_turn_cut_short_does_not_shut_the_net_out() {
        let passed = |pace: Pace, ms| {
            let mut pace = pace;
            (0..200).take_while(|_| pace.hands_over(11, Some(Duration::from_millis(ms))).is_some()).count()
        };
        // Rollouts, seconds, and the turns of 1.5, 2.5 and 10 s passed over after them.
        for (rollouts, seconds, want) in [
            (0, 0.01, [0, 0, 0]),
            (0, 0.2, [0, 0, 0]),
            (0, 2., [8, 3, 0]),
            (300, 1.5, [5, 1, 0]),
            (30_000, 1.5, [0, 0, 0]),
            // Ten times as slow as the default, measured.
            (3_000, 1.5, [2, 0, 0]),
        ] {
            let mut pace = Pace::default();
            pace.learn_rollouts(rollouts, seconds);
            assert_eq!([1500, 2500, 10_000].map(|ms| passed(pace, ms)), want, "{rollouts} rollouts in {seconds} s: {pace:?}");
        }
    }

    /// A screen cut short, or a search that ended before its first wave, says
    /// how long they take at least, never that they take less.
    #[test]
    fn a_turn_cut_short_never_makes_screen_or_waves_cheaper() {
        let ended = |screen, us| greedy::ControlStats { screen, screen_us: us, waves: 0, waves_us: us, ..Default::default() };
        let (fresh, mut pace) = (Pace::default(), Pace::default());
        for screen in [0, 32, 160] { pace.learn_controlled(&ended(screen, 5_000)); }
        assert_eq!((pace.screen, pace.wave), (fresh.screen, fresh.wave));
        pace.learn_controlled(&ended(32, 670_000));
        assert!(pace.screen > fresh.screen && pace.wave > fresh.wave, "{pace:?}");
    }

    /// Exercise the actual producers without constructing a CUDA device. A
    /// constant test scorer checks the ledger, not the strength of the policy.
    #[cfg(all(feature = "search-profile", feature = "stage2"))]
    #[test]
    #[ignore = "requires CRAB_KWG and CRAB_KLV English NWL23"]
    fn hybrid_profile_accounts_for_every_return() -> Result<()> {
        use crab_core::search_profile::{self, Group, Phase, Session};
        struct TestSlots([usize; 2]);
        impl greedy::Scorer<LeafCriticInput> for TestSlots {
            fn submit(&mut self, slot: usize, rows: &[LeafCriticInput]) -> Result<(), String> {
                assert_eq!(self.0[slot], 0);
                self.0[slot] = rows.len();
                search_profile::submitted(slot, rows.len(), rows.len().next_power_of_two());
                Ok(())
            }
            fn ready(&mut self, slot: usize) -> Result<bool, String> {
                Ok(self.0[slot] > 0)
            }
            fn wait_ready(&mut self, slot: usize, _: Instant) -> Result<bool, String> {
                self.ready(slot)
            }
            fn collect(&mut self, slot: usize, out: &mut Vec<f32>) -> Result<(), String> {
                assert!(out.is_empty());
                out.resize(std::mem::take(&mut self.0[slot]), 0.5);
                search_profile::collected(slot, 0.125, 0.1, out);
                Ok(())
            }
        }
        let lex = Kwg::from_bytes(&std::fs::read(std::env::var("CRAB_KWG")?)?)
            .map_err(anyhow::Error::msg)?;
        lex.word_map();
        let klv = Klv::from_bytes(&std::fs::read(std::env::var("CRAB_KLV")?)?)
            .map_err(anyhow::Error::msg)?;
        let workers = rayon::ThreadPoolBuilder::new().num_threads(3).build()?;
        let mut actor = Actor::brokered(TestSlots([0; 2]), 128, true)?;
        actor.rack_model = crab_core::belief::RackBelief::RackNet;
        actor.top_two = false;
        actor.score_empty_leaves = true;
        actor.hybrid_sha256 = Some("test".into());
        let mut state = referee::Referee::new(73);
        let mut seen = [false; 3];
        for ply in 0..50 {
            let obs = state.observation(if ply % 2 == 0 { Seat::First } else { Seat::Second });
            let view = View::of(&obs);
            let bag = obs.bag_size;
            if bag < 8 { break }
            let band = usize::from(bag <= 30) + usize::from(bag < 15);
            let choice = if seen[band] {
                crab_core::player::static_choice(&lex, &klv, &view)
            } else {
                seen[band] = true;
                actor.set_playing_depth(bag);
                let session = Session::start(&workers, true);
                let (choice, trace) = actor.turn(
                    &lex, &klv, &view, obs.public, 73, Instant::now()+Duration::from_secs(120),
                    if bag < 15 { 3072 } else { 1 }, &workers,
                )?;
                let p = session.finish();
                assert_eq!(trace.contains(" belief=racknet"), view.last.as_ref().is_some_and(|x| x.draws() < 7));
                assert!(actor.slots.root_belief.is_none());
                let rows = p.batches.iter().map(|b| b.rows).sum::<usize>();
                assert!(rows > 0 && rows == p.score_tape.len());
                assert!(p.batches.iter().all(|b| b.device_ns == Some(125_000) && b.post_upload_ns == Some(100_000)));
                assert_eq!(p.stale_collections, 0);
                assert!(trace.contains(&format!("net-evaluations={rows} ")));
                assert!(trace.contains(&format!("scorer-batches={} ", p.batches.len())));
                let charges = || p.threads.iter().flat_map(|t| &t.charges);
                for phase in [Phase::Movegen, Phase::CrossChecks, Phase::Refill, Phase::Draw,
                              Phase::Replies, Phase::Allocation, Phase::Submit, Phase::Encode] {
                    assert!(charges().any(|c| c.phase == phase), "missing {phase:?}");
                }
                assert_eq!(charges().any(|c| c.group == Group::Screen), bag >= 15);
                assert_eq!(charges().any(|c| c.group == Group::Control), bag >= 15);
                assert_eq!(charges().any(|c| c.group == Group::K1), bag < 15);
                for t in p.threads {
                    assert_eq!(t.span_ns, t.idle_or_unscoped_ns + t.charges.iter().map(|c| c.ns).sum::<u64>());
                }
                choice
            };
            let action = referee::Action::try_from(choice.action).map_err(anyhow::Error::msg)?;
            assert_eq!(state.play(action, |w| lex.contains_word(w)), Ok(choice.score));
            if seen[2] { break }
        }
        assert!(seen.into_iter().all(|v| v));
        Ok(())
    }

    #[test]
    #[ignore = "requires the Gate 1 checkpoint, NWL23 graph and KLV2"]
    fn gate_checkpoint_plays_a_referee_legal_move() -> Result<()> {
        let lex = Kwg::from_bytes(&std::fs::read(std::env::var("GEN0_KWG")?)?)
            .map_err(anyhow::Error::msg)?;
        lex.word_map();
        let klv = Klv::from_bytes(&std::fs::read(std::env::var("GEN0_KLV")?)?)
            .map_err(anyhow::Error::msg)?;
        let mut game = referee::Referee::new(73);
        let obs = game.observation(Seat::First);
        let workers = rayon::ThreadPoolBuilder::new().num_threads(12).build()?;
        let mut actor = Actor::load()?;
        let t = actor.search(
            &lex,
            &klv,
            &View::of(&obs),
            obs.public,
            73,
            Instant::now() + Duration::from_secs(60),
            8,
            &workers,
        )?;
        ensure!(!t.fallback && t.committed > 0);
        let action = referee::Action::try_from(t.choice.action).map_err(anyhow::Error::msg)?;
        let score = game
            .play(action, |word| lex.contains_word(word))
            .map_err(anyhow::Error::msg)?;
        ensure!(score == t.choice.score);
        Ok(())
    }
}

/// crab-arena leaf-size-bench PAIR LEG PLY KWG KLV GPU_CSV REPEATS
/// The replay loader verifies the transcript board and clock. Each measured
/// interval begins before native root generation and ends at the committed choice.
pub fn bench(
    lex: &Kwg,
    klv: &Klv,
    obs: &Observation<'_, Public, Vec<Draw>>,
    seed: u64,
    ms: u64,
    args: &[String],
    audit: bool,
) -> Result<()> {
    let view = View::of(obs);
    let score_empty = args.last().is_some_and(|s| s == "--score-empty-leaves");
    let args = &args[..args.len() - usize::from(score_empty)];
    if let [flag, spec] = args && flag == "--routing-check" {
        let workers = rayon::ThreadPoolBuilder::new().num_threads(12).build()?;
        for depth in [2, 4, 6] {
            let model = LeafCritic::new(spec, seed, Precision::F16).map_err(anyhow::Error::msg)?;
            let mut actor = Actor::new(model, depth, 128, score_empty)?;
            ensure!(actor.top_two);
            actor.slots.scorer_mut().prime_workspace().map_err(anyhow::Error::msg)?;
            let before = actor.slots.scorer().workspace_allocations();
            for expired in [true, false] {
                let start = Instant::now();
                let deadline = if expired { start } else { start + Duration::from_secs(30) };
                let (choice, trace) = actor.turn(lex, klv, &view, obs.public, seed, deadline, 64, &workers)?;
                ensure!(choice.candidates.iter().any(|c| c.action == choice.action));
                ensure!(expired == (choice.rounds == 0));
                ensure!(trace.contains(if expired {"spatial-leaf-fallback=1"} else {"spatial-leaf-fallback=0"}));
                ensure!(actor.slots.scorer().workspace_allocations() == before);
                println!("depth={depth} expired={expired} warm_allocations=0 {trace}");
            }
        }
        return Ok(());
    }
    if audit {
        let (spec, compatibility) = match args {
            [spec] => (spec, None),
            [spec, flag, legacy, out] if flag == "--format-check" => (spec, Some((legacy, Path::new(out)))),
            _ => anyhow::bail!("expected SPEC [--format-check LEGACY_CHECKPOINT RECEIPT_DIR]"),
        };
        ensure!(
            spec.trim_end_matches("-dual").ends_with(";leaf-v2")
                || (!score_empty && REGISTERED_SPECS.contains(&spec.as_str())),
            "expected a registered Stage 1 spec or an explicit leaf-v2 spec for empty leaves"
        );
        let candidate = cutoff::deep_candidates(lex, klv, &view).remove(0);
        let deals = crab_core::player::searched_settlement::Deals::new(lex, &view);
        let fork = deals.fork(&deals.sample(seed)).play(&candidate);
        let mut prefix = fork.searched_prefix(1);
        let mut history = [LeafMove::Missing; 2];
        let mut counts = exchanges(obs.public);
        if matches!(candidate.action, crab_core::movegen::Action::Exchange(_)) {
            counts[0] += 1;
        }
        let mut plies = 1;
        while plies < 4 || (score_empty && prefix.bag_tiles() > 0) {
            let seat = prefix.next_seat();
            let (action, score) = prefix
                .advance_greedy_through_empty(klv)
                .context("audit needs a nonterminal D4 prefix")?;
            plies += 1;
            history = [history[1], LeafMove::from_action(action, score)];
            if matches!(action, crab_core::movegen::Action::Exchange(_)) {
                counts[seat] += 1;
            }
        }
        let v = prefix.next_view();
        ensure!(
            !prefix.is_terminal(),
            "audit replay reached settlement before the cutoff"
        );
        let next = prefix.next_seat();
        let last = 1 - next;
        let scores = [v.scores[1], v.scores[0]];
        let counts = [counts[last], counts[next]];
        let spread = prefix.baseline_spread(klv) as f32 * if last == 0 { 1. } else { -1. };
        let input = if score_empty {
            let racks = prefix.racks();
            LeafCriticInput::empty_afterboard(
                prefix.board(),
                &v.board,
                [racks[last], racks[next]],
                scores,
                v.scoreless,
                history,
                counts,
                spread,
            )
            .map_err(anyhow::Error::msg)?
        } else {
            ensure!(
                prefix.bag_tiles() > 0,
                "use a nonempty D4 replay or request --score-empty-leaves on v2"
            );
            let k = *prefix.kept();
            let joint = cutoff::joint::JointLeaf::pack(
                v.board,
                k.map(Some),
                next,
                v.scores,
                v.scoreless,
                prefix.bag_tiles(),
                prefix.baseline_spread(klv),
            );
            LeafCriticInput::new(
                prefix.board(),
                &v.board,
                [k[last], k[next]],
                joint.unseen,
                scores,
                joint.bag,
                v.scoreless,
                history,
                counts,
                spread,
            )
        };
        let (action, score) = prefix
            .advance_greedy_through_empty(klv)
            .context("audit needs a legal reply from the sampled cutoff")?;
        let mut squares = [0; 225];
        if let crab_core::movegen::Action::Place(slots) = action {
            for (q, _) in crab_core::lanes::placed_tiles(&slots) {
                squares[q] = 1;
            }
        }
        // A tie exercises the precise center bin. This is a derivative fixture,
        // never an optimizer update or a source of learning labels.
        let target = LeafTarget {
            reply2: if spec.ends_with(";leaf-v2-dual") {
                prefix.advance_greedy_through_empty(klv).map(|(action, score)| {
                    let mut squares = [0; 225];
                    if let crab_core::movegen::Action::Place(slots) = action {
                        for (q, _) in crab_core::lanes::placed_tiles(&slots) { squares[q] = 1; }
                    }
                    (squares, score)
                })
            } else { None },
            spread: 0,
            reply: Some((squares, score)),
        };
        if let Some((legacy, out)) = compatibility {
            for precision in [Precision::F32, Precision::F16] {
                for (id, model) in [
                    ("legacy", LeafCritic::load(Path::new(legacy), precision)),
                    ("single", LeafCritic::new(&spec.replace("leaf-v2-dual","leaf-v2"), seed, precision)),
                    ("dual", LeafCritic::new(spec, seed, precision))
                ] {
                    model.map_err(anyhow::Error::msg)?.audit_format(&input,
                        &out.join(format!("{id}-{precision:?}.bin"))).map_err(anyhow::Error::msg)?;
                    println!("{id} {precision:?} round-trip exact");
                }
            }
            return Ok(());
        }
        for precision in [Precision::F32, Precision::F16] {
            let mut net = LeafCritic::new(spec, seed, precision).map_err(anyhow::Error::msg)?;
            let (tensors, error) = net.audit(&input, &target).map_err(anyhow::Error::msg)?;
            if net.is_v2() {
                let dir=tempfile::tempdir()?;
                let (entries,worst)=net.audit_return_model(&input,&target,&dir.path().join("bootstrap.bin"))
                    .map_err(anyhow::Error::msg)?;
                println!("{}",serde_json::json!({"return_audit":format!("{precision:?}"),
                    "scalar_gradient_entries":entries,"max_abs_gradient_error":worst,"saved_ema":"exact"}));
            }
            println!(
                "{}",
                serde_json::json!({"spec":spec,"precision":format!("{precision:?}"),
                "parameter_tensors":tensors,"max_abs_gradient_error":error})
            );
        }
        return Ok(());
    }

    // Two arguments retain the registered Stage 1 sweep. A v2 replay names
    // one spec explicitly. The final flag changes only nonterminal cutoffs.
    let (args, single) = match args {
        [_, _, spec, depth, batch] => {
            let depth = depth.parse::<usize>()?;
            let batch = batch.parse::<usize>()?;
            ensure!(matches!(depth, 2 | 4 | 6) && matches!(batch, 128 | 256));
            ensure!(spec.trim_end_matches("-dual").ends_with(";leaf-v2") || REGISTERED_SPECS.contains(&spec.as_str()) && depth != 2);
            (&args[..3], Some((depth, batch)))
        }
        _ => (args, None),
    };
    let (csv, repeats, specs) = match args {
        [csv, repeats] if !score_empty => (csv, repeats, REGISTERED_SPECS.to_vec()),
        [csv, repeats, flag] if flag == "--v2-sweep" =>
            (csv, repeats, crab_inference::spatial::leaf::EXPRESSIVE_SPECS.to_vec()),
        [csv, repeats, spec] if spec.trim_end_matches("-dual").ends_with(";leaf-v2") || !score_empty && REGISTERED_SPECS.contains(&spec.as_str()) => (csv, repeats, vec![spec.as_str()]),
        _ => anyhow::bail!("expected GPU_CSV REPEATS [SPEC [DEPTH BATCH]] [--score-empty-leaves] or GPU_CSV REPEATS --v2-sweep"),
    };
    let repeats: usize = repeats.parse()?;
    ensure!(repeats > 0 && ms > 0);
    let workers = rayon::ThreadPoolBuilder::new().num_threads(12).build()?;
    let sampler = gpu_samples::Sampler::start(Path::new(csv))?;
    for spec in specs {
        let parsed = crab_inference::spatial::Spec::parse(spec).map_err(anyhow::Error::msg)?;
        let parameters = parsed.parameters();
        let (dense, mixing) = parsed.flops();
        let depths: &[usize] = if spec.trim_end_matches("-dual").ends_with(";leaf-v2") { &[2,4,6] } else { &[4,6] };
        for &depth in depths {
            for batch in [128, 256] {
                if single.is_some_and(|s| s != (depth, batch)) {
                    continue;
                }
                let model =
                    LeafCritic::new(spec, seed, Precision::F16).map_err(anyhow::Error::msg)?;
                let mut actor = Actor::new(model, depth, batch, score_empty)?;
                if std::env::var_os("CRAB_LEAF_COLD_WORKSPACE").is_none() {
                    actor.slots.scorer_mut().prime_workspace().map_err(anyhow::Error::msg)?;
                }
                // Warm the actual allocation shapes before the timed deadline.
                // Sparse submissions round up to the nearest power of two.
                actor.search(
                    lex,
                    klv,
                    &view,
                    obs.public,
                    seed,
                    Instant::now() + Duration::from_secs(60),
                    2,
                    &workers,
                )?;
                if std::env::var_os("CRAB_LEAF_OP_PROFILE").is_some() {
                    actor.slots.scorer_mut().profile_next_full_submission();
                }
                let trace = std::env::var_os("CRAB_LEAF_ALLOC_TRACE").is_some();
                if trace { eprintln!("leaf_alloc two-deal warmup complete"); }
                let before = actor.slots.scorer().workspace_allocations();
                let begin_ms = gpu_samples::unix_ms();
                let start = Instant::now();
                let mut leaves = 0;
                let mut worlds = 0;
                let mut fallbacks = 0;
                let mut submitted = 0;
                for i in 0..repeats {
                    let t = actor.search(
                        lex,
                        klv,
                        &view,
                        obs.public,
                        seed.wrapping_add(i as u64),
                        Instant::now() + Duration::from_millis(ms),
                        u64::MAX,
                        &workers,
                    )?;
                    if trace { eprintln!("leaf_alloc turn {} cumulative {} elapsed_s {}",i,
                        actor.slots.scorer().workspace_allocations()-before,start.elapsed().as_secs_f64()); }
                    leaves += t.committed;
                    submitted += t.submitted;
                    worlds += t.choice.rounds;
                    fallbacks += usize::from(t.fallback);
                }
                let seconds = start.elapsed().as_secs_f64();
                let (util, peak, samples) = sampler.window(begin_ms, gpu_samples::unix_ms());
                let extra = actor.slots.scorer().workspace_allocations() - before;
                println!(
                    "{}",
                    serde_json::json!({"spec":spec,"parameters":parameters,"flops_per_board":dense+mixing,"depth":depth,"batch":batch,"grant_ms":ms,
                        "score_empty_leaves":score_empty,"seed":seed,"repeats":repeats,"wall_s":seconds,"committed_leaves":leaves,
                        "submitted_leaves":submitted,"complete_worlds":worlds,"committed_leaves_s":leaves as f64/seconds,
                        "fallback_rate":fallbacks as f64/repeats as f64,"gpu_util":util,"peak_mib":peak,
                        "gpu_samples":samples,"temporary_allocations_after_warmup":extra})
                );
            }
        }
    }
    Ok(())
}
