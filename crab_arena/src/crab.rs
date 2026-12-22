//! Crab's baseline player as an in-process arena engine. It receives only the
//! acting seat's observation and answers in the row format `action` parses.
use anyhow::{Result, anyhow};
use crab_arena::root_field::{root_equity,shortlist_by_equity};
use crab_core::{
    Observation,
    klv::Klv,
    movegen::{Action, Kwg},
    player::{Candidate, Choice, Config, FixedObjective, View, choose, last_draw::GuardCleanup, search_shortlist, static_choice, unsearched_move},
    referee::{Draw, Public},
};
use crab_inference::{gpu, model::Weights, net2, policy};
use std::{
    fs,
    path::Path,
    sync::{Arc, atomic::{AtomicBool, Ordering}},
    time::{Duration, Instant},
};

#[cfg(feature = "integrated")]
#[path = "integrated_actor.rs"]
pub(crate) mod integrated_actor;

/// Where a turn stands on its player's game clock. Only the neural players
/// read it.
#[derive(Clone, Copy)]
#[cfg_attr(not(feature="spatial"), allow(dead_code))]
pub struct GameClock {
    /// When the turn began, the time left then, and the latest it may end.
    pub start: Instant,
    pub remaining: Duration,
    pub hard: Instant,
    /// The clock the player started the game with, which scales the hybrid's
    /// schedule.
    pub initial: Duration,
}

/// Set once the GPU has failed in a command-line session. A CUDA context that
/// failed cannot be trusted again, or replaced in the same process, so nothing
/// here uses the GPU from then on. A match never sets it: it ends instead.
pub(crate) static GPU_FAILED: AtomicBool = AtomicBool::new(false);

pub(crate) fn gpu_failed() -> bool {
    GPU_FAILED.load(Ordering::Relaxed)
}

/// Stop using the GPU, and say why once on stderr.
pub(crate) fn retire_gpu(why: &anyhow::Error) {
    if !GPU_FAILED.swap(true, Ordering::Relaxed) {
        let why = format!("{why:#}").split_whitespace().collect::<Vec<_>>().join(" ");
        eprintln!("crab: the GPU search failed ({why}); playing crab-deep-v2 on the CPU until Crab is restarted");
    }
}

/// Tests only: stands in for the hybrid's search at bags 8 and up, in game
/// turns and in analyses.
#[cfg(test)]
pub(crate) type MockSearch = fn(Instant) -> Result<(Choice, String, usize)>;
#[cfg(test)]
pub(crate) static MOCK_SEARCH: std::sync::Mutex<Option<MockSearch>> = std::sync::Mutex::new(None);

fn render_cuts(trace: crab_core::player::cutoff::RaceTrace) -> String {
    use crab_core::player::cutoff::StopReason;
    use std::fmt::Write;
    let reason = match trace.stop {
        StopReason::Deadline => "deadline",
        StopReason::RoundLimit => "round-limit",
        StopReason::OnlyCandidate => "only-candidate",
        StopReason::Separated => "separation",
        StopReason::Halved => "halving",
    };
    let mut row = format!(" race-stop={reason} race-us={}", trace.elapsed.as_micros());
    if let Some(snis) = &trace.snis {
        row.push_str(&format!(" {snis}"));
    }
    if !trace.cuts.is_empty() {
        row.push_str(" race-cuts=");
        for (i, cut) in trace.cuts.iter().enumerate() {
            if i > 0 { row.push(','); }
            let stage = if cut.halving { 'h' } else { 's' };
            write!(row, "{stage}/{}/{}/{:x}", cut.rounds, cut.elapsed.as_micros(), cut.survivors).unwrap();
        }
    }
    row
}

pub struct Crab {
    #[cfg(feature="spatial")]
    spatial_leaf: Option<std::sync::Mutex<super::spatial_leaf::Actor>>,
    #[cfg(feature = "spatial")]
    rack_prior: Option<super::rack_placement::Placement>,
    #[cfg(feature = "joint-cutoff")]
    joint: Option<std::sync::Mutex<crab_inference::joint_cutoff::JointModel>>,
    #[cfg(feature = "integrated")]
    integrated: Option<(crab_inference::lane::Frozen, integrated_actor::Placement, rayon::ThreadPool)>,
    klv: Klv,
    gpu: Option<(gpu::Client, gpu::Engine)>,
    reply: Option<(gpu::Client, gpu::Engine)>,
    cpu_q50k: Option<(net2::Net, FixedObjective)>,
    deep: Option<rayon::ThreadPool>,
    kept_head: Option<Box<crab_core::belief::kept::Head>>,
    pub(super) rack_belief: crab_core::belief::RackBelief,
    six_ply_weights: Option<[f64; 20]>,
    #[cfg(feature = "searched-reply")]
    admission: Option<crab_inference::searched_reply::admission::Admission>,
    #[cfg(feature = "spatial")]
    reply_backup: Option<std::sync::Mutex<crab_inference::spatial::rack_bank::move_value::ReplyApprentice>>,
    #[cfg(feature = "spatial")]
    move_value: Option<std::sync::Mutex<crab_inference::spatial::rack_bank::move_value::MoveValue>>,
    #[cfg(feature = "spatial")]
    searched_policy: Option<(std::sync::Mutex<crab_inference::spatial::Net>, bool)>,
    #[cfg(feature = "spatial")]
    distribution: Option<std::sync::Mutex<crab_inference::spatial::Net>>,
    four_reply_root: bool,
    #[cfg(feature = "searched-axial")]
    afterfield: Option<std::sync::Mutex<crab_arena::searched_root::afterfield::Scorer>>,
    #[cfg(feature = "searched-axial")]
    square_history: Option<std::sync::Mutex<crab_core::belief::history::History>>,
    #[cfg(feature = "searched-axial")]
    searched_root: Option<std::sync::Mutex<crab_arena::searched_root::scorer::RootScorer>>,
    #[cfg(feature = "trajectory")]
    trajectory: Option<(net2::Net, std::sync::Mutex<crab_arena::searched_root::trajectory::Scorer>)>,
    wide_peg: bool,
    pub(super) guard_last_draw: bool,
    /// Bag one: after today's move is chosen on its unchanged deadline, the
    /// time left before that deadline goes to `last_draw::guard_v2`, and the
    /// move changes only to a rival whose certified lower bound exceeds the
    /// played move's certified upper bound.
    pub(super) certified_late: bool,
    pub(super) strict_bag_one: bool,
    /// `crab-deep-v2`: v2 owns the empty-bag turns on one table kept for the
    /// game, cleared when a new game is seen (fewer tiles on the board than at
    /// the previous empty-bag turn). Bag one takes the certified path.
    pub(super) v2_primary: Option<V2State>,
    /// Bag one: price a root pass against the worst of this many of the
    /// opponent's best static replies (0 keeps today's single reply).
    pub(super) pass_replies: usize,
    pub(super) finite_two: bool,
    pub(super) cached_refills: bool,
    pub(super) seat_draws: bool,
    pub(super) refill_search: bool,
    pub(super) midgame_nested: bool,
    pub(super) boundary: bool,
    pub(super) counterplay: Option<super::midgame_prefix::Counterplay>,
    pub(super) depletion_tree: bool,
    pub(super) drain_proof: bool,
    pub(super) search_peg_replies: bool,
    expected_match: bool,
    top8: bool,
    replay_worlds: Option<u64>,
    threads: usize,
    search_wdl: bool,
    belief: bool,
    /// Whether the checkpoint carries a trained match-point head.
    match_head: bool,
    /// crab-gpu-match: the learned half of the root shortlist is the top 16
    /// by the match-point head instead of by policy logit.
    root_match: bool,
    /// The deadline the last `choose_with_clock` turn searched to, and its source.
    grant: std::sync::Mutex<Option<(Instant, &'static str)>>,
    /// Whether the last turn's search read its root with the rack model.
    belief_used: std::sync::Mutex<Option<bool>>,
    /// Set when a neural player runs as crab-deep-v2 without a CUDA device.
    pub cpu_fallback: bool,
    /// See `outlive_gpu`.
    outlives_gpu: bool,
    /// Digest of the network file a spatial player loaded.
    model_sha256: Option<String>,
}

impl Drop for Crab {
    fn drop(&mut self) {
        for (client, engine) in [self.gpu.take(), self.reply.take()].into_iter().flatten() {
            drop(client);
            engine.join();
        }
    }
}

const TILES: &[u8; 27] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZ?";

// The native endgame workers release their transposition tables on the playing clock.
fn settlement_deadline(end: Instant) -> Instant {
    let now = Instant::now();
    let left = end.saturating_duration_since(now);
    let reserve = (left / 6).clamp(Duration::from_millis(12), Duration::from_millis(100));
    now + left.saturating_sub(reserve)
}

impl Crab {
    pub fn start(leaves: &Path, belief: bool) -> Result<Self> {
        Ok(Self {
            grant: Default::default(),
            belief_used: Default::default(),
            cpu_fallback: false,
            outlives_gpu: false,
            model_sha256: None,
            #[cfg(feature="spatial")]
            spatial_leaf: None,
            #[cfg(feature = "spatial")]
            rack_prior: None,
            #[cfg(feature = "joint-cutoff")]
            joint: None,
            klv: Klv::from_bytes(&fs::read(leaves)?).map_err(|e| anyhow!(e))?,
            #[cfg(feature = "integrated")]
            integrated: None,
            gpu: None,
            reply: None,
            cpu_q50k: None,
            deep: None,
            kept_head: None,
            rack_belief: Default::default(),
            six_ply_weights: None,
            #[cfg(feature = "searched-reply")]
            admission: None,
            #[cfg(feature = "spatial")]
            reply_backup: None,
            #[cfg(feature = "spatial")]
            move_value: None,
            #[cfg(feature = "spatial")]
            searched_policy: None,
            #[cfg(feature = "spatial")]
            distribution: None,
            four_reply_root: false,
            #[cfg(feature = "searched-axial")]
            afterfield: None,
            #[cfg(feature = "searched-axial")]
            square_history: None,
            #[cfg(feature = "searched-axial")]
            searched_root: None,
            #[cfg(feature = "trajectory")]
            trajectory: None,
            wide_peg: false,
            guard_last_draw: false,
            certified_late: false,
            strict_bag_one: false,
            v2_primary: None,
            pass_replies: 0,
            finite_two: false,
            cached_refills: false,
            seat_draws: false,
            refill_search: false,
            midgame_nested: false,
            boundary: false,
            counterplay: None,
            depletion_tree: false,
            drain_proof: false,
            search_peg_replies:false,
            expected_match: false,
            top8: false,
            replay_worlds: None,
            threads: 1,
            search_wdl: false,
            belief,
            match_head: false,
            root_match: false,
        })
    }

    pub fn enable_kept(&mut self) -> Result<()> {
        #[derive(serde::Deserialize)]
        struct Weights { odds: [f64;27], transition: [[f64;27];28] }
        let w: Weights = serde_json::from_str(include_str!("../../tools/fixtures/kept-leave/placement.json"))?;
        self.kept_head = Some(Box::new(crab_core::belief::kept::Head { odds:w.odds, transition:w.transition }));
        Ok(())
    }

    pub fn deep(leaves: &Path, threads: usize) -> Result<Self> {
        let mut player = Self::start(leaves, false)?.configure(threads, false)?;
        player.deep = Some(rayon::ThreadPoolBuilder::new().num_threads(threads.max(1)).build()?);
        player.expected_match = true;
        Ok(player)
    }

    /// The player this session really runs, for the game record.
    pub fn actual(&self, requested: &str) -> crab_arena::arena_record::Actual {
        crab_arena::arena_record::Actual {
            player: if self.cpu_fallback { "crab-deep-v2".into() } else { requested.into() },
            model_sha256: self.model_sha256.clone(),
            racknet: None,
        }
    }
    /// `model` replaces CRAB_SPATIAL_LEAF_MODEL for the hybrid only.
    pub fn enable_spatial_leaf(&mut self, hybrid: bool, model: Option<&std::path::Path>) -> Result<()> {
        #[cfg(feature="spatial")]
        {
            // Strict matches clear diagnostic environment variables. Refuse
            // an accidental profiling build before the first charged turn.
            #[cfg(feature="search-profile")]
            if hybrid && std::env::var_os("CRAB_HYBRID_PROFILE").is_none() {
                anyhow::bail!("use a stock build for clocked hybrid matches, or set CRAB_HYBRID_PROFILE for diagnostics");
            }
            anyhow::ensure!(hybrid || model.is_none(), "a per-player model is for crab-deep-hybrid only");
            let actor = match model {
                Some(path) => super::spatial_leaf::Actor::load_hybrid_from(path)?,
                None if hybrid => super::spatial_leaf::Actor::load_hybrid()?,
                None => super::spatial_leaf::Actor::load()?,
            };
            if let Some(path) = model.map(|p| p.as_os_str().to_owned()).or_else(|| std::env::var_os("CRAB_SPATIAL_LEAF_MODEL")) {
                self.model_sha256 = Some(crab_arena::arena_record::hash(&fs::read(path)?));
            }
            self.spatial_leaf = Some(std::sync::Mutex::new(actor));
            Ok(())
        }
        #[cfg(not(feature="spatial"))]
        {
            let _ = (hybrid, model);
            anyhow::bail!("spatial leaf player requires the spatial feature")
        }
    }
    /// For a command-line session's player: when the GPU fails, finish the
    /// turn and play on as crab-deep-v2. Without this a failure is a panic, so
    /// a match or a benchmark ends with it.
    pub fn outlive_gpu(&mut self) {
        #[cfg(feature="spatial")]
        if let Some(actor) = &mut self.spatial_leaf {
            actor.get_mut().expect("spatial leaf actor").fail_at_once();
        }
        self.outlives_gpu = true;
    }
    /// The neural hybrid's own search on this observation to `deadline`, with
    /// its whole candidate table, for analysis. None when this player has no
    /// spatial actor or the actor does not search this bag.
    #[cfg(feature="spatial")]
    pub fn spatial_choice(&self, lexicon: &Kwg, observation: &Observation<'_, Public, Vec<Draw>>, seed: u64,
        deadline: Instant) -> Result<Option<(crab_core::player::Choice, String, usize)>> {
        let Some(actor) = &self.spatial_leaf else { return Ok(None) };
        let mut actor = actor.lock().expect("spatial leaf actor");
        if !actor.searches_bag(observation.bag_size) {
            return Ok(None);
        }
        actor.set_playing_depth(observation.bag_size);
        actor.rack_model = self.rack_belief;
        let view = View::of(observation);
        let (choice, trace) = actor.turn(lexicon, &self.klv, &view, observation.public, seed, deadline, u64::MAX,
            self.deep.as_ref().expect("deep workers"), None)?;
        Ok(Some((choice, trace, actor.depth())))
    }
    /// See `spatial_leaf::Actor::deepen_probe`. Returns (first, deep, margin, first rounds, deep rounds).
    #[cfg(feature="spatial")]
    pub fn spatial_deepen_probe(&self, lexicon: &Kwg, observation: &Observation<'_, Public, Vec<Draw>>,
        seed: u64, first_ms: u64, deep_cap: u64) -> Result<(String, String, f64, u64, u64)> {
        let view = View::of(observation);
        let mut actor = self.spatial_leaf.as_ref().ok_or_else(|| anyhow!("not a spatial leaf player"))?.lock().expect("spatial leaf actor");
        let deadline = Instant::now() + Duration::from_millis(first_ms);
        let (first, deep, margin, r1, r2) = actor.deepen_probe(lexicon, &self.klv, &view, observation.public, seed,
            deadline, deep_cap, self.deep.as_ref().expect("deep workers"))?;
        let show = |a| render_row(a, 0, "");
        Ok((show(first), show(deep), margin, r1, r2))
    }
    /// See `spatial_leaf::Actor::extend_probe`.
    #[cfg(feature="spatial")]
    pub fn spatial_extend_probe(&self, lexicon: &Kwg, observation: &Observation<'_, Public, Vec<Draw>>,
        seed: u64, base_ms: u64, ext_ms: u64) -> Result<(String, String, f64, u64, u64)> {
        let view = View::of(observation);
        let mut actor = self.spatial_leaf.as_ref().ok_or_else(|| anyhow!("not a spatial leaf player"))?.lock().expect("spatial leaf actor");
        let (a, b, margin, r1, r2) = actor.extend_probe(lexicon, &self.klv, &view, observation.public, seed,
            Duration::from_millis(base_ms), Duration::from_millis(ext_ms), self.deep.as_ref().expect("deep workers"))?;
        Ok((render_row(a, 0, ""), render_row(b, 0, ""), margin, r1, r2))
    }
    pub fn deep_joint(leaves: &Path, checkpoint: &Path, threads: usize) -> Result<Self> {
        #[cfg(feature = "joint-cutoff")]
        {
            let mut actor = Self::deep(leaves, threads)?;
            actor.joint = Some(std::sync::Mutex::new(crab_inference::joint_cutoff::JointModel::load(checkpoint, crab_inference::spatial::Precision::F16).map_err(anyhow::Error::msg)?));
            Ok(actor)
        }
        #[cfg(not(feature = "joint-cutoff"))]
        {
            let _ = (leaves,checkpoint,threads);
            anyhow::bail!("rebuild crab-arena with --features joint-cutoff")
        }
    }
    pub fn deep_state(leaves: &Path, checkpoint: &Path, threads: usize) -> Result<Self> {
        let mut player = Self::deep(leaves, threads)?;
        let weights: [f64; 20] = serde_json::from_slice(&std::fs::read(checkpoint)?)?;
        anyhow::ensure!(weights.iter().all(|x| x.is_finite()), "invalid six-ply weights");
        player.six_ply_weights = Some(weights);
        Ok(player)
    }

    pub fn deep_admission(leaves: &Path, checkpoint: &Path, threads: usize) -> Result<Self> {
        #[cfg(feature = "searched-reply")]
        {
            let mut actor = Self::deep(leaves, threads)?;
            actor.admission = Some(crab_inference::searched_reply::admission::Admission::load(checkpoint)
                .map_err(anyhow::Error::msg)?);
            Ok(actor)
        }
        #[cfg(not(feature = "searched-reply"))]
        {
            let _ = (leaves, checkpoint, threads);
            anyhow::bail!("rebuild crab-arena with --features searched-reply")
        }
    }

    pub fn reply_backup(leaves: &Path, checkpoint: &Path, threads: usize) -> Result<Self> {
        #[cfg(feature = "spatial")]
        {
            let mut player = Self::deep(leaves, threads)?;
            let model = crab_inference::spatial::rack_bank::move_value::ReplyApprentice::load(checkpoint)
                .map_err(anyhow::Error::msg)?;
            player.reply_backup = Some(std::sync::Mutex::new(model));
            Ok(player)
        }
        #[cfg(not(feature = "spatial"))]
        {
            let _ = (leaves, checkpoint, threads);
            anyhow::bail!("rebuild crab-arena with --features spatial")
        }
    }

    pub fn move_value(leaves:&Path,checkpoint:&Path,threads:usize)->Result<Self>{
        #[cfg(feature="spatial")]
        {
            let mut player=Self::deep(leaves,threads)?;
            let model=crab_inference::spatial::rack_bank::move_value::MoveValue::load(checkpoint,crab_inference::spatial::Precision::F16).map_err(anyhow::Error::msg)?;
            player.move_value=Some(std::sync::Mutex::new(model));
            Ok(player)
        }
        #[cfg(not(feature="spatial"))]
        { let _=(leaves,checkpoint,threads);anyhow::bail!("rebuild crab-arena with --features spatial") }
    }

    pub fn searched_policy(leaves: &Path, checkpoint: &Path, threads: usize, cached_reply: bool) -> Result<Self> {
        #[cfg(feature = "spatial")]
        {
            let mut player = Self::deep(leaves, threads)?;
            let model = crab_inference::spatial::Net::load(checkpoint, crab_inference::spatial::Precision::F16)
                .map_err(anyhow::Error::msg)?;
            anyhow::ensure!(model.spec().head == crab_inference::spatial::Head::Moves, "expected move readout");
            anyhow::ensure!(!cached_reply || model.spec().public, "cached replies require a public stem");
            player.searched_policy = Some((std::sync::Mutex::new(model), cached_reply));
            Ok(player)
        }
        #[cfg(not(feature = "spatial"))]
        {
            let _ = (leaves, checkpoint, threads, cached_reply);
            anyhow::bail!("rebuild crab-arena with --features spatial")
        }
    }

    pub fn distribution(leaves: &Path, config: &Path, threads: usize) -> Result<Self> {
        #[cfg(feature = "spatial")]
        {
            #[derive(serde::Deserialize)]
            struct Checkpoints {
                admission: std::path::PathBuf,
                distribution: std::path::PathBuf,
            }
            let weights: Checkpoints = serde_json::from_slice(&fs::read(config)?)?;
            let dir = config.parent().unwrap_or(Path::new("."));
            let mut actor = Self::searched_policy(leaves, &dir.join(weights.admission), threads, false)?;
            let model = crab_inference::spatial::Net::load(&dir.join(weights.distribution), crab_inference::spatial::Precision::F16)
                .map_err(anyhow::Error::msg)?;
            anyhow::ensure!(model.spec().head == crab_inference::spatial::Head::Distribution, "expected searched distribution readout");
            actor.distribution = Some(std::sync::Mutex::new(model));
            Ok(actor)
        }
        #[cfg(not(feature = "spatial"))]
        {
            let _ = (leaves, config, threads);
            anyhow::bail!("rebuild crab-arena with --features spatial")
        }
    }

    pub fn trajectory(leaves: &Path, checkpoint: &Path, threads: usize) -> Result<Self> {
        #[cfg(feature = "trajectory")]
        {
            let mut actor = Self::deep(leaves, threads)?;
            #[derive(serde::Deserialize)]
            struct Paths { admission: std::path::PathBuf, trajectory: std::path::PathBuf }
            let paths: Paths = serde_json::from_slice(&fs::read(checkpoint)?)?;
            let dir = checkpoint.parent().unwrap_or(Path::new("."));
            let net = load_q50k(&dir.join(paths.admission))?;
            let model = crab_arena::searched_root::trajectory::Scorer::load(&dir.join(paths.trajectory))?;
            actor.trajectory = Some((net, std::sync::Mutex::new(model)));
            Ok(actor)
        }
        #[cfg(not(feature = "trajectory"))]
        {
            let _ = (leaves, checkpoint, threads);
            anyhow::bail!("rebuild crab-arena with --features trajectory")
        }
    }

    pub fn afterfield(leaves: &Path, checkpoint: &Path, threads: usize, mode: &str) -> Result<Self> {
        #[cfg(feature = "searched-axial")]
        {
            use crab_arena::searched_root::afterfield::Scorer;
            let mut actor = Self::deep(leaves, threads)?;
            let model = match mode {
                "crab-afterfield" => Scorer::load(checkpoint)?,
                "crab-afterfield-nested" => Scorer::load_nested(checkpoint)?,
                "crab-afterfield-cutoff" | "crab-afterfield-counterplay" => Scorer::load_cutoff(checkpoint)?,
                "crab-afterfield-terminal" => Scorer::load_terminal(checkpoint)?,
                _ => anyhow::bail!("unknown afterfield actor {mode}"),
            };
            if mode == "crab-afterfield-counterplay" {
                let history = crab_core::belief::history::History::new(Default::default(), 0x4c40555d19f104dd);
                actor.square_history = Some(std::sync::Mutex::new(history));
            }
            actor.afterfield = Some(std::sync::Mutex::new(model));
            Ok(actor)
        }
        #[cfg(not(feature = "searched-axial"))]
        {
            let _ = (leaves, checkpoint, threads, mode);
            anyhow::bail!("rebuild with --features searched-axial")
        }
    }

    pub fn deep_axial(leaves: &Path, checkpoint: &Path, threads: usize) -> Result<Self> {
        #[cfg(feature = "searched-axial")]
        {
            let mut actor = Self::deep(leaves, threads)?;
            let scorer = crab_arena::searched_root::scorer::RootScorer::load_deep(checkpoint)?;
            actor.searched_root = Some(std::sync::Mutex::new(scorer));
            Ok(actor)
        }
        #[cfg(not(feature = "searched-axial"))]
        {
            let _ = (leaves, checkpoint, threads);
            anyhow::bail!("rebuild crab-arena with --features searched-axial")
        }
    }

    // Below the search's 24-world pruning threshold all candidates see every deal.
    pub fn set_replay_worlds(&mut self, worlds: u64) -> Result<()> {
        if self.deep.is_some() {
            anyhow::ensure!(worlds > 0 && worlds < u64::MAX, "expected a finite positive world count");
            self.replay_worlds = Some(worlds);
            return Ok(());
        }
        #[cfg(feature = "integrated")]
        let parallel_d3 = self.integrated.is_some();
        #[cfg(not(feature = "integrated"))]
        let parallel_d3 = false;
        anyhow::ensure!((parallel_d3 || self.threads == 1) && (1..24).contains(&worlds), "fixed comparison needs 1..23 worlds and a deterministic worker configuration");
        self.replay_worlds = Some(worlds);
        Ok(())
    }

    pub fn configure(mut self, threads: usize, search_wdl: bool) -> Result<Self> {
        if search_wdl && !self.gpu.as_ref().is_some_and(|(client, _)| client.uses_private_features()) {
            return Err(anyhow!("WDL search requires a CRABNET2 checkpoint"));
        }
        #[cfg(feature = "integrated")]
        if let Some((_, _, workers)) = &mut self.integrated {
            *workers = rayon::ThreadPoolBuilder::new().num_threads(threads.max(1)).build()?;
        }
        self.threads = threads;
        self.search_wdl = search_wdl;
        Ok(self)
    }

    /// Rank the learned half of the root shortlist by expected match points.
    /// Refuses a checkpoint without a trained match-point head, whose rows
    /// would all read 0.5.
    pub fn rank_by_match(mut self) -> Result<Self> {
        if !self.match_head {
            return Err(anyhow!("crab-gpu-match requires a CRABNET2 checkpoint with a trained match-point head"));
        }
        self.root_match = true;
        Ok(self)
    }

    pub(super) fn cpu_q50k(leaves: &Path, checkpoint: &Path, mode: &str) -> Result<Self> {
        let net = load_q50k(checkpoint)?;
        let mut player = Self::start(leaves, false)?;
        let objective = match mode {
            "crab-q50k-expect" | "crab-q50k-peg" | "crab-q50k-four" => FixedObjective::MatchExpectation,
            "crab-q50k-state" => FixedObjective::StateExpectation,
            "crab-q50k-spread" => FixedObjective::Spread,
            _ => anyhow::bail!("unknown CPU q50k actor {mode}"),
        };
        player.wide_peg = mode == "crab-q50k-peg";
        player.four_reply_root = mode == "crab-q50k-four";
        player.cpu_q50k = Some((net,objective));
        player.expected_match = objective != FixedObjective::Spread;
        Ok(player)
    }

    #[cfg(feature = "spatial")]
    pub(super) fn rack_prior(leaves:&Path, descriptor:&Path,native:bool,threads:usize)->Result<Self>{
        #[derive(serde::Deserialize)]
        struct Descriptor { root:std::path::PathBuf, critic:std::path::PathBuf }
        let paths:Descriptor=serde_json::from_slice(&fs::read(descriptor)?)?;
        let dir=descriptor.parent().unwrap_or(Path::new("."));
        let mut actor=Self::cpu_q50k(leaves,&dir.join(paths.root),"crab-q50k-expect")?.configure(threads,false)?;
        let weights=dir.join(paths.critic);
        actor.rack_prior=Some(super::rack_placement::Placement::new((!native).then_some(weights.as_path()),threads)?);
        Ok(actor)
    }

    pub(super) fn searched_root(leaves:&Path, manifest:&Path)->Result<Self> {
        #[cfg(feature="searched-axial")]
        {
            #[derive(serde::Deserialize)]
            struct Components { root:std::path::PathBuf, searched:std::path::PathBuf, searched_sha256:String }
            let c:Components=serde_json::from_slice(&fs::read(manifest)?)?;
            let base=manifest.parent().ok_or_else(||anyhow!("manifest parent"))?;
            let path=base.join(c.searched);
            anyhow::ensure!(crab_arena::factual::digest(&path)?==c.searched_sha256,"searched checkpoint digest mismatch");
            let mut actor=Self::cpu_q50k(leaves,&base.join(c.root),"crab-q50k-four")?;
            actor.searched_root=Some(std::sync::Mutex::new(crab_arena::searched_root::scorer::RootScorer::load(&path)?));
            Ok(actor)
        }
        #[cfg(not(feature="searched-axial"))]
        {
            let _=(leaves,manifest);
            anyhow::bail!("rebuild crab-arena with --features searched-axial")
        }
    }

    pub fn integrated(leaves: &Path, checkpoint: &Path) -> Result<Self> {
        #[cfg(feature = "integrated")]
        {
            #[derive(serde::Deserialize)]
            struct Components {
                root: std::path::PathBuf,
                cutoff: std::path::PathBuf,
                #[serde(default)]
                placement: integrated_actor::Placement,
                cutoff_sha256: Option<String>,
            }
            let (mut actor, cutoff, placement) =
                if checkpoint.extension().is_some_and(|ext| ext == "json") {
                    let components: Components = serde_json::from_slice(&fs::read(checkpoint)?)?;
                    let dir = checkpoint.parent().unwrap();
                    let bytes = fs::read(dir.join(components.root))?;
                    anyhow::ensure!(
                        super::hash(&bytes)
                            == "172465f36b0b2cbd644995984268a9c5e4c7c0642d9ed2d896fbbc69e8028c4e",
                        "expected frozen q50k root checkpoint"
                    );
                    let path = dir.join(components.cutoff);
                    if let Some(expected) = components.cutoff_sha256 {
                        anyhow::ensure!(
                            super::hash(&fs::read(&path)?) == expected,
                            "cutoff checkpoint SHA256 mismatch"
                        );
                    }
                    (Self::load(leaves, &bytes)?, path, components.placement)
                } else {
                    (
                        Self::start(leaves, false)?,
                        checkpoint.to_owned(),
                        integrated_actor::Placement::Cutoff,
                    )
                };
            let model = crab_inference::lane::Model::load_integrated(&cutoff)
                .map_err(anyhow::Error::msg)?;
            model.retain_allocations().map_err(anyhow::Error::msg)?;
            actor.expected_match = true;
            actor.integrated = Some((
                crab_inference::lane::Frozen::new(model).map_err(anyhow::Error::msg)?,
                placement,
                rayon::ThreadPoolBuilder::new().num_threads(1).build()?,
            ));
            Ok(actor)
        }
        #[cfg(not(feature = "integrated"))]
        {
            let _ = (leaves, checkpoint);
            anyhow::bail!("rebuild crab-arena with --features integrated")
        }
    }

    pub fn from_checkpoint(leaves: &Path, checkpoint: &Path) -> Result<Self> {
        Self::load(leaves, &fs::read(checkpoint)?)
    }

    pub fn from_reply_pair(leaves: &Path, manifest: &Path, expected_match: bool) -> Result<Self> {
        #[derive(serde::Deserialize)]
        struct Pair { root: std::path::PathBuf, reply: std::path::PathBuf, reply_sha256: String, #[serde(default)] top8: bool }
        let pair: Pair = serde_json::from_slice(&fs::read(manifest)?)?;
        anyhow::ensure!(!expected_match || pair.top8, "match-expectation reply requires top8=true");
        let base = manifest.parent().expect("actor manifest path");
        let root = fs::read(base.join(pair.root))?;
        anyhow::ensure!(super::hash(&root) == "172465f36b0b2cbd644995984268a9c5e4c7c0642d9ed2d896fbbc69e8028c4e", "expected frozen q50k root checkpoint");
        let bytes = fs::read(base.join(pair.reply))?;
        anyhow::ensure!(super::hash(&bytes) == pair.reply_sha256, "reply checkpoint SHA256 mismatch");
        let net = net2::Net::from_bytes(&bytes).map_err(anyhow::Error::msg)?;
        let mut player = Self::load(leaves, &root)?;
        player.top8 = pair.top8;
        player.expected_match = expected_match;
        player.reply = Some(Self::engine(Arc::new(gpu::Device::new_net2(0, &net))));
        Ok(player)
    }

    fn load(leaves: &Path, bytes: &[u8]) -> Result<Self> {
        let mut player = Self::start(leaves, false)?;
        let dev = Arc::new(if bytes.starts_with(net2::MAGIC) {
            let net = net2::Net::from_bytes(&bytes).map_err(anyhow::Error::msg)?;
            player.match_head = net.has_match();
            gpu::Device::new_net2(0, &net)
        } else {
            gpu::Device::new(0, &Weights::from_bytes(&bytes).map_err(anyhow::Error::msg)?)
        });
        player.gpu = Some(Self::engine(dev));
        Ok(player)
    }

    fn engine(dev: Arc<gpu::Device>) -> (gpu::Client, gpu::Engine) {
        use crab_core::batching::{Limits, Mode};
        gpu::Engine::start(
            &dev,
            gpu::Config {
                limits: Limits {
                    boards: 8,
                    rows: 8192,
                    action_world_pairs: 8192,
                },
                mode: Mode::Live {
                    target_boards: 1,
                    max_wait: Duration::ZERO,
                },
                ring: 8,
                slots: 2,
                record_batches: false,
                profile: false,
            },
        )
    }

    fn first_replies(klv: &Klv, top8: bool, measure: bool, reply: &gpu::Client, lexicon: &Kwg, views: &[View], bag: usize,
        deadline: Instant, stages: &std::sync::Mutex<[Duration;3]>) -> Option<Vec<(Action, i32)>> {
        let start = measure.then(Instant::now);
        let first = &views[0];
        let racks = Arc::new(views.iter().map(|v| v.rack).collect::<Vec<_>>());
        let private = Arc::new(views.iter().map(|v|
            net2::private_features(&v.rack, &v.unseen, bag, v.opponent_rack_size,
                v.scores, v.scoreless, true)).collect());
        let moves = if top8 {
            crab_inference::policy::static_top8(lexicon, klv, &first.board, &racks, bag)
        } else {
            crab_core::movegen::generate(lexicon, &first.board, &racks, bag)
        };
        let generated = start.map(|_| Instant::now());
        if Instant::now() >= deadline { return None; }
        let board = Arc::new(gpu::Afterboard { board: first.board, moves });
        let options = gpu::Submit { flush: true, dispatch_by: Some(deadline), ..Default::default() };
        let pending = reply.submit_observed_with_klv(&board, &racks, &private, bag, klv, options)
            .expect("reply GPU engine closed");
        let submitted = start.map(|_| Instant::now());
        let scores = pending.wait_until(deadline)?;
        if let (Some(a), Some(b), Some(c)) = (start, generated, submitted) {
            let mut totals = stages.lock().unwrap();
            totals[0] += b-a;
            totals[1] += c-b;
            totals[2] += c.elapsed();
        }
        Some(scores.best.iter().map(|best| {
            let row = &board.moves[best.expect("every rack can pass").action as usize];
            (row.action, row.score)
        }).collect())
    }

    pub(super) fn rank(&self, lex: &Kwg, board: &[u8;225], rack: &crab_core::Rack, bag:usize, private: &net2::Private) -> policy::Decision {
        let client = &self.gpu.as_ref().expect("checkpoint actor").0;
        if client.uses_private_features() {
            let moves = crab_core::movegen::generate(lex, board, &[*rack], bag);
            policy::score_observed(client, Arc::new(gpu::Afterboard { board: *board, moves }), rack, *private)
        } else {
            policy::decide(client, lex, board, rack, bag)
        }
    }

    /// Search modes use negamax with an empty bag and sampled rollouts
    /// while draws remain. Static mode always uses static equity.
    pub fn choose(
        &self,
        lexicon: &Kwg,
        observation: &Observation<'_, Public, Vec<Draw>>,
        mode: &str,
        deadline: Instant,
        seed: u64,
    ) -> String {
        let mut cleanup = GuardCleanup::default();
        let row = self.choose_with_clock(lexicon, observation, mode, deadline, seed, None, &mut cleanup);
        // The move is due now, and freeing the bag-one guard's table has taken
        // up to 0.84 s on a loaded machine, so a thread of its own frees it.
        if observation.bag_size == 1 {
            std::thread::spawn(move || {
                #[cfg(test)]
                clock_tests::releasing();
                drop(cleanup);
            });
        }
        row
    }
    /// The deadline the last turn searched to and its source: `arena` for the
    /// caller's generic grant, else the override that replaced it.
    pub fn take_grant(&self) -> Option<(Instant, &'static str)> {
        self.grant.lock().expect("grant").take()
    }
    /// Whether the last turn's search read its root with the rack model, by
    /// the search's own account (a prepared belief reached it); None before
    /// any turn. Records hold it so a check knows where to expect evidence.
    pub fn take_belief_used(&self) -> Option<bool> {
        self.belief_used.lock().expect("belief used").take()
    }

    /// The neural player's search of this turn, or None where it has none: any
    /// other player, or a bag it leaves to crab-deep-v2.
    fn neural_turn(
        &self,
        lexicon: &Kwg,
        observation: &Observation<'_, Public, Vec<Draw>>,
        view: &View,
        seed: u64,
        deadline: Instant,
        game_clock: Option<GameClock>,
    ) -> Option<Result<(Choice, String)>> {
        #[cfg(test)]
        {
            let mock = *MOCK_SEARCH.lock().unwrap_or_else(|p| p.into_inner());
            if observation.bag_size >= 8 && let Some(mock) = mock {
                return Some(mock(deadline).map(|(choice, trace, _)| (choice, trace)));
            }
        }
        #[cfg(feature="spatial")]
        {
            let mut actor = self.spatial_leaf.as_ref()?.lock().expect("spatial leaf actor");
            if !actor.searches_bag(observation.bag_size) {
                return None;
            }
            actor.set_playing_depth(observation.bag_size);
            actor.rack_model = self.rack_belief;
            let clock = game_clock.map(|c| (c.start, c.remaining, c.hard, observation.bag_size));
            *self.grant.lock().expect("grant") = Some(actor.granted(deadline, clock));
            let searched = actor.turn(
                lexicon,&self.klv,view,observation.public,seed,deadline,
                self.replay_worlds.unwrap_or(u64::MAX),self.deep.as_ref().expect("deep workers"),
                clock
            );
            if searched.is_ok() {
                *self.belief_used.lock().expect("belief used") = Some(actor.belief_used);
            }
            Some(searched)
        }
        #[cfg(not(feature="spatial"))]
        {
            let _ = (lexicon, observation, view, seed, deadline, game_clock);
            None
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn choose_with_clock(
        &self,
        lexicon: &Kwg,
        observation: &Observation<'_, Public, Vec<Draw>>,
        mode: &str,
        deadline: Instant,
        seed: u64,
        game_clock: Option<GameClock>,
        cleanup: &mut GuardCleanup,
    ) -> String {
        #[cfg(feature = "search-profile")]
        let _profile = self.spatial_leaf.as_ref().filter(|_| !gpu_failed()).and_then(|actor| {
            if !actor.lock().expect("spatial leaf actor").is_hybrid() { return None }
            super::search_speed::profile::Live::start(self.deep.as_ref()?, observation.bag_size, seed)
        });
        let view = View::of(observation);
        *self.grant.lock().expect("grant") = Some((deadline, "arena"));
        *self.belief_used.lock().expect("belief used") = Some(false);
        #[cfg(feature="spatial")]
        let deadline = match game_clock {
            Some(GameClock { start, remaining, hard, initial }) if self.spatial_leaf.is_some() && observation.bag_size >= 2 => {
                let hybrid = self.spatial_leaf.as_ref().unwrap().lock().expect("spatial leaf actor").is_hybrid();
                let grant = if hybrid { hybrid_grant(remaining, initial, observation.bag_size) }
                    else { challenger_grant(remaining, observation.bag_size) };
                let d = hard.min(start + grant);
                *self.grant.lock().expect("grant") = Some((d, "challenger"));
                d
            }
            _ => deadline,
        };
        if mode != "static" && !gpu_failed() {
            let search = || self.neural_turn(lexicon, observation, &view, seed, deadline, game_clock);
            let searched = if self.outlives_gpu {
                std::panic::catch_unwind(std::panic::AssertUnwindSafe(search))
                    .unwrap_or_else(|p| Some(Err(anyhow!("{}", super::cli::panic_text(&*p)))))
            } else {
                search()
            };
            match searched {
                Some(Ok((choice, trace))) => return render_row(choice.action, choice.score, &trace),
                // The rest of this function is crab-deep-v2, which takes the
                // time that is left.
                Some(Err(e)) if self.outlives_gpu => retire_gpu(&e),
                Some(Err(e)) => panic!("spatial leaf search: {e:?}"),
                None => {}
            }
        }
        #[cfg(feature = "integrated")]
        if mode != "static" && observation.bag_size > 7 && let Some((model, placement, workers)) = &self.integrated {
            let (choice, trace) = integrated_actor::choose(
                self.gpu.as_ref().map(|(client, _)| client), model, *placement, workers, lexicon, &self.klv, &view, observation.bag_size, seed,
                deadline, self.replay_worlds.unwrap_or(u64::MAX),
            );
            if let Some(worlds) = self.replay_worlds {
                assert_eq!(choice.rounds, worlds, "incomplete fixed-world replay");
            }
            return render_row(choice.action, choice.score, &trace);
        }
        let (action, score, trace) = if mode != "static" && observation.bag_size == 0 && let Some(state) = &self.v2_primary {
            v2_late(state, lexicon, &self.klv, &view, observation.bag_size, deadline, self.threads)
        } else if mode != "static" && observation.bag_size == 0 && self.expected_match {
            // At sub-100 ms clocks, a shallow fallback can cost an entire match point.
            // Preserve the single-worker iteration when there is little time to split the root.
            let workers = if deadline.saturating_duration_since(Instant::now()) < Duration::from_millis(100) { 1 } else { self.threads };
            let end = crab_core::player::endgame::solve_match_parallel(lexicon, &view, deadline, workers);
            let outcome = match end.outcome {
                Some(std::cmp::Ordering::Greater) => "win",
                Some(std::cmp::Ordering::Equal) => "draw",
                Some(std::cmp::Ordering::Less) => "loss",
                None => "incomplete",
            };
            let (action, score, certificate) = if self.certified_late {
                certify_empty_spread(lexicon, observation, &view, deadline, end.outcome, end.best)
            } else {
                (end.best.0, end.best.1, String::new())
            };
            (action, score, format!("{certificate}endgame-match={outcome} nodes={}", end.nodes))
        } else if mode != "static" && observation.bag_size == 0 {
            let end = crab_core::player::endgame::solve(lexicon, &view, deadline);
            let (action, score) = end.pv[0];
            let status = if end.solved { "solved" } else { "timeout" };
            (
                action,
                score,
                format!(
                    "endgame={status} spread={} depth={} nodes={}",
                    end.spread, end.depth, end.nodes
                ),
            )
        } else if mode != "static" && self.refill_search && (2..=14).contains(&observation.bag_size) {
            let pool = self.deep.as_ref().expect("refill search workers");
            let result = crab_core::player::searched_settlement::refill_search::search(
                lexicon, &self.klv, &view, seed, settlement_deadline(deadline), self.replay_worlds, pool);
            let d = result.correction;
            (result.selected.action, result.selected.score, format!(
                "search=refill anchor={} rack-blocks={} public-menus={} changed-replies={} empty-verified={} empty-open={} protected={:?} nominee={:?} selected={} corrected-gap={:.6} correction-se={:?}",
                result.anchor_worlds, d.blocks, d.public_menus, d.changed_replies, d.verified_empty,
                d.unresolved_empty, result.protected, result.nominee, d.rank, d.adjusted_gap, d.correction_se))
        } else if mode != "static" && observation.bag_size >= 8 && let Some(actor) = &self.counterplay {
            actor.choose(lexicon, &self.klv, observation, seed, self.replay_worlds.unwrap_or(u64::MAX),
                         deadline, self.deep.as_ref().expect("counterplay workers"))
        } else if mode != "static" && self.boundary && (8..=14).contains(&observation.bag_size) {
            let pool = self.deep.as_ref().expect("boundary search workers");
            let limit = self.replay_worlds.unwrap_or(u64::MAX);
            let start = Instant::now();
            let native = crab_core::player::cutoff::search_deep(
                lexicon, &self.klv, &view, seed, deadline, limit, pool,
            );
            let native_ms = start.elapsed().as_millis();
            let correction = crab_core::player::boundary::refine(
                lexicon, &self.klv, &view, &native, seed, limit, deadline, pool,
            );
            let chosen = &native.candidates[correction.rank];
            let report = serde_json::json!({
                "anchor":render_row(native.action, native.score, ""),
                "nominee":render_row(native.candidates[correction.nominee].action, native.candidates[correction.nominee].score, ""),
                "rank":correction.rank, "field":correction.shortlisted,
                "depletion_only":render_row(native.candidates[correction.depletion_only_rank].action,native.candidates[correction.depletion_only_rank].score,""),
                "response":{"gap":correction.response_gap,"se":correction.response_se,
                    "racks":correction.response_racks,"menus":correction.response_menus,
                    "refills":correction.response_refills,"changes":correction.response_changes,
                    "zero_pairs":correction.response_zero_pairs,"ms":correction.response_time.as_millis()},
                "native_only":render_row(native.candidates[correction.native_only_rank].action, native.candidates[correction.native_only_rank].score, ""),
                "native_confirmation":correction.native_confirmation, "native_se":correction.native_se,
                "native_confirmation_ms":correction.native_elapsed.as_millis(),
                "d6_worlds":native.rounds, "d6_ms":native_ms, "worlds":correction.worlds,
                "phase_ms":correction.elapsed.map(|t| t.as_millis()),
                "terms":correction.contributions, "se":correction.residual_se,
                "raw_se":correction.raw_se, "empty":correction.empty_entries,
                "proved":correction.first_proved, "nodes":correction.nodes,
                "last_draw_decisions":correction.last_draw_decisions,
                "last_draw_changes":correction.last_draw_changes, "inner_games":correction.inner_games
            });
            return render_row(chosen.action, chosen.score, &format!("search=boundary trace={report}"));
        } else if mode != "static" && self.seat_draws && observation.bag_size >= 8 {
            let workers = self.deep.as_ref().expect("native D6 workers");
            let choice = crab_core::player::cutoff::search_seat_draws(
                lexicon, &self.klv, &view, seed, deadline,
                self.replay_worlds.unwrap_or(u64::MAX), workers,
            );
            if let Some(worlds) = self.replay_worlds {
                assert_eq!(choice.rounds, worlds, "incomplete seat-draws replay");
            }
            (choice.action, choice.score, format!(
                "search=seat-draws crab-rounds={} candidates={} candidate-worlds={}",
                choice.rounds, choice.candidates.len(),
                choice.candidates.iter().map(|candidate| candidate.samples).sum::<u64>(),
            ))
        } else if mode != "static" && self.midgame_nested && observation.bag_size >= 8 {
            let pool = self.deep.as_ref().expect("nested search workers");
            let start = Instant::now();
            let rounds = self.replay_worlds.unwrap_or(u64::MAX);
            let screen_until = if self.replay_worlds.is_some() { deadline } else {
                start + deadline.saturating_duration_since(start) / 3
            };
            let screen = crab_core::player::cutoff::search_deep(
                lexicon, &self.klv, &view, seed, screen_until, rounds, pool,
            );
            let field = &screen.candidates[..4.min(screen.candidates.len())];
            let race = crab_core::player::midgame::refine(
                lexicon, &self.klv, &view, field, seed, rounds, deadline, pool,
            );
            if self.replay_worlds.is_some() && field.len() > 1 {
                assert_eq!((screen.rounds, race.worlds), (rounds, rounds));
            }
            let row = &field[race.rank];
            let finalists: Vec<_> = field.iter().enumerate().map(|(i,c)| serde_json::json!({
                "row": render_row(c.action,c.score,""), "d6":c.mean, "d6_n":c.samples,
                "common":race.common_with_incumbent[i], "gap":race.gaps[i], "se":race.errors[i],
                "live":race.survivors[i],
                "against_winner":race.against_winner[i],
                "control":control_summary(&race.controls[i]),
            })).collect();
            (row.action, row.score, format!(
                "search=nested shallow={} worlds={} rank={} empty-unresolved={}/{} finalists={}",
                screen.rounds, race.worlds, race.rank, race.unresolved, race.empty,
                serde_json::Value::Array(finalists),
            ))
        } else if mode != "static" && self.depletion_tree && (3..=7).contains(&observation.bag_size) {
            let workers = self.deep.as_ref().expect("depletion tree has deep workers");
            let start = Instant::now();
            let rounds = self.replay_worlds.unwrap_or(u64::MAX);
            let screen_until = if self.replay_worlds.is_some() { deadline } else {
                start + deadline.saturating_duration_since(start) * 2 / 3
            };
            let screen = crab_core::player::cutoff::search_deep(
                lexicon, &self.klv, &view, seed, screen_until, rounds, workers,
            );
            let estimate = crab_core::player::depletion_tree::refine(
                lexicon, &self.klv, &view, &screen, seed, deadline, usize::try_from(rounds).unwrap_or(usize::MAX), workers,
            );
            if let Some(rounds) = self.replay_worlds {
                assert_eq!(screen.rounds, rounds, "incomplete fixed six-ply screen");
                if screen.candidates.len() > 1 {
                    assert_eq!(estimate.worlds as u64, rounds, "incomplete fixed depletion tree");
                }
            }
            let row = &screen.candidates[estimate.rank];
            (row.action, row.score, format!(
                "search=depletion-tree shallow-rounds={} paired-worlds={} selected-rank={} estimated-delta={:.6}",
                screen.rounds, estimate.worlds, estimate.rank, estimate.difference,
            ))
        } else if mode != "static" && self.cached_refills && (2..=4).contains(&observation.bag_size) {
            let workers = self.deep.as_ref().expect("refill actor has deep workers");
            let choice = crab_core::player::cutoff::search_refills(
                lexicon, &self.klv, &view, seed, deadline, self.replay_worlds.unwrap_or(u64::MAX), workers,
            );
            if let Some(n) = self.replay_worlds {
                assert_eq!(choice.rounds, n, "incomplete fixed-world replay");
            }
            (choice.action, choice.score, format!("search=refill-d6 rounds={}", choice.rounds))
        } else if mode != "static" && self.finite_two && observation.bag_size == 2 && self.replay_worlds.is_none() {
            let workers = self.deep.as_ref().expect("finite actor has deep workers");
            let forecast = crab_core::player::finite::search(lexicon, &self.klv, &view, seed, deadline, workers);
            let first = &forecast.candidates[0];
            (first.action, first.score, format!("search=finite-d6 orders={}/{} candidates={} evaluations={} mean={:.8}",
                forecast.rounds, forecast.population, forecast.candidates.len(), forecast.evaluations, first.mean))
        } else if mode != "static" && observation.bag_size == 1 && self.wide_peg {
            let d = crab_core::player::last_draw::choose(lexicon, &self.klv, &view, deadline, self.threads);
            (d.row.0,d.row.1,format!("last-draw worlds={} mass={} legal={} visited={} lower={} upper={} optimum={:?} action-proved={} leaves-proved={} searches={} nodes={}",
                d.worlds,d.mass,d.legal,d.visited,d.value[0],d.value[1],d.optimal,d.action_proved,d.leaves_proved,d.searches,d.nodes))
        } else if mode != "static" && observation.bag_size == 1 && (self.guard_last_draw || self.drain_proof) {
            let guarded = if self.drain_proof {
                crab_core::player::last_draw::guarded_with_replies(lexicon, &self.klv, &view, settlement_deadline(deadline), self.deep.as_ref().expect("deep workers"))
            } else { crab_core::player::last_draw::guarded(lexicon, &self.klv, &view, deadline, self.threads) };
            let (action, score) = guarded.selected();
            let narrow = &guarded.incumbent;
            let detail = guarded.full_field.as_ref().map_or_else(String::new, |d| format!(
                " legal={} incumbent-bounds={:?} selected-bounds={:?} action-proved={} switched={}",
                d.legal, d.incumbent_bounds.unwrap(), d.value, d.action_proved, action != narrow.action
            ));
            (action, score, format!("one-tile=guarded worlds={} mass={} finalist-order-proved={}{detail}",
                narrow.worlds, narrow.mass, narrow.ordering_proved))
        } else if mode != "static" && observation.bag_size == 1 {
            // The certified player stops the one-tile search early enough that
            // its 12 workers' solver caches are freed inside the turn: teardown
            // measured up to 151 ms on the 60-second series. crab-deep is unchanged.
            let search_deadline = if self.certified_late {
                bag_one_search_deadline(deadline)
            } else {
                deadline
            };
            let decision = if self.pass_replies > 0 {
                crab_core::player::one_tile::choose_parallel_pass_replies(lexicon, &self.klv, &view, search_deadline, self.threads, self.pass_replies)
            } else {
                crab_core::player::one_tile::choose_parallel(lexicon, &self.klv, &view, search_deadline, self.threads, true)
            };
            let (action, score, certificate) = if self.certified_late {
                let table = self.strict_bag_one.then(|| &self.v2_primary.as_ref().expect("strict guard requires a v2 actor").0);
                certified_bag_one(lexicon, &self.klv, &view, deadline, self.threads, &decision, table, cleanup)
            } else {
                (decision.action, decision.score, String::new())
            };
            // The one-tile winner (nominee) can be replaced or overruled by the
            // certified guard; its values and certificate never describe another move.
            let played = decision.candidates.iter().find(|c| c.action == action);
            (
                action,
                score,
                certificate + &format!(
                    "one-tile=approx worlds={} mass={} finalists={}/{} searched={} solved={}/{} nominee={} nominee-played={} nominee-spread={:?} nominee-mp={:?} outcome-proofs={} finalist-order-proved={} certificate-us={:?} played-spread={:?} played-mp={:?}",
                    decision.worlds,
                    decision.mass,
                    decision.candidates.len(),
                    decision.screened,
                    decision.searched_leaves,
                    decision.solved_leaves,
                    decision.postdraw_states,
                    move_text(decision.action, decision.score),
                    decision.action == action,
                    decision.expected_spread,
                    decision.match_points, decision.outcome_proofs, decision.ordering_proved,
                    decision.certificate_elapsed.map(|time| time.as_micros()),
                    played.map(|c| c.expected_spread),
                    played.map(|c| c.match_points),
                ),
            )
        } else {
            let peg = mode != "static" && self.replay_worlds.is_none() && (2..=7).contains(&observation.bag_size);
            let turn_deadline = deadline;
            let now = Instant::now();
            if peg && now >= deadline {
                let (action, score) = unsearched_move(lexicon, &self.klv, &view);
                return render_row(action, score, "peg-pairs=0 complete=false fallback=expired");
            }
            let deadline = if peg { now + deadline.saturating_duration_since(now) / 2 } else { deadline };
            // The native search counts rounds per worker. A recorded replay specifies one total.
            let threads = if self.replay_worlds.is_some() { 1 } else { self.threads };
            // The broad PEG search can start once it has 192 paired shallow worlds.
            // Keep the half-clock ceiling on slow positions.
            let shallow_limit = if peg && self.wide_peg { 192u64.div_ceil(threads as u64) } else { u64::MAX };
            let cfg = Config { max_rounds: self.replay_worlds.unwrap_or(shallow_limit), threads, belief: self.belief.then(Default::default), ..Config::default() };
            let stages = std::sync::Mutex::new([Duration::ZERO; 3]);
            let mut race_trace = String::new();
            let choice = if let Some(workers) = &self.deep {
                #[cfg(feature="searched-axial")]
                if observation.bag_size>=8 && view.scoreless<5 && let Some(model)=&self.afterfield {
                    let now = Instant::now();
                    let rounds = self.replay_worlds.unwrap_or(u64::MAX);
                    let evidence_deadline = if rounds == u64::MAX {
                        now + deadline.saturating_duration_since(now) / 8
                    } else { deadline };
                    let belief = self.square_history.as_ref().and_then(|h|
                        h.lock().expect("rack filter lock").posterior(lexicon, &self.klv, observation, evidence_deadline)
                         .expect("public history and own draws agree"));
                    let replies = self.square_history.as_ref().map(|_| crab_core::player::cutoff::PublicReplies {
                        policy: crab_core::player::midgame::ReplySearch::Counterplay, belief: belief.as_deref(),
                    });
                    let (c,w) = model.lock().expect("afterfield lock").search_with_replies(
                        lexicon, &self.klv, &view, seed, deadline, rounds, workers, replies,
                    ).expect("afterfield search");
                    if let Some(error) = &w.greedy_error {
                        eprintln!("greedy leaf scorer failed on seed {seed}, playing the native guard: {error}");
                    }
                    let prior = if self.square_history.is_some() {
                        format!(" policy=counterplay belief-racks={} belief-ess={:.2}",
                            belief.as_ref().map_or(0, |b| b.racks), belief.as_ref().map_or(0., |b| b.effective))
                    } else { String::new() };
                    return render_row(c.action,c.score,&format!("search=afterfield legal={} ranked={} worlds={} paired={} reply-rows={} inner-rows={} reply-changes={} empty={} unresolved={} corrected-gap={:.6} value-committed={} settled-branches={} native-bypasses={} generation-us={} producer-wait-us={} consumer-wait-us={} scoring-us={} native-guard-worlds={} native-guard-additions={} native-guard-fallback={}{prior}",w.legal,w.root_rows,c.rounds,w.corrected,w.reply_rows,w.inner_rows,w.switches,w.empty_entries,w.unresolved_entries,w.margin,w.committed_neural,w.committed_settlements,w.native_bypasses,w.generation_us,w.producer_wait_us,w.consumer_wait_us,w.scoring_us,w.native_guard_worlds,w.native_guard_additions,w.native_guard_fallback));
                }
                #[cfg(feature = "trajectory")]
                if observation.bag_size >= 8 && view.scoreless < 5 && let Some((net, scorer)) = &self.trajectory {
                    let start = Instant::now();
                    let (field, legal) = q50k_field(lexicon, &self.klv, net, &view, observation.bag_size, 16);
                    let admission = start.elapsed();
                    let (choice, work) = scorer.lock().expect("trajectory model lock")
                        .search(lexicon, &self.klv, &view, field, seed, deadline,
                            self.replay_worlds.unwrap_or(u64::MAX), workers).expect("trajectory search");
                    return render_row(choice.action, choice.score, &format!(
                        "search=trajectory legal={} candidates={} admission-us={} screen-worlds={} finalists={} finalist-worlds={} leaf-rows={} leaf-batches={} scorer-us={} native-rank={} total-us={}",
                        legal, choice.candidates.len(), admission.as_micros(), choice.rounds, work.finalists,
                        work.worlds, work.rows, work.batches, work.scoring.as_micros(), work.native_rank, start.elapsed().as_micros()));
                }
                #[cfg(feature = "joint-cutoff")]
                if observation.bag_size >= 8 && let Some(model) = &self.joint {
                    let (choice,trace)=crab_arena::joint_actor::search(&model.lock().expect("joint model lock"),lexicon,&self.klv,&view,seed,deadline,self.replay_worlds.unwrap_or(u64::MAX),workers).expect("joint cutoff scorer");
                    if let Some(worlds)=self.replay_worlds {assert_eq!(worlds,choice.rounds,"incomplete joint replay");}
                    return render_row(choice.action,choice.score,&trace);
                }
                #[cfg(feature = "spatial")]
                if observation.bag_size >= 8 && view.scoreless < 4 && let Some(model) = &self.reply_backup {
                    let (choice, work) = crab_arena::reply_backup::turn(&model.lock().expect("reply backup"), lexicon, &self.klv,
                        &view, observation.bag_size, seed, deadline, self.replay_worlds.unwrap_or(u64::MAX), workers)
                        .expect("searched settlement backup");
                    return render_row(choice.action, choice.score, &format!(
                        "search=reply-backup legal={} admitted={} guard-additions={} guard-worlds={} guard-fallback={} correction-worlds={} native-worlds={}",
                        work.legal, work.admitted, work.added, work.guard_worlds, work.fallback, work.correction_worlds, choice.rounds));
                }
                #[cfg(feature = "spatial")]
                if observation.bag_size >= 22 && view.scoreless < 4 && let Some(model)=&self.move_value {
                    let choice=crab_arena::move_value_search::turn(&model.lock().expect("move value"),lexicon,&self.klv,&view,observation.bag_size,seed,deadline,self.replay_worlds.unwrap_or(u64::MAX),workers).expect("neural reply search");
                    if let Some(n)=self.replay_worlds { assert_eq!(choice.rounds,n,"incomplete neural reply replay"); }
                    return render_row(choice.action,choice.score,&format!("search=move-value crab-rounds={} candidates={}",choice.rounds,choice.candidates.len()));
                }
                #[cfg(feature = "spatial")]
                if observation.bag_size >= 8 && view.scoreless < 5 && let Some((model, cached_reply)) = &self.searched_policy {
                    let model = model.lock().expect("searched policy");
                    let rounds = self.replay_worlds.unwrap_or(u64::MAX);
                    let (choice, _) = if let Some(critic) = &self.distribution {
                        let mut critic = critic.lock().expect("searched distribution");
                        crab_arena::policy_search::distribution_turn(&model, Some(&mut critic), lexicon, &self.klv, &view,
                            observation.bag_size, seed, deadline, rounds, workers)
                    } else {
                        crab_arena::policy_search::turn(&model, lexicon, &self.klv, &view, observation.bag_size,
                        *cached_reply, seed, deadline, rounds, workers)
                    }.expect("searched policy race");
                    if let Some(n) = self.replay_worlds { assert_eq!(choice.rounds, n, "incomplete policy replay"); }
                    let mode = if self.distribution.is_some() { "searched-distribution" } else { "searched-policy" };
                    return render_row(choice.action, choice.score, &format!("search={mode} cached-reply={} crab-rounds={} candidate-worlds={}",
                        cached_reply,choice.rounds,choice.candidates.iter().map(|c|c.samples).sum::<u64>()));
                }
                #[cfg(feature = "searched-reply")]
                if observation.bag_size >= 8 && view.scoreless < 5 && let Some(model) = &self.admission {
                    let start = Instant::now();
                    let moves = crab_core::movegen::generate(lexicon, &view.board, &[view.rack], observation.bag_size);
                    let equity = root_equity(&self.klv, &view.rack, &moves);
                    let gpu_start = Instant::now();
                    let query = crab_inference::searched_reply::Query::new(lexicon, &view);
                    let actions: Vec<_> = moves.iter().map(|m| m.action).collect();
                    let dangers = model.dangers(&query, &actions).expect("factored legal ranking");
                    let ranks: Vec<_> = equity.iter().zip(dangers).map(|(e,d)| e-d).collect();
                    assert!(ranks.iter().all(|v| v.is_finite()), "nonfinite factored rank");
                    let scorer_us = gpu_start.elapsed().as_micros();
                    let field = shortlist_by_equity(&moves, &equity, &equity, &ranks, 16);
                    let admission_us = start.elapsed().as_micros();
                    let choice = crab_core::player::cutoff::search_deep_field(lexicon, &self.klv, &view,
                        field, seed, deadline, self.replay_worlds.unwrap_or(u64::MAX), workers);
                    if let Some(n) = self.replay_worlds {assert_eq!(choice.rounds,n,"incomplete admission replay");}
                    return render_row(choice.action, choice.score, &format!(
                        "search=deep-admission legal={} candidates={} crab-rounds={} candidate-worlds={} scorer-us={} admission-us={}",
                        moves.len(),choice.candidates.len(),choice.rounds,choice.candidates.iter().map(|c| c.samples).sum::<u64>(),scorer_us,admission_us));
                }
                #[cfg(feature = "searched-axial")]
                if observation.bag_size >= 8 && let Some(scorer) = &self.searched_root {
                    let (choice, work) = scorer.lock().expect("deep scorer lock")
                        .deep_search(lexicon, &self.klv, &view, seed, deadline,
                            self.replay_worlds.unwrap_or(u64::MAX), workers).expect("deep searched cutoff");
                    let mut trace = format!(
                        "search=deep-axial plies=6 crab-rounds={} candidates={} candidate-worlds={} root-rows={} root-complete={} axial-rows={} axial-batches={} max-cutoff-batch={} scorer-us={}",
                        choice.rounds, choice.candidates.len(), choice.candidates.iter().map(|c| c.samples).sum::<u64>(),
                        work.root_rows, work.root_complete, work.rows, work.batches, work.largest, work.elapsed.as_micros());
                    if let Some(worlds) = self.replay_worlds {
                        assert_eq!(choice.rounds, worlds, "incomplete deep axial replay");
                        // Include the exact ranked field and every arm's f64 return in replay parity.
                        let field: Vec<_> = choice.candidates.iter().map(|c| (c.action,c.score,c.samples,c.mean.to_bits())).collect();
                        trace.push_str(&format!(" field-sha256={}",super::hash(format!("{field:?}").as_bytes())));
                    }
                    return render_row(choice.action, choice.score, &trace);
                }
                use crab_core::player::searched_settlement::Deals;
                let deals = match &self.kept_head {
                    Some(head) => Deals::after_placement(lexicon, &view, head),
                    None => Deals::with_belief(lexicon, &self.klv, &view, self.rack_belief, seed, deadline),
                };
                let (choice, trace) = crab_core::player::cutoff::search_deep_traced_with_deals(
                    lexicon, &self.klv, &view, seed, deadline, self.replay_worlds.unwrap_or(u64::MAX),
                    workers, self.six_ply_weights.as_ref().filter(|_| observation.bag_size >= 8), deals.as_ref());
                race_trace = render_cuts(trace);
                *self.belief_used.lock().expect("belief used") = Some(deals.is_some());
                if deals.is_some() {
                    let model = if self.kept_head.is_some() { "kept-ar" } else { self.rack_belief.as_str() };
                    race_trace.push_str(&format!(" belief={model}"));
                }
                choice
            } else if let Some((net,objective)) = &self.cpu_q50k {
                let (candidates, _) = q50k_field(lexicon, &self.klv, net, &view, observation.bag_size, cfg.candidates);
                #[cfg(feature = "spatial")]
                if observation.bag_size>=8 && view.scoreless<5 && let Some(actor)=&self.rack_prior {
                    let (choice,prior)=actor.choose(lexicon,&self.klv,&view,candidates,seed,deadline).expect("rack-prior search");
                    return render_row(choice.action,choice.score,&format!("crab-rounds={} candidate-worlds={} rack-prior={prior}",choice.rounds,choice.candidates.iter().map(|c|c.samples).sum::<u64>()));
                }
                if self.four_reply_root && observation.bag_size>=8 && view.scoreless<5 {
                    #[cfg(feature="searched-axial")]
                    if let Some(model)=&self.searched_root {
                        let started=Instant::now();
                        let predictions=model.lock().expect("root scorer lock").predict(lexicon,&view,&candidates)
                            .expect("searched afterboard inference");
                        let correction:Vec<_>=predictions.iter().map(|v|v.native_correction).collect();
                        let gpu=started.elapsed();
                        let count=candidates.len();
                        let choice=crab_core::player::search_corrected_four(lexicon,&self.klv,&view,&cfg,deadline,seed,candidates,&correction);
                        if let Some(worlds)=self.replay_worlds {
                            assert_eq!(choice.rounds,worlds,"incomplete searched-root fixed-work replay");
                        }
                        return render_row(choice.action,choice.score,&format!("searched-root rows={count} board-score-us={} native-rounds={}",gpu.as_micros(),choice.rounds));
                    }
                    let four=Config{plies:4,..cfg};
                    crab_core::player::search_timed_scored(lexicon,&self.klv,&view,&four,deadline,seed,candidates,*objective)
                } else {
                    crab_core::player::search_timed_scored(lexicon,&self.klv,&view,&cfg,deadline,seed,candidates,*objective)
                }
            } else if let Some((client, _)) = &self.gpu {
                let private = net2::private_features(&view.rack, &view.unseen, observation.bag_size, view.opponent_rack_size, view.scores, view.scoreless, true);
                let decision = self.rank(
                    lexicon,
                    &view.board,
                    &view.rack,
                    observation.bag_size,
                    &private,
                );
                if mode == "static" {
                    let m = &decision.legal.moves[decision.chosen];
                    Choice {
                        action: m.action,
                        score: m.score,
                        candidates: Vec::new(),
                        rounds: 0,
                        challenge: None,
                        belief: None,
                    }
                } else {
                    let moves = &decision.legal.moves;
                    // crab-gpu-match admits the learned top K by match-point logit
                    // (sigmoid is monotone, so this is the top K by expected match
                    // points); priors stay the policy logits.
                    let admit = if self.root_match {
                        assert!(decision.matches.iter().all(|x| x.is_finite()), "match-point logits must be finite");
                        &decision.matches
                    } else {
                        &decision.logits
                    };
                    let candidates = shortlist(&self.klv, &view.rack, moves, &decision.logits, admit, cfg.candidates);
                    if let Some((reply, _)) = &self.reply {
                        let (klv, top8, measure) = (&self.klv, self.top8, self.replay_worlds.is_some());
                        let policy = |views: &[View], bag, deadline| {
                            Self::first_replies(klv,top8,measure,reply,lexicon,views,bag,deadline,&stages)
                        };
                        let search = if self.expected_match { crab_core::player::search_expected_match_with_reply } else { crab_core::player::search_with_reply };
                        search(lexicon, &self.klv, &view, &cfg, deadline, seed, candidates, &policy)
                    } else if self.search_wdl {
                        super::neural_search::choose(client, lexicon, observation, deadline, seed, candidates)
                    } else {
                        let search = if self.expected_match { crab_core::player::search_expected_match } else { search_shortlist };
                        search(lexicon, &self.klv, &view, &cfg, deadline, seed, candidates)
                    }
                }
            } else if mode == "static" {
                static_choice(lexicon, &self.klv, &view)
            } else {
                choose(lexicon, &self.klv, &view, &cfg, deadline, seed)
            };
            if peg {
                let finalists = if self.wide_peg || self.deep.is_some() { 6 } else { 2 };
                let refine_start = Instant::now();
                if self.drain_proof && let Some((nominee, proof)) = crab_core::player::depletion::compare_peg_nominee(
                    lexicon, &self.klv, &view, &choice, finalists, seed, self.deep.as_ref().expect("deep workers"),
                    self.search_peg_replies, turn_deadline,
                ) {
                    let protected = nominee.selected_rank;
                    let detail = format!("protected={protected} pilot-worlds={} pilot-advantage={:.4} shallow-rounds={}",
                        nominee.worlds, nominee.estimated_delta, choice.rounds);
                    if let Some(proof) = proof {
                        let c = &choice.candidates[proof.selected_rank];
                        return render_row(c.action, c.score, &format!(
                            "public-peg {detail} selected={} rival={} bounds={:?}/{} settled={} nodes={}",
                            proof.selected_rank, proof.rival_rank, proof.bounds, proof.denominator,
                            proof.settled_classes, proof.nodes,
                        ));
                    }
                    return render_row(nominee.action, nominee.score, &format!("public-peg {detail} selected={protected} compared=0"));
                }
                let turn_deadline = if self.drain_proof { settlement_deadline(turn_deadline) } else { turn_deadline };
                let field_size = choice.candidates.len();
                let branches: u64 = choice.candidates.iter().map(|c| c.samples).sum();
                let d = crab_core::player::depletion::refine_replies(lexicon, &self.klv, &view, choice, seed, turn_deadline, threads, finalists, self.search_peg_replies);
                let pair_proved = d.bounds[0] > 0. || d.bounds[1] <= 0.;
                let trace = format!("candidates={field_size} candidate-worlds={branches} peg-pairs={} complete={} pair-proved={pair_proved} bounds={:?} empty-solves={}/{} shallow={} switched={} finalists={} selected-rank={} total-pairs={} deepened={} pruned={} reply-proofs={}/{} rival-delta={:.4} shallow-ms={:.2} refine-ms={:.2}",
                    d.worlds, d.completed, d.bounds, d.proofs, d.solves, d.screened, d.switched,
                    d.finalists, d.selected_rank + 1, d.total_pairs, d.deepened, d.pruned, d.reply_proofs, d.reply_solves, d.estimated_delta,
                    (refine_start - now).as_secs_f64() * 1000., refine_start.elapsed().as_secs_f64() * 1000.);
                return render_row(d.action, d.score, &(trace + &race_trace));
            }
            if let Some(worlds) = self.replay_worlds {
                assert_eq!(choice.rounds, worlds, "incomplete fixed-world sample");
                let ms = stages.into_inner().unwrap().map(|d| d.as_secs_f64()*1000.0);
                println!("reply_top8={} generate_pack_ms={:.3} submit_ms={:.3} wait_ms={:.3}", self.top8, ms[0], ms[1], ms[2]);
            }
            (
                choice.action,
                choice.score,
                if self.search_wdl {
                    format!("net2-worlds={}", choice.rounds)
                } else {
                    let root = if self.six_ply_weights.is_some() && observation.bag_size >= 8 { "search=deep-state plies=6 " } else if self.deep.is_some() { "search=deep plies=6 " } else if matches!(self.cpu_q50k, Some((_,FixedObjective::StateExpectation))) { "search=state-expectation " } else if self.expected_match && self.reply.is_some() { "search=expected-match reply=top8 " } else if self.expected_match { "search=expected-match " } else if self.cpu_q50k.is_some() { "search=spread " } else if self.top8 { "reply=top8 " } else if self.reply.is_some() { "reply=policy " } else if self.root_match { "root=match " } else { "" };
                    let expected = if self.expected_match && self.reply.is_some() && choice.rounds > 0 {
                        format!(" shallow-match-points={:.6}", choice.candidates[0].mean)
                    } else { String::new() };
                    let work = if self.deep.is_some() {
                        format!(" candidates={} candidate-worlds={}", choice.candidates.len(),
                            choice.candidates.iter().map(|c| c.samples).sum::<u64>())
                    } else { String::new() };
                    let challenge = choice.challenge.map_or_else(String::new, |c| format!(" deep-pairs={} survivors={} rival-delta={:.2} switched={} retained-early={} deep-ms={:.1}", c.pairs, c.survivors, c.advantage, c.switched, c.retained_early, c.elapsed.as_secs_f64()*1000.));
                    match choice.belief {
                        Some((racks, effective, us)) => format!("{root}crab-rounds={} belief-racks={racks} effective={effective:.1} us={us}{challenge}", choice.rounds),
                        None => format!("{root}crab-rounds={}{expected}{work}{challenge}{race_trace}", choice.rounds),
                    }
                },
            )
        };
        render_row(action, score, &trace)
    }
}

pub(super) fn control_summary(d: &crab_core::player::midgame::ControlDiagnostics) -> serde_json::Value {
    let estimate = |e: Option<crab_core::player::midgame::Estimate>| e.map(|x|
        serde_json::json!({"n":x.worlds, "mean":x.mean, "se":x.standard_error}));
    serde_json::json!({"terminal_minus_d6":estimate(d.residual),
                       "paired_residual":estimate(d.paired_residual),"gap_covariance":d.gap_covariance})
}

pub(super) type V2State = (crab_core::player::endgame::v2::Table, std::sync::atomic::AtomicUsize);

/// A `crab-deep-v2` turn at bag one or an empty bag. The table is cleared, on
/// the turn clock, at the first late turn of a new game.
pub(super) fn v2_late(
    (table, tiles): &V2State,
    lexicon: &Kwg,
    klv: &crab_core::klv::Klv,
    view: &crab_core::player::View,
    bag: usize,
    deadline: Instant,
    threads: usize,
) -> (Action, i32, String) {
    let start = Instant::now();
    let on_board = view.board.iter().filter(|&&t| t != 0).count();
    let previous = tiles.swap(on_board, std::sync::atomic::Ordering::Relaxed);
    let cleared = on_board < previous;
    if cleared {
        table.clear();
    }
    let clear = format!("table-cleared={cleared} clear-us={} ", start.elapsed().as_micros());
    let (action, score, trace) = if bag == 0 {
        v2_empty(table, lexicon, view, deadline, threads)
    } else {
        v2_bag_one(table, lexicon, klv, view, deadline, threads)
    };
    (action, score, clear + &trace)
}

/// Empty bag for `crab-deep-v2`. v2 certifies win, draw or loss on the whole
/// budget less a reserve, then spends what is left on the exact final spread.
/// The maximum-spread move also maximises the match result, so a certified
/// spread whose sign agrees with the WDL proof decides the move; otherwise the
/// WDL solve's move is played (proved best for a win or draw; for a proved loss
/// or no proof, the deepest completed iteration's move). When the spread
/// proof does not finish, its deepest completed move is played instead if it
/// keeps the proved result: after a proved loss any move does, otherwise a
/// child WDL proof on the same table must confirm it. The WDL solve's move is
/// only some winning move; the spread search ranks the winning moves.
pub(super) fn v2_empty(
    table: &crab_core::player::endgame::v2::Table,
    lexicon: &Kwg,
    view: &crab_core::player::View,
    deadline: Instant,
    threads: usize,
) -> (Action, i32, String) {
    use crab_core::player::endgame::v2;
    // The certified player's follow-up overran its own deadline by up to
    // 25.3 ms on the 60-second series; the same reserve applies here.
    const RESERVE: Duration = Duration::from_millis(100);
    const FLOOR: Duration = Duration::from_millis(20);
    let start = Instant::now();
    let left = deadline.saturating_duration_since(start);
    let until = start + left.saturating_sub(RESERVE.min(left / 4));
    let threads = if left < Duration::from_millis(100) { 1 } else { threads };
    let w = v2::solve_wdl_threads_in(table, lexicon, view, until, u64::MAX, threads);
    let wdl_us = start.elapsed().as_micros();
    let head = format!("v2-empty candidates={} wdl={:?} depth={} nodes={} wdl-us={wdl_us} wdl-lag-us={:?}", w.root_candidates, w.wdl, w.depth, w.nodes, w.lag_us);
    let Some(proved) = w.wdl else {
        return (w.best.0, w.best.1, head + " spread=unproved");
    };
    if until.saturating_duration_since(Instant::now()) < FLOOR {
        return (w.best.0, w.best.1, head + " spread=no-time");
    }
    // An eighth of the remaining time is kept to confirm an unproved spread move.
    let left = until.saturating_duration_since(Instant::now());
    let s = v2::solve_spread_in(table, lexicon, view, until - left / 8, u64::MAX);
    let us = start.elapsed().as_micros();
    match s.spread {
        Some(x) if x.cmp(&0) == proved => return (s.best.0, s.best.1, format!("{head} spread={x} total-us={us}")),
        // A solver defect: keep the WDL move and say so.
        Some(x) => return (w.best.0, w.best.1, format!("{head} spread-contradicts={x} total-us={us}")),
        None => {}
    }
    if s.best.0 == w.best.0 {
        return (w.best.0, w.best.1, format!("{head} spread=incomplete deepest=same total-us={us}"));
    }
    let keeps = if proved == std::cmp::Ordering::Less {
        Some(proved)
    } else {
        v2::wdl_after(table, lexicon, view, s.best, until, threads)
    };
    let us = start.elapsed().as_micros();
    if keeps == Some(proved) {
        (s.best.0, s.best.1, format!("{head} spread=incomplete deepest=adopted total-us={us}"))
    } else {
        (w.best.0, w.best.1, format!("{head} spread=incomplete deepest=unconfirmed({keeps:?}) total-us={us}"))
    }
}

/// Bag one for `crab-deep-v2`: the full-field v2 last-draw search on the
/// game's table, with the no-pass rule inside the search (Pass is played only
/// when certified strictly better than every legal non-pass).
pub(super) fn v2_bag_one(
    table: &crab_core::player::endgame::v2::Table,
    lexicon: &Kwg,
    klv: &crab_core::klv::Klv,
    view: &crab_core::player::View,
    deadline: Instant,
    threads: usize,
) -> (Action, i32, String) {
    // Work after the search's own deadline (joining workers, the last leaf
    // solves) measured up to 12.1 ms for the v2 guard on the 60-second series.
    const RESERVE: Duration = Duration::from_millis(50);
    let start = Instant::now();
    let left = deadline.saturating_duration_since(start);
    let until = start + left.saturating_sub(RESERVE.min(left / 4));
    let d = crab_core::player::last_draw::choose_v2_in(table, lexicon, klv, view, until, threads);
    let us = start.elapsed().as_micros();
    if d.pass_certified {
        assert_eq!(d.row.0, Action::Pass);
    }
    let pass = if d.pass_certified { "certified" } else if d.pass_replaced { "replaced" } else { "none" };
    (d.row.0, d.row.1, format!(
        "v2-bag-one pass={pass} legal={} visited={} value={:?} optimal={:?} action-proved={} regret={} blockers={:?} searches={} nodes={} us={us}",
        d.legal, d.visited, d.value, d.optimal, d.action_proved, d.regret, d.blockers, d.searches, d.nodes))
}

/// After a proved empty-bag result, spend only the time left before
/// `deadline` on v2's exact spread search. Switch only when it certifies the
/// exact final spread, that spread keeps the proved match result (a win stays
/// a win, a draw a draw; after a proved loss every move loses), and today's
/// move is certified to finish strictly lower. Equal certified spread, or no
/// certificate for today's move in the remaining time, keeps today's move.
pub(super) fn certify_empty_spread(
    lexicon: &Kwg,
    observation: &Observation<'_, Public, Vec<Draw>>,
    view: &crab_core::player::View,
    deadline: Instant,
    outcome: Option<std::cmp::Ordering>,
    played: (Action, i32),
) -> (Action, i32, String) {
    // Measured overrun of the exact solve past its own deadline: up to 25.3 ms
    // on the 60-second series. Keep four times that in reserve.
    const RESERVE: Duration = Duration::from_millis(100);
    const FLOOR: Duration = Duration::from_millis(20);
    let Some(proved) = outcome else {
        return (played.0, played.1, "certified=unproved ".into());
    };
    if deadline.saturating_duration_since(Instant::now()) < FLOOR + RESERVE {
        return (played.0, played.1, "certified=no-time ".into());
    }
    let start = Instant::now();
    let until = deadline - RESERVE;
    let exact = crab_core::player::endgame::v2::solve_spread(lexicon, view, until, u64::MAX);
    let Some(spread) = exact.spread else {
        let us = start.elapsed().as_micros();
        return (played.0, played.1, format!("certified=kept spread-proof=incomplete guard-us={us} "));
    };
    // The exact spread certifies the match result too; it must agree with the
    // v1 proof. A disagreement is a solver defect: keep today's move.
    if spread.cmp(&0) != proved {
        let us = start.elapsed().as_micros();
        return (played.0, played.1, format!("certified=kept spread-proof=contradicts spread={spread} guard-us={us} "));
    }
    if exact.best.0 == played.0 {
        let us = start.elapsed().as_micros();
        return (played.0, played.1, format!("certified=kept spread={spread} guard-us={us} "));
    }
    // Today's move must be certified strictly worse before it is replaced.
    let today = played_exact_spread(lexicon, observation, played, until);
    let us = start.elapsed().as_micros();
    match today {
        Some(t) if t < spread => (exact.best.0, exact.best.1, format!(
            "certified=departed spread={spread} played-spread={t} guard-us={us} ")),
        Some(t) => (played.0, played.1, format!("certified=kept spread={spread} played-spread={t} guard-us={us} ")),
        None => (played.0, played.1, format!("certified=kept spread={spread} played-spread=incomplete guard-us={us} ")),
    }
}

/// Exact final spread, from the mover's side, after playing `played` at an
/// empty bag. None when the child's proof does not finish by `until`.
fn played_exact_spread(
    lexicon: &Kwg,
    observation: &Observation<'_, Public, Vec<Draw>>,
    played: (Action, i32),
    until: Instant,
) -> Option<i32> {
    use crab_core::{Seat, referee::Referee};
    let mut after = Referee::sample_hidden(observation.public, observation.own.rack, 0, 0).ok()?;
    let row = render_row(played.0, played.1, "");
    let (mv, score) = super::action(row.split(" [").next().unwrap_or(&row), &observation.public.board, false).ok()?;
    if after.play(mv, |w| lexicon.contains_word(w)) != Ok(score) {
        return None;
    }
    let mover = observation.public.turn;
    let next = after.observation(if mover == 0 { Seat::Second } else { Seat::First });
    if next.public.terminal {
        let s = next.public.scores;
        return Some(s[mover] - s[1 - mover]);
    }
    let child = crab_core::player::endgame::v2::solve_spread(
        lexicon, &crab_core::player::View::of(&next), until, u64::MAX);
    child.spread.map(|x| -x)
}

/// When the certified player's one-tile search at bag one stops, so that its
/// workers free their caches inside the turn: 200 ms before `deadline`, or a
/// quarter of the time left if that is less, so a short turn still searches.
pub(super) fn bag_one_search_deadline(deadline: Instant) -> Instant {
    let left = deadline.saturating_duration_since(Instant::now());
    deadline - Duration::from_millis(200).min(left / 4)
}

/// Bag one for `crab-deep-certified`. Today's move is the one-tile choice,
/// except that a pass is replaced by D6's best-ranked legal non-pass (by match
/// points, then expected spread; the best static placement if none was ranked).
/// Live forks at 78 recorded passes found that move better against all three
/// opponents. The certified guard then runs on that move,
/// so a pass is played only where the guard proves it strictly better.
#[allow(clippy::too_many_arguments)]
pub(super) fn certified_bag_one(
    lexicon: &Kwg,
    klv: &crab_core::klv::Klv,
    view: &crab_core::player::View,
    deadline: Instant,
    threads: usize,
    decision: &crab_core::player::one_tile::Decision,
    table: Option<&crab_core::player::endgame::v2::Table>,
    cleanup: &mut GuardCleanup,
) -> (Action, i32, String) {
    let mut played = (decision.action, decision.score);
    let mut note = String::new();
    if played.0 == Action::Pass {
        let field = crab_core::player::shortlist(lexicon, klv, view, usize::MAX);
        let ranked = decision
            .candidates
            .iter()
            .filter(|c| c.action != Action::Pass)
            .max_by(|a, b| a.match_points.total_cmp(&b.match_points).then(a.expected_spread.total_cmp(&b.expected_spread)))
            .and_then(|c| field.iter().find(|f| f.action == c.action));
        if let Some(c) = ranked.or_else(|| field.iter().find(|f| f.action != Action::Pass)) {
            played = (c.action, c.score);
            note = "pass-replaced ".into();
        }
    }
    let (action, score, trace) = certify_last_draw(lexicon, klv, view, deadline, threads, played, table, cleanup);
    if table.is_some() { note.push_str("strict-bag-one=1 "); }
    (action, score, note + &trace)
}

/// Keep `played` unless the v2 last-draw guard, run only in the time left
/// before `deadline`, certifies a rival strictly better than it: the rival's
/// lower bound exceeds the played move's upper bound under the guard's model
/// (uniform last draw, exact empty-bag leaves). Returns the move to play and a
/// trace prefix.
#[allow(clippy::too_many_arguments)]
pub(super) fn certify_last_draw(
    lexicon: &Kwg,
    klv: &crab_core::klv::Klv,
    view: &crab_core::player::View,
    deadline: Instant,
    threads: usize,
    played: (Action, i32),
    table: Option<&crab_core::player::endgame::v2::Table>,
    cleanup: &mut GuardCleanup,
) -> (Action, i32, String) {
    // All workers must return within the reserve. Only the private table's
    // destruction can wait until the arena has received the move.
    const RESERVE: Duration = Duration::from_millis(50);
    const FLOOR: Duration = Duration::from_millis(20);
    if deadline.saturating_duration_since(Instant::now()) < FLOOR + RESERVE {
        return (played.0, played.1, "certified=no-time ".into());
    }
    let start = Instant::now();
    let guard = cleanup.guard_v2_in(table, lexicon, klv, view, deadline - RESERVE, threads, played.0);
    let us = start.elapsed().as_micros();
    let bounds = guard.incumbent_bounds.expect("guard_v2 protects the played move");
    let reason = if guard.row.0 != played.0 { "strict-certificate" }
        else if guard.action_proved { "proved" } else if guard.deadline_reached { "deadline" }
        else { "field-exhausted" };
    let work = format!("guard-stop={reason} guard-candidates={} guard-searches={} guard-nodes={} guard-proved={} guard-deadline={}",
        guard.legal, guard.searches, guard.nodes, guard.action_proved, guard.deadline_reached);
    // `protected` is the move the guard defended; `played-bounds` always belong
    // to the move actually played.
    let protected = move_text(played.0, played.1);
    if guard.row.0 == played.0 {
        return (played.0, played.1, format!(
            "certified=kept protected={protected} protected-bounds={bounds:?} played-bounds={bounds:?} guard-us={us} {work} "));
    }
    // `select` departs only on a strict certificate; check it again here so a
    // departure without one cannot reach play.
    assert!(guard.value[0] > bounds[1], "uncertified last-draw departure");
    (guard.row.0, guard.row.1, format!(
        "certified=departed protected={protected} protected-bounds={bounds:?} played-bounds={:?} guard-us={us} {work} ", guard.value))
}

/// The move alone, as `render_row` writes it with spaces as underscores, for
/// naming moves inside a whitespace-separated trace.
fn move_text(action: Action, score: i32) -> String {
    let row = render_row(action, score, "");
    row.strip_suffix(" []").unwrap_or(&row).replace(' ', "_")
}

pub(super) fn render_row(action: Action, score: i32, trace: &str) -> String {
    let row = match action {
        Action::Pass => "(Pass) 0".into(),
        Action::Exchange(tiles) => {
            let text: String = tiles
                .iter()
                .zip(TILES)
                .flat_map(|(&n, &c)| std::iter::repeat_n(char::from(c), n.into()))
                .collect();
            format!("-{text} 0")
        }
        Action::Place(slots) => {
            let placed: Vec<(usize, u8)> = slots
                .into_iter()
                .take_while(|&slot| slot != 0)
                .map(|slot| {
                    let letter = (slot & 31) as u8;
                    let shown = if slot & 32 != 0 { b'a' } else { b'A' } + letter;
                    (usize::from(slot >> 6) - 1, shown)
                })
                .collect();
            let (first, last) = (placed[0].0, placed[placed.len() - 1].0);
            let vertical = first % 15 == last % 15 && first != last;
            let step = if vertical { 15 } else { 1 };
            let word: String = (first..=last)
                .step_by(step)
                .map(|square| {
                    placed
                        .iter()
                        .find(|p| p.0 == square)
                        .map_or('.', |p| char::from(p.1))
                })
                .collect();
            let (row, column) = (first / 15 + 1, char::from(b'A' + (first % 15) as u8));
            if vertical {
                format!("{column}{row} {word} {score}")
            } else {
                format!("{row}{column} {word} {score}")
            }
        }
    };
    format!("{row} [{trace}]")
}

#[cfg(test)]
pub(crate) mod clock_tests;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Match, action};
    use crab_core::{Seat, player::endgame, referee::Referee};
    use std::time::Duration;

    #[test]
    #[ignore = "requires CRAB_KWG and CRAB_KLV"]
    fn recorded_cpu_clock() -> Result<()> {
        let kwg = Kwg::from_bytes(&fs::read(std::env::var("CRAB_KWG")?)?).map_err(|e| anyhow!(e))?;
        let leaves = std::env::var("CRAB_KLV")?;
        let actor = if let Ok(q50k) = std::env::var("CRAB_Q50K") {
            Crab::cpu_q50k(Path::new(&leaves), Path::new(&q50k), "crab-q50k-expect")?
        } else { Crab::start(Path::new(&leaves), false)? };
        let pair: Match = serde_json::from_str(include_str!("../fixtures/search42.json"))?;
        let mut late = 0;
        for (leg, g) in pair.games.iter().enumerate() {
            let mut game = Referee::new(pair.seed);
            for (ply, t) in g.turns.iter().enumerate() {
                let obs = game.observation(if ply % 2 == 0 { Seat::First } else { Seat::Second });
                let peg = (2..=7).contains(&obs.bag_size);
                if peg && late == 0 {
                    let mut replay = Crab::start(Path::new(&leaves), false)?;
                    replay.set_replay_worlds(4)?;
                    let replay = replay.configure(12, false)?;
                    let row = replay.choose(&kwg, &obs, "mc", Instant::now() + Duration::from_secs(10), 42);
                    assert!(row.contains("crab-rounds=4]"), "{row}");
                }
                if peg || ply == 8 {
                    for ms in [0, 250, 1000] {
                        let start = Instant::now();
                        let row = actor.choose(&kwg, &obs, "mc", start + Duration::from_millis(ms), 42);
                        eprintln!("leg={leg} ply={ply} bag={} budget={ms} actual={:?} {row}", obs.bag_size, start.elapsed());
                        assert_eq!(peg, row.contains("peg-pairs="));
                        if peg && ms == 0 { assert!(row.contains("peg-pairs=0 complete=false")); }
                        let (a, score) = action(&row, &obs.public.board, false)?;
                        assert_eq!(game.clone().play(a, |w| kwg.contains_word(w)), Ok(score));
                    }
                    late += usize::from(peg);
                }
                let (a, s) = action(t.row.as_deref().unwrap(), &obs.public.board, false)?;
                assert_eq!(game.play(a, |w| kwg.contains_word(w)), Ok(s));
            }
        }
        assert!(late > 0);
        Ok(())
    }

    #[test]
    #[ignore = "set CRAB_KWG and CRAB_KLV"]
    fn certified_bag_one_keeps_a_proved_pass() -> Result<()> {
        // Constructed bag-one position. The board holds only BRR (no vowel to
        // hook), D6 holds I and leads by 20 after four scoreless turns, and the
        // unseen tiles are Q and X (one in the opponent's rack, one in the bag).
        // D6's only placement is BI. It draws the last tile and opens QI/XI, so
        // the opponent goes out and wins in both deals. A pass leaves the
        // opponent no legal move; its forced pass is the sixth scoreless turn
        // and D6 wins in both deals. The no-pass rule must replace the pass with
        // BI, and the guard must certify the pass back.
        use crab_core::player::{View, one_tile, shortlist};
        let kwg = Kwg::from_bytes(&fs::read(std::env::var("CRAB_KWG")?)?).map_err(|e| anyhow!(e))?;
        let klv = crab_core::klv::Klv::from_bytes(&fs::read(std::env::var("CRAB_KLV")?)?).map_err(|e| anyhow!(e))?;
        let idx = |c: u8| usize::from(c - b'A');
        let mut board = [0u8; 225];
        for (k, c) in b"BRR".iter().enumerate() {
            board[7 * 15 + 7 + k] = c - b'A' + 1;
        }
        let mut rack = [0u8; 27];
        rack[idx(b'I')] = 1;
        let mut unseen = [0u8; 27];
        unseen[idx(b'Q')] = 1;
        unseen[idx(b'X')] = 1;
        let view = View { board, rack, unseen, opponent_rack_size: 1, scores: [120, 100], scoreless: 4, last: None };
        let field = shortlist(&kwg, &klv, &view, usize::MAX);
        let placements: Vec<_> = field.iter().filter(|c| c.action != Action::Pass).collect();
        assert_eq!(placements.len(), 1, "the construction expects BI as the only placement");
        let decision = one_tile::choose_parallel(&kwg, &klv, &view, Instant::now() + Duration::from_secs(2), 2, true);
        let (a, _, trace) = super::certified_bag_one(&kwg, &klv, &view, Instant::now() + Duration::from_secs(5), 2, &decision, None, &mut Default::default());
        eprintln!("one-tile chose {:?}; certified: {a:?} {trace}", decision.action);
        assert_eq!(a, Action::Pass, "{trace}");
        assert!(trace.contains("certified=departed"), "{trace}");
        // crab-deep-v2 reaches the same pass inside its own search.
        let table = crab_core::player::endgame::v2::Table::new(1 << 16);
        let (a, _, trace) = super::v2_bag_one(&table, &kwg, &klv, &view, Instant::now() + Duration::from_secs(5), 2);
        let (strict, _, strict_trace) = super::certified_bag_one(&kwg, &klv, &view,
            Instant::now() + Duration::from_secs(2), 2, &decision, Some(&table), &mut Default::default());
        assert_eq!(strict, Action::Pass, "{strict_trace}");
        assert!(strict_trace.contains("certified=departed"), "{strict_trace}");
        eprintln!("v2: {a:?} {trace}");
        assert_eq!(a, Action::Pass, "{trace}");
        assert!(trace.contains("pass=certified"), "{trace}");
        Ok(())
    }

    #[test]
    #[ignore = "set CRAB_PASS_PAIRS to recorded pairs (';'-separated) plus CRAB_KWG and CRAB_KLV"]
    fn guard_keeps_a_certified_pass() -> Result<()> {
        // Real bag-one positions: force each position's worst legal non-pass and
        // let the guard depart. Every departure to Pass must carry a strict
        // certificate, and at least one must occur, so the branch that plays a
        // pass on a certificate is exercised.
        use crab_core::player::{View, shortlist};
        let kwg = Kwg::from_bytes(&fs::read(std::env::var("CRAB_KWG")?)?).map_err(|e| anyhow!(e))?;
        let klv = crab_core::klv::Klv::from_bytes(&fs::read(std::env::var("CRAB_KLV")?)?).map_err(|e| anyhow!(e))?;
        let mut to_pass = 0;
        for path in std::env::var("CRAB_PASS_PAIRS")?.split(';') {
            let pair: Match = serde_json::from_slice(&fs::read(path)?)?;
            for g in &pair.games {
                let mut game = Referee::new(pair.seed);
                for (ply, t) in g.turns.iter().enumerate() {
                    let obs = game.observation(if ply % 2 == 0 { Seat::First } else { Seat::Second });
                    if obs.bag_size == 0 {
                        break;
                    }
                    if obs.bag_size == 1 {
                        let view = View::of(&obs);
                        let field = shortlist(&kwg, &klv, &view, usize::MAX);
                        if let Some(worst) = field.iter().rev().find(|c| c.action != Action::Pass) {
                            let (a, _, trace) = super::certify_last_draw(&kwg, &klv, &view,
                                Instant::now() + Duration::from_secs(1), 2, (worst.action, worst.score), None, &mut Default::default());
                            if a == Action::Pass {
                                assert!(trace.starts_with("certified=departed"), "{trace}");
                                to_pass += 1;
                            }
                        }
                    }
                    let (a, s) = action(t.row.as_deref().unwrap(), &obs.public.board, false)?;
                    assert_eq!(game.play(a, |w| kwg.contains_word(w)), Ok(s));
                }
            }
        }
        // On the first 25 pass pairs no worst-move position produced one; a
        // constructed position is still needed to force this branch.
        eprintln!("certified departures to pass {to_pass}");
        Ok(())
    }

    #[test]
    #[ignore = "set CRAB_PASS_PAIRS to recorded pairs (path list separated by ';') with bag-one turns, plus CRAB_KWG and CRAB_KLV"]
    fn certified_bag_one_passes_only_on_certificate() -> Result<()> {
        use crab_core::player::{View, one_tile};
        let kwg = Kwg::from_bytes(&fs::read(std::env::var("CRAB_KWG")?)?).map_err(|e| anyhow!(e))?;
        let klv = crab_core::klv::Klv::from_bytes(&fs::read(std::env::var("CRAB_KLV")?)?).map_err(|e| anyhow!(e))?;
        let (mut replaced, mut certified_passes, mut turns) = (0, 0, 0);
        for path in std::env::var("CRAB_PASS_PAIRS")?.split(';') {
            let pair: Match = serde_json::from_slice(&fs::read(path)?)?;
            for g in &pair.games {
                let mut game = Referee::new(pair.seed);
                for (ply, t) in g.turns.iter().enumerate() {
                    let obs = game.observation(if ply % 2 == 0 { Seat::First } else { Seat::Second });
                    if obs.bag_size == 0 {
                        break;
                    }
                    if obs.bag_size == 1 {
                        let view = View::of(&obs);
                        let deadline = Instant::now() + Duration::from_secs(2);
                        let decision = one_tile::choose_parallel(&kwg, &klv, &view, deadline, 2, true);
                        let (a, _, trace) = super::certified_bag_one(&kwg, &klv, &view, Instant::now() + Duration::from_secs(2), 2, &decision, None, &mut Default::default());
                        turns += 1;
                        replaced += usize::from(trace.starts_with("pass-replaced"));
                        if a == Action::Pass {
                            // A pass reaches play only as a certified departure from the
                            // non-pass that replaced it, or when no non-pass exists.
                            let only_pass = crab_core::player::shortlist(&kwg, &klv, &view, usize::MAX)
                                .iter().all(|c| c.action == Action::Pass);
                            assert!(only_pass || trace.contains("certified=departed"), "uncertified pass: {trace}");
                            certified_passes += usize::from(!only_pass);
                        }
                    }
                    let (a, s) = action(t.row.as_deref().unwrap(), &obs.public.board, false)?;
                    assert_eq!(game.play(a, |w| kwg.contains_word(w)), Ok(s));
                }
            }
        }
        eprintln!("bag-one turns {turns} passes replaced {replaced} certified passes {certified_passes}");
        assert!(turns > 0);
        Ok(())
    }

    #[test]
    #[ignore = "set CRAB_CERTIFIED_PAIR to a recorded pair with a bag-one turn, plus CRAB_KWG and CRAB_KLV"]
    fn certified_last_draw_departs_only_on_certificate() -> Result<()> {
        use crab_core::player::{View, last_draw, shortlist};
        let kwg = Kwg::from_bytes(&fs::read(std::env::var("CRAB_KWG")?)?).map_err(|e| anyhow!(e))?;
        let klv = crab_core::klv::Klv::from_bytes(&fs::read(std::env::var("CRAB_KLV")?)?).map_err(|e| anyhow!(e))?;
        let pair: Match = serde_json::from_slice(&fs::read(std::env::var("CRAB_CERTIFIED_PAIR")?)?)?;
        let (mut kept, mut departed) = (0, 0);
        for g in &pair.games {
            let mut game = Referee::new(pair.seed);
            for (ply, t) in g.turns.iter().enumerate() {
                let obs = game.observation(if ply % 2 == 0 { Seat::First } else { Seat::Second });
                if obs.bag_size == 0 {
                    break;
                }
                if obs.bag_size == 1 {
                    let view = View::of(&obs);
                    let field = shortlist(&kwg, &klv, &view, usize::MAX);
                    // The best static move and the worst legal one, so both outcomes occur.
                    for c in [field.first().unwrap(), field.last().unwrap()] {
                        let deadline = Instant::now() + Duration::from_secs(2);
                        let (a, s, trace) = super::certify_last_draw(&kwg, &klv, &view, deadline, 2, (c.action, c.score), None, &mut Default::default());
                        if a == c.action {
                            assert!(trace.starts_with("certified=kept") || trace.starts_with("certified=no-time"));
                            kept += 1;
                            continue;
                        }
                        departed += 1;
                        assert!(trace.starts_with("certified=departed"), "{trace}");
                        // Independent v1-leaf bounds must not contradict the certificate.
                        assert!(field.iter().any(|r| r.action == a && r.score == s), "illegal rival");
                        let guard = last_draw::guard_v2(&kwg, &klv, &view, Instant::now() + Duration::from_secs(2), 2, c.action);
                        let played = guard.incumbent_bounds.unwrap();
                        let rival = field.iter().find(|r| r.action == guard.row.0).expect("legal rival").clone();
                        let r = last_draw::evaluate(&kwg, &klv, &view, Instant::now() + Duration::from_secs(5), rival);
                        let p = last_draw::evaluate(&kwg, &klv, &view, Instant::now() + Duration::from_secs(5), c.clone());
                        assert!(r[1] >= guard.value[0] && p[0] <= played[1], "bounds contradict: {r:?} {p:?} {:?} {played:?}", guard.value);
                    }
                }
                let (a, s) = action(t.row.as_deref().unwrap(), &obs.public.board, false)?;
                assert_eq!(game.play(a, |w| kwg.contains_word(w)), Ok(s));
            }
        }
        assert!(kept + departed > 0);
        eprintln!("kept {kept} departed {departed}");
        Ok(())
    }

    #[test]
    #[ignore = "set CRAB_ONE_TILE_PAIR to a recorded pair with a one-tile turn, plus CRAB_KWG and CRAB_KLV"]
    fn recorded_one_tile() -> Result<()> {
        let kwg =
            Kwg::from_bytes(&fs::read(std::env::var("CRAB_KWG")?)?).map_err(|e| anyhow!(e))?;
        let engine = Crab::start(Path::new(&std::env::var("CRAB_KLV")?), false)?;
        let pair: Match = serde_json::from_slice(&fs::read(std::env::var("CRAB_ONE_TILE_PAIR")?)?)?;
        let mut positions = 0;
        for (leg, g) in pair.games.iter().enumerate() {
            let mut game = Referee::new(pair.seed);
            for (ply, t) in g.turns.iter().enumerate() {
                let obs = game.observation(if ply % 2 == 0 {
                    Seat::First
                } else {
                    Seat::Second
                });
                assert_eq!(t.bag_count, obs.bag_size);
                if obs.bag_size == 0 {
                    break;
                }
                if obs.bag_size == 1 {
                    let mut fork = game.clone();
                    let start = Instant::now();
                    let row =
                        engine.choose(&kwg, &obs, "mc", start + Duration::from_millis(100), 42);
                    eprintln!(
                        "seed {} leg {leg} ply {ply} {:?}: {row}",
                        pair.seed,
                        start.elapsed()
                    );
                    let worlds = obs.unseen.iter().filter(|&&n| n != 0).count();
                    assert!(row.contains(&format!("one-tile=approx worlds={worlds} mass=8")));
                    let (a, s) = action(&row, &obs.public.board, false)?;
                    assert_eq!(fork.play(a, |w| kwg.contains_word(w)), Ok(s));
                    positions += 1;
                }
                let (a, s) = action(t.row.as_deref().unwrap(), &obs.public.board, false)?;
                assert_eq!(game.play(a, |w| kwg.contains_word(w)), Ok(s));
            }
        }
        assert!(positions > 0);
        Ok(())
    }

    #[test]
    #[ignore = "set CRAB_KWG and CRAB_KLV to the local NWL23 files"]
    fn recorded_endgames() -> Result<()> {
        let kwg =
            Kwg::from_bytes(&fs::read(std::env::var("CRAB_KWG")?)?).map_err(|e| anyhow!(e))?;
        let player = Crab::start(Path::new(&std::env::var("CRAB_KLV")?), false)?;
        let transcript: Match = serde_json::from_str(include_str!("../fixtures/search42.json"))?;
        let mut referee = Referee::new(transcript.seed);
        for (ply, t) in transcript.games[0].turns.iter().enumerate() {
            let seat = if ply % 2 == 0 {
                Seat::First
            } else {
                Seat::Second
            };
            let obs = referee.observation(seat);
            if ply >= 24 {
                let view = View::of(&obs);
                let expected = if ply == 24 { 25 } else { -15 }; // MAGPIE depth 16, final-spread S column.
                let start = Instant::now();
                let search = endgame::solve(&kwg, &view, start + Duration::from_secs(2));
                eprintln!("ply {ply}: {:?} {search:?}", start.elapsed());
                assert!(search.solved);
                assert_eq!(search.spread, expected);
                let proof = endgame::solve_match(&kwg, &view, Instant::now() + Duration::from_secs(2));
                assert_eq!(proof.outcome, Some(expected.cmp(&0)));
                let mut played = referee.clone();
                assert_eq!(played.play(proof.best.0.try_into().unwrap(), |w| kwg.contains_word(w)), Ok(proof.best.1));
                let next = played.observation(if ply % 2 == 0 { Seat::Second } else { Seat::First });
                let played_value = if next.public.terminal {
                    next.public.scores[ply % 2] - next.public.scores[1 - ply % 2]
                } else {
                    let child = endgame::solve(&kwg, &View::of(&next), Instant::now() + Duration::from_secs(2));
                    assert!(child.solved);
                    -child.spread
                };
                assert_eq!(played_value.cmp(&0), expected.cmp(&0));
                let mut fork = referee.clone();
                for &(a, s) in &search.pv {
                    assert_eq!(
                        fork.play(a.try_into().unwrap(), |w| kwg.contains_word(w)),
                        Ok(s)
                    );
                }
                let result = fork.observation(Seat::First).public;
                assert!(result.terminal);
                assert_eq!(
                    result.scores[ply % 2] - result.scores[1 - ply % 2],
                    expected
                );
                let row = player.choose(
                    &kwg,
                    &obs,
                    "end",
                    Instant::now() + Duration::from_secs(2),
                    0,
                );
                assert!(row.contains("endgame=solved"));
                let (chosen, raw) = action(&row, &obs.public.board, false)?;
                assert_eq!(
                    (chosen, raw),
                    (search.pv[0].0.try_into().unwrap(), search.pv[0].1)
                );
                let expired = player.choose(&kwg, &obs, "end", Instant::now(), 0);
                assert!(expired.starts_with("(Pass) 0 [endgame=timeout"));
            }
            let (mv, points) = action(t.row.as_deref().unwrap(), &obs.public.board, false)?;
            assert_eq!(referee.play(mv, |w| kwg.contains_word(w)), Ok(points));
        }
        // Foundation seed 1044, second leg. MAGPIE's finished depth-16
        // line starts with pass and reports V=-16, S=-152 at ply 26.
        let mut game = Referee::new(1044);
        for (ply, row) in [
            "8G HELIAC",
            "9F VOMIT",
            "10G YE",
            "K7 H(A)O",
            "J6 WA(IT)ER",
            "12H JOSTlED",
            "H12 (J)INN",
            "5H PEAVY",
            "L1 TUNN(Y)",
            "3I KRO(N)E",
            "11B RUGOLA",
            "G13 QI",
            "N10 FI(D)GED",
            "1H BESE(T)TEr",
            "M10 OL(E)A",
            "F14 WO",
            "A7 NUBIA",
            "O14 MO",
            "O5 SEALIFT",
            "N4 DITZ",
            "C8 SPR(U)CE",
            "D13 NU",
            "N1 (E)R",
            "12E XI",
            "E10 D(OX)",
            "14F (WIN)G",
        ]
        .iter()
        .enumerate()
        {
            let board = &game.observation(Seat::First).public.board;
            let (mv, _) = action(&format!("{row} 0"), board, false)?;
            game.play(mv, |w| kwg.contains_word(w))
                .map_err(|e| anyhow!("ply {ply}: {e}"))?;
        }
        let view = View::of(&game.observation(Seat::First));
        let start = Instant::now();
        let result = endgame::solve(&kwg, &view, start + Duration::from_secs(2));
        eprintln!("seed 1044 ply 26: {:?} {result:?}", start.elapsed());
        assert!(result.solved);
        assert_eq!(result.spread, -152);
        for &(a, s) in &result.pv {
            assert_eq!(
                game.play(a.try_into().unwrap(), |w| kwg.contains_word(w)),
                Ok(s)
            );
        }
        let terminal = game.observation(Seat::First).public;
        assert!(terminal.terminal);
        assert_eq!(terminal.scores[0] - terminal.scores[1], -152);

        // Neither single-tile rack can open. The sixth scoreless turn
        // deducts both racks (blank=0 and Q=10). Adding an existing blank
        // A instead lets First play out with a zero-point two-letter word.
        let mut view = View {
            last: None,
            board: [0; 225],
            rack: [0; 27],
            unseen: [0; 27],
            opponent_rack_size: 1,
            scores: [0, 0],
            scoreless: 5,
        };
        view.rack[26] = 1;
        view.unseen[16] = 1;
        for (center, spread) in [(0, 10), (129, 20)] {
            view.board[112] = center;
            let result = endgame::solve(&kwg, &view, Instant::now() + Duration::from_secs(1));
            assert!(result.solved);
            assert_eq!(
                (result.spread, result.pv.len(), result.pv[0].1),
                (spread, 1, 0)
            );
        }
        Ok(())
    }
}

fn load_q50k(checkpoint: &Path) -> Result<net2::Net> {
    let bytes = fs::read(checkpoint)?;
    anyhow::ensure!(super::hash(&bytes) == "172465f36b0b2cbd644995984268a9c5e4c7c0642d9ed2d896fbbc69e8028c4e", "expected frozen q50k root checkpoint");
    net2::Net::from_bytes(&bytes).map_err(anyhow::Error::msg)
}

/// Equity first for the live deadline fallback; include every row in the top K
/// by `admit`. Priors are `logits`.
pub(super) fn q50k_field(lex: &Kwg, klv: &Klv, net: &net2::Net, view: &View, bag: usize, k: usize) -> (Vec<Candidate>,usize) {
    let moves=crab_core::movegen::generate(lex,&view.board,&[view.rack],bag);
    let private=net2::private_features(&view.rack,&view.unseen,bag,view.opponent_rack_size,view.scores,view.scoreless,true);
    let logits:Vec<_>=net2::Reference::new(net,&view.board,&moves).logits(&moves,&view.rack,&private,0).into_iter().map(|(_,v)|v).collect();
    (shortlist(klv,&view.rack,&moves,&logits,&logits,k),moves.len())
}

pub(super) fn shortlist(
    klv: &Klv,
    rack: &crab_core::Rack,
    moves: &[crab_core::movegen::PackedMove],
    logits: &[f32],
    admit: &[f32],
    k: usize,
) -> Vec<Candidate> {
    let equity = root_equity(klv, rack, moves);
    shortlist_by_equity(moves, &equity, logits, admit, k)
}

/// The hybrid's share of its game clock at bags 2 and above. The schedule is
/// written for a 60-second clock and scaled to `initial`, the clock the player
/// started with; at 60 seconds the scaling is exact. It keeps 8 seconds in 60
/// for bags 0 and 1, so it runs dry just above that. Below 10 seconds in 60 a
/// turn gets at least the arena's ordinary share, as crab-deep-v2 does.
#[cfg(any(feature="spatial", test))]
fn hybrid_grant(remaining: Duration, initial: Duration, bag: usize) -> Duration {
    // `ms` of a 60-second clock, on this one.
    let part = |ms: u32| initial * ms / 60_000;
    // Game allowances in seconds from early to late: 19, 10, 10, 13, 8.
    let available = remaining.saturating_sub(part(8_000));
    let share = |lower: usize, stride: usize, reserve: u32, cap: u32| {
        let visits = 1 + (bag - lower) / stride;
        (remaining.saturating_sub(part(reserve)) / visits as u32)
            .max(part(1_500)).min(part(cap)).min(available / 3)
    };
    let grant = match bag {
        31.. => share(31, 8, 41_000, 3_750),
        15..=30 => share(15, 8, 31_000, 6_000),
        8..=14 => share(8, 7, 21_000, 10_000),
        _ => (available * 4 / 5).min(part(13_000)),
    };
    if remaining >= part(10_000) {
        return grant;
    }
    grant.max(remaining * 3 / (4 * (bag.div_ceil(9) as u32 + 4)))
}

/// The spatial-leaf challenger's own share of its game clock at bags 2 and
/// above. It keeps five seconds for bags 0-1 and splits the rest over its
/// estimated turns left: about one per eight tiles above bag seven plus one
/// at bags 8-14, and one per three tiles at bags 2-7. No turn takes more than a
/// third of what is left. Replayed over 128 recorded
/// 60-second games, this spends about 52 of 60 seconds against 37 under the
/// arena's shared grant.
#[cfg(feature="spatial")]
fn challenger_grant(remaining: Duration, bag: usize) -> Duration {
    const FINAL: Duration = Duration::from_secs(5);
    let turns = if bag >= 8 { (bag - 7).div_ceil(8) + 1 } else { bag.div_ceil(3) };
    (remaining.saturating_sub(FINAL) / turns as u32).max(Duration::from_millis(300)).min(remaining / 3)
}
