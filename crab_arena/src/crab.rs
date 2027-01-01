//! Crab's baseline player as an in-process arena engine. It receives only the
//! acting seat's observation and answers in the row format `action` parses.
use anyhow::{Result, anyhow};
use crab_arena::root_field::{root_equity,shortlist_by_equity};
use crab_core::{
    Observation,
    klv::Klv,
    movegen::{Action, Kwg},
    player::{Candidate, Choice, Config, FixedObjective, View, choose, clock::Deadline, late_mid, pre_endgame, published, search_shortlist, static_choice, unsearched_move},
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

/// What a turn's search made of its move and of the next best, in match
/// points, for whoever checks afterwards how sure it was.
pub fn verdict(choice: &Choice, gap_se: f64) -> String {
    let mut row = String::new();
    if let Some(first) = choice.candidates.first() {
        row = format!(" value={:.5}", first.mean);
    }
    if let Some(second) = choice.candidates.get(1) {
        row.push_str(&format!(" second={:.5} gap-se={gap_se:.5}", second.mean));
    }
    row
}

fn render_cuts(trace: crab_core::player::cutoff::RaceTrace) -> String {
    use crab_core::player::cutoff::StopReason;
    use std::fmt::Write;
    let reason = match trace.stop {
        StopReason::Deadline => "deadline",
        StopReason::RoundLimit => "round-limit",
        StopReason::OnlyCandidate => "only-candidate",
        StopReason::Separated => "separation",
        StopReason::Settled => "settled",
        StopReason::HandedOver => "finalists",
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
    // The last moves of the turn, best first: value, what six-ply worlds
    // said, gap and its error, deeper worlds.
    for (i, f) in trace.finalists.iter().enumerate() {
        row.push_str(if i == 0 { " finalists=" } else { "," });
        write!(row, "{:.4}/{:.4}/{:.4}/{:.4}/{}", f.value, f.before, f.gap, f.se, f.worlds).unwrap();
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
    /// After an empty-bag proof, spend what is left on the exact spread.
    pub(super) certified_late: bool,
    /// `crab-deep-v2`: v2 owns the empty-bag turns on one table kept for the
    /// game, cleared when a new game is seen (fewer tiles on the board than at
    /// the previous empty-bag turn).
    pub(super) v2_primary: Option<V2State>,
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
    /// Whether the last turn's search read its root with the rack model.
    belief_used: std::sync::Mutex<Option<bool>>,
    /// Why the last turn's search was crab-deep-v2's and not the net's.
    handed_over: std::sync::Mutex<Option<&'static str>>,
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

/// The leaves "path" of a word list that has no table of its own: the general
/// values built into Crab, never a file.
pub const GENERAL_LEAVES: &str = "crab-general-leaves";

fn leaves_at(path: &Path) -> Result<Klv> {
    if path == Path::new(GENERAL_LEAVES) {
        return Ok(crab_core::leaves::fallback());
    }
    Klv::from_bytes(&fs::read(path)?).map_err(|e| anyhow!(e))
}

impl Crab {
    pub fn start(leaves: &Path, belief: bool) -> Result<Self> {
        Ok(Self {
            belief_used: Default::default(),
            handed_over: Default::default(),
            cpu_fallback: false,
            outlives_gpu: false,
            model_sha256: None,
            #[cfg(feature="spatial")]
            spatial_leaf: None,
            #[cfg(feature = "spatial")]
            rack_prior: None,
            #[cfg(feature = "joint-cutoff")]
            joint: None,
            klv: leaves_at(leaves)?,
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
            certified_late: false,
            v2_primary: None,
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
    /// The neural hybrid's accumulating analysis: see `spatial_leaf::Actor::analyze`.
    #[cfg(feature="spatial")]
    #[allow(clippy::too_many_arguments)]
    pub fn spatial_analysis(&self, lexicon: &Kwg, view: &View, public: &Public, opening: &crab_core::player::analysis::Report,
        ask: (usize, u64, Instant, &[Action]), beside: Option<crab_core::player::cutoff::greedy::anytime::Beside>,
        deals: &crab_core::player::cutoff::greedy::anytime::Deals, limits: &crab_core::player::analysis::Limits, report: &mut dyn FnMut(&crab_core::player::analysis::Report))
        -> Result<crab_core::player::analysis::Report> {
        let mut actor = self.spatial_leaf.as_ref().ok_or_else(|| anyhow!("x-crab-internal not a neural player"))?.lock().expect("spatial leaf actor");
        actor.analyze(lexicon, &self.klv, view, public, opening, ask, beside, deals, limits, self.deep.as_ref().expect("deep workers"), report)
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
        deadline: impl Into<Deadline>,
        seed: u64,
    ) -> String {
        self.turn(lexicon, observation, mode, deadline.into(), seed)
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
        deadline: Deadline,
    ) -> Option<Result<(Choice, String)>> {
        #[cfg(test)]
        {
            let mock = *MOCK_SEARCH.lock().unwrap_or_else(|p| p.into_inner());
            if observation.bag_size >= 8 && let Some(mock) = mock {
                return Some(mock(deadline.target).map(|(choice, trace, _)| (choice, trace)));
            }
        }
        #[cfg(feature="spatial")]
        {
            let mut actor = self.spatial_leaf.as_ref()?.lock().expect("spatial leaf actor");
            if !actor.searches_bag(observation.bag_size) {
                return None;
            }
            let time = self.replay_worlds.is_none().then(|| deadline.target.saturating_duration_since(Instant::now()));
            let handed = actor.hands_over(observation.bag_size, time);
            *self.handed_over.lock().expect("handed over") = handed;
            if handed.is_some() {
                return None;
            }
            actor.set_playing_depth(observation.bag_size);
            actor.rack_model = self.rack_belief;
            let searched = actor.turn(
                lexicon,&self.klv,view,observation.public,seed,deadline,
                self.replay_worlds.unwrap_or(u64::MAX),self.deep.as_ref().expect("deep workers"),
            );
            if searched.is_ok() {
                *self.belief_used.lock().expect("belief used") = Some(actor.belief_used);
            }
            Some(searched)
        }
        #[cfg(not(feature="spatial"))]
        {
            let _ = (lexicon, observation, view, seed, deadline);
            None
        }
    }

    fn turn(
        &self,
        lexicon: &Kwg,
        observation: &Observation<'_, Public, Vec<Draw>>,
        mode: &str,
        deadline: Deadline,
        seed: u64,
    ) -> String {
        #[cfg(feature = "search-profile")]
        let _profile = self.spatial_leaf.as_ref().filter(|_| !gpu_failed()).and_then(|actor| {
            if !actor.lock().expect("spatial leaf actor").is_hybrid() { return None }
            super::search_speed::profile::Live::start(self.deep.as_ref()?, observation.bag_size, seed)
        });
        let view = View::of(observation);
        *self.belief_used.lock().expect("belief used") = Some(false);
        if mode != "static" && !gpu_failed() {
            let search = || self.neural_turn(lexicon, observation, &view, seed, deadline);
            let searched = if self.outlives_gpu {
                std::panic::catch_unwind(std::panic::AssertUnwindSafe(search))
                    .unwrap_or_else(|p| Some(Err(anyhow!("{}", super::cli::panic_text(&*p)))))
            } else {
                search()
            };
            match searched {
                Some(Ok((choice, trace))) => return render_row(choice.action, choice.score, &trace),
                // Without the GPU this is crab-deep-v2, which takes the time
                // that is left. As in an analysis the net's leader stays
                // until that one's has worlds enough: as many as the CPU gave
                // it in the opening, if the net never got to it. What the
                // analysis found while the player loaded are the CPU's worlds too.
                Some(Err(e)) if self.outlives_gpu => {
                    retire_gpu(&e);
                    published::hold(|l| match l.source {
                        "screen" => l.samples,
                        "analysis" => l.samples.min(super::cli::hybrid::TAKES_OVER_AT),
                        _ => super::cli::hybrid::TAKES_OVER_AT,
                    });
                    let row = self.turn(lexicon, observation, mode, deadline, seed);
                    // One of the analysis is the turn's to name (`cli::Search`).
                    return published::held().filter(|l| l.source != "analysis").map_or(row, |l| render_row(l.action, l.score, &format!(
                        "the leader from before the GPU failed: source={} rounds={} samples={} value={:.4}", l.source, l.rounds, l.samples, l.mean,
                    )));
                }
                Some(Err(e)) => panic!("spatial leaf search: {e:?}"),
                None => {}
            }
        }
        // An empty-bag proof and the pre-endgame end when their question is
        // settled, so they may run to `hard`. Every other search ends at `target`.
        let turn = deadline;
        let deadline = turn.target;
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
        // What a late middle game too short for its own search leaves behind.
        let mut late_start = LateStart::default();
        let (action, score, trace) = if mode != "static" && observation.bag_size == 0 && let Some(state) = &self.v2_primary {
            v2_late(state, lexicon, &view, turn, self.threads)
        } else if mode != "static" && pre_endgame::BAGS.contains(&observation.bag_size) {
            self.pre_endgame(lexicon, &view, turn)
        } else if mode != "static" && observation.bag_size == 0 && self.expected_match {
            // At sub-100 ms clocks, a shallow fallback can cost an entire match point.
            // Preserve the single-worker iteration when there is little time to split the root.
            let workers = if turn.hard.saturating_duration_since(Instant::now()) < Duration::from_millis(100) { 1 } else { self.threads };
            let end = crab_core::player::endgame::solve_match_parallel(lexicon, &view, turn.hard, workers);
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
        } else if mode != "static" && self.refill_search && (5..=14).contains(&observation.bag_size) {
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
        } else if mode != "static" && self.depletion_tree && (5..=7).contains(&observation.bag_size) {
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
        } else if mode != "static" && self.replay_worlds.is_none() && self.v2_primary.is_some() && !self.drain_proof
            && late_mid::PLAYED.contains(&observation.bag_size)
            && let Some(row) = late_middle(lexicon, &self.klv, &view, self.rack_belief, turn, self.threads, seed, &mut late_start)
        {
            *self.belief_used.lock().expect("belief used") = Some(late_start.read);
            row
        } else {
            let peg = mode != "static" && self.replay_worlds.is_none() && (5..=7).contains(&observation.bag_size);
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
                let judged = verdict(&choice, trace.gap_se);
                race_trace = render_cuts(trace);
                if observation.bag_size >= 8 {
                    race_trace.push_str(&judged);
                }
                if let Some(why) = self.handed_over.lock().expect("handed over").take() {
                    race_trace.push_str(&format!(" handed-over={why}"));
                }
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
                let racks = late_start.racks.take().unwrap_or_else(|| late_racks(lexicon, &self.klv, &view, self.rack_belief, turn_deadline, threads));
                let d = crab_core::player::depletion::refine_replies(lexicon, &self.klv, &view, &racks, choice, seed, turn_deadline, threads, finalists, self.search_peg_replies);
                let pair_proved = d.bounds[0] > 0. || d.bounds[1] <= 0.;
                let trace = format!("candidates={field_size} candidate-worlds={branches} draws={} peg-pairs={} complete={} pair-proved={pair_proved} bounds={:?} empty-solves={}/{} shallow={} switched={} finalists={} selected-rank={} total-pairs={} deepened={} pruned={} reply-proofs={}/{} rival-delta={:.4} shallow-ms={:.2} refine-ms={:.2}",
                    racks.label(), d.worlds, d.completed, d.bounds, d.proofs, d.solves, d.screened, d.switched,
                    d.finalists, d.selected_rank + 1, d.total_pairs, d.deepened, d.pruned, d.reply_proofs, d.reply_solves, d.estimated_delta,
                    (refine_start - now).as_secs_f64() * 1000., refine_start.elapsed().as_secs_f64() * 1000.);
                return render_row(d.action, d.score, &(trace + &race_trace + &late_start.trace));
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
        render_row(action, score, &(trace + &late_start.trace))
    }
}

impl Crab {
    /// One to four tiles in the bag. A turn too short to look at every move
    /// still plays its best static placement. With replay worlds the work is
    /// fixed instead: the passes that price every move, whatever the clock.
    fn pre_endgame(&self, lexicon: &Kwg, view: &View, turn: Deadline) -> (Action, i32, String) {
        // The workers' last steps and their joining.
        const RESERVE: Duration = Duration::from_millis(20);
        const FIXED: usize = 10;
        let start = Instant::now();
        let less = |end: Instant| {
            let left = end.saturating_duration_since(start);
            start + left.saturating_sub(RESERVE.min(left / 8))
        };
        let deadline = Deadline { start: turn.start, target: less(turn.target), hard: less(turn.hard) };
        let fixed = self.replay_worlds.is_some();
        if !fixed && start >= turn.hard {
            let (action, score) = unsearched_move(lexicon, &self.klv, view);
            return (action, score, "search=pre-endgame passes=0 fallback=expired".into());
        }
        let until = if fixed { start + Duration::from_secs(3600) } else { deadline.hard };
        let racks = late_racks(lexicon, &self.klv, view, self.rack_belief, until, self.threads);
        *self.belief_used.lock().expect("belief used") = Some(!racks.is_uniform());
        let settings = pre_endgame::Settings {
            threads: self.threads,
            deadline: (!fixed).then_some(deadline),
            passes: fixed.then_some(FIXED),
            racks: Some(&racks),
            ..Default::default()
        };
        let r = pre_endgame::solve(lexicon, &self.klv, view, &settings, |_| {});
        let best = r.best();
        (best.action, best.score, format!(
            "search=pre-endgame win={:.4} bounds=[{:.4},{:.4}] spread={:.1} proved={} finished={} passes={} level={} priced={:.3} legal={} draws={} playouts={} solves={} nodes={} us={}",
            best.win, best.bounds[0], best.bounds[1], best.spread, r.proved, r.finished, r.passes, best.level, best.priced,
            r.lines.len(), racks.label(), r.playouts, r.solves, r.nodes, start.elapsed().as_micros()))
    }
}

pub(super) fn control_summary(d: &crab_core::player::midgame::ControlDiagnostics) -> serde_json::Value {
    let estimate = |e: Option<crab_core::player::midgame::Estimate>| e.map(|x|
        serde_json::json!({"n":x.worlds, "mean":x.mean, "se":x.standard_error}));
    serde_json::json!({"terminal_minus_d6":estimate(d.residual),
                       "paired_residual":estimate(d.paired_residual),"gap_covariance":d.gap_covariance})
}

pub(super) type V2State = (crab_core::player::endgame::v2::Table, std::sync::atomic::AtomicUsize);

/// The weight of each rack the opponent can hold at bags 1 to 7, in at most
/// a tenth of the time left. Bounds and proofs under it are about that
/// belief: a trace names it (`draws=`).
pub(super) fn late_racks(
    lexicon: &Kwg, klv: &crab_core::klv::Klv, view: &crab_core::player::View, belief: crab_core::belief::RackBelief,
    deadline: Instant, threads: usize,
) -> crab_core::belief::late::RackWeights {
    let now = Instant::now();
    let until = now + deadline.saturating_duration_since(now) / 10;
    crab_core::belief::late::RackWeights::of(lexicon, klv, view, belief, None, until, threads)
}

#[derive(Default)]
struct LateStart {
    racks: Option<crab_core::belief::late::RackWeights>,
    /// Its racks were read from the opponent's last move.
    read: bool,
    trace: String,
}

/// A `crab-deep-v2` turn at [`late_mid::PLAYED`]: every world played to the
/// end of the game. None where the turn is too short for the play-outs that takes: the
/// race, or the screen and refinement, have the rest of it.
#[allow(clippy::too_many_arguments)]
fn late_middle(
    lexicon: &Kwg, klv: &crab_core::klv::Klv, view: &crab_core::player::View, belief: crab_core::belief::RackBelief,
    turn: Deadline, threads: usize, seed: u64, start: &mut LateStart,
) -> Option<(Action, i32, String)> {
    let bag = view.unseen.iter().map(|&n| usize::from(n)).sum::<usize>() - view.opponent_rack_size;
    if !late_mid::has_time(bag, threads, &turn) {
        return None;
    }
    let racks = late_racks(lexicon, klv, view, belief, turn.target, threads);
    start.read = !racks.is_uniform();
    let answered = crab_core::player::published::answered_flag();
    let r = late_mid::solve(lexicon, klv, view, &late_mid::Settings {
        threads, deadline: Some(turn), stop: answered.as_deref(), least: Some(late_mid::enough(bag)), racks: Some(&racks), seed, ..Default::default()
    }, |_| {});
    if r.short {
        start.trace = format!(" late-mid-playouts={} late-mid-ms={:.1}", r.playouts, r.elapsed.as_secs_f64() * 1000.);
        start.racks = Some(racks);
        return None;
    }
    let (best, rival) = (r.best(), r.lines.get(1));
    Some((best.action, best.score, format!(
        "late-mid draws={} win={:.4} se={:.4} rival-gap={:.4} rival-se={:.4} open={:.5} racks={:?} moves={} passes={} finished={} playouts={} replies={} empty-solves={} nodes={} ms={:.1}",
        racks.label(), best.win, best.se, rival.map_or(1., |l| l.gap), rival.map_or(0., |l| l.gap_se), r.doubt, best.cells, r.lines.len(),
        r.passes, r.finished, r.playouts, r.replies, r.solves, r.nodes, r.elapsed.as_secs_f64() * 1000.)))
}

/// A `crab-deep-v2` turn at an empty bag. The table is cleared, on the turn
/// clock, at the first late turn of a new game.
pub(super) fn v2_late((table, tiles): &V2State, lexicon: &Kwg, view: &View, deadline: Deadline, threads: usize) -> (Action, i32, String) {
    let start = Instant::now();
    let on_board = view.board.iter().filter(|&&t| t != 0).count();
    let previous = tiles.swap(on_board, std::sync::atomic::Ordering::Relaxed);
    let cleared = on_board < previous;
    if cleared {
        table.clear();
    }
    let clear = format!("table-cleared={cleared} clear-us={} ", start.elapsed().as_micros());
    let (action, score, trace) = v2_empty(table, lexicon, view, deadline, threads);
    (action, score, clear + &trace)
}

/// Empty bag for `crab-deep-v2`. v2 certifies win, draw or loss by the hard
/// limit less a reserve. What is left before the target goes to the exact final
/// spread, which cannot change the result.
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
    deadline: Deadline,
    threads: usize,
) -> (Action, i32, String) {
    use crab_core::player::endgame::v2;
    // The certified player's follow-up overran its own deadline by up to
    // 25.3 ms on the 60-second series; the same reserve applies here.
    const RESERVE: Duration = Duration::from_millis(100);
    const FLOOR: Duration = Duration::from_millis(20);
    let start = Instant::now();
    let less_reserve = |end: Instant| {
        let left = end.saturating_duration_since(start);
        start + left.saturating_sub(RESERVE.min(left / 4))
    };
    let threads = if deadline.hard.saturating_duration_since(start) < Duration::from_millis(100) { 1 } else { threads };
    let w = v2::solve_wdl_threads_in(table, lexicon, view, less_reserve(deadline.hard), u64::MAX, threads);
    let wdl_us = start.elapsed().as_micros();
    let head = format!("v2-empty candidates={} wdl={:?} depth={} nodes={} wdl-us={wdl_us} wdl-lag-us={:?}", w.root_candidates, w.wdl, w.depth, w.nodes, w.lag_us);
    let Some(proved) = w.wdl else {
        return (w.best.0, w.best.1, head + " spread=unproved");
    };
    let until = less_reserve(deadline.target);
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
                let peg = (5..=7).contains(&obs.bag_size);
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

