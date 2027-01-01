use super::{Candidate, Prepared, Rng, State, View, best};
use crate::movegen::words::Replies;
use rollout::{Rollouts, Steer};

pub(super) fn next_deal<'a>(rng: &mut Rng, tiles: &'a mut [u8], held: usize) -> (crate::Rack, &'a [u8], u64) {
    crate::profile_scope!(Draw);
    rng.shuffle(tiles);
    let (letters, bag) = tiles.split_at(held);
    let mut rack = [0; 27];
    for &letter in letters {
        rack[usize::from(letter)] += 1;
    }
    (rack, bag, rng.next())
}

/// The hidden rack and first seven bag draws in the native race's deal order.
/// A variance control may inspect these simulated tiles. A playing policy
/// still observes only its own rack and the public board.
pub fn common_openings(
    v: &View,
    seed: u64,
) -> impl Iterator<Item = (crate::Rack, [Option<u8>; 7])> {
    let mut tiles: Vec<_> = v
        .unseen
        .iter()
        .enumerate()
        .flat_map(|(t, &n)| std::iter::repeat_n(t as u8, usize::from(n)))
        .collect();
    let mut rng = Rng::new(seed);
    let held = v.opponent_rack_size;
    std::iter::from_fn(move || {
        let (rack, bag, _) = next_deal(&mut rng, &mut tiles, held);
        let mut draws = bag.iter().rev().copied();
        Some((rack, std::array::from_fn(|_| draws.next())))
    })
}

pub fn common_racks(v: &View, seed: u64) -> impl Iterator<Item = crate::Rack> {
    common_openings(v, seed).map(|(rack, _)| rack)
}

/// Deals the race's common worlds: an opponent rack, the ordered bag and a
/// seed for the world's own draws. Known opponent tiles stay out of the
/// shuffled pool and join every dealt rack. Knowing them reads hidden state,
/// so only a label generator or an oracle measurement supplies any. With
/// none, the pool, the number dealt and the random stream are `next_deal`'s.
pub(super) struct Dealer {
    pub(super) rng: Rng,
    pool: Vec<u8>,
    held: usize,
    known: Option<crate::Rack>,
}

impl Dealer {
    fn root_world(
        &mut self, view: &View, belief: Option<&crate::belief::RootBelief>,
    ) -> (crate::Rack, super::DrawBag, u64) {
        if let Some(b) = belief {
            crate::profile_scope!(Draw);
            let rack = b.sample(&mut self.rng);
            let bag = super::draw_bag(&view.unseen, &rack, &mut self.rng);
            (rack, bag, self.rng.next())
        } else {
            let (rack, bag, seed) = self.next();
            (rack, super::DrawBag::new(bag), seed)
        }
    }

    /// `root_world` with the world's traced leave. Identical draws; an
    /// unweighted belief traces ratio zero.
    fn root_world_traced(
        &mut self, view: &View, belief: Option<&crate::belief::RootBelief>,
    ) -> ((crate::Rack, super::DrawBag, u64), crate::belief::snis::TracedLeave) {
        if let Some(b) = belief && b.weighted() {
            crate::profile_scope!(Draw);
            let t = b.sample_traced(&mut self.rng);
            let bag = super::draw_bag(&view.unseen, &t.rack, &mut self.rng);
            return ((t.rack, bag, self.rng.next()), t);
        }
        let world = self.root_world(view, belief);
        let t = crate::belief::snis::TracedLeave { rack: world.0, leave: [0; 27], log_ratio: 0., scored: false };
        (world, t)
    }

    pub(super) fn new(view: &View, seed: u64, known: Option<crate::Rack>) -> Self {
        let held = view.opponent_rack_size
            .checked_sub(known.map_or(0, |k| super::count(&k)))
            .expect("known opponent tiles exceed its rack");
        let mut pool = Vec::new();
        for (t, &n) in view.unseen.iter().enumerate() {
            let fixed = known.map_or(0, |k| k[t]);
            assert!(n >= fixed, "known opponent tiles are not unseen");
            pool.extend(std::iter::repeat_n(t as u8, (n - fixed) as usize));
        }
        Self { rng: Rng::new(seed), pool, held, known }
    }

    /// Tiles left in the bag once the opponent holds a full rack.
    pub(super) fn bag_size(&self) -> usize {
        self.pool.len() - self.held
    }

    pub(super) fn next(&mut self) -> (crate::Rack, &[u8], u64) {
        let (mut rack, bag, seed) = next_deal(&mut self.rng, &mut self.pool, self.held);
        if let Some(known) = self.known {
            for (n, fixed) in rack.iter_mut().zip(known) {
                *n += fixed;
            }
        }
        (rack, bag, seed)
    }
}

pub mod joint;
pub mod greedy;
pub mod top_two;
pub mod inject;
pub mod judges;
pub mod prior;
mod line;
mod refills;
mod rollout;
/// One common physical deal per round. A round contributes only when every
/// surviving candidate has a native settlement or a complete D3 prediction.
pub fn search_d3(
    kwg: &crate::movegen::Kwg,
    klv: &crate::klv::Klv,
    view: &View,
    candidates: Vec<Candidate>,
    seed: u64,
    until: std::time::Instant,
    max_rounds: u64,
    workers: &rayon::ThreadPool,
    score: impl Fn(&[joint::JointLeaf], std::time::Instant) -> Option<Vec<f32>>,
) -> super::Choice {
    search_d3_encoded(
        kwg,
        klv,
        view,
        candidates,
        seed,
        until,
        max_rounds,
        workers,
        64,
        Evaluation::Learned,
        |leaf, _| leaf,
        |rows, deadline, out| {
            let Some(values) = score(rows, deadline) else {
                return false;
            };
            out.extend(values);
            true
        },
    )
}

pub type PreparedMenu = std::sync::Arc<[Option<(crate::movegen::Action, i32, bool)>]>;

/// Nonblocking first-reply supplier. A miss uses the native sibling cache.
pub trait PrefetchedReplies: Sync {
    fn wave(&self, next_round: u64, survivors: u64);
    fn menu(&self, rack: &crate::Rack) -> Option<PreparedMenu>;
    fn consumed(&self, changed: bool);
}

/// Optional root match-point estimates for the four-world prior experiment.
pub enum Evaluation<'a> {
    Learned,
    /// Divide a fixed branch-leaf budget among successive halving stages.
    FixedHalving(u64),
    /// Common full-field scout followed by complete leader/challenger pairs.
    TopTwo(top_two::Options<'a>, &'a std::sync::OnceLock<top_two::Report>),
    /// Flat native control for a frozen reply policy on the same physical tape.
    ReplyMap(&'a crate::movegen::words::ReplyMap),
    SearchedAfterboards(PublicReplies<'a>),
    /// Correct a cheap estimate on a random quarter of common worlds.
    SampledResidual,
    /// Use the native objective and reuse identical ordered-bag continuations.
    /// Timed actors opt in explicitly. Fixed-work native search also shares them.
    CachedRefills,
    /// Producer experiment: paired separation and halving at 24, 48, ... deals.
    /// Two surviving leaders keep sampling until separated or the fixed cap.
    FixedPrunedNative,
    /// Each seat refills from its own end of the shuffled bag.
    SeatDraws,
    Kept(&'a super::searched_settlement::Deals<'a>),
    /// Offline six-ply calibration, scored on the sampled world.
    SixPlyState(&'a [f64; 20]),
    Native {
        root_mp: &'a [Option<f32>],
    },
    /// Add an estimated match-point correction to the matching native horizon
    /// when ranking. Keep each candidate's raw native mean and sample count.
    RootCorrection(&'a [f32]),
    /// Replace the first greedy reply on eligible afterboards. Candidate index
    /// identifies its immutable board cache across sampled responder racks.
    FirstReply(&'a (dyn Fn(usize, &Prepared<'_>, &crate::Rack, usize) -> (crate::movegen::Action, i32) + Sync)),
    Prefetched(&'a dyn PrefetchedReplies),
    /// At cuts, subtract the control's paired native-prefix sampling error.
    WorldControl(&'a WorldControl),
    /// A turn-local prediction may arrive while native common worlds are running.
    /// Only completed predictions participate in a halving cut or final choice.
    ConcurrentRoot(&'a RootEstimate),
}

/// Each simulated player selects from their own observation. The belief is
/// used once per common outer deal to allocate the original responder rack.
#[derive(Clone, Copy)]
pub struct PublicReplies<'a> {
    pub policy: super::midgame::ReplySearch,
    pub belief: Option<&'a crate::belief::Belief>,
}

type Prefixes = std::sync::Arc<Vec<Vec<f64>>>;

#[derive(Default)]
pub struct WorldControl {
    table: std::sync::RwLock<Option<Prefixes>>,
    pub halving_uses: std::sync::atomic::AtomicUsize,
    pub final_used: std::sync::atomic::AtomicBool,
}
impl WorldControl {
    /// One prefix-sum row per immutable root candidate. Entry zero is zero.
    pub fn publish(&self, prefixes: Vec<Vec<f64>>) {
        let n = prefixes.first().expect("control needs candidates").len();
        assert!(
            n > 1
                && prefixes
                    .iter()
                    .all(|p| p.len() == n && p[0] == 0. && p.iter().all(|v| v.is_finite()))
        );
        *self.table.write().unwrap() = Some(std::sync::Arc::new(prefixes));
    }
    fn snapshot(&self, samples: u64) -> Option<Prefixes> {
        self.table.try_read().ok()?.as_ref().filter(|table| {
            samples < (table[0].len() - 1) as u64
        }).cloned()
    }
}
fn world_adjustment(prefix: &[f64], rounds: u64) -> f64 {
    let n = rounds as usize;
    let m = prefix.len() - 1;
    if n == 0 || n >= m {
        0.
    } else {
        prefix[m] / m as f64 - prefix[n] / n as f64
    }
}

#[derive(Default)]
pub struct RootEstimate {
    pub points: std::sync::OnceLock<(std::time::Instant, Vec<f32>)>,
    pub halving_cuts: std::sync::atomic::AtomicUsize,
    pub final_read: std::sync::atomic::AtomicBool,
}

pub fn search_d3_encoded<T: Send>(
    kwg: &crate::movegen::Kwg,
    klv: &crate::klv::Klv,
    view: &View,
    candidates: Vec<Candidate>,
    seed: u64,
    until: std::time::Instant,
    max_rounds: u64,
    workers: &rayon::ThreadPool,
    batch_size: usize,
    evaluation: Evaluation<'_>,
    encode: impl Fn(joint::JointLeaf, &Prepared<'_>) -> T + Sync,
    score: impl FnMut(&[T], std::time::Instant, &mut Vec<f32>) -> bool,
) -> super::Choice {
    search_batched(
        kwg,
        klv,
        view,
        candidates,
        seed,
        until,
        max_rounds,
        workers,
        RolloutSchedule {
            batch_size,
            total_plies: 3,
            allocation: Allocation::Confidence,
        },
        evaluation,
        encode,
        score,
    )
}

/// Fixed-depth rollout allocation. Both schedules eliminate only in timed play.
/// Halving spends one share of the remaining time on each remaining stage, and
/// ranks by what static equity says of a move until its worlds outweigh that
/// ([`prior`]). The last two are never cut on the clock.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Allocation {
    Confidence,
    SuccessiveHalving,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StopReason {
    Deadline,
    RoundLimit,
    OnlyCandidate,
    Separated,
    /// More worlds would not pay: see [`prior::STAKE`]. Not in a turn that
    /// can play its last moves on.
    Settled,
    /// The last moves are played on: see [`super::finalists`].
    HandedOver,
}

pub struct Cut {
    pub halving: bool,
    pub rounds: u64,
    pub elapsed: std::time::Duration,
    /// Bit i is set while static shortlist entry i remains in the race.
    pub survivors: u128,
}

/// Native race of up to 128 moves, timed from before root admission.
pub struct RaceTrace {
    pub stop: StopReason,
    pub elapsed: std::time::Duration,
    pub cuts: Vec<Cut>,
    /// World weighting under a live SNIS belief.
    pub snis: Option<crate::belief::snis::Report>,
    /// The standard error of the leader's gap to the runner-up.
    pub gap_se: f64,
    /// The moves played on at the end of the turn, best first.
    pub finalists: Vec<super::finalists::Finalist>,
    start: std::time::Instant,
    /// Set where the turn may end with [`super::finalists`].
    turn: Option<super::finalists::Turn>,
    /// `go peg`'s stop: no wave starts once it is set. None in play.
    cancel: Option<std::sync::Arc<std::sync::atomic::AtomicBool>>,
}

impl RaceTrace {
    fn cut(&mut self, halving: bool, rounds: u64, active: &[bool]) {
        debug_assert!(active.len() <= 128, "a cut has a bit for each of 128 moves");
        let survivors = active.iter().enumerate().fold(0, |bits, (i, &on)| bits | (u128::from(on) << i));
        self.cuts.push(Cut { halving, rounds, elapsed: self.start.elapsed(), survivors });
    }
}

/// Row capacity and total horizon for one batched search. The first ply
/// is the supplied root move. All surviving siblings use the same horizon.
#[derive(Clone, Copy)]
pub struct RolloutSchedule {
    pub batch_size: usize,
    pub total_plies: usize,
    pub allocation: Allocation,
}

/// Each completed world includes every active action. Encoders receive the
/// pre-refill kept rack for both players.
pub fn search_batched<T: Send>(
    kwg: &crate::movegen::Kwg,
    klv: &crate::klv::Klv,
    view: &View,
    candidates: Vec<Candidate>,
    seed: u64,
    until: std::time::Instant,
    max_rounds: u64,
    workers: &rayon::ThreadPool,
    schedule: RolloutSchedule,
    evaluation: Evaluation<'_>,
    encode: impl Fn(joint::JointLeaf, &Prepared<'_>) -> T + Sync,
    mut score: impl FnMut(&[T], std::time::Instant, &mut Vec<f32>) -> bool,
) -> super::Choice {
    search_batched_waves(
        kwg, klv, view, candidates, seed, until, max_rounds, workers, schedule,
        evaluation, encode, |rows, deadline, out, _| score(rows, deadline, out),
    )
}

/// The scorer also receives the number of completed common worlds when the
/// current CPU generation wave started. All batches in that wave share the ID.
pub fn search_batched_waves<T: Send>(
    kwg: &crate::movegen::Kwg,
    klv: &crate::klv::Klv,
    view: &View,
    candidates: Vec<Candidate>,
    seed: u64,
    until: std::time::Instant,
    max_rounds: u64,
    workers: &rayon::ThreadPool,
    schedule: RolloutSchedule,
    evaluation: Evaluation<'_>,
    encode: impl Fn(joint::JointLeaf, &Prepared<'_>) -> T + Sync,
    score: impl FnMut(&[T], std::time::Instant, &mut Vec<f32>, u64) -> bool,
) -> super::Choice {
    search_batched_timed(kwg, klv, view, candidates, seed, until, max_rounds,
        workers, schedule, evaluation, None, encode, score)
}

/// Cumulative batch wall times. The CPU generation and scoring lanes overlap.
#[derive(Default)]
pub struct PipelineTiming {
    pub late_ply_us: [std::sync::atomic::AtomicU64; 5],
    pub late_cutoff_us: std::sync::atomic::AtomicU64,
    pub late_scorer_us: std::sync::atomic::AtomicU64,
    pub late_attempts: std::sync::atomic::AtomicU64,
    pub late_nodes: std::sync::atomic::AtomicU64,
    pub late_proofs: std::sync::atomic::AtomicU64,
    pub generation_us: std::sync::atomic::AtomicU64,
    pub executed_native_branches: std::sync::atomic::AtomicU64,
    /// Coordinator time waiting for the next block of CPU rollouts.
    pub producer_wait_us: std::sync::atomic::AtomicU64,
    pub submit_us: std::sync::atomic::AtomicU64,
    pub sender_wait_us: std::sync::atomic::AtomicU64,
    pub receiver_wait_us: std::sync::atomic::AtomicU64,
    /// Only branches in fully committed learned-search waves count here.
    pub committed_neural: std::sync::atomic::AtomicU64,
    pub committed_terminal: std::sync::atomic::AtomicU64,
    pub submitted_neural: std::sync::atomic::AtomicU64,
    pub submitted_batches: std::sync::atomic::AtomicU64,
    pub committed_empty_proof: std::sync::atomic::AtomicU64,
    pub committed_empty_native: std::sync::atomic::AtomicU64,
    /// Consecutive common deals in the final stage that required no device rows.
    pub trailing_free_worlds: std::sync::atomic::AtomicU64,
    pub free_world_limit: std::sync::atomic::AtomicU64,
    /// The bits of the standard error of the leader's gap to the runner-up.
    pub gap_se: std::sync::atomic::AtomicU64,
    /// Branches that reached a selective-extension cutoff, and those extended.
    pub extension_eligible: std::sync::atomic::AtomicU64,
    pub extension_taken: std::sync::atomic::AtomicU64,
    /// Searched lines by plies played at their cutoff, counting the root move,
    /// in steps of two: index n holds lines of 2n and 2n + 1 plies, the last
    /// index 16 plies or more.
    pub line_plies: [std::sync::atomic::AtomicU64; 9],
}

fn timed_batch_op<T>(counter: Option<&std::sync::atomic::AtomicU64>, action: impl FnOnce() -> T) -> T {
    let Some(counter) = counter else { return action() };
    let start = std::time::Instant::now();
    let result = action();
    counter.fetch_add(start.elapsed().as_micros() as u64, std::sync::atomic::Ordering::Relaxed);
    result
}

pub fn search_batched_timed<T: Send>(
    kwg: &crate::movegen::Kwg,
    klv: &crate::klv::Klv,
    view: &View,
    candidates: Vec<Candidate>,
    seed: u64,
    until: std::time::Instant,
    max_rounds: u64,
    workers: &rayon::ThreadPool,
    schedule: RolloutSchedule,
    evaluation: Evaluation<'_>,
    timing: Option<&PipelineTiming>,
    encode: impl Fn(joint::JointLeaf, &Prepared<'_>) -> T + Sync,
    score: impl FnMut(&[T], std::time::Instant, &mut Vec<f32>, u64) -> bool,
) -> super::Choice {
    race(
        kwg,
        klv,
        view,
        candidates,
        seed,
        until,
        max_rounds,
        workers,
        schedule,
        evaluation,
        timing,
        None,
        false,
        None,
        None,
        None,
        |state, kept, base, _, _, _| {
            Some(encode(
                joint::JointLeaf::pack(
                    state.board,
                    kept.map(Some),
                    state.turn,
                    state.scores,
                    state.scoreless,
                    state.bag.len(),
                    base,
                ),
                &state.prepared,
            ))
        },
        score,
    )
}

type LastPlay = (View, crate::movegen::Action, i32);

enum Branch<T> {
    Settled(f64, bool),
    Empty(f64, bool),
    Cutoff(T, f64),
    /// A cutoff that both engines judge (`greedy::Valuation::BothJudges`).
    Judged(T, judges::Seen),
}

fn race<T: Send>(
    kwg: &crate::movegen::Kwg,
    klv: &crate::klv::Klv,
    view: &View,
    mut candidates: Vec<Candidate>,
    seed: u64,
    until: std::time::Instant,
    max_rounds: u64,
    workers: &rayon::ThreadPool,
    schedule: RolloutSchedule,
    evaluation: Evaluation<'_>,
    timing: Option<&PipelineTiming>,
    mut trace: Option<&mut RaceTrace>,
    public_afterboard: bool,
    known_opponent: Option<crate::Rack>,
    root_belief: Option<&crate::belief::RootBelief>,
    mut pipeline: Option<&mut greedy::InFlight<'_, T>>,
    encode: impl Fn(&State<'_>, [crate::Rack; 2], f64, Option<LastPlay>, f64, greedy::BranchHistory) -> Option<T> + Sync,
    mut score: impl FnMut(&[T], std::time::Instant, &mut Vec<f32>, u64) -> bool,
) -> super::Choice {
    use std::time::Instant;
    let RolloutSchedule {
        batch_size,
        total_plies: plies,
        allocation,
    } = schedule;
    assert!(batch_size > 0 && plies >= 2 && !candidates.is_empty());
    // The pipelined loops below post for this root (player::published).
    let _rooted = super::published::Rooted::enter(view);
    // A caller may deepen a previously ranked field. Its old returns belong
    // to another horizon and did not use this search's common deals.
    for c in &mut candidates {
        c.samples = 0;
        c.mean = 0.;
    }
    if let Evaluation::Native { root_mp } = &evaluation {
        assert_eq!(root_mp.len(), candidates.len());
    }
    if let Evaluation::RootCorrection(delta) = &evaluation {
        assert!(matches!(plies, 5 | 6));
        assert!(allocation == Allocation::SuccessiveHalving && delta.len() == candidates.len());
        assert!(delta.iter().all(|x| x.is_finite()));
    }
    let root_offset = |i: usize| match &evaluation {
        Evaluation::RootCorrection(delta) => f64::from(delta[i]),
        _ => 0.,
    };
    let state_weights = match &evaluation {
        Evaluation::SixPlyState(weights) => {
            assert_eq!(plies, 6);
            Some(*weights)
        }
        _ => None,
    };
    let native = state_weights.is_some() || matches!(evaluation, Evaluation::Kept(_) | Evaluation::SeatDraws | Evaluation::CachedRefills | Evaluation::FixedPrunedNative | Evaluation::Native { .. } | Evaluation::RootCorrection(_) | Evaluation::ConcurrentRoot(_) | Evaluation::FirstReply(_) | Evaluation::Prefetched(_) | Evaluation::WorldControl(_));
    let allocator = match &evaluation {
        Evaluation::TopTwo(options, report) => Some((*options, *report)),
        _ => None,
    };
    let original_indices = if (pipeline.is_some() || allocator.is_some()) && view.board == [0; 225] {
        Some(retain_distinct_openings(&mut candidates))
    } else {
        None
    };
    let steer = match &evaluation {
        Evaluation::SearchedAfterboards(replies) => Steer::Searched(*replies),
        Evaluation::FirstReply(reply) => Steer::First(*reply),
        Evaluation::Prefetched(p) => Steer::Prefetched(*p),
        Evaluation::ReplyMap(map) => Steer::Map(map),
        _ => allocator.and_then(|(options, _)| options.replies).map_or(Steer::Static, Steer::Map),
    };
    let native = native || matches!(evaluation, Evaluation::ReplyMap(_))
        || (allocator.is_some() && pipeline.is_none());
    let until = allocator.and_then(|(options, _)| options.clock)
        .map_or(until, |clock| until.min(clock.deadline()));
    if let Some((_, receipt)) = allocator
        && (max_rounds == 0 || Instant::now() >= until)
    {
        let stop = if max_rounds == 0 { top_two::Stop::DealLimit } else { top_two::Stop::Deadline };
        receipt.set(top_two::Report { stop, ..Default::default() }).expect("one allocator receipt per search");
        return super::Choice { action: candidates[0].action, score: candidates[0].score, candidates,
            rounds: 0, challenge: None, belief: None };
    }
    // A clocked race that leaves the rollouts to others has little to do, and
    // on a full machine they must not wait for it, nor its caller at the end.
    let _ahead = (native && allocator.is_none() && pipeline.is_none() && max_rounds == u64::MAX && workers.current_thread_index().is_none())
        .then(super::crew::Ahead::of_the_rest);
    let sampled = matches!(evaluation, Evaluation::SampledResidual);
    // Timed search may eliminate a move. Fixed-work requests promise every
    // admitted move the full set of common worlds, even after the first look.
    let fixed_pruning = matches!(evaluation, Evaluation::FixedPrunedNative);
    let prune = fixed_pruning || (max_rounds == u64::MAX && allocator.is_none());
    let mut routing = Rng::new(seed ^ 0x886051e8a9d3);
    // A belief or a kept-tile law deals whole racks of its own.
    assert!(known_opponent.is_none()
        || !matches!(evaluation, Evaluation::Kept(_) | Evaluation::SearchedAfterboards(_)),
        "known opponent tiles need the uniform dealer");
    let mut dealer = Dealer::new(view, seed, known_opponent);
    assert!(root_belief.is_none() || (pipeline.is_some() && known_opponent.is_none()));
    let bag_size = dealer.bag_size();
    let reuse_refills = matches!(evaluation, Evaluation::CachedRefills | Evaluation::FixedPrunedNative)
        || (!prune && matches!(evaluation, Evaluation::Native { .. } | Evaluation::Kept(_)));
    let mut refills = ((2..=4).contains(&bag_size) && reuse_refills)
        .then(|| refills::Refills::new(bag_size, &candidates));
    let mut rounds = 0;
    use rayon::prelude::*;
    let k = candidates.len();
    let mut active = vec![true; k];
    // A weighted belief: every world's leave is scored for its likelihood
    // beside the wave's rollouts and read at the wave boundary.
    let weigher = match &evaluation {
        Evaluation::Kept(d) => d.weigher(klv, crate::belief::snis::threads()),
        _ => None,
    };
    let mut book = weigher.as_ref().map_or_else(Default::default, |w| w.book());
    let mut weighted = vec![crate::belief::snis::Weighted::default(); if weigher.is_some() { k } else { 0 }];
    let mut pairs = super::Pairs {
        k,
        moments: vec![(0, 0., 0.); if prune { k * k } else { 0 }],
    };
    // Settle a single fallback world first. Once costs are observed, fill
    // up to two CPU batches per wave without crossing an elimination look.
    let mut seconds_per_branch = 0.;
    let stages = |arms: usize| arms.next_power_of_two().ilog2().max(1);
    let stage_end = |arms: usize| {
        let now = Instant::now();
        now + until.saturating_duration_since(now) / stages(arms)
    };
    let valuation = pipeline.as_ref().map(|p| p.valuation);
    // Where no net values a line, crab-deep-v2's own curve does.
    let own_curve = native || matches!(valuation, Some(greedy::Valuation::NativeReference { .. }));
    let halving = prune && allocation == Allocation::SuccessiveHalving;
    // The clocked race ranks a move by its static estimate until its worlds
    // outweigh it. Fixed work reports the plain means.
    let statics = (halving && !fixed_pruning).then(|| prior::Statics::new(view, &candidates));
    // Effective worlds a sampled world, below one under unequal weights.
    let mut trust = 1.;
    let estimate = |i: usize, mean: f64, samples: u64, trust: f64| {
        statics.as_ref().map_or(mean, |s| s.estimate(i, mean, trust * samples as f64))
    };
    let mut next_cut = if halving { stage_end(k) } else { until };
    let mut stage_start = 0;
    let mut rollouts = Rollouts::new(kwg, klv, view, &candidates, seed, plies, steer);
    // How many tiles a move draws then leaves the other seat's next tiles as
    // they are, and gaps between moves vary 17% less (SEAT-DRAWS.md). Fixed
    // work keeps the draws its records were made with.
    // So do the kinds that add values worked out with those draws.
    rollouts.seat_draws = match &evaluation {
        Evaluation::SeatDraws => true,
        Evaluation::Native { .. } | Evaluation::Kept(_) => statics.is_some() && bag_size >= 8,
        _ => false,
    };
    rollouts.weights = state_weights.copied();
    rollouts.own_curve = own_curve;
    let both_judge = matches!(valuation, Some(greedy::Valuation::BothJudges));
    // From fewer tiles too many lines have the root move itself empty the
    // bag, and the curve leans against those by 4.6 points of 100.
    rollouts.ends_empty = (native && state_weights.is_none() || both_judge) && bag_size >= 8;
    rollouts.history = valuation.is_some();
    rollouts.public_afterboard = public_afterboard;
    if native && allocator.is_none() && pipeline.is_none() {
        rollouts.share(view);
    }
    let mut rows = Vec::with_capacity(batch_size);
    let mut slots = Vec::with_capacity(batch_size);
    let mut mp = Vec::with_capacity(batch_size);
    let cancelled = |t: &Option<&mut RaceTrace>| {
        t.as_ref().and_then(|t| t.cancel.as_ref()).is_some_and(|c| c.load(std::sync::atomic::Ordering::Relaxed)) || super::published::answered()
    };
    // Plays move `i` in world `number`. None once the time is up.
    let play_deal = |deal: &greedy::Deal, number: u64, i: usize, until: Instant, replies: Option<&mut Replies>| {
        let hand = replies.map_or(rollout::Lent::Nothing, rollout::Lent::Racks);
        let end = rollouts.play(deal, number, None, i, until, || Instant::now() >= until, hand)?;
        let native_mp = rollouts.value(&end);
        let use_model = deal.3;
        let rollout::End { state, kept, mut draws, history, last, base, .. } = end;
        let native_mp = match valuation {
            Some(greedy::Valuation::NativeReference { total_plies }) if total_plies > plies => {
                state.clone().finish_rollout(klv, kept, &mut draws, total_plies - plies,
                    Some(until), None, super::FixedObjective::WinCurve { ends_empty: false })?
            }
            _ => native_mp,
        };
        let bypass_empty = state.bag.is_empty() && !valuation.is_some_and(|v| v.scores_empty());
        Some(if valuation.is_some() && !state.terminal && bypass_empty {
            let proved = match valuation {
                Some(greedy::Valuation::Model { empty_nodes }) if empty_nodes > 0 => {
                    super::endgame::solve_match_capped(kwg, &state.reply_view(), until, empty_nodes).outcome
                }
                _ => None,
            };
            let mp = proved.map(|order| match order {
                std::cmp::Ordering::Equal => 0.5,
                _ => f64::from((order.is_gt() == (state.turn == 0)) as u8),
            });
            Branch::Empty(mp.unwrap_or(native_mp), mp.is_some())
        } else if !use_model || state.terminal || bypass_empty {
            Branch::Settled(native_mp, state.terminal)
        } else {
            // The net reads the formula it was trained with.
            let read = if both_judge { super::match_expectation::value(base, state.bag.len(), state.turn, false) } else { native_mp };
            match encode(&state, kept, base, last, read, history) {
                Some(row) if both_judge => {
                    let own = if state.bag.is_empty() { native_mp } else { state.match_points(klv, &kept) };
                    Branch::Judged(row, judges::Seen { own, share: judges::curve_share(state.bag.len()), ours: state.turn == 1 })
                }
                Some(row) => Branch::Cutoff(row, native_mp),
                None => Branch::Settled(native_mp, false),
            }
        })
    };
    // Two searches keep a stream of their own.
    let streamed = allocator.is_some() || pipeline.is_some();
    if rounds >= max_rounds || (allocator.is_none() && Instant::now() >= until) || cancelled(&trace) {
        // There is no time to play anything.
    } else if let Some((options, receipt)) = allocator {
        let mut scored = candidates.clone();
        let deal = || {
            let (rack, bag, seed) = dealer.root_world(view, root_belief);
            (rack, bag, seed, !native)
        };
        let fallback_timing = PipelineTiming::default();
        let result = greedy::run_top_two(pipeline.as_deref_mut(), &mut scored,
            max_rounds, batch_size, workers, until, options, timing.unwrap_or(&fallback_timing),
            deal, |deal, i, deadline, cache| play_deal(deal, 0, i, deadline, Some(cache)));
        match result {
            Ok(mut report) => {
                if let (Some(indices), Some(pair)) = (&original_indices, &mut report.closest_rival) {
                    pair.winner = indices[pair.winner];
                    pair.rival = indices[pair.rival];
                }
                rounds = report.full_deals + report.pair_deals;
                candidates = scored;
                receipt.set(report).expect("one allocator receipt per search");
            }
            Err(e) => pipeline.as_deref_mut().expect("only the leaf scorer is fallible").error = Some(e),
        }
    } else if let Some(pipe) = pipeline.as_deref_mut() {
        let mut scored = candidates.clone();
        let stopping = (prune && pipe.paired_stopping).then_some(&mut pairs);
        let leaf_cap = match evaluation { Evaluation::FixedHalving(cap) => Some(cap), _ => None };
        let pack = plies == 6 && (8..=14).contains(&bag_size);
        let rollout = |deal: &greedy::Deal, i, deadline, cache: &mut Replies| play_deal(deal, 0, i, deadline, Some(cache));
        let stream_weigher = root_belief.and_then(|b| b.weigher(kwg, klv, crate::belief::snis::threads()));
        let result = match &stream_weigher {
            None => {
                let deal = || {
                    let (rack, bag, seed) = dealer.root_world(view, root_belief);
                    (rack, bag, seed, true)
                };
                pipe.run(&mut scored, &mut active, max_rounds, leaf_cap, batch_size, pack, workers,
                    until, timing.unwrap(), stopping, statics.as_ref(), None, deal, rollout)
            }
            Some(w) => {
                // Draws are traced in deal order; each new leave is
                // scored on the background pool as it is drawn, and a
                // stage's worlds take their weights at its end.
                let traces = std::sync::Mutex::new(Vec::new());
                let mut snis = greedy::Snis { weigher: w, traces: &traces, book: w.book(),
                    weighted: vec![crate::belief::snis::Weighted::default(); k] };
                // Each new leave is scored in the background as it is
                // drawn; the stream records the wait at its join.
                let result = w.stream(until, |score| {
                    let deal = || {
                        let ((rack, bag, seed), t) = dealer.root_world_traced(view, root_belief);
                        if t.scored {
                            score(&t.leave);
                        }
                        traces.lock().expect("snis traces").push(t);
                        (rack, bag, seed, true)
                    };
                    pipe.run(&mut scored, &mut active, max_rounds, leaf_cap, batch_size, pack, workers,
                        until, timing.unwrap(), stopping, statics.as_ref(), Some(&mut snis), deal, rollout)
                });
                trust = prior::trust(&snis.book);
                pipe.snis = Some(crate::belief::snis::Report::of(&snis.book, w));
                result
            }
        };
        match result {
            Ok(n) => { candidates = scored; rounds = n; }
            Err(e) => pipe.error = Some(e),
        }
    }
    let native_world = |dealer: &mut Dealer| {
        let before = dealer.rng.clone();
        let ((rack, bag, common), trace) = if let Evaluation::Kept(deals) = &evaluation {
            let (deal, trace) = deals.sample_traced(dealer.rng.next());
            (deal.rollout(), trace)
        } else {
            dealer.root_world_traced(view, None)
        };
        // Every sibling in a world gets the same policy.
        let menu = match &evaluation {
            Evaluation::Prefetched(p) => p.menu(&rack),
            _ => None,
        };
        line::World { deal: (rack, bag, common, false), trace, menu, before }
    };
    // Which refills to play depends on every value so far.
    let deal_ahead = refills.is_none();
    let mut waves = |mut line: Option<line::Line<'_>>| while rounds < max_rounds && Instant::now() < until && !cancelled(&trace) {
        let wave_start = Instant::now();
        let active_count = active.iter().filter(|&&on| on).count();
        let width = if rounds == 0 {
            1
        } else {
            let next_look = 24 * ((rounds / 24 + 1u64).next_power_of_two());
            let target = (batch_size.saturating_mul(2) / active_count).max(1);
            // The D3 control caps deals per wave. When halving leaves only
            // a few arms, allow more deals to fill the scorer's row batch.
            let target = match allocation {
                Allocation::Confidence => target.min(32),
                Allocation::SuccessiveHalving => target,
            } as u64;
            let seconds_per_world = seconds_per_branch * active_count as f64;
            let remaining = next_cut.saturating_duration_since(wave_start).as_secs_f64();
            let affordable = (0.5 * remaining / seconds_per_world).max(1.) as u64;
            target
                .min(affordable)
                .min(next_look - rounds)
                .min(max_rounds - rounds)
        };
        if let Evaluation::Prefetched(p) = &evaluation {
            let mask = active.iter().enumerate().fold(0, |bits, (i, &on)| {
                bits | (u64::from(on) << i)
            });
            p.wave(rounds + width, mask);
        }
        let mut neural_rows = 0u64;
        let mut terminal_rows = 0u64;
        let mut scheduled = refills.as_ref().map(|_| Vec::new());
        let mut traces = Vec::new();
        let mut last = false;
        let (mut values, log_w) = if let Some(line) = &mut line {
            let count = width as usize;
            while line.len() < count {
                let world = native_world(&mut dealer);
                let some = refills.as_mut().zip(scheduled.as_mut()).map(|(cache, jobs)| {
                    let row = cache.schedule(line.len(), &world.deal.1, &active);
                    let arms = (0..k).filter(|&i| matches!(row[i], refills::Job::Evaluate(_))).collect();
                    jobs.push(row);
                    arms
                });
                line.push(world, some);
            }
            traces = line.traces(count);
            // Worlds dealt before the posterior freezes are dealt again.
            let ahead = if weigher.is_none() || book.frozen() { 2 * batch_size } else { 0 };
            // This thread scores the wave's leaves while the others play. A
            // thread of its own for that may not get to run on a full machine.
            let mut weighed = 0;
            let score = || {
                while let (Some(w), Some(trace)) = (&weigher, traces.get(weighed)) {
                    weighed += 1;
                    if trace.scored {
                        w.likelihood.log_psi(&trace.leave);
                        return true;
                    }
                }
                false
            };
            let complete = {
                crate::profile_scope!(Native, WaitPool);
                line.collect(count, ahead, || cancelled(&trace), |number| (deal_ahead && number < max_rounds).then(|| native_world(&mut dealer)), score)
            };
            last = !complete || Instant::now() >= until;
            if !complete {
                // What was played by then still counts, if it is weighed.
                let known = if weigher.is_some() { weighed } else { count };
                traces.truncate(line.played(known));
                if traces.is_empty() || scheduled.is_some() {
                    break;
                }
            }
            (line.take(traces.len()), weigher.as_ref().map_or_else(Vec::new, |w| w.log_weights(&traces)))
        } else {
            let worlds: Vec<_> = (0..width).map(|_| {
                let inferred = match &evaluation {
                    Evaluation::SearchedAfterboards(replies) => replies.belief.and_then(|b| b.sample(&mut dealer.rng)),
                    _ => None,
                };
                let (rack, bag, common) = if let Some(rack) = inferred {
                    assert_eq!(super::count(&rack), view.opponent_rack_size);
                    (rack, super::draw_bag(&view.unseen, &rack, &mut dealer.rng), dealer.rng.next())
                } else {
                    let (rack, bag, common) = dealer.next();
                    (rack, super::DrawBag::new(bag), common)
                };
                // A separate stream makes the common routing coin independent of the deal.
                // Frozen for the whole world before workers start.
                let use_model = !sampled || routing.below(4) == 0;
                (rack, bag, common, use_model)
            }).collect();
            let rollout = |w: usize, i| play_deal(&worlds[w], rounds + w as u64, i, until, None);
            let mut values = vec![vec![None; k]; width as usize];
            // Build the next batch on CPU workers while this thread scores the
            // previous batch. Keep at most one prepared batch waiting for CUDA.
            let arms: Vec<_> = (0..k).filter(|&i| active[i]).collect();
            let jobs: Vec<_> = (0..worlds.len())
                .flat_map(|w| arms.iter().map(move |&i| (w, i)))
                .collect();
            let complete = workers.in_place_scope(|scope| {
                let (send, recv) = std::sync::mpsc::sync_channel(1);
                let jobs = &jobs;
                scope.spawn(move |_| {
                    for chunk in jobs.chunks(batch_size) {
                        let leaves: Option<Vec<_>> = timed_batch_op(timing.map(|t| &t.generation_us), || chunk.par_iter().map(|&(w, i)| rollout(w, i)).collect());
                        let Some(leaves) = leaves else { break };
                        let sent = timed_batch_op(timing.map(|t| &t.sender_wait_us), || send.send(leaves));
                        if sent.is_err() {
                            break;
                        }
                    }
                });
                for chunk in jobs.chunks(batch_size) {
                    let received = timed_batch_op(timing.map(|t| &t.receiver_wait_us), || recv.recv());
                    let Ok(leaves) = received else {
                        return false;
                    };
                    rows.clear();
                    slots.clear();
                    mp.clear();
                    for ((w, i), leaf) in chunk.iter().copied().zip(leaves) {
                        match leaf {
                            Branch::Empty(..) | Branch::Judged(..) => unreachable!(),
                            Branch::Settled(v, terminal) => {
                                values[w][i] = Some(v);
                                terminal_rows += u64::from(terminal);
                            }
                            Branch::Cutoff(row, baseline) => {
                                neural_rows += 1;
                                rows.push(row);
                                slots.push((w, i, baseline));
                            }
                        }
                    }
                    if !rows.is_empty() {
                        if !score(&rows, until, &mut mp, rounds) {
                            return false;
                        }
                        assert_eq!(mp.len(), slots.len());
                        for (&(w, i, baseline), &p) in slots.iter().zip(&mp) {
                            assert!((0. ..=1.).contains(&p));
                            // Inverse-probability correction preserves the learned expectation.
                            // The same coin and physical deal apply to every surviving sibling.
                            let value = if sampled {
                                baseline + 4. * (f64::from(p) - baseline)
                            } else {
                                f64::from(p)
                            };
                            values[w][i] = Some(value);
                        }
                    }
                }
                true
            });
            if !complete || Instant::now() >= until {
                break;
            }
            (values, Vec::new())
        };
        if let Some(t) = timing {
            use std::sync::atomic::Ordering::Relaxed;
            t.committed_neural.fetch_add(neural_rows, Relaxed);
            t.committed_terminal.fetch_add(terminal_rows, Relaxed);
        }
        if native && let Some(t) = timing {
            let evaluated = scheduled.as_ref().map_or((values.len() * active_count) as u64, |jobs| {
                jobs.iter().flatten().filter(|j| matches!(j, refills::Job::Evaluate(_))).count() as u64
            });
            t.executed_native_branches.fetch_add(evaluated, std::sync::atomic::Ordering::Relaxed);
        }
        if let (Some(cache), Some(jobs)) = (&mut refills, scheduled) {
            cache.finish(&jobs, &mut values);
        }
        let observed = wave_start.elapsed().as_secs_f64() / (active_count * values.len()) as f64;
        seconds_per_branch = if rounds == 0 {
            observed
        } else {
            0.5 * (seconds_per_branch + observed)
        };
        if let Some(line) = &mut line {
            line.pace(seconds_per_branch);
        }
        // Settle the wave's weights before any statistic reads them.
        let ids = weigher.as_ref().map(|_| book.record(&traces, &log_w));
        let replay = ids.is_some() && book.settle();
        if let Some(w) = &weigher {
            let frozen = book.frozen();
            w.cap(&mut book);
            // From here on worlds draw their leaves from the frozen posterior.
            if book.frozen() && !frozen && let Some(before) = line.as_mut().and_then(|line| line.take_back()) {
                dealer.rng = before;
            }
        }
        for (n, world) in values.into_iter().enumerate() {
            rounds += 1;
            if prune {
                pairs.add(&world);
            }
            for (i, (c, v)) in candidates.iter_mut().zip(world).enumerate() {
                if let Some(x) = v {
                    c.samples += 1;
                    if let Some(ids) = &ids {
                        // Bit-identical to the line below while every W is 1.
                        weighted[i].add(&book, ids.start + n as u32, x);
                        c.mean = weighted[i].mean;
                    } else {
                        c.mean += (x - c.mean) / c.samples as f64;
                    }
                }
            }
        }
        if replay {
            for (c, w) in candidates.iter_mut().zip(&mut weighted) {
                w.replay(&book);
                if w.samples() > 0 {
                    c.mean = w.mean;
                }
            }
        }
        // A few thousand worlds outweigh the static estimate whatever their
        // weights, and the sum behind this figure grows with them.
        if weigher.is_some() && rounds <= 4096 {
            trust = prior::trust(&book);
        }
        let value = |i: usize| estimate(i, candidates[i].mean + root_offset(i), candidates[i].samples, trust);
        // The leader after this wave, for a caller answering by a deadline
        // (player::published). Read only: the search is the same without it.
        if super::published::wanted() {
            if let Some(i) = prior::best((0..k).filter(|&i| active[i]), value) {
                let c = &candidates[i];
                super::published::post(view, super::published::Leader {
                    action: c.action, score: c.score, source: "race", rounds, samples: c.samples, mean: c.mean, proven: false,
                });
            }
            super::published::table(view, "race", rounds, || candidates.iter().enumerate().map(|(i, c)| super::published::Row {
                action: c.action, score: c.score, win: c.mean, samples: c.samples, racing: i < k && active[i],
            }).collect());
        }
        if last {
            break;
        }
        if statics.is_some() && k == 1 {
            if let Some(trace) = trace.as_deref_mut() {
                trace.stop = StopReason::OnlyCandidate;
            }
            break;
        }
        let paired_look = rounds % 24 == 0 && (rounds / 24).is_power_of_two();
        if prune && paired_look {
            let live = (0..k).filter(|&i| active[i]);
            let leader = if statics.is_some() {
                prior::best(live, value)
            } else {
                live.max_by(|&i, &j| value(i).total_cmp(&value(j)))
            }.unwrap();
            // A turn that can play its last moves on keeps some for that.
            let mut spared: Vec<usize> = (0..k).filter(|&i| active[i] && i != leader).collect();
            spared.sort_by(|&a, &b| value(b).total_cmp(&value(a)));
            spared.truncate(if trace.as_deref().is_some_and(|t| t.turn.is_some()) { super::finalists::FEWEST - 1 } else { 0 });
            for (i, on) in active.iter_mut().enumerate() {
                let look = (rounds / 24).ilog2();
                let offset = root_offset(leader) - root_offset(i);
                let snis = weigher.as_ref().map(|_| (&book, weighted.as_slice()));
                let separated = |i: usize| super::race_separated(k, snis, &pairs, leader, i, look, offset);
                if *on && i != leader && !spared.contains(&i) && separated(i) {
                    *on = false;
                }
            }
            // The rest of a longer turn goes to better worlds for its last moves.
            if let Some(trace) = trace.as_deref_mut() && let Some(turn) = &mut trace.turn {
                let standing = (0..k).filter(|&i| active[i]).map(|i| super::finalists::Standing {
                    arm: i,
                    value: value(i),
                    noise: if i == leader { 0. } else { pairs.gap(leader, i).2.powi(2) / trust },
                });
                let (each, left) = ((plies - 1) as f64, until.saturating_duration_since(Instant::now()).as_secs_f64());
                let stop = turn.look(leader, standing, rounds, each, left / seconds_per_branch * each);
                for &i in &turn.gone {
                    active[i] = false;
                }
                if let Some(stop) = stop {
                    trace.stop = stop;
                    trace.cut(false, rounds, &active);
                    if let Some(w) = &weigher {
                        w.freeze_now(&mut book);
                    }
                    break;
                }
            }
            let survivors = active.iter().filter(|&&v| v).count();
            if let Some(trace) = trace.as_deref_mut() {
                if survivors < active_count {
                    trace.cut(false, rounds, &active);
                }
                if survivors == 1 {
                    trace.stop = if k == 1 { StopReason::OnlyCandidate } else { StopReason::Separated };
                }
            }
            if survivors == 1 {
                break;
            }
            if statics.is_some() {
                let stake: f64 = (0..k).filter(|&i| active[i] && i != leader).map(|i| {
                    let (_, _, se) = pairs.gap(leader, i);
                    prior::at_stake(value(leader) - value(i), se / trust.sqrt())
                }).sum();
                let played_on = trace.as_deref().is_some_and(|t| t.turn.is_some());
                if !played_on && rounds >= prior::SETTLING_WORLDS && stake < prior::STAKE {
                    if let Some(trace) = trace.as_deref_mut() {
                        trace.stop = StopReason::Settled;
                    }
                    break;
                }
                if stages(survivors) < stages(active_count) {
                    // Separation did the work of one or more timed cuts. The
                    // survivors share all the time left, not the end of the
                    // larger field's stage.
                    stage_start = rounds;
                    next_cut = next_cut.max(stage_end(survivors));
                }
            }
        }
        // Several cuts can fall due at once: a field too wide for the time left
        // comes down to one that can be told apart before its next cut.
        loop {
            let arms = active.iter().filter(|&&live| live).count();
            let due = arms > 2 && if fixed_pruning {
                paired_look
            } else {
                let left = next_cut.saturating_duration_since(Instant::now()).as_secs_f64();
                let shown = (rounds - stage_start) as f64 + left / (seconds_per_branch * arms as f64);
                halving && (left == 0. || shown < prior::STAGE_WORLDS)
            };
            if !due {
                break;
            }
            // Every survivor has seen the same worlds. Ranking their means
            // therefore ranks paired differences against any common leader.
            let mut order: Vec<_> = (0..k).filter(|&i| active[i]).collect();
            let prior = match &evaluation {
                Evaluation::ConcurrentRoot(ready) => ready.points.get().map(|(_, p)| {
                    ready.halving_cuts.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    p
                }),
                _ => None,
            };
            let control = if let Evaluation::WorldControl(est) = &evaluation {
                let table = est.snapshot(rounds);
                if table.is_some() {
                    est.halving_uses.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                }
                table
            } else { None };
            let mean = |i: usize| {
                let c = &candidates[i];
                match &evaluation {
                    Evaluation::RootCorrection(delta) => c.mean + f64::from(delta[i]),
                    Evaluation::WorldControl(_) => c.mean + control.as_ref()
                        .map_or(0., |t| world_adjustment(&t[i], c.samples)),
                    _ => prior.map_or(c.mean, |p| blended_root_mean(c, p[i])),
                }
            };
            let value = |i: usize| estimate(i, mean(i), candidates[i].samples, trust);
            order.sort_by(|&a, &b| value(b).total_cmp(&value(a)));
            let keep = order.len().div_ceil(2);
            for &i in &order[keep..] {
                active[i] = false;
            }
            if let Some(trace) = trace.as_deref_mut() {
                trace.cut(true, rounds, &active);
            }
            if fixed_pruning {
                break;
            }
            stage_start = rounds;
            next_cut = stage_end(keep);
        }
        if let Some(line) = &mut line {
            line.keep(&active);
        }
    };
    if streamed {
        // Played above.
    } else if native {
        line::Line::open(&rollouts, k, until, workers, |line| waves(Some(line)));
    } else {
        waves(None);
    }
    if let Some(trace) = trace.as_deref_mut() {
        if rounds == max_rounds {
            trace.stop = StopReason::RoundLimit;
        }
        trace.snis = weigher.as_ref().map(|w| crate::belief::snis::Report::of(&book, w));
    }
    if (rounds > 0 || statics.is_some()) && allocator.is_none() {
        let concurrent = match &evaluation {
            Evaluation::ConcurrentRoot(ready) => ready.points.get().map(|(_, p)| {
                ready.final_read.store(true, std::sync::atomic::Ordering::Relaxed);
                p
            }),
            _ => None,
        };
        let control = if let Evaluation::WorldControl(est) = &evaluation {
            let table = est.snapshot(rounds);
            est.final_used.store(table.is_some(), std::sync::atomic::Ordering::Relaxed);
            table
        } else { None };
        let mut ranked: Vec<_> = active
            .into_iter()
            .zip(candidates)
            .enumerate()
            .map(|(i, (active, c))| {
                let value = match &evaluation {
                    Evaluation::RootCorrection(delta) => c.mean + f64::from(delta[i]),
                    Evaluation::Native { root_mp } if root_mp[i].is_some() => {
                        blended_root_mean(&c, root_mp[i].unwrap())
                    }
                    Evaluation::WorldControl(_) => c.mean + control.as_ref()
                        .map_or(0., |t| world_adjustment(&t[i], c.samples)),
                    Evaluation::ConcurrentRoot(_) => concurrent.map_or(c.mean, |p| blended_root_mean(&c, p[i])),
                    _ => c.mean,
                };
                (active, estimate(i, value, c.samples, trust), c, i)
            })
            .collect();
        ranked.sort_by(|a, b| {
            b.0.cmp(&a.0)
                // PEG takes several finalists. Prefer an arm from a later
                // halving stage over an early elimination with a noisy mean.
                .then_with(|| {
                    if halving {
                        b.2.samples.cmp(&a.2.samples)
                    } else {
                        std::cmp::Ordering::Equal
                    }
                })
                .then_with(|| b.1.total_cmp(&a.1))
        });
        if let [first, second, ..] = &ranked[..] && prune {
            let se = pairs.gap(first.3, second.3).2 / trust.sqrt();
            if let Some(t) = timing {
                t.gap_se.store(se.to_bits(), std::sync::atomic::Ordering::Relaxed);
            }
            if let Some(t) = trace {
                t.gap_se = se;
            }
        }
        candidates = ranked.into_iter().map(|(_, _, c, _)| c).collect();
    }
    super::Choice {
        action: candidates[0].action,
        score: candidates[0].score,
        candidates,
        rounds,
        challenge: None,
        belief: None,
    }
}

fn blended_root_mean(candidate: &Candidate, prior: f32) -> f64 {
    (candidate.mean * candidate.samples as f64 + 4. * f64::from(prior))
        / (candidate.samples + 4) as f64
}

/// Packed placements run in board order. Transposing a legal opening
/// preserves that order and the low six bits identifying the tile and blank.
fn opening_key(action: crate::movegen::Action) -> crate::movegen::Action {
    use crate::movegen::Action;
    let Action::Place(slots) = action else { return action };
    let mut other = slots;
    for slot in other.iter_mut().take_while(|slot| **slot != 0) {
        let q = (*slot >> 6) - 1;
        let transposed = (q % 15) * 15 + q / 15;
        *slot = ((transposed + 1) << 6) | (*slot & 63);
    }
    action.min(Action::Place(other))
}

/// Keep the first admitted representative, including its original prior and
/// fallback priority. Return the input index for each surviving arm.
fn retain_distinct_openings(field: &mut Vec<Candidate>) -> Vec<usize> {
    let mut seen = std::collections::HashSet::with_capacity(field.len());
    let mut original = Vec::with_capacity(field.len());
    let mut next_index = 0;
    field.retain(|c| {
        let index = next_index;
        next_index += 1;
        if seen.insert(opening_key(c.action)) {
            original.push(index);
            true
        } else {
            false
        }
    });
    original
}

/// Up to 64 distinct roots. Every opening transpose class has at most two
/// members, so the first 128 ranked actions cover the first 64 classes.
pub fn deep_candidates(
    kwg: &crate::movegen::Kwg,
    klv: &crate::klv::Klv,
    view: &View,
) -> Vec<Candidate> {
    if view.board != [0; 225] {
        return ranked_roots(kwg, klv, view, 64);
    }
    let mut field = ranked_roots(kwg, klv, view, 128);
    retain_distinct_openings(&mut field);
    field.truncate(64);
    field
}

fn ranked_roots(kwg: &crate::movegen::Kwg, klv: &crate::klv::Klv, view: &View, width: usize) -> Vec<Candidate> {
    assert!(super::count(&view.unseen) > view.opponent_rack_size);
    super::shortlist(kwg, klv, view, width)
}

pub const DEEP: RolloutSchedule = RolloutSchedule {
    batch_size: 256,
    total_plies: 6,
    allocation: Allocation::SuccessiveHalving,
};

pub fn search_deep(
    kwg: &crate::movegen::Kwg,
    klv: &crate::klv::Klv,
    view: &View,
    seed: u64,
    until: std::time::Instant,
    max_rounds: u64,
    workers: &rayon::ThreadPool,
) -> super::Choice {
    search_deep_calibrated(kwg, klv, view, seed, until, max_rounds, workers, None)
}

/// Native D6 with opposite-ended refills on the same common deals.
pub fn search_seat_draws(
    kwg: &crate::movegen::Kwg, klv: &crate::klv::Klv, view: &View,
    seed: u64, until: std::time::Instant, max_rounds: u64, workers: &rayon::ThreadPool,
) -> super::Choice {
    search_batched(
        kwg, klv, view, ranked_roots(kwg, klv, view, 64), seed, until, max_rounds, workers,
        DEEP, Evaluation::SeatDraws, |_, _| (), |_, _, _| unreachable!(),
    )
}

/// Spend the full turn on the native six-ply race at bags two through four.
pub fn search_refills(
    kwg: &crate::movegen::Kwg,
    klv: &crate::klv::Klv,
    view: &View,
    seed: u64,
    until: std::time::Instant,
    max_rounds: u64,
    workers: &rayon::ThreadPool,
) -> super::Choice {
    search_batched(
        kwg, klv, view, ranked_roots(kwg, klv, view, 64), seed, until, max_rounds, workers,
        DEEP, Evaluation::CachedRefills, |_, _| (), |_, _, _| unreachable!(),
    )
}

/// Run the same deep race with an optional six-ply state calibration.
pub fn search_deep_calibrated(
    kwg: &crate::movegen::Kwg,
    klv: &crate::klv::Klv,
    view: &View,
    seed: u64,
    until: std::time::Instant,
    max_rounds: u64,
    workers: &rayon::ThreadPool,
    weights: Option<&[f64; 20]>,
) -> super::Choice {
    // Frozen native D6 control uses the historical static field, including orientations.
    let candidates = ranked_roots(kwg, klv, view, 64);
    deep_field(kwg, klv, view, candidates, seed, until, max_rounds, workers, weights, None, None, None)
}

/// The native six-ply race with some of the opponent's tiles dealt into every
/// sampled world: its kept tiles, or its whole rack. Those tiles are hidden
/// state. This measures what knowing them would be worth and no playing
/// configuration may pass any. With `None` it is `search_deep`. `pruned` runs
/// the producer's paired halving in place of flat coverage of every world.
pub fn search_deep_known(
    kwg: &crate::movegen::Kwg,
    klv: &crate::klv::Klv,
    view: &View,
    seed: u64,
    until: std::time::Instant,
    max_rounds: u64,
    workers: &rayon::ThreadPool,
    pruned: bool,
    known: Option<crate::Rack>,
) -> super::Choice {
    if !pruned {
        let candidates = ranked_roots(kwg, klv, view, 64);
        return deep_field(kwg, klv, view, candidates, seed, until, max_rounds, workers, None, None, None, known);
    }
    race(
        kwg, klv, view, deep_candidates(kwg, klv, view), seed, until, max_rounds, workers, DEEP,
        Evaluation::FixedPrunedNative, None, None, false, known, None, None,
        |_, _, _, _, _, _| -> Option<()> { unreachable!() },
        |_, _, _, _| unreachable!(),
    )
}

pub fn search_deep_traced(
    kwg: &crate::movegen::Kwg,
    klv: &crate::klv::Klv,
    view: &View,
    seed: u64,
    until: std::time::Instant,
    max_rounds: u64,
    workers: &rayon::ThreadPool,
    weights: Option<&[f64; 20]>,
) -> (super::Choice, RaceTrace) {
    search_deep_traced_with_deals(kwg, klv, view, seed, until, max_rounds, workers, weights, None)
}

pub fn search_deep_traced_with_deals(
    kwg: &crate::movegen::Kwg, klv: &crate::klv::Klv, view: &View,
    seed: u64, until: std::time::Instant, max_rounds: u64, workers: &rayon::ThreadPool,
    weights: Option<&[f64;20]>, deals: Option<&super::searched_settlement::Deals<'_>>,
) -> (super::Choice, RaceTrace) {
    let mut trace = RaceTrace {
        start: std::time::Instant::now(),
        stop: StopReason::Deadline,
        elapsed: Default::default(),
        cuts: Vec::new(),
        snis: None,
        gap_se: 0.,
        finalists: Vec::new(),
        cancel: None,
        turn: None,
    };
    let candidates = if max_rounds == u64::MAX {
        clocked_roots(kwg, klv, view, until.saturating_duration_since(trace.start) * workers.current_num_threads() as u32)
    } else {
        // The field that recorded fixed-work turns were played with.
        ranked_roots(kwg, klv, view, 64)
    };
    // The search of a clocked turn ends with better worlds for its last
    // moves. They are dealt by a rack model's read or evenly.
    let belief = deals.map(|d| d.belief());
    if max_rounds == u64::MAX && weights.is_none() && belief.as_ref().is_none_or(Option::is_some) {
        trace.turn = super::finalists::Turn::of(view);
    }
    let field: Vec<_> = candidates.iter().map(|c| c.action).collect();
    let mut choice = deep_field(kwg, klv, view, candidates, seed, until, max_rounds,
        workers, weights, Some(&mut trace), deals, None);
    if trace.stop == StopReason::HandedOver {
        let handed = trace.turn.take().expect("a turn hands over").handed;
        trace.finalists = super::finalists::finish(kwg, klv, view, &field, &mut choice.candidates, &handed,
            belief.flatten(), seed, workers.current_num_threads(), until, None);
        if let [_, second, ..] = &trace.finalists[..] {
            trace.gap_se = second.se;
        }
        (choice.action, choice.score) = (choice.candidates[0].action, choice.candidates[0].score);
    }
    trace.elapsed = trace.start.elapsed();
    (choice, trace)
}

/// The root moves of a clocked crab-deep-v2 turn with `work` thread-time.
/// Of an opening's two orientations it takes one. At 8 to 30 tiles in the bag
/// it takes 128 moves once it can afford them: on 7 of 200 recorded positions
/// there one of the second 64 beat the first 64 at equal worlds, on none of
/// 160 at 31 and more (pull request 200). That is one more halving stage, about
/// a seventh of the worlds of each later one, which a turn of a second on
/// twelve threads does not miss.
fn clocked_roots(kwg: &crate::movegen::Kwg, klv: &crate::klv::Klv, view: &View, work: std::time::Duration) -> Vec<Candidate> {
    const WIDE: std::time::Duration = std::time::Duration::from_secs(12);
    let bag = super::count(&view.unseen) - view.opponent_rack_size;
    if (8..=30).contains(&bag) && work >= WIDE {
        ranked_roots(kwg, klv, view, 128)
    } else {
        deep_candidates(kwg, klv, view)
    }
}

/// crab-deep-v2's screen (`search_deep_traced_with_deals`) for `go peg`: on
/// `candidates` (at most 64) when given, else the ranked 64, and starting no
/// wave once `cancel` is set.
#[allow(clippy::too_many_arguments)]
pub fn search_deep_cancellable(
    kwg: &crate::movegen::Kwg, klv: &crate::klv::Klv, view: &View, candidates: Option<Vec<Candidate>>,
    seed: u64, until: std::time::Instant, workers: &rayon::ThreadPool,
    deals: Option<&super::searched_settlement::Deals<'_>>, cancel: std::sync::Arc<std::sync::atomic::AtomicBool>,
) -> super::Choice {
    let mut trace = RaceTrace {
        start: std::time::Instant::now(),
        stop: StopReason::Deadline,
        elapsed: Default::default(),
        cuts: Vec::new(),
        snis: None,
        gap_se: 0.,
        finalists: Vec::new(),
        cancel: Some(cancel),
        turn: None,
    };
    let candidates = candidates.unwrap_or_else(|| ranked_roots(kwg, klv, view, 64));
    assert!((1..=64).contains(&candidates.len()), "the screen takes 1 to 64 moves");
    deep_field(kwg, klv, view, candidates, seed, until, u64::MAX, workers, None, Some(&mut trace), deals, None)
}

/// Run the native six-ply evaluator on a supplied, ordered root field.
pub fn search_deep_field(
    kwg: &crate::movegen::Kwg,
    klv: &crate::klv::Klv,
    view: &View,
    candidates: Vec<Candidate>,
    seed: u64,
    until: std::time::Instant,
    max_rounds: u64,
    workers: &rayon::ThreadPool,
) -> super::Choice {
    deep_field(kwg, klv, view, candidates, seed, until, max_rounds, workers, None, None, None, None)
}

fn deep_field(
    kwg: &crate::movegen::Kwg,
    klv: &crate::klv::Klv,
    view: &View,
    candidates: Vec<Candidate>,
    seed: u64,
    until: std::time::Instant,
    max_rounds: u64,
    workers: &rayon::ThreadPool,
    weights: Option<&[f64; 20]>,
    trace: Option<&mut RaceTrace>,
    deals: Option<&super::searched_settlement::Deals<'_>>,
    known: Option<crate::Rack>,
) -> super::Choice {
    assert!(weights.is_none() || deals.is_none(), "kept-rack search requires native leaf evaluation");
    let priors = vec![None; candidates.len()];
    let evaluation = weights.map_or(Evaluation::Native { root_mp: &priors }, Evaluation::SixPlyState);
    let evaluation = deals.map_or(evaluation, Evaluation::Kept);
    race(
        kwg,
        klv,
        view,
        candidates,
        seed,
        until,
        max_rounds,
        workers,
        DEEP,
        evaluation,
        None,
        trace,
        false,
        known,
        None,
        None,
        |_, _, _, _, _, _| -> Option<()> { unreachable!() },
        |_, _, _, _| unreachable!(),
    )
}

/// A nonterminal simulated afterboard in last-mover order. Both refills and
/// both keeps come from this rollout, including on even horizons.
pub struct PhysicalAfterboard<'a, 'k> {
    pub board: &'a [u8; 225],
    pub prepared: &'a Prepared<'k>,
    pub racks: [crate::Rack; 2],
    pub kept: [crate::Rack; 2],
    pub margin: i32,
    pub bag: usize,
    pub scoreless: u8,
}

pub fn search_physical_afterboards<T: Send>(
    kwg: &crate::movegen::Kwg,
    klv: &crate::klv::Klv,
    view: &View,
    candidates: Vec<Candidate>,
    seed: u64,
    until: std::time::Instant,
    workers: &rayon::ThreadPool,
    schedule: RolloutSchedule,
    timing: &PipelineTiming,
    encode: impl Fn(PhysicalAfterboard<'_, '_>) -> T + Sync,
    mut score: impl FnMut(&[T], std::time::Instant, &mut Vec<f32>) -> bool,
) -> super::Choice {
    race(kwg, klv, view, candidates, seed, until, u64::MAX, workers, schedule,
        Evaluation::Learned, Some(timing), None, false,
        None,
        None,
        None,
        |s, kept, _, _, _, _| {
            // Reserve the depletion tail for native search. The model's
            // training plays began with at least eight tiles in the bag.
            if s.bag.len() < 8 { return None; }
            let next = s.turn;
            let last = 1 - next;
            Some(encode(PhysicalAfterboard {
                board: &s.board, prepared: &s.prepared,
                racks: [s.racks[last], s.racks[next]], kept: [kept[last], kept[next]],
                margin: s.scores[last] - s.scores[next], bag: s.bag.len(), scoreless: s.scoreless,
            }))
        },
        |rows, deadline, output, _| {
            if !score(rows, deadline, output) { return false; }
            if schedule.total_plies % 2 == 0 {
                for p in output { *p = 1. - *p; }
            }
            true
        })
}

/// Same root field, common deals and halving as native deep search. The
/// model sees the final mover's ordinary public candidate observation and
/// predicts that mover's terminal match points. A six-ply last mover is
/// always the root opponent. Settled and out-of-domain leaves bypass CUDA.
pub fn search_deep_afterboards<T: Send>(
    kwg: &crate::movegen::Kwg,
    klv: &crate::klv::Klv,
    view: &View,
    candidates: Vec<Candidate>,
    seed: u64,
    until: std::time::Instant,
    max_rounds: u64,
    workers: &rayon::ThreadPool,
    encode: impl Fn(&View, crate::movegen::Action, i32, &Prepared<'_>) -> T + Sync,
    score: impl FnMut(&[T], std::time::Instant, &mut Vec<f32>) -> bool,
) -> super::Choice {
    search_public_afterboards(kwg, klv, view, candidates, seed, until, max_rounds,
        workers, DEEP, encode, score)
}

/// Evaluate the last public play in common sampled worlds. The model returns
/// match points for the mover. Terminal settlements already use root perspective.
pub fn search_public_afterboards<T: Send>(
    kwg: &crate::movegen::Kwg,
    klv: &crate::klv::Klv,
    view: &View,
    candidates: Vec<Candidate>,
    seed: u64,
    until: std::time::Instant,
    max_rounds: u64,
    workers: &rayon::ThreadPool,
    schedule: RolloutSchedule,
    encode: impl Fn(&View, crate::movegen::Action, i32, &Prepared<'_>) -> T + Sync,
    score: impl FnMut(&[T], std::time::Instant, &mut Vec<f32>) -> bool,
) -> super::Choice {
    search_counterplay_afterboards(kwg, klv, view, candidates, seed, until, max_rounds,
        workers, schedule, None, encode, score)
}

/// Price the entire admitted field on the public afterboard of the last move.
/// Supply the same encoder and batched mover-MP callback as ordinary public
/// cutoff search. Passing no replies reproduces its native greedy deal tape.
pub fn search_counterplay_afterboards<T: Send>(
    kwg: &crate::movegen::Kwg,
    klv: &crate::klv::Klv,
    view: &View,
    candidates: Vec<Candidate>,
    seed: u64,
    until: std::time::Instant,
    max_rounds: u64,
    workers: &rayon::ThreadPool,
    schedule: RolloutSchedule,
    replies: Option<PublicReplies<'_>>,
    encode: impl Fn(&View, crate::movegen::Action, i32, &Prepared<'_>) -> T + Sync,
    score: impl FnMut(&[T], std::time::Instant, &mut Vec<f32>) -> bool,
) -> super::Choice {
    search_profiled_afterboards(kwg, klv, view, candidates, seed, until, max_rounds,
        workers, schedule, replies, None, encode, score)
}

/// Route a public leaf to a batched evaluator or return `None` to use its
/// native, pre-refill match expectation. Routing happens after all replies
/// have played. It cannot change the physical deal or a simulated move.
pub fn search_optional_afterboards<T: Send>(
    kwg: &crate::movegen::Kwg,
    klv: &crate::klv::Klv,
    view: &View,
    candidates: Vec<Candidate>,
    seed: u64,
    until: std::time::Instant,
    max_rounds: u64,
    workers: &rayon::ThreadPool,
    schedule: RolloutSchedule,
    replies: Option<PublicReplies<'_>>,
    encode: impl Fn(&View, crate::movegen::Action, i32, &Prepared<'_>) -> Option<T> + Sync,
    score: impl FnMut(&[T], std::time::Instant, &mut Vec<f32>) -> bool,
) -> super::Choice {
    search_sampled_afterboards(kwg, klv, view, candidates, seed, until, max_rounds, workers,
        schedule, replies, None, |v,a,s,board,_| encode(v,a,s,board), score)
}

/// Price producer/consumer waits and the fates of branches in complete waves.
pub fn search_profiled_afterboards<T: Send>(
    kwg: &crate::movegen::Kwg,
    klv: &crate::klv::Klv,
    view: &View,
    candidates: Vec<Candidate>,
    seed: u64,
    until: std::time::Instant,
    max_rounds: u64,
    workers: &rayon::ThreadPool,
    schedule: RolloutSchedule,
    replies: Option<PublicReplies<'_>>,
    timing: Option<&PipelineTiming>,
    encode: impl Fn(&View, crate::movegen::Action, i32, &Prepared<'_>) -> T + Sync,
    score: impl FnMut(&[T], std::time::Instant, &mut Vec<f32>) -> bool,
) -> super::Choice {
    search_sampled_afterboards(kwg, klv, view, candidates, seed, until, max_rounds, workers,
        schedule, replies, timing, |v,a,s,board,_| Some(encode(v,a,s,board)), score)
}

/// Give only the final evaluator the next player's sampled rack. Earlier
/// choices, including searched replies, still see each mover's public view.
pub fn search_sampled_afterboards<T: Send>(
    kwg: &crate::movegen::Kwg,
    klv: &crate::klv::Klv,
    view: &View,
    candidates: Vec<Candidate>,
    seed: u64,
    until: std::time::Instant,
    max_rounds: u64,
    workers: &rayon::ThreadPool,
    schedule: RolloutSchedule,
    replies: Option<PublicReplies<'_>>,
    timing: Option<&PipelineTiming>,
    encode: impl Fn(&View, crate::movegen::Action, i32, &Prepared<'_>, &crate::Rack) -> Option<T> + Sync,
    mut score: impl FnMut(&[T], std::time::Instant, &mut Vec<f32>) -> bool,
) -> super::Choice {
    let opponent_moved = schedule.total_plies % 2 == 0;
    race(
        kwg,
        klv,
        view,
        candidates,
        seed,
        until,
        max_rounds,
        workers,
        schedule,
        replies.map_or(Evaluation::Learned, Evaluation::SearchedAfterboards),
        timing,
        None,
        true,
        None,
        None,
        None,
        |state, _, _, last, _, _| {
            last.and_then(|(v, a, s)| {
                debug_assert_eq!(state.turn == 0, opponent_moved);
                encode(&v, a, s, &state.prepared, &state.racks[state.turn])
            })
        },
        |rows, deadline, output, _| {
            if !score(rows, deadline, output) {
                return false;
            }
            if opponent_moved {
                for p in output { *p = 1. - *p; }
            }
            true
        },
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Seat, klv::Klv, movegen::Kwg, referee::Referee};
    use std::time::{Duration, Instant};

    fn late_view() -> View {
        let mut unseen = [0u8; 27];
        for (tile, n) in [(0, 2), (1, 3), (5, 2), (9, 1), (12, 2), (19, 3), (26, 1)] {
            unseen[tile] = n;
        }
        View { board: [0; 225], rack: [0; 27], unseen, opponent_rack_size: 7, scores: [0; 2], scoreless: 0, last: None }
    }

    /// A clocked race stops on evidence or on the clock. When separation thins
    /// the field early, the larger field's stage end must not halve the last
    /// two away with time left: it did on a fifth of the turns of a match.
    #[test]
    #[ignore = "requires CRAB_KWG and CRAB_KLV English NWL23"]
    fn a_clocked_race_leaves_no_time_unused_with_two_moves_live() {
        let read = |key| std::fs::read(std::env::var(key).unwrap()).unwrap();
        let lex = Kwg::from_bytes(&read("CRAB_KWG")).unwrap();
        let klv = Klv::from_bytes(&read("CRAB_KLV")).unwrap();
        let pool = rayon::ThreadPoolBuilder::new().num_threads(4).build().unwrap();
        let grant = Duration::from_millis(300);
        let mut spent = 0;
        for (view, seed) in greedy::bench::roots("high") {
            // The best two and the worst two, which separation removes early.
            let mut field = crate::player::static_field(&lex, &klv, &view, usize::MAX);
            field.drain(2..field.len() - 2);
            let mut trace = RaceTrace { start: Instant::now(), stop: StopReason::Deadline, elapsed: Default::default(),
                cuts: Vec::new(), snis: None, gap_se: 0., finalists: Vec::new(), cancel: None, turn: None };
            deep_field(&lex, &klv, &view, field, seed, trace.start + grant, u64::MAX, &pool, None, Some(&mut trace), None, None);
            if trace.stop == StopReason::Deadline && trace.cuts.iter().any(|c| !c.halving && c.survivors == 0b11) {
                assert!(trace.start.elapsed() >= grant, "stopped at {:?} of {grant:?}", trace.start.elapsed());
                spent += 1;
            }
        }
        assert!(spent > 0, "separation left no pair unresolved");
    }

    /// One of the race's threads is busy elsewhere for three seconds.
    #[test]
    #[ignore = "requires CRAB_KWG and CRAB_KLV English NWL23"]
    fn a_clocked_race_waits_for_no_thread() {
        let read = |key| std::fs::read(std::env::var(key).unwrap()).unwrap();
        let lex = Kwg::from_bytes(&read("CRAB_KWG")).unwrap();
        let klv = Klv::from_bytes(&read("CRAB_KLV")).unwrap();
        lex.word_map();
        let (view, seed) = greedy::bench::roots("high").remove(0);
        let pool = rayon::ThreadPoolBuilder::new().num_threads(2).build().unwrap();
        pool.spawn(|| std::thread::sleep(Duration::from_secs(3)));
        let start = Instant::now();
        let choice = search_deep(&lex, &klv, &view, seed, start + Duration::from_millis(300), u64::MAX, &pool);
        let spent = start.elapsed();
        assert!(choice.rounds > 0, "nothing was played");
        assert!(spent < Duration::from_millis(1500), "came back after {spent:?}");
    }

    #[test]
    fn a_dealer_told_nothing_deals_the_worlds_the_race_always_dealt() {
        let view = late_view();
        let mut dealer = Dealer::new(&view, 77, None);
        assert_eq!(dealer.bag_size(), 7);
        let mut seeds = Rng::new(77);
        let mut pool: Vec<u8> = view.unseen.iter().enumerate()
            .flat_map(|(t, &n)| std::iter::repeat_n(t as u8, usize::from(n))).collect();
        for (rack, draws) in common_openings(&view, 77).take(64) {
            let (expected, order, common) = next_deal(&mut seeds, &mut pool, 7);
            let (dealt, bag, seed) = dealer.next();
            assert_eq!((dealt, bag, seed), (expected, order, common));
            assert_eq!(dealt, rack);
            assert_eq!(bag.iter().rev().copied().map(Some).collect::<Vec<_>>(), draws);
        }

        // Merged case: known_opponent_tiles_join_every_dealt_rack_and_come_from_the_unseen_pool
        {
                let view = late_view();
                let mut kept = [0u8; 27];
                kept[1] = 2;
                kept[19] = 1;
                let mut whole = kept;
                whole[0] = 1;
                whole[12] = 2;
                whole[26] = 1;
                for (known, free) in [(kept, 4), (whole, 0)] {
                    let mut dealer = Dealer::new(&view, 77, Some(known));
                    assert_eq!(dealer.bag_size(), 7);
                    let (mut racks, mut orders) = (std::collections::BTreeSet::new(), std::collections::BTreeSet::new());
                    for _ in 0..256 {
                        let (rack, bag, _) = dealer.next();
                        assert_eq!((super::super::count(&rack), bag.len()), (7, 7));
                        let mut total = rack;
                        for &tile in bag {
                            total[usize::from(tile)] += 1;
                        }
                        // Every world holds the known tiles and uses exactly the unseen pool.
                        assert!((0..27).all(|t| rack[t] >= known[t]) && total == view.unseen);
                        racks.insert(rack);
                        orders.insert(bag.to_vec());
                    }
                    // The rest of the rack is still drawn, and the bag order always is.
                    assert_eq!(racks.len() == 1, free == 0);
                    assert!(orders.len() > 32);
                }
        }

    }

    #[test]
    #[should_panic(expected = "known opponent tiles are not unseen")]
    fn a_known_tile_outside_the_unseen_pool_is_refused() {
        let mut known = [0u8; 27];
        known[9] = 2;
        Dealer::new(&late_view(), 1, Some(known));
    }

    /// Each player drawing from its own end changes which worlds are seen and
    /// not what a move is worth.
    #[test]
    #[ignore = "requires pinned NWL23 KWG and KLV2"]
    fn own_end_draws_keep_every_value_and_clocked_roots_grow_with_time() {
        let read = |key| std::fs::read(std::env::var(key).unwrap()).unwrap();
        let lex = Kwg::from_bytes(&read("CRAB_KWG")).unwrap();
        let klv = Klv::from_bytes(&read("CRAB_KLV")).unwrap();
        let workers = rayon::ThreadPoolBuilder::new().num_threads(4).build().unwrap();
        let far = Instant::now() + Duration::from_secs(3600);
        const WORLDS: u64 = 1536;
        let (mut z2, mut n, mut moved) = (0., 0, 0);
        for band in ["high", "mid", "low"] {
            for (view, seed) in greedy::bench::roots(band).into_iter().take(4) {
                let field = super::super::shortlist(&lex, &klv, &view, 5);
                let run = |own: bool| {
                    let priors = vec![None; field.len()];
                    let draws = if own { Evaluation::SeatDraws } else { Evaluation::Native { root_mp: &priors } };
                    let c = search_batched(&lex, &klv, &view, field.clone(), seed, far, WORLDS, &workers,
                        DEEP, draws, |_, _| (), |_, _, _| unreachable!());
                    field.iter().map(|f| c.candidates.iter().find(|c| c.action == f.action).unwrap().mean).collect::<Vec<_>>()
                };
                for (a, b) in run(false).into_iter().zip(run(true)) {
                    // A line's value lies in 0..=1, so its variance is at most p(1 - p).
                    let p = 0.5 * (a + b);
                    let z = (a - b) / (2. * (p * (1. - p)).max(1e-3) / WORLDS as f64).sqrt();
                    assert!(z.abs() < 5., "{band}: {a} against {b}");
                    z2 += z * z;
                    n += 1;
                    moved += usize::from(a != b);
                }
            }
        }
        println!("own ends: {n} values, {moved} moved, mean z squared {:.3}", z2 / n as f64);
        assert!(moved > n / 2);
        for (view, _) in greedy::bench::roots("mid") {
            let bag = super::super::count(&view.unseen) - view.opponent_rack_size;
            let all = ranked_roots(&lex, &klv, &view, usize::MAX);
            let short = clocked_roots(&lex, &klv, &view, Duration::from_secs(11));
            let long = clocked_roots(&lex, &klv, &view, Duration::from_secs(12));
            assert_eq!(short.len(), all.len().min(64));
            assert_eq!(long.len(), all.len().min(if (8..=30).contains(&bag) { 128 } else { 64 }));
            assert!(long.iter().zip(&all).all(|(a, b)| a.action == b.action));
        }
        let mut opening = View { board: [0; 225], rack: [0; 27], unseen: [2; 27], opponent_rack_size: 7, scores: [0; 2], scoreless: 0, last: None };
        for t in [1, 5, 9, 14, 18, 19, 20] {
            opening.rack[t] = 1;
        }
        let field = clocked_roots(&lex, &klv, &opening, Duration::from_secs(60));
        let keys: std::collections::HashSet<_> = field.iter().map(|c| opening_key(c.action)).collect();
        assert_eq!((field.len(), keys.len()), (64, 64));
    }

    #[test]
    fn opening_transposes_share_a_key_but_distinct_blank_assignments_survive() {
        use crate::movegen::Action;
        // 8D across and H4 down, through the center, with a blank on the second square.
        let word = |vertical: bool, blank: usize| {
            let mut slots = [0; 7];
            for (i, slot) in slots[..5].iter_mut().enumerate() {
                let q = if vertical { (3 + i) * 15 + 7 } else { 7 * 15 + 3 + i };
                *slot = ((q as u16 + 1) << 6) | (u16::from(i == blank) << 5) | i as u16;
            }
            Action::Place(slots)
        };
        let first = word(false, 1);
        assert_eq!(opening_key(first), opening_key(word(true, 1)));
        assert_ne!(opening_key(first), opening_key(word(true, 0)));
        let mut exchange = [0; 27];
        exchange[0] = 1;
        let actions = [first, Action::Pass, word(true, 1), word(true, 0), Action::Exchange(exchange)];
        let mut field: Vec<_> = actions.into_iter().enumerate().map(|(i, action)| Candidate {
            action, score: 0, prior: i as f32, samples: 0, mean: 0.,
        }).collect();
        assert_eq!(retain_distinct_openings(&mut field), [0, 1, 3, 4]);
        assert_eq!(field[0].action, first);
        assert_eq!(field[0].prior, 0.);
    }

    #[test]
    #[ignore = "requires CRAB_KWG and CRAB_KLV English NWL23"]
    fn distinct_opening_field_matches_full_legal_ranking() {
        let read = |key| std::fs::read(std::env::var(key).unwrap()).unwrap();
        let lex = Kwg::from_bytes(&read("CRAB_KWG")).unwrap();
        let klv = Klv::from_bytes(&read("CRAB_KLV")).unwrap();
        let mut game = Referee::new(55256);
        let v = View::of(&game.observation(Seat::First));
        let all = ranked_roots(&lex, &klv, &v, usize::MAX);
        let opening = all.iter().find(|c| matches!(c.action, crate::movegen::Action::Place(_))).unwrap();
        // The same play down, which the ranking leaves out.
        let crate::movegen::Action::Place(mut slots) = opening.action else { unreachable!() };
        for s in slots.iter_mut().take_while(|s| **s != 0) {
            let q = (*s >> 6) - 1;
            *s = ((q % 15 * 15 + q / 15 + 1) << 6) | (*s & 63);
        }
        let mirror = &Candidate { action: crate::movegen::Action::Place(slots), ..opening.clone() };
        assert!(opening_key(mirror.action) == opening_key(opening.action) && !all.iter().any(|c| c.action == mirror.action));
        let supplied = vec![mirror.clone(), opening.clone(),
            all.iter().find(|c| c.action == crate::movegen::Action::Pass).unwrap().clone()];
        let pool = rayon::ThreadPoolBuilder::new().num_threads(1).build().unwrap();
        let (choice, report) = top_two::search(&lex, &klv, &v, supplied, 71,
            Instant::now() + Duration::from_secs(30), 1, &pool, Default::default());
        assert_eq!((choice.rounds, choice.candidates.len()), (1, 2));
        assert!(choice.candidates.iter().any(|c| c.action == mirror.action));
        let pair = report.closest_rival.unwrap();
        assert!(matches!((pair.winner, pair.rival), (0, 2) | (2, 0)));
        game.play(opening.action.try_into().unwrap(), |w| lex.contains_word(w)).unwrap();
        let mut expected = all;
        retain_distinct_openings(&mut expected);
        let field = deep_candidates(&lex, &klv, &v);
        assert!(!field.iter().any(|c| crate::movegen::words::first_play_down(c.action)), "a first play goes across");
        let listed = crate::player::static_field(&lex, &klv, &v, 64);
        assert!(listed.iter().map(|c| c.action).eq(ranked_roots(&lex, &klv, &v, 64).iter().map(|c| c.action)));
        assert_eq!(field.len(), expected.len().min(64));
        for (a, b) in field.iter().zip(expected) {
            assert_eq!((a.action, a.score, a.prior), (b.action, b.score, b.prior));
        }
        let next = View::of(&game.observation(Seat::Second));
        let field = deep_candidates(&lex, &klv, &next);
        let raw = ranked_roots(&lex, &klv, &next, 64);
        assert!(field.iter().map(|c| c.action).eq(raw.iter().map(|c| c.action)));
    }

    #[test]
    fn native_control_subtracts_only_the_sampled_prefix_error() {
        // Four draws ordered high, high, low, low. The D6 estimate after
        // draw two has oversampled high values. Complete coverage cancels.
        let prefix = [0., 1., 2., 2., 2.];
        assert_eq!(world_adjustment(&prefix, 2), -0.5);
        assert_eq!(world_adjustment(&prefix, 0), 0.);
        assert_eq!(world_adjustment(&prefix, 4), 0.);
        assert_eq!(world_adjustment(&prefix, 5), 0.);
        assert_eq!(world_adjustment(&[0., 0.25, 0.5, 0.75, 1.], 2), 0.);
    }

    #[test]
    #[ignore = "requires CRAB_KWG and CRAB_KLV"]
    fn sampled_rack_cutoff_preserves_public_actor_and_physical_refill() {
        let read = |key| std::fs::read(std::env::var(key).unwrap()).unwrap();
        let lex = Kwg::from_bytes(&read("CRAB_KWG")).unwrap();
        let klv = Klv::from_bytes(&read("CRAB_KLV")).unwrap();
        let game = Referee::new(55256);
        let view = View::of(&game.observation(Seat::First));
        let field = super::super::shortlist(&lex,&klv,&view,2);
        let pool = rayon::ThreadPoolBuilder::new().num_threads(2).build().unwrap();
        let deals = common_openings(&view, 983).take(5).collect::<Vec<_>>();
        let mut branches = 0;
        let result = search_sampled_afterboards(&lex,&klv,&view,field.clone(),983,
            Instant::now()+Duration::from_secs(30),5,&pool,
            RolloutSchedule {total_plies:2,batch_size:8,allocation:Allocation::Confidence},
            None,None,|mover,_,_,_,next|Some((mover.rack,*next)),|rows,_,values| {
                for &(mover,next) in rows {
                    let (opponent,draws) = &deals[branches/field.len()];
                    let used = field[branches%field.len()].action.consumed();
                    let mut held:crate::Rack = std::array::from_fn(|i| view.rack[i]-used[i]);
                    for tile in draws.iter().take(used.iter().map(|&t|usize::from(t)).sum()).flatten() {
                        held[usize::from(*tile)] += 1;
                    }
                    assert_eq!((mover,next),(*opponent,held));
                    values.push(0.75);
                    branches+=1;
                }
                true
            });
        assert_eq!(branches,10);
        assert!(result.candidates.iter().all(|c| c.mean==0.25 && c.samples==5));
    }

    #[test]
    #[ignore = "requires CRAB_KWG and CRAB_KLV"]
    fn corrected_confidence_cut_preserves_native_returns() {
        let resource = |name| std::fs::read(std::env::var(name).unwrap()).unwrap();
        let kwg = Kwg::from_bytes(&resource("CRAB_KWG")).unwrap();
        let klv = Klv::from_bytes(&resource("CRAB_KLV")).unwrap();
        let game = Referee::new(55256);
        let view = View::of(&game.observation(Seat::First));
        let mut field = super::super::shortlist(&kwg, &klv, &view, 1);
        let pass = crate::movegen::Action::Pass;
        assert_ne!(field[0].action, pass);
        field.push(Candidate { action: pass, score: 0, prior: 0., mean: 0., samples: 0 });
        let workers = rayon::ThreadPoolBuilder::new().num_threads(1).build().unwrap();
        let run = |delta: &[f32], rounds| search_batched(
            &kwg, &klv, &view, field.clone(), 71, Instant::now() + Duration::from_secs(30),
            rounds, &workers,
            RolloutSchedule { batch_size: 64, total_plies: 5, allocation: Allocation::SuccessiveHalving },
            Evaluation::RootCorrection(delta), |_, _| (), |_, _, _| unreachable!(),
        );
        let raw = run(&[0., 0.], 24);
        let corrected = run(&[-0.8, 0.8], u64::MAX);
        assert_eq!(raw.action, field[0].action);
        assert_eq!(corrected.rounds, 24);
        assert_eq!(corrected.action, pass);
        for c in corrected.candidates {
            let reference = raw.candidates.iter().find(|r| r.action == c.action).unwrap();
            assert_eq!(c.mean.to_bits(), reference.mean.to_bits());
        }
    }

    #[test]
    #[ignore = "requires CRAB_KWG and CRAB_KLV"]
    fn public_reply_uses_opponent_view_and_bypasses_settlement() {
        use std::sync::atomic::Ordering::Relaxed;
        let read = |name| std::fs::read(std::env::var(name).unwrap()).unwrap();
        let lex = Kwg::from_bytes(&read("CRAB_KWG")).unwrap();
        let klv = Klv::from_bytes(&read("CRAB_KLV")).unwrap();
        let game = Referee::new(55256);
        let mut view = View::of(&game.observation(Seat::First));
        let field = deep_candidates(&lex, &klv, &view);
        let root = field.iter().find(|c| c.score > 0).unwrap().clone();
        let pool = rayon::ThreadPoolBuilder::new().num_threads(1).build().unwrap();
        let until = Instant::now() + Duration::from_secs(30);
        let schedule = RolloutSchedule { total_plies: 2, batch_size: 32, allocation: Allocation::Confidence };
        let timing = PipelineTiming::default();
        let reply = search_profiled_afterboards(&lex, &klv, &view, vec![root.clone()], 7,
            until, 4, &pool, schedule, None, Some(&timing),
            |v, a, _, board| {
                assert_eq!(v.scores, [0, root.score]);
                let mut after = v.board;
                if let crate::movegen::Action::Place(slots) = a {
                    for (sq, t) in crate::lanes::placed_tiles(&slots) { after[sq] = t; }
                }
                assert_eq!(board.cells[0].map(|c| c.tile), after);
                0.75
            }, |rows, _, out| { out.extend_from_slice(rows); true });
        assert_eq!((reply.rounds, reply.candidates[0].mean), (4, 0.25));
        assert_eq!(timing.committed_neural.load(Relaxed), 4);
        assert_eq!(timing.committed_terminal.load(Relaxed), 0);
        let mut waves=0;
        let aborted=search_profiled_afterboards(&lex,&klv,&view,vec![root.clone()],7,
            until,4,&pool,schedule,None,Some(&timing),|_,_,_,_|0.75,|rows,_,out|{
                waves+=1;
                out.extend_from_slice(rows);
                waves==1
            });
        assert_eq!(aborted.rounds,1);
        assert_eq!(timing.committed_neural.load(Relaxed),5);

        // A pass at five scoreless turns settles immediately, before a reply.
        view.scoreless = 5;
        view.scores = [250, 0];
        let pass = super::Candidate { action: crate::movegen::Action::Pass, score: 0, ..root };
        let settled = search_profiled_afterboards(&lex, &klv, &view, vec![pass], 7,
            until, 4, &pool, schedule, None, Some(&timing), |_, _, _, _| -> () { panic!("encoded terminal") },
            |_, _, _| panic!("scored terminal"));
        assert_eq!((settled.rounds, settled.candidates[0].mean), (4, 1.));
        assert_eq!(timing.committed_terminal.load(Relaxed),4);
    }

    #[test]
    #[ignore = "requires CRAB_KWG and CRAB_KLV"]
    fn searched_value_leaves_share_the_carried_rack_and_public_reply_policy() {
        use super::super::midgame::{ReplySearch, decision};
        use crate::belief::{Settings, history::History};
        let read = |key| std::fs::read(std::env::var(key).unwrap()).unwrap();
        let lex = Kwg::from_bytes(&read("CRAB_KWG")).unwrap();
        let klv = Klv::from_bytes(&read("CRAB_KLV")).unwrap();
        let mut game = Referee::new(55256);
        let opening = View::of(&game.observation(Seat::First));
        let root = super::super::static_choice(&lex, &klv, &opening);
        game.play(root.action.try_into().unwrap(), |w| lex.contains_word(w)).unwrap();
        let obs = game.observation(Seat::Second);
        let view = View::of(&obs);
        let until = Instant::now() + Duration::from_secs(30);
        let mut history = History::new(Settings { max_racks: 16, ..Default::default() }, 91);
        let belief = history.posterior(&lex, &klv, &obs, until).unwrap().unwrap();
        let seed = 431;
        let mut rng = Rng::new(seed);
        let racks: Vec<_> = (0..4).map(|_| {
            let rack = belief.sample(&mut rng).unwrap();
            super::super::draw_bag(&view.unseen, &rack, &mut rng);
            rng.next();
            rack
        }).collect();
        let field = super::super::shortlist(&lex, &klv, &view, 2);
        let workers = rayon::ThreadPoolBuilder::new().num_threads(2).build().unwrap();
        let schedule = RolloutSchedule { total_plies: 2, batch_size: 8, allocation: Allocation::Confidence };
        let mut leaves = 0;
        let graded = search_counterplay_afterboards(&lex, &klv, &view, field.clone(), seed, until, 4,
            &workers, schedule,
            Some(PublicReplies { policy: ReplySearch::Counterplay, belief: Some(&belief) }),
            |v, action, score, _| (v.clone(), action, score),
            |rows, _, out| {
                for (v, a, score) in rows {
                    let world = leaves / 2;
                    assert_eq!(v.rack, racks[world]);
                    let s = Rng::new((seed ^ 0x40c309d4deaf9ef5).wrapping_add(world as u64)).next();
                    assert_eq!(decision(&lex, &klv, v, s, until, ReplySearch::Counterplay), Some((*a,*score)));
                    out.push(0.75);
                    leaves += 1;
                }
                true
            });
        assert_eq!((graded.rounds, leaves), (4, 8));
        assert!(graded.candidates.iter().all(|c| c.samples == 4 && c.mean == 0.25));

        let mut target = view.board;
        let crate::movegen::Action::Place(slots) = field[0].action else { panic!("expected a placement") };
        for (square, tile) in crate::lanes::placed_tiles(&slots) { target[square] = tile; }
        let route = |enabled| {
            let mut encoded = 0;
            let choice = search_optional_afterboards(&lex, &klv, &view, field.clone(), seed, until, 4,
                &workers, schedule,
                Some(PublicReplies { policy: ReplySearch::Counterplay, belief: Some(&belief) }),
                |v, _, _, _| (enabled && v.board == target).then_some(()),
                |rows, _, out| {
                    encoded += rows.len();
                    out.resize(rows.len(), 0.75);
                    true
                });
            assert_eq!(encoded, if enabled { 4 } else { 0 });
            choice
        };
        let native = route(false);
        let mixed = route(true);
        for c in mixed.candidates {
            let baseline = native.candidates.iter().find(|x| x.action == c.action).unwrap();
            assert_eq!(c.samples, 4);
            assert_eq!(c.mean, if c.action == field[0].action { 0.25 } else { baseline.mean });
        }
    }

    #[test]
    #[ignore = "requires CRAB_KWG and CRAB_KLV"]
    fn six_ply_native_state_matches_settlement_features() {
        let resource = |name| std::fs::read(std::env::var(name).unwrap()).unwrap();
        let kwg = Kwg::from_bytes(&resource("CRAB_KWG")).unwrap();
        let klv = Klv::from_bytes(&resource("CRAB_KLV")).unwrap();
        let game = Referee::new(55256);
        let view = View::of(&game.observation(Seat::First));
        let roots = ranked_roots(&kwg, &klv, &view, 64);
        let workers = rayon::ThreadPoolBuilder::new().num_threads(1).build().unwrap();
        // Nonzero weights on every feature include final board openness and
        // both kept-leave values as well as the post-refill rack features.
        let weights = std::array::from_fn(|i| (i as f64 + 1.) / 20.);
        let seed = 147;
        let result = search_deep_calibrated(&kwg, &klv, &view, seed,
            Instant::now() + Duration::from_secs(30), 1, &workers, Some(&weights));
        assert_eq!(result.rounds, 1);
        let labels = joint::six_ply_samples(&kwg, &klv, &view, &roots, seed);
        for (root, (leaf, terminal, scores)) in roots.iter().zip(labels) {
            let expected = if terminal {
                (1. + f64::from((scores[0] - scores[1]).signum())) / 2.
            } else {
                let (x, _) = leaf.unwrap();
                let z: f64 = x.iter().zip(weights).map(|(a, b)| a * b).sum();
                1. / (1. + (-z).exp())
            };
            let scored = result.candidates.iter().find(|c| c.action == root.action).unwrap();
            assert_eq!(scored.mean.to_bits(), expected.to_bits());
        }
    }

    #[test]
    #[ignore = "requires CRAB_KWG and CRAB_KLV"]
    fn six_ply_cutoff_batches_common_worlds() {
        let resource = |name| std::fs::read(std::env::var(name).unwrap()).unwrap();
        let kwg = Kwg::from_bytes(&resource("CRAB_KWG")).unwrap();
        let klv = Klv::from_bytes(&resource("CRAB_KLV")).unwrap();
        let game = Referee::new(55256);
        let view = View::of(&game.observation(Seat::First));
        let candidates = super::super::shortlist(&kwg, &klv, &view, 64);
        assert_eq!(candidates.len(), 64);
        let workers = rayon::ThreadPoolBuilder::new()
            .num_threads(2)
            .build()
            .unwrap();
        let horizon = Instant::now() + Duration::from_secs(30);
        let mut batches = Vec::new();
        let found = search_batched(
            &kwg,
            &klv,
            &view,
            candidates.clone(),
            71,
            horizon,
            5,
            &workers,
            RolloutSchedule {
                batch_size: 256,
                total_plies: 6,
                allocation: Allocation::SuccessiveHalving,
            },
            Evaluation::Learned,
            |leaf, _| {
                assert_eq!((leaf.next, leaf.present), (0, [1, 1]));
                super::super::match_expectation::value(leaf.baseline, leaf.bag.into(), 0, false)
                    as f32
            },
            |rows, _, output| {
                batches.push(rows.len());
                output.extend_from_slice(rows);
                true
            },
        );
        assert_eq!(batches, [64, 256]);
        let serial = super::super::search_fixed_scored(
            &kwg,
            &klv,
            &view,
            5,
            5,
            71,
            candidates,
            super::super::FixedObjective::MatchExpectation,
        );
        for c in found.candidates {
            let want = serial
                .candidates
                .iter()
                .find(|r| r.action == c.action)
                .unwrap();
            assert_eq!(c.samples, 5);
            assert!((c.mean - want.mean).abs() <= f64::from(f32::EPSILON));
        }
    }

    #[test]
    #[ignore = "requires CRAB_KWG and CRAB_KLV"]
    fn deep_branches_match_serial_common_worlds() {
        let resource = |name| std::fs::read(std::env::var(name).unwrap()).unwrap();
        let kwg = Kwg::from_bytes(&resource("CRAB_KWG")).unwrap();
        let klv = Klv::from_bytes(&resource("CRAB_KLV")).unwrap();
        let mut game = Referee::new(55256);
        for ply in 0..30 {
            let seat = if ply % 2 == 0 {
                Seat::First
            } else {
                Seat::Second
            };
            let obs = game.observation(seat);
            if obs.public.terminal {
                break;
            }
            let view = View::of(&obs);
            if obs.bag_size > 0 && (ply % 4 == 0 || obs.bag_size < 8) {
                // Include pass and exchanges in addition to the strongest placements.
                let mut candidates = super::super::shortlist(&kwg, &klv, &view, 4);
                crate::movegen::nonplacements(view.rack, obs.bag_size, |action| {
                    if candidates.iter().any(|r| r.action == action) {
                        return;
                    }
                    if action == crate::movegen::Action::Pass || candidates.len() < 6 {
                        candidates.push(Candidate {
                            action,
                            score: 0,
                            prior: 0.,
                            samples: 0,
                            mean: 0.,
                        });
                    }
                });
                let priors = vec![None; candidates.len()];
                let serial = super::super::search_fixed_scored(
                    &kwg,
                    &klv,
                    &view,
                    5,
                    5,
                    71,
                    candidates.clone(),
                    super::super::FixedObjective::WinCurve { ends_empty: obs.bag_size >= 8 },
                );
                for c in &mut candidates {
                    c.samples = 11;
                    c.mean = 0.25;
                }
                let mut previous = None;
                for threads in [1, 3] {
                    let workers = rayon::ThreadPoolBuilder::new()
                        .num_threads(threads)
                        .build()
                        .unwrap();
                    let found = search_batched(
                        &kwg,
                        &klv,
                        &view,
                        candidates.clone(),
                        71,
                        Instant::now() + Duration::from_secs(30),
                        5,
                        &workers,
                        RolloutSchedule {
                            batch_size: 8,
                            total_plies: 6,
                            allocation: Allocation::SuccessiveHalving,
                        },
                        Evaluation::Native { root_mp: &priors },
                        |_, _| (),
                        |_, _, _| panic!("native scorer invoked CUDA"),
                    );
                    assert_eq!(found.rounds, 5);
                    let mut results = Vec::new();
                    for c in found.candidates {
                        let want = serial
                            .candidates
                            .iter()
                            .find(|r| r.action == c.action)
                            .unwrap();
                        assert_eq!(c.samples, 5);
                        assert!(
                            (c.mean - want.mean).abs() < 1e-14,
                            "ply {ply}, {:?}",
                            c.action
                        );
                        results.push((c.action, c.mean.to_bits()));
                    }
                    if let Some(expected) = previous {
                        assert_eq!(results, expected);
                    }
                    previous = Some(results);
                }
            }
            let choice = super::super::static_choice(&kwg, &klv, &view);
            game.play(choice.action.try_into().unwrap(), |w| kwg.contains_word(w))
                .unwrap();
        }
    }
}

#[cfg(test)]
mod snis_replay_tests {
    /// SNIS gates 1, 2 and 6 on crab-deep-v2 at fixed work. One line per
    /// root and mode: the field digest (actions, samples, mean bits) and the
    /// SNIS report. CRAB_GATE_MODES (default racknet,snis-unit,bayesian),
    /// CRAB_GATE_WORLDS (512), CRAB_GATE_ROOTS (12), CRAB_GATE_THREADS (6).
    /// snis-unit must print racknet's digest; a mode must print the same
    /// digest at every thread count.
    #[test]
    #[ignore = "requires CRAB_KWG and CRAB_KLV English NWL23"]
    fn snis_gates_on_deep_v2() {
        crate::belief::multiset::install_from_env();
        use crate::{Seat, belief::RackBelief, klv::Klv, movegen::Kwg, player::{View, shortlist, searched_settlement::Deals}, referee::Referee};
        use std::time::{Duration, Instant};
        let read = |key| std::fs::read(std::env::var(key).unwrap()).unwrap();
        let lex = Kwg::from_bytes(&read("CRAB_KWG")).unwrap();
        let klv = Klv::from_bytes(&read("CRAB_KLV")).unwrap();
        let env = |key: &str, default: u64| std::env::var(key).map_or(default, |v| v.parse().unwrap());
        let modes: Vec<RackBelief> = std::env::var("CRAB_GATE_MODES").unwrap_or("racknet,snis-unit,bayesian".into())
            .split(',').map(|m| m.parse().unwrap()).collect();
        let workers = rayon::ThreadPoolBuilder::new().num_threads(env("CRAB_GATE_THREADS", 6) as usize).build().unwrap();
        let (worlds, roots) = (env("CRAB_GATE_WORLDS", 512), env("CRAB_GATE_ROOTS", 12));
        let mut done = 0;
        for game_seed in 0..64u64 {
            let mut game = Referee::new(4100 + game_seed);
            for ply in 0..40u64 {
                let obs = game.observation(if ply % 2 == 0 { Seat::First } else { Seat::Second });
                if obs.bag_size < 8 || obs.public.terminal { break }
                let view = View::of(&obs);
                // A few roots per game, spread over the bag bands.
                if ply % 5 == 3 && done < roots {
                    let band = if obs.bag_size >= 15 { "15+" } else { "8-14" };
                    let kind = view.last.as_ref().map_or("none", |l| match l.seen {
                        crate::belief::Seen::Place(..) => "place", crate::belief::Seen::Exchange(_) => "exchange", _ => "pass" });
                    for &mode in &modes {
                        let seed = 31 * game_seed + ply;
                        // CRAB_GATE_MS: a fixed clock per root instead of fixed work (gate 5).
                        let clock = std::env::var("CRAB_GATE_MS").ok().map(|v| Duration::from_millis(v.parse().unwrap()));
                        let started = Instant::now();
                        let until = started + clock.unwrap_or(Duration::from_secs(3600));
                        let deals = Deals::with_belief(&lex, &klv, &view, mode, seed, until);
                        let (choice, trace) = super::search_deep_traced_with_deals(
                            &lex, &klv, &view, seed, until, if clock.is_some() { u64::MAX } else { worlds }, &workers, None, deals.as_ref());
                        let field: Vec<_> = choice.candidates.iter().map(|c| (c.action, c.samples, c.mean.to_bits())).collect();
                        let digest = format!("{field:?}").bytes().fold(0xcbf29ce484222325u64, |h, b| (h ^ u64::from(b)).wrapping_mul(0x100000001b3));
                        eprintln!("gate root={game_seed}/{ply} band={band} kind={kind} mode={mode} belief={} digest={digest:016x} choice={:?} rounds={} ms={:.1} {}",
                            deals.is_some(), choice.action, choice.rounds, started.elapsed().as_secs_f64() * 1e3,
                            trace.snis.map_or(String::new(), |r| r.to_string()));
                    }
                    done += 1;
                }
                let top = shortlist(&lex, &klv, &view, 1).remove(0);
                game.play(top.action.try_into().unwrap(), |w| lex.contains_word(w)).unwrap();
            }
            if done >= roots { break }
        }
    }

    /// An old-style record's `bayesian` seat must replay exactly as main
    /// played it: the blocking posterior, unweighted means, the same deals.
    /// Every rollout reads static equity and the win curve, so a new fit of
    /// either changes the golden digest. This one was recorded on 903c3d5e, the
    /// first tree with the letter corrections.
    #[test]
    #[ignore = "requires CRAB_KWG and CRAB_KLV English NWL23; golden digest from main"]
    fn old_bayesian_records_replay_on_the_blocking_path() {
        use crate::{Seat, belief::RackBelief, klv::Klv, movegen::Kwg, player::{View, shortlist, searched_settlement::Deals}, referee::Referee};
        use std::time::{Duration, Instant};
        const MAIN_DIGEST: &str = "6bb147fecda9bbc0";
        let mode: [RackBelief; 2] = serde_json::from_str(r#"[{"bayesian":3.0},"uniform"]"#).unwrap();
        assert!(!mode[0].weighted());
        let read = |key| std::fs::read(std::env::var(key).unwrap()).unwrap();
        let lex = Kwg::from_bytes(&read("CRAB_KWG")).unwrap();
        let klv = Klv::from_bytes(&read("CRAB_KLV")).unwrap();
        let workers = rayon::ThreadPoolBuilder::new().num_threads(2).build().unwrap();
        let mut game = Referee::new(73);
        let mut digest = String::new();
        for ply in 0..16u64 {
            let obs = game.observation(if ply % 2 == 0 { Seat::First } else { Seat::Second });
            if obs.bag_size < 15 || obs.public.terminal { break }
            let view = View::of(&obs);
            let until = Instant::now() + Duration::from_secs(600);
            let deals = Deals::with_belief(&lex, &klv, &view, mode[0], 11 + ply, until);
            if deals.is_some() {
                let (choice, _) = super::search_deep_traced_with_deals(
                    &lex, &klv, &view, 11 + ply, until, 32, &workers, None, deals.as_ref());
                let field: Vec<_> = choice.candidates.iter().map(|c| (c.action, c.samples, c.mean.to_bits())).collect();
                digest.push_str(&format!("{ply}:{field:?};"));
            }
            let top = shortlist(&lex, &klv, &view, 1).remove(0);
            game.play(top.action.try_into().unwrap(), |w| lex.contains_word(w)).unwrap();
        }
        assert!(!digest.is_empty(), "no position used the belief");
        let hash = digest.bytes().fold(0xcbf29ce484222325u64, |h, b| (h ^ u64::from(b)).wrapping_mul(0x100000001b3));
        let hash = format!("{hash:016x}");
        assert!(!MAIN_DIGEST.is_empty(), "record main's digest: {hash}");
        assert_eq!(hash, MAIN_DIGEST);
    }
}
