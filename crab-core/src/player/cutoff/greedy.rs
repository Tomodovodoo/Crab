//! Score native greedy branches in a bounded set of device slots. Search owns the correspondence
//! between each returned value and its physical world and root move.
use super::{
    Allocation, Candidate, Evaluation, PipelineTiming, Prepared, RolloutSchedule, View, race,
};
use crate::{Rack, klv::Klv, movegen::Kwg};
use std::time::Instant;

/// Public actions in chronological order. Exchange identities are private.
#[derive(Clone, Copy, Default, Debug, PartialEq, Eq)]
pub enum LeafMove {
    #[default]
    Missing,
    Pass,
    Exchange(u8),
    Place([u16; 7], i32),
}

impl LeafMove {
    pub fn from_action(action: crate::movegen::Action, points: i32) -> Self {
        match action {
            crate::movegen::Action::Place(slots) => Self::Place(slots, points),
            crate::movegen::Action::Exchange(r) => Self::Exchange(r.iter().sum()),
            crate::movegen::Action::Pass => Self::Pass,
        }
    }
}

#[derive(Default, Clone, Copy)]
pub(super) struct BranchHistory {
    pub moves: [LeafMove; 2],
    pub exchanges: [u16; 2],
}

impl BranchHistory {
    pub fn push(&mut self, seat: usize, action: crate::movegen::Action, score: i32) {
        let mv = LeafMove::from_action(action, score);
        self.moves = [self.moves[1], mv];
        self.exchanges[seat] += u16::from(matches!(mv, LeafMove::Exchange(_)));
    }
}

#[derive(Clone, Copy)]
pub struct Leaf<'a, 'k> {
    /// A chooser row masks the other seat's rack even when the candidate empties the bag.
    pub public_choice: bool,
    pub scores: [i32; 2],
    pub history: [LeafMove; 2],
    pub exchanges: [u16; 2],
    pub board: &'a [u8; 225],
    pub prepared: &'a Prepared<'k>,
    pub kept: [Rack; 2],
    pub unassigned: Rack,
    pub margin: i16,
    pub bag: u8,
    pub scoreless: u8,
    pub native_mp: f32,
    pub native_spread: f32,
}

/// A submit copies the rows before returning. Collect is called once after ready.
/// All values are terminal match points from the last mover's perspective.
pub trait Scorer<T> {
    /// Scores stay independent of packet neighbors at a given power-of-two
    /// shape. Keep each original request intact unless the scorer opts in.
    fn can_pack_by_shape(&self) -> bool { false }
    fn submit(&mut self, slot: usize, rows: &[T]) -> Result<(), String>;
    fn ready(&mut self, slot: usize) -> Result<bool, String>;
    /// A deadline-bounded device notification. On timeout the transfer stays outstanding.
    fn wait_ready(&mut self, _slot: usize, _until: Instant) -> Result<bool, String> {
        Err("this scorer does not support event waits".into())
    }
    fn collect(&mut self, slot: usize, values: &mut Vec<f32>) -> Result<(), String>;
    /// Reset the per-turn device clock. A scorer without one ignores the call.
    fn begin_turn_timing(&mut self) {}
    /// Device microseconds and timed batches collected since the last reset.
    fn turn_device_timing(&self) -> (u64, u64) {
        (0, 0)
    }
}

#[derive(Clone, Copy, Debug)]
pub enum HostOperation {
    Submit(usize),
    Collect,
}

/// Nanoseconds since this search started. For Collect, begin_ns is when the host
/// first observed completion. A collect without a matching submit drained an older turn.
#[derive(Debug)]
pub struct HostEvent {
    pub slot: usize,
    pub operation: HostOperation,
    pub begin_ns: u64,
    pub end_ns: u64,
}

/// Observe a physical cutoff query, its root candidate, realized plies and draw seed.
pub type CutoffObserver = Observe<'static>;
/// The same for one search, with what that search borrows.
pub type Observe<'a> = dyn Fn(Leaf<'_, '_>, &Candidate, usize, u64) + Send + Sync + 'a;

/// Keep this alongside the device scorer across turns. A late completion is
/// collected before that slot can be reused, even after the old search returned.
pub struct Slots<S> {
    pub cutoff_observer: Option<std::sync::Arc<CutoffObserver>>,
    pub depth_rounds: Vec<reply::DepthRound>,
    /// The last raced turn's allocation, or None after a halving search.
    pub race: Option<RaceReport>,
    pub root_exchanges: [u16; 2],
    pub paired_stopping: bool,
    /// Tiles the opponent is known to hold. Every sampled world deals them to
    /// the opponent and draws the rest of its rack from the remaining unseen
    /// tiles. A playing actor leaves this empty; a label generator may price a
    /// row whose input already shows the opponent's kept leave.
    pub known_opponent: Option<Rack>,
    /// Prepared once per playing turn, shared by every root deal stream.
    pub root_belief: Option<std::sync::Arc<crate::belief::RootBelief>>,
    /// Successive halving only. Some(true) keeps field index 0 among the
    /// survivors of every cut before the final two; Some(false) records threats
    /// without acting. None is the default search. Set before each search.
    pub leader_guard: Option<bool>,
    /// What the last halving search saw of field index 0 under `leader_guard`.
    pub leader_cuts: LeaderCuts,
    pub control: ControlStats,
    /// The last search's world weighting under a weighted belief.
    pub snis: Option<crate::belief::snis::Report>,
    scorer: S,
    busy: Vec<bool>,
    event_wait: bool,
    trace: Option<Vec<HostEvent>>,
}

impl<S> Slots<S> {
    pub fn new(scorer: S) -> Self {
        Self::with_slots(scorer, 2, false).unwrap()
    }

    pub fn with_slots(scorer: S, count: usize, event_wait: bool) -> Result<Self, String> {
        if !(2..=4).contains(&count) {
            return Err("expected two to four device slots".into());
        }
        Ok(Self {
            scorer,
            cutoff_observer: None,
            depth_rounds: Vec::new(),
            race: None,
            root_exchanges: [0; 2],
            paired_stopping: false,
            known_opponent: None,
            root_belief: None,
            leader_guard: None,
            leader_cuts: LeaderCuts::default(),
            control: ControlStats::default(),
            snis: None,
            busy: vec![false; count],
            event_wait,
            trace: None,
        })
    }

    pub fn trace_host_events(&mut self) {
        self.trace.get_or_insert_with(Vec::new).clear();
    }

    pub fn host_events(&self) -> &[HostEvent] {
        self.trace.as_deref().unwrap_or_default()
    }

    /// Used by diagnostics that inspect the device without changing pending transfers.
    pub fn scorer_mut(&mut self) -> &mut S {
        &mut self.scorer
    }

    pub fn scorer(&self) -> &S {
        &self.scorer
    }
}

/// A D4 bundle may use the same pre-refill value at D2 near depletion.
#[derive(Clone, Copy)]
pub enum Horizon {
    Two,
    Six,
    FourFromBag(usize),
    /// A fixed number of plies at every bag, for offline depth studies.
    Plies(usize),
}

impl Horizon {
    /// With 29 or more tiles, four plays of seven cannot empty the bag.
    pub const DEFAULT_D4_MIN_BAG: usize = 29;

    pub fn plies(self, bag: usize) -> usize {
        match self {
            Self::Six => 6,
            Self::Plies(n) => n,
            Self::FourFromBag(minimum) if bag >= minimum => 4,
            _ => 2,
        }
    }
}

#[derive(Clone, Copy)]
pub enum Valuation {
    /// Nonterminal empty-bag cutoffs use a WDL proof when the node cap permits.
    /// With zero nodes the branch keeps the native cutoff and is counted as such.
    Model { empty_nodes: u64 },
    /// Also score nonterminal empty-bag leaves. In these rows both racks are
    /// known and `kept` holds the actual racks in [last mover, next mover] order.
    ModelWithEmptyLeaves,
    /// The same, and crab-deep-v2's curve has its share in the value of each
    /// cutoff (`judges::curve_share`). Only for greedy replies, whose lines
    /// are crab-deep-v2's own.
    BothJudges,
    /// Diagnostic only. Continue the physical branch on its untouched draw stream
    /// and price it with the native scalar at this total horizon.
    NativeReference { total_plies: usize },
}

impl Valuation {
    /// Whether the net also scores the cutoffs with an empty bag.
    pub(super) fn scores_empty(self) -> bool {
        matches!(self, Self::ModelWithEmptyLeaves | Self::BothJudges)
    }
}

pub(super) struct InFlight<'a, T> {
    pub(super) paired_stopping: bool,
    scorer: &'a mut dyn Scorer<T>,
    busy: &'a mut [bool],
    event_wait: bool,
    origin: Instant,
    trace: Option<&'a mut Vec<HostEvent>>,
    pub(super) valuation: Valuation,
    pub(super) error: Option<String>,
    /// The streamed search's world weighting under a weighted belief.
    pub(super) snis: Option<crate::belief::snis::Report>,
}

impl<T> InFlight<'_, T> {
    /// Only the coordinating thread polls. Rollout workers stay available to Rayon.
    pub(super) fn drain(
        &mut self,
        slot: usize,
        until: Instant,
        out: &mut Vec<f32>,
    ) -> Result<bool, String> {
        out.clear();
        if !self.busy[slot] {
            return Ok(true);
        }
        if Instant::now() >= until {
            return Ok(false);
        }
        crate::profile_scope!(WaitDevice);
        if self.event_wait {
            if !self.scorer.wait_ready(slot, until)? {
                return Ok(false);
            }
        } else {
            while !self.scorer.ready(slot)? {
                if Instant::now() >= until {
                    return Ok(false);
                }
                std::thread::yield_now();
            }
        }
        let observed = Instant::now();
        if observed >= until {
            return Ok(false);
        }
        crate::profiled!(Collect, self.scorer.collect(slot, out))?;
        self.busy[slot] = false;
        self.record(slot, HostOperation::Collect, observed);
        Ok(Instant::now() < until)
    }

    pub(super) fn submit(&mut self, slot: usize, rows: &[T]) -> Result<(), String> {
        debug_assert!(!self.busy[slot]);
        let start = self.trace.is_some().then(Instant::now);
        crate::profile_scope!(Submit);
        self.scorer.submit(slot, rows)?;
        self.busy[slot] = true;
        if let Some(start) = start {
            self.record(slot, HostOperation::Submit(rows.len()), start);
        }
        Ok(())
    }

    fn record(&mut self, slot: usize, operation: HostOperation, begin: Instant) {
        if let Some(trace) = &mut self.trace {
            trace.push(HostEvent {
                slot,
                operation,
                begin_ns: (begin - self.origin).as_nanos() as u64,
                end_ns: self.origin.elapsed().as_nanos() as u64,
            });
        }
    }
}

/// Fixed work preserves every admitted sibling. Timed search halves the field
/// on the clock and prices the last two on paired deals up to the turn deadline.
pub fn search<T: Send, S: Scorer<T>>(
    kwg: &Kwg,
    klv: &Klv,
    view: &View,
    field: Vec<Candidate>,
    seed: u64,
    until: Instant,
    rounds: u64,
    workers: &rayon::ThreadPool,
    horizon: Horizon,
    batch: usize,
    valuation: Valuation,
    slots: &mut Slots<S>,
    timing: &PipelineTiming,
    encode: impl Fn(Leaf<'_, '_>) -> T + Sync,
) -> Result<crate::player::Choice, String> {
    search_inner(kwg, klv, view, field, seed, until, rounds, workers, horizon, batch,
        valuation, slots, timing, Evaluation::Learned, encode)
}

/// Adaptive CPU/GPU search. Device values have the same ordering and
/// last-mover orientation as in `search`.
pub fn search_top_two<T: Send, S: Scorer<T>>(
    kwg: &Kwg, klv: &Klv, view: &View, field: Vec<Candidate>, seed: u64,
    until: Instant, limit: u64, workers: &rayon::ThreadPool, horizon: Horizon, batch: usize,
    valuation: Valuation, slots: &mut Slots<S>, timing: &PipelineTiming,
    options: super::top_two::Options<'_>, encode: impl Fn(Leaf<'_, '_>) -> T + Sync,
) -> Result<(crate::player::Choice, super::top_two::Report), String> {
    let report = std::sync::OnceLock::new();
    let choice = search_inner(kwg, klv, view, field, seed, until, limit, workers, horizon,
        batch, valuation, slots, timing, Evaluation::TopTwo(options, &report), encode)?;
    Ok((choice, report.into_inner().expect("leaf allocator produced its receipt")))
}

/// Halve the surviving field after each equal-work tranche. All siblings in
/// a stage see the same worlds and survivors keep their earlier observations.
pub fn search_fixed_halving<T: Send, S: Scorer<T>>(
    kwg: &Kwg, klv: &Klv, view: &View, field: Vec<Candidate>, seed: u64,
    until: Instant, cap: u64, workers: &rayon::ThreadPool, horizon: Horizon,
    batch: usize, valuation: Valuation, slots: &mut Slots<S>, timing: &PipelineTiming,
    encode: impl Fn(Leaf<'_, '_>) -> T + Sync,
) -> Result<crate::player::Choice, String> {
    search_inner(kwg, klv, view, field, seed, until, cap, workers, horizon, batch,
        valuation, slots, timing, Evaluation::FixedHalving(cap), encode)
}

fn search_inner<T: Send, S: Scorer<T>>(
    kwg: &Kwg, klv: &Klv, view: &View, field: Vec<Candidate>, seed: u64,
    until: Instant, rounds: u64, workers: &rayon::ThreadPool, horizon: Horizon, batch: usize,
    valuation: Valuation, slots: &mut Slots<S>, timing: &PipelineTiming,
    evaluation: Evaluation<'_>, encode: impl Fn(Leaf<'_, '_>) -> T + Sync,
) -> Result<crate::player::Choice, String> {
    let bag = view
        .unseen
        .iter()
        .map(|&count| usize::from(count))
        .sum::<usize>()
        - view.opponent_rack_size;
    // The two-arm allocator has no weighted tables; every other greedy
    // search streams through `race`, which weighs its worlds.
    if slots.root_belief.as_ref().is_some_and(|b| b.weighted()) && matches!(evaluation, Evaluation::TopTwo(..)) {
        return Err("a weighted rack belief needs successive halving, not the top-two allocator".into());
    }
    slots.snis = None;
    let depth = horizon.plies(bag);
    if let Valuation::NativeReference { total_plies } = valuation {
        assert!(total_plies >= depth);
    }
    let schedule = RolloutSchedule {
        batch_size: batch,
        total_plies: depth,
        allocation: Allocation::SuccessiveHalving,
    };
    if let Some(trace) = &mut slots.trace {
        trace.clear();
    }
    let root_exchanges = slots.root_exchanges;
    let known_opponent = slots.known_opponent;
    let mut pipe = InFlight {
        paired_stopping: slots.paired_stopping,
        scorer: &mut slots.scorer,
        busy: &mut slots.busy,
        event_wait: slots.event_wait,
        origin: Instant::now(),
        trace: slots.trace.as_mut(),
        valuation,
        error: None,
        snis: None,
    };
    let choice = race(
        kwg,
        klv,
        view,
        field,
        seed,
        until,
        rounds,
        workers,
        schedule,
        evaluation,
        Some(timing),
        None,
        false,
        known_opponent,
        slots.root_belief.as_deref(),
        Some(&mut pipe),
        |s, kept, spread, _, mp, history| {
            Some(encode_state(s, kept, spread, mp, history, root_exchanges, &encode))
        },
        |_, _, _, _| unreachable!(),
    );
    slots.snis = pipe.snis.take();
    match pipe.error {
        Some(e) => Err(e),
        None => Ok(choice),
    }
}

fn encode_state<T>(
    s: &super::State<'_>, kept: [Rack; 2], spread: f64, mp: f64,
    history: BranchHistory, root_exchanges: [u16; 2],
    encode: &impl Fn(Leaf<'_, '_>) -> T,
) -> T {
    let next = s.turn;
    let last = 1 - next;
    let kept = if s.bag.is_empty() { s.racks } else { kept };
    let packed = super::joint::JointLeaf::pack(
        s.board,
        kept.map(Some),
        next,
        s.scores,
        s.scoreless,
        s.bag.len(),
        spread,
    );
    encode(Leaf {
        public_choice: false,
        scores: [s.scores[last], s.scores[next]],
        history: history.moves,
        exchanges: [
            root_exchanges[last] + history.exchanges[last],
            root_exchanges[next] + history.exchanges[next],
        ],
        board: &s.board,
        prepared: &s.prepared,
        kept: [kept[last], kept[next]],
        unassigned: packed.unseen,
        margin: (s.scores[last] - s.scores[next]).try_into().unwrap(),
        bag: packed.bag,
        scoreless: s.scoreless,
        native_mp: if last == 0 { mp } else { 1. - mp } as f32,
        native_spread: if last == 0 { spread } else { -spread } as f32,
    })
}

pub mod anytime;
pub mod bench;
pub mod reply;
pub mod teacher;

mod stream;
pub(super) use stream::{Deal, Snis};
pub(super) use stream::run_top_two;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Seat, referee::Referee};

    /// At bags 8 to 14 the net's lines are crab-deep-v2's own, and each end
    /// counts by the curve's share and the net's. Here the net says one half
    /// of every end, so what is left of a value's distance from that is the
    /// curve's share. And where it says what the older formula does, for
    /// whoever moved last, the two agree: a line may stop on either player.
    #[test]
    #[ignore = "requires CRAB_KWG and CRAB_KLV English NWL23"]
    fn both_engines_judge_the_same_rollouts_at_a_low_bag() {
        use crate::player::cutoff;
        let read = |key| std::fs::read(std::env::var(key).unwrap()).unwrap();
        let lex = Kwg::from_bytes(&read("CRAB_KWG")).unwrap();
        let klv = Klv::from_bytes(&read("CRAB_KLV")).unwrap();
        let workers = rayon::ThreadPoolBuilder::new().num_threads(4).build().unwrap();
        let until = Instant::now() + std::time::Duration::from_secs(600);
        let (mut apart, mut moved, mut arms, mut decided) = (0., 0., 0, 0);
        for (view, _) in bench::roots("low") {
            if !(8..=14).contains(&(crate::player::count(&view.unseen) - view.opponent_rack_size)) {
                continue;
            }
            let mut field = cutoff::deep_candidates(&lex, &klv, &view);
            field.truncate(12);
            let own = cutoff::search_deep_field(&lex, &klv, &view, field.clone(), 5, until, 48, &workers).candidates;
            let run = |net: fn(Leaf<'_, '_>) -> f32| {
                let mut slots = Slots::with_slots(sim_device::SimDevice::new(0), 2, true).unwrap();
                search(&lex, &klv, &view, field.clone(), 5, until, 48, &workers, Horizon::Six, 128, Valuation::BothJudges,
                    &mut slots, &PipelineTiming::default(), net).unwrap().candidates
            };
            let (unsure, alike) = (run(|_| 0.5), run(|r| r.native_mp));
            for arm in &field {
                let [own, unsure, alike] = [&own, &unsure, &alike].map(|c| c.iter().find(|c| c.action == arm.action).unwrap().mean - 0.5);
                assert!((alike - own).abs() < 0.15, "{own} {alike}");
                decided += usize::from(own.abs() > 0.25);
                apart += own.abs();
                moved += unsure.abs();
                arms += 1;
            }
        }
        println!("{arms} arms, {decided} of them decided, the curve's share {:.3}", moved / apart);
        assert!(arms >= 12 && decided > 0 && (0.15..0.5).contains(&(moved / apart)));
    }

    /// The hybrid's pipelined search at bags 8 to 14 (greedy::search) posts
    /// a legal leader for its root after each stage (player::published), and
    /// searches the same with or without a board: the same packets to the
    /// device, the same arms, the same choice. On the simulated device, at
    /// fixed worlds. Under live SNIS the posted leader carries its weighted
    /// mean, the one the search's cuts and choice read.
    #[test]
    #[ignore = "requires CRAB_KWG and CRAB_KLV English NWL23"]
    fn the_hybrid_pipeline_posts_its_leader_and_searches_the_same() {
        use crate::player::{cutoff, published};
        use std::sync::Arc;
        use std::time::Duration;
        let read = |key| std::fs::read(std::env::var(key).unwrap()).unwrap();
        let lex = Kwg::from_bytes(&read("CRAB_KWG")).unwrap();
        let klv = Klv::from_bytes(&read("CRAB_KLV")).unwrap();
        let workers = rayon::ThreadPoolBuilder::new().num_threads(4).build().unwrap();
        crate::belief::multiset::install_from_env();
        let (mut tested, mut weighted) = (0, 0u64);
        for seed in 0..12u64 {
            let mut game = Referee::new(7500 + seed);
            let view = loop {
                let obs = game.observation(Seat::First);
                let seat = if obs.public.turn == 0 { Seat::First } else { Seat::Second };
                let view = View::of(&game.observation(seat));
                let bag = crate::player::count(&view.unseen) - view.opponent_rack_size;
                if bag <= 14 || obs.public.terminal {
                    break view;
                }
                let best = cutoff::deep_candidates(&lex, &klv, &view)[0].action;
                game.play(best.try_into().unwrap(), |w| lex.contains_word(w)).unwrap();
            };
            let bag = crate::player::count(&view.unseen) - view.opponent_rack_size;
            if !(8..=14).contains(&bag) {
                continue;
            }
            let mut field = cutoff::deep_candidates(&lex, &klv, &view);
            field.truncate(32);
            let run_with = |mode: crate::belief::RackBelief| {
                let mut slots = Slots::with_slots(sim_device::SimDevice::new(0), 2, true).unwrap();
                slots.root_belief = crate::belief::RootBelief::prepare(&lex, &klv, &view, mode, seed,
                    Instant::now() + Duration::from_secs(3600)).map(std::sync::Arc::new);
                let choice = search(&lex, &klv, &view, field.clone(), seed, Instant::now() + Duration::from_secs(3600), 96,
                    &workers, Horizon::Two, 128, Valuation::ModelWithEmptyLeaves, &mut slots, &PipelineTiming::default(),
                    |r| r.native_mp).unwrap();
                let arms: Vec<_> = choice.candidates.iter().map(|c| (c.action, c.samples, c.mean.to_bits())).collect();
                (format!("{:016x} {:?} {} {arms:?}", slots.scorer().digest, choice.action, choice.rounds), choice, slots.snis)
            };
            let run = || run_with(crate::belief::RackBelief::Uniform).0;
            if crate::belief::informative(&view, crate::belief::RackBelief::RackNet).is_some() {
                let mode = crate::belief::RackBelief::BayesianSnis(3.);
                let board = Arc::new(published::Board::for_root(&view));
                let (watched, choice, report) = published::with(&board, || run_with(mode));
                assert_eq!(watched, run_with(mode).0, "the weighted pipeline with a board is the same without one");
                let l = board.latest().expect("the weighted pipeline posts");
                let c = choice.candidates.iter().find(|c| c.action == l.action).expect("the posted leader is in the field");
                assert_eq!(l.mean.to_bits(), c.mean.to_bits(), "the posted mean is the weighted mean");
                weighted += u64::from(report.is_some_and(|r| r.worlds > 0));
            }
            let board = Arc::new(published::Board::for_root(&view));
            let watched = published::with(&board, || run());
            assert_eq!(watched, run(), "the pipeline with a board is the pipeline without one");
            let l = board.latest().expect("the pipeline posts");
            assert!(l.source == "race" && l.rounds > 0 && l.samples > 0, "{l:?}");
            assert!(field.iter().any(|c| c.action == l.action), "the leader is in the root field: {l:?}");
            tested += 1;
        }
        assert!(tested > 0, "no root at bags 8 to 14");
        assert!(weighted > 0, "no weighted root at bags 8 to 14");
    }

    #[derive(Default)]
    struct Delayed {
        block: bool,
        rows: [Vec<f32>; 4],
        old_reads: usize,
        waits: usize,
    }

    impl Scorer<f32> for Delayed {
        fn can_pack_by_shape(&self) -> bool { true }
        fn submit(&mut self, slot: usize, rows: &[f32]) -> Result<(), String> {
            assert!(self.rows[slot].is_empty());
            self.rows[slot].extend(rows.iter().map(|&p| if self.block { -1. } else { p }));
            Ok(())
        }
        fn ready(&mut self, slot: usize) -> Result<bool, String> {
            Ok(!self.block || slot != 0)
        }
        fn wait_ready(&mut self, slot: usize, until: Instant) -> Result<bool, String> {
            self.waits += 1;
            if self.ready(slot)? {
                return Ok(true);
            }
            std::thread::sleep(until.saturating_duration_since(Instant::now()));
            Ok(false)
        }
        fn collect(&mut self, slot: usize, out: &mut Vec<f32>) -> Result<(), String> {
            self.old_reads += usize::from(self.rows[slot].contains(&-1.));
            out.append(&mut self.rows[slot]);
            Ok(())
        }
    }

    #[test]
    #[ignore = "requires CRAB_KWG and CRAB_KLV"]
    fn a_completion_from_an_expired_turn_never_enters_the_next_wave() {
        use std::time::Duration;
        let read = |env| std::fs::read(std::env::var(env).unwrap()).unwrap();
        let lex = Kwg::from_bytes(&read("CRAB_KWG")).unwrap();
        let klv = Klv::from_bytes(&read("CRAB_KLV")).unwrap();
        let game = Referee::new(551);
        let view = View::of(&game.observation(Seat::First));
        let mut field = super::super::deep_candidates(&lex, &klv, &view);
        field.truncate(2);
        let workers = rayon::ThreadPoolBuilder::new()
            .num_threads(1)
            .build()
            .unwrap();
        let run = |slots: &mut Slots<Delayed>, ms| {
            search(
                &lex,
                &klv,
                &view,
                field.clone(),
                27,
                Instant::now() + Duration::from_millis(ms),
                3,
                &workers,
                Horizon::Two,
                1,
                Valuation::Model { empty_nodes: 0 },
                slots,
                &PipelineTiming::default(),
                |leaf| leaf.native_mp,
            )
            .unwrap()
        };
        for count in 2..=4 {
            for event_wait in [false, true] {
                let mut slots = Slots::with_slots(
                    Delayed {
                        block: true,
                        ..Default::default()
                    },
                    count,
                    event_wait,
                )
                .unwrap();
                slots.trace_host_events();
                let timed_out = run(&mut slots, 300);
                assert_eq!(timed_out.rounds, 0);
                assert_eq!(slots.busy, vec![true; count]);
                slots.scorer.block = false;
                let complete = run(&mut slots, 5000);
                assert_eq!(complete.rounds, 3);
                assert_eq!(slots.scorer.old_reads, count);
                assert_eq!(slots.scorer.waits > 0, event_wait);
                assert_eq!(slots.busy, vec![false; count]);
                for id in 0..count {
                    let mut operations = slots.host_events().iter().filter(|e| e.slot == id);
                    assert!(matches!(
                        operations.next().unwrap().operation,
                        HostOperation::Collect
                    ));
                    let mut expect_submit = true;
                    for op in operations {
                        assert!(op.begin_ns <= op.end_ns);
                        assert_eq!(
                            matches!(op.operation, HostOperation::Submit(1)),
                            expect_submit
                        );
                        expect_submit = !expect_submit;
                    }
                    assert!(expect_submit);
                }
            }
        }
    }

    #[test]
    #[ignore = "requires CRAB_KWG and CRAB_KLV"]
    fn top_two_honors_the_earlier_game_or_dispatch_deadline() {
        use super::super::top_two::{Options, Stop, TurnClock};
        use std::time::Duration;

        let read = |key| std::fs::read(std::env::var(key).unwrap()).unwrap();
        let lex = Kwg::from_bytes(&read("CRAB_KWG")).unwrap();
        let klv = Klv::from_bytes(&read("CRAB_KLV")).unwrap();
        let game = Referee::new(551);
        let view = View::of(&game.observation(Seat::First));
        let field = super::super::deep_candidates(&lex, &klv, &view);
        let workers = rayon::ThreadPoolBuilder::new().num_threads(1).build().unwrap();
        let mut slots = Slots::new(Delayed::default());
        slots.trace_host_events();
        for game_cap_first in [true, false] {
            let now = Instant::now();
            let future = Duration::from_secs(60);
            let clock = TurnClock::new((if game_cap_first { now } else { now + future }).into(), 1e-12);
            let dispatch = if game_cap_first { now + future } else { now };
            assert_eq!(clock.deadline() == now, game_cap_first);
            let (choice, report) = search_top_two(&lex, &klv, &view, field.clone(), 27,
                dispatch, 1, &workers, Horizon::Two, 128, Valuation::Model { empty_nodes: 0 },
                &mut slots, &PipelineTiming::default(), Options { clock: Some(clock), ..Options::default() },
                |_| panic!("expired before leaf generation")).unwrap();
            assert_eq!(choice.action, field[0].action);
            assert_eq!((choice.rounds, report.full_deals, report.pair_deals), (0, 0, 0));
            assert_eq!(report.stop, Stop::Deadline);
            assert!(slots.host_events().is_empty());
        }
    }

    #[test]
    fn rebatched_returns_reach_each_arm_in_deal_order() {
        use super::super::Branch;
        use std::{sync::atomic::Ordering::Relaxed, time::Duration};

        let workers = rayon::ThreadPoolBuilder::new().num_threads(3).build().unwrap();
        let run = |pack, stop| {
            let mut field = vec![Candidate {
                action: crate::movegen::Action::Pass,
                score: 0, prior: 0., samples: 0, mean: 0.,
            }; 3];
            let mut scorer = Delayed::default();
            let mut busy = [false; 2];
            let start = Instant::now();
            let mut pipe = InFlight {
                paired_stopping: false, scorer: &mut scorer, busy: &mut busy, event_wait: false,
                origin: start, trace: None, valuation: Valuation::ModelWithEmptyLeaves, error: None, snis: None,
            };
            let mut next = 0;
            let timing = PipelineTiming::default();
            let rounds = pipe.run(
                &mut field, &mut [true; 3], 61, None, 8, pack, &workers,
                start + Duration::from_secs(30), &timing, None, None,
                None,
                || {
                    let ordinal = next;
                    next += 1;
                    ([0; 27], crate::player::DrawBag::new(&[]), ordinal, true)
                },
                |deal, i, _, _| {
                    let j = 3 * deal.2 as usize + i;
                    let p = (j + 1) as f64 / 256.;
                    let block = j.saturating_sub(3) / 8;
                    let count = [5, 3, 5, 0, 5, 3, 7, 6][block % 8];
                    (j < stop).then_some(if j < 3 || (j - 3) % 8 < count {
                        Branch::Cutoff((1. - p) as f32, 0.)
                    } else if j % 2 == 0 {
                        Branch::Settled(p, true)
                    } else {
                        Branch::Empty(p, false)
                    })
                },
            ).unwrap();
            assert!(!busy.contains(&true));
            let means: Vec<_> = field.iter().map(|c| (c.samples, c.mean.to_bits())).collect();
            ((rounds, means, timing.committed_neural.load(Relaxed),
              timing.committed_terminal.load(Relaxed), timing.committed_empty_native.load(Relaxed)),
             timing.submitted_batches.load(Relaxed))
        };
        // Include an interrupted producer block and a stage with no short tail.
        for stop in [3, 11, 34, 83, 131, 183] {
            let (before, n) = run(false, stop);
            let (after, m) = run(true, stop);
            assert_eq!(before, after);
            if stop == 183 {
                assert_eq!(after.0, 61);
                assert!(m < n);
            }
        }

        // Merged case: fixed_halving_keeps_the_best_survivors_across_batches
        {
                use super::super::Branch;
                let run = |threads,batch| {
                    let workers = rayon::ThreadPoolBuilder::new().num_threads(threads).build().unwrap();
                    let mut field: Vec<_> = (0..5).map(|score| Candidate {
                        action: crate::movegen::Action::Pass, score, prior:0., samples:0, mean:0.,
                    }).collect();
                    let mut active=[true;5];
                    let mut scorer=Delayed::default();
                    let mut busy=[false;2];
                    let start=Instant::now();
                    let mut pipe=InFlight { scorer:&mut scorer,busy:&mut busy,event_wait:false,paired_stopping:false,
                        origin:start,trace:None,valuation:Valuation::ModelWithEmptyLeaves,error:None, snis: None};
                    pipe.run(&mut field,&mut active,120,Some(120),batch,false,&workers,start+std::time::Duration::from_secs(30),
                        &PipelineTiming::default(),None,None,None,|| ([0;27],crate::player::DrawBag::new(&[]),0,true),
                        |_,i,_,_| Some(Branch::Cutoff(1.-i as f32/8., i as f64/8.))).unwrap();
                    assert_eq!(active,[false,false,false,true,true]);
                    assert_eq!(field.iter().map(|c|c.samples).collect::<Vec<_>>(),[8,8,21,41,41]);
                    field.iter().map(|c|c.mean.to_bits()).collect::<Vec<_>>()
                };
                assert_eq!(run(1,7),run(3,16));
        }

    }

    /// The streamed search under live SNIS: a stage's completed worlds take
    /// their weights at its end, so every mean a cut or the choice reads is
    /// the self-normalised mean over that arm's worlds. Unit weights leave
    /// the plain means bit for bit.
    #[test]
    fn streamed_means_carry_the_world_weights() {
        use super::super::Branch;
        use crate::belief::snis::{self, Likelihood, TracedLeave, Weigher, Weighted};
        fn psi(l: &Rack) -> f64 { 0.3 * f64::from(l[0]) - 0.2 * f64::from(l[1]) }
        fn flat(_: &Rack) -> f64 { 0. }
        let value = |w: u64, i: usize| ((w * 2654435761 + i as u64 * 40503) % 1000) as f64 / 1000.;
        let leave = |w: u64| { let mut l = [0u8; 27]; l[0] = (w % 4) as u8; l[1] = (w / 4 % 3) as u8; l[2] = 1; l };
        let ratio = |w: u64| ((w * 7919) % 13) as f64 / 13. - 0.5;
        // (cap, log psi, ratio on?) -> (means, samples); cap None is fixed work.
        let run = |cap: Option<u64>, log_psi: Option<fn(&Rack) -> f64>, ratios: bool| {
            let workers = rayon::ThreadPoolBuilder::new().num_threads(3).build().unwrap();
            let mut field: Vec<_> = (0..4).map(|score| Candidate {
                action: crate::movegen::Action::Pass, score, prior: 0., samples: 0, mean: 0.,
            }).collect();
            let mut active = [true; 4];
            let mut scorer = Delayed::default();
            let mut busy = [false; 2];
            let start = Instant::now();
            let mut pipe = InFlight { scorer: &mut scorer, busy: &mut busy, event_wait: false, paired_stopping: false,
                origin: start, trace: None, valuation: Valuation::ModelWithEmptyLeaves, error: None, snis: None };
            let frozen = std::sync::OnceLock::new();
            let weigher = log_psi.map(|f| Weigher { likelihood: Likelihood::given(f), pool: snis::pool(2), frozen: &frozen, barrier: Default::default() });
            let traces = std::sync::Mutex::new(Vec::new());
            let mut snis = weigher.as_ref().map(|w| super::Snis { weigher: w, traces: &traces, book: w.book(), weighted: vec![Weighted::default(); 4] });
            let mut next = 0u64;
            let deal = || {
                let w = next;
                next += 1;
                traces.lock().unwrap().push(TracedLeave { rack: [0; 27], leave: leave(w), log_ratio: if ratios { ratio(w) } else { 0. }, scored: true });
                ([0; 27], crate::player::DrawBag::new(&[]), w, true)
            };
            let (limit, until) = (if cap.is_some() { 400 } else { 300 }, start + std::time::Duration::from_secs(60));
            pipe.run(&mut field, &mut active, limit, cap, 7, false, &workers, until, &PipelineTiming::default(), None, None,
                snis.as_mut(), deal, |d, i, _, _| Some(Branch::Settled(value(d.2, i), true))).unwrap();
            (field, snis.map(|s| (s.book.gamma(), s.weighted.iter().map(|w| w.values().iter().map(|v| v.0).collect::<Vec<_>>()).collect::<Vec<_>>())))
        };
        for cap in [None, Some(4 * 64)] {
            // Unit weights: the weighted path leaves main's means bit for bit.
            let (plain, _) = run(cap, None, false);
            let (unit, _) = run(cap, Some(flat), false);
            assert_eq!(plain.iter().map(|c| (c.samples, c.mean.to_bits())).collect::<Vec<_>>(),
                unit.iter().map(|c| (c.samples, c.mean.to_bits())).collect::<Vec<_>>());
            // Real weights: each mean is the self-normalised mean of its worlds.
            let (field, Some((gamma, worlds))) = run(cap, Some(psi), true) else { unreachable!() };
            for (i, c) in field.iter().enumerate() {
                assert_eq!(worlds[i].len() as u64, c.samples);
                let (mut s, mut m) = (0., 0.);
                for &id in &worlds[i] {
                    let w = u64::from(id);
                    let lw = ratio(w) + psi(&leave(w));
                    s += (gamma * lw).exp();
                    m += (gamma * lw).exp() * value(w, i);
                }
                assert!((c.mean - m / s).abs() < 1e-12, "arm {i}: {} vs {}", c.mean, m / s);
                assert!((c.mean - plain[i].mean).abs() > 1e-9 || c.samples != plain[i].samples, "arm {i} kept its plain mean");
            }
        }
    }

    /// The streamed race prunes by the shared race rule. A timed race over
    /// four arms 0.02 apart: on worlds unfrozen, the plain paired rule cuts
    /// the weakest arm at an early look; on a frozen book whose every weight
    /// is one (four particles resampled), the frozen SE floor keeps it
    /// racing until the halving cut.
    #[test]
    fn a_frozen_unit_book_streams_by_the_weighted_rule() {
        use super::super::Branch;
        use crate::belief::snis::{self, Likelihood, TracedLeave, Weigher, Weighted, WorldBook};
        fn flat(_: &Rack) -> f64 { 0. }
        let leave = |w: u64| { let mut l = [0u8; 27]; l[(w % 4) as usize] = 1; l };
        let hash = |w: u64, i: u64| {
            let mut x = w.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ i.wrapping_mul(0xC2B2_AE3D_27D4_EB4F);
            x ^= x >> 29;
            x = x.wrapping_mul(0xBF58_476D_1CE4_E5B9);
            x ^= x >> 32;
            (x % 1001) as f64 / 1000. - 0.5
        };
        let value = |w: u64, i: usize| 1. - 0.02 * i as f64 + 0.1 * hash(w, i as u64);
        let run = |freeze: bool| {
            let workers = rayon::ThreadPoolBuilder::new().num_threads(3).build().unwrap();
            let mut field: Vec<_> = (0..4).map(|score| Candidate {
                action: crate::movegen::Action::Pass, score, prior: 0., samples: 0, mean: 0.,
            }).collect();
            let mut active = [true; 4];
            let mut scorer = Delayed::default();
            let mut busy = [false; 2];
            let start = Instant::now();
            let mut pipe = InFlight { scorer: &mut scorer, busy: &mut busy, event_wait: false, paired_stopping: true,
                origin: start, trace: None, valuation: Valuation::ModelWithEmptyLeaves, error: None, snis: None };
            let frozen = std::sync::OnceLock::new();
            if freeze {
                let mut root = WorldBook::default();
                root.record(&(0..4).map(|w| TracedLeave { rack: leave(w), leave: leave(w), log_ratio: 0., scored: true }).collect::<Vec<_>>(), &[0.; 4]);
                root.settle();
                frozen.set(root.freeze()).unwrap();
            }
            let weigher = Weigher { likelihood: Likelihood::given(flat), pool: snis::pool(2), frozen: &frozen, barrier: Default::default() };
            let traces = std::sync::Mutex::new(Vec::new());
            let mut snis = super::Snis { weigher: &weigher, traces: &traces, book: weigher.book(), weighted: vec![Weighted::default(); 4] };
            assert_eq!(snis.book.frozen(), freeze);
            let mut pairs = crate::player::Pairs { k: 4, moments: vec![(0, 0., 0.); 16] };
            let mut next = 0u64;
            let deal = || {
                let w = next;
                next += 1;
                traces.lock().unwrap().push(TracedLeave { rack: [0; 27], leave: leave(w), log_ratio: 0., scored: !freeze });
                ([0; 27], crate::player::DrawBag::new(&[]), w, true)
            };
            pipe.run(&mut field, &mut active, u64::MAX, None, 7, false, &workers, start + std::time::Duration::from_millis(1_500),
                &PipelineTiming::default(), Some(&mut pairs), None, Some(&mut snis), deal,
                |d, i, _, _| Some(Branch::Settled(value(d.2, i), true))).unwrap();
            assert!(snis.book.unit());
            field.iter().map(|c| c.samples).collect::<Vec<_>>()
        };
        let (plain, frozen) = (run(false), run(true));
        assert!(plain[3] <= 768, "the plain rule should cut the weakest arm at an early look: {plain:?}");
        assert!(frozen[3] > 4 * plain[3], "the frozen unit book took the plain rule: {frozen:?} against {plain:?}");
    }

    #[test]
    fn top_two_device_and_native_commit_the_same_pairs() {
        use super::super::{Branch, top_two::{Options, Stop}};
        use std::{sync::atomic::Ordering::Relaxed, time::Duration};
        let run = |device: bool, threads, batch, interrupted| {
            let workers = rayon::ThreadPoolBuilder::new().num_threads(threads).build().unwrap();
            let mut field: Vec<_> = (0..3).map(|score| Candidate {
                action: crate::movegen::Action::Pass, score, prior: 0., samples: 0, mean: 0.,
            }).collect();
            let start = Instant::now();
            let mut scorer = Delayed::default();
            let mut busy = [false; 2];
            let mut pipe = InFlight { scorer: &mut scorer, busy: &mut busy, event_wait: false, paired_stopping: false,
                origin: start, trace: None, valuation: Valuation::Model { empty_nodes: 0 }, error: None, snis: None};
            let mut serial = 0;
            let timing = PipelineTiming::default();
            let report = run_top_two(device.then_some(&mut pipe), &mut field, 48, batch, &workers,
                start + Duration::from_secs(30), Options::default(), &timing, || {
                    serial += 1;
                    ([0; 27], crate::player::DrawBag::new(&[]), serial, device)
                }, |w, arm, _, _| {
                    if interrupted && w.2 == 10 && arm == 1 { return None; }
                    let mp = (arm + 2 * (w.2 as usize % 2)) as f64 / 8.;
                    Some(if !device { Branch::Settled(mp, false) } else {
                        match arm {
                            0 => Branch::Empty(mp, true),
                            1 => Branch::Settled(mp, true),
                            _ => Branch::Cutoff((1. - mp) as f32, mp),
                        }
                    })
                }).unwrap();
            let rows = field.iter().map(|c| (c.score, c.samples, c.mean.to_bits())).collect::<Vec<_>>();
            let samples: u64 = field.iter().map(|c| c.samples).sum();
            assert_eq!(samples, 3 * report.full_deals + 2 * report.pair_deals);
            assert_eq!(report.full_deals, 8);
            assert_eq!(field[0].score, 2);
            if device {
                assert_eq!(samples, timing.committed_neural.load(Relaxed)
                    + timing.committed_empty_proof.load(Relaxed) + timing.committed_terminal.load(Relaxed));
            }
            if interrupted { assert_eq!(report.pair_deals, 1); }
            else { assert_eq!((report.pair_deals, report.stop), (40, Stop::DealLimit)); }
            rows
        };
        assert_eq!(run(false, 1, 16, false), run(true, 3, 5, false));
        // The leader's tenth return arrives alone. Its sample count and mean
        // must agree with the CPU run that discarded the same partial pair.
        assert_eq!(run(false, 2, 1, true), run(true, 1, 1, true));

        // Merged case: top_two_device_packet_submits_two_blocks_before_collecting_the_first
        {
                use super::super::{Branch, top_two::{Options, SCOUT}};
                use std::{sync::atomic::Ordering::Relaxed, time::Duration};

                let batch = 128;
                let options = Options::for_device(u64::MAX, batch);
                assert_eq!(options.packet.get(), 128);
                assert_eq!(Options::for_device(u64::MAX, 256).packet.get(), 256);
                assert_eq!(Options::for_device(64, batch).packet.get(), 32);
                let workers = rayon::ThreadPoolBuilder::new().num_threads(2).build().unwrap();
                for interrupted in [false, true] {
                    let mut field: Vec<_> = (0..3).map(|score| Candidate {
                        action: crate::movegen::Action::Pass, score, prior: 0., samples: 0, mean: 0.,
                    }).collect();
                    let mut serial = 0;
                    let start = Instant::now();
                    let mut events = Vec::new();
                    let mut scorer = Delayed::default();
                    let mut busy = [false; 2];
                    let mut pipe = InFlight {
                        scorer: &mut scorer, busy: &mut busy, event_wait: false, paired_stopping: false,
                        origin: start, trace: Some(&mut events), valuation: Valuation::Model { empty_nodes: 0 },
                        error: None, snis: None,
                    };
                    let timing = PipelineTiming::default();
                    // Explicit finite cap exercises one live-sized packet and a one-deal tail.
                    let limit = SCOUT + u64::from(options.packet.get()) + 1;
                    let report = run_top_two(Some(&mut pipe), &mut field, limit, batch, &workers,
                        start + Duration::from_secs(30), options, &timing, || {
                            serial += 1;
                            ([0; 27], crate::player::DrawBag::new(&[]), serial, true)
                        }, |world, _, _, _| {
                            if interrupted && world.2 == limit - 1 { return None; }
                            Some(Branch::Cutoff(0.5f32, 0.5))
                        }).unwrap();
                    let paired = if interrupted { 64 } else { 129 };
                    assert_eq!((report.full_deals, report.pair_deals), (SCOUT, paired));
                    let samples = 3 * SCOUT + 2 * paired;
                    assert_eq!(field.iter().map(|arm| arm.samples).sum::<u64>(), samples);
                    assert_eq!(timing.committed_neural.load(Relaxed), samples);
                    let operations: Vec<_> = events.iter().map(|e| (e.slot, match e.operation {
                        HostOperation::Submit(rows) => rows,
                        HostOperation::Collect => 0,
                    })).collect();
                    if interrupted {
                        assert!(operations.ends_with(&[(0, 128), (0, 0)]));
                    } else {
                        assert!(operations.ends_with(&[
                            (0, 128), (1, 128), (0, 0), (1, 0), (0, 2), (0, 0),
                        ]));
                    }
                }
        }

    }

    #[test]
    #[ignore = "requires CRAB_KWG and CRAB_KLV English NWL23"]
    fn empty_leaf_abi_uses_actual_racks_and_never_encodes_settlement() {
        use crate::{movegen::Action, player::{count, points, shortlist}, referee::DISTRIBUTION};
        use std::{sync::atomic::Ordering::Relaxed, time::Duration};
        let load = |name| std::fs::read(std::env::var(name).unwrap()).unwrap();
        let lex = Kwg::from_bytes(&load("CRAB_KWG")).unwrap();
        let klv = Klv::from_bytes(&load("CRAB_KLV")).unwrap();
        // The recorded bag-two root used by finite::two_tile_means_match_every_ordered_physical_pair.
        let tiles = b"OUTWeAR0000000J00000HEADFUL00O00COXA0REE0000L000PI00CERIA00T0000000U00FEODs00000ZEALS000000000000TI0000000000000EN00000000Q0GRADED000000VOGIE00NO0000000P0GIES0T0000000HM000KAY0000000SI000EW000000000R000A0000000VOMIT00N0000000";
        let board = tiles.map(|c| if c == b'0' { 0 } else {
            (c.to_ascii_uppercase() - b'A' + 1) | (u8::from(c.is_ascii_lowercase()) << 7)
        });
        let mut v = View { board, rack: [0; 27], unseen: DISTRIBUTION,
            opponent_rack_size: 7, scores: [409,302], scoreless: 0, last: None };
        for &t in board.iter().filter(|&&t| t != 0) {
            v.unseen[if t & 128 != 0 { 26 } else { usize::from(t - 1) }] -= 1;
        }
        for c in b"BBILNRU" {
            let i = usize::from(*c - b'A');
            v.rack[i] += 1;
            v.unseen[i] -= 1;
        }
        assert_eq!(count(&v.unseen) - 7, 2);
        let root = shortlist(&lex, &klv, &v, usize::MAX).into_iter()
            .find(|c| count(&c.action.consumed()) == 2).unwrap();
        let pool = rayon::ThreadPoolBuilder::new().num_threads(2).build().unwrap();
        let timing = PipelineTiming::default();
        let mut slots = Slots::new(Delayed::default());
        let until = Instant::now() + Duration::from_secs(60);
        let played = search(&lex, &klv, &v, vec![root.clone()], 91, until, 32, &pool,
            Horizon::Two, 8, Valuation::ModelWithEmptyLeaves, &mut slots, &timing, |leaf| {
                assert_eq!((leaf.bag, leaf.unassigned, count(&leaf.kept[1])), (0, [0; 27], 7));
                assert_eq!(leaf.native_spread, f32::from(leaf.margin)
                    + (points(&leaf.kept[1]) - points(&leaf.kept[0])) as f32);
                leaf.native_mp
            }).unwrap();
        assert_eq!(played.rounds, 32);
        assert!(timing.committed_neural.load(Relaxed) > 0);
        let old = search(&lex, &klv, &v, vec![root.clone()], 91, until, 32, &pool,
            Horizon::Two, 8, Valuation::Model { empty_nodes: 0 }, &mut slots, &timing,
            |_| -> f32 { panic!("ordinary empty leaf reached encoder") }).unwrap();
        assert_eq!(played.candidates[0].mean.to_bits(), old.candidates[0].mean.to_bits());
        v.scoreless = 5;
        let pass = Candidate { action: Action::Pass, score: 0, ..root };
        let settled = search(&lex, &klv, &v, vec![pass], 91, until, 1, &pool,
            Horizon::Two, 8, Valuation::ModelWithEmptyLeaves, &mut slots, &timing,
            |_| -> f32 { panic!("settlement reached encoder") }).unwrap();
        assert_eq!(settled.rounds, 1);
    }

    #[test]
    fn timed_spatial_race_drops_separated_moves_and_goes_on_with_the_last_two() {
        // One clear leader: its nearest rival stays to the end of the turn.
        let (rounds, active, _) = race_tied_leaders(3, 1);
        assert_eq!(rounds, 48);
        assert_eq!(active, [true, true, false]);

        // Merged case: two_tied_finalists_keep_the_turn_deadline_and_batch_the_second_look
        {
                let (rounds, active, batches) = race_tied_leaders(64, 2);
                assert_eq!(rounds, 48);
                assert_eq!(active.iter().filter(|&&on| on).count(), 2);
                assert!(active[0] && active[1]);
                // First deal alone, then the remaining 23 full-field deals, then
                // all 48 two-finalist rows in one submission.
                assert_eq!(batches, 1 + (23 * 64u64).div_ceil(128) + 1);
        }

    }

    fn race_tied_leaders(k: usize, tied: usize) -> (u64, Vec<bool>, u64) {
        let until = Instant::now() + std::time::Duration::from_secs(30);
        let (rounds, field, active, pairs, batches) = timed_race(k, until, |world, i, deadline| {
            if world > 24 {
                assert_eq!(deadline, until);
            }
            // Interrupt the third look without depending on wall-clock timing.
            (world <= 48).then_some(f32::from(u8::from(i >= tied)))
        });
        let on = tied.max(2);
        assert_eq!(pairs.gap(0, on), (24, 1., 0.));
        assert!(field[..on].iter().all(|c| c.samples == rounds));
        assert!(field[on..].iter().all(|c| c.samples == 24));
        (rounds, active, batches)
    }

    /// With two moves left the looks lie ever further apart. A caller that
    /// has its answer, after a stop, is not kept until the next one.
    #[test]
    fn a_stopped_race_ends_between_two_looks() {
        use crate::player::published::{self, Board};
        let mut unseen = crate::referee::DISTRIBUTION;
        unseen[0] -= 7;
        let mut rack = [0; 27];
        rack[0] = 7;
        let view = View { board: [0; 225], rack, unseen, opponent_rack_size: 7, scores: [0; 2], scoreless: 0, last: None };
        let board = std::sync::Arc::new(Board::for_root(&view));
        let until = Instant::now() + std::time::Duration::from_secs(60);
        let (rounds, ..) = published::with(&board, || timed_race(2, until, |world, _, _| {
            if world == 1_600 {
                board.freeze();
            }
            Some(0.5)
        }));
        // The looks before and after it are at 1,536 and 3,072 worlds.
        assert!((1_536..2_400).contains(&rounds), "{rounds}");
    }

    /// A race on a clock where `rollout` tells the loss of a move in a world,
    /// from 1 on: the worlds, the field, who is left, the pairs and the
    /// batches.
    fn timed_race(k: usize, until: Instant, rollout: impl Fn(u64, usize, Instant) -> Option<f32> + Sync) -> (u64, Vec<Candidate>, Vec<bool>, crate::player::Pairs, u64) {
        use crate::player::{Pairs, cutoff::Branch};
        let mut scorer = Delayed::default();
        let mut busy = [false; 2];
        let mut pipe = InFlight {
            paired_stopping: true,
            scorer: &mut scorer,
            busy: &mut busy,
            event_wait: true,
            origin: Instant::now(),
            trace: None,
            valuation: Valuation::Model { empty_nodes: 0 },
            error: None, snis: None,
        };
        let mut field = vec![
            Candidate {
                action: crate::movegen::Action::Pass,
                score: 0,
                prior: 0.,
                samples: 0,
                mean: 0.
            };
            k
        ];
        let mut pairs = Pairs {
            k,
            moments: vec![(0, 0., 0.); k * k],
        };
        let mut active = vec![true; k];
        let workers = rayon::ThreadPoolBuilder::new()
            .num_threads(1)
            .build()
            .unwrap();
        let timing = PipelineTiming::default();
        let mut world = 0;
        let rounds = pipe
            .run(
                &mut field,
                &mut active,
                u64::MAX,
                None,
                128,
                false,
                &workers,
                until,
                &timing,
                Some(&mut pairs),
                None,
                None,
                || {
                    world += 1;
                    ([0; 27], crate::player::DrawBag::new(&[]), world, true)
                },
                |deal, i, deadline, _| rollout(deal.2, i, deadline).map(|p| Branch::Cutoff(p, 1. - f64::from(p))),
            )
            .unwrap();
        let batches = timing.submitted_batches.load(std::sync::atomic::Ordering::Relaxed);
        (rounds, field, active, pairs, batches)
    }

    #[test]
    fn workers_fill_the_next_batch_while_two_device_slots_are_outstanding() {
        use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering::SeqCst};
        use std::time::Duration;

        struct Gated<'a> {
            rows: [Vec<f32>; 2],
            polling: &'a AtomicBool,
            produced: &'a AtomicUsize,
        }
        impl Scorer<f32> for Gated<'_> {
            fn submit(&mut self, slot: usize, rows: &[f32]) -> Result<(), String> {
                assert!(self.rows[slot].is_empty());
                self.rows[slot].extend_from_slice(rows);
                Ok(())
            }
            fn ready(&mut self, _: usize) -> Result<bool, String> {
                self.polling.store(true, SeqCst);
                Ok(self.produced.load(SeqCst) >= 5)
            }
            fn collect(&mut self, slot: usize, out: &mut Vec<f32>) -> Result<(), String> {
                out.append(&mut self.rows[slot]);
                Ok(())
            }
        }
        let polling = AtomicBool::new(false);
        let produced = AtomicUsize::new(0);
        let mut scorer = Gated {
            rows: Default::default(),
            polling: &polling,
            produced: &produced,
        };
        let mut busy = [false; 2];
        let mut pipe = InFlight {
            paired_stopping: false,
            scorer: &mut scorer,
            busy: &mut busy,
            event_wait: false,
            origin: Instant::now(),
            trace: None,
            valuation: Valuation::Model { empty_nodes: 0 },
            error: None, snis: None,
        };
        let mut field = vec![
            Candidate {
                action: crate::movegen::Action::Pass,
                score: 0,
                prior: 0.,
                samples: 0,
                mean: 0.
            };
            4
        ];
        let workers = rayon::ThreadPoolBuilder::new()
            .num_threads(1)
            .build()
            .unwrap();
        let timing = PipelineTiming::default();
        let deadline = Instant::now() + Duration::from_secs(3);
        let mut world = 0;
        let rounds = pipe
            .run(
                &mut field,
                &mut [true; 4],
                7,
                None,
                3,
                false,
                &workers,
                deadline,
                &timing,
                None,
                None,
                None,
                || {
                    world += 1;
                    ([0; 27], crate::player::DrawBag::new(&[]), world, true)
                },
                |deal, i, until, _| {
                    // The third block requires an active device poll and the first device
                    // completion requires a row from that block.
                    if deal.2 > 1 {
                        while !polling.load(SeqCst) {
                            if Instant::now() >= until {
                                return None;
                            }
                            std::thread::yield_now();
                        }
                    }
                    produced.fetch_add(1, SeqCst);
                    let mp = (deal.2 as f64 + i as f64) / 16.;
                    Some(match i {
                        0 | 3 => super::super::Branch::Cutoff((1. - mp) as f32, mp),
                        1 => super::super::Branch::Settled(mp, true),
                        _ => super::super::Branch::Empty(mp, false),
                    })
                },
            )
            .unwrap();
        assert_eq!(rounds, 7);
        for (i, arm) in field.iter().enumerate() {
            assert_eq!((arm.samples, arm.mean), (7, (4. + i as f64) / 16.));
        }
        assert_eq!(
            (
                timing.committed_neural.load(SeqCst),
                timing.committed_terminal.load(SeqCst),
                timing.committed_empty_native.load(SeqCst)
            ),
            (14, 7, 7)
        );
        let horizon = Horizon::FourFromBag(Horizon::DEFAULT_D4_MIN_BAG);
        assert_eq!(
            [
                horizon.plies(8),
                horizon.plies(28),
                horizon.plies(29),
                horizon.plies(70)
            ],
            [2, 2, 4, 4]
        );
    }
}

mod beside;
mod control;
pub use control::{ControlStats, NativeField, native_field, screen_seed};
mod reply_halving;
#[cfg(test)]
pub(crate) mod sim_device;
mod reply_race;
pub use reply_halving::{LeaderCuts, ReplyBudget, minimum_reply_budget, shallow_budget, search_reply_halving};
pub use reply_race::{RaceReport, RaceRule};
