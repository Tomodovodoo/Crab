use super::{
    Horizon, InFlight, Leaf, Scorer, Slots, Valuation,
    beside::{self, Batch, Beside},
    control,
    reply::{self, Outcome, ReplySearch},
};
use crate::{
    belief::snis::{self, Weighted, Weigher, WorldBook},
    klv::Klv,
    movegen::Kwg,
    player::{Candidate, Choice, DrawBag, Tally, View, analysis::deeper::Known, crew::Ahead, cutoff::{PipelineTiming, judges, prior}, finalists::{self, Finalists}, published},
};
use std::{sync::{Arc, atomic::Ordering::Relaxed}, time::Instant};

/// Worst-case evaluations for one common world at each halving cut.
pub fn minimum_reply_budget(mut field_size: usize, branch_cost: u64) -> u64 {
    let mut total = field_size as u64 * branch_cost;
    while field_size > 2 {
        field_size = field_size.div_ceil(2);
        total += field_size as u64 * branch_cost;
    }
    total
}

fn shallow_cuts(mut width: usize, finalists: usize, cost: u64) -> (u64, u64, usize) {
    let (mut rounds, mut required) = (0, 0);
    while width > finalists {
        required += width as u64 * cost;
        rounds += 1;
        width = width.div_ceil(2);
    }
    (rounds, required, width)
}

/// Reserve one common world at every cut before spending surplus evaluations.
pub fn shallow_budget(
    cap: u64,
    width: usize,
    shallow_cost: u64,
    deep_cost: u64,
    schedule: reply::DepthSchedule,
) -> Result<u64, String> {
    let schedule = schedule.validate()?;
    let (rounds, minimum, deep_width) = shallow_cuts(width, schedule.finalists, shallow_cost);
    let percent = u64::from(100 - schedule.deep_percent);
    let shallow = if rounds == 0 {
        0
    } else {
        (cap / 100) * percent + (cap % 100) * percent / 100
    };
    if shallow < minimum || cap - shallow < minimum_reply_budget(deep_width, deep_cost) {
        return Err("staged budget cannot cover one common world at each cut".into());
    }
    Ok(shallow)
}

/// Wide reply searches may need more than the equal share for their first
/// full-field deal. Reserve enough to reach the last two after that scout.
fn stage_budget(remaining: u64, arms: usize, branch_cost: u64) -> Result<u64, String> {
    let first = arms as u64 * branch_cost;
    let minimum = minimum_reply_budget(arms, branch_cost);
    if remaining < minimum {
        return Err(format!(
            "need at least {minimum} net evaluations for {arms} candidates"
        ));
    }
    let reserve = minimum - first;
    let stages = arms.next_power_of_two().ilog2().max(1);
    Ok((remaining / u64::from(stages))
        .max(first)
        .min(remaining - reserve))
}

/// Field index 0 at the halving cuts of one search.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct LeaderCuts {
    /// Cuts at which index 0 ranked outside the ceil(n/2) survivors.
    pub threatened: u32,
    /// Of those, cuts where the guard swapped it in for the last survivor.
    pub protected: u32,
}

/// One halving cut: keep the ceil(n/2) arms with the highest `worth`. With
/// `protect`, field index 0 is swapped in for the last survivor when it falls
/// outside them. The final two are never cut, so it is never forced to win.
fn halve(
    arms: &mut Vec<usize>,
    worth: &[f64],
    active: &mut [bool],
    guard: Option<bool>,
    cuts: &mut LeaderCuts,
) -> Result<(), String> {
    arms.sort_by(|&a, &b| worth[b].total_cmp(&worth[a]));
    let keep = arms.len().div_ceil(2);
    if let Some(protect) = guard
        && let Some(at) = arms.iter().position(|&i| i == 0)
        && at >= keep
    {
        cuts.threatened += 1;
        if protect {
            arms.swap(at, keep - 1);
            cuts.protected += 1;
        }
    }
    for i in arms.drain(keep..) {
        active[i] = false;
    }
    arms.sort_unstable();
    if guard == Some(true) && !active[0] {
        return Err("protected leader lost before the final two".into());
    }
    Ok(())
}

/// Survivors first, then by samples when timed, then by `worth`. The guard
/// plays no part here: a protected arm must beat the other finalist.
fn rank_final(active: Vec<bool>, field: Vec<Candidate>, timed: bool, worth: &[f64]) -> Vec<Candidate> {
    let mut ranked: Vec<_> = active.into_iter().zip(field).zip(worth).collect();
    ranked.sort_by(|((a_on, a), a_worth), ((b_on, b), b_worth)| {
        b_on.cmp(a_on)
            .then_with(|| {
                if timed {
                    b.samples.cmp(&a.samples)
                } else {
                    std::cmp::Ordering::Equal
                }
            })
            .then_with(|| b_worth.total_cmp(a_worth))
    });
    ranked.into_iter().map(|((_, c), _)| c).collect()
}

/// Each player draws from its own end of the bag, in the net's worlds, their
/// controls and the CPU's alike.
pub(super) fn own_ends<T>(((rack, bag, draws), trace): ((crate::Rack, DrawBag, u64), T)) -> ((crate::Rack, DrawBag, u64), T) {
    ((rack, bag.own_ends(), draws), trace)
}

/// The CPU's last moves in better worlds, and how those judge them.
struct Deeper {
    going: Finalists,
    /// The arm of each move handed over.
    arms: Vec<usize>,
    /// Value by arm. None for the others, and before the first news.
    values: Vec<Option<f64>>,
    /// Squared error of a typical gap: sampling noise, and what is still open.
    noise: f64,
    /// What was open after six plies.
    open: f64,
    worlds: u64,
}

impl Deeper {
    /// Read what has come in.
    fn look(&mut self) {
        let judged = self.going.judged();
        if judged.len() < 2 {
            return;
        }
        for j in judged {
            self.values[self.arms[j.at]] = Some(j.value);
        }
        self.noise = judged[1..].iter().map(|j| j.se * j.se).sum::<f64>() / (judged.len() - 1) as f64;
        self.worlds = judged.iter().map(|j| j.worlds).max().unwrap_or(0);
    }
}

/// Every world of a search with its weight, and what the CPU's gave each arm.
struct Worlds<'a> {
    weigher: Option<&'a Weigher<'a>>,
    book: WorldBook,
    /// Effective worlds a world.
    trust: f64,
    /// The CPU's rollouts by arm, and the mean gap of the last two by batch.
    cpu: Vec<Weighted>,
    gap: Tally,
    /// Weighted means of the net's rollouts by arm: V - beta C on the net's
    /// worlds, and C on every control world. Empty without a weigher.
    net: Vec<Weighted>,
    control: Vec<Weighted>,
    deeper: Option<Deeper>,
}

impl Worlds<'_> {
    /// A wave boundary: enter the CPU's `batches`, settle the weights of all
    /// worlds in the book, and give the arms still in their values.
    fn close(&mut self, batches: Vec<Batch>, active: &[bool]) {
        let entered: Vec<_> = batches.into_iter().map(|b| {
            let log_w = self.weigher.map_or_else(|| vec![0.; b.traces.len()], |w| {
                w.likelihood.learn(&b.scores);
                w.log_weights(&b.traces)
            });
            (self.book.record(&b.traces, &log_w).start, b)
        }).collect();
        if let Some(w) = self.weigher {
            if self.book.settle() {
                for t in self.cpu.iter_mut().chain(&mut self.net).chain(&mut self.control) {
                    t.replay(&self.book);
                }
            }
            w.cap(&mut self.book);
            // A sum over all worlds, which stands still once there are many.
            if self.book.len() <= 8192 {
                self.trust = prior::trust(&self.book);
            }
        }
        for (first, b) in &entered {
            for (row, world) in b.values.chunks(b.arms.len()).zip(*first..) {
                for (&x, &i) in row.iter().zip(&b.arms) {
                    if active[i] {
                        self.cpu[i].add(&self.book, world, x);
                    }
                }
            }
            if b.arms.len() == 2 {
                self.gap.observe(b.values.chunks(2).map(|v| v[0] - v[1]).sum::<f64>() / b.traces.len() as f64);
            }
        }
        if let Some(d) = &mut self.deeper {
            d.look();
        }
    }

    /// The CPU's value for arm `i` and its squared error (`judges`).
    fn cpu(&self, i: usize) -> (f64, f64) {
        match self.deeper.as_ref().and_then(|d| Some((d.values[i]?, d))) {
            Some((value, d)) => (value, judges::deeper_error(d.noise / d.open)),
            None => (self.cpu[i].mean, judges::cpu_error(self.trust * self.cpu[i].samples() as f64)),
        }
    }

    /// The net's mean for arm `i`. Its running mean is exact while every
    /// weight is one, and the weighted form governs from the first other one.
    fn net_mean(&self, i: usize, beta: f64, running: f64) -> f64 {
        if self.net.get(i).is_some_and(|t| t.samples() > 0) && !self.book.unit() {
            self.net[i].mean + beta * self.control[i].mean
        } else {
            running
        }
    }

    /// Arm `i`'s value by both judges, the worlds it stands on and the net's part.
    fn both(&self, bag: usize, i: usize, net: &Candidate) -> (f64, f64, f64) {
        let (n, m) = (self.trust * net.samples as f64, self.trust * self.cpu[i].samples() as f64);
        let (value, error) = self.cpu(i);
        let part = judges::net_part(bag, judges::net_error(n), error);
        (part * net.mean + (1. - part) * value, n + m, part)
    }

    /// What the hybrid's cuts, its choice and its published leader rank by:
    /// static equity, moved by the worlds that both judges have seen.
    fn worth(&self, statics: &prior::Statics, bag: usize, field: &[Candidate]) -> Vec<f64> {
        field.iter().enumerate().map(|(i, c)| {
            let (value, worlds, _) = self.both(bag, i, c);
            statics.estimate(i, value, worlds)
        }).collect()
    }
}

/// The spread of a close gap in one of the CPU's worlds.
const WORLD_NOISE: f64 = 0.2;

pub enum ReplyBudget {
    /// The hybrid at bags 15 and up: a screen by the CPU's rollouts, which
    /// then go on beside the net's, and a D4 control for the net. A replay
    /// specifies a fixed number of whole waves at each cut, and the CPU gets
    /// eight worlds for each of the net's. The playing actor uses the turn clock.
    Controlled {
        waves_per_cut: Option<std::num::NonZeroU32>,
    },
    Evaluations(u64),
    /// Fixed-world replay keeps every arm on the same recorded number of deals.
    Worlds(u64),
    /// N common deals on four finalists, then N fresh deals on the surviving pair.
    LateStages(u64),
    /// Cumulative paired-SE racing within a net-evaluation cap.
    Race(super::RaceRule),
}

impl From<u64> for ReplyBudget {
    fn from(cap: u64) -> Self {
        Self::Evaluations(cap)
    }
}

/// One physical ply, possibly visited more than once. Only complete packets
/// can start before the rest of the ply has been generated. No packet crosses
/// a ply boundary and the first packet of each ply always uses slot zero.
#[derive(Default)]
pub(super) struct Packets {
    sent: usize,
    collected: usize,
    lengths: [usize; 2],
    packet: Vec<f32>,
    ready: Vec<f32>,
}

impl Packets {
    pub(super) fn score<T>(
        &mut self,
        part: reply::Part,
        pipe: &mut InFlight<'_, T>,
        rows: &[T],
        batch: usize,
        slots: usize,
        until: Instant,
        spent: &mut u64,
        stage_end: u64,
        timing: &PipelineTiming,
        submitted: &mut dyn FnMut(),
    ) -> Result<Option<Vec<f32>>, String> {
        use crate::player::cutoff::timed_batch_op;
        use reply::Part;
        if Instant::now() >= until {
            return Ok(None);
        }
        let wait = (slots == 2).then_some(&timing.receiver_wait_us);
        let submit = (slots == 2).then_some(&timing.submit_us);
        let count = match part {
            Part::Start => (rows.len() / batch).min(slots),
            Part::Rest => self.sent,
            Part::First(_) | Part::All => rows.len().div_ceil(batch),
        };
        // A later call can append rows, but never replace a submitted prefix.
        debug_assert!(self.sent <= count);
        if matches!(part, Part::All | Part::First(_)) {
            self.ready.reserve(rows.len());
        }
        while self.collected < count {
            while self.sent < count && self.sent < self.collected + slots {
                let slot = self.sent % slots;
                let start = self.sent * batch;
                let chunk = &rows[start..rows.len().min(start + batch)];
                // A previous wave may have timed out with either slot busy.
                if !timed_batch_op(wait, || pipe.drain(slot, until, &mut self.packet))?
                    || Instant::now() >= until
                {
                    return Ok(None);
                }
                if chunk.len() as u64 > stage_end - *spent {
                    return Err("reply search exceeded its reserved work".into());
                }
                timed_batch_op(submit, || pipe.submit(slot, chunk))?;
                if self.sent == 0 {
                    submitted();
                }
                *spent += chunk.len() as u64;
                timing.submitted_neural.fetch_add(chunk.len() as u64, Relaxed);
                timing.submitted_batches.fetch_add(1, Relaxed);
                self.lengths[slot] = chunk.len();
                self.sent += 1;
            }
            if matches!(part, Part::Start)
                || matches!(part, Part::First(n) if self.sent == count && self.ready.len() >= n)
            {
                break;
            }
            let slot = self.collected % slots;
            if !timed_batch_op(wait, || pipe.drain(slot, until, &mut self.packet))? {
                return Ok(None);
            }
            if self.packet.len() != self.lengths[slot]
                || !self.packet.iter().all(|p| (0.0..=1.0).contains(p))
            {
                return Err("invalid reply scorer output".into());
            }
            self.ready.extend_from_slice(&self.packet);
            self.collected += 1;
        }
        match part {
            Part::Start => Ok(Some(Vec::new())),
            Part::First(n) => {
                // A packet can contain choices from both halves. Preserve all
                // its values, delivering each to the branch that requested it.
                if self.ready.len() < n {
                    return Err("missing reply prefix".into());
                }
                let tail = self.ready.split_off(n);
                Ok(Some(std::mem::replace(&mut self.ready, tail)))
            }
            Part::All | Part::Rest => {
                self.sent = 0;
                self.collected = 0;
                Ok(Some(std::mem::take(&mut self.ready)))
            }
        }
    }
}

/// Let the first reply generation use the whole pool. Once its first packet
/// is on the device, the control pool prices the controls for this wave
/// beside reply generation, at the same (normal) priority: the two share the
/// processors, and the wave joins the control job before it ends.
/// The scorer stays on the calling thread, even with one Rayon worker.
pub(super) fn price_during_scoring<T, P: Send>(
    pool: &rayon::ThreadPool,
    evaluate: impl FnOnce(&mut dyn FnMut()) -> Result<Option<T>, String>,
    prices: impl FnOnce() -> Option<P> + Send,
) -> Result<(Option<T>, Option<P>), String> {
    #[cfg(feature = "search-profile")]
    crate::search_profile::wave_start();
    #[cfg(feature = "search-profile")]
    let mut wait = None;
    let mut result = Ok(None);
    let job = || std::panic::catch_unwind(std::panic::AssertUnwindSafe(prices));
    let rows = pool.in_place_scope(|scope| {
        let mut pending = Some((job, &mut result));
        let rows = evaluate(&mut || {
            if let Some((run, out)) = pending.take() {
                #[cfg(feature = "search-profile")]
                crate::search_profile::mark("spawn-start");
                crate::profiled!(Spawn, scope.spawn(move |_| *out = run()));
                #[cfg(feature = "search-profile")]
                crate::search_profile::mark("spawn-return");
            }
        })?;
        // A settled wave may commit without a single device submission.
        if rows.is_some()
            && let Some((run, out)) = pending
        {
            *out = run();
        }
        // The scope joins the borrowed control task as its body returns.
        #[cfg(feature = "search-profile")]
        {
            crate::search_profile::mark("join-start");
            wait = crate::search_profile::enter(None, crate::search_profile::Phase::WaitControl);
        }
        Ok::<_, String>(rows)
    })?;
    #[cfg(feature = "search-profile")]
    {
        drop(wait);
        crate::search_profile::mark("join-return");
    }
    Ok((rows, result.map_err(|_| "control worker panic")?))
}

/// Score the same physical deals across surviving arms. Only rows submitted
/// to the scorer consume the fixed work allowance. Each stage retains the
/// unspent part of earlier stages for the remaining finalists.
pub fn search_reply_halving<T: Send, S: Scorer<T>>(
    kwg: &Kwg,
    klv: &Klv,
    view: &View,
    mut field: Vec<Candidate>,
    seed: u64,
    until: Instant,
    budget: impl Into<ReplyBudget>,
    workers: &rayon::ThreadPool,
    horizon: Horizon,
    batch: usize,
    valuation: Valuation,
    slots: &mut Slots<S>,
    timing: &PipelineTiming,
    encode: impl Fn(Leaf<'_, '_>) -> T + Sync,
    settings: ReplySearch,
) -> Result<Choice, String> {
    let budget = budget.into();
    slots.control = Default::default();
    slots.snis = None;
    let guard = slots.leader_guard;
    slots.leader_cuts = LeaderCuts::default();
    let weighted = slots.root_belief.as_ref().is_some_and(|b| b.weighted());
    if weighted && (matches!(budget, ReplyBudget::Race(_)) || settings.schedule.is_some()) {
        return Err("a weighted rack belief needs plain successive halving".into());
    }
    if let ReplyBudget::Race(rule) = budget {
        if guard.is_some() {
            return Err("the leader guard applies to successive halving only".into());
        }
        return super::reply_race::search(
            kwg, klv, view, field, seed, until, rule, workers, horizon, batch, valuation, slots,
            timing, encode, settings,
        );
    }
    slots.race = None;
    let controlled = matches!(budget, ReplyBudget::Controlled { .. });
    let waves = match budget {
        ReplyBudget::Controlled { waves_per_cut } => waves_per_cut,
        _ => None,
    };
    let (cap, world_limit, stages) = match budget {
        ReplyBudget::Controlled { .. } => (u64::MAX, None, None),
        ReplyBudget::Race(_) => unreachable!(),
        ReplyBudget::Evaluations(n) => (n, None, None),
        ReplyBudget::Worlds(n) => (u64::MAX, Some(n), None),
        ReplyBudget::LateStages(n) if (1..=1024).contains(&n) => (u64::MAX, None, Some(n)),
        ReplyBudget::LateStages(_) => return Err("invalid late stage size".into()),
    };
    if field.is_empty() || batch == 0 {
        return Err("empty field or zero device batch".into());
    }
    for candidate in &mut field {
        candidate.samples = 0;
        candidate.mean = 0.;
    }
    if view.board == [0; 225] {
        crate::player::cutoff::retain_distinct_openings(&mut field);
    }
    if let Some(trace) = &mut slots.trace {
        trace.clear();
    }
    let known = slots.known_opponent.unwrap_or([0; 27]);
    let (bag, mut stream) = super::teacher::root_stream_traced(view, known, seed, slots.root_belief.as_deref())?;
    // Live SNIS. Every world (the CPU's, the control's and the net's) enters
    // one book, whose weights reach all means at each wave boundary.
    let weigher = slots.root_belief.as_ref().and_then(|b| b.weigher(kwg, klv, snis::threads()));
    let _reading = published::Reading::of(view);
    let mut worlds = Worlds {
        weigher: weigher.as_ref(),
        book: weigher.as_ref().map_or_else(WorldBook::default, |w| w.book()),
        trust: 1., cpu: Vec::new(), gap: Tally::default(), net: Vec::new(), control: Vec::new(), deeper: None,
    };
    let deep_depth = horizon.plies(bag);
    slots.depth_rounds.clear();
    // The stream of the CPU's worlds, the screen's first.
    let mut cpu_worlds = None;
    let mut statics = prior::Statics::new(view, &field);
    if controlled {
        if guard.is_some()
            || !matches!(settings.plies, reply::ReplyPlies::Every)
            || bag < 15
            || deep_depth != 4
            || settings.k != 4
            || settings.later_k != 2
            || settings.schedule.is_some()
            || known != [0; 27]
        {
            return Err("unsupported controlled reply search".into());
        }
        crate::profile_scope!(Screen, Tree);
        worlds.cpu.resize(field.len(), Weighted::default());
        let every: Vec<_> = (0..field.len()).collect();
        let start = Instant::now();
        let limit = start + until.saturating_duration_since(start) / 3;
        let answered = published::answered_flag().filter(|_| waves.is_none());
        let go = || Instant::now() < limit && !answered.as_ref().is_some_and(|a| a.load(Relaxed));
        let mut screen = super::teacher::root_stream_traced(view, known, control::screen_seed(seed), slots.root_belief.as_deref())?.1.map(own_ends);
        for _ in 0..control::ControlStats::SCREEN / 32 {
            let (deals, traces): (Vec<_>, Vec<_>) = screen.by_ref().take(32).unzip();
            let price = || control::prices_while(kwg, klv, view, &field, &deals, workers, &go, control::Stage::Screen);
            // On a clocked turn, weights that missed the screen's clock end
            // it, as its prices do; a replay (fixed waves) scores them all.
            let (values, scored) = match &weigher {
                Some(w) => w.overlap(&traces, waves.is_none().then_some(limit), price),
                None => (price(), Some(Vec::new())),
            };
            let (Some(values), Some(_)) = (values, scored) else {
                break;
            };
            slots.control.screen += deals.len();
            slots.control.native_branches += values.len();
            let batch = Batch { traces, scores: Vec::new(), arms: every.clone(), values: values.into_iter().map(|p| p[1]).collect() };
            worlds.close(vec![batch], &vec![true; field.len()]);
            if published::wanted() {
                let worth = worlds.worth(&statics, bag, &field);
                let i = prior::best(0..field.len(), |i| worth[i]).expect("a field");
                let seen = worlds.cpu[i].samples();
                published::post(view, published::Leader {
                    action: field[i].action, score: field[i].score, source: "screen", rounds: seen, samples: seen, mean: worlds.cpu[i].mean, proven: false,
                });
                published::table(view, "screen", seen, || field.iter().zip(&worlds.cpu).map(|(c, w)| published::Row {
                    action: c.action, score: c.score, win: w.mean, samples: w.samples(), racing: true,
                }).collect());
            }
        }
        if waves.is_some() && slots.control.screen != control::ControlStats::SCREEN {
            return Err("incomplete hybrid replay screen".into());
        }
        let worth = worlds.worth(&statics, bag, &field);
        let mut ids = every;
        ids.sort_by(|&a, &b| worth[b].total_cmp(&worth[a]));
        ids.truncate(32);
        field = ids.iter().map(|&i| field[i].clone()).collect();
        worlds.cpu = ids.iter().map(|&i| worlds.cpu[i].clone()).collect();
        worlds.gap = Tally::default();
        statics = statics.select(&ids);
        cpu_worlds = Some(screen);
        slots.control.screen_us = start.elapsed().as_micros();
        slots.control.width = field.len();
    }
    let schedule = settings
        .schedule
        .map(|s| s.validate())
        .transpose()?
        .filter(|s| bag >= s.min_bag && s.changes_search(bag, deep_depth, settings));
    if schedule.is_some()
        && (cap == u64::MAX
            || !matches!(
                settings.plies,
                reply::ReplyPlies::Every
                    | reply::ReplyPlies::EveryLate
                    | reply::ReplyPlies::EveryLateTaper
            )
            || settings.k <= 1)
    {
        return Err(
            "staged depth needs a finite evaluation cap and every-ply searched replies".into(),
        );
    }
    let shallow_cap = schedule
        .map(|s| {
            shallow_budget(
                cap,
                field.len(),
                s.scout_settings(settings)
                    .max_evaluations(s.scout_depth(bag), bag) as u64,
                settings.max_evaluations(deep_depth, bag) as u64,
                s,
            )
        })
        .transpose()?
        .unwrap_or(0);
    let mut shallow_samples = 0;
    let mut entered_deep = false;
    let mut pipe = InFlight {
        paired_stopping: false,
        scorer: &mut slots.scorer,
        busy: &mut slots.busy,
        event_wait: slots.event_wait,
        origin: Instant::now(),
        trace: slots.trace.as_mut(),
        valuation,
        error: None,
        snis: None,
    };
    let beside = Arc::new(Beside::new(kwg, klv, view, field.clone(), slots.root_belief.clone(), until));
    let mut arms: Vec<usize> = (0..field.len()).collect();
    let mut active = vec![true; field.len()];
    let beta = if controlled { control::ControlStats::BETA } else { 0. };
    if weigher.is_some() {
        worlds.net.resize(field.len(), Weighted::default());
        worlds.control.resize(field.len(), Weighted::default());
    }
    let mut rounds = 0;
    let mut spent = 0;
    let timed = cap == u64::MAX && world_limit.is_none() && stages.is_none();
    let clocked = controlled && waves.is_none();
    let search_start = Instant::now();
    // This thread hands out work and waits, asleep, for the device. On a full
    // machine neither the device nor the deadline must wait for it.
    let _ahead = (clocked && slots.event_wait && workers.current_thread_index().is_none()).then(Ahead::of_the_rest);
    // The CPU's threads own what they use and nobody waits for them: this search leaves on
    // time however busy the machine is.
    let _running = clocked.then(|| beside.start(seed, slots.control.screen, beside::pool(workers.current_num_threads())));
    // The net's gap between the last two, one observation a wave.
    let mut pair = Tally::default();
    if stages.is_some() && (!settings.late(bag) || field.len() > reply::LATE_FINALISTS) {
        return Err("late stages require a screened low-bag field".into());
    }
    'stages: loop {
        if Instant::now() >= until || clocked && published::answered() {
            break;
        }
        // Every cut needs a wave. With fewer waves left than cuts, the first
        // cuts fall on what is known already.
        if clocked && slots.control.waves > 0 {
            let wave = slots.control.waves_us as f64 * 1e-6 / f64::from(slots.control.waves);
            let left = until.saturating_duration_since(Instant::now()).as_secs_f64() / wave;
            if arms.len() > 2 && left < f64::from(arms.len().next_power_of_two().ilog2()) {
                let worth = worlds.worth(&statics, bag, &field);
                arms.sort_by(|&a, &b| worth[b].total_cmp(&worth[a]));
                while arms.len() > 2 && left < f64::from(arms.len().next_power_of_two().ilog2()) {
                    for i in arms.drain(arms.len().div_ceil(2)..) {
                        active[i] = false;
                    }
                }
                arms.sort_unstable();
                if worlds.deeper.is_none() {
                    beside.keep(&arms);
                }
            }
        }
        let late_scout = timed && settings.late(bag) && arms.len() > 2;
        let late_stage =
            stages.or((timed && settings.late(bag)).then_some(reply::LATE_STAGE_WORLDS));
        let replay_worlds = waves.map(|n| {
            if arms.len() == 1 {
                1
            } else {
                u64::from(n.get()) * batch.div_ceil(arms.len()) as u64
            }
        });
        let stage_worlds = replay_worlds.or(late_stage
            .map(|n| if field.len() <= 2 { 2 * n } else { n })
            .or(world_limit));
        let shallow = schedule.filter(|s| arms.len() > s.finalists);
        let depth = shallow.map_or(deep_depth, |s| s.scout_depth(bag));
        let round_settings = shallow.map_or(settings, |s| s.scout_settings(settings));
        let branch_cost = round_settings.max_evaluations(depth, bag) as u64;
        let world_cost = branch_cost * arms.len() as u64;
        let stage = if let Some(s) = shallow {
            let (rounds_left, required, _) = shallow_cuts(arms.len(), s.finalists, branch_cost);
            let remaining = shallow_cap - spent;
            (remaining / rounds_left)
                .max(world_cost)
                .min(remaining - (required - world_cost))
        } else {
            if schedule.is_some() && !entered_deep {
                shallow_samples = field[arms[0]].samples;
                for &arm in &arms {
                    field[arm].mean = 0.;
                }
                entered_deep = true;
            }
            stage_budget(cap - spent, arms.len(), branch_cost)?
        };
        let stage_start = spent;
        let stage_end = spent + stage;
        let now = Instant::now().min(until);
        let stage_deadline = if timed && !late_scout && waves.is_none() {
            now + until.duration_since(now) / arms.len().next_power_of_two().ilog2().max(1)
        } else {
            until
        };
        // A position where every surviving branch settles can consume no
        // device rows. Bound consecutive free deals, but keep spending the
        // allowance at positions with a mixture of settled and neural leaves.
        let free_deal_limit = (stage / arms.len() as u64).max(1);
        let mut free_deals = 0;
        let mut completed = 0;
        let candidates: Vec<_> = arms.iter().map(|&i| field[i].clone()).collect();
        loop {
            // Finish the first common batch before dividing the clock among survivors.
            let first_late_world = timed && rounds == 0 && settings.late(bag);
            // Avoid losing most of a short stage to a partial GPU wave.
            // Still enforce the turn deadline on every branch and packet.
            if controlled && completed > 0 && Instant::now() >= stage_deadline {
                break;
            }
            let wave_deadline = if first_late_world || controlled {
                until
            } else {
                stage_deadline
            };
            let wave = ((stage_end - spent) / world_cost)
                .min(if let Some(worlds) = stage_worlds {
                    worlds - completed
                } else if arms.len() == 1 {
                    1 - completed
                } else {
                    free_deal_limit - free_deals
                })
                .min(if (timed || stages.is_some()) && settings.late(bag) {
                    if rounds == 0 { 8 } else { 16 }
                } else {
                    batch.div_ceil(arms.len()).max(1) as u64
                });
            if wave == 0 || Instant::now() >= wave_deadline {
                break;
            }
            let before = spent;
            let multiple = if controlled { control::MULTIPLE } else { 1 };
            let (all_deals, traces): (Vec<_>, Vec<_>) = stream.by_ref().take(wave as usize * multiple)
                .map(|world| if controlled { own_ends(world) } else { world }).unzip();
            let deals = &all_deals[..wave as usize];
            let mover_mp = |p: &f32| f64::from(*p);
            let mut stage_settings = round_settings;
            if settings.late(bag) && arms.len() > 2 {
                stage_settings.empty_nodes = stage_settings.empty_nodes.min(64);
            }
            let mut evaluate = |submitted: &mut dyn FnMut()| {
                let mut scoring = std::time::Duration::ZERO;
                let mut packets = Packets::default();
                let mut working = clocked.then(|| beside.gate.working());
                let mut score = |part, rows: &[T]| -> Result<Option<Vec<f32>>, String> {
                    // Replies are made between the calls. In them the
                    // device works, unless it is only sent a packet.
                    if !matches!(part, reply::Part::Start) {
                        working = None;
                    }
                    let started = Instant::now();
                    let values = packets.score(
                        part,
                        &mut pipe,
                        rows,
                        batch,
                        if controlled { 2 } else { 1 },
                        wave_deadline,
                        &mut spent,
                        stage_end,
                        timing,
                        submitted,
                    )?;
                    if controlled {
                        scoring += started.elapsed();
                    } else if settings.late(bag) {
                        timing
                            .late_scorer_us
                            .fetch_add(started.elapsed().as_micros() as u64, Relaxed);
                    }
                    if clocked && working.is_none() {
                        working = Some(beside.gate.working());
                    }
                    Ok(values)
                };
                let start = controlled.then(Instant::now);
                let rows = reply::schedule(
                    kwg,
                    klv,
                    view,
                    &candidates,
                    deals,
                    known,
                    depth,
                    stage_settings,
                    Some(timing),
                    slots.root_exchanges,
                    valuation,
                    workers,
                    wave_deadline,
                    slots.cutoff_observer.as_deref(),
                    &encode,
                    controlled,
                    &mut score,
                    &mover_mp,
                )?;
                if let Some(start) = start {
                    // Owner elapsed time includes waiting for the pool.
                    // Exclude the nested synchronous scoring callbacks.
                    timing.generation_us.fetch_add(
                        start.elapsed().saturating_sub(scoring).as_micros() as u64,
                        Relaxed,
                    );
                }
                Ok::<_, String>(rows)
            };
            let compute = || if controlled {
                let control_pool = control::pool(workers.current_num_threads());
                let (rows, prices) = price_during_scoring(control_pool, evaluate, || {
                    let _working = clocked.then(|| beside.gate.working());
                    crate::profile_scope!(Control, Tree);
                    #[cfg(feature = "search-profile")]
                    crate::search_profile::mark("control-start");
                    let result = control::prices(
                        kwg,
                        klv,
                        view,
                        &candidates,
                        &all_deals,
                        control_pool,
                        wave_deadline,
                        control::Stage::Control,
                    );
                    #[cfg(feature = "search-profile")]
                    crate::search_profile::mark("control-end");
                    result
                })?;
                let adjustment =
                    prices.as_ref().map(|p| control::adjustment(p, candidates.len(), deals.len()));
                Ok::<_, String>((rows, adjustment, prices))
            } else {
                Ok((evaluate(&mut || {})?, None, None))
            };
            // Likelihoods of this wave's leaves are scored beside it.
            let (result, log_w) = match &weigher {
                // The clock only on a clocked turn: fixed work scores every leave.
                Some(w) => w.overlap(&traces, (timed && waves.is_none()).then_some(until), compute),
                None => (compute(), Some(Vec::new())),
            };
            let (rows, adjust, prices) = result?;
            // Weights that missed a clocked turn's clock end the search, as
            // a wave that missed it does.
            let (Some(rows), Some(log_w)) = (rows, log_w) else { break };
            if controlled && (adjust.is_none() || Instant::now() >= wave_deadline) {
                break;
            }
            let ids = weigher.as_ref().map(|_| worlds.book.record(&traces, &log_w));
            worlds.close(beside.take(), &active);
            if let (Some(ids), Some(prices)) = (&ids, &prices) {
                for (j, p) in prices.iter().enumerate() {
                    worlds.control[arms[j % arms.len()]].add(&worlds.book, ids.start + (j / arms.len()) as u32, p[0]);
                }
            }
            if controlled {
                slots.control.native_branches += all_deals.len() * arms.len();
            }
            if rows.len() != arms.len() * deals.len() {
                return Err("incomplete common reply worlds".into());
            }
            let mut gap = 0.;
            for (j, (row, &i)) in rows.into_iter().zip(arms.iter().cycle()).enumerate() {
                let arm = &mut field[i];
                let v = row.root_mp(&mover_mp);
                let p = v + adjust.as_ref().map_or(0., |a| a[j % arms.len()]);
                gap += if j % arms.len() == 0 { p } else { -p };
                arm.samples += 1;
                arm.mean += (p - arm.mean) / (arm.samples - shallow_samples) as f64;
                if let Some(ids) = &ids {
                    // Rows and prices are deal-major in the same arm order,
                    // and the hybrid deals lead the control deals.
                    let c = prices.as_ref().map_or(0., |p| p[j][0]);
                    worlds.net[i].add(&worlds.book, ids.start + (j / arms.len()) as u32, v - beta * c);
                }
                let counter = match row {
                    Outcome::Leaf { .. } => &timing.committed_neural,
                    Outcome::Settled(_) => &timing.committed_terminal,
                    Outcome::Empty { proved: true, .. } => &timing.committed_empty_proof,
                    Outcome::Empty { proved: false, .. } => &timing.committed_empty_native,
                };
                counter.fetch_add(1, Relaxed);
            }
            for (i, arm) in field.iter_mut().enumerate() {
                arm.mean = worlds.net_mean(i, beta, arm.mean);
            }
            free_deals = if spent == before {
                free_deals + wave
            } else {
                0
            };
            completed += wave;
            rounds += wave;
            if controlled {
                slots.control.waves += 1;
                slots.control.waves_us = search_start.elapsed().as_micros();
            }
            if controlled && arms.len() == 2 {
                pair.observe(gap / wave as f64);
            }
            // The leader so far, for a caller answering by a deadline
            // (player::published). Read only.
            if !controlled {
                published::post_best(view, "reply-halving", rounds, &field, arms.iter().copied());
            } else if published::wanted() {
                let worth = worlds.worth(&statics, bag, &field);
                let i = prior::best(arms.iter().copied(), |i| worth[i]).expect("live arms");
                let c = &field[i];
                published::post(view, published::Leader {
                    action: c.action, score: c.score, source: "reply-halving", rounds, samples: c.samples,
                    mean: worlds.both(bag, i, c).0, proven: false,
                });
                published::table(view, "reply-halving", rounds, || field.iter().enumerate().map(|(i, c)| published::Row {
                    action: c.action, score: c.score, win: worlds.both(bag, i, c).0, samples: c.samples, racing: arms.contains(&i),
                }).collect());
            }
            if crate::player::published::answered() {
                break 'stages;
            }
            // Six plies have told the CPU what they can of the last few
            // moves: it plays those on in better worlds, if the turn is
            // long enough for that to matter.
            if clocked && worlds.deeper.is_none() && (2..=finalists::MOST).contains(&arms.len()) {
                let seen = worlds.trust * arms.iter().map(|&i| worlds.cpu[i].samples()).min().expect("live arms") as f64;
                let left = until.saturating_duration_since(Instant::now()).as_secs_f64();
                // A rollout has five static moves after ours.
                let work = 5. * beside.played() as f64 * left / search_start.elapsed().as_secs_f64();
                if seen >= judges::CPU_WORLDS && work >= finalists::LEAST_WORK {
                    if let Some(w) = &weigher {
                        w.freeze_now(&mut worlds.book);
                    }
                    beside.keep(&[]);
                    let moves = arms.iter().map(|&i| (field[i].action, field[i].score)).collect();
                    let known = arms.iter().map(|&i| Known { value: worlds.cpu[i].mean, noise: WORLD_NOISE * WORLD_NOISE / seen / 2. }).collect();
                    let held = beside.clone();
                    let going = Finalists::start(kwg, klv, view, moves, known, slots.root_belief.clone(), seed, workers.current_num_threads(), until, None,
                        Some(Arc::new(move || { held.gate.go(); })));
                    let top = arms.iter().map(|&i| worlds.cpu[i].mean).fold(0., f64::max);
                    worlds.deeper = Some(Deeper { going, arms: arms.clone(), values: vec![None; field.len()], noise: 0., open: finalists::open(bag, top), worlds: 0 });
                }
            }
        }
        if replay_worlds.is_some_and(|n| completed != n) {
            return Err("incomplete hybrid replay cut".into());
        }
        // A replay's CPU worlds: as many as the control had.
        if let (Some(n), Some(stream)) = (replay_worlds, &mut cpu_worlds) {
            let batch = beside.play(&arms, n as usize * control::MULTIPLE, stream, weigher.as_ref(), workers).ok_or("incomplete hybrid replay")?;
            worlds.close(vec![batch], &active);
        }
        if settings.schedule.is_some_and(|s| bag >= s.min_bag) {
            slots.depth_rounds.push(reply::DepthRound {
                reply_k: round_settings.k,
                later_k: round_settings.later_k,
                candidates: arms.len(),
                plies: depth,
                rollouts: completed * arms.len() as u64,
                evaluations: spent - stage_start,
            });
            if completed == 0 {
                return Err("incomplete staged depth round".into());
            }
        }
        timing.trailing_free_worlds.store(free_deals, Relaxed);
        timing.free_world_limit.store(free_deal_limit, Relaxed);
        if world_limit.is_some() || arms.len() <= 2 || completed == 0 || Instant::now() >= until {
            break 'stages;
        }
        let ranks = if controlled { worlds.worth(&statics, bag, &field) } else { field.iter().map(|c| c.mean).collect() };
        halve(&mut arms, &ranks, &mut active, guard, &mut slots.leader_cuts)?;
        if worlds.deeper.is_none() {
            beside.keep(&arms);
        }
    }
    if waves.is_some() && (arms.len() > 2 || rounds == 0 || Instant::now() >= until) {
        return Err("incomplete hybrid replay".into());
    }
    if cap != u64::MAX && spent > cap {
        return Err("reply search exceeded its evaluation cap".into());
    }
    if schedule.is_some() && (!entered_deep || arms.len() > 2 || Instant::now() >= until) {
        return Err("staged search did not finish its deep comparison".into());
    }
    // What the CPU finished after the last wave still counts.
    worlds.close(beside.take(), &active);
    for (i, arm) in field.iter_mut().enumerate() {
        arm.mean = worlds.net_mean(i, beta, arm.mean);
    }
    slots.snis = weigher.as_ref().map(|w| snis::Report::of(&worlds.book, w));
    let mut worth: Vec<_> = field.iter().map(|c| c.mean).collect();
    if controlled {
        if slots.control.waves == 0 {
            slots.control.waves_us = search_start.elapsed().as_micros();
        }
        worth = worlds.worth(&statics, bag, &field);
        let chosen = prior::best((0..field.len()).filter(|&i| active[i]), |i| worth[i]).expect("live arms");
        slots.control.net_part = worlds.both(bag, chosen, &field[chosen]).2;
        slots.control.net_value = field[chosen].mean;
        slots.control.cpu_value = worlds.cpu(chosen).0;
        slots.control.deeper_worlds = worlds.deeper.as_ref().map_or(0, |d| d.worlds);
        slots.control.gap_se = {
            // With more than two moves left there are no pairs to go by,
            // but the noise of a typical gap in one world.
            let error = |pairs: &Tally, typical: f64, worlds: u64| match pairs.n {
                2.. => pairs.standard_error(),
                _ => typical / (worlds.max(1) as f64).sqrt(),
            };
            let part = slots.control.net_part;
            let net = error(&pair, 0.09, field[chosen].samples);
            let cpu = match &worlds.deeper {
                Some(d) if d.worlds > 0 => d.noise.sqrt(),
                _ => error(&worlds.gap, WORLD_NOISE, worlds.cpu[chosen].samples()) / worlds.trust.sqrt(),
            };
            (part * net / worlds.trust.sqrt()).hypot((1. - part) * cpu)
        };
        slots.control.cpu_worlds = worlds.cpu[chosen].samples();
        slots.control.cpu_rollouts = worlds.cpu.iter().map(|t| t.samples() as usize).sum();
        // The value of each move is the two judges'.
        for (i, arm) in field.iter_mut().enumerate() {
            arm.mean = worlds.both(bag, i, arm).0;
        }
    }
    field = rank_final(active, field, timed, &worth);
    Ok(Choice {
        action: field[0].action,
        score: field[0].score,
        candidates: field,
        rounds,
        challenge: None,
        belief: None,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn means(rows: &[f64]) -> Vec<Candidate> {
        rows.iter()
            .map(|&mean| Candidate {
                action: crate::movegen::Action::Pass,
                score: 0,
                prior: 0.,
                samples: 4,
                mean,
            })
            .collect()
    }

    fn cut(field: &[Candidate], guard: Option<bool>) -> (Vec<usize>, Vec<bool>, LeaderCuts) {
        let mut arms: Vec<usize> = (0..field.len()).collect();
        let mut active = vec![true; field.len()];
        let mut cuts = LeaderCuts::default();
        let worth: Vec<_> = field.iter().map(|c| c.mean).collect();
        halve(&mut arms, &worth, &mut active, guard, &mut cuts).unwrap();
        (arms, active, cuts)
    }

    #[test]
    fn guard_swaps_the_static_leader_for_the_last_survivor() {
        // Index 0 ranks sixth of eight. The fourth best (index 4) makes way.
        let field = means(&[0.30, 0.70, 0.60, 0.10, 0.50, 0.40, 0.20, 0.65]);
        let (arms, active, cuts) = cut(&field, Some(true));
        assert_eq!(arms, vec![0, 1, 2, 7]);
        assert!(active[0] && !active[4]);
        assert_eq!(
            cuts,
            LeaderCuts {
                threatened: 1,
                protected: 1
            }
        );
        // The control arm records the same threat and cuts exactly as v19.
        let (control, _, cuts) = cut(&field, Some(false));
        assert_eq!(control, vec![1, 2, 4, 7]);
        assert_eq!(
            cuts,
            LeaderCuts {
                threatened: 1,
                protected: 0
            }
        );
        assert_eq!(cut(&field, None).0, control);
        assert_eq!(cut(&field, None).2, LeaderCuts::default());
        // Odd widths keep ceil(n/2): index 0 replaces the third survivor of five.
        let field = means(&[0.1, 0.5, 0.4, 0.3, 0.2]);
        assert_eq!(cut(&field, Some(true)).0, vec![0, 1, 2]);
        // With the static leader already surviving, the guard changes nothing.
        let inert = means(&[0.55, 0.70, 0.60, 0.10, 0.50, 0.40, 0.20, 0.65]);
        let v19 = cut(&inert, None);
        for guard in [Some(false), Some(true)] {
            let (arms, active, cuts) = cut(&inert, guard);
            assert_eq!((&arms, &active), (&v19.0, &v19.1));
            assert_eq!(cuts, LeaderCuts::default());
        }

        // Merged case: guard_never_forces_the_leader_to_win_the_final_two
        {
                // Three arms cut to two. Index 0 is last and protected into the final pair.
                let field = means(&[0.20, 0.60, 0.40]);
                let (arms, active, cuts) = cut(&field, Some(true));
                assert_eq!(arms, vec![0, 1]);
                assert_eq!(cuts.protected, 1);
                // The final pair is ranked on mean alone, so the other finalist wins.
                let worth: Vec<_> = field.iter().map(|c| c.mean).collect();
                let ranked = rank_final(active, field.clone(), false, &worth);
                assert_eq!(ranked[0].mean, 0.60);
                assert_eq!(ranked[1].mean, 0.20);
                // A pair is never cut, so there is nothing to protect at the final two.
                assert_eq!(minimum_reply_budget(2, 1), 2);
        }

    }

    #[derive(Default)]
    struct Identity {
        rows: [Vec<f32>; 2],
        evaluations: usize,
    }

    impl Scorer<f32> for Identity {
        fn submit(&mut self, slot: usize, rows: &[f32]) -> Result<(), String> {
            assert!(self.rows[slot].is_empty());
            self.rows[slot].extend(rows);
            self.evaluations += rows.len();
            Ok(())
        }
        fn ready(&mut self, _: usize) -> Result<bool, String> {
            Ok(true)
        }
        fn collect(&mut self, slot: usize, out: &mut Vec<f32>) -> Result<(), String> {
            out.append(&mut self.rows[slot]);
            Ok(())
        }
    }

    #[test]
    fn controls_follow_first_submit_once_on_the_existing_pool() {
        let workers = rayon::ThreadPoolBuilder::new()
            .num_threads(1)
            .build()
            .unwrap();
        let caller = std::thread::current().id();
        let (sender, receiver) = std::sync::mpsc::channel();
        let output = price_during_scoring(
            &workers,
            |submitted| {
                assert_eq!(std::thread::current().id(), caller);
                assert!(receiver.try_recv().is_err());
                submitted();
                submitted();
                // The caller can still collect scores with every worker busy.
                receiver
                    .recv_timeout(std::time::Duration::from_secs(5))
                    .unwrap();
                Ok(Some(12))
            },
            || {
                assert_eq!(workers.current_thread_index(), Some(0));
                sender.send(()).unwrap();
                Some(workers.install(|| 34))
            },
        )
        .unwrap();
        assert_eq!(output, (Some(12), Some(34)));

        // Merged case: only_a_completed_wave_needs_controls_without_a_submit
        {
                let workers = rayon::ThreadPoolBuilder::new()
                    .num_threads(1)
                    .build()
                    .unwrap();
                let settled = price_during_scoring(&workers, |_| Ok(Some(1)), || Some(2)).unwrap();
                assert_eq!(settled, (Some(1), Some(2)));
                let expired = price_during_scoring(
                    &workers,
                    |_| Ok(None::<u8>),
                    || -> Option<u8> { panic!("started controls for expired wave") },
                )
                .unwrap();
                assert_eq!(expired, (None, None));
        }

        // Merged case: failed_score_joins_controls_and_worker_failure_is_reported
        {
                let workers = rayon::ThreadPoolBuilder::new()
                    .num_threads(1)
                    .build()
                    .unwrap();
                let mut finished = false;
                let result = price_during_scoring(
                    &workers,
                    |submitted| {
                        submitted();
                        Err::<Option<u8>, _>("score failed".into())
                    },
                    || {
                        finished = true;
                        Some(1)
                    },
                );
                assert!(finished);
                assert_eq!(result.unwrap_err(), "score failed");
                let result = price_during_scoring(
                    &workers,
                    |submitted| {
                        submitted();
                        Ok(Some(1))
                    },
                    || -> Option<u8> { panic!("failed control") },
                );
                assert_eq!(result.unwrap_err(), "control worker panic");
        }

    }

    fn test_pipe<'a>(
        scorer: &'a mut Identity,
        busy: &'a mut [bool; 2],
        trace: &'a mut Vec<super::super::HostEvent>,
    ) -> InFlight<'a, f32> {
        InFlight {
            paired_stopping: false,
            scorer,
            busy,
            event_wait: false,
            origin: Instant::now(),
            trace: Some(trace),
            valuation: Valuation::ModelWithEmptyLeaves,
            error: None,
            snis: None,
        }
    }

    #[test]
    fn prefetch_preserves_every_slot_row_and_partial_packet() {
        use super::super::HostOperation;
        use reply::Part;
        let inputs: Vec<_> = (0..17).map(|i| i as f32 / 32.).collect();
        let until = Instant::now() + std::time::Duration::from_secs(10);
        // Include all-settled menus, a short leading group, a split inside
        // a packet, and enough packets to reuse both slots.
        for n in 0..=inputs.len() {
            for available in 0..=n {
                for split in 0..=n {
                    let mut scorer = Identity::default();
                    let mut busy = [false; 2];
                    let mut trace = Vec::new();
                    let mut pipe = test_pipe(&mut scorer, &mut busy, &mut trace);
                    let mut packets = Packets::default();
                    let timing = PipelineTiming::default();
                    let mut charged = 0;
                    let mut starts = 0;
                    let mut score = |part, rows: &[f32]| {
                        packets.score(part, &mut pipe, rows, 4, 2, until, &mut charged,
                            n as u64, &timing, &mut || starts += 1).unwrap().unwrap()
                    };
                    assert!(score(Part::Start, &inputs[..available]).is_empty());
                    assert_eq!(score(Part::First(split), &inputs[..n]), inputs[..split]);
                    assert_eq!(score(Part::Rest, &[]), inputs[split..n]);
                    assert_eq!(starts, usize::from(n > 0));
                    assert_eq!(charged, n as u64);
                    assert_eq!(scorer.evaluations, n);
                    assert_eq!(busy, [false; 2]);
                    let sent: Vec<_> = trace.iter().filter_map(|e| match e.operation {
                        HostOperation::Submit(len) => Some((e.slot, len)),
                        HostOperation::Collect => None,
                    }).collect();
                    let expected: Vec<_> = inputs[..n].chunks(4).enumerate()
                        .map(|(i, packet)| (i % 2, packet.len())).collect();
                    assert_eq!(sent, expected);
                    assert_eq!(timing.submitted_batches.load(Relaxed), sent.len() as u64);
                    assert_eq!(timing.submitted_neural.load(Relaxed), charged);
                }
            }
        }

        // Merged case: prefetch_charges_submissions_and_checks_the_delayed_result
        {
                use reply::Part;
                let mut scorer = Identity::default();
                let mut busy = [false; 2];
                let mut trace = Vec::new();
                let mut pipe = test_pipe(&mut scorer, &mut busy, &mut trace);
                let mut queue = Packets::default();
                let timing = PipelineTiming::default();
                let until = Instant::now() + std::time::Duration::from_secs(3);
                let mut spent = 0;
                let values = [0.25, 0.5, 0.75, f32::NAN];
                let first = queue.score(Part::First(2), &mut pipe, &values, 2, 2,
                    until, &mut spent, 4, &timing, &mut || {}).unwrap().unwrap();
                assert_eq!(first, values[..2]);
                assert_eq!(spent, 4);
                let bad = queue.score(Part::Rest, &mut pipe, &[], 2, 2,
                    until, &mut spent, 4, &timing, &mut || {}).unwrap_err();
                assert_eq!(bad, "invalid reply scorer output");
                let over = Packets::default().score(Part::Start, &mut pipe, &values, 2, 2,
                    until, &mut spent, 5, &timing, &mut || panic!("over budget")).unwrap_err();
                assert_eq!(over, "reply search exceeded its reserved work");
                assert_eq!(scorer.evaluations, 4);
        }

    }

    #[test]
    fn timed_packets_overlap_preserve_order_and_drop_stale_outputs() {
        let mut scorer = Identity::default();
        let mut busy = [false; 2];
        let mut events = Vec::new();
        let mut pipe = InFlight {
            paired_stopping: false,
            scorer: &mut scorer,
            busy: &mut busy,
            event_wait: false,
            origin: Instant::now(),
            trace: Some(&mut events),
            valuation: Valuation::ModelWithEmptyLeaves,
            error: None,
            snis: None,
        };
        let timing = PipelineTiming::default();
        let mut n = 0;
        pipe.submit(0, &[0.9]).unwrap();
        pipe.submit(1, &[0.8]).unwrap();
        let data = [0.1, 0.2, 0.3, 0.4, 0.5];
        let expired = Packets::default().score(
            reply::Part::All,
            &mut pipe,
            &data,
            2,
            2,
            Instant::now(),
            &mut n,
            5,
            &timing,
            &mut || panic!("expired packet"),
        )
        .unwrap();
        assert!(expired.is_none());
        assert_eq!(n, 0);
        let deadline = Instant::now() + std::time::Duration::from_secs(3);
        let mut submitted = 0;
        assert_eq!(
            Packets::default().score(
                reply::Part::All,
                &mut pipe,
                &data,
                2,
                2,
                deadline,
                &mut n,
                5,
                &timing,
                &mut || submitted += 1
            )
            .unwrap().unwrap(),
            data
        );
        assert_eq!(submitted, 1);
        assert_eq!(n, 5);
        assert_eq!(timing.submitted_batches.load(Relaxed), 3);
        assert_eq!(timing.submitted_neural.load(Relaxed), 5);
        assert_eq!(busy, [false, false]);
        let slots: Vec<_> = events.iter().map(|e| e.slot).collect();
        assert_eq!(slots, [0, 1, 0, 0, 1, 1, 0, 0, 1, 0]);
    }

    /// Best-first deepening stays inside its per-world allowance, spends it
    /// on sharp leaves, and at bags 2-7 carries more lines to the empty bag
    /// where the exact solver takes over. Real NWL23 games, both seats.
    #[test]
    #[ignore = "requires CRAB_KWG and CRAB_KLV English NWL23"]
    fn best_first_spends_its_world_allowance_on_real_games() {
        use crate::{Seat, player::cutoff, referee::Referee};
        use std::time::Duration;
        let load = |name| std::fs::read(std::env::var(name).unwrap()).unwrap();
        let lex = Kwg::from_bytes(&load("CRAB_KWG")).unwrap();
        let klv = Klv::from_bytes(&load("CRAB_KLV")).unwrap();
        let workers = rayon::ThreadPoolBuilder::new().num_threads(2).build().unwrap();
        let base = ReplySearch::new(4, "every-late").unwrap().with_later_k(Some(2)).unwrap();
        let with = |rule| base.with_extension(Some(rule)).unwrap();
        let cap = 2048u64;
        let mut totals = std::collections::BTreeMap::<&str, [u64; 4]>::new();
        let (mut seats, mut late_turns, mut late_attempts) = ([0; 2], 0, [0u64; 2]);
        for seed in [73, 3952, 2026120719] {
            let mut game = Referee::new(seed);
            let mut turn = 0;
            loop {
                let obs = game.observation(Seat::First);
                if obs.public.terminal {
                    break;
                }
                let seat = if obs.public.turn == 0 { Seat::First } else { Seat::Second };
                let view = View::of(&game.observation(seat));
                let mut field = if obs.bag_size >= 2 {
                    cutoff::deep_candidates(&lex, &klv, &view)
                } else {
                    crate::player::shortlist(&lex, &klv, &view, 1)
                };
                field.truncate(4);
                let chosen = field[0].action;
                let run = |settings: ReplySearch, budget: ReplyBudget| {
                    let mut slots = Slots::new(Identity::default());
                    let timing = PipelineTiming::default();
                    let choice = search_reply_halving(
                        &lex,
                        &klv,
                        &view,
                        field.clone(),
                        seed + turn,
                        Instant::now() + Duration::from_secs(120),
                        budget,
                        &workers,
                        Horizon::FourFromBag(0),
                        32,
                        Valuation::Model { empty_nodes: 512 },
                        &mut slots,
                        &timing,
                        |leaf| leaf.native_mp,
                        settings,
                    )
                    .unwrap();
                    let used = slots.scorer().evaluations as u64;
                    let rollouts = choice.candidates.iter().map(|c| c.samples).sum::<u64>();
                    assert!(choice.candidates.iter().all(|c| (0. ..=1.).contains(&c.mean)));
                    (choice, used, rollouts, timing)
                };
                if obs.bag_size >= 8 {
                    for rule in ["never", "hotspot", "best-first-4", "best-first-8"] {
                        let settings = with(rule);
                        let (_, used, rollouts, timing) = run(settings, ReplyBudget::Evaluations(cap));
                        assert!(used <= cap);
                        // Every world stays inside base cost plus its allowance.
                        assert!(used <= rollouts * settings.max_evaluations(4, obs.bag_size) as u64);
                        let t = totals.entry(rule).or_default();
                        t[0] += used;
                        t[1] += rollouts;
                        t[2] += timing.extension_taken.load(Relaxed);
                        t[3] += timing.extension_eligible.load(Relaxed);
                    }
                    // Deterministic on the same deals.
                    let a = run(with("best-first-8"), ReplyBudget::Evaluations(cap)).0;
                    let b = run(with("best-first-8"), ReplyBudget::Evaluations(cap)).0;
                    assert_eq!(a.action, b.action);
                    for (x, y) in a.candidates.iter().zip(&b.candidates) {
                        assert_eq!((x.action, x.samples, x.mean), (y.action, y.samples, y.mean));
                    }
                    seats[obs.public.turn] += 1;
                } else if obs.bag_size >= 2 && field.len() > 1 {
                    for (i, settings) in [base, with("best-first-16")].into_iter().enumerate() {
                        let (_, _, _, timing) = run(settings, ReplyBudget::Worlds(4));
                        late_attempts[i] += timing.late_attempts.load(Relaxed);
                    }
                    late_turns += 1;
                }
                game.play(chosen.try_into().unwrap(), |word| lex.contains_word(word)).unwrap();
                turn += 1;
            }
        }
        for (rule, [used, rollouts, taken, eligible]) in &totals {
            eprintln!(
                "best-first rule={rule} rows-per-rollout={:.3} rollouts={rollouts} taken={taken} eligible={eligible}",
                *used as f64 / *rollouts as f64
            );
        }
        eprintln!("best-first seats={seats:?} late-turns={late_turns} empty-bag-proof-attempts fixed={} best-first={}", late_attempts[0], late_attempts[1]);
        assert!(seats.iter().all(|&n| n >= 10) && late_turns >= 3);
        // From bags 2-7 four plies usually empty the bag already; deepening
        // never leaves a line short of the solver.
        assert!(late_attempts[1] >= late_attempts[0] && late_attempts[0] > 0);
        let never = totals["never"];
        let deep = totals["best-first-8"];
        assert!(deep[2] > 0 && never[2] == 0);
        assert!(deep[1] < never[1]);
    }

    /// Selective extension off reproduces fixed four plies, always-on
    /// reproduces fixed six, and the hotspot rule stays inside its charged
    /// bound, on every searched turn of real NWL23 games from both seats.
    #[test]
    #[ignore = "requires CRAB_KWG and CRAB_KLV English NWL23"]
    fn selective_extension_matches_fixed_depths_on_real_games() {
        use crate::{Seat, player::cutoff, referee::Referee};
        use std::time::Duration;
        let load = |name| std::fs::read(std::env::var(name).unwrap()).unwrap();
        let lex = Kwg::from_bytes(&load("CRAB_KWG")).unwrap();
        let klv = Klv::from_bytes(&load("CRAB_KLV")).unwrap();
        let workers = rayon::ThreadPoolBuilder::new().num_threads(2).build().unwrap();
        let base = ReplySearch::new(4, "every").unwrap().with_later_k(Some(2)).unwrap();
        let with = |rule| base.with_extension(Some(rule)).unwrap();
        let (mut turns, mut eligible, mut taken, mut seats) = (0, 0, 0, [0; 2]);
        let (mut fixed_rows, mut selective_rows, mut fixed_rollouts, mut selective_rollouts) = (0, 0, 0, 0);
        for seed in [73, 3952, 2026120719] {
            let mut game = Referee::new(seed);
            let mut turn = 0;
            loop {
                let obs = game.observation(Seat::First);
                if obs.public.terminal {
                    break;
                }
                let seat = if obs.public.turn == 0 { Seat::First } else { Seat::Second };
                let view = View::of(&game.observation(seat));
                let mut field = if obs.bag_size >= 8 {
                    cutoff::deep_candidates(&lex, &klv, &view)
                } else {
                    crate::player::shortlist(&lex, &klv, &view, 1)
                };
                field.truncate(4);
                let mut chosen = field[0].action;
                if obs.bag_size >= 8 {
                    let run = |settings: ReplySearch, horizon: Horizon| {
                        let mut slots = Slots::new(Identity::default());
                        let timing = PipelineTiming::default();
                        let choice = search_reply_halving(
                            &lex,
                            &klv,
                            &view,
                            field.clone(),
                            seed + turn,
                            Instant::now() + Duration::from_secs(120),
                            ReplyBudget::Worlds(3),
                            &workers,
                            horizon,
                            32,
                            Valuation::ModelWithEmptyLeaves,
                            &mut slots,
                            &timing,
                            |leaf| leaf.native_mp,
                            settings,
                        )
                        .unwrap();
                        let used = slots.scorer().evaluations as u64;
                        let rollouts = choice.candidates.iter().map(|c| c.samples).sum::<u64>();
                        let depth = Horizon::plies(horizon, obs.bag_size);
                        assert!(used <= rollouts * settings.max_evaluations(depth, obs.bag_size) as u64);
                        (choice, used, rollouts, timing)
                    };
                    let same = |a: &Choice, b: &Choice| {
                        assert_eq!(a.action, b.action);
                        for (x, y) in a.candidates.iter().zip(&b.candidates) {
                            assert_eq!((x.action, x.samples), (y.action, y.samples));
                            assert!((x.mean - y.mean).abs() <= 1e-4);
                        }
                    };
                    let four = Horizon::FourFromBag(0);
                    let (fixed, fixed_used, rollouts, _) = run(base, four);
                    let (never, never_used, _, never_timing) = run(with("never"), four);
                    same(&fixed, &never);
                    assert_eq!(fixed_used, never_used);
                    assert_eq!(never_timing.extension_eligible.load(Relaxed), 0);
                    let (six, six_used, _, _) = run(base, Horizon::Six);
                    let (always, always_used, _, always_timing) = run(with("always"), four);
                    same(&six, &always);
                    assert_eq!(six_used, always_used);
                    assert_eq!(
                        always_timing.extension_taken.load(Relaxed),
                        always_timing.extension_eligible.load(Relaxed)
                    );
                    let (hot, hot_used, hot_rollouts, hot_timing) = run(with("hotspot"), four);
                    // A longer line can settle the game and save its cutoff row.
                    assert!(fixed_used <= hot_used + rollouts && hot_used <= six_used + rollouts);
                    assert_eq!(hot_rollouts, rollouts);
                    assert!(hot.candidates.iter().all(|c| (0. ..=1.).contains(&c.mean)));
                    eligible += hot_timing.extension_eligible.load(Relaxed);
                    taken += hot_timing.extension_taken.load(Relaxed);
                    fixed_rows += fixed_used;
                    selective_rows += hot_used;
                    fixed_rollouts += rollouts;
                    selective_rollouts += hot_rollouts;
                    seats[obs.public.turn] += 1;
                    turns += 1;
                    chosen = hot.action;
                }
                game.play(chosen.try_into().unwrap(), |word| lex.contains_word(word))
                    .unwrap();
                turn += 1;
            }
        }
        eprintln!(
            "selective-extension turns={turns} seats={seats:?} eligible={eligible} taken={taken} fixed-rows-per-rollout={:.3} selective-rows-per-rollout={:.3}",
            fixed_rows as f64 / fixed_rollouts as f64,
            selective_rows as f64 / selective_rollouts as f64
        );
        assert!(turns >= 20 && seats.iter().all(|&n| n >= 10));
        assert!(0 < taken && taken < eligible);
    }

    #[test]
    #[ignore = "requires CRAB_KWG and CRAB_KLV English NWL23"]
    fn staged_depth_matches_uniform_games_and_counts_both_phases() {
        use crate::{Seat, player::cutoff, referee::Referee};
        use std::time::Duration;
        let load = |name| std::fs::read(std::env::var(name).unwrap()).unwrap();
        let lex = Kwg::from_bytes(&load("CRAB_KWG")).unwrap();
        let klv = Klv::from_bytes(&load("CRAB_KLV")).unwrap();
        let workers = rayon::ThreadPoolBuilder::new()
            .num_threads(2)
            .build()
            .unwrap();
        let base = ReplySearch::new(4, "every")
            .unwrap()
            .with_later_k(Some(2))
            .unwrap();
        let schedule = reply::DepthSchedule {
            finalists: 2,
            min_bag: 8,
            ..Default::default()
        };
        for seed in [73, 3952] {
            let mut game = Referee::new(seed);
            let mut turn = 0;
            loop {
                let obs = game.observation(Seat::First);
                if obs.public.terminal {
                    break;
                }
                let seat = if obs.public.turn == 0 {
                    Seat::First
                } else {
                    Seat::Second
                };
                let view = View::of(&game.observation(seat));
                let mut field = if obs.bag_size >= 8 {
                    cutoff::deep_candidates(&lex, &klv, &view)
                } else {
                    crate::player::shortlist(&lex, &klv, &view, 1)
                };
                field.truncate(4);
                let mut chosen = field[0].action;
                if obs.bag_size >= 8 {
                    let horizon = if turn % 2 == 0 {
                        Horizon::FourFromBag(0)
                    } else {
                        Horizon::Two
                    };
                    let run = |settings, horizon| {
                        let mut slots = Slots::new(Identity::default());
                        let choice = search_reply_halving(
                            &lex,
                            &klv,
                            &view,
                            field.clone(),
                            seed + turn,
                            Instant::now() + Duration::from_secs(60),
                            96,
                            &workers,
                            horizon,
                            32,
                            Valuation::ModelWithEmptyLeaves,
                            &mut slots,
                            &PipelineTiming::default(),
                            |leaf| leaf.native_mp,
                            settings,
                        )
                        .unwrap();
                        let used = slots.scorer().evaluations as u64;
                        assert!(used <= 96);
                        (choice, slots.depth_rounds, used)
                    };
                    let greedy = ReplySearch::default();
                    let greedy_schedule = reply::DepthSchedule {
                        greedy_scout: true,
                        ..schedule
                    };
                    let greedy_horizon = if obs.bag_size <= 14 {
                        Horizon::FourFromBag(0)
                    } else {
                        Horizon::Two
                    };
                    let (ordinary, _, work) = run(greedy, greedy_horizon);
                    let (scheduled, _, charged) = run(
                        ReplySearch {
                            schedule: Some(greedy_schedule),
                            ..greedy
                        },
                        greedy_horizon,
                    );
                    assert_eq!((ordinary.action, work), (scheduled.action, charged));
                    for (a, b) in ordinary.candidates.iter().zip(scheduled.candidates.iter()) {
                        assert_eq!((a.action, a.samples), (b.action, b.samples));
                        assert!((a.mean - b.mean).abs() <= 1e-4);
                    }
                    let (old, _, used) = run(base, horizon);
                    let equal = reply::DepthSchedule {
                        shallow_depth: horizon.plies(obs.bag_size),
                        ..schedule
                    };
                    let (same, rounds, charged) = run(
                        ReplySearch {
                            schedule: Some(equal),
                            ..base
                        },
                        horizon,
                    );
                    assert_eq!((old.action, used), (same.action, charged));
                    assert_eq!(rounds.iter().map(|r| r.evaluations).sum::<u64>(), charged);
                    for (a, b) in old.candidates.iter().zip(&same.candidates) {
                        assert_eq!((a.action, a.samples), (b.action, b.samples));
                        assert!((a.mean - b.mean).abs() <= 1e-4);
                    }
                    if obs.bag_size >= 8 && field.len() > 2 {
                        for percent in [25, 50] {
                            let scout = reply::DepthSchedule {
                                greedy_scout: true,
                                deep_percent: percent,
                                ..schedule
                            };
                            let (choice, rounds, used) = run(
                                ReplySearch {
                                    schedule: Some(scout),
                                    ..base
                                },
                                Horizon::FourFromBag(0),
                            );
                            assert_eq!(rounds.iter().map(|r| r.evaluations).sum::<u64>(), used);
                            assert_eq!(
                                rounds.iter().map(|r| r.rollouts).sum::<u64>(),
                                choice.candidates.iter().map(|c| c.samples).sum::<u64>()
                            );
                            for r in &rounds {
                                if r.candidates > scout.finalists {
                                    assert_eq!((r.reply_k, r.later_k), (1, 1));
                                    assert_eq!(r.plies, if obs.bag_size <= 14 { 4 } else { 2 });
                                    assert!(r.evaluations <= r.rollouts);
                                } else {
                                    assert_eq!((r.plies, r.reply_k, r.later_k), (4, 4, 2));
                                }
                            }
                        }
                    }
                    if turn < 2 {
                        let (staged, rounds, used) = run(
                            ReplySearch {
                                schedule: Some(schedule),
                                ..base
                            },
                            Horizon::FourFromBag(0),
                        );
                        assert_eq!(rounds.iter().map(|r| r.evaluations).sum::<u64>(), used);
                        assert_eq!(
                            rounds.iter().map(|r| r.rollouts).sum::<u64>(),
                            staged.candidates.iter().map(|c| c.samples).sum::<u64>()
                        );
                        assert!(
                            rounds
                                .iter()
                                .all(|r| r.plies == if r.candidates > 2 { 2 } else { 4 })
                        );
                        assert_eq!(rounds.last().unwrap().plies, 4);
                        // Replay the final comparison from its first fresh deal.
                        let last = rounds.last().unwrap();
                        let skip = rounds[..rounds.len() - 1]
                            .iter()
                            .map(|r| r.rollouts / r.candidates as u64)
                            .sum::<u64>();
                        let (_, stream) =
                            super::super::teacher::deal_stream(&view, [0; 27], seed + turn)
                                .unwrap();
                        let worlds = stream
                            .skip(skip as usize)
                            .take(last.rollouts as usize / last.candidates)
                            .collect::<Vec<_>>();
                        let finalists = &staged.candidates[..last.candidates];
                        let mp = |p: &f32| f64::from(*p);
                        let values = reply::batch(
                            &lex,
                            &klv,
                            &view,
                            finalists,
                            &worlds,
                            [0; 27],
                            4,
                            base,
                            None,
                            [0; 2],
                            Valuation::ModelWithEmptyLeaves,
                            &workers,
                            Instant::now() + Duration::from_secs(60),
                            None,
                            &|row| row.native_mp,
                            &mut |rows: &[f32]| Ok(rows.to_vec()),
                            &mp,
                        )
                        .unwrap()
                        .unwrap();
                        for (i, arm) in finalists.iter().enumerate() {
                            let mean = values
                                .iter()
                                .skip(i)
                                .step_by(last.candidates)
                                .map(|v| v.root_mp(&mp))
                                .sum::<f64>()
                                / worlds.len() as f64;
                            assert!((arm.mean - mean).abs() <= 1e-6);
                        }
                    }
                    chosen = old.action;
                }
                game.play(chosen.try_into().unwrap(), |word| lex.contains_word(word))
                    .unwrap();
                turn += 1;
            }
        }
    }

    #[test]
    #[ignore = "requires CRAB_KWG and CRAB_KLV"]
    fn fixed_late_stages_credit_the_same_worlds_to_each_survivor() {
        use crate::{Seat, player::cutoff, referee::Referee};
        use std::time::Duration;
        let load = |name| std::fs::read(std::env::var(name).unwrap()).unwrap();
        let lex = Kwg::from_bytes(&load("CRAB_KWG")).unwrap();
        let klv = Klv::from_bytes(&load("CRAB_KLV")).unwrap();
        let workers = rayon::ThreadPoolBuilder::new()
            .num_threads(2)
            .build()
            .unwrap();
        let view = (0..64)
            .find_map(|seed| {
                let mut game = Referee::new(seed);
                loop {
                    let first = game.observation(Seat::First);
                    if first.public.terminal || first.bag_size < 2 {
                        return None;
                    }
                    let seat = if first.public.turn == 0 {
                        Seat::First
                    } else {
                        Seat::Second
                    };
                    let obs = game.observation(seat);
                    let view = View::of(&obs);
                    if obs.bag_size <= 7 {
                        return Some(view);
                    }
                    let field = cutoff::deep_candidates(&lex, &klv, &view);
                    game.play(field[0].action.try_into().unwrap(), |word| {
                        lex.contains_word(word)
                    })
                    .unwrap();
                }
            })
            .unwrap();
        let mut field = cutoff::deep_candidates(&lex, &klv, &view);
        field.truncate(4);
        assert_eq!(field.len(), 4);
        let setting = ReplySearch::new(4, "every-late-taper").unwrap();
        for width in [1, 2, 3, 4] {
            let run = || {
                search_reply_halving(
                    &lex,
                    &klv,
                    &view,
                    field[..width].to_vec(),
                    111,
                    Instant::now() + Duration::from_secs(30),
                    ReplyBudget::LateStages(3),
                    &workers,
                    Horizon::FourFromBag(0),
                    32,
                    Valuation::ModelWithEmptyLeaves,
                    &mut Slots::new(Identity::default()),
                    &PipelineTiming::default(),
                    |r| r.native_mp,
                    setting,
                )
                .unwrap()
            };
            let a = run();
            let b = run();
            assert_eq!(a.rounds, 6);
            assert_eq!(a.action, b.action);
            for (i, (x, y)) in a.candidates.iter().zip(&b.candidates).enumerate() {
                assert_eq!((x.action, x.mean, x.samples), (y.action, y.mean, y.samples));
                assert_eq!(x.samples, if i < 2 { 6 } else { 3 });
            }
        }
    }

    #[test]
    #[ignore = "requires CRAB_KWG and CRAB_KLV"]
    fn fixed_eval_cap_charges_each_scored_reply_on_common_nwl23_deals() {
        use crate::{Seat, player::cutoff, referee::Referee};
        use std::time::Duration;
        let read = |key| std::fs::read(std::env::var(key).unwrap()).unwrap();
        let lex = Kwg::from_bytes(&read("CRAB_KWG")).unwrap();
        let klv = Klv::from_bytes(&read("CRAB_KLV")).unwrap();
        let game = Referee::new(73);
        let view = View::of(&game.observation(Seat::First));
        let workers = rayon::ThreadPoolBuilder::new()
            .num_threads(2)
            .build()
            .unwrap();
        let mut field = cutoff::deep_candidates(&lex, &klv, &view);
        cutoff::retain_distinct_openings(&mut field);
        field.truncate(4);
        assert_eq!(field.len(), 4);
        let until = Instant::now() + Duration::from_secs(90);
        let cap = 360;
        let legacy = super::super::search_fixed_halving(
            &lex,
            &klv,
            &view,
            field.clone(),
            359,
            until,
            cap,
            &workers,
            Horizon::Two,
            32,
            Valuation::ModelWithEmptyLeaves,
            &mut Slots::new(Identity::default()),
            &PipelineTiming::default(),
            |r| r.native_mp,
        )
        .unwrap();
        for k in [1, 2, 4, 8, 12] {
            let settings = ReplySearch::new(k, "first").unwrap();
            let timing = PipelineTiming::default();
            let mut slots = Slots::new(Identity::default());
            let choice = search_reply_halving(
                &lex,
                &klv,
                &view,
                field.clone(),
                359,
                until,
                cap,
                &workers,
                Horizon::Two,
                32,
                Valuation::ModelWithEmptyLeaves,
                &mut slots,
                &timing,
                |r| r.native_mp,
                settings,
            )
            .unwrap();
            let used = slots.scorer().evaluations as u64;
            let cost = settings.max_evaluations(2, 86) as u64;
            assert_eq!(timing.submitted_neural.load(Relaxed), used);
            assert!(used <= cap && cap - used < 2 * cost);
            if k != 12 {
                assert_eq!(used, cap);
            }
            let rollouts = choice.candidates.iter().map(|c| c.samples).sum::<u64>();
            assert_eq!(rollouts * cost, used);
            if k == 1 {
                assert_eq!(choice.action, legacy.action);
                for (a, b) in choice.candidates.iter().zip(&legacy.candidates) {
                    assert_eq!((a.action, a.samples), (b.action, b.samples));
                    assert!((a.mean - b.mean).abs() < 1e-6);
                }
            }
        }

        for later_k in [2, 4] {
            let config = ReplySearch::new(4, "every")
                .unwrap()
                .with_later_k(Some(later_k))
                .unwrap();
            let timing = PipelineTiming::default();
            let mut slots = Slots::new(Identity::default());
            let cap = 936;
            let choice = search_reply_halving(
                &lex,
                &klv,
                &view,
                field.clone(),
                359,
                until,
                cap,
                &workers,
                Horizon::FourFromBag(0),
                32,
                Valuation::ModelWithEmptyLeaves,
                &mut slots,
                &timing,
                |r| r.native_mp,
                config,
            )
            .unwrap();
            let rollouts = choice.candidates.iter().map(|c| c.samples).sum::<u64>();
            assert_eq!(timing.submitted_neural.load(Relaxed), cap);
            assert_eq!(slots.scorer().evaluations as u64, cap);
            assert_eq!(rollouts * (1 + 4 + 2 * later_k as u64), cap);
        }

        // A sixth scoreless move settles the game. Both legal root actions
        // cost zero neural rows in every world and still return match points.
        let mut view = view;
        view.scoreless = 5;
        let mut exchange = [0; 27];
        exchange[view.rack.iter().position(|&n| n > 0).unwrap()] = 1;
        let field = [
            crate::movegen::Action::Pass,
            crate::movegen::Action::Exchange(exchange),
        ]
        .map(|action| Candidate {
            action,
            score: 0,
            prior: 0.,
            samples: 0,
            mean: 0.,
        })
        .to_vec();
        let timing = PipelineTiming::default();
        let mut slots = Slots::new(Identity::default());
        let choice = search_reply_halving(
            &lex,
            &klv,
            &view,
            field,
            359,
            until,
            64u64,
            &workers,
            Horizon::Two,
            32,
            Valuation::ModelWithEmptyLeaves,
            &mut slots,
            &timing,
            |r| r.native_mp,
            ReplySearch::new(4, "first").unwrap(),
        )
        .unwrap();
        assert_eq!(choice.rounds, 32);
        assert_eq!(timing.trailing_free_worlds.load(Relaxed), 32);
        assert_eq!(timing.free_world_limit.load(Relaxed), 32);
        assert_eq!(timing.submitted_neural.load(Relaxed), 0);
        assert_eq!(timing.committed_terminal.load(Relaxed), 64);
    }

    /// With the guard off or on the control arm, the search is v19 bit for bit.
    /// On the protect arm it differs only on turns where index 0 was threatened,
    /// keeps index 0 in the final pair then, and never exceeds the cap.
    #[test]
    #[ignore = "requires CRAB_KWG and CRAB_KLV English NWL23"]
    fn leader_guard_matches_v19_unless_it_triggers_on_nwl23() {
        use crate::{Seat, player::cutoff, referee::Referee};
        use std::time::Duration;
        let read = |key| std::fs::read(std::env::var(key).unwrap()).unwrap();
        let lex = Kwg::from_bytes(&read("CRAB_KWG")).unwrap();
        let klv = Klv::from_bytes(&read("CRAB_KLV")).unwrap();
        let workers = rayon::ThreadPoolBuilder::new().num_threads(2).build().unwrap();
        let settings = ReplySearch::new(2, "every").unwrap().with_later_k(Some(2)).unwrap();
        let (mut triggered, mut quiet) = (0, 0);
        for seed in 0..24u64 {
            let mut game = Referee::new(9100 + seed);
            // Play a few static moves so boards are not all empty.
            for _ in 0..(seed % 4) {
                let obs = game.observation(Seat::First);
                let seat = if obs.public.turn == 0 { Seat::First } else { Seat::Second };
                let view = View::of(&game.observation(seat));
                let best = cutoff::deep_candidates(&lex, &klv, &view)[0].action;
                game.play(best.try_into().unwrap(), |w| lex.contains_word(w)).unwrap();
            }
            let obs = game.observation(Seat::First);
            let seat = if obs.public.turn == 0 { Seat::First } else { Seat::Second };
            let view = View::of(&game.observation(seat));
            let mut field = cutoff::deep_candidates(&lex, &klv, &view);
            field.truncate(12);
            let leader = field[0].action;
            let cap = 512;
            let run = |guard: Option<bool>| {
                let mut slots = Slots::new(Identity::default());
                slots.leader_guard = guard;
                let choice = search_reply_halving(
                    &lex,
                    &klv,
                    &view,
                    field.clone(),
                    seed * 7919,
                    Instant::now() + Duration::from_secs(600),
                    cap,
                    &workers,
                    Horizon::FourFromBag(0),
                    128,
                    Valuation::ModelWithEmptyLeaves,
                    &mut slots,
                    &PipelineTiming::default(),
                    |r| r.native_mp,
                    settings,
                )
                .unwrap();
                let used = slots.scorer().evaluations as u64;
                assert!(used <= cap);
                let trace: Vec<_> = choice
                    .candidates
                    .iter()
                    .map(|c| (c.action, c.samples, c.mean.to_bits()))
                    .collect();
                (choice.action, trace, used, choice.rounds, slots.leader_cuts)
            };
            let v19 = run(None);
            let control = run(Some(false));
            let protect = run(Some(true));
            assert_eq!(v19.4, LeaderCuts::default());
            assert_eq!((&v19.0, &v19.1, v19.2, v19.3), (&control.0, &control.1, control.2, control.3));
            assert_eq!(control.4.protected, 0);
            if control.4.threatened == 0 {
                quiet += 1;
                assert_eq!(protect.4, LeaderCuts::default());
                assert_eq!((&v19.0, &v19.1, v19.2, v19.3), (&protect.0, &protect.1, protect.2, protect.3));
            } else {
                triggered += 1;
                assert!(protect.4.protected >= 1);
                assert!(protect.1[..2].iter().any(|c| c.0 == leader), "protected leader left the final pair");
            }
        }
        eprintln!("leader guard on NWL23: {triggered} triggered, {quiet} quiet");
        assert!(triggered > 0 && quiet > 0);
    }

    /// The hybrid's halving posts a legal leader for its root after each
    /// wave (player::published), and searches the same with or without a
    /// board, and on any number of threads: the same packets to the device,
    /// the same arms, the same choice. On the simulated device, at fixed
    /// waves, in both controlled bands.
    #[test]
    #[ignore = "requires CRAB_KWG and CRAB_KLV English NWL23"]
    fn the_hybrid_halving_posts_its_leader_and_searches_the_same() {
        use crate::{Seat, player::{cutoff, published}, referee::Referee};
        use std::sync::Arc;
        use std::time::Duration;
        let read = |key| std::fs::read(std::env::var(key).unwrap()).unwrap();
        let lex = Kwg::from_bytes(&read("CRAB_KWG")).unwrap();
        let klv = Klv::from_bytes(&read("CRAB_KLV")).unwrap();
        let workers = rayon::ThreadPoolBuilder::new().num_threads(4).build().unwrap();
        let settings = ReplySearch { k: 4, later_k: 2, plies: reply::ReplyPlies::Every, ..ReplySearch::default() };
        let waves = std::num::NonZeroU32::new(1).unwrap();
        for (seed, moves) in [(0u64, 1u64), (1, 14)] {
            let mut game = Referee::new(7400 + seed);
            for _ in 0..moves {
                let obs = game.observation(Seat::First);
                let seat = if obs.public.turn == 0 { Seat::First } else { Seat::Second };
                let view = View::of(&game.observation(seat));
                let best = cutoff::deep_candidates(&lex, &klv, &view)[0].action;
                game.play(best.try_into().unwrap(), |w| lex.contains_word(w)).unwrap();
            }
            let obs = game.observation(Seat::First);
            let seat = if obs.public.turn == 0 { Seat::First } else { Seat::Second };
            let view = View::of(&game.observation(seat));
            let mut field = cutoff::deep_candidates(&lex, &klv, &view);
            field.truncate(32);
            let run = |workers: &rayon::ThreadPool| {
                let mut slots = Slots::with_slots(super::super::sim_device::SimDevice::new(0), 2, true).unwrap();
                let choice = search_reply_halving(
                    &lex, &klv, &view, field.clone(), seed * 7919 + 17,
                    Instant::now() + Duration::from_secs(3600),
                    ReplyBudget::Controlled { waves_per_cut: Some(waves) },
                    workers, Horizon::FourFromBag(0), 128,
                    Valuation::ModelWithEmptyLeaves, &mut slots, &PipelineTiming::default(),
                    |r| r.native_mp, settings,
                ).unwrap();
                let arms: Vec<_> = choice.candidates.iter().map(|c| (c.action, c.samples, c.mean.to_bits())).collect();
                format!("{:016x} {:?} {} {arms:?}", slots.scorer().digest, choice.action, choice.rounds)
            };
            let board = Arc::new(published::Board::for_root(&view));
            let watched = published::with(&board, || run(&workers));
            assert_eq!(watched, run(&workers), "the halving with a board is the halving without one");
            assert_eq!(watched, run(&rayon::ThreadPoolBuilder::new().num_threads(1).build().unwrap()), "one thread plays the same");
            let l = board.latest().expect("the halving posts");
            assert!(l.source == "reply-halving" && l.rounds > 0 && l.samples > 0, "{l:?}");
            assert!(field.iter().any(|c| c.action == l.action), "the leader is in the root field: {l:?}");
        }
    }

    /// On the clock the CPU's rollouts go on beside the net's until the turn
    /// ends, both have a part in the value of the move that is played, and it
    /// is the best of the last moves by that value. The turn ends on its
    /// clock, and at once when its caller has answered.
    #[test]
    #[ignore = "requires CRAB_KWG and CRAB_KLV English NWL23"]
    fn both_judges_work_until_the_clock_and_choose_together() {
        use crate::{Seat, belief::{RackBelief, RootBelief}, player::{cutoff, published}, referee::Referee};
        use std::{sync::Arc, time::Duration};
        crate::belief::multiset::install_from_env();
        let read = |key| std::fs::read(std::env::var(key).unwrap()).unwrap();
        let lex = Kwg::from_bytes(&read("CRAB_KWG")).unwrap();
        let klv = Klv::from_bytes(&read("CRAB_KLV")).unwrap();
        let workers = rayon::ThreadPoolBuilder::new().num_threads(4).build().unwrap();
        let settings = ReplySearch { k: 4, later_k: 2, plies: reply::ReplyPlies::Every, ..ReplySearch::default() };
        let mut game = Referee::new(7401);
        for _ in 0..12 {
            let obs = game.observation(Seat::First);
            let seat = if obs.public.turn == 0 { Seat::First } else { Seat::Second };
            let view = View::of(&game.observation(seat));
            let best = cutoff::deep_candidates(&lex, &klv, &view)[0].action;
            game.play(best.try_into().unwrap(), |w| lex.contains_word(w)).unwrap();
        }
        let obs = game.observation(Seat::First);
        let seat = if obs.public.turn == 0 { Seat::First } else { Seat::Second };
        let view = View::of(&game.observation(seat));
        let run = |time: Duration, moves: usize| {
            let mut slots = Slots::with_slots(super::super::sim_device::SimDevice::new(8000), 2, true).unwrap();
            let start = Instant::now();
            slots.root_belief = RootBelief::prepare(&lex, &klv, &view, RackBelief::BayesianSnis(3.), 17, start + time).map(Arc::new);
            let mut field = cutoff::deep_candidates(&lex, &klv, &view);
            field.truncate(moves);
            let choice = search_reply_halving(
                &lex, &klv, &view, field, 17, start + time,
                ReplyBudget::Controlled { waves_per_cut: None }, &workers, Horizon::FourFromBag(0), 128,
                Valuation::ModelWithEmptyLeaves, &mut slots, &PipelineTiming::default(), |r| r.native_mp, settings,
            ).unwrap();
            (choice, slots.control, start.elapsed())
        };
        // On a full machine the threads beside the net come last, and may get
        // a processor in one of the longer turns only.
        let slack = Duration::from_millis(if std::env::var("CRAB_TIMING_GATE").is_ok_and(|v| v == "1") { 50 } else { 2_000 });
        let both = [4, 12, 40].map(Duration::from_secs).into_iter().find_map(|time| {
            let (choice, stats, took) = run(time, 64);
            eprintln!("{} net worlds, {stats:?}, {took:?}", choice.rounds);
            assert!(took < time + slack, "{took:?}");
            assert!(stats.waves > 0);
            (stats.cpu_worlds > stats.screen as u64).then_some((choice, stats))
        });
        let (choice, stats) = both.expect("rollouts beside the net");
        assert!(stats.net_part > 0. && stats.net_part < 1.);
        let last = choice.candidates[0].samples;
        for rival in choice.candidates[1..].iter().filter(|c| c.samples == last) {
            assert!(choice.candidates[0].mean > rival.mean - 0.001, "{:?}", choice.candidates);
        }
        // A few moves soon reach the better worlds, on a full machine in one
        // of the longer turns. Nobody waits for the last of those worlds.
        let mut pace = 0.;
        let deeper = [6, 20, 60].map(Duration::from_secs).into_iter().find_map(|time| {
            let (choice, stats, took) = run(time, 4);
            eprintln!("{stats:?}, {took:?}");
            assert!(took < time + slack, "{took:?}");
            pace = stats.cpu_rollouts as f64 / took.as_secs_f64();
            (stats.deeper_worlds > 0).then_some((choice, stats))
        });
        // Four threads of their own play some 5,000 rollouts a second. With
        // next to none, the CPU never knows the moves well enough.
        assert!(deeper.is_some() || pace < 500., "{pace} rollouts a second and no better worlds");
        if let Some((choice, stats)) = deeper {
            assert!(stats.gap_se > 0. && (0. ..=1.).contains(&stats.cpu_value));
            assert!((0. ..=1.).contains(&choice.candidates[0].mean));
        }
        let board = Arc::new(published::Board::for_root(&view));
        let asked = Instant::now();
        let caller = std::thread::spawn({
            let board = board.clone();
            move || { std::thread::sleep(Duration::from_millis(1500)); board.freeze() }
        });
        published::with(&board, || run(Duration::from_secs(60), 64));
        let ended = asked.elapsed();
        assert!(ended < Duration::from_millis(1500) + 2 * slack, "{ended:?}");
        assert!(caller.join().unwrap().is_some_and(|l| (0. ..=1.).contains(&l.mean)));
    }

    /// Two moves far apart are no reason to end a turn early. A stop on the
    /// lead of both judges, had it come back, would show in a turn where the
    /// CPU has had eight batches by the middle and has not gone over to its
    /// better worlds. How long that is depends on the machine.
    #[test]
    #[ignore = "requires CRAB_KWG and CRAB_KLV English NWL23"]
    fn a_clear_lead_of_both_judges_does_not_end_the_turn() {
        use crate::{Seat, player::cutoff, referee::Referee};
        use std::time::Duration;
        let read = |key| std::fs::read(std::env::var(key).unwrap()).unwrap();
        let lex = Kwg::from_bytes(&read("CRAB_KWG")).unwrap();
        let klv = Klv::from_bytes(&read("CRAB_KLV")).unwrap();
        let workers = rayon::ThreadPoolBuilder::new().num_threads(1).build().unwrap();
        let settings = ReplySearch { k: 4, later_k: 2, plies: reply::ReplyPlies::Every, ..ReplySearch::default() };
        let view = View::of(&Referee::new(7401).observation(Seat::First));
        let best = cutoff::deep_candidates(&lex, &klv, &view).swap_remove(0);
        let pass = Candidate { action: crate::movegen::Action::Pass, score: 0, prior: best.prior - 40., ..best.clone() };
        for time in [6, 12, 24, 48].map(Duration::from_secs) {
            let mut slots = Slots::with_slots(super::super::sim_device::SimDevice::new(200), 2, true).unwrap();
            let from = Instant::now();
            search_reply_halving(
                &lex, &klv, &view, vec![best.clone(), pass.clone()], 17, from + time,
                ReplyBudget::Controlled { waves_per_cut: None }, &workers, Horizon::FourFromBag(0), 128,
                Valuation::ModelWithEmptyLeaves, &mut slots, &PipelineTiming::default(), |r| r.native_mp, settings,
            ).unwrap();
            let (took, stats) = (from.elapsed(), &slots.control);
            eprintln!("{} CPU worlds, {} better ones, {} waves, {took:?}", stats.cpu_worlds, stats.deeper_worlds, stats.waves);
            assert!(took > time - Duration::from_millis(500), "{took:?} of {time:?}");
            // 256 worlds a batch for two moves.
            if stats.deeper_worlds == 0 && stats.cpu_worlds >= 2 * 8 * 256 {
                return;
            }
        }
        eprintln!("no turn that can tell: the machine is too busy");
    }

    /// A fixed-wave hybrid replay under live SNIS does not depend on when
    /// its weights finish: with every SNIS scorer held, so that the waves'
    /// own threads score every leave, long after a free pool would have,
    /// the replay completes its screen and plays the same packets, arms and
    /// choice, bit for bit, as with the pool free.
    #[test]
    #[ignore = "requires CRAB_KWG and CRAB_KLV English NWL23"]
    fn a_hybrid_replay_is_the_same_with_its_scorers_held() {
        crate::belief::multiset::install_from_env();
        use crate::{Seat, belief::{RackBelief, RootBelief, snis}, player::cutoff, referee::Referee};
        use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering::SeqCst};
        use std::time::Duration;
        let read = |key| std::fs::read(std::env::var(key).unwrap()).unwrap();
        let lex = Kwg::from_bytes(&read("CRAB_KWG")).unwrap();
        let klv = Klv::from_bytes(&read("CRAB_KLV")).unwrap();
        let workers = rayon::ThreadPoolBuilder::new().num_threads(4).build().unwrap();
        let settings = ReplySearch { k: 4, later_k: 2, plies: reply::ReplyPlies::Every, ..ReplySearch::default() };
        let mut game = Referee::new(7401);
        for turn in 0.. {
            let obs = game.observation(Seat::First);
            let seat = if obs.public.turn == 0 { Seat::First } else { Seat::Second };
            let view = View::of(&game.observation(seat));
            // From a move on that says something about the opponent's rack.
            if turn >= 10 && RootBelief::prepare(&lex, &klv, &view, RackBelief::BayesianSnis(3.), 17, Instant::now() + Duration::from_secs(3600)).is_some_and(|b| b.weighted()) {
                break;
            }
            let best = cutoff::deep_candidates(&lex, &klv, &view)[0].action;
            game.play(best.try_into().unwrap(), |w| lex.contains_word(w)).unwrap();
        }
        let obs = game.observation(Seat::First);
        let seat = if obs.public.turn == 0 { Seat::First } else { Seat::Second };
        let obs = game.observation(seat);
        assert!(obs.bag_size >= 15, "a controlled root");
        let view = View::of(&obs);
        let mut field = cutoff::deep_candidates(&lex, &klv, &view);
        field.truncate(32);
        let run = || {
            let mut slots = Slots::with_slots(super::super::sim_device::SimDevice::new(0), 2, true).unwrap();
            let until = Instant::now() + Duration::from_secs(3600);
            slots.root_belief = RootBelief::prepare(&lex, &klv, &view, RackBelief::BayesianSnis(3.), 17, until).map(Arc::new);
            let choice = search_reply_halving(
                &lex, &klv, &view, field.clone(), 17, until,
                ReplyBudget::Controlled { waves_per_cut: std::num::NonZeroU32::new(1) },
                &workers, Horizon::FourFromBag(0), 128,
                Valuation::ModelWithEmptyLeaves, &mut slots, &PipelineTiming::default(),
                |r| r.native_mp, settings,
            ).unwrap();
            let report = slots.snis.expect("a weighted search");
            assert!(report.worlds > 0, "{report}");
            let arms: Vec<_> = choice.candidates.iter().map(|c| (c.action, c.samples, c.mean.to_bits())).collect();
            (format!("{:016x} {:?} {} {} {arms:?}", slots.scorer().digest, choice.action, choice.rounds, slots.control.screen), report)
        };
        let (free, _) = run();
        // Hold every SNIS scorer, then replay.
        static RELEASE: AtomicBool = AtomicBool::new(false);
        let pool = snis::pool(snis::threads());
        let held = std::sync::Arc::new(AtomicUsize::new(0));
        for _ in 0..pool.current_num_threads() {
            let held = held.clone();
            pool.spawn(move || {
                held.fetch_add(1, SeqCst);
                while !RELEASE.load(SeqCst) { std::thread::sleep(Duration::from_millis(1)) }
            });
        }
        while held.load(SeqCst) < pool.current_num_threads() { std::thread::yield_now() }
        let replay = std::panic::catch_unwind(std::panic::AssertUnwindSafe(run));
        RELEASE.store(true, SeqCst);
        let (replayed, report) = replay.unwrap_or_else(|p| std::panic::resume_unwind(p));
        assert_eq!(replayed, free, "the replay depended on its scorers");
        assert!(report.barrier_leaves > 0, "the waves scored their own leaves: {report}");
    }

    /// Prints one digest line per NWL23 root: the ordered packet trace
    /// (slot, length and every row), each arm's samples and mean bits and the
    /// choice, plus wall time beside a simulated device of CRAB_SIM_PACKET_US
    /// per 128-row packet (default 8000). Compare the lines of two builds.
    /// Every bag band, on both searching engines, at fixed work and on the
    /// clock, under racknet, snis-unit and bayesian (SNIS): deep-v2 through
    /// its Kept deals, and the hybrid's own dispatch (controlled reply
    /// halving at bags 15+, the streamed greedy search and its fixed
    /// halving at 8 to 14). Below 8 the hybrid does not search, and deep-v2
    /// is run alone. Every search must finish; at fixed work snis-unit must
    /// reproduce racknet's field bit for bit. CRAB_BAND_ROOTS roots per band
    /// (default 2), CRAB_BAND_MS the clock (default 400).
    #[test]
    #[ignore = "requires CRAB_KWG and CRAB_KLV English NWL23"]
    fn snis_searches_every_band_on_deep_v2_and_the_hybrid() {
        crate::belief::multiset::install_from_env();
        use crate::{Seat, belief::RackBelief, player::{cutoff, shortlist, searched_settlement::Deals}, referee::Referee};
        use std::time::Duration;
        let read = |key| std::fs::read(std::env::var(key).unwrap()).unwrap();
        let lex = Kwg::from_bytes(&read("CRAB_KWG")).unwrap();
        let klv = Klv::from_bytes(&read("CRAB_KLV")).unwrap();
        let env = |key: &str, default: u64| std::env::var(key).map_or(default, |v| v.parse().unwrap());
        let (per_band, ms) = (env("CRAB_BAND_ROOTS", 2), env("CRAB_BAND_MS", 400));
        let workers = rayon::ThreadPoolBuilder::new().num_threads(env("CRAB_SIM_THREADS", 6) as usize).build().unwrap();
        let modes = [RackBelief::RackNet, RackBelief::SnisUnit, RackBelief::BayesianSnis(3.)];
        let bands: [(&str, std::ops::RangeInclusive<usize>); 4] = [("31+", 31..=100), ("15-30", 15..=30), ("8-14", 8..=14), ("1-7", 1..=7)];
        let mut found = [0u64; 4];
        let mut weighted = [0u64; 4];
        let digest = |c: &crate::player::Choice| format!("{:?}", c.candidates.iter().map(|c| (c.action, c.samples, c.mean.to_bits())).collect::<Vec<_>>())
            .bytes().fold(0xcbf29ce484222325u64, |h, b| (h ^ u64::from(b)).wrapping_mul(0x100000001b3));
        for game_seed in 0..200u64 {
            if found.iter().all(|&n| n >= per_band) { break }
            let mut game = Referee::new(5200 + game_seed);
            for ply in 0..60u64 {
                let obs = game.observation(if ply % 2 == 0 { Seat::First } else { Seat::Second });
                if obs.public.terminal || obs.bag_size == 0 { break }
                let view = View::of(&obs);
                let bag = obs.bag_size;
                let b = bands.iter().position(|(_, r)| r.contains(&bag)).unwrap();
                // Roots whose last move the belief can read, one per game per band.
                let informative = crate::belief::informative(&view, RackBelief::RackNet).is_some();
                if informative && found[b] < per_band && ply % 3 == game_seed % 3 {
                    found[b] += 1;
                    let band = bands[b].0;
                    for clocked in [false, true] {
                        let mut fixed = Vec::new();
                        for mode in modes {
                            let seed = 977 * game_seed + ply;
                            let until = |s: Instant| s + if clocked { Duration::from_millis(ms) } else { Duration::from_secs(3600) };
                            // deep-v2.
                            let start = Instant::now();
                            let deals = Deals::with_belief(&lex, &klv, &view, mode, seed, until(start));
                            let (choice, trace) = cutoff::search_deep_traced_with_deals(&lex, &klv, &view, seed, until(start),
                                if clocked { u64::MAX } else { 96 }, &workers, None, deals.as_ref());
                            assert!(!choice.candidates.is_empty());
                            weighted[b] += u64::from(trace.snis.is_some_and(|r| r.worlds > 0 && mode.weighted()));
                            eprintln!("band={band} bag={bag} root={game_seed}/{ply} clocked={clocked} engine=deep-v2 mode={mode} digest={:016x} rounds={} ms={:.0} {}",
                                digest(&choice), choice.rounds, start.elapsed().as_secs_f64() * 1e3, trace.snis.map_or(String::new(), |r| r.to_string()));
                            fixed.push(digest(&choice));
                            if bag < 8 { continue }
                            // The hybrid, as spatial_leaf dispatches it.
                            let mut runs: Vec<(&str, Box<dyn Fn(&mut Slots<super::super::sim_device::SimDevice>, Vec<Candidate>, &PipelineTiming, Instant) -> Result<crate::player::Choice, String>>)> = Vec::new();
                            if bag >= 15 {
                                runs.push(("controlled", Box::new(|slots, field, timing, start| {
                                    let settings = ReplySearch { k: 4, later_k: 2, plies: reply::ReplyPlies::Every, ..ReplySearch::default() };
                                    search_reply_halving(&lex, &klv, &view, field, seed, until(start),
                                        ReplyBudget::Controlled { waves_per_cut: if clocked { None } else { std::num::NonZeroU32::new(1) } },
                                        &workers, Horizon::FourFromBag(0), 128, Valuation::ModelWithEmptyLeaves, slots, timing, |r| r.native_mp, settings)
                                })));
                            } else {
                                runs.push(("stream", Box::new(|slots, field, timing, start| {
                                    super::super::search(&lex, &klv, &view, field, seed, until(start), if clocked { u64::MAX } else { 48 },
                                        &workers, Horizon::Six, 128, Valuation::ModelWithEmptyLeaves, slots, timing, |r| r.native_mp)
                                })));
                                if !clocked {
                                    runs.push(("fixed-halving", Box::new(|slots, field, timing, start| {
                                        super::super::search_fixed_halving(&lex, &klv, &view, field, seed, until(start), 16 * 64,
                                            &workers, Horizon::Six, 128, Valuation::ModelWithEmptyLeaves, slots, timing, |r| r.native_mp)
                                    })));
                                }
                            }
                            for (name, run) in &runs {
                                let mut field = cutoff::deep_candidates(&lex, &klv, &view);
                                field.truncate(if bag >= 15 { 64 } else { 16 });
                                let mut slots = Slots::with_slots(super::super::sim_device::SimDevice::new(0), 2, true).unwrap();
                                slots.paired_stopping = true;
                                let start = Instant::now();
                                slots.root_belief = crate::belief::RootBelief::prepare(&lex, &klv, &view, mode, seed, until(start)).map(Arc::new);
                                let timing = PipelineTiming::default();
                                let choice = run(&mut slots, field, &timing, start)
                                    .unwrap_or_else(|e| panic!("hybrid {name} band={band} mode={mode}: {e}"));
                                weighted[b] += u64::from(slots.snis.is_some_and(|r| r.worlds > 0 && mode.weighted()));
                                eprintln!("band={band} bag={bag} root={game_seed}/{ply} clocked={clocked} engine=hybrid-{name} mode={mode} digest={:016x} rounds={} ms={:.0} {}",
                                    digest(&choice), choice.rounds, start.elapsed().as_secs_f64() * 1e3, slots.snis.map_or(String::new(), |r| r.to_string()));
                                fixed.push(digest(&choice));
                            }
                        }
                        if !clocked {
                            // racknet's digests, then snis-unit's, then bayesian's.
                            let n = fixed.len() / modes.len();
                            assert_eq!(fixed[..n], fixed[n..2 * n], "snis-unit differs from racknet at band {band}, root {game_seed}/{ply}");
                        }
                    }
                }
                let top = shortlist(&lex, &klv, &view, 1).remove(0);
                game.play(top.action.try_into().unwrap(), |w| lex.contains_word(w)).unwrap();
            }
        }
        eprintln!("roots by band {found:?}, weighted searches by band {weighted:?}");
        assert!(found.iter().all(|&n| n >= per_band), "too few informative roots: {found:?}");
        assert!(weighted.iter().all(|&n| n > 0), "a band never ran a weighted search: {weighted:?}");
    }

    #[test]
    #[ignore = "requires CRAB_KWG and CRAB_KLV English NWL23"]
    fn controlled_wave_trace_on_nwl23() {
        crate::belief::multiset::install_from_env();
        use crate::{Seat, player::cutoff, referee::Referee};
        use std::time::Duration;
        let read = |key| std::fs::read(std::env::var(key).unwrap()).unwrap();
        let lex = Kwg::from_bytes(&read("CRAB_KWG")).unwrap();
        let klv = Klv::from_bytes(&read("CRAB_KLV")).unwrap();
        let env = |key: &str, default: u64| std::env::var(key).map_or(default, |v| v.parse().unwrap());
        let packet_us = env("CRAB_SIM_PACKET_US", 8000);
        let roots = env("CRAB_SIM_ROOTS", 6);
        let waves = std::num::NonZeroU32::new(env("CRAB_SIM_WAVES", 1) as u32).unwrap();
        let workers = rayon::ThreadPoolBuilder::new()
            .num_threads(env("CRAB_SIM_THREADS", 6) as usize).build().unwrap();
        let settings = ReplySearch { k: 4, later_k: 2, plies: reply::ReplyPlies::Every, ..ReplySearch::default() };
        let low = env("CRAB_SIM_LOW_MOVES", 14);
        for (band, moves) in [("31+", 1u64), ("15-30", low)] {
            let mut traced = 0;
            let mut idle = vec![Duration::ZERO; 9];
            let mut total = (Duration::ZERO, Duration::ZERO);
            for seed in 0..roots {
                let mut game = Referee::new(7300 + seed);
                for _ in 0..moves + seed % 3 {
                    let obs = game.observation(Seat::First);
                    let seat = if obs.public.turn == 0 { Seat::First } else { Seat::Second };
                    let view = View::of(&game.observation(seat));
                    let best = cutoff::deep_candidates(&lex, &klv, &view)[0].action;
                    game.play(best.try_into().unwrap(), |w| lex.contains_word(w)).unwrap();
                }
                let obs = game.observation(Seat::First);
                let seat = if obs.public.turn == 0 { Seat::First } else { Seat::Second };
                let view = View::of(&game.observation(seat));
                let bag = crate::player::count(&view.unseen) - view.opponent_rack_size;
                if bag < 15 {
                    // A static-play game can drain past the band; trace the others.
                    eprintln!("skip band={band} seed={seed} bag={bag}: below the hybrid's controlled bands");
                    continue;
                }
                traced += 1;
                let mut field = cutoff::deep_candidates(&lex, &klv, &view);
                field.truncate(64);
                let mut slots = Slots::with_slots(super::super::sim_device::SimDevice::new(packet_us), 2, true).unwrap();
                // CRAB_SIM_RACK_MODEL (default uniform) sets the root belief,
                // for the SNIS gates: snis-unit must match racknet exactly.
                let model: crate::belief::RackBelief = std::env::var("CRAB_SIM_RACK_MODEL")
                    .map_or(Default::default(), |m| m.parse().unwrap());
                slots.root_belief = crate::belief::RootBelief::prepare(&lex, &klv, &view, model, seed,
                    Instant::now() + Duration::from_secs(3600)).map(Arc::new);
                let timing = PipelineTiming::default();
                let started = Instant::now();
                let choice = search_reply_halving(
                    &lex, &klv, &view, field, seed * 7919 + 17,
                    Instant::now() + Duration::from_secs(3600),
                    ReplyBudget::Controlled { waves_per_cut: Some(waves) },
                    &workers, Horizon::FourFromBag(0), 128,
                    Valuation::ModelWithEmptyLeaves, &mut slots, &timing,
                    |r| r.native_mp, settings,
                ).unwrap();
                let wall = started.elapsed();
                let screen = Duration::from_micros(slots.control.screen_us as u64);
                total.0 += wall;
                total.1 += wall - screen;
                let mut sim = super::super::sim_device::SimDevice::new(0);
                for c in &choice.candidates {
                    sim.mix(c.samples);
                    sim.mix(c.mean.to_bits());
                    sim.mix(format!("{:?}", c.action).len() as u64);
                }
                let arms = sim.digest;
                let device = slots.scorer();
                for (sum, gap) in idle.iter_mut().zip(&device.idle) {
                    *sum += *gap;
                }
                eprintln!(
                    "trace band={band} seed={seed} bag={bag} packets={} rows={} packet_digest={:016x} arm_digest={arms:016x} choice={:?} rounds={} native={} wall_ms={:.1} search_ms={:.1} {}",
                    device.packets, timing.submitted_neural.load(Relaxed), device.digest,
                    choice.action, choice.rounds, slots.control.native_branches,
                    wall.as_secs_f64() * 1e3, (wall - screen).as_secs_f64() * 1e3,
                    slots.snis.map_or(String::new(), |r| r.to_string()),
                );
            }
            let gaps: Vec<_> = idle.iter().map(|d| format!("{:.1}", d.as_secs_f64() * 1e3)).collect();
            eprintln!("total band={band} wall_ms={:.1} search_ms={:.1} idle_ms_by_packet_in_wave=[{}]",
                total.0.as_secs_f64() * 1e3, total.1.as_secs_f64() * 1e3, gaps.join(","));
            assert!(traced > 0, "no root of band {band} traced");
        }
    }
}
