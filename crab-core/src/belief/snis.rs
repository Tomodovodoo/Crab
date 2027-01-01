//! Self-normalised importance sampling of the opponent's leave during search.
//!
//! Search starts at once on worlds whose leave L was drawn from a proposal
//! with an exact density q (the 5% uniform share mixed with RackNet). Each
//! world then carries
//!
//! ```text
//! log W = log prior(L) - log q(L) + log Psi(L)
//! Psi(L) = P(seen move | R) / ways(R, T),   R = L + T
//! ```
//!
//! where prior is the physical leave prior P_unif(L) (or the exact pinned
//! mass), T the tiles played and P the static softmax of the Bayesian model.
//! The divisor ways(R, T) turns the leave prior into the rack prior: the
//! opponent's seven tiles were a uniform physical draw, so a rack's prior is
//! ways(U_pre, L + T) = P_unif(L) * ways(U_pre, T) / ways(R, T). The refill is
//! uniform from U' - L under both target and proposal and cancels.
//! Exchanges and passes take W = 1.
//!
//! The target mixes that posterior with the proposal
//! ([`static_share`]): with a the static read's share, a world weighs
//! a W / mean(W) + 1 - a. The mean is taken over the worlds so far at each
//! wave boundary. The proposal's part, its uniform share included, is what
//! an opponent the static read misjudges keeps. a is fitted by bag.
//!
//! Psi is scored on a background pool while the wave's rollouts run and is
//! read only at the wave boundary, so fixed-work results do not depend on
//! thread counts or timing.
//!
//! ESS tempering. When ESS/N falls below [`ESS_FLOOR`], weights become W^gamma
//! for the largest gamma in [0, 1] that restores the floor. Gamma 1 is exact
//! Bayes and gamma 0 is the proposal itself, never uniform. Tempering is a
//! deliberate bias toward the proposal, traded for variance; the book counts
//! how often it binds.
use super::{LastMove, LeaveModel, Policy, Predictor, Scored, Seen, count, single::{binomial, minus, plus}, ways};
use crate::{Rack, klv::Klv, movegen::Kwg, player::Rng, tuned::OPPONENT_READ};
use std::{collections::HashMap, sync::Mutex};

/// Share of the uniform physical prior in the proposal mixture.
pub const EPSILON: f64 = super::UNIFORM_SHARE;
/// Smallest ESS/N tolerated before tempering.
pub const ESS_FLOOR: f64 = 0.25;
const BISECTIONS: usize = 40;

/// How a placement made with `bag` tiles in the bag is read: points of static
/// equity a unit of log odds takes, the share of moves that ignore equity,
/// and the static read's share of the target beside RackNet and beside a
/// plain draw.
///
/// Strong engines follow static equity closely in the first turns and
/// loosely near the end of the bag, where they play for the endgame.
/// `tools/tune.py` fits the four together to what players of recorded games
/// really kept (`tools/fixtures/tune/README.md`).
fn fitted(bag: usize) -> (f32, f32, f64, f64) {
    let row = OPPONENT_READ.iter().find(|r| bag <= r.0).unwrap_or(&OPPONENT_READ[OPPONENT_READ.len() - 1]);
    (row.1, row.2, row.3, row.4)
}

/// The static read's share of the target after a placement, by the bag before
/// it; the rest is the proposal: RackNet with its uniform share where it has
/// `learned` the lexicon, else the physical prior.
pub fn static_share(bag: usize, learned: bool) -> f64 {
    let (_, _, net, prior) = fitted(bag);
    if learned { net } else { prior }
}
/// Fewest unique leaves scored per root before the posterior is frozen into
/// particles: the cap of a turn of half a second or less ([`score_cap`]).
/// Held-out NLL cannot place it, being flat from 64 to 1,024 worlds by
/// construction (it reads the exact density at the true leave). At this cap
/// the frozen unique-leaf ESS was never below 32 on the 512 V1 holdout roots
/// (minimum 52.3 at bags 15+, 32.9 at 8-14).
pub const SCORE_CAP: usize = 256;
/// Most unique leaves scored, for turns and analyses of 16 seconds and more.
pub const MOST_SCORED: usize = 8192;
/// Scores a root remembers. An analysis goes on drawing new leaves after the
/// freeze, and works out again what is past this.
const REMEMBERED: usize = 1 << 17;

/// Unique leaves a root with `budget` left scores before it freezes. After
/// the freeze no gap's standard error falls below its spread over the root
/// of the particles' ESS, about half the cap: 0.019 match points at 256
/// leaves, which keeps close roots from ever settling, 0.007 at 2,048 and
/// 0.0035 at 8,192. A leaf costs about 0.1 ms and is scored only with the
/// first world that holds it, whose own rollouts cost far more. Doubling
/// steps, so that a far deadline (fixed work) always gives the same cap. The
/// wave that crosses it is scored whole, so a root scores at most one wave's
/// leaves past it.
pub fn score_cap(budget: std::time::Duration) -> usize {
    let wanted = (budget.as_secs_f64() * 512.).clamp(SCORE_CAP as f64, MOST_SCORED as f64) as usize;
    1 << wanted.ilog2()
}

// Every proposal implements the one shared `belief::LeaveModel`
// (belief::pins): `kept` are tiles pinned as kept, `avoid` tiles pinned as
// drawn, and `rest` the unpinned part L' of the leave L = kept + L'. SNIS
// reads only the proposal's own `log_q_rest`, never a ratio of `log_p`.

/// Pool left for L' once the pins are removed.
fn free(pool: &Rack, kept: &Rack, avoid: &Rack) -> Rack {
    minus(&minus(pool, kept).expect("kept pins are unseen"), avoid).expect("drawn pins are unseen")
}

/// Hypergeometric log probability of drawing `tiles` from `pool`.
pub fn log_uniform(pool: &Rack, tiles: &Rack) -> f64 {
    if tiles.iter().zip(pool).any(|(k, n)| k > n) {
        return f64::NEG_INFINITY;
    }
    ways(pool, tiles).ln() - binomial(count(pool), count(tiles)).ln()
}

/// The physical prior: every leave of size k from U' by its count of
/// physical subsets.
pub struct Uniform {
    pub pool: Rack,
    pub k: usize,
}

impl LeaveModel for Uniform {
    fn kept_size(&self) -> usize { self.k }
    fn pool(&self) -> &Rack { &self.pool }
    fn log_p(&self, leave: &Rack) -> f64 {
        if count(leave) != self.k { return f64::NEG_INFINITY }
        log_uniform(&self.pool, leave)
    }
    fn sample_rest(&self, kept: &Rack, avoid: &Rack, rng: &mut Rng) -> (Rack, f64) {
        let left = free(&self.pool, kept, avoid);
        let rest = super::single::draw(&left, self.k - count(kept), rng);
        (rest, log_uniform(&left, &rest))
    }
    fn log_q_rest(&self, kept: &Rack, avoid: &Rack, rest: &Rack) -> f64 {
        if count(kept) + count(rest) != self.k { return f64::NEG_INFINITY }
        log_uniform(&free(&self.pool, kept, avoid), rest)
    }
}

/// q_mix = (1 - eps) q_theta + eps * prior, both read on L' given the pins.
pub fn log_mix(log_q: f64, log_prior: f64) -> f64 {
    let a = (1. - EPSILON).ln() + log_q;
    let b = EPSILON.ln() + log_prior;
    let m = a.max(b);
    if m == f64::NEG_INFINITY { return m }
    m + ((a - m).exp() + (b - m).exp()).ln()
}

/// Draw `size` tiles in sequence from the pool and return the first `split`
/// of them separately. The RNG use and the result are exactly
/// `single::draw(pool, size)`; the first `split` tiles are a uniform leave
/// and the rest a uniform refill from its complement.
pub fn draw_split(pool: &Rack, split: usize, size: usize, rng: &mut Rng) -> (Rack, Rack) {
    let mut tiles = Vec::with_capacity(count(pool));
    for (tile, &n) in pool.iter().enumerate() {
        tiles.extend(std::iter::repeat_n(tile, n.into()));
    }
    let (mut first, mut all) = ([0; 27], [0; 27]);
    for i in 0..size {
        let j = i + rng.below(tiles.len() - i);
        tiles.swap(i, j);
        all[tiles[i]] += 1;
        if i < split {
            first[tiles[i]] += 1;
        }
    }
    (first, all)
}

/// One world's opponent rack with its leave and its log importance ratio
/// before the likelihood. `approximate` marks an estimated split mass that
/// the weight corrects.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TracedLeave {
    pub rack: Rack,
    pub leave: Rack,
    /// log prior(L) - log q_mix(L). Zero where the move carries no weight.
    pub log_ratio: f64,
    /// The world's weight needs Psi(leave).
    pub scored: bool,
}

/// The static choice model's log Psi with a per-root cache. A pure function
/// of the leave, so worker order never changes a value.
pub struct Likelihood<'a> {
    source: Source<'a>,
    cache: Mutex<HashMap<Rack, f64>>,
    /// The static read's share of the target ([`static_share`]).
    share: f64,
    /// Unique leaves scored before the root freezes ([`score_cap`]).
    cap: usize,
    /// Report every log W as zero (the ratio is zeroed by the caller too):
    /// every stage of SNIS runs, scoring included, with unit weights. A test
    /// of the plumbing only.
    unit: bool,
    /// Some scored leave could have played the last move (Psi above zero).
    possible: std::sync::atomic::AtomicBool,
    /// Closed once the score cap found the last move impossible: no further
    /// leave is scored, and each reads as Psi zero, as every scored one did.
    closed: std::sync::atomic::AtomicBool,
}

/// Where log Psi comes from: the static softmax over a real position, or
/// in tests a given function, so the rest of the path runs unchanged.
enum Source<'a> {
    Static { predictor: Predictor<'a>, policy: Policy, placed: Rack },
    #[cfg(test)]
    Given(fn(&Rack) -> f64),
}

impl<'a> Likelihood<'a> {
    /// The default temperature reads the move as fitted at its bag; another
    /// one scales that, so twice the default trusts the move half as much.
    pub fn new(kwg: &'a Kwg, klv: &'a Klv, last: &'a LastMove, policy: Policy, unit: bool) -> Self {
        let (points, ignored, ..) = fitted(last.bag);
        let usual = super::Settings::default().policy.temperature;
        let policy = Policy { temperature: points * policy.temperature / usual, floor: ignored };
        let source = Source::Static { predictor: Predictor::new(kwg, klv, last).with_placed(), policy, placed: last.placed() };
        Self { source, share: 1., cap: SCORE_CAP, cache: Default::default(), unit, possible: Default::default(), closed: Default::default() }
    }

    /// Mix the posterior with the proposal at this share of the static read,
    /// and freeze it at `cap` unique leaves.
    pub fn with_target(mut self, share: f64, cap: usize) -> Self {
        assert!(share > 0. && share <= 1.);
        (self.share, self.cap) = (share, cap);
        self
    }

    /// A likelihood that reads `log_psi` from a function of the leave.
    #[cfg(test)]
    pub(crate) fn given(log_psi: fn(&Rack) -> f64) -> Self {
        Self { source: Source::Given(log_psi), share: 1., cap: SCORE_CAP, cache: Default::default(), unit: false, possible: Default::default(), closed: Default::default() }
    }

    pub fn unit(&self) -> bool { self.unit }

    /// Unique leaves scored before the root freezes.
    pub fn most(&self) -> usize { self.cap }

    /// Every leave scored so far has Psi zero: no rack among them could have
    /// played the last move (a phony that stood, a move off the lexicon).
    /// Read directly, not from gamma, which can reach zero while some leave
    /// still has weight.
    pub fn impossible(&self) -> bool {
        self.cached() > 0 && !self.possible.load(std::sync::atomic::Ordering::Relaxed)
    }

    /// Scored even under `unit`, so the plumbing test also pays the cost.
    fn compute(&self, leave: &Rack) -> f64 {
        match &self.source {
            Source::Static { predictor, policy, placed } => {
                let rack = plus(leave, placed);
                let mut scored = Scored::default();
                predictor.score(&rack, &mut scored);
                let g = scored.weight(policy, &rack);
                if g > 0. { g.ln() } else { f64::NEG_INFINITY }
            }
            #[cfg(test)]
            Source::Given(f) => f(leave),
        }
    }

    /// log Psi of a leave, scoring it now if it is not cached.
    pub fn log_psi(&self, leave: &Rack) -> f64 {
        self.log_psi_timed(leave).0
    }

    /// Take over what another likelihood of the same move has scored.
    pub fn learn(&self, scores: &[(Rack, f64)]) {
        use std::sync::atomic::Ordering::Relaxed;
        if self.closed.load(Relaxed) {
            return;
        }
        if scores.iter().any(|s| s.1 > f64::NEG_INFINITY) {
            self.possible.store(true, Relaxed);
        }
        self.cache.lock().expect("likelihood cache").extend(scores.iter().copied());
    }

    /// `log_psi`, with the time spent scoring when the leave was not cached.
    fn log_psi_timed(&self, leave: &Rack) -> (f64, Option<std::time::Duration>) {
        if let Some(&v) = self.cache.lock().expect("likelihood cache").get(leave) { return (v, None) }
        if self.closed.load(std::sync::atomic::Ordering::Relaxed) {
            return (f64::NEG_INFINITY, None);
        }
        let start = std::time::Instant::now();
        let v = self.compute(leave);
        let spent = start.elapsed();
        if v > f64::NEG_INFINITY {
            self.possible.store(true, std::sync::atomic::Ordering::Relaxed);
        }
        let mut cache = self.cache.lock().expect("likelihood cache");
        if cache.len() < REMEMBERED {
            cache.insert(*leave, v);
        }
        (v, Some(spent))
    }

    /// Distinct leaves not yet cached, in first-seen order.
    fn missing(&self, leaves: &[Rack]) -> Vec<Rack> {
        if self.closed.load(std::sync::atomic::Ordering::Relaxed) {
            return Vec::new();
        }
        let cache = self.cache.lock().expect("likelihood cache");
        let mut seen = std::collections::HashSet::new();
        leaves.iter().filter(|l| !cache.contains_key(*l) && seen.insert(**l)).copied().collect()
    }

    pub fn cached(&self) -> usize { self.cache.lock().expect("likelihood cache").len() }
    pub fn is_cached(&self, leave: &Rack) -> bool { self.cache.lock().expect("likelihood cache").contains_key(leave) }
}

/// Background scorers, at normal priority: a scorer held back by the
/// scheduler costs a wave only the leave it is scoring, since the wave's
/// own thread scores the rest (`Weigher::overlap`). One pool per thread
/// count.
pub fn pool(threads: usize) -> &'static rayon::ThreadPool {
    use std::sync::OnceLock;
    static POOLS: OnceLock<Mutex<HashMap<usize, &'static rayon::ThreadPool>>> = OnceLock::new();
    let mut pools = POOLS.get_or_init(Default::default).lock().expect("snis pools");
    pools.entry(threads.max(1)).or_insert_with(|| {
        Box::leak(Box::new(
            rayon::ThreadPoolBuilder::new()
                .num_threads(threads.max(1))
                .thread_name(|i| format!("crab-snis-{i}"))
                .build()
                .expect("snis pool"),
        ))
    })
}

/// Live weighting for one root: the proposal's log ratios, the likelihood
/// and the background pool.
pub struct Weigher<'a> {
    pub likelihood: Likelihood<'a>,
    pub pool: &'static rayon::ThreadPool,
    /// The root's frozen posterior, shared with its sampler.
    pub frozen: &'a std::sync::OnceLock<Particles>,
    /// Time the search spent waiting on the scorer at wave boundaries.
    pub barrier: Barrier,
}

/// Waits at wave boundaries for leaves the background scorer had not
/// finished when the wave's own work did: while the search waits, so does
/// every rollout worker and the device. Timing only; no estimate reads it.
#[derive(Default, Debug)]
pub struct Barrier {
    waits: std::sync::atomic::AtomicU64,
    wait_ns: std::sync::atomic::AtomicU64,
    max_ns: std::sync::atomic::AtomicU64,
    leaves: std::sync::atomic::AtomicU64,
}

impl Barrier {
    /// One wave boundary that blocked on `leaves` leaves for `wait`. A
    /// boundary that blocked on none is not a wait and is not counted.
    pub(crate) fn record(&self, wait: std::time::Duration, leaves: usize) {
        use std::sync::atomic::Ordering::Relaxed;
        if leaves == 0 {
            return;
        }
        let ns = wait.as_nanos() as u64;
        self.waits.fetch_add(1, Relaxed);
        self.wait_ns.fetch_add(ns, Relaxed);
        self.max_ns.fetch_max(ns, Relaxed);
        self.leaves.fetch_add(leaves as u64, Relaxed);
    }
}

/// A wave's unscored leaves, shared by the pool's jobs and the wave's own
/// thread: each leave is claimed once, and none after the clock or `close`.
struct Queue {
    leaves: Vec<Rack>,
    until: Option<std::time::Instant>,
    state: Mutex<QueueState>,
    idle: std::sync::Condvar,
}

#[derive(Default)]
struct QueueState {
    /// The next leave to claim.
    next: usize,
    /// Claims not yet released.
    claimed: usize,
    /// Leaves scored.
    scored: usize,
    closed: bool,
    /// A pool job's panic, for the wave's thread to raise.
    panic: Option<Box<dyn std::any::Any + Send>>,
}

/// One claimed leave. Released when dropped, scored or not: a claim that
/// unwinds still lets `close` return, and closes the queue.
struct Claim<'q> {
    queue: &'q Queue,
    leave: Rack,
    scored: bool,
}

impl Drop for Claim<'_> {
    fn drop(&mut self) {
        let mut s = self.queue.lock();
        s.claimed -= 1;
        if self.scored {
            s.scored += 1;
        } else {
            s.closed = true;
        }
        if s.claimed == 0 {
            self.queue.idle.notify_all();
        }
    }
}

impl Queue {
    fn new(leaves: Vec<Rack>, until: Option<std::time::Instant>) -> Self {
        Self { leaves, until, state: Default::default(), idle: Default::default() }
    }

    /// The state, also after a panic elsewhere: no panic happens while it
    /// is held.
    fn lock(&self) -> std::sync::MutexGuard<'_, QueueState> {
        self.state.lock().unwrap_or_else(|p| p.into_inner())
    }

    fn len(&self) -> usize { self.leaves.len() }

    /// Leaves not scored yet, claimed ones included.
    fn left(&self) -> usize {
        self.leaves.len() - self.lock().scored
    }

    /// The next leave to score, or none once every leave is claimed, the
    /// clock has passed or the queue is closed.
    fn claim(&self) -> Option<Claim<'_>> {
        let mut s = self.lock();
        if s.closed || s.next >= self.leaves.len() || self.until.is_some_and(|u| std::time::Instant::now() >= u) {
            return None;
        }
        s.next += 1;
        s.claimed += 1;
        Some(Claim { queue: self, leave: self.leaves[s.next - 1], scored: false })
    }

    /// Score claimed leaves until none is left to claim. A pool job
    /// (`catch`) keeps a scorer's panic for the wave's thread, recorded
    /// before its claim is released, so `close` returns it; the wave's own
    /// thread lets it unwind.
    /// `score` is called only while its claim is held, and returns before
    /// the claim is released.
    fn drain(&self, score: impl Fn(&Rack), catch: bool) {
        while let Some(mut claim) = self.claim() {
            if catch {
                match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| score(&claim.leave))) {
                    Ok(()) => claim.scored = true,
                    Err(panic) => {
                        self.lock().panic.get_or_insert(panic);
                        return;
                    }
                }
            } else {
                score(&claim.leave);
                claim.scored = true;
            }
        }
    }

    /// Close the queue and wait until no claim is held: whether every leave
    /// was scored, and a pool job's panic if one was caught.
    fn close(&self) -> (bool, Option<Box<dyn std::any::Any + Send>>) {
        let mut s = self.lock();
        s.closed = true;
        while s.claimed > 0 {
            s = self.idle.wait(s).unwrap_or_else(|p| p.into_inner());
        }
        (s.scored == self.leaves.len(), s.panic.take())
    }
}

/// Closes a queue when dropped, unwinding included, so that no pool job
/// can read the likelihood once `overlap` has returned.
struct Closing<'q>(&'q Queue);

impl Drop for Closing<'_> {
    fn drop(&mut self) {
        self.0.close();
    }
}

/// The likelihood, for a pool job that may start after the wave (see
/// `Weigher::overlap`).
struct Shared(*const Likelihood<'static>);
// SAFETY: `Likelihood` is `Sync`; `overlap` keeps it alive while any job
// can read it.
unsafe impl Send for Shared {}

impl<'a> Weigher<'a> {
    /// Run `work` on the calling thread while the wave's new leaves are
    /// scored on the pool, then score what the pool has not reached on the
    /// calling thread, at its own priority: the wave never waits for a pool
    /// thread the scheduler holds back, only for a leave one is scoring
    /// then. Returns `work`'s result with each world's log W in the order
    /// given, bit for bit the full scoring's. With a clock (`until`, a
    /// clocked turn only) no leave is started past it, and a wave it cut
    /// short gets no weights; without one every leave is scored. A pool
    /// job's panic is raised here.
    pub fn overlap<R>(&self, worlds: &[TracedLeave], until: Option<std::time::Instant>, work: impl FnOnce() -> R) -> (R, Option<Vec<f64>>) {
        let leaves: Vec<Rack> = worlds.iter().filter(|w| w.scored).map(|w| w.leave).collect();
        let queue = std::sync::Arc::new(Queue::new(self.likelihood.missing(&leaves), until));
        // Closed however this returns, a panic included, before any job can
        // read the likelihood.
        let closing = Closing(&queue);
        // One job per pool thread, each claiming leaves until none is left.
        // A job held back until the wave has moved on finds the queue
        // closed and ends without touching it.
        for _ in 0..self.pool.current_num_threads().min(queue.len()) {
            let queue = queue.clone();
            // SAFETY: a job reads the likelihood only while it holds a
            // claim, and `close` (run by `closing` on every path) returns
            // only once no claim is held and none can be taken again, before
            // `self` and the likelihood it borrows can be dropped.
            let lik = Shared(std::ptr::from_ref(&self.likelihood).cast::<Likelihood<'static>>());
            self.pool.spawn(move || {
                let lik = lik;
                // SAFETY: the reference is formed inside a held claim and
                // ends with the call, before the claim is released.
                queue.drain(|leave| { unsafe { &*lik.0 }.log_psi(leave); }, true);
            });
        }
        let result = work();
        let ended = std::time::Instant::now();
        let late = queue.left();
        queue.drain(|leave| { self.likelihood.log_psi(leave); }, false);
        let (complete, panic) = queue.close();
        drop(closing);
        if let Some(panic) = panic {
            std::panic::resume_unwind(panic);
        }
        self.barrier.record(ended.elapsed(), late);
        (result, complete.then(|| self.log_weights(worlds)))
    }

    /// `log_weights` at a boundary that scores, on this thread, any leave
    /// the background scorer has not reached; the time spent scoring them
    /// is a barrier wait. Under `unit` no weight needs a score, so nothing
    /// is scored here and nothing waits.
    pub fn settle_weights(&self, worlds: &[TracedLeave]) -> Vec<f64> {
        if self.likelihood.unit {
            return self.log_weights(worlds);
        }
        let (mut late, mut spent) = (0, std::time::Duration::ZERO);
        let log_w = worlds.iter().map(|w| if w.scored {
            let (psi, scored_here) = self.likelihood.log_psi_timed(&w.leave);
            if let Some(t) = scored_here {
                late += 1;
                spent += t;
            }
            w.log_ratio + psi
        } else {
            w.log_ratio
        }).collect();
        self.barrier.record(spent, late);
        log_w
    }

    /// Run `body` with a `score` that queues a leave for the background
    /// pool, as the streamed pipeline does with each new world, until
    /// `until`. Its barrier wait is the scope's join: from the end of
    /// `body` to the join, on the leaves the jobs scored after `body`
    /// ended. A join whose remaining jobs only found their leave cached, or
    /// skipped it past the deadline, waited for no score and is not counted.
    pub fn stream<R>(&self, until: std::time::Instant, body: impl FnOnce(&(dyn Fn(&Rack) + Sync)) -> R) -> R {
        use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering::Relaxed};
        let (over, late) = (&AtomicBool::new(false), &AtomicUsize::new(0));
        let lik = &self.likelihood;
        let (result, ended) = self.pool.in_place_scope(|scope| {
            let score = |leave: &Rack| {
                if !lik.is_cached(leave) {
                    let leave = *leave;
                    scope.spawn(move |_| if std::time::Instant::now() < until
                        && lik.log_psi_timed(&leave).1.is_some() && over.load(Relaxed) {
                        late.fetch_add(1, Relaxed);
                    });
                }
            };
            let r = body(&score);
            over.store(true, Relaxed);
            (r, std::time::Instant::now())
        });
        self.barrier.record(ended.elapsed(), late.load(Relaxed));
        result
    }

    /// log W for worlds whose leaves are already scored, or scored here.
    /// A particle world (drawn after the freeze) is not scored: it carries
    /// its recorded log weight. Under `unit` every weight is zero.
    pub fn log_weights(&self, worlds: &[TracedLeave]) -> Vec<f64> {
        worlds.iter().map(|w| if self.likelihood.unit {
            0.
        } else if w.scored {
            w.log_ratio + self.likelihood.log_psi(&w.leave)
        } else {
            w.log_ratio
        }).collect()
    }

    /// At a wave boundary, once the root's cap of unique leaves is scored,
    /// freeze the posterior: later worlds draw their leave from the scored
    /// particles and no new leave is scored. `snis-unit` never freezes, so
    /// its draws stay those of the bare proposal.
    pub fn cap(&self, book: &mut WorldBook) {
        if self.likelihood.unit {
            return;
        }
        // A deadline answer from the published leader says what the search
        // knows at this boundary.
        crate::player::published::note_impossible_here(self.likelihood.impossible());
        let full = self.likelihood.cached() >= self.likelihood.cap;
        if !book.frozen() && !self.likelihood.impossible() {
            crate::player::published::leaves_here(full, || (book.leaves_weighed(), self.likelihood.cached()));
        }
        if book.frozen() || !full {
            return;
        }
        // A last move no scored leave could have played has no posterior
        // to freeze: the root keeps drawing fresh proposal worlds, and its
        // report says so (`IMPOSSIBLE_LAST_MOVE`). Nothing more is scored,
        // so scoring never runs into the clock: every later leave reads as
        // Psi zero, which at the gamma zero this forces weighs one, as every
        // scored world does.
        if self.likelihood.impossible() {
            self.likelihood.closed.store(true, std::sync::atomic::Ordering::Relaxed);
            return;
        }
        // Every book of this root comes from `book()`, which starts frozen
        // once the posterior is: a second freeze is a bug, never ignored.
        let particles = Particles { scored: self.likelihood.cached(), ..book.freeze() };
        assert!(self.frozen.set(particles).is_ok(), "the root's posterior froze twice");
    }

    /// Freeze the posterior as it stands, however few leaves are scored, for
    /// another search to go on from this read. Not where the last move is
    /// impossible or no world weighs anything but one: there is no posterior.
    pub fn freeze_now(&self, book: &mut WorldBook) {
        if self.likelihood.unit || book.frozen() || book.unit() || self.likelihood.impossible() {
            return;
        }
        let particles = Particles { scored: self.likelihood.cached(), ..book.freeze() };
        assert!(self.frozen.set(particles).is_ok(), "the root's posterior froze twice");
    }

    /// A new world book for this root. Once the root's posterior is frozen,
    /// every later book (a deeper analysis level, another search of the
    /// same root) starts frozen too: the same particles, the same freeze
    /// boundary and the same gamma, so no estimate mixes two posteriors.
    pub fn book(&self) -> WorldBook {
        self.frozen.get().map_or_else(|| WorldBook { share: self.likelihood.share, ..WorldBook::default() }, WorldBook::after)
    }
}

/// A frozen SNIS posterior over the leaves already scored: each early
/// world's leave at its weight under the gamma in force. A later world
/// draws a leave from it, refills uniformly, and carries the early block's
/// mean weight, so it counts as one average early world in every
/// self-normalised estimate.
#[derive(Clone, Debug)]
pub struct Particles {
    leaves: Vec<Rack>,
    /// Each particle's whole rack: a pinned deal reuses (leave, refill)
    /// pairs, whose refills honour the drawn pins.
    racks: Vec<Rack>,
    cumulative: Vec<f64>,
    /// Log weight recorded for every later world.
    pub log_w: f64,
    /// Index of the first world drawn from the particles.
    pub from: u64,
    /// Effective number of distinct leaves: (sum w)^2 / sum over leaves of
    /// (that leave's total weight)^2. Few means later worlds reuse few leaves.
    pub leaf_ess: f64,
    /// The tempering exponent the particles were weighed under.
    pub gamma: f64,
    /// The static read's share, and the mean W^gamma it was mixed at.
    share: f64,
    mean: f64,
    /// Distinct leaves scored when the posterior froze. No leave is scored
    /// after it, so the likelihood cache stays at this size.
    pub scored: usize,
}

impl Particles {
    fn draw_index(&self, rng: &mut Rng) -> usize {
        let total = *self.cumulative.last().expect("frozen posterior has particles");
        let target = (rng.next() >> 11) as f64 / (1u64 << 53) as f64 * total;
        self.cumulative.partition_point(|&c| c <= target).min(self.leaves.len() - 1)
    }
    pub fn draw(&self, rng: &mut Rng) -> Rack {
        self.leaves[self.draw_index(rng)]
    }
    /// A later pinned world: a scored (leave, rack) pair by weight.
    pub fn draw_world(&self, rng: &mut Rng) -> TracedLeave {
        let i = self.draw_index(rng);
        TracedLeave { rack: self.racks[i], leave: self.leaves[i], log_ratio: self.log_w, scored: false }
    }
    pub fn len(&self) -> usize { self.leaves.len() }
    pub fn is_empty(&self) -> bool { self.leaves.is_empty() }
    pub fn contains(&self, leave: &Rack) -> bool { self.leaves.contains(leave) }
}

/// Raw log weights of every world of a search, in draw order, and the
/// tempering exponent in force.
#[derive(Clone, Debug)]
pub struct WorldBook {
    log_w: Vec<f64>,
    /// Each world's leave and whole rack, for freezing. Empty where not
    /// traced.
    leaves: Vec<Rack>,
    racks: Vec<Rack>,
    gamma: f64,
    /// The static read's share of the target, and the mean of W^gamma over
    /// the worlds at the last boundary, by which its part is normalised.
    /// The mean stays one, unread, where the share is one.
    share: f64,
    mean: f64,
    unit: bool,
    frozen: bool,
    /// Unique-leaf ESS of the frozen particles, once frozen.
    particle_ess: Option<f64>,
    /// Wave boundaries at which tempering bound, and all wave boundaries.
    pub binding_looks: u32,
    pub looks: u32,
}

impl Default for WorldBook {
    fn default() -> Self {
        Self { log_w: Vec::new(), leaves: Vec::new(), racks: Vec::new(), gamma: 1., share: 1., mean: 1., unit: true, frozen: false, particle_ess: None, binding_looks: 0, looks: 0 }
    }
}

impl WorldBook {
    pub fn len(&self) -> usize { self.log_w.len() }
    pub fn is_empty(&self) -> bool { self.log_w.is_empty() }
    /// Every weight so far is exactly one.
    pub fn unit(&self) -> bool { self.unit }
    pub fn gamma(&self) -> f64 { self.gamma }

    /// Append a wave's worlds without their leaves. Returns their indices.
    pub fn extend(&mut self, log_w: &[f64]) -> std::ops::Range<u32> {
        let blank = TracedLeave { rack: [0; 27], leave: [0; 27], log_ratio: 0., scored: false };
        self.record(&vec![blank; log_w.len()], log_w)
    }

    /// Append a wave's worlds with their leaves and racks. Returns their
    /// indices.
    pub fn record(&mut self, worlds: &[TracedLeave], log_w: &[f64]) -> std::ops::Range<u32> {
        assert_eq!(worlds.len(), log_w.len());
        let start = self.log_w.len() as u32;
        for (&x, world) in log_w.iter().zip(worlds) {
            assert!(!x.is_nan(), "NaN world weight");
            self.unit &= x == 0.;
            self.log_w.push(x);
            self.leaves.push(world.leave);
            self.racks.push(world.rack);
        }
        start..self.log_w.len() as u32
    }

    pub fn frozen(&self) -> bool { self.frozen }

    /// An empty book that continues a frozen posterior: frozen from its
    /// first world at the particles' gamma and mixture.
    pub fn after(particles: &Particles) -> Self {
        Self { gamma: particles.gamma, share: particles.share, mean: particles.mean, frozen: true, particle_ess: Some(particles.leaf_ess), ..Self::default() }
    }

    /// The frozen particles' unique-leaf ESS: resampling them cannot make
    /// an estimate more precise than an average over this many leaves.
    pub fn particle_ess(&self) -> Option<f64> { self.particle_ess }

    /// Freeze gamma and the posterior over the worlds so far.
    pub fn freeze(&mut self) -> Particles {
        self.frozen = true;
        let mut total = 0.;
        let cumulative = (0..self.log_w.len() as u32).map(|i| { total += self.weight(i); total }).collect();
        // Later worlds weigh as the mean early one does under the frozen
        // gamma. A mixture's mean weight is one, at a W^gamma of its mean.
        let mean = if self.share == 1. { total / self.log_w.len() as f64 } else { self.mean };
        let log_w = if self.gamma == 0. || mean == 1. { 0. } else { mean.ln() / self.gamma };
        // A fixed summation order, so the ESS is the same bit for bit on
        // every run.
        let mut by_leave: std::collections::BTreeMap<Rack, f64> = Default::default();
        for (i, leave) in self.leaves.iter().enumerate() {
            *by_leave.entry(*leave).or_default() += self.weight(i as u32);
        }
        let squares: f64 = by_leave.values().map(|w| w * w).sum();
        let leaf_ess = if squares > 0. { total * total / squares } else { 0. };
        self.particle_ess = Some(leaf_ess);
        Particles { leaves: self.leaves.clone(), racks: self.racks.clone(), cumulative, log_w, from: self.log_w.len() as u64, leaf_ess, gamma: self.gamma, share: self.share, mean: self.mean, scored: 0 }
    }

    /// Weight of world i under the current exponent and mixture. Exactly 1.0
    /// for every world while all are unit worlds, and at gamma 0.
    pub fn weight(&self, i: u32) -> f64 {
        let w = self.tilted(self.log_w[i as usize]);
        if self.unit { w } else { self.mixed(w) }
    }

    /// Every world's leave and its weight.
    fn leaves_weighed(&self) -> Vec<(Rack, f64)> {
        self.leaves.iter().enumerate().map(|(i, l)| (*l, self.weight(i as u32))).collect()
    }

    /// The same for a world this book does not hold, by its log W. Once the
    /// book is frozen that is the weight of any world drawn after it.
    pub fn weigh(&self, log_w: f64) -> f64 {
        self.mixed(self.tilted(log_w))
    }

    /// W^gamma, before any mixture.
    fn tilted(&self, log_w: f64) -> f64 {
        if log_w == 0. || self.gamma == 0. { 1. } else { (self.gamma * log_w).exp() }
    }

    fn mixed(&self, tilted: f64) -> f64 {
        if self.share == 1. || self.gamma == 0. { tilted } else { self.share * tilted / self.mean + (1. - self.share) }
    }

    /// Drops the tempering where the exact weights count for `least` worlds
    /// or more. Tempering serves a few worlds; a long run has no use for its
    /// lean towards the proposal.
    pub fn trust(&mut self, least: f64) {
        if !self.frozen && !self.unit && self.gamma < 1. && self.ess_ratio(1.) * self.log_w.len() as f64 >= least {
            self.gamma = 1.;
            self.mean = if self.share == 1. { 1. } else { self.log_w.iter().map(|x| x.exp()).sum::<f64>() / self.log_w.len() as f64 };
        }
    }

    /// ESS/N of the mixture at this exponent. With r the ratio of W^gamma
    /// alone, sum w^2 / N is a^2 / r + 1 - a^2 at a mean weight of one.
    fn ess_ratio(&self, gamma: f64) -> f64 {
        let r = self.static_ess_ratio(gamma);
        let a = self.share;
        if a == 1. || r == 0. || r == 1. { r } else { 1. / (a * a / r + 1. - a * a) }
    }

    fn static_ess_ratio(&self, gamma: f64) -> f64 {
        let n = self.log_w.len();
        if n == 0 || gamma == 0. { return 1. }
        let top = self.log_w.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        if top == f64::NEG_INFINITY { return 0. }
        let (mut s, mut s2) = (0., 0.);
        for &x in &self.log_w {
            let w = (gamma * (x - top)).exp();
            s += w;
            s2 += w * w;
        }
        s * s / s2 / n as f64
    }

    pub fn ess(&self) -> f64 { self.ess_ratio(self.gamma) * self.log_w.len() as f64 }

    /// Set gamma, and the mean a mixture is normalised by, for the worlds so
    /// far at a wave boundary. Returns whether either changed, in which case
    /// every weighted table must be replayed.
    pub fn settle(&mut self) -> bool {
        self.looks += 1;
        if self.frozen {
            self.binding_looks += u32::from(self.gamma < 1.);
            return false;
        }
        let gamma = if self.unit || self.ess_ratio(1.) >= ESS_FLOOR {
            1.
        } else {
            let (mut lo, mut hi) = (0., 1.);
            for _ in 0..BISECTIONS {
                let mid = 0.5 * (lo + hi);
                if self.ess_ratio(mid) >= ESS_FLOOR { lo = mid } else { hi = mid }
            }
            lo
        };
        self.binding_looks += u32::from(gamma < 1.);
        let mean = if self.share == 1. || self.unit || gamma == 0. {
            1.
        } else {
            self.log_w.iter().map(|&x| (gamma * x).exp()).sum::<f64>() / self.log_w.len() as f64
        };
        let changed = (gamma, mean) != (self.gamma, self.mean);
        (self.gamma, self.mean) = (gamma, mean);
        changed
    }
}

/// Background scorer threads. `CRAB_SNIS_THREADS` is under test (gate 5).
pub fn threads() -> usize {
    use std::sync::OnceLock;
    static THREADS: OnceLock<usize> = OnceLock::new();
    *THREADS.get_or_init(|| std::env::var("CRAB_SNIS_THREADS").ok()
        .and_then(|v| v.parse().ok()).filter(|&n| n >= 1).unwrap_or(2))
}

/// One search's weighting, for the trace line.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Report {
    pub worlds: usize,
    pub looks: u32,
    pub binding_looks: u32,
    pub gamma: f64,
    pub ess: f64,
    pub leaves: usize,
    /// World at which the posterior froze into particles, and its
    /// unique-leaf ESS.
    pub frozen_at: Option<u64>,
    pub frozen_ess: Option<f64>,
    /// Boundaries that waited on the scorer, their total and longest wait
    /// in microseconds, and the leaves they waited for.
    pub barrier_waits: u64,
    pub barrier_us: u64,
    pub barrier_max_us: u64,
    pub barrier_leaves: u64,
    /// No scored leave could have played the last move.
    pub impossible: bool,
}

/// A token in a root's SNIS report, and in its turn's trace, when no
/// scored leave could have played the last move: its worlds are the
/// proposal's, at equal weight, unfrozen.
pub const IMPOSSIBLE_LAST_MOVE: &str = "x-crab-belief-impossible-last-move";

impl Report {
    pub fn of(book: &WorldBook, weigher: &Weigher<'_>) -> Self {
        Self {
            worlds: book.len(), looks: book.looks, binding_looks: book.binding_looks,
            gamma: book.gamma(), ess: book.ess(), leaves: weigher.likelihood.cached(),
            frozen_at: weigher.frozen.get().map(|p| p.from),
            frozen_ess: weigher.frozen.get().map(|p| p.leaf_ess),
            barrier_waits: weigher.barrier.waits.load(std::sync::atomic::Ordering::Relaxed),
            barrier_us: weigher.barrier.wait_ns.load(std::sync::atomic::Ordering::Relaxed) / 1000,
            barrier_max_us: weigher.barrier.max_ns.load(std::sync::atomic::Ordering::Relaxed) / 1000,
            barrier_leaves: weigher.barrier.leaves.load(std::sync::atomic::Ordering::Relaxed),
            impossible: weigher.likelihood.impossible(),
        }
    }
}

impl std::fmt::Display for Report {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "snis-worlds={} snis-ess={:.1} snis-gamma={:.4} snis-binding={}/{} snis-leaves={} snis-frozen-at={} snis-frozen-ess={}",
            self.worlds, self.ess, self.gamma, self.binding_looks, self.looks, self.leaves,
            self.frozen_at.map_or("none".into(), |w| w.to_string()),
            self.frozen_ess.map_or("none".into(), |e| format!("{e:.1}")))?;
        write!(f, " snis-barrier-waits={} snis-barrier-us={} snis-barrier-max-us={} snis-barrier-leaves={}",
            self.barrier_waits, self.barrier_us, self.barrier_max_us, self.barrier_leaves)?;
        if self.impossible {
            write!(f, " {IMPOSSIBLE_LAST_MOVE}")?;
        }
        Ok(())
    }
}

/// A weighted online mean that keeps its history for replay. With every
/// weight 1.0 it is `m += (x - m) / n` bit for bit.
#[derive(Clone, Debug, Default)]
pub struct Weighted {
    history: Vec<(u32, f64)>,
    pub total: f64,
    pub mean: f64,
    /// Under a mixture, its two parts: the W^gamma-weighted total and mean,
    /// folded at `gamma`, and the plain mean. The mixture's normaliser moves
    /// at every wave boundary and only recombines them.
    tilted: (f64, f64),
    plain: f64,
    gamma: f64,
}

impl Weighted {
    pub fn add(&mut self, book: &WorldBook, world: u32, x: f64) {
        self.history.push((world, x));
        if book.share == 1. {
            self.fold(book.weight(world), x);
        } else {
            self.fold_parts(book, world, x, self.history.len());
            self.combine(book);
        }
    }
    fn fold(&mut self, w: f64, x: f64) {
        if w > 0. {
            self.total += w;
            self.mean += w * (x - self.mean) / self.total;
        }
    }
    fn fold_parts(&mut self, book: &WorldBook, world: u32, x: f64, n: usize) {
        self.gamma = book.gamma;
        let w = book.tilted(book.log_w[world as usize]);
        if w > 0. {
            self.tilted.0 += w;
            self.tilted.1 += w * (x - self.tilted.1) / self.tilted.0;
        }
        self.plain += (x - self.plain) / n as f64;
    }
    fn combine(&mut self, book: &WorldBook) {
        let n = self.history.len() as f64;
        if book.unit {
            (self.total, self.mean) = (n, self.plain);
            return;
        }
        let (a, b) = (book.share * self.tilted.0 / book.mean, (1. - book.share) * n);
        self.total = a + b;
        self.mean = (a * self.tilted.1 + b * self.plain) / self.total;
    }
    /// Take the book's weights as they now stand.
    pub fn replay(&mut self, book: &WorldBook) {
        if book.share < 1. && self.gamma == book.gamma {
            if !self.history.is_empty() {
                self.combine(book);
            }
            return;
        }
        let history = std::mem::take(&mut self.history);
        *self = Self::default();
        for (i, &(world, x)) in history.iter().enumerate() {
            if book.share == 1. {
                self.fold(book.weight(world), x);
            } else {
                self.fold_parts(book, world, x, i + 1);
            }
        }
        self.history = history;
        if book.share < 1. && !self.history.is_empty() {
            self.combine(book);
        }
    }
    pub fn samples(&self) -> u64 { self.history.len() as u64 }
    /// Weighted sum of the values, the protection statistic.
    pub fn sum(&self) -> f64 { self.total * self.mean }
    pub fn values(&self) -> &[(u32, f64)] { &self.history }
}

/// Paired gap of `lead` over `other` on their common worlds, weighted:
/// (effective count, mean, SE). Values are (world, value) in world order.
/// After a freeze the SE keeps a floor for the particles' own error: the
/// weighted variance of the gap over the frozen leaf ESS, so resampling
/// the same particles never shrinks it to zero.
pub fn weighted_gap(book: &WorldBook, lead: &[(u32, f64)], other: &[(u32, f64)]) -> (f64, f64, f64) {
    let (mut i, mut j) = (0, 0);
    let mut d = Vec::new();
    while i < lead.len() && j < other.len() {
        match lead[i].0.cmp(&other[j].0) {
            std::cmp::Ordering::Less => i += 1,
            std::cmp::Ordering::Greater => j += 1,
            std::cmp::Ordering::Equal => {
                d.push((book.weight(lead[i].0), lead[i].1 - other[j].1));
                i += 1;
                j += 1;
            }
        }
    }
    let s: f64 = d.iter().map(|p| p.0).sum();
    let s2: f64 = d.iter().map(|p| p.0 * p.0).sum();
    if s <= 0. { return (0., 0., 0.) }
    let mean = d.iter().map(|(w, x)| w * x).sum::<f64>() / s;
    // Delta-method variance of a self-normalised mean.
    let var = d.iter().map(|(w, x)| w * w * (x - mean).powi(2)).sum::<f64>() / (s * s);
    let n_eff = s * s / s2;
    let floor = book.particle_ess().map_or(0., |e| {
        d.iter().map(|(w, x)| w * (x - mean).powi(2)).sum::<f64>() / s / e.max(1.)
    });
    (n_eff, mean, (var * n_eff / (n_eff - 1.).max(1.) + floor).sqrt())
}

/// The spec's control-variate estimate from its two weighted means:
/// A over hybrid worlds of V - beta C, B over control worlds of C.
pub fn controlled(a: &Weighted, b: &Weighted, beta: f64) -> f64 {
    a.mean + beta * b.mean
}

/// Proposal for one root: an exact-density leave model mixed with the
/// physical prior. Draws its worlds exactly as the unweighted path draws
/// from the same model.
pub struct Proposal {
    model: Box<dyn LeaveModel>,
    /// U' and the leave size.
    pool: Rack,
    k: usize,
    /// The move carries likelihood (a placement). Otherwise W = 1.
    scored: bool,
    refill: Refill,
}

/// How the unweighted model it wraps refills a kept leave to seven tiles,
/// so `snis-unit` consumes the RNG exactly as `racknet` does.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Refill {
    /// `racknet::Law::sample_rack`: one tile at a time by index.
    TileByTile,
    /// `multiset::Law::sample_rack` (V2): `single::draw` of the rest.
    Draw,
}

impl Proposal {
    /// A proposal refilling as V1 does.
    pub fn new(model: Box<dyn LeaveModel>, last: &LastMove) -> Self {
        Self::with_refill(model, last, Refill::TileByTile)
    }

    pub fn with_refill(model: Box<dyn LeaveModel>, last: &LastMove, refill: Refill) -> Self {
        let pool = *model.pool();
        let k = model.kept_size();
        Self { model, pool, k, scored: matches!(last.seen, Seen::Place(..)), refill }
    }

    /// The opponent's whole rack. Consumes the RNG exactly as
    /// `RootBelief::sample` does with the same model.
    pub fn sample(&self, rng: &mut Rng) -> TracedLeave {
        let none = [0; 27];
        let leave = if (rng.next() >> 11) as f64 / ((1u64 << 53) as f64) < EPSILON {
            let (leave, rack) = draw_split(&self.pool, self.k, 7, rng);
            return self.trace(leave, rack);
        } else {
            self.model.sample_rest(&none, &none, rng).0
        };
        let rack = self.refill(leave, rng);
        self.trace(leave, rack)
    }

    /// A later world from the frozen posterior: a scored leave, a uniform
    /// refill, and the particles' recorded weight. It is never scored.
    pub fn sample_particle(&self, particles: &Particles, rng: &mut Rng) -> TracedLeave {
        let leave = particles.draw(rng);
        let rack = self.refill(leave, rng);
        TracedLeave { rack, leave, log_ratio: particles.log_w, scored: false }
    }

    /// The refill rule of the wrapped model's `sample_rack`.
    fn refill(&self, leave: Rack, rng: &mut Rng) -> Rack {
        if self.refill == Refill::Draw {
            let left = super::single::minus(&self.pool, &leave).expect("a leave from the pool");
            return plus(&leave, &super::single::draw(&left, 7 - self.k, rng));
        }
        let mut rack = leave;
        for n in self.k..7 {
            let mut i = rng.below(count(&self.pool) - n);
            for (t, k) in rack.iter_mut().enumerate() {
                let left = (self.pool[t] - *k) as usize;
                if i < left {
                    *k += 1;
                    break;
                }
                i -= left;
            }
        }
        rack
    }

    fn trace(&self, leave: Rack, rack: Rack) -> TracedLeave {
        if !self.scored {
            return TracedLeave { rack, leave, log_ratio: 0., scored: false };
        }
        let none = [0; 27];
        let prior = log_uniform(&self.pool, &leave);
        let q = log_mix(self.model.log_q_rest(&none, &none, &leave), prior);
        TracedLeave { rack, leave, log_ratio: prior - q, scored: true }
    }
}

/// SNIS over a pinned position. Worlds come from the pinned RackNet
/// deal; each carries W = exp(log_prior_joint - log_q_joint) Psi(leave),
/// the uniform pinned prior of its (split, L') over the sampler's density of
/// it. A deal without joint densities (a Bayesian-particle split, or no
/// model) is refused at `prepare`. Past the score cap, later worlds reuse
/// scored (leave, refill) pairs, whose refills honour the drawn pins.
pub struct Pinned {
    deal: super::pins::PinnedRack,
    last: Option<LastMove>,
    policy: Policy,
    unit: bool,
    placement: bool,
    /// The static read's share and the score cap (`Likelihood::with_target`).
    target: (f64, usize),
    frozen: std::sync::OnceLock<Particles>,
}

impl Pinned {
    /// None for an unweighted mode, an uninformative move, or a deal with no
    /// joint densities; the caller then deals unweighted.
    pub fn prepare(
        lex: &Kwg, klv: &Klv, v: &crate::player::View, mode: super::RackBelief,
        pins: &super::pins::Pins, seed: u64, deadline: std::time::Instant,
    ) -> Option<Self> {
        if !mode.weighted() {
            return None;
        }
        let last = super::informative(v, mode)?.clone();
        let deal = super::pins::PinnedRack::prepare(lex, klv, v, super::RackBelief::RackNet, pins, seed, deadline);
        let mut policy = super::Settings::default().policy;
        if let super::RackBelief::BayesianSnis(t) = mode {
            policy.temperature = t;
        }
        let placement = matches!(last.seen, Seen::Place(..));
        let share = static_share(last.bag, super::racknet_choice(lex, klv) != super::multiset::Choice::Uniform);
        let target = (share, score_cap(deadline.saturating_duration_since(std::time::Instant::now())));
        Self::from_deal(deal, Some(last), policy, mode == super::RackBelief::SnisUnit, placement).map(|p| Self { target, ..p })
    }

    pub(crate) fn from_deal(
        deal: super::pins::PinnedRack, last: Option<LastMove>, policy: Policy, unit: bool, placement: bool,
    ) -> Option<Self> {
        deal.sample_traced(&mut Rng::new(0)).joint?;
        Some(Self { deal, last, policy, unit, placement, target: (1., SCORE_CAP), frozen: Default::default() })
    }

    /// World `world`'s rack and weight terms; worlds from the freeze on
    /// reuse scored particles.
    pub fn sample_world(&self, world: u64, rng: &mut Rng) -> TracedLeave {
        if let Some(p) = self.frozen.get() && world >= p.from {
            return p.draw_world(rng);
        }
        let t = self.deal.sample_traced(rng);
        let j = t.joint.expect("a pinned SNIS deal has joint densities");
        // Exchanges and passes weigh one against the proposal, as unpinned.
        let ratio = if self.placement && !self.unit { j.log_prior_joint - j.log_q_joint } else { 0. };
        TracedLeave { rack: t.rack, leave: j.leave, log_ratio: ratio, scored: self.placement }
    }

    pub fn weigher<'a>(&'a self, lex: &'a Kwg, klv: &'a Klv, threads: usize) -> Weigher<'a> {
        let last = self.last.as_ref().expect("a prepared pinned deal knows its last move");
        self.weigher_from(Likelihood::new(lex, klv, last, self.policy, self.unit).with_target(self.target.0, self.target.1), threads)
    }

    pub(crate) fn weigher_from<'a>(&'a self, likelihood: Likelihood<'a>, threads: usize) -> Weigher<'a> {
        Weigher { likelihood, pool: pool(threads), frozen: &self.frozen, barrier: Default::default() }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::belief::LeaveModel;
    use crate::belief::single::leaves;

    fn world(leave: Rack) -> TracedLeave {
        TracedLeave { rack: leave, leave, log_ratio: 0., scored: true }
    }

    /// A skewed exact law by brute force: weight ways(U'', L') * exp(theta . L').
    struct Tilted { pool: Rack, k: usize, theta: [f64; 27], cache: Mutex<HashMap<(Rack, Rack), (Rack, Vec<(Rack, f64)>)>> }
    impl Tilted {
        fn mass(&self, left: &Rack, rest: &Rack) -> f64 {
            ways(left, rest) * rest.iter().zip(&self.theta).map(|(&n, t)| f64::from(n) * t).sum::<f64>().exp()
        }
        fn support(&self, kept: &Rack, avoid: &Rack) -> (Rack, Vec<(Rack, f64)>) {
            if let Some(hit) = self.cache.lock().unwrap().get(&(*kept, *avoid)) {
                return hit.clone();
            }
            let built = self.build(kept, avoid);
            self.cache.lock().unwrap().insert((*kept, *avoid), built.clone());
            built
        }
        fn build(&self, kept: &Rack, avoid: &Rack) -> (Rack, Vec<(Rack, f64)>) {
            let left = free(&self.pool, kept, avoid);
            let all: Vec<_> = leaves(&left, self.k - count(kept)).into_iter().map(|r| (r, self.mass(&left, &r))).collect();
            let z: f64 = all.iter().map(|p| p.1).sum();
            (left, all.into_iter().map(|(r, m)| (r, m / z)).collect())
        }
    }
    impl LeaveModel for Tilted {
        fn kept_size(&self) -> usize { self.k }
        fn pool(&self) -> &Rack { &self.pool }
        fn log_p(&self, leave: &Rack) -> f64 { self.log_q_rest(&[0; 27], &[0; 27], leave) }
        fn sample_rest(&self, kept: &Rack, avoid: &Rack, rng: &mut Rng) -> (Rack, f64) {
            let (_, all) = self.support(kept, avoid);
            let mut u = (rng.next() >> 11) as f64 / (1u64 << 53) as f64;
            for &(r, p) in &all {
                u -= p;
                if u < 0. { return (r, p.ln()) }
            }
            let (r, p) = *all.last().unwrap();
            (r, p.ln())
        }
        fn log_q_rest(&self, kept: &Rack, avoid: &Rack, rest: &Rack) -> f64 {
            let (_, all) = self.support(kept, avoid);
            all.iter().find(|p| p.0 == *rest).map_or(f64::NEG_INFINITY, |p| p.1.ln())
        }
    }

    /// Four letters with duplicates and a blank: U' = AAA BB C ?? (8 tiles).
    fn small_pool() -> Rack {
        let mut p = [0; 27];
        p[0] = 3;
        p[1] = 2;
        p[2] = 1;
        p[26] = 2;
        p
    }

    fn tilted(k: usize) -> Tilted {
        let mut theta = [0.; 27];
        theta[0] = 0.9;
        theta[1] = -0.7;
        theta[26] = 1.3;
        Tilted { pool: small_pool(), k, theta, cache: Default::default() }
    }

    /// A synthetic likelihood with a played tile type that is also kept:
    /// Psi(L) = P(move | L + T) / ways(L + T, T) with T = {A}.
    fn psi(leave: &Rack) -> f64 {
        let mut played = [0; 27];
        played[0] = 1;
        let rack = plus(leave, &played);
        let p = 0.05 + 0.9 / (1. + (f64::from(rack[1]) - 0.6 * f64::from(rack[26]) + 0.3 * f64::from(rack[0])).exp());
        p / ways(&rack, &played)
    }

    /// Brute-force rack-level posterior: prior over seven-tile racks R
    /// containing T from the pre-move pool, times P(move | R). Mapped to the
    /// leave, it equals P_unif(L) * Psi(L) up to a constant.
    #[test]
    fn multiset_correction_matches_the_rack_prior_when_a_played_type_is_kept() {
        let mut played = [0; 27];
        played[0] = 1;
        let post = small_pool(); // U' after the move
        let pre = plus(&post, &played);
        let k = 3;
        let mut rack_level = Vec::new();
        let mut leave_level = Vec::new();
        for leave in leaves(&post, k) {
            let rack = plus(&leave, &played);
            let mv = psi(&leave) * ways(&rack, &played);
            rack_level.push(ways(&pre, &rack) * mv);
            leave_level.push(log_uniform(&post, &leave).exp() * psi(&leave));
        }
        let (a, b): (f64, f64) = (rack_level.iter().sum(), leave_level.iter().sum());
        for (x, y) in rack_level.iter().zip(&leave_level) {
            assert!((x / a - y / b).abs() < 1e-12);
        }
        // And the naive P_unif * P(move) differs on this pool.
        let naive: Vec<f64> = leaves(&post, k).iter().map(|l| log_uniform(&post, l).exp() * psi(l) * ways(&plus(l, &played), &played)).collect();
        let c: f64 = naive.iter().sum();
        assert!(naive.iter().zip(&rack_level).any(|(x, y)| (x / c - y / a).abs() > 1e-3));
    }

    #[test]
    fn draw_split_is_single_draw() {
        let p = small_pool();
        for seed in 0..200 {
            let (mut a, mut b) = (Rng::new(seed), Rng::new(seed));
            let (leave, rack) = draw_split(&p, 3, 6, &mut a);
            assert_eq!(rack, super::super::single::draw(&p, 6, &mut b));
            assert_eq!(a.next(), b.next());
            assert_eq!(count(&leave), 3);
            assert!(minus(&rack, &leave).is_some());
        }
    }

    #[test]
    fn mixture_density_is_normalised() {
        let model = tilted(3);
        let none = [0; 27];
        let total: f64 = leaves(&model.pool, 3).iter()
            .map(|l| log_mix(model.log_q_rest(&none, &none, l), log_uniform(&model.pool, l)).exp())
            .sum();
        assert!((total - 1.).abs() < 1e-12);
    }

    #[test]
    fn unit_weights_reproduce_the_plain_online_mean_bit_for_bit() {
        let mut book = WorldBook::default();
        let xs: Vec<f64> = (0..500).map(|i| ((i * 7919) % 1000) as f64 / 997.).collect();
        let worlds = book.extend(&vec![0.; xs.len()]);
        assert!(!book.settle() && book.unit());
        let mut w = Weighted::default();
        let (mut n, mut m) = (0u64, 0.);
        for (i, &x) in worlds.zip(&xs) {
            w.add(&book, i, x);
            n += 1;
            m += (x - m) / n as f64;
            assert_eq!(w.mean.to_bits(), m.to_bits());
        }
    }

    #[test]
    fn global_control_form_matches_the_per_wave_form_at_unit_weight() {
        // Main: p = V + beta (all/(n M) - common/n) per wave, online mean of p.
        let beta = 0.8226;
        let mut rng = Rng::new(9);
        let mut u = || (rng.next() >> 11) as f64 / (1u64 << 53) as f64;
        let mut book = WorldBook::default();
        let (mut a, mut b) = (Weighted::default(), Weighted::default());
        let (mut n_main, mut m_main) = (0u64, 0.);
        for wave in 0..40 {
            let n = 1 + wave % 5;
            let ctrl: Vec<f64> = (0..n * 8).map(|_| u()).collect();
            let v: Vec<f64> = ctrl[..n].iter().map(|c| 0.7 * c + 0.3 * u()).collect();
            let all: f64 = ctrl.iter().sum();
            let common: f64 = ctrl[..n].iter().sum();
            let adj = beta * (all / (n * 8) as f64 - common / n as f64);
            for x in &v {
                n_main += 1;
                m_main += (x + adj - m_main) / n_main as f64;
            }
            let ids = book.extend(&vec![0.; ctrl.len()]);
            book.settle();
            let ids: Vec<u32> = ids.collect();
            for (j, c) in ctrl.iter().enumerate() {
                b.add(&book, ids[j], *c);
                if j < n { a.add(&book, ids[j], v[j] - beta * c) }
            }
        }
        assert!((controlled(&a, &b, beta) - m_main).abs() < 1e-12);
    }

    #[test]
    fn tempering_holds_the_floor_and_falls_back_to_the_proposal() {
        let mut book = WorldBook::default();
        book.extend(&[0.1, -30., -31., -29., -40., -35., -33., -32.]);
        assert!(book.settle());
        assert!(book.gamma() < 1. && book.gamma() > 0.);
        assert!(book.ess() / book.len() as f64 >= ESS_FLOOR - 1e-9);
        assert_eq!(book.binding_looks, 1);
        let mut flat = WorldBook::default();
        flat.extend(&[0.2, 0.1, -0.1, 0.]);
        assert!(!flat.settle());
        assert_eq!(flat.gamma(), 1.);
        // Gamma 0 is equal weight on the proposal's worlds.
        let mut dead = WorldBook::default();
        let mut lw = vec![f64::NEG_INFINITY; 7];
        lw.push(0.5);
        dead.extend(&lw);
        dead.settle();
        assert_eq!(dead.gamma(), 0.);
        assert_eq!(dead.ess(), 8.);
    }

    /// Gate 3: the weighted control variate is unbiased (to its O(1/n) ratio
    /// bias) against a known posterior, and an unweighted control mean is not.
    #[test]
    fn weighted_control_variate_is_unbiased_against_a_known_posterior() {
        let k = 3;
        let model = tilted(k);
        let none = [0; 27];
        let support = leaves(&model.pool, k);
        let value = |l: &Rack| 0.2 + 0.15 * f64::from(l[0]) - 0.1 * f64::from(l[1]) + 0.08 * f64::from(l[26]);
        let target: Vec<f64> = support.iter().map(|l| log_uniform(&model.pool, l).exp() * psi(l)).collect();
        let z: f64 = target.iter().sum();
        let exact: f64 = support.iter().zip(&target).map(|(l, p)| p / z * value(l)).sum();
        let sample = |rng: &mut Rng| {
            let l = if ((rng.next() >> 11) as f64 / (1u64 << 53) as f64) < EPSILON {
                super::super::single::draw(&model.pool, k, rng)
            } else {
                model.sample_rest(&none, &none, rng).0
            };
            let prior = log_uniform(&model.pool, &l);
            (l, prior - log_mix(model.log_q_rest(&none, &none, &l), prior) + psi(&l).ln())
        };
        let beta = 0.8;
        // Enough hybrid worlds per repetition (300) that the O(1/n) ratio
        // bias of self-normalisation sits below the test's resolution; the
        // first version, at 40, was biased by 8.5 SE. Sized for the fast
        // suite: about 3 s in debug.
        let reps = 200;
        let (mut sum, mut squares, mut naive) = (0., 0., 0.);
        for rep in 0..reps {
            let mut rng = Rng::new(0x5115 + rep);
            let mut book = WorldBook::default();
            let (mut a, mut b, mut plain) = (Weighted::default(), Weighted::default(), 0.);
            for _ in 0..60 {
                let wave: Vec<_> = (0..40).map(|_| sample(&mut rng)).collect();
                // No tempering here: this checks the estimator itself.
                let ids: Vec<u32> = book.extend(&wave.iter().map(|w| w.1).collect::<Vec<_>>()).collect();
                for (j, (l, _)) in wave.iter().enumerate() {
                    // Noisy V with a control that shares its signal.
                    let noise = 0.3 * ((rng.next() >> 11) as f64 / (1u64 << 53) as f64 - 0.5);
                    let c = value(l) + noise;
                    let v = value(l) + 0.9 * noise;
                    b.add(&book, ids[j], c);
                    plain += c;
                    if j < 5 { a.add(&book, ids[j], v - beta * c) }
                }
            }
            let est = controlled(&a, &b, beta);
            sum += est;
            squares += est * est;
            naive += a.mean + beta * plain / 2400.;
        }
        let mean = sum / reps as f64;
        let se = ((squares / reps as f64 - mean * mean) / reps as f64).sqrt();
        assert!((mean - exact).abs() < 4. * se + 5e-4, "{mean} vs {exact}, SE {se}");
        let naive = naive / reps as f64;
        assert!((naive - exact).abs() > 4. * se + 2e-3, "unweighted control mean should be biased");
    }

    /// With pins, W = pinned prior(L') Psi(K + L') / q_mix(L' | pins), using
    /// the proposal's own pinned conditional and never a ratio of its
    /// unpinned density. The weighted estimate converges to the brute-force
    /// pinned Bayesian posterior.
    #[test]
    fn pinned_snis_converges_to_the_pinned_posterior() {
        let k = 4;
        let model = tilted(k);
        let mut kept = [0; 27];
        kept[26] = 1;
        let mut avoid = [0; 27];
        avoid[0] = 1;
        let left = free(&model.pool, &kept, &avoid);
        let rest = leaves(&left, k - 1);
        let f = |l: &Rack| f64::from(l[0]) + 2. * f64::from(l[2]);
        let post: Vec<f64> = rest.iter().map(|r| log_uniform(&left, r).exp() * psi(&plus(&kept, r))).collect();
        let z: f64 = post.iter().sum();
        let exact: f64 = rest.iter().zip(&post).map(|(r, p)| p / z * f(&plus(&kept, r))).sum();
        let mut rng = Rng::new(77);
        let mut book = WorldBook::default();
        let mut est = Weighted::default();
        for _ in 0..50 {
            let wave: Vec<(Rack, f64)> = (0..400).map(|_| {
                let r = if ((rng.next() >> 11) as f64 / (1u64 << 53) as f64) < EPSILON {
                    super::super::single::draw(&left, k - 1, &mut rng)
                } else {
                    model.sample_rest(&kept, &avoid, &mut rng).0
                };
                let prior = log_uniform(&left, &r);
                let q = log_mix(model.log_q_rest(&kept, &avoid, &r), prior);
                (r, prior - q + psi(&plus(&kept, &r)).ln())
            }).collect();
            let ids: Vec<u32> = book.extend(&wave.iter().map(|w| w.1).collect::<Vec<_>>()).collect();
            for (i, (r, _)) in ids.into_iter().zip(&wave) {
                est.add(&book, i, f(&plus(&kept, r)));
            }
        }
        // Delta-method SE of the self-normalised mean.
        let s: f64 = est.values().iter().map(|&(i, _)| book.weight(i)).sum();
        let var = est.values().iter().map(|&(i, x)| (book.weight(i) * (x - est.mean)).powi(2)).sum::<f64>() / (s * s);
        assert!((est.mean - exact).abs() < 4. * var.sqrt(), "{} vs {exact}, SE {}", est.mean, var.sqrt());
    }

    /// Records made before SNIS tag the blocking path `bayesian`; they must
    /// replay on it. SNIS records carry their own tag.
    #[test]
    fn record_tags_keep_old_bayesian_records_on_the_blocking_path() {
        use crate::belief::RackBelief;
        let old: [RackBelief; 2] = serde_json::from_str(r#"[{"bayesian":3.0},"uniform"]"#).unwrap();
        assert_eq!(old, [RackBelief::Bayesian(3.), RackBelief::Uniform]);
        assert!(!old[0].weighted());
        let new = serde_json::to_string(&[RackBelief::BayesianSnis(3.), RackBelief::SnisUnit]).unwrap();
        assert_eq!(new, r#"[{"bayesian-snis":3.0},"snis-unit"]"#);
        let back: [RackBelief; 2] = serde_json::from_str(&new).unwrap();
        assert!(back[0].weighted() && back[1].weighted());
        // The command line's `bayesian` is SNIS; only an old record reaches
        // the blocking path, whatever its trace label.
        assert_eq!("bayesian".parse::<RackBelief>().unwrap(), RackBelief::BayesianSnis(3.));
        assert_eq!("bayesian:6".parse::<RackBelief>().unwrap(), RackBelief::BayesianSnis(6.));
        for mode in [RackBelief::Uniform, RackBelief::RackNet, RackBelief::BayesianSnis(3.), RackBelief::SnisUnit] {
            assert_eq!(mode.as_str().parse::<RackBelief>().unwrap(), mode);
            assert_eq!(mode.to_string().parse::<RackBelief>().unwrap(), mode);
        }
        for s in ["net", "bayesian:0", "bayesian:NaN", "bayesian:inf", "bayesian:-1"] {
            assert!(s.parse::<RackBelief>().is_err(), "{s}");
        }
        for s in ["bayesian-blocking", "bayesian-blocking:6", &RackBelief::Bayesian(6.).to_string()] {
            assert!(s.parse::<RackBelief>().is_err(), "{s}");
        }
    }

    /// Past the score cap, later worlds draw scored leaves from the frozen
    /// posterior and weigh the early block's mean weight: never an unscored
    /// leave, never a silent W = 1. The combined estimate stays on the
    /// early block's SNIS posterior and so converges to the exact one.
    #[test]
    fn frozen_particles_extend_the_weighted_posterior_without_new_scores() {
        let k = 3;
        let model = tilted(k);
        let none = [0; 27];
        let support = leaves(&model.pool, k);
        let f = |l: &Rack| f64::from(l[0]) + 2. * f64::from(l[26]);
        let target: Vec<f64> = support.iter().map(|l| log_uniform(&model.pool, l).exp() * psi(l)).collect();
        let z: f64 = target.iter().sum();
        let exact: f64 = support.iter().zip(&target).map(|(l, p)| p / z * f(l)).sum();
        let mut rng = Rng::new(0xf2);
        let mut book = WorldBook::default();
        let mut est = Weighted::default();
        let early: Vec<(Rack, f64)> = (0..3000).map(|_| {
            let l = if ((rng.next() >> 11) as f64 / (1u64 << 53) as f64) < EPSILON {
                super::super::single::draw(&model.pool, k, &mut rng)
            } else {
                model.sample_rest(&none, &none, &mut rng).0
            };
            let prior = log_uniform(&model.pool, &l);
            (l, prior - log_mix(model.log_q_rest(&none, &none, &l), prior) + psi(&l).ln())
        }).collect();
        let ids: Vec<u32> = book.record(&early.iter().map(|e| world(e.0)).collect::<Vec<_>>(), &early.iter().map(|e| e.1).collect::<Vec<_>>()).collect();
        book.settle();
        for (&i, (l, _)) in ids.iter().zip(&early) {
            est.add(&book, i, f(l));
        }
        let early_mean = est.mean;
        let s1: f64 = ids.iter().map(|&i| book.weight(i)).sum();
        let se = (ids.iter().zip(&early).map(|(&i, (l, _))| (book.weight(i) * (f(l) - early_mean)).powi(2)).sum::<f64>() / (s1 * s1)).sqrt();
        let mean_weight = ids.iter().map(|&i| book.weight(i)).sum::<f64>() / ids.len() as f64;
        let particles = book.freeze();
        assert!(book.frozen() && particles.from == 3000);
        // Distinct leaves cap the effective particle count.
        let distinct = early.iter().map(|e| e.0).collect::<std::collections::HashSet<_>>().len() as f64;
        assert!(particles.leaf_ess >= 1. && particles.leaf_ess <= distinct + 1e-9);
        for _ in 0..30_000 {
            let l = particles.draw(&mut rng);
            assert!(particles.contains(&l), "a later world drew an unscored leave");
            let i = book.record(&[world(l)], &[particles.log_w]).start;
            assert!(!book.settle(), "a frozen book keeps its gamma");
            assert!((book.weight(i) / mean_weight - 1.).abs() < 1e-12);
            est.add(&book, i, f(&l));
        }
        // Resampling the frozen posterior keeps the early estimate.
        assert!((est.mean - early_mean).abs() < 0.02, "{} vs {early_mean}", est.mean);
        // The early block's own Monte Carlo error bounds the distance.
        assert!((est.mean - exact).abs() < 4. * se + 0.02, "{} vs {exact}, SE {se}", est.mean);
        // Under binding tempering the later weight is still the mean weight.
        let mut tempered = WorldBook::default();
        tempered.extend(&[0.1, -30., -31., -29., -40., -35., -33., -32.]);
        tempered.settle();
        assert!(tempered.gamma() < 1.);
        let mean = (0..8).map(|i| tempered.weight(i)).sum::<f64>() / 8.;
        let p = tempered.freeze();
        let i = tempered.extend(&[p.log_w]).start;
        assert!((tempered.weight(i) / mean - 1.).abs() < 1e-12);
    }

    fn log_psi(leave: &Rack) -> f64 {
        psi(leave).ln()
    }

    /// Pinned SNIS through the live path: the pinned RackNet deal and its
    /// joint densities, `Pinned::sample_world`, the background scorer, the
    /// world book and weighted means, then a freeze into (leave, refill)
    /// particles. Only Psi is given. The weighted estimate converges to the
    /// brute-force pinned posterior P_unif(L' | pins) Psi(K + L').
    #[test]
    fn pinned_snis_converges_to_the_brute_force_posterior_through_the_live_path() {
        use crate::belief::pins::{PinnedRack, Pins, Shape, ways as split_ways};
        // U': AAA BB C DD EEE ? (12 tiles); keep 4, draw 3.
        let mut u = [0; 27];
        u[0] = 3;
        u[1] = 2;
        u[2] = 1;
        u[3] = 2;
        u[4] = 3;
        u[26] = 1;
        let (k, shape) = (4, Shape { kept: 4, drawn: 3 });
        let mut pins = Pins::default();
        pins.kept[26] = 1;
        pins.drawn[3] = 1;
        let mut theta = [[0.; 8]; 27];
        theta[0][1] = 0.9;
        theta[0][2] = 1.4;
        theta[1][1] = -0.8;
        theta[4][1] = 0.5;
        let law = crate::belief::racknet::Law::new(u, k, theta);
        let mut deal = PinnedRack::uniform_only(&u, 7, &pins);
        deal.add_law(&law, shape, split_ways(&pins, shape));
        let pinned = Pinned::from_deal(deal, None, crate::belief::Settings::default().policy, false, true)
            .expect("a RackNet pinned deal has joint densities");
        let weigher = pinned.weigher_from(Likelihood::given(log_psi), 2);
        // Brute force over L' from U' - K - D.
        let left = free(&u, &pins.kept, &pins.drawn);
        let f = |l: &Rack| f64::from(l[0]) + 2. * f64::from(l[1]) + f64::from(l[4]);
        let rests = leaves(&left, k - 1);
        let post: Vec<f64> = rests.iter().map(|r| log_uniform(&left, r).exp() * psi(&plus(&pins.kept, r))).collect();
        let z: f64 = post.iter().sum();
        let exact: f64 = rests.iter().zip(&post).map(|(r, p)| p / z * f(&plus(&pins.kept, r))).sum();
        let mut rng = Rng::new(0x9a1);
        let mut book = WorldBook::default();
        let mut est = Weighted::default();
        let mut world = 0u64;
        let check = |t: &TracedLeave| {
            assert_eq!(count(&t.rack), 7);
            assert!(t.leave[26] >= 1 && t.rack[26] >= 1 && t.rack[3] >= 1, "pins missing from a world");
            assert!(minus(&t.rack, &t.leave).is_some() && minus(&u, &t.rack).is_some());
        };
        for _ in 0..60 {
            let wave: Vec<_> = (0..200).map(|_| { world += 1; pinned.sample_world(world - 1, &mut rng) }).collect();
            wave.iter().for_each(check);
            let log_w = weigher.overlap(&wave, None, || ()).1.expect("weights");
            let ids = book.record(&wave, &log_w);
            if book.settle() {
                est.replay(&book);
            }
            weigher.cap(&mut book);
            for (i, t) in ids.zip(&wave) {
                est.add(&book, i, f(&t.leave));
            }
        }
        let se = |est: &Weighted, book: &WorldBook| {
            let s: f64 = est.values().iter().map(|&(i, _)| book.weight(i)).sum();
            (est.values().iter().map(|&(i, x)| (book.weight(i) * (x - est.mean)).powi(2)).sum::<f64>() / (s * s)).sqrt()
        };
        let first = se(&est, &book);
        assert!((est.mean - exact).abs() < 4. * first + 2e-3, "{} vs {exact}, SE {first}", est.mean);
        // Freeze (the cap is not reached on this small pool) and keep going
        // on reused particles: pins kept, leaves scored, estimate unchanged.
        let scored = weigher.likelihood.cached();
        pinned.frozen.set(book.freeze()).unwrap();
        let before = est.mean;
        for _ in 0..20_000 {
            let t = pinned.sample_world(world, &mut rng);
            world += 1;
            check(&t);
            assert!(!t.scored);
            let log_w = weigher.log_weights(&[t]);
            let i = book.record(&[t], &log_w).start;
            est.add(&book, i, f(&t.leave));
        }
        assert_eq!(weigher.likelihood.cached(), scored, "a frozen pinned deal scored a new leave");
        assert!((est.mean - before).abs() < 0.03, "{} vs {before}", est.mean);
        assert!((est.mean - exact).abs() < 4. * first + 0.03, "{} vs {exact}", est.mean);
    }

    /// snis-unit with pins deals racknet's pinned worlds: the same rack and
    /// the same random numbers consumed, world by world, on the model share
    /// and on the 5% uniform share alike, with every weight one.
    #[test]
    fn pinned_snis_unit_deals_racknets_pinned_worlds() {
        use crate::belief::pins::{PinnedRack, Pins, Shape, ways as split_ways};
        let mut u = [0; 27];
        for (t, n) in [(0, 3), (1, 2), (2, 1), (3, 2), (4, 3), (18, 2), (26, 1)] { u[t] = n }
        let (k, shape) = (4, Shape { kept: 4, drawn: 3 });
        let mut pins = Pins::default();
        pins.kept[26] = 1;
        pins.drawn[3] = 1;
        let mut theta = [[0.; 8]; 27];
        theta[0][1] = 0.9;
        theta[4][2] = -0.7;
        theta[18][1] = 0.4;
        let law = crate::belief::racknet::Law::new(u, k, theta);
        let deal = || {
            let mut d = PinnedRack::uniform_only(&u, 7, &pins);
            d.add_law(&law, shape, split_ways(&pins, shape));
            d
        };
        let racknet = deal();
        let unit = Pinned::from_deal(deal(), None, crate::belief::Settings::default().policy, true, true)
            .expect("a RackNet pinned deal has joint densities");
        let mut uniform_share = 0;
        for seed in 0..3000u64 {
            let mut probe = Rng::new(seed);
            uniform_share += usize::from(((probe.next() >> 11) as f64 / (1u64 << 53) as f64) < crate::belief::UNIFORM_SHARE);
            let (mut a, mut b) = (Rng::new(seed), Rng::new(seed));
            let plain = racknet.sample(&mut a);
            let t = unit.sample_world(seed, &mut b);
            assert_eq!(plain, t.rack, "seed {seed}: a different world");
            assert_eq!(t.log_ratio, 0., "seed {seed}: a unit world carries a ratio");
            assert_eq!(a.next(), b.next(), "seed {seed}: different random numbers consumed");
        }
        assert!((60..=250).contains(&uniform_share), "uniform share drawn {uniform_share} times in 3000");
    }

    /// Up to bag 14 the worlds follow a S + (1 - a) q: S the static read's
    /// posterior, q the proposal. The weighted estimate reaches that target,
    /// a last move only a few leaves explain leaves the others their share of
    /// q, and freezing keeps both.
    #[test]
    fn a_mixed_target_is_reached_and_survives_the_freeze() {
        fn sharp(l: &Rack) -> f64 { if l[1] == 0 { f64::NEG_INFINITY } else { 0.8 * f64::from(l[26]) } }
        let k = 3;
        let model = tilted(k);
        let none = [0; 27];
        let support = leaves(&model.pool, k);
        let f = |l: &Rack| f64::from(l[0]) + 3. * f64::from(l[26]) + 5. * f64::from(l[1] == 0);
        let q = |l: &Rack| log_mix(model.log_q_rest(&none, &none, l), log_uniform(&model.pool, l)).exp();
        let z: f64 = support.iter().map(|l| log_uniform(&model.pool, l).exp() * sharp(l).exp()).sum();
        let exact = |a: f64| support.iter().map(|l| {
            (a * log_uniform(&model.pool, l).exp() * sharp(l).exp() / z + (1. - a) * q(l)) * f(l)
        }).sum::<f64>();
        assert!((exact(0.4) - exact(1.)).abs() > 0.5);
        let a = 0.4;
        let frozen = std::sync::OnceLock::new();
        // The small pool never reaches the cap: frozen by hand below.
        let weigher = Weigher { likelihood: Likelihood::given(sharp).with_target(a, 1 << 20), pool: pool(2), frozen: &frozen, barrier: Default::default() };
        let mut book = weigher.book();
        let mut est = Weighted::default();
        let mut rng = Rng::new(0x3a7);
        for _ in 0..200 {
            let worlds: Vec<TracedLeave> = (0..100).map(|_| {
                let l = if ((rng.next() >> 11) as f64 / (1u64 << 53) as f64) < EPSILON {
                    super::super::single::draw(&model.pool, k, &mut rng)
                } else {
                    model.sample_rest(&none, &none, &mut rng).0
                };
                TracedLeave { rack: l, leave: l, log_ratio: log_uniform(&model.pool, &l) - q(&l).ln(), scored: true }
            }).collect();
            let log_w = weigher.settle_weights(&worlds);
            let ids = book.record(&worlds, &log_w);
            let changed = book.settle();
            for (i, t) in ids.zip(&worlds) { est.add(&book, i, f(&t.leave)) }
            if changed { est.replay(&book) }
        }
        assert_eq!(book.gamma(), 1., "a {a}");
        assert!((est.mean - exact(a)).abs() < 0.04, "a {a}: {} vs {}", est.mean, exact(a));
        let mean = (0..book.len() as u32).map(|i| book.weight(i)).sum::<f64>() / book.len() as f64;
        assert!((mean - 1.).abs() < 1e-9, "a mixture's mean weight is one: {mean}");
        let least = (0..book.len() as u32).map(|i| book.weight(i)).fold(f64::INFINITY, f64::min);
        assert!((least - 0.6).abs() < 1e-9, "a ruled-out leave keeps the proposal's share: {least}");
        let before = est.mean;
        let p = book.freeze();
        for _ in 0..40_000 {
            let l = p.draw(&mut rng);
            let i = book.record(&[world(l)], &[p.log_w]).start;
            assert!(!book.settle());
            est.add(&book, i, f(&l));
        }
        assert!((est.mean - before).abs() < 0.03, "a {a}: {} vs {before}", est.mean);
        // A later book on the same particles weighs its worlds alike.
        let mut later = WorldBook::after(&p);
        let i = later.extend(&[p.log_w]).start;
        assert!((later.weight(i) - 1.).abs() < 1e-12);
    }

    /// Tempering holds the floor of the mixture's own weights, and a move no
    /// leave explains leaves every world at one.
    #[test]
    fn a_mixture_tempers_on_its_own_weights() {
        let lw = [6., -30., -31., -29., -40., -35., -33., -32.];
        let book = |share, lw: &[f64]| {
            let mut b = WorldBook { share, ..WorldBook::default() };
            b.extend(lw);
            b.settle();
            b
        };
        let ess = |b: &WorldBook| {
            let w: Vec<f64> = (0..b.len() as u32).map(|i| b.weight(i)).collect();
            w.iter().sum::<f64>().powi(2) / w.iter().map(|x| x * x).sum::<f64>()
        };
        let (pure, mixed) = (book(1., &lw), book(0.3, &lw));
        assert!(pure.gamma() < 1.);
        assert_eq!(mixed.gamma(), 1., "0.3 of the mass on one world in eight is above the floor");
        assert!((mixed.ess() - ess(&mixed)).abs() < 1e-9 && (pure.ess() - ess(&pure)).abs() < 1e-9);
        let tight = book(0.9, &lw);
        assert!(tight.gamma() < 1. && (ess(&tight) / 8. - ESS_FLOOR).abs() < 1e-6, "{} {}", tight.gamma(), ess(&tight));
        let dead = book(0.3, &[f64::NEG_INFINITY; 8]);
        assert!((0..8).all(|i| dead.weight(i) == 1.));
    }

    /// A mixture's means, recombined at every boundary, are the plain
    /// weighted means under the weights then in force, for an arm that saw
    /// only some worlds too, and through a change of gamma.
    #[test]
    fn a_mixture_recombines_to_its_weighted_mean() {
        let mut rng = Rng::new(0x31);
        let mut book = WorldBook { share: 0.65, ..WorldBook::default() };
        let mut arms = [Weighted::default(), Weighted::default()];
        let mut gammas = std::collections::HashSet::new();
        for wave in 0..30 {
            let log_w: Vec<f64> = (0..8).map(|_| if wave == 12 { 9. } else if wave == 0 { 0. } else { (rng.next() % 9) as f64 * 0.4 - 1.6 }).collect();
            let ids: Vec<u32> = book.extend(&log_w).collect();
            for (j, &i) in ids.iter().enumerate() {
                arms[0].add(&book, i, (rng.next() % 11) as f64);
                if j % 3 == 0 && wave < 20 { arms[1].add(&book, i, (rng.next() % 5) as f64) }
            }
            if book.settle() { arms.iter_mut().for_each(|a| a.replay(&book)) }
            gammas.insert(book.gamma().to_bits());
            for a in &arms {
                let (s, m) = a.values().iter().fold((0., 0.), |(s, m), &(i, x)| (s + book.weight(i), m + book.weight(i) * x));
                assert!((a.total - s).abs() < 1e-9 * s && (a.mean - m / s).abs() < 1e-9, "wave {wave}: {} {}", a.mean, m / s);
            }
        }
        assert!(gammas.len() > 1, "gamma never moved");
    }

    #[test]
    fn the_score_cap_grows_with_the_budget_in_doubling_steps() {
        use std::time::Duration;
        let cap = |ms| score_cap(Duration::from_millis(ms));
        assert_eq!([0, 1, 400, 999, 1000, 2500, 4200, 9000, 16_000, 600_000].map(cap), [256, 256, 256, 256, 512, 1024, 2048, 4096, 8192, 8192]);
        assert_eq!(score_cap(Duration::MAX), MOST_SCORED);
        // Four live waves past a cap of 512: frozen only there.
        let frozen = std::sync::OnceLock::new();
        let weigher = Weigher { likelihood: Likelihood::given(log_psi_wide).with_target(1., 512), pool: pool(2), frozen: &frozen, barrier: Default::default() };
        let mut book = weigher.book();
        for wave in 0..6usize {
            assert_eq!(frozen.get().is_some(), wave > 5 || weigher.likelihood.cached() >= 512, "wave {wave}");
            let worlds: Vec<TracedLeave> = (0..100).map(|j| { let mut l = [0u8; 27]; let i = wave * 100 + j; l[i % 27] = (i / 27 + 1) as u8; world(l) }).collect();
            let log_w = weigher.settle_weights(&worlds);
            book.record(&worlds, &log_w);
            book.settle();
            weigher.cap(&mut book);
        }
        assert_eq!(frozen.get().map(|p| p.scored), Some(600));
    }

    /// Analysis deepens through levels, each with a new world book and new
    /// draws. Once the root's posterior freezes, every later level's book
    /// starts frozen on the same particles, boundary and gamma; the cap never
    /// freezes twice, and a book that would is a bug that panics.
    /// A last move no scored leave could have played (every Psi zero) has
    /// no posterior to freeze: past the score cap the root keeps drawing and
    /// scoring fresh proposal worlds, and its report ends with
    /// `IMPOSSIBLE_LAST_MOVE`. One leave that could have played it is
    /// enough to freeze as usual. Gamma alone cannot tell the two apart: it
    /// reaches zero in both.
    #[test]
    fn an_impossible_last_move_never_freezes() {
        fn none(_: &Rack) -> f64 { f64::NEG_INFINITY }
        fn one(l: &Rack) -> f64 { if l[0] == 1 && l.iter().sum::<u8>() == 1 { 0. } else { f64::NEG_INFINITY } }
        let leave = |i: usize| { let mut l = [0u8; 27]; l[i % 27] = (i / 27 + 1) as u8; l };
        for (log_psi, impossible) in [(none as fn(&Rack) -> f64, true), (one, false)] {
            let frozen = std::sync::OnceLock::new();
            let weigher = Weigher { likelihood: Likelihood::given(log_psi), pool: pool(2), frozen: &frozen, barrier: Default::default() };
            let mut book = weigher.book();
            for wave in 0..6usize {
                let worlds: Vec<TracedLeave> = (0..100).map(|j| TracedLeave { rack: leave(wave * 100 + j), leave: leave(wave * 100 + j), log_ratio: 0., scored: true }).collect();
                let log_w = weigher.settle_weights(&worlds);
                book.record(&worlds, &log_w);
                book.settle();
                weigher.cap(&mut book);
            }
            assert!(weigher.likelihood.cached() > SCORE_CAP);
            // Closed at the cap: the waves after it scored nothing.
            assert!(!impossible || weigher.likelihood.cached() == 300, "{} leaves scored past the cap", weigher.likelihood.cached());
            assert_eq!(book.gamma(), 0., "gamma ends at zero either way");
            assert_eq!(weigher.likelihood.impossible(), impossible);
            assert_eq!(frozen.get().is_none(), impossible, "impossible {impossible}: froze {}", frozen.get().is_some());
            let report = Report::of(&book, &weigher);
            assert_eq!(report.impossible, impossible);
            assert_eq!(report.to_string().ends_with(&format!(" {IMPOSSIBLE_LAST_MOVE}")), impossible, "{report}");
        }
    }

    #[test]
    fn deeper_levels_continue_the_frozen_posterior() {
        let frozen = std::sync::OnceLock::new();
        let weigher = Weigher { likelihood: Likelihood::given(log_psi_wide), pool: pool(2), frozen: &frozen, barrier: Default::default() };
        let mut rng = Rng::new(0x1e7);
        let mut seen: Option<(u64, u64, u64, u64)> = None;
        for level in 0..4u64 {
            let mut book = weigher.book();
            if let Some((from, ess, log_w, gamma)) = seen {
                assert!(book.frozen(), "level {level} restarted an unfrozen book");
                assert_eq!((book.gamma().to_bits(), book.particle_ess().map(f64::to_bits)), (gamma, Some(ess)));
                let p = frozen.get().unwrap();
                assert_eq!((p.from, p.leaf_ess.to_bits(), p.log_w.to_bits(), p.gamma.to_bits()), (from, ess, log_w, gamma));
            }
            let mut est = Weighted::default();
            // As analysis numbers a level that starts frozen: past the boundary.
            let offset = if frozen.get().is_some() { 1u64 << 62 } else { 0 };
            let cached = weigher.likelihood.cached();
            for wave in 0..8u64 {
                let worlds: Vec<TracedLeave> = (0..100).map(|j| {
                    let w = offset + wave * 100 + j;
                    match frozen.get() {
                        Some(p) if w >= p.from => {
                            let l = p.draw(&mut rng);
                            TracedLeave { rack: l, leave: l, log_ratio: p.log_w, scored: false }
                        }
                        _ => {
                            let mut l = [0u8; 27];
                            for _ in 0..3 { l[(rng.next() % 27) as usize] += 1 }
                            TracedLeave { rack: l, leave: l, log_ratio: (rng.next() % 7) as f64 * 0.3 - 1., scored: true }
                        }
                    }
                }).collect();
                let log_w = weigher.overlap(&worlds, None, || ()).1.expect("weights");
                let ids = book.record(&worlds, &log_w);
                if book.settle() { est.replay(&book) }
                weigher.cap(&mut book);
                for (i, t) in ids.zip(&worlds) { est.add(&book, i, f64::from(t.leave[0])) }
            }
            let p = frozen.get().expect("level 0 reaches the score cap");
            if offset > 0 {
                assert_eq!(weigher.likelihood.cached(), cached, "level {level} scored a leave after the freeze");
            }
            assert_eq!(weigher.likelihood.cached(), p.scored, "level {level}: the cache grew after the freeze");
            seen = Some((p.from, p.leaf_ess.to_bits(), p.log_w.to_bits(), p.gamma.to_bits()));
            assert!(est.mean.is_finite());
            // After the freeze, the gap SE keeps the particles' floor.
            let a: Vec<(u32, f64)> = (0..book.len() as u32).map(|i| (i, f64::from(i % 5))).collect();
            let b: Vec<(u32, f64)> = (0..book.len() as u32).map(|i| (i, 0.)).collect();
            let (_, _, se) = weighted_gap(&book, &a, &b);
            assert!(se >= 0.5 * 2f64.sqrt() / p.leaf_ess.sqrt(), "level {level}: SE {se} below the particle floor");
        }
        // A book that ignores the freeze cannot freeze it again.
        let mut stray = WorldBook::default();
        stray.extend(&[0.5; 4]);
        let twice = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| weigher.cap(&mut stray)));
        assert!(twice.is_err(), "a second freeze was ignored");
    }

    /// A scorer that blocks on the leave with a Z: it says it started, waits
    /// for the release, then holds for `BLOCK`.
    mod blocked {
        use std::sync::atomic::{AtomicBool, Ordering::SeqCst};
        pub const BLOCK: std::time::Duration = std::time::Duration::from_millis(40);
        pub static STARTED: AtomicBool = AtomicBool::new(false);
        pub static RELEASED: AtomicBool = AtomicBool::new(false);
        pub fn log_psi(leave: &super::Rack) -> f64 {
            if leave[25] > 0 {
                STARTED.store(true, SeqCst);
                while !RELEASED.load(SeqCst) { std::hint::spin_loop() }
                // A little past the block: the wave's clock starts just after the release.
                std::thread::sleep(BLOCK + std::time::Duration::from_millis(5));
            }
            0.1 * f64::from(leave[0])
        }
        /// Work that ends once the scorer is inside its block.
        pub fn work() {
            while !STARTED.load(SeqCst) { std::hint::spin_loop() }
            RELEASED.store(true, SeqCst);
        }
        pub fn reset() {
            STARTED.store(false, SeqCst);
            RELEASED.store(false, SeqCst);
        }
    }

    /// The production barrier records, end to end: a wave whose scorer
    /// blocks past the end of the wave's work reports a wait at least as
    /// long as the block; a wave whose leaves are scored before its work
    /// ends, or a settle with nothing to score, reports none.
    #[test]
    fn a_blocked_scorer_is_a_barrier_wait_and_a_free_one_is_not() {
        let leave = |i: usize| { let mut l = [0; 27]; l[i] = 1; l };
        let world = |l: Rack| TracedLeave { rack: l, leave: l, log_ratio: 0., scored: true };
        let frozen = std::sync::OnceLock::new();
        // Nothing blocks: the work ends only once every leave is scored (and
        // its job has counted it down, just after).
        let free = Weigher { likelihood: Likelihood::given(blocked::log_psi), pool: pool(2), frozen: &frozen, barrier: Default::default() };
        let worlds: Vec<_> = (0..6).map(|i| world(leave(i))).collect();
        let ((), _) = free.overlap(&worlds, None, || {
            while free.likelihood.cached() < 6 { std::thread::yield_now() }
            std::thread::sleep(std::time::Duration::from_millis(20));
        });
        free.settle_weights(&worlds);
        let r = Report::of(&WorldBook::default(), &free);
        assert_eq!((r.barrier_waits, r.barrier_leaves, r.barrier_us), (0, 0, 0), "{r}");
        // The scorer blocks on Z after the wave's work has ended.
        let wave = Weigher { likelihood: Likelihood::given(blocked::log_psi), pool: pool(2), frozen: &frozen, barrier: Default::default() };
        let worlds = vec![world(leave(0)), world(leave(25))];
        let start = std::time::Instant::now();
        let ((), _) = wave.overlap(&worlds, None, blocked::work);
        let r = Report::of(&WorldBook::default(), &wave);
        assert_eq!(r.barrier_waits, 1, "{r}");
        assert!(r.barrier_leaves >= 1, "{r}");
        assert!(r.barrier_us >= blocked::BLOCK.as_micros() as u64, "{r}");
        assert!(u128::from(r.barrier_us) <= start.elapsed().as_micros(), "{r}");
        // The streamed pipeline: a stream whose last leave blocks past the
        // end of its body waits at the join for at least the block.
        blocked::reset();
        let streamed = Weigher { likelihood: Likelihood::given(blocked::log_psi), pool: pool(2), frozen: &frozen, barrier: Default::default() };
        let far = std::time::Instant::now() + std::time::Duration::from_secs(60);
        let start = std::time::Instant::now();
        streamed.stream(far, |score| {
            score(&leave(1));
            score(&leave(25));
            blocked::work();
        });
        let r = Report::of(&WorldBook::default(), &streamed);
        assert_eq!(r.barrier_waits, 1, "{r}");
        assert!(r.barrier_leaves >= 1, "{r}");
        assert!(r.barrier_us >= blocked::BLOCK.as_micros() as u64, "{r}");
        assert!(u128::from(r.barrier_us) <= start.elapsed().as_micros(), "{r}");
        // A stream whose leaves are scored before its body ends, or are
        // cached already, waits for none.
        let free_stream = Weigher { likelihood: Likelihood::given(log_psi_wide), pool: pool(2), frozen: &frozen, barrier: Default::default() };
        free_stream.stream(far, |score| {
            (0..6).for_each(|i| score(&leave(i)));
            while free_stream.likelihood.cached() < 6 { std::thread::yield_now() }
            std::thread::sleep(std::time::Duration::from_millis(20));
            (0..6).for_each(|i| score(&leave(i)));
        });
        assert_eq!(Report::of(&WorldBook::default(), &free_stream).barrier_waits, 0);
        // A settle that scores a leave on this thread waits for that score.
        let settle = Weigher { likelihood: Likelihood::given(log_psi_wide), pool: pool(2), frozen: &frozen, barrier: Default::default() };
        settle.settle_weights(&[world(leave(3))]);
        let r = Report::of(&WorldBook::default(), &settle);
        assert_eq!((r.barrier_waits, r.barrier_leaves), (1, 1), "{r}");
    }

    /// A pool whose every thread is held until `release` is set, as a
    /// loaded scheduler can hold the scorers back.
    fn held_pool(release: &'static std::sync::atomic::AtomicBool) -> &'static rayon::ThreadPool {
        let pool: &'static rayon::ThreadPool = Box::leak(Box::new(rayon::ThreadPoolBuilder::new().num_threads(2).build().unwrap()));
        hold(pool, release);
        pool
    }

    /// Hold every thread of `pool` until `release` is set.
    fn hold(pool: &'static rayon::ThreadPool, release: &'static std::sync::atomic::AtomicBool) {
        use std::sync::atomic::{AtomicUsize, Ordering::SeqCst};
        let held = std::sync::Arc::new(AtomicUsize::new(0));
        for _ in 0..pool.current_num_threads() {
            let held = held.clone();
            pool.spawn(move || {
                held.fetch_add(1, SeqCst);
                while !release.load(SeqCst) { std::thread::sleep(std::time::Duration::from_millis(1)) }
            });
        }
        while held.load(SeqCst) < pool.current_num_threads() { std::thread::yield_now() }
    }

    /// Runs `f` on its own thread and fails, instead of hanging, if it has
    /// not returned in `limit`; its panic is raised here.
    fn within<R: Send + 'static>(limit: std::time::Duration, f: impl FnOnce() -> R + Send + 'static) -> R {
        let (tx, rx) = std::sync::mpsc::channel();
        std::thread::spawn(move || { let _ = tx.send(std::panic::catch_unwind(std::panic::AssertUnwindSafe(f))); });
        match rx.recv_timeout(limit) {
            Ok(Ok(r)) => r,
            Ok(Err(panic)) => std::panic::resume_unwind(panic),
            Err(_) => panic!("still waiting after {limit:?}"),
        }
    }

    /// How many times each leave was scored, by `counted_log_psi`.
    static SCORED: Mutex<Option<HashMap<Rack, u32>>> = Mutex::new(None);

    fn counted_log_psi(leave: &Rack) -> f64 {
        *SCORED.lock().unwrap().get_or_insert_with(HashMap::new).entry(*leave).or_default() += 1;
        std::thread::sleep(std::time::Duration::from_millis(10));
        log_psi_wide(leave)
    }

    fn slow_log_psi(leave: &Rack) -> f64 {
        std::thread::sleep(std::time::Duration::from_millis(10));
        log_psi_wide(leave)
    }

    fn leak<T>(t: T) -> &'static T { Box::leak(Box::new(t)) }

    fn one_hot(i: usize, log_ratio: f64) -> TracedLeave {
        let mut l = [0; 27];
        l[i % 4] = 1;
        l[25] = u8::from(i >= 4);
        TracedLeave { rack: l, leave: l, log_ratio, scored: true }
    }

    /// A wave whose scorers never run ends once its own thread has scored
    /// the leaves: in their scoring time, each leave scored once, with the
    /// weights a full scoring gives, bit for bit. On main's scoped join it
    /// waits for the held threads (the watchdog fails it). The held jobs,
    /// released later, find the wave gone and score nothing. Without a
    /// clock no wave goes without its weights, however late they finish.
    #[test]
    fn a_held_pool_costs_a_wave_only_its_scoring_time() {
        static RELEASE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
        let held = held_pool(&RELEASE);
        let frozen = leak(std::sync::OnceLock::new());
        let worlds = leak((0..8usize).map(|i| one_hot(i, 0.25 * i as f64)).collect::<Vec<_>>());
        let weigher = leak(Weigher { likelihood: Likelihood::given(counted_log_psi), pool: held, frozen, barrier: Default::default() });
        let start = std::time::Instant::now();
        let ((), log_w) = within(std::time::Duration::from_secs(10), || weigher.overlap(worlds, None, || ()));
        let took = start.elapsed();
        let log_w = log_w.expect("no clock: every leave scored");
        let reference = Weigher { likelihood: Likelihood::given(slow_log_psi), pool: pool(1), frozen, barrier: Default::default() };
        let want = reference.log_weights(worlds);
        assert_eq!(log_w.iter().map(|w| w.to_bits()).collect::<Vec<_>>(), want.iter().map(|w| w.to_bits()).collect::<Vec<_>>());
        // Eight leaves at 10 ms, scored here: well under the watchdog.
        assert!(took < std::time::Duration::from_secs(2), "{took:?}");
        let r = Report::of(&WorldBook::default(), weigher);
        assert_eq!((r.barrier_waits, r.barrier_leaves), (1, 8), "{r}");
        assert!(r.barrier_us >= 80_000 && u128::from(r.barrier_us) <= took.as_micros(), "{r}");
        RELEASE.store(true, std::sync::atomic::Ordering::SeqCst);
        // The released jobs end without scoring.
        held.install(|| ());
        std::thread::sleep(std::time::Duration::from_millis(50));
        let counts = SCORED.lock().unwrap().clone().unwrap();
        assert_eq!(counts.len(), 8);
        assert!(counts.values().all(|&n| n == 1), "a leave scored twice: {counts:?}");
    }

    /// Leaves shared by a free pool and the wave's own thread are each
    /// scored once, whoever takes them.
    #[test]
    fn a_shared_wave_scores_each_leave_once() {
        static COUNTS: Mutex<Option<HashMap<Rack, u32>>> = Mutex::new(None);
        fn count(leave: &Rack) -> f64 {
            *COUNTS.lock().unwrap().get_or_insert_with(HashMap::new).entry(*leave).or_default() += 1;
            std::thread::sleep(std::time::Duration::from_millis(2));
            log_psi_wide(leave)
        }
        let frozen = std::sync::OnceLock::new();
        let worlds: Vec<TracedLeave> = (0..27usize).flat_map(|i| (0..3u8).map(move |k| {
            let mut l = [0; 27];
            l[i] = 1 + k;
            TracedLeave { rack: l, leave: l, log_ratio: 0., scored: true }
        })).collect();
        let weigher = Weigher { likelihood: Likelihood::given(count), pool: pool(2), frozen: &frozen, barrier: Default::default() };
        // The wave's thread joins in part way through.
        let ((), log_w) = weigher.overlap(&worlds, None, || std::thread::sleep(std::time::Duration::from_millis(20)));
        assert_eq!(log_w.unwrap().len(), worlds.len());
        let counts = COUNTS.lock().unwrap().clone().unwrap();
        assert_eq!(counts.len(), worlds.len());
        assert!(counts.values().all(|&n| n == 1), "a leave scored twice: {counts:?}");
    }

    /// Past a clock no leave is started: the wave gets no weights, and the
    /// leaves being scored are finished whole.
    #[test]
    fn a_wave_past_its_clock_gets_no_weights() {
        static RELEASE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
        let held = held_pool(&RELEASE);
        let frozen = std::sync::OnceLock::new();
        let worlds: Vec<TracedLeave> = (0..6usize).map(|i| {
            let mut l = [0; 27];
            l[i] = 1;
            TracedLeave { rack: l, leave: l, log_ratio: 0., scored: true }
        }).collect();
        let weigher = Weigher { likelihood: Likelihood::given(slow_log_psi), pool: held, frozen: &frozen, barrier: Default::default() };
        let until = std::time::Instant::now() + std::time::Duration::from_millis(15);
        let ((), log_w) = weigher.overlap(&worlds, Some(until), || ());
        assert!(log_w.is_none());
        let n = weigher.likelihood.cached();
        assert!(n < 6, "{n} leaves scored");
        // Already past it: nothing is scored.
        let late = Weigher { likelihood: Likelihood::given(slow_log_psi), pool: held, frozen: &frozen, barrier: Default::default() };
        let ((), log_w) = late.overlap(&worlds, Some(std::time::Instant::now()), || ());
        assert!(log_w.is_none());
        assert_eq!(late.likelihood.cached(), 0);
        RELEASE.store(true, std::sync::atomic::Ordering::SeqCst);
        // With nothing left to score, a wave has its weights at once.
        let ((), log_w) = weigher.overlap(&worlds[..n], Some(std::time::Instant::now()), || ());
        assert!(log_w.is_some());
    }

    fn panicking_log_psi(leave: &Rack) -> f64 {
        assert!(leave[25] == 0, "a scorer failed");
        log_psi_wide(leave)
    }

    /// Set by `pool_panicking_log_psi` just before its pool thread panics.
    static POOL_PANICKED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

    /// Panics on a blank leave on a SNIS pool thread only; the wave's own
    /// thread scores every leave.
    fn pool_panicking_log_psi(leave: &Rack) -> f64 {
        if leave[25] > 0 && std::thread::current().name().is_some_and(|n| n.starts_with("crab-snis-")) {
            POOL_PANICKED.store(true, std::sync::atomic::Ordering::SeqCst);
            panic!("a pool scorer failed");
        }
        log_psi_wide(leave)
    }

    fn panic_text(p: &(dyn std::any::Any + Send)) -> String {
        p.downcast_ref::<String>().cloned().or_else(|| p.downcast_ref::<&str>().map(|s| s.to_string())).unwrap_or_default()
    }

    /// A scorer that panics on a pool thread, on the wave's own thread or
    /// in the wave's work fails the wave with that panic: the process does
    /// not abort, nothing hangs, and the queue's held jobs touch nothing
    /// once released.
    #[test]
    fn a_failing_scorer_or_work_unwinds_the_wave() {
        // On the pool: only a pool thread fails, and the wave's work ends
        // once one has, so the failure raised is the pool's.
        let frozen = leak(std::sync::OnceLock::new());
        let worlds = leak((0..6usize).map(|i| one_hot(i, 0.)).collect::<Vec<_>>());
        let on_pool = leak(Weigher { likelihood: Likelihood::given(pool_panicking_log_psi), pool: pool(2), frozen, barrier: Default::default() });
        let caught = within(std::time::Duration::from_secs(10), || std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            on_pool.overlap(worlds, None, || while !POOL_PANICKED.load(std::sync::atomic::Ordering::SeqCst) { std::thread::yield_now() })
        })));
        assert_eq!(panic_text(&*caught.err().expect("the pool's failure reaches the wave")), "a pool scorer failed");
        // On the wave's own thread, its pool held.
        static RELEASE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
        let held = held_pool(&RELEASE);
        let here = leak(Weigher { likelihood: Likelihood::given(panicking_log_psi), pool: held, frozen, barrier: Default::default() });
        let caught = within(std::time::Duration::from_secs(10), || std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| here.overlap(worlds, None, || ()))));
        assert_eq!(panic_text(&*caught.err().expect("the wave's own failure unwinds")), "a scorer failed");
        // In the work, its pool held: the queue closes as it unwinds.
        let work = leak(Weigher { likelihood: Likelihood::given(log_psi_wide), pool: held, frozen, barrier: Default::default() });
        let caught = within(std::time::Duration::from_secs(10), || std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            work.overlap(worlds, None, || panic!("the work failed"))
        })));
        assert_eq!(panic_text(&*caught.err().expect("the work's failure unwinds")), "the work failed");
        RELEASE.store(true, std::sync::atomic::Ordering::SeqCst);
        held.install(|| ());
        std::thread::sleep(std::time::Duration::from_millis(50));
        assert_eq!(work.likelihood.cached(), 0, "a released job scored after the wave");
    }

    fn log_psi_wide(leave: &Rack) -> f64 {
        0.2 * f64::from(leave[0]) - 0.1 * f64::from(leave[25])
    }

    /// Barrier waits count only boundaries that waited for leaves, and the
    /// trace reports them.
    #[test]
    fn barrier_waits_are_counted_and_reported() {
        use std::time::Duration;
        let b = Barrier::default();
        b.record(Duration::from_micros(700), 0);
        b.record(Duration::from_micros(300), 4);
        b.record(Duration::from_micros(900), 2);
        let frozen = std::sync::OnceLock::new();
        let weigher = Weigher { likelihood: Likelihood::given(log_psi), pool: pool(1), frozen: &frozen, barrier: b };
        let r = Report::of(&WorldBook::default(), &weigher);
        assert_eq!((r.barrier_waits, r.barrier_us, r.barrier_max_us, r.barrier_leaves), (2, 1200, 900, 6));
        assert!(r.to_string().ends_with("snis-barrier-waits=2 snis-barrier-us=1200 snis-barrier-max-us=900 snis-barrier-leaves=6"));
        // A wave whose leaves were all scored before it began waits for none.
        let worlds: Vec<TracedLeave> = (0..8u8).map(|i| {
            let mut l = [0; 27];
            l[usize::from(i % 3)] = 2;
            TracedLeave { rack: l, leave: l, log_ratio: 0., scored: true }
        }).collect();
        worlds.iter().for_each(|t| { weigher.likelihood.log_psi(&t.leave); });
        let ((), _) = weigher.overlap(&worlds, None, || ());
        assert_eq!(Report::of(&WorldBook::default(), &weigher).barrier_leaves, 6, "cached leaves added barrier waits");
        // A settle that scores one late leave here waits once, for it alone.
        let mut fresh = worlds[..2].to_vec();
        fresh[1].leave[5] = 1;
        weigher.settle_weights(&fresh);
        let r = Report::of(&WorldBook::default(), &weigher);
        assert_eq!((r.barrier_waits, r.barrier_leaves), (3, 7), "{r}");
        // Under unit weights a settle scores nothing, so nothing waits.
        let unit = Weigher { likelihood: Likelihood { unit: true, ..Likelihood::given(log_psi) }, pool: pool(1), frozen: &frozen, barrier: Default::default() };
        unit.settle_weights(&worlds);
        assert_eq!(Report::of(&WorldBook::default(), &unit).barrier_waits, 0, "a unit settle counted a wait");
    }

    #[test]
    fn replay_after_a_gamma_change_matches_a_fresh_fold() {
        let mut book = WorldBook::default();
        let ids: Vec<u32> = book.extend(&[0.3, -0.2, 1.1, -2.0]).collect();
        book.settle();
        let mut w = Weighted::default();
        for (&i, x) in ids.iter().zip([0.1, 0.9, 0.4, 0.6]) { w.add(&book, i, x) }
        book.extend(&[-60., -61., -59., -62., -58., -63., -64., -65.]);
        assert!(book.settle());
        w.replay(&book);
        let mut fresh = Weighted::default();
        for (&i, x) in ids.iter().zip([0.1, 0.9, 0.4, 0.6]) { fresh.add(&book, i, x) }
        assert_eq!(w.mean.to_bits(), fresh.mean.to_bits());
    }
}
