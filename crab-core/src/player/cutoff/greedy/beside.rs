//! The CPU's side of a turn at bags 15 and up: crab-deep-v2's own rollouts on
//! the moves still in, for as long as the net's search lasts, on threads of
//! their own. `cutoff::judges` makes one value of the two.
//!
//! The net's search needs the processors in bursts, for replies and controls,
//! and otherwise waits for the device. The rollouts hold still in the bursts
//! ([`Gate`]) and have all the threads in between: at half the
//! threads all the time they cost the net a third of its rollouts on a loaded
//! machine.
//!
//! The rollouts go on where the screen stopped, on the same stream of deals.
//! Every live move is in every world, so any two are paired on all of them.
//! The last few moves then go to better worlds (`player::finalists`), which
//! wait at the same gate.
//!
//! The threads own what they use, and the search never waits for them, for
//! their end or for a lock that one of them holds: on a full machine a thread
//! may lose its processor at any point and not run again for some time.
use super::{control::{self, Stage}, reply_halving::own_ends, teacher::root_stream_traced};
use crate::{
    Rack,
    belief::{RootBelief, snis::{self, TracedLeave, Weigher}},
    klv::Klv,
    movegen::Kwg,
    player::{Candidate, DrawBag, View, crew::behind_the_rest, published},
};
use std::{
    sync::{Arc, Condvar, Mutex, MutexGuard, atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering::{Relaxed, SeqCst}}},
    time::{Duration, Instant},
};

/// Rollouts in a batch: some ten milliseconds on twelve threads.
const BATCH: usize = 512;
/// Worlds after which more would say nothing new: the noise that is left in a
/// gap is a tenth of a match point in 100 games.
const ENOUGH: usize = 1 << 16;

type World = ((Rack, DrawBag, u64), TracedLeave);

/// Worlds the CPU played out: each move of `arms` in every one, deal-major.
pub(super) struct Batch {
    pub traces: Vec<TracedLeave>,
    /// What the worlds' leaves scored (log Psi), for the search to take over.
    pub scores: Vec<(Rack, f64)>,
    pub arms: Vec<usize>,
    pub values: Vec<f64>,
}

/// Lets work beside the net's search go on while that leaves room for it.
pub(super) struct Gate {
    until: Instant,
    /// The caller of the search has its answer (`published::answered`).
    answered: Option<Arc<AtomicBool>>,
    stop: AtomicBool,
    /// Parts of the net's search that are at work on the processors.
    bursts: AtomicUsize,
    /// Signalled when that falls to none.
    calm: (Mutex<()>, Condvar),
}

impl Gate {
    /// The net's search is about to use the processors, until the guard drops.
    pub fn working(&self) -> Working<'_> {
        self.bursts.fetch_add(1, SeqCst);
        Working(self)
    }

    /// Whether to go on. Waits while the net's search has the processors.
    pub fn go(&self) -> bool {
        loop {
            if self.stop.load(Relaxed) || Instant::now() >= self.until || self.answered.as_ref().is_some_and(|a| a.load(Relaxed)) {
                return false;
            }
            if self.bursts.load(SeqCst) == 0 {
                return true;
            }
            let held = lock(&self.calm.0);
            if self.bursts.load(SeqCst) > 0 {
                // A stop does not signal, and a signal may be missed.
                drop(self.calm.1.wait_timeout(held, Duration::from_millis(2)));
            }
        }
    }
}

/// While this lives, the net's search has the processors.
pub(super) struct Working<'b>(&'b Gate);

impl Drop for Working<'_> {
    fn drop(&mut self) {
        if self.0.bursts.fetch_sub(1, SeqCst) == 1 {
            // Without the lock, which a thread that has no processor may
            // hold. Whoever misses this looks again by himself.
            self.0.calm.1.notify_all();
        }
    }
}

/// Ends the rollouts when the search does, however it ends.
pub(super) struct Running(Arc<Beside>);

impl Drop for Running {
    fn drop(&mut self) {
        self.0.gate.stop.store(true, Relaxed);
    }
}

pub(super) struct Beside {
    kwg: Kwg,
    klv: Klv,
    view: View,
    /// The field, as the search numbers it.
    moves: Vec<Candidate>,
    belief: Option<Arc<RootBelief>>,
    pub gate: Gate,
    /// Bit i is set while move i of the field is in.
    live: AtomicU64,
    done: Mutex<Vec<Batch>>,
    /// Rollouts since the start, for their pace.
    played: AtomicUsize,
}

/// As many threads as the search has: the two take turns. They come after the
/// search's own where processors are short: a burst starts while they are in
/// the middle of a rollout.
pub(super) fn pool(threads: usize) -> &'static rayon::ThreadPool {
    use std::{collections::HashMap, sync::OnceLock};
    static POOLS: OnceLock<Mutex<HashMap<usize, &'static rayon::ThreadPool>>> = OnceLock::new();
    let mut pools = POOLS.get_or_init(Default::default).lock().expect("pools beside the net");
    pools.entry(threads).or_insert_with(|| {
        Box::leak(Box::new(
            rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .thread_name(|i| format!("crab-beside-{i}"))
                .start_handler(|_| behind_the_rest())
                .build()
                .expect("pool beside the net"),
        ))
    })
}

/// The moves of a controlled search's field, 32 at most, as bits.
fn bits(arms: impl IntoIterator<Item = usize>) -> u64 {
    arms.into_iter().filter(|&i| i < 64).fold(0, |all, i| all | 1 << i)
}

fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|p| p.into_inner())
}

impl Beside {
    pub fn new(kwg: &Kwg, klv: &Klv, view: &View, moves: Vec<Candidate>, belief: Option<Arc<RootBelief>>, until: Instant) -> Self {
        let live = AtomicU64::new(bits(0..moves.len()));
        let gate = Gate { until, answered: published::answered_flag(), stop: AtomicBool::new(false), bursts: AtomicUsize::new(0), calm: Default::default() };
        Self { kwg: kwg.clone(), klv: klv.clone(), view: view.clone(), moves, belief, gate, live, done: Mutex::default(), played: AtomicUsize::new(0) }
    }

    /// Play `arms` out in the next `worlds` worlds. None if the time ran out.
    pub fn play(&self, arms: &[usize], worlds: usize, stream: &mut impl Iterator<Item = World>, weigher: Option<&Weigher<'_>>, pool: &rayon::ThreadPool) -> Option<Batch> {
        let (deals, traces): (Vec<_>, Vec<_>) = stream.take(worlds).unzip();
        let moves: Vec<_> = arms.iter().map(|&i| self.moves[i].clone()).collect();
        let prices = control::prices_while(&self.kwg, &self.klv, &self.view, &moves, &deals, pool, &|| self.gate.go(), Stage::Screen)?;
        // Scored here, so that the search only has to look them up.
        let scores = weigher.map_or_else(|| Some(Vec::new()), |w| {
            use rayon::prelude::*;
            pool.install(|| traces.par_iter().filter(|t| t.scored).map(|t| self.gate.go().then(|| (t.leave, w.likelihood.log_psi(&t.leave)))).collect())
        })?;
        Some(Batch { traces, scores, arms: arms.to_vec(), values: prices.into_iter().map(|p| p[1]).collect() })
    }

    /// Start the rollouts after the screen's `seen` worlds. They end with the
    /// returned guard, with the clock, or when two moves or fewer have all the
    /// worlds they can use.
    pub fn start(self: &Arc<Self>, seed: u64, seen: usize, pool: &'static rayon::ThreadPool) -> Running {
        let job = self.clone();
        std::thread::spawn(move || {
            behind_the_rest();
            let Ok((_, stream)) = root_stream_traced(&job.view, [0; 27], control::screen_seed(seed), job.belief.as_deref()) else { return };
            let mut stream = stream.map(own_ends).skip(seen);
            let weigher = job.belief.as_ref().and_then(|b| b.weigher(&job.kwg, &job.klv, snis::threads()));
            let mut worlds = 0;
            while worlds < ENOUGH && job.gate.go() {
                let live = job.live.load(SeqCst);
                let arms: Vec<_> = (0..64).filter(|i| live >> i & 1 == 1).collect();
                if arms.len() < 2 {
                    break;
                }
                let n = BATCH.div_ceil(arms.len());
                let Some(batch) = job.play(&arms, n, &mut stream, weigher.as_ref(), pool) else { break };
                worlds += n;
                job.played.fetch_add(batch.values.len(), Relaxed);
                lock(&job.done).push(batch);
            }
        });
        Running(self.clone())
    }

    /// Only these moves are still in.
    pub fn keep(&self, arms: &[usize]) {
        self.live.store(bits(arms.iter().copied()), SeqCst);
    }

    /// Rollouts since the start.
    pub fn played(&self) -> usize {
        self.played.load(Relaxed)
    }

    /// The batches that were finished since the last call. None while a
    /// thread is handing one in: the next call has them.
    pub fn take(&self) -> Vec<Batch> {
        self.done.try_lock().map_or_else(|_| Vec::new(), |mut done| std::mem::take(&mut *done))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn work_beside_the_net_waits_for_it_and_ends_with_it() {
        let gate = Gate { until: Instant::now() + Duration::from_secs(60), answered: None, stop: AtomicBool::new(false), bursts: AtomicUsize::new(0), calm: Default::default() };
        assert!(gate.go());
        std::thread::scope(|scope| {
            let (first, second) = (gate.working(), gate.working());
            let waiting = scope.spawn(|| gate.go());
            drop(first);
            std::thread::sleep(Duration::from_millis(20));
            assert!(!waiting.is_finished());
            drop(second);
            assert!(waiting.join().unwrap());
            // A search that ends lets nobody wait.
            let _burst = gate.working();
            let waiting = scope.spawn(|| gate.go());
            gate.stop.store(true, Relaxed);
            assert!(!waiting.join().unwrap());
        });
        assert!(!Gate { until: Instant::now(), stop: AtomicBool::new(false), ..gate }.go());
    }
}
