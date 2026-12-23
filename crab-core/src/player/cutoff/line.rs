//! Rollouts of a native race on all threads, without a stop at every look.
//!
//! The race deals its worlds in order and looks at the field after certain
//! numbers of them. If every thread had to finish the worlds before a look,
//! all of them would wait for the slowest. So the threads already play worlds
//! dealt past the next look. The race is given its worlds in the order dealt
//! and no look sees one early: at fixed work the answer is the same on any
//! number of threads.
//!
//! When its time is up the race leaves with what is played, and waits for
//! nobody: a full machine may not run one of the threads for a while. It
//! never sleeps on the channel either. A thread that sends to a sleeper wakes
//! it with the channel's lock in hand, and a race that runs before all others
//! then takes the processor from that thread and waits for the lock. With
//! other work on all processors that cost up to 0.6 seconds.
use super::{PreparedMenu, greedy::Deal, rollout::{Hand, Rollouts}};
use crate::{belief::snis::TracedLeave, movegen::words::Replies, player::Rng};
use crossbeam_channel::{Receiver, Sender, unbounded};
use std::{
    collections::VecDeque,
    panic::{AssertUnwindSafe, catch_unwind, resume_unwind},
    sync::{
        Arc,
        atomic::{AtomicBool, AtomicU64, Ordering::Relaxed},
    },
    time::{Duration, Instant},
};

/// Seconds of work in a task: long against handing it over, and short against
/// a stage of the race, since what was begun when the time ends is lost.
const TASK: f64 = 1e-3;
/// Most rollouts in a task, and in the first ones, before any was timed.
const MOST: f64 = 12.;
const FIRST: usize = 4;
/// How often a race with nothing to do looks for answers.
const NAP: Duration = Duration::from_micros(500);

/// One sampled world.
#[derive(Clone)]
pub(super) struct World {
    pub deal: Deal,
    pub trace: TracedLeave,
    pub menu: Option<PreparedMenu>,
    /// The dealer's stream before this world was drawn.
    pub before: Rng,
}

/// Some moves in consecutive worlds.
struct Task {
    epoch: u64,
    first: u64,
    worlds: Vec<World>,
    arms: Arc<[usize]>,
}

struct Done {
    epoch: u64,
    first: u64,
    arms: Arc<[usize]>,
    /// By world, then by move. None for a move that was cut meanwhile.
    values: Vec<Option<f64>>,
    complete: bool,
}

/// What the threads work on, and what the race tells them meanwhile.
struct Shared<'l> {
    rollouts: Rollouts<'l>,
    until: Instant,
    live: Vec<AtomicBool>,
    /// Counts the times that worlds dealt ahead were taken back.
    epoch: AtomicU64,
    stop: AtomicBool,
}

impl<'l> Shared<'l> {
    fn new(rollouts: Rollouts<'l>, arms: usize, until: Instant) -> Arc<Self> {
        Arc::new(Self {
            rollouts,
            until,
            live: (0..arms).map(|_| AtomicBool::new(true)).collect(),
            epoch: AtomicU64::new(0),
            stop: AtomicBool::new(false),
        })
    }

    /// A thread's work: until the race is over and has dropped its line.
    fn work(&self, inbox: &Receiver<Task>, outbox: &Sender<Answer>) {
        crate::profile_scope!(Native, Tree);
        let mut hand = Hand::Racks(Replies::new());
        while let Ok(task) = crate::profiled!(WaitProducer, inbox.recv()) {
            self.rollouts.equip(&mut hand);
            let answer = catch_unwind(AssertUnwindSafe(|| self.run(task, &mut hand)));
            let broken = answer.is_err();
            if outbox.send(answer).is_err() || broken {
                return;
            }
        }
    }

    fn over(&self) -> bool {
        self.stop.load(Relaxed) || Instant::now() >= self.until
    }

    fn run(&self, task: Task, hand: &mut Hand<'_>) -> Done {
        let Task { epoch, first, worlds, arms } = task;
        let mut done = Done { epoch, first, values: Vec::with_capacity(worlds.len() * arms.len()), arms, complete: true };
        for (world, number) in worlds.iter().zip(first..) {
            for &arm in done.arms.iter() {
                // A cut concerns worlds after the look that made it. Any
                // earlier world was complete at that look.
                let mut value = None;
                if self.live[arm].load(Relaxed) && self.epoch.load(Relaxed) == epoch {
                    let end = self.rollouts.play(&world.deal, number, world.menu.as_ref(), arm, self.until, || self.over(), hand.lend());
                    value = end.map(|end| self.rollouts.value(&end));
                    if value.is_none() {
                        done.complete = false;
                        return done;
                    }
                }
                done.values.push(value);
            }
        }
        self.rollouts.played(done.values.len());
        done
    }
}

/// A thread's answer, or its panic.
type Answer = std::thread::Result<Done>;

struct Row {
    trace: TracedLeave,
    /// The dealer's stream before this world was drawn.
    before: Rng,
    values: Vec<Option<f64>>,
    /// Tasks that still play this world.
    missing: usize,
}

/// The race's end of the line.
pub(super) struct Line<'l> {
    shared: Arc<Shared<'l>>,
    tasks: Sender<Task>,
    done: Receiver<Answer>,
    /// The other end of the tasks, if the race itself runs on a thread of
    /// this pool. It then plays some of them while it waits. A hand cannot
    /// borrow from the line it is kept in, so this one goes rack by rack.
    help: Option<(Receiver<Task>, Hand<'static>)>,
    threads: usize,
    /// Worlds dealt and not yet taken. The first has number `first`.
    rows: VecDeque<Row>,
    first: u64,
    /// The newest of them, not handed out yet.
    held: Vec<World>,
    arms: Arc<[usize]>,
    /// Rollouts handed out and not yet answered.
    out: usize,
    /// Rollouts in a task.
    size: usize,
}

impl Drop for Line<'_> {
    fn drop(&mut self) {
        self.shared.stop.store(true, Relaxed);
    }
}

impl<'l> Line<'l> {
    /// Runs `race` with a line to all threads of `workers`, for its `arms`
    /// moves and until its time is up.
    pub(super) fn open<R>(
        rollouts: &Rollouts<'l>, arms: usize, until: Instant, workers: &rayon::ThreadPool, race: impl FnOnce(Line<'l>) -> R,
    ) -> R {
        if let Some(rollouts) = rollouts.freed() {
            let (line, inbox, outbox) = Line::new(Shared::new(rollouts, arms, until), workers);
            for _ in 0..line.others(workers) {
                let (shared, inbox, outbox) = (line.shared.clone(), inbox.clone(), outbox.clone());
                workers.spawn(move || shared.work(&inbox, &outbox));
            }
            drop((inbox, outbox));
            return race(line);
        }
        // The caller's own data picks replies, so the threads end first.
        let (line, inbox, outbox) = Self::new(Shared::new(rollouts.clone(), arms, until), workers);
        workers.in_place_scope(|scope| {
            for _ in 0..line.others(workers) {
                let (shared, inbox, outbox) = (line.shared.clone(), inbox.clone(), outbox.clone());
                scope.spawn(move |_| shared.work(&inbox, &outbox));
            }
            drop((inbox, outbox));
            race(line)
        })
    }

    fn new(shared: Arc<Shared<'l>>, workers: &rayon::ThreadPool) -> (Self, Receiver<Task>, Sender<Answer>) {
        let (tasks, inbox) = unbounded();
        let (outbox, done) = unbounded();
        let line = Self {
            tasks,
            done,
            help: workers.current_thread_index().map(|_| (inbox.clone(), Hand::Racks(Replies::new()))),
            threads: workers.current_num_threads(),
            rows: VecDeque::new(),
            first: 0,
            held: Vec::new(),
            arms: (0..shared.live.len()).collect(),
            out: 0,
            size: FIRST,
            shared,
        };
        (line, inbox, outbox)
    }

    /// Threads that play while this one waits.
    fn others(&self, workers: &rayon::ThreadPool) -> usize {
        workers.current_num_threads() - usize::from(self.help.is_some())
    }

    /// Worlds dealt and not yet taken.
    pub(super) fn len(&self) -> usize {
        self.rows.len()
    }

    /// The next world: all live moves are to be played in it, or only `some`.
    pub(super) fn push(&mut self, world: World, some: Option<Vec<usize>>) {
        let (trace, before) = (world.trace.clone(), world.before.clone());
        self.rows.push_back(Row { trace, before, values: vec![None; self.shared.live.len()], missing: 0 });
        self.held.push(world);
        if let Some(some) = some {
            let all = std::mem::replace(&mut self.arms, some.into());
            self.hand_out();
            self.arms = all;
        } else if self.held.len() * self.arms.len() >= self.size {
            self.hand_out();
        }
    }

    /// Hands out the worlds held back until they filled a task.
    fn hand_out(&mut self) {
        let worlds = std::mem::take(&mut self.held);
        if worlds.is_empty() {
            return;
        }
        let from = self.rows.len() - worlds.len();
        let first = self.first + from as u64;
        // A very short turn has little more than its first world.
        let size = if first == 0 { self.arms.len().div_ceil(self.threads).max(1) } else { self.size };
        let epoch = self.shared.epoch.load(Relaxed);
        for arms in self.arms.chunks(size) {
            self.rows.range_mut(from..).for_each(|row| row.missing += 1);
            self.out += worlds.len() * arms.len();
            let task = Task { epoch, first, worlds: worlds.clone(), arms: arms.into() };
            self.tasks.send(task).expect("the race holds a receiver or its threads do");
        }
    }

    /// Waits until the first `count` worlds, all of them dealt, are played and
    /// `chore`, the race's own work for them, has nothing left to do.
    /// Meanwhile keeps `ahead` rollouts handed out, in worlds that `next`
    /// deals by number. A full machine may let this thread wait for a while,
    /// and the others should not run dry. False if the time ran out first, or
    /// `cancelled` said so.
    pub(super) fn collect(
        &mut self, count: usize, ahead: usize, cancelled: impl Fn() -> bool,
        mut next: impl FnMut(u64) -> Option<World>, mut chore: impl FnMut() -> bool,
    ) -> bool {
        let ahead = ahead.max(2 * self.threads * self.size);
        loop {
            while self.out < ahead && let Some(world) = next(self.first + self.rows.len() as u64) {
                self.push(world, None);
            }
            if self.rows.len() - self.held.len() < count {
                self.hand_out();
            }
            while let Ok(answer) = self.done.try_recv() {
                self.note(answer);
            }
            let busy = chore();
            if !busy && self.rows.iter().take(count).all(|row| row.missing == 0) {
                return true;
            }
            if self.shared.over() || cancelled() {
                return false;
            }
            if busy {
                continue;
            }
            match self.help.as_mut().and_then(|(inbox, hand)| Some((inbox.try_recv().ok()?, hand))) {
                Some((task, hand)) => {
                    let done = self.shared.run(task, hand);
                    self.note(Ok(done));
                }
                None => std::thread::sleep(NAP),
            }
        }
    }

    /// Writes down a thread's answer.
    fn note(&mut self, answer: Answer) {
        let done = answer.unwrap_or_else(|panic| resume_unwind(panic));
        // Broken off, because the time is up.
        if !done.complete {
            return;
        }
        self.out -= done.values.len();
        // From worlds taken back since.
        if done.epoch != self.shared.epoch.load(Relaxed) {
            return;
        }
        for (values, number) in done.values.chunks(done.arms.len()).zip(done.first..) {
            let row = &mut self.rows[(number - self.first) as usize];
            row.missing -= 1;
            for (&arm, &value) in done.arms.iter().zip(values) {
                row.values[arm] = value;
            }
        }
    }

    /// Fits the tasks to what a rollout takes, in seconds of all threads.
    pub(super) fn pace(&mut self, rollout: f64) {
        self.size = (TASK / (rollout * self.threads as f64)).clamp(1., MOST) as usize;
    }

    /// How many of the first `count` worlds are played, up to a gap.
    pub(super) fn played(&self, count: usize) -> usize {
        self.rows.iter().take(count.min(self.rows.len() - self.held.len())).take_while(|row| row.missing == 0).count()
    }

    /// The leaves of the first `count` worlds.
    pub(super) fn traces(&self, count: usize) -> Vec<TracedLeave> {
        self.rows.iter().take(count).map(|row| row.trace.clone()).collect()
    }

    /// The first `count` worlds, by move, after `collect`.
    pub(super) fn take(&mut self, count: usize) -> Vec<Vec<Option<f64>>> {
        self.first += count as u64;
        let live = &self.shared.live;
        self.rows.drain(..count).map(|mut row| {
            // Some of these were still played after the cut.
            for (value, live) in row.values.iter_mut().zip(live) {
                if !live.load(Relaxed) {
                    *value = None;
                }
            }
            row.values
        }).collect()
    }

    /// From the next world to be taken on only these moves count.
    pub(super) fn keep(&mut self, active: &[bool]) {
        for (live, &on) in self.shared.live.iter().zip(active) {
            live.store(on, Relaxed);
        }
        self.arms = (0..active.len()).filter(|&i| active[i]).collect();
    }

    /// Forgets the worlds not yet taken. Returns the dealer's stream before
    /// the first of them, if there is any.
    pub(super) fn take_back(&mut self) -> Option<Rng> {
        let before = self.rows.front()?.before.clone();
        self.shared.epoch.fetch_add(1, Relaxed);
        self.rows.clear();
        self.held.clear();
        Some(before)
    }
}
