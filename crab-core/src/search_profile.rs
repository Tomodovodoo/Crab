//! Opt-in instrumentation for one search at a time in a dedicated process.
//! The hot path charges exclusive, monotonic nanoseconds to the current
//! (subsearch, phase) on the executing thread. Threads share no counters.
//! Wall time in wait scopes includes scheduling latency. Windows thread CPU
//! totals are reported separately, at the OS clock's coarser resolution.
use serde::Serialize;
use std::{
    cell::{Cell, RefCell},
    sync::{
        Arc, Mutex,
        atomic::{AtomicU64, Ordering::Relaxed},
    },
    time::Instant,
};

#[macro_export]
macro_rules! profile_scope {
    ($phase:ident) => {
        let _scope = $crate::search_profile::enter(None, $crate::search_profile::Phase::$phase);
    };
    ($group:ident, $phase:ident) => {
        let _scope = $crate::search_profile::enter(
            Some($crate::search_profile::Group::$group),
            $crate::search_profile::Phase::$phase,
        );
    };
    (in $group:ident, $phase:ident) => {
        let _scope =
            $crate::search_profile::enter(Some($group), $crate::search_profile::Phase::$phase);
    };
}

macro_rules! names {
    ($ty:ident, $($name:ident),+) => {
        #[derive(Clone, Copy, PartialEq, Serialize, Debug)]
        pub enum $ty { $($name),+ }
        impl $ty {
            const ALL: &'static [Self] = &[$(Self::$name),+];
        }
    };
}

names!(Group, Search, Screen, Control, K4, K1, Native, Peg, Device);
names!(
    Phase,
    Tree,
    Movegen,
    Replies,
    CrossChecks,
    Refill,
    Draw,
    Encode,
    Allocation,
    Spawn,
    Submit,
    Collect,
    WaitDevice,
    WaitPool,
    WaitControl,
    WaitProducer,
    WaitConsumer,
    WaitPeg,
    WaitEvent
);

/// Pin the OS thread object while short-lived controls and PEG workers exit.
/// No OS calls are required at phase boundaries.
#[cfg(windows)]
mod os {
    use std::{
        ffi::c_void,
        os::windows::io::{AsRawHandle, FromRawHandle, OwnedHandle},
    };
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn GetCurrentThreadId() -> u32;
        fn OpenThread(access: u32, inherit: i32, id: u32) -> *mut c_void;
        fn GetThreadTimes(
            h: *mut c_void,
            created: *mut u64,
            exited: *mut u64,
            kernel: *mut u64,
            user: *mut u64,
        ) -> i32;
    }
    pub(super) struct Clock(Option<OwnedHandle>);
    impl Clock {
        pub(super) fn open() -> Self {
            // SAFETY: query-only access to the caller. A non-null return is an
            // owned handle and is closed exactly once by OwnedHandle.
            unsafe {
                let h = OpenThread(0x0800, 0, GetCurrentThreadId());
                Self((!h.is_null()).then(|| OwnedHandle::from_raw_handle(h)))
            }
        }
        pub(super) fn read(&self) -> Option<u64> {
            let h = self.0.as_ref()?.as_raw_handle();
            let (mut created, mut exited, mut kernel, mut user) = (0, 0, 0, 0);
            // SAFETY: each output has space and alignment for one FILETIME.
            let ok =
                unsafe { GetThreadTimes(h, &mut created, &mut exited, &mut kernel, &mut user) };
            (ok != 0).then_some((kernel + user) * 100)
        }
    }
}

#[cfg(not(windows))]
mod os {
    pub(super) struct Clock;
    impl Clock {
        pub(super) fn open() -> Self {
            Self
        }
        pub(super) fn read(&self) -> Option<u64> {
            None
        }
    }
}

fn nanos(t: Instant, from: Instant) -> u64 {
    t.saturating_duration_since(from).as_nanos() as u64
}

#[derive(Default)]
struct Counter {
    ns: AtomicU64,
    calls: AtomicU64,
}

// Each counter has exactly one writer. Readers only snapshot after the search.
fn add(value: &AtomicU64, amount: u64) {
    value.store(value.load(Relaxed) + amount, Relaxed);
}

const COUNT: usize = Phase::ALL.len() * Group::ALL.len();

struct Thread {
    id: String,
    rayon: Option<usize>,
    started: Instant,
    last_ns: AtomicU64,
    clock: os::Clock,
    cpu_start: Option<u64>,
    cells: [Counter; COUNT],
    allocated: AtomicU64,
    freed: AtomicU64,
}

#[derive(Serialize)]
pub struct Charge {
    pub group: Group,
    pub phase: Phase,
    pub ns: u64,
    pub calls: u64,
}

#[derive(Serialize)]
pub struct ThreadReport {
    pub id: String,
    pub rayon: Option<usize>,
    pub span_ns: u64,
    pub idle_or_unscoped_ns: u64,
    pub cpu_ns: Option<u64>,
    pub allocated_bytes: u64,
    pub freed_bytes: u64,
    pub charges: Vec<Charge>,
}

impl Thread {
    fn new() -> Self {
        let thread = std::thread::current();
        let clock = os::Clock::open();
        Self {
            id: format!("{}:{:?}", thread.name().unwrap_or("worker"), thread.id()),
            rayon: rayon::current_thread_index(),
            started: Instant::now(),
            last_ns: AtomicU64::default(),
            cpu_start: clock.read(),
            clock,
            cells: std::array::from_fn(|_| Counter::default()),
            allocated: AtomicU64::default(),
            freed: AtomicU64::default(),
        }
    }
    fn cell(&self, g: Group, p: Phase) -> &Counter {
        &self.cells[g as usize * Phase::ALL.len() + p as usize]
    }
    fn report(&self, turn_ns: u64) -> ThreadReport {
        let mut charges = Vec::new();
        let mut busy = 0;
        for &group in Group::ALL {
            for &phase in Phase::ALL {
                let cell = self.cell(group, phase);
                let calls = cell.calls.load(Relaxed);
                if calls > 0 {
                    let ns = cell.ns.load(Relaxed);
                    charges.push(Charge {
                        group,
                        phase,
                        ns,
                        calls,
                    });
                    busy += ns;
                }
            }
        }
        // Only persistent workers are available for the entire turn.
        let span_ns = if self.rayon.is_some() || self.id.starts_with("crab-cuda-completion:") {
            turn_ns
        } else {
            self.last_ns.load(Relaxed)
        };
        ThreadReport {
            id: self.id.clone(),
            rayon: self.rayon,
            span_ns,
            charges,
            idle_or_unscoped_ns: span_ns.saturating_sub(busy),
            cpu_ns: self
                .clock
                .read()
                .zip(self.cpu_start)
                .map(|(end, start)| end.saturating_sub(start)),
            allocated_bytes: self.allocated.load(Relaxed),
            freed_bytes: self.freed.load(Relaxed),
        }
    }
}

#[derive(Serialize)]
pub struct Batch {
    pub slot: usize,
    pub rows: usize,
    pub physical: usize,
    pub submit_ns: u64,
    pub collect_ns: Option<u64>,
    pub device_ns: Option<u64>,
    pub post_upload_ns: Option<u64>,
    pub finished_controls: u64,
}

#[derive(Serialize)]
pub struct Report {
    pub elapsed_ns: u64,
    pub threads: Vec<ThreadReport>,
    pub batches: Vec<Batch>,
    pub markers: Vec<(&'static str, u64)>,
    pub scorer_route: &'static str,
    pub concurrent_search: bool,
    pub broker_wait_ns: u64,
    pub event_queue_ns: u64,
    pub stale_collections: u64,
    pub score_tape: Vec<f32>,
}

struct Turn {
    start: Instant,
    threads: Vec<Arc<Thread>>,
    pending: [Option<usize>; 2],
    tape: bool,
    report: Report,
}

static TURN: Mutex<Option<Turn>> = Mutex::new(None);
static NEXT: AtomicU64 = AtomicU64::new(1);
static ACTIVE: AtomicU64 = AtomicU64::new(0);
static FINISHED: AtomicU64 = AtomicU64::new(0);

struct Local {
    epoch: u64,
    thread: Arc<Thread>,
    current: Option<(Group, Phase)>,
    last: Instant,
}

thread_local! {
    // The global allocator must never initialize TLS with a destructor.
    static REGISTERED: Cell<bool> = const { Cell::new(false) };
    static LOCAL: RefCell<Option<Local>> = const { RefCell::new(None) };
}

impl Local {
    fn tick(&mut self, now: Instant) {
        if let Some((group, phase)) = self.current {
            add(&self.thread.cell(group, phase).ns, nanos(now, self.last));
        }
        self.last = now;
    }
}

fn registered<R>(f: impl FnOnce(&mut Local) -> R) -> Option<R> {
    let epoch = ACTIVE.load(Relaxed);
    if epoch == 0 {
        return None;
    }
    LOCAL.with_borrow_mut(|local| {
        if local.as_ref().is_none_or(|l| l.epoch != epoch) {
            let thread = Arc::new(Thread::new());
            let mut lock = TURN.lock().unwrap();
            if ACTIVE.load(Relaxed) != epoch {
                return None;
            }
            lock.as_mut()?.threads.push(thread.clone());
            *local = Some(Local {
                epoch,
                thread,
                current: None,
                last: Instant::now(),
            });
            REGISTERED.set(true);
        }
        Some(f(local.as_mut().unwrap()))
    })
}

/// A scope cannot move to another thread. Nested Rayon tasks restore the
/// interrupted producer's accounting group when they return.
#[must_use]
pub struct Scope {
    prior: Option<(Group, Phase)>,
    epoch: u64,
    _local: std::marker::PhantomData<*const ()>,
}

pub fn group() -> Group {
    registered(|l| l.current.map_or(Group::Search, |p| p.0)).unwrap_or(Group::Search)
}

pub fn enter(group: Option<Group>, phase: Phase) -> Option<Scope> {
    registered(|l| {
        let prior = l.current;
        let g = group.unwrap_or_else(|| prior.map_or(Group::Search, |p| p.0));
        l.tick(Instant::now());
        l.current = Some((g, phase));
        add(&l.thread.cell(g, phase).calls, 1);
        Scope {
            prior,
            epoch: l.epoch,
            _local: std::marker::PhantomData,
        }
    })
}

impl Drop for Scope {
    fn drop(&mut self) {
        LOCAL.with_borrow_mut(|s| {
            if let Some(l) = s
                && self.epoch == l.epoch
            {
                let now = Instant::now();
                l.tick(now);
                l.current = self.prior;
                if self.prior.is_none() {
                    l.thread
                        .last_ns
                        .store(nanos(now, l.thread.started), Relaxed);
                }
            }
        });
    }
}

/// Called by the instrumented binary's allocator. Never allocates or blocks,
/// including during first registration and TLS teardown.
pub fn allocating<T>(allocated: usize, freed: usize, op: impl FnOnce() -> T) -> T {
    if ACTIVE.load(Relaxed) == 0 || !REGISTERED.get() {
        return op();
    }
    let start = Instant::now();
    let result = op();
    let end = Instant::now();
    let _ = LOCAL.try_with(|slot| {
        if let Ok(mut local) = slot.try_borrow_mut()
            && let Some(l) = &mut *local
            && l.epoch == ACTIVE.load(Relaxed)
            && let Some((group, _)) = l.current
        {
            l.tick(start);
            l.last = end;
            let c = l.thread.cell(group, Phase::Allocation);
            add(&c.calls, 1);
            add(&c.ns, nanos(end, start));
            add(&l.thread.allocated, allocated as u64);
            add(&l.thread.freed, freed as u64);
        }
    });
    result
}

fn record(f: impl FnOnce(&mut Turn, u64)) {
    if ACTIVE.load(Relaxed) == 0 {
        return;
    }
    let now = Instant::now();
    if let Some(turn) = TURN.lock().unwrap().as_mut() {
        f(turn, nanos(now, turn.start));
    }
}

pub fn mark(name: &'static str) {
    record(|turn, ns| turn.report.markers.push((name, ns)));
}

pub fn wave_start() {
    FINISHED.store(0, Relaxed);
    mark("wave-start");
}

pub fn control_finished(g: Group) {
    if g == Group::Control {
        FINISHED.fetch_add(1, Relaxed);
    }
}

pub fn event_queue(start: Instant) {
    record(|turn, _| turn.report.event_queue_ns += start.elapsed().as_nanos() as u64);
}

pub fn submitted(slot: usize, rows: usize, physical: usize) {
    record(|turn, ns| {
        turn.report.scorer_route = "direct-leaf-slots";
        turn.pending[slot] = Some(turn.report.batches.len());
        turn.report.batches.push(Batch {
            slot,
            rows,
            physical,
            submit_ns: ns,
            collect_ns: None,
            device_ns: None,
            post_upload_ns: None,
            finished_controls: FINISHED.load(Relaxed),
        });
    });
}

pub fn collected(slot: usize, ms: f32, post_upload_ms: f32, values: &[f32]) {
    record(|turn, ns| {
        if let Some(i) = turn.pending[slot].take() {
            let b = &mut turn.report.batches[i];
            b.collect_ns = Some(ns);
            b.device_ns = Some((ms * 1_000_000.).round() as u64);
            b.post_upload_ns = Some((post_upload_ms * 1_000_000.).round() as u64);
            if turn.tape {
                turn.report.score_tape.extend_from_slice(values);
            }
        } else {
            turn.report.stale_collections += 1;
        }
    });
}

pub struct Session(Option<Scope>);

impl Session {
    /// Warm worker TLS outside the measured interval, including workers that
    /// will be idle throughout a small turn.
    pub fn start(pool: &rayon::ThreadPool, tape: bool) -> Self {
        Self::try_start(pool, tape).expect("profile one decision at a time")
    }

    pub fn try_start(pool: &rayon::ThreadPool, tape: bool) -> Option<Self> {
        let mut lock = TURN.lock().unwrap();
        if let Some(other) = lock.as_mut() {
            other.report.concurrent_search = true;
            return None;
        }
        *lock = Some(Turn {
            start: Instant::now(),
            threads: vec![],
            pending: [None; 2],
            tape,
            report: Report {
                elapsed_ns: 0,
                threads: vec![],
                batches: vec![],
                markers: vec![],
                scorer_route: "native",
                concurrent_search: false,
                broker_wait_ns: 0,
                event_queue_ns: 0,
                stale_collections: 0,
                score_tape: vec![],
            },
        });
        ACTIVE.store(NEXT.fetch_add(1, Relaxed), Relaxed);
        FINISHED.store(0, Relaxed);
        drop(lock);
        pool.broadcast(|_| {
            registered(|_| ());
        });
        registered(|_| ());
        TURN.lock().unwrap().as_mut().unwrap().start = Instant::now();
        Some(Self(enter(Some(Group::Search), Phase::Tree)))
    }

    pub fn finish(mut self) -> Report {
        drop(self.0.take());
        let end = Instant::now();
        ACTIVE.store(0, Relaxed);
        let turn = TURN.lock().unwrap().take().unwrap();
        let mut report = turn.report;
        report.elapsed_ns = nanos(end, turn.start);
        report.threads = turn
            .threads
            .iter()
            .map(|t| t.report(report.elapsed_ns))
            .collect();
        report
    }
}

impl Drop for Session {
    fn drop(&mut self) {
        if self.0.is_some() {
            ACTIVE.store(0, Relaxed);
            TURN.lock().unwrap().take();
        }
    }
}
