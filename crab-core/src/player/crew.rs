//! Threads for a search that has to answer on time.
//!
//! A search on several threads hands out tasks and merges the answers as it
//! likes. When its time is up it leaves with what is merged and waits for
//! nobody: on a full machine the system may not run one of its threads for
//! seconds. A thread still at work sees the search's stop flag at its next
//! look, ends, and parks its tables for the next turn. So the threads own what
//! they work on, all of it together ([`std::sync::Arc`]), and borrow nothing
//! from the caller.
//!
//! The clock and the caller's stop are looked at every millisecond, also while
//! no answer comes: a thread that only sleeps and ticks wakes the caller. A
//! deadline does not hang on it, for no wait goes past one. The search holds
//! an [`Ahead`] until it returns, so that the one thread that is waited for
//! runs before all others.
use crossbeam_channel::{Receiver, Sender, bounded, select, unbounded};
use std::{
    marker::PhantomData,
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering::Relaxed},
    },
    time::{Duration, Instant},
};

/// The threads of one search, as the search sees them.
pub(in crate::player) struct Crew<T, A> {
    tasks: Sender<(usize, T)>,
    answers: Receiver<(usize, A)>,
    ticks: Receiver<()>,
    /// A thread panicked, so an answer will never come.
    broken: Arc<AtomicBool>,
}

/// Sets the flag if it is dropped by a panic.
struct Alarm(Arc<AtomicBool>);

impl Drop for Alarm {
    fn drop(&mut self) {
        if std::thread::panicking() {
            self.0.store(true, Relaxed);
        }
    }
}

impl<T: Send + 'static, A: Send + 'static> Crew<T, A> {
    const TICK: Duration = Duration::from_millis(1);
    /// The longest wait without a tick: how late a stop may be seen while the
    /// clock thread does not run.
    const DEAF: Duration = Duration::from_millis(20);

    /// Starts `threads` threads that run `work` on the shared job. It takes
    /// numbered tasks and sends back an answer to each, until the tasks end
    /// or, once the job says stop, at its next look.
    pub fn start<J: Send + Sync + 'static>(threads: usize, job: &Arc<J>, work: fn(&J, &Receiver<(usize, T)>, &Sender<(usize, A)>)) -> Self {
        let (tasks, inbox) = unbounded();
        let (outbox, answers) = unbounded();
        let broken = Arc::new(AtomicBool::new(false));
        for _ in 0..threads {
            let (job, inbox, outbox, alarm) = (job.clone(), inbox.clone(), outbox.clone(), Alarm(broken.clone()));
            std::thread::spawn(move || {
                let _alarm = alarm;
                work(&job, &inbox, &outbox);
            });
        }
        let (tick, ticks) = bounded(1);
        let clock = std::thread::spawn(move || {
            // Until the crew is gone.
            while !matches!(tick.try_send(()), Err(e) if e.is_disconnected()) {
                std::thread::sleep(Self::TICK);
            }
        });
        // From here: on a full machine it would not get to raise itself.
        Ahead::put(&clock);
        Self { tasks, answers, ticks, broken }
    }

    pub fn give(&self, number: usize, task: T) {
        // The crew may have been told to stop, and gone.
        let _ = self.tasks.send((number, task));
    }

    /// The next answer to come, or none once `over` says that it is too late
    /// for one. It must say so from `until` on, where every wait ends.
    pub fn next(&self, until: Instant, over: impl Fn() -> bool) -> Option<(usize, A)> {
        while !over() {
            assert!(!self.broken.load(Relaxed), "a thread of the search panicked");
            let wait = until.saturating_duration_since(Instant::now()).min(Self::DEAF);
            select! {
                recv(self.answers) -> answer => match answer {
                    Ok(answer) => return Some(answer),
                    // All threads went: told to stop, or by a panic.
                    Err(_) => std::thread::sleep(Self::TICK),
                },
                recv(self.ticks) -> _ => {}
                default(wait) => {}
            }
        }
        None
    }

    /// Tasks no thread has taken yet.
    pub fn waiting(&self) -> usize {
        self.tasks.len()
    }

    /// An answer that is there already.
    pub fn ready(&self) -> Option<(usize, A)> {
        self.answers.try_recv().ok()
    }
}

/// Frees `what` on a thread of its own: millions of small pieces take longer
/// than a turn has left.
pub(in crate::player) fn discard(what: impl Send + 'static) {
    std::thread::spawn(move || drop(what));
}

/// While this lives, its thread runs before every other that wants the
/// processor, also in a process of low priority: for a thread that has little
/// to do and must not be late. On Windows only.
pub(in crate::player) struct Ahead {
    before: i32,
    /// The priority is this thread's.
    _here: PhantomData<*const ()>,
}

#[cfg(windows)]
mod system {
    #[link(name = "kernel32")]
    unsafe extern "system" {
        pub fn GetCurrentThread() -> isize;
        pub fn GetThreadPriority(thread: isize) -> i32;
        pub fn SetThreadPriority(thread: isize, priority: i32) -> i32;
    }
    pub const TIME_CRITICAL: i32 = 15;
    pub const BELOW_NORMAL: i32 = -1;
    pub const ERROR: i32 = i32::MAX;
}

/// Puts this thread behind the process's others, for good: work that fills the
/// gaps of a search and must never make it wait for a processor.
pub(in crate::player) fn behind_the_rest() {
    #[cfg(windows)]
    // SAFETY: a call on this thread's own handle, which is always valid.
    unsafe {
        system::SetThreadPriority(system::GetCurrentThread(), system::BELOW_NORMAL);
    }
}

impl Ahead {
    pub fn of_the_rest() -> Self {
        #[cfg(windows)]
        // SAFETY: calls on this thread's own handle, which is always valid.
        let before = unsafe {
            let before = system::GetThreadPriority(system::GetCurrentThread());
            system::SetThreadPriority(system::GetCurrentThread(), system::TIME_CRITICAL);
            before
        };
        #[cfg(not(windows))]
        let before = 0;
        Self { before, _here: PhantomData }
    }

    /// Puts a thread there for good, also one that has not run yet.
    fn put(_thread: &std::thread::JoinHandle<()>) {
        #[cfg(windows)]
        // SAFETY: the handle is valid while `_thread` lives.
        unsafe {
            system::SetThreadPriority(std::os::windows::io::AsRawHandle::as_raw_handle(_thread) as isize, system::TIME_CRITICAL);
        }
    }
}

impl Drop for Ahead {
    fn drop(&mut self) {
        #[cfg(windows)]
        if self.before != system::ERROR {
            // SAFETY: as above. The marker keeps the guard on its thread.
            unsafe { system::SetThreadPriority(system::GetCurrentThread(), self.before) };
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Job {
        stop: AtomicBool,
        slow: Duration,
    }

    fn work(job: &Job, inbox: &Receiver<(usize, usize)>, outbox: &Sender<(usize, usize)>) {
        for (i, x) in inbox {
            if x == 13 {
                std::thread::sleep(job.slow);
            }
            if job.stop.load(Relaxed) || outbox.send((i, x * x)).is_err() {
                return;
            }
        }
    }

    /// One thread does not come back for three seconds.
    #[test]
    fn nobody_waits_for_the_slowest_thread() {
        let job = Arc::new(Job { stop: AtomicBool::new(false), slow: Duration::from_secs(3) });
        let start = Instant::now();
        let crew = Crew::start(3, &job, work);
        (0..40).for_each(|i| crew.give(i, i));
        let until = start + Duration::from_millis(200);
        let mut got = Vec::new();
        while let Some((i, square)) = crew.next(until, || Instant::now() >= until) {
            assert_eq!(square, i * i);
            got.push(i);
        }
        job.stop.store(true, Relaxed);
        drop(crew);
        let took = start.elapsed();
        assert!(!got.contains(&13));
        assert!(took >= Duration::from_millis(200) && took < Duration::from_secs(2), "{took:?}");
    }

    /// The clock thread does not run, and no answer comes.
    #[test]
    fn the_deadline_needs_no_tick() {
        let (tasks, _inbox) = unbounded::<(usize, ())>();
        let (_outbox, answers) = unbounded::<(usize, ())>();
        let crew = Crew { tasks, answers, ticks: crossbeam_channel::never(), broken: Arc::default() };
        let start = Instant::now();
        let until = start + Duration::from_millis(50);
        assert!(crew.next(until, || Instant::now() >= until).is_none());
        let took = start.elapsed();
        assert!(took >= Duration::from_millis(50) && took < Duration::from_secs(1), "{took:?}");
    }

    #[test]
    #[should_panic(expected = "a thread of the search panicked")]
    fn a_panic_is_passed_on() {
        fn work(_: &(), _: &Receiver<(usize, ())>, _: &Sender<(usize, ())>) {
            panic!("as planned");
        }
        let crew = Crew::<(), ()>::start(1, &Arc::new(()), work);
        crew.give(0, ());
        crew.next(Instant::now() + Duration::from_secs(60), || false);
    }
}
