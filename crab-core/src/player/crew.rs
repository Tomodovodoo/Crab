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
//!
//! The caller shares no lock with the threads either. The channels of `std` and
//! `crossbeam` wake a sleeper with their lock in hand, and whoever reads one
//! waits for a message that is reserved and not written yet: a thread stopped
//! right there would keep the caller, whatever the clock says. So a task and an
//! answer change hands by one atomic step each ([`Post`]). A thread stopped
//! before it has not delivered, and nobody misses it.
use std::{
    cell::{Cell, RefCell},
    collections::VecDeque,
    marker::PhantomData,
    ptr::null_mut,
    sync::{
        Arc,
        atomic::{AtomicBool, AtomicPtr, AtomicUsize, Ordering::{Relaxed, SeqCst}},
    },
    time::{Duration, Instant},
};

/// An answer on its way, and the one handed in before it.
struct Slip<A> {
    answer: (usize, A),
    before: *mut Slip<A>,
}

/// What the caller and the threads of a crew share.
struct Post<T: Send, A: Send> {
    /// Tasks for whoever comes first, each in a place of its own. Only the
    /// caller fills an empty place, and who empties one has its task.
    tray: Box<[AtomicPtr<(usize, T)>]>,
    /// Where the oldest of them is likely to be.
    front: AtomicUsize,
    /// The answers the caller has not fetched, the newest first.
    done: AtomicPtr<Slip<A>>,
    /// The caller has left.
    gone: AtomicBool,
    caller: Sleeper,
    hands: Box<[Sleeper]>,
}

impl<T: Send, A: Send> Post<T, A> {
    /// Tasks the tray holds. The caller fills it up whenever it asks for an
    /// answer.
    const PLACES: usize = 1024;

    fn new(threads: usize) -> Self {
        Self {
            tray: (0..Self::PLACES).map(|_| AtomicPtr::new(null_mut())).collect(),
            front: AtomicUsize::new(0),
            done: AtomicPtr::new(null_mut()),
            gone: AtomicBool::new(false),
            caller: Sleeper::new(),
            hands: (0..threads).map(|_| Sleeper::new()).collect(),
        }
    }

    /// A task that nobody has taken yet.
    fn take(&self) -> Option<(usize, T)> {
        let front = self.front.load(Relaxed);
        for at in front..front + Self::PLACES {
            let place = &self.tray[at % Self::PLACES];
            if place.load(SeqCst).is_null() {
                continue;
            }
            let task = place.swap(null_mut(), SeqCst);
            if !task.is_null() {
                self.front.fetch_max(at + 1, Relaxed);
                // SAFETY: a box from `Crew::fill`. The swap gave it to this
                // thread alone.
                return Some(*unsafe { Box::from_raw(task) });
            }
        }
        None
    }

    fn deliver(&self, answer: (usize, A)) {
        let slip = Box::into_raw(Box::new(Slip { answer, before: self.done.load(Relaxed) }));
        #[cfg(test)]
        tests::stop_halfway();
        // SAFETY: the slip is this thread's until the exchange succeeds. What
        // it points to is only read by the caller, after it has taken all.
        while let Err(newest) = self.done.compare_exchange_weak(unsafe { (*slip).before }, slip, SeqCst, Relaxed) {
            unsafe { (*slip).before = newest };
        }
        self.caller.wake();
    }

    /// Everything delivered since the last time, the oldest first.
    fn fetch(&self, to: &mut VecDeque<(usize, A)>) {
        let mut slip = self.done.swap(null_mut(), SeqCst);
        let first = to.len();
        while !slip.is_null() {
            // SAFETY: a box from `deliver`. The swap gave the whole chain to
            // this thread alone.
            let Slip { answer, before } = *unsafe { Box::from_raw(slip) };
            to.push_back(answer);
            slip = before;
        }
        to.make_contiguous()[first..].reverse();
    }
}

impl<T: Send, A: Send> Drop for Post<T, A> {
    fn drop(&mut self) {
        while self.take().is_some() {}
        self.fetch(&mut VecDeque::new());
    }
}

/// One who sleeps until called. Who calls does not wait for the sleeper, nor
/// the sleeper for the caller.
struct Sleeper {
    asleep: AtomicBool,
    bell: system::Bell,
}

impl Sleeper {
    fn new() -> Self {
        Self { asleep: AtomicBool::new(false), bell: system::Bell::new() }
    }

    /// Until called, unless there is something to do already. It may also end
    /// for nothing. Every wait of one sleeper is on the same thread.
    fn sleep(&self, longest: Duration, something: impl Fn() -> bool) {
        self.bell.mine();
        // Who brings something looks at this after, so one of the two sees
        // the other.
        self.asleep.store(true, SeqCst);
        if !something() {
            self.bell.wait(longest);
        }
        self.asleep.store(false, SeqCst);
    }

    /// Whether it was asleep.
    fn wake(&self) -> bool {
        let slept = self.asleep.load(SeqCst) && self.asleep.swap(false, SeqCst);
        if slept {
            self.bell.ring();
        }
        slept
    }
}

/// Where a thread of the crew gets its tasks and hands in its answers.
pub(in crate::player) struct Desk<T: Send, A: Send> {
    post: Arc<Post<T, A>>,
    me: usize,
}

impl<T: Send, A: Send> Desk<T, A> {
    /// Hands in what is done and waits for the next task. None once the caller
    /// has left.
    pub fn next(&self, done: Option<(usize, A)>) -> Option<(usize, T)> {
        let post = &*self.post;
        if let Some(done) = done {
            self.tell(done);
        }
        while !post.gone.load(SeqCst) {
            if let Some(task) = post.take() {
                return Some(task);
            }
            let something = || post.gone.load(SeqCst) || post.tray.iter().any(|place| !place.load(SeqCst).is_null());
            post.hands[self.me].sleep(Duration::MAX, something);
        }
        None
    }

    /// Hands in an answer and goes on: for a thread that needs no tasks.
    pub fn tell(&self, answer: (usize, A)) {
        self.post.deliver(answer);
    }
}

/// The threads of one search, as the search sees them.
pub(in crate::player) struct Crew<T: Send + 'static, A: Send + 'static> {
    post: Arc<Post<T, A>>,
    /// Tasks for which the tray had no room, and answers not asked for yet.
    later: RefCell<VecDeque<(usize, T)>>,
    fetched: RefCell<VecDeque<(usize, A)>>,
    /// The place in the tray for the next task.
    back: Cell<usize>,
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
    /// numbered tasks and hands in an answer to each, until the caller has left
    /// or, once the job says stop, at its next look.
    pub fn start<J: Send + Sync + 'static>(threads: usize, job: &Arc<J>, work: fn(&J, &Desk<T, A>)) -> Self {
        let (crew, desks) = Self::open(threads);
        for desk in desks {
            let (job, alarm) = (job.clone(), Alarm(crew.broken.clone()));
            #[cfg(test)]
            let mine = linger::MINE.get();
            std::thread::spawn(move || {
                #[cfg(test)]
                linger::MINE.set(mine);
                let _alarm = alarm;
                work(&job, &desk);
            });
        }
        let post = crew.post.clone();
        let clock = std::thread::spawn(move || {
            while !post.gone.load(Relaxed) {
                std::thread::sleep(Self::TICK);
                post.caller.wake();
            }
        });
        // From here: on a full machine it would not get to raise itself.
        Ahead::put(&clock);
        crew
    }

    /// A crew without threads and without a clock, and a desk for each thread.
    fn open(threads: usize) -> (Self, Vec<Desk<T, A>>) {
        let post = Arc::new(Post::new(threads));
        let desks = (0..threads).map(|me| Desk { post: post.clone(), me }).collect();
        let crew = Self { post, later: RefCell::default(), fetched: RefCell::default(), back: Cell::new(0), broken: Arc::default() };
        (crew, desks)
    }

    pub fn give(&self, number: usize, task: T) {
        self.later.borrow_mut().push_back((number, task));
        self.fill();
    }

    /// Puts the tasks that wait into the places that are empty.
    fn fill(&self) {
        let mut later = self.later.borrow_mut();
        while !later.is_empty() {
            let place = &self.post.tray[self.back.get() % Post::<T, A>::PLACES];
            if !place.load(SeqCst).is_null() {
                return;
            }
            place.store(Box::into_raw(Box::new(later.pop_front().expect("one that waits"))), SeqCst);
            self.back.set(self.back.get() + 1);
            // One is enough.
            _ = self.post.hands.iter().any(Sleeper::wake);
        }
    }

    /// The next answer to come, or none once `over` says that it is too late
    /// for one. It must say so from `until` on, where every wait ends.
    pub fn next(&self, until: Instant, over: impl Fn() -> bool) -> Option<(usize, A)> {
        while !over() {
            assert!(!self.broken.load(Relaxed), "a thread of the search panicked");
            self.fill();
            if let Some(answer) = self.ready() {
                return Some(answer);
            }
            let wait = until.saturating_duration_since(Instant::now()).min(Self::DEAF);
            self.post.caller.sleep(wait, || !self.post.done.load(SeqCst).is_null());
        }
        None
    }

    /// Tasks no thread has taken yet.
    pub fn waiting(&self) -> usize {
        let tray = self.post.tray.iter().filter(|place| !place.load(SeqCst).is_null()).count();
        tray + self.later.borrow().len()
    }

    /// An answer that is there already.
    pub fn ready(&self) -> Option<(usize, A)> {
        let mut fetched = self.fetched.borrow_mut();
        if fetched.is_empty() {
            self.post.fetch(&mut fetched);
        }
        fetched.pop_front()
    }

    /// Every answer that is there now, the oldest first. What comes while the
    /// caller reads them is for the next time, so this ends however fast it
    /// comes.
    pub fn all(&self) -> VecDeque<(usize, A)> {
        let mut fetched = self.fetched.take();
        self.post.fetch(&mut fetched);
        fetched
    }
}

impl<T: Send + 'static, A: Send + 'static> Drop for Crew<T, A> {
    fn drop(&mut self) {
        self.post.gone.store(true, SeqCst);
        self.post.hands.iter().for_each(|hand| _ = hand.wake());
        let left = (self.later.take(), self.fetched.take());
        if !left.0.is_empty() || !left.1.is_empty() {
            discard(left);
        }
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
    /// It stays ahead when the search returns: see [`Ahead::to_the_answer`].
    stays: bool,
    /// The priority is this thread's.
    _here: PhantomData<*const ()>,
}

#[cfg(windows)]
mod system {
    use std::{ffi::c_void, ptr::null, time::Duration};

    #[link(name = "kernel32")]
    unsafe extern "system" {
        pub fn GetCurrentThread() -> isize;
        pub fn GetThreadPriority(thread: isize) -> i32;
        pub fn SetThreadPriority(thread: isize, priority: i32) -> i32;
        fn CreateEventW(attributes: *const c_void, by_hand: i32, set: i32, name: *const u16) -> isize;
        fn SetEvent(event: isize) -> i32;
        fn WaitForSingleObject(object: isize, milliseconds: u32) -> u32;
        fn CloseHandle(object: isize) -> i32;
    }
    pub const TIME_CRITICAL: i32 = 15;
    pub const BELOW_NORMAL: i32 = -1;
    pub const ERROR: i32 = i32::MAX;

    /// Wakes the one thread that waits for it, or the next that will. An event
    /// of the kernel: to park and unpark would do, but on Windows both go
    /// through a list that the process's threads share.
    pub struct Bell(isize);

    impl Bell {
        pub fn new() -> Self {
            // SAFETY: an event without a name that resets itself.
            let event = unsafe { CreateEventW(null(), 0, 0, null()) };
            assert!(event != 0, "no event: {}", std::io::Error::last_os_error());
            Self(event)
        }
        pub fn mine(&self) {}
        pub fn ring(&self) {
            // SAFETY: the event lives until the bell is dropped.
            unsafe { SetEvent(self.0) };
        }
        pub fn wait(&self, longest: Duration) {
            // Rounded up. The greatest number means without end.
            let ms = longest.as_nanos().div_ceil(1_000_000).try_into().unwrap_or(u32::MAX);
            // SAFETY: as above.
            unsafe { WaitForSingleObject(self.0, ms) };
        }
    }

    impl Drop for Bell {
        fn drop(&mut self) {
            // SAFETY: nobody else has the handle.
            unsafe { CloseHandle(self.0) };
        }
    }
}

#[cfg(not(windows))]
mod system {
    use std::{sync::OnceLock, thread::Thread, time::Duration};

    /// Wakes the one thread that waits for it, or the next that will.
    pub struct Bell(OnceLock<Thread>);

    impl Bell {
        pub fn new() -> Self {
            Self(OnceLock::new())
        }
        /// Before the first wait, by the thread that will.
        pub fn mine(&self) {
            self.0.get_or_init(std::thread::current);
        }
        pub fn ring(&self) {
            if let Some(thread) = self.0.get() {
                thread.unpark();
            }
        }
        pub fn wait(&self, longest: Duration) {
            std::thread::park_timeout(longest);
        }
    }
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
        Self { before, stays: false, _here: PhantomData }
    }

    /// For the last search of `view`: where a turn waits for its move, the
    /// thread stays ahead after it, until whoever installed the board puts it
    /// back. As an ordinary thread it would hand the move in only when a full
    /// machine lets it run once more, which can take seconds.
    pub fn to_the_answer(view: &super::View) -> Self {
        let mut ahead = Self::of_the_rest();
        ahead.stays = super::published::awaited(view);
        ahead
    }

    /// The search hands the turn on, so this thread is put back with its end.
    pub fn no_answer(&mut self) {
        self.stays = false;
    }

    /// The priority of this thread.
    #[cfg(all(test, windows))]
    pub fn now() -> i32 {
        // SAFETY: a call on this thread's own handle, which is always valid.
        unsafe { system::GetThreadPriority(system::GetCurrentThread()) }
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
        if self.stays && !std::thread::panicking() {
            return;
        }
        #[cfg(windows)]
        if self.before != system::ERROR {
            // SAFETY: as above. The marker keeps the guard on its thread.
            unsafe { system::SetThreadPriority(system::GetCurrentThread(), self.before) };
        }
    }
}

/// A thread in a long task while another panics.
#[cfg(test)]
pub(in crate::player) mod linger {
    use super::*;
    use std::sync::{Mutex, atomic::AtomicU8};

    const OFF: u8 = 0;
    const WANTED: u8 = 1;
    const INSIDE: u8 = 2;
    const TOLD: u8 = 3;
    const FORGOTTEN: u8 = 4;
    static STATE: AtomicU8 = AtomicU8::new(OFF);
    static ALONE: Mutex<()> = Mutex::new(());
    thread_local! {
        /// This thread belongs to the search asked to panic: others run
        /// beside it.
        pub static MINE: Cell<bool> = const { Cell::new(false) };
    }

    fn wait(until: impl Fn() -> bool) -> bool {
        let end = Instant::now() + Duration::from_secs(10);
        while !until() && Instant::now() < end {
            std::thread::sleep(Duration::from_millis(1));
        }
        until()
    }

    /// Before each task of a search's threads. The fourth lasts until the
    /// search says stop, and the fifth panics meanwhile.
    pub fn at(task: usize, halt: &AtomicBool) {
        if !MINE.get() {
            return;
        }
        if task == 3 && STATE.compare_exchange(WANTED, INSIDE, SeqCst, SeqCst).is_ok() {
            let told = wait(|| halt.load(Relaxed));
            STATE.store(if told { TOLD } else { FORGOTTEN }, SeqCst);
        } else if task == 4 && matches!(STATE.load(SeqCst), WANTED | INSIDE) {
            assert!(wait(|| STATE.load(SeqCst) == INSIDE), "the fourth task never began");
            panic!("as planned");
        }
    }

    /// `search`, with at least two threads and no time limit, panics, and its
    /// thread inside a task is told.
    pub fn stops(search: impl FnOnce()) {
        let _alone = ALONE.lock().unwrap_or_else(|p| p.into_inner());
        STATE.store(WANTED, SeqCst);
        MINE.set(true);
        let ended = std::panic::catch_unwind(std::panic::AssertUnwindSafe(search));
        MINE.set(false);
        assert!(ended.is_err(), "the search did not panic");
        wait(|| STATE.load(SeqCst) > INSIDE);
        assert_eq!(STATE.swap(OFF, SeqCst), TOLD);
    }
}

#[cfg(test)]
pub(in crate::player) mod tests {
    use super::*;

    thread_local! {
        /// This thread will stop with its next answer written and not handed in.
        static HALFWAY: Cell<bool> = const { Cell::new(false) };
    }

    pub(super) fn stop_halfway() {
        if HALFWAY.take() {
            std::thread::sleep(Duration::from_secs(3));
        }
    }

    struct Job {
        stop: AtomicBool,
        halfway: bool,
    }

    fn work(job: &Job, desk: &Desk<usize, usize>) {
        let mut done = None;
        while let Some((i, x)) = desk.next(done.take()) {
            if x == 13 && job.halfway {
                HALFWAY.set(true);
            } else if x == 13 {
                std::thread::sleep(Duration::from_secs(3));
            }
            if job.stop.load(Relaxed) {
                return;
            }
            done = Some((i, x * x));
        }
    }

    /// One thread does not come back for three seconds, from its task or from
    /// handing in what it found.
    #[test]
    fn nobody_waits_for_the_slowest_thread() {
        for halfway in [false, true] {
            let job = Arc::new(Job { stop: AtomicBool::new(false), halfway });
            let start = Instant::now();
            let crew = Crew::start(3, &job, work);
            // More than the tray holds.
            (0..3000).for_each(|i| crew.give(i, i));
            let until = start + Duration::from_millis(200);
            let mut got = Vec::new();
            while let Some((i, square)) = crew.next(until, || Instant::now() >= until) {
                assert_eq!(square, i * i);
                got.push(i);
            }
            job.stop.store(true, Relaxed);
            drop(crew);
            let took = start.elapsed();
            got.sort_unstable();
            assert!(!got.contains(&13) && got.windows(2).all(|w| w[0] < w[1]), "{got:?}");
            assert!(took >= Duration::from_millis(200) && took < Duration::from_secs(2), "{took:?}");
        }
    }

    /// Nothing is lost or done twice, and threads that found nothing to do
    /// wake up for the next task.
    #[test]
    fn every_task_is_answered_once() {
        let job = Arc::new(Job { stop: AtomicBool::new(false), halfway: false });
        let crew = Crew::start(4, &job, work);
        let far = Instant::now() + Duration::from_secs(60);
        for round in 0..200 {
            let tasks = [1, 3, 40, 2500][round % 4];
            (0..tasks).for_each(|i| crew.give(i, 100 + i));
            let mut got: Vec<(usize, usize)> = (0..tasks).map(|_| crew.next(far, || Instant::now() >= far).expect("an answer")).collect();
            got.sort_unstable();
            assert!(got.into_iter().eq((0..tasks).map(|i| (i, (100 + i).pow(2)))));
            assert!(crew.ready().is_none());
        }
    }

    /// The system's allocator, which tells whether the watched thread is in it.
    pub mod heap {
        use super::*;
        use std::{alloc::{GlobalAlloc, Layout, System}, sync::Mutex};

        thread_local! {
            pub static WATCHED: Cell<bool> = const { Cell::new(false) };
        }
        pub static INSIDE: AtomicBool = AtomicBool::new(false);
        /// For the test that has a thread watched: one at a time.
        pub static ONE: Mutex<()> = Mutex::new(());

        struct Heap;
        #[global_allocator]
        static HEAP: Heap = Heap;

        fn within<R>(work: impl FnOnce() -> R) -> R {
            if !WATCHED.try_with(Cell::get).unwrap_or(false) {
                return work();
            }
            INSIDE.store(true, SeqCst);
            let done = work();
            INSIDE.store(false, SeqCst);
            done
        }

        // SAFETY: every call goes to the system's allocator as it came.
        unsafe impl GlobalAlloc for Heap {
            unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
                within(|| unsafe { System.alloc(layout) })
            }
            unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
                within(|| unsafe { System.alloc_zeroed(layout) })
            }
            unsafe fn dealloc(&self, at: *mut u8, layout: Layout) {
                within(|| unsafe { System.dealloc(at, layout) })
            }
            unsafe fn realloc(&self, at: *mut u8, layout: Layout, size: usize) -> *mut u8 {
                within(|| unsafe { System.realloc(at, layout, size) })
            }
        }
    }

    /// The system may stop a thread anywhere, not only where a test does: here
    /// all of them, as they do nothing but fetch tasks and hand in answers.
    /// One may be stopped with a lock of the process's heap in hand. That
    /// keeps whoever wants memory, and is no fault of the crew: a round in
    /// which the caller is still inside the allocator says nothing.
    #[cfg(windows)]
    #[test]
    fn threads_stopped_anywhere_hold_nobody_up() {
        use std::sync::Mutex;
        #[link(name = "kernel32")]
        unsafe extern "system" {
            fn GetCurrentThreadId() -> u32;
            fn OpenThread(access: u32, inherit: i32, id: u32) -> isize;
            fn SuspendThread(thread: isize) -> u32;
            fn ResumeThread(thread: isize) -> u32;
            fn CloseHandle(object: isize) -> i32;
        }
        fn work(ids: &Mutex<Vec<u32>>, desk: &Desk<usize, usize>) {
            // SAFETY: it only asks.
            ids.lock().unwrap().push(unsafe { GetCurrentThreadId() });
            let mut done = None;
            while let Some(task) = desk.next(done.take()) {
                done = Some(task);
            }
        }
        let _one = heap::ONE.lock();
        let _ahead = Ahead::of_the_rest();
        heap::WATCHED.set(true);
        let mut held = 0;
        for round in 0..300 {
            let ids = Arc::new(Mutex::new(Vec::new()));
            let crew = Crew::start(3, &ids, work);
            while ids.lock().unwrap().len() < 3 {
                std::thread::sleep(Duration::from_millis(1));
            }
            // SAFETY: threads of this process, which outlive `crew`. The right
            // is to stop them and to let them go.
            let threads: Vec<isize> = ids.lock().unwrap().iter().map(|&id| unsafe { OpenThread(2, 0, id) }).collect();
            let back = Arc::new(AtomicBool::new(false));
            let stopper = std::thread::spawn({
                let back = back.clone();
                move || {
                    let _ahead = Ahead::of_the_rest();
                    let begin = Instant::now();
                    while begin.elapsed() < Duration::from_micros(1000 + 7 * round) {
                        std::hint::spin_loop();
                    }
                    // SAFETY: as above.
                    threads.iter().for_each(|&t| _ = unsafe { SuspendThread(t) });
                    // Long enough to tell, but no test hangs.
                    while !back.load(Relaxed) && begin.elapsed() < Duration::from_secs(1) {
                        std::hint::spin_loop();
                    }
                    let inside = heap::INSIDE.load(SeqCst);
                    threads.iter().for_each(|&t| unsafe {
                        ResumeThread(t);
                        CloseHandle(t);
                    });
                    inside
                }
            });
            let start = Instant::now();
            let until = start + Duration::from_millis(5);
            for i in (0..).step_by(8) {
                (i..i + 8).for_each(|i| crew.give(i, i));
                if crew.next(until, || Instant::now() >= until).is_none() {
                    break;
                }
            }
            while crew.ready().is_some() {}
            let took = start.elapsed();
            back.store(true, Relaxed);
            let inside = stopper.join().unwrap();
            let slow = took > Duration::from_millis(500);
            assert!(!slow || inside, "{took:?} for 5 ms in round {round}, and not for memory");
            held += usize::from(slow);
        }
        heap::WATCHED.set(false);
        eprintln!("the heap was held in {held} of 300 rounds");
        assert!(held < 100, "{held} rounds say nothing");
    }

    /// The clock thread does not run, and no answer comes.
    #[test]
    fn the_deadline_needs_no_tick() {
        let (crew, _desks) = Crew::<(), ()>::open(1);
        let start = Instant::now();
        let until = start + Duration::from_millis(50);
        assert!(crew.next(until, || Instant::now() >= until).is_none());
        let took = start.elapsed();
        assert!(took >= Duration::from_millis(50) && took < Duration::from_secs(1), "{took:?}");
    }

    #[test]
    #[should_panic(expected = "a thread of the search panicked")]
    fn a_panic_is_passed_on() {
        fn work(_: &(), _: &Desk<(), ()>) {
            panic!("as planned");
        }
        let crew = Crew::<(), ()>::start(1, &Arc::new(()), work);
        crew.give(0, ());
        crew.next(Instant::now() + Duration::from_secs(60), || false);
    }
}
