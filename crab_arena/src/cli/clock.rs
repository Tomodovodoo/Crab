//! A turn's time on every interface: what the host states, what the one
//! allocator (`crab_core::player::clock`) grants for it, and what the turn did
//! with it.
//!
//! A host states a time per move (`movetime`), its game clock (`time`, with an
//! optional `inc` and `basetime`), or both, where the time per move is a cap.
//! Every clock runs from the moment the command arrived.
use crab_core::player::{
    View,
    clock::{Clock, Deadline, Grant},
};
use std::time::{Duration, Instant};

/// The longest time read, in ms (31 years). Anything longer is read as this,
/// so no sum of times can overflow.
const LONGEST_MS: u64 = 1_000_000_000_000;

/// The time a host states for one turn, in ms.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Stated {
    /// The most this move may take.
    pub movetime: Option<u64>,
    /// What is left on the player's clock now, before this move's increment.
    /// Zero when the flag is down.
    pub time: Option<u64>,
    /// What the clock gains after each move.
    pub inc: Option<u64>,
    /// The clock the game started on, which only sizes the allocator's reserve.
    pub basetime: Option<u64>,
}

impl Stated {
    /// A time per move.
    #[cfg(test)]
    pub fn per_move(ms: u64) -> Self {
        Self { movetime: Some(ms), ..Self::default() }
    }

    /// Read `value` for the field `name` (`movetime`, `time`, `inc` or
    /// `basetime`, the same names on every interface).
    /// `None` when it is not a whole number of ms, or is negative where only
    /// the time left can be.
    pub fn set(&mut self, name: &str, value: &str) -> Option<()> {
        let field = match name {
            "movetime" => &mut self.movetime,
            "time" => &mut self.time,
            "inc" => &mut self.inc,
            "basetime" => &mut self.basetime,
            _ => return None,
        };
        let digits = |t: &str| !t.is_empty() && t.bytes().all(|b| b.is_ascii_digit());
        let ms = match value.strip_prefix('-') {
            // A flag that is down, or overtime.
            Some(over) if name == "time" && digits(over) => 0,
            _ if digits(value) => value.parse().unwrap_or(u64::MAX),
            _ => return None,
        };
        *field = Some(ms.min(LONGEST_MS));
        Some(())
    }

    /// The field that needs a `time` which is not there.
    pub fn orphan(&self) -> Option<&'static str> {
        match self {
            Self { time: Some(_), .. } => None,
            Self { inc: Some(_), .. } => Some("inc"),
            Self { basetime: Some(_), .. } => Some("basetime"),
            _ => None,
        }
    }

    /// What the turn on `view` whose command came at `arrived` may spend.
    /// `default_ms` a move when the host stated nothing.
    pub fn allot(&self, arrived: Instant, default_ms: u64, view: &View) -> Allotted {
        let ms = |ms: u64| Duration::from_millis(ms.max(1));
        let each = self.movetime.or(self.time.is_none().then_some(default_ms)).map(|t| {
            let time = ms(t);
            (Clock::per_move(time).with_overhead(reserve(time)).grant(view), time)
        });
        let game = self.time.map(|t| {
            let clock = Clock::game(ms(t), Duration::from_millis(self.inc.unwrap_or(0)));
            let grant = self.basetime.map_or(clock, |base| clock.started_at(ms(base))).grant(view);
            (grant, (grant.hard + reserve(grant.hard)).min(ms(t)))
        });
        let (grant, due) = match (each, game) {
            (Some((a, x)), Some((b, y))) => (Grant { target: a.target.min(b.target), hard: a.hard.min(b.hard) }, x.min(y)),
            (Some(one), None) | (None, Some(one)) => one,
            (None, None) => unreachable!("a turn without a clock has a time per move"),
        };
        Allotted { search: grant.starting(arrived), due: arrived + due }
    }
}

/// What a search leaves of its time to write the answer: a twentieth, from 1 to
/// 20 ms.
fn reserve(time: Duration) -> Duration {
    (time / 20).clamp(Duration::from_millis(1), Duration::from_millis(20)).min(time / 2)
}

/// When a turn's search ends and when its answer is due.
#[derive(Clone, Copy, Debug)]
pub struct Allotted {
    pub search: Deadline,
    pub due: Instant,
}

impl Allotted {
    /// When the turn stops waiting for its search and answers with what it
    /// has: 2 ms before the answer is due, or halfway there from the search's
    /// end if that is later.
    pub fn cut(&self) -> Instant {
        self.due - (self.due.saturating_duration_since(self.search.hard) / 2).min(Duration::from_millis(2))
    }

    /// The report of a turn that ends now.
    pub fn spent(&self, loading: Duration, waiting: Duration, stop: &'static str) -> Spent {
        let since = |at: Instant| at.saturating_duration_since(self.search.start);
        Spent { grant: since(self.search.target), limit: since(self.due), elapsed: self.search.start.elapsed(), loading, waiting, stop }
    }
}

/// What a turn did with its time, from its command's arrival.
#[derive(Clone, Copy, Debug)]
pub struct Spent {
    /// How long its search meant to run.
    pub grant: Duration,
    /// When its answer was due.
    pub limit: Duration,
    /// When it answered.
    pub elapsed: Duration,
    /// Until the word lists and the player were loaded.
    pub loading: Duration,
    /// Then, until an earlier, stopped search had ended.
    pub waiting: Duration,
    /// Why it ended:
    /// - `time`: the search ran to its grant;
    /// - `done`: the search ended by itself before that;
    /// - `late`: the search had not returned when the answer was due;
    /// - `stop`: a `stop` came;
    /// - `loading`, `busy`, `spent`: the time went before a search could start,
    ///   on loading, on an earlier search, or before the turn began;
    /// - `error`: the search failed.
    pub stop: &'static str,
}

impl Spent {
    /// Each time in ms, by its name on the wire.
    fn times(&self) -> [(&'static str, u64); 5] {
        [("grant", self.grant), ("limit", self.limit), ("time", self.elapsed), ("loading", self.loading), ("waiting", self.waiting)]
            .map(|(name, t)| (name, t.as_millis() as u64))
    }

    /// `grant 1980 limit 2000 time 1981 loading 0 waiting 0 stop time`.
    pub fn keys(&self) -> String {
        self.times().map(|(name, ms)| format!("{name} {ms} ")).concat() + "stop " + self.stop
    }

    /// The same for people.
    pub fn prose(&self) -> String {
        let [grant, limit, time, loading, waiting] = self.times().map(|(_, ms)| ms);
        let mut s = format!("{time} ms used of {grant} granted, {limit} at most: {}", match self.stop {
            "time" => "the search ran to its grant",
            "done" => "the search was done",
            "late" => "the search was still running",
            "stop" => "stopped",
            "loading" => "the player was still loading",
            "busy" => "an earlier search was still running",
            "spent" => "no time was left to search",
            _ => "the search failed",
        });
        if loading > 0 {
            s += &format!("; {loading} ms went to loading");
        }
        if waiting > 0 {
            s += &format!("; {waiting} ms went to waiting for an earlier search");
        }
        s
    }

    /// NDJSON's `clock` object.
    pub fn json(&self) -> serde_json::Value {
        let [grant, limit, time, loading, waiting] = self.times().map(|(_, ms)| ms);
        serde_json::json!({"grant_ms": grant, "limit_ms": limit, "elapsed_ms": time, "loading_ms": loading, "waiting_ms": waiting, "stop": self.stop})
    }
}

/// While this lives, the calling thread runs ahead of ordinary threads, so a
/// loaded machine neither delays reading a command nor makes an answer late.
/// Only for threads that wait, read and write: they use next to no CPU.
/// Windows only; elsewhere a thread cannot raise itself without privileges.
pub struct Prompt {
    before: i32,
    /// The guard belongs to the thread it raised.
    _thread: std::marker::PhantomData<*const ()>,
}

impl Prompt {
    pub fn raise() -> Self {
        Self { before: set(None, true), _thread: std::marker::PhantomData }
    }

    /// The other way about: while this lives, the calling raised thread runs
    /// as an ordinary one. For a search on a thread that starts and ends
    /// raised. Windows starts and ends the threads of a process one at a time,
    /// so an ordinary one held up there on a loaded machine holds up the
    /// thread that answers.
    pub fn ordinary() -> Self {
        Self { before: set(None, false), _thread: std::marker::PhantomData }
    }

    /// A thread that runs ahead from its first instruction: one that raised
    /// itself would first have to wait for its turn among the others.
    pub fn spawn(f: impl FnOnce() + Send + 'static) -> std::thread::JoinHandle<()> {
        let thread = std::thread::spawn(f);
        set(Some(&thread), true);
        thread
    }
}

impl Drop for Prompt {
    fn drop(&mut self) {
        #[cfg(windows)]
        // SAFETY: the pseudo-handle names the calling thread and needs no closing.
        unsafe {
            use windows_sys::Win32::System::Threading::{GetCurrentThread, SetThreadPriority};
            SetThreadPriority(GetCurrentThread(), self.before);
        }
        let _ = self.before;
    }
}

/// Give way to threads of the same priority, in a wait too short to sleep. On
/// Windows `yield_now` also gives way to lower ones, and for a whole slice of
/// about 15 ms when the machine is loaded; a zero sleep does not.
pub fn pause() {
    if cfg!(windows) { std::thread::sleep(Duration::ZERO) } else { std::thread::yield_now() }
}

/// Raise `thread`, or the calling one, or make it an ordinary one, and return
/// the priority it had.
fn set(thread: Option<&std::thread::JoinHandle<()>>, raised: bool) -> i32 {
    #[cfg(windows)]
    {
        use std::os::windows::io::AsRawHandle;
        use windows_sys::Win32::System::Threading::{GetCurrentThread, GetThreadPriority, SetThreadPriority, THREAD_PRIORITY_NORMAL, THREAD_PRIORITY_TIME_CRITICAL};
        // SAFETY: the pseudo-handle of the calling thread, or the open handle
        // of a thread its JoinHandle keeps.
        unsafe {
            let handle = thread.map_or_else(|| GetCurrentThread(), |t| t.as_raw_handle());
            let before = GetThreadPriority(handle);
            SetThreadPriority(handle, if raised { THREAD_PRIORITY_TIME_CRITICAL } else { THREAD_PRIORITY_NORMAL });
            before
        }
    }
    #[cfg(not(windows))]
    {
        let _ = (thread, raised);
        0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn view(bag: u8) -> View {
        let mut unseen = [0; 27];
        unseen[0] = bag + 7;
        let mut rack = [0; 27];
        rack[4] = 7;
        View { board: [0; 225], rack, unseen, opponent_rack_size: 7, scores: [0; 2], scoreless: 0, last: None }
    }

    fn stated(fields: &[(&str, &str)]) -> Option<Stated> {
        let mut s = Stated::default();
        fields.iter().try_for_each(|(k, v)| s.set(k, v))?;
        Some(s)
    }

    /// Search target, search end and answer, in ms from the arrival.
    fn times(s: Stated, bag: u8) -> [f64; 3] {
        let at = Instant::now();
        let a = s.allot(at, 5_000, &view(bag));
        assert!(a.search.target <= a.search.hard && a.search.hard <= a.cut() && a.cut() <= a.due, "{s:?}: {a:?}");
        [a.search.target, a.search.hard, a.due].map(|t| (t - at).as_secs_f64() * 1e3)
    }

    #[test]
    fn values_are_read_safely_or_refused() {
        assert_eq!(stated(&[("movetime", "250")]), Some(Stated::per_move(250)));
        assert_eq!(stated(&[("time", "-1500")]).unwrap().time, Some(0), "a flag that is down");
        for huge in ["18446744073709551615", "99999999999999999999999999"] {
            for name in ["movetime", "time", "inc", "basetime"] {
                assert!(stated(&[(name, huge)]).is_some(), "{name} {huge}");
            }
        }
        for (name, bad) in [("movetime", "-5"), ("inc", "-1"), ("basetime", "-1"), ("time", "-"), ("time", ""), ("time", "1.5"), ("time", "soon"), ("inc", "1e3"), ("clock", "5")] {
            assert_eq!(stated(&[(name, bad)]), None, "{name} {bad}");
        }
        assert_eq!(stated(&[("inc", "5")]).unwrap().orphan(), Some("inc"));
        assert_eq!(stated(&[("basetime", "5"), ("movetime", "9")]).unwrap().orphan(), Some("basetime"));
        assert_eq!(stated(&[("inc", "5"), ("time", "0")]).unwrap().orphan(), None);
    }

    #[test]
    fn a_time_per_move_is_the_whole_answer() {
        for ms in [1u64, 2, 20, 200, 5_000, 600_000] {
            let [target, hard, due] = times(Stated::per_move(ms), 40);
            assert!((due - ms as f64).abs() < 1e-3 && target == hard, "{ms}: {target} {hard} {due}");
            assert!(hard >= ms as f64 / 2. - 1e-3 && hard >= ms as f64 - 20.001, "{ms}: searches {hard}");
        }
        assert_eq!(times(Stated::default(), 40)[2].round(), 5_000., "the interface's default");
    }

    #[test]
    fn a_game_clock_is_never_overspent_and_a_cap_holds() {
        for bag in [0u8, 1, 4, 7, 8, 14, 30, 60, 86] {
            for time in [1u64, 5, 20, 200, 1_000, 60_000, 1_500_000, LONGEST_MS] {
                for inc in [0u64, 1_000, LONGEST_MS] {
                    let game = Stated { time: Some(time), inc: Some(inc), ..Default::default() };
                    let free = times(game, bag);
                    assert!(free[2] <= time as f64 + 1e-3, "bag {bag} {game:?}: due {free:?}");
                    let capped = times(Stated { movetime: Some(20), ..game }, bag);
                    assert!(capped[2] <= 20.001 && (0..3).all(|i| capped[i] <= free[i] + 1e-3), "bag {bag} {game:?}: {capped:?} against {free:?}");
                }
            }
            // A fallen flag still answers, at once.
            assert!(times(Stated { time: Some(0), ..Default::default() }, bag)[2] <= 1.001);
        }
    }

    #[test]
    fn every_extreme_together_neither_panics_nor_overflows() {
        let huge = "340282366920938463463374607431768211455";
        let s = stated(&[("movetime", huge), ("time", huge), ("inc", huge), ("basetime", huge)]).unwrap();
        assert!(times(s, 86)[2] <= LONGEST_MS as f64 + 1.);
        let _ = s.allot(Instant::now(), u64::MAX, &view(0));
    }
}
