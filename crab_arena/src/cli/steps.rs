//! Tests only: what a player's loading and the analysis beside it did, and
//! when. A turn that ends in "loading" writes it to the test program's error
//! output, past the capture, so that a run in which every test passes shows it
//! too. Once in six runs such a turn played the static move (23 December 2026)
//! and nothing said which step had taken the time. Outside tests both do
//! nothing.

#[cfg(not(test))]
mod kept {
    pub fn step(_: &'static str) {}
    pub fn tell(_: std::time::Instant) {}
}

#[cfg(test)]
mod kept {
    use std::{
        collections::VecDeque,
        fmt::Write as _,
        io::Write as _,
        sync::Mutex,
        thread::ThreadId,
        time::{Duration, Instant},
    };

    /// The last steps of all threads, oldest first.
    static STEPS: Mutex<VecDeque<(Instant, ThreadId, &'static str)>> = Mutex::new(VecDeque::new());
    const KEPT: usize = 256;
    /// A build may have begun long before the turn that waits for it.
    const BEFORE: Duration = Duration::from_secs(30);

    pub fn step(what: &'static str) {
        let mut steps = STEPS.lock().unwrap_or_else(|p| p.into_inner());
        if steps.len() == KEPT {
            steps.pop_front();
        }
        // Read under the lock, so that the times are in order.
        steps.push_back((Instant::now(), std::thread::current().id(), what));
    }

    pub fn tell(arrived: Instant) {
        let text = text(arrived, Instant::now());
        // Not `eprint!`, which a passing test swallows.
        let _ = std::io::stderr().lock().write_all(text.as_bytes());
    }

    /// The time from the last `from` since `arrived` to the first `to` after it.
    pub fn between(from: &str, to: &str, arrived: Instant) -> Option<Duration> {
        let steps = STEPS.lock().unwrap_or_else(|p| p.into_inner());
        let at = steps.iter().rposition(|s| s.2 == from && s.0 >= arrived)?;
        let then = steps.iter().skip(at).find(|s| s.2 == to)?.0;
        Some(then - steps[at].0)
    }

    /// Every step from a while before `arrived` on: when, in ms from there,
    /// how long after the same thread's step before, which thread and what.
    pub fn text(arrived: Instant, now: Instant) -> String {
        let ms = |t: Instant| t.saturating_duration_since(arrived).as_secs_f64() * 1e3 - arrived.saturating_duration_since(t).as_secs_f64() * 1e3;
        let mut out = format!("\nx-crab-loading-steps a turn ended in \"loading\" {:.1} ms after it came; what was done, in ms from there (and since that thread's step before):\n", ms(now));
        let steps = STEPS.lock().unwrap_or_else(|p| p.into_inner());
        let mut last: Vec<(ThreadId, Instant)> = Vec::new();
        for &(at, thread, what) in steps.iter().filter(|s| s.0 + BEFORE >= arrived) {
            let before = last.iter_mut().find(|l| l.0 == thread);
            let since = before.as_ref().map_or(String::new(), |l| format!("+{:.1}", (at - l.1).as_secs_f64() * 1e3));
            match before {
                Some(l) => l.1 = at,
                None => last.push((thread, at)),
            }
            let _ = writeln!(out, "  {:>9.1} {since:>9} {thread:?} {what}", ms(at));
        }
        out
    }
}

pub use kept::{step, tell};
#[cfg(test)]
pub use kept::{between, text};
