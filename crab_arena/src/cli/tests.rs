//! Regression tests for the SIU, NDJSON, bot and shell protocols, and a
//! fuzzer for SIU and NDJSON input. The ones that search need word lists:
//! set CRAB_TEST_DATA to a Macondo or MAGPIE data folder holding NWL23
//! (`cargo test --release --bin crab-arena cli:: -- --ignored`).
use super::*;
use crate::crab::{MOCK_SEARCH, MockSearch, clock_tests::Tiny};
use std::{
    sync::mpsc,
    time::{Duration, Instant},
};

/// The GPU analysis on a simulated device.
#[path = "hybrid_tests.rs"]
pub(super) mod hybrid_analysis;

#[derive(Clone, Default)]
struct Buffer(Arc<Mutex<Vec<u8>>>, Arc<Mutex<Vec<(usize, Instant)>>>);

impl Write for Buffer {
    fn write(&mut self, b: &[u8]) -> std::io::Result<usize> {
        // When the engine wrote each bestmove, so a deadline is judged by the
        // answer, not by when a test thread got round to reading it.
        let at = Instant::now();
        let mut buf = self.0.lock().unwrap();
        if b.windows(8).any(|w| w == b"bestmove") {
            self.1.lock().unwrap().push((buf.len(), at));
        }
        buf.extend_from_slice(b);
        Ok(b.len())
    }
    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

impl Buffer {
    fn text(&self) -> String {
        String::from_utf8_lossy(&self.0.lock().unwrap()).into_owned()
    }
    fn len(&self) -> usize {
        self.0.lock().unwrap().len()
    }
    /// When the first bestmove written after byte `from` was written.
    fn bestmove_since(&self, from: usize) -> Option<Instant> {
        self.1.lock().unwrap().iter().find(|&&(at, _)| at >= from).map(|&(_, t)| t)
    }
    /// Whether `needle` appears after byte `from`, without copying.
    fn has_since(&self, from: usize, needle: &[u8]) -> bool {
        let b = self.0.lock().unwrap();
        b.get(from..).is_some_and(|tail| tail.windows(needle.len()).any(|w| w == needle))
    }
}

/// These tests share process-wide state: environment variables (the
/// weights paths in `GLOBAL_ENV`, some set by the CLI's own argument
/// handling), the test hooks FORCE_HYBRID, MOCK_SEARCH,
/// ALLOW_CPU_FALLBACK, HOLD_BUILDS, ASSUME_DEVICE, RETURN_DELAY_MS and
/// HOLD_SEARCH, HOLD_ANALYSIS, and whether the GPU has failed.
/// Every test holds this guard for its whole run, so they run one at a time
/// whatever `--test-threads` says. Dropping it, also on a panic, resets the
/// hooks and puts the environment back as the test found it.
static SERIAL: Mutex<()> = Mutex::new(());

/// The environment variables tests change.
const GLOBAL_ENV: [&str; 7] =
    ["CRAB_SPATIAL_LEAF_MODEL", "CRAB_WEIGHTS_DIR", "CRAB_OFFLINE", "CRAB_WEIGHTS_URL", "LOCALAPPDATA", "XDG_CACHE_HOME", "HOME"];

pub(crate) struct Serial {
    _lock: std::sync::MutexGuard<'static, ()>,
    env: Vec<(&'static str, Option<std::ffi::OsString>)>,
}

impl Drop for Serial {
    fn drop(&mut self) {
        super::HOLD_BUILDS.store(false, Ordering::Relaxed);
        super::FORCE_HYBRID.store(false, Ordering::Relaxed);
        super::FAIL_LOAD.store(false, Ordering::Relaxed);
        *super::LOAD_UNTOLD.lock().unwrap_or_else(|p| p.into_inner()) = None;
        super::ASSUME_DEVICE.store(false, Ordering::Relaxed);
        super::RETURN_DELAY_MS.store(0, Ordering::Relaxed);
        super::HOLD_SEARCH.store(false, Ordering::Release);
        super::HOLD_ANALYSIS.store(false, Ordering::Release);
        super::FAIL.store(false, Ordering::Release);
        *MOCK_SEARCH.lock().unwrap_or_else(|p| p.into_inner()) = None;
        *hybrid_analysis::DEVICE.lock().unwrap_or_else(|p| p.into_inner()) = None;
        crate::crab::GPU_FAILED.store(false, Ordering::Relaxed);
        super::GPU_TOLD.store(false, Ordering::Relaxed);
        crate::ALLOW_CPU_FALLBACK.store(false, Ordering::Relaxed);
        for (k, v) in &self.env {
            // SAFETY: tests hold SERIAL, so no other test thread reads the
            // environment meanwhile.
            unsafe {
                match v {
                    Some(v) => std::env::set_var(k, v),
                    None => std::env::remove_var(k),
                }
            }
        }
    }
}

pub(crate) fn serial() -> Serial {
    let lock = SERIAL.lock().unwrap_or_else(|p| p.into_inner());
    Serial { _lock: lock, env: GLOBAL_ENV.iter().map(|&k| (k, std::env::var_os(k))).collect() }
}

/// Holds the hybrid's player builds (HOLD_BUILDS) until dropped. Declare it
/// after the test's `Live`, so on a panic it is dropped first and the held
/// build ends before the session it belongs to is joined.
struct Hold;

impl Hold {
    fn builds() -> Self {
        super::HOLD_BUILDS.store(true, Ordering::Relaxed);
        Hold
    }
}

impl Drop for Hold {
    fn drop(&mut self) {
        super::HOLD_BUILDS.store(false, Ordering::Relaxed);
    }
}

/// The logical processors this process may run on. On Windows
/// `available_parallelism` counts all of the machine's, so a test held to a
/// few of them would load each many times over.
fn processors() -> usize {
    #[cfg(windows)]
    {
        use windows_sys::Win32::System::Threading::{GetCurrentProcess, GetProcessAffinityMask};
        let (mut ours, mut all) = (0usize, 0usize);
        // SAFETY: both numbers outlive the call that writes them.
        if unsafe { GetProcessAffinityMask(GetCurrentProcess(), &mut ours, &mut all) } != 0 && ours != 0 {
            return ours.count_ones() as usize;
        }
    }
    std::thread::available_parallelism().map_or(4, |n| n.get())
}

fn data_dir() -> Option<String> {
    std::env::var("CRAB_TEST_DATA").ok().filter(|d| Path::new(d).is_dir())
}

/// A session's options as the command line gives them by default, on two
/// threads: the rack model is bayesian.
fn opts(dir: &str) -> Options {
    Options { data: Some(dir.into()), lexicon: "NWL23".into(), threads: 2, rack_model: RackBelief::searched_default(), player: CHAMPION.into(), named: true, interval: super::siu::INTERVAL_MS, info: super::siu::Info::Progress, rest: Vec::new() }
}

/// `siu`, for a test about the player that searched a timed turn rather than
/// about the clock. A turn keeps a reserve of at most 20 ms. On a loaded
/// machine at Idle priority the scheduler can hold the search past it, and the
/// static move answers, as the deadline rule says. Outside CRAB_TIMING_GATE such
/// a session is played again, up to three times. Under the gate, once.
fn siu_searched(lines: &[&str]) -> String {
    let gate = std::env::var("CRAB_TIMING_GATE").is_ok_and(|v| v == "1");
    let retries = if gate { 0 } else { 2 };
    let mut out = siu(lines);
    for _ in 0..retries {
        if !out.contains("the player ran past its deadline") {
            break;
        }
        eprintln!("a timed turn ran past its deadline under load; playing the session again");
        out = siu(lines);
    }
    out
}

/// Run a SIU script as a front end would: after each `go`, wait for its
/// `bestmove` or its refusal before the next line.
fn siu(lines: &[&str]) -> String {
    let Some(dir) = data_dir() else { return String::new() };
    let live = Live::start(&dir);
    for line in lines {
        let answered = |t: &str| count(t, "bestmove") + t.lines().filter(|l| l.starts_with("info string error") && !l.contains("x-crab-turn-failed")).count();
        let before = answered(&live.buf.text());
        let ready = live.buf.text().matches("readyok").count();
        live.send(line);
        if *line == "isready" {
            live.wait_for("readyok", ready + 1, Duration::from_secs(60));
        }
        if line.starts_with("go") {
            let start = Instant::now();
            while answered(&live.buf.text()) == before {
                assert!(start.elapsed() < Duration::from_secs(300), "no answer to {line}:\n{}", live.buf.text());
                std::thread::sleep(Duration::from_millis(2));
            }
        }
    }
    let buf = live.buf.clone();
    drop(live);
    buf.text()
}

/// Run a SIU script all at once, as a pipe would: later lines may find the
/// engine busy; the end of input lets limited searches finish.
fn siu_piped(lines: &[&str]) -> String {
    let Some(dir) = data_dir() else { return String::new() };
    let buf = Buffer::default();
    let out: Sink = Arc::new(Mutex::new(Box::new(buf.clone())));
    let input: Vec<String> = lines.iter().map(|s| s.to_string()).collect();
    siu::serve(Box::new(input.into_iter()), &opts(&dir), out).unwrap();
    buf.text()
}

/// A live SIU session: send lines, read what came back so far.
struct Live {
    tx: Option<mpsc::Sender<(Instant, String)>>,
    buf: Buffer,
    handle: Option<std::thread::JoinHandle<()>>,
}

impl Live {
    fn start(dir: &str) -> Self {
        Self::on(opts(dir))
    }
    fn on(o: Options) -> Self {
        let (tx, rx) = mpsc::channel::<(Instant, String)>();
        let buf = Buffer::default();
        let out: Sink = Arc::new(Mutex::new(Box::new(buf.clone())));
        // Lines stamped as they are sent, as standard input stamps them.
        let handle = std::thread::spawn(move || siu::serve(siu::timed(rx), &o, out).unwrap());
        Self { tx: Some(tx), buf, handle: Some(handle) }
    }
    fn send(&self, line: &str) {
        self.tx.as_ref().unwrap().send((Instant::now(), line.into())).unwrap();
    }
    /// Send a line stamped as having arrived `ago` before now: a set-up
    /// delay of known length.
    fn send_late(&self, line: &str, ago: Duration) {
        self.tx.as_ref().unwrap().send((Instant::now() - ago, line.into())).unwrap();
    }
    /// Wait until `needle` has appeared `n` times; the time it took.
    fn wait_for(&self, needle: &str, n: usize, limit: Duration) -> Duration {
        let start = Instant::now();
        while self.buf.text().matches(needle).count() < n {
            assert!(start.elapsed() < limit, "no {needle:?} within {limit:?}:\n{}", self.buf.text());
            std::thread::sleep(Duration::from_millis(1));
        }
        start.elapsed()
    }
}

impl Drop for Live {
    fn drop(&mut self) {
        if let Some(tx) = self.tx.take() {
            let _ = tx.send((Instant::now(), "quit".into()));
        }
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
    }
}

const T7: &str = "15/15/15/15/15/15/6FEU1G4/5TATTlED3/6Q3R4/6I3U4/2INJERA2NO3/2TOONS3DE3/15/15/15 AENRTVY/ 63/156 0 -lex NWL23";
const T23: &str = "5PLEWS4C/9CHINTZ/3WEBBIER4A/9I1G2R/9M1E3/7MOP1O3/6FEU1GI3/5TATTlED3/6Q2AR1A2/2V2YIN1XU1UH1/F1INJERA2NORIA/A1TOONS3DEETS/D1A1E7I1K/GULLY9O/E13I DELNORS/ 327/362 0 -lex NWL23";
const EMPTY: &str = "15/15/15/15/15/15/15/15/15/15/15/15/15/15/15 AEINRST/ 0/0 0 -lex NWL23";

fn count(text: &str, needle: &str) -> usize {
    text.lines().filter(|l| l.starts_with(needle)).count()
}

#[test]
#[ignore = "needs CRAB_TEST_DATA"]
fn every_started_endgame_answers_once() {
    let _serial = serial();
    // Review item 2: a depth-limited endgame always ends with bestmove.
    let out = siu(&["siu", &format!("position cgp {T23}"), "go endgame depth 1", "isready"]);
    assert_eq!(count(&out, "bestmove"), 1, "{out}");
    assert!(out.contains("info string ignored depth"), "{out}");
}

#[test]
#[ignore = "needs CRAB_TEST_DATA"]
fn macondo_shell_endgame_answers_and_stops() {
    let _serial = serial();
    // Blocker 2: Macondo's shell sends `go endgame depth 6 movetime 10000 id`.
    let out = siu(&[&format!("position cgp {T23}"), "go endgame depth 6 movetime 10000 id"]);
    assert_eq!(count(&out, "bestmove"), 1, "{out}");
    // Two moves are the best, each worth 10: the search may name either.
    let best = ["15E.SNORED", "15E.SOLDER"].into_iter().find(|m| out.contains(&format!("bestmove {m}"))).unwrap_or_else(|| panic!("{out}"));
    let last = out.lines().rev().find(|l| l.starts_with("info endgame ")).unwrap();
    assert!(last.contains(&format!(" move {best} spread 10 exact 1 ")) && last.contains(" x-crab-ranking proved "), "{out}");
    assert!(out.contains("info string ignored depth") && out.contains("info string ignored id"), "{out}");
    // And stop ends it at once mid-search.
    let Some(dir) = data_dir() else { return };
    let live = Live::start(&dir);
    live.send(&format!("position cgp {T23}"));
    live.send("go endgame depth 6 movetime 60000 x-crab-interval 60000");
    live.wait_for("info string provenance", 1, Duration::from_secs(30));
    std::thread::sleep(Duration::from_millis(100));
    let sent = Instant::now();
    live.send("stop");
    live.wait_for("bestmove", 1, Duration::from_secs(5));
    assert!(sent.elapsed() < Duration::from_millis(100), "stop took {:?}", sent.elapsed());
}

#[test]
#[ignore = "needs CRAB_TEST_DATA"]
fn macondo_private_go_parameters_are_taken() {
    let _serial = serial();
    // macondo-zig's own parameters, as Macondo 1.0 sends them.
    let out = siu(&[
        &format!("position cgp {T7}"),
        "go sim cap 40 leafbag 7 bestcap 0 cycle 1 movetime 20000",
        "go gen commonwords ECWL twos 1 softmax 2 top 3",
        "go auto inferbudget 0 leafbag 7 movetime 300",
    ]);
    assert_eq!(count(&out, "bestmove"), 3, "{out}");
    assert!(!out.contains("info string error"), "{out}");
    assert!(out.contains("info sim status iterations iters 40 "), "cap is the iteration limit:\n{out}");
    for p in ["leafbag", "bestcap", "cycle", "commonwords", "twos", "softmax", "inferbudget"] {
        assert!(out.contains(&format!("info string ignored {p}")), "{p}:\n{out}");
    }
}

#[test]
#[ignore = "needs CRAB_TEST_DATA"]
fn sim_eq_is_the_spread_gain() {
    let _serial = serial();
    // S7: eq is the expected change in spread (Macondo shows it as Equity);
    // x-crab-spread is the expected final spread, eq plus the spread now.
    let out = siu(&[&format!("position cgp {T7}"), "go sim iterations 64 top 1"]);
    let line = out.lines().rev().find(|l| l.starts_with("info sim move")).unwrap();
    let field = |k: &str| -> f64 {
        let w: Vec<&str> = line.split_whitespace().collect();
        w[w.iter().position(|x| *x == k).unwrap() + 1].parse().unwrap()
    };
    assert!((field("x-crab-spread") - field("eq") - (63. - 156.)).abs() < 0.01, "{line}");
}

#[test]
#[ignore = "needs CRAB_TEST_DATA"]
fn an_endgame_ranks_every_legal_move() {
    let _serial = serial();
    // Review item 1: g0 t23 has 798 legal moves; top 100 ranks 100 of them,
    // all solved, and says the field held every move.
    let out = siu(&[&format!("position cgp {T23}"), "go endgame top 100 movetime 60000"]);
    assert_eq!(count(&out, "bestmove"), 1, "{out}");
    let ranked: Vec<&str> = out.lines().filter(|l| l.starts_with("info endgame rank")).collect();
    assert_eq!(ranked.len(), 100, "{out}");
    assert!(ranked.iter().all(|l| l.contains("x-crab-field all")), "{out}");
    assert!(ranked[0].contains(" exact 1"), "{out}");
}

#[test]
#[ignore = "needs CRAB_TEST_DATA"]
fn impossible_racks_and_moves_are_errors_not_crashes() {
    let _serial = serial();
    // Review item 3.
    let out = siu(&[
        &format!("position cgp {EMPTY} moves rack.ABCDEFGH"),
        "go gen",
        "position cgp 15/15/15/15/15/15/15/15/15/15/15/15/15/15/15 ADETTT?/ABCDEFGH 0/0 0 -lex NWL23",
        "go sim iterations 4",
        &format!("position cgp {T7} -lm ex.8 0"),
        "go auto movetime 100",
        &format!("position cgp {EMPTY} moves 8D.RETAINS ex.ABCDEFGH"),
        &format!("position cgp {T7} moves rack.AENRTVY 7A.ZZZZ"),
        "position cgp 15/15/15/15/15/15/15/15/15/15/15/15/15/15/15 AEINRST/ 0/0 6 -lex NWL23",
        &format!("position cgp {T7}"),
        "go gen top 2",
    ]);
    // Racks of eight are one code from every source (tenth check).
    assert_eq!(out.matches("info string error bad-position rack-too-big: 8 tiles").count(), 2, "{out}");
    assert!(!out.contains("x-crab-internal"), "{out}");
    // An exchange of eight as the last move is left out, not refused: that
    // position stands and its turn answers, as does the last one.
    assert!(out.contains("info string ignored lm"), "{out}");
    assert_eq!(count(&out, "bestmove"), 2, "{out}");
    // An empty rack is refused before any work (S3).
    let out = siu(&["position cgp 15/15/15/15/15/15/15/15/15/15/15/15/15/15/15 /ABC 0/0 0 -lex NWL23", "go gen", "go auto movetime 50"]);
    assert_eq!(out.matches("info string error bad-position").count(), 2, "{out}");
}

#[test]
#[ignore = "needs CRAB_TEST_DATA"]
fn stop_ends_a_game_turn_at_once() {
    let _serial = serial();
    // Review item 4: the answer to a stop comes at once, with the leader the
    // search had published. The search ends then too, long before its minute
    // is up, so the next turn has the player and searches.
    let Some(dir) = data_dir() else { return };
    let live = Live::start(&dir);
    // A turn may settle before the stop comes, or a loaded machine may have
    // no leader yet: then the next position is tried, in the second case with
    // more time.
    let mut wait = Duration::from_millis(300);
    let mut turn = 0;
    let positions = [T7.to_string(), EMPTY.to_string(), EMPTY.replace("AEINRST", "EEILNOR"), EMPTY.replace("AEINRST", "ACDEGIO")];
    let stopped = positions.iter().any(|position| {
        turn += 1;
        live.send(&format!("position cgp {position}"));
        // Warm (word map and player), so the stop finds a search running.
        live.send("isready");
        live.wait_for("readyok", 2 * turn - 1, Duration::from_secs(60));
        let from = live.buf.len();
        live.send("go auto movetime 60000");
        live.wait_for("info string mode", turn, Duration::from_secs(30));
        std::thread::sleep(wait);
        let sent = Instant::now();
        live.send("stop");
        live.wait_for("bestmove", turn, Duration::from_secs(5));
        assert!(sent.elapsed() < Duration::from_millis(100), "stop took {:?}", sent.elapsed());
        live.send("isready");
        live.wait_for("readyok", 2 * turn, Duration::from_millis(100));
        let text = live.buf.text()[from..].to_string();
        let by_stop = clock_of(&text)["stop"] == "stop";
        if !text.contains("info string trace stopped: the search's leader so far: source=race ") {
            wait *= if by_stop { 2 } else { 1 };
            return false;
        }
        assert!(text.contains(&format!("x-crab-player={CHAMPION}")) && !text.contains(STATIC), "{text}");
        assert!(by_stop, "{text}");
        true
    });
    assert!(stopped, "no turn was stopped with a leader:\n{}", live.buf.text());
    let from = live.buf.len();
    live.send("go auto movetime 3000");
    live.wait_for("bestmove", turn + 1, Duration::from_secs(10));
    let next = live.buf.text()[from..].to_string();
    assert!(!next.contains(STATIC) && !next.contains("x-crab-busy"), "{next}");
    let clock = clock_of(&next);
    assert!(clock["waiting"].parse::<u64>().unwrap() < 2_000, "the stopped search ran on:\n{next}");
}

/// The keys of an answer's `info x-crab-turn` line.
fn clock_of(answer: &str) -> std::collections::HashMap<String, String> {
    let line = answer.lines().rev().find(|l| l.starts_with("info x-crab-turn ")).unwrap_or_else(|| panic!("no clock report:\n{answer}"));
    let words: Vec<&str> = line.split_whitespace().skip(2).collect();
    words.chunks(2).map(|kv| (kv[0].to_string(), kv[1].to_string())).collect()
}

#[test]
#[ignore = "needs CRAB_TEST_DATA"]
fn a_turn_takes_a_game_clock_a_cap_or_both() {
    let _serial = serial();
    let Some(dir) = data_dir() else { return };
    let live = Live::start(&dir);
    live.send(&format!("position cgp {T7}"));
    live.send("isready");
    live.wait_for("readyok", 1, Duration::from_secs(60));
    let mut goes = 0;
    let mut go = |line: &str| {
        let from = live.buf.len();
        goes += 1;
        live.send(line);
        live.wait_for("bestmove", goes, Duration::from_secs(30));
        let answer = live.buf.text()[from..].to_string();
        let clock = clock_of(&answer);
        let ms = |k: &str| clock[k].parse::<u64>().unwrap_or_else(|_| panic!("{k}:\n{answer}"));
        assert_eq!(count(&answer, "bestmove"), 1, "{answer}");
        assert!(ms("grant") <= ms("limit") && ms("loading") + ms("waiting") <= ms("time"), "{answer}");
        (answer.clone(), ms("grant"), ms("limit"))
    };
    let (_, _, limit) = go("go auto movetime 300");
    assert_eq!(limit, 300);
    // A clock: the allocator's share of what is left, more with an increment.
    let (_, grant, limit) = go("go auto x-crab-time 10000");
    assert!(grant > 50 && limit <= 10_000 && grant < 5_000, "{grant} {limit}");
    let (_, more, _) = go("go auto x-crab-time 10000 x-crab-inc 2000 x-crab-basetime 60000");
    assert!(more > grant, "{more} against {grant}");
    // A cap on that share.
    let (_, _, limit) = go("go auto x-crab-time 1500000 x-crab-inc 5000 movetime 250");
    assert_eq!(limit, 250);
    // A flag that is down is answered at once, legally.
    for down in ["0", "-1", "-99999999999999999999999"] {
        let sent = Instant::now();
        let (answer, _, limit) = go(&format!("go auto x-crab-time {down}"));
        assert!(limit <= 2 && sent.elapsed() < Duration::from_millis(250), "{:?}\n{answer}", sent.elapsed());
    }
    // An analysis in auto takes what a turn would.
    let (from, sent) = (live.buf.len(), Instant::now());
    live.send("go auto x-crab-time 4000 iterations 1000000000");
    live.wait_for("info sim status movetime", 1, Duration::from_secs(10));
    assert!(sent.elapsed() < Duration::from_secs(3), "{:?}\n{}", sent.elapsed(), &live.buf.text()[from..]);
}

#[test]
#[ignore = "needs CRAB_TEST_DATA"]
fn a_bad_clock_is_one_error_and_no_search() {
    let _serial = serial();
    if data_dir().is_none() {
        return;
    }
    for (go, error) in [
        ("auto x-crab-inc 1000", "bad-go x-crab-inc needs x-crab-time"),
        ("auto x-crab-basetime 1000 movetime 50", "bad-go x-crab-basetime needs x-crab-time"),
        ("auto x-crab-time", "bad-go x-crab-time"),
        ("auto x-crab-time soon", "bad-go x-crab-time soon"),
        ("auto x-crab-time 1e3", "bad-go x-crab-time 1e3"),
        ("auto x-crab-time 1000 x-crab-inc -5", "bad-go x-crab-inc -5"),
        ("auto movetime -5", "bad-go movetime -5"),
        ("auto movetime", "bad-go movetime"),
        ("sim x-crab-time 1000", "bad-go x-crab-time: a game clock goes with go auto"),
        ("auto wtime 1000", "bad-go wtime"),
    ] {
        let text = siu(&[&format!("position cgp {T7}"), &format!("go {go}")]);
        assert_eq!(count(&text, "info string error"), 1, "{go}:\n{text}");
        assert!(text.lines().any(|l| l.trim_end() == format!("info string error {error}")), "{go}:\n{text}");
        assert_eq!(count(&text, "bestmove"), 0, "{go}:\n{text}");
    }
    let o = opts(&data_dir().unwrap());
    let position = format!(r#"{{"cmd":"position","cgp":"{T7}"}}"#);
    for bad in [r#""inc":5"#, r#""basetime":5"#, r#""time":1.5"#, r#""time":"9""#, r#""time":1e30"#, r#""time":9,"inc":-1"#, r#""movetime":0"#, r#""movetime":-1"#] {
        let msgs = ndjson(&o, &[&position, &format!(r#"{{"cmd":"play",{bad}}}"#)]);
        let errors = of_type(&msgs, "error");
        assert!(errors.len() == 1 && errors[0]["code"] == "bad-request" && of_type(&msgs, "turn").is_empty(), "{bad}: {msgs:?}");
    }
}

#[test]
#[ignore = "needs CRAB_TEST_DATA"]
fn every_interface_plays_on_a_clock_and_reports_it() {
    let _serial = serial();
    let Some(dir) = data_dir() else { return };
    let o = opts(&dir);
    let served = |mode: fn(siu::Lines, &Options, Sink) -> Result<()>, lines: Vec<String>| {
        let buf = Buffer::default();
        let out: Sink = Arc::new(Mutex::new(Box::new(buf.clone())));
        mode(Box::new(lines.into_iter()), &o, out).unwrap();
        buf.text()
    };
    // NDJSON: loading is on the clock and named.
    let msgs = ndjson(&o, &[&format!(r#"{{"cmd":"position","cgp":"{T7}"}}"#), r#"{"cmd":"play","time":60000,"inc":1000,"basetime":60000,"movetime":4000,"id":7}"#]);
    let turns = of_type(&msgs, "turn");
    assert!(turns.len() == 1 && turns[0]["id"] == 7, "{msgs:?}");
    let clock = &turns[0]["clock"];
    let ms = |k: &str| clock[k].as_u64().unwrap_or_else(|| panic!("{k}: {clock}"));
    assert!(ms("grant_ms") <= ms("limit_ms") && ms("limit_ms") <= 4_000 && ms("loading_ms") <= ms("elapsed_ms") && clock["stop"].is_string(), "{clock}");
    // The bot: both spellings of TIME, one reply each, on a warm session.
    let text = served(super::bot::run_on, vec![format!("mc 200 56 {T7}"), format!("mc time=5000,inc=100,basetime=5000,movetime=300 56 {T7}"), format!("mc time=0 56 {T7}"), format!("mc inc=5 56 {T7}")]);
    let replies: Vec<&str> = text.split("ARENA_END").collect();
    assert_eq!(replies.len(), 5, "{text}");
    for (reply, limit) in replies.iter().zip([200u64, 300, 2]) {
        let words: Vec<&str> = reply.lines().find_map(|l| l.strip_prefix("ARENA_CLOCK ")).unwrap_or_else(|| panic!("no clock:\n{text}")).split_whitespace().collect();
        assert!(words[2] == "limit" && words[3].parse::<u64>().unwrap() <= limit, "{reply}");
        assert!(reply.contains("Sim winner: "), "{reply}");
    }
    assert!(replies[3].contains("ERROR: expected TIME"), "{text}");
    // The shell: loads off the clock and says so, then plays; bad clocks are
    // errors.
    let repl = |lines, opts: &Options, out| super::repl::serve(lines, opts, out, false);
    let buf = Buffer::default();
    let out: Sink = Arc::new(Mutex::new(Box::new(buf.clone())));
    let lines: Vec<String> = [format!("cgp {T7}"), "play 200".into(), "play time 5000 inc 100 movetime 250".into(), "play inc 100".into(), "play soon".into(), "ready".into()].into();
    repl(Box::new(lines.into_iter()), &o, out).unwrap();
    let text = buf.text();
    assert_eq!(count(&text, &format!("loading {CHAMPION}")), 1, "{text}");
    assert_eq!(text.matches(&format!("{CHAMPION} plays ")).count(), 2, "{text}");
    assert!(text.contains(", 200 at most: ") && text.contains(", 250 at most: "), "{text}");
    assert!(text.contains("error: play: inc needs time") && text.contains("error: play [MS] [time MS]") && text.contains(&format!("ready: {CHAMPION}, NWL23, 2 threads")), "{text}");
}

/// Threads of this process.
#[cfg(windows)]
fn thread_count() -> usize {
    #[repr(C)]
    struct Entry { size: u32, usage: u32, thread: u32, owner: u32, base: i32, delta: i32, flags: u32 }
    unsafe extern "system" {
        fn CreateToolhelp32Snapshot(flags: u32, process: u32) -> isize;
        fn Thread32First(snapshot: isize, entry: *mut Entry) -> i32;
        fn Thread32Next(snapshot: isize, entry: *mut Entry) -> i32;
        fn CloseHandle(h: isize) -> i32;
    }
    let mut e = Entry { size: size_of::<Entry>() as u32, usage: 0, thread: 0, owner: 0, base: 0, delta: 0, flags: 0 };
    let mut n = 0;
    // SAFETY: TH32CS_SNAPTHREAD; the entry's size is set and the handle closed.
    unsafe {
        let snapshot = CreateToolhelp32Snapshot(4, 0);
        let mut more = Thread32First(snapshot, &mut e);
        while more != 0 {
            n += usize::from(e.owner == std::process::id());
            more = Thread32Next(snapshot, &mut e);
        }
        CloseHandle(snapshot);
    }
    n
}

#[cfg(windows)]
#[test]
#[ignore = "needs CRAB_TEST_DATA"]
fn a_long_session_leaks_no_threads() {
    let _serial = serial();
    // Turns that end by themselves, on their limit, on a stop and on a
    // position sent too early, two hundred of them on changing positions.
    let Some(dir) = data_dir() else { return };
    let live = Live::start(&dir);
    live.send(&format!("position cgp {T7}"));
    live.send("isready");
    live.wait_for("readyok", 1, Duration::from_secs(60));
    let mut settled = 0;
    for i in 0..200 {
        live.send(&format!("position cgp {}", [T7, EMPTY][i % 2]));
        match i % 4 {
            0 => live.send("go auto movetime 1"),
            1 => live.send("go auto x-crab-time 400"),
            _ => {
                live.send("go auto movetime 60000");
                live.send(&format!("position cgp {T23}"));
                std::thread::sleep(Duration::from_millis(5));
                live.send("stop");
            }
        }
        live.wait_for("bestmove", i + 1, Duration::from_secs(30));
        if i == 40 {
            std::thread::sleep(Duration::from_millis(500));
            settled = thread_count();
        }
    }
    std::thread::sleep(Duration::from_millis(500));
    let now = thread_count();
    let text = live.buf.text();
    assert_eq!((count(&text, "bestmove"), count(&text, "info string error busy")), (200, 100), "{text}");
    assert!(now <= settled + 2, "{settled} threads after 40 turns, {now} after 200");
}

/// Searches that end on their time and on a stop, each with the next turn at
/// once: none finds the last search still at work, and a second after the
/// last answer the processors rest.
#[cfg(windows)]
fn over_when_answered(live: &Live, name: &str, cgp: &str, search: &str, limits: &[u64]) {
    // Beside other work a search may wait long for a processor to end on.
    let gate = std::env::var("CRAB_TIMING_GATE").is_ok_and(|v| v == "1");
    // Counted before it is asked for: the answer can be there at once.
    let ready = count(&live.buf.text(), "readyok") + 1;
    live.send(&format!("position cgp {cgp}"));
    live.send("isready");
    live.wait_for("readyok", ready, Duration::from_secs(60));
    let from = live.buf.len();
    let go = |line: &str, stop: Option<u64>| {
        let answers = count(&live.buf.text(), "bestmove");
        live.send(line);
        if let Some(ms) = stop {
            std::thread::sleep(Duration::from_millis(ms));
            live.send("stop");
        }
        live.wait_for("bestmove", answers + 1, Duration::from_secs(30));
    };
    for &ms in limits {
        for (line, stop) in [(format!("{search} movetime {ms}"), None), (search.to_string(), Some(ms)), (format!("go auto movetime {ms}"), None)] {
            go(&line, stop);
            go("go auto movetime 300", None);
        }
    }
    let busy = live.buf.text()[from..].matches("x-crab-busy").count();
    std::thread::sleep(Duration::from_secs(1));
    let (cpu, wall) = (process_cpu(), Instant::now());
    std::thread::sleep(Duration::from_millis(500));
    let share = (process_cpu() - cpu).as_secs_f64() / wall.elapsed().as_secs_f64();
    eprintln!("{name}: {busy} turns found the last search at work, {share:.2} threads a second later");
    assert!(share < 0.3, "{name}: {share:.2} threads still at work");
    assert!(busy <= if gate { 0 } else { 3 }, "{name}: {busy} turns of {} found the last search at work", 3 * limits.len());
}

/// In every phase, on as many threads as a user has. A run that went on
/// behind its answer once made every later turn of the session a static move.
#[cfg(windows)]
#[test]
#[ignore = "needs CRAB_TEST_DATA"]
fn a_search_is_over_once_it_is_answered() {
    let _serial = serial();
    let Some(dir) = data_dir() else { return };
    const AT6: &str = "2D12/1PE9CUR/1AX9A1E/1R10E1S/1GI9s1I/1ON9U1F/2F4V4R1T/2L4I3RAZE/2A4V3AE1D/2T1E2A3M3/1JO1O2TAWIE3/1ORISONS3QI2/4I5BUN2/1ADENYL4I3/BLATE1OUTDONE2 EGHNORW/ 433/262 0 -lex NWL23";
    const AT24: &str = "EF1Z11/XI1O1Y9/1Q1N1OE8/MURED1AH7/1E2ENVOY6/6EL7/4D2L7/PIGEON1A7/1DORMERS7/4I10/4C10/3VIDS2T5/4L1HImATIA2/1JUKE4W5/15 ABEINUU/ 287/220 0 -lex NWL23";
    let live = Live::on(Options { threads: 12, ..opts(&dir) });
    let limits: Vec<u64> = (0..4).flat_map(|_| [50, 120, 300]).collect();
    let (known56, known3) = (T7.replace("AENRTVY/", "AENRTVY/DELNORS"), T22);
    for (name, cgp) in [
        ("56 tiles", T7), ("56 tiles, the opponent's known", &known56), ("24 tiles", AT24), ("11 tiles", hybrid_analysis::BAG11), ("6 tiles", AT6),
        ("3 tiles", hybrid_analysis::BAG3_CGP), ("3 tiles, the opponent's known", known3), ("no tiles", T23),
    ] {
        over_when_answered(&live, name, cgp, if cgp == T23 { "go endgame" } else { "go sim" }, &limits);
    }
}

#[test]
#[ignore = "needs CRAB_TEST_DATA"]
fn an_analysis_that_does_not_end_is_answered_and_keeps_nobody_waiting() {
    let _serial = serial();
    // The searches hold back their last report until the end of the test, so
    // every answer comes from the watch.
    let Some(dir) = data_dir() else { return };
    let live = Live::start(&dir);
    live.send(&format!("position cgp {T7}"));
    live.send("isready");
    live.wait_for("readyok", 1, Duration::from_secs(60));
    super::HOLD_ANALYSIS.store(true, Ordering::Release);
    live.send("go sim top 1");
    live.wait_for("info sim move", 1, Duration::from_secs(60));
    live.send("stop");
    live.wait_for("info sim status stop", 1, Duration::from_secs(10));
    live.wait_for("bestmove", 1, Duration::from_secs(10));
    live.send("isready");
    live.wait_for("readyok", 2, Duration::from_secs(60));
    live.send("go sim movetime 300 top 1");
    live.wait_for("info sim status movetime", 1, Duration::from_secs(10));
    live.wait_for("bestmove", 2, Duration::from_secs(10));
    live.send("isready");
    live.wait_for("readyok", 3, Duration::from_secs(60));
    super::HOLD_ANALYSIS.store(false, Ordering::Release);
    live.send("go sim movetime 300 top 1");
    live.wait_for("bestmove", 3, Duration::from_secs(30));
    assert_eq!(count(&live.buf.text(), "bestmove"), 3, "{}", live.buf.text());
}

/// Its time is shorter than the interval between reports, and its own last
/// report comes too late: the answer is the last level it finished, not the
/// best static move.
#[test]
#[ignore = "needs CRAB_TEST_DATA"]
fn an_endgame_that_ends_late_is_answered_with_the_level_it_finished() {
    let _serial = serial();
    let Some(dir) = data_dir() else { return };
    let live = Live::start(&dir);
    live.send(&format!("position cgp {T23}"));
    live.send("isready");
    live.wait_for("readyok", 1, Duration::from_secs(60));
    super::HOLD_ANALYSIS.store(true, Ordering::Release);
    live.send("go endgame movetime 900");
    live.wait_for("bestmove", 1, Duration::from_secs(10));
    super::HOLD_ANALYSIS.store(false, Ordering::Release);
    let text = live.buf.text();
    let told = text.lines().rfind(|l| l.starts_with("info endgame ")).expect("an endgame line");
    assert!(told.contains("x-crab-stop movetime") && !told.contains(" depth 0 "), "{text}");
}

/// In every phase and however short the time, a search whose end comes too
/// late is answered with what it had finished, and with the best static move
/// only if that was nothing.
#[test]
#[ignore = "needs CRAB_TEST_DATA"]
fn what_a_late_search_had_finished_is_its_answer() {
    let _serial = serial();
    let Some(dir) = data_dir() else { return };
    const BAG11: &str = "15/9CHINTZ/9R5/9I1G3/9M1E3/7MOP1O3/6FEU1GI3/5TATTlED3/6Q2AR1A2/2V2YIN1XU1UH1/F1INJERA2NORIA/A1TOONS3DEETS/D1A1E7I1K/GULLY9O/E13I BBEEIOW/ 344/327 0 -lex NWL23";
    const BAG6: &str = "15/8UH5/8NA5/2OVIDUCT2I3/4FEM1R2M3/7KI2P3/2R3BAE2H3/VIEW2RIDS1E2G/2T2OOF1EWE2L/2R2C3NO3O/2A2U1X1SO3Z/2cALLEE1O1T2E/2E2I1NARRATEd/7O1Y1BID1/7N3U3 AGJLNQT/ 333/347 0 -lex NWL23";
    let bag3 = T22.replace("DELNORS", "");
    let mut e = Engine::new(&opts(&dir));
    // What is worked out: worlds, racks or solves, and the depth of those.
    let sum = |r: &super::Report| r.lines.iter().map(|l| l.worlds + l.depth as u64).sum::<u64>();
    let mut lost = Vec::new();
    for cgp in [T7, BAG11, BAG6, &bag3, T23] {
        e.set_cgp(cgp).unwrap();
        e.warm();
        e.resolve_racknet();
        let bag = e.position().unwrap().bag().unwrap();
        for movetime in [100, 300, 900] {
            *super::HELD_REPORT.lock().unwrap() = None;
            super::HOLD_ANALYSIS.store(true, Ordering::Release);
            let (tx, rx) = std::sync::mpsc::channel();
            let req = super::Request { movetime: Some(movetime), interval_ms: 1000, start: Instant::now(), ..Default::default() };
            e.analyse(req, move |r, _, _| {
                if r.stop.is_some() {
                    let _ = tx.send(r.clone());
                }
            })
            .unwrap();
            let told = rx.recv_timeout(Duration::from_secs(20)).expect("an answer");
            let late = Instant::now() + Duration::from_secs(60);
            let had = loop {
                if let Some(r) = super::HELD_REPORT.lock().unwrap().take() {
                    break r;
                }
                assert!(Instant::now() < late, "the search never ended");
                std::thread::sleep(Duration::from_millis(1));
            };
            super::HOLD_ANALYSIS.store(false, Ordering::Release);
            e.stop();
            let line = format!("bag {bag}, {movetime} ms: told {} of {}, level {} of {}, after {:?}", sum(&told), sum(&had), told.level, had.level, told.elapsed);
            eprintln!("{line}");
            if told.lines[0].worlds == 0 && had.lines[0].worlds > 0 || sum(&told) * 2 < sum(&had) {
                lost.push(line);
            }
        }
    }
    assert!(lost.is_empty(), "{lost:#?}");
}

/// A search that panics, in an analysis or a turn, answers with what it had.
#[test]
#[ignore = "needs CRAB_TEST_DATA"]
fn a_search_that_fails_answers_with_what_it_had() {
    let _serial = serial();
    let Some(dir) = data_dir() else { return };
    let bag3 = T22.replace("DELNORS", "");
    let mut e = Engine::new(&opts(&dir));
    for cgp in [T7, &bag3, T23] {
        e.set_cgp(cgp).unwrap();
        e.warm();
        e.resolve_racknet();
        super::FAIL.store(true, Ordering::Release);
        let failed = super::FAILED.load(Ordering::Acquire);
        let (tx, rx) = std::sync::mpsc::channel();
        let req = super::Request { movetime: Some(5_000), start: Instant::now(), ..Default::default() };
        e.analyse(req, move |r, _, _| {
            if r.stop.is_some() {
                let _ = tx.send(r.clone());
            }
        })
        .unwrap();
        let told = rx.recv_timeout(Duration::from_secs(20)).expect("an answer");
        assert!(super::FAILED.load(Ordering::Acquire) > failed, "it did not fail: {:?}", told.stop);
        assert!(told.lines[0].worlds > 0 && told.stop == Some("error"), "{:?} {:?}", told.stop, told.lines[0]);
        e.stop();
        let time = super::clock::Stated { movetime: Some(1_500), ..Default::default() };
        let turn = super::TurnRequest { time, default_ms: 0, arrived: Instant::now(), seed: 1, threads: None, rack_model: None, conditional: false };
        let played = e.play(turn).unwrap();
        super::FAIL.store(false, Ordering::Release);
        assert!(played.error.is_some() && !played.fallback && played.trace.starts_with("the turn failed: the search's leader so far"), "{}", played.trace);
    }
}

#[test]
#[ignore = "needs CRAB_TEST_DATA"]
fn turns_are_on_time_on_a_loaded_machine() {
    let _serial = serial();
    // Two busy threads for every processor, at the priority the search has.
    let Some(dir) = data_dir() else { return };
    let live = Live::start(&dir);
    live.send(&format!("position cgp {T7}"));
    live.send("isready");
    live.wait_for("readyok", 1, Duration::from_secs(60));
    let over = Arc::new(AtomicBool::new(false));
    let running = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let load: Vec<_> = (0..2 * processors())
        .map(|_| {
            let (over, running) = (over.clone(), running.clone());
            std::thread::spawn(move || {
                running.fetch_add(1, Ordering::Relaxed);
                while !over.load(Ordering::Relaxed) { std::hint::spin_loop() }
            })
        })
        .collect();
    // Windows starts them one at a time, and nothing else meanwhile.
    while running.load(Ordering::Relaxed) < load.len() {
        std::thread::sleep(Duration::from_millis(20));
    }
    let mut report = String::new();
    // The host is not what is measured.
    let _host = super::clock::Prompt::raise();
    for (mode, ms, most) in [("auto", 1u64, 5), ("auto", 20, 5), ("auto", 200, 5), ("sim", 100, 40)] {
        let mut late: Vec<Duration> = (0..20)
            .map(|_| {
                let (from, sent) = (live.buf.len(), Instant::now());
                live.send(&format!("go {mode} movetime {ms}"));
                // Seldom looked at: a reader held up with the buffer's lock
                // would hold up the answer.
                while live.buf.bestmove_since(from).is_none() {
                    std::thread::sleep(Duration::from_millis(20));
                }
                live.buf.bestmove_since(from).unwrap().duration_since(sent).saturating_sub(Duration::from_millis(ms))
            })
            .collect();
        let (stats, line) = overshoot_line(&format!("{mode} {ms} ms under load"), &mut late, &[]);
        report += &line;
        // The answering threads run ahead of the load (cli::clock::Prompt).
        #[cfg(windows)]
        assert!(stats[0] <= Duration::from_millis(most), "{report}");
        let _ = (stats, most);
    }
    over.store(true, Ordering::Relaxed);
    for l in load {
        l.join().unwrap();
    }
    eprintln!("{report}");
}

#[test]
#[ignore = "needs CRAB_TEST_DATA"]
fn only_and_also_restrict_and_dedupe() {
    let _serial = serial();
    // Review item 5.
    let out = siu(&[&format!("position cgp {T7}"), "go gen only pass", "go sim iterations 8 only pass pass", "go gen only"]);
    assert_eq!(count(&out, "bestmove pass"), 2, "{out}");
    assert!(out.contains("info string error bad-go only"), "{out}");
}

#[test]
#[ignore = "needs CRAB_TEST_DATA"]
fn iterations_are_a_hard_limit_and_depth_is_real() {
    let _serial = serial();
    // Review item 6 and S4.
    let out = siu(&[&format!("position cgp {T7}"), "go sim iterations 1", "go sim depth 2 iterations 64"]);
    let status: Vec<&str> = out.lines().filter(|l| l.starts_with("info sim status")).collect();
    assert_eq!(status.len(), 2, "{out}");
    assert!(status[0].contains("status iterations iters 1 "), "{out}");
    assert!(status[1].contains("iters 64 "), "{out}");
    assert!(!out.contains("ignored depth"), "{out}");
}

#[test]
#[ignore = "needs CRAB_TEST_DATA"]
fn macondo_handshakes_are_accepted() {
    let _serial = serial();
    // The exact setoption sequences of Macondo 1.0's shell, GUI, bot
    // and web/Lambda front ends (siuengine.Start, d09cb13).
    let dir = data_dir().unwrap_or_default();
    let common = |threads: &str, other: &[(&str, &str)]| {
        let mut l = vec!["siu".to_string(), format!("setoption name DataPath value {dir}"), "setoption name KWGPathPrefix value ".into(),
            format!("setoption name Threads value {threads}"), "setoption name EndgameHash value 256".into()];
        l.extend(other.iter().map(|(n, v)| format!("setoption name {n} value {v}")));
        l.push("isready".into());
        l
    };
    for script in [
        common("8", &[("FullRacks", "true")]),
        common("8", &[("FullRacks", "true"), ("WordMaps", "read"), ("RackTables", "false")]),
        common("8", &[("FullRacks", "true"), ("WordMaps", "false"), ("RackTables", "false")]),
        common("1", &[("WordMaps", "false"), ("RackTables", "false"), ("FullRacks", "true")]),
        common("16", &[("RackTables", "false"), ("WordMaps", "read"), ("FullRacks", "true"), ("WordMapMaxMB", "2048"), ("WordMapBudgetMB", "4096")]),
    ] {
        let lines: Vec<&str> = script.iter().map(String::as_str).collect();
        let out = siu(&lines);
        assert!(!out.contains("info string error"), "{out}");
        assert!(out.contains("option name FullRacks type check default true"), "{out}");
        assert!(out.contains("readyok"), "{out}");
    }
}

#[test]
#[ignore = "needs CRAB_TEST_DATA"]
fn a_position_without_a_lexicon_uses_the_session_lexicon() {
    let _serial = serial();
    // Review item 9: a missing `-lex` never inherits the last position's.
    let Some(dir) = data_dir() else { return };
    let mut e = Engine::new(&opts(&dir));
    assert!(e.data().is_err(), "nothing is loaded before a position");
    e.set_cgp(T7).unwrap();
    assert!(e.set_cgp(&T7.replace("-lex NWL23", "-lex NOSUCHLEX")).is_err());
    // A failed parse changed nothing.
    assert_eq!(e.data().unwrap().lexicon, "NWL23");
    assert_eq!(e.position().unwrap().cgp(), Position::from_cgp(T7, &e.data().unwrap().kwg).unwrap().cgp());
    e.set_cgp(&T7.replace(" -lex NWL23", "")).unwrap();
    assert_eq!(e.data().unwrap().lexicon, "NWL23");
}

#[test]
#[ignore = "needs CRAB_TEST_DATA"]
fn gcg_replays_withdrawals_scores_and_counts() {
    let _serial = serial();
    // Review item 10.
    let Some(dir) = data_dir() else { return };
    let data = Data::find(Some(&dir), "NWL23").unwrap();
    let kwg = &data.kwg;
    assert_eq!(position::gcg_lexicon("#lexicon NWL2023\n").as_deref(), Some("NWL23"));
    assert_eq!(position::gcg_lexicon("#lexicon CSW2024\n").as_deref(), Some("CSW24"));
    assert_eq!(position::gcg_lexicon("#lexicon CSW24\n").as_deref(), Some("CSW24"));
    let head = "#player1 a Ann\n#player2 b Bob\n";
    // A pass, then a phony withdrawn: two scoreless turns.
    let game = position::load_gcg(&format!("{head}>a: AEINRST - +0 0\n>b: DEIRSTZ 8H DZE +26 26\n>b: DEIRSTZ -- -26 0\n"), kwg).unwrap();
    let end = &game.last().unwrap().before;
    assert_eq!(end.scoreless, 2);
    assert_eq!(end.scores, [0, 0]);
    assert!(end.board.iter().all(Option::is_none));
    // A legal play recorded with the wrong score is refused.
    let opening = Position::from_cgp(EMPTY, kwg).unwrap();
    let (action, points) = opening.find_siu("8D.RETAINS", kwg).unwrap();
    let ok = format!("{head}>a: AEINRST 8D RETAINS +{points} {points}\n");
    assert!(position::load_gcg(&ok, kwg).is_ok());
    let wrong = format!("{head}>a: AEINRST 8D RETAINS +{} {}\n", points + 10, points + 10);
    assert!(format!("{:#}", position::load_gcg(&wrong, kwg).unwrap_err()).contains("recorded"));
    let _ = action;
    // A count-only exchange invents no tiles.
    let game = position::load_gcg(&format!("{head}>a: AEINRST -7 +0 0\n"), kwg).unwrap();
    assert!(game[0].played.is_none());
    assert!(matches!(game.last().unwrap().before.last, Some((crab_core::referee::PublicMove::Exchange(7), 0))));
    // End-of-game rack points count toward the final totals.
    assert!(position::load_gcg(&format!("{head}>a: AEINRST 8D RETAINS +{points} {points}\n>a: (AB) +4 {}\n", points + 4), kwg).is_ok());
    assert!(position::load_gcg(&format!("{head}>a: AEINRST 8D RETAINS +{points} {points}\n>a: (AB) +4 {}\n", points + 5), kwg).is_err());
}

#[test]
#[ignore = "needs CRAB_TEST_DATA"]
fn last_move_grammar_is_checked() {
    let _serial = serial();
    // Review item 11.
    let Some(dir) = data_dir() else { return };
    let data = Data::find(Some(&dir), "NWL23").unwrap();
    let with = |lm: &str| Position::from_cgp(&format!("15/15/15/15/15/15/15/6SCATTER2/15/15/15/15/15/15/15 AEINRST/ 0/20 0 -lex NWL23 -lm {lm}"), &data.kwg);
    let dropped = |p: Result<Position>| p.is_ok_and(|p| p.last.is_none() && p.ignored == ["lm"]);
    assert!(with("8G.S(CAT)TER 10").is_ok_and(|p| p.last.is_some() && p.ignored.is_empty()));
    assert!(dropped(with("8G.S(COT)TER")), "through letters must match the board");
    assert!(dropped(with("8G.S(CAT)TER 99")), "the score must agree");
    assert!(with("8G.SCATTER").is_ok_and(|p| matches!(&p.last, Some((crab_core::referee::PublicMove::Place(t), _)) if t.len() == 7)));
    // Unmarked through tiles (older records): the score says which were placed.
    assert!(with("8G.SCATTER 10").is_ok_and(|p| matches!(&p.last, Some((crab_core::referee::PublicMove::Place(t), 10)) if t.len() == 4)));
    // Macondo's `lm H7.bIT 2;`, the I already on the board in HI. Placing
    // only the b, or the b and the T, both score 2 and leave a legal board;
    // the reading that places the most tiles is taken.
    let macondo = Position::from_cgp("15/15/15/15/15/15/7b7/6HI7/7T7/15/15/15/15/15/15 AEINRST/ 0/2 0 -lex NWL23 -lm H7.bIT 2;", &data.kwg).unwrap();
    assert!(matches!(&macondo.last, Some((crab_core::referee::PublicMove::Place(t), 2)) if t.len() == 2), "{:?}", macondo.last);
    assert!(with("phony.H1.ZAX 0").is_ok());
    // Macondo's GUI after a play challenged off, through tiles marked.
    let gui = Position::from_cgp("15/15/15/4AX9/15/15/15/15/15/15/15/15/15/15/15 AEINRST/ 0/20 0 -lex NWL23 -lm phony.4B.TIL(AX) 0", &data.kwg);
    assert!(gui.is_ok_and(|p| matches!(p.last, Some((crab_core::referee::PublicMove::Pass, 0)))));
    assert!(dropped(with("phony.8G.SCATTER")), "a phony's squares are free");
    assert!(dropped(with("ex.8")));
    // SIU's rack, challenge-points and lost-turn fields.
    let pos = Position::from_cgp(EMPTY, &data.kwg).unwrap();
    let after = pos.apply_siu("8D.RETAINS.AEINRST.5", &data.kwg).unwrap();
    let (_, points) = pos.find_siu("8D.RETAINS", &data.kwg).unwrap();
    assert_eq!(after.scores[1], points + 5);
    let lost = pos.apply_siu("8D.RETAINS.AEINRST.0.1", &data.kwg).unwrap();
    assert_eq!(lost.scores[0], points, "the same player moves again");
    assert!(pos.apply_siu("8D.RETAINS.ABCDEFG", &data.kwg).is_err());
}

#[test]
#[ignore = "needs CRAB_TEST_DATA and CRAB_TEST_CSW"]
fn a_session_loads_only_the_lexicon_its_positions_name() {
    let _serial = serial();
    // A CSW24-only data folder, and no setoption Lexicon.
    let Ok(csw) = std::env::var("CRAB_TEST_CSW") else { return };
    let (tx, rx) = mpsc::channel::<String>();
    let buf = Buffer::default();
    let out: Sink = Arc::new(Mutex::new(Box::new(buf.clone())));
    let o = opts(&csw);
    let h = std::thread::spawn(move || siu::serve(Box::new(rx.into_iter()), &o, out).unwrap());
    for l in ["siu", "go gen", "position cgp 15/15/15/15/15/15/15/15/15/15/15/15/15/15/15 AEINRST/ 0/0 0 -lex CSW24", "go gen top 2"] {
        tx.send(l.into()).unwrap();
    }
    drop(tx);
    h.join().unwrap();
    let text = buf.text();
    assert!(text.contains("info string error no-position"), "{text}");
    assert!(!text.contains("data-not-found"), "{text}");
    assert_eq!(count(&text, "bestmove"), 1, "{text}");
}

#[test]
#[ignore = "needs CRAB_TEST_DATA"]
fn gcg_turns_and_encodings_are_checked() {
    let _serial = serial();
    let Some(dir) = data_dir() else { return };
    let mut e = Engine::new(&opts(&dir));
    let game = "#character-encoding UTF-8\n#player1 a Ann\n#player2 b Bob\n>a: AEINRST - +0 0\n>b: AEINRST - +0 0\n";
    e.load_gcg_text(game, None).unwrap();
    assert!(e.goto(2).is_ok(), "turns + 1 is the position after the last move");
    assert!(format!("{:#}", e.goto(3).unwrap_err()).starts_with("bad-position"));
    let latin = game.replace("UTF-8", "ISO-8859-1");
    assert!(format!("{:#}", e.load_gcg_text(&latin, None).unwrap_err()).starts_with("bad-position"));
    // No #lexicon: the session's.
    assert_eq!(e.data().unwrap().lexicon, "NWL23");
}

#[test]
#[ignore = "needs CRAB_TEST_DATA"]
fn a_stopped_turn_never_blocks_the_reader() {
    let _serial = serial();
    // A stopped turn's search still holds its player; the next
    // play waits for it in the background, and isready answers at once.
    let Some(dir) = data_dir() else { return };
    let (tx, rx) = mpsc::channel::<String>();
    let buf = Buffer::default();
    let out: Sink = Arc::new(Mutex::new(Box::new(buf.clone())));
    let o = opts(&dir);
    let h = std::thread::spawn(move || json::serve(Box::new(rx.into_iter()), &o, out).unwrap());
    let wait = |n: usize, what: &str| {
        let start = Instant::now();
        while buf.text().matches(what).count() < n {
            assert!(start.elapsed() < Duration::from_secs(60), "{}", buf.text());
            std::thread::sleep(Duration::from_millis(1));
        }
        start.elapsed()
    };
    tx.send(format!(r#"{{"cmd":"position","cgp":"{T7}"}}"#)).unwrap();
    wait(1, r#""type":"position""#);
    tx.send(r#"{"cmd":"play","movetime":5000}"#.into()).unwrap();
    std::thread::sleep(Duration::from_millis(200));
    tx.send(r#"{"cmd":"stop"}"#.into()).unwrap();
    wait(1, r#""type":"turn""#);
    tx.send(r#"{"cmd":"play","movetime":20}"#.into()).unwrap();
    let sent = Instant::now();
    tx.send(r#"{"cmd":"isready"}"#.into()).unwrap();
    wait(1, "readyok");
    assert!(sent.elapsed() < Duration::from_millis(100), "isready took {:?}", sent.elapsed());
    // The next turn does not wait for the stopped search past its own
    // 20 ms: it answers with its fallback.
    wait(2, r#""type":"turn""#);
    assert!(sent.elapsed() < Duration::from_millis(500), "the next turn took {:?}", sent.elapsed());
    drop(tx);
    h.join().unwrap();
}

#[test]
#[ignore = "needs CRAB_TEST_DATA"]
fn a_timed_endgame_claims_only_what_it_proved() {
    let _serial = serial();
    // A line of the final list: the move, the change in spread, whether a
    // search valued it (else the spread is its static fallback), whether the
    // win, the spread and all of it are called solved, the ranking, and
    // whether the search is said to have ended with everything solved.
    struct Said { action: String, spread: i64, valued: bool, won: bool, solved: bool, exact: bool, ranked: bool, ended: bool }
    let said = |out: &str| -> Vec<Said> {
        out.lines().filter(|l| l.starts_with("info endgame rank")).map(|l| {
            let words: Vec<&str> = l.split(" line ").next().unwrap().split(' ').skip(2).collect();
            let get = |key: &str| words.chunks(2).find(|w| w[0] == key).map(|w| w[1]);
            let number = |key: &str| get(key).unwrap().parse().unwrap();
            Said {
                action: get("move").unwrap().into(), spread: number("spread"), valued: number("depth") > 0, exact: get("exact") == Some("1"),
                won: get("x-crab-winexact") == Some("1"), solved: get("x-crab-spreadexact") == Some("1"), ranked: get("x-crab-ranking") == Some("proved"),
                ended: get("x-crab-stop") == Some("exact"),
            }
        }).collect()
    };
    // Every one of the 798 moves solved: the search ends by itself.
    let full = siu(&[&format!("position cgp {T23}"), "go endgame top 1000 movetime 600000"]);
    let truth: std::collections::HashMap<String, i64> = said(&full).into_iter().map(|l| {
        assert!(l.exact && l.solved && l.won && l.ranked && l.ended, "{} is not solved", l.action);
        (l.action, l.spread)
    }).collect();
    assert_eq!(truth.len(), 798);
    let most = *truth.values().max().unwrap();
    // The spread before the move.
    let now = 327 - 362;
    let mut early = false;
    // Cut off, whatever it says is proved is so, and the rest is not marked.
    for ms in [100, 400, 1500] {
        let out = siu(&[&format!("position cgp {T23}"), "isready", &format!("go endgame top 1000 movetime {ms} x-crab-interval 50")]);
        let lines = said(&out);
        // Before a move has a value there is no list; then all are in it.
        let Some(first) = lines.first() else {
            assert!(![" exact 1", "x-crab-winexact", "x-crab-spreadexact", "x-crab-ranking proved"].iter().any(|k| out.contains(k)), "{out}");
            eprintln!("{ms} ms: nothing valued");
            continue;
        };
        for l in &lines {
            let right = truth[&l.action];
            assert!(l.exact == l.solved && (l.won || !l.solved), "{} after {ms} ms: win {}, spread {}, both {}", l.action, l.won, l.solved, l.exact);
            assert!(!l.solved || l.spread == right, "{} after {ms} ms: {} for {right}", l.action, l.spread);
            assert!(!l.won || (now + l.spread).signum() == (now + right).signum(), "{} after {ms} ms: a win proved wrong", l.action);
            assert!(l.valued || !l.won, "{} after {ms} ms: a win proved of a move without a value", l.action);
            // All lines say the same of the ranking and of the end.
            assert_eq!((l.ranked, l.ended), (first.ranked, first.ended));
            // Behind the move proved the best no search's value is higher.
            assert!(!l.ranked || !l.valued || l.spread <= first.spread, "{} after {ms} ms: {} above the best's {}", l.action, l.spread, first.spread);
        }
        assert_eq!(lines.len(), 798);
        let open = lines.iter().filter(|l| !l.exact).count();
        assert_eq!(first.ended, open == 0, "after {ms} ms: {open} moves open");
        early |= first.ranked && open > 0;
        // The best move is proved with its margin, and is the best.
        assert!(!first.ranked || first.solved && truth[&first.action] == most, "after {ms} ms: {} for the best", first.action);
        eprintln!("{ms} ms: {} of 798 valued, {} solved, {} won or lost for certain, best proved {}", lines.iter().filter(|l| l.valued).count(), lines.iter().filter(|l| l.solved).count(), lines.iter().filter(|l| l.won).count(), first.ranked);
    }
    // The clock decides whether a run is cut between the two, so it is told
    // and not asked for.
    eprintln!("{}", if early { "SHOWN: the best move proved with other moves open" } else { "NOT SHOWN: no run was cut with the best move proved and other moves open" });
    let out = siu(&[&format!("position cgp {T23}"), "go endgame top 200 movetime 1500 x-crab-interval 50"]);
    assert_eq!(said(&out).len(), 200, "{out}");
    // Progress comes on the interval even while a round runs long.
    let progress = out.lines().filter(|l| l.starts_with("info progress")).count();
    assert!(progress >= 15, "{progress} progress lines in 1.5 s at 50 ms:\n{out}");
    // Sim-only parameters on an endgame are named, never applied.
    let out = siu(&[&format!("position cgp {T23}"), "go endgame candidates 1 top 2 movetime 3000", "go endgame cap 5 movetime 50"]);
    assert!(out.contains("info string ignored candidates") && out.contains("info string ignored cap"), "{out}");
    assert_eq!(out.lines().filter(|l| l.starts_with("info endgame rank")).count(), 2, "{out}");
}

#[test]
fn exit_codes_and_strict_flags() {
    let _serial = serial();
    assert_eq!(exit_code(&anyhow!("usage unknown flag --x")), 2);
    assert_eq!(exit_code(&anyhow!("data-not-found NWL23: ...")), 3);
    assert_eq!(exit_code(&anyhow!("x-crab-data-invalid a.kwg")), 3);
    assert_eq!(exit_code(&anyhow!("x-crab-weights-unavailable no network")), 4);
    assert_eq!(exit_code(&anyhow!("something broke")), 1);
    let args = |s: &str| s.split_whitespace().map(str::to_string).collect::<Vec<_>>();
    assert!(options(&args("--bogus 1"), false).is_err());
    assert!(options(&args("--threads 0"), false).is_err());
    assert!(options(&args("--threads"), false).is_err());
    assert!(options(&args("--rack-model nonsense"), false).is_err());
    // The default rack model is bayesian (live SNIS at temperature 3);
    // uniform stays available.
    assert_eq!(options(&[], false).unwrap().rack_model, RackBelief::BayesianSnis(3.));
    assert_eq!(options(&args("--rack-model uniform"), false).unwrap().rack_model, RackBelief::Uniform);
    assert_eq!(options(&args("--cgp X"), true).unwrap().rest, ["--cgp", "X"]);
    // CRAB_SPATIAL_LEAF_MODEL is checked at startup, exit 4.
    let missing = std::env::temp_dir().join("crab-test-no-such-weights.bin");
    let e = named_weights(Some(missing.clone().into_os_string())).unwrap_err();
    assert_eq!(exit_code(&e), 4);
    assert!(format!("{e:#}").starts_with("x-crab-weights-unavailable CRAB_SPATIAL_LEAF_MODEL"), "{e:#}");
    assert!(named_weights(None).is_ok() && named_weights(Some("".into())).is_ok());
    let here = std::env::current_exe().unwrap();
    assert!(named_weights(Some(here.into_os_string())).is_ok());
}

#[test]
fn data_on_the_command_line_comes_first() {
    let _serial = serial();
    // Review item 12: --data outranks every other source, CRAB_KWG and
    // CRAB_KLV included, and a broken pair there is an error, not skipped.
    let dir = std::env::temp_dir().join(format!("crab-data-test-{}", std::process::id()));
    std::fs::create_dir_all(dir.join("lexica/gaddag")).unwrap();
    std::fs::write(dir.join("lexica/gaddag/ZZTEST.kwg"), b"not a kwg").unwrap();
    std::fs::write(dir.join("lexica/ZZTEST.klv2"), b"not a klv").unwrap();
    let roots = data_roots(dir.to_str());
    assert_eq!(roots[0].1, "--data");
    let err = Data::find(dir.to_str(), "ZZTEST").err().unwrap();
    assert!(format!("{err:#}").starts_with("x-crab-data-invalid"), "{err:#}");
    assert_eq!(exit_code(&err), 3);
    let missing = Data::find(dir.to_str(), "ZZNONE").err().unwrap();
    assert!(format!("{missing:#}").starts_with("data-not-found"));
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn siu_errors_are_one_coded_line() {
    let _serial = serial();
    assert_eq!(siu::coded("bad-move 8D.X"), "bad-move 8D.X");
    assert_eq!(siu::coded("x-crab-turn-failed boom"), "x-crab-turn-failed boom");
    assert_eq!(siu::coded("boom"), "x-crab-internal boom");
}

/// A tiny deterministic generator for the fuzzer.
struct Lcg(u64);

impl Lcg {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        self.0 >> 33
    }
    fn pick<'a>(&mut self, xs: &[&'a str]) -> &'a str {
        xs[self.next() as usize % xs.len()]
    }
}

fn fuzz_line(g: &mut Lcg) -> String {
    let words = [
        "go", "gen", "sim", "endgame", "auto", "peg", "infer", "movetime", "1", "0", "50", "iterations", "2", "top", "3", "depth",
        "candidates", "99", "seed", "threads", "300", "stopcondition", "95", "120", "only", "also", "pass", "8D.RETAINS",
        "ex.ABC", "ex.8", "ex.?", "phony.H8.ZZ", "rack.ABCDEFGH", "rack.AEINRST", "rack.", "H8.Q", "8G.S(CAT)TER", "(", ")",
        "useinference", "firstwin", "x-crab-interval", "-1", "18446744073709551616", "moves", "earlier",
    ];
    let cgps = [T7, T23, EMPTY, "15/15/15/15/15/15/15/15/15/15/15/15/15/15/15 ADETTT?/ABCDEFGH 0/0 0",
        "garbage", "15/15/15 A/ 0/0 0", "15/15/15/15/15/15/15/15/15/15/15/15/15/15/15 AEINRST/ 0/0 9 -lm ex.8 0",
        "15/15/15/15/15/15/15/6SCATTER2/15/15/15/15/15/15/15 AEINRST/ 0/20 0 -lm 8G.S(COT)TER 10"];
    match g.next() % 10 {
        0..=2 => format!("position cgp {}{}", g.pick(&cgps), if g.next() % 2 == 0 { format!(" moves {} {}", g.pick(&words), g.pick(&words)) } else { String::new() }),
        3..=6 => {
            let n = g.next() % 6;
            let mut l = String::from("go");
            for _ in 0..n {
                l.push(' ');
                l.push_str(g.pick(&words));
            }
            // Keep each search short.
            l + " movetime 30"
        }
        7 => g.pick(&["stop", "isready", "siu", "x-crab-cgp", "x-crab-gen", "result win", "bogus", "", "setoption name Threads value 0",
            "setoption name FullRacks value maybe", "setoption name X-Crab-RackModel value racknet", "siunewgame"]).to_string(),
        8 => format!("setoption name {} value {}", g.pick(&["Lexicon", "X-Crab-Engine", "LetterDistribution", "Nope", "WordMaps"]), g.pick(&words)),
        _ => "stop".into(),
    }
}

#[test]
#[ignore = "needs CRAB_TEST_DATA"]
fn fuzzed_siu_input_never_panics_and_every_started_go_answers_once() {
    let _serial = serial();
    let Some(_) = data_dir() else { return };
    for seed in 1..=8u64 {
        let mut g = Lcg(seed);
        let mut lines: Vec<String> = (0..120).map(|_| fuzz_line(&mut g)).collect();
        lines.push("stop".into());
        let refs: Vec<&str> = lines.iter().map(String::as_str).collect();
        let out = siu_piped(&refs);
        assert!(!out.contains("x-crab-internal"), "seed {seed}:\n{out}");
        // Or two: another player answered than the one that searched at first.
        assert!(count(&out, "info string provenance") >= count(&out, "bestmove"), "seed {seed}:\n{out}");
    }
}

#[test]
#[ignore = "needs CRAB_TEST_DATA"]
fn ndjson_v1_envelope_codes_and_fuzz() {
    let _serial = serial();
    let Some(dir) = data_dir() else { return };
    let run = |lines: &[String]| {
        let buf = Buffer::default();
        let out: Sink = Arc::new(Mutex::new(Box::new(buf.clone())));
        json::serve(Box::new(lines.to_vec().into_iter()), &opts(&dir), out).unwrap();
        buf.text().lines().map(|l| serde_json::from_str::<serde_json::Value>(l).unwrap()).collect::<Vec<_>>()
    };
    // Errors first: once the go runs, other commands get busy.
    let msgs = run(&[
        r#"{"cmd":"isready","id":7}"#.into(),
        r#"{"cmd":"position","cgp":"CGP"}"#.replace("CGP", T7),
        r#"{"cmd":"go","infinite":true,"movetime":5}"#.into(),
        r#"{"cmd":"go","bogus":1}"#.into(),
        r#"{"cmd":"isready","protocol_version":2}"#.into(),
        "not json".into(),
        r#"{"cmd":"set","threads":0}"#.into(),
        r#"{"cmd":"frob"}"#.into(),
        r#"{"cmd":"go","iterations":16,"id":"a"}"#.into(),
    ]);
    assert!(msgs.iter().all(|m| m["protocol_version"] == 1), "{msgs:?}");
    assert_eq!(msgs[0]["type"], "hello");
    assert_eq!(msgs[1]["id"], 7);
    let best: Vec<_> = msgs.iter().filter(|m| m["type"] == "bestmove").collect();
    assert_eq!(best.len(), 1);
    assert_eq!(best[0]["id"], "a");
    assert_eq!(best[0]["stop"], "iterations");
    assert!(best[0]["lines"][0]["pv"].is_array());
    let codes: Vec<_> = msgs.iter().filter(|m| m["type"] == "error").map(|m| m["code"].as_str().unwrap().to_string()).collect();
    assert_eq!(codes, ["bad-request", "bad-request", "unsupported-protocol-version", "bad-json", "bad-option", "unknown-command"]);
    // Fuzz: random objects never panic and every started go answers once.
    let mut g = Lcg(99);
    let keys = ["cmd", "movetime", "iterations", "top", "only", "also", "seed", "cgp", "turn", "threads", "infinite", "id", "stopcondition"];
    let vals = [r#""go""#, r#""gen""#, r#""position""#, r#""play""#, r#""stop""#, "1", "-3", "70.5", "true", "null", r#"["pass"]"#, r#"[]"#,
        r#""8D.RETAINS""#, &format!("{T7:?}"), &format!("{EMPTY:?}"), r#""x""#];
    let mut lines = Vec::new();
    for _ in 0..150 {
        let n = 1 + g.next() % 4;
        let mut o = String::from("{");
        for i in 0..n {
            if i > 0 { o.push(','); }
            o += &format!("\"{}\":{}", g.pick(&keys), g.pick(&vals));
        }
        o.push('}');
        lines.push(o);
        if g.next() % 3 == 0 { lines.push(r#"{"cmd":"stop"}"#.into()); }
    }
    lines.push(r#"{"cmd":"stop"}"#.into());
    let msgs = run(&lines);
    assert!(msgs.iter().all(|m| m["code"] != "internal"), "{msgs:?}");
    for m in &msgs {
        for l in m["lines"].as_array().into_iter().flatten() {
            // The classical analyser measures every one of them.
            for k in ["win", "win_se", "gap_se", "spread_gain", "final_spread", "spread_se", "static_equity"] {
                assert!(l[k].is_number(), "{m}");
            }
        }
    }
}

// ---- Positions, options and the JSON protocol. ----

const T22: &str = "5PLEWS4C/9CHINTZ/9R4A/9I1G2R/9M1E3/7MOP1O3/6FEU1GI3/5TATTlED3/6Q2AR1A2/2V2YIN1XU1UH1/F1INJERA2NORIA/A1TOONS3DEETS/D1A1E7I1K/GULLY9O/E13I BBEEIOW/DELNORS 344/327 0 -lex NWL23";

/// An NDJSON session over `lines`, all at once, as parsed messages.
fn ndjson(o: &Options, lines: &[&str]) -> Vec<serde_json::Value> {
    let buf = Buffer::default();
    let out: Sink = Arc::new(Mutex::new(Box::new(buf.clone())));
    let input: Vec<String> = lines.iter().map(|s| s.to_string()).collect();
    json::serve(Box::new(input.into_iter()), o, out).unwrap();
    buf.text().lines().map(|l| serde_json::from_str::<serde_json::Value>(l).unwrap()).collect()
}

fn of_type<'a>(msgs: &'a [serde_json::Value], t: &str) -> Vec<&'a serde_json::Value> {
    msgs.iter().filter(|m| m["type"] == t).collect()
}

#[test]
#[ignore = "needs CRAB_TEST_DATA"]
fn one_player_per_lexicon_whatever_the_threads() {
    let _serial = serial();
    // A new thread count rebuilds the player, never adds one; requests made
    // while a build runs are coalesced to the newest (fourth check 5-6).
    let Some(dir) = data_dir() else { return };
    let mut e = Engine::new(&opts(&dir));
    e.set_cgp(T7).unwrap();
    for t in [1, 2, 3, 2] {
        e.champion(t).unwrap();
    }
    assert_eq!(e.builder.finished(), Some(e.key(2).unwrap()));
    let before = e.builder.started();
    for t in 3..=8 {
        e.builder.request(&e.key(t).unwrap());
    }
    assert!(e.builder.wait(&e.key(8).unwrap(), None, None, false).unwrap().is_ok());
    assert!(e.builder.started() - before <= 2, "{} builds", e.builder.started() - before);
    assert_eq!(e.builder.finished(), Some(e.key(8).unwrap()));
    // Fifth check B: a request for the built player clears the queue, so a
    // build asked for before it never runs.
    let before = e.builder.started();
    e.builder.request(&e.key(3).unwrap());
    e.builder.request(&e.key(4).unwrap());
    e.builder.request(&e.key(8).unwrap());
    let _ = e.builder.wait(&e.key(3).unwrap(), None, None, false);
    std::thread::sleep(Duration::from_millis(200));
    assert!(e.builder.started() - before <= 1, "{} builds", e.builder.started() - before);
    assert_eq!(e.builder.finished(), Some(e.key(8).unwrap()));
}

#[test]
fn a_cold_turn_answers_on_time_and_says_what_loading_took() {
    let _serial = serial();
    // Time counts from the command. A build that outlasts the turn is
    // answered at its deadline with what the analyser found meanwhile, and one
    // that leaves time to search is searched; both turns say what loading took.
    let tiny = Tiny::new();
    let o = Options { lexicon: "TINY".into(), rack_model: RackBelief::Uniform, ..opts(tiny.data()) };
    let mut e = Engine::new(&o);
    e.set_cgp("15/15/15/15/15/15/15/15/15/15/15/15/15/15/15 ACSTVVW/ 0/0 0 -lex TINY").unwrap();
    let hold = Hold::builds();
    let mut play = |ms: u64| {
        let arrived = Instant::now();
        e.play(super::TurnRequest { time: super::clock::Stated::per_move(ms), default_ms: 0, arrived, seed: 1, threads: None, rack_model: None, conditional: false }).unwrap()
    };
    let cold = play(1_000);
    assert!(!cold.fallback && cold.player.0 == super::ANALYSER && cold.trace.contains("still loading"), "{}", cold.trace);
    assert_eq!(cold.clock.stop, "loading");
    assert!(cold.clock.elapsed < Duration::from_millis(1_300) && cold.clock.loading >= Duration::from_millis(900), "{:?}", cold.clock);
    let release = std::thread::spawn(move || {
        std::thread::sleep(Duration::from_millis(600));
        drop(hold);
    });
    let warm = play(3_000);
    release.join().unwrap();
    assert!(!warm.fallback && warm.player.0 == CHAMPION, "{}", warm.trace);
    assert!(warm.clock.loading >= Duration::from_millis(550) && warm.clock.loading < Duration::from_millis(3_000), "{:?}", warm.clock);
}

/// The GPU engine that nobody named loads behind crab-deep-v2, which `isready`
/// waits for and which searches the turns until then; from the first turn
/// after it is loaded the GPU engine plays. One that is named is waited for.
#[test]
fn the_gpu_engine_by_default_loads_while_crab_deep_v2_plays() {
    let _serial = serial();
    super::FORCE_HYBRID.store(true, Ordering::Relaxed);
    let tiny = Tiny::new();
    let auto = Options { lexicon: "TINY".into(), rack_model: RackBelief::Uniform, player: BEST.into(), ..opts(tiny.data()) };
    let ready = |e: &mut Engine| {
        let asked = Instant::now();
        assert!(e.warm().is_none());
        asked.elapsed()
    };
    let turn = |e: &mut Engine| {
        let time = super::clock::Stated::per_move(500);
        let played = e.play(super::TurnRequest { time, default_ms: 0, arrived: Instant::now(), seed: 1, threads: None, rack_model: None, conditional: false }).unwrap();
        assert!(!played.fallback, "{}", played.trace);
        played.player
    };
    let cpu = |tag: &str| (CHAMPION.to_string(), tag.to_string());
    let gpu = (HYBRID.to_string(), String::new());
    let mut e = Engine::new(&auto);
    e.set_cgp(&tiny_cgp(83)).unwrap();
    let hold = Hold::builds();
    // It would never end if it waited for the one that is held.
    ready(&mut e);
    assert_eq!([turn(&mut e), turn(&mut e)], [cpu(super::LOADING), cpu(super::LOADING)]);
    // The CPU engine by name is there already, and takes back its name.
    e.player = CHAMPION.into();
    ready(&mut e);
    assert_eq!(turn(&mut e), cpu(""));
    e.player = BEST.into();
    drop(hold);
    assert!(e.warm_all().is_none());
    assert_eq!([turn(&mut e), turn(&mut e)], [gpu.clone(), gpu.clone()]);
    assert!(e.builder.shared.0.lock().unwrap().first.is_none(), "one player is kept");

    let mut e = Engine::new(&Options { player: HYBRID.into(), ..auto });
    e.set_cgp(&tiny_cgp(83)).unwrap();
    let hold = Hold::builds();
    let release = std::thread::spawn(move || {
        std::thread::sleep(Duration::from_millis(600));
        drop(hold);
    });
    assert!(ready(&mut e) >= Duration::from_millis(550));
    release.join().unwrap();
    assert_eq!(turn(&mut e), gpu);
}

/// `isready` waits for the GPU engine only where it was named. Chosen by Crab
/// it takes over later or never, every answer says who worked it out, and one
/// says that the engine has changed, or that it will not.
#[test]
fn a_session_says_which_engine_answers_and_when_it_changes() {
    let _serial = serial();
    super::FORCE_HYBRID.store(true, Ordering::Relaxed);
    let tiny = Tiny::new();
    let auto = Options { lexicon: "TINY".into(), rack_model: RackBelief::Uniform, player: BEST.into(), ..opts(tiny.data()) };
    let position = format!("position cgp {}", tiny_cgp(83));
    let go = "go auto movetime 500";
    // By name: no readyok while it loads.
    {
        let live = Live::on(auto.clone());
        let hold = Hold::builds();
        live.send(&format!("setoption name X-Crab-Engine value {HYBRID}"));
        live.send(&position);
        live.send("isready");
        std::thread::sleep(Duration::from_millis(700));
        assert!(!live.buf.text().contains("readyok"), "{}", live.buf.text());
        drop(hold);
        live.wait_for("readyok", 1, Duration::from_secs(60));
        let text = answer(&live, 83, go);
        assert!(text.contains(&format!("x-crab-player={HYBRID}")) && !live.buf.text().contains(super::GPU_READY), "{text}");
    }
    for (loads, mark, then) in [(true, super::GPU_READY, HYBRID.to_string()), (false, super::GPU_NOT_LOADED, format!("{CHAMPION} x-crab-fallback=weights-unavailable"))] {
        super::FAIL_LOAD.store(!loads, Ordering::Relaxed);
        let live = Live::on(auto.clone());
        let hold = Hold::builds();
        // `answer` sends isready, which would never come if it waited.
        let first = answer(&live, 83, go);
        assert!(first.contains(&format!("x-crab-player={CHAMPION}{}", super::LOADING)) && !first.contains("x-crab-gpu-"), "{first}");
        drop(hold);
        let since = Instant::now();
        let changed = loop {
            let text = answer(&live, 83, go);
            if !text.contains(super::LOADING) {
                break text;
            }
            assert!(!text.contains("x-crab-gpu-r") && !text.contains("x-crab-gpu-n") && since.elapsed() < Duration::from_secs(60), "{text}");
        };
        assert!(changed.contains(&format!("x-crab-player={then}")), "{changed}");
        assert_eq!(count(&changed, &format!("info string {}", super::load_notice(mark))), 1, "{changed}");
        let next = answer(&live, 83, go);
        assert!(next.contains(&format!("x-crab-player={then}")) && !next.contains(mark), "said twice:\n{next}");
    }
    // JSON says the same in `engine` and `notice`.
    for (loads, mark, then) in [(true, super::GPU_READY, HYBRID), (false, super::GPU_NOT_LOADED, CHAMPION)] {
        super::FAIL_LOAD.store(!loads, Ordering::Relaxed);
        let mut e = Engine::new(&auto);
        let hold = Hold::builds();
        e.set_cgp(&tiny_cgp(83)).unwrap();
        assert!(e.warm().is_none());
        let turn = |e: &mut Engine| {
            let time = super::clock::Stated::per_move(500);
            let played = e.play(super::TurnRequest { time, default_ms: 0, arrived: Instant::now(), seed: 1, threads: None, rack_model: None, conditional: false }).unwrap();
            json::turn_answer(&played, e.position().unwrap())
        };
        let first = turn(&mut e);
        assert!(first["engine"] == CHAMPION && !first["notice"].to_string().contains("x-crab-gpu-"), "{first}");
        drop(hold);
        assert!(e.warm_all().is_none());
        let (second, third) = (turn(&mut e), turn(&mut e));
        assert!(second["engine"] == then && second["notice"].to_string().contains(&super::load_notice(mark)), "{second}");
        assert!(third["engine"] == then && !third["notice"].to_string().contains(mark), "{third}");
    }
}

/// `crab json` without an engine is crab-deep-v2 on every computer, as version
/// 1 promises. `best` is asked for by name, and `settings` says which it is.
#[test]
fn json_promises_crab_deep_v2_and_settings_say_what_best_is() {
    let _serial = serial();
    let tiny = Tiny::new();
    let flags = |f: &[&str]| {
        let read = options(&f.iter().map(|s| s.to_string()).collect::<Vec<_>>(), false).unwrap();
        Options { player: read.player, named: read.named, lexicon: "TINY".into(), rack_model: RackBelief::Uniform, ..opts(tiny.data()) }
    };
    let position = format!(r#"{{"cmd":"position","cgp":"{}"}}"#, tiny_cgp(83));
    let play = [position.as_str(), r#"{"cmd":"isready"}"#, r#"{"cmd":"play","movetime":300}"#];
    // With a card, and without one (a build with the net may find a real one).
    for card in [true, false] {
        if !card && cfg!(feature = "spatial") {
            continue;
        }
        super::FORCE_HYBRID.store(card, Ordering::Relaxed);
        let best = if card { HYBRID } else { CHAMPION };
        let msgs = ndjson(&flags(&[]), &play);
        let turn = of_type(&msgs, "turn")[0];
        assert!(turn["engine"] == CHAMPION && !turn["trace"].as_str().unwrap().contains(super::LOADING.trim()), "{turn}");
        let msgs = ndjson(&flags(&[]), &[r#"{"cmd":"set"}"#, r#"{"cmd":"set","engine":"best"}"#]);
        let settings: Vec<_> = of_type(&msgs, "settings").iter().map(|s| s["engine"].as_str().unwrap()).collect();
        assert_eq!(settings, [CHAMPION, best]);
        // By flag, and by its name.
        for (engine, want) in [("best", best), ("v2", CHAMPION), ("hybrid", HYBRID)] {
            let msgs = ndjson(&flags(&["--engine", engine]), &[r#"{"cmd":"set"}"#]);
            assert_eq!(of_type(&msgs, "settings")[0]["engine"], want, "{engine}");
        }
        // The one that then loads is the one `settings` named.
        let mut e = Engine::new(&flags(&["--engine", "best"]));
        e.set_cgp(&tiny_cgp(83)).unwrap();
        assert!(e.warm_all().is_none());
        assert!(e.ready().unwrap().starts_with(&format!("{best},")), "{:?}", e.ready());
    }
}

/// `best` is crab-deep-v2 for a word list that the net was never measured on;
/// the GPU engine still plays there by name.
#[test]
fn best_is_crab_deep_v2_for_another_word_list() {
    let _serial = serial();
    super::FORCE_HYBRID.store(true, Ordering::Relaxed);
    let tiny = Tiny::new();
    let dirs = format!("{};{}", tiny.data(), concat!(env!("CARGO_MANIFEST_DIR"), "/../data"));
    let mut e = Engine::new(&Options { lexicon: "TINY".into(), rack_model: RackBelief::Uniform, player: BEST.into(), ..opts(&dirs) });
    for (lexicon, best) in [("TINY", HYBRID), ("ENABLE", CHAMPION), ("TINY", HYBRID)] {
        e.use_lexicon(lexicon).unwrap();
        assert!(e.engine() == best && e.key(2).unwrap().player == best, "{lexicon}: {}", e.engine());
    }
    e.use_lexicon("ENABLE").unwrap();
    e.player = HYBRID.into();
    assert!(e.engine() == HYBRID && e.key(2).unwrap().named);
}

/// A command with one answer waits for the GPU engine only where its analysis
/// uses it.
#[test]
fn an_analysis_without_the_net_does_not_load_it() {
    let _serial = serial();
    super::FORCE_HYBRID.store(true, Ordering::Relaxed);
    let tiny = Tiny::new();
    let mut e = Engine::new(&Options { lexicon: "TINY".into(), rack_model: RackBelief::Uniform, player: BEST.into(), ..opts(tiny.data()) });
    let all = super::Request { movetime: Some(5_000), ..Default::default() };
    let short = super::Request { movetime: Some(100), ..Default::default() };
    let deep = super::Request { plies: Some(2), ..all.clone() };
    for (bag, req, loads) in [(3, &all, false), (83, &short, false), (83, &deep, false), (83, &all, true)] {
        e.set_cgp(&tiny_cgp(bag)).unwrap();
        e.warm_analysis(req);
        assert_eq!(e.builder.started() > 0, loads, "{bag} tiles, {req:?}");
        assert_eq!(e.analyser(req).unwrap().unwrap().0 == HYBRID, loads, "{bag} tiles, {req:?}");
    }
}

/// The GPU engine that Crab chose is not loaded again when somebody names it,
/// nor the other way round, also if that happens while it loads.
#[test]
fn naming_the_engine_that_is_there_loads_nothing() {
    let _serial = serial();
    super::FORCE_HYBRID.store(true, Ordering::Relaxed);
    let tiny = Tiny::new();
    let new = || {
        let mut e = Engine::new(&Options { lexicon: "TINY".into(), rack_model: RackBelief::Uniform, player: BEST.into(), ..opts(tiny.data()) });
        e.set_cgp(&tiny_cgp(83)).unwrap();
        e
    };
    let mut e = new();
    assert!(e.warm_all().is_none());
    for player in [HYBRID, BEST, HYBRID] {
        e.player = player.into();
        assert!(e.warm_all().is_none());
        assert_eq!(e.ready().unwrap().split(',').next(), Some(HYBRID));
        assert_eq!(e.builder.started(), 1, "{player}");
    }
    let mut e = new();
    let hold = Hold::builds();
    assert!(e.warm().is_none());
    e.player = HYBRID.into();
    e.start_load();
    drop(hold);
    assert!(e.warm_all().is_none());
    assert_eq!((e.ready().unwrap().split(',').next(), e.builder.started()), (Some(HYBRID), 1));
}

/// Macondo sends its own number of threads with every simulation. That once
/// loaded the GPU engine again, and the next position loaded it back.
#[test]
fn a_sim_with_threads_of_its_own_loads_nothing() {
    let _serial = serial();
    super::FORCE_HYBRID.store(true, Ordering::Relaxed);
    let tiny = Tiny::new();
    let mut e = Engine::new(&Options { lexicon: "TINY".into(), rack_model: RackBelief::Uniform, player: BEST.into(), ..opts(tiny.data()) });
    e.set_cgp(&tiny_cgp(83)).unwrap();
    assert!(e.warm_all().is_none());
    for threads in [e.threads + 1, 1, e.threads + 2] {
        let req = super::Request { threads: Some(threads), ..Default::default() };
        assert_eq!(e.analyser(&req).unwrap().unwrap().0, HYBRID, "{threads} threads");
        e.set_cgp(&tiny_cgp(83)).unwrap();
        e.start_load();
        assert_eq!((e.ready().unwrap().split(',').next(), e.builder.started()), (Some(HYBRID), 1), "{threads} threads");
    }
}

/// A simulation that ends after so much work, or once its leader is clear,
/// does not wait for a GPU engine that nobody named: it is crab-deep-v2's, the
/// same work as if that one had been named. One that is named is waited for.
#[test]
fn a_sim_with_an_amount_of_work_does_not_wait_for_the_gpu_engine() {
    let _serial = serial();
    super::FORCE_HYBRID.store(true, Ordering::Relaxed);
    let tiny = Tiny::new();
    let auto = Options { lexicon: "TINY".into(), rack_model: RackBelief::Uniform, player: BEST.into(), ..opts(tiny.data()) };
    let table = |text: &str| text.lines().filter(|l| l.starts_with("info sim ")).skip_while(|l| !l.starts_with("info sim status")).skip(1).map(str::to_string).collect::<Vec<_>>();
    for (go, fixed) in [("go sim iterations 40 top 3", true), ("go sim depth 2 cap 40 stopcondition 99", true), ("go sim stopcondition 60", false), ("go sim movetime 20000 stopcondition 60", false)] {
        let by_name = answer(&Live::on(Options { player: CHAMPION.into(), ..auto.clone() }), 83, go);
        let live = Live::on(auto.clone());
        let _hold = Hold::builds();
        // It comes back with the answer, or fails after a minute.
        let text = answer(&live, 83, go);
        assert!(text.contains(&format!("x-crab-player={}{}", super::ANALYSER, super::LOADING)) && !text.contains("ignored depth"), "{go}:\n{text}");
        assert!(!fixed || !table(&text).is_empty() && table(&text) == table(&by_name), "{go}:\n{text}\nby name:\n{by_name}");
    }
    let live = Live::on(Options { player: HYBRID.into(), ..auto });
    let hold = Hold::builds();
    live.send(&format!("position cgp {}", tiny_cgp(83)));
    live.send("go sim iterations 40 top 3");
    std::thread::sleep(Duration::from_millis(700));
    assert!(!live.buf.text().contains("bestmove"), "{}", live.buf.text());
    drop(hold);
    live.wait_for("bestmove", 1, Duration::from_secs(60));
}

/// SIU's `go sim` has its ply figures and result tables without a `depth`, also
/// where the GPU engine takes it and then fails, as here for want of a net.
#[test]
fn a_sim_without_a_depth_keeps_its_tables() {
    let _serial = serial();
    super::FORCE_HYBRID.store(true, Ordering::Relaxed);
    let tiny = Tiny::new();
    let live = Live::on(Options { lexicon: "TINY".into(), rack_model: RackBelief::Uniform, player: BEST.into(), ..opts(tiny.data()) });
    let text = answer(&live, 83, "go sim iterations 40 top 3 seed 4");
    assert!(text.contains("x-crab-player=anytime-analysis") && !text.contains("x-crab-search="), "{text}");
    assert!(text.contains(" ply1score "), "{text}");
    let best = text.lines().rfind(|l| l.starts_with("bestmove ")).unwrap().split(' ').nth(1).unwrap().to_string();
    live.send(&format!("result heatmap {best} 1"));
    live.wait_for("resultok", 1, Duration::from_secs(10));
    assert!(!live.buf.text().contains("no-result"), "{}", live.buf.text());
}

/// The record of a load names its steps in order, with times from the turn's
/// arrival, and those of a build that began before it.
#[test]
fn a_loading_turn_tells_what_was_done() {
    let _serial = serial();
    super::steps::step("test: before the turn");
    std::thread::sleep(Duration::from_millis(20));
    let arrived = Instant::now();
    let tiny = Tiny::new();
    let o = Options { lexicon: "TINY".into(), rack_model: RackBelief::Uniform, ..opts(tiny.data()) };
    let mut e = Engine::new(&o);
    e.set_cgp("15/15/15/15/15/15/15/15/15/15/15/15/15/15/15 ACSTVVW/ 0/0 0 -lex TINY").unwrap();
    let hold = Hold::builds();
    let turn = super::TurnRequest { time: super::clock::Stated::per_move(400), default_ms: 0, arrived: Instant::now(), seed: 1, threads: None, rack_model: None, conditional: false };
    let played = e.play(turn).unwrap();
    drop(hold);
    assert_eq!(played.clock.stop, "loading", "{}", played.trace);
    let text = super::steps::text(arrived, Instant::now());
    let at = |what: &str| text.find(what).unwrap_or_else(|| panic!("no {what:?} in {text}"));
    let before = text.lines().find(|l| l.ends_with("test: before the turn")).unwrap();
    assert!(before.trim_start().starts_with('-'), "{text}");
    assert!(at("a player is asked for") < at("builder: takes the request"), "{text}");
    assert!(at("turn: its search starts") < at("analysis: begins"), "{text}");
}

/// What the analyser found while the player was loading is not given up for a
/// move the player hardly looked at.
#[test]
fn a_player_that_comes_late_and_finds_little_leaves_the_leader() {
    fn hardly_looks(_: Instant) -> Result<(crab_core::player::Choice, String, usize)> {
        let choice = crab_core::player::Choice { action: Action::Pass, score: 0, candidates: Vec::new(), rounds: 1, challenge: None, belief: None };
        Ok((choice, "a mock with one world".into(), 0))
    }
    let _serial = serial();
    let tiny = Tiny::new();
    let o = mocked_hybrid(&tiny, hardly_looks);
    let mut e = Engine::new(&o);
    e.set_cgp(&tiny_cgp(83)).unwrap();
    let hold = Hold::builds();
    let release = std::thread::spawn(move || {
        std::thread::sleep(Duration::from_millis(600));
        drop(hold);
    });
    let turn = |arrived| super::TurnRequest { time: super::clock::Stated::per_move(3_000), default_ms: 0, arrived, seed: 1, threads: None, rack_model: None, conditional: false };
    let cold = e.play(turn(Instant::now())).unwrap();
    release.join().unwrap();
    assert!(cold.trace.contains("a mock with one world"), "the player was not asked: {}", cold.trace);
    assert!(cold.action != Action::Pass && !cold.fallback && cold.player.0 == super::ANALYSER, "{}", cold.trace);
    // With nothing to overrule it plays its move.
    let warm = e.play(turn(Instant::now())).unwrap();
    assert!(warm.action == Action::Pass && !warm.fallback && warm.player.0 != super::ANALYSER, "{}", warm.trace);
}

/// CAT across the centre of a TINY board, ACSTVVW to play, and enough of the
/// other tiles along the top to leave `bag`.
fn tiny_cgp(bag: usize) -> String {
    let mut others = crab_core::referee::DISTRIBUTION;
    for t in b"CATACSTVVW" {
        others[usize::from(t - b'A')] -= 1;
    }
    let mut others = (b'A'..=b'Z').flat_map(|t| vec![t; usize::from(others[usize::from(t - b'A')])]).take(83 - bag).map(char::from);
    let mut rows: Vec<String> = (0..15)
        .map(|_| {
            let row: String = others.by_ref().take(15).collect();
            if row.len() == 15 { row } else { format!("{row}{}", 15 - row.len()) }
        })
        .collect();
    rows[7] = "6CAT6".into();
    format!("{} ACSTVVW/ 0/0 0 -lex TINY", rows.join("/"))
}

/// A hybrid session on TINY whose searches are `mock`.
fn mocked_hybrid(tiny: &Tiny, mock: MockSearch) -> Options {
    super::FORCE_HYBRID.store(true, Ordering::Relaxed);
    crate::ALLOW_CPU_FALLBACK.store(true, Ordering::Relaxed);
    *MOCK_SEARCH.lock().unwrap_or_else(|p| p.into_inner()) = Some(mock);
    Options { lexicon: "TINY".into(), rack_model: RackBelief::Uniform, player: "crab-deep-hybrid".into(), ..opts(tiny.data()) }
}

/// How often a GPU that is down was asked to search.
static ASKED: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

fn gpu_down(_: Instant) -> Result<(crab_core::player::Choice, String, usize)> {
    ASKED.fetch_add(1, Ordering::Relaxed);
    bail!("device error site=collect: CUDA_ERROR_LAUNCH_FAILED")
}

/// The session's answer to `go` with `bag` tiles left.
fn answer(live: &Live, bag: usize, go: &str) -> String {
    let from = live.buf.len();
    live.send(&format!("position cgp {}", tiny_cgp(bag)));
    live.send("isready");
    // The clock runs from the go's arrival, so it is sent once all is loaded.
    let sent = Instant::now();
    while !live.buf.has_since(from, b"readyok") {
        assert!(sent.elapsed() < Duration::from_secs(60), "not ready:\n{}", live.buf.text());
        std::thread::sleep(Duration::from_millis(1));
    }
    live.send(go);
    while !live.buf.has_since(from, b"bestmove") {
        assert!(sent.elapsed() < Duration::from_secs(60), "{go}: no bestmove:\n{}", live.buf.text());
        std::thread::sleep(Duration::from_millis(1));
    }
    live.buf.text()[from..].to_string()
}

#[test]
fn a_gpu_failure_leaves_the_turn_and_the_session_to_crab_deep_v2() {
    let _serial = serial();
    // One CUDA error once made every later turn a static move, also at the
    // bags that never use the GPU.
    let tiny = Tiny::new();
    ASKED.store(0, Ordering::Relaxed);
    let live = Live::on(mocked_hybrid(&tiny, gpu_down));
    let by_v2 = |text: &str| {
        text.contains("x-crab-player=crab-deep-v2 x-crab-fallback=gpu-failed")
            && !text.contains("the best static move") && !text.contains("info string error")
    };
    let first = answer(&live, 83, "go auto movetime 3000");
    assert!(by_v2(&first), "{first}");
    assert!(first.contains(&format!("info string {}", super::gpu_failed_notice())), "{first}");
    for bag in [83, 7, 1, 0] {
        let later = answer(&live, bag, "go auto movetime 3000");
        assert!(by_v2(&later) && !later.contains(super::GPU_FAILED), "bag {bag}: {later}");
    }
    // Another thread count is another player, which must not try the GPU.
    live.send("setoption name Threads value 1");
    let rebuilt = answer(&live, 83, "go auto movetime 3000");
    assert!(by_v2(&rebuilt), "{rebuilt}");
    assert_eq!(ASKED.load(Ordering::Relaxed), 1);
}

/// The root of [`fails_late`].
static ROOT: std::sync::Mutex<Option<crab_core::player::View>> = std::sync::Mutex::new(None);

/// A net that finds a pass best, which no other search would, and whose GPU
/// fails near the end.
fn fails_late(until: Instant) -> Result<(crab_core::player::Choice, String, usize)> {
    use crab_core::player::published::{Leader, post};
    let leader = Leader { action: Action::Pass, score: 0, source: "reply-halving", rounds: 4000, samples: 4000, mean: 0.6, proven: false };
    post(ROOT.lock().unwrap().as_ref().unwrap(), leader);
    fails_silently(until)
}

/// A turn whose player comes late knows of it at once, however many ordinary
/// threads want a processor.
#[test]
fn a_turn_knows_at_once_that_its_player_is_there() {
    let _serial = serial();
    let tiny = Tiny::new();
    let o = mocked_hybrid(&tiny, fails_silently);
    let mut e = Engine::new(&o);
    e.set_cgp(&tiny_cgp(83)).unwrap();
    *ROOT.lock().unwrap() = Some(e.position().unwrap().view().unwrap());
    let hold = Hold::builds();
    let busy = Arc::new(AtomicBool::new(true));
    let threads: Vec<_> = (0..2 * processors()).map(|_| {
        let busy = busy.clone();
        std::thread::spawn(move || while busy.load(Ordering::Relaxed) { std::hint::spin_loop() })
    }).collect();
    let release = std::thread::spawn(move || {
        std::thread::sleep(Duration::from_millis(300));
        drop(hold);
    });
    let arrived = Instant::now();
    let turn = super::TurnRequest { time: super::clock::Stated::per_move(3_000), default_ms: 0, arrived, seed: 1, threads: None, rack_model: None, conditional: false };
    let played = e.play(turn).unwrap();
    busy.store(false, Ordering::Relaxed);
    threads.into_iter().for_each(|t| t.join().unwrap());
    release.join().unwrap();
    let text = super::steps::text(arrived, Instant::now());
    let took = super::steps::between("builder: has the player", "turn: sees the player", arrived);
    eprintln!("the turn knew of its player after {took:?}");
    assert!(took.is_some_and(|t| t < Duration::from_millis(250)), "{took:?}, {}\n{text}", played.trace);
    #[cfg(windows)]
    assert!(super::WAITED_AT.load(Ordering::Relaxed) > 0, "an ordinary thread waited for the player");
}

/// The same without a leader of its own.
fn fails_silently(until: Instant) -> Result<(crab_core::player::Choice, String, usize)> {
    std::thread::sleep(until.saturating_duration_since(Instant::now() + Duration::from_millis(5)));
    gpu_down(until)
}

/// The player loads late and its GPU fails: the leader that stands is named
/// once, and as whose it is.
#[test]
fn a_gpu_that_fails_after_a_late_load_leaves_one_leader() {
    let tiny = Tiny::new();
    let play = |mock: MockSearch| {
        // Its end also mends the GPU.
        let _serial = serial();
        let o = mocked_hybrid(&tiny, mock);
        let mut e = Engine::new(&o);
        e.set_cgp(&tiny_cgp(83)).unwrap();
        *ROOT.lock().unwrap() = Some(e.position().unwrap().view().unwrap());
        let hold = Hold::builds();
        let release = std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(600));
            drop(hold);
        });
        let turn = super::TurnRequest { time: super::clock::Stated::per_move(3_000), default_ms: 0, arrived: Instant::now(), seed: 1, threads: None, rack_model: None, conditional: false };
        let played = e.play(turn).unwrap();
        release.join().unwrap();
        assert!(!played.fallback && played.error.is_none() && played.trace.contains(super::GPU_FAILED), "{}", played.trace);
        assert_eq!(played.trace.matches("source=").count(), 1, "{}", played.trace);
        played
    };
    let net = play(fails_late);
    assert!(net.action == Action::Pass && net.player.0 != super::ANALYSER && net.trace.contains("source=reply-halving"), "{}", net.trace);
    let analysis = play(fails_silently);
    assert!(analysis.action != Action::Pass && analysis.player.0 == super::ANALYSER && analysis.trace.contains("source=analysis"), "{}", analysis.trace);
}

/// The net's leader is not given up for the few worlds the CPU has time for.
#[test]
fn a_gpu_that_fails_late_leaves_its_leader() {
    let _serial = serial();
    let tiny = Tiny::new();
    let o = mocked_hybrid(&tiny, fails_late);
    let mut e = Engine::new(&o);
    e.set_cgp(&tiny_cgp(83)).unwrap();
    *ROOT.lock().unwrap() = Some(e.position().unwrap().view().unwrap());
    e.warm();
    let time = super::clock::Stated { movetime: Some(500), ..Default::default() };
    let played = e.play(super::TurnRequest { time, default_ms: 0, arrived: Instant::now(), seed: 1, threads: None, rack_model: None, conditional: true }).unwrap();
    assert!(played.action == Action::Pass && !played.fallback && played.error.is_none(), "{}", played.trace);
}

#[test]
fn a_gpu_failure_leaves_an_analysis_to_the_classical_analyser() {
    let _serial = serial();
    let tiny = Tiny::new();
    let live = Live::on(mocked_hybrid(&tiny, gpu_down));
    let text = answer(&live, 83, "go sim iterations 100");
    let (head, end) = text.split_once("info sim status ").expect(&text);
    assert!(head.contains("x-crab-search=crab-deep-hybrid"), "the hybrid began it: {text}");
    assert!(head.contains("x-crab-player=anytime-analysis x-crab-fallback=gpu-failed"), "{text}");
    // The status line: not an error, and worlds were valued.
    let status = end.lines().next().unwrap();
    assert!(!status.starts_with("error") && !status.contains(" iters 0 "), "{text}");
    assert!(end.contains(super::GPU_FAILED), "{text}");
}

#[test]
fn a_panic_in_the_gpu_search_is_a_gpu_failure() {
    let _serial = serial();
    let tiny = Tiny::new();
    let o = mocked_hybrid(&tiny, |_| panic!("CUDA_ERROR_ILLEGAL_ADDRESS"));
    let msgs = ndjson(&o, &[
        &format!(r#"{{"cmd":"position","cgp":"{}"}}"#, tiny_cgp(83)),
        r#"{"cmd":"play","movetime":3000}"#,
    ]);
    let turn = of_type(&msgs, "turn")[0];
    assert!(turn["engine"] == "crab-deep-v2" && turn["fallback"] == false, "{msgs:?}");
    assert_eq!(turn["notice"], super::gpu_failed_notice(), "{msgs:?}");
}

#[test]
fn a_match_ends_with_its_gpu() {
    let _serial = serial();
    // The arena's players are built without `outlive_gpu`.
    *MOCK_SEARCH.lock().unwrap_or_else(|p| p.into_inner()) = Some(gpu_down);
    let tiny = Tiny::new();
    let turn = std::panic::catch_unwind(|| tiny.turn(7, 20, Duration::from_millis(100)));
    assert!(turn.is_err_and(|p| super::panic_text(&*p).contains("CUDA_ERROR_LAUNCH_FAILED")));
    assert!(!crate::crab::gpu_failed());
}

#[test]
fn the_cpu_fallback_waits_for_the_mode() {
    let _serial = serial();
    // Item 2: a piped bot row is sniffed as the bot.
    assert_eq!(siu::sniff("mc 20 56 15/15/15 A/ 0/0 0"), "bot");
    assert_eq!(siu::sniff("{\"cmd\":\"isready\"}"), "json");
    assert_eq!(siu::sniff("siu"), "siu");
    assert_eq!(siu::sniff("help"), "repl");
    let run = |first: &str| {
        crate::ALLOW_CPU_FALLBACK.store(false, Ordering::Relaxed);
        let out: Sink = Arc::new(Mutex::new(Box::new(Buffer::default())));
        let o = Options { data: Some("no-such-folder".into()), ..opts("no-such-folder") };
        siu::run_sniffed(Box::new(vec![first.to_string()].into_iter()), &o, out).unwrap();
        crate::ALLOW_CPU_FALLBACK.load(Ordering::Relaxed)
    };
    // The bot is an interactive mode too; only
    // the arena's match commands keep the hard error.
    assert!(run("mc 20 56 garbage"), "the bot falls back");
    assert!(run("isready"), "SIU does");
    // `crab bot` named on the command line (as with
    // `--engine hybrid`) allows it too, before its word lists are loaded.
    crate::ALLOW_CPU_FALLBACK.store(false, Ordering::Relaxed);
    let out: Sink = Arc::new(Mutex::new(Box::new(Buffer::default())));
    // No request lines: with no word lists found it fails at once, with some
    // (CRAB_KWG and CRAB_KLV, say) it serves nothing; either way, after the
    // fallback is allowed.
    let o = Options { data: Some("no-such-folder".into()), player: "crab-deep-hybrid".into(), ..opts("no-such-folder") };
    let _ = bot::run_on(Box::new(std::iter::empty()), &o, out);
    assert!(crate::ALLOW_CPU_FALLBACK.load(Ordering::Relaxed), "the named bot falls back");
    crate::ALLOW_CPU_FALLBACK.store(false, Ordering::Relaxed);
}

#[test]
#[ignore = "needs CRAB_TEST_DATA"]
fn the_hybrid_falls_back_without_its_device_or_weights() {
    let _serial = serial();
    // Every crab mode plays
    // crab-deep-v2 when the hybrid has no device (its weights never looked
    // for) or no weights (missing, unreadable, or not downloadable), and says
    // why in provenance; only the arena's match commands, and a weights file
    // the user names that is not there, exit 4. Nothing here reaches the
    // network: the weights folder and user cache are an empty folder, and
    // the one download is from a file:// mirror that is not there.
    let Some(dir) = data_dir() else { return };
    if crate::neural_device().is_ok() {
        return;
    }
    let empty = std::env::temp_dir().join(format!("crab-test-no-weights-{}", std::process::id()));
    std::fs::create_dir_all(&empty).unwrap();
    let keys = ["CRAB_SPATIAL_LEAF_MODEL", "CRAB_WEIGHTS_DIR", "CRAB_OFFLINE", "CRAB_WEIGHTS_URL", "LOCALAPPDATA", "XDG_CACHE_HOME", "HOME"];
    let saved: Vec<_> = keys.iter().map(|&k| (k, std::env::var_os(k))).collect();
    // SAFETY: tests run on one thread (--test-threads 1).
    let set = |k: &str, v: Option<&std::ffi::OsStr>| unsafe {
        match v {
            Some(v) => std::env::set_var(k, v),
            None => std::env::remove_var(k),
        }
    };
    for k in ["CRAB_WEIGHTS_DIR", "LOCALAPPDATA", "XDG_CACHE_HOME", "HOME"] {
        set(k, Some(empty.as_os_str()));
    }
    set("CRAB_SPATIAL_LEAF_MODEL", None);
    set("CRAB_WEIGHTS_URL", None);
    set("CRAB_OFFLINE", Some("1".as_ref()));
    let klv = Path::new(&dir).join("lexica").join("NWL23.klv2");
    let build = |allow: bool| {
        crate::ALLOW_CPU_FALLBACK.store(allow, Ordering::Relaxed);
        let b = super::build_player("crab-deep-hybrid", &klv, 1, true).map(|b| b.1);
        crate::ALLOW_CPU_FALLBACK.store(false, Ordering::Relaxed);
        b
    };
    let mut rows = Vec::new();
    // 1. No device, an interactive mode: crab-deep-v2, weights never looked
    // for (an offline lookup in an empty folder would have failed).
    rows.push(("no device, interactive", build(true).map(|p| p.0 + &p.1)));
    // 2. No device, a match command without --allow-cpu-fallback: the GPU
    // error (exit 4), not a weights lookup.
    rows.push(("no device, match", build(false).map(|p| p.0 + &p.1)));
    super::ASSUME_DEVICE.store(true, Ordering::Relaxed);
    // 3. A device and no weights, offline: crab-deep-v2, in any crab mode.
    rows.push(("weights missing", build(false).map(|p| p.0 + &p.1)));
    // 4. A device and an unreadable copy (wrong hash) where the manifest's
    // file belongs: the same.
    std::fs::write(empty.join("crab-net-v1.bin"), b"CRABSP01 not the weights").unwrap();
    rows.push(("weights unreadable", build(false).map(|p| p.0 + &p.1)));
    // 5. A device and a download that fails (a mirror with no such file).
    set("CRAB_OFFLINE", None);
    set("CRAB_WEIGHTS_URL", Some(format!("file:///{}/no-mirror", empty.display().to_string().replace('\\', "/")).as_ref()));
    rows.push(("download fails", build(false).map(|p| p.0 + &p.1)));
    set("CRAB_OFFLINE", Some("1".as_ref()));
    set("CRAB_WEIGHTS_URL", None);
    // 6. A weights file the user names that is not there: exit 4, device or
    // not, and from --weights before anything else runs.
    set("CRAB_SPATIAL_LEAF_MODEL", Some(empty.join("missing.bin").as_os_str()));
    rows.push(("named file missing", build(true).map(|p| p.0 + &p.1)));
    super::ASSUME_DEVICE.store(false, Ordering::Relaxed);
    rows.push(("named file missing, no device", build(true).map(|p| p.0 + &p.1)));
    set("CRAB_SPATIAL_LEAF_MODEL", None);
    let flag = options(&["--weights".to_string(), empty.join("missing.bin").display().to_string()], false).map(|_| ());
    // The same file through the environment: refused when the flags are read.
    set("CRAB_SPATIAL_LEAF_MODEL", Some(empty.join("missing.bin").as_os_str()));
    let from_env = options(&[], false).map(|_| ());
    set("CRAB_SPATIAL_LEAF_MODEL", None);
    // 7. Provenance names the fallback and its reason.
    super::ASSUME_DEVICE.store(true, Ordering::Relaxed);
    crate::ALLOW_CPU_FALLBACK.store(true, Ordering::Relaxed);
    let out = siu_searched(&["setoption name X-Crab-Engine value crab-deep-hybrid", &format!("position cgp {T7}"), "isready", "go auto movetime 300"]);
    crate::ALLOW_CPU_FALLBACK.store(false, Ordering::Relaxed);
    super::ASSUME_DEVICE.store(false, Ordering::Relaxed);
    for (k, v) in saved {
        set(k, v.as_deref());
    }
    let _ = std::fs::remove_dir_all(&empty);
    let report = rows.iter().map(|(n, r)| format!("{n}: {r:?}")).collect::<Vec<_>>().join("\n");
    let ok = |i: usize, tag: &str| rows[i].1.as_ref().is_ok_and(|p| p == &format!("crab-deep-v2 x-crab-fallback={tag}"));
    assert!(ok(0, "no-cuda"), "{report}");
    let gpu = rows[1].1.as_ref().map(|_| ()).unwrap_err().to_string();
    assert!(gpu.starts_with("x-crab-weights-unavailable") && gpu.contains("CUDA") && !gpu.contains("CRAB_OFFLINE"), "{report}");
    assert_eq!(exit_code(&anyhow!(gpu)), 4);
    for i in 2..5 {
        assert!(ok(i, "weights-unavailable"), "{report}");
    }
    for i in 5..7 {
        let e = rows[i].1.as_ref().map(|_| ()).unwrap_err().to_string();
        assert!(e.starts_with("x-crab-weights-unavailable") && e.contains("missing.bin"), "{report}");
    }
    let e = flag.unwrap_err();
    assert!(format!("{e:#}").starts_with("x-crab-weights-unavailable --weights"), "{e:#}");
    assert_eq!(exit_code(&e), 4);
    let e = from_env.unwrap_err();
    assert!(format!("{e:#}").starts_with("x-crab-weights-unavailable CRAB_SPATIAL_LEAF_MODEL"), "{e:#}");
    assert_eq!(exit_code(&e), 4);
    assert!(out.contains("x-crab-player=crab-deep-v2 x-crab-fallback=weights-unavailable") && out.contains("bestmove"), "{out}");
    assert_eq!(
        super::weights_fallback_line("crab-deep-hybrid", "no network"),
        "crab: crab-deep-hybrid's weights are not available (no network); playing crab-deep-v2 on the CPU instead"
    );
}

#[test]
#[ignore = "needs CRAB_TEST_DATA"]
fn also_on_a_full_endgame_field_keeps_it_complete() {
    let _serial = serial();
    // Item 3: adding a move the field already holds leaves it complete.
    let Some(dir) = data_dir() else { return };
    let msgs = ndjson(&opts(&dir), &[
        &format!(r#"{{"cmd":"position","cgp":"{T23}"}}"#),
        r#"{"cmd":"go","max_level":0,"top":1,"also":["15E.SNORED"]}"#,
    ]);
    let best = of_type(&msgs, "bestmove");
    assert_eq!(best.len(), 1, "{msgs:?}");
    assert_eq!(best[0]["complete_field"], true, "{}", best[0]);
    assert_eq!(best[0]["best_proved"], false, "{}", best[0]);
}

#[test]
#[ignore = "needs CRAB_TEST_DATA"]
fn known_opponent_tiles_condition_every_mode() {
    let _serial = serial();
    // Item 4: t22 with DELNORS known. The game turn is the conditional
    // analyser's, named as such, in SIU, NDJSON and the REPL.
    let Some(dir) = data_dir() else { return };
    // Ready first: the go's clock runs from its arrival.
    let out = siu(&[&format!("position cgp {T22}"), "isready", "go auto movetime 300"]);
    assert!(out.contains("x-crab-player=anytime-analysis"), "{out}");
    assert!(!out.contains("ignored x-crab-known-opponent-tiles"), "{out}");
    assert!(out.contains("x-crab-known-opponent-tiles conditioned"), "{out}");
    assert_eq!(count(&out, "bestmove"), 1, "{out}");
    // Ready here too: `position` loads in the background, and a cold
    // turn answers on its clock with the static move.
    let msgs = ndjson(&opts(&dir), &[&format!(r#"{{"cmd":"position","cgp":"{T22}"}}"#), r#"{"cmd":"isready"}"#, r#"{"cmd":"play","movetime":300}"#]);
    let turn = of_type(&msgs, "turn");
    assert_eq!(turn.len(), 1, "{msgs:?}");
    assert_eq!(turn[0]["engine"], "anytime-analysis", "{}", turn[0]);
    assert!(turn[0]["trace"].as_str().unwrap().contains("known opponent tiles"), "{}", turn[0]);
    // Unknown racks keep the game path.
    let msgs = ndjson(&opts(&dir), &[&format!(r#"{{"cmd":"position","cgp":"{T7}"}}"#), r#"{"cmd":"isready"}"#, r#"{"cmd":"play","movetime":300}"#]);
    assert_eq!(of_type(&msgs, "turn")[0]["engine"], CHAMPION);
}

#[test]
#[ignore = "needs CRAB_TEST_DATA"]
fn the_hybrid_runs_only_what_it_honours() {
    let _serial = serial();
    // Item 5: a rollout depth, a level and a time too short for the net go
    // to the classical analyser; asking which needs no weights.
    let Some(dir) = data_dir() else { return };
    let mut e = Engine::new(&Options { player: "crab-deep-hybrid".into(), ..opts(&dir) });
    e.set_cgp(T7).unwrap();
    for req in [
        Request { max_level: Some(0), ..Request::default() },
        Request { plies: Some(2), ..Request::default() },
        Request { movetime: Some(5), ..Request::default() },
    ] {
        assert!(req.classical_only());
        assert_eq!(e.analyser(&req).unwrap().unwrap().0, CHAMPION, "{req:?}");
    }
    for req in [
        Request { worlds: Some(8), ..Request::default() },
        Request { threshold_z: Some(1.6), ..Request::default() },
        Request { width: Some(8), ..Request::default() },
        Request { movetime: Some(5_000), ..Request::default() },
        Request { moves: vec!["pass".into()], ..Request::default() },
    ] {
        assert!(!req.classical_only(), "{req:?}");
    }
    // Unknown spread and SEs are written as unknown, never as zero.
    let pos = Position::from_cgp(T7, &e.data().unwrap().kwg).unwrap();
    let line = crab_core::player::analysis::Line {
        action: crab_core::movegen::Action::Pass, score: 0, leave: pos.racks()[0], equity: 0., worlds: 9, win: 0.4, win_se: f64::NAN,
        gap_se: f64::NAN, spread: f64::NAN, spread_se: f64::NAN, endgames: 0, proved: 0, exact: false, win_exact: false, spread_exact: false, no_better: false, depth: 0, pv: Vec::new(), plies: Vec::new(),
    };
    let r = static_report_among(&e.data().unwrap(), &pos, &[], Instant::now(), "stop");
    let r = crab_core::player::analysis::Report { lines: vec![line], ..r };
    let text = format::sim_line(&r.lines[0], &r, &pos);
    assert!(!text.contains(" eq ") && !text.contains("wpse") && text.contains("wp 40.000"), "{text}");
    let v = format::json_report(&r, &pos, 1, &[], "info");
    assert!(v["lines"][0]["spread_gain"].is_null() && v["lines"][0]["win_se"].is_null(), "{v}");
}

#[test]
#[ignore = "needs CRAB_TEST_DATA"]
fn limits_are_kept_or_refused_before_the_search() {
    let _serial = serial();
    // Item 6.
    let Some(dir) = data_dir() else { return };
    let msgs = ndjson(&opts(&dir), &[
        &format!(r#"{{"cmd":"position","cgp":"{T23}"}}"#),
        r#"{"cmd":"go","iterations":1,"interval_ms":50,"top":1}"#,
        r#"{"cmd":"go","stopcondition":95,"top":1}"#,
    ]);
    let codes: Vec<_> = of_type(&msgs, "error").iter().map(|m| m["code"].clone()).collect();
    assert_eq!(codes, ["bad-request", "bad-request"], "{msgs:?}");
    assert!(of_type(&msgs, "bestmove").is_empty() && of_type(&msgs, "info").is_empty(), "{msgs:?}");
    let out = siu(&[&format!("position cgp {T23}"), "go endgame iterations 3 movetime 100"]);
    assert!(out.contains("info string error bad-go iterations"), "{out}");
    assert_eq!(count(&out, "info string provenance"), 0, "{out}");
    // A threshold-only search is bounded: the end of input lets it finish.
    let out = siu_piped(&[&format!("position cgp {T7}"), "go sim stopcondition 95 only pass"]);
    let status = out.lines().find(|l| l.starts_with("info sim status")).unwrap_or("");
    assert!(status.starts_with("info sim status threshold") && !status.contains("iters 0 "), "{out}");
    // `cap` stands in for iterations only when they are absent.
    for go in ["go sim iterations 5 cap 1", "go sim cap 1 iterations 5"] {
        let out = siu(&[&format!("position cgp {T7}"), go]);
        assert!(out.contains("info sim status iterations iters 5 "), "{go}:\n{out}");
    }
}

#[test]
#[ignore = "needs CRAB_TEST_DATA"]
fn a_failed_game_load_changes_nothing_and_phonies_are_checked() {
    let _serial = serial();
    // Item 7.
    let Some(dir) = data_dir() else { return };
    let gcg = |rack: &str, turn: u64| {
        let text = format!("#player1 A A\n#player2 B B\n>A: {rack} 8D RETAINS +66 66\n");
        format!(r#"{{"cmd":"position","gcg":{},"turn":{turn}}}"#, serde_json::json!(text))
    };
    let msgs = ndjson(&opts(&dir), &[
        &format!(r#"{{"cmd":"position","cgp":"{T7}"}}"#),
        &gcg("AEINRST", 7),
        r#"{"cmd":"gen","top":1}"#,
        &gcg("ABCDEFG", 2),
    ]);
    let errors = of_type(&msgs, "error");
    assert_eq!(errors.len(), 2, "{msgs:?}");
    assert!(errors.iter().all(|m| m["code"] == "bad-position"), "{msgs:?}");
    assert!(errors[1]["message"].as_str().unwrap().contains("does not hold"), "{msgs:?}");
    assert_eq!(of_type(&msgs, "gen")[0]["moves"][0]["move"], "10F.Y(I)N", "t7 still stands: {msgs:?}");
    // A phony that stands is placed and scored as recorded when that holds.
    let data = Data::find(Some(&dir), "NWL23").unwrap();
    let phony = |points: i32| position::load_gcg(&format!("#player1 A A\n#player2 B B\n>A: AEINRSZ 8D ZEINRSA +{points} {points}\n"), &data.kwg);
    let wrong = format!("{:#}", phony(0).unwrap_err());
    assert!(wrong.contains("recorded 0"), "{wrong}");
    let points: i32 = wrong.split(" scores ").nth(1).and_then(|t| t.split(',').next()).unwrap().parse().unwrap();
    assert!(phony(points).is_ok(), "{points}");
}

#[test]
#[ignore = "needs CRAB_TEST_DATA"]
fn display_and_search_sets_and_racks_through_passes() {
    let _serial = serial();
    // Item 11.
    let out = siu(&[
        &format!("position cgp {T7}"),
        "go sim iterations 4 only pass 10F.Y(I)N top 1 also pass",
        "go gen only pass 10F.Y(I)N",
        &format!("position cgp {EMPTY} moves pass pass"),
        "go gen top 1",
    ]);
    let status_at = out.find("info sim status").unwrap();
    let after: Vec<&str> = out[status_at..].lines().take_while(|l| !l.starts_with("bestmove")).filter(|l| l.starts_with("info sim move")).collect();
    assert_eq!(after.len(), 2, "the top line and pass:\n{out}");
    assert!(after.iter().any(|l| l.starts_with("info sim move pass ")), "{out}");
    assert_eq!(out.lines().filter(|l| l.starts_with("info gen move")).count(), 2, "gen top defaults to 1:\n{out}");
    assert!(!out.contains("info string error"), "{out}");
    assert_eq!(count(&out, "bestmove"), 3, "after pass pass the rack is AEINRST again:\n{out}");
}

#[test]
#[ignore = "needs CRAB_TEST_DATA"]
fn racks_and_unmarked_last_moves_are_read_whole() {
    let _serial = serial();
    // Item 12.
    assert!(position::parse_rack(&"A".repeat(257)).is_err(), "no u8 wrap to one A");
    assert!(position::parse_rack(&"A".repeat(8)).is_err());
    let Some(dir) = data_dir() else { return };
    let data = Data::find(Some(&dir), "NWL23").unwrap();
    let with = |lm: &str| Position::from_cgp(&format!("15/15/15/15/15/15/15/6SCATTERS1/15/15/15/15/15/15/15 AEINRST/ 0/20 0 -lex NWL23 -lm {lm}"), &data.kwg).unwrap();
    let marked = with("8G.S(CAT)TERS 11");
    let unmarked = with("8G.SCATTERS 11");
    assert!(marked.ignored.is_empty() && unmarked.ignored.is_empty(), "{:?}", unmarked.ignored);
    assert_eq!(format!("{:?}", marked.last), format!("{:?}", unmarked.last));
}

#[test]
fn analyze_flags_are_usage_errors_before_any_data() {
    let _serial = serial();
    // No word list is needed to refuse a flag.
    let o = |rest: &str| Options { rest: rest.split_whitespace().map(str::to_string).collect(), ..opts("no-such-folder") };
    for bad in ["--cgp X --movetime abc", "--gcg g.gcg --turn bogus", "--cgp X --bogus", "--movetime 5", "--cgp X --turn 2", "--gcg g --turn 0"] {
        let e = repl::OneShot::parse(&o(bad)).err().unwrap_or_else(|| panic!("{bad}"));
        assert_eq!(exit_code(&e), 2, "{bad}: {e:#}");
    }
    assert!(repl::OneShot::parse(&o("--cgp X --movetime 5")).is_ok());
}

#[test]
#[ignore = "needs CRAB_TEST_CSW"]
fn a_csw_only_user_analyses_a_csw_position() {
    let _serial = serial();
    // --lexicon (default NWL23) applies only to positions that name
    // none; a CSW24 CGP loads CSW24 alone.
    let Ok(csw) = std::env::var("CRAB_TEST_CSW") else { return };
    let cgp = "15/15/15/15/15/15/15/15/15/15/15/15/15/15/15 AEINRST/ 0/0 0 -lex CSW24";
    let o = Options { rest: vec!["--cgp".into(), cgp.into(), "--movetime".into(), "200".into(), "--json".into()], ..opts(&csw) };
    let buf = Buffer::default();
    let out: Sink = Arc::new(Mutex::new(Box::new(buf.clone())));
    repl::OneShot::parse(&o).unwrap().run(&o, out).unwrap();
    assert!(buf.text().contains("\"type\":\"bestmove\""), "{}", buf.text());
    // NDJSON: hello needs no word list; the session follows the CGP's lexicon.
    let msgs = ndjson(&opts(&csw), &[&format!(r#"{{"cmd":"position","cgp":"{cgp}"}}"#), r#"{"cmd":"set"}"#]);
    assert_eq!(of_type(&msgs, "hello").len(), 1);
    assert_eq!(of_type(&msgs, "settings")[0]["lexicon"], "CSW24", "{msgs:?}");
}

#[test]
#[ignore = "needs CRAB_TEST_DATA"]
fn protocol_codes_and_quiet_quit() {
    let _serial = serial();
    // Item 14.
    let Some(dir) = data_dir() else { return };
    let out = siu(&[
        "position cgp 15/15/15/15/15/15/15/15/15/15/15/15/15/15/15 AEINRST/ 0/0 0 -lex NWL23 -ld french",
        "setoption name Lexicon value NOSUCHLEX",
        "setoption name EndgameHash value 256",
        "setoption name KWGPathPrefix value /x",
    ]);
    assert!(out.contains("info string error unsupported-variant"), "{out}");
    assert!(out.contains("info string error data-not-found NOSUCHLEX"), "{out}");
    assert!(out.contains("info string ignored option endgamehash") && out.contains("info string ignored option kwgpathprefix"), "{out}");
    let msgs = ndjson(&opts(&dir), &[
        r#"{"cmd":"position","cgp":""}"#,
        &format!(r#"{{"cmd":"position","cgp":"{T7}"}}"#),
        r#"{"cmd":"go","only":[""]}"#,
        r#"{"cmd":"go","infinite":true}"#,
        r#"{"cmd":"quit"}"#,
    ]);
    let codes: Vec<_> = of_type(&msgs, "error").iter().map(|m| m["code"].clone()).collect();
    assert_eq!(codes, ["bad-request", "bad-request"], "{msgs:?}");
    assert!(of_type(&msgs, "bestmove").is_empty(), "quit writes nothing more: {msgs:?}");
}

// ---- Partial racks, finished games and turn clocks. ----

#[test]
#[ignore = "needs CRAB_TEST_DATA"]
fn a_rack_known_in_part_stays_partial() {
    let _serial = serial();
    // After a pass, the opponent's one known tile is not
    // their whole rack, and no exchange is legal with three in the bag.
    let t22d = T22.replace("BBEEIOW/DELNORS", "BBEEIOW/D");
    let out = siu(&[
        &format!("position cgp {t22d} moves pass"),
        "go gen only ex.D",
        "go auto movetime 50",
        &format!("position cgp {t22d} moves pass rack.DELNORS"),
        "go gen only ex.D",
        "go gen top 1",
        &format!("position cgp {EMPTY} moves rack.AEINRST"),
        "position cgp 15/15/15/15/15/15/15/15/15/15/15/15/15/15/15 AEINRST/Z 0/0 0 -lex NWL23 moves pass 8D.RETAINS",
        "position cgp 15/15/15/15/15/15/15/15/15/15/15/15/15/15/15 AEINRST/Z 0/0 0 -lex NWL23 moves pass 8D.RETAINS.AEINRST",
        "position cgp 15/15/15/15/15/15/15/15/15/15/15/15/15/15/15 AEINRST/Z 0/0 0 -lex NWL23 moves pass rack.AEINRST",
    ]);
    // A listing reads the one known tile (no exchange at bag 3); a search
    // refuses the partial rack.
    let errors: Vec<&str> = out.lines().filter(|l| l.starts_with("info string error")).collect();
    assert!(errors[0].starts_with("info string error bad-move ex.D"), "no exchange with 3 in the bag:\n{out}");
    assert!(errors[1].contains("no-rack") && errors[1].contains("only 1"), "{out}");
    assert!(errors[2].starts_with("info string error bad-move ex.D"), "no exchange with 3 in the bag:\n{out}");
    assert_eq!(count(&out, "bestmove"), 1, "{out}");
    assert!(!out.contains("bestmove ex.D"), "{out}");
    // Z plus seven placed tiles is eight; a rack without the known Z is not
    // the mover's; rack. must keep the known tiles.
    assert_eq!(errors.len(), 6, "{out}");
    assert!(errors[3].starts_with("info string error bad-move 8D.RETAINS"), "{out}");
    assert!(errors[4].starts_with("info string error bad-move 8D.RETAINS.AEINRST"), "{out}");
    assert!(errors[5].starts_with("info string error bad-tiles"), "{out}");
}

#[test]
#[ignore = "needs CRAB_TEST_DATA"]
fn a_short_rack_completion_stays_partial() {
    let _serial = serial();
    // Fourth check 2: rack.D or rack.DE at bag 3 is not the whole rack, so
    // gen lists the known tiles' plays and auto refuses; no exchange.
    let t22d = T22.replace("BBEEIOW/DELNORS", "BBEEIOW/D");
    let mut lines = Vec::new();
    for r in ["D", "DE"] {
        lines.push(format!("position cgp {t22d} moves pass rack.{r}"));
        lines.push("go gen top 50".into());
        lines.push("go auto movetime 50".into());
    }
    let refs: Vec<&str> = lines.iter().map(String::as_str).collect();
    let out = siu(&refs);
    let errors: Vec<&str> = out.lines().filter(|l| l.starts_with("info string error")).collect();
    assert_eq!(errors.len(), 2, "{out}");
    assert!(errors.iter().all(|e| e.contains("no-rack")), "{out}");
    assert!(!out.contains("ex."), "{out}");
    assert_eq!(count(&out, "bestmove"), 2, "{out}");
}

#[test]
#[ignore = "needs CRAB_TEST_DATA"]
fn a_short_rack_keeps_its_refusals_through_a_cgp_round_trip() {
    let _serial = serial();
    // Fifth check: the exported CGP of a rack known in part, reloaded, is
    // still partial; no exchange with three in the bag, whatever the path.
    let t22d = T22.replace("BBEEIOW/DELNORS", "BBEEIOW/D");
    let first = siu(&[&format!("position cgp {t22d} moves pass rack.D"), "x-crab-cgp"]);
    let cgp = first.lines().rev().find(|l| l.contains(" D/")).unwrap_or_else(|| panic!("{first}")).to_string();
    for start in [format!("position cgp {t22d} moves pass rack.D"), format!("position cgp {cgp}")] {
        let out = siu(&[&start, "go gen only ex.D", "go auto only ex.D iterations 1", "go gen top 5", "go auto movetime 50"]);
        let errors: Vec<&str> = out.lines().filter(|l| l.starts_with("info string error")).collect();
        // gen only ex.D: no exchange at bag 3; the searches: no-rack.
        assert_eq!(errors.len(), 3, "{start}\n{out}");
        assert_eq!(out.matches("bad-move ex.D").count(), 1, "{start}\n{out}");
        assert_eq!(out.matches("no-rack").count(), 2, "{start}\n{out}");
        assert_eq!(count(&out, "bestmove"), 1, "{start}\n{out}");
        assert!(!out.contains("ex.D "), "{start}\n{out}");
    }
    // A short CGP rack with the bag full is partial as given: its tiles
    // are listed, exchanges included, and a search refuses it.
    let out = siu(&["position cgp 15/15/15/15/15/15/15/15/15/15/15/15/15/15/15 AE/ 0/0 0 -lex NWL23", "go gen only ex.AE", "go gen top 1", "go auto movetime 50"]);
    assert!(out.contains("bestmove ex.AE"), "{out}");
    assert_eq!(out.matches("no-rack").count(), 1, "{out}");
    // An exchange in a GCG needs seven in the bag.
    let Some(dir) = data_dir() else { return };
    let data = Data::find(Some(&dir), "NWL23").unwrap();
    assert!(position::load_gcg("#player1 A A\n#player2 B B\n>A: AEINRST -AEI +0 0\n", &data.kwg).is_ok());
}

#[test]
#[ignore = "needs CRAB_TEST_DATA"]
fn a_hybrid_analysis_waits_for_its_player_off_the_reader() {
    let _serial = serial();
    // Fifth check A: the hybrid's build is waited for by the job, so
    // isready and stop are answered at once, and the job names its player
    // when it ends. On a CPU build the hybrid runs as crab-deep-v2, so the
    // job runs the classical analysis once the build is in.
    let Some(dir) = data_dir() else { return };
    let model = std::env::temp_dir().join("crab-test-dummy-spatial-leaf.bin");
    std::fs::write(&model, b"dummy").unwrap();
    // SAFETY: tests run on one thread (--test-threads 1).
    unsafe {
        std::env::set_var("CRAB_SPATIAL_LEAF_MODEL", &model);
        // Tests never fetch weights.
        std::env::set_var("CRAB_OFFLINE", "1");
    }
    crate::ALLOW_CPU_FALLBACK.store(true, Ordering::Relaxed);
    let live = Live::start(&dir);
    live.send("isready");
    live.wait_for("readyok", 1, Duration::from_secs(60));
    live.send("setoption name X-Crab-Engine value crab-deep-hybrid");
    live.send(&format!("position cgp {T7}"));
    let sent = Instant::now();
    live.send("go sim threads 1");
    live.send("isready");
    let ready = live.wait_for("readyok", 2, Duration::from_secs(10));
    live.send("stop");
    live.wait_for("bestmove", 1, Duration::from_secs(10));
    let took = sent.elapsed();
    let text = live.buf.text();
    unsafe { std::env::remove_var("CRAB_SPATIAL_LEAF_MODEL") };
    crate::ALLOW_CPU_FALLBACK.store(false, Ordering::Relaxed);
    assert!(ready < Duration::from_millis(100), "readyok after {ready:?}\n{text}");
    assert!(took < Duration::from_millis(500), "{took:?}\n{text}");
    assert_eq!(count(&text, "bestmove"), 1, "{text}");
    let at = |needle: &str| text.find(needle).unwrap_or(usize::MAX);
    assert!(at("x-crab-player=anytime-analysis") < at("bestmove"), "{text}");
}

#[test]
#[ignore = "needs CRAB_TEST_DATA"]
fn a_turn_thread_override_builds_its_own_player() {
    let _serial = serial();
    // Fourth check 1: a session of two threads, warmed, then a turn of one.
    let out = siu(&[&format!("position cgp {T7}"), "isready", "go auto movetime 100 threads 1", "go auto movetime 100 threads 3"]);
    assert!(!out.contains("info string error"), "{out}");
    assert_eq!(count(&out, "bestmove"), 2, "{out}");
    assert_eq!(out.matches("info string mode").count(), 2, "{out}");
}

#[test]
#[ignore = "needs CRAB_TEST_DATA"]
fn isready_waits_for_the_player_the_settings_need() {
    let _serial = serial();
    // Fourth check 4: after a thread change, readyok means that player is
    // built, so a 50 ms turn is searched, not answered while loading.
    // Windows can hold every thread of a search for longer than 50 ms (once in
    // some 3,000 such turns), so one searched turn in three sessions is
    // enough. None may find anything still loading.
    let position = format!("position cgp {T7}");
    let searched = (0..3).any(|_| {
        let out = siu(&[&position, "isready", "setoption name Threads value 3", &position, "isready", "go auto movetime 50"]);
        assert_eq!(count(&out, "bestmove"), 1, "{out}");
        assert!(!out.contains("still loading") && !out.contains("grant was spent"), "{out}");
        out.contains(&format!("x-crab-player={CHAMPION}"))
    });
    assert!(searched, "three first turns in a row were not searched");
}

#[test]
#[ignore = "needs CRAB_TEST_DATA"]
fn a_stopped_turn_says_it_was_stopped_and_by_whom() {
    let _serial = serial();
    // Fourth check 5: a stop is a stop (not a deadline or a failure), and
    // the static move names no player as having searched it.
    let Some(dir) = data_dir() else { return };
    let live = Live::start(&dir);
    live.send(&format!("position cgp {T7}"));
    live.send("isready");
    live.wait_for("readyok", 1, Duration::from_secs(60));
    live.send("go auto movetime 5000 threads 1");
    live.send("stop");
    live.wait_for("bestmove", 1, Duration::from_secs(10));
    let text = live.buf.text();
    assert!(text.contains("stopped"), "{text}");
    assert!(!text.contains("deadline") && !text.contains("x-crab-turn-failed"), "{text}");
    assert!(text.contains(&format!("x-crab-player={STATIC}")), "{text}");
}

#[test]
#[ignore = "needs CRAB_TEST_DATA"]
fn timed_analyses_run_from_arrival() {
    let _serial = serial();
    // Fourth check 3: a sim's clock starts when its line arrives, and the
    // time it reports is counted from there.
    let Some(dir) = data_dir() else { return };
    let live = Live::start(&dir);
    live.send("isready");
    live.wait_for("readyok", 1, Duration::from_secs(60));
    let sent = Instant::now();
    live.send(&format!("position cgp {T7}"));
    live.send("go sim movetime 300 top 1");
    live.wait_for("bestmove", 1, Duration::from_secs(10));
    let took = sent.elapsed();
    let text = live.buf.text();
    assert!(took < Duration::from_millis(450), "{took:?}\n{text}");
    let reported: u128 = text.lines().find(|l| l.starts_with("info sim status")).and_then(|l| {
        let w: Vec<&str> = l.split_whitespace().collect();
        w.iter().position(|&x| x == "time").and_then(|i| w[i + 1].parse().ok())
    }).unwrap();
    assert!(reported <= took.as_millis(), "{reported} > {took:?}");
    // Fifth check 5: with 200 ms already spent when the line is read, the
    // reported time counts it: at least the grant, and the answer comes
    // 200 ms sooner.
    let n = live.buf.text().matches("bestmove").count();
    let sent = Instant::now();
    live.send_late("go sim movetime 400 top 1", Duration::from_millis(200));
    live.wait_for("bestmove", n + 1, Duration::from_secs(10));
    let took = sent.elapsed();
    let text = live.buf.text();
    let reported: u128 = text.lines().rev().find(|l| l.starts_with("info sim status")).and_then(|l| {
        let w: Vec<&str> = l.split_whitespace().collect();
        w.iter().position(|&x| x == "time").and_then(|i| w[i + 1].parse().ok())
    }).unwrap();
    assert!((400..=460).contains(&reported), "reported {reported}\n{text}");
    assert!(took >= Duration::from_millis(180) && took < Duration::from_millis(280), "{took:?}");
}

#[test]
#[ignore = "needs CRAB_TEST_DATA"]
fn a_turn_answers_by_its_deadline_and_a_spent_grant_searches_nothing() {
    let _serial = serial();
    // Fifth check 4: the answer comes by the deadline, and a grant spent
    // before the turn starts is a static answer, named so. The 5 ms bound
    // is the release gate (CRAB_TIMING_GATE, a quiet machine); beside other
    // work a turn must still answer once, by deadline + 250 ms.
    let Some(dir) = data_dir() else { return };
    let gate = std::env::var("CRAB_TIMING_GATE").is_ok_and(|v| v == "1");
    let slack = Duration::from_millis(if gate { 5 } else { 250 });
    let live = Live::start(&dir);
    live.send(&format!("position cgp {T7}"));
    live.send("x-crab-gen");
    live.wait_for("x-crab-genok", 1, Duration::from_secs(60));
    let text = live.buf.text();
    let legal: std::collections::HashSet<String> = text
        .lines()
        .rev()
        .skip_while(|l| !l.starts_with("x-crab-genok"))
        .skip(1)
        .take_while(|l| l.starts_with("move "))
        .filter_map(|l| l.split_whitespace().nth(1).map(str::to_string))
        .collect();
    assert!(!legal.is_empty(), "no legal moves listed:\n{text}");
    live.send("isready");
    live.wait_for("readyok", 1, Duration::from_secs(60));
    // Every turn answers once, with a legal move: the answers so far match
    // the turns sent, before each turn and after the last.
    let answered = || live.buf.text().matches("bestmove").count();
    let turn = |gos: usize, line: &str, late: Option<Duration>| -> String {
        assert_eq!(answered(), gos, "an extra answer:\n{}", live.buf.text());
        let from = live.buf.len();
        match late {
            Some(ago) => live.send_late(line, ago),
            None => live.send(line),
        }
        live.wait_for("bestmove", gos + 1, Duration::from_secs(10));
        let text = live.buf.text();
        let answer = text[from..].to_string();
        let mv = answer.lines().find_map(|l| l.strip_prefix("bestmove ")).and_then(|m| m.split_whitespace().next()).unwrap_or_else(|| panic!("no bestmove:\n{answer}"));
        assert!(legal.contains(mv), "illegal bestmove {mv}:\n{answer}");
        answer
    };
    for (i, ms) in [5u64, 20, 50].into_iter().enumerate() {
        let sent = Instant::now();
        turn(i, &format!("go auto movetime {ms}"), None);
        let took = sent.elapsed();
        assert!(took < Duration::from_millis(ms) + slack, "{ms} ms took {took:?}");
    }
    let answer = turn(3, "go auto movetime 20", Some(Duration::from_millis(50)));
    let last = &answer[answer.rfind("info string provenance").unwrap()..];
    assert!(last.contains(&format!("x-crab-player={STATIC}")), "{last}");
    // Its grant was spent, and the turn says so; beside other work an
    // earlier search may still have been finishing, which the turn says
    // instead.
    assert!(last.contains(super::SPENT) || (!gate && last.contains(&format!("info string {}", super::busy_notice()))), "{last}");
    // Four turns, four answers, none late.
    std::thread::sleep(Duration::from_millis(300));
    assert_eq!(answered(), 4, "{}", live.buf.text());
}

#[test]
#[ignore = "needs CRAB_TEST_DATA"]
fn a_refused_finished_game_keeps_the_position() {
    let _serial = serial();
    // A game six scoreless turns
    // ended loads at its end, and every listing or search answers
    // game-over.
    let Some(dir) = data_dir() else { return };
    let six = "#player1 A A\n#player2 B B\n".to_string() + &">A: AEINRST - +0 0\n>B: AEINRST - +0 0\n".repeat(3);
    let msgs = ndjson(&opts(&dir), &[
        &format!(r#"{{"cmd":"position","cgp":"{T7}"}}"#),
        &format!(r#"{{"cmd":"position","gcg":{},"turn":7}}"#, serde_json::json!(six)),
        r#"{"cmd":"gen","top":1}"#,
        r#"{"cmd":"go","movetime":50}"#,
        r#"{"cmd":"play","movetime":50}"#,
    ]);
    assert_eq!(of_type(&msgs, "position").len(), 2, "{msgs:?}");
    let errors = of_type(&msgs, "error");
    assert_eq!(errors.len(), 3, "{msgs:?}");
    assert!(errors.iter().all(|e| e["code"] == "game-over"), "{msgs:?}");
    assert!(of_type(&msgs, "gen").is_empty() && of_type(&msgs, "bestmove").is_empty() && of_type(&msgs, "turn").is_empty(), "{msgs:?}");
}

#[test]
#[ignore = "needs CRAB_TEST_DATA"]
fn stopped_turns_stay_registered_across_a_data_path_reset() {
    let _serial = serial();
    // The next turn still waits for a stopped search after
    // DataPath replaces the engine, so stopped searches never pile up.
    let Some(dir) = data_dir() else { return };
    let live = Live::start(&dir);
    live.send(&format!("position cgp {T7}"));
    // Warm, so the stop finds a search running, held here past the stop.
    live.send("isready");
    live.wait_for("readyok", 1, Duration::from_secs(60));
    super::HOLD_SEARCH.store(true, Ordering::Release);
    live.send("go auto movetime 6000");
    live.wait_for("info string mode", 1, Duration::from_secs(30));
    std::thread::sleep(Duration::from_millis(300));
    live.send("stop");
    live.wait_for("bestmove", 1, Duration::from_secs(5));
    live.send(&format!("setoption name DataPath value {dir}"));
    live.send(&format!("position cgp {T7}"));
    // Word lists and player loaded (isready waits), so the 300 ms go is
    // spent on the stopped search's wait, not on loading.
    live.send("isready");
    live.wait_for("readyok", 2, Duration::from_secs(30));
    let sent = Instant::now();
    live.send("go auto movetime 300");
    live.wait_for("bestmove", 2, Duration::from_secs(10));
    let took = sent.elapsed();
    super::HOLD_SEARCH.store(false, Ordering::Release);
    let text = live.buf.text();
    // The second turn never searched beside the stopped one.
    let second = &text[text.rfind("info string mode").unwrap()..];
    assert!(second.contains(&format!("x-crab-player={STATIC}")), "the new engine knew of the stopped search:\n{text}");
    assert!(second.contains("busy a stopped search"), "{text}");
    assert!(took < Duration::from_millis(1500), "the turn kept its clock: {took:?}");
}

#[test]
#[ignore = "needs CRAB_TEST_DATA"]
fn timed_auto_keeps_every_limit() {
    let _serial = serial();
    // `movetime` with iterations or stopcondition is an
    // analysis that honours both; at bag 0 they are refused.
    let out = siu(&[
        &format!("position cgp {T23}"),
        "go auto movetime 10 iterations 1",
        "go auto movetime 10 stopcondition 95",
        &format!("position cgp {T7}"),
        "go auto movetime 20000 iterations 8",
    ]);
    assert_eq!(out.matches("info string error bad-go iterations").count(), 2, "{out}");
    assert!(out.contains("info sim status iterations iters 8 "), "{out}");
    assert_eq!(count(&out, "bestmove"), 1, "{out}");
}

#[test]
#[ignore = "needs CRAB_TEST_DATA"]
fn a_short_conditional_turn_keeps_its_clock() {
    let _serial = serial();
    // Known opponent tiles, a warm session, 20 ms.
    let Some(dir) = data_dir() else { return };
    let t7k = T7.replace("AENRTVY/", "AENRTVY/DELNORS");
    let mut lines = vec![format!(r#"{{"cmd":"position","cgp":"{t7k}"}}"#)];
    lines.push(r#"{"cmd":"isready"}"#.into());
    let (tx, rx) = mpsc::channel::<String>();
    let buf = Buffer::default();
    let out: Sink = Arc::new(Mutex::new(Box::new(buf.clone())));
    let o = opts(&dir);
    let h = std::thread::spawn(move || json::serve(Box::new(rx.into_iter()), &o, out).unwrap());
    for l in &lines {
        tx.send(l.clone()).unwrap();
    }
    let wait = |n: usize| {
        let start = Instant::now();
        while buf.text().matches(r#""type":"turn""#).count() < n {
            assert!(start.elapsed() < Duration::from_secs(10), "{}", buf.text());
            std::thread::yield_now();
        }
    };
    while !buf.text().contains("readyok") {
        std::thread::sleep(Duration::from_millis(1));
    }
    let mut took = Vec::new();
    for n in 1..=10 {
        let sent = Instant::now();
        tx.send(r#"{"cmd":"play","movetime":20}"#.into()).unwrap();
        wait(n);
        took.push(sent.elapsed());
    }
    drop(tx);
    h.join().unwrap();
    took.sort();
    eprintln!("20 ms conditional plays: {took:?}");
    // This thread reads as an ordinary one: beside other work it is held up.
    let gate = std::env::var("CRAB_TIMING_GATE").is_ok_and(|v| v == "1");
    assert!(took[5] <= Duration::from_millis(if gate { 24 } else { 250 }), "median {:?}", took[5]);
    // The clock is checked above; the answer is the analyser's, or (when no
    // world finished in the grant, as can happen under load) the static
    // move named as such, never anything else.
    let text = buf.text();
    let analysed = text.matches(r#""engine":"anytime-analysis""#).count();
    let fallback = text.matches(r#""engine":"static-fallback""#).count();
    assert_eq!(analysed + fallback, 10, "{text}");
    assert!(analysed >= 5, "{text}");
}

// ---- Background loads, GCG checks and option grammar. ----

#[test]
#[ignore = "needs CRAB_TEST_DATA"]
fn a_turn_sent_straight_after_position_keeps_its_clock() {
    let _serial = serial();
    // The player loads in the background from `position`; a `go` right
    // behind it is read at once, and the provenance names the player at the
    // turn's end.
    // Ready first (the word lists are read then, as a front end waits for
    // `readyok`), then a player of another thread count builds behind the
    // position while the turn's clock runs.
    let Some(dir) = data_dir() else { return };
    let live = Live::start(&dir);
    live.send("isready");
    live.wait_for("readyok", 1, Duration::from_secs(60));
    live.send(&format!("position cgp {T7}"));
    let sent = Instant::now();
    live.send("go auto movetime 300 threads 1");
    live.wait_for("bestmove", 1, Duration::from_secs(10));
    let took = sent.elapsed();
    let text = live.buf.text();
    assert!(took < Duration::from_millis(450), "{took:?}\n{text}");
    let at = |needle: &str| text.find(needle).unwrap_or(usize::MAX);
    assert!(at("info string provenance") < at("bestmove"), "{text}");
    assert!(text.contains(&format!("x-crab-player={CHAMPION}")), "{text}");
}

#[test]
#[ignore = "needs CRAB_TEST_DATA"]
fn gcg_through_tiles_scores_and_exchanges_are_checked() {
    let _serial = serial();
    let Some(dir) = data_dir() else { return };
    let data = Data::find(Some(&dir), "NWL23").unwrap();
    let head = "#player1 A A\n#player2 B B\n";
    let load = |body: &str| position::load_gcg(&format!("{head}{body}"), &data.kwg).map(|_| ()).map_err(|e| format!("{e:#}"));
    let opening = ">A: AEINRST 8D RETAINS +66 66\n";
    assert!(load(opening).is_ok());
    assert!(load(">A: AEINRST 8C (X)RETAINS +66 66\n").unwrap_err().contains("no tile on the board"));
    assert!(load(&format!("{opening}>B: ABCDEFG H8 (Z)B +4 4\n")).unwrap_err().contains("the board has"));
    assert!(load(">A: AEINRST 8D RETAINS) +66 66\n").unwrap_err().contains("unpaired"));
    assert!(load(">A: AEINRST - +3 3\n").unwrap_err().contains("scored 3"));
    assert!(load(">A: A -7 +0 0\n").unwrap_err().contains("from a rack of 1"));
    let e = load(">A: AEINRST -AEI +5 5\n").unwrap_err();
    assert!(e.contains("scored 5"), "{e}");
}

#[test]
fn rack_models_follow_the_wire_grammar() {
    let _serial = serial();
    for ok in ["uniform", "racknet", "bayesian", "bayesian:3", "bayesian:0.5", "bayesian:.5", "bayesian:10"] {
        assert!(rack_model_grammar(ok), "{ok}");
        assert!(rack_model(ok).is_ok(), "{ok}");
    }
    for bad in ["bayesian:1e2", "bayesian:+3", "bayesian:3.", "bayesian:", "bayesian:-1", "bayes", "Bayesian:3", "uniform:1"] {
        assert!(!rack_model_grammar(bad), "{bad}");
    }
    assert!(rack_model("Bayesian:3").is_ok(), "options are case blind");
    assert!(rack_model("bayesian:1e2").is_err() && rack_model("bayesian:0").is_err());
}

#[test]
#[ignore = "needs CRAB_TEST_DATA"]
fn ndjson_refuses_an_off_schema_rack_model_and_reports_endgame_depth_as_siu() {
    let _serial = serial();
    let Some(dir) = data_dir() else { return };
    let msgs = ndjson(&opts(&dir), &[
        r#"{"cmd":"set","rack_model":"bayesian:1e2"}"#,
        r#"{"cmd":"set"}"#,
        &format!(r#"{{"cmd":"position","cgp":"{T23}"}}"#),
        r#"{"cmd":"go","max_level":0,"top":1000}"#,
    ]);
    assert_eq!(of_type(&msgs, "error")[0]["code"], "bad-option", "{msgs:?}");
    assert_eq!(of_type(&msgs, "settings")[0]["rack_model"], "bayesian:3", "unchanged: {msgs:?}");
    let best = of_type(&msgs, "bestmove");
    for l in best[0]["lines"].as_array().unwrap() {
        let d = l["depth"].as_u64().unwrap();
        if l["valued"] == true { assert!(d >= 1, "{l}") } else { assert_eq!(d, 0, "{l}") }
    }
}

#[test]
fn board_runs_never_wrap() {
    let _serial = serial();
    let kwg_free = |board: &str| position::parse_board_for_test(board);
    let rows = |first: &str| std::iter::once(first.to_string()).chain(std::iter::repeat_n("15".to_string(), 14)).collect::<Vec<_>>().join("/");
    assert!(kwg_free(&rows("15")).is_ok());
    assert!(kwg_free(&rows("18446744073709551631")).is_err());
    assert!(kwg_free(&rows("16")).is_err());
}

#[test]
#[ignore = "needs CRAB_TEST_DATA"]
fn the_hybrid_opening_snapshot_is_the_unvalued_field() {
    let _serial = serial();
    // Before the first search finishes the hybrid shows
    // its field, every line unvalued with the static fallback.
    let Some(dir) = data_dir() else { return };
    let data = Data::find(Some(&dir), "NWL23").unwrap();
    let pos = Position::from_cgp(T7, &data.kwg).unwrap();
    let r = hybrid::unsearched(&data, &pos, &[], 64, Instant::now());
    assert_eq!(r.lines.len(), 64);
    assert!(r.stop.is_none());
    for l in &r.lines {
        assert_eq!((l.worlds, l.win), (0, 0.5));
        assert_eq!(l.spread - f64::from(63 - 156), f64::from(l.equity));
    }
}

#[test]
#[ignore = "needs CRAB_TEST_DATA"]
fn the_repl_table_shows_also_moves_wherever_they_rank() {
    let _serial = serial();
    // `also` outside multipv.
    let Some(dir) = data_dir() else { return };
    let buf = Buffer::default();
    let out: Sink = Arc::new(Mutex::new(Box::new(buf.clone())));
    let lines = vec![format!("cgp {T7}"), "sim worlds 4 multipv 1 only pass 10F.Y(I)N also pass".to_string()];
    repl::serve(Box::new(lines.into_iter()), &opts(&dir), out, false).unwrap();
    let text = buf.text();
    let table = &text[text.rfind(" level ").unwrap()..];
    let rows = table.lines().filter(|l| l.starts_with("  1 ") || l.starts_with("  2 ")).count();
    assert_eq!(rows, 2, "{text}");
}

/// t22 after B's pass, with only B's D known (sixth check).
const BAG3_GCG: &str = "#player1 A A\n#player2 B B\n#lexicon NWL23\n>A: ADETTT? 8F TATTlED +68 68\n>B: EEEFINU 7G FEU +25 25\n>A: DGNQRTU K7 G.RUND +16 84\n>B: AEEINOR L11 OE +12 37\n>A: AINOQRT G7 ..QIR +27 111\n>B: AEEIJNR 11C INJE.A +26 63\n>A: ANOOSTU 12C TOONS +45 156\n>B: AENRTVY 10F Y.N +30 93\n>A: AEIKORU M9 AUREI +19 175\n>B: AEHIRTV N10 HIT +36 129\n>A: AEIKOSU O11 ASKOI +42 217\n>B: AADENRV C10 V..A +14 143\n>A: EGILLOU 14A GULL +18 235\n>B: ADEFMNR A11 FAD.E +33 176\n>A: EEIMOOP 6H MOP +21 256\n>B: CILMNRZ J2 CRIM. +17 193\n>A: EEGIIOY L4 GEOI. +17 273\n>B: HILNTWZ 2J .HINTZ +40 233\n>A: CEEEIRY E11 ..EY +23 296\n>B: AELLSWX J8 .AX +52 285\n>A: ACEEIRW O1 C.AR +48 344\n>B: EELLPSW 1F PLEWS +42 327\n>A: BBEEIOW - +0 344\n#rack2 D\n";

#[test]
#[ignore = "needs CRAB_TEST_DATA"]
fn a_partial_rack_is_refused_the_same_through_every_interface() {
    let _serial = serial();
    // Sixth check: one table of partial racks, every interface. A listing
    // shows the known tiles' moves (an exchange only with seven or more in
    // the true bag); every search and play refuses with no-rack.
    let Some(dir) = data_dir() else { return };
    let empty_d = "15/15/15/15/15/15/15/15/15/15/15/15/15/15/15 D/ 0/0 0 -lex NWL23".to_string();
    // The GCG's position as NDJSON reads it, and its exported CGP.
    let msgs = ndjson(&opts(&dir), &[&serde_json::json!({"cmd":"position","gcg":BAG3_GCG,"turn":24}).to_string()]);
    let gcg_pos = of_type(&msgs, "position");
    assert_eq!(gcg_pos.len(), 1, "{msgs:?}");
    assert_eq!(gcg_pos[0]["bag"], 3, "{}", gcg_pos[0]);
    let gcg_cgp = gcg_pos[0]["cgp"].as_str().unwrap().to_string();
    let t22d = T22.replace("BBEEIOW/DELNORS", "BBEEIOW/D");
    let saved = siu(&[&format!("position cgp {t22d} moves pass rack.D"), "x-crab-cgp"]);
    let saved = saved.lines().rev().find(|l| l.contains(" D/BBEEIOW ")).unwrap_or_else(|| panic!("{saved}")).to_string();
    // Seventh check: WEBBIE(R) then SOLDER empty the bag; the mover kept O
    // and drew three, so the history fixes their rack at four tiles.
    let sized = siu(&[&format!("position cgp {T22} moves 3D.WEBBIE(R) 15E.SOLDER"), "x-crab-cgp"]);
    let sized = sized.lines().rev().find(|l| l.contains(" O/N ")).unwrap_or_else(|| panic!("{sized}")).to_string();
    assert!(sized.ends_with(" -x-crab-rack-size 4"), "{sized}");
    let gcg_sized = BAG3_GCG.replace(">A: BBEEIOW - +0 344\n#rack2 D\n", ">A: BBEEIOW 3D WEBBIE. +18 362\n>B: DELNORS 15E SOLDER +36 363\n#rack1 O\n");
    let msgs = ndjson(&opts(&dir), &[&serde_json::json!({"cmd":"position","gcg":gcg_sized,"turn":25}).to_string()]);
    let gcg_sized_cgp = of_type(&msgs, "position")[0]["cgp"].as_str().unwrap_or_else(|| panic!("{msgs:?}")).to_string();
    assert!(gcg_sized_cgp.contains(" -x-crab-rack-size 4"), "{gcg_sized_cgp}");
    // (case, CGP, SIU suffix, REPL rack command, bag)
    let cases: Vec<(&str, String, &str, Option<&str>, usize)> = vec![
        ("empty board, D/", empty_d.clone(), "", None, 86),
        ("t22 GCG, pass, #rack2 D", gcg_cgp.clone(), "", None, 3),
        ("reloaded D/BBEEIOW, rack D", saved.clone(), " moves rack.D", Some("rack D"), 3),
        ("moves fix four tiles, rack O", sized.clone(), " moves rack.O", Some("rack O"), 0),
        ("GCG fixes four tiles, #rack1 O", gcg_sized_cgp.clone(), "", None, 0),
    ];
    for (case, cgp, suffix, rack, bag) in &cases {
        let exchanges = *bag >= 7;
        // SIU: gen lists; auto and sim refuse. Then the CGP it exports.
        let out = siu(&[&format!("position cgp {cgp}{suffix}"), "go gen top 60", "go auto movetime 50", "go sim movetime 50", "x-crab-cgp"]);
        let check_siu = |what: &str, out: &str| {
            assert_eq!(out.matches("info string error bad-position no-rack").count(), 2, "{case}, {what}:\n{out}");
            assert_eq!(count(out, "bestmove"), 1, "{case}, {what}:\n{out}");
            assert!(out.contains("info gen move"), "{case}, {what}:\n{out}");
            assert_eq!(out.contains("info gen move ex.D "), exchanges, "{case}, {what}:\n{out}");
        };
        check_siu("SIU", &out);
        let exported = out.lines().rev().find(|l| l.contains('/') && !l.starts_with("info") && !l.starts_with("bestmove")).unwrap_or_else(|| panic!("{case}: {out}")).to_string();
        let again = siu(&[&format!("position cgp {exported}"), "go gen top 60", "go auto movetime 50", "go sim movetime 50"]);
        check_siu("SIU round trip", &again);
        // NDJSON: gen lists; go and play refuse.
        let pos = if *case == "t22 GCG, pass, #rack2 D" {
            serde_json::json!({"cmd":"position","gcg":BAG3_GCG,"turn":24}).to_string()
        } else if *case == "GCG fixes four tiles, #rack1 O" {
            serde_json::json!({"cmd":"position","gcg":gcg_sized,"turn":25}).to_string()
        } else {
            serde_json::json!({"cmd":"position","cgp":exported.clone()}).to_string()
        };
        let msgs = ndjson(&opts(&dir), &[&pos, r#"{"cmd":"gen","top":60}"#, r#"{"cmd":"go","movetime":50}"#, r#"{"cmd":"play","movetime":50}"#]);
        let text: String = msgs.iter().map(|m| m.to_string() + "\n").collect();
        assert_eq!(of_type(&msgs, "position")[0]["bag"], *bag, "{case}: {text}");
        let errors = of_type(&msgs, "error");
        assert_eq!(errors.len(), 2, "{case}: {text}");
        assert!(errors.iter().all(|e| e["message"].as_str().unwrap().starts_with("no-rack")), "{case}: {text}");
        assert!(of_type(&msgs, "turn").is_empty() && of_type(&msgs, "bestmove").is_empty(), "{case}: {text}");
        let listed = &of_type(&msgs, "gen")[0]["moves"];
        assert!(!listed.as_array().unwrap().is_empty(), "{case}: {text}");
        assert_eq!(listed.as_array().unwrap().iter().any(|m| m["move"] == "ex.D"), exchanges, "{case}: {text}");
        // REPL: gen lists; sim and play refuse.
        let buf = Buffer::default();
        let out: Sink = Arc::new(Mutex::new(Box::new(buf.clone())));
        let mut lines = vec![format!("cgp {cgp}")];
        lines.extend(rack.map(String::from));
        lines.extend(["gen 60".to_string(), "sim 50".to_string(), "play 50".to_string()]);
        repl::serve(Box::new(lines.into_iter()), &opts(&dir), out, false).unwrap();
        let text = buf.text();
        assert_eq!(text.matches("no-rack").count(), 2, "{case}, REPL:\n{text}");
        assert!(text.contains("  #  move"), "{case}, REPL:\n{text}");
        // The bot refuses.
        let buf = Buffer::default();
        let out: Sink = Arc::new(Mutex::new(Box::new(buf.clone())));
        bot::serve(Box::new(vec![format!("mc 20 {bag} {exported}")].into_iter()), &opts(&dir), out).unwrap();
        let text = buf.text();
        assert_eq!(text.matches("no-rack").count(), 1, "{case}, bot:\n{text}");
        // An endgame refuses too.
        if *bag == 0 {
            let out = siu(&[&format!("position cgp {exported}"), "go endgame"]);
            assert_eq!(out.matches("no-rack").count(), 1, "{case}, endgame:\n{out}");
        }
    }
    // The bot's history form: t23, SOLDER, then the mover's O: the
    // history fixes four tiles, so it refuses; REPL endgame says no-rack
    // first on a partial rack.
    let buf = Buffer::default();
    let out: Sink = Arc::new(Mutex::new(Box::new(buf.clone())));
    bot::serve(Box::new(vec![format!("mc 20 0 {T23}|15E SOLDER|O")].into_iter()), &opts(&dir), out).unwrap();
    assert_eq!(buf.text().matches("no-rack").count(), 1, "bot history:\n{}", buf.text());
    let buf = Buffer::default();
    let out: Sink = Arc::new(Mutex::new(Box::new(buf.clone())));
    let lines = vec![format!("cgp {empty_d}"), "endgame 100".to_string(), format!("cgp {sized}"), "endgame 100".to_string()];
    repl::serve(Box::new(lines.into_iter()), &opts(&dir), out, false).unwrap();
    assert_eq!(buf.text().matches("no-rack").count(), 2, "REPL endgame:\n{}", buf.text());
    // Completing the rack as it is (AOV?) is accepted and proves 4A.ArVO.
    let out = siu(&[&format!("position cgp {T22} moves 3D.WEBBIE(R) 15E.SOLDER rack.AOV?"), "go endgame"]);
    assert!(out.contains("bestmove 4A.ArVO"), "{out}");
    // Eighth check: a rack larger than the history allows is refused, for
    // either seat, never clamped. overB.gcg gives B (one tile) NO.
    let over_b = "#player1 A A\n#player2 B B\n#lexicon NWL23\n>A: ADETTT? 8F TATTlED +68 68\n>B: EEEFINU 7G FEU +25 25\n>A: DGNQRTU K7 G.RUND +16 84\n>B: AEEINOR L11 OE +12 37\n>A: AINOQRT G7 ..QIR +27 111\n>B: AEEIJNR 11C INJE.A +26 63\n>A: ANOOSTU 12C TOONS +45 156\n>B: AENRTVY 10F Y.N +30 93\n>A: AEIKORU M9 AUREI +19 175\n>B: AEHIRTV N10 HIT +36 129\n>A: AEIKOSU O11 ASKOI +42 217\n>B: AADENRV C10 V..A +14 143\n>A: EGILLOU 14A GULL +18 235\n>B: ADEFMNR A11 FAD.E +33 176\n>A: EEIMOOP 6H MOP +21 256\n>B: CILMNRZ J2 CRIM. +17 193\n>A: EEGIIOY L4 GEOI. +17 273\n>B: HILNTWZ 2J .HINTZ +40 233\n>A: CEEEIRY E11 ..EY +23 296\n>B: AELLSWX J8 .AX +52 285\n>A: ACEEIRW O1 C.AR +48 344\n>B: EELLPSW 1F PLEWS +42 327\n>A: BBEEIOW 3D WEBBIE. +18 362\n>B: DELNORS 15E SOLDER +36 363\n>A: AOV? - +0 362\n#rack2 NO\n";
    let over_a = over_b.replace(">A: AOV? - +0 362\n#rack2 NO\n", "#rack1 AOV?\n#rack2 NO\n");
    for (what, gcg, turn) in [("mover", over_b.to_string(), 26), ("opponent", over_a.clone(), 25)] {
        let msgs = ndjson(&opts(&dir), &[&serde_json::json!({"cmd":"position","gcg":gcg,"turn":turn}).to_string(), r#"{"cmd":"go","movetime":100}"#]);
        let errors = of_type(&msgs, "error");
        // The mover's: rack-too-big. The opponent's NO cannot even be
        // dealt from A's view (A holds the other O): bad-tiles. Both are
        // bad-position, refused before anything is searched.
        assert!(errors.first().is_some_and(|e| e["code"] == "bad-position"), "{what}: {msgs:?}");
        if what == "mover" {
            assert!(errors[0]["message"].as_str().unwrap().contains("rack-too-big"), "{msgs:?}");
        }
        assert!(of_type(&msgs, "bestmove").is_empty() && of_type(&msgs, "position").is_empty(), "{what}: {msgs:?}");
    }
    // The real racks load and prove: B's N, A's AOV?.
    let msgs = ndjson(&opts(&dir), &[&serde_json::json!({"cmd":"position","gcg":over_b.replace("#rack2 NO", "#rack2 N"),"turn":26}).to_string(), r#"{"cmd":"go","movetime":500}"#]);
    assert_eq!(of_type(&msgs, "bestmove").len(), 1, "{msgs:?}");
    // rack. and a marked CGP with more tiles than the history allows.
    // Eighth check 1: a rack in the move text, five where the history
    // leaves four. Eighth check 2: markers that no game could produce.
    let t22a = T22.replace("BBEEIOW/DELNORS", "BBEEIOW/");
    let t22b = T22.replace("BBEEIOW/DELNORS", "B/");
    let out = siu(&[
        &format!("position cgp {T22} moves 3D.WEBBIE(R) 15E.SOLDER rack.AOV?E"),
        &format!("position cgp {}", sized.replace(" O/N ", " AOV?E/N ")),
        &format!("position cgp {t22a} moves 3D.WEBBIE(R) 15E.SOLDER D3.(W)O.ANOV? pass"),
        &format!("position cgp {t22b} -x-crab-rack-size 1"),
        &format!("position cgp {t22b} -x-crab-rack-size 0"),
        &format!("position cgp {t22b} -x-crab-rack-size 8"),
        &format!("position cgp {} -x-crab-rack-size 1", T22.replace("BBEEIOW/DELNORS", "BB/")),
        &format!("position cgp {}", sized.replace("rack-size 4", "rack-size 7")),
    ]);
    // Each refusal by its exact code and reason: a rack over its size is
    // rack-too-big from every source; an impossible marker is named.
    let errors: Vec<&str> = out.lines().filter(|l| l.starts_with("info string error")).collect();
    assert_eq!(errors.len(), 8, "{out}");
    let expect = [
        "info string error bad-position rack-too-big",
        "info string error bad-position rack-too-big",
        "info string error bad-position rack-too-big",
        "info string error bad-position the mover holds 1 tiles with",
        "info string error bad-position x-crab-rack-size 0",
        "info string error bad-position x-crab-rack-size 8",
        "info string error bad-position rack-too-big",
        "info string error bad-position the racks hold",
    ];
    for (e, want) in errors.iter().zip(expect) {
        assert!(e.starts_with(want), "{e:?} should start {want:?}\n{out}");
    }
    let out = siu(&[&format!("position cgp {t22b} -x-crab-rack-size 1"), "go gen top 60", "go sim movetime 50"]);
    assert!(!out.contains("ex.B") && !out.contains("bestmove"), "{out}");
    let msgs = ndjson(&opts(&dir), &[&serde_json::json!({"cmd":"position","cgp":sized.replace(" O/N ", " AOV?E/N ")}).to_string()]);
    assert_eq!(of_type(&msgs, "error").len(), 1, "{msgs:?}");
    // A goes out with 4A.ArVO from t24 (AOV?/N). The game is
    // over on every path: SIU moves, its export and reload, a GCG, NDJSON
    // play and the bot's history form.
    let t24 = sized.replace(" O/N ", " AOV?/N ");
    let out = siu(&[&format!("position cgp {t24} moves 4A.ArVO"), "x-crab-cgp", "go gen top 5", "go endgame movetime 200", "go auto movetime 50"]);
    let over = out.lines().find(|l| l.starts_with("15/") || l.contains(" -x-crab-opponent-rack-size 0")).unwrap_or_else(|| panic!("{out}")).to_string();
    assert!(over.ends_with(" -x-crab-opponent-rack-size 0"), "{over}");
    assert_eq!(out.matches("info string error bad-position game-over:").count(), 3, "{out}");
    assert_eq!(count(&out, "bestmove"), 0, "{out}");
    let again = siu(&[&format!("position cgp {over}"), "go gen top 5", "go endgame movetime 200"]);
    assert_eq!(again.matches("info string error bad-position game-over:").count(), 2, "{again}");
    // The scores give ArVO's points for the GCG.
    let fields: Vec<&str> = over.split_whitespace().collect();
    let total: i32 = fields[2].split('/').nth(1).unwrap().parse().unwrap();
    let gcg_out = gcg_sized.replace("#rack1 O\n", &format!(">A: AOV? 4A ArVO +{} {total}\n#rack2 N\n", total - 362));
    let msgs = ndjson(&opts(&dir), &[
        &serde_json::json!({"cmd":"position","gcg":gcg_out,"turn":26}).to_string(),
        r#"{"cmd":"gen","top":5}"#, r#"{"cmd":"go","movetime":200}"#, r#"{"cmd":"play","movetime":50}"#,
        &serde_json::json!({"cmd":"position","cgp":over}).to_string(), r#"{"cmd":"play","movetime":50}"#,
    ]);
    assert_eq!(of_type(&msgs, "position").len(), 2, "{msgs:?}");
    let errors = of_type(&msgs, "error");
    assert_eq!(errors.len(), 4, "{msgs:?}");
    assert!(errors.iter().all(|e| e["code"] == "game-over"), "{msgs:?}");
    assert!(of_type(&msgs, "turn").is_empty() && of_type(&msgs, "bestmove").is_empty(), "{msgs:?}");
    let buf = Buffer::default();
    let out: Sink = Arc::new(Mutex::new(Box::new(buf.clone())));
    bot::serve(Box::new(vec![format!("mc 20 0 {t24}|4A ArVO|N")].into_iter()), &opts(&dir), out).unwrap();
    assert_eq!(buf.text().matches("game-over").count(), 1, "bot history:\n{}", buf.text());
    // After WEBBIE(R), SOLDER and a pass, B holds
    // one tile (N). The export keeps the size, and a CGP's own rack fixes
    // it for rack., marker or not.
    let out = siu(&[&format!("position cgp {T22} moves 3D.WEBBIE(R) 15E.SOLDER pass"), "x-crab-cgp"]);
    let one = out.lines().rev().find(|l| l.contains(" N/O ")).unwrap_or_else(|| panic!("{out}")).to_string();
    assert!(one.ends_with(" -x-crab-rack-size 1"), "{one}");
    let bare_one = one.trim_end_matches(" -x-crab-rack-size 1").to_string();
    for cgp in [&one, &bare_one] {
        let out = siu(&[&format!("position cgp {cgp} moves rack.AN"), "go endgame movetime 200", &format!("position cgp {cgp}"), "go endgame movetime 2000"]);
        assert!(out.contains("info string error bad-position rack-too-big"), "{cgp}\n{out}");
        assert!(out.contains("bestmove 7K.(GI)N"), "{cgp}\n{out}");
        assert_eq!(count(&out, "bestmove"), 1, "{cgp}\n{out}");
        let msgs = ndjson(&opts(&dir), &[&serde_json::json!({"cmd":"position","cgp":cgp}).to_string(), r#"{"cmd":"go","movetime":500}"#]);
        assert_eq!(of_type(&msgs, "bestmove")[0]["lines"][0]["move"], "7K.(GI)N", "{msgs:?}");
    }
    let buf = Buffer::default();
    let out: Sink = Arc::new(Mutex::new(Box::new(buf.clone())));
    let lines = vec![format!("cgp {bare_one}"), "rack AN".to_string()];
    repl::serve(Box::new(lines.into_iter()), &opts(&dir), out, false).unwrap();
    assert!(buf.text().contains("bad-position rack-too-big"), "REPL rack AN:\n{}", buf.text());
    // A repeated marker, and known opponent tiles
    // beyond what the marked size leaves them.
    let five = sized.trim_end_matches(" -x-crab-rack-size 4").to_string();
    let out = siu(&[
        &format!("position cgp {five} -x-crab-rack-size 4 -x-crab-rack-size 1"),
        &format!("position cgp {five} -x-crab-rack-size 4 -x-crab-rack-size 4"),
        &format!("position cgp {} -x-crab-rack-size 4", five.replace(" O/N ", " O/AN ")),
        &format!("position cgp {} -x-crab-rack-size 4", five.replace(" O/N ", " O/ANV? ")),
        &format!("position cgp {} -x-crab-rack-size 5", five.replace(" O/N ", " O/AN ")),
        &format!("position cgp {over} -x-crab-opponent-rack-size 0"),
    ]);
    let errors: Vec<&str> = out.lines().filter(|l| l.starts_with("info string error")).collect();
    assert_eq!(errors.len(), 6, "{out}");
    for (e, want) in errors.iter().zip([
        "info string error bad-position x-crab-rack-size given twice",
        "info string error bad-position x-crab-rack-size given twice",
        "info string error bad-position rack-too-big: the opponent's known tiles",
        "info string error bad-position",
        "info string error bad-position",
        "info string error bad-position x-crab-opponent-rack-size given twice",
    ]) {
        assert!(e.starts_with(want), "{e:?} should start {want:?}\n{out}");
    }
    let msgs = ndjson(&opts(&dir), &[&serde_json::json!({"cmd":"position","cgp":format!("{} -x-crab-rack-size 4", five.replace(" O/N ", " O/AN "))}).to_string()]);
    assert!(of_type(&msgs, "error").first().is_some_and(|e| e["code"] == "bad-position"), "{msgs:?}");
    // Tenth check: the bare export of that finished game (N/, bag 0, every
    // unseen tile on the mover's rack) is over by Macondo's convention, and
    // exports with the zero marker.
    // Eleventh check: bare means no marker in the input at all, and also the
    // first four CGP fields alone.
    let bare_over = over.split(" -x-crab-").next().unwrap().to_string();
    assert!(!bare_over.contains("-x-crab"), "{bare_over}");
    let four = bare_over.split(' ').take(4).collect::<Vec<_>>().join(" ");
    for bare in [&bare_over, &four] {
        let out = siu(&[&format!("position cgp {bare}"), "go gen top 5", "go endgame movetime 200", "x-crab-cgp"]);
        assert_eq!(out.matches("info string error bad-position game-over:").count(), 2, "{bare}\n{out}");
        // The same export as the marked form: N fixes the mover's size 1.
        assert!(out.lines().any(|l| l == over), "{bare}\n{out}");
    }
    // No turn after the end: the bot's history past six scoreless turns, a
    // GCG pass after A went out, and a seventh GCG pass.
    let buf = Buffer::default();
    let out: Sink = Arc::new(Mutex::new(Box::new(buf.clone())));
    let six_t24 = t24.replacen(" 362/363 0 ", " 362/363 6 ", 1);
    bot::serve(Box::new(vec![format!("mc 20 0 {six_t24}|D3 .O|N")].into_iter()), &opts(&dir), out).unwrap();
    assert!(buf.text().contains("game-over"), "bot history past the end:\n{}", buf.text());
    let data = Data::find(Some(&dir), "NWL23").unwrap();
    let after_out = gcg_out.replace("#rack2 N\n", &format!(">B: N - +0 363\n"));
    let e = position::load_gcg(&after_out, &data.kwg).map(|_| ()).unwrap_err();
    assert!(format!("{e:#}").starts_with("bad-position game-over:"), "{e:#}");
    let seven = "#player1 A A\n#player2 B B\n".to_string() + &">A: AEINRST - +0 0\n>B: AEINRST - +0 0\n".repeat(3) + ">A: AEINRST - +0 0\n";
    let e = position::load_gcg(&seven, &data.kwg).map(|_| ()).unwrap_err();
    assert!(format!("{e:#}").starts_with("bad-position game-over:"), "{e:#}");
    // Tenth check: a turn-loss flag on the move that goes out ends the
    // game there (no lost turn, no mover size 0 exported).
    let out = siu(&[&format!("position cgp {t24} moves 4A.ArVO.AOV?.0.1"), "x-crab-cgp", "go gen top 1"]);
    let exported = out.lines().find(|l| l.contains(" -x-crab-")).unwrap_or_else(|| panic!("{out}"));
    assert!(exported.ends_with(" -x-crab-opponent-rack-size 0") && !exported.contains("rack-size 0 -") && !exported.contains(" -x-crab-rack-size 0"), "{exported}");
    assert_eq!(out.matches("info string error bad-position game-over:").count(), 1, "{out}");
    // One code for a rack over seven, from every source.
    // Eleventh check: also a rack given with a placement or an exchange, and
    // a known four-tile rack given as five in move text (capacity first).
    let out = siu(&[
        &format!("position cgp {T7} moves rack.AENRTVYU"),
        &format!("position cgp {T7} moves 10F.Y(I)N.AENRTVYU"),
        &format!("position cgp {T7} moves ex.Y.AENRTVYU"),
        &format!("position cgp {} moves D3.(W)O.ANOV?", sized.replace(" O/N ", " AOV?/N ")),
    ]);
    let errors: Vec<&str> = out.lines().filter(|l| l.starts_with("info string error")).collect();
    assert_eq!(errors.len(), 4, "{out}");
    assert!(errors.iter().all(|e| e.starts_with("info string error bad-position rack-too-big")), "{out}");
    let buf = Buffer::default();
    let sink: Sink = Arc::new(Mutex::new(Box::new(buf.clone())));
    repl::serve(Box::new(vec![format!("cgp {T7}"), "rack AEINRSTU".to_string()].into_iter()), &opts(&dir), sink, false).unwrap();
    assert!(buf.text().contains("bad-position rack-too-big"), "REPL:\n{}", buf.text());
    // An initially empty rack: once given whole, its size is fixed.
    let unknown = t24.replace(" AOV?/N ", " /N ").replace(" -x-crab-rack-size 4", "");
    let out = siu(&[&format!("position cgp {unknown} moves rack.O"), "x-crab-cgp"]);
    assert!(out.lines().any(|l| l.contains(" O/N ") && l.ends_with(" -x-crab-rack-size 1")), "{out}");
    let buf = Buffer::default();
    let sink: Sink = Arc::new(Mutex::new(Box::new(buf.clone())));
    repl::serve(Box::new(vec![format!("cgp {unknown}"), "rack O".to_string(), "rack AOV?".to_string()].into_iter()), &opts(&dir), sink, false).unwrap();
    assert!(buf.text().contains("bad-position rack-too-big"), "REPL rack O then AOV?:\n{}", buf.text());
    // A bare bag-0 CGP keeps Macondo's convention: the mover's rack is
    // whole and the opponent holds the rest, so endgames are accepted.
    let bare = sized.trim_end_matches(" -x-crab-rack-size 4").to_string();
    let out = siu(&[&format!("position cgp {bare}"), "go endgame", &format!("position cgp {T23}"), "go endgame"]);
    assert_eq!(count(&out, "bestmove"), 2, "{out}");
    assert!(!out.contains("no-rack"), "{out}");
    let msgs = ndjson(&opts(&dir), &[&serde_json::json!({"cmd":"position","cgp":bare}).to_string(), r#"{"cmd":"go","movetime":200}"#]);
    assert_eq!(of_type(&msgs, "bestmove").len(), 1, "{msgs:?}");
}

#[test]
#[ignore = "needs CRAB_TEST_DATA"]
fn macondo_gui_known_moves_lists_the_known_tiles() {
    let _serial = serial();
    // Macondo's desktop app, gui/game_test.go TestKnownMoves: WIND at 8G,
    // only OOX of the rack known. gen lists exactly the legal moves of OOX
    // with the true bag (exchanges included); a search refuses.
    let Some(dir) = data_dir() else { return };
    let cgp = "15/15/15/15/15/15/15/6WIND5/15/15/15/15/15/15/15 OOX/ 0/16 0 lex NWL23; ld english;";
    let out = siu(&[&format!("position cgp {cgp}"), "go gen top 1000", "go auto movetime 50"]);
    assert_eq!(out.matches("no-rack").count(), 1, "{out}");
    let listed: std::collections::BTreeSet<String> = out.lines().filter_map(|l| l.strip_prefix("info gen move ")).map(|l| l.split_whitespace().next().unwrap().to_string()).collect();
    let data = Data::find(Some(&dir), "NWL23").unwrap();
    let pos = Position::from_cgp(cgp, &data.kwg).unwrap();
    // 100 tiles less WIND, the mover's seven (four unknown) and the
    // opponent's seven.
    let bag = pos.bag().unwrap();
    assert_eq!(bag, 82);
    let mut rack = [0u8; 27];
    for c in "OOX".bytes() { rack[usize::from(c - b'A')] += 1; }
    let expected: std::collections::BTreeSet<String> = crab_core::movegen::generate(&data.kwg, &pos.scalar(), &[rack], bag)
        .into_iter().map(|m| position::siu_move(m.action, &pos.board)).collect();
    assert_eq!(listed, expected);
    for m in ["ex.OOX", "ex.X", "ex.O", "ex.OX", "ex.OO", "pass"] {
        assert!(listed.contains(m), "{m}: {listed:?}");
    }
    // Every placement lays at most the three known tiles (through tiles in
    // parentheses are the board's).
    let laid = |m: &str| {
        let word = m.split_once('.').map_or("", |(_, w)| w);
        let mut depth = 0;
        word.chars().filter(|&c| { if c == '(' { depth += 1 } else if c == ')' { depth -= 1 } depth == 0 && c.is_ascii_uppercase() }).count()
    };
    assert!(listed.iter().all(|m| m.starts_with("ex.") || m == "pass" || laid(m) <= 3), "{listed:?}");
}

#[test]
#[ignore = "needs CRAB_TEST_DATA"]
fn a_late_search_answers_with_its_published_leader() {
    let _serial = serial();
    // Anytime answer: a search whose result comes after the deadline (held
    // here past it, as a loaded scheduler can) is answered on time with the
    // leader it published as it went, not the best static move, and the
    // session counts it. A result that comes in time is the search's own.
    // The midgame race (T7, bag 56) and the empty-bag solver (T23).
    let Some(dir) = data_dir() else { return };
    for (cgp, source) in [(T7, "race"), (T23, "endgame")] {
        let live = Live::start(&dir);
        live.send(&format!("position cgp {cgp}"));
        live.send("isready");
        live.wait_for("readyok", 1, Duration::from_secs(60));
        let from = live.buf.len();
        super::RETURN_DELAY_MS.store(600, Ordering::Relaxed);
        let (over, _) = timed_go(&live, "go auto movetime 300", 300);
        super::RETURN_DELAY_MS.store(0, Ordering::Relaxed);
        let late = live.buf.text()[from..].to_string();
        // The held search is an orphan until its delay ends; the next turn
        // waits for it within its own grant.
        std::thread::sleep(Duration::from_millis(700));
        let from = live.buf.len();
        timed_go(&live, "go auto movetime 1500", 1500);
        let next = live.buf.text()[from..].to_string();
        assert!(over < Duration::from_millis(100), "{source}: answered {over:?} past the deadline\n{late}");
        assert_eq!(count(&late, "bestmove"), 1, "{late}");
        assert!(late.contains(&format!("x-crab-partial the search's leader at the deadline: source={source} rounds=")), "{late}");
        assert!(late.contains("partial=1 overran=0"), "{late}");
        assert!(!late.contains("static-fallback") && late.contains(&format!("x-crab-player={CHAMPION}")), "{late}");
        assert!(!late.contains("info string error"), "{late}");
        assert!(!next.contains("static-fallback") && count(&next, "bestmove") == 1, "{next}");
    }
}

#[test]
#[ignore = "needs CRAB_TEST_DATA"]
fn an_impossible_last_move_keeps_the_turn_clock() {
    let _serial = serial();
    // A phony that stood (qz, off the lexicon) leaves no rack
    // that could have played it. Past the score cap the root stops scoring
    // and keeps its clock, and the known-tile turn still says why.
    let Some(dir) = data_dir() else { return };
    crab_arena::weights::register_racknet();
    let gate = std::env::var("CRAB_TIMING_GATE").is_ok_and(|v| v == "1");
    let gcg = "#player1 A A\n#player2 B B\n>A: ABCDE?? 8H qz +0 0\n#rack2 AEINRST\n#rack1 B\n";
    let (tx, rx) = mpsc::channel::<String>();
    let buf = Buffer::default();
    let out: Sink = Arc::new(Mutex::new(Box::new(buf.clone())));
    let o = opts(&dir);
    let h = std::thread::spawn(move || json::serve(Box::new(rx.into_iter()), &o, out).unwrap());
    let wait = |n: usize, what: &str| {
        let start = Instant::now();
        while buf.text().matches(what).count() < n {
            assert!(start.elapsed() < Duration::from_secs(60), "{}", buf.text());
            std::thread::sleep(Duration::from_millis(1));
        }
    };
    tx.send(r#"{"cmd":"set","threads":4}"#.into()).unwrap();
    tx.send(serde_json::json!({"cmd":"position","gcg":gcg,"turn":2}).to_string()).unwrap();
    tx.send(r#"{"cmd":"isready"}"#.into()).unwrap();
    wait(1, "readyok");
    let sent = Instant::now();
    tx.send(r#"{"cmd":"play","movetime":5000}"#.into()).unwrap();
    wait(1, r#""type":"turn""#);
    let took = sent.elapsed();
    drop(tx);
    h.join().unwrap();
    let text = buf.text();
    let turn = text.lines().map(|l| serde_json::from_str::<serde_json::Value>(l).unwrap()).find(|m| m["type"] == "turn").unwrap();
    // The strict bound is the release gate (CRAB_TIMING_GATE, a quiet
    // machine). Beside other work only the suite's sanity bound holds: the
    // known-tile analysis has no watchdog of its own, and under heavy outside
    // load its last wave ends late on main too (5.21 s seen at 91-97% load).
    assert!(took < Duration::from_millis(if gate { 5_010 } else { 6_000 }), "answered in {took:?}\n{turn}");
    assert_eq!(turn["engine"], "anytime-analysis", "{turn}");
    assert!(turn["trace"].as_str().unwrap().contains(crab_core::belief::snis::IMPOSSIBLE_LAST_MOVE), "{turn}");
    assert!(turn["notice"].as_str().unwrap_or("").starts_with(crab_core::belief::snis::IMPOSSIBLE_LAST_MOVE), "{turn}");
}

#[test]
#[ignore = "needs CRAB_TEST_DATA"]
fn an_impossible_last_move_reaches_every_answer() {
    let _serial = serial();
    // The player's own turn on a phony that stood (opponent
    // tiles unknown) says the last move was impossible, whether it answers
    // with its search's result or, held past its deadline, with the leader
    // it published.
    let Some(dir) = data_dir() else { return };
    crab_arena::weights::register_racknet();
    let gcg = "#player1 A A\n#player2 B B\n>A: ABCDE?? 8H qz +0 0\n#rack2 AEINRST\n";
    let (tx, rx) = mpsc::channel::<String>();
    let buf = Buffer::default();
    let out: Sink = Arc::new(Mutex::new(Box::new(buf.clone())));
    let o = opts(&dir);
    let h = std::thread::spawn(move || json::serve(Box::new(rx.into_iter()), &o, out).unwrap());
    let wait = |n: usize, what: &str| {
        let start = Instant::now();
        while buf.text().matches(what).count() < n {
            assert!(start.elapsed() < Duration::from_secs(60), "{}", buf.text());
            std::thread::sleep(Duration::from_millis(1));
        }
    };
    let turns = || buf.text().lines().map(|l| serde_json::from_str::<serde_json::Value>(l).unwrap()).filter(|m| m["type"] == "turn").collect::<Vec<_>>();
    tx.send(r#"{"cmd":"set","threads":4}"#.into()).unwrap();
    tx.send(serde_json::json!({"cmd":"position","gcg":gcg,"turn":2}).to_string()).unwrap();
    tx.send(r#"{"cmd":"isready"}"#.into()).unwrap();
    wait(1, "readyok");
    tx.send(r#"{"cmd":"play","movetime":3000}"#.into()).unwrap();
    wait(1, r#""type":"turn""#);
    // A first turn that ran past its deadline is still finishing: let it end,
    // or the held turn would rightly answer busy.
    std::thread::sleep(Duration::from_secs(3));
    super::HOLD_SEARCH.store(true, Ordering::Release);
    tx.send(r#"{"cmd":"play","movetime":3000}"#.into()).unwrap();
    wait(2, r#""type":"turn""#);
    super::HOLD_SEARCH.store(false, Ordering::Release);
    tx.send(r#"{"cmd":"isready"}"#.into()).unwrap();
    wait(2, "readyok");
    drop(tx);
    h.join().unwrap();
    let turns = turns();
    assert_eq!(turns.len(), 2, "{turns:?}");
    // The first turn answers with its own result, or under load with its
    // leader; the held one always with its leader.
    assert!(turns[1]["trace"].as_str().unwrap().starts_with("x-crab-partial"), "{}", turns[1]);
    for turn in &turns {
        let trace = turn["trace"].as_str().unwrap();
        let partial = trace.starts_with("x-crab-partial");
        assert_eq!(turn["engine"], CHAMPION, "{turn}");
        assert!(trace.contains(crab_core::belief::snis::IMPOSSIBLE_LAST_MOVE), "partial {partial}: {turn}");
        assert!(turn["notice"].as_str().unwrap_or("").starts_with(crab_core::belief::snis::IMPOSSIBLE_LAST_MOVE), "partial {partial}: {turn}");
    }
}

#[test]
fn an_impossible_last_move_is_a_turn_notice() {
    let trace = format!("crab-rounds=12 snis-leaves=300 {}", crab_core::belief::snis::IMPOSSIBLE_LAST_MOVE);
    assert_eq!(super::turn_notices(&trace), [super::impossible_last_move_notice()]);
    assert!(super::impossible_last_move_notice().starts_with("x-crab-belief-impossible-last-move "));
}

#[test]
#[ignore = "needs CRAB_TEST_DATA"]
fn a_turn_behind_a_held_search_still_answers() {
    let _serial = serial();
    // A turn always answers, once. A search held past its answer
    // (HOLD_SEARCH, until the test releases it) is an orphan that keeps the
    // player. A turn that cannot start its own search by its deadline,
    // the player's or the analyser's with the opponent's tiles known,
    // answers with the best static move and an x-crab-busy notice, not an
    // error. A turn whose clock outlasts the held search waits for it and
    // searches. Timing bounds hold under CRAB_TIMING_GATE only.
    let Some(dir) = data_dir() else { return };
    let gate = std::env::var("CRAB_TIMING_GATE").is_ok_and(|v| v == "1");
    let held = || super::HELD.load(Ordering::Acquire);
    let wait_held = |n: usize| {
        let start = Instant::now();
        while held() != n {
            assert!(start.elapsed() < Duration::from_secs(10), "{} searches held, not {n}", held());
            std::thread::sleep(Duration::from_millis(1));
        }
    };
    let live = Live::start(&dir);
    live.send(&format!("position cgp {T7}"));
    live.send("isready");
    live.wait_for("readyok", 1, Duration::from_secs(60));
    // A `go`, counted, and its answer once every `go` so far has one.
    fn go(live: &Live, goes: &mut usize, line: &str) -> (String, Duration) {
        *goes += 1;
        let from = live.buf.len();
        let sent = Instant::now();
        live.send(line);
        live.wait_for("bestmove", *goes, Duration::from_secs(30));
        let at = live.buf.bestmove_since(from).expect("a stamped bestmove");
        (live.buf.text()[from..].to_string(), at.duration_since(sent))
    }
    let mut goes = 0;
    let busy_line = format!("info string {}", super::busy_notice());
    super::HOLD_SEARCH.store(true, Ordering::Release);
    let (first, _) = go(&live, &mut goes, "go auto movetime 300");
    wait_held(1);
    assert!(first.contains("x-crab-partial") && count(&first, "bestmove") == 1, "{first}");
    // The player's turn, behind it.
    let (busy, took) = go(&live, &mut goes, "go auto movetime 5");
    assert_eq!(held(), 1, "the held search ended early");
    assert_eq!(count(&busy, "bestmove"), 1, "{busy}");
    assert!(!busy.contains("info string error"), "the turn failed:\n{busy}");
    assert!(busy.contains(&busy_line), "no busy notice:\n{busy}");
    assert!(busy.contains("info string trace the best static move: x-crab-busy ") && busy.contains("x-crab-player=static-fallback"), "{busy}");
    assert!(!gate || took < Duration::from_millis(5 + 10), "answered in {took:?}");
    // The analyser's turn, with the opponent's tiles known, behind it too.
    live.send(&format!("position cgp {T22}"));
    let (pinned, took) = go(&live, &mut goes, "go auto movetime 250");
    assert_eq!(held(), 1, "the held search ended early");
    assert_eq!(count(&pinned, "bestmove"), 1, "{pinned}");
    assert!(pinned.contains(&busy_line) && pinned.contains("x-crab-player=static-fallback") && !pinned.contains("info string error"), "{pinned}");
    assert!(!gate || (took >= Duration::from_millis(230) && took < Duration::from_millis(260)), "answered in {took:?}");
    // A 3 s turn waits for the held search: still unanswered while it is
    // held, then searched once it is released.
    live.send(&format!("position cgp {T7}"));
    goes += 1;
    let from = live.buf.len();
    live.send("go auto movetime 3000");
    std::thread::sleep(Duration::from_millis(200));
    assert!(!live.buf.has_since(from, b"bestmove"), "answered while the search was held:\n{}", &live.buf.text()[from..]);
    assert_eq!(held(), 1);
    super::HOLD_SEARCH.store(false, Ordering::Release);
    wait_held(0);
    live.wait_for("bestmove", goes, Duration::from_secs(30));
    let waited = live.buf.text()[from..].to_string();
    assert!(!waited.contains("x-crab-busy") && !waited.contains("static-fallback") && !waited.contains("info string error"), "{waited}");
    assert!(waited.contains(&format!("x-crab-player={CHAMPION}")), "{waited}");
    // Every search has ended: one answer per `go`, none late.
    live.send("isready");
    live.wait_for("readyok", 2, Duration::from_secs(30));
    std::thread::sleep(Duration::from_millis(300));
    assert_eq!(count(&live.buf.text(), "bestmove"), goes, "{}", live.buf.text());
    // The notices a trace calls for, busy first.
    assert_eq!(super::turn_notices("x x-crab-busy y x-crab-racknet-resolving"), [super::busy_notice(), super::racknet_resolving_notice()]);
    assert!(super::turn_notices("crab-rounds=12").is_empty());
}

#[test]
#[ignore = "needs CRAB_TEST_DATA"]
fn turns_answer_by_their_deadline() {
    let _serial = serial();
    // Sixth check, deadline accuracy: 50 turns each of 5, 20 and 50 ms on a
    // warm t7, the answer seen by a spinning reader. Overshoot is the time
    // past the grant; also with a per-turn thread override (its own build).
    let Some(dir) = data_dir() else { return };
    let live = Live::start(&dir);
    live.send(&format!("position cgp {T7}"));
    live.send("isready");
    live.wait_for("readyok", 1, Duration::from_secs(60));
    let mut report = String::new();
    let mut groups = Vec::new();
    for (label, extra) in [("", ""), (" threads 1", " threads 1")] {
        for ms in [5u64, 20, 50] {
            let (mut over, mut lag) = (Vec::new(), Vec::new());
            // Five warm-up turns, not counted: a new thread count builds its
            // player on the first.
            for i in 0..55 {
                let (o, l) = timed_go(&live, &format!("go auto movetime {ms}{extra}"), ms);
                if i >= 5 {
                    over.push(o);
                    lag.push(l);
                }
            }
            let (stats, line) = overshoot_line(&format!("{ms} ms{label}"), &mut over, &lag);
            groups.push(stats);
            report += &line;
        }
    }
    eprintln!("{report}");
    check_overshoot(&report, &groups);
}

#[test]
#[ignore = "needs CRAB_TEST_DATA"]
fn the_default_rack_model_is_bayesian_on_every_interface() {
    let Some(dir) = data_dir() else { return };
    // SIU names it as the option's default and in a search's provenance.
    let out = siu(&["siu", &format!("position cgp {T7_LM}"), "go auto movetime 200"]);
    assert!(out.contains("option name X-Crab-RackModel type string default bayesian:3"), "{out}");
    assert!(out.contains("x-crab-rackmodel=bayesian:3"), "{out}");
    // NDJSON reports it, and the RackNet that is its proposal here.
    let msgs = ndjson(&opts(&dir), &[r#"{"cmd":"set"}"#]);
    let settings = &of_type(&msgs, "settings")[0];
    assert_eq!(settings["rack_model"], "bayesian:3", "{msgs:?}");
    assert!(settings["racknet"].is_string(), "{msgs:?}");
    // Its RackNet binding depends on the word lists: unresolved while none
    // have loaded (here a lexicon with no files), then the one they bind.
    let mut missing = opts(&dir);
    missing.lexicon = "NWLCI".into();
    let msgs = ndjson(&missing, &[r#"{"cmd":"set"}"#, r#"{"cmd":"set","lexicon":"NWL23"}"#]);
    let settings = of_type(&msgs, "settings");
    assert_eq!(settings[0]["racknet"], "unresolved (no word lists loaded)", "{msgs:?}");
    let bound = settings.last().unwrap()["racknet"].as_str().unwrap_or("").to_string();
    assert!(bound != "unresolved (no word lists loaded)" && !bound.is_empty(), "{msgs:?}");
}

#[test]
#[ignore = "needs CRAB_TEST_DATA"]
fn a_cold_stop_answers_among_the_requested_moves() {
    let _serial = serial();
    // A stop while the word map still builds answers with the
    // static move, and that move must be one `only` asked for. T7's best
    // static move is a placement; asked for a pass only, the answer is pass,
    // stopped at once or a little later (the map may be built by then).
    let Some(dir) = data_dir() else { return };
    for (delay, piece) in [(0u64, "only pass"), (0, "only pass 10F.Y(I)N"), (5, "only pass"), (30, "only pass"), (120, "only pass")] {
        let live = Live::start(&dir);
        live.send(&format!("position cgp {T7}"));
        live.send(&format!("go sim {piece}"));
        std::thread::sleep(Duration::from_millis(delay));
        live.send("stop");
        live.wait_for("bestmove", 1, Duration::from_secs(30));
        let text = live.buf.text();
        let best = text.lines().find(|l| l.starts_with("bestmove")).unwrap();
        let allowed = if piece.contains("10F") { ["bestmove pass", "bestmove 10F.Y(I)N"].as_slice() } else { ["bestmove pass"].as_slice() };
        assert!(allowed.contains(&best), "after {delay} ms with {piece}: {best}\n{text}");
    }
}

#[test]
#[ignore = "needs CRAB_TEST_DATA"]
fn stop_answers_promptly_cold_and_warm() {
    let _serial = serial();
    // Release test 3: an analysis GUI expects a bestmove within about 50 ms
    // of `stop`. Cold sessions (no isready: the word lists load on the
    // `position` just sent) are stopped 0 to 800 ms after `go`, and a warm
    // one 20 times. The time is from sending `stop` to writing `bestmove`.
    // The slow stops were the word map, built on the reader as part of the
    // load (300 to 500 ms at Idle priority); it now builds on its own thread
    // and searches wait for it watching `stop`.
    let Some(dir) = data_dir() else { return };
    // The static field from the GADDAG (before the word map is built) is
    // the word map's, line for line, at every bag.
    for cgp in [T7, T22, T23, EMPTY] {
        let data = Data::find(Some(&dir), "NWL23").unwrap();
        let pos = Position::from_cgp(cgp, &data.kwg).unwrap();
        let view = pos.view().unwrap();
        assert!(data.kwg.cached_word_map().is_none());
        let early = crab_core::player::static_field(&data.kwg, &data.klv, &view, 200);
        let mapped = crab_core::player::shortlist(&data.kwg, &data.klv, &view, 200);
        let key = |c: &Vec<crab_core::player::Candidate>| c.iter().map(|c| (c.action, c.score, c.prior.to_bits())).collect::<Vec<_>>();
        assert!(early.len() > 1, "{cgp}");
        assert_eq!(key(&early), key(&mapped), "{cgp}");
    }
    let stop_and_time = |live: &Live| {
        let sent = Instant::now();
        live.send("stop");
        while !live.buf.has_since(0, b"bestmove") {
            assert!(sent.elapsed() < Duration::from_secs(10), "no bestmove after stop:\n{}", live.buf.text());
            std::thread::yield_now();
        }
        live.buf.bestmove_since(0).expect("stamped").saturating_duration_since(sent)
    };
    let mut cold = Vec::new();
    for delay in [0u64, 10, 30, 60, 100, 200, 400, 800] {
        for go in ["go sim", "go auto movetime 20000"] {
            let live = Live::start(&dir);
            live.send(&format!("position cgp {T7}"));
            live.send(go);
            std::thread::sleep(Duration::from_millis(delay));
            cold.push(stop_and_time(&live));
        }
    }
    let mut warm = Vec::new();
    for i in 0..20u64 {
        let live = Live::start(&dir);
        live.send(&format!("position cgp {T7}"));
        live.send("isready");
        live.wait_for("readyok", 1, Duration::from_secs(60));
        live.send(if i % 2 == 0 { "go sim" } else { "go auto movetime 20000" });
        std::thread::sleep(Duration::from_millis(10 * i));
        warm.push(stop_and_time(&live));
    }
    cold.sort();
    warm.sort();
    let report = format!("stop latency cold {cold:?}\nwarm {warm:?}");
    eprintln!("{report}");
    let gate = std::env::var("CRAB_TIMING_GATE").is_ok_and(|v| v == "1");
    let limit = if gate { Duration::from_millis(50) } else { Duration::from_millis(250) };
    assert!(cold.last().is_some_and(|&m| m <= limit) && warm.last().is_some_and(|&m| m <= limit), "{report}");
    // The median is a precise-timing claim: the gate's alone. On a loaded
    // machine at Idle priority the scheduler alone moves it past 20 ms.
    let median = if gate { Duration::from_millis(20) } else { Duration::from_millis(100) };
    assert!(warm[warm.len() / 2] <= median, "{report}");
}

#[test]
#[ignore = "needs CRAB_TEST_DATA"]
fn a_hybrid_analysis_waiting_for_its_build_answers_by_its_deadline() {
    let _serial = serial();
    // Seventh check: the hybrid's analysis while its player is still
    // building (held); the answer (what the classical opening has by then)
    // must come by the deadline. Shorter limits never wait for the build.
    let Some(dir) = data_dir() else { return };
    let model = std::env::temp_dir().join("crab-test-dummy-spatial-leaf.bin");
    std::fs::write(&model, b"dummy").unwrap();
    // SAFETY: tests run on one thread (--test-threads 1).
    unsafe {
        std::env::set_var("CRAB_SPATIAL_LEAF_MODEL", &model);
        // Tests never fetch weights.
        std::env::set_var("CRAB_OFFLINE", "1");
    }
    crate::ALLOW_CPU_FALLBACK.store(true, Ordering::Relaxed);
    let live = Live::start(&dir);
    live.send(&format!("position cgp {T7}"));
    live.send("isready");
    live.wait_for("readyok", 1, Duration::from_secs(60));
    let hold = Hold::builds();
    live.send("setoption name X-Crab-Engine value crab-deep-hybrid");
    live.send(&format!("position cgp {T7}"));
    let mut report = String::new();
    let mut groups = Vec::new();
    for ms in [super::hybrid::SHORTEST_MS, 500] {
        let (mut over, mut lag) = (Vec::new(), Vec::new());
        for _ in 0..15 {
            let (o, l) = timed_go(&live, &format!("go sim movetime {ms}"), ms);
            over.push(o);
            lag.push(l);
        }
        let (stats, line) = overshoot_line(&format!("hybrid sim {ms} ms, build held"), &mut over, &lag);
        groups.push(stats);
        report += &line;
    }
    drop(hold);
    // Let the held build finish before the model path is taken away.
    let ready = live.buf.text().matches("readyok").count();
    live.send("isready");
    live.wait_for("readyok", ready + 1, Duration::from_secs(60));
    let text = live.buf.text();
    drop(live);
    unsafe { std::env::remove_var("CRAB_SPATIAL_LEAF_MODEL") };
    crate::ALLOW_CPU_FALLBACK.store(false, Ordering::Relaxed);
    eprintln!("{report}");
    assert!(text.contains("x-crab-search=") || text.contains("x-crab-player=anytime-analysis"), "{text}");
    check_overshoot(&report, &groups);
}

/// This process's CPU time so far (user and kernel, every thread).
#[cfg(windows)]
fn process_cpu() -> Duration {
    #[repr(C)]
    #[derive(Default)]
    struct FileTime { lo: u32, hi: u32 }
    unsafe extern "system" {
        fn GetCurrentProcess() -> isize;
        fn GetProcessTimes(h: isize, created: *mut FileTime, exited: *mut FileTime, kernel: *mut FileTime, user: *mut FileTime) -> i32;
    }
    let (mut c, mut e, mut k, mut u) = (FileTime::default(), FileTime::default(), FileTime::default(), FileTime::default());
    // SAFETY: the pseudo-handle needs no closing; the out-pointers are valid.
    let ok = unsafe { GetProcessTimes(GetCurrentProcess(), &mut c, &mut e, &mut k, &mut u) };
    assert!(ok != 0);
    let ticks = |t: &FileTime| (u64::from(t.hi) << 32) | u64::from(t.lo);
    Duration::from_nanos((ticks(&k) + ticks(&u)) * 100)
}

/// The suite's overshoot limits (see `turns_answer_by_their_deadline`).
/// Send a timed `go` and return how far past `ms` its bestmove was written,
/// and how long after that the test thread saw it.
fn timed_go(live: &Live, line: &str, ms: u64) -> (Duration, Duration) {
    let from = live.buf.len();
    let sent = Instant::now();
    live.send(line);
    while !live.buf.has_since(from, b"bestmove") {
        assert!(sent.elapsed() < Duration::from_secs(10), "{line}: no bestmove in 10 s");
        std::thread::yield_now();
    }
    let seen = Instant::now();
    let written = live.buf.bestmove_since(from).expect("a bestmove write is stamped");
    (written.duration_since(sent).saturating_sub(Duration::from_millis(ms)), seen.saturating_duration_since(written))
}

/// Overshoot statistics of one group: (p50, p99, max) and its report line.
fn overshoot_line(name: &str, over: &mut [Duration], lag: &[Duration]) -> ([Duration; 3], String) {
    over.sort();
    let n = over.len();
    let stats = [over[n / 2], over[(n - 1) * 99 / 100], over[n - 1]];
    let lag = lag.iter().max().copied().unwrap_or_default();
    (stats, format!("{name}: overshoot p50 {:?} p99 {:?} max {:?}; reader lag max {lag:?}\n", stats[0], stats[1], stats[2]))
}

/// The exact deadline limits (p99 at most 2 ms, max at most 10 ms) are the
/// release gate, run on a quiet machine with CRAB_TIMING_GATE=1. Inside the
/// default suite, at Idle priority beside other work, only a correctness
/// bound holds: the typical answer within 250 ms of its deadline, and none
/// a second late.
fn check_overshoot(report: &str, groups: &[[Duration; 3]]) {
    let gate = std::env::var("CRAB_TIMING_GATE").is_ok_and(|v| v == "1");
    for &[p50, p99, max] in groups {
        if gate {
            assert!(p99 <= Duration::from_millis(2) && max <= Duration::from_millis(10), "timing gate:\n{report}");
        } else {
            assert!(p50 <= Duration::from_millis(250) && max <= Duration::from_secs(1), "{report}");
        }
    }
}

/// From games of Crab against itself: the tiles in the bag, the position, and
/// the opponent's last move.
const TOLD: [(usize, &str, &str); 5] = [
    (37, "15/15/15/15/10T4/8L1OE3/7MY1FA3/R2VOIDER1TUNIC/E1B3UREAS4/PAAN1ZEKS6/ADREnAL8/Y1OW11/I1N12/N14/G14 EIILOT?/ 186/226 0", "L6.EA(U) 10"),
    (14, "15/13S1/2SETTLED4C1/7FORGIVE1/13P1/I12T1/N6G5R1/D6O5ET/I6T2R3U/EW5HAKU3L/1A1MATRIX1N3L/RHUMBA1C2N3E/1O6JAYGEES/1O2Q10/1sNAILED7 DEEOPRZ/ 305/289 0", "A6.INDIE 23"),
    (12, "14z/9J3BE/9U3LO/9R3EL/9AT2TI/8L1OE2T/7MY1FA2I/R2VOIDER1TUNIC/E1B3UREAS4/PAAN1ZEKS6/ADREnAL8/Y1OW1I9/I1N2DOGHOUSE2/N4A9/G14 DFITVWX/ 329/321 0", "N2.BLET 26"),
    (7, "15/13S1/2SETTLED4C1/EPODE2FORGIVE1/13P1/I12T1/N6G5R1/D6O5ET/I6T2R3U/EW5HAKU3L/1A1MATRIX1N3L/RHUMBA1C2N3E/1O6JAYGEES/1O2Q3OY5/1sNAILED7 IIIORWZ/ 333/324 0", "14I.OY 35"),
    (3, "DOBY9OM/2E2J7BI/2C2OW6Is/2AL1TUM2ARGAL/2PI2DE3U2I/3Q3R3N2G/3U3D3C2H/3I3ESURIENT/1ORDEALS3N3/1KEY6ZA3/7F2AT3/7O2RE3/7V2F4/4INTENTS4/OOLITE1A7 AEHNOVX/ 408/387 0", "1A.DO(B)Y 42"),
];

/// The read of the opponent's last move has its time from when the search can
/// begin. It had it from the request: at 8 to 14 tiles 300 ms, long gone when
/// the CPU's analysis starts beside the net's or takes over from it, and then
/// every rack was as likely as any other, in silence.
#[test]
#[ignore = "needs CRAB_TEST_DATA"]
fn an_analysis_that_begins_late_reads_the_last_move() {
    let _serial = serial();
    let Some(dir) = data_dir() else { return };
    let data = Data::find(Some(&dir), "NWL23").unwrap();
    data.kwg.word_map();
    for (bag, cgp, last) in TOLD {
        let pos = Position::from_cgp(&format!("{cgp} -lex NWL23 -lm {last}"), &data.kwg).unwrap();
        assert_eq!(pos.bag().unwrap(), bag);
        // One thread needs more than 300 ms for the read at 14 tiles.
        for threads in [1, 4] {
            DEALT.lock().unwrap().clear();
            let stop = AtomicBool::new(false);
            let asked = Instant::now() - Duration::from_secs(2);
            let mut first = |r: &Report| if r.lines[0].worlds > 0 { stop.store(true, Ordering::Relaxed) };
            classical(&data, &pos, &Request::default(), Vec::new(), 64, RackBelief::searched_default(), threads, &stop, asked, None, false, &mut first).unwrap();
            assert_eq!(*DEALT.lock().unwrap(), [true], "{bag} tiles, {threads} threads");
        }
    }
}

/// How often the opponent holds each tile in the worlds an analysis deals: from
/// racks drawn, and from racks weighed.
fn tiles_dealt(data: &Data, pos: &Position) -> Vec<[f64; 27]> {
    let (view, model, by) = (pos.view().unwrap(), RackBelief::searched_default(), Instant::now() + Duration::from_secs(60));
    let mut all = Vec::new();
    let held = |racks: Vec<(crab_core::Rack, f64)>| {
        let total: f64 = racks.iter().map(|r| r.1).sum();
        std::array::from_fn(|t| racks.iter().filter(|r| r.0[t] > 0).map(|r| r.1).sum::<f64>() / total)
    };
    let mut rng = Rng::new(5);
    let drawn = RootDeals::prepare(data, pos, &view, model, 5, by);
    all.push(if drawn.informed() {
        held((1..4000).map(|w| (drawn.sample(w, &mut rng).unwrap().rack, 1.)).collect())
    } else {
        // Every unseen tile alike: the chance that seven draws miss a letter.
        let unseen: f64 = view.unseen.iter().map(|&n| f64::from(n)).sum();
        view.unseen.map(|n| 1. - (0..7).map(|i| (unseen - f64::from(n) - f64::from(i)).max(0.) / (unseen - f64::from(i))).product::<f64>())
    });
    if pos.bag().unwrap() <= crab_core::belief::late::MOST_BAG {
        all.push(held(weighed(data, &view, model, &pos.opponent_pins(), Duration::from_secs(60), 4).racks()));
    }
    all
}

/// In every band a last move that is given is used, by a turn and by an
/// analysis, and other tiles are dealt than without it. Without it both say
/// that they deal at random, once, and that the rack model was `uniform`.
#[test]
#[ignore = "needs CRAB_TEST_DATA"]
fn a_given_last_move_is_used_at_every_number_of_tiles() {
    let _serial = serial();
    let Some(dir) = data_dir() else { return };
    let data = Data::find(Some(&dir), "NWL23").unwrap();
    for (bag, cgp, last) in TOLD {
        let [told, bare] = [format!("{cgp} -lex NWL23 -lm {last}"), format!("{cgp} -lex NWL23")];
        let [with, without] = [&told, &bare].map(|c| tiles_dealt(&data, &Position::from_cgp(c, &data.kwg).unwrap()));
        for (w, o) in with.iter().zip(&without) {
            let (tile, moved) = (0..27).map(|t| (t, w[t] - o[t])).max_by(|a, b| a.1.abs().total_cmp(&b.1.abs())).unwrap();
            eprintln!("{bag} tiles, {last}: {} is held {:.0}% of the time, not {:.0}%", char::from(position::LETTERS[tile]), w[tile] * 100., o[tile] * 100.);
            assert!(moved.abs() > 0.05, "{bag} tiles: the same tiles are dealt");
        }
        for (cgp, given) in [(&told, true), (&bare, false)] {
            let position = format!("position cgp {cgp}");
            let model = if given { "x-crab-rackmodel=bayesian:3 " } else { "x-crab-rackmodel=uniform " };
            // A turn, by its own account of what it dealt. One that was held up
            // on a full machine and answered with its leader has none.
            let turn = || siu_searched(&[&position, "isready", "go auto movetime 1000"]);
            let mut out = turn();
            for _ in 0..4 {
                if out.contains("x-crab-partial") {
                    out = turn();
                }
            }
            let read = out.contains(" belief=bayesian") || out.contains("draws=rack-belief");
            assert!(read == given && out.contains("draws=every-draw-alike") == (!given && bag <= 7), "{bag} tiles:\n{out}");
            assert!(out.contains(model) && count(&out, &format!("info string {NO_LAST_MOVE} ")) == usize::from(!given), "{bag} tiles:\n{out}");
            // An analysis.
            DEALT.lock().unwrap().clear();
            let out = siu(&[&position, "isready", "go sim movetime 700"]);
            assert_eq!(*DEALT.lock().unwrap(), [given], "{bag} tiles");
            assert!(out.contains(model) && count(&out, &format!("info string {NO_LAST_MOVE} ")) == usize::from(!given), "{bag} tiles:\n{out}");
        }
    }
}

/// The same for an analysis on the GPU without an end: the net's worlds, and
/// those of the CPU's own analysis, which begins beside it later.
#[test]
#[ignore = "needs CRAB_TEST_DATA"]
fn a_given_last_move_is_used_by_the_net_and_by_the_cpu_beside_it() {
    let _serial = serial();
    let Some(dir) = data_dir() else { return };
    for (_, cgp, last) in TOLD.into_iter().filter(|t| t.0 >= 12) {
        for (last, given) in [(format!(" -lm {last}"), true), (String::new(), false)] {
            let live = Live::on(hybrid_analysis::session(&dir, hybrid_analysis::FAST));
            live.send(&format!("position cgp {cgp} -lex NWL23{last}"));
            live.send("isready");
            live.wait_for("readyok", 1, Duration::from_secs(120));
            DEALT.lock().unwrap().clear();
            live.send("go sim");
            let began = Instant::now();
            while DEALT.lock().unwrap().len() < 2 {
                assert!(began.elapsed() < Duration::from_secs(120), "no analysis beside the net's:\n{}", live.buf.text());
                std::thread::sleep(Duration::from_millis(20));
            }
            live.send("stop");
            live.wait_for("bestmove", 1, Duration::from_secs(120));
            assert_eq!(*DEALT.lock().unwrap(), [given, given], "{cgp}{last}");
        }
    }
}

/// Where there is nothing to say of a last move nothing is said, and JSON says
/// it where there is.
#[test]
#[ignore = "needs CRAB_TEST_DATA"]
fn a_last_move_is_missed_only_where_it_would_be_read() {
    let _serial = serial();
    let Some(dir) = data_dir() else { return };
    let data = Data::find(Some(&dir), "NWL23").unwrap();
    let at = |cgp: &str| Position::from_cgp(cgp, &data.kwg).unwrap();
    let (model, uniform) = (RackBelief::searched_default(), RackBelief::Uniform);
    let bingo = "15/13S1/2SETTLED4C1/7FORGIVE1/13P1/13T1/7G5R1/7O5ET/7T2R3U/1W5HAKU3L/1A1MATRIX1N3L/RHUMBA1C2N3E/1O6JAYGEES/1O2Q10/1sNAILED7 AAIIORU/ 305/266 0 -lex NWL23";
    let known = T7.replace("AENRTVY/", "AENRTVY/Z");
    assert_ne!(known, T7);
    // (position, whether it is said, what deals the tiles)
    for (cgp, said, dealt) in [
        (T7, true, uniform), (T7_LM, false, model), (T23, false, uniform), (known.as_str(), false, uniform), (bingo, true, uniform),
        (&format!("{bingo} -lm 3C.SETTLED 82"), false, uniform), ("15/15/15/15/15/15/15/15/15/15/15/15/15/15/15 AEINRST/ 0/0 0 -lex NWL23", false, uniform),
        ("15/15/15/15/15/15/15/15/15/15/15/15/15/15/15 AEINRST/ 0/0 1 -lex NWL23 -lm ex.3 0", false, model),
    ] {
        assert_eq!((last_move_missing(&at(cgp), model), rack_model_used(&at(cgp), model)), (said, dealt), "{cgp}");
        assert!(!last_move_missing(&at(cgp), uniform) && rack_model_used(&at(cgp), uniform) == uniform, "{cgp}");
    }
    for (cgp, given) in [(T7_LM, true), (T7, false)] {
        let msgs = ndjson(&opts(&dir), &[&format!(r#"{{"cmd":"position","cgp":"{cgp}"}}"#), r#"{"cmd":"isready"}"#, r#"{"cmd":"go","movetime":300}"#]);
        let turn = ndjson(&opts(&dir), &[&format!(r#"{{"cmd":"position","cgp":"{cgp}"}}"#), r#"{"cmd":"isready"}"#, r#"{"cmd":"play","movetime":300}"#]);
        for answer in [of_type(&msgs, "bestmove")[0], of_type(&turn, "turn")[0]] {
            assert_eq!(answer["rack_model"], if given { "bayesian:3" } else { "uniform" }, "{answer}");
            assert_eq!(answer["notice"].as_str().unwrap_or("").starts_with(NO_LAST_MOVE), !given, "{answer}");
        }
        assert!(of_type(&msgs, "info").iter().all(|m| m["notice"].is_null()), "{msgs:?}");
    }
}

/// The default engine is the best one this computer can run, and one that is
/// named wins over it, in every interface.
#[test]
#[ignore = "needs CRAB_TEST_DATA"]
fn the_default_engine_is_the_best_here_and_a_named_one_wins() {
    let _serial = serial();
    let named = |a: &str| options(&a.split_whitespace().map(String::from).collect::<Vec<_>>(), false).unwrap().player;
    assert_eq!([named(""), named("--engine best"), named("--engine v2"), named("--engine hybrid")], [BEST, BEST, CHAMPION, HYBRID]);
    let Some(dir) = data_dir() else { return };
    let auto = Options { player: BEST.into(), ..opts(&dir) };
    let here = best_engine();
    assert!(cfg!(feature = "spatial") || here == CHAMPION, "{here}");
    let mut e = Engine::new(&auto);
    e.use_lexicon("NWL23").unwrap();
    let key = e.key(2).unwrap();
    assert!(e.engine() == here && key.player == here && !key.named);
    e.player = HYBRID.into();
    assert!(e.engine() == HYBRID && e.key(2).unwrap().named);
    let set = |engine: &str| ndjson(&auto, &[&format!(r#"{{"cmd":"set","engine":"{engine}"}}"#)]);
    for (engine, want) in [(BEST, here), (CHAMPION, CHAMPION), (HYBRID, HYBRID)] {
        assert_eq!(of_type(&set(engine), "settings")[0]["engine"], want);
    }
    let live = Live::on(auto);
    live.send("siu");
    live.wait_for("siuok", 1, Duration::from_secs(60));
    live.send("setoption name X-Crab-Engine value crab-deep-v2");
    live.send(&format!("position cgp {T7_LM}"));
    live.send("isready");
    live.wait_for("readyok", 1, Duration::from_secs(60));
    live.send("go auto movetime 300");
    live.wait_for("bestmove", 1, Duration::from_secs(60));
    let text = live.buf.text();
    assert!(text.contains("option name X-Crab-Engine type combo default best var best var crab-deep-v2 var crab-deep-hybrid"), "{text}");
    assert!(text.contains("x-crab-player=crab-deep-v2"), "{text}");
}

/// t7 after A's TOONS: B kept two tiles and drew five.
const T7_LM: &str = "15/15/15/15/15/15/6FEU1G4/5TATTlED3/6Q3R4/6I3U4/2INJERA2NO3/2TOONS3DE3/15/15/15 AENRTVY/ 63/156 0 -lex NWL23 -lm 12C.TOONS 45";

#[test]
#[ignore = "needs CRAB_TEST_DATA"]
fn opponent_pins_read_and_refuse_the_same_through_every_interface() {
    let _serial = serial();
    let Some(dir) = data_dir() else { return };
    // t23 after a pass with the bag empty: the pass drew nothing, whatever
    // inference can read.
    let data = Data::find(Some(&dir), "NWL23").unwrap();
    let t23_pass = format!("{T23} -lm pass 0");
    let unseen = Position::from_cgp(&t23_pass, &data.kwg).unwrap().unseen().unwrap();
    let one_unseen = position::rack_text(&std::array::from_fn(|t| u8::from(t == unseen.iter().position(|&n| n > 0).unwrap())));
    // t22 after 3D.WEBBIE(R): six tiles placed from a bag of three, so
    // the player kept one and drew exactly three, and holds four.
    // (The kept O it carries as known is left out, to test the counts alone.)
    let short = Position::from_cgp(T22, &data.kwg).unwrap().apply_siu("3D.WEBBIE(R)", &data.kwg).unwrap().without_opponent_tiles();
    let short_cgp = short.cgp_with("NWL23");
    let short_unseen = position::rack_text(&short.unseen().unwrap());
    assert_eq!(short_unseen.len(), 4, "{short_cgp}");
    // (case, CGP, kept, drawn, known, the summary or a refusal's words)
    let cases: Vec<(&str, &str, &str, &str, &str, Result<&str, &str>)> = vec![
        ("kept", T7_LM, "Z", "", "", Ok("2 kept [Z + 1?], 5 drawn [5?]")),
        ("drawn and known", T7_LM, "", "XZ", "S", Ok("2 kept [2?], 5 drawn [XZ + 3?], known [S]")),
        ("all three", T7_LM, "Z", "X", "K", Ok("2 kept [Z + 1?], 5 drawn [X + 4?], known [K]")),
        ("whole keep", T7_LM, "ZX", "", "", Ok("2 kept [XZ], 5 drawn [5?]")),
        ("too many kept", T7_LM, "ZXK", "", "", Err("kept at most 2 through their last move")),
        ("not unseen", T7_LM, "", "ZZ", "", Err("not all unseen")),
        ("too many drawn", T7_LM, "", "XZKWSS", "", Err("drew at most 5 after their last move")),
        ("too many in all", T7_LM, "ZX", "KW?SS", "B", Err("but the opponent holds 7")),
        ("drawn after a pass, bag empty", t23_pass.as_str(), "", one_unseen.as_str(), "", Err("drew at most 0 after their last move")),
        ("four drawn after a short refill", short_cgp.as_str(), "", short_unseen.as_str(), "", Err("drew at most 3 after their last move")),
        ("two kept after a short refill", short_cgp.as_str(), &short_unseen[..2], "", "", Err("kept at most 1 through their last move")),
    ];
    for (case, cgp, kept, drawn, known, want) in cases {
        let pins = [("kept", kept), ("drawn", drawn), ("known", known)];
        let given: Vec<_> = pins.iter().filter(|(_, t)| !t.is_empty()).collect();
        let refusal = |text: &str, why: &str| {
            assert_eq!(text.matches("opponent-pins:").count(), 1, "{case}:\n{text}");
            assert!(text.contains(why), "{case}:\n{text}");
        };
        // SIU: one setoption per pin, then a search.
        let mut lines = vec![format!("position cgp {cgp}")];
        lines.extend(given.iter().map(|(w, t)| format!("setoption name X-Crab-Opp-{w} value {t}")));
        // An empty bag is searched by `go endgame`.
        let empty = Position::from_cgp(cgp, &data.kwg).unwrap().bag().unwrap() == 0;
        lines.push(if empty { "go endgame movetime 100".into() } else { "go sim movetime 100".into() });
        let refs: Vec<&str> = lines.iter().map(String::as_str).collect();
        let out = siu(&refs);
        assert_eq!(count(&out, "bestmove"), 1, "{case}:\n{out}");
        match want {
            Ok(summary) => {
                assert!(out.contains(&format!("info string x-crab-opp-rack {summary}\n")), "{case}:\n{out}");
                assert!(out.contains("x-crab-known-opponent-tiles conditioned"), "{case}:\n{out}");
                assert!(!out.contains("info string error"), "{case}:\n{out}");
            }
            Err(why) => {
                refusal(&out, why);
                assert!(out.contains("info string error bad-position opponent-pins:"), "{case}:\n{out}");
            }
        }
        // A new position clears the pins.
        let again = siu(&[&format!("position cgp {T7_LM}"), "setoption name X-Crab-Opp-Known value Z", &format!("position cgp {T7_LM}"), "go sim movetime 50"]);
        assert!(!again.contains("x-crab-opp-rack") && !again.contains("conditioned"), "{again}");
        // NDJSON: all three with the position.
        let pos = serde_json::json!({"cmd":"position","cgp":cgp,"opp_rack":{"kept":kept,"drawn":drawn,"known":known}}).to_string();
        let msgs = ndjson(&opts(&dir), &[&pos, r#"{"cmd":"go","movetime":100}"#]);
        let text: String = msgs.iter().map(|m| m.to_string() + "\n").collect();
        match want {
            Ok(summary) => {
                let p = of_type(&msgs, "position");
                assert_eq!(p[0]["opp_rack_summary"], summary, "{case}: {text}");
                let sorted = |t: &str| position::rack_text(&position::parse_rack(t).unwrap());
                assert_eq!(p[0]["opp_rack"], serde_json::json!({"kept":sorted(kept),"drawn":sorted(drawn),"known":sorted(known)}), "{case}: {text}");
                assert_eq!(of_type(&msgs, "bestmove").len(), 1, "{case}: {text}");
            }
            Err(why) => {
                let e = of_type(&msgs, "error");
                assert_eq!(e.len(), 2, "{case}: {text}");
                assert_eq!(e[0]["code"], "bad-position", "{case}: {text}");
                refusal(e[0]["message"].as_str().unwrap(), why);
                // Refused with the position: no position was set.
                assert_eq!(e[1]["code"], "no-position", "{case}: {text}");
            }
        }
        // REPL.
        let buf = Buffer::default();
        let sink: Sink = Arc::new(Mutex::new(Box::new(buf.clone())));
        let mut lines = vec![format!("cgp {cgp}")];
        lines.extend(given.iter().map(|(w, t)| format!("opp {w} {t}")));
        lines.extend(["sim 100".to_string(), "opp clear".to_string()]);
        repl::serve(Box::new(lines.into_iter()), &opts(&dir), sink, false).unwrap();
        let text = buf.text();
        match want {
            Ok(summary) => assert!(text.contains(&format!("Opp rack: {summary}\n")), "{case}, REPL:\n{text}"),
            Err(why) => refusal(&text, why),
        }
        assert!(text.contains("Opp rack: nothing pinned"), "{case}, REPL:\n{text}");
        // The one-shot CLI.
        let mut o = opts(&dir);
        o.rest = vec!["--cgp".into(), cgp.into(), "--movetime".into(), "100".into(), "--json".into()];
        for (w, t) in &given {
            o.rest.extend([format!("--opp-{w}"), t.to_string()]);
        }
        let buf = Buffer::default();
        let sink: Sink = Arc::new(Mutex::new(Box::new(buf.clone())));
        let ran = repl::OneShot::parse(&o).unwrap().run(&o, sink);
        match want {
            Ok(_) => {
                ran.unwrap();
                assert!(buf.text().contains("\"bestmove\""), "{case}, CLI:\n{}", buf.text());
            }
            Err(why) => refusal(&format!("{:#}", ran.unwrap_err()), why),
        }
    }
    // A bad tile string is a usage error before any data loads.
    let mut o = opts(&dir);
    o.rest = vec!["--cgp".into(), T7_LM.into(), "--opp-kept".into(), "Q1".into()];
    assert!(format!("{:#}", repl::OneShot::parse(&o).err().unwrap()).starts_with("usage --opp-kept"));
    // A pin needs a position.
    let out = siu(&["setoption name X-Crab-Opp-Kept value Z"]);
    assert!(out.contains("info string error no-position"), "{out}");
}

#[test]
#[ignore = "needs CRAB_TEST_DATA"]
fn every_rack_model_conditions_on_the_cgp_opponent_tiles() {
    let _serial = serial();
    // The CGP's opponent field is known tiles under every model: RackNet
    // and Bayesian condition on it rather than dealing uniformly around it,
    // and uniform deals it as it always has.
    let Some(dir) = data_dir() else { return };
    let data = Data::find(Some(&dir), "NWL23").unwrap();
    let cgp = T7_LM.replace("AENRTVY/", "AENRTVY/ZX");
    let pos = Position::from_cgp(&cgp, &data.kwg).unwrap();
    let pins = pos.opponent_pins();
    assert_eq!(position::rack_text(&pins.known), "XZ");
    assert_eq!(pos.opponent_summary().unwrap(), "2 kept [2?], 5 drawn [5?], known [XZ]");
    let view = pos.view().unwrap();
    let far = Instant::now() + Duration::from_secs(600);
    use crab_core::belief::pins::PinnedRack;
    let uniform = PinnedRack::prepare(&data.kwg, &data.klv, &view, RackBelief::Uniform, &pins, 1, far);
    assert!(!uniform.informed());
    for model in [RackBelief::RackNet, RackBelief::Bayesian(3.)] {
        let pinned = PinnedRack::prepare(&data.kwg, &data.klv, &view, model, &pins, 1, far);
        assert!(pinned.informed(), "{model}");
        // Every world holds X and Z, and the deal is not the uniform one.
        let mut rng = Rng::new(4);
        let mut total_variation = 0.;
        let mut seen = std::collections::HashMap::new();
        for _ in 0..4000 {
            let r = pinned.sample(&mut rng);
            assert!(r[23] >= 1 && r[25] >= 1, "{model}");
            *seen.entry(r).or_insert(0usize) += 1;
        }
        for r in seen.keys() {
            total_variation += (pinned.probability(r) - uniform.probability(r)).abs() / 2.;
        }
        assert!(total_variation > 0.01, "{model}: {total_variation}");
    }
}

#[test]
#[ignore = "needs CRAB_TEST_DATA"]
fn recorded_moves_render_as_siu_writes_them() {
    let _serial = serial();
    // `result followups` and `lanes` write a rollout's moves from the
    // spelling recorded on the board they were made on: the same text
    // siu_move writes there, for every legal move of these positions.
    use crab_core::player::plystats::{PlyMove, Spelled};
    let Some(dir) = data_dir() else { return };
    let mut e = Engine::new(&opts(&dir));
    for cgp in [T7, T23, EMPTY] {
        e.set_cgp(cgp).unwrap();
        let data = e.data().unwrap();
        let pos = e.position().unwrap().clone();
        let bytes = position::board_bytes(&pos.board);
        let moves = pos.listing(&data.kwg, &data.klv, usize::MAX >> 1).unwrap();
        assert!(moves.len() > 20, "{cgp}");
        for c in moves {
            let spelled = match c.action {
                crab_core::movegen::Action::Place(slots) => Some(Spelled::of(&slots, &bytes)),
                _ => None,
            };
            let m = PlyMove { action: c.action, score: c.score, spelled };
            assert_eq!(position::siu_ply_move(&m), position::siu_move(c.action, &pos.board), "{cgp}");
        }
    }
}

#[test]
#[ignore = "needs CRAB_TEST_DATA"]
fn a_test_that_panics_while_builds_are_held_releases_them() {
    // A panic after the hybrid's build entered its hold and
    // before the release used to drop `Live` first, which joined a session
    // whose builder was still held, and every later test hung. `Hold` is
    // declared after `Live`, so it is dropped first. The guard then puts
    // the hooks and the environment back.
    // The environment as the test found it, read under SERIAL.
    let serial_guard = serial();
    let before = std::env::var_os("CRAB_SPATIAL_LEAF_MODEL");
    let Some(dir) = data_dir() else { return };
    drop(serial_guard);
    let (tx, rx) = mpsc::channel();
    std::thread::spawn(move || {
        let ran = std::panic::catch_unwind(|| {
            let _serial = serial();
            let model = std::env::temp_dir().join("crab-test-dummy-spatial-leaf-panic.bin");
            std::fs::write(&model, b"dummy").unwrap();
            // SAFETY: this thread holds SERIAL.
            unsafe {
                std::env::set_var("CRAB_SPATIAL_LEAF_MODEL", &model);
                std::env::set_var("CRAB_OFFLINE", "1");
            }
            crate::ALLOW_CPU_FALLBACK.store(true, Ordering::Relaxed);
            let live = Live::start(&dir);
            live.send(&format!("position cgp {T7}"));
            live.send("isready");
            live.wait_for("readyok", 1, Duration::from_secs(60));
            let held = super::HELD_BUILDS.load(Ordering::Relaxed);
            let _hold = Hold::builds();
            live.send("setoption name X-Crab-Engine value crab-deep-hybrid");
            live.send(&format!("position cgp {T7}"));
            // Panic only once the hybrid's build is waiting in the hold.
            let until = Instant::now() + Duration::from_secs(30);
            while super::HELD_BUILDS.load(Ordering::Relaxed) == held {
                assert!(Instant::now() < until, "the hybrid's build never entered its hold");
                std::thread::sleep(Duration::from_millis(5));
            }
            panic!("a test fails while the build is held");
        });
        let payload = ran.err().map(|p| {
            p.downcast_ref::<&str>().map(|s| s.to_string()).or_else(|| p.downcast_ref::<String>().cloned()).unwrap_or_default()
        });
        let _ = tx.send(payload);
    });
    let payload = rx.recv_timeout(Duration::from_secs(120)).expect("the panicking test hung on its way out");
    // This panic, not one from the fixture or the hold's wait.
    assert_eq!(payload.as_deref(), Some("a test fails while the build is held"));
    let _serial = serial();
    assert!(!super::HOLD_BUILDS.load(Ordering::Relaxed));
    assert!(!crate::ALLOW_CPU_FALLBACK.load(Ordering::Relaxed));
    assert_eq!(std::env::var_os("CRAB_SPATIAL_LEAF_MODEL"), before);
}

/// Real NWL23 game positions for the short-clock deadline test, as SIU
/// `position` lines: the opening, a midgame turn, a turn at bag 3 to 7, and a
/// turn just after the opponent exchanged (sent as `ex.N`, tiles unseen).
/// They come from the first two static games, by seed, that have all four, so
/// the test outlives a change of the static move.
fn deadline_positions(dir: &str) -> Vec<(String, String)> {
    use crab_core::{Seat, player::View, referee::Referee};
    let mut e = Engine::new(&opts(dir));
    let data = e.load("NWL23").unwrap();
    let blank = "15/15/15/15/15/15/15/15/15/15/15/15/15/15/15";
    let (mut out, mut games) = (Vec::new(), 0);
    for seed in 17u64..57 {
        if games == 2 {
            break;
        }
        let mut found = Vec::new();
        let mut game = Referee::new(seed);
        let mut moves: Vec<String> = Vec::new();
        let (mut mid, mut late, mut after_exchange) = (false, false, false);
        for ply in 0usize.. {
            let obs = game.observation(if ply % 2 == 0 { Seat::First } else { Seat::Second });
            if obs.bag_size == 0 || obs.public.terminal {
                break;
            }
            let rack = position::rack_text(&obs.own.rack);
            let line = if moves.is_empty() {
                format!("position cgp {blank} {rack}/ 0/0 0 -lex NWL23")
            } else {
                format!("position cgp {blank} / 0/0 0 -lex NWL23 moves {} rack.{rack}", moves.join(" "))
            };
            let exchanged = matches!(obs.public.history.last(), Some((crab_core::referee::PublicMove::Exchange(_), _)));
            let take = ply == 0
                || (!mid && (40..=60).contains(&obs.bag_size) && { mid = true; true })
                || (!late && (3..=7).contains(&obs.bag_size) && { late = true; true })
                || (exchanged && !after_exchange && { after_exchange = true; true });
            if take {
                // Tiles the opponent drew after their last move: 7 (a bingo
                // or a full exchange) leaves a rack model nothing to read.
                let drew = match obs.public.history.last() {
                    Some((crab_core::referee::PublicMove::Place(p), _)) => p.len(),
                    Some((crab_core::referee::PublicMove::Exchange(n), _)) => usize::from(*n),
                    _ => 0,
                };
                found.push((format!("seed {seed} ply {ply} bag {} drew {drew}", obs.bag_size), line));
            }
            let view = View::of(&obs);
            // One exchange of three in each game, early enough to be legal.
            let action = if ply == 9 && obs.bag_size >= 7 {
                let mut tiles = [0u8; 27];
                let mut left = 3;
                for (t, &n) in obs.own.rack.iter().enumerate() {
                    let k = n.min(left);
                    tiles[t] = k;
                    left -= k;
                }
                crab_core::movegen::Action::Exchange(tiles)
            } else {
                crab_core::player::static_choice(&data.kwg, &data.klv, &view).action
            };
            moves.push(match action {
                crab_core::movegen::Action::Exchange(t) => format!("ex.{}", t.iter().map(|&n| n as usize).sum::<usize>()),
                a => position::siu_move(a, &obs.public.board),
            });
            game.play(action.try_into().unwrap(), |w| data.kwg.contains_word(w)).unwrap();
        }
        if mid && late && after_exchange {
            out.append(&mut found);
            games += 1;
        }
    }
    assert_eq!(games, 2, "too few games with every kind of position");
    out
}

/// The bar for a rack model: short-clock turns still meet their deadline
/// with a rack model on, the default (bayesian, live SNIS) included. On real
/// NWL23 positions, through the shipping SIU path (`go auto movetime`), for
/// crab-deep-v2 and the hybrid (its CPU path in a build without CUDA), with
/// uniform, racknet and bayesian worlds, every turn at 5 ms and 20 ms:
/// - plays on the position it was sent (each `position` loads, no error);
/// - answers once, with a legal move and no turn failure (no answer
///   arrives late: the answers match the turns sent), and its trace says
///   the best static move exactly when its provenance is the static one;
/// - shows its rack model at work: on every try, one played again
///   included, a completed search at bag 8 or more after the opponent's
///   move names its belief in the trace, and a uniform turn never does. At 5 ms no search finishes (every turn answers with the
///   static move, so that clock tests the deadline alone); at 20 ms every
///   such turn searches under CRAB_TIMING_GATE;
/// - answers from `go` to `bestmove` within the deadline plus a slack:
///   under CRAB_TIMING_GATE the slowest uniform turn on the same positions,
///   at least 15 ms and at most 25 ms; beside other work 250 ms, the
///   uniform turns included, with no search rate required.
/// On a loaded machine a single turn can still be held by the scheduler, so
/// outside CRAB_TIMING_GATE a late turn (or, at 20 ms, a static one) is
/// played again up to twice and fails only if every try is; under the gate,
/// once. RackNet runs V2 when its
/// weights resolve (`CRAB_RACKNET_MODEL` or the weights cache), else the
/// built-in V1.
#[test]
#[ignore = "needs CRAB_TEST_DATA"]
fn short_clock_turns_meet_their_deadline_with_every_rack_model() {
    let _serial = serial();
    let Some(dir) = data_dir() else { return };
    crab_arena::weights::register_racknet();
    // As the shipping `siu` mode allows it: the hybrid plays its CPU path
    // in a build without CUDA.
    crate::ALLOW_CPU_FALLBACK.store(true, Ordering::Relaxed);
    let tries = if std::env::var("CRAB_TIMING_GATE").is_ok_and(|v| v == "1") { 1 } else { 3 };
    let positions = deadline_positions(&dir);
    assert!(positions.len() >= 8, "{} positions", positions.len());
    const REPEATS: usize = 3;
    // Whether a rack model reads this position: bag 8 or more, after an
    // opponent's move that kept tiles ("seed S ply P bag B drew D").
    let eligible = |label: &str| {
        let field = |k: &str| label.split_whitespace().skip_while(|w| *w != k).nth(1).and_then(|v| v.parse::<u32>().ok()).unwrap();
        field("ply") > 0 && field("bag") >= 8 && field("drew") < 7
    };
    let gate = tries == 1;
    struct Turn { label: String, wall: f64, searched: bool, partial: bool, inferred: bool }
    // Each turn: wall time from `go` to `bestmove` in ms (of the try kept:
    // within `bound` ms if any is, searched if any of those is, else the
    // fastest of `tries`), whether a search
    // answered (not the static fallback), and whether its trace names a
    // belief.
    let turns = |player: &str, model: RackBelief, deadline: u64, bound: f64| -> Vec<Turn> {
        let mut o = opts(&dir);
        o.player = player.into();
        o.rack_model = model;
        let (tx, rx) = mpsc::channel::<(Instant, String)>();
        let buf = Buffer::default();
        let out: Sink = Arc::new(Mutex::new(Box::new(buf.clone())));
        let handle = std::thread::spawn(move || siu::serve(siu::timed(rx), &o, out).unwrap());
        let live = Live { tx: Some(tx), buf, handle: Some(handle) };
        let mut walls = Vec::new();
        // Every `go` answers once: the answers so far match the turns sent,
        // before each turn and after the last.
        let mut gos = 0usize;
        for (label, line) in &positions {
            let sent_at = live.buf.len();
            live.send(line);
            let genned = live.buf.text().matches("x-crab-genok").count();
            live.send("x-crab-gen");
            live.wait_for("x-crab-genok", genned + 1, Duration::from_secs(60));
            let text = live.buf.text();
            // A refused position would leave the previous one in place.
            assert!(!text[sent_at..].contains("info string error"), "{label}: the position did not load:\n{}", &text[sent_at..]);
            let legal: std::collections::HashSet<&str> = text
                .lines()
                .rev()
                .skip_while(|l| !l.starts_with("x-crab-genok"))
                .skip(1)
                .take_while(|l| l.starts_with("move "))
                .filter_map(|l| l.split_whitespace().nth(1))
                .collect();
            assert!(!legal.is_empty(), "{label}: no legal moves listed");
            // Warm: the word map and the player are built before the clock.
            let ready = live.buf.text().matches("readyok").count();
            live.send("isready");
            live.wait_for("readyok", ready + 1, Duration::from_secs(120));
            for _ in 0..REPEATS {
                let mut best: Option<Turn> = None;
                for t in 0..tries {
                    let from = live.buf.len();
                    let so_far = live.buf.text().matches("bestmove").count();
                    assert_eq!(so_far, gos, "{player} {model} {deadline} ms {label}: {so_far} answers to {gos} turns");
                    let sent = Instant::now();
                    live.send(&format!("go auto movetime {deadline}"));
                    gos += 1;
                    live.wait_for("bestmove", gos, Duration::from_secs(10));
                    let at = live.buf.bestmove_since(from).expect("a stamped bestmove");
                    let text = live.buf.text();
                    let answer = &text[from..];
                    let what = format!("{player} {model} {deadline} ms {label}");
                    assert!(!answer.contains("x-crab-turn-failed") && !answer.contains("info string error"), "{what}: the turn failed:\n{answer}");
                    assert_eq!(answer.matches("bestmove").count(), 1, "{what}: not one answer:\n{answer}");
                    let mv = answer.lines().find_map(|l| l.strip_prefix("bestmove ")).map(|m| m.split_whitespace().next().unwrap_or("").to_string());
                    let mv = mv.unwrap_or_else(|| panic!("{what}: no bestmove"));
                    assert!(legal.contains(mv.as_str()), "{what}: illegal bestmove {mv}");
                    // Every answer names its player and gives a trace.
                    let trace = answer.lines().find_map(|l| l.strip_prefix("info string trace ")).unwrap_or_else(|| panic!("{what}: no trace:\n{answer}"));
                    assert!(answer.lines().any(|l| l.starts_with("info string provenance ") && l.contains(" x-crab-player=")), "{what}: no provenance naming the player:\n{answer}");
                    // A static answer says so (the best static move, and
                    // why), and only a static answer does.
                    let fallback = answer.contains("x-crab-player=static-fallback");
                    assert_eq!(fallback, trace.starts_with("the best static move"), "{what}: provenance and trace disagree:\n{answer}");
                    let turn = Turn {
                        label: label.clone(),
                        wall: (at - sent).as_secs_f64() * 1e3,
                        searched: !fallback,
                        // An overrun answered with the search's posted
                        // leader: its trace replaces the search's.
                        partial: trace.starts_with("x-crab-partial"),
                        inferred: trace.contains(" belief="),
                    };
                    // Every try, kept or played again: a uniform turn never
                    // names a belief, and an eligible search that completed
                    // (not the posted leader) names its own.
                    if matches!(model, RackBelief::Uniform) {
                        assert!(!turn.inferred, "{what}: a uniform turn named a belief:\n{answer}");
                    } else if eligible(label) {
                        assert!(!turn.searched || turn.partial || turn.inferred, "{what}: a searched turn named no belief:\n{answer}");
                    }
                    // From 20 ms an eligible turn must search: a static
                    // answer there is replayed as a late one is.
                    let late = turn.wall > bound;
                    let fell_back = deadline >= 20 && eligible(label) && !turn.searched;
                    // Kept: a try within the bound first, then one that
                    // searched, then the fastest.
                    let better = |b: &Turn| (!late, turn.searched, -turn.wall) > (b.wall <= bound, b.searched, -b.wall);
                    if best.as_ref().is_none_or(better) {
                        best = Some(turn);
                    }
                    if !late && !fell_back {
                        break;
                    }
                    if t + 1 < tries {
                        let why = if late { "late" } else { "answered statically" };
                        eprintln!("{what}: {:.1} ms, {why} under load; playing it again", best.as_ref().unwrap().wall);
                    }
                }
                walls.push(best.unwrap());
            }
        }
        // None late.
        std::thread::sleep(Duration::from_millis(300));
        assert_eq!(live.buf.text().matches("bestmove").count(), gos, "{player} {model} {deadline} ms: answers past the turns sent");
        walls
    };
    let max = |v: &[Turn]| v.iter().map(|t| t.wall).fold(0., f64::max);
    // The deadline bound and the search rates are the release gate
    // (CRAB_TIMING_GATE, a quiet machine). Beside other work every turn
    // must still answer once, legally, by deadline + 250 ms, a static
    // answer must say so, and a turn whose search completed must name
    // its belief.
    let bound = |deadline: u64, slack: f64| if gate { deadline as f64 + slack } else { deadline as f64 + 250. };
    for player in [CHAMPION, "crab-deep-hybrid"] {
        for deadline in [5u64, 20] {
            // The baseline itself is retried only past a loose bound.
            let uniform = turns(player, RackBelief::Uniform, deadline, bound(deadline, 50.));
            // Beside other work it answers by deadline + 250 ms too; under
            // the gate it sets the slack below.
            for t in &uniform {
                assert!(t.wall <= deadline as f64 + 250., "{player} uniform {deadline} ms {}: {:.1} ms", t.label, t.wall);
            }
            let slack = max(&uniform).clamp(15., 25.);
            // racknet and the default, bayesian (live SNIS).
            for model in [RackBelief::RackNet, RackBelief::searched_default()] {
                let walls = turns(player, model, deadline, bound(deadline, slack));
                let worst = walls.iter().max_by(|a, b| a.wall.total_cmp(&b.wall)).unwrap();
                let read: Vec<&Turn> = walls.iter().filter(|t| eligible(&t.label)).collect();
                let searched = read.iter().filter(|t| t.searched).count();
                let inferred = read.iter().filter(|t| t.inferred).count();
                eprintln!("{player} {model} {deadline} ms: max {:.1} ms ({}), slack {slack:.1} ms; eligible turns {}, searched {searched} ({} answered by the posted leader), with a belief {inferred}",
                    worst.wall, worst.label, read.len(), read.iter().filter(|t| t.partial).count());
                for t in &walls {
                    assert!(t.wall <= bound(deadline, slack), "{player} {model} {deadline} ms {}: {:.1} ms, past {:.1}", t.label, t.wall, bound(deadline, slack));
                }
                assert!(!read.is_empty(), "no eligible positions");
                // At 20 ms on a quiet machine (the timing gate) every eligible
                // turn searches and names its belief.
                if gate && deadline >= 20 {
                    assert!(read.iter().any(|t| t.inferred), "{player} {model} {deadline} ms: no turn named its belief");
                    assert_eq!(searched, read.len(), "{player} {model} {deadline} ms: {searched} of {} eligible turns searched", read.len());
                }
            }
        }
    }
}
