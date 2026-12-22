//! End to end: RackNet V2 never holds up a front end. The default rack model
//! (bayesian) uses RackNet V2 as its proposal, and resolving it can take
//! minutes (a download with retries). With CRAB_RACKNET_MODEL on a pipe that
//! yields its bytes late, or never:
//! - SIU answers `siuok` and NDJSON its `hello` at once;
//! - `isready` waits for the weights, as initialization should;
//! - a turn sent with its position before they are ready meets its clock,
//!   deals from the fallback, and says so;
//! - a session on the uniform model never touches RackNet.
use std::io::{BufRead, BufReader, Write};
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::mpsc;
use std::time::{Duration, Instant};

/// A path that yields `bytes` `delay` after a reader opens it (never, for
/// None), and tells whether one did.
struct Pipe {
    path: String,
    events: mpsc::Receiver<String>,
    /// The helper this test started (Windows), killed through its handle.
    server: Option<Child>,
    _dir: tempfile::TempDir,
}

fn unique(tag: &str) -> String {
    static N: AtomicUsize = AtomicUsize::new(0);
    format!("crab-{tag}-{}-{}", std::process::id(), N.fetch_add(1, Ordering::Relaxed))
}

impl Pipe {
    #[cfg(windows)]
    fn new(tag: &str, delay: Option<Duration>, bytes: &[u8]) -> Self {
        let dir = tempfile::tempdir().unwrap();
        let file = dir.path().join("weights.bin");
        std::fs::write(&file, bytes).unwrap();
        let name = unique(tag);
        let serve = match delay {
            Some(d) => format!(
                "Start-Sleep -Milliseconds {}; $b = [IO.File]::ReadAllBytes('{}'); $p.Write($b, 0, $b.Length); $p.Flush(); $p.Dispose()",
                d.as_millis(), file.display()),
            None => "Start-Sleep -Seconds 600".into(),
        };
        // Any construction error ends the helper before it says `ready`.
        let script = format!(
            "$ErrorActionPreference = 'Stop'; \
             $p = New-Object System.IO.Pipes.NamedPipeServerStream('{name}', [System.IO.Pipes.PipeDirection]::Out); \
             [Console]::Out.WriteLine('ready'); [Console]::Out.Flush(); \
             $p.WaitForConnection(); [Console]::Out.WriteLine('connected'); [Console]::Out.Flush(); {serve}"
        );
        let mut server = Command::new("powershell")
            .args(["-NoProfile", "-NonInteractive", "-Command", &script])
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .spawn()
            .expect("powershell");
        let (tx, events) = mpsc::channel();
        let out = server.stdout.take().unwrap();
        std::thread::spawn(move || {
            for l in BufReader::new(out).lines().map_while(Result::ok) {
                let _ = tx.send(l.trim().to_string());
            }
        });
        let mut pipe = Self { path: format!(r"\\.\pipe\{name}"), events, server: Some(server), _dir: dir };
        match pipe.events.recv_timeout(Duration::from_secs(20)) {
            Ok(l) if l == "ready" => pipe,
            got => {
                drop(pipe.server.take().map(|mut s| { let _ = s.kill(); s.wait() }));
                panic!("the pipe helper did not start: {got:?}");
            }
        }
    }

    #[cfg(unix)]
    fn new(tag: &str, delay: Option<Duration>, bytes: &[u8]) -> Self {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join(unique(tag));
        assert!(Command::new("mkfifo").arg(&path).status().unwrap().success());
        let (tx, events) = mpsc::channel();
        let (fifo, bytes) = (path.clone(), bytes.to_vec());
        // Opening for writing waits for a reader.
        std::thread::spawn(move || {
            let Ok(mut w) = std::fs::OpenOptions::new().write(true).open(&fifo) else { return };
            let _ = tx.send("connected".to_string());
            match delay {
                Some(d) => {
                    std::thread::sleep(d);
                    let _ = w.write_all(&bytes);
                }
                None => std::thread::sleep(Duration::from_secs(600)),
            }
        });
        Self { path: path.display().to_string(), events, server: None, _dir: dir }
    }

    fn connected(&self) -> bool {
        self.events.try_iter().any(|l| l == "connected")
    }
}

impl Drop for Pipe {
    fn drop(&mut self) {
        if let Some(mut s) = self.server.take() {
            let _ = s.kill();
            let _ = s.wait();
        }
    }
}

/// A running `crab-arena MODE ARGS` whose RackNet comes from `pipe`, with
/// its output lines stamped as they arrive.
struct Session {
    child: Child,
    lines: mpsc::Receiver<(Instant, String)>,
    seen: Vec<(Instant, String)>,
    _weights: tempfile::TempDir,
}

impl Session {
    fn start(mode: &str, args: &[&str], pipe: &Pipe) -> Self {
        let weights = tempfile::tempdir().unwrap();
        let mut cmd = Command::new(env!("CARGO_BIN_EXE_crab-arena"));
        cmd.arg(mode).args(args);
        if let Some(d) = std::env::var_os("CRAB_TEST_DATA") {
            cmd.arg("--data").arg(d);
        }
        let mut child = cmd
            .env("CRAB_RACKNET_MODEL", &pipe.path)
            .env("CRAB_WEIGHTS_DIR", weights.path())
            .env("CRAB_OFFLINE", "1")
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .spawn()
            .unwrap();
        let (tx, lines) = mpsc::channel();
        let out = child.stdout.take().unwrap();
        std::thread::spawn(move || {
            for l in BufReader::new(out).lines().map_while(Result::ok) {
                if tx.send((Instant::now(), l)).is_err() {
                    return;
                }
            }
        });
        Self { child, lines, seen: Vec::new(), _weights: weights }
    }

    /// Send `text` in one write; returns when it was sent.
    fn send(&mut self, text: &str) -> Instant {
        let stdin = self.child.stdin.as_mut().unwrap();
        stdin.write_all(text.as_bytes()).unwrap();
        stdin.flush().unwrap();
        Instant::now()
    }

    /// The first line containing `want`, within `limit`.
    fn wait_for(&mut self, want: &str, limit: Duration) -> Option<(Instant, String)> {
        if let Some(l) = self.seen.iter().find(|l| l.1.contains(want)) {
            return Some(l.clone());
        }
        let end = Instant::now() + limit;
        while let Ok(l) = self.lines.recv_timeout(end.saturating_duration_since(Instant::now())) {
            self.seen.push(l.clone());
            if l.1.contains(want) {
                return Some(l);
            }
        }
        None
    }

    /// The first line containing `want` after the first `from` lines seen.
    fn wait_for_after(&mut self, from: usize, want: &str, limit: Duration) -> Option<(Instant, String)> {
        if let Some(l) = self.seen[from..].iter().find(|l| l.1.contains(want)) {
            return Some(l.clone());
        }
        let end = Instant::now() + limit;
        while let Ok(l) = self.lines.recv_timeout(end.saturating_duration_since(Instant::now())) {
            self.seen.push(l.clone());
            if l.1.contains(want) {
                return Some(l);
            }
        }
        None
    }

    fn text(&self) -> String {
        self.seen.iter().map(|l| l.1.as_str()).collect::<Vec<_>>().join("\n")
    }
}

impl Drop for Session {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

#[test]
fn the_handshake_answers_while_racknet_is_still_resolving() {
    for (mode, line, want) in [("siu", "siu\n", "siuok"), ("json", "", r#""type":"hello""#)] {
        let pipe = Pipe::new("stall", None, b"");
        let mut s = Session::start(mode, &[], &pipe);
        let sent = s.send(line);
        let (at, _) = s.wait_for(want, Duration::from_secs(20))
            .unwrap_or_else(|| panic!("{mode}: no {want} within 20 s while RackNet resolution was blocked"));
        assert!(at - sent < Duration::from_secs(5), "{mode}: {want} took {:?}", at - sent);
    }
}

#[test]
fn isready_waits_for_racknet() {
    let delay = Duration::from_millis(1500);
    let pipe = Pipe::new("ready", Some(delay), b"not weights");
    let mut s = Session::start("siu", &[], &pipe);
    s.send("siu\n");
    s.wait_for("siuok", Duration::from_secs(20)).expect("siuok");
    let sent = s.send("isready\n");
    let (at, _) = s.wait_for("readyok", Duration::from_secs(60)).expect("readyok");
    assert!(pipe.connected(), "isready answered before RackNet was asked for");
    assert!(at - sent >= delay / 2, "readyok after {:?}, before the weights arrived ({delay:?})", at - sent);
}

/// The reviewer's case: `position` and `go` in one write, with the weights
/// arriving after the turn's own clock. The turn answers within its clock,
/// from the fallback, and says so.
#[test]
fn a_turn_before_racknet_resolves_meets_its_clock_on_the_fallback() {
    if std::env::var_os("CRAB_TEST_DATA").is_none() {
        eprintln!("skipped: needs CRAB_TEST_DATA");
        return;
    }
    let t7 = T7;
    let movetime = 1500u64;
    let pipe = Pipe::new("turn", Some(Duration::from_millis(4000)), b"not weights");
    let mut s = Session::start("siu", &[], &pipe);
    s.send("siu\n");
    s.wait_for("siuok", Duration::from_secs(20)).expect("siuok");
    let sent = s.send(&format!("position cgp {t7}\ngo auto movetime {movetime}\n"));
    let (at, _) = s.wait_for("bestmove", Duration::from_secs(30)).expect("bestmove");
    let text = s.text();
    assert!(at - sent <= Duration::from_millis(movetime + 300), "the first turn took {:?} on a {movetime} ms clock:\n{text}", at - sent);
    assert!(!text.contains("x-crab-turn-failed"), "{text}");
    assert!(text.contains("x-crab-racknet-resolving"), "the turn did not report its fallback:\n{text}");
    assert!(pipe.connected(), "RackNet was never asked for");
}

/// A session on the uniform model, its `set` naming a lexicon and uniform
/// together, never opens RackNet's weights.
#[test]
fn a_uniform_session_never_touches_racknet() {
    let pipe = Pipe::new("uniform", None, b"");
    let mut s = Session::start("json", &["--rack-model", "uniform"], &pipe);
    s.wait_for(r#""type":"hello""#, Duration::from_secs(20)).expect("hello");
    let sent = s.send("{\"cmd\":\"set\",\"lexicon\":\"NWL23\",\"rack_model\":\"uniform\",\"id\":1}\n{\"cmd\":\"isready\",\"id\":2}\n");
    let (at, _) = s.wait_for("readyok", Duration::from_secs(60)).expect("readyok");
    assert!(at - sent < Duration::from_secs(30), "{:?}", at - sent);
    std::thread::sleep(Duration::from_millis(300));
    assert!(!pipe.connected(), "a uniform session opened RackNet's weights:\n{}", s.text());
}

/// t7 after A's TOONS: B kept two tiles and drew five.
const T7: &str = "15/15/15/15/15/15/6FEU1G4/5TATTlED3/6Q3R4/6I3U4/2INJERA2NO3/2TOONS3DE3/15/15/15 AENRTVY/ 63/156 0 -lex NWL23 -lm 12C.TOONS 45";

fn data() -> bool {
    let ok = std::env::var_os("CRAB_TEST_DATA").is_some();
    if !ok {
        eprintln!("skipped: needs CRAB_TEST_DATA");
    }
    ok
}

/// The reviewer's case: a uniform session switched to bayesian for one
/// search (`useinference`) while RackNet V2 is 800 ms away. The search
/// keeps its clock on the fallback and says so, and `stop` answers at once.
#[test]
fn useinference_never_waits_for_racknet() {
    if !data() {
        return;
    }
    let pipe = Pipe::new("infer", Some(Duration::from_millis(800)), b"not weights");
    let mut s = Session::start("siu", &["--rack-model", "uniform"], &pipe);
    s.send(&format!("siu\nposition cgp {T7}\nisready\n"));
    s.wait_for("readyok", Duration::from_secs(60)).expect("readyok");
    assert!(!pipe.connected(), "a uniform session opened RackNet's weights before useinference");
    let sent = s.send("go sim movetime 100 useinference\n");
    let (at, _) = s.wait_for("bestmove", Duration::from_secs(30)).expect("bestmove");
    let text = s.text();
    assert!(at - sent <= Duration::from_millis(400), "go sim movetime 100 useinference took {:?}:\n{text}", at - sent);
    assert!(text.contains("x-crab-racknet-resolving"), "the search did not report its fallback:\n{text}");
    assert!(!text.contains("rollouts 0 "), "the search valued nothing:\n{text}");
    // A stop answers at once too.
    let marks = s.seen.len();
    let sent = s.send("go sim movetime 5000\n");
    std::thread::sleep(Duration::from_millis(50));
    s.send("stop\n");
    let (at, _) = s.wait_for_after(marks, "bestmove", Duration::from_secs(30)).expect("bestmove after stop");
    assert!(at - sent <= Duration::from_millis(400), "stop took {:?}", at - sent);
}

/// A default `go sim` while RackNet V2 resolves marks its progress lines and
/// its final report.
#[test]
fn a_sim_on_the_fallback_says_so() {
    if !data() {
        return;
    }
    let pipe = Pipe::new("sim", Some(Duration::from_secs(4)), b"not weights");
    let mut s = Session::start("siu", &[], &pipe);
    let sent = s.send(&format!("siu\nposition cgp {T7}\ngo sim movetime 1500 x-crab-interval 200\n"));
    let (at, _) = s.wait_for("bestmove", Duration::from_secs(30)).expect("bestmove");
    let text = s.text();
    assert!(at - sent <= Duration::from_millis(1500 + 1500), "{:?}", at - sent);
    let progress = text.lines().filter(|l| l.starts_with("info sim") || l.starts_with("info progress")).count();
    let marks = text.matches("x-crab-racknet-resolving").count();
    assert!(progress >= 1 && marks >= 2, "progress {progress}, markers {marks}:\n{text}");
    // The final report says so on the line just before bestmove.
    let lines: Vec<&str> = text.lines().collect();
    let best = lines.iter().rposition(|l| l.starts_with("bestmove")).unwrap();
    assert!(best > 0 && lines[best - 1].starts_with("info string x-crab-racknet-resolving"), "the final report has no marker:\n{text}");
}

/// A read while RackNet V2 resolves does not wait: it reads from the
/// fallback proposal and says so on the line before `bestmove none`.
#[test]
fn a_read_on_the_fallback_says_so() {
    if !data() {
        return;
    }
    let pipe = Pipe::new("read", Some(Duration::from_secs(4)), b"not weights");
    let mut s = Session::start("siu", &[], &pipe);
    let sent = s.send(&format!("siu\nposition cgp {T7}\ngo infer seed 1 movetime 500\n"));
    let (at, _) = s.wait_for("bestmove", Duration::from_secs(30)).expect("bestmove");
    let text = s.text();
    assert!(at - sent <= Duration::from_millis(500 + 1000), "{:?}:\n{text}", at - sent);
    assert!(text.contains("x-crab-proposal racknet-v1 "), "the read did not use V1:\n{text}");
    let lines: Vec<&str> = text.lines().collect();
    let best = lines.iter().rposition(|l| l.starts_with("bestmove")).unwrap();
    assert_eq!(lines[best], "bestmove none", "{text}");
    assert!(lines[best - 1].starts_with("info string x-crab-racknet-resolving"), "no marker before bestmove:\n{text}");
}

/// A sim dealt from the fallback while V2 resolved: a later `result leaves`
/// reads from that same proposal, not from V2, which arrived since. Needs
/// the published V2 weights in CRAB_RACKNET_V2 (racknet_cli.rs).
#[test]
fn a_sims_read_keeps_the_proposal_it_dealt_from() {
    if !data() {
        return;
    }
    let Some(v2) = std::env::var_os("CRAB_RACKNET_V2") else {
        eprintln!("skipped: needs CRAB_RACKNET_V2");
        return;
    };
    let pipe = Pipe::new("simread", Some(Duration::from_secs(3)), &std::fs::read(v2).unwrap());
    let mut s = Session::start("siu", &[], &pipe);
    s.send(&format!("siu\nposition cgp {T7}\ngo sim iterations 4 top 1 seed 5\n"));
    s.wait_for("bestmove", Duration::from_secs(60)).expect("bestmove");
    assert!(s.text().contains("x-crab-racknet-resolving"), "the sim did not deal from the fallback:\n{}", s.text());
    // V2 resolves; the kept sim's read still uses V1.
    let marks = s.seen.len();
    s.send("isready\n");
    s.wait_for_after(marks, "readyok", Duration::from_secs(60)).expect("readyok");
    let marks = s.seen.len();
    s.send("result leaves top 3\n");
    s.wait_for_after(marks, "resultok", Duration::from_secs(60)).expect("resultok");
    let answer = s.seen[marks..].iter().map(|(_, l)| l.as_str()).collect::<Vec<_>>().join("\n");
    assert!(answer.contains("x-crab-racknet-resolving") && answer.contains("(racknet-v1)"), "{answer}");
    // A sim now deals from V2, and so does its read.
    let marks = s.seen.len();
    s.send("go sim iterations 4 top 1 seed 5\n");
    s.wait_for_after(marks, "bestmove", Duration::from_secs(60)).expect("bestmove");
    let marks = s.seen.len();
    s.send("result leaves top 3\n");
    s.wait_for_after(marks, "resultok", Duration::from_secs(60)).expect("resultok");
    let answer = s.seen[marks..].iter().map(|(_, l)| l.as_str()).collect::<Vec<_>>().join("\n");
    assert!(answer.contains("info infer matched") && !answer.contains("x-crab-racknet-resolving"), "{answer}");
}

/// A cold NDJSON session: `position` and a 100 ms `play` in one write, the
/// weights at once. The turn keeps its clock: the player builds in the
/// background, never inside it.
#[test]
fn a_cold_ndjson_turn_keeps_its_clock() {
    if !data() {
        return;
    }
    let pipe = Pipe::new("cold", Some(Duration::from_millis(0)), b"not weights");
    let mut s = Session::start("json", &[], &pipe);
    s.wait_for(r#""type":"hello""#, Duration::from_secs(20)).expect("hello");
    let sent = s.send(&format!("{{\"cmd\":\"position\",\"cgp\":\"{T7}\"}}\n{{\"cmd\":\"play\",\"movetime\":100}}\n"));
    let (at, _) = s.wait_for(r#""type":"turn""#, Duration::from_secs(30)).expect("turn");
    assert!(at - sent <= Duration::from_millis(100 + 150), "the cold turn took {:?}:\n{}", at - sent, s.text());
}

/// A default session opens RackNet at `hello`, as intended; a `set` to
/// uniform then returns at once though the weights never come, and no
/// later turn uses RackNet.
#[test]
fn a_default_session_set_to_uniform_never_waits_on_racknet() {
    if !data() {
        return;
    }
    let pipe = Pipe::new("default", None, b"");
    let mut s = Session::start("json", &[], &pipe);
    s.wait_for(r#""type":"hello""#, Duration::from_secs(20)).expect("hello");
    let sent = s.send("{\"cmd\":\"set\",\"lexicon\":\"NWL23\",\"rack_model\":\"uniform\",\"id\":1}\n");
    let (at, line) = s.wait_for(r#""type":"settings""#, Duration::from_secs(30)).expect("settings");
    assert!(at - sent < Duration::from_secs(5), "set took {:?}", at - sent);
    assert!(line.contains(r#""rack_model":"uniform""#), "{line}");
    s.send(&format!("{{\"cmd\":\"position\",\"cgp\":\"{T7}\"}}\n{{\"cmd\":\"isready\"}}\n"));
    s.wait_for("readyok", Duration::from_secs(60)).expect("readyok: isready waited on RackNet for a uniform session");
    s.send("{\"cmd\":\"play\",\"movetime\":300}\n");
    let (_, turn) = s.wait_for(r#""type":"turn""#, Duration::from_secs(30)).expect("turn");
    assert!(!turn.contains("belief=") && !turn.contains("x-crab-racknet-resolving"), "a uniform turn used RackNet: {turn}");
}
