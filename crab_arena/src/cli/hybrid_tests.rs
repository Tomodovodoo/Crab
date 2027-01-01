//! The GPU analysis on a simulated device: the whole search as shipped, from
//! the command line down to the packets, with the native value as the net's.
use super::*;
use crab_core::player::{
    View,
    analysis::{Limits, Report},
    cutoff::greedy::{Leaf, Scorer, Slots, Valuation, anytime, reply::{ReplyPlies, ReplySearch}},
};

/// A two-slot device that works through its packets one by one.
#[derive(Clone, Copy)]
pub(in crate::cli) struct Device {
    /// Time for a packet of 128 rows, which is also the least a packet takes.
    pub packet: Duration,
    /// Packets answered before the device fails.
    pub fails_after: u64,
    /// The second net's device fails at once.
    pub second_fails: bool,
}

pub(in crate::cli) static DEVICE: Mutex<Option<Device>> = Mutex::new(None);
/// Packets sent since the test began, and rows in them.
static PACKETS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

struct Simulated {
    device: Device,
    rows: [Vec<f32>; 2],
    done: [Instant; 2],
    sent: u64,
}

impl Scorer<f32> for Simulated {
    fn submit(&mut self, slot: usize, rows: &[f32]) -> std::result::Result<(), String> {
        assert!(self.rows[slot].is_empty() && !rows.is_empty());
        if self.sent >= self.device.fails_after {
            return Err("device error site=submit: CUDA_ERROR_LAUNCH_FAILED".into());
        }
        self.sent += 1;
        PACKETS.fetch_add(1, Ordering::Relaxed);
        self.rows[slot].extend(rows);
        self.done[slot] = self.done[1 - slot].max(Instant::now()) + self.device.packet;
        Ok(())
    }
    fn ready(&mut self, slot: usize) -> std::result::Result<bool, String> {
        Ok(Instant::now() >= self.done[slot])
    }
    fn wait_ready(&mut self, slot: usize, until: Instant) -> std::result::Result<bool, String> {
        std::thread::sleep(self.done[slot].min(until).saturating_duration_since(Instant::now()));
        self.ready(slot)
    }
    fn collect(&mut self, slot: usize, values: &mut Vec<f32>) -> std::result::Result<(), String> {
        values.append(&mut self.rows[slot]);
        Ok(())
    }
}

/// The net's search on the simulated device, if a test installed one, or the
/// failure of a test's stand-in for the whole GPU.
#[allow(clippy::too_many_arguments)]
pub(in crate::cli) fn mocked(
    data: &Data, view: &View, opening: &Report, req: &Request, matched: &[crab_core::movegen::Action], beside: Option<anytime::Beside>, deals: &anytime::Deals, limits: &Limits,
    report: &mut dyn FnMut(&Report),
) -> Option<Result<Report>> {
    let device = *DEVICE.lock().unwrap_or_else(|p| p.into_inner());
    let Some(device) = device else {
        let mock = (*MOCK_SEARCH.lock().unwrap_or_else(|p| p.into_inner()))?;
        return mock(Instant::now()).err().map(Err);
    };
    let now = Instant::now();
    let net = |device| Slots::with_slots(Simulated { device, rows: Default::default(), done: [now; 2], sent: 0 }, 2, true).unwrap();
    let mut slots = net(device);
    let bag = view.unseen.iter().map(|&n| usize::from(n)).sum::<usize>() - view.opponent_rack_size;
    let (depth, reply) = if bag >= 15 {
        (4, ReplySearch { k: 4, later_k: 2, plies: ReplyPlies::Every, ..ReplySearch::default() })
    } else {
        (6, ReplySearch::default())
    };
    let settings = anytime::Settings {
        opening, multipv: req.multipv, matched, seed: req.seed, start: req.start, depth, reply, batch: 128, valuation: Valuation::ModelWithEmptyLeaves,
    };
    let workers = rayon::ThreadPoolBuilder::new().num_threads(req.threads.unwrap_or(2)).build().unwrap();
    let encode = |leaf: Leaf<'_, '_>| leaf.native_mp;
    let (mut second, load) = (None, || Some(net(Device { fails_after: if device.second_fails { 0 } else { u64::MAX }, ..device })));
    let long = beside.map(|beside| anytime::Long { beside, mirror: &encode, second: &mut second, load: &load });
    Some(anytime::analyze(&data.kwg, &data.klv, view, &settings, deals, limits, &workers, &mut slots, encode, long, report).map_err(|e| anyhow!(e)))
}

pub(super) const FAST: Device = Device { packet: Duration::from_millis(2), fails_after: u64::MAX, second_fails: false };

/// A session on real word lists whose hybrid runs on `device`.
pub(super) fn session(dir: &str, device: Device) -> Options {
    super::super::FORCE_HYBRID.store(true, Ordering::Relaxed);
    crate::ALLOW_CPU_FALLBACK.store(true, Ordering::Relaxed);
    *DEVICE.lock().unwrap_or_else(|p| p.into_inner()) = Some(device);
    PACKETS.store(0, Ordering::Relaxed);
    Options { player: "crab-deep-hybrid".into(), ..opts(dir) }
}


fn ready(o: Options, cgp: &str) -> Live {
    let live = Live::on(o);
    live.send(&format!("position cgp {cgp}"));
    live.send("isready");
    live.wait_for("readyok", 1, Duration::from_secs(120));
    live
}

/// Send `go`, `stop` once `enough` says so of the text so far, and return the
/// whole text. No amount of work is expected of any time: a loaded machine
/// may do a hundredth of a quiet one's.
fn go_until(live: &Live, line: &str, enough: impl Fn(&str) -> bool) -> String {
    let (from, sent) = (live.buf.len(), Instant::now());
    live.send(line);
    while !enough(&live.buf.text()[from..]) {
        assert!(sent.elapsed() < Duration::from_secs(120), "{line}:\n{}", live.buf.text());
        std::thread::sleep(Duration::from_millis(5));
    }
    live.send("stop");
    answered(live, from)
}

/// Send `go`, wait for its bestmove, and return its text and how long it took
/// from the `go` until the answer was written.
fn go(live: &Live, line: &str) -> (String, Duration) {
    let from = live.buf.len();
    let sent = Instant::now();
    live.send(line);
    (answered(live, from), live.buf.bestmove_since(from).unwrap() - sent)
}

fn answered(live: &Live, from: usize) -> String {
    let began = Instant::now();
    while !live.buf.has_since(from, b"bestmove") {
        assert!(began.elapsed() < Duration::from_secs(120), "no bestmove:\n{}", live.buf.text());
        std::thread::sleep(Duration::from_millis(1));
    }
    live.buf.text()[from..].to_string()
}

/// The text of a `case` that took less than `limit`. A busy machine gets four
/// tries, and is only told of a late one unless CRAB_TIMING_GATE is 1.
fn on_time(what: &str, limit: Duration, mut case: impl FnMut() -> (String, Duration)) -> String {
    let mut tries = 0;
    loop {
        let (text, took) = case();
        eprintln!("{what}: {took:?}");
        if took < limit {
            return text;
        }
        tries += 1;
        if tries == 4 {
            assert!(std::env::var("CRAB_TIMING_GATE").is_err(), "{what}: {took:?}\n{text}");
            return text;
        }
    }
}

/// Wait until a stopped search has given up its hung device, half a minute
/// after the wave began. Left alone it would do so in the middle of a later
/// test, and take the GPU from that one.
fn given_up() {
    let began = Instant::now();
    while !crate::crab::GPU_FAILED.load(Ordering::Relaxed) {
        assert!(began.elapsed() < Duration::from_secs(120), "a hung device was never given up");
        std::thread::sleep(Duration::from_millis(50));
    }
}

/// The number after `key` on a line.
fn number(line: &str, key: &str) -> f64 {
    let words: Vec<&str> = line.split_whitespace().collect();
    let at = words.iter().position(|w| *w == key).unwrap_or_else(|| panic!("no {key} in {line}"));
    words[at + 1].parse().unwrap()
}

/// The final table: the lines after the status.
fn table(text: &str) -> Vec<&str> {
    text[text.find("info sim status").expect("a final status")..].lines().filter(|l| l.starts_with("info sim move")).collect()
}

/// Worlds only accumulate from one report to the next, in a table that holds
/// together: values in order, with errors, and every move still in it.
#[test]
#[ignore = "needs CRAB_TEST_DATA"]
fn the_gpu_analysis_accumulates() {
    let _serial = serial();
    let Some(dir) = data_dir() else { return };
    let live = ready(session(&dir, FAST), T7);
    let text = go_until(&live, "go sim x-crab-interval 50", |t| t.lines().any(|l| {
        l.starts_with("info progress") && l.ends_with("x-crab-level 1") && number(l, "iters") >= 16.
    }));
    let status = text.lines().find(|l| l.starts_with("info sim status")).unwrap();
    assert!(status.contains("status stop") && status.contains("x-crab-level 1"), "{status}");
    assert!(text.contains("x-crab-search=crab-deep-hybrid") && !text.contains("ignored"), "{text}");
    let progress: Vec<&str> = text.lines().filter(|l| l.starts_with("info progress")).collect();
    assert!(progress.len() >= 3, "{text}");
    let work: Vec<f64> = progress.iter().map(|l| number(l, "nodes")).collect();
    assert!(work.windows(2).all(|w| w[0] <= w[1]), "work went backwards: {work:?}");
    let rows = table(&text);
    assert_eq!(rows.len(), 64, "no move is cut");
    let wins: Vec<f64> = rows.iter().map(|l| number(l, "wp")).collect();
    // The leader keeps its place until a rival is clearly ahead, so the second
    // line can show a little more than the first.
    assert!(wins[1..].windows(2).all(|w| w[0] >= w[1]), "{wins:?}");
    let leader = number(rows[0], "iters");
    assert!(leader >= 16. && number(status, "rollouts") >= *work.last().unwrap(), "{status}");
    for row in &rows {
        assert!(number(row, "iters") >= (leader / 40.).floor().max(1.), "a move fell behind for good: {row}");
        assert!((0.01..20.).contains(&number(row, "wpse")) && number(row, "x-crab-spread").abs() < 500., "{row}");
    }
    assert!(number(rows[1], "x-crab-gapse") < 3., "{}", rows[1]);
}

/// `stop` is answered at once from the last finished wave, at any moment: in
/// the opening, between waves, inside a slow one, and with a device that has
/// stopped answering. The next search starts as soon as the wave has ended.
#[test]
#[ignore = "needs CRAB_TEST_DATA"]
fn stop_is_answered_at_once_at_any_moment() {
    let _serial = serial();
    let Some(dir) = data_dir() else { return };
    let gate = std::env::var("CRAB_TIMING_GATE").is_ok_and(|v| v == "1");
    let limit = Duration::from_millis(if gate { 30 } else { 150 });
    let slow = Device { packet: Duration::from_millis(60), ..FAST };
    let hung = Device { packet: Duration::from_secs(20), ..FAST };
    for (device, waits) in [(FAST, vec![0, 5, 40, 120, 400, 900]), (slow, vec![300, 700, 1100]), (hung, vec![1500])] {
        let live = ready(session(&dir, device), T7);
        for wait in waits {
            let text = on_time(&format!("packet {:?}, stop after {wait} ms", device.packet), limit, || {
                let from = live.buf.len();
                live.send("go sim");
                std::thread::sleep(Duration::from_millis(wait));
                let sent = Instant::now();
                live.send("stop");
                let text = answered(&live, from);
                (text, live.buf.bestmove_since(from).unwrap().saturating_duration_since(sent))
            });
            assert_eq!(count(&text, "bestmove"), 1, "{text}");
            assert!(text.contains("info sim status stop"), "{text}");
        }
    }
    given_up();
}

/// The time limit is met whatever the device does, and the answer uses the
/// waves that finished.
#[test]
#[ignore = "needs CRAB_TEST_DATA"]
fn a_time_limit_is_met_and_uses_what_finished() {
    let _serial = serial();
    let Some(dir) = data_dir() else { return };
    let gate = std::env::var("CRAB_TIMING_GATE").is_ok_and(|v| v == "1");
    let late = Duration::from_millis(if gate { 20 } else { 150 });
    for packet in [2, 25, 5_000] {
        let live = ready(session(&dir, Device { packet: Duration::from_millis(packet), ..FAST }), T7);
        for ms in [1, 20, 200, 500, 1200] {
            let limit = Duration::from_millis(ms);
            let text = on_time(&format!("packet {packet} ms, limit {ms} ms"), limit + late, || go(&live, &format!("go sim movetime {ms}")));
            let short = ms < super::super::hybrid::SHORTEST_MS;
            assert_eq!(text.contains("info string ignored X-Crab-Engine"), short, "{text}");
            // Nothing reported on the way is missing from the answer.
            let status = text.lines().find(|l| l.starts_with("info sim status movetime")).expect(&text);
            for l in text.lines().filter(|l| l.starts_with("info progress")) {
                assert!(number(l, "nodes") <= number(status, "rollouts") && number(l, "x-crab-level") <= number(status, "x-crab-level"), "{l}\n{status}");
            }
        }
    }
}

/// An iteration limit is a fixed amount of work: the same table on one
/// thread and on three, whatever the device's speed.
#[test]
#[ignore = "needs CRAB_TEST_DATA"]
fn iterations_give_the_same_table_on_any_machine() {
    let _serial = serial();
    let Some(dir) = data_dir() else { return };
    let run = |threads: usize, packet: u64, cgp: &str| {
        let live = ready(session(&dir, Device { packet: Duration::from_millis(packet), ..FAST }), cgp);
        live.send(&format!("setoption name Threads value {threads}"));
        let (text, _) = go(&live, "go sim iterations 40 seed 9");
        assert!(text.contains("info sim status iterations iters 40 "), "{text}");
        assert!(text.contains("x-crab-search=crab-deep-hybrid"), "{text}");
        table(&text).join("\n")
    };
    for cgp in [T7, BAG11] {
        assert_eq!(run(1, 0, cgp), run(3, 3, cgp));
    }
}

/// Eleven tiles in the bag: greedy six-ply lines that can empty it.
pub(super) const BAG11: &str = "15/9CHINTZ/9R5/9I1G3/9M1E3/7MOP1O3/6FEU1GI3/5TATTlED3/6Q2AR1A2/2V2YIN1XU1UH1/F1INJERA2NORIA/A1TOONS3DEETS/D1A1E7I1K/GULLY9O/E13I BBEEIOW/ 344/327 0 -lex NWL23";

/// Moves of the user's, a threshold, known opponent tiles and a rack model
/// all run on the GPU, and the bags and requests that do not say so.
#[test]
#[ignore = "needs CRAB_TEST_DATA"]
fn the_gpu_analysis_takes_every_request_it_can_honour() {
    let _serial = serial();
    let Some(dir) = data_dir() else { return };
    let gpu = |text: &str| text.contains("x-crab-search=crab-deep-hybrid") && !text.contains("ignored X-Crab-Engine");
    let live = ready(session(&dir, FAST), T7);
    let before = PACKETS.load(Ordering::Relaxed);
    let (text, _) = go(&live, "go sim iterations 30 only pass 10F.Y(I)N also ex.V");
    assert!(gpu(&text) && table(&text).len() == 3, "{text}");
    assert!(table(&text).iter().any(|l| l.contains("move pass")), "{text}");
    let (text, _) = go(&live, "go sim stopcondition 95 only pass 10F.Y(I)N");
    assert!(gpu(&text) && text.contains("info sim status threshold"), "{text}");
    let (text, _) = go(&live, "go sim candidates 5 iterations 20");
    assert!(gpu(&text) && table(&text).len() == 5, "{text}");
    assert!(PACKETS.load(Ordering::Relaxed) > before);
    // Tiles known on the opponent's rack are in every world.
    let known = T7.replace("AENRTVY/ ", "AENRTVY/AQZ ");
    if Position::from_cgp(&known, &Data::find(Some(&dir), "NWL23").unwrap().kwg).is_ok() {
        live.send(&format!("position cgp {known}"));
        live.send("isready");
        live.wait_for("readyok", 2, Duration::from_secs(60));
        let (text, _) = go(&live, "go sim iterations 20");
        assert!(gpu(&text) && text.contains("x-crab-known-opponent-tiles conditioned"), "{text}");
    }
    // Too short for the net: the classical analyser does it, and says so.
    live.send(&format!("position cgp {T7}"));
    let (text, _) = go(&live, "go sim movetime 50");
    assert!(text.contains("info string ignored X-Crab-Engine") && !gpu(&text), "{text}");
    live.send(&format!("position cgp {}", &BAG3_CGP));
    let (text, _) = go(&live, "go sim movetime 600");
    assert!(!text.contains("x-crab-search=crab-deep-hybrid") && text.contains("bestmove"), "{text}");
}

pub(super) const BAG3_CGP: &str = "5PLEWS4C/9CHINTZ/9R4A/9I1G2R/9M1E3/7MOP1O3/6FEU1GI3/5TATTlED3/6Q2AR1A2/2V2YIN1XU1UH1/F1INJERA2NORIA/A1TOONS3DEETS/D1A1E7I1K/GULLY9O/E13I BBEEIOW/ 344/327 0 -lex NWL23";

/// The net's answer has the ply figures and the tables for `result`, from the
/// CPU's lines beside it: with every limit, after a stop at any moment, for the
/// plies that `depth` names, and by default where nobody named an engine. A
/// fixed amount of work gives the same ones on any number of threads.
#[test]
#[ignore = "needs CRAB_TEST_DATA"]
fn the_gpu_analysis_has_ply_figures_and_tables() {
    let _serial = serial();
    let Some(dir) = data_dir() else { return };
    let plies = |row: &str| (1..=8).take_while(|k| row.contains(&format!(" ply{k}score "))).count();
    // What `result` says of the last search's leader, and of the reply to it.
    let results = |live: &Live, text: &str| {
        let leader = text.split("bestmove ").nth(1).unwrap().split_whitespace().next().unwrap().to_string();
        let from = live.buf.len();
        for ask in ["tiles".to_string(), format!("scores {leader} 1"), format!("heatmap {leader} 2"), format!("followups {leader} 1")] {
            live.send(&format!("result {ask}"));
        }
        live.send("isready");
        while !live.buf.has_since(from, b"readyok") {
            std::thread::sleep(Duration::from_millis(1));
        }
        let said = live.buf.text()[from..].to_string();
        assert!(!said.contains("error") && said.contains("info tiles racks ") && said.contains("info followups move "), "{text}\n{said}");
        said
    };
    for player in ["crab-deep-hybrid", "best"] {
        let live = ready(Options { player: player.into(), ..session(&dir, FAST) }, T7);
        for (line, reach) in [("go sim movetime 900", 5), ("go sim depth 2 movetime 900", 2), ("go sim depth 7 iterations 210", 7)] {
            let (text, _) = go(&live, line);
            assert!(text.contains("x-crab-search=crab-deep-hybrid"), "{text}");
            assert_eq!(text.contains("info string ignored depth"), line.contains("depth"), "{text}");
            let rows = table(&text);
            assert!(rows.len() == 64 && rows.iter().all(|r| plies(r) == reach), "{line}:\n{text}");
            assert!(number(rows[0], "ply1iters") > 16., "{}", rows[0]);
            results(&live, &text);
        }
        for wait in [60, 300, 1500] {
            let from = live.buf.len();
            live.send("go sim");
            std::thread::sleep(Duration::from_millis(wait));
            live.send("stop");
            let text = answered(&live, from);
            // On a full machine nothing may have been valued by the first stop.
            if number(table(&text)[0], "iters") > 0. {
                results(&live, &text);
            }
        }
    }
    // A move the user adds has as many worlds as any other, also in the part
    // without an end, where several waves are under way at a time.
    let live = ready(session(&dir, FAST), T7);
    let long = |t: &str| t.lines().any(|l| l.starts_with("info progress") && l.contains("x-crab-level") && number(l, "x-crab-level") >= 2.);
    for text in [go(&live, "go sim movetime 900 also pass").0, go_until(&live, &format!("{SETTLED} also pass"), long)] {
        assert!(text.contains("x-crab-search=crab-deep-hybrid"), "{text}");
        let rows = table(&text);
        let most = rows.iter().map(|r| number(r, "iters")).fold(0., f64::max);
        let added = number(rows.iter().find(|r| r.starts_with("info sim move pass ")).expect("the pass"), "iters");
        assert!(added >= 0.8 * most, "{added} of {most}:\n{text}");
    }
    let fixed = |threads: usize| {
        let live = ready(session(&dir, FAST), T7);
        live.send(&format!("setoption name Threads value {threads}"));
        let (text, _) = go(&live, "go sim iterations 240 seed 9 also pass");
        (table(&text).join("\n"), results(&live, &text))
    };
    assert_eq!(fixed(1), fixed(3));
}

/// A GPU that fails after a while: its table stays the answer until the
/// classical analysis has more to say, the clock is kept, and the session
/// goes on without the GPU.
#[test]
#[ignore = "needs CRAB_TEST_DATA"]
fn a_gpu_that_fails_mid_analysis_hands_over_cleanly() {
    let _serial = serial();
    let Some(dir) = data_dir() else { return };
    // Two waves, before the net is sure enough of these two moves for the long
    // phase: a failure there has a test of its own.
    let live = ready(session(&dir, Device { fails_after: 20, ..FAST }), T7);
    // Only the net's table compares four replies.
    let nets = |l: &str| l.contains("x-crab-replies 4 ") && l.ends_with("x-crab-level 1");
    let text = go_until(&live, "go sim x-crab-interval 50 only pass 10F.Y(I)N", |t| {
        let mut progress = t.lines().filter(|l| l.starts_with("info progress"));
        progress.any(nets) && progress.any(|l| !nets(l))
    });
    assert!(text.contains(super::super::GPU_FAILED) && !text.contains("status error"), "{text}");
    let progress: Vec<&str> = text.lines().filter(|l| l.starts_with("info progress")).collect();
    let net = progress.iter().position(|l| nets(l)).expect("the net reported first");
    // From the net's first table on, no answer rests on a handful of worlds.
    for l in &progress[net..] {
        assert!(nets(l) || number(l, "iters") >= 512., "{l}\n{text}");
    }
    let (later, _) = go(&live, "go sim movetime 600");
    assert!(!later.contains("x-crab-search=crab-deep-hybrid") && !later.contains(super::super::GPU_FAILED), "{later}");
}

/// Two moves far apart: a search soon takes the noise out of this.
const SETTLED: &str = "go sim x-crab-interval 50 only pass 10F.Y(I)N";

/// Once the net's noise is small the CPU's analysis joins in: the table says
/// so, holds every move, and a stop is answered as fast as before.
#[test]
#[ignore = "needs CRAB_TEST_DATA"]
fn a_long_analysis_goes_on_with_both_judges() {
    let _serial = serial();
    let Some(dir) = data_dir() else { return };
    let live = ready(session(&dir, FAST), T7);
    let long = |t: &str| t.lines().any(|l| l.starts_with("info progress") && number(l, "x-crab-level") >= 2.);
    let text = go_until(&live, SETTLED, long);
    let rows = table(&text);
    assert!(text.contains("x-crab-search=crab-deep-hybrid") && rows.len() == 2 && rows[0].contains("10F"), "{text}");
    assert!(number(rows[0], "x-crab-level") >= 2. && number(rows[0], "wpse") > 0., "{}", rows[0]);
    // The net has enough worlds by then, or has had twenty seconds for them.
    let status = text.lines().find(|l| l.starts_with("info sim status")).unwrap();
    assert!(number(rows[0], "iters") >= 256. || number(status, "time") >= 20_000., "{status}\n{}", rows[0]);
    eprintln!("both judges at work: {status}");
    let gate = std::env::var("CRAB_TIMING_GATE").is_ok_and(|v| v == "1");
    on_time("a stop with both judges at work", Duration::from_millis(if gate { 30 } else { 150 }), || {
        let from = live.buf.len();
        live.send(SETTLED);
        while !long(&live.buf.text()[from..]) {
            assert!(!live.buf.has_since(from, b"bestmove"), "{}", live.buf.text());
            std::thread::sleep(Duration::from_millis(5));
        }
        let sent = Instant::now();
        live.send("stop");
        let text = answered(&live, from);
        (text, live.buf.bestmove_since(from).unwrap().saturating_duration_since(sent))
    });
}

/// An analysis without a limit never rests: to its last second the net gets
/// rows at the same pace, the leading move gets worlds, the table takes in
/// moves the opening did not have, and the line looks further ahead.
#[test]
#[ignore = "needs CRAB_TEST_DATA"]
fn an_analysis_without_a_limit_never_rests() {
    let _serial = serial();
    let Some(dir) = data_dir() else { return };
    for cgp in [T7, BAG11] {
        let live = ready(session(&dir, Device { packet: Duration::from_millis(8), ..FAST }), cgp);
        let (sent, asked) = (Instant::now(), std::cell::RefCell::new(Vec::new()));
        // Twenty seconds after the part without an end begins.
        let text = go_until(&live, "go sim x-crab-interval 500", |t| {
            let mut asked = asked.borrow_mut();
            if asked.is_empty() && !t.lines().any(|l| l.starts_with("info progress") && number(l, "x-crab-level") >= 2.) {
                return false;
            }
            if asked.last().is_none_or(|a: &(Instant, u64)| a.0.elapsed() >= Duration::from_secs(5)) {
                asked.push((Instant::now(), PACKETS.load(Ordering::Relaxed)));
            }
            asked.len() == 5
        });
        // And a stop ends all of it, whatever its threads were at.
        #[cfg(windows)]
        {
            let stopped = Instant::now();
            loop {
                let (cpu, wall) = (process_cpu(), Instant::now());
                std::thread::sleep(Duration::from_millis(300));
                let share = (process_cpu() - cpu).as_secs_f64() / wall.elapsed().as_secs_f64();
                if share < 0.1 {
                    eprintln!("quiet {:?} after the stop", stopped.elapsed());
                    break;
                }
                assert!(stopped.elapsed() < Duration::from_secs(15), "{share:.2} threads still at work");
            }
        }
        let packets: Vec<u64> = asked.borrow().windows(2).map(|w| w[1].1 - w[0].1).collect();
        let progress: Vec<&str> = text.lines().filter(|l| l.starts_with("info progress") && number(l, "x-crab-level") >= 2.).collect();
        eprintln!("{:?}: packets in 5 s {packets:?}\n{}\n{}", sent.elapsed(), progress[0], progress[progress.len() - 1]);
        // A loaded machine can be slow to find it work, but it never stops.
        assert!(packets.iter().all(|&n| n > 20), "{packets:?} packets of 625");
        let last = &progress[progress.len().saturating_sub(20)..];
        assert!(number(last[last.len() - 1], "nodes") > number(last[0], "nodes") && number(last[last.len() - 1], "iters") > number(progress[0], "iters"), "{text}");
        assert!(table(&text).len() > 64 && number(progress[progress.len() - 1], "x-crab-level") > 3., "{} moves\n{text}", table(&text).len());
    }
}

/// The GPU's analysis and the CPU's beside it are over with their answer too:
/// on a time, on a stop, and on a stop in the part without an end.
#[cfg(windows)]
#[test]
#[ignore = "needs CRAB_TEST_DATA"]
fn a_gpu_analysis_is_over_once_it_is_answered() {
    let _serial = serial();
    let Some(dir) = data_dir() else { return };
    for (name, cgp) in [("56 tiles", T7), ("11 tiles", BAG11)] {
        let live = ready(Options { threads: 12, ..session(&dir, FAST) }, cgp);
        over_when_answered(&live, name, cgp, "go sim", &[410, 700, 1000, 420, 600, 1500]);
        go_until(&live, "go sim x-crab-interval 100", |t| t.lines().any(|l| l.starts_with("info progress") && number(l, "x-crab-level") >= 3.));
        over_when_answered(&live, &format!("{name}, after a long one"), cgp, "go sim", &[410]);
    }
}

/// A GPU that fails when both judges are at work (here with the second net's
/// first packet) leaves an analysis that is running already: its table takes
/// over, and the session goes on without the GPU.
#[test]
#[ignore = "needs CRAB_TEST_DATA"]
fn a_gpu_that_fails_in_a_long_analysis_leaves_the_cpus() {
    let _serial = serial();
    let Some(dir) = data_dir() else { return };
    let live = ready(session(&dir, Device { second_fails: true, ..FAST }), T7);
    let failed_at = std::cell::Cell::new(None);
    let text = go_until(&live, SETTLED, |t| {
        if failed_at.get().is_none() && crate::crab::GPU_FAILED.load(Ordering::Relaxed) {
            failed_at.set(Some(t.len()));
        }
        // The net's last table stands still; the next to change is the CPU's.
        let Some(at) = failed_at.get() else { return false };
        let work: Vec<f64> = t[at..].lines().skip(1).filter(|l| l.starts_with("info progress") && l.contains("x-crab-level")).skip(1).map(|l| number(l, "nodes")).collect();
        work.windows(2).any(|w| w[0] != w[1])
    });
    assert!(text.contains(super::super::GPU_FAILED) && !text.contains("status error"), "{text}");
    assert!(table(&text).len() == 2 && number(table(&text)[0], "iters") >= 512., "{text}");
    let (later, _) = go(&live, "go sim movetime 600");
    assert!(!later.contains("x-crab-search=crab-deep-hybrid"), "{later}");
}

/// While the player loads, the classical analysis answers; the net takes over
/// when it is there. So too in a simulation of a minute with an engine that
/// nobody named.
#[test]
#[ignore = "needs CRAB_TEST_DATA"]
fn an_analysis_works_while_its_player_loads() {
    let _serial = serial();
    let Some(dir) = data_dir() else { return };
    for (player, go) in [(super::super::HYBRID, "go sim x-crab-interval 50"), (super::super::BEST, "go sim movetime 60000 x-crab-interval 50")] {
        the_net_takes_over(Options { player: player.into(), ..session(&dir, FAST) }, go);
    }
}

fn the_net_takes_over(o: Options, go: &str) {
    let hold = Hold::builds();
    let live = Live::on(o);
    live.send(&format!("position cgp {T7}"));
    let text = go_until(&live, go, |t| t.lines().any(|l| l.starts_with("info progress") && number(l, "iters") > 0.));
    assert!(text.contains("x-crab-player=anytime-analysis") && !text.contains("x-crab-search=") && !text.contains(super::super::LOADING), "{text}");
    assert!(number(table(&text)[0], "iters") > 0. && !table(&text)[0].contains("x-crab-unvalued"), "{text}");
    let from = live.buf.len();
    live.send(go);
    std::thread::sleep(Duration::from_millis(500));
    drop(hold);
    // The net counts its own worlds, and begins with a few.
    let began = Instant::now();
    let worlds = || live.buf.text()[from..].lines().filter(|l| l.starts_with("info progress")).map(|l| number(l, "iters")).collect::<Vec<_>>();
    while !worlds().windows(2).any(|w| w[1] < w[0] / 2.) {
        assert!(began.elapsed() < Duration::from_secs(60), "the net never took over:\n{}", live.buf.text());
        std::thread::sleep(Duration::from_millis(5));
    }
    live.send("stop");
    assert!(answered(&live, from).contains("x-crab-search=crab-deep-hybrid"));
}

/// A device that does not answer costs no processor time while it is waited
/// for, reports or not.
#[cfg(windows)]
#[test]
#[ignore = "needs CRAB_TEST_DATA"]
fn waiting_for_the_device_costs_no_cpu() {
    let _serial = serial();
    let Some(dir) = data_dir() else { return };
    let live = ready(session(&dir, Device { packet: Duration::from_secs(8), ..FAST }), T7);
    let (from, sent) = (live.buf.len(), Instant::now());
    live.send(SETTLED);
    // The lines for the ply figures of two moves are soon done.
    let share = loop {
        let (cpu, wall) = (process_cpu(), Instant::now());
        std::thread::sleep(Duration::from_secs(2));
        let share = (process_cpu() - cpu).as_secs_f64() / wall.elapsed().as_secs_f64();
        eprintln!("{:.1}% of a core after {:?}", share * 100., sent.elapsed());
        if share < 0.08 || sent.elapsed() > Duration::from_secs(15) {
            break share;
        }
    };
    live.send("stop");
    let text = answered(&live, from);
    assert!(text.matches("info progress").count() >= 5, "{text}");
    assert!(share < 0.08, "{:.1}% of a core", share * 100.);
    given_up();
}

/// NDJSON and the one-shot form name who searched and carry the numbers.
#[test]
#[ignore = "needs CRAB_TEST_DATA"]
fn ndjson_lines_carry_errors_and_spread() {
    let _serial = serial();
    let Some(dir) = data_dir() else { return };
    let o = session(&dir, FAST);
    let msgs = ndjson(&o, &[
        &format!(r#"{{"cmd":"position","cgp":"{T7}"}}"#), r#"{"cmd":"isready"}"#,
        r#"{"cmd":"go","iterations":10,"top":4}"#,
    ]);
    let best = of_type(&msgs, "bestmove")[0];
    assert_eq!((best["level"].as_u64(), best["plies"].as_u64(), best["search"].as_str()), (Some(1), Some(4), Some("crab-deep-hybrid")), "{best}");
    let lines = best["lines"].as_array().unwrap();
    assert_eq!(lines.len(), 4);
    for (i, l) in lines.iter().enumerate() {
        assert!(l["spread_gain"].is_number() && l["win_se"].as_f64().unwrap() > 0., "{l}");
        assert_eq!(l["gap_se"].as_f64().unwrap() > 0., i > 0, "{l}");
    }
}
