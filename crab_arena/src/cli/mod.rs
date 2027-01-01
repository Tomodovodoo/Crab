//! `crab`: the release command line. One binary with five modes:
//! SIU engine (Macondo front ends), REPL, JSON stream, arena bot, one shot.
//! Analysis uses `crab_core::player::analysis`; a game turn calls the
//! session's player: the best engine this computer can run ([`BEST`]) unless
//! one is named, and `crab-deep-v2` in a JSON session that names none.
mod clock;
mod cores;
pub mod position;
mod format;
mod peg;
mod siu;
mod repl;
mod game;
mod help;
mod json;
mod bot;
mod lexica;
mod import;
mod leaves;
pub(crate) mod hybrid;
mod source;
pub(crate) mod steps;
mod commands;
pub mod setup;
#[cfg(test)]
pub(crate) mod tests;

use anyhow::{Context, Result, anyhow, bail, ensure};
use crab_core::{
    klv::Klv,
    movegen::{Action, Kwg},
    player::{
        Rng, View,
        analysis::{self, Limits, Report, Settings, Summaries},
        clock::Deadline,
        published::{self, Leader},
    },
};
use position::{Position, Turn};
use std::{
    io::Write,
    path::{Path, PathBuf},
    sync::{
        Arc, Mutex, OnceLock,
        atomic::{AtomicBool, Ordering},
    },
    thread::JoinHandle,
    time::{Duration, Instant},
};

#[cfg(test)]
use lexica::data_roots;

pub const VERSION: &str = env!("CARGO_PKG_VERSION");
pub const CHAMPION: &str = "crab-deep-v2";
/// The engine on the GPU.
pub const HYBRID: &str = "crab-deep-hybrid";
/// The best engine this computer can run: the default, but for `crab json`,
/// whose protocol promises crab-deep-v2. An engine that is named wins over it.
/// For a word list that its network was never measured on, the GPU engine is
/// not the best one ([`Engine::engine`]).
pub const BEST: &str = "best";
const MEASURED: &str = "NWL23";

/// What `best` is here and the line about it, looked for once. Nothing is
/// fetched or tried on the card for it.
fn found() -> &'static (&'static str, String) {
    static FOUND: OnceLock<(&str, String)> = OnceLock::new();
    FOUND.get_or_init(setup::best_engine)
}

/// What `best` is here, said in one line on stderr when it is first used: a
/// program may still name an engine while Crab looks.
pub fn best_engine() -> &'static str {
    #[cfg(test)]
    if FORCE_HYBRID.load(Ordering::Relaxed) {
        return HYBRID;
    }
    static SAID: AtomicBool = AtomicBool::new(false);
    let (best, line) = found();
    if !SAID.swap(true, Ordering::Relaxed) {
        eprintln!("crab: {line}");
    }
    best
}

/// The GPU engine was asked for by name, so its networks may be fetched.
pub static MAY_FETCH: AtomicBool = AtomicBool::new(false);

/// The word graph and leaves of one lexicon, loaded once.
pub struct Data {
    pub lexicon: String,
    pub kwg: Kwg,
    pub klv: Klv,
    pub klv_path: PathBuf,
    pub dir: String,
}

/// How sampled worlds deal the opponent's rack: `crab_core::belief`'s
/// `uniform`, `racknet` or `bayesian[:temperature]` (3 by default). RackNet
/// and Bayesian mix in uniform deals a twentieth of the time. Bayesian is
/// live SNIS; the old blocking path is reached only by replaying a record.
pub use crab_core::belief::RackBelief;

/// The wire grammar of a rack model (NDJSON's schema):
/// `uniform`, `racknet`, or `bayesian` with an optional `:` and a plain
/// decimal temperature (`3`, `0.5`, `.5`; not `1e2`, `+3` or `3.`).
pub fn rack_model_grammar(text: &str) -> bool {
    match text {
        "uniform" | "racknet" | "bayesian" => true,
        _ => text.strip_prefix("bayesian:").is_some_and(|t| {
            let digits = |s: &str| !s.is_empty() && s.bytes().all(|b| b.is_ascii_digit());
            match t.split_once('.') {
                Some((whole, frac)) => (whole.is_empty() || digits(whole)) && digits(frac),
                None => digits(t),
            }
        }),
    }
}

/// Parse a rack model as an option value: the wire grammar (any case), then
/// a positive finite temperature. Nothing changes on a refusal.
pub fn rack_model(text: &str) -> Result<RackBelief> {
    let t = text.trim().to_ascii_lowercase();
    ensure!(rack_model_grammar(&t), "bad-option rack model {text}: expected uniform, racknet or bayesian[:T] with T a plain decimal");
    t.parse::<RackBelief>().map_err(|e| anyhow!("bad-option rack model {text}: {e}"))
}

/// An interactive session chose this rack model. For racknet and bayesian
/// (whose proposal is RackNet), start resolving the V2 weights in the
/// background: a turn that starts before they are ready deals from the
/// fallback and says so, and `isready` waits for them. Which model then runs depends
/// on the file and the lexicon (V2, else V1 on NWL23, else uniform), and the first racknet
/// root says so once on stderr.
pub fn select_rack_model(model: RackBelief) -> RackBelief {
    if uses_racknet(model) {
        crab_core::belief::multiset::resolve_in_background();
    }
    model
}

/// racknet, or bayesian, whose proposal RackNet is.
pub fn uses_racknet(model: RackBelief) -> bool {
    matches!(model, RackBelief::RackNet | RackBelief::BayesianSnis(_))
}

/// Appended to a turn's trace when a root dealt from the fallback because
/// RackNet V2 was still resolving; SIU and NDJSON also say so in a notice.
pub const RACKNET_RESOLVING: &str = "x-crab-racknet-resolving";

/// Whether a root dealt from the fallback, RackNet V2 still resolving,
/// since the count was `base` (`multiset::resolving_fallbacks`).
pub fn racknet_resolved_late(base: u64) -> bool {
    crab_core::belief::multiset::resolving_fallbacks() > base
}

/// The notice for such a turn or search.
pub fn racknet_resolving_notice() -> String {
    format!("{RACKNET_RESOLVING} RackNet V2 was still loading: this turn dealt from the fallback \
        (the built-in V1 model on NWL23, otherwise uniform worlds for racknet or the physical prior for bayesian); \
        send isready to wait for it")
}

/// Marks a turn answered by the best static move because a stopped
/// search was still finishing at its deadline; SIU and NDJSON also say so
/// in a notice.
pub const BUSY: &str = "x-crab-busy";

/// The notice for such a turn.
pub fn busy_notice() -> String {
    format!("{BUSY} a stopped search was still finishing at the deadline: this turn answered with the best static move")
}

/// The notice for a turn whose rack model found no rack that could have
/// played the last move.
pub fn impossible_last_move_notice() -> String {
    format!("{} no rack the rack model drew could have played the last move (a phony that stood, or a move off the lexicon): \
        the turn dealt from the proposal at equal weight, unfrozen", crab_core::belief::snis::IMPOSSIBLE_LAST_MOVE)
}

/// Marks an answer about a position that came without the opponent's last move,
/// which the rack model would have read; SIU and NDJSON also say so in a notice.
pub const NO_LAST_MOVE: &str = "x-crab-no-last-move";

/// The same, for a person.
pub const LAST_MOVE_UNKNOWN: &str = "The opponent's last move is not known, so their tiles are dealt at random. \
    Load the game or give the last move to use RackNet.";

/// The notice for such an answer.
pub fn no_last_move_notice() -> String {
    format!("{NO_LAST_MOVE} {LAST_MOVE_UNKNOWN}")
}

/// Whether an answer about `pos` must say so: a game is on the board, there are
/// tiles to draw, none of the opponent's is known, and `model` reads moves.
pub fn last_move_missing(pos: &Position, model: RackBelief) -> bool {
    model != RackBelief::Uniform && pos.board.iter().any(Option::is_some) && pos.bag().is_ok_and(|n| n > 0)
        && !pos.knows_opponent_rack() && pos.view().is_ok_and(|v| v.last.is_none())
}

/// The rack model that deals the opponent's tiles in `pos`: `model`, or uniform
/// where it has no last move to read, or one that kept nothing.
pub fn rack_model_used(pos: &Position, model: RackBelief) -> RackBelief {
    if pos.view().is_ok_and(|v| crab_core::belief::readable(&v)) { model } else { RackBelief::Uniform }
}

/// In a turn's trace: there was no time to read the opponent's last move.
const UNREAD: &str = "x-crab-last-move-unread";

/// Marks the first answer after the GPU failed; SIU and NDJSON also say so in
/// a notice.
pub const GPU_FAILED: &str = "x-crab-gpu-failed";

/// The notice for that answer.
pub fn gpu_failed_notice() -> String {
    format!("{GPU_FAILED} the GPU search failed: crab-deep-v2 took over on the time left, and plays until Crab is restarted")
}

/// Whether this answer must say that the GPU failed: true once, for the first
/// answer after it did.
pub fn gpu_failure_untold() -> bool {
    crate::crab::gpu_failed() && !GPU_TOLD.swap(true, Ordering::Relaxed)
}
static GPU_TOLD: AtomicBool = AtomicBool::new(false);

/// Mark the first answer after the GPU engine that Crab chose by itself has
/// taken over from crab-deep-v2, or could not be loaded; SIU and NDJSON also
/// say so in a notice.
pub const GPU_READY: &str = "x-crab-gpu-ready";
pub const GPU_NOT_LOADED: &str = "x-crab-gpu-not-loaded";

/// What an answer has yet to say of that load: one of the two, or nothing.
static LOAD_UNTOLD: Mutex<Option<&'static str>> = Mutex::new(None);

/// The notice for such an answer.
fn load_notice(mark: &str) -> String {
    match mark {
        GPU_READY => format!("{mark} the GPU engine has loaded and takes over from crab-deep-v2"),
        _ => format!("{mark} the GPU engine could not be loaded: crab-deep-v2 goes on"),
    }
}

/// The mark of an answer worked out by `player`, once: of the first by the GPU
/// engine, or of the first after the load failed.
pub fn load_untold(player: &(String, String)) -> Option<&'static str> {
    let mut untold = LOAD_UNTOLD.lock().unwrap_or_else(|p| p.into_inner());
    untold.take_if(|mark| (*mark == GPU_READY) == (player.0 == HYBRID) && !player.1.contains(LOADING))
}

/// Who a built player runs as now: once the GPU has failed, the hybrid is
/// crab-deep-v2.
fn runs_as(actual: (String, String)) -> (String, String) {
    if actual.0 == "crab-deep-hybrid" && crate::crab::gpu_failed() {
        (CHAMPION.into(), " x-crab-fallback=gpu-failed".into())
    } else {
        actual
    }
}

/// The notices a turn's trace calls for, in the order they are sent.
pub fn turn_notices(trace: &str) -> Vec<String> {
    let mut notices = Vec::new();
    if trace.contains(GPU_FAILED) {
        notices.push(gpu_failed_notice());
    }
    for mark in [GPU_READY, GPU_NOT_LOADED] {
        if trace.contains(mark) {
            notices.push(load_notice(mark));
        }
    }
    if trace.contains(BUSY) {
        notices.push(busy_notice());
    }
    if trace.contains(RACKNET_RESOLVING) {
        notices.push(racknet_resolving_notice());
    }
    if trace.contains(crab_core::belief::snis::IMPOSSIBLE_LAST_MOVE) {
        notices.push(impossible_last_move_notice());
    }
    if trace.contains(NO_LAST_MOVE) {
        notices.push(no_last_move_notice());
    }
    notices
}

/// What an analysis is asked to do.
#[derive(Clone, Debug)]
pub struct Request {
    pub movetime: Option<u64>,
    pub worlds: Option<u64>,
    /// Stop once the leader is ahead of every move by this many paired SE.
    pub threshold_z: Option<f64>,
    pub multipv: usize,
    /// Static field size; `None`: 64, or every legal move with the bag empty.
    pub width: Option<usize>,
    pub moves: Vec<String>,
    /// Moves added to the static field (SIU `also`).
    pub also: Vec<String>,
    /// Moves valued beside the field, legal or not: a review's played move,
    /// which may be a phony that stood.
    pub actions: Vec<(Action, i32)>,
    /// Moves are in SIU notation, read strictly.
    pub strict: bool,
    pub max_level: Option<usize>,
    /// Replies after the root move in every rollout.
    pub plies: Option<usize>,
    /// SIU's `depth`: the same in the classical analyser. The hybrid looks as
    /// far ahead as it needs, and gives its ply figures so far.
    pub depth: Option<usize>,
    pub seed: u64,
    pub interval_ms: u64,
    /// This search's threads and rack model, when they differ from the
    /// session's. The hybrid's rollouts keep to the session's threads.
    pub threads: Option<usize>,
    pub rack_model: Option<RackBelief>,
    /// When the request arrived: every clock runs from here, and loading a
    /// player counts against it.
    pub start: Instant,
    /// Keep the ply summaries for `result` queries (SIU).
    pub summaries: Summaries,
    /// End once the best move is proved: for a turn, not for a list.
    pub best_only: bool,
}

impl Default for Request {
    fn default() -> Self {
        Self {
            movetime: None, worlds: None, threshold_z: None, multipv: 5, width: None, moves: Vec::new(), also: Vec::new(), actions: Vec::new(),
            strict: false, max_level: None, plies: None, depth: None, seed: 1, interval_ms: 400, threads: None, rack_model: None,
            start: Instant::now(),
            summaries: Summaries::None,
            best_only: false,
        }
    }
}

impl Request {
    /// It ends on its own: a time, iteration or threshold limit. The end of
    /// input lets such a search finish and stops any other.
    pub fn limited(&self) -> bool {
        self.movetime.is_some() || self.worlds.is_some() || self.threshold_z.is_some()
    }

    /// When its time runs out, counted from its arrival.
    pub fn until(&self) -> Option<Instant> {
        self.movetime.map(|ms| self.start + Duration::from_millis(ms))
    }

    /// It asks for something only the classical analyser does: a level or a
    /// rollout depth, or an answer too soon for the net to add anything.
    pub fn classical_only(&self) -> bool {
        self.max_level.is_some() || self.plies.is_some() || self.movetime.is_some_and(|ms| ms < hybrid::SHORTEST_MS)
    }

    /// The moves the user adds. They are compared with the best on as many
    /// worlds.
    fn matched(&self, pos: &Position, data: &Data) -> Result<Vec<Action>> {
        self.also.iter().map(|m| Ok(if self.strict { pos.find_siu(m, &data.kwg)? } else { pos.find_move(m, &data.kwg)? }.0)).collect()
    }
}

pub type Sink = Arc<Mutex<Box<dyn Write + Send>>>;

pub fn emit(out: &Sink, text: &str) {
    let mut o = out.lock().expect("output");
    let _ = o.write_all(text.as_bytes());
    if !text.ends_with('\n') {
        let _ = o.write_all(b"\n");
    }
    let _ = o.flush();
}

/// A background job: an analysis or a champion turn.
pub struct Running {
    pub stop: Arc<AtomicBool>,
    /// Set just before the job writes its final answer, so a command that
    /// follows the answer never finds the engine busy.
    pub done: Arc<AtomicBool>,
    pub handle: clock::Job,
    /// It ends on its own (a time, iteration or threshold limit, or a game
    /// turn).
    pub limited: bool,
}

/// A game turn asked for.
pub struct TurnRequest {
    /// What the host states about time; `default_ms` a move if nothing.
    pub time: clock::Stated,
    pub default_ms: u64,
    /// When the command arrived: the turn's clock runs from here.
    pub arrived: Instant,
    pub seed: u64,
    /// This turn's threads and rack model, when they differ from the session's.
    pub threads: Option<usize>,
    pub rack_model: Option<RackBelief>,
    /// Let the analyser, which deals worlds that hold them, play a position
    /// whose opponent tiles are known in part. The arena's bot keeps the
    /// game path.
    pub conditional: bool,
}

/// What a turn shows while it runs, for a caller that asks.
pub struct LiveTurn<'a> {
    pub elapsed: Duration,
    pub arrived: Instant,
    pub leader: Option<Leader>,
    pub live: published::Live,
    /// Who searches, or at the end who answers, and what its worlds were
    /// dealt from.
    pub player: (String, String),
    pub rack_model: RackBelief,
    /// The move played, at the turn's end.
    pub played: Option<(Action, &'a str)>,
}

/// Who gets it, and how often.
pub type Viewer = Box<dyn FnMut(LiveTurn) + Send>;

/// A viewer, shared by the thread that calls it during a turn and the turn.
struct Shown {
    show: Mutex<Viewer>,
    ending: Mutex<bool>,
    ended: std::sync::Condvar,
}

impl Shown {
    /// Whether the turn ends before `at`; waits until either.
    fn ends_by(&self, at: Instant) -> bool {
        let ending = self.ending.lock().unwrap_or_else(|p| p.into_inner());
        *self.ended.wait_timeout_while(ending, at.saturating_duration_since(Instant::now()), |ending| !*ending).unwrap_or_else(|p| p.into_inner()).0
    }
}

/// The turn's hold on it: once `ending`, or when the turn is over however it
/// ends, the other thread stops at once.
struct Showing(Arc<Shown>);

impl Drop for Showing {
    fn drop(&mut self) {
        *self.0.ending.lock().unwrap_or_else(|p| p.into_inner()) = true;
        self.0.ended.notify_all();
    }
}

impl Showing {
    /// A turn that is `due` before its first report has only the last one.
    fn start(every: Duration, show: Viewer, board: Arc<published::Board>, arrived: Instant, due: Instant, progress: Arc<Mutex<Progress>>, rack_model: RackBelief) -> Self {
        let shown = Arc::new(Shown { show: Mutex::new(show), ending: Mutex::new(false), ended: Default::default() });
        let mut next = arrived + every;
        if next < due {
            let theirs = shown.clone();
            // Raised, as the search is: it must not be put aside while the
            // search needs what it reads.
            clock::Prompt::spawn(move || {
                while !theirs.ends_by(next) {
                    let live = board.live().unwrap_or_default();
                    let mut show = theirs.show.lock().unwrap_or_else(|p| p.into_inner());
                    if !theirs.ends_by(Instant::now()) {
                        let leader = board.latest();
                        let player = if leader.is_some_and(|l| l.source == "analysis") {
                            (ANALYSER.into(), String::new())
                        } else {
                            runs_as(progress.lock().unwrap_or_else(|p| p.into_inner()).searcher.clone())
                        };
                        show(LiveTurn { elapsed: arrived.elapsed(), arrived, leader, live, player, rack_model, played: None });
                    }
                    drop(show);
                    // From now: a slow reader gets fewer reports, not a queue.
                    next = Instant::now() + every;
                }
            });
        }
        Self(shown)
    }

    /// The last report.
    fn end(self, turn: LiveTurn) {
        let shown = self.0.clone();
        drop(self);
        (shown.show.lock().unwrap_or_else(|p| p.into_inner()))(turn);
    }
}

/// A turn's one answer.
pub struct Played {
    pub action: Action,
    pub score: i32,
    /// Nothing searched the move: it is the best static one.
    pub fallback: bool,
    pub trace: String,
    /// Why the search failed, if it did.
    pub error: Option<anyhow::Error>,
    /// Who chose the move, and its model tag.
    pub player: (String, String),
    /// What dealt the opponent's tiles: the rack model, or uniform where it
    /// read no last move.
    pub rack_model: RackBelief,
    pub clock: clock::Spent,
}

/// What a turn's search brings back.
enum Got {
    Moved(Action, i32, String),
    /// The search valued no world: its first move, and why.
    Unvalued(Action, i32, String),
    /// The word lists or the player were still loading at the end.
    Loading,
    /// An earlier, stopped search was still running at the end.
    Busy,
    /// No time was left when the search could have started.
    Spent,
    Failed(anyhow::Error),
}

/// How far a turn's search has got, for the thread that answers the turn.
#[derive(Clone, Default)]
struct Progress {
    /// When the word lists and the player were there.
    loaded: Option<Instant>,
    /// When no earlier search was running any more.
    free: Option<Instant>,
    /// Who searches, once loaded.
    searcher: (String, String),
}

/// A turn's search, run on a thread of its own with the turn's
/// [`published::Board`] installed.
struct Search {
    data: Arc<Data>,
    pos: Position,
    /// The player, or `None` for the analyser.
    source: Option<Source>,
    orphans: Orphans,
    progress: Arc<Mutex<Progress>>,
    deadline: Deadline,
    seed: u64,
    threads: usize,
    model: RackBelief,
}

impl Search {
    /// Waits for a player that is still loading, and lets the analyser search
    /// until it is there, on half of the threads and behind the loading. It
    /// goes on if less than a quarter of the turn is left by then. Else its
    /// leader stands until the player's has worlds enough.
    ///
    /// A raised thread waits for the player. As an ordinary one it could stand
    /// for seconds on a full machine with the player there, and the analysis
    /// went on to the end of the turn.
    fn meanwhile(&self, builder: Arc<Builder>, key: PlayerKey, answered: &Arc<AtomicBool>) -> std::result::Result<Built, Got> {
        let (began, end) = (Instant::now(), self.deadline.hard);
        self.progress.lock().unwrap_or_else(|p| p.into_inner()).searcher = (ANALYSER.into(), String::new());
        let over = Arc::new(AtomicBool::new(false));
        let (ended, stop) = (over.clone(), answered.clone());
        let (tell, told) = std::sync::mpsc::channel();
        let loading = clock::Prompt::spawn(move || {
            #[cfg(all(test, windows))]
            WAITED_AT.store(clock::priority(), Ordering::Relaxed);
            let built = builder.wait_to_play(&key, Some(end), Some(&stop), false);
            steps::step(match &built {
                Some(Ok(_)) => "turn: sees the player",
                Some(Err(_)) => "turn: sees that the build failed",
                None => "turn: waited for the player in vain",
            });
            if matches!(built, Some(Ok(_))) && end.saturating_duration_since(Instant::now()) * 4 < end.saturating_duration_since(began) {
                wait_coarse(Some(end), Some(&stop), || ended.load(Ordering::Relaxed).then_some(()));
            }
            ended.store(true, Ordering::Relaxed);
            let _ = tell.send(built);
        });
        let found = {
            let _ordinary = clock::Prompt::ordinary();
            steps::step("analysis: begins");
            std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                posted_analysis(&self.data, &self.pos, self.deadline.target, self.seed, (self.threads / 2).max(1), self.model, &over, true)
            }))
        };
        let found = found.unwrap_or_else(|p| Err(anyhow!("x-crab-internal {}", panic_text(&*p))));
        steps::step("analysis: has ended");
        let ready = over.swap(true, Ordering::Relaxed);
        // The best move is proved, or the time is up and the player came late
        // or not at all: the turn takes the leader.
        if let Ok(r) = &found
            && r.lines[0].worlds > 0
            && (r.done || r.best_proved() || !ready)
        {
            return Err(if r.done || r.best_proved() { Got::Moved(r.lines[0].action, r.lines[0].score, conditional_trace("while the player was loading", r)) } else { Got::Loading });
        }
        match loading.join().map(|()| told.recv().expect("it tells before it ends")) {
            Ok(Some(Ok(built))) => {
                // Up to four tiles the player's solver knows more from its
                // first word on.
                if self.pos.bag().is_ok_and(|bag| bag > 4) {
                    published::hold(|l| l.samples.min(hybrid::TAKES_OVER_AT));
                }
                Ok(built)
            }
            Ok(Some(Err(e))) => Err(Got::Failed(e)),
            Ok(None) => Err(Got::Loading),
            Err(p) => Err(Got::Failed(anyhow!("x-crab-internal {}", panic_text(&*p)))),
        }
    }

    fn run(mut self) -> Got {
        steps::step("turn: its search starts");
        let answered = published::answered_flag().unwrap_or_default();
        let end = self.deadline.hard;
        let note = |f: &dyn Fn(&mut Progress)| f(&mut self.progress.lock().unwrap_or_else(|p| p.into_inner()));
        let mut loaded_late = false;
        let player = match self.source.take() {
            None => None,
            Some(Ok(built)) => Some(built),
            Some(Err((builder, key))) => match self.meanwhile(builder, key, &answered) {
                Ok(built) => {
                    loaded_late = true;
                    Some(built)
                }
                Err(got) => return got,
            },
        };
        // Searches use the word map and cannot see a stop while it builds.
        if !self.data.words_ready(Some(end), &answered) {
            steps::step("turn: waited for the word map in vain");
            return Got::Loading;
        }
        let searcher = player.as_ref().map_or_else(|| (ANALYSER.into(), String::new()), |(_, actual)| actual.clone());
        note(&|p| {
            p.loaded.get_or_insert_with(Instant::now);
            p.searcher = searcher.clone();
        });
        if !wait_orphans(&self.orphans, end, &answered) {
            return Got::Busy;
        }
        let now = Instant::now();
        note(&|p| {
            p.free.get_or_insert(now);
        });
        if now >= end {
            return Got::Spent;
        }
        // A search that starts after its target still has until its end.
        let deadline = if now < self.deadline.target { self.deadline } else { Deadline { target: end, ..self.deadline } };
        // Only the search itself runs as an ordinary thread: one that is still
        // waiting ends at once when its turn does, however loaded the machine,
        // and holds up no later turn.
        let ordinary = clock::Prompt::ordinary();
        let got = match &player {
            Some((player, _)) => champion_move(&self.data, player, &self.pos, deadline, self.seed, self.model).map(|(a, s, trace)| {
                if loaded_late && published::held().is_some_and(|l| l.source == "analysis") {
                    // The analyser's leader still stands (`meanwhile`).
                    Got::Unvalued(a, s, format!("the player, loaded late, looked at too little to overrule it ({trace})"))
                } else if trace.contains("crab-rounds=0 ") {
                    Got::Unvalued(a, s, format!("the player ran past its deadline: no world finished in time ({trace})"))
                } else {
                    Got::Moved(a, s, trace)
                }
            }),
            None => conditional_turn(&self.data, &self.pos, deadline.target, self.seed, self.threads, self.model).map(|(a, s, trace)| match trace {
                Some(trace) => Got::Moved(a, s, trace),
                None => Got::Unvalued(a, s, "no world finished in time".into()),
            }),
        };
        drop(ordinary);
        #[cfg(test)]
        assert!(!FAIL.load(Ordering::Acquire), "a turn made to fail");
        #[cfg(test)]
        std::thread::sleep(Duration::from_millis(RETURN_DELAY_MS.load(Ordering::Relaxed)));
        #[cfg(test)]
        if HOLD_SEARCH.load(Ordering::Acquire) {
            HELD.fetch_add(1, Ordering::AcqRel);
            while HOLD_SEARCH.load(Ordering::Acquire) {
                std::thread::sleep(Duration::from_millis(1));
            }
            HELD.fetch_sub(1, Ordering::AcqRel);
        }
        got.unwrap_or_else(|e| if e.to_string() == BUSY { Got::Busy } else { Got::Failed(e) })
    }
}

/// How a trace describes the leader a search had published.
fn leader_text(l: &Leader, board: &published::Board) -> String {
    // The search found the last move impossible: said here as its own trace
    // would have.
    let impossible = if board.impossible() { format!(" {}", crab_core::belief::snis::IMPOSSIBLE_LAST_MOVE) } else { String::new() };
    format!("source={} rounds={} samples={} value={:.4}{impossible}", l.source, l.rounds, l.samples, l.mean)
}

/// The name a turn answered by the best static move goes by: nothing
/// searched it.
pub const STATIC: &str = "static-fallback";

impl Data {
    /// Build the word map on a thread of its own. Searches use it and cannot
    /// see `stop` while it builds, so they wait for it first (`words_ready`).
    pub fn build_words(self: &Arc<Self>) {
        if self.kwg.cached_word_map().is_none() {
            let data = self.clone();
            std::thread::spawn(move || {
                steps::step("words: the word map begins");
                data.kwg.word_map();
                steps::step("words: the word map is there");
            });
        }
    }

    /// Wait for the word map until `until` or a stop; whether it is built.
    pub fn words_ready(&self, until: Option<Instant>, stop: &AtomicBool) -> bool {
        wait_coarse(until, Some(stop), || self.kwg.cached_word_map().map(|_| ())).is_some()
    }
}

/// The best move by static equity, pass only when nothing else is legal: the
/// answer when a search cannot give its own.
pub fn static_best(data: &Data, pos: &Position) -> (Action, i32) {
    pos.view().map_or((Action::Pass, 0), |v| crab_core::player::unsearched_move(&data.kwg, &data.klv, &v))
}

/// The best static move among `moves` (the request's candidate list), or
/// over the whole field when it is empty: a search asked for some moves
/// answers with one of them even before it could search.
fn static_best_among(data: &Data, pos: &Position, moves: &[(Action, i32)]) -> (Action, i32) {
    let Some(&first) = moves.first() else { return static_best(data, pos) };
    // Field order is static equity; a listed move the field omits (a pass,
    // say) is taken only when none of the others is in it.
    pos.view()
        .ok()
        .and_then(|v| crab_core::player::static_field(&data.kwg, &data.klv, &v, usize::MAX).into_iter()
            .find(|c| moves.iter().any(|&(a, _)| a == c.action))
            .map(|c| (c.action, c.score)))
        .unwrap_or(first)
}

/// A one-line final report on the best static move (among `moves`, if any are
/// given), for a search that failed (`stop` "error") before it could report.
/// The line is unvalued (`worlds` 0) and shows the static fallback: a gain of
/// its score and an even chance.
fn static_report_among(data: &Data, pos: &Position, moves: &[(Action, i32)], start: Instant, stop: &'static str) -> Report {
    let (action, score) = static_best_among(data, pos, moves);
    let mut leave = pos.racks()[0];
    for (k, u) in leave.iter_mut().zip(action.consumed()) {
        *k = k.saturating_sub(u);
    }
    let bag = pos.bag().unwrap_or(0);
    Report {
        phase: if bag == 0 { analysis::Phase::Endgame } else if bag <= 7 { analysis::Phase::PreEndgame } else { analysis::Phase::Midgame },
        level: 0, plies: 0, node_cap: 0, reach: Default::default(),
        lines: vec![analysis::Line {
            action, score, leave, equity: score as f32, worlds: 0, win: 0.5, win_se: 0., gap_se: 0.,
            spread: f64::from(pos.scores[0] - pos.scores[1] + score), spread_se: 0., endgames: 0, proved: 0, exact: false, win_exact: false, spread_exact: false, no_better: false, depth: 0, pv: Vec::new(), plies: Vec::new(),
        }],
        work: 0, nodes: 0, elapsed: start.elapsed(), done: false, complete_field: false, stop: Some(stop), rack_approximate: false, belief_impossible: false, summary: None,
    }
}

/// The text of a caught panic.
pub fn panic_text(p: &(dyn std::any::Any + Send)) -> String {
    p.downcast_ref::<&str>().map(|s| s.to_string())
        .or_else(|| p.downcast_ref::<String>().cloned())
        .unwrap_or_else(|| "panic".into())
}

/// Searches a stop answered without: each finishes on its own, holding its
/// player, and is joined later.
pub type Orphans = Arc<Mutex<Vec<clock::Job>>>;

/// The one wait every deadline goes through: `ready` is polled until it
/// gives a value, `until` passes, or `stop` is set. It sleeps 1 ms at a time
/// while more than 3 ms remain and gives way to other threads for the rest:
/// it returns within microseconds of `until`. Without `until` it sleeps
/// between polls.
pub(super) fn wait_until<T>(until: Option<Instant>, stop: Option<&AtomicBool>, ready: impl FnMut() -> Option<T>) -> Option<T> {
    wait_for(until, true, stop, ready)
}

/// `wait_until` for a time when no answer is due (a progress report's
/// tick): it only sleeps, so it may wake up to ~16 ms late but costs no CPU.
pub(super) fn wait_coarse<T>(until: Option<Instant>, stop: Option<&AtomicBool>, ready: impl FnMut() -> Option<T>) -> Option<T> {
    wait_for(until, false, stop, ready)
}

fn wait_for<T>(until: Option<Instant>, precise: bool, stop: Option<&AtomicBool>, mut ready: impl FnMut() -> Option<T>) -> Option<T> {
    loop {
        if let Some(v) = ready() {
            return Some(v);
        }
        if stop.is_some_and(|s| s.load(Ordering::Relaxed)) {
            return None;
        }
        let now = Instant::now();
        match until {
            Some(u) if now >= u => return None,
            Some(u) if precise && u - now <= Duration::from_millis(3) => clock::pause(),
            _ => std::thread::sleep(Duration::from_millis(1)),
        }
    }
}

/// Wait until no stopped search is still running, so at most one search
/// runs at a time: whether that came by `deadline`. `stop` ends the wait.
fn wait_orphans(orphans: &Orphans, deadline: Instant, stop: &AtomicBool) -> bool {
    wait_until(Some(deadline), Some(stop), || orphans.lock().expect("orphans").iter().all(clock::Job::is_finished).then_some(())).is_some()
}

/// A built player and who it really runs as, with its model tag.
type Built = (Arc<Mutex<crate::crab::Crab>>, (String, String));

/// A job's player: built, or the builder and key to wait for.
pub(super) type Source = std::result::Result<Built, (Arc<Builder>, PlayerKey)>;

/// Where an analysis goes.
enum Route {
    /// To the hybrid's player, built or still building.
    Gpu(Source),
    /// To the classical analyser (crab-deep-v2's), which answers by this name.
    Cpu((String, String)),
}

/// What a player is built for: the engine, the lexicon's leaves (which also
/// name the data directory), its word graph and the thread count. Any change
/// is another player: a player's endgame table keeps move lists of one word
/// graph.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct PlayerKey {
    pub player: String,
    pub klv: PathBuf,
    pub kwg: [u8; 32],
    pub threads: usize,
    /// The GPU engine was asked for by name: its network is fetched if need
    /// be, and `isready` waits for it.
    pub named: bool,
}

impl PlayerKey {
    /// The CPU engine that plays while the GPU engine loads, if nobody named
    /// that one: it takes ten seconds, and crab-deep-v2 less than one.
    fn stand_in(&self) -> Option<Self> {
        (self.player == HYBRID && !self.named).then(|| Self { player: CHAMPION.into(), ..self.clone() })
    }

    /// The same player, whether somebody named it or Crab chose it.
    fn is_but_for_the_name(&self, other: &Self) -> bool {
        *self == Self { named: self.named, ..other.clone() }
    }
}

/// Who plays while the GPU engine loads, in provenance.
pub const LOADING: &str = " x-crab-fallback=gpu-loading";

#[derive(Default)]
struct Builds {
    /// The build to run next: a newer request replaces one not yet started.
    wanted: Option<PlayerKey>,
    building: Option<PlayerKey>,
    /// The player last asked for: a build for another key that finishes
    /// after it does not replace its finished player.
    latest: Option<PlayerKey>,
    /// The one finished player (or the build's error): the session's only
    /// cache, but for `first`. Readers clone it.
    done: Option<(PlayerKey, std::result::Result<Built, String>)>,
    /// crab-deep-v2 while the GPU engine loads ([`PlayerKey::stand_in`]).
    first: Option<(PlayerKey, Built)>,
    /// Somebody was told of it, or played with it: how the load of the other
    /// ends is said once.
    relied: bool,
    quit: bool,
    /// Builds started, for tests.
    started: usize,
}

impl Builds {
    /// The finished player for `key`.
    fn built(&self, key: &PlayerKey) -> Option<Built> {
        match (&self.done, &self.first) {
            (Some((k, Ok(built))), _) | (_, Some((k, built))) if k == key => Some(built.clone()),
            (Some((k, Ok(built))), _) if k.is_but_for_the_name(key) && built.1.0 == HYBRID => Some(built.clone()),
            _ => None,
        }
    }

    /// The finished GPU engine is kept under the key it is asked for by now,
    /// and may fetch its second network if that names it, as after a load.
    fn keep_as(&mut self, key: &PlayerKey) {
        if let Some((k, Ok(_))) = &mut self.done
            && k.is_but_for_the_name(key)
        {
            *k = key.clone();
            MAY_FETCH.store(key.named, Ordering::Relaxed);
        }
    }

    /// If the load for `key`, which a stand-in was used for, has ended: the
    /// next answer says how.
    fn tell_load(&mut self, key: &PlayerKey) {
        if let Some((k, Ok((_, actual)))) = &self.done
            && k == key
            && key.stand_in().is_some()
            && std::mem::take(&mut self.relied)
        {
            let mark = if actual.0 == HYBRID { GPU_READY } else { GPU_NOT_LOADED };
            *LOAD_UNTOLD.lock().unwrap_or_else(|p| p.into_inner()) = Some(mark);
        }
    }

    /// Who can play for `key` now: its player, or the one that stands in.
    fn plays(&self, key: &PlayerKey) -> Option<Built> {
        self.built(key).or_else(|| {
            let (player, (name, _)) = self.built(&key.stand_in()?)?;
            Some((player, (name, LOADING.into())))
        })
    }
}

/// One thread builds players, one at a time, newest request first; it is
/// joined (its build finished) when the last session holding it ends.
pub struct Builder {
    shared: Arc<(Mutex<Builds>, std::sync::Condvar)>,
    thread: Option<JoinHandle<()>>,
}

impl Builder {
    fn new() -> Self {
        let shared: Arc<(Mutex<Builds>, std::sync::Condvar)> = Arc::default();
        let work = shared.clone();
        let thread = std::thread::spawn(move || {
            let (lock, cv) = &*work;
            loop {
                let key = {
                    let mut b = lock.lock().expect("builds");
                    while b.wanted.is_none() && !b.quit {
                        b = cv.wait(b).expect("builds");
                    }
                    if b.quit {
                        return;
                    }
                    let key = b.wanted.take().unwrap();
                    if b.built(&key).is_some() {
                        // Named while the same engine was loading unnamed.
                        b.keep_as(&key);
                        cv.notify_all();
                        continue;
                    }
                    b.building = Some(key.clone());
                    steps::step("builder: takes the request");
                    b.started += 1;
                    key
                };
                let build = |key: &PlayerKey| {
                    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| build_player(&key.player, &key.klv, key.threads, key.named)))
                        .unwrap_or_else(|p| Err(anyhow!("x-crab-internal {}", panic_text(&*p))))
                        .map_err(|e| format!("{e:#}"))
                };
                if let Some(first) = key.stand_in() {
                    // If it cannot be built, neither can the other, which says why.
                    let there = lock.lock().expect("builds").built(&first);
                    let built = there.map_or_else(|| build(&first), Ok);
                    let mut b = lock.lock().expect("builds");
                    b.first = built.ok().map(|built| (first, built));
                    cv.notify_all();
                    if b.quit || b.latest.as_ref() != Some(&key) {
                        // Another player is wanted by now.
                        b.building = None;
                        continue;
                    }
                }
                #[cfg(test)]
                hold_builds();
                let r = build(&key);
                steps::step(if r.is_ok() { "builder: has the player" } else { "builder: the build failed" });
                let mut b = lock.lock().expect("builds");
                // Crab chose the GPU engine by itself: without it, the CPU
                // engine that stands in plays on.
                let r = match (r, &b.first) {
                    (Err(why), Some((first, (player, (name, _))))) if key.stand_in().as_ref() == Some(first) => {
                        eprintln!("{}", weights_fallback_line(&key.player, &why));
                        Ok((player.clone(), (name.clone(), " x-crab-fallback=weights-unavailable".into())))
                    }
                    (r, _) => r,
                };
                b.building = None;
                let keeps = matches!(&b.done, Some((k, Ok(_))) if b.latest.as_ref() == Some(k));
                if b.latest.as_ref() == Some(&key) {
                    b.first = None;
                }
                if b.latest.as_ref() == Some(&key) || !keeps {
                    let latest = b.latest.as_ref() == Some(&key);
                    b.done = Some((key.clone(), r));
                    if latest {
                        b.tell_load(&key);
                    }
                }
                cv.notify_all();
            }
        });
        Self { shared, thread: Some(thread) }
    }

    /// The error of the last build for `key`, taken: it is reported once,
    /// and the next request builds again.
    fn take_failure(&self, key: &PlayerKey) -> Option<String> {
        let mut b = self.shared.0.lock().expect("builds");
        match &b.done {
            Some((k, Err(_))) if k == key => match b.done.take() {
                Some((_, Err(e))) => Some(e),
                _ => None,
            },
            _ => None,
        }
    }

    /// Ask for the player for `key`: nothing to do when it is built or being
    /// built; a failed build is tried again.
    fn request(&self, key: &PlayerKey) {
        let (lock, cv) = &*self.shared;
        let mut b = lock.lock().expect("builds");
        b.latest = Some(key.clone());
        let built = b.built(key).is_some();
        if built {
            b.keep_as(key);
        }
        if built && key.player == HYBRID {
            b.first = None;
        }
        if built || b.building.as_ref() == Some(key) {
            // Built or being built: anything queued is obsolete.
            b.wanted = None;
            return;
        }
        b.wanted = Some(key.clone());
        steps::step("a player is asked for");
        cv.notify_all();
    }

    #[cfg(test)]
    fn started(&self) -> usize {
        self.shared.0.lock().expect("builds").started
    }

    #[cfg(test)]
    fn finished(&self) -> Option<PlayerKey> {
        self.shared.0.lock().expect("builds").done.as_ref().map(|(k, _)| k.clone())
    }

    /// The finished player for `key`, if there is one now.
    fn ready(&self, key: &PlayerKey) -> Option<Built> {
        self.shared.0.lock().expect("builds").built(key)
    }

    /// `who` answers for `key`, perhaps standing in for the one still loading.
    fn rely(&self, key: &PlayerKey, who: &(String, String)) {
        if who.1 == LOADING {
            let mut b = self.shared.0.lock().expect("builds");
            b.relied = true;
            // Unless that load has ended this moment.
            b.tell_load(key);
        }
    }

    /// Who can play a turn for `key` now ([`Builds::plays`]).
    fn ready_to_play(&self, key: &PlayerKey) -> Option<Built> {
        self.shared.0.lock().expect("builds").plays(key)
    }

    /// Wait for the build of `key` until `deadline` or `stop`: the player,
    /// the build's error, or `None` when it is still loading (or no longer
    /// asked for).
    /// `precise`: an answer is due at `deadline` (else it is a report tick).
    fn wait(&self, key: &PlayerKey, deadline: Option<Instant>, stop: Option<&AtomicBool>, precise: bool) -> Option<Result<Built>> {
        self.wait_for(Builds::built, key, deadline, stop, precise)
    }

    /// The same for whoever can play a turn for `key` first.
    fn wait_to_play(&self, key: &PlayerKey, deadline: Option<Instant>, stop: Option<&AtomicBool>, precise: bool) -> Option<Result<Built>> {
        let built = self.wait_for(Builds::plays, key, deadline, stop, precise);
        if let Some(Ok((_, who))) = &built {
            self.rely(key, who);
        }
        built
    }

    fn wait_for(
        &self, who: fn(&Builds, &PlayerKey) -> Option<Built>, key: &PlayerKey, deadline: Option<Instant>, stop: Option<&AtomicBool>, precise: bool,
    ) -> Option<Result<Built>> {
        let (lock, cv) = &*self.shared;
        // What the builds say now: Some(Some(r)) finished, Some(None) no
        // longer asked for, None still building.
        let state = |b: &Builds| match (who(b, key), &b.done) {
            (Some(built), _) => Some(Some(Ok(built))),
            (_, Some((k, Err(e)))) if k == key => Some(Some(Err(anyhow!(e.clone())))),
            _ if b.building.as_ref() != Some(key) && b.wanted.as_ref() != Some(key) => Some(None),
            _ => None,
        };
        if deadline.is_none() && stop.is_none() {
            // No clock: sleep until the builder says it is done.
            let mut b = lock.lock().expect("builds");
            loop {
                if let Some(r) = state(&b) {
                    return r;
                }
                b = cv.wait(b).expect("builds");
            }
        }
        wait_for(deadline, precise, stop, || state(&lock.lock().expect("builds"))).flatten()
    }
}

impl Drop for Builder {
    fn drop(&mut self) {
        let loads = {
            let mut b = self.shared.0.lock().unwrap_or_else(|p| p.into_inner());
            b.quit = true;
            b.wanted = None;
            b.building.as_ref().is_some_and(|k| k.stand_in().is_some())
        };
        self.shared.1.notify_all();
        // The GPU engine that nobody asked for by name loads for seconds, and
        // cannot be told to stop: Crab ends without it.
        if let Some(t) = self.thread.take()
            && (cfg!(test) || !loads)
        {
            let _ = t.join();
        }
    }
}

/// Build `player` for a lexicon's leaves: the hybrid's verified weights
/// first (found or fetched), then the player and who it really runs as.
/// Whether a built player is the hybrid (not crab-deep-v2 standing in for
/// it).
pub(super) fn runs_hybrid(actual: &(String, String)) -> bool {
    actual.0 != CHAMPION && !crate::crab::gpu_failed()
}

/// Tests only: build crab-deep-v2 under the hybrid's name, whose search is
/// `MOCK_SEARCH`, so that the hybrid's path runs on any machine.
#[cfg(test)]
pub(super) static FORCE_HYBRID: AtomicBool = AtomicBool::new(false);

/// Tests only: hold every player build while this is set, as a slow model
/// load would, but for crab-deep-v2 where it stands in.
#[cfg(test)]
pub(super) static HOLD_BUILDS: AtomicBool = AtomicBool::new(false);

/// Tests only: under [`FORCE_HYBRID`], the GPU engine does not load.
#[cfg(test)]
pub(super) static FAIL_LOAD: AtomicBool = AtomicBool::new(false);

/// Tests only: how many builds have entered the hold, so a test can wait
/// for one to be held instead of guessing with a sleep.
#[cfg(test)]
pub(super) static HELD_BUILDS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// Tests only: take the neural device as present, so the weights' paths
/// run on a CPU build.
#[cfg(test)]
pub(super) static ASSUME_DEVICE: AtomicBool = AtomicBool::new(false);

fn device_present() -> bool {
    #[cfg(test)]
    if ASSUME_DEVICE.load(Ordering::Relaxed) {
        return true;
    }
    crate::neural_device().is_ok()
}

/// The weights path this process set from the manifest, so that a later
/// build can tell it from one the user gave.
static RESOLVED: Mutex<Option<std::ffi::OsString>> = Mutex::new(None);

/// The hybrid's weights could not be had: every command-line mode plays
/// crab-deep-v2, says so once on stderr, and records why in provenance.
/// (Match and arena runs never come here; they keep exit 4.)
/// The one line every interactive mode prints when it falls back for want
/// of weights (quoted in the README).
pub(super) fn weights_fallback_line(player: &str, why: &str) -> String {
    format!("crab: {player}'s weights are not available ({why}); playing crab-deep-v2 on the CPU instead")
}

fn weights_fallback(player: &str, klv: &Path, threads: usize, why: &str) -> Result<Built> {
    static SAID: AtomicBool = AtomicBool::new(false);
    if !SAID.swap(true, Ordering::Relaxed) {
        let why = why.split_whitespace().collect::<Vec<_>>().join(" ");
        eprintln!("{}", weights_fallback_line(player, &why));
    }
    let mut built = crate::deep_variant(CHAMPION, klv, threads)?.context("x-crab-internal no champion")?;
    built.cpu_fallback = true;
    let actual = built.actual(player);
    Ok((Arc::new(Mutex::new(built)), (actual.player, " x-crab-fallback=weights-unavailable".into())))
}

/// Tests only: see [`HOLD_BUILDS`].
#[cfg(test)]
fn hold_builds() {
    if HOLD_BUILDS.load(Ordering::Relaxed) {
        HELD_BUILDS.fetch_add(1, Ordering::Relaxed);
        while HOLD_BUILDS.load(Ordering::Relaxed) {
            std::thread::sleep(Duration::from_millis(5));
        }
        steps::step("build: no longer held by the test");
    }
}

fn build_player(player: &str, klv: &Path, threads: usize, asked: bool) -> Result<Built> {
    MAY_FETCH.store(asked, Ordering::Relaxed);
    #[cfg(test)]
    if FORCE_HYBRID.load(Ordering::Relaxed) && !crate::crab::gpu_failed() {
        ensure!(player == CHAMPION || !FAIL_LOAD.load(Ordering::Relaxed), "x-crab-weights-unavailable the net is made to fail");
        let mut built = crate::deep_variant(CHAMPION, klv, threads)?.context("x-crab-internal no champion")?;
        built.outlive_gpu();
        return Ok((Arc::new(Mutex::new(built)), (player.into(), String::new())));
    }
    let named = std::env::var_os("CRAB_SPATIAL_LEAF_MODEL").filter(|v| !v.is_empty());
    let explicit = player != CHAMPION && named.is_some() && named != *RESOLVED.lock().unwrap_or_else(|p| p.into_inner());
    if explicit {
        // A file the user named must be there, GPU or not: exit 4 otherwise.
        let path = PathBuf::from(named.as_ref().expect("named"));
        ensure!(path.is_file(), "x-crab-weights-unavailable the weights file {} (--weights or CRAB_SPATIAL_LEAF_MODEL) is not a readable file", path.display());
    }
    // The device comes first: without one the hybrid plays as crab-deep-v2
    // (or refuses, where the mode keeps the GPU error) and its weights are
    // never looked for, on disk or on the network.
    let device = player != CHAMPION && device_present();
    if device && !explicit {
        // The hybrid's net: verified from the release manifest, downloaded
        // on first use (crab_arena::weights).
        let net = if asked {
            crab_arena::weights::resolve("crab-net")
        } else {
            crab_arena::weights::Store::from_env().and_then(|s| s.find("crab-net")?.context("the file here is damaged: `crab fetch crab-net` replaces it"))
        };
        match net {
            Ok(path) => {
                // SAFETY: no search on the GPU runs while a player is built
                // (one search at a time, and the CPU's beside it reads no
                // environment), and the other threads of ours read it only
                // through std::env, which locks.
                unsafe { std::env::set_var("CRAB_SPATIAL_LEAF_MODEL", &path) };
                *RESOLVED.lock().unwrap_or_else(|p| p.into_inner()) = Some(path.into_os_string());
            }
            Err(e) => return weights_fallback(player, klv, threads, &format!("{e:#}")),
        }
    }
    let mut built = match crate::deep_variant(player, klv, threads) {
        Ok(built) => built.context("x-crab-internal unknown player")?,
        // Verified weights that still would not load: the same fallback,
        // unless the user named the file.
        Err(e) if device && !explicit => return weights_fallback(player, klv, threads, &format!("{e:#}")),
        Err(e) if player != CHAMPION && crab_arena::weights::is_unavailable(&e) => return Err(e),
        Err(e) if player != CHAMPION => bail!("x-crab-weights-unavailable {e:#}"),
        Err(e) => return Err(e),
    };
    built.outlive_gpu();
    let actual = built.actual(player);
    let mut tag = actual.model_sha256.map(|s| format!(" model={}", &s[..s.len().min(8)])).unwrap_or_default();
    if built.cpu_fallback {
        tag += if crate::crab::gpu_failed() { " x-crab-fallback=gpu-failed" } else { " x-crab-fallback=no-cuda" };
    }
    Ok((Arc::new(Mutex::new(built)), (actual.player, tag)))
}

/// The opponent's tiles are known in part with tiles still in the bag: the
/// analysers deal worlds that hold them, and play the turn too. (With the
/// bag empty the opponent holds every unseen tile in any case.)
pub fn knows_opponent_tiles(pos: &Position) -> bool {
    !pos.opponent_pins().is_empty()
}

/// The analyser's name on the wire.
pub const ANALYSER: &str = "anytime-analysis";

/// The search a report's numbers come from: the hybrid's net, or the
/// classical analysis (the hybrid's opening included).
fn searched_by(who: &(String, String)) -> &str {
    if who.0 == CHAMPION { ANALYSER } else { &who.0 }
}

/// The table's heading in the text modes when the hybrid was asked for.
fn searched_line(r: &Report, who: &(String, String)) -> String {
    if who.0 == CHAMPION && who.1.is_empty() {
        return String::new();
    }
    let failed = if r.stop.is_some() && gpu_failure_untold() { format!("{}\n", gpu_failed_notice()) } else { String::new() };
    let load = r.stop.and_then(|_| load_untold(who)).map_or(String::new(), |mark| load_notice(mark) + "\n");
    format!("{failed}{load}searched by {}{}\n", searched_by(who), who.1)
}

/// A line under the final table in the text modes, if one is called for.
fn under_table(r: &Report, pos: &Position, model: RackBelief) -> String {
    if r.stop.is_some() && last_move_missing(pos, model) { format!("{LAST_MOVE_UNKNOWN}\n") } else { String::new() }
}

/// What a report in JSON says beside its numbers: who searched, what dealt the
/// opponent's tiles, and on the last one the notices, `more` among them.
fn tell_json(v: &mut serde_json::Value, r: &Report, pos: &Position, who: &(String, String), model: RackBelief, more: Vec<String>) {
    v["search"] = serde_json::json!(searched_by(who));
    v["rack_model"] = serde_json::json!(rack_model_used(pos, model).to_string());
    let mut notices = more;
    if r.stop.is_some() && let Some(mark) = load_untold(who) {
        notices.push(load_notice(mark));
    }
    if r.stop.is_some() && last_move_missing(pos, model) {
        notices.push(no_last_move_notice());
    }
    if !notices.is_empty() {
        v["notice"] = serde_json::json!(notices.join("; "));
    }
}

/// How an analysis deals the opponent's rack: by the rack model, around the
/// tiles known to be on it. The default deals uniformly.
#[derive(Default)]
struct RootDeals {
    /// A weighted mode on a pinned position runs SNIS over the pinned deal's
    /// joint (split, L') densities. A deal without them, and every unweighted
    /// mode, deals the pinned law unweighted (a weighted mode then reads as
    /// its unweighted counterpart in `PinnedRack::prepare`).
    pinned_snis: Option<crab_core::belief::snis::Pinned>,
    pinned: Option<crab_core::belief::pins::PinnedRack>,
    belief: Option<crab_core::belief::RootBelief>,
}

impl RootDeals {
    /// Read the opponent's last move. Inference stops at its rack limit or a
    /// share of the time to `deadline`; a search without a time limit gives
    /// it a fixed minute, which the rack limit ends first in practice.
    /// Tiles known on the opponent's rack (the CGP's opponent field and the
    /// analyst's pins) are on it in every world, and the rack model deals
    /// the rest given them (crab_core::belief::pins).
    fn prepare(data: &Data, pos: &Position, view: &crab_core::player::View, model: RackBelief, seed: u64, deadline: Instant) -> Self {
        use crab_core::belief::{RootBelief, pins::PinnedRack, snis};
        let pins = pos.opponent_pins();
        if pins.is_empty() {
            return Self { pinned_snis: None, pinned: None, belief: RootBelief::prepare(&data.kwg, &data.klv, view, model, seed, deadline) };
        }
        let pinned_snis = snis::Pinned::prepare(&data.kwg, &data.klv, view, model, &pins, seed, deadline);
        let pinned = pinned_snis.is_none().then(|| PinnedRack::prepare(&data.kwg, &data.klv, view, model, &pins, seed, deadline));
        Self { pinned_snis, pinned, belief: None }
    }

    /// World `world`'s rack, or `None` for a uniform deal.
    fn sample(&self, world: u64, rng: &mut Rng) -> Option<crab_core::belief::snis::TracedLeave> {
        match (&self.pinned_snis, &self.pinned) {
            (Some(p), _) => Some(p.sample_world(world, rng)),
            (None, Some(p)) => Some(crab_core::belief::snis::TracedLeave { rack: p.sample(rng), leave: [0; 27], log_ratio: 0., scored: false }),
            (None, None) => self.belief.as_ref().map(|b| b.sample_world(world, rng)),
        }
    }

    /// The worlds are not dealt uniformly.
    fn informed(&self) -> bool {
        self.pinned_snis.is_some() || self.pinned.is_some() || self.belief.is_some()
    }

    fn weigher<'a>(&'a self, data: &'a Data) -> Option<crab_core::belief::snis::Weigher<'a>> {
        use crab_core::belief::snis;
        match &self.pinned_snis {
            Some(p) => Some(p.weigher(&data.kwg, &data.klv, snis::threads())),
            None => self.belief.as_ref().and_then(|b| b.weigher(&data.kwg, &data.klv, snis::threads())),
        }
    }

    fn approximate(&self) -> bool {
        self.pinned.as_ref().is_some_and(|p| p.approximate())
    }
}

/// Tests only: for each analysis since the list was emptied, the CPU's beside
/// the net among them, whether the opponent's racks were read from their last
/// move.
#[cfg(test)]
pub static DEALT: Mutex<Vec<bool>> = Mutex::new(Vec::new());

/// Every rack the opponent can hold, weighed by their last move, in `time` from
/// now at most. With more than seven tiles in the bag 300 ms are tried first,
/// so that a first table comes soon. They are short of it on few threads or a
/// full machine, and a read that is not finished counts for nothing: it then
/// gets up to two seconds.
fn weighed(data: &Data, view: &View, model: RackBelief, pins: &crab_core::belief::pins::Pins, time: Duration, threads: usize) -> crab_core::belief::late::RackWeights {
    use crab_core::belief::late::{Basis, RackWeights};
    let of = |time| RackWeights::of(&data.kwg, &data.klv, view, model, (!pins.is_empty()).then_some(pins), Instant::now() + time, threads);
    if view.unseen.iter().map(|&n| usize::from(n)).sum::<usize>() - view.opponent_rack_size <= 7 {
        return of(time);
    }
    let soon = Duration::from_millis(300);
    let racks = of(time.min(soon));
    if racks.basis() != Basis::Physical || time <= soon || model == RackBelief::Uniform || !crab_core::belief::readable(view) {
        return racks;
    }
    of(time.min(Duration::from_secs(2)))
}

/// A classical analysis of `pos`, run on this thread: the move list, the
/// known opponent tiles in every world, and otherwise the rack model's deals.
#[allow(clippy::too_many_arguments)]
fn classical(
    data: &Data,
    pos: &Position,
    req: &Request,
    moves: Vec<(Action, i32)>,
    width: usize,
    model: RackBelief,
    threads: usize,
    flag: &AtomicBool,
    start: Instant,
    until: Option<Instant>,
    behind: bool,
    answer: &mut dyn FnMut(&Report),
) -> Result<Report> {
    let view = pos.view()?;
    let until = until.or_else(|| req.movetime.map(|ms| start + Duration::from_millis(ms)));
    // Every search uses the word map, which may still be building after a
    // load and cannot see `stop`: wait for it watching the stop and the time,
    // and end with the static field if either comes first.
    // Meanwhile the static field is the progress report, on the interval.
    let interval = Duration::from_millis(req.interval_ms.clamp(50, 60_000));
    let mut tick = start + interval;
    loop {
        let wake = until.map_or(tick, |u| u.min(tick));
        if data.words_ready(Some(wake), flag) {
            break;
        }
        if flag.load(Ordering::Relaxed) || until.is_some_and(|u| Instant::now() >= u) {
            let r = static_report_among(data, pos, &moves, start, if flag.load(Ordering::Relaxed) { "stop" } else { "movetime" });
            answer(&r);
            return Ok(r);
        }
        let mut r = static_report_among(data, pos, &moves, start, "stop");
        r.stop = None;
        answer(&r);
        tick += interval;
    }
    steps::step("analysis: has the word map");
    // The time to read the opponent's last move runs from here. The request may
    // be seconds old: the CPU's analysis beside the net begins that late.
    let now = Instant::now();
    let deadline = until.unwrap_or(now + Duration::from_secs(60));
    // Every rack the opponent can hold is weighed at bags 1 to 7, and up to 14
    // for the search that plays to the end.
    use crab_core::belief::late;
    let bag = pos.bag()?;
    let time = until.map(|u| u.saturating_duration_since(start));
    let whole = req.worlds.is_none() && req.threshold_z.is_none() && req.max_level.is_none() && req.plies.is_none() && req.depth.is_none()
        && analysis::plays_to_the_end(bag, threads, time);
    let racks = ((1..=7).contains(&bag) || (8..=late::MOST_BAG).contains(&bag) && whole)
        .then(|| weighed(data, &view, model, &pos.opponent_pins(), deadline.saturating_duration_since(now) / 4, threads));
    // Read in time and still without the static part: no rack could have
    // played the last move.
    let unread = racks.as_ref().is_some_and(|r| r.basis() == late::Basis::Proposal) && until.is_none_or(|u| Instant::now() < u);
    let deals = if racks.is_some() { RootDeals::default() } else { RootDeals::prepare(data, pos, &view, model, req.seed, deadline) };
    #[cfg(test)]
    DEALT.lock().unwrap_or_else(|p| p.into_inner()).push(match &racks {
        Some(r) => !r.is_uniform(),
        None => deals.informed(),
    });
    let sampler = |world: u64, rng: &mut Rng| deals.sample(world, rng);
    // A weighted belief's worlds are scored for their likelihood as the
    // analysis runs; every mean, gap and SE applies the weights.
    let weigher = deals.weigher(data);
    let settings = Settings {
        width,
        moves,
        matched: req.matched(pos, data)?,
        multipv: req.multipv,
        threads,
        seed: req.seed,
        interval: Duration::from_millis(req.interval_ms.clamp(50, 60_000)),
        max_level: req.max_level,
        plies: req.plies.or(req.depth),
        sampler: deals.informed().then_some(&sampler as &analysis::RackSampler),
        weigher: weigher.as_ref(),
        racks: racks.as_ref(),
        // A width the user named is kept.
        widen: req.width.is_none(),
        summaries: req.summaries,
        behind,
        at_once: !behind,
        best_only: req.best_only,
        ..Settings::default()
    };
    let limits = Limits { stop: flag, until, leader_worlds: req.worlds, threshold_z: req.threshold_z };
    // Every report's time runs from `start` (the request's arrival), set-up
    // included.
    let rack_approximate = deals.approximate();
    let impossible = || unread || weigher.as_ref().is_some_and(|w| w.likelihood.impossible());
    steps::step("analysis: has the racks");
    let mut timed = |r: &Report| {
        let mut r = r.clone();
        r.elapsed = start.elapsed();
        r.rack_approximate = rack_approximate;
        r.belief_impossible = impossible();
        answer(&r);
    };
    let mut report = analysis::analyze(&data.kwg, &data.klv, &view, &settings, &limits, &mut timed);
    report.elapsed = start.elapsed();
    report.rack_approximate = rack_approximate;
    report.belief_impossible = impossible();
    Ok(report)
}

/// Session state shared by every mode.
pub struct Engine {
    /// The current position's lexicon data, once a position or lexicon has
    /// been loaded: nothing is read before then.
    data: Option<Arc<Data>>,
    data_dir: Option<String>,
    library: std::collections::HashMap<String, Arc<Data>>,
    /// The session's lexicon: a position that names none uses it.
    pub lexicon: String,
    pub threads: usize,
    pub rack_model: RackBelief,
    /// The player for game turns, as it was asked for: crab-deep-v2, the neural
    /// hybrid, or `best` ([`Self::engine`]).
    pub player: String,
    pub position: Option<Position>,
    pub game: Vec<Turn>,
    pub cursor: usize,
    pub running: Option<Running>,
    pub orphans: Orphans,
    /// The thread that sees to the running analysis's answer.
    watch: Option<clock::Job>,
    /// Builds the game player, one at a time, and keeps the one finished
    /// player with who it really runs as (read once when built: a stopped
    /// search may still hold the player's lock, and the reader never waits
    /// for it). A stopped search keeps an older player only until it ends.
    /// Shared across a data-path reset so builds stay one at a time.
    pub builder: Arc<Builder>,
    /// This session's timed turns answered late: see [`Late`].
    pub late: Arc<Late>,
    /// The best static move of the last position asked about, and what it is
    /// the best move of.
    still: Option<(Arc<Data>, View, Still)>,
}

/// A position's best static move, worked out on a thread of its own as soon as
/// the position is set, so that a turn of a millisecond has it at hand.
type Still = Arc<OnceLock<(Action, i32)>>;

/// Timed turns whose search had not returned at the deadline: answered with
/// the leader the search had published (`partial`), or, with none published,
/// the best static move (`overran`). Reported in the trace of each such turn.
#[derive(Default, Debug)]
pub struct Late {
    pub partial: std::sync::atomic::AtomicU64,
    pub overran: std::sync::atomic::AtomicU64,
}

impl Late {
    fn tally(&self) -> String {
        format!("late turns this session: partial={} overran={}", self.partial.load(Ordering::Relaxed), self.overran.load(Ordering::Relaxed))
    }
}

/// How long after its `movetime` or a `stop` an analysis may still answer by itself: the
/// worlds in progress then usually finish within a few ms.
const GRACE: Duration = Duration::from_millis(20);

/// What an analysis shares with the thread that watches its time and `stop`.
struct Answers<F> {
    sink: F,
    latest: Option<(Report, (String, String))>,
    /// When a progress report last went out, and the level of the last one
    /// with a value.
    sent: Instant,
    level: Option<usize>,
    /// The final report is out, or on its way.
    ended: bool,
}

/// Tests only: hold a turn's search result this long after the search
/// returns, as a loaded scheduler can.
#[cfg(test)]
pub(super) static RETURN_DELAY_MS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Tests only: the priority of the thread that last waited for a player.
#[cfg(all(test, windows))]
pub(super) static WAITED_AT: std::sync::atomic::AtomicI32 = std::sync::atomic::AtomicI32::new(0);

/// Tests only: while set, a turn's search holds its result after it
/// returns, until the test clears it; `HELD` counts the searches held.
#[cfg(test)]
pub(super) static HOLD_SEARCH: AtomicBool = AtomicBool::new(false);
#[cfg(test)]
pub(super) static HELD: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// Tests only: while set, a classical analysis holds back its final report.
#[cfg(test)]
pub(super) static HOLD_ANALYSIS: AtomicBool = AtomicBool::new(false);
/// Tests only: while set, a classical analysis panics after its first report
/// with a value, and a turn once its search is done.
#[cfg(test)]
pub(super) static FAIL: AtomicBool = AtomicBool::new(false);
/// How many analyses did.
#[cfg(test)]
pub(super) static FAILED: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
/// The final report it held back.
#[cfg(test)]
pub(super) static HELD_REPORT: Mutex<Option<Report>> = Mutex::new(None);

/// Why a turn answers with the best static move when its grant was spent
/// before it could search.
pub(super) const SPENT: &str = "the player ran past its deadline: the grant was spent before it could search";

impl Engine {
    /// Which RackNet runs for the loaded lexicon, or ignoring the lexicon
    /// before one is loaded.
    /// The RackNet this session's word lists bind, or `unresolved` before
    /// any have loaded (a failed lexicon load included): the binding
    /// depends on the lexicon.
    pub fn racknet_provenance(&self) -> String {
        match &self.data {
            Some(d) => crab_core::belief::multiset::provenance_for(&d.kwg.sha256(), &d.klv.sha256()),
            None => "unresolved (no word lists loaded)".into(),
        }
    }
}

impl Engine {
    pub fn new(opts: &Options) -> Self {
        Self {
            lexicon: opts.lexicon.to_ascii_uppercase(),
            data: None, data_dir: opts.data.clone(), library: Default::default(), threads: opts.threads, rack_model: opts.rack_model,
            player: opts.player.clone(), position: None, game: Vec::new(), cursor: 0, running: None,
            orphans: Default::default(), watch: None, builder: Arc::new(Builder::new()), late: Default::default(), still: None,
        }
    }

    /// A second engine on this one's word lists, player, settings and game,
    /// for a job that runs several searches while the reader stays free. It
    /// waits for this engine's stopped searches, and this one for its.
    pub fn twin(&self) -> Self {
        Self {
            data: self.data.clone(), data_dir: self.data_dir.clone(), library: self.library.clone(), lexicon: self.lexicon.clone(),
            threads: self.threads, rack_model: self.rack_model, player: self.player.clone(), position: self.position.clone(),
            game: self.game.clone(), cursor: self.cursor, running: None, orphans: self.orphans.clone(), watch: None,
            builder: self.builder.clone(), late: self.late.clone(), still: None,
        }
    }

    /// The current data: the lexicon of the position, or the one last set.
    pub fn data(&self) -> Result<Arc<Data>> {
        self.data.clone().context("no-position")
    }

    /// The name of the word list in use.
    pub fn lexicon_here(&self) -> String {
        self.data.as_ref().map_or_else(|| self.lexicon.clone(), |d| d.lexicon.clone())
    }

    /// The data for `lexicon`, loaded the first time; the current data and
    /// position are not touched.
    pub fn load(&mut self, lexicon: &str) -> Result<Arc<Data>> {
        let lexicon = lexicon.to_ascii_uppercase();
        if !self.library.contains_key(&lexicon) {
            let d = Arc::new(Data::find(self.data_dir.as_deref(), &lexicon)?);
            d.build_words();
            self.library.insert(lexicon.clone(), d);
        }
        self.start_racknet();
        Ok(self.library[&lexicon].clone())
    }

    /// Start resolving RackNet V2 in the background when the session's
    /// model uses it (racknet, or bayesian, whose proposal it is). Never
    /// waits: a turn before it is ready deals from the fallback.
    pub fn start_racknet(&self) {
        if uses_racknet(self.rack_model) {
            crab_core::belief::multiset::resolve_in_background();
        }
    }

    /// Wait until RackNet V2 has resolved (or failed to) when the session's
    /// model uses it: `isready`, as initialization, and the modes without a
    /// handshake (the bot, a one-shot analysis) before their first search.
    /// Which model then runs depends on the lexicon, and the first such
    /// root says so on stderr.
    pub fn resolve_racknet(&self) {
        if uses_racknet(self.rack_model) {
            let _ = crab_core::belief::multiset::load();
        }
    }

    /// Make `lexicon` the session's lexicon and the current data, loading
    /// it now.
    pub fn use_lexicon(&mut self, lexicon: &str) -> Result<()> {
        let data = self.load(lexicon)?;
        self.lexicon = data.lexicon.clone();
        self.data = Some(data);
        Ok(())
    }

    /// Join finished orphans, reporting any that failed.
    fn reap(&mut self) {
        let mut orphans = self.orphans.lock().expect("orphans");
        let (done, live): (Vec<_>, Vec<_>) = std::mem::take(&mut *orphans).into_iter().partition(|h| h.is_finished());
        *orphans = live;
        for h in done {
            if let Err(p) = h.join() {
                eprintln!("crab: error: x-crab-internal a stopped search failed: {}", panic_text(&*p));
            }
        }
    }

    fn join(r: Running) {
        if let Err(p) = r.handle.join() {
            eprintln!("crab: error: x-crab-internal search failed: {}", panic_text(&*p));
        }
    }

    pub fn busy(&mut self) -> bool {
        // A job that has answered may still be ending: the next search waits
        // for it, the reader does not.
        if let Some(r) = self.running.take_if(|r| r.done.load(Ordering::Acquire) || r.handle.is_finished()) {
            self.orphans.lock().expect("orphans").push(r.handle);
        }
        if self.running.is_none() {
            self.orphans.lock().expect("orphans").extend(self.watch.take());
        }
        self.reap();
        self.running.is_some()
    }

    /// A new session that looks for its engine already.
    pub fn looking(opts: &Options) -> Self {
        let e = Self::new(opts);
        e.start_engine();
        e
    }

    /// The engine that plays: the one asked for, or the best one here, which
    /// is crab-deep-v2 for every word list but [`MEASURED`].
    pub fn engine(&self) -> &str {
        if self.player != BEST {
            return &self.player;
        }
        let lexicon = self.data.as_ref().map_or(&self.lexicon, |d| &d.lexicon);
        let measured = lexicon == MEASURED;
        #[cfg(test)]
        let measured = measured || lexicon == "TINY";
        if measured {
            return best_engine();
        }
        static SAID: AtomicBool = AtomicBool::new(false);
        if !SAID.swap(true, Ordering::Relaxed) {
            eprintln!("crab: the engine is {CHAMPION}, on the processor: the GPU engine's network was measured on {MEASURED} only, and the word list is {lexicon}");
        }
        CHAMPION
    }

    /// Look for the best engine on a thread of its own, if none is named, so
    /// that the first position does not wait for it.
    pub fn start_engine(&self) {
        if self.player == BEST {
            std::thread::spawn(found);
        }
    }

    /// The key of the session's player for `threads` on the current data.
    fn key(&self, threads: usize) -> Result<PlayerKey> {
        let data = self.data()?;
        Ok(PlayerKey { player: self.engine().into(), named: self.player == HYBRID, klv: data.klv_path.clone(), kwg: data.kwg.sha256(), threads })
    }

    /// Build the player the current settings need and wait for it, as UCI
    /// engines load on `isready`, so the first turn's clock is spent
    /// searching. Errors wait for the turn that needs the player.
    /// Before any position, the session's lexicon is read here too, so a
    /// `position` and `go` sent together after `readyok` find it loaded.
    /// The error when it cannot be read or fetched: `isready` says it, and
    /// answers all the same.
    ///
    /// While the GPU engine that nobody named loads, crab-deep-v2 can play and
    /// that is enough here; see [`Self::warm_all`].
    pub fn warm(&mut self) -> Option<anyhow::Error> {
        self.warm_for(Builder::wait_to_play)
    }

    /// What an analysis by a command with one answer needs: the GPU engine only
    /// where it takes part ([`Self::route`]), else the word list alone.
    pub fn warm_analysis(&mut self, req: &Request) {
        let bag = self.position.as_ref().and_then(|p| p.bag().ok());
        if bag.is_some_and(|n| n >= 8) && !req.classical_only() {
            self.warm_all();
        } else if let Some(d) = &self.data {
            d.kwg.word_map();
        }
    }

    /// As [`Self::warm`], for a command with one answer, which has no later turn for the
    /// GPU engine to play: it waits for that one, before its clock starts.
    pub fn warm_all(&mut self) -> Option<anyhow::Error> {
        self.warm_for(Builder::wait)
    }

    #[allow(clippy::type_complexity)]
    fn warm_for(&mut self, wait: fn(&Builder, &PlayerKey, Option<Instant>, Option<&AtomicBool>, bool) -> Option<Result<Built>>) -> Option<anyhow::Error> {
        let missing = if self.data.is_none() { self.use_lexicon(&self.lexicon.clone()).err() } else { None };
        if let Some(d) = &self.data {
            d.kwg.word_map();
        }
        if !self.busy() {
            if let Ok(key) = self.key(self.threads) {
                self.builder.request(&key);
                let _ = wait(&self.builder, &key, None, None, false);
            }
        }
        missing
    }

    /// The best static move of `view`, worked out or on its way.
    fn still(&mut self, data: &Arc<Data>, view: &View) -> Still {
        let key = |v: &View| (v.board, v.rack, v.unseen, v.opponent_rack_size, v.scores, v.scoreless);
        if let Some((d, v, still)) = &self.still
            && Arc::ptr_eq(d, data)
            && key(v) == key(view)
        {
            return still.clone();
        }
        let still = Still::default();
        self.still = Some((data.clone(), view.clone(), still.clone()));
        let (cell, data, view) = (still.clone(), data.clone(), view.clone());
        clock::Prompt::spawn(move || {
            cell.get_or_init(|| crab_core::player::unsearched_move(&data.kwg, &data.klv, &view));
        });
        still
    }

    /// Start building the player the current settings need, and working out
    /// the position's best static move, without waiting: `position` and
    /// setting the engine call it, so the reader stays free and a `go` sent
    /// at once finds them there or on their way.
    pub fn start_load(&mut self) {
        if let (Ok(data), Some(Ok(view))) = (self.data(), self.position.as_ref().map(Position::view)) {
            self.still(&data, &view);
        }
        if !self.busy() {
            if let Ok(key) = self.key(self.threads) {
                self.builder.request(&key);
            }
        }
    }

    /// Who plays a turn on the current settings, once the word lists and the
    /// player are loaded.
    pub fn ready(&self) -> Option<String> {
        let data = self.data.as_ref()?;
        data.kwg.cached_word_map()?;
        let (name, tag) = runs_as(self.builder.ready_to_play(&self.key(self.threads).ok()?)?.1);
        Some(format!("{name}{tag}, {}, {} threads", data.lexicon, self.threads))
    }

    /// The running job ends on its own.
    pub fn limited(&self) -> bool {
        self.running.as_ref().is_some_and(|r| r.limited)
    }

    /// At the end of input: let a limited search finish, stop an endless one.
    pub fn finish(&mut self) {
        match self.running.take() {
            Some(r) if r.limited => Self::join(r),
            endless => {
                self.running = endless;
                self.stop();
            }
        }
    }

    /// Stop the running job, and return once its answer is out: a game turn's
    /// with its leader, an analysis's with its latest report. An analysis may
    /// then still be ending, as `busy` says.
    pub fn stop(&mut self) {
        if let Some(r) = self.running.take() {
            r.stop.store(true, Ordering::Relaxed);
            match self.watch.take() {
                Some(watch) => {
                    let _ = watch.join();
                    self.orphans.lock().expect("orphans").push(r.handle);
                }
                None => Self::join(r),
            }
        }
        self.reap();
    }

    /// Parse a CGP against its own lexicon, or the session's when it names
    /// none, without changing the current data or position.
    pub fn parse_cgp(&mut self, cgp: &str) -> Result<(Arc<Data>, Position)> {
        let lexicon = position::cgp_lexicon(cgp).unwrap_or_else(|| self.lexicon.clone());
        let data = self.load(&lexicon)?;
        let pos = Position::from_cgp(cgp, &data.kwg)?;
        Ok((data, pos))
    }

    /// Make `pos` (read with `data`) the current position.
    pub fn commit(&mut self, data: Arc<Data>, pos: Position) {
        self.data = Some(data);
        self.position = Some(pos);
        self.game.clear();
        self.cursor = 0;
    }

    pub fn set_cgp(&mut self, cgp: &str) -> Result<()> {
        let (data, pos) = self.parse_cgp(cgp)?;
        self.commit(data, pos);
        Ok(())
    }

    /// Pin `tiles` (`kept`, `drawn` or `known`) on the opponent's rack in
    /// the current position, replacing that pin; empty clears it. Refused,
    /// with nothing changed, when the pins cannot hold.
    pub fn set_pin(&mut self, which: &str, tiles: &str) -> Result<()> {
        let pos = self.position.as_ref().context("no-position set a position before pinning opponent tiles")?;
        let rack = position::parse_rack(tiles.trim()).map_err(|e| {
            let t = format!("{e:#}");
            if t.starts_with("bad-position") { anyhow!(t) } else { anyhow!("bad-position {t}") }
        })?;
        let mut pins = pos.pins();
        match which {
            "kept" => pins.kept = rack,
            "drawn" => pins.drawn = rack,
            "known" => pins.known = rack,
            _ => bail!("bad-option opponent pin {which}: kept, drawn or known"),
        }
        let next = pos.with_pins(pins)?;
        self.position = Some(next);
        Ok(())
    }

    /// Replace all three pins at once (NDJSON's `opp_rack`).
    pub fn set_pins(&mut self, kept: &str, drawn: &str, known: &str) -> Result<()> {
        let pos = self.position.as_ref().context("no-position")?;
        let parse = |t: &str| position::parse_rack(t.trim()).map_err(|e| {
            let t = format!("{e:#}");
            if t.starts_with("bad-position") { anyhow!(t) } else { anyhow!("bad-position {t}") }
        });
        let pins = crab_core::belief::pins::Pins { kept: parse(kept)?, drawn: parse(drawn)?, known: parse(known)? };
        let next = pos.with_pins(pins)?;
        self.position = Some(next);
        Ok(())
    }

    /// Load a game and show the position before turn `turn` (0-based; the
    /// first when `None`). The game, the turn and the data are all checked
    /// before any of them replaces the current ones.
    pub fn load_gcg_text(&mut self, text: &str, turn: Option<usize>) -> Result<()> {
        let lexicon = position::gcg_lexicon(text).unwrap_or_else(|| self.lexicon.clone());
        let data = self.load(&lexicon)?;
        let game = position::load_gcg(text, &data.kwg)?;
        ensure!(!game.is_empty(), "bad-position the game has no moves");
        let n = turn.unwrap_or(0);
        let turns = game.len() - 1;
        ensure!(n <= turns, "bad-position turn {}: the game has {turns} turns (turn {} is the position after the last)", n + 1, turns + 1);
        // Every tile accounted for, checked before anything is replaced. A
        // finished game loads; searches on it answer game-over.
        game[n].before.check()?;
        self.data = Some(data);
        self.position = Some(game[n].before.clone());
        self.game = game;
        self.cursor = n;
        Ok(())
    }

    /// Show the position before turn `n` (0-based); `turns` is the position
    /// after the last move. Anything past it is an error, never clamped.
    pub fn goto(&mut self, n: usize) -> Result<()> {
        ensure!(!self.game.is_empty(), "no-position no game loaded");
        let turns = self.game.len() - 1;
        ensure!(n <= turns, "bad-position turn {}: the game has {turns} turns (turn {} is the position after the last)", n + 1, turns + 1);
        self.cursor = n;
        self.position = Some(self.game[self.cursor].before.clone());
        Ok(())
    }

    /// The position, checked: every search and listing reads it here, so a
    /// position no game could reach is refused, never searched.
    pub fn position(&self) -> Result<&Position> {
        let pos = self.position.as_ref().context("no-position")?;
        pos.check()?;
        Ok(pos)
    }

    /// The game player for the current data, built for `threads`, waited for.
    #[cfg(test)]
    pub fn champion(&mut self, threads: usize) -> Result<Arc<Mutex<crate::crab::Crab>>> {
        let key = self.key(threads)?;
        self.builder.request(&key);
        Ok(self.builder.wait(&key, None, None, false).context("x-crab-internal the player build was replaced")??.0)
    }

    /// Where an analysis goes, without waiting. The hybrid takes bags 8 and
    /// up unless the request is `classical_only`. Its job waits for a build
    /// itself, analysing classically meanwhile, and goes on so if the player
    /// turns out to be crab-deep-v2 (no usable GPU). Only an amount of work or
    /// a threshold would make somebody wait for the build. Unless the hybrid
    /// was asked for by name, such a request is then the classical analyser's.
    fn route(&mut self, req: &Request) -> Result<Route> {
        let cpu = |tag: &str| Route::Cpu((CHAMPION.into(), tag.into()));
        let pos = self.position()?;
        if pos.bag()? < 8 || req.classical_only() || self.engine() == CHAMPION {
            return Ok(cpu(""));
        }
        // The session's player, whatever `threads` the request has: only one
        // is kept, and the next position would load that one again.
        let key = self.key(self.threads)?;
        if let Some(e) = self.builder.take_failure(&key) {
            bail!(e);
        }
        self.builder.request(&key);
        Ok(match self.builder.ready(&key) {
            Some(built) if !runs_hybrid(&built.1) => cpu(""),
            Some(built) => Route::Gpu(Ok(built)),
            None if (req.worlds.is_some() || req.threshold_z.is_some()) && !key.named => {
                self.builder.rely(&key, &(CHAMPION.into(), LOADING.into()));
                cpu(LOADING)
            }
            None => Route::Gpu(Err((self.builder.clone(), key))),
        })
    }

    /// Who analyses a position: crab-deep-v2's classical analyser, the
    /// hybrid with its model tag, or `None` while the hybrid's player is
    /// still building (the job names it when it ends).
    pub fn analyser(&mut self, req: &Request) -> Result<Option<(String, String)>> {
        Ok(match self.route(req)? {
            Route::Cpu(who) => Some(who),
            Route::Gpu(Ok(built)) => Some(built.1),
            Route::Gpu(Err(_)) => None,
        })
    }

    /// Play a turn and wait for its answer.
    pub fn play(&mut self, turn: TurnRequest) -> Result<Played> {
        let (tx, rx) = std::sync::mpsc::channel();
        self.start_turn(turn, move |played| {
            let _ = tx.send(played);
        })?;
        rx.recv().context("x-crab-internal the turn ended without an answer")
    }

    /// Start a game turn in the background; `end` gets its one answer, in time
    /// whatever the search does. A search still running then (after a `stop`,
    /// or late) is told so and ends on its own; the turn answers with the
    /// leader it had published, or with the best static move, and the next
    /// search waits for it. Loading the player and waiting for a stopped
    /// search are on the turn's clock, and its report says how much they took.
    pub fn start_turn(&mut self, turn: TurnRequest, end: impl FnOnce(Played) + Send + 'static) -> Result<()> {
        self.start_live_turn(turn, None, end)
    }

    /// `start_turn`, telling `viewer` what the search has so far about once
    /// in its interval, and once more just before `end`. The viewer runs on
    /// a thread of its own, so the search never waits for it.
    pub fn start_live_turn(&mut self, turn: TurnRequest, viewer: Option<(Duration, Viewer)>, end: impl FnOnce(Played) + Send + 'static) -> Result<()> {
        ensure!(!self.busy(), "busy");
        // A root that dealt from the fallback while RackNet V2 resolved
        // marks the turn's trace.
        let base = crab_core::belief::multiset::resolving_fallbacks();
        let pos = self.position()?.clone();
        pos.whole_rack()?;
        let view = pos.view()?;
        let data = self.data()?;
        let model = turn.rack_model.unwrap_or(self.rack_model);
        if uses_racknet(model) {
            crab_core::belief::multiset::resolve_in_background();
        }
        let (used, missing) = (rack_model_used(&pos, model), last_move_missing(&pos, model));
        let threads = turn.threads.unwrap_or(self.threads);
        // The analyser, or the player: built, or still building (from
        // `position`), in which case the turn waits for it on its own clock.
        let source = if turn.conditional && knows_opponent_tiles(&pos) {
            None
        } else {
            let key = self.key(threads)?;
            if let Some(e) = self.builder.take_failure(&key) {
                bail!(e);
            }
            self.builder.request(&key);
            let built = self.builder.ready_to_play(&key);
            if let Some((_, who)) = &built {
                self.builder.rely(&key, who);
            }
            Some(built.ok_or_else(|| (self.builder.clone(), key)))
        };
        let allotted = turn.time.allot(turn.arrived, turn.default_ms, &view);
        let still = self.still(&data, &view);
        // Nothing to load or to wait for: said now, not when the search's
        // thread first runs.
        let now = Instant::now();
        let mut progress = Progress::default();
        let here = match &source {
            None => Some((ANALYSER.to_string(), String::new())),
            Some(Ok(built)) => Some(built.1.clone()),
            Some(Err(_)) => None,
        };
        if let Some(searcher) = here
            && data.kwg.cached_word_map().is_some()
        {
            let free = self.orphans.lock().expect("orphans").iter().all(clock::Job::is_finished);
            progress = Progress { loaded: Some(now), free: free.then_some(now), searcher };
        }
        let stop = Arc::new(AtomicBool::new(false));
        let done = Arc::new(AtomicBool::new(false));
        let (flag, finished, orphans, late) = (stop.clone(), done.clone(), self.orphans.clone(), self.late.clone());
        let handle = clock::Prompt::spawn(move || {
            // The search posts its leader here as it goes, and learns here
            // that the turn was answered.
            let board = Arc::new(match &viewer {
                Some((every, _)) => published::Board::watched(&view, *every),
                None => published::Board::for_root(&view),
            });
            let progress = Arc::new(Mutex::new(progress));
            let viewer = viewer.map(|(every, show)| Showing::start(every, show, board.clone(), turn.arrived, allotted.due, progress.clone(), used));
            let (tx, rx) = std::sync::mpsc::channel();
            let worker = if Instant::now() >= allotted.search.hard {
                let _ = tx.send(Got::Spent);
                None
            } else {
                let search = Search {
                    data: data.clone(), pos, source, orphans: orphans.clone(), progress: progress.clone(),
                    deadline: allotted.search, seed: turn.seed, threads, model,
                };
                let board = board.clone();
                Some(clock::Prompt::spawn(move || {
                    let got = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| published::with(&board, || search.run())))
                        .unwrap_or_else(|p| Got::Failed(anyhow!("x-crab-internal {}", panic_text(&*p))));
                    let _ = tx.send(got);
                }))
            };
            let got = wait_until(Some(allotted.cut()), Some(&flag), || match rx.try_recv() {
                Ok(got) => Some(got),
                Err(std::sync::mpsc::TryRecvError::Empty) => None,
                Err(std::sync::mpsc::TryRecvError::Disconnected) => Some(Got::Failed(anyhow!("x-crab-internal the turn ended without a move"))),
            });
            let now = Instant::now();
            // From here on nothing the search finds is read.
            let leader = board.freeze();
            let progress = progress.lock().unwrap_or_else(|p| p.into_inner()).clone();
            let loading = progress.loaded.unwrap_or(now).saturating_duration_since(turn.arrived);
            let waiting = progress.loaded.map_or(Duration::ZERO, |from| progress.free.unwrap_or(now).saturating_duration_since(from));
            // The search had not answered: it was stopped, or is late.
            let got = match got {
                Some(got) => Some(got),
                None if flag.load(Ordering::Relaxed) => None,
                None if progress.loaded.is_none() => Some(Got::Loading),
                None if progress.free.is_none() => Some(Got::Busy),
                None => None,
            };
            let stopped = flag.load(Ordering::Relaxed) && !matches!(got, Some(Got::Moved(..) | Got::Failed(_)));
            let ran_out = now >= allotted.search.target;
            // What the analyser found while the player was loading.
            let by_analyser = !matches!(got, Some(Got::Moved(..))) && leader.is_some_and(|l| l.source == "analysis");
            let unsearched = |why: &str| {
                let (a, s) = *still.get_or_init(|| crab_core::player::unsearched_move(&data.kwg, &data.klv, &view));
                (a, s, true, format!("the best static move: {why}"))
            };
            // The end of a turn may value nothing where its beginning did: the
            // player goes on without a GPU that failed, or loads while the
            // analyser searches.
            let so_far = |why: &str| {
                leader.filter(Leader::searched).map(|l| (l.action, l.score, false, format!("the search's leader so far: {}; {why}", leader_text(&l, &board))))
            };
            let (reason, (action, score, fallback, mut trace), error) = match got {
                _ if stopped => ("stop", match leader {
                    Some(l) => (l.action, l.score, false, format!("stopped: the search's leader so far: {}", leader_text(&l, &board))),
                    None => unsearched("stopped before the player finished"),
                }, None),
                Some(Got::Moved(a, s, trace)) => {
                    let reason = if ran_out || trace.contains("race-stop=deadline") { "time" } else { "done" };
                    (reason, (a, s, false, trace), None)
                }
                Some(Got::Unvalued(a, s, why)) => ("time", so_far(&why).unwrap_or_else(|| (a, s, true, format!("the best static move: {why}"))), None),
                Some(Got::Loading) => ("loading", so_far("the player was still loading when less than a quarter of the turn was left")
                    .unwrap_or_else(|| unsearched("the player was still loading at the deadline")), None),
                Some(Got::Busy) => ("busy", so_far(&busy_notice()).unwrap_or_else(|| unsearched(&busy_notice())), None),
                Some(Got::Spent) => ("spent", so_far(SPENT).unwrap_or_else(|| unsearched(SPENT)), None),
                Some(Got::Failed(e)) => ("error", match leader {
                    Some(l) => (l.action, l.score, false, format!("the turn failed: the search's leader so far: {}", leader_text(&l, &board))),
                    None => {
                        let (a, s, fallback, _) = unsearched("");
                        (a, s, fallback, "the turn failed: the best static move".into())
                    }
                }, Some(e)),
                None => ("late", match leader {
                    Some(l) => {
                        late.partial.fetch_add(1, Ordering::Relaxed);
                        (l.action, l.score, false, format!("x-crab-partial the search's leader at the deadline: {}; {}", leader_text(&l, &board), late.tally()))
                    }
                    None => {
                        late.overran.fetch_add(1, Ordering::Relaxed);
                        unsearched(&format!("the player ran past its deadline; {}", late.tally()))
                    }
                }, None),
            };
            if error.is_none() {
                if racknet_resolved_late(base) {
                    trace += &format!(" {RACKNET_RESOLVING}");
                }
                if gpu_failure_untold() {
                    trace += &format!(" {GPU_FAILED}");
                }
                if missing {
                    trace += &format!(" {NO_LAST_MOVE}");
                }
            }
            let rack_model = if trace.contains(UNREAD) { RackBelief::Uniform } else { used };
            let player = match (fallback, by_analyser) {
                (true, _) => (STATIC.into(), String::new()),
                (_, true) => (ANALYSER.into(), String::new()),
                _ => runs_as(progress.searcher),
            };
            if error.is_none()
                && let Some(mark) = load_untold(&player)
            {
                trace += &format!(" {mark}");
            }
            // A search still running holds the player until it ends, and the
            // next one waits for it.
            orphans.lock().expect("orphans").extend(worker);
            let clock = allotted.spent(loading, waiting, reason);
            if reason == "loading" {
                steps::tell(turn.arrived);
            }
            if let Some(viewer) = viewer {
                viewer.end(LiveTurn { elapsed: turn.arrived.elapsed(), arrived: turn.arrived, leader, live: board.live().unwrap_or_default(), player: player.clone(), rack_model, played: Some((action, reason)) });
            }
            finished.store(true, Ordering::Release);
            end(Played { action, score, fallback, trace, error, player, rack_model, clock });
        });
        self.running = Some(Running { stop, done, handle, limited: true });
        Ok(())
    }

    /// `start_analysis`, answered on time however loaded the machine: an
    /// analysis whose search has not ended [`GRACE`] after its `movetime` or
    /// after a stop, or that failed, is answered with its latest report, or
    /// the unvalued static move before there is one. Its search ends on its
    /// own.
    pub fn analyse(&mut self, mut req: Request, sink: impl FnMut(&Report, &Position, &(String, String)) + Send + 'static) -> Result<()> {
        ensure!(!self.busy(), "busy");
        let (pos, data, start, until) = (self.position()?.clone(), self.data()?, req.start, req.until());
        let listed: Vec<(Action, i32)> = req.moves.iter()
            .filter_map(|m| if req.strict { pos.find_siu(m, &data.kwg) } else { pos.find_move(m, &data.kwg) }.ok())
            .collect();
        // The search reports whatever it finishes (`Settings::at_once`), so
        // that the latest report is all it has. Those due on the asked
        // interval go out, and at once the first with a value and each level
        // of an endgame.
        let every = Duration::from_millis(req.interval_ms.clamp(50, 60_000));
        let solved = pos.bag()? == 0;
        let quarter = until.map_or(u64::MAX, |u| u.saturating_duration_since(start).as_millis() as u64 / 4);
        req.interval_ms = quarter.min(req.interval_ms / 4).max(50);
        let answers = Arc::new(Mutex::new(Answers { sink, latest: None, sent: start, level: None, ended: false }));
        let shared = answers.clone();
        // Started ahead of the search's own threads: Windows starts them one
        // at a time, and those can be held up on a loaded machine.
        let (tell, told) = std::sync::mpsc::channel::<(Arc<AtomicBool>, Arc<AtomicBool>)>();
        let watch = clock::Prompt::spawn(move || {
            // A refused analysis has nothing to answer.
            let Ok((stop, done)) = told.recv() else { return };
            let locked = || answers.lock().unwrap_or_else(|p| p.into_inner());
            let ended = || locked().ended.then_some(());
            let due = until.map(|u| u + GRACE);
            if wait_until(due, Some(&stop), ended).is_some() {
                return;
            }
            let mut why = "movetime";
            if stop.load(Ordering::Relaxed) {
                why = "stop";
                let by = Instant::now() + GRACE;
                if wait_until(Some(due.map_or(by, |d| d.min(by))), None, ended).is_some() {
                    return;
                }
            }
            let mut a = locked();
            if a.ended {
                return;
            }
            a.ended = true;
            let (mut r, who) = a.latest.take()
                .unwrap_or_else(|| (static_report_among(&data, &pos, &listed, start, why), (ANALYSER.into(), String::new())));
            r.stop = Some(why);
            r.elapsed = start.elapsed();
            done.store(true, Ordering::Release);
            (a.sink)(&r, &pos, &who);
            stop.store(true, Ordering::Relaxed);
        });
        self.start_analysis(req, move |r, pos, who| {
            // Never held up while it writes, with the lock the watch needs.
            let _prompt = clock::Prompt::raise();
            // A job ends with a final report, which waits here while the
            // watch writes its own: the answer is out before the job ends.
            let mut a = shared.lock().unwrap_or_else(|p| p.into_inner());
            if a.ended {
                return;
            }
            if r.stop.is_some() {
                a.ended = true;
                // A search that failed says so with what it had.
                if r.stop == Some("error") && r.lines[0].worlds == 0 && let Some((mut had, who)) = a.latest.take() {
                    (had.stop, had.elapsed) = (r.stop, r.elapsed);
                    return (a.sink)(&had, pos, &who);
                }
            } else {
                a.latest = Some((r.clone(), who.clone()));
                let new = r.lines[0].worlds > 0 && a.level.is_none_or(|l| solved && r.level > l);
                if !new && a.sent.elapsed() < every {
                    return;
                }
                a.sent = Instant::now();
                if r.lines[0].worlds > 0 {
                    a.level = Some(r.level);
                }
            }
            (a.sink)(r, pos, who);
        })?;
        let running = self.running.as_ref().expect("an analysis was started");
        let _ = tell.send((running.stop.clone(), running.done.clone()));
        self.watch = Some(watch);
        Ok(())
    }

    /// Start an analysis in the background; `sink` gets each report, and
    /// exactly one final report (one with a `stop` reason) even if the search
    /// fails. Limits the search cannot meet are refused before it starts.
    pub fn start_analysis(
        &mut self,
        req: Request,
        sink: impl FnMut(&Report, &Position, &(String, String)) + Send + 'static,
    ) -> Result<()> {
        ensure!(!self.busy(), "busy");
        let pos = self.position()?.clone();
        let view = pos.view()?;
        let bag = pos.bag()?;
        ensure!(
            bag > 0 || (req.worlds.is_none() && req.threshold_z.is_none()),
            "bad-go iterations and stopcondition need tiles in the bag: an endgame ends on its time, its level or its proof"
        );
        let route = self.route(&req)?;
        let data = self.data()?;
        let find = |m: &str| if req.strict { pos.find_siu(m, &data.kwg) } else { pos.find_move(m, &data.kwg) };
        let mut moves: Vec<(Action, i32)> = Vec::new();
        for m in &req.moves {
            let found = find(m)?;
            if !moves.iter().any(|&(a, _)| a == found.0) {
                moves.push(found);
            }
        }
        let width = req.width.unwrap_or(if bag == 0 { usize::MAX } else { 64 });
        if !req.also.is_empty() && moves.is_empty() {
            moves = crab_core::player::static_field(&data.kwg, &data.klv, &view, width)
                .into_iter()
                .map(|c| (c.action, c.score))
                .collect();
        }
        for m in &req.also {
            let found = find(m)?;
            if !moves.iter().any(|&(a, _)| a == found.0) {
                moves.push(found);
            }
        }
        // The field stays as it is when it holds them already: at bags 1 to 4
        // that is every legal move.
        if !req.actions.is_empty() {
            let whole = if crab_core::player::pre_endgame::BAGS.contains(&bag) { usize::MAX >> 1 } else { width };
            let mut field = moves.clone();
            if field.is_empty() {
                field.extend(crab_core::player::static_field(&data.kwg, &data.klv, &view, whole).into_iter().map(|c| (c.action, c.score)));
            }
            let held = field.len();
            for &a in &req.actions {
                if !field.iter().any(|&(b, _)| b == a.0) {
                    field.push(a);
                }
            }
            if field.len() > held {
                moves = field;
            }
        }
        let classical_analyser = match route {
            Route::Gpu(source) => return hybrid::start(self, req, moves, source, sink),
            Route::Cpu(who) => who,
        };
        let mut sink = sink;
        let sink = move |r: &Report, p: &Position| sink(r, p, &classical_analyser);
        let model = req.rack_model.unwrap_or(self.rack_model);
        // A model switched for this search alone (SIU `useinference`)
        // resolves in the background as a session's does: never a wait.
        if uses_racknet(model) {
            crab_core::belief::multiset::resolve_in_background();
        }
        let stop = Arc::new(AtomicBool::new(false));
        let done = Arc::new(AtomicBool::new(false));
        let threads = req.threads.unwrap_or(self.threads);
        let (flag, finished) = (stop.clone(), done.clone());
        let limited = req.limited();
        let sink = Arc::new(Mutex::new(sink));
        // It starts and ends raised, so that it never holds up the answer of
        // another (see `Prompt::ordinary`).
        let handle = clock::Prompt::spawn(move || {
            let start = req.start;
            let mut answer = |r: &Report| {
                if r.stop.is_some() {
                    #[cfg(test)]
                    if HOLD_ANALYSIS.load(Ordering::Acquire) {
                        *HELD_REPORT.lock().unwrap_or_else(|p| p.into_inner()) = Some(r.clone());
                    }
                    #[cfg(test)]
                    while HOLD_ANALYSIS.load(Ordering::Acquire) {
                        std::thread::sleep(Duration::from_millis(1));
                    }
                    finished.store(true, Ordering::Release);
                }
                (*sink.lock().unwrap_or_else(|p| p.into_inner()))(r, &pos);
                #[cfg(test)]
                if r.stop.is_none() && r.lines[0].worlds > 0 && FAIL.load(Ordering::Acquire) {
                    FAILED.fetch_add(1, Ordering::AcqRel);
                    panic!("an analysis made to fail");
                }
            };
            let listed = moves.clone();
            let ran = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                let _ordinary = clock::Prompt::ordinary();
                classical(&data, &pos, &req, moves, width, model, threads, &flag, start, None, false, &mut answer)
            }));
            let failed = match ran {
                Ok(Ok(_)) => None,
                Ok(Err(e)) => Some(format!("{e:#}")),
                Err(p) => Some(panic_text(&*p)),
            };
            if let Some(why) = failed {
                eprintln!("crab: error: x-crab-internal search failed: {why}");
                answer(&static_report_among(&data, &pos, &listed, start, "error"));
            }
        });
        self.running = Some(Running { stop, done, handle, limited });
        Ok(())
    }

    /// Read the opponent's last leave (`go infer`) in the background, as an
    /// analysis runs, so `stop` and `isready` are answered meanwhile. `sink`
    /// gets the read once, or why there is nothing to read.
    #[allow(clippy::too_many_arguments)]
    pub fn start_read(
        &mut self,
        model: RackBelief,
        seed: u64,
        draws: usize,
        threads: Option<usize>,
        deadline: Option<Instant>,
        sink: impl FnOnce(std::result::Result<crab_core::belief::read::Read, crab_core::belief::read::Unreadable>, &Position, &AtomicBool)
            + Send
            + 'static,
    ) -> Result<()> {
        ensure!(!self.busy(), "busy");
        let pos = self.position()?.clone();
        let view = pos.read_view()?;
        let data = self.data()?;
        let stop = Arc::new(AtomicBool::new(false));
        let done = Arc::new(AtomicBool::new(false));
        let threads = threads.unwrap_or(self.threads);
        let (flag, finished) = (stop.clone(), done.clone());
        let handle = clock::Prompt::spawn_ordinary(move || {
            let read = crab_core::belief::read::read(&data.kwg, &data.klv, &view, model, seed, draws, threads, deadline, &flag, None);
            // The answer is written under the same `stop` and deadline, and
            // the job stays running until it is out.
            sink(read, &pos, &flag);
            finished.store(true, Ordering::Release);
        });
        self.running = Some(Running { stop, done, handle, limited: true });
        Ok(())
    }

    /// `go peg` in the background: `job` gets the data, the position and the
    /// stop flag, and writes the answer itself. `limited`: it ends on its own.
    pub fn start_job(&mut self, limited: bool, job: impl FnOnce(Arc<Data>, &Position, &Arc<AtomicBool>) + Send + 'static) -> Result<()> {
        ensure!(!self.busy(), "busy");
        let pos = self.position()?.clone();
        let data = self.data()?;
        let stop = Arc::new(AtomicBool::new(false));
        let done = Arc::new(AtomicBool::new(false));
        let (flag, finished) = (stop.clone(), done.clone());
        let handle = clock::Prompt::spawn_ordinary(move || {
            job(data, &pos, &flag);
            finished.store(true, Ordering::Release);
        });
        self.running = Some(Running { stop, done, handle, limited });
        Ok(())
    }
}

/// A game turn on a position whose opponent tiles are known in part: the
/// classical analysis until `until`, its worlds dealt around the known tiles.
/// It posts its leader as it goes, and ends early once the turn is answered.
/// A move no world has valued has a trace of `None`.
fn conditional_turn(data: &Data, pos: &Position, until: Instant, seed: u64, threads: usize, model: RackBelief) -> Result<(Action, i32, Option<String>)> {
    let answered = published::answered_flag().unwrap_or_default();
    let r = posted_analysis(data, pos, until, seed, threads, model, &answered, false)?;
    let l = &r.lines[0];
    Ok((l.action, l.score, (l.worlds > 0).then(|| conditional_trace("on the known opponent tiles", &r))))
}

/// The classical analysis in a turn, until `until` or `over`, posting its
/// leader.
#[allow(clippy::too_many_arguments)]
fn posted_analysis(data: &Data, pos: &Position, until: Instant, seed: u64, threads: usize, model: RackBelief, over: &AtomicBool, behind: bool) -> Result<Report> {
    let view = pos.view()?;
    let req = Request { seed, multipv: 1, interval_ms: 100, best_only: true, ..Request::default() };
    // The best move is only proved among all of them.
    let width = if pos.bag()? == 0 { usize::MAX } else { 64 };
    let mut first = true;
    let mut post = |r: &Report| {
        if let Some(l) = r.lines.first().filter(|l| l.worlds > 0) {
            if std::mem::take(&mut first) {
                steps::step("analysis: first report with worlds");
            }
            published::note_impossible(&view, r.belief_impossible);
            published::post(&view, Leader { action: l.action, score: l.score, source: "analysis", rounds: r.level as u64, samples: l.worlds, mean: l.win, proven: false });
            published::table(&view, "analysis", r.level as u64, || {
                r.lines.iter().map(|l| published::Row { action: l.action, score: l.score, win: l.win, samples: l.worlds, racing: true }).collect()
            });
        }
    };
    classical(data, pos, &req, Vec::new(), width, model, threads, over, Instant::now(), Some(until), behind, &mut post)
}

fn conditional_trace(why: &str, r: &Report) -> String {
    let impossible = if r.belief_impossible { format!(" {}", crab_core::belief::snis::IMPOSSIBLE_LAST_MOVE) } else { String::new() };
    format!(
        "{ANALYSER} {why}: level {}, {} worlds for the best move, {} rollouts{impossible}",
        r.level, r.lines[0].worlds, r.work
    )
}

/// The player's turn on `pos`, as a game would play it, ending by
/// `deadline`. Waiting for the player's lock (a stopped search may hold it)
/// is charged to the same deadline.
fn champion_move(data: &Data, player: &Mutex<crate::crab::Crab>, pos: &Position, deadline: Deadline, seed: u64, model: RackBelief) -> Result<(Action, i32, String)> {
    let public = pos.public();
    let own = crab_core::Player { rack: pos.racks()[0], private_history: Vec::new() };
    let obs = pos.observation(&public, &own)?;
    pos.whole_rack()?;
    let mut player = wait_until(Some(deadline.hard), None, || match player.try_lock() {
        Ok(p) => Some(p),
        Err(std::sync::TryLockError::Poisoned(p)) => Some(p.into_inner()),
        Err(std::sync::TryLockError::WouldBlock) => None,
    })
    .context(BUSY)?;
    player.rack_belief = model;
    let row = player.choose(&data.kwg, &obs, "mc", deadline, seed);
    let read = player.take_belief_used();
    drop(player);
    let (action, score) = crab_arena::arena_record::action(&row, &pos.board, false)?;
    let mut trace = row.split_once(" [").map(|(_, t)| t.trim_end_matches(']').to_string()).unwrap_or_default();
    if read == Some(false) && rack_model_used(pos, model) != RackBelief::Uniform {
        trace += &format!(" {UNREAD}");
    }
    Ok((position::from_referee(action), score, trace))
}

/// Options shared by every mode, taken from the command line.
#[derive(Clone)]
pub struct Options {
    pub data: Option<String>,
    pub lexicon: String,
    pub threads: usize,
    pub rack_model: RackBelief,
    /// `best` (the default), `crab-deep-v2` or `crab-deep-hybrid`.
    pub player: String,
    /// The command line says which.
    pub named: bool,
    /// How often a game turn over SIU reports its search, in ms; 0: never.
    pub interval: u64,
    /// What it reports. The command line's `--live` is `full`.
    pub info: siu::Info,
    pub rest: Vec<String>,
}

/// Read the shared flags. Anything else is a usage error, except for
/// `analyze`, which reads its own flags from `rest`.
pub fn options(args: &[String], own_flags: bool) -> Result<Options> {
    let mut o = Options {
        data: None, lexicon: "NWL23".into(), threads: cores::default_threads(),
        rack_model: RackBelief::searched_default(),
        player: BEST.into(), named: false, interval: siu::INTERVAL_MS, info: siu::Info::Progress, rest: Vec::new(),
    };
    let mut it = args.iter();
    let value = |it: &mut std::slice::Iter<String>, flag: &str| it.next().cloned().ok_or_else(|| anyhow!("usage {flag} needs a value"));
    while let Some(a) = it.next() {
        match a.as_str() {
            "--data" => o.data = Some(value(&mut it, "--data")?),
            "--lexicon" => {
                o.lexicon = value(&mut it, "--lexicon")?.to_ascii_uppercase();
                ensure!(!o.lexicon.is_empty() && o.lexicon.chars().all(|c| c.is_ascii_alphanumeric() || c == '_' || c == '-'), "usage --lexicon {}", o.lexicon);
            }
            "--threads" => {
                let v = value(&mut it, "--threads")?;
                o.threads = v.parse().map_err(|_| anyhow!("usage --threads takes 1 to 256, not {v}"))?;
                ensure!((1..=256).contains(&o.threads), "usage --threads takes 1 to 256, not {v}");
            }
            // Every turn shows all it has: for broadcasts.
            "--live" => {
                let ms = it.clone().next().filter(|v| v.starts_with(|c: char| c.is_ascii_digit()));
                let ms = match ms {
                    Some(v) => {
                        it.next();
                        v.parse().ok().filter(|ms| (50..=60_000).contains(ms)).ok_or_else(|| anyhow!("usage --live takes 50 to 60000 ms, not {v}"))?
                    }
                    None => siu::INTERVAL_MS,
                };
                (o.interval, o.info) = (ms, siu::Info::Full);
            }
            "--rack-model" => {
                // Parsed only: the weights resolve after the handshake.
                let v = value(&mut it, "--rack-model")?;
                o.rack_model = rack_model(&v).map_err(|_| anyhow!("usage --rack-model takes uniform, racknet or bayesian[:T], not {v}"))?;
            }
            "--weights" => {
                // The hybrid's weights from this file, not the manifest. A
                // file the user names must be there: exit 4 now, whatever
                // the mode.
                let v = value(&mut it, "--weights")?;
                crab_arena::weights::require_file(Path::new(&v), "--weights")?;
                // SAFETY: flags are read on the main thread before any other
                // thread of ours starts.
                unsafe { std::env::set_var("CRAB_SPATIAL_LEAF_MODEL", &v) };
            }
            "--engine" => {
                o.named = true;
                o.player = match value(&mut it, "--engine")?.as_str() {
                    "best" => BEST.into(),
                    "v2" | "crab-deep-v2" => CHAMPION.into(),
                    "hybrid" | "crab-deep-hybrid" => HYBRID.into(),
                    other => bail!("usage --engine takes best, v2 or hybrid, not {other}"),
                }
            }
            _ if own_flags => o.rest.push(a.clone()),
            other => bail!("usage unknown flag {other}"),
        }
    }
    named_weights(std::env::var_os("CRAB_SPATIAL_LEAF_MODEL"))?;
    // RackNet is not resolved here: a download can take minutes, and a
    // front end's handshake must not wait for it. The session resolves it
    // with its first word lists (`Engine::load`) or at `isready`.
    Ok(o)
}

/// CRAB_SPATIAL_LEAF_MODEL names a weights file as `--weights` does, and is
/// checked as it is, at startup: exit 4 if it is not a readable file. In the
/// player's build, on its own thread, a session could pass over the fault.
fn named_weights(var: Option<std::ffi::OsString>) -> Result<()> {
    match var.filter(|v| !v.is_empty()) {
        Some(v) => crab_arena::weights::require_file(Path::new(&v), "CRAB_SPATIAL_LEAF_MODEL"),
        None => Ok(()),
    }
}

/// The process exit code for an error that ends `crab`.
fn exit_code(e: &anyhow::Error) -> i32 {
    let text = format!("{e:#}");
    let code = text.split_whitespace().next().unwrap_or("");
    match code {
        "usage" => 2,
        "data-not-found" | "x-crab-data-invalid" | "x-crab-data-read-failed" => 3,
        "x-crab-weights-unavailable" => 4,
        _ => 1,
    }
}

/// `crab: error: <code> <detail>` on stderr and the mapped exit code.
fn die(e: anyhow::Error) -> ! {
    let text = format!("{e:#}");
    let first = text.split_whitespace().next().unwrap_or("");
    let coded = first == "usage" || first.starts_with("x-crab-") || siu::CODES.contains(&first);
    eprintln!("crab: error: {}{text}", if coded { "" } else { "x-crab-internal " });
    if first == "usage" {
        eprintln!("crab help lists the commands, and crab help COMMAND its options");
    }
    repl::hold_window();
    std::process::exit(exit_code(&e));
}

/// Every `crab` mode (shell, SIU, NDJSON, analyze and the bot) gets
/// crab-deep-v2 when the neural player has no GPU, and says so; only the
/// arena's match commands keep the hard error (exit 4) unless given
/// `--allow-cpu-fallback`. Called once the mode is known, never before.
pub fn allow_fallback(_mode: &str) {
    crate::ALLOW_CPU_FALLBACK.store(true, Ordering::Relaxed);
}

/// The program goes by its release name, not as the arena's.
fn called_crab() -> bool {
    std::env::current_exe()
        .ok()
        .and_then(|p| p.file_stem().map(|s| s.to_string_lossy().to_ascii_lowercase()))
        .is_some_and(|s| s == "crab")
}

/// Nothing took the arguments: `crab` says so and exits 2. The arena's own
/// binary goes on to its usage.
pub fn no_such_command(args: &[String]) {
    if called_crab() {
        commands::unknown(args.first().map_or("", String::as_str));
    }
}

/// Run `crab` if the arguments name a release mode or the binary is
/// called `crab`. Returns false to leave the arena commands alone; a
/// release mode never returns an error, it exits with its code.
pub fn dispatch(args: &[String]) -> Result<bool> {
    let called_crab = called_crab();
    let mode = args.first().map(String::as_str);
    setup::restart_with_libraries();
    if commands::run(args) || setup::dispatch(args) {
        return Ok(true);
    }
    if let [file] = args
        && called_crab
        && Path::new(file).is_file()
    {
        let opts = options(&[], false).unwrap_or_else(|e| die(e));
        if let Err(e) = repl::open_file(&opts, file, Arc::new(Mutex::new(Box::new(std::io::stdout())))) {
            die(e);
        }
        return Ok(true);
    }
    // Anything else (bench, run, deep-turn, ...) is an arena subcommand,
    // left to main before any of the command line's flag checks.
    let named = matches!(mode, Some("siu" | "repl" | "json" | "bot" | "analyze" | "fetch" | "lexica" | "import" | "leaves" | "--version" | "version"));
    if !named && !(called_crab && (args.is_empty() || args[0].starts_with('-'))) {
        return Ok(false);
    }
    if matches!(mode, Some("--version" | "version")) {
        println!("crab {VERSION} (champion {CHAMPION})");
        return Ok(true);
    }
    let (mode, rest) = if named { (args[0].as_str(), &args[1..]) } else { ("", args) };
    let opts = options(rest, matches!(mode, "analyze" | "fetch" | "lexica" | "import" | "leaves")).unwrap_or_else(|e| die(e));
    if opts.info == siu::Info::Full && !matches!(mode, "siu" | "") {
        die(anyhow!("usage --live is for crab siu"));
    }
    if opts.player == HYBRID && opts.lexicon != "NWL23" {
        eprintln!("note: the hybrid's neural weights were trained on NWL23 only");
    }
    let out: Sink = Arc::new(Mutex::new(Box::new(std::io::stdout())));
    // Every flag is read before any word list: a usage error exits 2, and a
    // position's own lexicon decides what is loaded.
    let ran = match mode {
        "siu" => {
            allow_fallback(mode);
            siu::run(&opts, out)
        }
        "json" => {
            allow_fallback(mode);
            json::run(&opts, out)
        }
        "bot" => bot::run(&opts, out),
        "fetch" => lexica::fetch_command(&opts.rest).map(|t| emit(&out, &t)),
        "import" => import::run(&opts.rest),
        "leaves" => leaves::run(&opts),
        "lexica" => match opts.rest.first() {
            Some(a) => Err(anyhow!("usage unknown flag {a}")),
            None => lexica::list_command(opts.data.as_deref()).map(|t| emit(&out, &t)),
        },
        "analyze" => {
            let job = repl::OneShot::parse(&opts).unwrap_or_else(|e| die(e));
            allow_fallback(mode);
            job.run(&opts, out)
        }
        _ => {
            use std::io::IsTerminal;
            if std::io::stdin().is_terminal() {
                allow_fallback("repl");
                repl::run(&opts, out)
            } else {
                // Piped input: the first line decides the mode, and with it
                // whether the CPU fallback is allowed.
                siu::run_sniffed(siu::stdin_lines(), &opts, out)
            }
        }
    };
    if let Err(e) = ran {
        die(e);
    }
    Ok(true)
}
