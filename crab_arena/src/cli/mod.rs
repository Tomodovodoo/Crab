//! `crab`: the release command line. One binary with five modes:
//! SIU engine (Macondo front ends), REPL, JSON stream, arena bot, one shot.
//! Analysis uses `crab_core::player::analysis`; a game turn calls the
//! champion `crab-deep-v2` unchanged.
pub mod position;
mod format;
mod peg;
mod siu;
mod repl;
mod json;
mod bot;
mod hybrid;
#[cfg(test)]
mod tests;

use anyhow::{Context, Result, anyhow, bail, ensure};
use crab_core::{
    klv::Klv,
    movegen::{Action, Kwg},
    player::{
        Rng,
        analysis::{self, Limits, Report, Settings},
    },
};
use position::{Position, Turn};
use std::{
    io::Write,
    path::{Path, PathBuf},
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, Ordering},
    },
    thread::JoinHandle,
    time::{Duration, Instant},
};

pub const VERSION: &str = env!("CARGO_PKG_VERSION");
pub const CHAMPION: &str = "crab-deep-v2";

const USAGE: &str = "crab: a crossword game engine (NWL23, CSW24 and other English lexica)

usage: crab [MODE] [--data DIR] [--lexicon NWL23] [--threads N] [--rack-model uniform|racknet|bayesian[:T]] [--engine v2|hybrid] [--weights FILE]
modes:
  repl      interactive shell (the default on a terminal)
  siu       SIU 0.3 engine on stdin/stdout (Macondo front ends); started with no
            arguments and fed `siu` on a pipe, crab answers SIU as well
  json      one JSON command per line in, one JSON object per line out
  bot       the arena line protocol (`mode ms bag cgp`) for match runners
  analyze   one shot: crab analyze --cgp \"...\" [--gcg FILE --turn N] [--movetime MS]
            [--worlds N] [--multipv N] [--moves \"8D.WORD,ex.ABC\"] [--json]
            [--opp-kept TILES] [--opp-drawn TILES] [--opp-known TILES]
rack model: bayesian (the default) reweighs RackNet V2's rack proposal by the opponent's
  last play while the search runs; uniform deals the opponent's rack uniformly.
data: crab ships no word lists. It finds <LEXICON>.kwg and <LEXICON>.klv2 in, in order:
  --data DIR (several separated by ';'), $CRAB_KWG with $CRAB_KLV (both named for the
  lexicon), $CRAB_DATA, the config file's `data = DIR`, ./data beside crab, Macondo's
  data folder, and MAGPIE's data folder.
exit codes: 0 ok, 1 runtime error, 2 usage, 3 word lists not found or invalid,
  4 neural weights unavailable.";

/// The word graph and leaves of one lexicon, loaded once.
pub struct Data {
    pub lexicon: String,
    pub kwg: Kwg,
    pub klv: Klv,
    pub klv_path: PathBuf,
    pub dir: String,
}

fn exists(p: &Path) -> bool {
    p.is_file()
}

fn home() -> Option<PathBuf> {
    std::env::var_os("USERPROFILE").or_else(|| std::env::var_os("HOME")).map(PathBuf::from)
}

/// The user's configuration folder, as each system keeps it.
fn config_dir() -> Option<PathBuf> {
    if cfg!(windows) {
        std::env::var_os("APPDATA").map(PathBuf::from)
    } else if cfg!(target_os = "macos") {
        home().map(|h| h.join("Library/Application Support"))
    } else {
        std::env::var_os("XDG_CONFIG_HOME").map(PathBuf::from).or_else(|| home().map(|h| h.join(".config")))
    }
}

/// Where crab's own config file lives: `<config>/crab/config.toml`, a line
/// `data = "DIR"` (or several DIRs separated by `;`).
pub fn config_file() -> Option<PathBuf> {
    config_dir().map(|d| d.join("crab").join("config.toml"))
}

fn config_value(path: &Path, keys: &[&str]) -> Option<String> {
    let text = std::fs::read_to_string(path).ok()?;
    text.lines().find_map(|line| {
        let (k, v) = line.split_once(['=', ':'])?;
        keys.contains(&k.trim()).then(|| v.trim().trim_matches('"').trim_matches('\'').to_string())
    })
}

fn split_dirs(s: &str) -> Vec<PathBuf> {
    s.split(';').map(str::trim).filter(|d| !d.is_empty()).map(PathBuf::from).collect()
}

/// Every folder crab may read word lists from, in order of preference.
pub fn data_roots(explicit: Option<&str>) -> Vec<(PathBuf, &'static str)> {
    let mut roots = Vec::new();
    if let Some(d) = explicit {
        roots.extend(split_dirs(d).into_iter().map(|p| (p, "--data")));
    }
    if let Ok(d) = std::env::var("CRAB_DATA") {
        roots.extend(split_dirs(&d).into_iter().map(|p| (p, "CRAB_DATA")));
    }
    if let Some(f) = config_file()
        && let Some(d) = config_value(&f, &["data", "data-path", "data_path"])
    {
        roots.extend(split_dirs(&d).into_iter().map(|p| (p, "config file")));
    }
    if let Ok(exe) = std::env::current_exe()
        && let Some(dir) = exe.parent()
    {
        roots.push((dir.join("data"), "beside crab"));
    }
    roots.push((PathBuf::from("data"), "./data"));
    // Macondo 1.0: its config's data-path, else its installer's data folder.
    if let Some(cfg) = config_dir()
        && let Some(d) = config_value(&cfg.join("macondo").join("config.yaml"), &["data-path"])
    {
        roots.push((PathBuf::from(d), "Macondo config"));
    }
    let macondo = if cfg!(windows) {
        std::env::var_os("LOCALAPPDATA").map(|l| PathBuf::from(l).join("Macondo").join("data"))
    } else if cfg!(target_os = "macos") {
        home().map(|h| h.join("Library/Application Support/Macondo/data"))
    } else {
        std::env::var_os("XDG_DATA_HOME").map(PathBuf::from).or_else(|| home().map(|h| h.join(".local/share")))
            .map(|d| d.join("macondo").join("data"))
    };
    if let Some(d) = macondo {
        roots.push((d, "Macondo data"));
    }
    // MAGPIE: %LOCALAPPDATA%\MAGPIE\data on Windows, ~/.magpie/data
    // elsewhere (MAGPIE src/impl/exec.c).
    if cfg!(windows) {
        if let Some(local) = std::env::var_os("LOCALAPPDATA") {
            roots.push((PathBuf::from(local).join("MAGPIE").join("data"), "MAGPIE data"));
        }
    } else if let Some(h) = home() {
        roots.push((h.join(".magpie").join("data"), "MAGPIE data"));
    }
    // MAGPIE keeps data/ beside its binary; Macondo's shell, beside its own.
    if let Some(path) = std::env::var_os("PATH") {
        for dir in std::env::split_paths(&path) {
            for exe in ["magpie", "magpie.exe", "macondo", "macondo.exe"] {
                if dir.join(exe).is_file() {
                    roots.push((dir.join("data"), "beside magpie or macondo on PATH"));
                    if let Some(up) = dir.parent() {
                        roots.push((up.join("data"), "beside magpie or macondo on PATH"));
                    }
                }
            }
        }
    }
    roots
}

impl Data {
    /// Load `lexicon` (`NWL23`, `CSW24`, ...) from the first folder that has
    /// both its word graph and its leaves.
    pub fn find(explicit: Option<&str>, lexicon: &str) -> Result<Self> {
        let lexicon = lexicon.to_ascii_uppercase();
        ensure!(!lexicon.is_empty() && lexicon.chars().all(|c| c.is_ascii_alphanumeric() || c == '_' || c == '-'), "bad-option lexicon {lexicon}");
        let roots = data_roots(explicit);
        let search = |root: &Path, source: &str| {
            let kwg = [format!("lexica/gaddag/{lexicon}.kwg"), format!("lexica/{lexicon}.kwg")]
                .into_iter().map(|f| root.join(f)).find(|p| exists(p));
            let klv = [format!("lexica/{lexicon}.klv2"), format!("lexica/gaddag/{lexicon}.klv2"), format!("strategy/{lexicon}/leaves.klv2")]
                .into_iter().map(|f| root.join(f)).find(|p| exists(p));
            Some((kwg?, klv?, format!("{} ({source})", root.display())))
        };
        // --data first; then files named directly, a pair both named for
        // this lexicon; then the other folders in order.
        let named = |v: &str| std::env::var(v).ok().filter(|p| Path::new(p).file_stem().is_some_and(|s| s.to_string_lossy().eq_ignore_ascii_case(&lexicon)));
        let pair = match (named("CRAB_KWG"), named("CRAB_KLV")) {
            (Some(k), Some(l)) => Some((PathBuf::from(k), PathBuf::from(l), "CRAB_KWG and CRAB_KLV".to_string())),
            _ => None,
        };
        let found = roots.iter().filter(|(_, s)| *s == "--data").find_map(|(r, s)| search(r, s))
            .or(pair)
            .or_else(|| roots.iter().filter(|(_, s)| *s != "--data").find_map(|(r, s)| search(r, s)));
        let Some((kwg, klv, dir)) = found else {
            let mut msg = format!(
                "data-not-found {lexicon}: crab ships no word lists. Put {lexicon}.kwg and {lexicon}.klv2 in a folder laid out as Macondo's or MAGPIE's data folder (lexica/gaddag/{lexicon}.kwg and lexica/{lexicon}.klv2), then give it with --data DIR, set CRAB_DATA, or write `data = \"DIR\"` in {}. Installing Macondo 1.0 or MAGPIE and fetching their data also works. Looked in:",
                config_file().map_or("crab's config file".into(), |p| p.display().to_string())
            );
            for (root, source) in &roots {
                msg += &format!("\n  {} ({source})", root.display());
            }
            bail!(msg);
        };
        let read = |p: &Path| std::fs::read(p).map_err(|e| anyhow!("x-crab-data-read-failed {}: {e}", p.display()));
        let words = Kwg::from_bytes(&read(&kwg)?).map_err(|e| anyhow!("x-crab-data-invalid {}: {e}", kwg.display()))?;
        // The word map (most of a load's time) is built afterwards on its own
        // thread (`build_words`), so the reader stays free to take `stop`.
        Ok(Self {
            kwg: words,
            klv: Klv::from_bytes(&read(&klv)?).map_err(|e| anyhow!("x-crab-data-invalid {}: {e}", klv.display()))?,
            klv_path: klv,
            lexicon,
            dir,
        })
    }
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
/// on the lexicon (V2, V1 on NWL23, else uniform), and the first racknet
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
    if trace.contains(BUSY) {
        notices.push(busy_notice());
    }
    if trace.contains(RACKNET_RESOLVING) {
        notices.push(racknet_resolving_notice());
    }
    if trace.contains(crab_core::belief::snis::IMPOSSIBLE_LAST_MOVE) {
        notices.push(impossible_last_move_notice());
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
    /// Moves are in SIU notation, read strictly.
    pub strict: bool,
    pub max_level: Option<usize>,
    /// Replies after the root move in every rollout (SIU `depth`).
    pub plies: Option<usize>,
    pub seed: u64,
    pub interval_ms: u64,
    /// This search's threads and rack model, when they differ from the
    /// session's.
    pub threads: Option<usize>,
    pub rack_model: Option<RackBelief>,
    /// When the request arrived: every clock runs from here, and loading a
    /// player counts against it.
    pub start: Instant,
    /// Keep the final report's ply summaries for `result` queries (SIU).
    pub summaries: bool,
}

impl Default for Request {
    fn default() -> Self {
        Self {
            movetime: None, worlds: None, threshold_z: None, multipv: 5, width: None, moves: Vec::new(), also: Vec::new(),
            strict: false, max_level: None, plies: None, seed: 1, interval_ms: 400, threads: None, rack_model: None,
            start: Instant::now(),
            summaries: false,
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

    /// It asks for something only the classical analyser does: given
    /// moves, an iteration or threshold limit, a field width, a level or a
    /// rollout depth. The hybrid honours time, `stop` and the interval only.
    pub fn classical_only(&self) -> bool {
        !self.moves.is_empty() || !self.also.is_empty() || self.worlds.is_some() || self.threshold_z.is_some()
            || self.width.is_some() || self.max_level.is_some() || self.plies.is_some()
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
    pub handle: JoinHandle<()>,
    /// It ends on its own (a time, iteration or threshold limit, or a game
    /// turn).
    pub limited: bool,
}

/// What the player's worker brings back to the turn.
enum Got {
    Moved(Action, i32, String, (String, String)),
    /// The build outlasted the deadline.
    Loading,
    /// The grant was spent (waiting for a stopped search) before the search.
    Expired,
    Stopped,
    /// The search ran well past the deadline (never in a sound build).
    Overran,
    /// A stopped search was still finishing at the deadline.
    Busy,
    Failed(anyhow::Error),
}

/// The name a turn answered by the best static move goes by: nothing
/// searched it.
pub const STATIC: &str = "static-fallback";

/// What a game-turn job reports at its end.
pub enum TurnEnd {
    /// The player's own move: (action, score, trace).
    Played(Action, i32, String),
    /// Stopped: the analyser's best valued move so far, with its trace.
    Stopped(Action, i32, String),
    /// The best static move, and why: stopped before a player that cannot
    /// report early finished, no world valued in time, or the player's
    /// build outlasted the grant.
    Static(Action, i32, String),
    /// The player failed: the error and the best static move.
    Failed(anyhow::Error, Action, i32),
}

impl TurnEnd {
    /// The same end, with `note` appended to its trace.
    fn noting(self, note: &str) -> Self {
        match self {
            TurnEnd::Played(a, s, t) => TurnEnd::Played(a, s, format!("{t} {note}")),
            TurnEnd::Stopped(a, s, t) => TurnEnd::Stopped(a, s, format!("{t} {note}")),
            TurnEnd::Static(a, s, t) => TurnEnd::Static(a, s, format!("{t} {note}")),
            failed @ TurnEnd::Failed(..) => failed,
        }
    }

    /// (action, score, the static fallback, trace)
    pub fn parts(self) -> (Action, i32, bool, String, Option<anyhow::Error>) {
        match self {
            TurnEnd::Played(a, s, t) => (a, s, false, t, None),
            TurnEnd::Stopped(a, s, t) => (a, s, false, t, None),
            TurnEnd::Static(a, s, why) => (a, s, true, format!("the best static move: {why}"), None),
            TurnEnd::Failed(e, a, s) => (a, s, true, "the turn failed: the best static move".into(), Some(e)),
        }
    }
}

/// The best static move (score plus leave), pass only when nothing else is
/// legal: the answer when a search cannot give its own.
impl Data {
    /// Build the word map on a thread of its own. Searches use it and cannot
    /// see `stop` while it builds, so they wait for it first (`words_ready`).
    pub fn build_words(self: &Arc<Self>) {
        if self.kwg.cached_word_map().is_none() {
            let data = self.clone();
            std::thread::spawn(move || {
                data.kwg.word_map();
            });
        }
    }

    /// Wait for the word map until `until` or a stop; whether it is built.
    pub fn words_ready(&self, until: Option<Instant>, stop: &AtomicBool) -> bool {
        wait_coarse(until, Some(stop), || self.kwg.cached_word_map().map(|_| ())).is_some()
    }
}

pub fn static_best(data: &Data, pos: &Position) -> (Action, i32) {
    pos.view().map_or((Action::Pass, 0), |v| crab_core::player::unsearched_move(&data.kwg, &data.klv, &v))
}

/// A one-line final report on the best static move, for a search that
/// failed (`stop` "error") before it could report. The line is unvalued
/// (`worlds` 0) and shows the static fallback: a gain of its score and an
/// even chance.
pub fn static_report(data: &Data, pos: &Position, start: Instant, stop: &'static str) -> Report {
    static_report_among(data, pos, &[], start, stop)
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

/// [`static_report`] restricted to `moves`, if any are given.
fn static_report_among(data: &Data, pos: &Position, moves: &[(Action, i32)], start: Instant, stop: &'static str) -> Report {
    let (action, score) = static_best_among(data, pos, moves);
    let mut leave = pos.racks()[0];
    for (k, u) in leave.iter_mut().zip(action.consumed()) {
        *k = k.saturating_sub(u);
    }
    let bag = pos.bag().unwrap_or(0);
    Report {
        phase: if bag == 0 { analysis::Phase::Endgame } else if bag <= 7 { analysis::Phase::PreEndgame } else { analysis::Phase::Midgame },
        level: 0, plies: 0, node_cap: 0,
        lines: vec![analysis::Line {
            action, score, leave, equity: score as f32, worlds: 0, win: 0.5, win_se: 0., gap_se: 0.,
            spread: f64::from(pos.scores[0] - pos.scores[1] + score), spread_se: 0., endgames: 0, proved: 0, exact: false, depth: 0, pv: Vec::new(), plies: Vec::new(),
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
pub type Orphans = Arc<Mutex<Vec<JoinHandle<()>>>>;

/// The one wait every deadline goes through: `ready` is polled until it
/// gives a value, `until` passes, or `stop` is set. Windows' timed waits
/// wake in ~15.6 ms steps, so this sleeps 1 ms at a time only while more
/// than 20 ms remain and yields for the rest: it returns within
/// microseconds of `until`. Without `until` it sleeps between polls.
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
            Some(u) if precise && u - now <= Duration::from_millis(20) => std::thread::yield_now(),
            _ => std::thread::sleep(Duration::from_millis(1)),
        }
    }
}

/// Wait until no stopped search is still running, so at most one search
/// runs at a time, charged to `deadline`. `stop` ends the wait. A search
/// still running at `deadline` is the error `BUSY`: the turn then answers
/// with the best static move, never with an error.
pub(super) fn wait_orphans(orphans: &Orphans, deadline: Instant, stop: Option<&AtomicBool>) -> Result<()> {
    let free = wait_until(Some(deadline), stop, || orphans.lock().expect("orphans").iter().all(JoinHandle::is_finished).then_some(()));
    ensure!(!stop.is_some_and(|s| s.load(Ordering::Relaxed)), "busy stopped while a stopped search was finishing");
    free.context(BUSY)
}

/// A twentieth of a grant (1 to 20 ms), kept back to send the answer.
fn reserve(deadline: Instant) -> Duration {
    (deadline.saturating_duration_since(Instant::now()) / 20).clamp(Duration::from_millis(1), Duration::from_millis(20))
}

/// A built player and who it really runs as, with its model tag.
type Built = (Arc<Mutex<crate::crab::Crab>>, (String, String));

/// A job's player: built, or the builder and key to wait for.
pub(super) type Source = std::result::Result<Built, (Arc<Builder>, PlayerKey)>;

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
}

#[derive(Default)]
struct Builds {
    /// The build to run next: a newer request replaces one not yet started.
    wanted: Option<PlayerKey>,
    building: Option<PlayerKey>,
    /// The player last asked for: a build for another key that finishes
    /// after it does not replace its finished player.
    latest: Option<PlayerKey>,
    /// The one finished player (or the build's error): the session's only
    /// cache. Readers clone it.
    done: Option<(PlayerKey, std::result::Result<Built, String>)>,
    quit: bool,
    /// Builds started, for tests.
    started: usize,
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
                    b.building = Some(key.clone());
                    b.started += 1;
                    key
                };
                let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| build_player(&key.player, &key.klv, key.threads)))
                    .unwrap_or_else(|p| Err(anyhow!("x-crab-internal {}", panic_text(&*p))))
                    .map_err(|e| format!("{e:#}"));
                let mut b = lock.lock().expect("builds");
                b.building = None;
                let keeps = matches!(&b.done, Some((k, Ok(_))) if b.latest.as_ref() == Some(k));
                if b.latest.as_ref() == Some(&key) || !keeps {
                    b.done = Some((key, r));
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
        let built = matches!(&b.done, Some((k, Ok(_))) if k == key);
        if built || b.building.as_ref() == Some(key) {
            // Built or being built: anything queued is obsolete.
            b.wanted = None;
            return;
        }
        b.wanted = Some(key.clone());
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
        match &self.shared.0.lock().expect("builds").done {
            Some((k, Ok(built))) if k == key => Some(built.clone()),
            _ => None,
        }
    }

    /// Wait for the build of `key` until `deadline` or `stop`: the player,
    /// the build's error, or `None` when it is still loading (or no longer
    /// asked for).
    /// `precise`: an answer is due at `deadline` (else it is a report tick).
    fn wait(&self, key: &PlayerKey, deadline: Option<Instant>, stop: Option<&AtomicBool>, precise: bool) -> Option<Result<Built>> {
        let (lock, cv) = &*self.shared;
        // What the builds say now: Some(Some(r)) finished, Some(None) no
        // longer asked for, None still building.
        let state = |b: &Builds| match &b.done {
            Some((k, r)) if k == key => Some(Some(r.clone().map_err(|e| anyhow!(e)))),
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
        {
            let mut b = self.shared.0.lock().unwrap_or_else(|p| p.into_inner());
            b.quit = true;
            b.wanted = None;
        }
        self.shared.1.notify_all();
        if let Some(t) = self.thread.take() {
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
/// load would.
#[cfg(test)]
pub(super) static HOLD_BUILDS: AtomicBool = AtomicBool::new(false);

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

fn build_player(player: &str, klv: &Path, threads: usize) -> Result<Built> {
    #[cfg(test)]
    if HOLD_BUILDS.load(Ordering::Relaxed) {
        HELD_BUILDS.fetch_add(1, Ordering::Relaxed);
        while HOLD_BUILDS.load(Ordering::Relaxed) {
            std::thread::sleep(Duration::from_millis(5));
        }
    }
    #[cfg(test)]
    if FORCE_HYBRID.load(Ordering::Relaxed) && !crate::crab::gpu_failed() {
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
        match crab_arena::weights::resolve("crab-net") {
            Ok(path) => {
                // SAFETY: no search runs while a player is built (one search
                // at a time, and turns wait for this build), and the other
                // threads of ours read the environment only through std::env,
                // which locks.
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

/// The opponent's tiles are known in part with tiles still in the bag: only
/// the classical analyser deals worlds that hold them. (With the bag empty
/// the opponent holds every unseen tile in any case.)
pub fn knows_opponent_tiles(pos: &Position) -> bool {
    !pos.opponent_pins().is_empty()
}

/// The analyser's name on the wire.
pub const ANALYSER: &str = "anytime-analysis";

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
    // The posterior over the opponent's rack from their last move.
    // Inference stops at its rack limit or a share of the time; a search
    // without a time limit gives it a fixed minute, which the rack limit
    // ends first in practice.
    let deadline = until.unwrap_or(start + Duration::from_secs(60));
    // Tiles known on the opponent's rack (the CGP's opponent field and the
    // analyst's pins) are on it in every world, and the rack model deals
    // the rest given them (crab_core::belief::pins).
    let pins = pos.opponent_pins();
    // A weighted mode on a pinned position runs SNIS over the pinned deal's
    // joint (split, L') densities. A deal without them, and every unweighted
    // mode, deals the pinned law unweighted (a weighted mode then reads as
    // its unweighted counterpart in `PinnedRack::prepare`).
    use crab_core::belief::snis;
    let pinned_snis = (!pins.is_empty())
        .then(|| snis::Pinned::prepare(&data.kwg, &data.klv, &view, model, &pins, req.seed, deadline))
        .flatten();
    let pinned = (!pins.is_empty() && pinned_snis.is_none())
        .then(|| crab_core::belief::pins::PinnedRack::prepare(&data.kwg, &data.klv, &view, model, &pins, req.seed, deadline));
    let belief = if pins.is_empty() {
        crab_core::belief::RootBelief::prepare(&data.kwg, &data.klv, &view, model, req.seed, deadline)
    } else {
        None
    };
    let sampler = |world: u64, rng: &mut Rng| match (&pinned_snis, &pinned) {
        (Some(p), _) => Some(p.sample_world(world, rng)),
        (None, Some(p)) => Some(snis::TracedLeave { rack: p.sample(rng), leave: [0; 27], log_ratio: 0., scored: false }),
        (None, None) => belief.as_ref().map(|b| b.sample_world(world, rng)),
    };
    // A weighted belief's worlds are scored for their likelihood as the
    // analysis runs; every mean, gap and SE applies the weights.
    let weigher = match &pinned_snis {
        Some(p) => Some(p.weigher(&data.kwg, &data.klv, snis::threads())),
        None => belief.as_ref().and_then(|b| b.weigher(&data.kwg, &data.klv, snis::threads())),
    };
    let settings = Settings {
        width,
        moves,
        multipv: req.multipv,
        threads,
        seed: req.seed,
        interval: Duration::from_millis(req.interval_ms.clamp(50, 60_000)),
        max_level: req.max_level,
        plies: req.plies,
        sampler: (belief.is_some() || pinned.is_some() || pinned_snis.is_some()).then_some(&sampler as &analysis::RackSampler),
        weigher: weigher.as_ref(),
        summaries: req.summaries,
        ..Settings::default()
    };
    let limits = Limits { stop: flag, until, leader_worlds: req.worlds, threshold_z: req.threshold_z };
    // Every report's time runs from `start` (the request's arrival), set-up
    // included.
    let rack_approximate = pinned.as_ref().is_some_and(|p| p.approximate());
    let impossible = || weigher.as_ref().is_some_and(|w| w.likelihood.impossible());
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
    /// The player for game turns: crab-deep-v2, or the neural hybrid.
    pub player: String,
    pub position: Option<Position>,
    pub game: Vec<Turn>,
    pub cursor: usize,
    pub running: Option<Running>,
    pub orphans: Orphans,
    /// Builds the game player, one at a time, and keeps the one finished
    /// player with who it really runs as (read once when built: a stopped
    /// search may still hold the player's lock, and the reader never waits
    /// for it). A stopped search keeps an older player only until it ends.
    /// Shared across a data-path reset so builds stay one at a time.
    pub builder: Arc<Builder>,
    /// This session's timed turns answered late: see [`Late`].
    pub late: Arc<Late>,
}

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

/// Tests only: hold a turn's search result this long after the search
/// returns, as a loaded scheduler can.
#[cfg(test)]
pub(super) static RETURN_DELAY_MS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Tests only: while set, a turn's search holds its result after it
/// returns, until the test clears it; `HELD` counts the searches held.
#[cfg(test)]
pub(super) static HOLD_SEARCH: AtomicBool = AtomicBool::new(false);
#[cfg(test)]
pub(super) static HELD: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// Why a turn answers with the best static move when its grant was spent
/// before it could search: already at its start, or behind a stopped search
/// that ended after the turn could still have started its own.
pub(super) const SPENT: &str = "the player ran past its deadline: the grant was spent before it could search";

/// Whether a stopped search is still running.
fn orphans_running(orphans: &Orphans) -> bool {
    orphans.lock().expect("orphans").iter().any(|h| !h.is_finished())
}

/// A turn behind a stopped search: None once it has ended in time to
/// search (by `deadline` less the answer's reserve), else why the turn
/// answers with the best static move, decided at `deadline` itself: busy
/// while the stopped search still runs then, else the grant was spent.
/// `stop` ends the wait.
fn blocked_until(orphans: &Orphans, deadline: Instant, stop: &AtomicBool) -> Option<String> {
    let free = || (!orphans_running(orphans)).then_some(());
    let start_by = deadline.checked_sub(reserve(deadline)).unwrap_or(deadline);
    if wait_until(Some(start_by), Some(stop), &free).is_some() {
        return None;
    }
    let stopped = || stop.load(Ordering::Relaxed);
    let freed = !stopped() && wait_until(Some(deadline), Some(stop), &free).is_some();
    Some(if stopped() { "stopped before the player finished".into() } else if freed { SPENT.into() } else { busy_notice() })
}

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
            orphans: Default::default(), builder: Arc::new(Builder::new()), late: Default::default(),
        }
    }

    /// The current data: the lexicon of the position, or the one last set.
    pub fn data(&self) -> Result<Arc<Data>> {
        self.data.clone().context("no-position")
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
        self.reap();
        if self.running.as_ref().is_some_and(|r| r.done.load(Ordering::Acquire) || r.handle.is_finished()) {
            Self::join(self.running.take().unwrap());
        }
        self.running.is_some()
    }

    /// The key of the session's player for `threads` on the current data.
    fn key(&self, threads: usize) -> Result<PlayerKey> {
        let data = self.data()?;
        Ok(PlayerKey { player: self.player.clone(), klv: data.klv_path.clone(), kwg: data.kwg.sha256(), threads })
    }

    /// Build the player the current settings need and wait for it, as UCI
    /// engines load on `isready`, so the first turn's clock is spent
    /// searching. Errors wait for the turn that needs the player.
    /// Before any position, the session's lexicon is read here too, so a
    /// `position` and `go` sent together after `readyok` find it loaded.
    pub fn warm(&mut self) {
        if self.data.is_none() {
            let _ = self.use_lexicon(&self.lexicon.clone());
        }
        if let Some(d) = &self.data {
            d.kwg.word_map();
        }
        if !self.busy() {
            if let Ok(key) = self.key(self.threads) {
                self.builder.request(&key);
                let _ = self.builder.wait(&key, None, None, false);
            }
        }
    }

    /// Start building the player the current settings need, without
    /// waiting: `position` and setting the engine call it, so the reader
    /// stays free and a `go` sent at once finds it loaded or loading.
    pub fn start_load(&mut self) {
        if !self.busy() {
            if let Ok(key) = self.key(self.threads) {
                self.builder.request(&key);
            }
        }
    }

    /// The running job ends on its own.
    pub fn limited(&self) -> bool {
        self.running.as_ref().is_some_and(|r| r.limited)
    }

    /// At the end of input: let a limited search finish, stop an endless one.
    pub fn finish(&mut self) {
        match self.running.take() {
            Some(r) if r.limited => Self::join(r),
            Some(r) => {
                r.stop.store(true, Ordering::Relaxed);
                Self::join(r);
            }
            None => {}
        }
    }

    /// Stop the running job; it answers at once (a game turn with its
    /// fallback move) and is joined.
    pub fn stop(&mut self) {
        if let Some(r) = self.running.take() {
            r.stop.store(true, Ordering::Relaxed);
            Self::join(r);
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

    /// The game player for the current data, built for `threads`, and who
    /// it really runs as (a neural player without a usable GPU runs as
    /// crab-deep-v2) with ` model=<sha8>` for a net; waited for.
    fn built(&mut self, threads: usize) -> Result<Built> {
        let key = self.key(threads)?;
        self.builder.request(&key);
        self.builder.wait(&key, None, None, false).context("x-crab-internal the player build was replaced")?
    }

    pub fn champion(&mut self, threads: usize) -> Result<Arc<Mutex<crate::crab::Crab>>> {
        Ok(self.built(threads)?.0)
    }

    pub fn actual(&mut self, threads: usize) -> Result<(String, String)> {
        Ok(runs_as(self.built(threads)?.1))
    }

    /// Who plays a game turn on the current position: the analyser when the
    /// opponent's tiles are known in part, else the player.
    pub fn turn_player(&mut self, threads: usize) -> Result<(String, String)> {
        if knows_opponent_tiles(self.position()?) {
            return Ok((ANALYSER.into(), String::new()));
        }
        self.actual(threads)
    }

    /// Where an analysis goes, without waiting: `None` for the classical
    /// analyser (crab-deep-v2's), else the hybrid's player, built or still
    /// building. The hybrid takes bags 8 and up on its own field when the
    /// request asks only what it does; its job waits for a build itself,
    /// watching `stop` and its time, and runs the classical analysis on the
    /// time left if the player turns out to be crab-deep-v2 (no usable GPU).
    fn route(&mut self, req: &Request) -> Result<Option<Source>> {
        let pos = self.position()?;
        let (bag, known) = (pos.bag()?, knows_opponent_tiles(pos));
        if self.player == CHAMPION || bag < 8 || known || req.classical_only() {
            return Ok(None);
        }
        let key = self.key(req.threads.unwrap_or(self.threads))?;
        if let Some(e) = self.builder.take_failure(&key) {
            bail!(e);
        }
        self.builder.request(&key);
        Ok(match self.builder.ready(&key) {
            Some(built) if !runs_hybrid(&built.1) => None,
            Some(built) => Some(Ok(built)),
            None => Some(Err((self.builder.clone(), key))),
        })
    }

    /// Who analyses a position: crab-deep-v2's classical analyser, the
    /// hybrid with its model tag, or `None` while the hybrid's player is
    /// still building (the job names it when it ends).
    pub fn analyser(&mut self, req: &Request) -> Result<Option<(String, String)>> {
        Ok(match self.route(req)? {
            None => Some((CHAMPION.into(), String::new())),
            Some(Ok(built)) => Some(built.1),
            Some(Err(_)) => None,
        })
    }

    /// The player's move for the current position within `ms`, blocking.
    /// Returns (action, score, trace). With `conditional`, a position whose
    /// opponent tiles are known in part is played by the analyser, which
    /// deals worlds that hold them; the arena's bot keeps the game path.
    /// The clock starts once the word map and the player are loaded, so a
    /// session's first turn has its whole time to search.
    pub fn champion_turn(&mut self, ms: u64, seed: u64, conditional: bool) -> Result<(Action, i32, String)> {
        let pos = self.position()?.clone();
        pos.whole_rack()?;
        let data = self.data()?;
        let conditional = conditional && knows_opponent_tiles(&pos);
        data.kwg.word_map();
        let player = if conditional { None } else { Some(self.champion(self.threads)?) };
        let deadline = Instant::now() + Duration::from_millis(ms.max(1));
        // Behind a stopped search: the best static move, found first so it
        // is ready at the deadline, unless the search ends in time.
        if orphans_running(&self.orphans) {
            let (a, s) = static_best(&data, &pos);
            if let Some(why) = blocked_until(&self.orphans, deadline, &AtomicBool::new(false)) {
                return Ok((a, s, format!("the best static move: {why}")));
            }
        }
        let Some(player) = player else {
            let r = conditional_turn(&data, &pos, deadline, seed, self.threads, self.rack_model, &AtomicBool::new(false))?;
            let l = &r.lines[0];
            return Ok((l.action, l.score, conditional_trace(&r)));
        };
        let (action, score, mut trace) = champion_move(&data, &player, &pos, deadline, seed, self.rack_model)?;
        if gpu_failure_untold() {
            trace += &format!(" {GPU_FAILED}");
        }
        Ok((action, score, trace))
    }

    /// Start the player's turn in the background. `stop` answers at once
    /// with the best static move; the player's search, which cannot be
    /// interrupted without changing the game path, finishes on its own and is
    /// joined later. `deadline` runs from the command's arrival: building
    /// the player and waiting for a stopped search are charged to it, and a
    /// build that outlasts it answers with the static fallback. `end` gets
    /// exactly one TurnEnd.
    pub fn start_turn(&mut self, deadline: Instant, seed: u64, threads: Option<usize>, model: Option<RackBelief>, end: impl FnOnce(TurnEnd, (String, String)) + Send + 'static) -> Result<()> {
        ensure!(!self.busy(), "busy");
        // A root that dealt from the fallback while RackNet V2 resolved
        // marks the turn's trace.
        let base = crab_core::belief::multiset::resolving_fallbacks();
        let end = move |outcome: TurnEnd, player| {
            let resolving = crab_core::belief::multiset::resolving_fallbacks() > base;
            let outcome = if resolving { outcome.noting(RACKNET_RESOLVING) } else { outcome };
            end(if gpu_failure_untold() { outcome.noting(GPU_FAILED) } else { outcome }, runs_as(player))
        };
        let pos = self.position()?.clone();
        pos.whole_rack()?;
        let data = self.data()?;
        let model = model.unwrap_or(self.rack_model);
        if uses_racknet(model) {
            crab_core::belief::multiset::resolve_in_background();
        }
        let threads = threads.unwrap_or(self.threads);
        let stop = Arc::new(AtomicBool::new(false));
        let done = Arc::new(AtomicBool::new(false));
        let (flag, finished) = (stop.clone(), done.clone());
        if knows_opponent_tiles(&pos) {
            // The analyser plays it, conditioned on the known tiles; it
            // answers `stop` itself with its best move so far. Behind a
            // stopped search it waits for it as the player's turn does.
            let orphans = self.orphans.clone();
            let handle = std::thread::spawn(move || {
                if orphans_running(&orphans) {
                    let fallback = {
                        let (data, pos) = (data.clone(), pos.clone());
                        std::thread::spawn(move || static_best(&data, &pos))
                    };
                    if let Some(why) = blocked_until(&orphans, deadline, &flag) {
                        let (a, s) = fallback.join().unwrap_or_else(|_| static_best(&data, &pos));
                        finished.store(true, Ordering::Release);
                        end(TurnEnd::Static(a, s, why), (STATIC.into(), String::new()));
                        return;
                    }
                }
                let ran = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| conditional_turn(&data, &pos, deadline, seed, threads, model, &flag)));
                let outcome = match ran.unwrap_or_else(|p| Err(anyhow!("x-crab-internal {}", panic_text(&*p)))) {
                    // No world valued any move: its first line is the static
                    // order's, and says so.
                    Ok(r) if r.lines[0].worlds == 0 => TurnEnd::Static(r.lines[0].action, r.lines[0].score, "no world finished in time".into()),
                    Ok(r) if r.stop == Some("stop") => TurnEnd::Stopped(r.lines[0].action, r.lines[0].score, format!("stopped: {}", conditional_trace(&r))),
                    Ok(r) => TurnEnd::Played(r.lines[0].action, r.lines[0].score, conditional_trace(&r)),
                    Err(e) => {
                        let (fallback, fallback_score) = static_best(&data, &pos);
                        TurnEnd::Failed(e, fallback, fallback_score)
                    }
                };
                finished.store(true, Ordering::Release);
                let by = if matches!(outcome, TurnEnd::Static(..) | TurnEnd::Failed(..)) { STATIC } else { ANALYSER };
                end(outcome, (by.into(), String::new()));
            });
            self.running = Some(Running { stop, done, handle, limited: true });
            return Ok(());
        }
        // The player: built, or still building (from `position`), in which
        // case the turn waits for it on its own clock.
        let key = self.key(threads)?;
        if let Some(e) = self.builder.take_failure(&key) {
            bail!(e);
        }
        self.builder.request(&key);
        let source = self.builder.ready(&key).ok_or_else(|| (self.builder.clone(), key.clone()));
        let orphans = self.orphans.clone();
        // A twentieth of the grant (1 to 20 ms) is kept back to send the
        // answer: the search ends then, the answer by the deadline.
        let search_until = deadline.checked_sub(reserve(deadline)).unwrap_or(deadline);
        // A grant already spent when the turn starts searches nothing, and
        // its answer says so (not an overrun).
        let spent = Instant::now() >= search_until;
        // The search posts its leader here as it goes; a turn whose search
        // has not returned by the deadline answers with it.
        let board = Arc::new(crab_core::player::published::Board::for_root(&pos.view()?));
        let searcher: Arc<Mutex<Option<(String, String)>>> = Arc::default();
        let late = self.late.clone();
        let handle = std::thread::spawn(move || {
            let (tx, rx) = std::sync::mpsc::channel();
            let (d, p, waiting, stopped) = (data.clone(), pos.clone(), orphans.clone(), flag.clone());

            let (posted, who) = (board.clone(), searcher.clone());
            let worker = std::thread::spawn(move || {
                let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| -> Got {
                    let (player, actual) = match source {
                        Ok(built) => built,
                        Err((builder, key)) => match builder.wait(&key, Some(deadline), Some(&stopped), true) {
                            Some(Ok(built)) => built,
                            Some(Err(e)) => return Got::Failed(e),
                            None if stopped.load(Ordering::Relaxed) => return Got::Stopped,
                            // Still loading at the deadline: the static move.
                            None => return Got::Loading,
                        },
                    };
                    *who.lock().unwrap_or_else(|p| p.into_inner()) = Some(actual.clone());
                    let played = wait_orphans(&waiting, search_until, Some(&stopped)).and_then(|()| {
                        // Checked again just before the search: a stop or a
                        // spent grant never starts one.
                        // The word map first (it may still be building after
                        // a load); waiting for it watches the stop and the clock.
                        let ready = d.words_ready(Some(search_until), &stopped);
                        ensure!(!stopped.load(Ordering::Relaxed), "stopped");
                        ensure!(ready && Instant::now() < search_until, "x-crab-expired");
                        let moved = crab_core::player::published::with(&posted, || champion_move(&d, &player, &p, search_until, seed, model));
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
                        moved
                    });
                    match played {
                        Ok((a, s, trace)) => Got::Moved(a, s, trace, actual),
                        Err(e) if format!("{e}") == "x-crab-expired" => Got::Expired,
                        Err(e) if format!("{e}") == BUSY && !stopped.load(Ordering::Relaxed) => Got::Busy,
                        // A stop while waiting is a stop, not a failure.
                        Err(_) if stopped.load(Ordering::Relaxed) => Got::Stopped,
                        Err(e) => Got::Failed(e),
                    }
                }));
                // Stamped when it completed: only a result in time is used.
                let _ = tx.send((result.unwrap_or_else(|e| Got::Failed(anyhow!("x-crab-internal {}", panic_text(&*e)))), Instant::now()));
            });
            // The answer to a stop, a failure or an overrun, found on its own
            // thread while the player works, so the wait below starts at once.
            let fallback_job = {
                let (data, pos) = (data.clone(), pos.clone());
                std::thread::spawn(move || static_best(&data, &pos))
            };
            let fallback_player = (STATIC.to_string(), String::new());
            // The player searches until `search_until`; at the deadline the
            // turn answers with what it has, and a later result is dropped
            // (its worker kept as an orphan).
            // Timed waits on Windows wake in ~15.6 ms steps, so the last
            // 20 ms are spun (yielding) and the deadline is met to the
            // microsecond; earlier, a coarse sleep is safe.
            // A worker that found a stopped search still running reports it
            // ahead of the deadline; the turn still waits for the deadline,
            // and decides there (below).
            let mut blocked = false;
            let mut poll = || match rx.try_recv() {
                Ok((Got::Busy, _)) => {
                    blocked = true;
                    None
                }
                Err(std::sync::mpsc::TryRecvError::Empty) => None,
                // A blocked worker has ended: nothing more comes.
                Err(std::sync::mpsc::TryRecvError::Disconnected) if blocked => None,
                other => Some(other),
            };
            // Until the result, the deadline or a stop, precisely.
            let woke = match poll() {
                Some(got) => Some(got),
                None => wait_until(Some(deadline), Some(&flag), &mut poll),
            };
            let got = match woke {
                Some(Ok((g, at))) if at <= deadline => Some(g),
                // Completed after the deadline: dropped.
                Some(Ok(_)) => Some(Got::Overran),
                Some(Err(_)) => Some(Got::Failed(anyhow!("x-crab-internal the turn ended without a move"))),
                None if flag.load(Ordering::Relaxed) => None,
                None => Some(Got::Overran),
            };
            // At the deadline the board takes no more posts. An overrun is
            // answered with its leader, read now, before any wait on the
            // static fallback (which is then left to finish on its own).
            let posted = board.freeze();
            // No result at the deadline, and a stopped search still running:
            // this turn's search could not start, however late its worker
            // would say so. One that ended after the worker gave up spent
            // the grant.
            let got = match got {
                Some(Got::Overran) if orphans_running(&orphans) => Some(Got::Busy),
                Some(Got::Overran) if blocked || spent => Some(Got::Expired),
                got => got,
            };
            let partial = if matches!(&got, Some(Got::Overran)) { posted } else { None };
            let needs_fallback = !matches!(&got, Some(Got::Moved(..))) && partial.is_none();
            let (fallback, fallback_score) = if needs_fallback {
                fallback_job.join().unwrap_or_else(|_| static_best(&data, &pos))
            } else {
                (Action::Pass, 0)
            };
            let (outcome, player) = match got {
                // A search that valued no world is a static answer too.
                Some(Got::Moved(a, s, trace, _)) if trace.contains("crab-rounds=0 ") => {
                    (TurnEnd::Static(a, s, format!("the player ran past its deadline: no world finished in time ({trace})")), fallback_player)
                }
                Some(Got::Moved(a, s, trace, actual)) => (TurnEnd::Played(a, s, trace), actual),
                Some(Got::Loading) => (TurnEnd::Static(fallback, fallback_score, "the player was still loading at the deadline".into()), fallback_player),
                Some(Got::Busy) => (TurnEnd::Static(fallback, fallback_score, busy_notice()), fallback_player),
                Some(Got::Expired) => (TurnEnd::Static(fallback, fallback_score, SPENT.into()), fallback_player),
                // No result at the deadline: the leader the search published,
                // or the static move if it had published none.
                Some(Got::Overran) => match partial {
                    Some(l) => {
                        late.partial.fetch_add(1, Ordering::Relaxed);
                        // The search found the last move impossible: said
                        // here as its own trace would have.
                        let impossible = if board.impossible() { format!(" {}", crab_core::belief::snis::IMPOSSIBLE_LAST_MOVE) } else { String::new() };
                        let trace = format!("x-crab-partial the search's leader at the deadline: source={} rounds={} samples={} value={:.4}; {}{impossible}", l.source, l.rounds, l.samples, l.mean, late.tally());
                        let by = searcher.lock().unwrap_or_else(|p| p.into_inner()).clone().unwrap_or_else(|| fallback_player.clone());
                        (TurnEnd::Played(l.action, l.score, trace), by)
                    }
                    None => {
                        late.overran.fetch_add(1, Ordering::Relaxed);
                        (TurnEnd::Static(fallback, fallback_score, format!("the player ran past its deadline; {}", late.tally())), fallback_player)
                    }
                },
                Some(Got::Stopped) | None => (TurnEnd::Static(fallback, fallback_score, "stopped before the player finished".into()), fallback_player),
                Some(Got::Failed(e)) => (TurnEnd::Failed(e, fallback, fallback_score), fallback_player),
            };
            // Still searching (a stop or an overrun): it holds the player
            // until it ends, and the next search waits for it. A finished
            // worker is joined only after the answer is written: its
            // teardown is not on the turn's clock.
            let ended = if worker.is_finished() {
                Some(worker)
            } else {
                orphans.lock().expect("orphans").push(worker);
                None
            };
            finished.store(true, Ordering::Release);
            end(outcome, player);
            if let Some(worker) = ended {
                let _ = worker.join();
            }
        });
        self.running = Some(Running { stop, done, handle, limited: true });
        Ok(())
    }

    /// Start an analysis in the background; `sink` gets each report, and
    /// exactly one final report (one with a `stop` reason) even if the search
    /// fails. Limits the search cannot meet are refused before it starts.
    pub fn start_analysis(
        &mut self,
        req: Request,
        mut sink: impl FnMut(&Report, &Position, &(String, String)) + Send + 'static,
    ) -> Result<()> {
        ensure!(!self.busy(), "busy");
        let pos = self.position()?.clone();
        let view = pos.view()?;
        let bag = pos.bag()?;
        ensure!(
            bag > 0 || (req.worlds.is_none() && req.threshold_z.is_none()),
            "bad-go iterations and stopcondition need tiles in the bag: an endgame ends on its time, its level or its proof"
        );
        if let Some(source) = self.route(&req)? {
            return hybrid::start(self, req, source, sink);
        }
        let classical_analyser = (CHAMPION.to_string(), String::new());
        let sink = move |r: &Report, p: &Position| sink(r, p, &classical_analyser);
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
        let handle = std::thread::spawn(move || {
            let start = req.start;
            let mut answer = |r: &Report| {
                if r.stop.is_some() {
                    finished.store(true, Ordering::Release);
                }
                let mut s = sink.lock().unwrap_or_else(|p| p.into_inner());
                (*s)(r, &pos);
            };
            let listed = moves.clone();
            let ran = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                classical(&data, &pos, &req, moves, width, model, threads, &flag, start, None, &mut answer)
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
        let handle = std::thread::spawn(move || {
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
        let handle = std::thread::spawn(move || {
            job(data, &pos, &flag);
            finished.store(true, Ordering::Release);
        });
        self.running = Some(Running { stop, done, handle, limited });
        Ok(())
    }
}

/// A game turn on a position whose opponent tiles are known in part: the
/// classical analysis for `ms`, its worlds dealt around the known tiles.
fn conditional_turn(data: &Data, pos: &Position, deadline: Instant, seed: u64, threads: usize, model: RackBelief, flag: &AtomicBool) -> Result<Report> {
    // A twentieth of the grant (1 to 20 ms) is kept back to send the answer.
    let now = Instant::now();
    let reserve = (deadline.saturating_duration_since(now) / 20).clamp(Duration::from_millis(1), Duration::from_millis(20));
    let req = Request { seed, multipv: 1, interval_ms: 60_000, ..Request::default() };
    classical(data, pos, &req, Vec::new(), 64, model, threads, flag, now, Some(deadline - reserve), &mut |_| {})
}

fn conditional_trace(r: &Report) -> String {
    let impossible = if r.belief_impossible { format!(" {}", crab_core::belief::snis::IMPOSSIBLE_LAST_MOVE) } else { String::new() };
    format!(
        "{ANALYSER} on the known opponent tiles: level {}, {} worlds for the best move, {} rollouts{impossible}",
        r.level, r.lines[0].worlds, r.work
    )
}

/// The player's turn on `pos`, as a game would play it, ending by
/// `deadline`. Waiting for the player's lock (a stopped search may hold it)
/// is charged to the same deadline.
pub fn champion_move(data: &Data, player: &Mutex<crate::crab::Crab>, pos: &Position, deadline: Instant, seed: u64, model: RackBelief) -> Result<(Action, i32, String)> {
    let public = pos.public();
    let own = crab_core::Player { rack: pos.racks()[0], private_history: Vec::new() };
    let obs = pos.observation(&public, &own)?;
    pos.whole_rack()?;
    let mut player = wait_until(Some(deadline), None, || match player.try_lock() {
        Ok(p) => Some(p),
        Err(std::sync::TryLockError::Poisoned(p)) => Some(p.into_inner()),
        Err(std::sync::TryLockError::WouldBlock) => None,
    })
    .context("busy a stopped search still holds the player")?;
    player.rack_belief = model;
    let row = player.choose(&data.kwg, &obs, "mc", deadline, seed);
    drop(player);
    let (action, score) = crab_arena::arena_record::action(&row, &pos.board, false)?;
    let trace = row.split_once(" [").map(|(_, t)| t.trim_end_matches(']').to_string()).unwrap_or_default();
    Ok((position::from_referee(action), score, trace))
}

/// Options shared by every mode, taken from the command line.
#[derive(Clone)]
pub struct Options {
    pub data: Option<String>,
    pub lexicon: String,
    pub threads: usize,
    pub rack_model: RackBelief,
    /// `crab-deep-v2` (the default) or `crab-deep-hybrid` (`--engine hybrid`).
    pub player: String,
    pub rest: Vec<String>,
}

fn default_threads() -> usize {
    std::thread::available_parallelism().map_or(4, |n| n.get()).clamp(1, 64) / 2
}

/// Read the shared flags. Anything else is a usage error, except for
/// `analyze`, which reads its own flags from `rest`.
pub fn options(args: &[String], own_flags: bool) -> Result<Options> {
    let mut o = Options {
        data: None, lexicon: "NWL23".into(), threads: default_threads().max(1),
        rack_model: RackBelief::searched_default(),
        player: CHAMPION.into(), rest: Vec::new(),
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
                o.player = match value(&mut it, "--engine")?.as_str() {
                    "v2" | "crab-deep-v2" => CHAMPION.into(),
                    "hybrid" | "crab-deep-hybrid" => "crab-deep-hybrid".into(),
                    other => bail!("usage --engine takes v2 or hybrid, not {other}"),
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
        eprintln!("{USAGE}");
    }
    std::process::exit(exit_code(&e));
}

/// Every `crab` mode (shell, SIU, NDJSON, analyze and the bot) gets
/// crab-deep-v2 when the neural player has no GPU, and says so; only the
/// arena's match commands keep the hard error (exit 4) unless given
/// `--allow-cpu-fallback`. Called once the mode is known, never before.
pub fn allow_fallback(_mode: &str) {
    crate::ALLOW_CPU_FALLBACK.store(true, Ordering::Relaxed);
}

/// Run `crab` if the arguments name a release mode or the binary is
/// called `crab`. Returns false to leave the arena commands alone; a
/// release mode never returns an error, it exits with its code.
pub fn dispatch(args: &[String]) -> Result<bool> {
    let called_crab = std::env::current_exe()
        .ok()
        .and_then(|p| p.file_stem().map(|s| s.to_string_lossy().to_ascii_lowercase()))
        .is_some_and(|s| s == "crab");
    let mode = args.first().map(String::as_str);
    // Anything else (bench, run, deep-turn, ...) is an arena subcommand,
    // left to main before any of the command line's flag checks.
    let named = matches!(mode, Some("siu" | "repl" | "json" | "bot" | "analyze" | "--version" | "version" | "help" | "--help" | "-h"));
    if !named && !(called_crab && (args.is_empty() || args[0].starts_with('-'))) {
        return Ok(false);
    }
    if matches!(mode, Some("--version" | "version")) {
        println!("crab {VERSION} (champion {CHAMPION})");
        return Ok(true);
    }
    if matches!(mode, Some("help" | "--help" | "-h")) {
        println!("{USAGE}");
        return Ok(true);
    }
    let (mode, rest) = if named { (args[0].as_str(), &args[1..]) } else { ("", args) };
    let opts = options(rest, mode == "analyze").unwrap_or_else(|e| die(e));
    if opts.player != CHAMPION && opts.lexicon != "NWL23" {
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
