//! SIU 0.3, engine side (woogles-io/open-protocols `siu/siu.md`), as
//! Macondo's `siuengine` and other front ends drive an engine. Moves are read
//! only in SIU notation. Everything Crab adds is named `x-crab-...`.
//!
//! Declared: gen, sim, infer, endgame, peg, auto; stream, stop, seed, top;
//! results heatmap, scores, lanes, followups and tiles after a sim, leave,
//! leaves and leavetiles after a read (`go infer`), and outcomes and
//! pegtiles after a pre-endgame (`go peg`, the search Crab plays at bags 1-7).
use super::{Engine, Options, Request, Sink, emit, format, position::{rack_text, siu_move}};
use anyhow::{Result, anyhow, bail, ensure};
use crab_core::{
    belief::read::Read,
    player::{analysis::{Phase, Summaries}, plystats::Summary},
};

pub type Lines = Box<dyn Iterator<Item = String>>;

/// SIU's error codes (section 7) and Macondo's `unsupported-variant`;
/// Crab's own start with `x-crab-`.
pub const CODES: [&str; 14] = [
    "unknown-command", "bad-position", "bad-move", "bad-go", "bad-option", "unsupported-mode", "unsupported-result",
    "no-position", "busy", "no-result", "bad-tiles", "cannot-infer", "data-not-found", "unsupported-variant",
];

thread_local! {
    /// When the line being served arrived, as its reader saw it.
    static ARRIVED: std::cell::Cell<Option<std::time::Instant>> = const { std::cell::Cell::new(None) };
}

/// When the line being served arrived on the input: a turn's clock starts
/// there, not when an earlier command (loading word lists, say) lets the
/// reader get to it. Now, for input with no times. Never before the end of
/// the last fetch of a word list: the network is on nobody's clock.
pub fn arrived() -> std::time::Instant {
    crab_arena::lexica::not_before_fetch(ARRIVED.with(|a| a.get()).unwrap_or_else(std::time::Instant::now))
}

/// Lines with the time each arrived: each line served sets `arrived()`.
pub fn timed(rx: std::sync::mpsc::Receiver<(std::time::Instant, String)>) -> Lines {
    Box::new(rx.into_iter().map(|(at, line)| {
        ARRIVED.with(|a| a.set(Some(at)));
        line
    }))
}

/// Standard input, read on its own thread so that every line is stamped
/// with its arrival while the session is busy with an earlier one.
pub fn stdin_lines() -> Lines {
    use std::io::BufRead;
    let (tx, rx) = std::sync::mpsc::channel();
    super::clock::Prompt::spawn(move || {
        for line in std::io::stdin().lock().lines().map_while(Result::ok) {
            if tx.send((std::time::Instant::now(), line)).is_err() {
                break;
            }
        }
    });
    timed(rx)
}

/// SIU on stdin.
pub fn run(opts: &Options, out: Sink) -> Result<()> {
    serve(stdin_lines(), opts, out)
}

/// What piped input without a mode is, by its first line.
pub fn sniff(first: &str) -> &'static str {
    let words: Vec<&str> = first.split_whitespace().collect();
    if first.trim_start().starts_with('{') {
        "json"
    } else if words.len() >= 4 && super::bot::time(words[1]).is_some() && words[2].bytes().all(|b| b.is_ascii_digit()) {
        "bot"
    } else if matches!(words.first().copied(), Some("siu" | "isready" | "setoption" | "position" | "go" | "siunewgame" | "quit")) {
        "siu"
    } else {
        "repl"
    }
}

/// Piped input without a mode: the first line decides the mode, and only
/// then is the CPU fallback allowed (it is in every mode, the bot's too).
pub fn run_sniffed(mut lines: Lines, opts: &Options, out: Sink) -> Result<()> {
    let Some(first) = lines.next() else { return Ok(()) };
    let mode = sniff(&first);
    let rest: Lines = Box::new(std::iter::once(first).chain(lines));
    super::allow_fallback(mode);
    match mode {
        "json" => super::json::serve(rest, opts, out),
        "bot" => super::bot::serve(rest, opts, out),
        "siu" => serve(rest, opts, out),
        _ => super::repl::serve(rest, opts, out, false),
    }
}

struct Session {
    engine: Engine,
    opts: Options,
    out: Sink,
    /// The last search's summaries (with the position and the word lists
    /// it searched with), or its read, for `result` queries until the next
    /// `position`, `go` or `siunewgame`. The word lists are the search's own,
    /// so a later `DataPath` or `Lexicon` change leaves every query
    /// answering from the same search.
    kept: KeptSlot,
}

/// What a finished search leaves for `result` queries.
#[derive(Clone)]
enum Kept {
    /// With the move that led.
    Sim(std::sync::Arc<Summary>, crab_core::movegen::Action, super::position::Position, std::sync::Arc<super::Data>, Option<std::sync::Arc<Inferred>>),
    Read(std::sync::Arc<Read>),
    Peg(std::sync::Arc<super::peg::Peg>, super::position::Position, std::sync::Arc<super::Data>),
}

type KeptSlot = std::sync::Arc<std::sync::Mutex<Option<Kept>>>;

fn identify(out: &Sink, opts: &Options) {
    emit(out, &format!(
        "id name Crab {ver}\nid author Crab authors\nid protocol siu 0.3\ncapability gen sim infer endgame peg auto stream stop seed top\n\
results heatmap scores lanes followups tiles leave leaves leavetiles outcomes pegtiles\n\
option name Threads type spin default {threads} min 1 max 256\n\
option name DataPath type string default <empty>\n\
option name EndgameHash type spin default 80 min 1 max 65536\n\
option name Lexicon type string default {lex}\n\
option name LetterDistribution type string default english\n\
option name FullRacks type check default true\n\
option name X-Crab-RackModel type string default {rack}\n\
option name X-Crab-Engine type combo default {engine} var best var crab-deep-v2 var crab-deep-hybrid\n\
option name X-Crab-Info type combo default {info} var quiet var progress var full\n\
option name X-Crab-Interval type spin default {interval} min 0 max 60000\n\
option name X-Crab-Opp-Kept type string default <empty>\n\
option name X-Crab-Opp-Drawn type string default <empty>\n\
option name X-Crab-Opp-Known type string default <empty>\n\
siuok",
        ver = super::VERSION,
        threads = opts.threads,
        lex = opts.lexicon,
        rack = opts.rack_model,
        engine = opts.player,
        info = opts.info.name(),
        interval = opts.interval,
    ));
}

/// The code an error line carries: its own when it starts with one,
/// `x-crab-internal` otherwise.
pub fn coded(text: &str) -> String {
    let first = text.split_whitespace().next().unwrap_or("");
    if CODES.contains(&first) || first.starts_with("x-crab-") {
        text.to_string()
    } else if first == "usage" {
        format!("bad-option{}", &text["usage".len()..])
    } else {
        format!("x-crab-internal {text}")
    }
}

/// `info string error <code> <detail>`, on one line.
fn fail(out: &Sink, e: &anyhow::Error) {
    let text = format!("{e:#}").replace(['\r', '\n'], "; ");
    emit(out, &format!("info string error {}", coded(&text)));
}

pub fn serve(lines: Lines, opts: &Options, out: Sink) -> Result<()> {
    let opts = Options { data: opts.data.clone(), lexicon: opts.lexicon.clone(), threads: opts.threads, rack_model: opts.rack_model, player: opts.player.clone(), named: opts.named, interval: opts.interval, info: opts.info, rest: Vec::new() };
    // Nothing is loaded before a position or `Lexicon` names what to load.
    let mut s = Session { engine: Engine::new(&opts), opts, out: out.clone(), kept: KeptSlot::default() };
    let _prompt = super::clock::Prompt::raise();
    // What a fetch says, for a front end that shows only stdout.
    let told = out.clone();
    crab_arena::lexica::also_tell(Some(Box::new(move |text| emit(&told, &format!("info string x-crab-lexica {}", text.replace(['\r', '\n'], " "))))));
    for line in lines {
        let line = line.trim().to_string();
        let Some(cmd) = line.split_whitespace().next() else { continue };
        let rest = line[cmd.len()..].trim().to_string();
        match cmd {
            "quit" => {
                s.engine.stop();
                return Ok(());
            }
            "stop" => {
                s.engine.stop();
                continue;
            }
            "isready" => {
                // Idle: build the player now, as UCI engines load here, and
                // wait for RackNet V2 when the rack model uses it.
                if !s.engine.busy() {
                    if let Some(e) = s.engine.warm() {
                        fail(&out, &e);
                    }
                    s.engine.resolve_racknet();
                }
                emit(&out, "readyok");
                continue;
            }
            _ => {}
        }
        if s.engine.busy() {
            emit(&out, "info string error busy");
            continue;
        }
        // A fault in one command is an error line, never the end of the
        // session.
        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| match cmd {
            "siu" => {
                identify(&out, &s.opts);
                // After the handshake, in the background: RackNet V2 when
                // the rack model uses it.
                s.engine.start_racknet();
                s.engine.start_engine();
                Ok(())
            }
            "setoption" => set_option(&mut s, &rest),
            "siunewgame" => {
                forget(&s);
                Ok(())
            }
            "position" => {
                forget(&s);
                position(&mut s, &rest)
            }
            "go" => {
                forget(&s);
                go(&mut s, &rest)
            }
            "result" => {
                let text = result(&s, &rest).unwrap_or_else(|e| {
                    format!("info string error {}", coded(&format!("{e:#}").replace(['\r', '\n'], "; ")))
                });
                emit(&out, &format!("{text}\nresultok"));
                Ok(())
            }
            "x-crab-gen" => debug_gen(&mut s),
            "x-crab-cgp" => s.engine.position().map(|p| emit(&out, &p.cgp())),
            _ => Err(anyhow!("unknown-command {cmd}")),
        }))
        .unwrap_or_else(|p| Err(anyhow!("x-crab-internal {}", super::panic_text(&*p))));
        if let Err(e) = result {
            fail(&out, &e);
        }
    }
    // At the end of input a limited search finishes; an endless one stops.
    // (`quit` stops at once.)
    s.engine.finish();
    Ok(())
}

fn truthy(value: &str) -> Option<bool> {
    match value.to_ascii_lowercase().as_str() {
        "true" | "1" | "on" | "yes" => Some(true),
        "false" | "0" | "off" | "no" => Some(false),
        _ => None,
    }
}

fn set_option(s: &mut Session, args: &str) -> Result<()> {
    let words: Vec<&str> = args.split_whitespace().collect();
    ensure!(words.first().is_some_and(|w| w.eq_ignore_ascii_case("name")), "bad-option expected name");
    let at = words.iter().position(|w| w.eq_ignore_ascii_case("value")).unwrap_or(words.len());
    let shown: String = words[1..at].concat();
    let name = shown.to_ascii_lowercase();
    let value = words.get(at + 1..).map(|v| v.join(" ")).unwrap_or_default();
    let value = if value == "<empty>" { String::new() } else { value };
    let ignored = |s: &Session| emit(&s.out, &format!("info string ignored option {name}"));
    match name.as_str() {
        "threads" => {
            let n: usize = value.parse().map_err(|_| anyhow!("bad-option threads {value}"))?;
            ensure!((1..=256).contains(&n), "bad-option threads {value}");
            s.opts.threads = n;
            s.engine.threads = n;
        }
        "datapath" => {
            s.opts.data = (!value.is_empty()).then_some(value);
            // New data, players and position; the stopped searches stay
            // registered, so the next turn still waits for them.
            let lexicon = s.engine.lexicon.clone();
            let (orphans, builder) = (s.engine.orphans.clone(), s.engine.builder.clone());
            s.engine = Engine::new(&Options { lexicon, ..s.opts.clone() });
            s.engine.orphans = orphans;
            // One builder for the session, so builds stay one at a time.
            s.engine.builder = builder;
        }
        // Loaded at once (siu.md): word lists that cannot be found are an
        // error now, not at the first position.
        "lexicon" => {
            if !value.is_empty() {
                let lexicon = value.to_ascii_uppercase();
                ensure!(lexicon.chars().all(|c| c.is_ascii_alphanumeric() || c == '_' || c == '-'), "bad-option lexicon {value}");
                s.engine.use_lexicon(&lexicon)?;
                s.opts.lexicon = lexicon;
            }
        }
        "letterdistribution" => ensure!(value.is_empty() || value.eq_ignore_ascii_case("english"), "bad-option letterdistribution {value}: english only"),
        // Crab's model already: the opponent holds a full rack of unknown
        // tiles and the bag is the rest.
        "fullracks" => match truthy(&value) {
            Some(true) => {}
            Some(false) => ignored(s),
            None => bail!("bad-option fullracks {value}"),
        },
        "x-crab-rackmodel" => {
            s.opts.rack_model = super::select_rack_model(super::rack_model(&value)?);
            s.engine.rack_model = s.opts.rack_model;
        }
        "x-crab-info" => s.opts.info = Info::parse(&value).ok_or_else(|| anyhow!("bad-option x-crab-info {value}"))?,
        // `x-crab-live`: 0.2.5's, which showed all.
        "x-crab-interval" | "x-crab-live" => {
            let ms: u64 = value.parse().map_err(|_| anyhow!("bad-option {} {value}", name.to_ascii_lowercase()))?;
            s.opts.interval = if ms == 0 { 0 } else { ms.clamp(50, 60_000) };
            if name.eq_ignore_ascii_case("x-crab-live") {
                s.opts.info = Info::Full;
            }
        }
        // Tiles of the opponent's rack, for the current position only: a
        // new `position` clears them.
        "x-crab-opp-kept" | "x-crab-opp-drawn" | "x-crab-opp-known" => {
            let which = &name["x-crab-opp-".len()..];
            s.engine.set_pin(which, &value)?;
        }
        "x-crab-engine" => {
            s.opts.player = match value.to_ascii_lowercase().as_str() {
                super::BEST => super::BEST.into(),
                "crab-deep-v2" | "v2" | "cpu" => super::CHAMPION.into(),
                "crab-deep-hybrid" | "hybrid" | "gpu" => super::HYBRID.into(),
                _ => bail!("bad-option x-crab-engine {value}"),
            };
            s.engine.player = s.opts.player.clone();
            s.engine.start_load();
        }
        // Options Macondo's own engine declares and its front ends set at the
        // handshake (shell, GUI, bot, web): taken, with a note when a value
        // would change something Crab does not do.
        "endgamehash" | "kwgpathprefix" | "wordmaps" | "racktables" | "wordmapmaxmb" | "wordmapbudgetmb" | "preendgametable" | "leaves" | "model"
        | "modelversion" | "tritonurl" | "tritoncompression" | "onnxruntimelib" | "onnxthreads" | "zobristfile" | "colour"
        | "winpcttable" | "challengerule" | "variant" => {
            if !value.is_empty() && !(name == "variant" && value.eq_ignore_ascii_case("classic")) {
                ignored(s);
            }
        }
        _ => bail!("bad-option {shown}"),
    }
    Ok(())
}

/// `position cgp <cgp> [moves <move> ... [rack.<tiles>]]`. The position and
/// its lexicon's data change together, only when every part is good.
fn position(s: &mut Session, args: &str) -> Result<()> {
    let body = args.strip_prefix("cgp ").ok_or_else(|| anyhow!("bad-position expected position cgp <cgp>"))?;
    // `earlier <cgp>` is Macondo's two-turn inference extension: the
    // position before the opponent's last move. Accepted and ignored.
    let body = body.split(" earlier ").next().unwrap_or(body);
    let (cgp, moves) = match body.split_once(" moves ") {
        Some((c, m)) => (c, m.split_whitespace().collect::<Vec<_>>()),
        None => (body, Vec::new()),
    };
    let out = s.out.clone();
    let e = &mut s.engine;
    let (data, mut pos) = e.parse_cgp(cgp).map_err(|err| {
        let t = format!("{err:#}");
        let code = t.split_whitespace().next().unwrap_or("");
        if code.starts_with("x-crab-") || CODES.contains(&code) { err } else { anyhow!("bad-position {t}") }
    })?;
    for (i, m) in moves.iter().enumerate() {
        ensure!(!m.starts_with("rack.") || i + 1 == moves.len(), "bad-move {m}: rack. comes last");
        pos = pos.apply_siu(m, &data.kwg)?;
    }
    pos.check()?;
    for what in &pos.ignored {
        emit(&out, &format!("info string ignored {what}"));
    }
    e.commit(data, pos);
    // Build the player in the background, so the reader stays free: a `go`
    // sent at once waits for it only up to its own deadline, and `isready`
    // waits for it in full.
    e.start_load();
    Ok(())
}

/// `x-crab-gen`: every move, best first by static equity.
fn debug_gen(s: &mut Session) -> Result<()> {
    let out = s.out.clone();
    let e = &mut s.engine;
    let pos = e.position()?.clone();
    let data = e.data()?;
    let rows = pos.listing(&data.kwg, &data.klv, usize::MAX >> 1)?;
    let mut text = String::new();
    for c in &rows {
        text += &format!("move {} score {} eq {:.3}\n", siu_move(c.action, &pos.board), c.score, c.prior);
    }
    text += &format!("x-crab-genok count {}", rows.len());
    emit(&out, &text);
    Ok(())
}

/// The one-sided normal quantile for a `stopcondition` percentage.
pub fn quantile(pct: f64) -> f64 {
    // Acklam's rational approximation of the inverse normal.
    let p = (pct / 100.).clamp(0.5, 0.999_999);
    let q = (-2. * (1. - p).ln()).sqrt();
    let (c, d) = ([-7.784894002430293e-03, -3.223964580411365e-01, -2.400758277161838, -2.549732539343734, 4.374664141464968, 2.938163982698783],
                  [7.784695709041462e-03, 3.224671290700398e-01, 2.445134137142996, 3.754408661907416]);
    if p > 0.97575 {
        -(((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.)
    } else {
        let q = p - 0.5;
        let r = q * q;
        let (a, b) = ([-3.969683028665376e+01, 2.209460984245205e+02, -2.759285104469687e+02, 1.383577518672690e+02, -3.066479806614716e+01, 2.506628277459239],
                      [-5.447609879822406e+01, 1.615858368580409e+02, -1.556989798598866e+02, 6.680131188771972e+01, -1.328068155288572e+01]);
        (((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5]) * q / (((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1.)
    }
}

fn is_param(t: &str) -> bool {
    matches!(t, "depth" | "iterations" | "candidates" | "top" | "movetime" | "stopcondition" | "seed" | "threads"
        | "firstwin" | "useinference" | "only" | "also" | "x-crab-info" | "x-crab-interval" | "cap" | "x-crab-live" | "x-crab-time" | "x-crab-inc" | "x-crab-basetime")
        || macondo_param(t).is_some()
}

/// Go parameters of Macondo's own engine (macondo-zig, zigcore/src/siu),
/// which Macondo 1.0's shell, GUI and bots send to any engine, by how many
/// values follow them. Crab takes them and says it ignores them.
fn macondo_param(t: &str) -> Option<usize> {
    match t {
        "bestcap" | "cycle" | "inferbudget" | "infertime" | "infertau" | "infertaucap" | "inferiterations" | "carry" | "carrybag" | "leaves" | "leafbag" | "leafplies"
        | "leafmargin" | "leafenum" | "leafenumplies" | "leafenumclose" | "leafnodes" | "summaries" | "log" | "stable"
        | "commonwords" | "twos" | "trace" | "softmax" | "wordcost" | "longcost" | "findslope" | "cutoff" => Some(1),
        "lastread" | "winout" | "noforcedpass" | "noprecisepure" | "nosureout" | "alldepths" | "id" | "noheur" | "nolists"
        | "magpieorder" | "goorder" | "nofirstreply" | "nosibling" | "nolazyorder" | "nocap" | "abdada" | "pvsplit"
        | "gooutreply" | "nopruned" | "noaspiration" | "nooutreply" | "nokeepone" | "noshortcuts" | "checklists" => Some(0),
        _ => None,
    }
}

fn is_move(t: &str) -> bool {
    !is_param(t) && (t == "pass" || t.contains('.'))
}

/// The static equity of a legal move.
fn static_equity(data: &super::Data, view: &crab_core::player::View, action: crab_core::movegen::Action, score: i32) -> f32 {
    let settings = crab_core::player::analysis::Settings { moves: vec![(action, score)], ..Default::default() };
    crab_core::player::analysis::field(&data.kwg, &data.klv, view, &settings)[0].prior
}

/// The time a `go auto` takes, in ms, when none is stated.
const TURN_MS: u64 = 10_000;
/// SIU's "about once a second": the time between progress reports, in ms.
pub(super) const INTERVAL_MS: u64 = 1000;

/// What a game turn reports while it runs.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Info {
    /// Nothing but its answer.
    Quiet,
    /// The progress line.
    Progress,
    /// Also its best moves, the opponent's likeliest leaves and, at its end,
    /// the searches that took part.
    Full,
}

impl Info {
    fn parse(text: &str) -> Option<Self> {
        [Self::Quiet, Self::Progress, Self::Full].into_iter().find(|i| text.eq_ignore_ascii_case(i.name()))
    }

    fn name(self) -> &'static str {
        match self {
            Self::Quiet => "quiet",
            Self::Progress => "progress",
            Self::Full => "full",
        }
    }
}

/// The moves and the leaves of a full report, if `top` does not say.
const SHOWN: usize = 5;

fn go(s: &mut Session, args: &str) -> Result<()> {
    // A turn's clock runs from the line's arrival.
    let arrived = arrived();
    let words: Vec<&str> = args.split_whitespace().collect();
    let modes = ["gen", "sim", "infer", "endgame", "peg", "auto"];
    let (mode, params) = match words.first() {
        Some(m) if modes.contains(m) => (*m, &words[1..]),
        Some(m) if m.chars().all(|c| c.is_ascii_lowercase()) && !is_param(m) => bail!("unsupported-mode {m}"),
        _ => ("auto", &words[..]),
    };
    if mode == "infer" {
        return go_infer(s, params, arrived);
    }
    if mode == "peg" {
        return go_peg(s, params, arrived);
    }
    // SIU's progress comes about once a second; Macondo's desktop app expects
    // a sim's first report after one (gui TestSim).
    let mut req = Request { multipv: usize::MAX, strict: true, start: arrived, interval_ms: INTERVAL_MS, summaries: Summaries::Final, ..Request::default() };
    let mut top = None;
    let mut depth = None;
    let mut cap = None;
    let mut interval = None;
    let mut info = None;
    let mut clock = super::clock::Stated::default();
    let mut notes: Vec<String> = Vec::new();
    let mut i = 0;
    let num = |i: usize| -> Result<u64> {
        params.get(i + 1).and_then(|v| v.parse::<u64>().ok()).ok_or_else(|| anyhow!("bad-go {}", params[i]))
    };
    while i < params.len() {
        match params[i] {
            // The player's own turn, and what else `auto` may run, can be
            // given a game clock (siu.md, Clocks).
            name @ ("movetime" | "x-crab-time" | "x-crab-inc" | "x-crab-basetime") => {
                ensure!(mode == "auto" || name == "movetime", "bad-go {name}: a game clock goes with go auto");
                let value = params.get(i + 1).copied().unwrap_or("");
                clock.set(name.trim_start_matches("x-crab-"), value).ok_or_else(|| anyhow!("bad-go {name} {value}"))?;
                i += 2;
            }
            "iterations" => { req.worlds = Some(num(i)?.max(1)); i += 2; }
            "candidates" => {
                let n = num(i)?;
                if !(1..=64).contains(&n) {
                    notes.push("info string ignored candidates".into());
                }
                req.width = Some(n.clamp(1, 64) as usize);
                i += 2;
            }
            "top" => { top = Some(num(i)?.max(1) as usize); i += 2; }
            "seed" => { req.seed = num(i)?; i += 2; }
            "threads" => {
                let n = num(i)?;
                if !(1..=256).contains(&n) {
                    notes.push("info string ignored threads".into());
                }
                req.threads = Some(n.clamp(1, 256) as usize);
                i += 2;
            }
            "depth" => {
                let n = num(i)?;
                ensure!(n >= 1, "bad-go depth {n}");
                depth = Some(n as usize);
                i += 2;
            }
            "stopcondition" => {
                let pct: f64 = params.get(i + 1).and_then(|v| v.parse().ok()).ok_or_else(|| anyhow!("bad-go stopcondition"))?;
                ensure!((50.0..100.0).contains(&pct), "bad-go stopcondition {pct}");
                req.threshold_z = Some(quantile(pct));
                i += 2;
            }
            "useinference" => {
                if !matches!(s.opts.rack_model, super::RackBelief::BayesianSnis(_)) {
                    req.rack_model = Some(super::RackBelief::BayesianSnis(3.0));
                }
                i += 1;
            }
            "firstwin" => { notes.push("info string ignored firstwin".into()); i += 1; }
            "only" | "also" => {
                let also = params[i] == "also";
                let name = params[i];
                i += 1;
                let from = i;
                while i < params.len() && is_move(params[i]) {
                    if also { req.also.push(params[i].to_string()) } else { req.moves.push(params[i].to_string()) }
                    i += 1;
                }
                ensure!(i > from, "bad-go {name}: no moves");
            }
            // Crab's own: the time between progress lines.
            "x-crab-interval" => { interval = Some(num(i)?); i += 2; }
            // 0.2.5's.
            "x-crab-live" => { (interval, info) = (Some(num(i)?), Some(Info::Full)); i += 2; }
            "x-crab-info" => {
                let level = params.get(i + 1).copied().unwrap_or("");
                info = Some(Info::parse(level).ok_or_else(|| anyhow!("bad-go x-crab-info {level}"))?);
                i += 2;
            }
            // Macondo's rollout cap is an iteration limit when `iterations`
            // is not given, wherever either stands.
            "cap" => { cap = Some(num(i)?.max(1)); i += 2; }
            p if macondo_param(p).is_some() => {
                let arity = macondo_param(p).unwrap();
                ensure!(i + arity < params.len(), "bad-go {p}");
                notes.push(format!("info string ignored {p}"));
                i += 1 + arity;
            }
            other => bail!("bad-go {other}"),
        }
    }
    if let Some(name) = clock.orphan() {
        bail!("bad-go x-crab-{name} needs x-crab-time");
    }
    let out = s.out.clone();
    let e = &mut s.engine;
    let pos = e.position()?.clone();
    let data = e.data()?;
    // A listing reads the known tiles; every search needs the whole rack.
    let view = if mode == "gen" { pos.listing_view()? } else { pos.view()? };
    let bag = pos.bag()?;
    if bag == 0 {
        // An endgame solves every legal move and has no rollouts: a rollout
        // cap and a field width mean nothing there.
        if cap.is_some() {
            notes.push("info string ignored cap".into());
        }
        if req.width.take().is_some() {
            notes.push("info string ignored candidates".into());
        }
    } else if req.worlds.is_none() {
        req.worlds = cap;
    }
    // Moves given must be legal. The search runs each once; `also` moves
    // are reported whether or not `only` named them too.
    let mut only: Vec<(crab_core::movegen::Action, i32)> = Vec::new();
    for m in &req.moves {
        let found = pos.find_siu(m, &data.kwg)?;
        if !only.iter().any(|&(a, _)| a == found.0) {
            only.push(found);
        }
    }
    let mut also: Vec<(crab_core::movegen::Action, i32)> = Vec::new();
    for m in &req.also {
        let found = pos.find_siu(m, &data.kwg)?;
        if !also.iter().any(|&(a, _)| a == found.0) {
            also.push(found);
        }
    }
    let model = req.rack_model.unwrap_or(e.rack_model);
    let known = super::knows_opponent_tiles(&pos);
    let restricted = !only.is_empty() || !also.is_empty();
    // A game turn takes only time. An iteration or threshold limit, with or
    // without movetime, is an analysis, which honours every limit given.
    let turn = mode == "auto" && !restricted && req.worlds.is_none() && req.threshold_z.is_none();
    // An analysis always reports. An interval of 0 keeps a game turn quiet,
    // unless this `go` says what to report and only the session's is 0.
    let level = match (interval, info) {
        (Some(0), _) => Info::Quiet,
        (_, Some(level)) => level,
        (None, None) if s.opts.interval == 0 => Info::Quiet,
        _ => s.opts.info,
    };
    let interval = interval.unwrap_or(s.opts.interval);
    req.interval_ms = if interval == 0 { INTERVAL_MS } else { interval.clamp(50, 60_000) };
    if turn && level == Info::Quiet && top.is_some() {
        notes.push("info string ignored top".into());
    }
    if !turn && info.is_some() {
        notes.push("info string ignored x-crab-info".into());
    }
    // An analysis on a game clock may take what a turn would.
    req.movetime = match clock.time {
        Some(_) => Some(clock.allot(arrived, TURN_MS, &view).search.target.saturating_duration_since(arrived).as_millis() as u64),
        None => clock.movetime,
    };
    ensure!(
        bag > 0 || (req.worlds.is_none() && req.threshold_z.is_none()),
        "bad-go iterations and stopcondition need tiles in the bag: an endgame ends on its time, its level or its proof"
    );
    match (mode, depth) {
        (_, None) => {}
        ("sim" | "auto", Some(d)) if !turn && bag > 0 => req.depth = Some(d),
        _ => notes.push("info string ignored depth".into()),
    }
    // The hybrid analyses bags 8 and up; a time too short for the net goes to
    // the classical analyser.
    let hybrid_set = e.player == super::HYBRID;
    let analyser = if mode == "gen" || turn { None } else { Some(e.analyser(&req)?) };
    if hybrid_set && bag >= 8 && mode != "gen" && (if turn { known } else { req.classical_only() }) {
        notes.push("info string ignored X-Crab-Engine".into());
    }
    // It looks as far ahead as it needs, whatever `depth` says.
    if let Some(d) = req.depth && analyser.as_ref().is_some_and(|a| a.as_ref().is_none_or(super::runs_hybrid)) {
        notes.push(format!("info string ignored depth\ninfo string x-crab-depth the GPU engine looks as far ahead as it needs: depth {d} is how far the figures for each ply go"));
    }
    // A game turn names its player when the turn ends, since the player may
    // still be loading when the turn starts; an analysis names it now.
    let leaves = data.klv_path.file_name().map(|f| f.to_string_lossy().to_string()).unwrap_or_default();
    let lexicon = data.lexicon.clone();
    let provenance_of = move |player: &(String, String), dealt: super::RackBelief| format!(
        "info string provenance engine=Crab/{} leaves={leaves} winpct=crab-nwl23-logistic lexicon={lexicon} x-crab-rackmodel={dealt} x-crab-player={}{}",
        super::VERSION, player.0, player.1,
    );
    // While the hybrid's player is still building, the classical analyser
    // searches: it is named first, and the hybrid at the end if it answers.
    let analysed = analysis_name(analyser.flatten().unwrap_or_else(|| (super::ANALYSER.into(), String::new())));
    let used = super::rack_model_used(&pos, model);
    let provenance = provenance_of(&analysed, used);
    // A turn says it at its end, from its trace.
    if !turn && mode != "gen" && super::last_move_missing(&pos, model) {
        notes.push(format!("info string {}", super::no_last_move_notice()));
    }
    if known && (turn || mode != "gen") {
        notes.push("info string x-crab-known-opponent-tiles conditioned: every world deals them to the opponent".into());
        if let Some(summary) = pos.opponent_summary() {
            notes.push(format!("info string x-crab-opp-rack {summary}"));
        }
    }
    let head = |extra: Option<String>| std::iter::once(provenance.clone()).chain(extra).chain(notes.iter().cloned()).collect::<Vec<_>>().join("\n");
    let head_without_provenance = |extra: Option<String>| extra.into_iter().chain(notes.iter().cloned()).collect::<Vec<_>>().join("\n");
    match mode {
        "gen" => {
            // The top `top` (1 when not given) of the static list, or of the
            // `only` moves, then any `also` moves not among them.
            let n = top.unwrap_or(1);
            let mut rows: Vec<(crab_core::movegen::Action, i32, f32)> = if only.is_empty() {
                pos.listing(&data.kwg, &data.klv, n)?
                    .into_iter().map(|c| (c.action, c.score, c.prior)).collect()
            } else {
                let mut r: Vec<_> = only.iter().map(|&(a, sc)| (a, sc, static_equity(&data, &view, a, sc))).collect();
                r.sort_by(|x, y| y.2.total_cmp(&x.2));
                r.truncate(n);
                r
            };
            for &(a, sc) in &also {
                if !rows.iter().any(|r| r.0 == a) {
                    rows.push((a, sc, static_equity(&data, &view, a, sc)));
                }
            }
            let mut text = head(None) + "\n";
            for &(a, sc, eq) in &rows {
                let mut leave = pos.racks()[0];
                for (k, u) in leave.iter_mut().zip(a.consumed()) { *k -= u; }
                text += &format!("info gen move {} score {sc} eq {eq:.3} leave {}\n", siu_move(a, &pos.board), leave_text(&leave));
            }
            text += &format!("bestmove {}", rows.first().map_or("pass".into(), |r| siu_move(r.0, &pos.board)));
            emit(&out, &text);
            Ok(())
        }
        "auto" if turn => {
            // The engine's own turn, as in a game.
            let phase = if bag == 0 { "endgame" } else { "sim" };
            let board = pos.board;
            // The mode line goes out once the turn has started (a refused
            // turn is one error line and no bestmove), and before its end.
            let gate = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
            let (sink, opened) = (out.clone(), gate.clone());
            let turn = super::TurnRequest { time: clock, default_ms: TURN_MS, arrived, seed: req.seed, threads: req.threads, rack_model: Some(model), conditional: true };
            // Who searches is said before the first result, and again only if
            // another gives the answer.
            let said = std::sync::Arc::new(std::sync::Mutex::new(String::new()));
            let who = move |line: String| {
                let mut said = said.lock().unwrap_or_else(|p| p.into_inner());
                if *said == line { String::new() } else { said.clone_from(&line); line + "\n" }
            };
            let (every, moves, leaves) = (std::time::Duration::from_millis(req.interval_ms), top.unwrap_or(if level == Info::Full { SHOWN } else { 0 }), if level == Info::Full { top.unwrap_or(SHOWN) } else { 0 });
            let viewer = (level != Info::Quiet).then(|| {
                let (sink, pos, opened, who, provenance_of) = (out.clone(), pos.clone(), gate.clone(), who.clone(), provenance_of.clone());
                let show = move |t: super::LiveTurn| {
                    while !opened.load(std::sync::atomic::Ordering::Acquire) {
                        super::clock::pause();
                    }
                    let text = turn_text(&t, &pos, moves, leaves, level == Info::Full);
                    if !text.is_empty() {
                        emit(&sink, &(who(provenance_of(&t.player, t.rack_model)) + &text));
                    }
                };
                (every, Box::new(show) as super::Viewer)
            });
            e.start_live_turn(turn, viewer, move |played| {
                while !opened.load(std::sync::atomic::Ordering::Acquire) {
                    super::clock::pause();
                }
                let out = sink;
                let mut text = who(provenance_of(&played.player, played.rack_model));
                if let Some(err) = played.error {
                    text += &format!("info string error x-crab-turn-failed {}\n", format!("{err:#}").replace(['\r', '\n'], "; "));
                }
                for notice in super::turn_notices(&played.trace) {
                    text += &format!("info string {notice}\n");
                }
                text += &format!(
                    "info string trace {}\ninfo x-crab-turn score {} {}\nbestmove {}",
                    played.trace, played.score, played.clock.keys(), siu_move(played.action, &board)
                );
                emit(&out, &text);
            })?;
            emit(&out, &head_without_provenance(Some(format!("info string mode {phase}"))));
            gate.store(true, std::sync::atomic::Ordering::Release);
            Ok(())
        }
        _ => {
            if mode == "endgame" {
                ensure!(bag == 0, "bad-position endgame needs an empty bag");
                top = top.or(Some(1));
            }
            if mode == "sim" {
                ensure!(bag > 0, "bad-position the bag is empty: use go endgame");
            }
            let phase = if bag == 0 { "endgame" } else { "sim" };
            let show = top.unwrap_or(usize::MAX);
            req.multipv = show.min(64);
            let also_actions: Vec<_> = also.iter().map(|x| x.0).collect();
            let threads = req.threads.unwrap_or(e.threads);
            // Refused limits and moves are one error line, before any output.
            let mode_line = (mode == "auto").then(|| format!("info string mode {phase}"));
            let head = head(mode_line);
            let started = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
            let (sink, gate) = (out.clone(), started.clone());
            let kept = s.kept.clone();
            let searched = data.clone();
            // A root that dealt from the fallback while RackNet V2
            // resolved: said on every report from then on.
            let base = crab_core::belief::multiset::resolving_fallbacks();
            let notice = move || super::racknet_resolved_late(base).then(|| format!("info string {}\n", super::racknet_resolving_notice()));
            // The proposal this sim's worlds are dealt from, for a later
            // read of them: the lexicon's choice now, unless V2 is still
            // resolving and arrives before the sim's root is dealt.
            // Never a wait: V2 starts resolving first (the sim would start
            // it anyway), and a uniform sim reads nothing.
            let read_of = (model, req.seed, req.threads.unwrap_or(e.threads));
            let infers = !matches!(model, crab_core::belief::RackBelief::Uniform);
            if infers {
                crab_core::belief::multiset::resolve_in_background();
            }
            let choice = if infers {
                crab_core::belief::multiset::choose_model(&data.kwg.sha256(), &data.klv.sha256())
            } else {
                crab_core::belief::multiset::Choice::Uniform
            };
            let pending_v2 = infers && crab_core::belief::multiset::resolving() && choice != crab_core::belief::multiset::Choice::V2;
            e.analyse(req, move |r, pos, who| {
                // The head is written by the reader as soon as the search
                // starts; a report never comes before it.
                while !gate.load(std::sync::atomic::Ordering::Acquire) {
                    super::clock::pause();
                }
                let pick = |l: &crab_core::player::analysis::Line, rank: usize| rank < show || also_actions.contains(&l.action);
                let Some(stop) = r.stop else {
                    let report = format::siu(r, pos, &pick);
                    match notice() {
                        Some(n) => emit(&sink, &format!("{}\n{}", report.trim_end_matches('\n'), n.trim_end())),
                        None => emit(&sink, &report),
                    }
                    return;
                };
                // Kept before bestmove goes out, so a `result` right after
                // it reads this search.
                if let Some(summary) = &r.summary {
                    // V2 was resolving at the start: the fallback if the sim
                    // said it dealt from it, else V2, which came in time.
                    let proposal = if pending_v2 && !super::racknet_resolved_late(base) {
                        (crab_core::belief::multiset::choose_model(&searched.kwg.sha256(), &searched.klv.sha256()), false)
                    } else {
                        (choice, pending_v2)
                    };
                    let inferred = Inferred::of(read_of.0, read_of.1, read_of.2, proposal).map(std::sync::Arc::new);
                    *kept.lock().unwrap_or_else(|p| p.into_inner()) = Some(Kept::Sim(summary.clone(), r.lines[0].action, pos.clone(), searched.clone(), inferred));
                }
                let mut text = String::new();
                // Another than the head says: the hybrid's player came in the
                // meantime, or a failed GPU has left it to crab-deep-v2.
                let by = analysis_name(who.clone());
                if by != analysed {
                    text += &(provenance_of(&by, used) + "\n");
                }
                if stop == "error" {
                    text += "info string error x-crab-internal the search failed: the best static move\n";
                }
                if r.phase == Phase::Endgame {
                    text += &format::siu_endgame_final(r, pos, &pick);
                } else {
                    let ms = r.elapsed.as_millis();
                    text += &format!(
                        "info sim status {} iters {} rollouts {} time {ms} threads {threads} x-crab-level {}\n",
                        match stop { "worlds" => "iterations", s => s }, r.lines[0].worlds, r.work, r.level
                    );
                    for (rank, l) in r.lines.iter().enumerate() {
                        if pick(l, rank) {
                            text += &format::sim_line(l, r, pos);
                        }
                    }
                }
                if super::gpu_failure_untold() {
                    text += &format!("info string {}\n", super::gpu_failed_notice());
                }
                if let Some(mark) = super::load_untold(who) {
                    text += &format!("info string {}\n", super::load_notice(mark));
                }
                // Last before bestmove, where a client reading the answer finds it.
                text += &notice().unwrap_or_default();
                text += &format!("bestmove {}", siu_move(r.lines[0].action, &pos.board));
                emit(&sink, &text);
            })?;
            emit(&out, &head);
            started.store(true, std::sync::atomic::Ordering::Release);
            Ok(())
        }
    }
}

fn forget(s: &Session) {
    *s.kept.lock().unwrap_or_else(|p| p.into_inner()) = None;
}

/// `result <kind> [<args>]`: the answer lines, without `resultok`.
fn result(s: &Session, args: &str) -> Result<String> {
    use crab_core::player::plystats::SUMMARY_PLIES;
    let words: Vec<&str> = args.split_whitespace().collect();
    let kind = words.first().copied().unwrap_or("");
    let kept = s.kept.lock().unwrap_or_else(|p| p.into_inner()).clone();
    if matches!(kind, "leave" | "leaves" | "leavetiles") {
        let read = match kept {
            Some(Kept::Read(read)) => read,
            Some(Kept::Sim(_, _, pos, data, Some(inferred))) => inferred.read(&pos, &data)?,
            Some(Kept::Sim(..)) => bail!("no-result the last sim dealt uniformly, with no read of the last move: run go infer, or a sim with useinference"),
            Some(Kept::Peg(..)) | None => bail!("no-result no read is kept: run go infer first"),
        };
        return read_result(&read, kind, &words[1..]).map(|t| match resolving_line(&read) {
            n if n.is_empty() => t,
            n => format!("{t}\n{}", n.trim_end()),
        });
    }
    if matches!(kind, "outcomes" | "pegtiles") {
        let Some(Kept::Peg(peg, pos, data)) = kept else { bail!("no-result no pre-endgame is kept: run go peg first") };
        let m = words.get(1).ok_or_else(|| anyhow!("bad-result result {kind} <move>"))?;
        let (action, _) = pos.find_siu(m, &data.kwg)?;
        let line = peg.lines.iter().find(|l| l.action == action).ok_or_else(|| anyhow!("bad-move {m} was not a move of the last pre-endgame"))?;
        ensure!(line.cut.is_none(), "no-result {m} was cut: the search never valued it");
        let text = if kind == "outcomes" { super::peg::outcome_lines(line, &pos) } else { super::peg::pegtile_lines(line, &pos) };
        return Ok(text.trim_end().to_string());
    }
    ensure!(matches!(kind, "heatmap" | "scores" | "lanes" | "followups" | "tiles"), "unsupported-result {kind}");
    let Some(Kept::Sim(summary, leader, pos, data, _)) = kept else { bail!("no-result no sim is kept: run a sim first") };
    if kind == "tiles" {
        let Some(arm) = summary.arm(leader) else { bail!("no-result no rollouts") };
        ensure!(arm.racks > 0, "no-result no rollouts");
        let mut out = String::new();
        for (t, (&present, &count)) in arm.present.iter().zip(&arm.count).enumerate() {
            if present > 0 {
                let tile = if t == 26 { '?' } else { char::from(b'A' + t as u8) };
                out += &format!("info tiles tile {tile} present {present} count {count}\n");
            }
        }
        out += &format!("info tiles racks {}", arm.racks);
        return Ok(out);
    }
    let m = *words.get(1).ok_or_else(|| anyhow!("bad-move result {kind} needs a move and a ply"))?;
    let (action, _) = pos.find_siu(m, &data.kwg).map_err(|e| anyhow!("bad-move {m}: {e:#}"))?;
    let Some(arm) = summary.arm(action) else { bail!("bad-move {m} was not a candidate of the last sim, or came in too late to have figures") };
    let ply: usize = words
        .get(2)
        .and_then(|v| v.parse().ok())
        .filter(|&k| k >= 1)
        .ok_or_else(|| anyhow!("no-result result {kind} needs a ply, 1 or more"))?;
    ensure!(ply <= SUMMARY_PLIES, "no-result plies 1 to {SUMMARY_PLIES} are summarized");
    let t = &arm.tables[ply - 1];
    ensure!(t.total > 0, "no-result no rollout reached ply {ply}");
    let mv = siu_move(action, &pos.board);
    let head = format!("move {mv} ply {ply}");
    Ok(match kind {
        "heatmap" => {
            let counts: Vec<String> = t.heat.iter().map(u32::to_string).collect();
            format!("info heatmap {head} total {} counts {}", t.total, counts.join(" "))
        }
        "scores" => {
            let counts: Vec<String> =
                t.scores.iter().enumerate().filter(|(_, n)| **n > 0).map(|(sc, n)| format!("{sc}:{n}")).collect();
            format!("info scores {head} total {} counts {}", t.total, counts.join(" "))
        }
        "lanes" => {
            let mut lanes: Vec<(usize, &crab_core::player::plystats::Lane)> =
                t.lanes.iter().enumerate().filter(|(_, l)| l.count > 0).collect();
            lanes.sort_by(|a, b| b.1.count.cmp(&a.1.count).then(a.0.cmp(&b.0)));
            let mut out = String::new();
            for (i, l) in lanes {
                let lane = if i < 15 { (i + 1).to_string() } else { char::from(b'A' + (i - 15) as u8).to_string() };
                let best = l.best.as_ref().map_or_else(String::new, super::position::siu_ply_move);
                out += &format!(
                    "info lane {head} lane {lane} count {} meanscore {:.3} maxscore {} bingos {} best {best}\n",
                    l.count, l.total as f64 / l.count as f64, l.max, l.bingos
                );
            }
            out + &format!(
                "info lanes {head} total {} placements {} single {} scoreless {}",
                t.total, t.placements, t.single, t.scoreless
            )
        }
        _ => {
            let ranked = t.ranked_followups();
            let mut out = String::new();
            let mut shown = 0u64;
            for f in ranked.iter().take(FOLLOWUPS_SHOWN) {
                shown += f.count;
                out += &format!(
                    "info followup {head} reply {} count {} score {} bingo {}\n",
                    super::position::siu_ply_move(&f.first), f.count, f.first.score, u8::from(f.first.bingo())
                );
            }
            out + &format!("info followups {head} total {} other {}", t.total, t.total - shown)
        }
    })
}

/// Leaves a `go infer` lists when `top` is not given.
const INFER_TOP: usize = 20;

/// A probability or other small positive number: six decimals, or four
/// significant digits in exponent form below 1e-4, so no value reads as 0.
fn small(x: f64) -> String {
    if x == 0. || x >= 1e-4 { format!("{x:.6}") } else { format!("{x:.4e}") }
}

fn tiles_text(r: &crab_core::Rack) -> String {
    leave_text(r)
}

/// A read's line for one leave.
fn leave_line(read: &Read, rank: usize, l: &crab_core::belief::read::Leave) -> String {
    let mut s = format!(
        "info infer leave {} prob {} rank {rank} prior {}",
        tiles_text(&l.leave), small(l.prob), small(l.log_prior.exp())
    );
    match l.log_psi {
        Some(psi) => s += &format!(" likelihood {} measured {}", small(psi.exp()), l.draws),
        // racknet, or a move without a likelihood: the proposal's own law.
        None => s += &format!(" x-crab-proposal {} x-crab-drawn {}", small(l.log_q.exp()), l.draws),
    }
    if !read.weighted {
        s += " x-crab-unweighted 1";
    }
    s
}

fn model_text(read: &Read) -> String {
    read.model.to_string()
}

fn proposal_text(read: &Read) -> &'static str {
    match read.proposal {
        crab_core::belief::multiset::Choice::V2 => "racknet-v2",
        crab_core::belief::multiset::Choice::V1 => "racknet-v1",
        crab_core::belief::multiset::Choice::Uniform => "uniform",
    }
}

/// `go infer`'s answer: the status if cut short, the summary, the `top`
/// likeliest leaves, `bestmove none`. The deadline or `stop` (`late`) also
/// cuts the listing short, between blocks of lines, and says so.
fn read_text(read: &Read, top: usize, late: &dyn Fn() -> bool) -> String {
    let mut out = String::new();
    if let Some(why) = read.status {
        out += &format!("info infer status {}\n", if why == "stop" { "stopped" } else { why });
    }
    out += &format!(
        "info infer leaves {} kept {} x-crab-model {} x-crab-proposal {} x-crab-draws {} x-crab-scored {} x-crab-effective {:.1} x-crab-coverage {:.6}{} x-crab-coverage-exact {} x-crab-ruledout {}\n",
        read.leaves.len(), read.kept, model_text(read), proposal_text(read), read.draws, read.scored, read.ess,
        read.coverage.min(1.),
        // An estimate is a ratio of sample means and can pass 1: shown at
        // most 1, its raw value beside it.
        if read.coverage_exact { String::new() } else { format!(" x-crab-coverage-raw {:.6}", read.coverage) },
        u8::from(read.coverage_exact), read.ruled_out.len()
    );
    let shown = read.top(top);
    for (rank, &i) in shown.iter().enumerate() {
        if rank > 0 && rank % 1024 == 0 && late() {
            out += &format!(
                "info string x-crab-listing-cut {rank} of {} leaves listed: the deadline or stop came first; result leaves lists them all\n",
                shown.len()
            );
            break;
        }
        out += &leave_line(read, rank + 1, &read.leaves[i as usize]);
        out.push('\n');
    }
    out + &resolving_line(read) + "bestmove none"
}

/// The notice for a read made while RackNet V2 was still resolving, last
/// before `bestmove` (or at the end of a `result` answer), as a sim's.
fn resolving_line(read: &Read) -> String {
    if read.resolving {
        format!("info string {} RackNet V2 was still loading: this read used the fallback proposal ({}); send isready to wait for it\n",
            super::RACKNET_RESOLVING, proposal_text(read))
    } else {
        String::new()
    }
}

/// `result leave`, `leaves` and `leavetiles` after a read.
fn read_result(read: &Read, kind: &str, args: &[&str]) -> Result<String> {
    let rack = |t: &str| -> Result<crab_core::Rack> {
        if t == "-" { Ok([0; 27]) } else { super::position::parse_rack(t).map_err(|e| anyhow!("bad-tiles {t}: {e:#}")) }
    };
    match kind {
        "leave" => {
            ensure!(!args.is_empty(), "bad-tiles result leave needs a leave");
            let mut out = Vec::new();
            for t in args {
                let leave = rack(t)?;
                out.push(match read.find(&leave) {
                    Some((rank, l)) => leave_line(read, rank, l),
                    None if !read.possible(&leave) => format!("info infer leave {} excluded impossible", tiles_text(&leave)),
                    None if read.ruled_out.contains(&leave) => format!("info infer leave {} excluded ruled-out", tiles_text(&leave)),
                    None => format!("info infer leave {} excluded negligible", tiles_text(&leave)),
                });
            }
            Ok(out.join("\n"))
        }
        "leaves" => {
            let (mut contains, mut top) = ([0u8; 27], INFER_TOP);
            let mut i = 0;
            while i < args.len() {
                match (args[i], args.get(i + 1)) {
                    ("contains", Some(t)) => contains = rack(t)?,
                    ("top", Some(n)) => top = n.parse().map_err(|_| anyhow!("no-result top {n}"))?,
                    (other, _) => bail!("no-result result leaves takes contains <tiles> and top <n>, not {other}"),
                }
                i += 2;
            }
            let holds = |l: &crab_core::Rack| l.iter().zip(&contains).all(|(a, b)| a >= b);
            let matched: Vec<(usize, &crab_core::belief::read::Leave)> = read
                .ranked()
                .iter()
                .enumerate()
                .map(|(rank, &i)| (rank, &read.leaves[i as usize]))
                .filter(|(_, l)| holds(&l.leave))
                .collect();
            let mut out: Vec<String> = matched.iter().take(top).map(|(i, l)| leave_line(read, i + 1, l)).collect();
            out.push(format!("info infer matched {} prob {}", matched.len(), small(matched.iter().map(|(_, l)| l.prob).sum())));
            Ok(out.join("\n"))
        }
        _ => {
            let out: Vec<String> = read
                .tiles()
                .into_iter()
                .map(|(t, held, expected)| {
                    let tile = if t == 26 { '?' } else { char::from(b'A' + t as u8) };
                    format!("info infer leavetile {tile} prob {} expected {}", small(held), small(expected))
                })
                .collect();
            ensure!(!out.is_empty(), "no-result the read lists no leaves");
            Ok(out.join("\n"))
        }
    }
}

/// `go infer [seed <n>] [top <n>] [movetime <ms>] [threads <n>]
/// [x-crab-model racknet|bayesian[:T]] [x-crab-draws <n>]`, and the
/// parameters Macondo sends, named as ignored. A position with nothing to
/// read is refused before anything starts: one error line, no `bestmove`.
/// Parameters of Macondo's pre-endgame that Crab reads and ignores, by how
/// many values follow them (its shell and app send them).
fn peg_ignored(t: &str) -> Option<usize> {
    match t {
        "cutoff" | "id" | "endgameid" | "notiebreak" | "skiploss" | "skipdeeppass" | "firstwin" | "useinference" => Some(0),
        "nested" | "model" | "maxtilesleft" | "iterations" | "stopcondition" | "candidates" | "cap" | "x-crab-interval" => Some(1),
        _ => None,
    }
}

/// What a game turn reports while it runs, in the lines of an analysis: the
/// progress, its best `moves` and, where it weighs them, the likeliest `leaves`
/// of the opponent. At its end, with the move played as `best`, also the
/// searches that took part if `stages`. Empty before there is anything.
fn turn_text(t: &super::LiveTurn, pos: &super::position::Position, moves: usize, leaves: usize, stages: bool) -> String {
    let (live, board) = (&t.live, &pos.board);
    let ms = t.elapsed.as_millis().max(1);
    let Some(best) = t.played.map(|p| p.0).or(t.leader.map(|l| l.action)) else { return String::new() };
    // The leader's own value is the newest. The last searches count in other
    // units: there only the table, if it has the move.
    let led = t.leader.filter(|l| l.searched() && l.action == best);
    let row = live.rows.iter().find(|r| r.action == best);
    let win = led.filter(|l| matches!(l.source, "race" | "reply-halving" | "screen" | "finalists" | "late-mid" | "pre-endgame" | "analysis"))
        .map(|l| (l.mean, l.samples)).or(row.map(|r| (r.win, r.samples)));
    let nodes = live.nodes;
    let mut text = format!("info progress time {ms} nodes {nodes} nps {}", u128::from(nodes) * 1000 / ms);
    if let Some((win, samples)) = win {
        text += &format!(" iters {samples} wp {:.3}", win * 100.);
    }
    text += &format!(" best {}", siu_move(best, board));
    if let Some(l) = &t.leader {
        text += &format!(" x-crab-search {}", l.source);
    }
    if led.is_some_and(|l| l.proven) {
        text += " x-crab-proved 1";
    }
    // A win chance from a few random worlds says nothing. The samples of the
    // last searches are racks and orderings they have played out.
    let least = if matches!(live.source, "pre-endgame" | "finalists") { 1 } else { 16 };
    let mut rows: Vec<_> = live.rows.iter().filter(|r| r.samples >= least || t.played.is_some() && r.action == best).collect();
    rows.sort_by(|a, b| (b.action == best).cmp(&(a.action == best)).then(b.racing.cmp(&a.racing)).then(b.win.total_cmp(&a.win)));
    rows.truncate(moves);
    // A reader of a sim takes the moves after its status line for the last.
    if let (Some((_, why)), Some(r)) = (t.played, rows.first()) {
        let why = match why { "stop" | "error" | "done" => why, _ => "movetime" };
        text += &format!("\ninfo sim status {why} iters {} time {ms}", r.samples);
    }
    for r in rows {
        // One value for one move: the progress line's.
        let value = win.filter(|_| r.action == best).map_or(r.win, |w| w.0);
        let mut leave = pos.racks()[0];
        for (k, u) in leave.iter_mut().zip(r.action.consumed()) {
            *k = k.saturating_sub(u);
        }
        text += &format!("\ninfo sim move {} score {} leave {} wp {:.3} iters {}{}",
            siu_move(r.action, board), r.score, leave_text(&leave), value * 100., r.samples, if r.racing { "" } else { " pruned 1" });
    }
    for (rank, (leave, share)) in live.leaves.iter().take(leaves).enumerate() {
        text += &format!("\ninfo infer leave {} prob {} rank {} x-crab-scored {}", tiles_text(leave), small(*share), rank + 1, live.weighed);
    }
    if stages && t.played.is_some() {
        for (i, (name, from)) in live.stages.iter().enumerate() {
            let end = live.stages.get(i + 1).map_or(t.elapsed, |s| s.1.saturating_duration_since(t.arrived));
            text += &format!("\ninfo x-crab-stage name {name} from {} to {}", from.saturating_duration_since(t.arrived).as_millis(), end.as_millis());
        }
    }
    text
}

fn go_peg(s: &mut Session, params: &[&str], arrived: std::time::Instant) -> Result<()> {
    use super::peg;
    let (mut seed, mut top, mut movetime, mut threads, mut passes, mut outcomes) = (1u64, usize::MAX, None, None, None, false);
    let (mut only_text, mut also_text): (Vec<String>, Vec<String>) = (Vec::new(), Vec::new());
    let mut notes: Vec<String> = Vec::new();
    let mut i = 0;
    let num = |i: usize| -> Result<u64> {
        params.get(i + 1).and_then(|v| v.parse::<u64>().ok()).ok_or_else(|| anyhow!("bad-go {}", params[i]))
    };
    while i < params.len() {
        match params[i] {
            "seed" => { seed = num(i)?; i += 2; }
            "top" => { top = num(i)?.max(1) as usize; i += 2; }
            "movetime" => { movetime = Some(num(i)?); i += 2; }
            "threads" => {
                let n = num(i)?;
                if !(1..=256).contains(&n) {
                    notes.push("info string ignored threads".into());
                }
                threads = Some(n.clamp(1, 256) as usize);
                i += 2;
            }
            // Crab's passes: the first valuation, then each deeper solve.
            "depth" => {
                let n = num(i)?;
                ensure!(n >= 1, "bad-go depth {n}");
                passes = Some(n as usize);
                i += 2;
            }
            "outcomes" => { outcomes = true; i += 1; }
            "eventuality" => bail!("bad-go eventuality: Crab does not explain an ordering yet"),
            "only" | "also" => {
                let name = params[i];
                i += 1;
                let from = i;
                while i < params.len() && is_move(params[i]) {
                    if name == "also" { also_text.push(params[i].to_string()) } else { only_text.push(params[i].to_string()) }
                    i += 1;
                }
                ensure!(i > from, "bad-go {name}: no moves");
            }
            p if peg_ignored(p).is_some() || macondo_param(p).is_some() => {
                let arity = peg_ignored(p).or(macondo_param(p)).unwrap();
                ensure!(i + arity < params.len(), "bad-go {p}");
                notes.push(format!("info string ignored {p}"));
                i += 1 + arity;
            }
            other => bail!("bad-go {other}"),
        }
    }
    let out = s.out.clone();
    let e = &mut s.engine;
    let pos = e.position()?.clone();
    let data = e.data()?;
    let bag = pos.bag()?;
    ensure!((1..=7).contains(&bag), "bad-position go peg needs 1 to 7 tiles in the bag, not {bag}: use go endgame or go sim");
    ensure!(
        !pos.knows_opponent_rack(),
        "bad-position opponent-tiles-known: go peg values every ordering of the unseen tiles, and does not condition on the opponent's known tiles yet"
    );
    let view = pos.view()?;
    let find = |texts: &[String]| -> Result<Vec<(crab_core::movegen::Action, i32)>> {
        let mut found: Vec<(crab_core::movegen::Action, i32)> = Vec::new();
        for m in texts {
            let f = pos.find_siu(m, &data.kwg)?;
            if !found.iter().any(|&(a, _)| a == f.0) {
                found.push(f);
            }
        }
        Ok(found)
    };
    let (only, also) = (find(&only_text)?, find(&also_text)?);
    let model = e.rack_model;
    let settings = peg::Settings {
        seed, threads: threads.unwrap_or(e.threads), start: arrived, movetime, passes, only, also: also.clone(), model,
    };
    let leaves = data.klv_path.file_name().map(|f| f.to_string_lossy().to_string()).unwrap_or_default();
    if super::last_move_missing(&pos, model) {
        notes.push(format!("info string {}", super::no_last_move_notice()));
    }
    let head = std::iter::once(format!(
        "info string provenance engine=Crab/{} leaves={leaves} winpct=crab-nwl23-logistic lexicon={} x-crab-rackmodel={} x-crab-player=crab-deep-v2 x-crab-search=peg",
        super::VERSION, data.lexicon, super::rack_model_used(&pos, model),
    ))
    .chain(notes)
    .collect::<Vec<_>>()
    .join("\n");
    let kept = s.kept.clone();
    let started = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
    let gate = started.clone();
    e.start_job(movetime.is_some(), move |data, pos, stop| {
        let wait = || while !gate.load(std::sync::atomic::Ordering::Acquire) {
            super::clock::pause();
        };
        let sink = out.clone();
        let start = settings.start;
        let mut progress = |depth: usize, lines: &[peg::Line]| {
            wait();
            let mut text = String::new();
            for l in lines {
                text += &peg::move_line(&format!("info pegplay depth {depth}"), l, pos);
                text += "\n";
            }
            let endgames: u64 = lines.iter().map(peg::Line::orderings).sum();
            if let Some(best) = lines.iter().find(|l| l.cut.is_none()) {
                text += &format!("info peg depth {depth} endgames {endgames} time {} best {} points {}",
                    start.elapsed().as_millis(), siu_move(best.action, &pos.board), peg::points_text(best.points()));
            }
            emit(&sink, text.trim_end());
        };
        let result = peg::run(&data.kwg, &data.klv, &view, bag, &settings, stop, &mut progress);
        wait();
        let mut text = format!(
            "info peg status {} depth {} endgames {} time {} orderings {} x-crab-population {} x-crab-exhaustive {}{}\n",
            result.status, result.depth, result.endgames, result.elapsed.as_millis(), result.orderings(), result.population,
            u8::from(result.orderings() == result.population),
            if result.uncounted > 0 { format!(" x-crab-uncounted {}", result.uncounted) } else { String::new() },
        );
        let shown: Vec<&peg::Line> = result.lines.iter().enumerate()
            .filter(|(rank, l)| *rank < top || settings.also.iter().any(|&(a, _)| a == l.action))
            .map(|(_, l)| l)
            .collect();
        for l in &shown {
            text += &peg::move_line("info peg", l, pos);
            text += "\n";
        }
        if outcomes {
            for l in shown.iter().filter(|l| l.cut.is_none()) {
                text += &peg::outcome_lines(l, pos);
            }
        }
        let best = result.lines.first().map_or_else(|| "pass".to_string(), |l| siu_move(l.action, &pos.board));
        text += &format!("bestmove {best}");
        *kept.lock().unwrap_or_else(|p| p.into_inner()) = Some(Kept::Peg(std::sync::Arc::new(result), pos.clone(), data.clone()));
        emit(&out, &text);
    })?;
    emit(&s.out, &head);
    started.store(true, std::sync::atomic::Ordering::Release);
    Ok(())
}

fn go_infer(s: &mut Session, params: &[&str], arrived: std::time::Instant) -> Result<()> {
    let (mut seed, mut top, mut movetime, mut threads) = (1u64, INFER_TOP, None, None);
    let (mut draws, mut model) = (crab_core::belief::read::DRAWS, None);
    let mut notes: Vec<String> = Vec::new();
    let mut i = 0;
    let num = |i: usize| -> Result<u64> {
        params.get(i + 1).and_then(|v| v.parse::<u64>().ok()).ok_or_else(|| anyhow!("bad-go {}", params[i]))
    };
    while i < params.len() {
        match params[i] {
            "seed" => { seed = num(i)?; i += 2; }
            "top" => { top = num(i)?.max(1) as usize; i += 2; }
            "movetime" => { movetime = Some(num(i)?); i += 2; }
            "threads" => {
                let n = num(i)?;
                if !(1..=256).contains(&n) {
                    notes.push("info string ignored threads".into());
                }
                threads = Some(n.clamp(1, 256) as usize);
                i += 2;
            }
            "x-crab-draws" => {
                let n = num(i)?;
                ensure!((1..=1_000_000).contains(&n), "bad-go x-crab-draws {n}: 1 to 1000000");
                draws = n as usize;
                i += 2;
            }
            "x-crab-model" => {
                let text = params.get(i + 1).ok_or_else(|| anyhow!("bad-go x-crab-model"))?;
                let m = super::rack_model(text).map_err(|e| anyhow!("bad-go x-crab-model {text}: {e:#}"))?;
                ensure!(
                    matches!(m, crab_core::belief::RackBelief::RackNet | crab_core::belief::RackBelief::BayesianSnis(_)),
                    "bad-go x-crab-model {text}: a read takes racknet or bayesian[:T]"
                );
                model = Some(m);
                i += 2;
            }
            // Every read is kept for `result` queries.
            "keep" => { num(i)?; i += 2; }
            // Macondo's read is mini-sims; Crab's is the rack model's.
            p @ ("budget" | "tau" | "taucap" | "iterations" | "plays" | "plies" | "rounds") => {
                ensure!(i + 1 < params.len(), "bad-go {p}");
                notes.push(format!("info string ignored {p}"));
                i += 2;
            }
            p if macondo_param(p).is_some() => {
                let arity = macondo_param(p).unwrap();
                ensure!(i + arity < params.len(), "bad-go {p}");
                notes.push(format!("info string ignored {p}"));
                i += 1 + arity;
            }
            other => bail!("bad-go {other}"),
        }
    }
    let out = s.out.clone();
    let e = &mut s.engine;
    let pos = e.position()?.clone();
    let data = e.data()?;
    readable(&pos)?;
    // The session's model when it reads; a uniform session reads with
    // bayesian.
    let model = model.unwrap_or(match e.rack_model {
        m @ (crab_core::belief::RackBelief::RackNet | crab_core::belief::RackBelief::BayesianSnis(_)) => m,
        _ => crab_core::belief::RackBelief::BayesianSnis(crab_core::belief::Settings::default().policy.temperature),
    });
    let leaves = data.klv_path.file_name().map(|f| f.to_string_lossy().to_string()).unwrap_or_default();
    let head = std::iter::once(format!(
        "info string provenance engine=Crab/{} leaves={leaves} winpct=crab-nwl23-logistic lexicon={} x-crab-rackmodel={model} x-crab-player=rack-read",
        super::VERSION, data.lexicon,
    ))
    .chain(notes)
    .collect::<Vec<_>>()
    .join("\n");
    // V2 starts resolving now if it has not; this read does not wait.
    if super::uses_racknet(model) {
        crab_core::belief::multiset::resolve_in_background();
    }
    let deadline = movetime.map(|ms| arrived + std::time::Duration::from_millis(ms.max(1)));
    let kept = s.kept.clone();
    let started = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
    let gate = started.clone();
    e.start_read(model, seed, draws, threads, deadline, move |res, _pos, stop| {
        let late = || stop.load(std::sync::atomic::Ordering::Relaxed) || deadline.is_some_and(|d| std::time::Instant::now() >= d);
        while !gate.load(std::sync::atomic::Ordering::Acquire) {
            super::clock::pause();
        }
        let text = match res {
            Ok(read) => {
                let read = std::sync::Arc::new(read);
                *kept.lock().unwrap_or_else(|p| p.into_inner()) = Some(Kept::Read(read.clone()));
                read_text(&read, top, &late)
            }
            Err(why) => format!("info string error cannot-infer {}\nbestmove none", why.code()),
        };
        emit(&out, &text);
    })?;
    emit(&s.out, &head);
    started.store(true, std::sync::atomic::Ordering::Release);
    Ok(())
}

/// Whether `go infer` can read this position, and if not the refusal.
pub(super) fn readable(pos: &super::position::Position) -> Result<()> {
    use crab_core::belief::read::Unreadable;
    ensure!(
        !pos.knows_opponent_rack(),
        "cannot-infer opponent-tiles-known: some of the opponent's tiles are known (pins, the CGP's opponent rack, or tiles the history shows they kept), which a read does not condition on yet"
    );
    // The true bag: with it empty the opponent holds every unseen tile the
    // mover does not, whatever the mover's rack shows.
    ensure!(pos.bag()? > 0, "cannot-infer bag-empty the bag is empty, so the opponent's rack is every unseen tile the mover does not hold");
    crab_core::belief::read::readable(&pos.read_view()?).map(|_| ()).map_err(|why| {
        anyhow!("cannot-infer {} {}", why.code(), match why {
            Unreadable::NoLastMove => "the position has no last move (give a GCG, -lm or moves)",
            Unreadable::NothingKept => "the last move kept nothing (a bingo or an exchange of seven)",
            Unreadable::BagEmpty => "the bag is empty after the last move",
            Unreadable::Mismatch => "the opponent's rack is not a full seven, or the unseen tiles do not follow from the last move",
        })
    })
}

/// The read a sim's worlds were dealt from, made at the first `result leave`,
/// `leaves` or `leavetiles` after a sim whose rack model infers (siu.md,
/// Results): the same model on the same position, with the sim's seed.
pub struct Inferred {
    model: crab_core::belief::RackBelief,
    seed: u64,
    threads: usize,
    /// The proposal the sim dealt from, and whether it was V2's fallback.
    proposal: (crab_core::belief::multiset::Choice, bool),
    read: std::sync::OnceLock<std::result::Result<std::sync::Arc<Read>, String>>,
}

impl Inferred {
    /// For a sim dealt by `model`, when it reads the last move.
    fn of(model: crab_core::belief::RackBelief, seed: u64, threads: usize, proposal: (crab_core::belief::multiset::Choice, bool)) -> Option<Self> {
        use crab_core::belief::RackBelief::*;
        let model = match model {
            RackNet | SnisUnit => RackNet,
            Bayesian(t) | BayesianSnis(t) => BayesianSnis(t),
            Uniform => return None,
        };
        Some(Self { model, seed, threads, proposal, read: std::sync::OnceLock::new() })
    }

    fn read(&self, pos: &super::position::Position, data: &super::Data) -> Result<std::sync::Arc<Read>> {
        self.read
            .get_or_init(|| {
                readable(pos).map_err(|e| format!("{e:#}"))?;
                let view = pos.read_view().map_err(|e| format!("{e:#}"))?;
                let stop = std::sync::atomic::AtomicBool::new(false);
                crab_core::belief::read::read(&data.kwg, &data.klv, &view, self.model, self.seed, crab_core::belief::read::DRAWS, self.threads, None, &stop, Some(self.proposal))
                    .map(std::sync::Arc::new)
                    .map_err(|why| format!("cannot-infer {}", why.code()))
            })
            .clone()
            .map_err(|e| anyhow!("{e}"))
    }
}

/// Follow-ups a `result followups` answer lists; the rest are `other`.
const FOLLOWUPS_SHOWN: usize = 64;

/// Every analysis is the anytime analysis on the wire; the hybrid's keeps
/// its model tag and names its search.
fn analysis_name(who: (String, String)) -> (String, String) {
    match who {
        (name, tag) if name == super::CHAMPION || name == super::ANALYSER => (super::ANALYSER.to_string(), tag),
        (name, tag) => (super::ANALYSER.to_string(), format!("{tag} x-crab-search={name}")),
    }
}

/// SIU writes an empty leave as `-`.
pub fn leave_text(r: &crab_core::Rack) -> String {
    let t = rack_text(r);
    if t.is_empty() { "-".into() } else { t }
}
