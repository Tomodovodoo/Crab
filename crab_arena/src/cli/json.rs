//! NDJSON protocol version 1 (docs/api/ndjson.md, schemas in
//! docs/api/schema/ndjson-v1): one JSON object per line in, one per line
//! out. Every message carries `protocol_version` 1 and the request's `id`.
use super::{Engine, Options, Request, Sink, emit, format, position::{Position, gcg_move, rack_text, siu_move}, siu::Lines};
use anyhow::{Result, anyhow, bail, ensure};
use serde_json::{Map, Value, json};

pub const PROTOCOL_VERSION: u64 = 1;

/// The error codes of version 1 (codes.json).
const CODES: [&str; 18] = [
    "bad-json", "bad-request", "unknown-command", "unsupported-protocol-version", "no-position", "bad-position", "bad-move",
    "bad-option", "busy", "unsupported-variant", "unsupported-rack-model", "data-not-found", "data-invalid",
    "data-read-failed", "weights-unavailable", "turn-failed", "internal", "game-over",
];

const COMMANDS: [&str; 8] = ["isready", "set", "position", "gen", "go", "play", "stop", "quit"];

pub fn run(opts: &Options, out: Sink) -> Result<()> {
    serve(super::siu::stdin_lines(), opts, out)
}

/// A message with the envelope: `protocol_version` and the request's `id`.
fn envelope(mut v: Value, id: &Option<Value>) -> String {
    let o = v.as_object_mut().expect("an object");
    o.insert("protocol_version".into(), json!(PROTOCOL_VERSION));
    if let Some(id) = id {
        o.insert("id".into(), id.clone());
    }
    v.to_string()
}

/// The error's code (version 1's name for it) and its message.
fn code_of(e: &anyhow::Error) -> (String, String) {
    let text = format!("{e:#}").replace(['\r', '\n'], "; ");
    let first = text.split_whitespace().next().unwrap_or("").to_string();
    let bare = first.strip_prefix("x-crab-").unwrap_or(&first);
    // A finished game: `bad-position game-over: <why>` in SIU, its own code
    // here.
    if bare == "bad-position" {
        if let Some(why) = text[first.len()..].trim().strip_prefix("game-over:") {
            return ("game-over".to_string(), why.trim().to_string());
        }
    }
    let code = match bare {
        c if CODES.contains(&c) => c,
        "bad-go" | "usage" | "unsupported-mode" => "bad-request",
        "bad-tiles" => "bad-position",
        _ => "internal",
    };
    let message = if code == "internal" && !CODES.contains(&bare) { text.clone() } else { text[first.len()..].trim().to_string() };
    (code.to_string(), if message.is_empty() { text } else { message })
}

fn error(out: &Sink, id: &Option<Value>, e: &anyhow::Error) {
    let (code, message) = code_of(e);
    emit(out, &envelope(json!({"type":"error","code":code,"message":message}), id));
}

/// The request's fields, checked: only `allowed` (and `cmd`, `id`,
/// `protocol_version`) may appear.
fn fields<'a>(cmd: &'a Map<String, Value>, allowed: &[&str]) -> Result<&'a Map<String, Value>> {
    for k in cmd.keys() {
        ensure!(matches!(k.as_str(), "cmd" | "id" | "protocol_version") || allowed.contains(&k.as_str()), "bad-request unknown field {k}");
    }
    Ok(cmd)
}

fn int(o: &Map<String, Value>, k: &str, min: u64, max: u64) -> Result<Option<u64>> {
    match o.get(k) {
        None => Ok(None),
        Some(v) => {
            let n = v.as_u64().ok_or_else(|| anyhow!("bad-request {k} must be an integer"))?;
            ensure!((min..=max).contains(&n), "bad-request {k} must be {min} to {max}");
            Ok(Some(n))
        }
    }
}

/// `play`'s clock (ndjson.md, play): ms as integers, only `time` below zero.
fn clock(o: &Map<String, Value>) -> Result<super::clock::Stated> {
    let mut stated = super::clock::Stated::default();
    for k in ["movetime", "time", "inc", "basetime"] {
        let Some(v) = o.get(k) else { continue };
        ensure!(v.is_u64() || v.is_i64(), "bad-request {k} must be an integer");
        ensure!(k != "movetime" || v.as_u64() != Some(0), "bad-request {k} must be at least 1");
        stated.set(k, &v.to_string()).ok_or_else(|| anyhow!("bad-request {k} must not be negative"))?;
    }
    if let Some(k) = stated.orphan() {
        bail!("bad-request {k} needs time");
    }
    Ok(stated)
}

fn text<'a>(o: &'a Map<String, Value>, k: &str) -> Result<Option<&'a str>> {
    match o.get(k) {
        None => Ok(None),
        Some(v) => Ok(Some(v.as_str().ok_or_else(|| anyhow!("bad-request {k} must be a string"))?)),
    }
}

fn moves(o: &Map<String, Value>, k: &str) -> Result<Vec<String>> {
    match o.get(k) {
        None => Ok(Vec::new()),
        Some(v) => v
            .as_array()
            .ok_or_else(|| anyhow!("bad-request {k} must be an array of moves"))?
            .iter()
            .map(|m| {
                // The schema's move: one or more characters, no white space.
                m.as_str()
                    .filter(|m| !m.is_empty() && !m.chars().any(char::is_whitespace))
                    .map(str::to_string)
                    .ok_or_else(|| anyhow!("bad-request {k} must be an array of moves"))
            })
            .collect(),
    }
}

/// A position error keeps its code; any other is `bad-position`.
fn as_position_error(err: anyhow::Error) -> anyhow::Error {
    let t = format!("{err:#}");
    let c = t.split_whitespace().next().unwrap_or("");
    if c.starts_with("x-crab-") || CODES.contains(&c) || c == "bad-tiles" { err } else { anyhow!("bad-position {t}") }
}

/// `gen`'s answer: the best `n` moves by static equity.
pub fn gen_answer(pos: &Position, data: &super::Data, n: usize) -> Result<Value> {
    let list: Vec<_> = pos.listing(&data.kwg, &data.klv, n)?.iter().map(|c| {
        let mut leave = pos.racks()[0];
        for (k, u) in leave.iter_mut().zip(c.action.consumed()) { *k = k.saturating_sub(u); }
        json!({"move":siu_move(c.action,&pos.board),"gcg":gcg_move(c.action,&pos.board),"score":c.score,
               "static_equity":format::finite(f64::from(c.prior)),"leave":rack_text(&leave)})
    }).collect();
    Ok(json!({"type":"gen","moves":list}))
}

/// `play`'s answer.
pub fn turn_answer(played: &super::Played, pos: &Position) -> Value {
    let mut turn = json!({
        "type":"turn","engine":played.player.0,"move":siu_move(played.action,&pos.board),
        "gcg":gcg_move(played.action,&pos.board),"score":played.score,"fallback":played.fallback,"trace":played.trace,
        "rack_model":played.rack_model.to_string(),
        "clock":played.clock.json(),
    });
    let notices = super::turn_notices(&played.trace);
    if !notices.is_empty() {
        turn["notice"] = json!(notices.join("; "));
    }
    turn
}

fn settings(e: &Engine) -> Value {
    let mut v = json!({"type":"settings","threads":e.threads,"rack_model":e.rack_model.to_string(),"engine":e.engine(),"lexicon":e.lexicon});
    // Bayesian's proposal is RackNet: both name the model that runs here.
    if matches!(e.rack_model, super::RackBelief::RackNet | super::RackBelief::BayesianSnis(_)) {
        v["racknet"] = json!(e.racknet_provenance());
    }
    v
}

/// Word lists are loaded when a position or `set` names them, never before
/// `hello`: the first position's own lexicon is the one read.
pub fn serve(lines: Lines, opts: &Options, out: Sink) -> Result<()> {
    // Version 1 promises crab-deep-v2 to a program that names no engine
    // (ndjson.md, section 6).
    let unnamed = opts.player == super::BEST && !opts.named;
    let mut e = if unnamed { Engine::new(&Options { player: super::CHAMPION.into(), ..opts.clone() }) } else { Engine::new(opts) };
    let _prompt = super::clock::Prompt::raise();
    // After `quit` (or the end of input with an endless search) nothing
    // more is written, not even the stopped search's bestmove.
    let quiet = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
    emit(&out, &envelope(json!({
        "type":"hello","engine":"crab","version":super::VERSION,"champion":super::CHAMPION,"lexicon":e.lexicon,
        "engines":[super::CHAMPION,"crab-deep-hybrid"],"commands":COMMANDS,
    }), &None));
    // After the handshake, in the background: RackNet V2 when the rack
    // model uses it.
    e.start_racknet();
    e.start_engine();
    for line in lines {
        let line = line.trim();
        if line.is_empty() {
            continue;
        }
        let parsed: Option<Map<String, Value>> = serde_json::from_str::<Value>(line).ok().and_then(|v| v.as_object().cloned());
        let Some(cmd) = parsed else {
            emit(&out, &envelope(json!({"type":"error","code":"bad-json","message":"each line must be one JSON object"}), &None));
            continue;
        };
        let id = cmd.get("id").cloned();
        if id.as_ref().is_some_and(|v| !(v.is_string() || v.is_i64() || v.is_u64())) {
            error(&out, &None, &anyhow!("bad-request id must be a string or an integer"));
            continue;
        }
        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| -> Result<bool> {
            if let Some(v) = cmd.get("protocol_version") {
                ensure!(v.as_u64() == Some(PROTOCOL_VERSION), "unsupported-protocol-version this engine speaks version 1");
            }
            let name = cmd.get("cmd").and_then(Value::as_str).ok_or_else(|| anyhow!("bad-request cmd is missing"))?;
            ensure!(COMMANDS.contains(&name), "unknown-command {name}");
            match name {
                "quit" => {
                    fields(&cmd, &[])?;
                    quiet.store(true, std::sync::atomic::Ordering::Release);
                    e.stop();
                    return Ok(false);
                }
                "stop" => {
                    fields(&cmd, &[])?;
                    e.stop();
                    return Ok(true);
                }
                "isready" => {
                    fields(&cmd, &[])?;
                    // Build the player, and wait for RackNet V2 when the
                    // rack model uses it.
                    if !e.busy() {
                        // `readyok` is the one answer; the position that
                        // needs the word list gets the error.
                        if let Some(err) = e.warm() {
                            eprintln!("crab: {err:#}");
                        }
                        e.resolve_racknet();
                    }
                    emit(&out, &envelope(json!({"type":"readyok"}), &id));
                    return Ok(true);
                }
                _ => {}
            }
            ensure!(!e.busy(), "busy a search is running: send stop first");
            match name {
                "set" => {
                    let o = fields(&cmd, &["threads", "rack_model", "engine", "lexicon"])?;
                    // Every value is checked before any is changed.
                    // A value of the wrong type is a bad request; a value out of
                    // range or unknown is a bad option.
                    let threads = match o.get("threads") {
                        None => None,
                        Some(v) => {
                            let n = v.as_u64().ok_or_else(|| anyhow!("bad-request threads must be an integer"))?;
                            ensure!((1..=256).contains(&n), "bad-option threads must be 1 to 256");
                            Some(n)
                        }
                    };
                    let model = match text(o, "rack_model")? {
                        // The schema's pattern, exactly (case included); a
                        // model Crab cannot use is a bad option (ndjson.md).
                        Some(m) if !super::rack_model_grammar(m) => bail!("bad-option rack_model {m}: expected uniform, racknet or bayesian[:T] with T a plain decimal"),
                        m => m.map(super::rack_model).transpose()?,
                    };
                    let engine = match text(o, "engine")? {
                        None => None,
                        Some(s @ (super::BEST | super::CHAMPION | super::HYBRID)) => Some(s.to_string()),
                        Some(s) => bail!("bad-option engine {s}"),
                    };
                    let lexicon = text(o, "lexicon")?;
                    if let Some(l) = lexicon {
                        ensure!(!l.is_empty() && l.chars().all(|c| c.is_ascii_alphanumeric() || c == '_' || c == '-'), "bad-option lexicon {l}");
                    }
                    // The batch's rack model first: loading its lexicon then
                    // starts RackNet only when that model uses it.
                    let previous = e.rack_model;
                    if let Some(m) = model { e.rack_model = m; }
                    if let Some(l) = lexicon && let Err(err) = e.use_lexicon(l) {
                        e.rack_model = previous;
                        return Err(err);
                    }
                    if let Some(m) = model { e.rack_model = super::select_rack_model(m); }
                    if let Some(n) = threads { e.threads = n as usize; }
                    if let Some(p) = engine { e.player = p; }
                    // As `position`: the build runs in the background.
                    e.start_load();
                    emit(&out, &envelope(settings(&e), &id));
                }
                "position" => {
                    let o = fields(&cmd, &["cgp", "gcg", "gcg_path", "turn", "opp_rack"])?;
                    // The opponent's pinned tiles: an object of strings,
                    // read before anything changes.
                    let pins = match o.get("opp_rack") {
                        None => None,
                        Some(Value::Object(p)) => {
                            for k in p.keys() {
                                ensure!(matches!(k.as_str(), "kept" | "drawn" | "known"), "bad-request unknown field opp_rack.{k}");
                            }
                            Some([text(p, "kept")?.unwrap_or(""), text(p, "drawn")?.unwrap_or(""), text(p, "known")?.unwrap_or("")].map(str::to_string))
                        }
                        Some(_) => bail!("bad-request opp_rack must be an object of kept, drawn and known tiles"),
                    };
                    // Restored if the pins do not fit the new position.
                    let before = (e.data.clone(), e.position.clone(), e.game.clone(), e.cursor);
                    let given = ["cgp", "gcg", "gcg_path"].iter().filter(|k| o.contains_key(**k)).count();
                    ensure!(given == 1, "bad-request position takes exactly one of cgp, gcg, gcg_path");
                    let turn = int(o, "turn", 1, u64::MAX)?;
                    let mut turns = None;
                    for k in ["cgp", "gcg", "gcg_path"] {
                        // The schema's minLength 1; a blank one is a bad position.
                        ensure!(text(o, k)?.is_none_or(|t| !t.is_empty()), "bad-request {k} is empty");
                    }
                    if let Some(cgp) = text(o, "cgp")? {
                        ensure!(turn.is_none(), "bad-request turn goes with gcg or gcg_path");
                        e.set_cgp(cgp).map_err(as_position_error)?;
                    } else {
                        let gcg = match (text(o, "gcg")?, text(o, "gcg_path")?) {
                            (Some(t), _) => t.to_string(),
                            (_, Some(p)) => super::position::read_gcg(p)?,
                            _ => bail!("bad-request position takes exactly one of cgp, gcg, gcg_path"),
                        };
                        // The game, the turn and the data change together,
                        // only when all three are good.
                        let t = turn.unwrap_or(1) as usize;
                        e.load_gcg_text(&gcg, Some(t - 1)).map_err(as_position_error)?;
                        turns = Some((e.game.len() - 1, t));
                    }
                    if let Some([kept, drawn, known]) = &pins {
                        if let Err(err) = e.set_pins(kept, drawn, known) {
                            (e.data, e.position, e.game, e.cursor) = before;
                            return Err(err);
                        }
                    }
                    // The session follows the position's lexicon (ndjson.md).
                    let data = e.data()?;
                    e.lexicon = data.lexicon.clone();
                    // The player builds in the background: a `play` sent
                    // with this line keeps its whole clock (it waits for the
                    // build only up to its deadline).
                    e.start_load();
                    let p = e.position()?;
                    let mut reply = json!({
                        "type":"position","cgp":p.cgp_with(&data.lexicon),"lexicon":data.lexicon,"bag":p.bag()?,
                        "rack":rack_text(&p.racks()[0]),"scores":p.scores,
                    });
                    if let Some((n, t)) = turns {
                        reply["turns"] = json!(n);
                        reply["turn"] = json!(t);
                    }
                    if !p.ignored.is_empty() {
                        reply["ignored"] = json!(p.ignored);
                    }
                    let pinned = p.pins();
                    if !pinned.is_empty() {
                        reply["opp_rack"] = json!({"kept":rack_text(&pinned.kept),"drawn":rack_text(&pinned.drawn),"known":rack_text(&pinned.known)});
                    }
                    if let Some(summary) = p.opponent_summary() {
                        reply["opp_rack_summary"] = json!(summary);
                    }
                    emit(&out, &envelope(reply, &id));
                }
                "gen" => {
                    let o = fields(&cmd, &["top"])?;
                    let n = int(o, "top", 1, u64::MAX)?.unwrap_or(10) as usize;
                    let pos = e.position()?.clone();
                    let data = e.data()?;
                    emit(&out, &envelope(gen_answer(&pos, &data, n)?, &id));
                }
                "play" => {
                    // The turn's clock runs from the request's arrival.
                    let arrived = super::siu::arrived();
                    let o = fields(&cmd, &["movetime", "time", "inc", "basetime", "seed"])?;
                    let time = clock(o)?;
                    let seed = int(o, "seed", 0, u64::MAX)?.unwrap_or(1);
                    let pos = e.position()?.clone();
                    // The turn names its player when it ends (known opponent
                    // tiles: the analyser, dealing them in every world).
                    let sink = out.clone();
                    let id2 = id.clone();
                    let hush = quiet.clone();
                    let turn = super::TurnRequest { time, default_ms: 5_000, arrived, seed, threads: None, rack_model: None, conditional: true };
                    e.start_turn(turn, move |played| {
                        if hush.load(std::sync::atomic::Ordering::Acquire) {
                            return;
                        }
                        if let Some(err) = &played.error {
                            let (_, message) = code_of(err);
                            emit(&sink, &envelope(json!({"type":"error","code":"turn-failed","message":message}), &id2));
                        }
                        emit(&sink, &envelope(turn_answer(&played, &pos), &id2));
                    })?;
                }
                "go" => {
                    let o = fields(&cmd, &["movetime", "iterations", "stopcondition", "infinite", "top", "only", "also", "seed", "interval_ms", "max_level"])?;
                    let infinite = match o.get("infinite") {
                        None => false,
                        Some(Value::Bool(true)) => true,
                        Some(_) => bail!("bad-request infinite must be true"),
                    };
                    let stopcondition = match o.get("stopcondition") {
                        None => None,
                        Some(v) => {
                            let p = v.as_f64().ok_or_else(|| anyhow!("bad-request stopcondition must be a number"))?;
                            ensure!((50.0..100.0).contains(&p), "bad-request stopcondition must be at least 50 and below 100");
                            Some(super::siu::quantile(p))
                        }
                    };
                    let mut req = Request {
                        movetime: int(o, "movetime", 1, u64::MAX)?,
                        worlds: int(o, "iterations", 1, u64::MAX)?,
                        threshold_z: stopcondition,
                        multipv: int(o, "top", 1, u64::MAX)?.unwrap_or(5) as usize,
                        moves: moves(o, "only")?,
                        also: moves(o, "also")?,
                        strict: true,
                        seed: int(o, "seed", 0, u64::MAX)?.unwrap_or(1),
                        interval_ms: int(o, "interval_ms", 50, 60_000)?.unwrap_or(400),
                        max_level: int(o, "max_level", 0, u64::MAX)?.map(|n| n as usize),
                        start: super::siu::arrived(),
                        ..Request::default()
                    };
                    let limited = req.movetime.is_some() || req.worlds.is_some() || req.threshold_z.is_some();
                    ensure!(!(infinite && limited), "bad-request infinite excludes movetime, iterations and stopcondition");
                    ensure!(!o.contains_key("only") || !req.moves.is_empty(), "bad-request only needs at least one move");
                    ensure!(!o.contains_key("also") || !req.also.is_empty(), "bad-request also needs at least one move");
                    if !infinite && !limited {
                        req.movetime = Some(10_000);
                    }
                    let pos = e.position()?.clone();
                    let data = e.data()?;
                    let mut also = Vec::new();
                    for m in &req.moves {
                        pos.find_siu(m, &data.kwg)?;
                    }
                    for m in &req.also {
                        also.push(pos.find_siu(m, &data.kwg)?.0);
                    }
                    let top = req.multipv;
                    let sink = out.clone();
                    let id2 = id.clone();
                    let hush = quiet.clone();
                    let (base, model) = (crab_core::belief::multiset::resolving_fallbacks(), e.rack_model);
                    e.analyse(req, move |r, pos, who| {
                        if hush.load(std::sync::atomic::Ordering::Acquire) {
                            return;
                        }
                        let kind = if r.stop.is_some() { "bestmove" } else { "info" };
                        let mut report = format::json_report(r, pos, top, &also, kind);
                        let mut notices = Vec::new();
                        if r.stop.is_some() && super::gpu_failure_untold() {
                            notices.push(super::gpu_failed_notice());
                        }
                        if super::racknet_resolved_late(base) {
                            notices.push(super::racknet_resolving_notice());
                        }
                        super::tell_json(&mut report, r, pos, who, model, notices);
                        emit(&sink, &envelope(report, &id2));
                    })?;
                }
                _ => bail!("unknown-command {name}"),
            }
            Ok(true)
        }))
        .unwrap_or_else(|p| Err(anyhow!("x-crab-internal {}", super::panic_text(&*p))));
        match result {
            Ok(true) => {}
            Ok(false) => return Ok(()),
            Err(err) => error(&out, &id, &err),
        }
    }
    // The end of input lets a limited search finish; it stops an endless
    // one as `quit` would, without a word.
    if !e.limited() {
        quiet.store(true, std::sync::atomic::Ordering::Release);
    }
    e.finish();
    Ok(())
}
