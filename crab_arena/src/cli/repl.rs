//! The interactive console: a Scrabble program in one window. It plays games
//! against the user, follows games entered by hand, opens and saves them, and
//! studies positions. `crab analyze` (one position, one answer) is here too.
use super::{
    Engine, Options, Request, Sink, TurnRequest, clock::Stated, emit, format,
    game::{Clock, Face, Game, Move, Rule, YOURSELF, draw, duration, looks_like_move, phonies, read_move, says},
    help,
    position::{Position, gcg_move, rack_text},
    siu::Lines,
};
use anyhow::{Context, Result, anyhow, bail, ensure};
use crab_core::movegen::Action;
use std::{
    io::{IsTerminal, Write},
    path::{Path, PathBuf},
    sync::{Arc, Mutex},
};

/// Where `crab analyze` reads its position.
enum Source {
    Cgp(String),
    Gcg(String),
}

/// `crab analyze --cgp ... | --gcg FILE [--turn N] [--movetime MS] ...`,
/// every flag read and checked before any word list is loaded.
pub struct OneShot {
    source: Source,
    turn: Option<usize>,
    req: Request,
    json: bool,
    top: usize,
    /// The opponent's pinned tiles: kept, drawn, known.
    pins: [String; 3],
}

impl OneShot {
    pub fn parse(opts: &Options) -> Result<Self> {
        let mut req = Request { movetime: None, interval_ms: 1000, ..Request::default() };
        let mut json = false;
        let mut it = opts.rest.iter();
        let mut turn: Option<usize> = None;
        let mut show: Option<usize> = None;
        let mut source = None;
        let mut pins: [String; 3] = Default::default();
        fn number<T: std::str::FromStr>(flag: &str, v: &str) -> Result<T> {
            v.parse().map_err(|_| anyhow!("usage {flag} takes a number, not {v}"))
        }
        while let Some(a) = it.next() {
            let mut val = || it.next().map(String::as_str).ok_or_else(|| anyhow!("usage {a} needs a value"));
            match a.as_str() {
                "--cgp" => source = Some(Source::Cgp(val()?.to_string())),
                "--gcg" => source = Some(Source::Gcg(val()?.to_string())),
                "--turn" => turn = Some(number(a, val()?)?),
                "--movetime" => req.movetime = Some(number(a, val()?)?),
                "--worlds" => req.worlds = Some(number(a, val()?)?),
                "--multipv" => req.multipv = number(a, val()?)?,
                "--show" => show = Some(number(a, val()?)?),
                "--width" => req.width = Some(number(a, val()?)?),
                "--seed" => req.seed = number(a, val()?)?,
                "--interval" => req.interval_ms = number(a, val()?)?,
                "--max-level" => req.max_level = Some(number(a, val()?)?),
                "--moves" => req.moves = val()?.split(',').map(|m| m.trim().to_string()).filter(|m| !m.is_empty()).collect(),
                "--json" => json = true,
                // Combinable; each is checked against the position once it loads.
                "--opp-kept" => pins[0] = val()?.to_string(),
                "--opp-drawn" => pins[1] = val()?.to_string(),
                "--opp-known" => pins[2] = val()?.to_string(),
                other => bail!("usage unknown flag {other}"),
            }
        }
        let source = source.ok_or_else(|| anyhow!("usage analyze needs --cgp CGP or --gcg FILE"))?;
        ensure!(turn.is_none_or(|t| t >= 1), "usage --turn counts from 1");
        ensure!(turn.is_none() || matches!(source, Source::Gcg(_)), "usage --turn goes with --gcg");
        ensure!(req.worlds.is_none_or(|w| w >= 1), "usage --worlds takes 1 or more");
        ensure!(req.multipv >= 1, "usage --multipv takes 1 or more");
        if req.movetime.is_none() && req.worlds.is_none() {
            req.movetime = Some(10_000);
        }
        let top = show.unwrap_or(req.multipv);
        for (flag, tiles) in ["--opp-kept", "--opp-drawn", "--opp-known"].iter().zip(&pins) {
            super::position::parse_rack(tiles).map_err(|e| anyhow!("usage {flag} takes up to seven tiles (A-Z, ? for a blank), not {tiles}: {e:#}"))?;
        }
        Ok(Self { source, turn, req, json, top, pins })
    }

    /// Load the position (its own lexicon, else `--lexicon`) and analyse it.
    pub fn run(self, opts: &Options, out: Sink) -> Result<()> {
        let mut e = Engine::new(opts);
        match &self.source {
            Source::Cgp(cgp) => e.set_cgp(cgp)?,
            Source::Gcg(path) => e.load_gcg_text(&super::position::read_gcg(path)?, self.turn.map(|t| t - 1))?,
        }
        let [kept, drawn, known] = &self.pins;
        if !(kept.is_empty() && drawn.is_empty() && known.is_empty()) {
            e.set_pins(kept, drawn, known)?;
        }
        // A one-shot loads its player, and RackNet V2 when its rack model
        // uses it, before its clock starts.
        e.warm_analysis(&self.req);
        e.resolve_racknet();
        let (json, top, model) = (self.json, self.top, e.rack_model);
        let sink = out.clone();
        let req = Request { start: std::time::Instant::now(), ..self.req };
        e.analyse(req, move |r, pos, who| {
            if json {
                let kind = if r.stop.is_some() { "bestmove" } else { "info" };
                let mut v = format::json_report(r, pos, top, &[], kind);
                v["protocol_version"] = serde_json::json!(super::json::PROTOCOL_VERSION);
                super::tell_json(&mut v, r, pos, who, model, Vec::new());
                emit(&sink, &v.to_string());
            } else {
                emit(&sink, &format!("{}{}{}", super::searched_line(r, who), format::table(r, pos, top, &[]), super::under_table(r, pos, model)));
            }
        })?;
        e.finish();
        Ok(())
    }
}

/// The board as a script reads it.
pub(super) fn board(pos: &Position) -> String {
    let mut s = String::from("     A B C D E F G H I J K L M N O\n");
    for r in 0..15 {
        s += &format!("{:>3}  ", r + 1);
        for c in 0..15 {
            let ch = match pos.board[r * 15 + c] {
                Some(t) => char::from(if t.blank { b'a' } else { b'A' } + t.letter),
                None => '.',
            };
            s.push(ch);
            s.push(' ');
        }
        s.push('\n');
    }
    let bag = pos.bag().unwrap_or(0);
    s += &format!(
        "{} to move, rack {}  score {}-{}  bag {}  scoreless {}\ncgp {}",
        pos.names[0], rack_text(&pos.racks()[0]), pos.scores[0], pos.scores[1], bag, pos.scoreless, pos.cgp()
    );
    if let Some(summary) = pos.opponent_summary() {
        s += &format!("\nOpp rack: {summary}");
    }
    s
}

/// Load what a turn needs, if it is not there yet, and say so.
fn load(e: &mut Engine, out: &Sink) {
    if e.ready().is_none() {
        emit(out, &format!("loading {}", e.engine()));
        e.warm();
    }
}

/// `play`'s clock: `[MS] [time MS] [inc MS] [basetime MS] [movetime MS]`.
fn play_clock(args: &[&str]) -> Result<Stated> {
    let mut stated = Stated::default();
    let mut rest = args;
    if let [ms, more @ ..] = rest
        && stated.set("movetime", ms).or_else(|| unit_ms(ms).map(|t| stated.movetime = Some(t))).is_some()
    {
        rest = more;
    }
    while let [name, more @ ..] = rest {
        let value = more.first().copied().unwrap_or("");
        ensure!(stated.set(name, value).is_some(), "play [MS] [time MS] [inc MS] [basetime MS] [movetime MS], in whole ms, not {name} {value}");
        rest = &more[1..];
    }
    if let Some(name) = stated.orphan() {
        bail!("play: {name} needs time");
    }
    Ok(stated)
}

/// `10s` or `2m` in ms: a time with its unit, not a bare number.
fn unit_ms(text: &str) -> Option<u64> {
    let stated = text.starts_with(|c: char| c.is_ascii_digit()) && text.ends_with(|c: char| c.is_ascii_alphabetic());
    stated.then(|| duration(text, 1).ok()).flatten()
}

/// The command a word stands for: its name, another name for it, or the
/// start of one.
fn canonical(word: &str) -> Option<&'static str> {
    const ALSO: &[(&str, &str)] = &[
        ("h", "help"), ("?", "help"), ("turn", "goto"), ("n", "next"), ("p", "prev"), ("previous", "prev"), ("r", "rack"), ("s", "show"), ("board", "show"),
        ("g", "gen"), ("simulate", "sim"), ("analyze", "sim"), ("analyse", "sim"), ("bot", "play"), ("isready", "ready"), ("add", "commit"), ("move", "commit"),
        ("exit", "quit"), ("q", "quit"), ("history", "sheet"), ("moves", "sheet"), ("score", "sheet"), ("scores", "sheet"), ("give", "resign"), ("giveup", "resign"),
        ("settings", "set"), ("colour", "color"), ("rules", "rule"), ("takeback", "undo"), ("open", "load"), ("lex", "lexicon"),
    ];
    // The prefixes of 0.1.0 go first: `an` is analyze, whatever comes later.
    const OLD: &[(&str, &str)] = &[("load", "load"), ("goto", "goto"), ("rack", "rack"), ("generate", "gen"), ("simulate", "sim"), ("analyze", "sim"), ("commit", "commit")];
    if let Some(p) = help::PAGES.iter().find(|p| p.0 == word) {
        return Some(p.0);
    }
    if let Some(a) = ALSO.iter().find(|a| a.0 == word) {
        return Some(a.1);
    }
    if MORE.iter().any(|pages| pages.iter().any(|p| p.0 == word)) {
        return None;
    }
    if let Some(o) = OLD.iter().find(|o| word.len() >= 2 && o.0.starts_with(word)) {
        return Some(o.1);
    }
    let mut starts = help::PAGES.iter().filter(|p| word.len() >= 3 && p.0.starts_with(word));
    match (starts.next(), starts.next()) {
        (Some(p), None) => Some(p.0),
        _ => None,
    }
}

/// The commands that other parts of `crab` bring to the console: their pages,
/// and what runs them. Each gets every line and returns `None` for what is
/// not its own.
const MORE: &[&[help::Page]] = &[super::commands::HELP, help::LISTS, super::import::HELP, super::leaves::HELP, super::setup::HELP];
type Hook = fn(&mut Engine, &[&str], &Sink) -> Option<Result<()>>;
const HOOKS: &[Hook] = &[super::commands::console, super::import::console, super::leaves::console, super::setup::console];

fn more() -> Vec<help::Page> {
    MORE.iter().flat_map(|pages| pages.iter().copied()).collect()
}

/// The console's prompt, by whoever writes last.
fn ask(out: &Sink) {
    let mut o = out.lock().expect("output");
    let _ = o.write_all(b"crab> ");
    let _ = o.flush();
}

/// Whether the window shows colours. On Windows this asks it to.
fn window_colors() -> bool {
    let set = |k: &str| std::env::var_os(k).filter(|v| !v.is_empty());
    if !std::io::stdout().is_terminal() || set("NO_COLOR").is_some() || set("TERM").is_some_and(|t| t == "dumb") {
        return false;
    }
    #[cfg(windows)]
    {
        use windows_sys::Win32::System::Console::{ENABLE_VIRTUAL_TERMINAL_PROCESSING, GetConsoleMode, GetStdHandle, STD_OUTPUT_HANDLE, SetConsoleMode};
        // SAFETY: the process's own output handle, and a mode it is asked for.
        unsafe {
            let handle = GetStdHandle(STD_OUTPUT_HANDLE);
            let mut mode = 0;
            if GetConsoleMode(handle, &mut mode) != 0 {
                return mode & ENABLE_VIRTUAL_TERMINAL_PROCESSING != 0 || SetConsoleMode(handle, mode | ENABLE_VIRTUAL_TERMINAL_PROCESSING) != 0;
            }
        }
    }
    set("TERM").is_some()
}

/// Whether this window was opened for Crab alone (a double click) and closes
/// with it.
fn own_window() -> bool {
    #[cfg(windows)]
    {
        let mut ids = [0u32; 2];
        // SAFETY: a buffer of two, and its length.
        return unsafe { windows_sys::Win32::System::Console::GetConsoleProcessList(ids.as_mut_ptr(), 2) } == 1;
    }
    #[cfg(not(windows))]
    false
}

/// Keep a window that would close until its message has been read.
pub fn hold_window() {
    if own_window() {
        eprintln!("Press Enter to close this window.");
        let _ = std::io::stdin().read_line(&mut String::new());
    }
}

/// The console at a terminal, or on whatever feeds it.
pub fn run(opts: &Options, out: Sink) -> Result<()> {
    open(opts, out, Vec::new())
}

/// `crab play` with these words starts a game; with a position it shows
/// Crab's move for it.
pub fn starts_game(args: &[String]) -> bool {
    args.first().is_none_or(|a| matches!(a.to_ascii_lowercase().as_str(), "first" | "second" | "random" | "time" | "clock" | "rule" | "name" | "hand" | "seed"))
}

/// `crab play ARGS`: the console with a new game, as `new ARGS` starts it.
pub fn play(opts: &Options, args: &[String], out: Sink) -> Result<()> {
    open(opts, out, vec![format!("new {}", args.join(" "))])
}

/// `crab game.gcg`, or the file dropped on the program: the console with the
/// game loaded.
pub fn open_file(opts: &Options, file: &str, out: Sink) -> Result<()> {
    open(opts, out, vec![format!("load {file}")])
}

/// The console, with `first` typed for the user.
fn open(opts: &Options, out: Sink, first: Vec<String>) -> Result<()> {
    super::allow_fallback("repl");
    let terminal = std::io::stdin().is_terminal();
    let mut lines = super::siu::stdin_lines();
    let ran = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let mut shell = Shell::new(opts, out.clone(), terminal);
        if terminal {
            shell.color = window_colors();
            emit(&out, &format!("Crab {}, a crossword game engine. It plays against you and studies games.", super::VERSION));
            emit(&out, "Type new to play, load and a file name to open a game, or help for the rest.");
            emit(&out, "quit closes it.");
            shell.words();
        }
        shell.serve(&mut first.into_iter().chain(&mut lines))
    }))
    .unwrap_or_else(|p| Err(anyhow!("x-crab-internal {}", super::panic_text(&*p))));
    if let Err(e) = &ran
        && own_window()
    {
        emit(&out, &format!("error: {e:#}\nCrab has to stop. Press Enter to close this window."));
        let _ = lines.next();
    }
    ran
}

/// The console on `lines`. `prompt`: a person types them; without, a script
/// does, and every line waits for the one before.
pub fn serve(mut lines: Lines, opts: &Options, out: Sink, prompt: bool) -> Result<()> {
    Shell::new(opts, out, prompt).serve(&mut lines)
}

/// The last list of moves, and what it was for.
struct Picks {
    board: crab_core::referee::Board,
    rack: crab_core::Rack,
    moves: Vec<(Action, i32)>,
}

type Shared<T> = Arc<Mutex<Option<T>>>;

fn open_up<T>(cell: &Mutex<Option<T>>) -> std::sync::MutexGuard<'_, Option<T>> {
    cell.lock().unwrap_or_else(|p| p.into_inner())
}

fn remember(picks: &Shared<Picks>, pos: &Position, moves: Vec<(Action, i32)>) {
    *open_up(picks) = Some(Picks { board: pos.board, rack: pos.racks()[0], moves });
}

struct Shell {
    e: Engine,
    out: Sink,
    prompt: bool,
    color: bool,
    /// The game on the board, shared with the thread that plays Crab's turn.
    table: Shared<Game>,
    /// The version of the game that the engine's position shows.
    seen: u64,
    /// Positions to go back to where no game is kept.
    trail: Vec<Position>,
    /// For `commit 2`.
    picks: Shared<Picks>,
    multipv: usize,
    interval: u64,
    tlim: Option<u64>,
    name: String,
    think: u64,
    rule: Option<Rule>,
    /// The line Crab asked about, which counts when it is typed again.
    asked: Option<String>,
    /// A job writes the next prompt when it ends.
    owed: bool,
    /// The word list that could not be fetched at the start: Enter tries again.
    wanted: Option<String>,
}

impl Shell {
    fn new(opts: &Options, out: Sink, prompt: bool) -> Self {
        Self {
            e: Engine::looking(opts), out, prompt, color: false, table: Default::default(), seen: 0, trail: Vec::new(), picks: Default::default(),
            multipv: 8, interval: 1000, tlim: None, name: YOURSELF.into(), think: 5_000, rule: None, asked: None, owed: false, wanted: None,
        }
    }

    fn say(&self, text: &str) {
        emit(&self.out, text);
    }

    /// An error: with its code for a script, as a sentence for a person.
    fn wrong(&self, e: &anyhow::Error) {
        let text = format!("{e:#}");
        if !self.prompt {
            return self.say(&format!("error: {text}"));
        }
        if text.contains("no-rack") {
            return self.say("Crab does not know all the tiles of the player to move. rack AEINRST sets them, rack +ABC adds to those it knows.");
        }
        if matches!(text.as_str(), "no-position" | "no-position no game loaded") {
            return self.say("There is no game on the board yet. new starts one, load opens one from a file, and cgp sets up a position.");
        }
        let mut plain = text.replace("game-over:", "the game is over:");
        while let Some((code, rest)) = plain.split_once(' ')
            && (super::siu::CODES.contains(&code.trim_end_matches(':')) || code == "usage" || code == "rack-too-big:" || code.starts_with("x-crab-"))
        {
            plain = rest.to_string();
        }
        // A sentence starts with a capital, a command or a file name does not.
        let first = plain.split_whitespace().next().unwrap_or("").to_string();
        let named = !first.bytes().all(|b| b.is_ascii_alphabetic()) || canonical(&first) == Some(first.as_str()) || more().iter().any(|p| p.0 == first);
        self.say(&format!("{}{}", if named { plain.clone() } else { capital(&plain) }, if plain.ends_with(['.', '!', '?', ':', ']']) || plain.contains('\n') { "" } else { "." }));
    }

    /// Load the session's word list before the first command.
    fn words(&mut self) {
        let wanted = self.e.lexicon.clone();
        match self.e.use_lexicon(&wanted) {
            Ok(()) => self.say(&format!("The word list is {wanted}.")),
            Err(e) => return self.no_words(&e, wanted),
        }
        // RackNet comes with the first word list. What it says about that
        // belongs above the prompt, if it does not take long.
        let (tell, told) = std::sync::mpsc::channel();
        if super::uses_racknet(self.e.rack_model) {
            std::thread::spawn(move || {
                let _ = crab_core::belief::multiset::load();
                let _ = tell.send(());
            });
            let _ = told.recv_timeout(std::time::Duration::from_secs(5));
        }
    }

    /// The word list `wanted` is not here: say what to do about it.
    fn no_words(&mut self, e: &anyhow::Error, wanted: String) {
        if !format!("{e:#}").starts_with("data-not-found") || !crab_arena::lexica::fetchable(&wanted.to_ascii_uppercase()) {
            return self.wrong(e);
        }
        if format!("{e:#}").contains("was not reached") {
            self.say(&format!("Crab needs the internet once, to fetch the word list {wanted}: go online and press Enter to try again, or type quit."));
        } else {
            self.wrong(e);
            self.say("Press Enter to try again, or type quit.");
        }
        self.wanted = Some(wanted);
    }

    fn serve(mut self, lines: &mut dyn Iterator<Item = String>) -> Result<()> {
        if self.prompt {
            ask(&self.out);
        }
        for line in lines {
            let line = line.trim_start_matches('\u{feff}').trim().to_string();
            let busy = self.busy();
            if line.is_empty() {
                if self.prompt
                    && let Some(wanted) = self.wanted.clone()
                    && let Err(e) = self.fetch(&[wanted.as_str()])
                {
                    self.no_words(&e, wanted);
                }
                if self.prompt && !busy {
                    ask(&self.out);
                }
                continue;
            }
            self.owed = false;
            self.sync();
            let asked = self.asked.take();
            let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| self.line(&line, busy, asked)))
                .unwrap_or_else(|p| Err(anyhow!("x-crab-internal {}", super::panic_text(&*p))));
            match result {
                Err(e) if e.to_string() == "quit" => break,
                Err(e) => self.wrong(&e),
                Ok(()) => {}
            }
            // At a terminal, load what a turn needs while the user thinks.
            if self.prompt && self.e.position.is_some() {
                self.e.start_load();
            }
            if self.prompt && !busy && !self.owed {
                ask(&self.out);
            }
        }
        // Piped scripts: let a running analysis finish rather than cut it.
        self.e.finish();
        Ok(())
    }

    /// A search runs, or Crab's move is not on the board yet.
    fn busy(&mut self) -> bool {
        self.e.busy() || self.thinking()
    }

    fn thinking(&self) -> bool {
        open_up(&self.table).as_ref().is_some_and(|g| g.thinking)
    }

    /// Show the engine the game as it is now, after it changed.
    fn sync(&mut self) {
        let table = open_up(&self.table);
        let Some(game) = table.as_ref().filter(|g| !g.thinking && g.version != self.seen) else { return };
        let view = game.view();
        self.seen = game.version;
        self.e.cursor = view.len() - 1;
        self.e.position = Some(view[view.len() - 1].before.clone());
        self.e.game = view;
    }

    /// The board shows the game as it is now, not an earlier turn.
    fn at_end(&self) -> bool {
        self.e.cursor + 1 >= self.e.game.len()
    }

    /// Ask once before a game that is not saved is lost: false the first
    /// time. A script is not asked.
    fn may_leave(&mut self, line: &str, asked: &Option<String>) -> bool {
        let unsaved = open_up(&self.table).as_ref().is_some_and(|g| g.has_moves() && g.saved != Some(g.version));
        self.once(line, asked, unsaved, "This game is not saved. save keeps it in a file. To drop it, type the same line again.")
    }

    fn once(&mut self, line: &str, asked: &Option<String>, doubt: bool, why: &str) -> bool {
        if !self.prompt || !doubt || asked.as_deref() == Some(line) {
            return true;
        }
        self.say(why);
        self.asked = Some(line.to_string());
        false
    }

    /// The position on the board, as this window shows it.
    fn show(&self) -> Result<()> {
        let pos = self.e.position()?;
        if !self.prompt {
            self.say(&board(pos));
            return Ok(());
        }
        let table = open_up(&self.table);
        let mut text = match table.as_ref() {
            Some(game) if self.at_end() => game.screen(self.color),
            _ => draw(&pos.board, &Face::of(pos, self.e.game.get(self.e.cursor).map_or(0, |t| t.seat)), self.color),
        };
        let seen = pos.racks()[1];
        if !pos.pins().is_empty() {
            text += &format!("\nOpp rack: {}", pos.opponent_summary().unwrap_or_default());
        } else if seen != [0; 27] {
            text += &format!("\n{} has {}, as far as this player knows.", pos.names[1], rack_text(&seen));
        }
        self.say(&text);
        Ok(())
    }

    fn line(&mut self, line: &str, busy: bool, asked: Option<String>) -> Result<()> {
        let words: Vec<&str> = line.split_whitespace().collect();
        let (typed, args) = (words[0], &words[1..]);
        let rest = line[typed.len()..].trim();
        let lower = typed.to_ascii_lowercase();
        let name = if typed.starts_with('-') { None } else { canonical(&lower) };
        match name {
            Some("quit") => {
                if self.may_leave(line, &asked) {
                    self.e.stop();
                    bail!("quit");
                }
                return Ok(());
            }
            Some("stop") => {
                self.e.stop();
                return Ok(());
            }
            Some("help" | "show") => {}
            _ if busy => {
                ensure!(!self.thinking(), "Crab is thinking. stop makes it play now");
                bail!("an analysis is running: type stop first");
            }
            None if looks_like_move(line) && !more().iter().any(|p| p.0 == lower) => return self.commit(line),
            _ => {
                let mut words = words.clone();
                words[0] = &lower;
                if let Some(ran) = HOOKS.iter().find_map(|hook| hook(&mut self.e, &words, &self.out)) {
                    self.follow();
                    return ran;
                }
            }
        }
        let Some(name) = name else { return self.other(typed, &lower, args) };
        match name {
            "help" => self.help(args),
            "new" | "cgp" | "load" if !(name == "cgp" && rest.is_empty()) => {
                if !self.may_leave(line, &asked) {
                    return Ok(());
                }
                match name {
                    "new" => self.new_game(args),
                    "load" => self.load(rest),
                    _ => {
                        self.position(rest)?;
                        for what in &self.e.position()?.ignored {
                            self.say(&format!("note: ignored {what}"));
                        }
                        self.show()
                    }
                }
            }
            "cgp" => {
                self.say(&self.e.position()?.cgp_with(&self.e.lexicon_here()));
                Ok(())
            }
            "goto" => {
                let target = match args.first().copied() {
                    Some("start") => 0,
                    Some("end") => self.e.game.len().saturating_sub(1),
                    Some(n) => n.parse::<usize>().map_err(|_| anyhow!("goto <n>|start|end, not {n}"))?.saturating_sub(1),
                    None => bail!("goto <n>|start|end"),
                };
                self.turn(target)
            }
            "next" => self.turn(self.e.cursor + 1),
            "prev" => self.turn(self.e.cursor.saturating_sub(1)),
            "rack" => self.rack(args),
            "opp" => {
                match args {
                    [] => {}
                    ["clear"] => self.e.set_pins("", "", "")?,
                    [which @ ("kept" | "drawn" | "known"), tiles @ ..] if tiles.len() <= 1 => self.e.set_pin(which, tiles.first().copied().unwrap_or(""))?,
                    _ => bail!("opp kept|drawn|known <TILES>, opp clear, or opp"),
                }
                self.say(&format!("Opp rack: {}", self.e.position()?.opponent_summary().unwrap_or_else(|| "nothing pinned".into())));
                Ok(())
            }
            "show" => {
                self.show()?;
                if let Ok(d) = self.e.data()
                    && !self.prompt
                {
                    self.say(&format!("word lists {} from {}", d.lexicon, d.dir));
                }
                Ok(())
            }
            "sheet" => {
                let table = open_up(&self.table);
                self.say(&table.as_ref().context("no game: new starts one, load opens one")?.sheet());
                Ok(())
            }
            "gen" => self.gen_moves(args),
            "sim" | "infinite" | "endgame" | "peg" => self.sim(name, args),
            "hint" => self.hint(args),
            "ready" => {
                if self.e.data().is_err() {
                    self.e.use_lexicon(&self.e.lexicon.clone())?;
                }
                load(&mut self.e, &self.out);
                self.e.resolve_racknet();
                self.say(&format!("ready: {}", self.e.ready().context("the player could not be loaded: play says why")?));
                Ok(())
            }
            "play" if looks_like_move(rest) => self.commit(rest),
            "play" if args.is_empty() && self.e.position.is_none() && self.prompt => self.new_game(&[]),
            "play" => self.crab_shows(args),
            "commit" => self.commit(rest),
            "undo" => self.undo(),
            "challenge" => self.challenge(),
            "resign" => self.resign(),
            "save" => self.save(line, rest, &asked),
            "set" => match args {
                [] => self.settings(),
                [key, value @ ..] => self.set(&key.to_ascii_lowercase(), &value.join(" ")),
            },
            _ if rest.is_empty() => self.settings(),
            _ => self.set(name, rest),
        }
    }

    /// A command of another part of `crab` left a job running: the prompt
    /// comes back when it ends.
    fn follow(&mut self) {
        if !self.prompt || !self.e.busy() {
            return;
        }
        let Some(done) = self.e.running.as_ref().map(|r| r.done.clone()) else { return };
        self.owed = true;
        let out = self.out.clone();
        std::thread::spawn(move || {
            while !done.load(std::sync::atomic::Ordering::Acquire) {
                std::thread::sleep(std::time::Duration::from_millis(20));
            }
            // It is set just before the last lines go out.
            std::thread::sleep(std::time::Duration::from_millis(150));
            ask(&out);
        });
    }

    fn fetch(&mut self, args: &[&str]) -> Result<()> {
        let args: Vec<String> = args.iter().map(|a| a.to_string()).collect();
        self.say(&super::lexica::fetch_command(&args)?);
        // The list that was wanted at the start is here now.
        if let Some(wanted) = self.wanted.clone()
            && (args.is_empty() || args.iter().any(|a| a.eq_ignore_ascii_case(&wanted)))
        {
            self.set("lexicon", &wanted)?;
        }
        Ok(())
    }

    /// The commands without a page of the console's own, then what a wrong
    /// word was meant to be.
    fn other(&mut self, typed: &str, lower: &str, args: &[&str]) -> Result<()> {
        match lower {
            "-threads" => return self.set("threads", args.first().context("-threads N")?),
            "-tlim" => return self.set("tlim", args.first().context("-tlim S")?),
            "fetch" => return self.fetch(args),
            "lexica" => {
                self.say(&super::lexica::list_command(self.e.data_dir.as_deref())?);
                return Ok(());
            }
            // `cgp` with the word that starts it in SIU.
            "position" => {
                self.position(&args.strip_prefix(&["cgp"]).unwrap_or(args).join(" "))?;
                return self.show();
            }
            _ => {}
        }
        match help::guess(lower, help::PAGES.iter().map(|p| p.0).chain(more().iter().map(|p| p.0))) {
            Some(meant) => bail!("unknown command {typed}; did you mean {meant}? Type help for the list"),
            None => bail!("unknown command {typed}; type help"),
        }
    }

    fn help(&self, args: &[&str]) -> Result<()> {
        let more = more();
        let Some(word) = args.first() else {
            self.say(&help::start(&more));
            return Ok(());
        };
        let word = word.to_ascii_lowercase();
        if word == "all" {
            self.say(&help::all(&more));
            return Ok(());
        }
        if let Some(page) = help::page(&word, &more).or_else(|| canonical(&word).and_then(|n| help::page(n, &more))) {
            self.say(&page);
            return Ok(());
        }
        match help::guess(&word, help::PAGES.iter().chain(&more).map(|p| p.0)) {
            Some(meant) => bail!("there is no page for {word}; did you mean help {meant}?"),
            None => bail!("there is no page for {word}; help has the list"),
        }
    }

    // ---- games and positions ----

    /// A position on its own: no game is kept.
    fn position(&mut self, cgp: &str) -> Result<()> {
        self.e.set_cgp(cgp)?;
        *open_up(&self.table) = None;
        self.trail.clear();
        Ok(())
    }

    fn turn(&mut self, n: usize) -> Result<()> {
        self.e.goto(n)?;
        self.say(&turn_header(&self.e));
        self.show()
    }

    fn new_game(&mut self, args: &[&str]) -> Result<()> {
        const USE: &str = "new [first|second|random] [time T | clock T+T] [rule R] [name N] [lexicon L], or new hand [NAME NAME]. help new has examples";
        let (mut first, mut hand, mut clock, mut seed) = (None, None, None, None);
        let (mut think, mut rule, mut name, mut lexicon) = (self.think, self.rule, self.name.clone(), self.e.lexicon.clone());
        let mut rest = args;
        while let [word, more @ ..] = rest {
            rest = more;
            let word = word.to_ascii_lowercase();
            let mut value = || {
                let [v, more @ ..] = rest else { bail!("{word} needs a value. {USE}") };
                rest = more;
                Ok(*v)
            };
            match word.as_str() {
                "first" | "me" => first = Some(true),
                "second" | "crab" => first = Some(false),
                "random" => first = None,
                "time" => think = duration(value()?, 1000)?,
                "clock" => {
                    let v = value()?;
                    let (base, inc) = v.split_once(['+', '/']).unwrap_or((v, ""));
                    clock = Some(Clock::new(duration(base, 60_000)?, if inc.is_empty() { 0 } else { duration(inc, 1000)? }));
                }
                "rule" => rule = Some(Rule::parse(value()?)?),
                "void" | "single" | "double" => rule = Some(Rule::parse(&word)?),
                "name" => name = value()?.to_string(),
                "lexicon" => lexicon = value()?.to_string(),
                "seed" => seed = Some(value()?.parse::<u64>().map_err(|_| anyhow!("seed takes a whole number"))?),
                "hand" => {
                    let names: Vec<String> = rest.iter().take(2).take_while(|w| !matches!(w.to_ascii_lowercase().as_str(), "rule" | "lexicon")).map(|w| w.to_string()).collect();
                    rest = &rest[names.len()..];
                    let mut names = names.into_iter();
                    hand = Some([1, 2].map(|k| names.next().unwrap_or_else(|| format!("Player {k}"))));
                }
                other => bail!("new does not know {other}. {USE}"),
            }
        }
        if self.e.data().map_or(true, |d| !d.lexicon.eq_ignore_ascii_case(&lexicon)) {
            self.e.use_lexicon(&lexicon)?;
        }
        let lexicon = self.e.data()?.lexicon.clone();
        let mut game = match hand {
            Some(names) => Game::by_hand(names, &lexicon, rule.unwrap_or(Rule::Double)),
            None => {
                let you = first.unwrap_or_else(rand::random);
                let names = if you { [name, "Crab".into()] } else { ["Crab".into(), name] };
                let mut game = Game::deal(names, &lexicon, rule.unwrap_or(Rule::Void), seed.unwrap_or_else(rand::random));
                game.crab = Some(usize::from(you));
                game.think = think;
                game.clock = clock;
                game
            }
        };
        game.start_clock();
        let told = match game.crab {
            Some(crab) => format!(
                "A new game with {lexicon}. {}. {}. {}.",
                if crab == 0 { "Crab starts" } else { "You start" },
                match &game.clock {
                    Some(c) if c.inc > 0 => format!("Each player has {}, and {} more after every move", time_text(c.base), time_text(c.inc)),
                    Some(c) => format!("Each player has {} for the whole game", time_text(c.base)),
                    None => format!("Crab takes at most {} a move", time_text(game.think)),
                },
                capital(game.rule.told())
            ),
            None => format!("A new game with {lexicon}, entered by hand. {} starts.", game.names[0]),
        };
        let by_hand = game.crab.is_none();
        *open_up(&self.table) = Some(game);
        self.trail.clear();
        self.sync();
        self.say(&told);
        self.show()?;
        if by_hand && self.prompt {
            self.say("rack AEINRST sets the tiles of the player to move, if you know them.\nThen type the move: 8D WORD, ex 3 or pass.");
        }
        self.crab_moves()
    }

    fn rack(&mut self, args: &[&str]) -> Result<()> {
        let text = args.concat();
        ensure!(!text.is_empty(), "rack <TILES>");
        let pos = self.e.position()?;
        let mut table = open_up(&self.table);
        ensure!(table.as_ref().is_none_or(|g| g.crab.is_none() || g.is_over()), "in a game against Crab your tiles come from the bag");
        let rack = match text.strip_prefix('+') {
            Some(new) => {
                let (kept, new) = (pos.racks()[0], super::position::parse_rack(new)?);
                std::array::from_fn(|t| kept[t] + new[t])
            }
            None => super::position::parse_rack(&text)?,
        };
        let pos = pos.with_rack(rack)?;
        if let Some(game) = table.as_mut().filter(|g| g.crab.is_none() && !g.is_over())
            && self.e.cursor + 1 >= self.e.game.len()
        {
            game.set_rack(rack);
            self.seen = game.version;
        }
        drop(table);
        self.e.position = Some(pos);
        if !self.prompt {
            return self.show();
        }
        // The board has not changed: one line says what has.
        let pos = self.e.position()?;
        let more = usize::from(pos.rack_sizes()?[0]).saturating_sub(super::position::count(&rack));
        self.say(&format!("{} has {}{}.", pos.names[0], rack_text(&rack), if more > 0 { format!(" and {more} more") } else { String::new() }));
        Ok(())
    }

    /// The move that `text` names: a number of the last list, or a move.
    fn named(&self, text: &str) -> Result<Move> {
        let pos = self.e.position()?;
        if !text.is_empty() && text.parse::<usize>().is_err() {
            return read_move(text, &pos.board, &pos.racks()[0], usize::from(pos.rack_sizes()?[0]));
        }
        let picks = open_up(&self.picks);
        let list = picks.as_ref().filter(|p| p.board == pos.board && p.rack == pos.racks()[0])
            .context("commit which move? commit 8D WORD, or commit 1 after hint, gen or sim")?;
        let n = text.parse::<usize>().unwrap_or(1);
        let &(action, points) = n.checked_sub(1).and_then(|k| list.moves.get(k)).with_context(|| format!("the list has {} moves, not {n}", list.moves.len()))?;
        Ok(Move::of(action, points))
    }

    /// Play a move for the player on turn.
    fn commit(&mut self, text: &str) -> Result<()> {
        let at = super::siu::arrived();
        ensure!(self.e.position.is_some(), "no-position: type new to start a game, or load to open one");
        let data = self.e.data()?;
        let mut table = open_up(&self.table);
        if table.is_none() {
            drop(table);
            return self.commit_alone(text);
        }
        let game = table.as_ref().expect("a game");
        if let Some(result) = game.result().filter(|_| self.at_end()) {
            bail!("the game is over. {result} new starts another one, undo takes a turn back");
        }
        let mut next = game.clone();
        let live = game.crab.is_some() && !game.is_over();
        let mv = if live && !text.is_empty() && text.parse::<usize>().is_err() {
            game.read(text)?
        } else {
            self.named(text)?
        };
        // Outside a game against Crab the move goes on the board that is
        // shown, with the rack that was set there.
        let cut = !live && self.e.cursor < game.len();
        if cut {
            next.cut(self.e.cursor);
            next.crab = None;
            next.hand = true;
        }
        if !live {
            next.set_rack(self.e.position()?.racks()[0]);
        }
        let bad = match mv {
            Move::Place(action, _) => phonies(next.board(), action, &data.kwg),
            _ => Vec::new(),
        };
        let off = format!("{} {} not in {}", bad.join(", "), if bad.len() == 1 { "is" } else { "are" }, next.lexicon);
        ensure!(bad.is_empty() || next.rule != Rule::Void, "bad-move {off}. Try another move, or type hint");
        let (who, before) = (next.names[next.seat()].clone(), *next.board());
        next.stop_clock(at);
        next.play(mv)?;
        let mut told = vec![format!("{}.", says(&who, &mv.told(&before)))];
        if !bad.is_empty() {
            told.push(if next.crab.is_some() {
                format!("Crab challenges. {}", next.challenge(&data.kwg)?)
            } else {
                format!("{off}. challenge takes the play off the board.")
            });
        }
        if cut {
            told.push("This is a new line from that turn. The file it came from stays as it is.".into());
        }
        next.start_clock();
        let result = next.result();
        *table = Some(next);
        drop(table);
        self.sync();
        // A script sees the board, and the lines that say more than it does.
        let quiet = usize::from(!self.prompt);
        if told.len() > quiet {
            self.say(&told[quiet..].join("\n"));
        }
        if open_up(&self.table).as_ref().is_some_and(Game::crabs_turn) {
            return self.crab_moves();
        }
        self.show()?;
        if let Some(result) = result {
            self.say(&format!("{result}{}", if self.prompt { AFTER } else { "" }));
        }
        Ok(())
    }

    /// A move on a position that belongs to no game.
    fn commit_alone(&mut self, text: &str) -> Result<()> {
        let pos = self.e.position()?.clone();
        let data = self.e.data()?;
        let (action, points) = match self.named(text)? {
            Move::Place(action, _) => {
                let bad = phonies(&pos.board, action, &data.kwg);
                ensure!(bad.is_empty(), "bad-move {} {} not in {}", bad.join(", "), if bad.len() == 1 { "is" } else { "are" }, data.lexicon);
                pos.find_move(&super::position::siu_move(action, &pos.board), &data.kwg)?
            }
            Move::Exchange(r) => pos.find_move(&format!("ex.{}", rack_text(&r)), &data.kwg)?,
            Move::Count(_) => bail!("bad-move which tiles go back? Name them, as in ex ABC"),
            Move::Pass => pos.find_move("pass", &data.kwg)?,
        };
        if self.prompt {
            self.say(&format!("{}.", says(&pos.names[0], &Move::of(action, points).told(&pos.board))));
        }
        self.e.position = Some(pos.play(action, points));
        self.e.game.clear();
        self.e.cursor = 0;
        self.trail.push(pos);
        self.show()
    }

    /// Crab's turn in a game against it, on a thread of its own: that thread
    /// plays the move and shows the board.
    fn crab_moves(&mut self) -> Result<()> {
        if !open_up(&self.table).as_ref().is_some_and(Game::crabs_turn) {
            return Ok(());
        }
        // Loading is not on Crab's clock.
        if self.e.ready().is_none() {
            if self.prompt {
                self.say("Crab gets ready. This takes a moment, once.");
            }
            self.e.warm();
        }
        let (pos, blind, time, most) = {
            let mut table = open_up(&self.table);
            let game = table.as_mut().context("no game")?;
            game.start_clock();
            let blind = game.view().pop().map(|t| t.before);
            game.thinking = true;
            (game.position(), blind, game.time(), game.clock.is_none().then_some(game.think))
        };
        if self.prompt {
            self.say(&format!("Crab is thinking{}. stop makes it play now.", most.map_or(String::new(), |ms| format!(", {} at most", time_text(ms)))));
        }
        let turn = TurnRequest { time, default_ms: 5_000, arrived: std::time::Instant::now(), seed: rand::random(), threads: None, rack_model: None, conditional: true };
        let (table, out, prompt, color) = (self.table.clone(), self.out.clone(), self.prompt, self.color);
        self.e.position = Some(pos);
        let started = self.e.start_turn(turn, move |played| {
            let mut table = open_up(&table);
            let Some(game) = table.as_mut() else { return };
            if let Some(why) = played.error {
                emit(&out, &format!("error: the turn failed: {why:#}"));
            }
            let (mv, before) = (Move::of(played.action, played.score), *game.board());
            game.charge(played.clock.elapsed);
            if let Err(why) = game.play(mv) {
                emit(&out, &format!("error: x-crab-internal Crab's move could not be played: {why:#}"));
            }
            game.start_clock();
            game.thinking = false;
            let mut text = format!("{}.\n", says("Crab", &mv.hidden().told(&before)));
            if played.trace.contains(super::NO_LAST_MOVE) {
                text += &format!("{}\n", super::LAST_MOVE_UNKNOWN);
            }
            text += &if prompt { game.screen(color) } else { game.view().last().map_or(String::new(), |t| board(&t.before)) };
            if let Some(result) = game.result() {
                text += &format!("\n{result}");
                if prompt {
                    text += AFTER;
                }
            }
            drop(table);
            emit(&out, &text);
            if prompt {
                ask(&out);
            }
        });
        // What the console holds meanwhile has no tiles of Crab's in it.
        self.e.position = blind;
        if let Err(e) = started {
            if let Some(game) = open_up(&self.table).as_mut() {
                game.thinking = false;
            }
            return Err(e);
        }
        if self.prompt {
            self.owed = true;
        } else {
            self.e.finish();
            self.sync();
        }
        Ok(())
    }

    fn undo(&mut self) -> Result<()> {
        let mut table = open_up(&self.table);
        let Some(game) = table.as_mut() else {
            drop(table);
            let before = self.trail.pop().context("there is no turn to take back")?;
            self.e.position = Some(before);
            return self.show();
        };
        ensure!(self.e.cursor + 1 >= self.e.game.len(), "this is an earlier turn. goto end first, then undo");
        let told = game.undo()?;
        drop(table);
        self.sync();
        self.say(&told);
        self.show()?;
        self.crab_moves()
    }

    fn challenge(&mut self) -> Result<()> {
        let at = super::siu::arrived();
        let data = self.e.data()?;
        let mut table = open_up(&self.table);
        let game = table.as_mut().context("no game: new starts one, load opens one")?;
        ensure!(self.e.cursor + 1 >= self.e.game.len(), "this is an earlier turn. goto end first, then challenge");
        let mut next = game.clone();
        next.stop_clock(at);
        let turns = next.len();
        let told = next.challenge(&data.kwg)?;
        // The clock runs on, unless the turn is over.
        if next.len() == turns {
            next.clock = game.clock;
            next.resume_clock(game);
        } else {
            next.start_clock();
        }
        let result = next.result();
        *game = next;
        drop(table);
        self.sync();
        self.say(&told);
        self.show()?;
        if let Some(result) = result {
            self.say(&result);
        }
        self.crab_moves()
    }

    fn resign(&mut self) -> Result<()> {
        let mut table = open_up(&self.table);
        let game = table.as_mut().context("no game: new starts one")?;
        let seat = game.crab.map_or(game.seat(), |c| 1 - c);
        game.resign(seat)?;
        let result = game.result().unwrap_or_default();
        drop(table);
        self.sync();
        self.show()?;
        self.say(&result);
        Ok(())
    }

    fn load(&mut self, rest: &str) -> Result<()> {
        ensure!(!rest.is_empty(), "load which game? load friday.gcg");
        if let Some(cgp) = rest.strip_prefix("cgp ") {
            self.position(cgp)?;
            return self.show();
        }
        let name = rest.trim_matches(['"', '\'']);
        let path = [name.to_string(), format!("{name}.gcg")].into_iter().find(|p| Path::new(p).is_file());
        let text = super::source::read(path.as_deref().unwrap_or(name))?;
        let text = text.trim_start_matches('\u{feff}').trim_start();
        let first = text.lines().next().unwrap_or("");
        if super::source::is_cgp(first) {
            self.position(first)?;
            return self.show();
        }
        self.e.load_gcg_text(text, None)?;
        let mut game = Game::of_turns(text, &self.e.game, &self.e.data()?.lexicon, rand::random())?;
        game.file = path.map(PathBuf::from);
        self.trail.clear();
        self.say(&format!("loaded {} turns", self.e.game.len() - 1));
        // A game that Crab was following goes on where it was; another one
        // opens at its first turn.
        let against = game.crab.is_some();
        let goes_on = against || game.hand && !game.is_over();
        self.seen = if goes_on { 0 } else { game.version };
        game.start_clock();
        *open_up(&self.table) = Some(game);
        self.sync();
        self.show()?;
        if goes_on && !against {
            self.say("The game goes on. Type the next move.");
            return Ok(());
        }
        if goes_on {
            self.say("Your game against Crab goes on.");
            return self.crab_moves();
        }
        if self.prompt {
            self.say("next and prev step through the game, sheet shows the scores, review looks for better moves.");
        }
        Ok(())
    }

    fn save(&mut self, line: &str, rest: &str, asked: &Option<String>) -> Result<()> {
        let name = rest.trim_matches(['"', '\'']);
        let with = |ext: &str| if Path::new(name).extension().is_some() { PathBuf::from(name) } else { PathBuf::from(format!("{name}.{ext}")) };
        let free = |stem: &str, ext: &str| (1..).map(|k| PathBuf::from(format!("{stem}-{k}.{ext}"))).find(|p| !p.exists()).expect("a free name");
        let game = open_up(&self.table).clone();
        let (path, text) = match &game {
            Some(game) if game.len() == 0 => bail!("no turn has been played yet, so there is nothing to save"),
            Some(game) => (if name.is_empty() { game.file.clone().unwrap_or_else(|| free("crab-game", "gcg")) } else { with("gcg") }, game.gcg()),
            None => {
                let pos = self.e.position().map_err(|_| anyhow!("there is nothing to save yet: new starts a game"))?;
                (if name.is_empty() { free("crab-position", "cgp") } else { with("cgp") }, pos.cgp_with(&self.e.lexicon_here()) + "\n")
            }
        };
        let taken = path.exists() && game.as_ref().is_none_or(|g| g.file.as_ref() != Some(&path));
        if !self.once(line, asked, taken, &format!("{} exists. To replace it, type the same line again.", path.display())) {
            return Ok(());
        }
        let example = if cfg!(windows) { "save C:\\games\\friday.gcg" } else { "save /tmp/friday.gcg" };
        std::fs::write(&path, text).map_err(|e| anyhow!("cannot write {}: {e}. Name another folder, as in {example}", path.display()))?;
        let full = std::path::absolute(&path).unwrap_or_else(|_| path.clone());
        self.say(&format!("Saved in {}", full.display()));
        if game.is_some_and(|g| g.crab.is_some() && !g.is_over()) {
            self.say("The file has Crab's tiles in it, so that the game can go on.");
        }
        if let Some(game) = open_up(&self.table).as_mut() {
            game.saved = Some(game.version);
            game.file = Some(path);
        }
        Ok(())
    }

    // ---- study ----

    fn gen_moves(&mut self, args: &[&str]) -> Result<()> {
        let n = args.first().and_then(|a| a.parse().ok()).unwrap_or(15);
        let pos = self.e.position()?.clone();
        let data = self.e.data()?;
        let rows = pos.listing(&data.kwg, &data.klv, n)?;
        let mut s = String::from("  #  move                 score  equity  leave\n");
        for (i, c) in rows.iter().enumerate() {
            let mut leave = pos.racks()[0];
            for (k, u) in leave.iter_mut().zip(c.action.consumed()) {
                *k -= u;
            }
            s += &format!("{:>3}  {:<20} {:>5} {:>7.2}  {}\n", i + 1, gcg_move(c.action, &pos.board), c.score, c.prior, rack_text(&leave));
        }
        self.say(s.trim_end());
        remember(&self.picks, &pos, rows.iter().map(|c| (c.action, c.score)).collect());
        Ok(())
    }

    fn sim(&mut self, name: &str, args: &[&str]) -> Result<()> {
        let pos = self.e.position()?;
        // A partial rack is refused first, as on every interface.
        pos.whole_rack()?;
        let bag = pos.bag()?;
        ensure!(name != "endgame" || bag == 0, "endgame needs an empty bag (bag {bag})");
        ensure!(name != "peg" || (1..=7).contains(&bag), "peg needs one to seven tiles in the bag (bag {bag})");
        let mut req = Request { multipv: self.multipv, interval_ms: self.interval, movetime: self.tlim, ..Request::default() };
        let mut i = 0;
        while i < args.len() {
            match args[i] {
                "worlds" | "iterations" => { req.worlds = Some(args.get(i + 1).context("worlds N")?.parse()?); i += 2; }
                "multipv" | "top" => { req.multipv = args.get(i + 1).context("multipv N")?.parse()?; i += 2; }
                "movetime" | "ms" => { req.movetime = Some(args.get(i + 1).context("movetime MS")?.parse()?); i += 2; }
                "seed" => { req.seed = args.get(i + 1).context("seed N")?.parse()?; i += 2; }
                "only" | "also" => {
                    let also = args[i] == "also";
                    i += 1;
                    while i < args.len() && !matches!(args[i], "worlds" | "multipv" | "movetime" | "seed" | "only" | "also") {
                        let m = if args[i].contains('.') || args[i] == "pass" || args[i].starts_with('-') || args.get(i + 1).is_none() {
                            args[i].to_string()
                        } else {
                            i += 1;
                            format!("{} {}", args[i - 1], args[i])
                        };
                        if also { req.also.push(m) } else { req.moves.push(m) }
                        i += 1;
                    }
                }
                n if n.parse::<u64>().is_ok() => { req.movetime = Some(n.parse()?); i += 1; }
                t if unit_ms(t).is_some() => { req.movetime = unit_ms(t); i += 1; }
                other => bail!("unknown sim option {other}"),
            }
        }
        if name == "infinite" {
            req.movetime = None;
            req.worlds = None;
        }
        let limited = req.movetime.is_some() || req.worlds.is_some();
        let top = req.multipv;
        // `also` moves are shown wherever they rank.
        let data = self.e.data()?;
        let also = req.also.iter().map(|m| pos.find_move(m, &data.kwg).map(|x| x.0)).collect::<Result<Vec<_>>>()?;
        let (sink, picks, prompt) = (self.out.clone(), self.picks.clone(), self.prompt);
        if prompt {
            self.say(if limited { "analysing; type stop to end it now" } else { "analysing; type stop to end" });
        }
        let model = self.e.rack_model;
        self.e.analyse(req, move |r, pos, who| {
            let mut t = super::searched_line(r, who) + &format::table(r, pos, top, &also) + &super::under_table(r, pos, model);
            if r.stop.is_some() {
                t += &format!("best: {}", gcg_move(r.lines[0].action, &pos.board));
                remember(&picks, pos, r.lines.iter().map(|l| (l.action, l.score)).collect());
            }
            emit(&sink, &t);
            if prompt && r.stop.is_some() {
                ask(&sink);
            }
        })?;
        if self.prompt {
            self.owed = true;
        } else if limited {
            // A script waits for a timed analysis before its next line.
            if let Some(r) = self.e.running.take() {
                let _ = r.handle.join();
            }
        } else {
            self.say("analysing; type stop to end");
        }
        Ok(())
    }

    /// The best moves for the rack on the board, said for a player: what to
    /// play, what it keeps, how often it wins.
    fn hint(&mut self, args: &[&str]) -> Result<()> {
        let (mut ms, mut n) = (3_000, 3);
        for a in args {
            match (unit_ms(a), a.parse::<usize>()) {
                (Some(t), _) => ms = t,
                (None, Ok(k)) if k > 0 => n = k,
                _ => bail!("hint [T] [N], as in hint 10s 5"),
            }
        }
        ensure!(self.e.position.is_some(), "no-position: type new to start a game");
        self.e.position()?.whole_rack()?;
        let req = Request { movetime: Some(ms), multipv: n, interval_ms: 60_000, ..Request::default() };
        let (sink, picks, prompt) = (self.out.clone(), self.picks.clone(), self.prompt);
        if prompt {
            self.say(&format!("Crab looks at these tiles for {}.", time_text(ms)));
        }
        let model = self.e.rack_model;
        self.e.analyse(req, move |r, pos, _| {
            if r.stop.is_none() {
                return;
            }
            let end = r.phase == crab_core::player::analysis::Phase::Endgame;
            let mut s = String::new();
            for (i, l) in r.lines.iter().take(n).enumerate() {
                let keeps = if l.leave == [0; 27] { "keeps nothing".to_string() } else { format!("keeps {}", rack_text(&l.leave)) };
                let worth = match l.worlds {
                    0 => String::new(),
                    _ if end => format!("ends {:+.0}", l.spread),
                    _ => format!("wins {:.0}%", l.win * 100.),
                };
                s += &format!("{:>3}  {:<18} {:>4}  {keeps:<13} {worth}\n", i + 1, gcg_move(l.action, &pos.board), l.score);
            }
            remember(&picks, pos, r.lines.iter().map(|l| (l.action, l.score)).collect());
            s += &super::under_table(r, pos, model);
            if prompt {
                s += "commit 1 plays the first of them.";
            }
            emit(&sink, &s);
            if prompt {
                ask(&sink);
            }
        })?;
        if self.prompt {
            self.owed = true;
        } else {
            self.e.finish();
        }
        Ok(())
    }

    /// `play`: the engine's own move for the position, with its reason. It
    /// stays off the board.
    fn crab_shows(&mut self, args: &[&str]) -> Result<()> {
        let time = play_clock(args)?;
        let pos = self.e.position()?.clone();
        pos.whole_rack()?;
        // The shell takes a command when it is ready for it, so
        // loading comes first and the clock starts after it.
        load(&mut self.e, &self.out);
        let turn = TurnRequest { time, default_ms: 5_000, arrived: std::time::Instant::now(), seed: 1, threads: None, rack_model: None, conditional: true };
        let (sink, picks, prompt) = (self.out.clone(), self.picks.clone(), self.prompt);
        if prompt {
            self.say("thinking; type stop to play the best move so far");
        }
        self.e.start_turn(turn, move |played| {
            if let Some(why) = played.error {
                emit(&sink, &format!("error: the turn failed: {why:#}"));
            }
            remember(&picks, &pos, vec![(played.action, played.score)]);
            emit(&sink, &format!(
                "{} plays {} for {}\n  {}\n  {}{}",
                played.player.0, gcg_move(played.action, &pos.board), played.score, played.trace, played.clock.prose(),
                if played.trace.contains(super::NO_LAST_MOVE) { format!("\n{}", super::LAST_MOVE_UNKNOWN) } else { String::new() }
            ));
            if prompt {
                ask(&sink);
            }
        })?;
        if self.prompt {
            self.owed = true;
        } else {
            // A script waits for the turn before its next line.
            self.e.finish();
        }
        Ok(())
    }

    // ---- settings ----

    fn set(&mut self, key: &str, value: &str) -> Result<()> {
        const USE: &str = "set threads N | rackmodel MODEL | multipv N | interval MS | tlim S | lexicon NAME | engine best|v2|hybrid | time T | rule R | name N | color on|off";
        ensure!(!value.is_empty(), USE);
        let told = match key {
            "threads" => {
                let n = value.parse::<usize>().ok().filter(|n| (1..=256).contains(n)).ok_or_else(|| anyhow!("threads takes 1 to 256, not {value}"))?;
                self.e.threads = n;
                format!("Crab searches with {n} threads.")
            }
            "rackmodel" | "rack-model" => {
                self.e.rack_model = super::select_rack_model(super::rack_model(value)?);
                format!("The rack model is {}.", self.e.rack_model)
            }
            "multipv" => {
                self.multipv = value.parse()?;
                format!("sim shows {} lines.", self.multipv)
            }
            "interval" => {
                self.interval = value.parse()?;
                format!("sim shows its lines every {} ms.", self.interval)
            }
            "tlim" => {
                self.tlim = Some((value.parse::<f64>()? * 1000.) as u64);
                format!("Every sim ends after {value} s.")
            }
            "lexicon" => {
                self.e.use_lexicon(value)?;
                self.wanted = None;
                let name = self.e.lexicon.clone();
                if let Some(game) = open_up(&self.table).as_mut() {
                    game.lexicon = name.clone();
                }
                format!("The word list is {name}.")
            }
            "engine" => {
                self.e.player = match value.to_ascii_lowercase().as_str() {
                    super::BEST => super::BEST.into(),
                    "v2" | "cpu" | super::CHAMPION => super::CHAMPION.into(),
                    "hybrid" | "gpu" | super::HYBRID => super::HYBRID.into(),
                    _ => bail!("engine takes best, v2 or hybrid, not {value}"),
                };
                format!("The engine is {}.", self.e.engine())
            }
            "time" => {
                self.think = duration(value, 1000)?;
                let mut table = open_up(&self.table);
                let on_clock = table.as_ref().is_some_and(|g| g.clock.is_some() && !g.is_over());
                if let Some(game) = table.as_mut() {
                    game.think = self.think;
                }
                format!("Crab takes at most {} a move{}.", time_text(self.think), if on_clock { " in a game without a clock" } else { "" })
            }
            "rule" => {
                let rule = Rule::parse(value)?;
                self.rule = Some(rule);
                if let Some(game) = open_up(&self.table).as_mut() {
                    game.rule = rule;
                }
                format!("The challenge rule is {}: {}.", rule.name(), rule.told())
            }
            "name" => {
                self.name = value.to_string();
                format!("From the next game your name is {value}.")
            }
            "color" | "colour" => {
                self.color = match value.to_ascii_lowercase().as_str() {
                    "on" | "yes" => {
                        window_colors();
                        true
                    }
                    "off" | "no" => false,
                    _ => bail!("color takes on or off, not {value}"),
                };
                format!("Colours are {}.", if self.color { "on" } else { "off" })
            }
            _ => bail!("{USE}"),
        };
        if self.prompt {
            self.say(&told);
        }
        Ok(())
    }

    fn settings(&self) -> Result<()> {
        let rule = open_up(&self.table).as_ref().map(|g| g.rule).or(self.rule).unwrap_or(Rule::Void);
        let rows = [
            ("lexicon", self.e.data().map_or(format!("{}, not loaded yet", self.e.lexicon), |d| format!("{}, from {}", d.lexicon, d.dir))),
            ("engine", self.e.engine().to_string()),
            ("threads", self.e.threads.to_string()),
            ("time", format!("{} for a move of Crab's, in a game without a clock", time_text(self.think))),
            ("rule", format!("{}: {}", rule.name(), rule.told())),
            ("name", self.name.clone()),
            ("color", if self.color { "on".into() } else { "off".into() }),
            ("rackmodel", self.e.rack_model.to_string()),
            ("multipv", format!("{} lines in sim", self.multipv)),
            ("interval", format!("{} ms from one report of sim to the next", self.interval)),
            ("tlim", self.tlim.map_or("no time limit for sim".into(), |ms| format!("{} for every sim", time_text(ms)))),
        ];
        let text: String = rows.iter().map(|(k, v)| format!("  {k:<10} {v}\n")).collect();
        self.say(&format!("{text}To change one, type its name and a value: threads 4"));
        Ok(())
    }
}

/// `5 seconds`, `25 minutes`, `1:30 minutes`, `500 ms`.
fn time_text(ms: u64) -> String {
    let of = |n: u64, what: &str| format!("{n} {what}{}", if n == 1 { "" } else { "s" });
    match ms {
        _ if ms % 1000 != 0 || ms == 0 => format!("{ms} ms"),
        _ if ms % 60_000 == 0 => of(ms / 60_000, "minute"),
        _ if ms > 60_000 => format!("{}:{:02} minutes", ms / 60_000, ms / 1000 % 60),
        _ => of(ms / 1000, "second"),
    }
}

/// What to do when a game is over.
const AFTER: &str = "\nreview goes through your moves, sheet shows every turn, save keeps the game, new starts another.";

fn capital(text: &str) -> String {
    let mut c = text.chars();
    c.next().map_or(String::new(), |f| f.to_uppercase().chain(c).collect())
}

fn turn_header(e: &Engine) -> String {
    let t = &e.game[e.cursor];
    let n = e.game.len() - 1;
    if !t.text.is_empty() {
        format!("turn {}/{}: {} played {}", e.cursor + 1, n, t.before.names[0], t.text)
    } else {
        format!("after the last turn ({n})")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[derive(Clone, Default)]
    struct Paper(Arc<Mutex<Vec<u8>>>);

    impl Write for Paper {
        fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
            self.0.lock().unwrap().extend_from_slice(bytes);
            Ok(bytes.len())
        }
        fn flush(&mut self) -> std::io::Result<()> {
            Ok(())
        }
    }

    /// What the console writes for `lines`, with the free word list.
    fn typed(lines: &[&str]) -> String {
        let _serial = super::super::tests::serial();
        let paper = Paper::default();
        let opts = Options {
            data: Some(concat!(env!("CARGO_MANIFEST_DIR"), "/../data").into()), lexicon: "ENABLE".into(), threads: 1,
            rack_model: super::super::RackBelief::Uniform, player: super::super::CHAMPION.into(), named: true, interval: 0, info: super::super::siu::Info::Quiet, rest: Vec::new(),
        };
        let lines: Vec<String> = lines.iter().map(|l| l.to_string()).collect();
        serve(Box::new(lines.into_iter()), &opts, Arc::new(Mutex::new(Box::new(paper.clone()))), false).unwrap();
        String::from_utf8(paper.0.lock().unwrap().clone()).unwrap()
    }

    #[test]
    fn a_game_against_crab_from_new_to_load() {
        let dir = tempfile::tempdir().unwrap();
        let file = dir.path().join("a game.gcg");
        let (save, load) = (format!("save \"{}\"", file.display()), format!("load \"{}\"", file.display()));
        let text = typed(&["new first time 60ms seed 5", "gen 3", "commit 2", "gen 1", "commit 1", "sheet", "goto 3", "gen 1", "goto end", "undo", "gen 1", "commit", &save, &load, "hint 60ms", "resign"]);
        assert!(!text.contains("error:"), "{text}");
        assert_eq!(text.matches("Crab plays ").count() + text.matches("Crab exchanges ").count(), 3, "{text}");
        assert!(text.contains("loaded 4 turns") && text.contains("Your game against Crab goes on.") && text.contains("You gave up. Crab wins."), "{text}");
        // Crab's tiles are in the file and nowhere on the screen.
        let gcg = std::fs::read_to_string(&file).unwrap();
        let racks: Vec<&str> = gcg.lines().filter_map(|l| l.strip_prefix(">Crab: ").or(l.strip_prefix("#rack2 "))?.split_whitespace().next()).collect();
        assert_eq!(racks.len(), 3, "{gcg}");
        let before_the_end = &text[..text.find("You gave up").unwrap()];
        let last = before_the_end.rfind("to move").unwrap();
        assert!(racks.iter().all(|r| !before_the_end[..last].contains(r)), "{racks:?}\n{text}");
    }

    #[test]
    fn a_game_entered_by_hand_and_a_wrong_word() {
        let text = typed(&[
            "new hand Ann Bob", "rack CATXYZQ", "8g catx", "challenge", "ex 3", "8G CAT", "rack 5", "chalenge", "help chalenge", "help new", "8G", "nonsense", "cgp", "undo", "undo", "sheet",
        ]);
        for want in ["CATX is not in ENABLE. challenge takes", "Ann takes the tiles back", "did you mean challenge?", "did you mean help challenge?", "new hand Ann Bob", "unknown command nonsense", "Taken back: Bob exchanges 3 tiles", "8G CATX (off)"] {
            assert!(text.contains(want), "{want}:\n{text}");
        }
        // With no game there is a way to one.
        assert!(typed(&["commit 8D WORD"]).contains("type new to start a game"));
    }

    #[test]
    fn every_command_has_a_page_and_every_page_a_command() {
        let more = more();
        for page in help::PAGES {
            assert_eq!(canonical(page.0), Some(page.0));
            assert!(help::all(&more).contains(page.0) && page.2.lines().all(|l| l.chars().count() <= 80), "{}", page.0);
        }
        // The short forms of 0.1.0.
        for (word, name) in [("n", "next"), ("p", "prev"), ("s", "show"), ("g", "gen"), ("r", "rack"), ("an", "sim"), ("co", "commit"), ("lo", "load"), ("go", "goto"), ("add", "commit"), ("bot", "play"), ("isready", "ready"), ("q", "quit")] {
            assert_eq!(canonical(word), Some(name), "{word}");
        }
        assert!(help::start(&more).lines().count() <= 28);
    }
}
