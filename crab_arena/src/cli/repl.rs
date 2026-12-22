//! The interactive shell, in the style of Macondo's and MAGPIE's consoles.
use super::{Engine, Options, Request, Sink, emit, format, position::{Position, gcg_move, rack_text}, siu::Lines};
use anyhow::{Context, Result, anyhow, bail, ensure};

const HELP: &str = "commands (any unambiguous prefix works for the long names):
  cgp <CGP>                set the position (mover's rack first)
  load <file.gcg|CGP>      load a game; then goto/next/prev move through it
  goto <n>|start|end       position before turn n (1-based); also: turn <n>
  next / n, prev / p       step through a loaded game
  rack <TILES>             set the mover's rack
  opp kept|drawn|known <TILES>
                           pin tiles of the opponent's rack: kept through their last
                           move, drawn after it, or held either way (no tiles: unpin)
  opp clear, opp           unpin all; show what is pinned. A new position unpins
  show / s                 the board, racks, scores and bag
  gen [n]                  the static top n by score plus leave
  sim [ms] [worlds N] [multipv N] [only M ...] [also M ...]
                           anytime analysis; without a limit it runs until `stop`
  analyze, infinite        the same; `infinite` never stops on its own
  endgame [ms], peg [ms]   the same analysis, named for the bag it needs
  stop                     end the running analysis and print its result
  play [ms]                the champion's move (crab-deep-v2) with ms to think
  commit <move>            play a move on the board (8D.WORD, 8D WORD, ex.ABC, pass)
  set threads N | rackmodel uniform|racknet|bayesian[:T] | multipv N | interval MS
  -threads N, -tlim S      MAGPIE-style settings
  quit / exit";

pub fn run(opts: &Options, out: Sink) -> Result<()> {
    emit(&out, &format!("crab {} (champion {}), lexicon {} unless a position names one. Type help.", super::VERSION, super::CHAMPION, opts.lexicon));
    serve(super::siu::stdin_lines(), opts, out, true)
}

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
        e.warm();
        e.resolve_racknet();
        let (json, top) = (self.json, self.top);
        let sink = out.clone();
        let req = Request { start: std::time::Instant::now(), ..self.req };
        e.start_analysis(req, move |r, pos, _who| {
            if json {
                let kind = if r.stop.is_some() { "bestmove" } else { "info" };
                let mut v = format::json_report(r, pos, top, &[], kind);
                v["protocol_version"] = serde_json::json!(super::json::PROTOCOL_VERSION);
                emit(&sink, &v.to_string());
            } else {
                emit(&sink, &format::table(r, pos, top, &[]));
            }
        })?;
        e.finish();
        Ok(())
    }
}

fn board(pos: &Position) -> String {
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

fn command(name: &str, word: &str) -> bool {
    // An unambiguous prefix of a long command, or the short alias.
    word.len() >= 2 && name.starts_with(word) || name == word
}

pub fn serve(lines: Lines, opts: &Options, out: Sink, prompt: bool) -> Result<()> {
    let mut e = Engine::new(opts);
    let mut multipv = 8usize;
    let mut interval = 1000u64;
    let mut tlim: Option<u64> = None;
    let say = |t: &str| emit(&out, t);
    if prompt {
        print!("crab> ");
        let _ = std::io::Write::flush(&mut std::io::stdout());
    }
    for line in lines {
        let line = line.trim().to_string();
        let words: Vec<&str> = line.split_whitespace().collect();
        let Some(&cmd) = words.first() else { continue };
        let args = &words[1..];
        let rest = line[cmd.len()..].trim();
        let result: Result<()> = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            if matches!(cmd, "quit" | "exit" | "q") {
                e.stop();
                return Err(anyhow::anyhow!("quit"));
            }
            if cmd == "stop" {
                e.stop();
                return Ok(());
            }
            ensure!(!e.busy() || matches!(cmd, "help" | "show" | "s"), "an analysis is running: type stop first");
            match cmd {
                "help" | "h" | "?" => say(HELP),
                "cgp" => {
                    e.set_cgp(rest)?;
                    for what in &e.position()?.ignored { say(&format!("note: ignored {what}")); }
                    say(&board(e.position()?));
                }
                "position" => { e.set_cgp(rest.strip_prefix("cgp ").unwrap_or(rest))?; say(&board(e.position()?)); }
                c if command("load", c) => {
                    if let Some(cgp) = rest.strip_prefix("cgp ") {
                        e.set_cgp(cgp)?;
                    } else {
                        let text = super::position::read_gcg(rest)?;
                        e.load_gcg_text(&text, None)?;
                        say(&format!("loaded {} turns", e.game.len() - 1));
                    }
                    say(&board(e.position()?));
                }
                c if command("goto", c) || c == "turn" => {
                    let target = match args.first().copied() {
                        Some("start") => 0,
                        Some("end") => e.game.len().saturating_sub(1),
                        Some(n) => n.parse::<usize>()?.saturating_sub(1),
                        None => bail!("goto <n>|start|end"),
                    };
                    e.goto(target)?;
                    say(&turn_header(&e));
                    say(&board(e.position()?));
                }
                "n" | "next" => { e.goto(e.cursor + 1)?; say(&turn_header(&e)); say(&board(e.position()?)); }
                "p" | "prev" | "previous" => { e.goto(e.cursor.saturating_sub(1))?; say(&turn_header(&e)); say(&board(e.position()?)); }
                c if command("rack", c) || c == "r" => {
                    let rack = super::position::parse_rack(args.first().context("rack <TILES>")?)?;
                    let pos = e.position()?.with_rack(rack)?;
                    e.position = Some(pos);
                    say(&board(e.position()?));
                }
                "opp" => {
                    match args {
                        [] => {}
                        ["clear"] => e.set_pins("", "", "")?,
                        [which @ ("kept" | "drawn" | "known"), tiles @ ..] if tiles.len() <= 1 => e.set_pin(which, tiles.first().copied().unwrap_or(""))?,
                        _ => bail!("opp kept|drawn|known <TILES>, opp clear, or opp"),
                    }
                    say(&format!("Opp rack: {}", e.position()?.opponent_summary().unwrap_or_else(|| "nothing pinned".into())));
                }
                "show" | "s" => {
                    say(&board(e.position()?));
                    if let Ok(d) = e.data() {
                        say(&format!("word lists {} from {}", d.lexicon, d.dir));
                    }
                }
                c if command("gen", c) || command("generate", c) || c == "g" => {
                    let n = args.first().and_then(|a| a.parse().ok()).unwrap_or(15);
                    let pos = e.position()?.clone();
                    let data = e.data()?;
                    let rows = pos.listing(&data.kwg, &data.klv, n)?;
                    let mut s = String::from("  #  move                 score  equity  leave\n");
                    for (i, c) in rows.iter().enumerate() {
                        let mut leave = pos.racks()[0];
                        for (k, u) in leave.iter_mut().zip(c.action.consumed()) { *k -= u; }
                        s += &format!("{:>3}  {:<20} {:>5} {:>7.2}  {}\n", i + 1, gcg_move(c.action, &pos.board), c.score, c.prior, rack_text(&leave));
                    }
                    say(s.trim_end());
                }
                c if c == "sim" || command("simulate", c) || command("analyze", c) || c == "infinite" || c == "endgame" || c == "peg" => {
                    let pos = e.position()?;
                    // A partial rack is refused first, as on every interface.
                    pos.whole_rack()?;
                    let bag = pos.bag()?;
                    if c == "endgame" { ensure!(bag == 0, "endgame needs an empty bag (bag {bag})"); }
                    if c == "peg" { ensure!((1..=7).contains(&bag), "peg needs one to seven tiles in the bag (bag {bag})"); }
                    let mut req = Request { multipv, interval_ms: interval, movetime: tlim, ..Request::default() };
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
                            other => bail!("unknown sim option {other}"),
                        }
                    }
                    if c == "infinite" { req.movetime = None; req.worlds = None; }
                    let limited = req.movetime.is_some() || req.worlds.is_some();
                    let top = req.multipv;
                    // `also` moves are shown wherever they rank.
                    let data = e.data()?;
                    let pos = e.position()?;
                    let also = req.also.iter().map(|m| pos.find_move(m, &data.kwg).map(|x| x.0)).collect::<Result<Vec<_>>>()?;
                    let sink = out.clone();
                    e.start_analysis(req, move |r, pos, _who| {
                        let mut t = format::table(r, pos, top, &also);
                        if r.stop.is_some() {
                            t += &format!("best: {}", gcg_move(r.lines[0].action, &pos.board));
                        }
                        emit(&sink, &t);
                    })?;
                    if !prompt && limited {
                        // A script waits for a timed analysis before its next line.
                        if let Some(r) = e.running.take() {
                            let _ = r.handle.join();
                        }
                    } else {
                        say(if limited { "analysing" } else { "analysing; type stop to end" });
                    }
                }
                "play" | "bot" => {
                    let ms = args.first().and_then(|a| a.parse().ok()).unwrap_or(5_000);
                    let pos = e.position()?.clone();
                    let threads = e.threads;
                    let (action, score, trace) = e.champion_turn(ms, 1, true)?;
                    // After the turn, which a failed GPU leaves to crab-deep-v2.
                    let who = e.turn_player(threads)?.0;
                    say(&format!("{who} plays {} for {score}\n  {trace}", gcg_move(action, &pos.board)));
                }
                c if command("commit", c) || c == "add" => {
                    let pos = e.position()?.clone();
                    let (action, points) = pos.find_move(rest, &e.data()?.kwg)?;
                    e.position = Some(pos.play(action, points));
                    e.game.clear();
                    say(&board(e.position()?));
                }
                "set" => match args {
                    ["threads", n] => e.threads = n.parse()?,
                    ["rackmodel" | "rack-model", m] => e.rack_model = super::select_rack_model(super::rack_model(m)?),
                    ["multipv", n] => multipv = n.parse()?,
                    ["interval", n] => interval = n.parse()?,
                    ["tlim", n] => tlim = Some((n.parse::<f64>()? * 1000.) as u64),
                    _ => bail!("set threads N | rackmodel MODEL | multipv N | interval MS | tlim S"),
                },
                "-threads" => e.threads = args.first().context("-threads N")?.parse()?,
                "-tlim" => tlim = Some((args.first().context("-tlim S")?.parse::<f64>()? * 1000.) as u64),
                other => bail!("unknown command {other}; type help"),
            }
            Ok(())
        }))
        .unwrap_or_else(|p| Err(anyhow::anyhow!("x-crab-internal {}", super::panic_text(&*p))));
        match result {
            Err(err) if err.to_string() == "quit" => break,
            Err(err) => say(&format!("error: {err:#}")),
            Ok(()) => {}
        }
        if prompt {
            print!("crab> ");
            let _ = std::io::Write::flush(&mut std::io::stdout());
        }
    }
    // Piped scripts: let a running analysis finish rather than cut it.
    e.finish();
    Ok(())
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
