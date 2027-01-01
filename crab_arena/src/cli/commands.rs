//! Everything the engine does, one line in a terminal each: `crab gen`,
//! `sim`, `endgame`, `peg`, `infer`, `play`, `selfplay`, `review`, `check`,
//! `anagram`, `show` and `help`. The searches and their JSON are those of
//! SIU, NDJSON and `crab analyze`, so every way in gives the same answers.
use super::{
    Data, Engine, Options, Request, Sink, TurnRequest, clock, emit, format,
    game::{Game, Move, Rule},
    json as wire, peg,
    position::{self, Position, Turn, gcg_move, parse_rack, rack_text, siu_move},
    repl, siu, source,
};
use anyhow::{Context, Result, anyhow, bail, ensure};
use crab_core::{
    movegen::{Action, Kwg},
    player::analysis::Report,
    referee::{Board, Placed, Tile, score},
};
use serde_json::{Value, json};
use std::{
    cell::RefCell,
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
        mpsc::RecvTimeoutError,
    },
    time::{Duration, Instant},
};

/// The exit code of `crab check` when a word is not valid.
const NOT_A_WORD: i32 = 5;
/// The exit code of a review ended by Ctrl-C.
const INTERRUPTED: i32 = 130;

/// One command's help.
struct Page {
    name: &'static str,
    /// What `crab help` says of it.
    line: &'static str,
    usage: &'static str,
    /// Its options, one a line; may be empty.
    options: &'static str,
    /// A line that works when copied.
    example: &'static str,
}

/// The options every command that reads a position takes.
const WHERE: &str = "POSITION is one of
  \"BOARD RACK/ SCORES 0\"    a CGP, in quotes
  game.gcg --turn N         the position before turn N of a game
  https://woogles.io/game/ID --turn N
  -                         either of the first two, from standard input
  --rack TILES              the mover's rack, when the game does not record all of it
  --opp-known TILES         tiles the opponent holds; --opp-kept: kept through their
                            last move; --opp-drawn: drawn after it";

const SHARED: &str = "  --lexicon NAME            NWL23 unless the position names one; this one wins
  --threads N               one a core unless given
  --json                    one JSON object a line";

/// `crab help`, in this order; an empty line starts a group, named by `line`.
const PAGES: &[Page] = &[
    Page { name: "", line: "Look at a position", usage: "", options: "", example: "" },
    Page {
        name: "gen", line: "the best moves by score and leave, at once",
        usage: "crab gen POSITION [--top N] [--json]",
        options: "@where\n  --top N                   how many moves (15)\n@shared",
        example: "crab gen \"15/15/15/15/15/15/15/15/15/15/15/15/15/15/15 AEINRST/ 0/0 0\"",
    },
    Page {
        name: "sim", line: "search a position: win chance and spread of the best moves",
        usage: "crab sim POSITION [--movetime 10s] [--top N] [--moves M,M] [--also M,M] [--json]",
        options: "@where
  --movetime TIME           how long: 10s, 1m, or milliseconds (10s)
  --infinite                until Ctrl-C
  --worlds N                until the best move has N samples
  --top N                   how many moves to show (5)
  --moves 8D.WORD,ex.ABC    only these moves; --also adds moves to Crab's own list
  --progress                show the table every second
  --plies N, --width N, --seed N
@shared",
        example: "crab sim \"15/15/15/15/15/15/15/15/15/15/15/15/15/15/15 AEINQT?/ 0/0 0\" --movetime 5s",
    },
    Page {
        name: "endgame", line: "solve a position with an empty bag",
        usage: "crab endgame POSITION [--movetime 10s] [--top N] [--json]",
        options: "@where\n  --movetime TIME           at most this long: 10s, 1m (30s); it ends once proved\n  --top N                   how many moves to show (5)\n  --moves M,M               only these moves\n@shared",
        example: "crab endgame \"JUN2OILED1B3/1PARENTAL2R3/4I3KORAI2/4G2V3W3/4H2E3N3/EIGHTEEN7/4V1DUCI5/GLAMOR1E2T4/1I2S2STEROID1/1FA7U1FAN/1ED7S4/1WO7T4/MAZELtOv1OY4/AYE6N5/X7TORQUES ABP/ 384/405 0\" --top 4",
    },
    Page {
        name: "peg", line: "one to seven tiles in the bag: wins, draws and losses over every draw",
        usage: "crab peg POSITION [--movetime 30s] [--top N] [--outcomes] [--json]",
        options: "@where
  --movetime TIME           at most this long: 10s, 1m (30s); it ends once done
  --top N                   how many moves to show (10)
  --moves M,M               only these moves; --also adds moves to Crab's own list
  --outcomes                the best move's result for each tile you may draw
@shared",
        example: "crab peg \"11QUID/11U3/8JIAOS2/POGEY2C3T3/4ASTHENIA1T1/RYU4U5W1/1ODEA1ARF4I1/1MOLDABLE2V1N1/7sHOOING1/9Z1L1EL/9O1E2I/FAKER2M1N1R2T/3WEBPAGEs3T/7R6E/7C6N DEENORS/ 361/402 0\" --top 4",
    },
    Page {
        name: "infer", line: "what the opponent's last move says about their rack",
        usage: "crab infer POSITION [--top N] [--json]",
        options: "@where
  --top N                   how many leaves to show (15)
  --rack-model bayesian[:T]|racknet
@shared
A CGP must name the last move: -lm 8D.WORD 20",
        example: "crab infer \"15/12N2/11TO2/11EW2/9EME3/9GID3/7K1OX4/7O2E4/7JEER4/6TIRL5/15/15/15/15/15 AAEEQST/ 65/95 0 -lm M2.NOW 21\" --top 8",
    },
    Page {
        name: "show", line: "draw the board, or list a game's turns",
        usage: "crab show POSITION | crab show game.gcg",
        options: "@where\n@shared",
        example: "crab show \"15/15/15/15/15/15/15/3RETINAS5/15/15/15/15/15/15/15 AEINRST/ 0/64 0\"",
    },
    Page {
        name: "analyze", line: "as sim, with the options of Crab 0.1.0",
        usage: "crab analyze --cgp \"...\" | --gcg FILE --turn N [--movetime MS] [--json]",
        options: "  --worlds N, --multipv N, --moves \"8D.WORD,ex.ABC\", --show N, --width N,\n  --seed N, --interval MS, --max-level N, --opp-kept, --opp-drawn, --opp-known TILES",
        example: "crab analyze --cgp \"15/15/15/15/15/15/15/15/15/15/15/15/15/15/15 AEINRST/ 0/0 0\" --movetime 3000",
    },
    Page { name: "", line: "Whole games", usage: "", options: "", example: "" },
    Page {
        name: "review", line: "go through a game: the best moves, what each played move cost, a summary",
        usage: "crab review GAME [--movetime 5s] [--player NAME] [--json]",
        options: "GAME is a GCG file, a woogles.io address, or - for standard input.
To try it without a game of your own, make one first: crab selfplay --out game.gcg
  --movetime TIME           time for each turn: 10s, 1m (5s)
  --player NAME             only this player's turns; also 1 or 2 for who went first or second
  --from N, --to N          only these turns
  --top N                   how many of the best moves to show at each turn (3)
@shared
Ctrl-C ends the review with the summary of the turns done.
A cost is what the played move loses against Crab's best one: in win chance, and in
expected final spread. Small mistakes cost 1% or more, medium ones 4%, large ones 10%.",
        example: "crab review game.gcg --movetime 2s",
    },
    Page {
        name: "play", line: "the console with a new game; with a position, Crab's own move",
        usage: "crab play [first|second] [time 10s] [clock 25m] | crab play POSITION [--movetime 5s]",
        options: "Without a position the console opens with a new game; the words after it are those
of the console's `new` command. With a position, Crab's move is printed:
@where
  --movetime TIME           time for the move: 10s, 1m (5s)
  --time T [--inc T]        or a game clock: what is left of it, and what each move adds
@shared",
        example: "crab play \"15/15/15/15/15/15/15/15/15/15/15/15/15/15/15 AEINQT?/ 0/0 0\" --movetime 2s",
    },
    Page {
        name: "selfplay", line: "Crab against itself, each game saved as a GCG file",
        usage: "crab selfplay [--games N] [--movetime 1s] [--seed N] [--out FILE or FOLDER]",
        options: "  --games N                 how many (1)
  --movetime TIME           time for each move: 10s, 1m (1s)
  --seed N                  the tiles of the first game; the next has N+1 (from the clock)
  --out PATH                a .gcg file for one game, or a folder (this one)
  --engine ENGINE, --vs ENGINE
                            who plays first and second in the first game; they take turns
@shared",
        example: "crab selfplay --seed 1 --out game.gcg",
    },
    Page { name: "", line: "Words", usage: "", options: "", example: "" },
    Page {
        name: "check", line: "is each of these a word?",
        usage: "crab check WORD... [--json]",
        options: "@shared\nExit code 0: all are valid; 5: one or more are not.",
        example: "crab check QI ZA ZYX",
    },
    Page {
        name: "anagram", line: "the words in these tiles, ? for a blank",
        usage: "crab anagram TILES [--shorter] [--json]",
        options: "  --shorter                 also words that leave tiles over\n@shared\nA letter a blank stands for is in lower case.",
        example: "crab anagram \"AEINST?\"",
    },
    Page { name: "", line: "Word lists and set-up", usage: "", options: "", example: "" },
    Page {
        name: "fetch", line: "download word lists by name; NWL23 comes by itself when first needed",
        usage: "crab fetch [NAME...] [--again]",
        options: "NAME is NWL23 (when none is given), NWL20, NWL18, CSW24, CSW21, CSW19 or ECWL,
or one of the engine's network files, crab-net, crab-net-2 and racknet.
  --again                   fetch it anew
Exit code 3: a word list could not be had; 4: a network file.",
        example: "crab fetch CSW24",
    },
    Page { name: "lexica", line: "the word lists on this computer", usage: "crab lexica", options: "", example: "crab lexica" },
    Page {
        name: "import", line: "make a word list of your own from a text file",
        usage: "crab import FILE [--name NAME]", options: "FILE has one word a line. Use the list with --lexicon NAME.", example: "crab import words.txt --name CLUB",
    },
    Page {
        name: "leaves", line: "work out leave values for a word list, by fast self-play",
        usage: "crab leaves NAME [--minutes 1..10] [--threads N] [--out FILE]", options: "For a list of your own, made with crab import. It takes 5 minutes unless you say.", example: "crab leaves CLUB",
    },
    Page { name: "doctor", line: "what is installed, what is missing, and what repairs it", usage: "crab doctor [--json]", options: "", example: "crab doctor" },
    Page {
        name: "setup", line: "everything for the best play (setup best), or NVIDIA's libraries or Macondo alone",
        usage: "crab setup best [--yes]\n       crab setup gpu [--yes] [--from DIR]\n       crab setup macondo [--cpu | --gpu | --engine best|v2|hybrid] [--rack-model MODEL] [--undo | --status] [--config FILE]",
        options: "setup best: NWL23, all network files and, for an NVIDIA card, its libraries;\n  then how to start Crab\n  --yes                 accept NVIDIA's terms without being asked\nsetup gpu:\n  --yes                 accept NVIDIA's terms without being asked, for scripts\n  --from DIR            take NVIDIA's packages from a folder instead of the network\nsetup macondo:\n  --cpu, --gpu          always use Crab's CPU or GPU engine in Macondo 1.0\n  --engine best|v2|hybrid\n                        the same by name; best, the best one this computer\n                        can run, is what you get unless you choose\n  --rack-model MODEL    override the rack model (bayesian[:T], racknet, uniform)\n  --undo                switch Macondo back to its own built-in engine\n  --status              show which engine Macondo is configured to use\n  --config FILE         use another Macondo config.yaml path",
        example: "crab setup best",
    },
    Page { name: "", line: "For other programs", usage: "", options: "", example: "" },
    Page { name: "siu", line: "the SIU 0.3 engine protocol on standard input and output", usage: "crab siu [--live [MS]]", options: "  --live [MS]               every game turn shows its moves, win chances and read of the\n                            opponent's tiles while it runs, each second unless given", example: "crab siu --live" },
    Page { name: "json", line: "one JSON command a line in, one JSON object a line out", usage: "crab json", options: "", example: "crab json" },
    Page { name: "bot", line: "the line protocol of match runners: mode time bag cgp", usage: "crab bot", options: "", example: "crab bot" },
];

/// Commands the console takes from here: name, one line, page.
pub const HELP: &[(&str, &str, &str)] = &[
    ("check", "is each of these a word?", "check WORD...\n  whether each word is valid in the current lexicon"),
    ("anagram", "the words in these tiles", "anagram TILES [shorter]\n  words that use every tile, ? for a blank; `shorter` also those that leave tiles over"),
    ("infer", "what the opponent's last move says about their rack", "infer [N]\n  the N likeliest leaves they kept (15), and how likely they hold each tile"),
    ("review", "go through the loaded game and price every move", "review [TIME] [player NAME] [from N] [to N] [top N]\n  TIME for each turn: 10s, 1m (5s). NAME also 1 or 2 for who went first or second.\n  `stop` ends it with the summary of the turns done"),
];

/// Every command's page name, for a name that is not one.
fn page(name: &str) -> Option<&'static Page> {
    PAGES.iter().find(|p| !p.name.is_empty() && p.name == name)
}

fn filled(text: &str) -> String {
    text.replace("@where", WHERE).replace("@shared", SHARED)
}

/// `crab help` (`None`) or `crab help NAME`; `None` for a name that is no
/// command.
pub fn help(name: Option<&str>) -> Option<String> {
    let Some(name) = name else {
        let mut s = format!("crab {}: a crossword game engine\n\n  {:<10}play, load and analyse games in the console\n", super::VERSION, "crab");
        for p in PAGES {
            if p.name.is_empty() {
                s += &format!("\n{}\n", p.line);
            } else {
                s += &format!("  {:<10}{}\n", p.name, p.line);
            }
        }
        s += "
crab help COMMAND shows its options and an example, for instance: crab help review

Options of every command and of the console:
  --lexicon NAME            the word list: NWL23 unless given
  --threads N               one a core unless given
  --engine best|v2|hybrid   best: hybrid, the neural engine on an NVIDIA GPU, where it
                            runs and the word list is NWL23, else v2 on the processor
                            (best unless given; `crab json`: v2)
  --rack-model bayesian[:T]|racknet|uniform
                            how the opponent's tiles are guessed: bayesian also weighs
                            their last move
  --data FOLDER             word lists from there first (several: a;b)
  --weights FILE            the hybrid's network from this file
Exit codes: 0 done, 1 error, 2 wrong use, 3 no such word list, 4 no neural weights,
  5 `crab check`: not a word";
        return Some(s);
    };
    let p = page(name)?;
    let mut s = format!("crab {}: {}\n\nusage: {}\n", p.name, p.line, p.usage);
    if !p.options.is_empty() {
        s += &format!("{}\n", filled(p.options));
    }
    s += &format!("\nexample:\n  {}", filled(p.example));
    Some(s)
}

/// `word` is no command: name the nearest one and exit 2.
pub fn unknown(word: &str) -> ! {
    let near = PAGES.iter().map(|p| p.name).filter(|n| !n.is_empty())
        .map(|n| (apart(n, &word.to_lowercase()), n))
        .min()
        .filter(|(d, n)| *d <= 2 && *d < n.len().min(word.len()));
    eprintln!("crab: error: there is no command {word}.{} Type crab help to see them all", near.map_or(String::new(), |(_, n)| format!(" Did you mean crab {n}?")));
    std::process::exit(2);
}

/// How many letters must be put in, left out, changed or swapped with the
/// next to make one word of the other.
fn apart(a: &str, b: &str) -> usize {
    let (a, b): (Vec<char>, Vec<char>) = (a.chars().collect(), b.chars().collect());
    let mut rows = vec![(0..=b.len()).collect::<Vec<usize>>()];
    for i in 1..=a.len() {
        let mut row = vec![i];
        for j in 1..=b.len() {
            let mut d = (rows[i - 1][j] + 1).min(row[j - 1] + 1).min(rows[i - 1][j - 1] + usize::from(a[i - 1] != b[j - 1]));
            if i > 1 && j > 1 && a[i - 1] == b[j - 2] && a[i - 2] == b[j - 1] {
                d = d.min(rows[i - 2][j - 2] + 1);
            }
            row.push(d);
        }
        rows.push(row);
    }
    rows[a.len()][b.len()]
}

/// Set by Ctrl-C once `on_interrupt` is in place.
static INTERRUPT: AtomicBool = AtomicBool::new(false);

/// From here on the first Ctrl-C asks the running search to end and print
/// what it has. The second ends the program.
fn on_interrupt() {
    fn pressed() {
        if INTERRUPT.swap(true, Ordering::Relaxed) {
            std::process::exit(INTERRUPTED);
        }
    }
    #[cfg(windows)]
    {
        #[link(name = "kernel32")]
        unsafe extern "system" {
            fn SetConsoleCtrlHandler(handler: Option<unsafe extern "system" fn(u32) -> i32>, add: i32) -> i32;
        }
        unsafe extern "system" fn handler(event: u32) -> i32 {
            // CTRL_C_EVENT and CTRL_BREAK_EVENT; a closing window ends it.
            if event > 1 {
                return 0;
            }
            pressed();
            1
        }
        // SAFETY: the handler is a plain function that lives as long as the
        // program, and Windows calls it on a thread of its own.
        unsafe { SetConsoleCtrlHandler(Some(handler), 1) };
    }
    #[cfg(unix)]
    {
        unsafe extern "C" {
            fn signal(number: i32, handler: usize) -> usize;
            fn _exit(code: i32) -> !;
        }
        extern "C" fn handler(_: i32) {
            if INTERRUPT.swap(true, Ordering::Relaxed) {
                // SAFETY: `_exit` may be called from a signal handler.
                unsafe { _exit(INTERRUPTED) };
            }
        }
        let _ = pressed;
        // SAFETY: SIGINT is 2 everywhere; the handler only touches an atomic.
        unsafe { signal(2, handler as extern "C" fn(i32) as usize) };
    }
}

/// A command's words and flags.
struct Line {
    name: &'static str,
    words: Vec<String>,
    values: Vec<(String, String)>,
    on: Vec<String>,
}

const POSITION: [&str; 7] = ["--cgp", "--gcg", "--turn", "--rack", "--opp-kept", "--opp-drawn", "--opp-known"];

impl Line {
    /// `valued` flags take a value, `switches` none; anything else that
    /// starts with a dash is refused, except in an unquoted CGP.
    fn read(name: &'static str, args: &[String], valued: &[&str], switches: &[&str]) -> Result<Self> {
        let mut line = Self { name, words: Vec::new(), values: Vec::new(), on: Vec::new() };
        let mut it = args.iter();
        while let Some(a) = it.next() {
            let (flag, joined) = match a.split_once('=') {
                Some((f, v)) if f.starts_with("--") => (f, Some(v.to_string())),
                _ => (a.as_str(), None),
            };
            if valued.contains(&flag) {
                let v = joined.or_else(|| it.next().cloned()).ok_or_else(|| anyhow!("usage {flag} needs a value"))?;
                line.values.push((flag.to_string(), v));
            } else if switches.contains(&a.as_str()) {
                line.on.push(a.clone());
            } else if a.starts_with("--") || a.starts_with('-') && a.len() > 1 && !line.words.first().is_some_and(|w| source::is_cgp(w)) {
                bail!("usage crab {name} has no option {a}");
            } else {
                line.words.push(a.clone());
            }
        }
        Ok(line)
    }

    fn text(&self, flag: &str) -> Option<&str> {
        self.values.iter().rev().find(|(f, _)| f == flag).map(|(_, v)| v.as_str())
    }

    fn has(&self, flag: &str) -> bool {
        self.on.iter().any(|f| f == flag)
    }

    fn number<T: std::str::FromStr>(&self, flag: &str) -> Result<Option<T>> {
        self.text(flag).map(|v| v.parse().map_err(|_| anyhow!("usage {flag} takes a number, not {v}"))).transpose()
    }

    /// A count of one or more.
    fn count(&self, flag: &str) -> Result<Option<usize>> {
        let n = self.number::<usize>(flag)?;
        ensure!(n != Some(0), "usage {flag} takes 1 or more");
        Ok(n)
    }

    fn time(&self, flag: &str) -> Result<Option<u64>> {
        self.text(flag).map(|v| duration(v).ok_or_else(|| anyhow!("usage {flag} takes a time such as 10s, 1m or 5000 (milliseconds), not {v}"))).transpose()
    }

    fn moves(&self, flag: &str) -> Vec<String> {
        self.text(flag).unwrap_or("").split(',').map(str::trim).filter(|m| !m.is_empty()).map(str::to_string).collect()
    }
}

/// `10s`, `1.5m`, `300ms`, or milliseconds; at least one.
fn duration(text: &str) -> Option<u64> {
    let t = text.trim().to_ascii_lowercase();
    let (number, unit) = [("ms", 1.), ("s", 1e3), ("m", 6e4), ("h", 3.6e6)]
        .into_iter()
        .find_map(|(u, k)| t.strip_suffix(u).map(|n| (n, k)))
        .unwrap_or((&t, 1.));
    let ms = number.trim().parse::<f64>().ok()? * unit;
    (ms.is_finite() && (1. ..=8.64e7).contains(&ms)).then_some(ms as u64)
}

/// `90000` as `1 min 30 s`.
fn spoken(ms: u64) -> String {
    match ms {
        0..1000 => format!("{ms} ms"),
        1000..60_000 if ms % 1000 == 0 => format!("{} s", ms / 1000),
        1000..60_000 => format!("{:.1} s", ms as f64 / 1e3),
        _ if ms % 60_000 < 1000 => format!("{} min", ms / 60_000),
        _ => format!("{} min {} s", ms / 60_000, ms % 60_000 / 1000),
    }
}

/// Run `args` if they are one of the commands here, and end the program with
/// its exit code when that is not 0. False: some other command.
pub fn run(args: &[String]) -> bool {
    let Some(first) = args.first().map(String::as_str) else { return false };
    let asks = |a: &String| a == "--help" || a == "-h";
    if matches!(first, "help" | "--help" | "-h") {
        let named = args.get(1).map(String::as_str);
        match help(named) {
            Some(text) => println!("{text}"),
            None => unknown(named.unwrap_or("")),
        }
        return true;
    }
    if page(first).is_some() && args[1..].iter().any(asks) {
        println!("{}", help(Some(first)).unwrap_or_default());
        return true;
    }
    let command: fn(&Options, &[String], &Sink) -> Result<i32> = match first {
        "gen" => gen_command,
        "sim" => |o, a, s| analysis("sim", o, a, s),
        "endgame" => |o, a, s| analysis("endgame", o, a, s),
        "peg" => peg_command,
        "infer" => infer_command,
        "show" => show_command,
        "play" => play_command,
        "selfplay" => selfplay_command,
        "review" => review_command,
        "check" => check_command,
        "anagram" => anagram_command,
        _ => return false,
    };
    let out: Sink = Arc::new(std::sync::Mutex::new(Box::new(std::io::stdout())));
    super::allow_fallback(first);
    let ran = super::options(&args[1..], true).and_then(|o| {
        if o.player == super::HYBRID && o.lexicon != "NWL23" {
            eprintln!("note: the hybrid's neural weights were trained on NWL23 only");
        }
        // Only a lexicon given here wins over the position's own.
        let named = args.iter().any(|a| a == "--lexicon");
        NAMED.store(named, Ordering::Relaxed);
        command(&o, &o.rest, &out)
    });
    match ran {
        Ok(0) => true,
        Ok(code) => std::process::exit(code),
        Err(e) => {
            let text = format!("{e:#}");
            if let Some(why) = text.strip_prefix("usage ") {
                eprintln!("crab: error: {why}");
                if let Some(p) = page(first) {
                    eprintln!("usage: {}\ncrab help {first} says more", p.usage);
                }
                std::process::exit(2);
            }
            super::die(e)
        }
    }
}

/// `--lexicon` was given.
static NAMED: AtomicBool = AtomicBool::new(false);

/// A game's or a CGP's text without the lexicon it names, when `--lexicon`
/// names another.
fn relexed(text: &str, cgp: bool) -> String {
    if !NAMED.load(Ordering::Relaxed) {
        return text.to_string();
    }
    if !cgp {
        return text.lines().filter(|l| !l.trim_start().starts_with("#lexicon")).collect::<Vec<_>>().join("\n");
    }
    let words: Vec<&str> = text.split_whitespace().collect();
    let (fields, rest) = words.split_at(words.len().min(4));
    let mut out = fields.join(" ").trim_end_matches(';').to_string();
    for (op, args) in position::operations(&rest.join(" ")) {
        if op != "lex" {
            out += &format!(" -{op} {}", args.join(" "));
        }
    }
    out
}

/// What the words and `--cgp` or `--gcg` name.
fn place(line: &Line) -> Result<source::Place> {
    match (line.text("--cgp"), line.text("--gcg"), line.words.is_empty()) {
        (Some(cgp), None, true) => Ok(source::Place::Cgp(cgp.to_string())),
        (None, Some(file), true) => Ok(source::Place::Game(source::game(file)?)),
        (None, None, false) => source::open(&line.words.join(" ")),
        (None, None, true) => bail!("usage crab {} needs a position: a CGP in quotes, a GCG file or a woogles.io address", line.name),
        _ => bail!("usage give one position, not several"),
    }
}

/// Load a game with the word list it names, or the one `--lexicon` does.
fn load_game(e: &mut Engine, game: &source::Game, turn: Option<usize>) -> Result<()> {
    e.load_gcg_text(&relexed(&game.text, false), turn).map_err(|err| {
        let text = format!("{err:#}");
        match position::gcg_lexicon(&game.text) {
            // An older edition that nobody publishes any more.
            Some(l) if text.starts_with("data-not-found") && !NAMED.load(Ordering::Relaxed) =>
                anyhow!("{text}\n{} was played with {l}. Another word list will do: --lexicon NWL23", game.name),
            _ => err,
        }
    })
}

/// Load the position a command was given, with its turn, rack and pins.
fn load(e: &mut Engine, line: &Line) -> Result<()> {
    let turn = line.count("--turn")?;
    match place(line)? {
        source::Place::Cgp(cgp) => {
            ensure!(turn.is_none(), "usage --turn goes with a game");
            e.set_cgp(&relexed(&cgp, true))?;
            for what in &e.position()?.ignored {
                eprintln!("crab: note: {what} could not be read and was left out");
            }
        }
        source::Place::Game(game) => {
            load_game(e, &game, turn.map(|t| t - 1))?;
            if turn.is_none() {
                // A game that is still going on: the player to move now.
                let last = e.game.len() - 1;
                ensure!(
                    e.game[last].before.live().is_ok() && line.text("--rack").is_some() || e.game[last].before.whole_rack().is_ok(),
                    "usage {} has {last} turns: say which with --turn N (crab show lists them)", game.name
                );
                e.goto(last)?;
            }
        }
    }
    if let Some(rack) = line.text("--rack") {
        let rack = parse_rack(rack).map_err(|err| anyhow!("usage --rack takes up to seven tiles (A-Z, ? for a blank): {err:#}"))?;
        e.position = Some(e.position()?.with_rack(rack)?);
    }
    let pin = |f: &str| line.text(f).unwrap_or("").to_string();
    let (kept, drawn, known) = (pin("--opp-kept"), pin("--opp-drawn"), pin("--opp-known"));
    if !(kept.is_empty() && drawn.is_empty() && known.is_empty()) {
        e.set_pins(&kept, &drawn, &known)?;
    }
    Ok(())
}

/// `values` with the flags every position takes.
fn with_position<'a>(values: &[&'a str]) -> Vec<&'a str> {
    POSITION.iter().chain(values).copied().collect()
}

/// A message of NDJSON's version 1, as `crab analyze --json` writes it.
fn versioned(mut v: Value) -> String {
    v["protocol_version"] = json!(wire::PROTOCOL_VERSION);
    v.to_string()
}

fn gen_command(opts: &Options, args: &[String], out: &Sink) -> Result<i32> {
    let line = Line::read("gen", args, &with_position(&["--top"]), &["--json"])?;
    let top = line.count("--top")?.unwrap_or(15);
    let mut e = Engine::new(opts);
    load(&mut e, &line)?;
    let (pos, data) = (e.position()?.clone(), e.data()?);
    emit(out, &if line.has("--json") { versioned(wire::gen_answer(&pos, &data, top)?) } else { listing(&pos, &data, top)? });
    Ok(0)
}

/// The best `n` moves by static equity, as a table.
fn listing(pos: &Position, data: &Data, n: usize) -> Result<String> {
    let mut s = String::from("  #  move                 score  equity  leave\n");
    // Twice as many, in case half of them are mirror images.
    let rows = pos.listing(&data.kwg, &data.klv, n.saturating_mul(2))?;
    let shown = distinct(rows.iter(), |c| c.action, &pos.board);
    for (i, c) in shown.iter().take(n).enumerate() {
        s += &format!("{:>3}  {:<20} {:>5} {:>7.2}  {}\n", i + 1, told(c.action, &pos.board), c.score, c.prior, rack_text(&leave(pos, c.action)));
    }
    Ok(s.trim_end().to_string())
}

/// A placement's tiles by square, for comparing moves.
fn tiles(action: Action) -> Vec<(usize, u8)> {
    let Action::Place(slots) = action else { return Vec::new() };
    let mut t: Vec<(usize, u8)> = crab_core::lanes::placed_tiles(&slots).map(|(square, byte)| (square, byte)).collect();
    t.sort_unstable();
    t
}

/// The same first play read the other way: down for across.
fn mirrored(a: Action, b: Action) -> bool {
    let turned: Vec<(usize, u8)> = tiles(a).into_iter().map(|(q, t)| (q % 15 * 15 + q / 15, t)).collect();
    !turned.is_empty() && turned == tiles(b)
}

fn is_empty(board: &Board) -> bool {
    board.iter().all(Option::is_none)
}

/// The rows without the second of two mirrored first plays.
fn distinct<'a, T>(rows: impl Iterator<Item = &'a T>, action: impl Fn(&T) -> Action, board: &Board) -> Vec<&'a T> {
    let mut out: Vec<&T> = Vec::new();
    for r in rows {
        if !is_empty(board) || !out.iter().any(|o| mirrored(action(o), action(r))) {
            out.push(r);
        }
    }
    out
}

/// A move as a GCG writes it; a first play always across, as people play it.
fn told(action: Action, board: &Board) -> String {
    let t = tiles(action);
    if is_empty(board) && t.len() > 1 && t[0].0 % 15 == t[1].0 % 15 {
        let word: String = t.iter().map(|&(_, b)| char::from(if b & 128 != 0 { b'a' } else { b'A' } + (b & 127) - 1)).collect();
        return format!("8{} {word}", char::from(b'A' + (t[0].0 / 15) as u8));
    }
    gcg_move(action, board)
}

fn leave(pos: &Position, action: Action) -> crab_core::Rack {
    let mut leave = pos.racks()[0];
    for (k, u) in leave.iter_mut().zip(action.consumed()) {
        *k = k.saturating_sub(u);
    }
    leave
}

/// Who searched, and its tag.
type Who = (String, String);

/// Run an analysis to its end, `stop` included, and give its final report.
/// `progress` gets the reports before it.
fn searched(e: &mut Engine, req: Request, stop: &AtomicBool, mut progress: impl FnMut(&Report, &Position, &Who) + Send + 'static) -> Result<(Report, Who)> {
    let (tx, rx) = std::sync::mpsc::channel();
    e.analyse(req, move |r, pos, who| {
        if r.stop.is_some() {
            let _ = tx.send((r.clone(), who.clone()));
        } else {
            progress(r, pos, who);
        }
    })?;
    loop {
        match rx.recv_timeout(Duration::from_millis(10)) {
            Ok(end) => return Ok(end),
            Err(RecvTimeoutError::Timeout) if stop.load(Ordering::Relaxed) => e.stop(),
            Err(RecvTimeoutError::Timeout) => {}
            Err(RecvTimeoutError::Disconnected) => bail!("x-crab-internal the search ended without an answer"),
        }
    }
}

/// `crab sim` and `crab endgame`: the analysis of `crab analyze`.
fn analysis(name: &'static str, opts: &Options, args: &[String], out: &Sink) -> Result<i32> {
    let valued = with_position(&["--movetime", "--worlds", "--top", "--moves", "--also", "--width", "--seed", "--plies"]);
    let line = Line::read(name, args, &valued, &["--json", "--progress", "--infinite"])?;
    let mut req = Request {
        movetime: line.time("--movetime")?,
        worlds: line.count("--worlds")?.map(|n| n as u64),
        multipv: line.count("--top")?.unwrap_or(5),
        moves: line.moves("--moves"),
        also: line.moves("--also"),
        width: line.count("--width")?,
        plies: line.count("--plies")?,
        seed: line.number("--seed")?.unwrap_or(1),
        interval_ms: 1000,
        ..Request::default()
    };
    ensure!(!(line.has("--infinite") && req.limited()), "usage --infinite goes without --movetime and --worlds");
    if !line.has("--infinite") && !req.limited() {
        req.movetime = Some(if name == "endgame" { 30_000 } else { 10_000 });
    }
    let mut e = Engine::new(opts);
    load(&mut e, &line)?;
    let pos = e.position()?.clone();
    pos.whole_rack()?;
    let bag = pos.bag()?;
    ensure!(name != "endgame" || bag == 0, "bad-position an endgame has an empty bag, and this one holds {bag}: use crab {}", if bag <= 7 { "peg" } else { "sim" });
    let data = e.data()?;
    let also = req.also.iter().map(|m| pos.find_move(m, &data.kwg).map(|x| x.0)).collect::<Result<Vec<_>>>()?;
    // Everything is loaded before the clock starts.
    e.warm_analysis(&req);
    e.resolve_racknet();
    on_interrupt();
    req.start = Instant::now();
    let (json, top) = (line.has("--json"), req.multipv);
    let model = e.rack_model;
    let show = move |r: &Report, pos: &Position, who: &Who, out: &Sink| {
        if json {
            let mut v = format::json_report(r, pos, top, &also, if r.stop.is_some() { "bestmove" } else { "info" });
            super::tell_json(&mut v, r, pos, who, model, Vec::new());
            emit(out, &versioned(v));
        } else {
            emit(out, &format!("{}{}{}", super::searched_line(r, who), format::table(r, pos, top, &also), super::under_table(r, pos, model)));
        }
    };
    let (progress, sink, each) = (line.has("--progress"), out.clone(), show.clone());
    let (r, who) = searched(&mut e, req, &INTERRUPT, move |r, pos, who| {
        if progress {
            each(r, pos, who, &sink);
        }
    })?;
    show(&r, &pos, &who, out);
    Ok(0)
}

fn peg_command(opts: &Options, args: &[String], out: &Sink) -> Result<i32> {
    let line = Line::read("peg", args, &with_position(&["--movetime", "--top", "--moves", "--also", "--seed"]), &["--json", "--outcomes"])?;
    let movetime = line.time("--movetime")?.unwrap_or(30_000);
    let top = line.count("--top")?.unwrap_or(10);
    let seed = line.number("--seed")?.unwrap_or(1);
    let mut e = Engine::new(opts);
    load(&mut e, &line)?;
    let (pos, data) = (e.position()?.clone(), e.data()?);
    let bag = pos.bag()?;
    ensure!((1..=7).contains(&bag), "bad-position a pre-endgame has one to seven tiles in the bag, and this one {bag}: use crab {}", if bag == 0 { "endgame" } else { "sim" });
    ensure!(!pos.knows_opponent_rack(), "bad-position peg weighs every rack the opponent may hold, so it takes none of their tiles as known: use crab sim");
    let view = pos.view()?;
    let find = |flag: &str| line.moves(flag).iter().map(|m| pos.find_move(m, &data.kwg)).collect::<Result<Vec<_>>>();
    let (only, also) = (find("--moves")?, find("--also")?);
    data.kwg.word_map();
    e.resolve_racknet();
    on_interrupt();
    let settings = peg::Settings {
        seed, threads: e.threads, start: Instant::now(), movetime: Some(movetime), passes: None, only, also: also.clone(), model: e.rack_model,
    };
    let (tx, rx) = std::sync::mpsc::channel();
    e.start_job(true, move |data, _, stop| {
        let _ = tx.send(peg::run(&data.kwg, &data.klv, &view, bag, &settings, stop, &mut |_, _| {}));
    })?;
    let found = loop {
        match rx.recv_timeout(Duration::from_millis(10)) {
            Ok(p) => break p,
            Err(RecvTimeoutError::Timeout) if INTERRUPT.load(Ordering::Relaxed) => e.stop(),
            Err(RecvTimeoutError::Timeout) => {}
            Err(RecvTimeoutError::Disconnected) => bail!("x-crab-internal the pre-endgame search failed"),
        }
    };
    let points: Vec<(Action, i32)> = pos.legal(&data.kwg)?;
    let scored = |a: Action| points.iter().find(|p| p.0 == a).map_or(0, |p| p.1);
    let shown: Vec<&peg::Line> = found.lines.iter().enumerate()
        .filter(|(i, l)| *i < top || also.iter().any(|&(a, _)| a == l.action))
        .map(|(_, l)| l)
        .collect();
    if line.has("--json") {
        let lines: Vec<Value> = shown.iter().map(|l| {
            let [w, d, x] = l.wdl();
            let mut v = json!({
                "move": siu_move(l.action, &pos.board), "gcg": gcg_move(l.action, &pos.board), "score": scored(l.action), "cut": l.cut,
                "points": l.points(), "orderings": l.orderings(), "win": w, "draw": d, "loss": x, "proved": l.proved(),
            });
            if line.has("--outcomes") {
                v["outcomes"] = l.drawn.iter().map(|d| {
                    let outcome = ["loss", "draw", "win"][usize::from(d.outcome)];
                    json!({"bag": peg::tiles_text(&d.tiles), "outcome": outcome, "count": d.count, "proved": d.proved, "any_order": d.any_order})
                }).collect();
            }
            v
        }).collect();
        let mut answer = json!({
            "type": "peg", "status": found.status, "bag": bag, "depth": found.depth, "endgames": found.endgames, "elapsed_ms": found.elapsed.as_millis() as u64,
            "orderings": found.orderings(), "population": found.population, "exhaustive": found.orderings() == found.population,
            "best": found.lines.first().map(|l| siu_move(l.action, &pos.board)), "lines": lines,
            "rack_model": super::rack_model_used(&pos, e.rack_model).to_string(),
        });
        if super::last_move_missing(&pos, e.rack_model) {
            answer["notice"] = json!(super::no_last_move_notice());
        }
        emit(out, &answer.to_string());
        return Ok(0);
    }
    if found.lines.iter().all(|l| l.cut.is_some()) {
        let first = found.lines.first().map_or_else(|| "pass".to_string(), |l| gcg_move(l.action, &pos.board));
        emit(out, &format!("{first} looks best, but no move was valued in that time: give it a longer --movetime"));
        return Ok(0);
    }
    let mut s = format!(
        "{bag} in the bag, {} of {} orders of the unseen tiles valued  {:.1} s\n  #  move                 score    win%      wins   draws   losses  proved\n",
        found.orderings(), found.population, found.elapsed.as_secs_f64()
    );
    let mut cut = 0;
    for (i, l) in shown.iter().enumerate() {
        if l.cut.is_some() {
            cut += 1;
            continue;
        }
        let (n, [w, d, x]) = (l.orderings().max(1) as f64, l.wdl());
        s += &format!(
            "{:>3}  {:<20} {:>5}  {:>6.2}  {w:>8} {d:>7} {x:>8}  {:.0}%\n",
            i + 1, gcg_move(l.action, &pos.board), scored(l.action), l.points() / n * 100., l.proved() as f64 / n * 100.
        );
    }
    let share = |l: &peg::Line| if l.cut.is_some() { 0. } else { l.points() / l.orderings().max(1) as f64 };
    if shown.iter().any(|l| share(l) > share(shown[0])) {
        s += if super::rack_model_used(&pos, e.rack_model) == super::RackBelief::Uniform {
            "     the first is Crab's choice: the others have been valued on fewer orders\n"
        } else {
            "     the first is Crab's choice: it also weighs which tiles the opponent's last move makes likely\n"
        };
    }
    if cut > 0 {
        s += &format!("     {cut} more could not be the best move, or were not reached in time\n");
    }
    if line.has("--outcomes")
        && let Some(best) = shown.first()
    {
        s += &format!("{} by the tile drawn:\n", gcg_move(best.action, &pos.board));
        for (t, [w, d, x]) in peg::pegtiles(best) {
            s += &format!("  {}  {w} won, {d} drawn, {x} lost\n", char::from(position::LETTERS[usize::from(t)]));
        }
    }
    s += &format!("stopped: {}", found.status);
    if super::last_move_missing(&pos, e.rack_model) {
        s += &format!("\n{}", super::LAST_MOVE_UNKNOWN);
    }
    emit(out, &s);
    Ok(0)
}

/// The model a read uses: the session's, or bayesian when that deals
/// uniformly.
fn reader(model: super::RackBelief) -> super::RackBelief {
    use crab_core::belief::RackBelief::{BayesianSnis, RackNet};
    match model {
        m @ (RackNet | BayesianSnis(_)) => m,
        _ => BayesianSnis(crab_core::belief::Settings::default().policy.temperature),
    }
}

/// Read the opponent's last leave and give `sink` the answer's text.
fn infer(e: &mut Engine, top: usize, json: bool, sink: impl FnOnce(String) + Send + 'static) -> Result<()> {
    let pos = e.position()?.clone();
    siu::readable(&pos)?;
    let model = reader(e.rack_model);
    let _ = crab_core::belief::multiset::load();
    e.start_read(model, 1, crab_core::belief::read::DRAWS, None, None, move |read, pos, _| {
        sink(match read {
            Ok(read) => leaves(&read, pos, top, json),
            Err(why) => format!("cannot-infer {}", why.code()),
        });
    })
}

/// The chance that `k` tiles drawn blind from a pool of `n` hold one or more
/// of its `m` of a kind.
fn blind(n: usize, m: usize, k: usize) -> f64 {
    if n < k {
        return 1.;
    }
    1. - (0..k).map(|i| (n - m).saturating_sub(i) as f64 / (n - i) as f64).product::<f64>()
}

fn leaves(read: &crab_core::belief::read::Read, pos: &Position, top: usize, json: bool) -> String {
    let pool: usize = position::count(&read.pool);
    let shown = read.top(top);
    let mut tiles: Vec<(char, f64, f64, f64)> = read.tiles().into_iter()
        .map(|(t, held, mean)| (char::from(position::LETTERS[t]), held, mean, blind(pool, usize::from(read.pool[t]), read.kept)))
        .collect();
    if json {
        return json!({
            "type": "infer", "rack_model": read.model.to_string(), "kept": read.kept, "leaves_found": read.leaves.len(), "coverage": read.coverage.min(1.),
            "leaves": shown.iter().map(|&i| { let l = &read.leaves[i as usize]; json!({"leave": rack_text(&l.leave), "prob": l.prob}) }).collect::<Vec<_>>(),
            "tiles": tiles.iter().map(|(t, held, mean, by_chance)| json!({"tile": t.to_string(), "prob": held, "expected": mean, "prob_blind": by_chance})).collect::<Vec<_>>(),
        }).to_string();
    }
    let mut s = format!("{} kept {} tile{} through their last move\n  #  leave     chance\n", pos.names[1], read.kept, if read.kept == 1 { "" } else { "s" });
    for (i, &at) in shown.iter().enumerate() {
        let l = &read.leaves[at as usize];
        s += &format!("{:>3}  {:<8} {:>6.2}%\n", i + 1, rack_text(&l.leave), l.prob * 100.);
    }
    // What the move tells: the tiles furthest from a blind draw first.
    tiles.sort_by(|a, b| (b.1 - b.3).abs().total_cmp(&(a.1 - a.3).abs()));
    s += "tiles the move says most about: chance to hold one, and from a blind draw\n";
    for (t, held, _, by_chance) in tiles.iter().take(8) {
        s += &format!("  {t}  {:>5.1}%  {:>5.1}%\n", held * 100., by_chance * 100.);
    }
    s.trim_end().to_string()
}

fn infer_command(opts: &Options, args: &[String], out: &Sink) -> Result<i32> {
    let line = Line::read("infer", args, &with_position(&["--top"]), &["--json"])?;
    let top = line.count("--top")?.unwrap_or(15);
    let mut e = Engine::new(opts);
    load(&mut e, &line)?;
    let (tx, rx) = std::sync::mpsc::channel();
    infer(&mut e, top, line.has("--json"), move |text| {
        let _ = tx.send(text);
    })?;
    let text = rx.recv().context("x-crab-internal the read ended without an answer")?;
    ensure!(!text.starts_with("cannot-infer"), "{text}");
    emit(out, &text);
    Ok(0)
}

fn show_command(opts: &Options, args: &[String], out: &Sink) -> Result<i32> {
    let line = Line::read("show", args, &with_position(&[]), &["--json"])?;
    let mut e = Engine::new(opts);
    if line.text("--turn").is_none()
        && let source::Place::Game(game) = place(&line)?
    {
        load_game(&mut e, &game, None)?;
        let data = e.data()?;
        if line.has("--json") {
            let (_, scores) = seats(&e.game);
            emit(out, &json!({
                "type": "game", "name": game.name, "lexicon": data.lexicon, "players": players(&e.game), "scores": scores,
                "turns": e.game[..e.game.len() - 1].iter().enumerate().map(|(i, t)| json!({
                    "turn": i + 1, "player": t.before.names[0], "rack": rack_text(&t.before.racks()[0]), "move": t.text, "score": t.played.map_or(0, |p| p.1),
                    "challenged_off": came_off(&e.game, i), "cgp": t.before.cgp_with(&data.lexicon),
                })).collect::<Vec<_>>(),
            }).to_string());
        } else {
            emit(out, &turns(&e.game, &data));
        }
        return Ok(0);
    }
    load(&mut e, &line)?;
    let (pos, data) = (e.position()?, e.data()?);
    if line.has("--json") {
        emit(out, &json!({
            "type": "position", "cgp": pos.cgp_with(&data.lexicon), "lexicon": data.lexicon, "bag": pos.bag()?, "rack": rack_text(&pos.racks()[0]), "scores": pos.scores,
        }).to_string());
    } else {
        emit(out, &repl::board(pos));
    }
    Ok(0)
}

/// A game's players, who went first in front.
fn players(game: &[Turn]) -> [String; 2] {
    let [mover, other] = game[0].before.names.clone();
    if game[0].seat == 0 { [mover, other] } else { [other, mover] }
}

/// Which player each turn belongs to, and the final scores, first player
/// first.
fn seats(game: &[Turn]) -> (Vec<usize>, [i32; 2]) {
    let all: Vec<usize> = game.iter().map(|t| t.seat).collect();
    let last = &game[game.len() - 1].before.scores;
    let scores = if all[all.len() - 1] == 0 { *last } else { [last[1], last[0]] };
    (all, scores)
}

/// A game's turns, one a line.
fn turns(game: &[Turn], data: &Data) -> String {
    let names = players(game);
    let (_, scores) = seats(game);
    let wide = names.iter().map(|n| n.chars().count()).max().unwrap_or(0);
    let mut s = format!("{} {}, {} {}; {}\n", names[0], scores[0], names[1], scores[1], data.lexicon);
    for (i, t) in game[..game.len() - 1].iter().enumerate() {
        let off = came_off(game, i);
        let points = if off { 0 } else { t.played.map_or(0, |p| p.1) };
        s += &format!(
            "{:>3}  {:<wide$}  {:<7}  {:<20} {:>4}  {}{}\n",
            i + 1, t.before.names[0], rack_text(&t.before.racks()[0]), written(t), points, t.before.scores[0] + points, if off { "  challenged off" } else { "" }
        );
    }
    s.trim_end().to_string()
}

/// Turn `i`'s play is not on the board after it: it was challenged off.
fn came_off(game: &[Turn], i: usize) -> bool {
    matches!(game[i].played, Some((Action::Place(_), _))) && game[i + 1].before.board == game[i].before.board
}

/// A turn's move as a GCG writes it.
fn written(t: &Turn) -> String {
    t.played.map_or_else(|| t.text.clone(), |(a, _)| match a {
        Action::Pass => "pass".into(),
        a => gcg_move(a, &t.before.board),
    })
}

fn play_command(opts: &Options, args: &[String], out: &Sink) -> Result<i32> {
    if repl::starts_game(args) {
        return repl::play(opts, args, out.clone()).map(|()| 0);
    }
    let line = Line::read("play", args, &with_position(&["--movetime", "--time", "--inc", "--seed"]), &["--json"])?;
    let mut time = clock::Stated::default();
    for (flag, key) in [("--movetime", "movetime"), ("--time", "time"), ("--inc", "inc")] {
        if let Some(ms) = line.time(flag)? {
            time.set(key, &ms.to_string()).ok_or_else(|| anyhow!("usage {flag}"))?;
        }
    }
    ensure!(time.orphan().is_none(), "usage --inc needs --time");
    let seed = line.number("--seed")?.unwrap_or(1);
    let mut e = Engine::new(opts);
    load(&mut e, &line)?;
    let pos = e.position()?.clone();
    pos.whole_rack()?;
    e.warm_all();
    e.resolve_racknet();
    on_interrupt();
    let turn = TurnRequest { time, default_ms: 5_000, arrived: Instant::now(), seed, threads: None, rack_model: None, conditional: true };
    let (tx, rx) = std::sync::mpsc::channel();
    e.start_turn(turn, move |played| {
        let _ = tx.send(played);
    })?;
    let played = loop {
        match rx.recv_timeout(Duration::from_millis(10)) {
            Ok(p) => break p,
            Err(RecvTimeoutError::Timeout) if INTERRUPT.load(Ordering::Relaxed) => e.stop(),
            Err(RecvTimeoutError::Timeout) => {}
            Err(RecvTimeoutError::Disconnected) => bail!("x-crab-internal the turn ended without an answer"),
        }
    };
    if line.has("--json") {
        emit(out, &versioned(wire::turn_answer(&played, &pos)));
    } else {
        emit(out, &format!("{} {}", gcg_move(played.action, &pos.board), played.score));
        // Standard output is the move alone.
        if played.trace.contains(super::NO_LAST_MOVE) {
            eprintln!("crab: {}", super::LAST_MOVE_UNKNOWN);
        }
    }
    if let Some(err) = played.error {
        return Err(err.context("turn-failed this is the best move until then"));
    }
    Ok(0)
}

/// `crab selfplay`: whole games, each written to its file when it ends.
fn selfplay_command(opts: &Options, args: &[String], out: &Sink) -> Result<i32> {
    let line = Line::read("selfplay", args, &["--games", "--movetime", "--seed", "--out", "--vs"], &["--json"])?;
    ensure!(line.words.is_empty(), "usage crab selfplay takes no {}", line.words.join(" "));
    let games = line.count("--games")?.unwrap_or(1);
    let movetime = line.time("--movetime")?.unwrap_or(1_000);
    let seed: u64 = match line.number("--seed")? {
        Some(n) => n,
        // Another game each time, and a number short enough to type again.
        None => std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(1, |d| d.as_millis() as u64 % 100_000_000),
    };
    let to = std::path::PathBuf::from(line.text("--out").unwrap_or("."));
    let one_file = to.extension().is_some_and(|x| x.eq_ignore_ascii_case("gcg"));
    ensure!(!one_file || games == 1, "usage --out names a folder when there are several games");
    let folder = if one_file { to.parent().unwrap_or(std::path::Path::new("")) } else { &to };
    if !folder.as_os_str().is_empty() {
        std::fs::create_dir_all(folder).map_err(|e| anyhow!("x-crab-cannot-write {}: {e}", folder.display()))?;
    }
    let mut engines = vec![Engine::new(opts)];
    if let Some(rival) = line.text("--vs") {
        let rival = super::options(&["--engine".into(), rival.into()], false).map_err(|_| anyhow!("usage --vs takes best, v2 or hybrid, not {rival}"))?;
        engines.push(Engine::new(&Options { player: rival.player, ..opts.clone() }));
    }
    let json = line.has("--json");
    for e in &mut engines {
        e.use_lexicon(&opts.lexicon)?;
        e.warm_all();
        e.resolve_racknet();
    }
    let label = |i: usize| engines[i % engines.len()].engine().to_string();
    let players = [label(0), label(1)];
    // Match points of the first and the second engine.
    let mut points = [0f64; 2];
    on_interrupt();
    for n in 0..games {
        let seed = seed.wrapping_add(n as u64);
        // The two take turns in going first.
        let first = n % 2;
        let names = [players[first].clone(), players[1 - first].clone()];
        let names = if names[0] == names[1] { [format!("{} (first)", names[0]), format!("{} (second)", names[1])] } else { names };
        let mut game = Game::deal(names.clone(), &engines[0].lexicon, Rule::Void, seed);
        let mut turn = 0u64;
        while !game.is_over() {
            let which = (first + game.seat()) % engines.len();
            let e = &mut engines[which];
            let pos = game.position();
            e.position = Some(pos.clone());
            turn += 1;
            let request = TurnRequest {
                time: clock::Stated { movetime: Some(movetime), ..clock::Stated::default() }, default_ms: movetime, arrived: Instant::now(), seed: seed ^ turn << 32, threads: None, rack_model: None,
                conditional: true,
            };
            let played = e.play(request)?;
            if INTERRUPT.load(Ordering::Relaxed) {
                emit(out, &format!("stopped in game {} of {games}; it was not saved", n + 1));
                return Ok(INTERRUPTED);
            }
            if let Some(err) = played.error {
                return Err(err.context(format!("turn-failed game {} turn {turn}", n + 1)));
            }
            if !json {
                emit(out, &format!("{turn:>3}  {:<7}  {:<20} {:>4}", rack_text(&pos.racks()[0]), gcg_move(played.action, &pos.board), played.score));
            }
            game.play(Move::of(played.action, played.score))?;
        }
        let file = if one_file { to.clone() } else { to.join(format!("crab-selfplay-{seed}.gcg")) };
        std::fs::write(&file, game.gcg()).map_err(|e| anyhow!("x-crab-cannot-write {}: {e}", file.display()))?;
        let [a, b] = game.scores();
        let won = if a == b { 0.5 } else { f64::from(u8::from(a > b)) };
        points[first] += won;
        points[1 - first] += 1. - won;
        emit(out, &if json {
            json!({"type": "game", "game": n + 1, "seed": seed, "file": file.display().to_string(), "players": names, "scores": [a, b], "turns": turn}).to_string()
        } else {
            format!("game {} of {games}, seed {seed}: {} {a}, {} {b}, in {}", n + 1, names[0], names[1], file.display())
        });
    }
    if engines.len() == 2 && !json {
        emit(out, &format!("{} {} - {} {}", players[0], points[0], points[1], players[1]));
    }
    Ok(0)
}

/// Whether each word is in the word list, in capitals.
pub fn check(data: &Data, words: &[impl AsRef<str>]) -> Vec<(String, bool)> {
    words.iter().map(|w| {
        let w = w.as_ref().trim().to_uppercase();
        let valid = w.len() >= 2 && data.kwg.contains_word(w.as_bytes());
        (w, valid)
    }).collect()
}

fn check_text(data: &Data, words: &[(String, bool)]) -> String {
    let wide = words.iter().map(|(w, _)| w.chars().count()).max().unwrap_or(0);
    let mut s = String::new();
    for (w, valid) in words {
        s += &format!("{w:<wide$}  {} {}\n", if *valid { "valid in" } else { "not valid in" }, data.lexicon);
    }
    s.trim_end().to_string()
}

fn check_command(opts: &Options, args: &[String], out: &Sink) -> Result<i32> {
    let line = Line::read("check", args, &[], &["--json"])?;
    let words: Vec<&str> = line.words.iter().flat_map(|w| w.split([',', ' '])).filter(|w| !w.is_empty()).collect();
    ensure!(!words.is_empty(), "usage crab check needs a word");
    let mut e = Engine::new(opts);
    let data = e.load(&opts.lexicon)?;
    let found = check(&data, &words);
    let all = found.iter().all(|(_, valid)| *valid);
    if line.has("--json") {
        emit(out, &json!({
            "type": "check", "lexicon": data.lexicon, "valid": all,
            "words": found.iter().map(|(w, valid)| json!({"word": w, "valid": valid})).collect::<Vec<_>>(),
        }).to_string());
    } else {
        emit(out, &check_text(&data, &found));
    }
    Ok(if all { 0 } else { NOT_A_WORD })
}

/// Words from `tiles`: all of them used, or with `shorter` any of them. The
/// longest first.
pub fn anagrams(kwg: &Kwg, tiles: &str, shorter: bool) -> Result<Vec<String>> {
    let mut rack = [0u8; 27];
    let given = tiles.chars().filter(|c| !c.is_whitespace()).collect::<String>();
    ensure!((2..=15).contains(&given.chars().count()), "usage two to fifteen tiles, not {tiles}");
    for c in given.chars() {
        rack[match c.to_ascii_uppercase() {
            '?' | '.' | '_' => 26,
            c @ 'A'..='Z' => usize::from(c as u8 - b'A'),
            _ => bail!("usage tiles are the letters A to Z and ? for a blank, not {c}"),
        }] += 1;
    }
    let mut words = kwg.anagrams(&rack, if shorter { 2 } else { given.chars().count() });
    words.sort_by_key(|w| std::cmp::Reverse(w.len()));
    Ok(words)
}

/// The words in columns, one block for each length.
fn anagram_text(words: &[String], lexicon: &str) -> String {
    if words.is_empty() {
        return format!("no word in {lexicon}");
    }
    let mut s = String::new();
    for block in words.chunk_by(|a, b| a.len() == b.len()) {
        let n = block[0].len();
        s += &format!("{} of {n} letters\n", block.len());
        for row in block.chunks((78 / (n + 2)).max(1)) {
            s += &format!("  {}\n", row.join("  "));
        }
    }
    s.trim_end().to_string()
}

fn anagram_command(opts: &Options, args: &[String], out: &Sink) -> Result<i32> {
    let line = Line::read("anagram", args, &[], &["--json", "--shorter"])?;
    ensure!(!line.words.is_empty(), "usage crab anagram needs tiles, such as AEINST?");
    let tiles = line.words.concat();
    // The tiles are checked before a word list is read.
    ensure!((2..=15).contains(&tiles.len()), "usage two to fifteen tiles, not {tiles}");
    let mut e = Engine::new(opts);
    let data = e.load(&opts.lexicon)?;
    let words = anagrams(&data.kwg, &tiles, line.has("--shorter"))?;
    if line.has("--json") {
        emit(out, &json!({"type": "anagram", "lexicon": data.lexicon, "tiles": tiles.to_ascii_uppercase(), "words": words}).to_string());
    } else {
        emit(out, &anagram_text(&words, &data.lexicon));
    }
    Ok(0)
}

/// How to go through a game.
#[derive(Clone, Debug)]
pub struct Review {
    /// Milliseconds for each turn.
    pub movetime: u64,
    /// Only this player's turns: part of a name, or `1` or `2` for who went
    /// first or second.
    pub player: Option<String>,
    /// Best moves shown at each turn.
    pub top: usize,
    pub json: bool,
    /// Only the turns from this one, and to that one, counted from 1.
    pub from: Option<usize>,
    pub to: Option<usize>,
}

impl Default for Review {
    fn default() -> Self {
        Self { movetime: 5_000, player: None, top: 3, json: false, from: None, to: None }
    }
}

/// What a played move loses against the best one.
#[derive(Clone, Copy, Debug)]
struct Cost {
    /// Win chance, 0 to 1. Below zero only for a phony that stood.
    win: f64,
    /// Its standard error.
    se: f64,
    /// Expected final spread, when the search measures it.
    points: Option<f64>,
}

impl Cost {
    /// More than the search's own noise.
    fn clear(&self) -> bool {
        self.win.abs() > 2. * self.se
    }

    fn mistake(&self) -> Option<&'static str> {
        match self.win {
            w if !self.clear() || w < 0.01 => None,
            w if w < 0.04 => Some("small"),
            w if w < 0.1 => Some("medium"),
            _ => Some("large"),
        }
    }

    fn text(&self) -> String {
        let points = match self.points.map(tidy) {
            Some(p) if p < 0. => format!(" but gains {:.1} points", -p),
            Some(p) => format!(" and {p:.1} points"),
            None => String::new(),
        };
        format!("{:.1}%{points}", tidy(self.win * 100.))
    }
}

/// One decimal, without a minus sign in front of a zero.
fn tidy(x: f64) -> f64 {
    let x = (x * 10.).round() / 10.;
    if x == 0. { 0. } else { x }
}

/// A reviewed turn.
struct Judged {
    turn: usize,
    seat: usize,
    played: String,
    best: Option<String>,
    cost: Option<Cost>,
    /// The played move is the best one.
    top: bool,
    invalid: Vec<String>,
    /// The play came off the board again.
    off: bool,
}

/// The words a placement makes, main word first.
fn formed(board: &Board, action: Action) -> Vec<String> {
    let Action::Place(slots) = action else { return Vec::new() };
    let placed: Vec<Placed> = crab_core::lanes::placed_tiles(&slots)
        .map(|(square, byte)| Placed { square: square as u8, tile: Tile { letter: (byte & 127) - 1, blank: byte & 128 != 0 } })
        .collect();
    let words = RefCell::new(Vec::new());
    let _ = score(board, &placed, |w| {
        words.borrow_mut().push(String::from_utf8_lossy(w).into_owned());
        true
    });
    words.into_inner()
}

/// The seat `--player` names.
fn chosen(player: &str, names: &[String; 2]) -> Result<usize> {
    let wanted = player.trim().to_lowercase();
    if let Some(i) = ["1", "2"].iter().position(|n| *n == wanted) {
        return Ok(i);
    }
    let holds = |i: usize| names[i].to_lowercase().contains(&wanted);
    match (holds(0), holds(1)) {
        (true, false) => Ok(0),
        (false, true) => Ok(1),
        (found, _) => bail!("usage {} {player}: the players are {} (1) and {} (2)", if found { "both players match" } else { "no player matches" }, names[0], names[1]),
    }
}

/// Go through `e.game` turn by turn, write each result as it comes, and end
/// with a summary; `stop` ends it early with the summary of the turns done.
/// Whether it reached the end.
pub fn review(e: &mut Engine, r: &Review, out: &Sink, stop: &AtomicBool) -> Result<bool> {
    let game = e.game.clone();
    ensure!(game.len() > 1, "no-position there is no game to review: load one first");
    let data = e.data()?;
    let names = players(&game);
    let (seat, scores) = seats(&game);
    let only = r.player.as_deref().map(|p| chosen(p, &names)).transpose()?;
    let last = game.len() - 1;
    let (from, to) = (r.from.unwrap_or(1), r.to.unwrap_or(last).min(last));
    ensure!((1..=last).contains(&from) && from <= to, "usage the game has {last} turns: from {from} to {to} is none of them");
    let wanted: Vec<usize> = (from - 1..to).filter(|&i| only.is_none_or(|s| s == seat[i])).collect();
    ensure!(!wanted.is_empty(), "usage no turn of that player there");
    if !r.json {
        emit(out, &format!(
            "{} {}, {} {}; {}\n{} turns, up to {} each",
            names[0], scores[0], names[1], scores[1], data.lexicon, wanted.len(), spoken(r.movetime)
        ));
    }
    // Loaded before the first turn's clock starts.
    e.position = Some(game[wanted[0]].before.clone());
    e.warm_all();
    e.resolve_racknet();
    let mut done: Vec<Judged> = Vec::new();
    let mut finished = true;
    for &i in &wanted {
        if stop.load(Ordering::Relaxed) {
            finished = false;
            break;
        }
        match judge(e, &data, &game, i, seat[i], r, out, stop)? {
            Some(j) => done.push(j),
            None => {
                finished = false;
                break;
            }
        }
    }
    let missing = wanted.len() - done.len();
    emit(out, &if r.json { summary_json(&done, &names, &data, missing) } else { summary(&done, &names, &data, missing) });
    Ok(finished)
}

/// Search one turn and write it. `None`: stopped before it was done.
#[allow(clippy::too_many_arguments)]
fn judge(e: &mut Engine, data: &Data, game: &[Turn], i: usize, seat: usize, r: &Review, out: &Sink, stop: &AtomicBool) -> Result<Option<Judged>> {
    let t = &game[i];
    let pos = &t.before;
    let words = t.played.map_or_else(Vec::new, |(a, _)| formed(&pos.board, a));
    let invalid: Vec<String> = words.iter().filter(|w| !data.kwg.contains_word(w.as_bytes())).cloned().collect();
    let off = came_off(game, i);
    let played = written(t);
    let mut j = Judged { turn: i + 1, seat, played: played.clone(), best: None, cost: None, top: false, invalid, off };
    let phony = !j.invalid.is_empty();
    let points = t.played.map_or(0, |p| p.1);
    let bag = pos.bag()?;
    if !r.json {
        emit(out, &format!(
            "\nturn {}  {}  {}  {}-{}, {bag} in the bag\n  played {played} {points}{}",
            i + 1, pos.names[0], rack_text(&pos.racks()[0]), pos.scores[0], pos.scores[1],
            match (phony, off) {
                (true, true) => format!("; {} not valid, challenged off", j.invalid.join(", ")),
                (true, false) => format!("; {} not valid, and it stood", j.invalid.join(", ")),
                (false, true) => "; taken back".into(),
                _ => String::new(),
            }
        ));
    }
    let skip = |why: String, j: Judged| {
        emit(out, &if r.json { turn_json(&j, pos, points, None, None, Some(&why)) } else { format!("  not reviewed: {why}") });
        Ok(Some(j))
    };
    if pos.whole_rack().is_err() {
        return skip(format!("the game records only {} of the rack", match position::count(&pos.racks()[0]) { 0 => "none".into(), n => format!("{n} tiles") }), j);
    }
    // What the turn came to: a play taken off the board is a lost turn.
    let stood = if off { Some((Action::Pass, 0)) } else { t.played };
    e.position = Some(pos.clone());
    let req = Request {
        movetime: Some(r.movetime), multipv: r.top.max(1), interval_ms: 1000, actions: stood.into_iter().collect(), start: Instant::now(), ..Request::default()
    };
    let (report, who) = searched(e, req, stop, |_, _, _| {})?;
    if stop.load(Ordering::Relaxed) && report.stop == Some("stop") {
        return Ok(None);
    }
    if report.lines[0].worlds == 0 {
        let why = if report.stop == Some("error") { "the search failed" } else { "the search had no time to value a move: give it a longer --movetime" };
        return skip(why.into(), j);
    }
    // A phony that stood is no move to recommend.
    let unfit = |a: Action| phony && !off && t.played.is_some_and(|p| p.0 == a);
    let best = report.lines.iter().find(|l| !unfit(l.action)).unwrap_or(&report.lines[0]);
    j.best = Some(format!("{} {}", told(best.action, &pos.board), best.score));
    let mine = stood.and_then(|(a, _)| report.lines.iter().find(|l| l.action == a)).filter(|l| l.worlds > 0);
    if let Some(l) = mine {
        let same = l.action == best.action || is_empty(&pos.board) && mirrored(l.action, best.action);
        j.top = same && !off;
        let win = if same { 0. } else { best.win - l.win };
        let measured = best.spread - l.spread;
        j.cost = Some(Cost {
            win: if unfit(l.action) { win } else { win.max(0.) },
            // The hybrid measures none: its costs are taken as they are.
            se: Some(l.gap_se.max(best.gap_se)).filter(|x| x.is_finite()).unwrap_or(0.),
            points: (measured.is_finite()).then_some(if same { 0. } else { measured }),
        });
    }
    if r.json {
        let mut v = format::json_report(&report, pos, r.top, &mine.map(|l| l.action).into_iter().collect::<Vec<_>>(), "report");
        v["search"] = json!(super::searched_by(&who));
        emit(out, &turn_json(&j, pos, points, mine.map(|l| (l.win, l.spread)), Some(v), None));
        return Ok(Some(j));
    }
    let value = |win: f64, spread: f64| format!("{:>5.1}%{}", win * 100., if spread.is_finite() { format!("  {:>+6.1}", tidy(spread)) } else { String::new() });
    let mut s = match (&j.cost, mine) {
        (Some(_), Some(_)) if j.top => "  the best move\n".to_string(),
        // Level with the search's choice, or ahead of it by less than would
        // change that choice.
        (Some(c), Some(l)) if !off && tidy(c.win * 100.) == 0. && c.points.is_none_or(|p| tidy(p) <= 0.) => {
            format!("  win {:.1}%: as good as the best move\n", l.win * 100.)
        }
        (Some(c), Some(l)) => {
            let spread = if l.spread.is_finite() { format!(", spread {:+.1}", tidy(l.spread)) } else { String::new() };
            let verdict = match c.mistake() {
                _ if unfit(l.action) && c.win < 0. => ": a phony that paid off".to_string(),
                Some(size) => format!(": a {size} mistake"),
                None if c.clear() || c.win < 0.01 => String::new(),
                None => ": too close to call".to_string(),
            };
            format!("  win {:.1}%{spread}{}; it costs {}{verdict}\n", l.win * 100., if off { " after the lost turn" } else { "" }, c.text())
        }
        _ if stood.is_some() => "  its cost is unknown: the search had no time to value it\n".to_string(),
        _ => "  its cost is unknown: the game does not record which tiles\n".to_string(),
    };
    let fit = distinct(report.lines.iter().filter(|l| !unfit(l.action) && l.worlds > 0), |l| l.action, &pos.board);
    for (k, l) in fit.iter().take(r.top).enumerate() {
        s += &format!("  {}. {:<20} {:>4}  {:<7}  {}\n", k + 1, told(l.action, &pos.board), l.score, rack_text(&l.leave), value(l.win, l.spread));
    }
    emit(out, s.trim_end());
    Ok(Some(j))
}

fn turn_json(j: &Judged, pos: &Position, points: i32, value: Option<(f64, f64)>, report: Option<Value>, skipped: Option<&str>) -> String {
    let real = |x: f64| if x.is_finite() { json!(x) } else { Value::Null };
    json!({
        "type": "review-turn", "turn": j.turn, "player": pos.names[0], "seat": j.seat + 1, "rack": rack_text(&pos.racks()[0]),
        "scores": pos.scores, "bag": pos.bag().unwrap_or(0),
        "played": {"gcg": j.played, "score": points, "win": value.map(|v| real(v.0)), "final_spread": value.map(|v| real(v.1))},
        "invalid_words": j.invalid, "challenged_off": j.off, "best_move_played": j.top, "best": j.best,
        "cost": j.cost.map(|c| json!({"win": c.win, "win_se": c.se, "points": c.points})),
        "mistake": j.cost.and_then(|c| c.mistake()), "skipped": skipped, "report": report,
    }).to_string()
}

/// One player's totals.
struct Totals {
    priced: usize,
    best: usize,
    win: f64,
    points: f64,
    sizes: [usize; 3],
}

const SIZES: [&str; 3] = ["small", "medium", "large"];

fn totals(done: &[Judged], seat: usize) -> Totals {
    let mut t = Totals { priced: 0, best: 0, win: 0., points: 0., sizes: [0; 3] };
    for j in done.iter().filter(|j| j.seat == seat) {
        let Some(c) = j.cost else { continue };
        t.priced += 1;
        t.best += usize::from(j.top);
        t.win += c.win;
        t.points += c.points.unwrap_or(0.);
        if let Some(k) = c.mistake().and_then(|m| SIZES.iter().position(|s| *s == m)) {
            t.sizes[k] += 1;
        }
    }
    t
}

/// The turns that cost most, the worst first.
fn worst(done: &[Judged]) -> Vec<&Judged> {
    let mut all: Vec<&Judged> = done.iter().filter(|j| j.cost.is_some_and(|c| c.mistake().is_some())).collect();
    all.sort_by(|a, b| b.cost.map_or(0., |c| c.win).total_cmp(&a.cost.map_or(0., |c| c.win)));
    all.truncate(5);
    all
}

fn summary(done: &[Judged], names: &[String; 2], data: &Data, missing: usize) -> String {
    let wide = names.iter().map(|n| n.chars().count()).max().unwrap_or(0).max(6);
    let mut s = String::from("\nsummary");
    if missing > 0 {
        s += &format!(": stopped with {missing} turns to go");
    }
    s += &format!("\n  {:<wide$}  turns  best move  small  medium  large  cost a turn\n", "player");
    for (seat, name) in names.iter().enumerate() {
        let t = totals(done, seat);
        if t.priced == 0 {
            continue;
        }
        let n = t.priced as f64;
        s += &format!(
            "  {name:<wide$}  {:>5}  {:>9}  {:>5}  {:>6}  {:>5}  {}\n",
            t.priced, t.best, t.sizes[0], t.sizes[1], t.sizes[2], Cost { win: t.win / n, se: 0., points: Some(t.points / n) }.text()
        );
    }
    let bad = worst(done);
    if !bad.is_empty() {
        s += "biggest mistakes\n";
        for j in bad {
            s += &format!(
                "  turn {:<3} {:<wide$}  {}{}, best {}: {}\n",
                j.turn, names[j.seat], j.played, if j.off { " (off)" } else { "" }, j.best.as_deref().unwrap_or("-"), j.cost.map_or(String::new(), |c| c.text())
            );
        }
    }
    let phonies: Vec<&Judged> = done.iter().filter(|j| !j.invalid.is_empty()).collect();
    if phonies.is_empty() {
        s += &format!("every word is valid in {}", data.lexicon);
    } else {
        s += &format!("not valid in {}\n", data.lexicon);
        for j in phonies {
            s += &format!("  turn {:<3} {:<wide$}  {}{}\n", j.turn, names[j.seat], j.invalid.join(", "), if j.off { ", challenged off" } else { ", stood" });
        }
    }
    s.trim_end().to_string()
}

fn summary_json(done: &[Judged], names: &[String; 2], data: &Data, missing: usize) -> String {
    let sides: Vec<Value> = names.iter().enumerate().map(|(seat, name)| {
        let t = totals(done, seat);
        let n = t.priced.max(1) as f64;
        json!({
            "player": name, "seat": seat + 1, "turns": t.priced, "best_moves": t.best, "small": t.sizes[0], "medium": t.sizes[1], "large": t.sizes[2],
            "average_cost": {"win": t.win / n, "points": t.points / n},
        })
    }).collect();
    json!({
        "type": "review-summary", "lexicon": data.lexicon, "turns": done.len(), "turns_left": missing, "players": sides,
        "biggest_mistakes": worst(done).iter().map(|j| json!({
            "turn": j.turn, "player": names[j.seat], "played": j.played, "best": j.best, "cost": j.cost.map(|c| json!({"win": c.win, "points": c.points})),
        })).collect::<Vec<_>>(),
        "invalid_words": done.iter().filter(|j| !j.invalid.is_empty()).map(|j| json!({
            "turn": j.turn, "player": names[j.seat], "words": j.invalid, "challenged_off": j.off,
        })).collect::<Vec<_>>(),
    }).to_string()
}

fn review_command(opts: &Options, args: &[String], out: &Sink) -> Result<i32> {
    let line = Line::read("review", args, &["--gcg", "--movetime", "--player", "--from", "--to", "--top"], &["--json"])?;
    let d = Review::default();
    let r = Review {
        movetime: line.time("--movetime")?.unwrap_or(d.movetime),
        player: line.text("--player").map(str::to_string),
        top: line.count("--top")?.unwrap_or(d.top),
        json: line.has("--json"),
        from: line.count("--from")?,
        to: line.count("--to")?,
    };
    let source::Place::Game(game) = place(&line)? else {
        bail!("usage crab review takes a whole game: a GCG file or a woogles.io address. For one position use crab sim");
    };
    let mut e = Engine::new(opts);
    load_game(&mut e, &game, None)?;
    if position::gcg_lexicon(&game.text).is_none() && !NAMED.load(Ordering::Relaxed) {
        eprintln!("crab: note: {} names no word list, so {} is used; --lexicon CSW24 changes it", game.name, e.data()?.lexicon);
    }
    on_interrupt();
    let finished = review(&mut e, &r, out, &INTERRUPT)?;
    Ok(if finished { 0 } else { INTERRUPTED })
}

/// Review the loaded game in the background; the console's `stop` ends it
/// with its summary.
pub fn start_review(e: &mut Engine, r: Review, out: Sink) -> Result<()> {
    ensure!(e.game.len() > 1, "no-position there is no game to review: load one first");
    let mut twin = e.twin();
    e.start_job(true, move |_, _, stop| {
        if let Err(why) = review(&mut twin, &r, &out, stop) {
            let text = format!("{why:#}");
            emit(&out, &format!("error: {}", text.strip_prefix("usage ").unwrap_or(&text)));
        }
        twin.stop();
    })
}

/// The console's commands from here (`HELP`); `None` for any other.
pub fn console(e: &mut Engine, words: &[&str], out: &Sink) -> Option<Result<()>> {
    let (&name, args) = words.split_first()?;
    let lexicon = |e: &mut Engine| match e.data() {
        Ok(d) => Ok(d),
        Err(_) => e.load(&e.lexicon.clone()),
    };
    Some(match name {
        "check" if !args.is_empty() => lexicon(e).map(|d| emit(out, &check_text(&d, &check(&d, args)))),
        "anagram" if !args.is_empty() => lexicon(e).and_then(|d| {
            let shorter = args[args.len() - 1] == "shorter";
            let tiles = args[..args.len() - usize::from(shorter)].concat();
            emit(out, &anagram_text(&anagrams(&d.kwg, &tiles, shorter)?, &d.lexicon));
            Ok(())
        }),
        "infer" => (|| {
            let top = args.first().map(|n| n.parse().map_err(|_| anyhow!("infer [N], not {n}"))).transpose()?.unwrap_or(15);
            let sink = out.clone();
            infer(e, top, false, move |text| emit(&sink, &text))
        })(),
        "review" => review_words(args).and_then(|r| start_review(e, r, out.clone())),
        "check" | "anagram" => Err(anyhow!("{}", HELP.iter().find(|h| h.0 == name).map_or("", |h| h.2))),
        _ => return None,
    })
}

/// `review [TIME] [player NAME] [from N] [to N] [top N]`.
fn review_words(args: &[&str]) -> Result<Review> {
    let mut r = Review::default();
    let mut rest = args;
    while let [word, more @ ..] = rest {
        if let Some(ms) = duration(word) {
            r.movetime = ms;
            rest = more;
            continue;
        }
        let value = more.first().with_context(|| format!("review: {word} needs a value"))?;
        let number = || value.parse::<usize>().ok().filter(|n| *n > 0).with_context(|| format!("review: {word} takes a number, not {value}"));
        match *word {
            "player" => r.player = Some(value.to_string()),
            "from" => r.from = Some(number()?),
            "to" => r.to = Some(number()?),
            "top" => r.top = number()?,
            other => bail!("review [TIME] [player NAME] [from N] [to N] [top N], not {other}"),
        }
        rest = &more[1..];
    }
    Ok(r)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The free word list of the repository.
    fn free() -> Options {
        let data = concat!(env!("CARGO_MANIFEST_DIR"), "/../data").to_string();
        let mut opts = super::super::options(&["--threads".into(), "2".into(), "--rack-model".into(), "uniform".into()], false).unwrap();
        opts.data = Some(data);
        opts.lexicon = "ENABLE".into();
        opts
    }

    /// What a command wrote.
    #[derive(Clone, Default)]
    struct Written(Arc<std::sync::Mutex<Vec<u8>>>);

    impl std::io::Write for Written {
        fn write(&mut self, b: &[u8]) -> std::io::Result<usize> {
            self.0.lock().unwrap().extend_from_slice(b);
            Ok(b.len())
        }
        fn flush(&mut self) -> std::io::Result<()> {
            Ok(())
        }
    }

    impl Written {
        fn sink(&self) -> Sink {
            Arc::new(std::sync::Mutex::new(Box::new(self.clone())))
        }
        fn lines(&self) -> Vec<Value> {
            String::from_utf8(self.0.lock().unwrap().clone()).unwrap().lines().map(|l| serde_json::from_str(l).unwrap()).collect()
        }
    }

    /// A game with a phony that was challenged off, one that stood, an
    /// exchange of unnamed tiles and a rack known in part.
    const GAME: &str = "#player1 Ann Ann Lee\n#player2 Bob Bob Ray\n#lexicon ENABLE\n\
        >Ann: AEINRST 8D NASTIER +66 66\n\
        >Bob: ABCDEQX D8 .EXQ +20 20\n>Bob: ABCDEQX -- -20 0\n\
        >Ann: EEGLOPV J7 G.OVE +17 83\n\
        >Bob: ABCDEQX 11H DX. +11 11\n\
        >Ann: ELPRRUU -3 +0 83\n\
        >Bob: AIL 12A AIL +1 1\n";

    #[test]
    fn a_review_prices_every_turn_it_can() {
        let _serial = super::super::tests::serial();
        let mut e = Engine::new(&free());
        // The last line's score is wrong: a game is checked as it loads.
        assert!(e.load_gcg_text(GAME, None).is_err());
        let game = GAME.lines().take(9).collect::<Vec<_>>().join("\n");
        e.load_gcg_text(&game, None).unwrap();
        let written = Written::default();
        let stop = AtomicBool::new(false);
        // On a full machine 300 ms went by before the first world.
        let r = Review { movetime: 1_500, json: true, ..Review::default() };
        assert!(review(&mut e, &r, &written.sink(), &stop).unwrap());
        let lines = written.lines();
        assert_eq!(lines.len(), 6, "five turns and the summary");
        assert_eq!(lines[1]["challenged_off"], true);
        assert_eq!(lines[1]["invalid_words"][0], "NEXQ");
        assert!(lines[1]["cost"]["win"].as_f64().unwrap() > 0., "a lost turn costs something: {}", lines[1]);
        assert_eq!(lines[3]["challenged_off"], false);
        assert_eq!(lines[3]["invalid_words"][0], "DXE");
        assert!(lines[3]["cost"].is_object(), "a phony that stood is priced: {}", lines[3]);
        assert!(lines[4]["cost"].is_null() && lines[4]["best"].is_string(), "unnamed tiles have no cost: {}", lines[4]);
        assert_eq!(lines[5]["invalid_words"].as_array().unwrap().len(), 2);
        assert_eq!(lines[5]["players"][1]["turns"], 2);
    }

    /// An endgame given less time than the interval between reports, whose
    /// own last report comes too late, still answers with a level it
    /// finished: not with the best static move, and a review skips no turn.
    #[test]
    fn a_short_endgame_that_ends_late_is_answered_from_its_search() {
        let _serial = super::super::tests::serial();
        const ENDGAME: &str = "5PLEWS4C/9CHINTZ/3WEBBIER4A/9I1G2R/9M1E3/7MOP1O3/6FEU1GI3/5TATTlED3/6Q2AR1A2/2V2YIN1XU1UH1/F1INJERA2NORIA/A1TOONS3DEETS/D1A1E7I1K/GULLY9O/E13I DELNORS/ 327/362 0";
        let hold = &super::super::HOLD_ANALYSIS;
        let written = Written::default();
        hold.store(true, Ordering::Release);
        let ended = std::thread::scope(|s| {
            // The command ends its session, which waits for the held search.
            s.spawn(|| {
                let late = Instant::now() + Duration::from_secs(30);
                while written.0.lock().unwrap().is_empty() && Instant::now() < late {
                    std::thread::sleep(Duration::from_millis(5));
                }
                hold.store(false, Ordering::Release);
            });
            let args = ["--cgp", ENDGAME, "--movetime", "900ms", "--json"].map(String::from);
            analysis("endgame", &free(), &args, &written.sink())
        });
        assert_eq!(ended.unwrap(), 0);
        let told = written.lines();
        assert!(told.len() == 1 && told[0]["stop"] == "movetime" && told[0]["level"].as_u64().unwrap() > 0, "{told:?}");

        let mut e = Engine::new(&free());
        e.set_cgp(ENDGAME).unwrap();
        let turn = |text: &str, seat| Turn { before: e.position().unwrap().clone(), played: Some((Action::Pass, 0)), text: text.into(), seat, lines: Vec::new() };
        e.game = vec![turn("pass", 0), turn("", 1)];
        let written = Written::default();
        let r = Review { movetime: 900, json: true, ..Review::default() };
        hold.store(true, Ordering::Release);
        let done = review(&mut e, &r, &written.sink(), &AtomicBool::new(false));
        hold.store(false, Ordering::Release);
        assert!(done.unwrap());
        let told = &written.lines()[0];
        assert!(told["skipped"].is_null() && told["cost"].is_object() && told["report"]["level"].as_u64().unwrap() > 0, "{told}");
    }

    #[test]
    fn a_line_is_read_or_refused() {
        let words = |t: &str| t.split_whitespace().map(str::to_string).collect::<Vec<_>>();
        let l = Line::read("sim", &words("a.gcg --turn=3 --movetime 1.5m --json"), &["--turn", "--movetime"], &["--json"]).unwrap();
        assert_eq!((l.words.len(), l.count("--turn").unwrap(), l.time("--movetime").unwrap(), l.has("--json")), (1, Some(3), Some(90_000), true));
        for bad in ["a.gcg --turm 3", "a.gcg --turn", "a.gcg -x"] {
            assert!(Line::read("sim", &words(bad), &["--turn"], &[]).is_err(), "{bad}");
        }
        for (t, ms) in [("10s", Some(10_000)), ("5000", Some(5_000)), ("250ms", Some(250)), ("0", None), ("-1s", None), ("x", None), ("nan", None)] {
            assert_eq!(duration(t), ms, "{t}");
        }
        assert_eq!((apart("check", "chekc"), apart("sim", "sim"), apart("peg", "gen")), (1, 0, 2));
        // Every command has a page, and every page an example of itself.
        for p in PAGES.iter().filter(|p| !p.name.is_empty()) {
            let text = help(Some(p.name)).unwrap();
            assert!(p.example.starts_with(&format!("crab {}", p.name)) && !text.contains('@'), "{text}");
        }
    }
}
