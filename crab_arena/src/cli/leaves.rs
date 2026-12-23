//! `crab leaves NAME`: make a word list's own leave values by fast self-play.
use super::{Data, Engine, Options, Sink, emit, lexica::locate};
use anyhow::{Context, Result, anyhow, bail, ensure};
use crab_arena::lexica as store;
use crab_core::{klv::Klv, leaves::{self, Progress, Settings}};
use std::{
    io::{IsTerminal, Write},
    path::PathBuf,
    sync::{Arc, Mutex, atomic::{AtomicBool, Ordering}},
    time::{Duration, Instant},
};

pub const HELP: &[(&str, &str, &str)] = &[(
    "leaves",
    "make leave values for your own word list",
    "leaves NAME [--minutes 5]\n\
     Leave values say what the tiles you keep after a move are worth. Lists from `fetch` have\n\
     them. For a list of your own, Crab plays fast games against itself and works them out, in\n\
     5 minutes or as many as you give, 1 to 10. You can go on meanwhile. `leaves` alone shows\n\
     how far it is, and `leaves stop` ends it early and keeps what it has.\n\
     Example: leaves CLUB",
)];
const USAGE: &str = "crab leaves NAME [--minutes 1..10] [--threads N] [--out FILE] [--data DIR]";
const MINUTES: f64 = 5.;

/// What to make, and with what.
#[derive(Clone, Debug)]
pub struct Job {
    pub name: String,
    /// For everything, the games at the end included.
    pub minutes: f64,
    pub threads: usize,
    pub data: Option<String>,
    /// Where to write; NAME.klv2 in Crab's own folder if not given.
    pub out: Option<PathBuf>,
}

impl Job {
    fn parse(args: &[&str], threads: usize, data: Option<String>) -> Result<Self> {
        let mut job = Self { name: String::new(), minutes: MINUTES, threads, data, out: None };
        let mut it = args.iter();
        while let Some(&arg) = it.next() {
            let mut value = || it.next().ok_or_else(|| anyhow!("usage {arg} needs a value: {USAGE}"));
            match arg {
                "--minutes" => {
                    let v = value()?;
                    job.minutes = v.parse().ok().filter(|m| (1. ..=10.).contains(m)).with_context(|| format!("usage --minutes takes 1 to 10, not {v}"))?;
                }
                "--out" => job.out = Some(value()?.into()),
                flag if flag.starts_with('-') => bail!("usage unknown flag {flag}: {USAGE}"),
                name if job.name.is_empty() => job.name = name.to_ascii_uppercase(),
                other => bail!("usage one word list at a time, not also {other}: {USAGE}"),
            }
        }
        ensure!(!job.name.is_empty(), "usage {USAGE}");
        Ok(job)
    }
}

/// Make the table and store it; what to tell the user. `stop` ends it early
/// with what it has. `say` gets a line to show twice a second.
pub fn make(job: &Job, stop: &AtomicBool, mut say: impl FnMut(&str)) -> Result<String> {
    let start = Instant::now();
    let name = &job.name;
    let at = locate(job.data.as_deref(), name);
    let own = store::dir().ok();
    let inside = |path: &PathBuf| path.parent() == own.as_deref();
    // Crab would go on reading the table that came with the list.
    if job.out.is_none() && (store::fetchable(name) || at.as_ref().and_then(|l| l.klv.as_ref()).is_some_and(|klv| !inside(klv))) {
        bail!("bad-option {name} comes with leave values, and Crab uses those. To make others all the same, say where they go: crab leaves {name} --out FILE");
    }
    let data = Data::find(job.data.as_deref(), name)?;
    let total = Duration::from_secs_f64(job.minutes * 60.);
    // The games at the end, and as much again for the sums after each round.
    let games = Duration::from_secs(10);
    let settings = Settings { time: total.saturating_sub(start.elapsed() + games * 2), threads: job.threads, seed: 1, lowest_bag: 1 };
    let show = |p: &Progress| {
        let left = total.saturating_sub(start.elapsed()).as_secs();
        format!("{name}: {:.1} million racks tried, about {}:{:02} left", p.racks as f64 / 1e6, left / 60, left % 60)
    };
    let Some(bytes) = leaves::generate(&data.kwg, &settings, stop, |p| say(&show(p))) else {
        bail!("x-crab-stopped too few games for leave values, so nothing was written: give it more time");
    };
    let table = Klv::from_bytes(&bytes).map_err(|e| anyhow!("x-crab-internal {e}"))?;
    say(&format!("{name}: playing the new leave values against the ones in use"));
    let end = Instant::now() + games;
    let c = leaves::compare(&data.kwg, &table, &data.klv, u64::MAX, job.threads, 2, &|| Instant::now() >= end);
    let path = match &job.out {
        Some(path) => {
            std::fs::write(path, &bytes).with_context(|| format!("x-crab-write-failed {}", path.display()))?;
            path.clone()
        }
        None => {
            // The two files are looked for side by side.
            if let Some(kwg) = at.map(|l| l.kwg).filter(|kwg| !inside(kwg)) {
                store::save(&format!("{name}.kwg"), &std::fs::read(&kwg).with_context(|| format!("x-crab-data-read-failed {}", kwg.display()))?)?;
            }
            store::save(&format!("{name}.klv2"), &bytes)?
        }
    };
    Ok(format!(
        "{name}: leave values saved as {}\nAgainst the ones used until now they scored {:+.1} points a game (give or take {:.1}) in {} games of fast play.",
        path.display(), c.margin, 2. * c.margin_se, c.games
    ))
}

/// The command. Progress goes to stderr, the result to stdout.
pub fn run(opts: &Options) -> Result<()> {
    let args: Vec<&str> = opts.rest.iter().map(String::as_str).collect();
    let job = Job::parse(&args, opts.threads, opts.data.clone())?;
    let stop = Arc::new(AtomicBool::new(false));
    let live = std::io::stderr().is_terminal();
    if live && std::io::stdin().is_terminal() {
        eprintln!("Crab plays fast games against itself to learn what the tiles you keep are worth, for up to {} minutes.\nEnter ends it early and keeps what it has.", job.minutes);
        let stop = stop.clone();
        std::thread::spawn(move || {
            if std::io::stdin().read_line(&mut String::new()).is_ok_and(|n| n > 0) {
                stop.store(true, Ordering::Relaxed);
            }
        });
    }
    let mut told: Option<Instant> = None;
    let made = make(&job, &stop, |line| {
        // One changing line on a terminal, a line now and then in a log.
        if live {
            eprint!("\r{line:<72}");
            let _ = std::io::stderr().flush();
        } else if told.is_none_or(|t| t.elapsed() >= Duration::from_secs(15)) {
            told = Some(Instant::now());
            eprintln!("{line}");
        }
    });
    if live {
        eprint!("\r{:<72}\r", "");
    }
    println!("{}", made?);
    Ok(())
}

/// The console's one job in the background.
struct Behind {
    name: String,
    stop: Arc<AtomicBool>,
    line: String,
    done: bool,
}
static BEHIND: Mutex<Option<Behind>> = Mutex::new(None);

/// `leaves ...` in the console. It must see every command: new values come
/// into use with the first one after they are done.
pub fn console(e: &mut Engine, words: &[&str], out: &Sink) -> Option<Result<()>> {
    let mut behind = BEHIND.lock().unwrap_or_else(|p| p.into_inner());
    if let Some(job) = behind.take_if(|job| job.done) {
        e.library.remove(&job.name);
        if e.lexicon == job.name && let Err(why) = e.reload(&job.name) {
            return Some(Err(why));
        }
    }
    let ["leaves", args @ ..] = words else { return None };
    Some((|| {
        match (args, behind.as_ref()) {
            ([], None) => bail!("usage leaves NAME, for example: leaves {}", e.lexicon),
            ([], Some(job)) => emit(out, &job.line),
            (["stop"], None) => emit(out, "No leave values are being made."),
            (["stop"], Some(job)) => job.stop.store(true, Ordering::Relaxed),
            (_, Some(job)) => bail!("x-crab-busy leave values for {} are being made; `leaves stop` ends that early", job.name),
            (_, None) => {
                let job = Job::parse(args, e.threads, e.data_dir.clone())?;
                let stop = Arc::new(AtomicBool::new(false));
                emit(out, &format!("Making leave values for {} in the background, for up to {} minutes. `leaves` shows how far it is.", job.name, job.minutes));
                *behind = Some(Behind { name: job.name.clone(), stop: stop.clone(), line: format!("{}: reading the words", job.name), done: false });
                let out = out.clone();
                std::thread::spawn(move || {
                    let set = |change: &dyn Fn(&mut Behind)| {
                        if let Some(job) = BEHIND.lock().unwrap_or_else(|p| p.into_inner()).as_mut() {
                            change(job);
                        }
                    };
                    let made = make(&job, &stop, |line| set(&|b| b.line = line.into()));
                    set(&|b| b.done = true);
                    emit(&out, &made.unwrap_or_else(|why| format!("{why:#}")));
                });
            }
        }
        Ok(())
    })())
}
