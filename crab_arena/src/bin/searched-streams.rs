//! Run two bounded production queues against a common deadline.
use std::{
    env, io,
    process::{Command, ExitCode},
    thread,
    time::{SystemTime, UNIX_EPOCH},
};

const GAMES: u64 = 64;
const SUFFIX_DOMAIN: u64 = 6_000_000;
const WORKERS: u64 = 6;

fn assignment(first: u64, suffix: bool, available: u64) -> (u64, u64, u64) {
    (
        first + if suffix { SUFFIX_DOMAIN } else { 0 },
        GAMES,
        (available / 2).clamp(1, WORKERS),
    )
}

fn run(
    args: &[String],
    suffix: bool,
    start: u64,
    games: u64,
    end: f64,
    initial_workers: u64,
) -> Result<(), String> {
    let mut workers = initial_workers;
    for _ in 0..100 {
        let now = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_err(|e| e.to_string())?
            .as_secs_f64();
        if now >= end {
            return Ok(());
        }
        let status = Command::new(&args[1])
            .args([&args[2], &args[3]])
            .arg(if suffix { "suffix" } else { "full" })
            .arg(start.to_string())
            .arg(games.to_string())
            .arg(workers.to_string())
            .arg(((end - now).ceil() as u64).to_string())
            .status()
            .map_err(|e| e.to_string())?;
        match status.code() {
            Some(0) => return Ok(()),
            Some(74) => workers = (workers / 2).max(1),
            Some(75) => workers = initial_workers,
            _ => return Err(format!("stream {start} failed: {status}")),
        }
    }
    Err(format!("too many restarts on stream {start}"))
}

// Each durable grant reserves eight unique seeds. Replaying a lane after a
// restart first verifies its existing measured grants through the worker.
fn shared(args: &[String], first: u64, end: f64, workers: u64, sources: u64) -> Result<(), String> {
    use std::{fs, path::Path, sync::Mutex};
    let journal = Path::new(&args[3]).with_extension("grants");
    let mut grants: Vec<(usize, bool)> = Vec::new();
    if journal.exists() {
        for line in fs::read_to_string(&journal)
            .map_err(|e| e.to_string())?
            .lines()
        {
            grants.push(match line {
                "0 full" => (0, false),
                "1 full" => (1, false),
                "1 suffix" => (1, true),
                _ => return Err("invalid stream grant".into()),
            });
        }
    }
    let grants = Mutex::new(grants);
    thread::scope(|scope| {
        let lanes = [0, 1].map(|lane| {
            scope.spawn({
                let grants = &grants;
                let journal = &journal;
                move || -> Result<(), String> {
                    let mut cursor = 0;
                    loop {
                        if SystemTime::now()
                            .duration_since(UNIX_EPOCH)
                            .unwrap()
                            .as_secs_f64()
                            >= end
                        {
                            break;
                        }
                        let (suffix, offset) = {
                            let mut g = grants.lock().unwrap();
                            let existing = (cursor..g.len()).find(|&i| g[i].0 == lane);
                            let i = if let Some(i) = existing {
                                i
                            } else {
                                if g.len() >= 16 {
                                    break;
                                }
                                let used = g.iter().filter(|x| x.1).count() as u64;
                                let suffix = lane == 1 && used < sources;
                                g.push((lane, suffix));
                                let content: String = g
                                    .iter()
                                    .map(|(l, s)| {
                                        format!("{l} {}\n", if *s { "suffix" } else { "full" })
                                    })
                                    .collect();
                                let tmp = journal.with_extension("grants.tmp");
                                fs::write(&tmp, content)
                                    .and_then(|_| fs::rename(tmp, journal))
                                    .map_err(|e| e.to_string())?;
                                g.len() - 1
                            };
                            cursor = i + 1;
                            let suffix = g[i].1;
                            (
                                suffix,
                                8 * g[..i].iter().filter(|x| x.1 == suffix).count() as u64,
                            )
                        };
                        let start = first + offset + if suffix { SUFFIX_DOMAIN } else { 0 };
                        let full_workers = (workers / 3).max(1);
                        let width = if lane == 0 {
                            full_workers
                        } else {
                            workers - full_workers
                        };
                        run(args, suffix, start, 8, end, width)?;
                    }
                    Ok(())
                }
            })
        });
        for lane in lanes {
            lane.join().map_err(|_| "stream lane panicked")??;
        }
        Ok(())
    })
}

fn main() -> Result<ExitCode, Box<dyn std::error::Error>> {
    let args: Vec<_> = env::args().collect();
    if !(7..=8).contains(&args.len()) {
        return Err("usage: searched-streams PYTHON WORKER ROSTER FIRST END WORKERS".into());
    }
    let first = args[4].parse()?;
    let end = args[5].parse()?;
    let available = args[6].parse()?;
    if !(2..=12).contains(&available) || !f64::is_finite(end) {
        return Err("invalid wave capacity or deadline".into());
    }
    if args.len() == 8 {
        shared(&args, first, end, available, args[7].parse()?)?;
        return Ok(ExitCode::SUCCESS);
    }
    thread::scope(|s| -> io::Result<()> {
        let args = &args;
        let jobs = [false, true].map(|suffix| {
            s.spawn(move || {
                let (start, games, w) = assignment(first, suffix, available);
                run(args, suffix, start, games, end, w)
            })
        });
        for job in jobs {
            job.join()
                .map_err(|_| io::Error::other("stream panicked"))?
                .map_err(io::Error::other)?;
        }
        Ok(())
    })?;
    Ok(ExitCode::SUCCESS)
}
