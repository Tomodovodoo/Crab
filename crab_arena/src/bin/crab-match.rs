use anyhow::{Context, Result, ensure};
use std::{
    collections::{BTreeMap, BTreeSet},
    env, fs,
    io::Write,
    path::{Path, PathBuf},
    process::Command,
    sync::atomic::{AtomicUsize, Ordering},
    thread,
    time::{Duration, SystemTime},
};

// Each headroom job has one physical core for the entire seed pair.
fn assignments(log: &str) -> Result<BTreeMap<String, usize>> {
    let mut jobs = BTreeMap::new();
    for line in log.lines().filter(|l| l.starts_with("start ")) {
        let mut fields = line.split_whitespace().skip(1);
        let stem = fields.next().context("missing job")?;
        let cpu = fields
            .next()
            .and_then(|s| s.strip_prefix("cpu="))
            .context("missing cpu")?
            .parse()?;
        ensure!(jobs.insert(stem.to_owned(), cpu).is_none(), "duplicate job");
    }
    ensure!(
        jobs.len() == 12 && jobs.values().collect::<BTreeSet<_>>().len() == jobs.len(),
        "expected 12 distinct headroom core assignments"
    );
    Ok(jobs)
}

fn pair(args: &[String], exe: &Path, index: usize, cpu: usize) -> Result<()> {
    let engine = if index % 2 == 0 { "macondo" } else { "magpie" };
    let id = index / 2;
    let stem = format!("pair-{id:04}");
    let dir = Path::new(&args[0]).join(engine);
    let record = dir.join(format!("{stem}.json"));
    ensure!(!record.exists(), "existing {}", record.display());
    let mut log = fs::File::create_new(dir.join(format!("{stem}.attempt")))?;
    writeln!(log, "start {:?} cpu={cpu}", SystemTime::now())?;
    let status = Command::new(exe)
        .arg("run")
        .arg(&record)
        .arg(&args[2])
        .arg((40000 + id).to_string())
        .args([
            "60000",
            "crab",
            &args[3],
            engine,
            &args[4 + index % 2],
            &args[6],
            "phase",
        ])
        .env("CRAB_ARENA_CPU_MASK", (1usize << cpu).to_string())
        .stdout(log.try_clone()?)
        .stderr(log.try_clone()?)
        .status()?;
    writeln!(log, "exit {status} {:?}", SystemTime::now())?;
    ensure!(status.success(), "failed {engine}/{stem}");
    println!("completed {engine}/{stem} cpu={cpu}");
    Ok(())
}

#[derive(serde::Deserialize)]
struct Record {
    players: [String; 2],
    builds_sha256: [String; 2],
    crab_exe_sha256: String,
    clock_ns: u64,
    cap_ms: Option<u64>,
    second_clock_ns: Option<u64>,
    seed: u64,
    args: Vec<String>,
    games: Vec<Leg>,
}

#[derive(serde::Deserialize)]
struct Leg {
    seats: [usize; 2],
    score: [i32; 2],
    expired_actor: Option<usize>,
}

fn report(root: &Path, kwg: &str, exe: &Path) -> Result<()> {
    for engine in ["macondo", "magpie"] {
        let mut rates = Vec::new();
        let mut forfeits = [0; 2];
        let mut first_seat_points = 0.;
        let mut frozen = None;
        for id in 0..60 {
            let path = root.join(engine).join(format!("pair-{id:04}.json"));
            let m: Record = serde_json::from_reader(
                fs::File::open(&path).with_context(|| path.display().to_string())?,
            )?;
            ensure!(
                m.players == ["crab", engine]
                    && m.seed == 40000 + id
                    && m.games.len() == 2
                    && m.clock_ns == 60_000_000_000
                    && m.second_clock_ns.is_none()
                    && m.cap_ms.is_none()
                    && m.args.get(10).is_some_and(|s| s == "phase"),
                "invalid match {}",
                path.display()
            );
            let versions = (m.builds_sha256, m.crab_exe_sha256);
            ensure!(
                *frozen.get_or_insert_with(|| versions.clone()) == versions,
                "engine build or leaves changed"
            );
            let replay = Command::new(exe)
                .arg("replay")
                .arg(&path)
                .arg(kwg)
                .output()?;
            ensure!(
                replay.status.success(),
                "{}: {}",
                path.display(),
                String::from_utf8_lossy(&replay.stderr)
            );
            let mut pair = 0.;
            for (leg, g) in m.games.iter().enumerate() {
                ensure!(g.seats == [leg, 1 - leg], "incorrect seats");
                let p = if let Some(actor) = g.expired_actor {
                    forfeits[actor] += 1;
                    f64::from(actor != 0)
                } else {
                    match g.score[leg].cmp(&g.score[1 - leg]) {
                        std::cmp::Ordering::Greater => 1.,
                        std::cmp::Ordering::Less => 0.,
                        std::cmp::Ordering::Equal => 0.5,
                    }
                };
                if leg == 0 {
                    first_seat_points += p;
                }
                pair += p;
            }
            rates.push(pair / 2.);
        }
        let mean = rates.iter().sum::<f64>() / 60.;
        let half =
            2.001 * (rates.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / (59. * 60.)).sqrt();
        println!(
            "Crab vs {engine} (phase, 60 s per player) {:.1}/120 match points, {:.3} (paired 95% CI {:.3}..{:.3}), Crab first {first_seat_points}/60",
            mean * 120.,
            mean,
            (mean - half).max(0.),
            (mean + half).min(1.)
        );
        if forfeits != [0, 0] {
            println!("Clock forfeits, Crab {} and {engine} {}", forfeits[0], forfeits[1]);
        }
    }
    Ok(())
}
fn main() -> Result<()> {
    let args: Vec<_> = env::args().skip(1).collect();
    let exe: PathBuf =
        env::current_exe()?.with_file_name(format!("crab-arena{}", env::consts::EXE_SUFFIX));
    if args.len() == 3 && args[0] == "report" {
        return report(Path::new(&args[1]), &args[2], &exe);
    }
    ensure!(
        args.len() == 7,
        "crab-match ROOT HEADROOM_DRIVER_LOG KWG KLV MACONDO MAGPIE MAGPIE_DATA"
    );
    let jobs = assignments(&fs::read_to_string(&args[1])?)?;
    for engine in ["macondo", "magpie"] {
        ensure!(
            Path::new(&args[0])
                .join(engine)
                .join("pair-0000.json")
                .is_file(),
            "first pair required for {engine}"
        );
    }
    let next = AtomicUsize::new(2);
    thread::scope(|scope| {
        let mut workers = Vec::new();
        for (stem, cpu) in jobs {
            let (args, exe, next) = (&args, &exe, &next);
            workers.push(scope.spawn(move || -> Result<()> {
                let done = format!("finished {stem}");
                while next.load(Ordering::SeqCst) < 120 {
                    if fs::read_to_string(&args[1])?.lines().any(|l| l == done) {
                        break;
                    }
                    thread::sleep(Duration::from_secs(2));
                }
                loop {
                    let i = next.fetch_add(1, Ordering::SeqCst);
                    if i >= 120 {
                        return Ok(());
                    }
                    if let Err(err) = pair(args, exe, i, cpu) {
                        next.store(120, Ordering::SeqCst);
                        return Err(err);
                    }
                }
            }));
        }
        let mut errors = Vec::new();
        for worker in workers {
            if let Err(err) = worker.join().expect("worker panicked") {
                errors.push(err.to_string())
            }
        }
        ensure!(errors.is_empty(), "{}", errors.join(", "));
        Ok(())
    })
}
