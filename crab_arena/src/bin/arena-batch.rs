use anyhow::{Context, Result, ensure};
use std::{
    env, fs,
    io::Write,
    path::{Path, PathBuf},
    process::Command,
    sync::atomic::{AtomicUsize, Ordering},
    thread,
    time::SystemTime,
};

fn run(args: &[String], runner: &Path, task: usize) -> Result<()> {
    let cross = task < 100;
    let (sub, id, seed, p1, exe1) = if cross {
        ("", task, 1000 + task, "macondo", &args[2])
    } else {
        ("self", task - 100, 1900 + task, "magpie", &args[3])
    };
    let folder = Path::new(&args[0]).join(sub);
    let dest = folder.join(format!("pair-{id:04}.json"));
    let resume = args.get(5).is_some_and(|s| s == "--resume");
    if resume && dest.exists() {
        return Ok(());
    }
    let mut attempt = folder.join(format!("pair-{id:04}.attempt"));
    if resume && attempt.exists() {
        let mut n = 2;
        while attempt.exists() {
            attempt = folder.join(format!("pair-{id:04}.attempt-{n}"));
            n += 1;
        }
        eprintln!("explicit resume: seed {seed}, attempt {}", n - 1);
    }
    let mut log = fs::File::create_new(&attempt)?;
    ensure!(!dest.exists(), "existing transcript");
    writeln!(log, "started {:?}, seed {seed}", SystemTime::now())?;
    let status = Command::new(runner)
        .arg("run")
        .arg(&dest)
        .arg(&args[1])
        .args([seed.to_string(), "60000".into()])
        .args([p1, exe1, "magpie", &args[3], &args[4], "phase", "400"])
        .stdout(log.try_clone()?)
        .stderr(log.try_clone()?)
        .status()?;
    writeln!(log, "finished {:?}, status {status}", SystemTime::now())?;
    ensure!(status.success(), "see attempt log for {}", dest.display());
    let m: serde_json::Value = serde_json::from_slice(&fs::read(&dest)?)?;
    ensure!(
        m["games"]
            .as_array()
            .context("missing games")?
            .iter()
            .all(|g| g["expired_actor"].is_null()),
        "forfeit in {}",
        dest.display()
    );
    println!("published {}", dest.display());
    Ok(())
}

fn main() -> Result<()> {
    let args: Vec<_> = env::args().skip(1).collect();
    ensure!(
        args.len() == 5 || (args.len() == 6 && args[5] == "--resume"),
        "arena-batch ROOT KWG MACONDO MAGPIE MAGPIE_DATA"
    );
    fs::create_dir_all(Path::new(&args[0]).join("self"))?;
    let runner: PathBuf =
        env::current_exe()?.with_file_name(format!("crab-arena{}", env::consts::EXE_SUFFIX));
    let next = AtomicUsize::new(0);
    thread::scope(|scope| {
        let workers: Vec<_> = (0..6)
            .map(|_| {
                scope.spawn(|| -> Result<()> {
                    loop {
                        let task = next.fetch_add(1, Ordering::SeqCst);
                        if task >= 116 {
                            return Ok(());
                        }
                        if let Err(e) = run(&args, &runner, task) {
                            next.store(116, Ordering::SeqCst);
                            return Err(e);
                        }
                    }
                })
            })
            .collect();
        let mut failure = None;
        for worker in workers {
            if let Err(e) = worker.join().expect("worker panic") {
                eprintln!("{e:#}");
                failure = Some(e);
            }
        }
        match failure {
            Some(e) => Err(e),
            None => Ok(()),
        }
    })
}
