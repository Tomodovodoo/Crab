//! Workstation scheduler. The judge and training queues share one process table.
use anyhow::{Context, Result, bail, ensure};
use crab_arena::{
    factual::digest,
    seed_domains,
    greedy_leaf::{
        EXTENSION_DEV, EXTENSION_GAMES, EXTENSION_SEEDS, extension_band,
    },
};
use serde_json::{Value, json};
use std::{
    collections::{BTreeMap, HashSet, VecDeque},
    fs::{self, File, OpenOptions},
    io::Write,
    path::{Path, PathBuf},
    process::{Child, Command, Stdio},
    sync::{
        Mutex,
        atomic::{AtomicBool, Ordering},
    },
    thread,
    time::{Duration, UNIX_EPOCH},
};
#[path = "greedy_feed/catalog.rs"]
mod catalog;
const TRAIN: u64 = 6403000000000000000;
const PILOT: u64 = 6404000000000000000;
// Confirmation domains are private: `None` here, read from `seed_domains`.
const PUBLIC_BASE: [Option<u64>; 8] = [
    Some(6401000000000000000),
    None,
    Some(TRAIN),
    Some(PILOT),
    Some(6405000000000000000),
    None,
    Some(EXTENSION_DEV),
    None,
];
fn base(s: usize) -> Result<u64> {
    match PUBLIC_BASE[s] {
        Some(b) => Ok(b),
        None => seed_domains::get(&format!("greedy-leaf/{}", NAMES[s])),
    }
}
const NAMES: [&str; 8] = [
    "dev",
    "confirmation",
    "train",
    "pilot",
    "dev-edge",
    "confirmation-edge",
    "dev-extension",
    "confirmation-extension",
];
const REG: &str = "supplement-registration.json";
const EXT_REG: &str = "full-band-extension.json";
const POLL: Duration = Duration::from_millis(200);
const JUDGE_CORES: [usize; 2] = [16, 18];
const VOLUME_CORES: [usize; 7] = [6, 8, 10, 12, 14, 20, 22];
fn read(p: &Path) -> Result<Value> {
    Ok(serde_json::from_reader(
        File::open(p).with_context(|| p.display().to_string())?,
    )?)
}
fn publish(p: &Path, value: &Value, immutable: bool) -> Result<()> {
    if p.exists() {
        let old = read(p)?;
        if old == *value {
            return Ok(());
        }
        ensure!(!immutable, "immutable file changed: {}", p.display());
    }
    let mut tmp = tempfile::NamedTempFile::new_in(p.parent().context("parent")?)?;
    serde_json::to_writer(&mut tmp, value)?;
    tmp.flush()?;
    let mut retries = 0;
    loop {
        match tmp.persist(p) {
            Ok(_) => return Ok(()),
            Err(e) if e.error.kind() == std::io::ErrorKind::PermissionDenied && retries < 20 => {
                retries += 1;
                tmp = e.file;
                thread::sleep(Duration::from_millis(50));
            }
            Err(e) => return Err(e.error.into()),
        }
    }
}
struct Binary {
    path: PathBuf,
    sha: String,
}
struct Feed {
    root: PathBuf,
    kwg: PathBuf,
    klv: PathBuf,
    bins: [Binary; 3],
    extension: Option<Binary>,
    active: Mutex<HashSet<usize>>,
    failed: AtomicBool,
    judges_done: AtomicBool,
}
impl Feed {
    fn dir(&self, s: usize) -> PathBuf {
        self.root.join(NAMES[s])
    }
    fn job(&self, s: usize, g: u64, phase: &str) -> PathBuf {
        self.dir(s).join(format!("{g}-{phase}"))
    }
    fn binary(&self, s: usize) -> &Binary {
        if s >= 6 {
            return self
                .extension
                .as_ref()
                .expect("registered extension writer");
        }
        &self.bins[match s {
            0 | 1 => 0,
            2 | 3 => 1,
            _ => 2,
        }]
    }
    fn hold(&self) -> Result<Option<Value>> {
        let request = self.root.join("timing-request.json");
        if !request.exists() {
            return Ok(None);
        }
        let id = read(&request)?["id"].clone();
        ensure!(id.is_string());
        let returned = self.root.join("timing-returned.json");
        Ok((!returned.exists() || read(&returned)?["id"] != id).then_some(id))
    }
    fn cpus(&self) -> Result<Vec<usize>> {
        let cpus: Vec<usize> = serde_json::from_value(read(&self.root.join("cores.json"))?)?;
        ensure!(
            !cpus.is_empty()
                && cpus
                    .iter()
                    .all(|c| JUDGE_CORES.contains(c) || VOLUME_CORES.contains(c))
        );
        Ok(cpus)
    }
    fn judge_cpus(&self) -> Result<Vec<usize>> {
        let p = self.root.join("judge-cores.json");
        if !p.exists() {
            return Ok(JUDGE_CORES.to_vec());
        }
        let v: Vec<usize> = serde_json::from_value(read(&p)?)?;
        ensure!(
            !v.is_empty()
                && v.iter()
                    .all(|c| VOLUME_CORES.contains(c) || JUDGE_CORES.contains(c))
                && v.iter().collect::<HashSet<_>>().len() == v.len(),
            "invalid judge cores"
        );
        Ok(v)
    }
    fn check(&self) -> Result<()> {
        ensure!(!self.failed.load(Ordering::Acquire), "peer worker stopped");
        Ok(())
    }
    fn verify(&self, s: usize, g: u64, phase: &str) -> Result<bool> {
        let dir = self.job(s, g, phase);
        let path = dir.join("receipt.json");
        if !path.exists() {
            return Ok(false);
        }
        let r = read(&path)?;
        ensure!(
            r["split"] == NAMES[s]
                && r["game"] == g
                && r["mode"] == phase
                && r["exe_sha256"] == self.binary(s).sha,
            "bad job identity: {}",
            path.display()
        );
        let files = r["files"].as_object().context("file index")?;
        let names: &[&str] = if phase == "acquire" {
            &["roots.json"]
        } else {
            &["fields.json", "cells.bin"]
        };
        ensure!(files.len() == names.len());
        for &name in names {
            let file = dir.join(name);
            ensure!(
                r["files"][name]["bytes"] == file.metadata()?.len()
                    && r["files"][name]["sha256"] == digest(&file)?,
                "file mismatch: {}",
                file.display()
            )
        }
        ensure!(r["root_sha256"] == digest(&self.job(s, g, "acquire").join("roots.json"))?);
        Ok(true)
    }
    fn start(
        &self,
        s: usize,
        phase: &'static str,
        game: u64,
        cpu: usize,
        parallel: bool,
    ) -> Result<Option<Worker<'_>>> {
        let training = matches!(s, 2 | 3);
        if parallel
            && !self.judges_done.load(Ordering::Acquire)
            && self.judge_cpus()?.contains(&cpu) == training
        {
            return Ok(None);
        }
        let mut active = self.active.lock().unwrap();
        if active.contains(&cpu) || self.hold()?.is_some() {
            return Ok(None);
        }
        let log = OpenOptions::new()
            .create(true)
            .append(true)
            .open(self.root.join("workers.log"))?;
        let mut child = Command::new(&self.binary(s).path)
            .arg(phase)
            .arg(&self.kwg)
            .arg(&self.klv)
            .arg(NAMES[s])
            .arg(game.to_string())
            .arg(self.dir(s))
            .stdout(Stdio::from(log.try_clone()?))
            .stderr(Stdio::from(log))
            .spawn()?;
        if let Err(e) = pin(&child, cpu) {
            let _ = child.kill();
            let _ = child.wait();
            return Err(e);
        }
        active.insert(cpu);
        Ok(Some(Worker {
            child,
            game,
            cpu,
            feed: self,
            phase,
        }))
    }
    fn reap(&self, s: usize, live: &mut Vec<Worker<'_>>) -> Result<Vec<(u64, &'static str)>> {
        let mut finished = Vec::new();
        for i in (0..live.len()).rev() {
            if let Some(code) = live[i].child.try_wait()? {
                let worker = live.swap_remove(i);
                ensure!(
                    code.success() && self.verify(s, worker.game, worker.phase)?,
                    "{} {} {}: {code}",
                    NAMES[s],
                    worker.game,
                    worker.phase
                );
                finished.push((worker.game, worker.phase));
            }
        }
        Ok(finished)
    }
    fn run(&self, s: usize, phase: &'static str, games: &[u64], parallel: bool) -> Result<()> {
        let mut todo = VecDeque::new();
        for &game in games {
            self.check()?;
            if !self.verify(s, game, phase)? {
                todo.push_back(game)
            }
        }
        let mut live = Vec::<Worker>::new();
        while !todo.is_empty() || !live.is_empty() {
            self.check()?;
            self.reap(s, &mut live)?;
            if !todo.is_empty() {
                for cpu in self.cpus()? {
                    let Some(&game) = todo.front() else { break };
                    if let Some(worker) = self.start(s, phase, game, cpu, parallel)? {
                        live.push(worker);
                        todo.pop_front();
                    }
                }
            }
            if !todo.is_empty() || !live.is_empty() {
                thread::sleep(POLL)
            }
        }
        Ok(())
    }
}
struct Worker<'a> {
    child: Child,
    game: u64,
    cpu: usize,
    feed: &'a Feed,
    phase: &'static str,
}
struct StopOnPanic<'a>(&'a AtomicBool);
impl Drop for StopOnPanic<'_> {
    fn drop(&mut self) {
        if thread::panicking() {
            self.0.store(true, Ordering::Release);
        }
    }
}
impl Drop for Worker<'_> {
    fn drop(&mut self) {
        let _ = self.child.wait();
        self.feed.active.lock().unwrap().remove(&self.cpu);
    }
}
#[cfg(windows)]
fn pin(child: &Child, cpu: usize) -> Result<()> {
    use std::os::windows::io::AsRawHandle;
    let ok = unsafe {
        windows_sys::Win32::System::Threading::SetProcessAffinityMask(
            child.as_raw_handle(),
            1usize << cpu,
        )
    };
    if ok == 0 {
        return Err(std::io::Error::last_os_error().into());
    }
    Ok(())
}
#[cfg(not(windows))]
fn pin(_: &Child, _: usize) -> Result<()> {
    bail!("physical-core scheduling requires Windows")
}

fn main() -> Result<()> {
    ensure!(cfg!(windows), "Windows workstation only");
    let args: Vec<PathBuf> = std::env::args_os().skip(1).map(PathBuf::from).collect();
    let [root, judge, training, edge, kwg, klv, tail @ ..] = args.as_slice() else {
        bail!("greedy-leaf-feed ROOT JUDGE_EXE TRAIN_EXE EDGE_EXE KWG KLV [ADDITIONAL_JUDGE]")
    };
    let additional_judges = match tail {
        [] => Vec::new(),
        [name] if name.to_str() == Some("both-confirmation") => vec![1, 7],
        [name] => vec![
            [1, 4, 5, 6, 7]
                .into_iter()
                .find(|&s| name.to_str() == Some(NAMES[s]))
                .context("unknown additional judge")?,
        ],
        _ => bail!("request one judge or both-confirmation"),
    };
    fs::create_dir_all(root)?;
    let lock = OpenOptions::new()
        .read(true)
        .write(true)
        .create(true)
        .truncate(false)
        .open(root.join("coordinator.lock"))?;
    lock.try_lock()
        .context("workspace producer already running")?;
    let bin = |p: &PathBuf| -> Result<Binary> {
        Ok(Binary {
            path: p.clone(),
            sha: digest(p)?,
        })
    };
    let f = Feed {
        root: root.clone(),
        kwg: kwg.clone(),
        klv: klv.clone(),
        bins: [bin(judge)?, bin(training)?, bin(edge)?],
        extension: if additional_judges.iter().any(|&s| s >= 6) {
            Some(bin(&root.join("greedy-leaf-extension.exe"))?)
        } else {
            None
        },
        active: Mutex::default(),
        failed: false.into(),
        judges_done: false.into(),
    };
    let policy = f.policy()?;
    thread::scope(|scope| -> Result<()> {
        let (tx, rx) = std::sync::mpsc::channel();
        // Freeze both original rosters and selectors before releasing pilot work.
        let (ready, gate) = std::sync::mpsc::sync_channel(1);
        let sender = tx.clone();
        let feed = &f;
        scope.spawn(move || {
            let _guard = StopOnPanic(&feed.failed);
            let result = (|| {
                for s in [0, 1] {
                    let g = feed.roster(s, false)?;
                    feed.stage(s, &g, "selection", false)?;
                }
                ready.send(())?;
                for s in std::iter::once(0).chain(additional_judges) {
                    let g = feed.roster(s, true)?;
                    if s >= 4 {
                        feed.stage(s, &g, "selection", true)?;
                    }
                    feed.stage(s, &g, "grade", true)?;
                }
                feed.judges_done.store(true, Ordering::Release);
                Ok(())
            })();
            if result.is_err() {
                feed.failed.store(true, Ordering::Release)
            }
            let _ = sender.send(result);
        });
        scope.spawn(move || {
            let _guard = StopOnPanic(&feed.failed);
            let result = (|| {
                gate.recv()?;
                feed.training(&policy)
            })();
            if result.is_err() {
                feed.failed.store(true, Ordering::Release)
            }
            let _ = tx.send(result);
        });
        let mut done = 0;
        let mut error = None;
        while done < 2 {
            match rx.recv_timeout(POLL) {
                Ok(r) => {
                    done += 1;
                    if let Err(e) = r {
                        error.get_or_insert(e);
                    }
                }
                Err(std::sync::mpsc::RecvTimeoutError::Disconnected) => {
                    bail!("scheduler thread exited unexpectedly")
                }
                Err(_) => {}
            }
            let watch = (|| -> Result<()> {
                let live = f.active.lock().unwrap();
                if live.is_empty() {
                    if let Some(id) = f.hold()? {
                        publish(
                            &root.join("feeder-parked.json"),
                            &json!({"id":id,"workers":0}),
                            false,
                        )?;
                    }
                }
                Ok(())
            })();
            if let Err(e) = watch {
                error.get_or_insert(e);
                f.failed.store(true, Ordering::Release)
            }
        }
        if let Some(e) = error {
            return Err(e);
        }
        Ok(())
    })
}
