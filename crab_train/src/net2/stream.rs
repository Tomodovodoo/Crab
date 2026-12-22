//! Parallel loading of warm-start shards into packed training records, and the
//! measurements a full run reports (peak host memory, sampled GPU utilization).
//!
//! Worker threads take whole shards, replay and regenerate their legal moves,
//! pack each decision (and its training mirror) and drop the moves, so the host
//! never holds the corpus's `PackedMove` lists. Shard results are merged in
//! shard order, so decision ids match a serial load.
use super::data::{self, Views};
use super::gpu::Packed;
use crate::data::{Position, Split};
use crab_core::klv::Klv;
use crab_core::movegen::Kwg;
use crab_inference::net2;
use std::collections::BTreeMap;
use std::io::BufRead;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Instant;

pub struct Loaded {
    /// Recorded decisions. Legal moves are kept only for validation and test.
    pub data: Vec<Position>,
    pub views: Vec<Views>,
    /// Recorded decisions in the same order, then the training mirrors.
    pub packed: Packed,
    /// Score + KLV2 leave and raw score per legal row of each recorded decision.
    pub equity: Vec<Vec<f64>>,
    pub raw: Vec<Vec<f64>>,
    /// The static policy's equity per legal row: score plus its exact leave
    /// term, which with an empty bag is the going-out rule.
    pub static_equity: Vec<Vec<f64>>,
    /// The same with the leave term rounded to 1/128 point, as the
    /// static-equity base of the policy logit packs it (net2::klv_term).
    pub static_rounded: Vec<Vec<f64>>,
    pub mirrors: usize,
    pub workers: usize,
    pub seconds: f64,
}

struct Shard {
    data: Vec<Position>,
    views: Vec<Views>,
    packed: Packed,
    mirrored: Packed,
    equity: Vec<Vec<f64>>,
    raw: Vec<Vec<f64>>,
    static_equity: Vec<Vec<f64>>,
    static_rounded: Vec<Vec<f64>>,
}

fn shard(kwg: &Kwg, klv: &Klv, path: &str, bins: usize, mirror: bool, only: Option<Split>) -> Shard {
    let (data, views) = data::load_split(kwg, &[path.to_string()], only);
    let mut out = Shard { data: Vec::with_capacity(data.len()), views: Vec::with_capacity(data.len()), packed: Packed::default(), mirrored: Packed::default(), equity: Vec::new(), raw: Vec::new(), static_equity: Vec::new(), static_rounded: Vec::new() };
    // The mover's static leave terms, packed with every row (rounded) for the static-equity base.
    let exact = |p: &Position| net2::static_leave_terms(klv, &p.rack, &p.moves, net2::static_opponent(&p.board, &p.rack, p.bag).as_ref());
    let terms = |p: &Position| net2::klv_terms(klv, &p.rack, &p.moves, net2::static_opponent(&p.board, &p.rack, p.bag).as_ref());
    for (mut p, v) in data.into_iter().zip(views) {
        let exact = exact(&p);
        p.klv = terms(&p);
        out.static_equity.push(p.moves.iter().zip(&exact).map(|(m, &k)| f64::from(m.score) + f64::from(k)).collect());
        out.equity.push((0..p.moves.len()).map(|r| f64::from(p.moves[r].score) + f64::from(klv.leave_value(&p.leave(r)))).collect());
        out.raw.push(p.moves.iter().map(|m| f64::from(m.score)).collect());
        out.static_rounded.push(p.moves.iter().zip(&p.klv).map(|(m, &k)| f64::from(m.score) + f64::from(k)).collect());
        out.packed.push(bins, &p, &v);
        if p.split == Split::Train {
            if mirror {
                let (mut mp, mv) = data::mirror(kwg, &p, &v);
                mp.klv = terms(&mp);
                out.mirrored.push(bins, &mp, &mv);
            }
            p.moves = Vec::new();
            p.klv = Vec::new();
        }
        out.data.push(p);
        out.views.push(v);
    }
    out
}

/// Loads `shards` on `workers` threads. Ids follow shard order, mirrors last.
pub fn load(kwg: &Kwg, klv: &Klv, shards: &[String], bins: usize, mirror: bool, workers: usize) -> Loaded {
    load_split(kwg, klv, shards, bins, mirror, workers, None)
}

/// As `load`, keeping only decisions of `only` when given; others are never generated or packed.
pub fn load_split(kwg: &Kwg, klv: &Klv, shards: &[String], bins: usize, mirror: bool, workers: usize, only: Option<Split>) -> Loaded {
    let started = Instant::now();
    let workers = workers.clamp(1, shards.len().max(1));
    let next = AtomicUsize::new(0);
    let (tx, rx) = std::sync::mpsc::channel::<(usize, Shard)>();
    let mut l = Loaded { data: Vec::new(), views: Vec::new(), packed: Packed::default(), equity: Vec::new(), raw: Vec::new(), static_equity: Vec::new(), static_rounded: Vec::new(), mirrors: 0, workers, seconds: 0.0 };
    let (mut recorded, mut mirrored) = (Vec::new(), Vec::new());
    std::thread::scope(|s| {
        for _ in 0..workers {
            let (tx, next) = (tx.clone(), &next);
            s.spawn(move || {
                loop {
                    let i = next.fetch_add(1, Ordering::Relaxed);
                    if i >= shards.len() {
                        break;
                    }
                    tx.send((i, shard(kwg, klv, &shards[i], bins, mirror, only))).unwrap();
                }
            });
        }
        drop(tx);
        // Merge in shard order as results arrive; out-of-order shards wait here.
        let mut pending = BTreeMap::new();
        let mut want = 0;
        for (i, sh) in rx {
            pending.insert(i, sh);
            while let Some(sh) = pending.remove(&want) {
                l.data.extend(sh.data);
                l.views.extend(sh.views);
                l.equity.extend(sh.equity);
                l.raw.extend(sh.raw);
                l.static_equity.extend(sh.static_equity);
                l.static_rounded.extend(sh.static_rounded);
                recorded.push(sh.packed);
                mirrored.push(sh.mirrored);
                want += 1;
            }
        }
        assert_eq!(want, shards.len(), "a loader worker failed");
    });
    l.mirrors = mirrored.iter().map(Packed::len).sum();
    recorded.extend(mirrored);
    l.packed = Packed::concat(recorded);
    l.seconds = started.elapsed().as_secs_f64();
    l
}

/// Logical processors in this process's affinity mask.
#[cfg(windows)]
pub fn affinity_processors() -> usize {
    use windows_sys::Win32::System::Threading::{GetCurrentProcess, GetProcessAffinityMask};
    let (mut process, mut system) = (0usize, 0usize);
    assert!(unsafe { GetProcessAffinityMask(GetCurrentProcess(), &mut process, &mut system) } != 0);
    process.count_ones() as usize
}

#[cfg(not(windows))]
pub fn affinity_processors() -> usize {
    std::thread::available_parallelism().map_or(1, |n| n.get())
}

/// Peak working set of this process in bytes.
#[cfg(windows)]
pub fn peak_working_set() -> usize {
    use windows_sys::Win32::System::ProcessStatus::{K32GetProcessMemoryInfo, PROCESS_MEMORY_COUNTERS};
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    let mut c: PROCESS_MEMORY_COUNTERS = unsafe { std::mem::zeroed() };
    c.cb = size_of::<PROCESS_MEMORY_COUNTERS>() as u32;
    assert!(unsafe { K32GetProcessMemoryInfo(GetCurrentProcess(), &mut c, c.cb) } != 0);
    c.PeakWorkingSetSize
}

#[cfg(not(windows))]
pub fn peak_working_set() -> usize {
    0
}

/// nvidia-smi sampling of device utilization and memory every `ms` milliseconds.
pub struct GpuSampler {
    child: std::process::Child,
    reader: std::thread::JoinHandle<Vec<(f64, f64)>>,
}

#[derive(Clone, Copy, Debug)]
pub struct GpuSamples {
    pub samples: usize,
    /// Mean and peak device utilization in percent.
    pub mean_util: f64,
    pub peak_util: f64,
    /// Peak device memory in use, all processes, in MiB.
    pub peak_mib: f64,
}

impl GpuSampler {
    pub fn start(ms: u32) -> Self {
        let mut child = std::process::Command::new("nvidia-smi")
            .args(["--query-gpu=utilization.gpu,memory.used", "--format=csv,noheader,nounits", &format!("-lms={ms}")])
            .stdout(std::process::Stdio::piped())
            .stderr(std::process::Stdio::null())
            .spawn()
            .expect("nvidia-smi");
        let out = child.stdout.take().unwrap();
        let reader = std::thread::spawn(move || {
            std::io::BufReader::new(out)
                .lines()
                .map_while(Result::ok)
                .filter_map(|l| {
                    let (u, m) = l.split_once(',')?;
                    Some((u.trim().parse().ok()?, m.trim().parse().ok()?))
                })
                .collect()
        });
        Self { child, reader }
    }

    pub fn stop(mut self) -> GpuSamples {
        let _ = self.child.kill();
        let _ = self.child.wait();
        let s = self.reader.join().unwrap();
        let n = s.len().max(1) as f64;
        GpuSamples {
            samples: s.len(),
            mean_util: s.iter().map(|x| x.0).sum::<f64>() / n,
            peak_util: s.iter().map(|x| x.0).fold(0.0, f64::max),
            peak_mib: s.iter().map(|x| x.1).fold(0.0, f64::max),
        }
    }
}
