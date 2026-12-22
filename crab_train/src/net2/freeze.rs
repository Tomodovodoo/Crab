//! crab_train net2-freeze <mixed-cap root> <out list> [--need N] [--snapshot]
//!
//! Freezes the training list of the hard-label PCR distillation fit: the
//! parts of the first set of sealed manifests whose distinct policy-eligible
//! training states, not shared with held-out eligible states (net2-distill's
//! count pass, `distill::count`), reach N (default 50,000).
//!
//! Sealed manifests are `<root>/pilot/manifest.json` and
//! `<root>/seed-*/manifest.json` (both seed bases); a manifest appears by
//! atomic rename once its parts are complete. Every minute the sealed set is
//! re-read. While its raw eligible training count is below N nothing is
//! counted; afterwards each new set is counted exactly (parts are read once).
//!
//! The first set that passes is published, each file created exclusively and
//! never rewritten: `<out>` (one part per line, the fit's --train-list),
//! `<out>.parts.tsv` (part, manifest sha256, verified against the file),
//! `<out>.json` (provenance and counts), and last `<out>.ready`. The command
//! then returns. `<out>.lock`, published atomically with the writer's process
//! id, admits one writer: an existing lock is never removed automatically. A
//! live holder is an error; a dead one is reported for the operator to remove
//! after checking. If `<out>` exists without
//! `<out>.ready` (an interrupted publish), that list stays the frozen set and
//! only the missing files are completed. With `<out>.ready` present it
//! verifies the publication and returns.
//!
//! --snapshot counts the current sealed set once and writes nothing.
use super::distill::{Count, count, distinct};
use crate::sha256;
use serde_json::{Value, json};
use std::collections::HashMap;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

struct Manifest {
    path: PathBuf,
    first_seed: u64,
    /// (part path, manifest sha256, eligible train, rows by split, eligible by split)
    parts: Vec<(String, String, [u64; 3], [u64; 3])>,
}

fn sealed(root: &Path) -> Vec<Manifest> {
    let mut dirs: Vec<PathBuf> = std::fs::read_dir(root)
        .unwrap_or_else(|e| panic!("{}: {e}", root.display()))
        .map(|e| e.unwrap().path())
        .filter(|p| p.file_name().and_then(|n| n.to_str()).is_some_and(|n| n == "pilot" || n.starts_with("seed-")))
        .filter(|p| p.join("manifest.json").is_file())
        .collect();
    dirs.sort();
    dirs.into_iter()
        .map(|dir| {
            let path = dir.join("manifest.json");
            let m: Value = serde_json::from_str(&std::fs::read_to_string(&path).unwrap()).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
            let triple = |v: &Value| -> [u64; 3] { std::array::from_fn(|k| v[k].as_u64().expect("manifest count")) };
            let parts = m["shards"]
                .as_array()
                .expect("manifest shards")
                .iter()
                .map(|s| {
                    let file = dir.join(s["file"].as_str().expect("shard file"));
                    (file.to_string_lossy().replace('\\', "/"), s["sha256"].as_str().expect("shard sha256").to_string(), triple(&s["rows"]), triple(&s["eligible"]))
                })
                .collect();
            Manifest { path, first_seed: m["config"]["first_seed"].as_u64().expect("first seed"), parts }
        })
        .collect()
}

fn check_unique(ms: &[Manifest]) {
    let mut seeds: Vec<u64> = ms.iter().map(|m| m.first_seed).collect();
    seeds.sort_unstable();
    assert!(seeds.windows(2).all(|w| w[0] != w[1]), "two manifests share a first seed");
    let parts: Vec<&(String, String, [u64; 3], [u64; 3])> = ms.iter().flat_map(|m| &m.parts).collect();
    let (mut files, mut shas): (Vec<&str>, Vec<&str>) = parts.iter().map(|p| (p.0.as_str(), p.1.as_str())).unzip();
    files.sort_unstable();
    shas.sort_unstable();
    assert!(files.windows(2).all(|w| w[0] != w[1]) && shas.windows(2).all(|w| w[0] != w[1]), "duplicate part");
}

fn totals(ms: &[Manifest]) -> ([u64; 3], [u64; 3]) {
    let sum = |f: fn(&(String, String, [u64; 3], [u64; 3])) -> [u64; 3]| -> [u64; 3] {
        std::array::from_fn(|k| ms.iter().flat_map(|m| &m.parts).map(|p| f(p)[k]).sum())
    };
    (sum(|p| p.3), sum(|p| p.2))
}

/// Exact distinct states of `parts`, counting each part once across calls.
fn exact(cache: &mut HashMap<String, Count>, parts: &[String]) -> (usize, usize) {
    for p in parts {
        if !cache.contains_key(p) {
            cache.insert(p.clone(), count(p));
        }
    }
    let counts: Vec<&Count> = parts.iter().map(|p| &cache[p]).collect();
    distinct(counts.into_iter(), std::iter::empty::<&Count>())
}

fn utc(t: SystemTime) -> String {
    let s = t.duration_since(UNIX_EPOCH).unwrap().as_secs() as i64;
    let (days, rem) = (s.div_euclid(86_400), s.rem_euclid(86_400));
    // Civil date from days since 1970-01-01 (Howard Hinnant's algorithm).
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z.rem_euclid(146_097);
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let (d, m) = (doy - (153 * mp + 2) / 5 + 1, if mp < 10 { mp + 3 } else { mp - 9 });
    let y = yoe + era * 400 + i64::from(m <= 2);
    format!("{y:04}-{m:02}-{d:02}T{:02}:{:02}:{:02}Z", rem / 3600, rem / 60 % 60, rem % 60)
}

/// Creates `path` with `data`, failing if it exists.
fn create(path: &Path, data: &[u8]) {
    let dir = path.parent().filter(|p| !p.as_os_str().is_empty()).unwrap_or(Path::new("."));
    let mut file = tempfile::NamedTempFile::new_in(dir).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    file.write_all(data).unwrap();
    file.as_file().sync_all().unwrap();
    file.persist_noclobber(path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
}

#[cfg(windows)]
fn alive(pid: u32) -> bool {
    use windows_sys::Win32::Foundation::CloseHandle;
    use windows_sys::Win32::System::Threading::{GetExitCodeProcess, OpenProcess, PROCESS_QUERY_LIMITED_INFORMATION};
    const STILL_ACTIVE: u32 = 259;
    // SAFETY: plain Win32 calls on a handle this function owns and closes.
    unsafe {
        let h = OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, 0, pid);
        if h.is_null() {
            return false;
        }
        let mut code = 0u32;
        let ok = GetExitCodeProcess(h, &mut code) != 0;
        CloseHandle(h);
        ok && code == STILL_ACTIVE
    }
}

#[cfg(not(windows))]
fn alive(pid: u32) -> bool {
    Path::new(&format!("/proc/{pid}")).exists()
}

/// The single writer at `out`. The lock appears atomically with its process
/// id (temporary file, then a no-clobber rename), so no reader sees it empty.
struct Lock(PathBuf);

impl Lock {
    fn take(out: &str) -> Self {
        let path = PathBuf::from(format!("{out}.lock"));
        let dir = path.parent().filter(|p| !p.as_os_str().is_empty()).unwrap_or(Path::new("."));
        let mut file = tempfile::NamedTempFile::new_in(dir).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
        write!(file, "{}", std::process::id()).unwrap();
        file.as_file().sync_all().unwrap();
        match file.persist_noclobber(&path) {
            Ok(_) => Self(path),
            Err(e) if e.error.kind() == std::io::ErrorKind::AlreadyExists => {
                let text = std::fs::read_to_string(&path).unwrap_or_default();
                match text.trim().parse::<u32>() {
                    Ok(pid) if alive(pid) => panic!("{}: writer {pid} is running", path.display()),
                    _ => panic!("{}: stale lock ({:?}); remove it after checking that no net2-freeze writes {out}", path.display(), text.trim()),
                }
            }
            Err(e) => panic!("{}: {}", path.display(), e.error),
        }
    }
}

impl Drop for Lock {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

pub fn run(root: &str, out: &str, need: usize, snapshot: bool) {
    let root = Path::new(root);
    let mut cache = HashMap::new();
    if snapshot {
        let ms = sealed(root);
        check_unique(&ms);
        let parts: Vec<String> = ms.iter().flat_map(|m| m.parts.iter().map(|p| p.0.clone())).collect();
        let (e, r) = totals(&ms);
        let (n, shared) = exact(&mut cache, &parts);
        println!("snapshot: {} manifests, {} parts; eligible train/val/test {e:?}, rows {r:?}; {n} distinct eligible train states ({shared} shared with held-out); nothing written", ms.len(), parts.len());
        return;
    }
    let _lock = Lock::take(out);
    let (list, tsv, report, ready) = (PathBuf::from(out), PathBuf::from(format!("{out}.parts.tsv")), PathBuf::from(format!("{out}.json")), PathBuf::from(format!("{out}.ready")));
    let read_list = || -> Vec<String> { std::fs::read_to_string(&list).unwrap().lines().filter(|l| !l.is_empty()).map(String::from).collect() };

    // The frozen set: an existing list (interrupted or complete publish), or the first sealed set that passes.
    let (ms, parts) = if list.exists() {
        let parts = read_list();
        let ms: Vec<Manifest> = sealed(root).into_iter().filter(|m| m.parts.iter().any(|p| parts.contains(&p.0))).collect();
        let named: Vec<String> = ms.iter().flat_map(|m| m.parts.iter().map(|p| p.0.clone())).collect();
        assert!(named == parts, "{}: the frozen list is not whole sealed manifests in order", list.display());
        println!("resuming the frozen list {} ({} parts)", list.display(), parts.len());
        (ms, parts)
    } else {
        let mut seen = usize::MAX;
        loop {
            let ms = sealed(root);
            let (e, _) = totals(&ms);
            if e[0] as usize >= need && ms.len() != seen {
                seen = ms.len();
                check_unique(&ms);
                let parts: Vec<String> = ms.iter().flat_map(|m| m.parts.iter().map(|p| p.0.clone())).collect();
                let (n, shared) = exact(&mut cache, &parts);
                println!("{}: {} manifests, raw eligible train {}, {n} distinct ({shared} shared with held-out)", utc(SystemTime::now()), ms.len(), e[0]);
                if n >= need {
                    break (ms, parts);
                }
            }
            std::thread::sleep(Duration::from_secs(60));
        }
    };
    check_unique(&ms);
    let entries: Vec<&(String, String, [u64; 3], [u64; 3])> = ms.iter().flat_map(|m| &m.parts).collect();
    if !ready.exists() {
        for (p, sha, _, _) in &entries {
            let actual = sha256(&std::fs::read(p).unwrap_or_else(|e| panic!("{p}: {e}")));
            assert!(&actual == sha, "{p}: sha256 {actual}, manifest {sha}");
        }
    }
    let (n, shared) = exact(&mut cache, &parts);
    assert!(n >= need, "the frozen list has {n} distinct eligible train states, below {need}");
    let (e, r) = totals(&ms);
    if !list.exists() {
        create(&list, parts.iter().map(|p| format!("{p}\n")).collect::<String>().as_bytes());
    }
    if !tsv.exists() {
        create(&tsv, entries.iter().map(|(p, h, _, _)| format!("{p}\t{h}\n")).collect::<String>().as_bytes());
    }
    let summary = json!({
        "writer": "crab_train net2-freeze", "frozen": utc(SystemTime::now()),
        "manifests": ms.iter().map(|m| m.path.to_string_lossy().replace('\\', "/")).collect::<Vec<_>>(),
        "parts": parts.len(), "eligible_train_val_test": e, "rows_train_val_test": r,
        "distinct_eligible_train_states": n, "train_states_shared_with_held_out": shared, "need": need,
        "list_sha256": sha256(&std::fs::read(&list).unwrap()),
    });
    if !report.exists() {
        create(&report, serde_json::to_string_pretty(&summary).unwrap().as_bytes());
    }
    // Every published file must describe this one set.
    assert!(read_list() == parts, "{}: changed", list.display());
    let tsv_parts: Vec<String> = std::fs::read_to_string(&tsv).unwrap().lines().map(|l| l.split('\t').next().unwrap().to_string()).collect();
    assert!(tsv_parts == parts, "{}: does not match the list", tsv.display());
    let reported: Value = serde_json::from_str(&std::fs::read_to_string(&report).unwrap()).unwrap();
    assert!(reported["parts"].as_u64() == Some(parts.len() as u64) && reported["distinct_eligible_train_states"].as_u64() == Some(n as u64), "{}: does not match the list", report.display());
    if !ready.exists() {
        create(&ready, format!("{}\n", summary["list_sha256"].as_str().unwrap()).as_bytes());
    }
    println!("READY {}: {} manifests, {} parts, {n} distinct eligible train states ({shared} shared with held-out), list sha256 {}", list.display(), ms.len(), parts.len(), summary["list_sha256"].as_str().unwrap());
}
