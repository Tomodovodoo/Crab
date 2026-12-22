//! Word lists: where Crab keeps its own, and how it fetches one it does not
//! have.
//!
//! A lexicon is two files, `NAME.kwg` (the word graph) and `NAME.klv2` (the
//! leave values). Crab's own folder holds them side by side:
//! `%LOCALAPPDATA%\crab\lexica` (Windows), `~/Library/Application
//! Support/crab/lexica` (macOS), `$XDG_DATA_HOME/crab/lexica` or
//! `~/.local/share/crab/lexica` (elsewhere); `CRAB_LEXICA_DIR` moves it.
//!
//! [`fetch`] gets the published English lists from woogles.io, where Macondo
//! gets them too, onto the user's own computer: Crab ships none of them. Each
//! file is fetched once and kept. `CRAB_LEXICON_URL` names a mirror with the
//! same file names, and `CRAB_OFFLINE=1` turns fetching off.
//!
//! The site answers a name it does not have with status 200 and a web page.
//! So a file counts only when its SHA-256 is one of [`PUBLISHED`], or the one
//! the site itself states in the answer's headers (a newer file), and when it
//! loads. It gets its name only then, so no half file is ever found under it.
//!
//! Everything said here goes to stderr (and to [`also_tell`]'s listener),
//! never into a protocol's answers.

use crate::weights::{Check, Failed, Why, create_fresh, get_checked, part_beside, sha256_file, sweep, write_whole};
use anyhow::{Result, anyhow, bail};
use crab_core::{klv::Klv, movegen::Kwg};
use std::collections::HashMap;
use std::fs;
use std::io::ErrorKind;
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::time::{Duration, Instant};

/// The lexicon a session uses when nothing names another.
pub const DEFAULT: &str = "NWL23";
/// Where the published lists are.
pub const SITE: &str = "https://woogles.io/wasm/2026";

/// One published lexicon: the bytes and SHA-256 of its two files.
pub struct Published {
    pub name: &'static str,
    pub kwg: (u64, &'static str),
    pub klv: (u64, &'static str),
}

const LEAVES: u64 = 3_663_488;

/// The published files as they were on 22 December 2026.
pub const PUBLISHED: [Published; 7] = [
    Published { name: "NWL23", kwg: (4_918_448, "950492fe8d4c75ad5e595c756d10c5ec671a711fe5b21a5dd05eef63b21d688f"), klv: (LEAVES, "c9526d6e2e4bd7735e9542dc257a337064ee776048c81773625c4bbfb18cb02a") },
    Published { name: "NWL20", kwg: (4_820_488, "e78c28b1cc024fa0da696255da0e1fb02cb5e54f866c89af9eac8d7b58c7c582"), klv: (LEAVES, "f3c1303f5f8ed4893755ed0d83af7a927a172e9acf6021267972c83defa9b7aa") },
    Published { name: "NWL18", kwg: (3_426_792, "ee2d237bce69950eb9d66d5749f1726cc20475c1eee7f5c9749b75fe614c2fb7"), klv: (LEAVES, "c951f0804b297a47062b7c48ae059d1b71945b58dd8fd1adf1e17d2e56320350") },
    Published { name: "CSW24", kwg: (6_181_048, "958e90762fa94057ae3380eeec2849feaaeee575dcd0a49c1744d53e90c18eca"), klv: (LEAVES, "9f3266615444d35bc9fe65f0b456fbbcff96c9dd6018f6361b9d860aaef8290d") },
    Published { name: "CSW21", kwg: (6_155_408, "f67c0d14fdeab983f792ed96b4ad6435dc81c538cc9407a4f89445efee8e02e1"), klv: (LEAVES, "a0eeca631f99c43d118bc325e86689f5ae325175cf33f52acadd60cda78d3566") },
    Published { name: "CSW19", kwg: (4_805_800, "4ed606997173b300b24fbd7006cd883e4a1bc9d1f845c8ab305ed807800b6700"), klv: (LEAVES, "ab92937edb2f64fc5a453ffad03c418c2d5a918a5e91e82a19e0beb39cc703b6") },
    Published { name: "ECWL", kwg: (1_496_352, "4f6461493bac9be7d3ec77a2010e6179a32bb3318402744df242a66542a4fe73"), klv: (LEAVES, "f8be7982b9f538c2a14b4601a9f1bc9b68b54e24b4cb8f623d2eb846d7316389") },
];

/// No published file is near this size.
const MOST: u64 = 64 << 20;

/// A fetch that failed is not tried again by itself for this long: the next
/// position gets the same answer at once.
const REST: Duration = Duration::from_secs(30);

/// A lexicon's two files.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Files {
    pub kwg: PathBuf,
    pub klv: PathBuf,
}

pub fn published(name: &str) -> Option<&'static Published> {
    PUBLISHED.iter().find(|p| p.name.eq_ignore_ascii_case(name))
}

/// Whether Crab fetches this lexicon: a published one, or a later edition of
/// NWL or CSW, whose files the site vouches for itself. Any other name is
/// never looked for on the network.
pub fn fetchable(name: &str) -> bool {
    let edition = |family: &str| name.strip_prefix(family).is_some_and(|y| y.len() == 2 && y.bytes().all(|b| b.is_ascii_digit()) && y >= "24");
    published(name).is_some() || edition("NWL") || edition("CSW")
}

/// Who owns a published list.
pub fn owner(name: &str) -> &'static str {
    match name.get(..3) {
        Some("NWL") => "the North American Word Game Players Association (NASPA)",
        Some("CSW") => "Collins, an imprint of HarperCollins Publishers",
        _ => "Fj00 (it is the Common English Lexicon)",
    }
}

/// Crab's own folder of word lists. The call does not create it.
pub fn dir() -> Result<PathBuf> {
    let env = |k: &str| std::env::var_os(k).filter(|v| !v.is_empty()).map(PathBuf::from);
    if let Some(d) = env("CRAB_LEXICA_DIR") {
        return Ok(d);
    }
    let data = if cfg!(windows) {
        env("LOCALAPPDATA").or_else(|| env("USERPROFILE").map(|h| h.join("AppData").join("Local")))
    } else if cfg!(target_os = "macos") {
        env("HOME").map(|h| h.join("Library/Application Support"))
    } else {
        env("XDG_DATA_HOME").or_else(|| env("HOME").map(|h| h.join(".local/share")))
    };
    data.map(|d| d.join("crab").join("lexica")).ok_or_else(|| anyhow!("this user has no home folder: set CRAB_LEXICA_DIR to a folder for the word lists"))
}

/// Where a list goes when Crab's own folder cannot be written. Other users
/// may write here too, so only a file with a known hash is read from it.
fn spare_dir() -> PathBuf {
    let user: String = std::env::var("USER").unwrap_or_default().chars().filter(char::is_ascii_alphanumeric).collect();
    std::env::temp_dir().join(if user.is_empty() { "crab-lexica".into() } else { format!("crab-lexica-{user}") })
}

fn site() -> String {
    let url = std::env::var("CRAB_LEXICON_URL").ok().filter(|u| !u.is_empty()).unwrap_or_else(|| SITE.into());
    url.trim_end_matches('/').to_string()
}

/// `https://woogles.io/wasm/2026` as people say it: `woogles.io`.
fn host(url: &str) -> &str {
    url.split_once("://").map_or(url, |(_, rest)| rest.split('/').next().filter(|h| !h.is_empty()).unwrap_or(url))
}

/// The files' names and what is known of each.
fn parts(name: &str) -> [(String, Option<(u64, &'static str)>); 2] {
    let p = published(name);
    [(format!("{name}.kwg"), p.map(|p| p.kwg)), (format!("{name}.klv2"), p.map(|p| p.klv))]
}

/// Write `file` (`MYLIST.kwg`, say) into Crab's own folder, whole or not at
/// all, replacing what was there.
pub fn save(file: &str, bytes: &[u8]) -> Result<PathBuf> {
    let to = dir()?.join(file);
    write_whole(&to, bytes).map_err(|e| anyhow!(unwritable(&to, e.kind(), &e.to_string())))?;
    Ok(to)
}

fn unwritable(to: &Path, kind: ErrorKind, detail: &str) -> String {
    let dir = to.parent().unwrap_or(to).display();
    if matches!(kind, ErrorKind::StorageFull | ErrorKind::QuotaExceeded) {
        format!("the disk with {dir} is full: free 10 MB, or set CRAB_LEXICA_DIR to a folder on another disk")
    } else {
        format!("Crab cannot write to {dir} ({detail}): set CRAB_LEXICA_DIR to a folder you can write to")
    }
}

/// The two files of `name` in Crab's own folder or, for a published list, in
/// the folder that stands in for it. Their contents are not read, except in
/// the latter.
pub fn find(name: &str) -> Option<Files> {
    let own = dir().ok();
    let [kwg, klv] = parts(name).map(|(file, known)| {
        let mine = own.as_ref().map(|d| d.join(&file)).filter(|p| p.is_file());
        mine.or_else(|| Some(spare_dir().join(&file)).filter(|p| known.is_some_and(|(n, sha)| is(p, n, sha))))
    });
    Some(Files { kwg: kwg?, klv: klv? })
}

/// Whether `path` is the file with this size and SHA-256.
fn is(path: &Path, bytes: u64, sha256: &str) -> bool {
    fs::metadata(path).is_ok_and(|m| m.is_file() && m.len() == bytes) && sha256_file(path).is_ok_and(|s| s == sha256)
}

/// The note beside a file newer than this Crab: the SHA-256 the site stated.
fn stated_beside(path: &Path) -> PathBuf {
    let mut name = path.as_os_str().to_owned();
    name.push(".sha256");
    name.into()
}

/// Whether a file under a published name is one the site published: a
/// known hash, or the one noted when it was fetched.
pub fn vouched(path: &Path, sha256: &str) -> bool {
    let file = path.file_name().map(|f| f.to_string_lossy().into_owned()).unwrap_or_default();
    let known = PUBLISHED.iter().flat_map(|p| parts(p.name)).any(|(f, k)| f == file && k.is_some_and(|k| k.1 == sha256));
    known || fs::read_to_string(stated_beside(path)).is_ok_and(|t| t.trim() == sha256)
}

type Listener = Box<dyn Fn(&str) + Send>;
static ALSO: Mutex<Option<Listener>> = Mutex::new(None);

/// Give what a fetch says to `listener` too (SIU's `info string`).
pub fn also_tell(listener: Option<Listener>) {
    *ALSO.lock().unwrap_or_else(|p| p.into_inner()) = listener;
}

pub fn say(text: &str) {
    eprintln!("crab: {text}");
    if let Some(also) = &*ALSO.lock().unwrap_or_else(|p| p.into_inner()) {
        also(text);
    }
}

/// When this process last stopped waiting for the network: a turn's clock
/// never runs before it.
static ENDED: Mutex<Option<Instant>> = Mutex::new(None);

/// `arrived`, or the end of the last fetch if that came later.
pub fn not_before_fetch(arrived: Instant) -> Instant {
    ENDED.lock().unwrap_or_else(|p| p.into_inner()).map_or(arrived, |end| end.max(arrived))
}

/// One fetch at a time in this process, and the failures it remembers.
static FAILED: Mutex<Option<HashMap<String, (Instant, String)>>> = Mutex::new(None);

/// The files of `name`, fetched if they are not in Crab's own folder yet.
/// Another Crab that is fetching them is waited for.
pub fn fetch(name: &str) -> Result<Files> {
    let mut failed = FAILED.lock().unwrap_or_else(|p| p.into_inner());
    if let Some((at, why)) = failed.as_ref().and_then(|f| f.get(name))
        && at.elapsed() < REST
    {
        bail!("{why}");
    }
    let got = fetch_now(name, false);
    if let Err(e) = &got {
        failed.get_or_insert_default().insert(name.into(), (Instant::now(), format!("{e:#}")));
    }
    got
}

/// `fetch`, whatever the last try brought. `again`: also when it is here.
pub fn fetch_now(name: &str, again: bool) -> Result<Files> {
    let got = run(name, again);
    *ENDED.lock().unwrap_or_else(|p| p.into_inner()) = Some(Instant::now());
    got
}

fn run(name: &str, again: bool) -> Result<Files> {
    if !fetchable(name) {
        bail!("{name} is not a list Crab can fetch");
    }
    let mut homes: Vec<PathBuf> = dir().ok().into_iter().collect();
    if let Some(own) = homes.first()
        && let Err(e) = writable(own)
    {
        let why = unwritable(&own.join(name), e.kind(), &e.to_string());
        let spare = spare_dir();
        if writable(&spare).is_err() {
            bail!(why);
        }
        say(&format!("{why}. {name} goes to {} meanwhile", spare.display()));
        homes.clear();
    }
    homes.push(spare_dir());
    let _lock = lock(&homes[0], name);
    // Read under the lock: another Crab may just have fetched it.
    let mut have = parts(name).map(|(file, known)| {
        let spare = spare_dir();
        homes.iter().map(|d| d.join(&file)).find(|p| {
            !again && p.is_file() && match known {
                Some((n, sha)) if is(p, n, sha) => true,
                _ => p.parent() != Some(&spare) && sha256_file(p).is_ok_and(|sha| vouched(p, &sha)),
            }
        })
    });
    let base = site();
    let missing: u64 = parts(name).iter().zip(&have).filter(|(_, h)| h.is_none()).map(|((_, k), _)| k.map_or(0, |k| k.0)).sum();
    if have.iter().any(Option::is_none) {
        if offline() {
            bail!("CRAB_OFFLINE is set, so Crab did not fetch it. Unset it and run `crab fetch {name}`, or {}", by_hand(name, &base, &homes[0]));
        }
        let size = if missing > 0 { format!("{:.1} MB, ", missing as f64 / 1e6) } else { String::new() };
        say(&format!("fetching the word list {name} ({size}only this once) from {base}. It belongs to {}", owner(name)));
    }
    for ((file, known), have) in parts(name).iter().zip(have.iter_mut()).filter(|(_, h)| h.is_none()) {
        let (bytes, newer) = get(&base, file, *known).map_err(|e| explain(e, name, &base, &homes[0]))?;
        let mut at = 0;
        let path = loop {
            let to = homes[at].join(file);
            match write_whole(&to, &bytes) {
                Ok(()) => break to,
                Err(e) if at + 1 < homes.len() => {
                    say(&format!("{}. {file} goes to {} meanwhile", unwritable(&to, e.kind(), &e.to_string()), homes[at + 1].display()));
                    at += 1;
                }
                Err(e) => bail!(unwritable(&to, e.kind(), &e.to_string())),
            }
        };
        let note = stated_beside(&path);
        match newer {
            Some(sha) => {
                let _ = write_whole(&note, sha.as_bytes());
                say(&format!("{file} on {} is newer than this version of Crab. It matches the site's own checksum and loads, so Crab uses it", host(&base)));
            }
            None => {
                let _ = fs::remove_file(note);
            }
        }
        *have = Some(path);
    }
    let [Some(kwg), Some(klv)] = have else { bail!("x-crab-internal {name} was not fetched") };
    if missing > 0 {
        say(&format!("{name} is ready in {}", kwg.parent().unwrap_or(&kwg).display()));
    }
    Ok(Files { kwg, klv })
}

pub fn offline() -> bool {
    std::env::var("CRAB_OFFLINE").is_ok_and(|v| !v.is_empty() && v != "0")
}

/// One file, checked: its bytes, and its SHA-256 when it is a newer file than
/// the known one.
fn get(base: &str, file: &str, known: Option<(u64, &str)>) -> std::result::Result<(Vec<u8>, Option<String>), Failed> {
    let check = Check { what: file, bytes: None, sha256: None, progress: Some(known.map_or(0, |k| k.0)) };
    let (bytes, reply) = get_checked(&format!("{base}/{file}"), MOST, &check)?;
    let not = |detail: String| Err(Failed::not_the_file(detail));
    let newer = match (&reply.stated, known) {
        (_, Some((_, sha))) if sha == reply.sha256 => None,
        (Some(stated), _) if *stated == reply.sha256 => Some(reply.sha256),
        (Some(_), _) => return not(format!("{file} does not match the checksum {} states for it", host(base))),
        (None, Some((n, _))) if reply.bytes < n && !bytes.starts_with(b"<") => {
            return not(format!("only {} of the {n} bytes of {file} arrived from {}", reply.bytes, host(base)));
        }
        (None, Some(_)) => return not(format!("{} sent something else in place of {file}: a web page, perhaps the network's sign-in page", host(base))),
        (None, None) => return not(format!("{} has no {file}", host(base))),
    };
    let loads = if file.ends_with(".kwg") { Kwg::from_bytes(&bytes).map(drop) } else { Klv::from_bytes(&bytes).map(drop) };
    match loads {
        Ok(()) => Ok((bytes, newer)),
        Err(e) => not(format!("{file} from {} does not load in this version of Crab: {e}", host(base))),
    }
}

/// How to bring a list here without this computer's network.
fn by_hand(name: &str, base: &str, dir: &Path) -> String {
    format!("download {base}/{name}.kwg and {base}/{name}.klv2 with a browser on any computer and put both in {}", dir.display())
}

fn explain(e: Failed, name: &str, base: &str, dir: &Path) -> anyhow::Error {
    let fix = match e.why {
        // A name that is no known list, and the site has none by it either.
        Why::NotTheFile if published(name).is_none() => return anyhow!("{}", e.detail),
        Why::NoTool => "Install curl (on Debian and Ubuntu: sudo apt install curl)",
        Why::Network => "Check the internet connection",
        _ => "Wait a while",
    };
    let what = match e.why {
        Why::Network if e.again => format!("the connection to {} broke off ({})", host(base), e.detail),
        Why::Network => format!("{} was not reached ({})", host(base), e.detail),
        _ => e.detail,
    };
    anyhow!("{what}. {fix} and run `crab fetch {name}`, or {}", by_hand(name, base, dir))
}

fn writable(dir: &Path) -> std::io::Result<()> {
    fs::create_dir_all(dir)?;
    let probe = part_beside(&dir.join("probe"));
    create_fresh(&probe)?;
    let _ = fs::remove_file(probe);
    Ok(())
}

/// The folder's lock, held while this process fetches into it, so that two
/// Crabs started together fetch a list once. The system lets go of it when a
/// process ends, however it ends. Files are written whole in any case, so a
/// file system without locks only costs a second download.
fn lock(dir: &Path, name: &str) -> Option<fs::File> {
    let file = fs::File::options().create(true).truncate(false).write(true).open(dir.join(".lock")).ok()?;
    let start = Instant::now();
    let mut told = false;
    loop {
        match file.try_lock() {
            Ok(()) => break,
            Err(fs::TryLockError::WouldBlock) if start.elapsed() < Duration::from_secs(600) => {
                if !told {
                    say(&format!("another Crab is fetching a word list: waiting for it before {name}"));
                    told = true;
                }
                std::thread::sleep(Duration::from_millis(100));
            }
            Err(_) => return None,
        }
    }
    sweep(dir);
    Some(file)
}

#[cfg(test)]
mod tests {
    use super::*;
    use sha2::{Digest, Sha256};
    use std::io::{BufRead, BufReader, Write};
    use std::net::TcpListener;
    use std::sync::{Arc, atomic::{AtomicUsize, Ordering}};

    /// As the site answers: a file with its checksum, and a web page with
    /// status 200 for a name it does not have. NWL98's checksum is wrong.
    fn site(kwg: Vec<u8>, klv: Vec<u8>, asked: Arc<AtomicUsize>) -> String {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let url = format!("http://{}", listener.local_addr().unwrap());
        std::thread::spawn(move || {
            for stream in listener.incoming() {
                let mut stream = stream.unwrap();
                let mut lines = BufReader::new(stream.try_clone().unwrap()).lines().map_while(Result::ok);
                let first = lines.next().unwrap_or_default();
                lines.take_while(|l| !l.is_empty()).for_each(drop);
                asked.fetch_add(1, Ordering::Relaxed);
                let (body, stated) = match first.split(' ').nth(1).unwrap_or("") {
                    "/NWL99.kwg" => (&kwg[..], Some(&kwg)),
                    "/NWL98.kwg" => (&kwg[..], Some(&klv)),
                    "/NWL99.klv2" | "/NWL98.klv2" => (&klv[..], Some(&klv)),
                    _ => (&b"<html></html>"[..], None),
                };
                let stated = stated.map(|b| format!("x-amz-meta-sha256: {:x}\r\n", Sha256::digest(b))).unwrap_or_default();
                let _ = write!(stream, "HTTP/1.1 200 OK\r\n{stated}Content-Length: {}\r\nConnection: close\r\n\r\n", body.len());
                let _ = stream.write_all(body);
            }
        });
        url
    }

    #[test]
    fn a_list_is_fetched_once_and_only_when_it_is_the_file() {
        let home = tempfile::tempdir().unwrap();
        let asked = Arc::new(AtomicUsize::new(0));
        let kwg = crab_core::movegen::build::kwg_bytes(["CAT", "CATS", "ACT", "AT", "TA"]).unwrap();
        let klv = crab_core::klv::encode(|_| 0.);
        let url = site(kwg.clone(), klv, asked.clone());
        // SAFETY: no other test of this crate reads or sets these.
        unsafe {
            std::env::set_var("CRAB_LEXICA_DIR", home.path().join("a b/lexica"));
            std::env::set_var("CRAB_LEXICON_URL", &url);
        }
        // A web page, and a body that is not what its checksum says: a reason
        // each, and nothing left under either name.
        for (name, why) in [("NWL23", "a web page"), ("NWL97", "has no NWL97.kwg"), ("NWL98", "does not match the checksum")] {
            let e = format!("{:#}", fetch(name).unwrap_err());
            assert!(e.contains(why), "{e}");
            assert!(find(name).is_none());
        }
        let before = asked.load(Ordering::Relaxed);
        assert!(fetch("NWL98").is_err());
        assert_eq!(asked.load(Ordering::Relaxed), before, "a failure is remembered for a while");
        assert_eq!(fs::read_dir(home.path().join("a b/lexica")).unwrap().count(), 1, "only the lock");
        // Two at once ask for each file once.
        let got: Vec<Files> = std::thread::scope(|s| {
            let runs = [0, 1].map(|_| s.spawn(|| fetch_now("NWL99", false).unwrap()));
            runs.map(|r| r.join().unwrap()).into()
        });
        assert_eq!(asked.load(Ordering::Relaxed), before + 2);
        assert_eq!(got[0], got[1]);
        assert_eq!(find("NWL99").as_ref(), Some(&got[0]));
        assert_eq!(fs::read(&got[0].kwg).unwrap(), kwg);
        assert!(fetch("NOSUCH").is_err() && !fetchable("NWL9") && !fetchable("FRA24"));
        assert_eq!(asked.load(Ordering::Relaxed), before + 2, "an unknown name never reaches the network");
    }
}
