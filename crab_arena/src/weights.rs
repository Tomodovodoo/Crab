//! Neural weights: a manifest of GitHub release assets, a local cache, and a
//! SHA-256-verified download on first use.
//!
//! `weights.json` beside this crate's `Cargo.toml` names each file, its size and
//! its SHA-256. A file is used only when its size, hash and leading magic bytes
//! match the manifest. Lookup order:
//!
//! 1. `$CRAB_WEIGHTS_DIR`
//! 2. `weights/` beside the executable
//! 3. the user cache: `%LOCALAPPDATA%\crab\weights` (Windows),
//!    `~/Library/Caches/crab/weights` (macOS),
//!    `$XDG_CACHE_HOME/crab/weights` or `~/.cache/crab/weights` (elsewhere)
//!
//! A copy under an earlier asset name (`LEGACY`) with the listed bytes is
//! renamed to the current name and used; one with other bytes is named in
//! the error, with what to do.
//!
//! If none holds a verified copy, the file is downloaded from the manifest's
//! release (or `$CRAB_WEIGHTS_URL`, a mirror holding the same file names) into
//! `$CRAB_WEIGHTS_DIR` if set, else the user cache. `CRAB_OFFLINE=1` turns the
//! download off. Messages go to stderr only, so protocol output on stdout stays
//! clean. An optional file has a release of its own, and comes unasked
//! ([`fetch_quietly`]).
//!
//! [`download`] and [`get`] are the one downloader of the program: the word
//! lists (`crate::lexica`) and everything else Crab fetches use it too.

use anyhow::{Context, Result, anyhow, bail};
use serde::Deserialize;
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;
use std::fs;
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

/// The manifest built into the executable.
pub const MANIFEST: &str = include_str!("../weights.json");

/// Earlier asset names of a manifest key. A local copy under one of them is
/// used, and renamed to the current name, when its bytes are the listed file.
const LEGACY: &[(&str, &str)] = &[("crab-net", "crab-spatial-leaf-dae89e43.bin")];

fn legacy_names(name: &str) -> impl Iterator<Item = &'static str> + '_ {
    LEGACY.iter().filter(move |(k, _)| *k == name).map(|(_, f)| *f)
}

#[derive(Debug, Clone, Deserialize)]
pub struct Manifest {
    pub schema: u32,
    pub release: String,
    pub base_url: String,
    pub files: BTreeMap<String, Entry>,
    /// Files Crab does without until they are here, each in a release of its
    /// own (`Entry::base_url`).
    #[serde(default)]
    pub optional: BTreeMap<String, Entry>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct Entry {
    pub file: Option<String>,
    pub bytes: Option<u64>,
    pub sha256: Option<String>,
    pub format: Option<String>,
    pub description: String,
    /// Where it is, if not in the manifest's release.
    pub base_url: Option<String>,
}

/// A published entry: every field the download and the check need.
#[derive(Debug, Clone)]
pub struct Published<'a> {
    pub name: &'a str,
    pub file: &'a str,
    pub bytes: u64,
    pub sha256: &'a str,
    pub format: Option<&'a str>,
    pub base_url: &'a str,
}

impl Manifest {
    pub fn parse(json: &str) -> Result<Self> {
        let m: Manifest = serde_json::from_str(json).context("weights manifest")?;
        if m.schema != 1 {
            bail!("weights manifest schema {} is not supported", m.schema);
        }
        Ok(m)
    }

    /// The keys of all files, the optional ones last.
    pub fn names(&self) -> Vec<&str> {
        self.files.keys().chain(self.optional.keys()).map(String::as_str).collect()
    }

    pub fn published(&self, name: &str) -> Result<Published<'_>> {
        let (key, e) = self.files.get_key_value(name).or_else(|| self.optional.get_key_value(name)).ok_or_else(|| {
            anyhow!("unknown weights {name:?}; the manifest lists {}", self.names().join(", "))
        })?;
        match (&e.file, e.bytes, &e.sha256) {
            (Some(file), Some(bytes), Some(sha)) => {
                if sha.len() != 64 || !sha.bytes().all(|b| b.is_ascii_hexdigit()) {
                    bail!("weights {name}: manifest SHA-256 {sha:?} is not 64 hex digits");
                }
                if file.contains(['/', '\\']) || file.starts_with('.') {
                    bail!("weights {name}: manifest file name {file:?} must be a plain name");
                }
                let base_url = e.base_url.as_ref().unwrap_or(&self.base_url);
                Ok(Published { name: key, file, bytes, sha256: sha, format: e.format.as_deref(), base_url })
            }
            _ => bail!("weights {name} ({}) are not published yet", e.description),
        }
    }
}

/// Where to look, where to save and where to download from.
#[derive(Debug, Clone)]
pub struct Store {
    pub manifest: Manifest,
    /// Directories searched in order for an existing verified copy.
    pub search: Vec<PathBuf>,
    /// Where a download is saved. Also searched, last.
    pub save: PathBuf,
    /// Holds every file of the manifest, in place of the releases.
    pub mirror: Option<String>,
    pub offline: bool,
}

impl Store {
    /// The built-in manifest with the environment's directories and settings.
    pub fn from_env() -> Result<Self> {
        let manifest = Manifest::parse(MANIFEST)?;
        let mut search = Vec::new();
        let explicit = std::env::var_os("CRAB_WEIGHTS_DIR").filter(|v| !v.is_empty()).map(PathBuf::from);
        if let Some(d) = &explicit {
            search.push(d.clone());
        }
        if let Some(d) = std::env::current_exe().ok().and_then(|e| e.parent().map(|p| p.join("weights"))) {
            search.push(d);
        }
        let cache = user_cache();
        let save = match (explicit, cache) {
            (Some(d), _) => d,
            (None, Some(c)) => c,
            (None, None) => bail!("no user cache directory; set CRAB_WEIGHTS_DIR"),
        };
        let mirror = std::env::var("CRAB_WEIGHTS_URL").ok().filter(|u| !u.is_empty());
        let offline = std::env::var("CRAB_OFFLINE").is_ok_and(|v| !v.is_empty() && v != "0");
        Ok(Store { manifest, search, save, mirror, offline })
    }

    fn dirs(&self) -> impl Iterator<Item = &PathBuf> {
        self.search.iter().chain(std::iter::once(&self.save))
    }

    /// A verified local copy, if one exists. A copy that fails the check is
    /// reported on stderr and skipped.
    pub fn find(&self, name: &str) -> Result<Option<PathBuf>> {
        let p = self.manifest.published(name)?;
        for dir in self.dirs() {
            let path = dir.join(p.file);
            if !path.is_file() {
                continue;
            }
            match verify(&path, &p) {
                Ok(()) => return Ok(Some(path)),
                Err(e) => eprintln!("crab: ignoring {}: {e:#}", path.display()),
            }
        }
        // A copy saved under an earlier name: the same bytes, so keep them
        // under the current name.
        for dir in self.dirs() {
            for old in legacy_names(name) {
                let path = dir.join(old);
                if !path.is_file() || verify(&path, &p).is_err() {
                    continue;
                }
                let new = dir.join(p.file);
                if !new.exists() && fs::rename(&path, &new).is_ok() {
                    eprintln!("crab: renamed {} to {} (the same {name} weights)", path.display(), p.file);
                    return Ok(Some(new));
                }
                return Ok(Some(path));
            }
        }
        Ok(None)
    }

    /// Whether a copy of the right size is here. Its hash is checked when it is
    /// loaded ([`Self::find`]).
    pub fn here(&self, name: &str) -> bool {
        self.manifest.published(name).is_ok_and(|p| {
            let whole = |path: PathBuf| fs::metadata(path).is_ok_and(|m| m.is_file() && m.len() == p.bytes);
            self.dirs().any(|d| whole(d.join(p.file)) || legacy_names(name).any(|old| whole(d.join(old))))
        })
    }

    /// Copies under an earlier name that are not the listed file, each with
    /// what to do about it.
    fn stale(&self, name: &str) -> Result<Vec<String>> {
        let p = self.manifest.published(name)?;
        let url = self.url(name)?;
        let mut out = Vec::new();
        for dir in self.dirs() {
            for old in legacy_names(name) {
                let path = dir.join(old);
                if let (true, Err(e)) = (path.is_file(), verify(&path, &p)) {
                    out.push(format!(
                        "{} is an older {name} file that does not match the manifest ({e:#}); delete it, \
                         then put {} from {url} (SHA-256 {}, {} bytes) in {}",
                        path.display(),
                        p.file,
                        p.sha256,
                        p.bytes,
                        self.save.display()
                    ));
                }
            }
        }
        Ok(out)
    }

    /// The path of a verified copy, downloading it first if needed.
    pub fn resolve(&self, name: &str) -> Result<PathBuf> {
        if let Some(path) = self.find(name)? {
            return Ok(path);
        }
        self.fetch(name).map_err(|e| match self.stale(name) {
            Ok(stale) if !stale.is_empty() => e.context(stale.join("; ")),
            _ => e,
        })
    }

    /// The download URL of a published entry.
    pub fn url(&self, name: &str) -> Result<String> {
        let p = self.manifest.published(name)?;
        Ok(format!("{}/{}", self.mirror.as_deref().unwrap_or(p.base_url).trim_end_matches('/'), p.file))
    }

    /// Download, verify and save. Replaces a copy that failed verification.
    pub fn fetch(&self, name: &str) -> Result<PathBuf> {
        let p = self.manifest.published(name)?;
        let url = self.url(name)?;
        let dest = self.save.join(p.file);
        if self.offline {
            bail!(
                "weights {name} are not on this machine and CRAB_OFFLINE is set. \
                 Download {url} (SHA-256 {}) into {} or set CRAB_WEIGHTS_DIR",
                p.sha256,
                self.save.display()
            );
        }
        eprintln!(
            "crab: downloading {name} weights ({:.1} MB) from {url} to {}",
            p.bytes as f64 / 1e6,
            self.save.display()
        );
        self.bring(&p, &url, &dest).map_err(|e| anyhow!(e).context(format!("download {url}")))?;
        eprintln!("crab: verified {} (SHA-256 {})", dest.display(), p.sha256);
        Ok(dest)
    }

    fn bring(&self, p: &Published, url: &str, dest: &Path) -> std::result::Result<(), Failed> {
        fs::create_dir_all(&self.save).map_err(|e| Failed::disk(&self.save, &e))?;
        sweep(&self.save);
        let check = Check { what: p.file, bytes: Some(p.bytes), sha256: Some(p.sha256), progress: None };
        match download(url, dest, &check) {
            // Another process may have finished it meanwhile.
            Err(_) if verify(dest, p).is_ok() => Ok(()),
            got => got.map(|_| ()),
        }
    }

    /// Fetch an optional file that nobody asked for or waits for. The one
    /// line there is to say about it, if any: nothing when it came or was
    /// here, when Crab is offline, or when the server does not have it yet.
    pub fn quietly(&self, name: &str) -> Option<String> {
        if self.offline || self.find(name).is_ok_and(|p| p.is_some()) {
            return None;
        }
        let brought = || -> Result<()> {
            let p = self.manifest.published(name)?;
            Ok(self.bring(&p, &self.url(name)?, &self.save.join(p.file))?)
        };
        match brought() {
            Err(e) if !e.downcast_ref::<Failed>().is_some_and(Failed::not_found) => {
                Some(format!("crab: {name}, an optional network file, did not come ({e:#}). Crab goes on without it"))
            }
            _ => None,
        }
    }
}

/// Fetch the optional file `name` in the background, once in the life of this
/// process: for the next search that has a use for it.
pub fn fetch_quietly(name: &'static str) {
    static ASKED: std::sync::Mutex<Vec<&str>> = std::sync::Mutex::new(Vec::new());
    let mut asked = ASKED.lock().unwrap_or_else(|p| p.into_inner());
    if asked.contains(&name) {
        return;
    }
    asked.push(name);
    std::thread::spawn(move || {
        if let Some(line) = Store::from_env().ok().and_then(|s| s.quietly(name)) {
            eprintln!("{line}");
        }
    });
}

/// The verified path of the named weights from the built-in manifest,
/// downloading them on first use.
/// The neural weights, or the device they need, cannot be had. Whatever
/// command it ends exits 4 (`crab: error: x-crab-weights-unavailable ...`
/// in the CLI, `main`'s exit status in the arena).
#[derive(Debug)]
pub struct Unavailable(pub String);

impl std::fmt::Display for Unavailable {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "x-crab-weights-unavailable {}", self.0)
    }
}

impl std::error::Error for Unavailable {}

/// Whether `e` is, or was caused by, unavailable weights.
pub fn is_unavailable(e: &anyhow::Error) -> bool {
    e.chain().any(|c| c.is::<Unavailable>())
}

/// A weights file a command names (`what`, as the user knows it) must be a
/// readable file; otherwise [`Unavailable`], before any other work.
pub fn require_file(path: &Path, what: &str) -> Result<()> {
    let readable = fs::metadata(path).is_ok_and(|m| m.is_file()) && fs::File::open(path).is_ok();
    if readable {
        Ok(())
    } else {
        Err(Unavailable(format!("{what} {} is not a readable file", path.display())).into())
    }
}

/// Load a model from `path` with `load`, every model load in the arena's
/// players going through here: a file that is not there or cannot be read
/// is [`Unavailable`] (exit 4), before `load` runs.
pub fn load_model<T>(path: &Path, what: &str, load: impl FnOnce(&Path) -> Result<T>) -> Result<T> {
    require_file(path, what)?;
    load(path)
}

/// A model asset (`path` and its pinned SHA-256): [`Unavailable`] if it is
/// not there, cannot be read, or is not the file pinned.
pub fn verified_model(path: &Path, sha256: &str, what: &str) -> Result<()> {
    require_file(path, what)?;
    let digest = (|| -> std::io::Result<String> {
        let mut h = Sha256::new();
        std::io::copy(&mut fs::File::open(path)?, &mut h)?;
        Ok(format!("{:x}", h.finalize()))
    })()
    .map_err(|e| Unavailable(format!("{what} {}: {e}", path.display())))?;
    if digest != sha256 {
        return Err(Unavailable(format!("{what} {} has SHA-256 {digest}, not the pinned {sha256}", path.display())).into());
    }
    Ok(())
}

pub fn resolve(name: &str) -> Result<PathBuf> {
    Store::from_env()?.resolve(name)
}

/// RackNet V2 for `crab_core`: the verified release file, with its name and
/// SHA-256 prefix as provenance. Downloads on first use like the value net.
pub fn racknet_loader() -> std::result::Result<(Vec<u8>, String), String> {
    // Asked once a process, in the background: say why there is none, or the
    // download would seem to be still running.
    racknet_file().inspect_err(|e| eprintln!("crab: the RackNet file is not here ({e}). Crab plays on without it; `crab fetch racknet` tries again"))
}

fn racknet_file() -> std::result::Result<(Vec<u8>, String), String> {
    // A local file, for paired games before any upload.
    if let Some(path) = std::env::var_os("CRAB_RACKNET_MODEL").filter(|v| !v.is_empty()).map(PathBuf::from) {
        let bytes = fs::read(&path).map_err(|e| format!("read CRAB_RACKNET_MODEL {}: {e}", path.display()))?;
        let sha: String = Sha256::digest(&bytes).iter().map(|b| format!("{b:02x}")).collect();
        let name = path.file_name().map_or_else(|| path.display().to_string(), |n| n.to_string_lossy().into_owned());
        return Ok((bytes, format!("{name} sha256:{}", &sha[..12])));
    }
    let store = Store::from_env().map_err(|e| format!("{e:#}"))?;
    let path = store.resolve("racknet").map_err(|e| format!("{e:#}"))?;
    let p = store.manifest.published("racknet").map_err(|e| format!("{e:#}"))?;
    let bytes = fs::read(&path).map_err(|e| format!("read {}: {e}", path.display()))?;
    Ok((bytes, format!("{} sha256:{}", p.file, &p.sha256[..12])))
}

/// Let `--rack-model racknet` find V2 weights. Nothing loads until a
/// RackNet root, or `crab_core::belief::multiset::installed`, asks.
pub fn register_racknet() {
    crab_core::belief::multiset::set_loader(racknet_loader);
}

fn user_cache() -> Option<PathBuf> {
    let env = |k: &str| std::env::var_os(k).filter(|v| !v.is_empty()).map(PathBuf::from);
    let base = if cfg!(windows) {
        env("LOCALAPPDATA")
    } else if cfg!(target_os = "macos") {
        env("HOME").map(|h| h.join("Library/Caches"))
    } else {
        env("XDG_CACHE_HOME").or_else(|| env("HOME").map(|h| h.join(".cache")))
    };
    base.map(|b| b.join("crab").join("weights"))
}

pub fn sha256_file(path: &Path) -> Result<String> {
    let mut f = fs::File::open(path).with_context(|| format!("open {}", path.display()))?;
    let mut h = Sha256::new();
    let mut buf = vec![0u8; 1 << 20];
    loop {
        let n = f.read(&mut buf)?;
        if n == 0 {
            break;
        }
        h.update(&buf[..n]);
    }
    Ok(h.finalize().iter().map(|b| format!("{b:02x}")).collect())
}

fn verify(path: &Path, p: &Published) -> Result<()> {
    let len = fs::metadata(path)?.len();
    if len != p.bytes {
        bail!("{} bytes, expected {}", len, p.bytes);
    }
    if let Some(magic) = p.format {
        let mut head = vec![0u8; magic.len()];
        fs::File::open(path)?.read_exact(&mut head)?;
        if head != magic.as_bytes() {
            bail!("does not start with {magic:?}");
        }
    }
    let got = sha256_file(path)?;
    if !got.eq_ignore_ascii_case(p.sha256) {
        bail!("SHA-256 {got}, expected {}", p.sha256);
    }
    Ok(())
}

/// What a download must turn out to be.
#[derive(Debug, Clone, Copy)]
pub struct Check<'a> {
    /// The file, as the progress line names it.
    pub what: &'a str,
    pub bytes: Option<u64>,
    pub sha256: Option<&'a str>,
    /// Show a progress line while it runs, when stderr is a terminal: the
    /// total to count towards, 0 when it is not known.
    pub progress: Option<u64>,
}

/// What came back, and what the server said about it.
#[derive(Debug, Clone, Default)]
pub struct Reply {
    pub bytes: u64,
    pub sha256: String,
    /// The file's SHA-256 as the store states it (`x-amz-meta-sha256`).
    pub stated: Option<String>,
}

/// What stood in the way of a download.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Why {
    /// No curl, wget or other downloader on this computer.
    NoTool,
    /// The server was not reached, or the transfer broke off.
    Network,
    /// The server answered with an error.
    Server,
    /// What came back is not the file asked for.
    NotTheFile,
    /// It could not be written here.
    Disk(std::io::ErrorKind),
}

#[derive(Debug, Clone)]
pub struct Failed {
    pub why: Why,
    pub detail: String,
    /// Another try may help: a transfer cut short, or a busy server.
    pub again: bool,
}

impl Failed {
    fn new(why: Why, detail: impl Into<String>) -> Self {
        Failed { why, detail: detail.into(), again: false }
    }

    pub fn not_the_file(detail: impl Into<String>) -> Self {
        Failed::new(Why::NotTheFile, detail)
    }

    pub fn disk(path: &Path, e: &std::io::Error) -> Self {
        Failed::new(Why::Disk(e.kind()), format!("cannot write {}: {e}", path.display()))
    }

    /// The server has no such file. Not every downloader says so with a code
    /// of its own, but each of them says 404.
    pub fn not_found(&self) -> bool {
        matches!(self.why, Why::Server | Why::Network) && self.detail.contains("404")
    }
}

impl std::fmt::Display for Failed {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.detail)
    }
}

impl std::error::Error for Failed {}

/// No answer in this package is larger, unless its size is known beforehand.
const MOST: u64 = 1 << 30;

/// Fetch `url` into `to`: streamed into a file beside it, checked, and only
/// then given its name, so that `to` is always whole. It replaces what was
/// there. Several processes may do this at once.
pub fn download(url: &str, to: &Path, check: &Check) -> std::result::Result<Reply, Failed> {
    if let Some(dir) = to.parent() {
        fs::create_dir_all(dir).map_err(|e| Failed::disk(dir, &e))?;
    }
    let part = part_beside(to);
    let mut file = None;
    let fetched = retrying(url, check.bytes.unwrap_or(MOST), check, &mut |event| match event {
        Event::Start => {
            file = None;
            file = Some(create_fresh(&part)?);
            Ok(())
        }
        Event::Bytes(b) => file.as_mut().expect("started").write_all(b),
    });
    let got = match (fetched, file.take()) {
        (Ok(reply), Some(f)) => {
            let synced = f.sync_all();
            drop(f);
            synced.and_then(|()| place(&part, to)).map(|()| reply).map_err(|e| Failed::disk(to, &e))
        }
        (Err(e), _) if matches!(e.why, Why::Disk(_)) => Err(Failed { detail: format!("cannot write {}: {}", to.display(), e.detail), ..e }),
        (Err(e), _) => Err(e),
        (Ok(_), None) => unreachable!("a download starts before it ends"),
    };
    if got.is_err() {
        let _ = fs::remove_file(&part);
    }
    got
}

/// Fetch a small `url` into memory: at most `most` bytes.
pub fn get(url: &str, most: u64) -> Result<Vec<u8>> {
    let check = Check { what: url, bytes: None, sha256: None, progress: None };
    Ok(get_checked(url, most, &check).map_err(|e| anyhow!(e).context(format!("fetch {url}")))?.0)
}

/// `get`, with what the answer must be and what the server said about it.
pub fn get_checked(url: &str, most: u64, check: &Check) -> std::result::Result<(Vec<u8>, Reply), Failed> {
    let mut body = Vec::new();
    let reply = retrying(url, most, check, &mut |event| {
        match event {
            Event::Start => body.clear(),
            Event::Bytes(b) => body.extend_from_slice(b),
        }
        Ok(())
    })?;
    Ok((body, reply))
}

/// Write `bytes` to `to`, whole or not at all: into a file beside it that is
/// on the disk before it takes the name.
pub fn write_whole(to: &Path, bytes: &[u8]) -> std::io::Result<()> {
    if let Some(dir) = to.parent() {
        fs::create_dir_all(dir)?;
    }
    let part = part_beside(to);
    let written = create_fresh(&part)
        .and_then(|mut f| f.write_all(bytes).and_then(|()| f.sync_all()))
        .and_then(|()| place(&part, to));
    if written.is_err() {
        let _ = fs::remove_file(&part);
    }
    written
}

/// Create `path` as a new file: never through a link somebody else left there.
pub fn create_fresh(path: &Path) -> std::io::Result<fs::File> {
    let _ = fs::remove_file(path);
    fs::File::options().write(true).create_new(true).open(path)
}

/// A name beside `to` that no other thread or process uses.
pub fn part_beside(to: &Path) -> PathBuf {
    static NEXT: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
    let n = NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let name = to.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
    to.with_file_name(format!(".{name}.{}.{n}.part", std::process::id()))
}

/// Remove what a Crab that was cut off left half done in `dir`. Another one
/// may be writing there now, so only files untouched for an hour go.
pub fn sweep(dir: &Path) {
    for entry in fs::read_dir(dir).into_iter().flatten().flatten() {
        let old = entry.metadata().and_then(|m| m.modified()).is_ok_and(|t| t.elapsed().is_ok_and(|a| a > Duration::from_secs(3600)));
        if old && entry.file_name().to_string_lossy().starts_with('.') && entry.path().extension().is_some_and(|x| x == "part") {
            let _ = fs::remove_file(entry.path());
        }
    }
}

/// Give `part` its name. On Windows a virus scanner or a reader may hold
/// either file for a moment: a refusal is tried again for two seconds.
fn place(part: &Path, to: &Path) -> std::io::Result<()> {
    let until = Instant::now() + Duration::from_secs(2);
    loop {
        match fs::rename(part, to) {
            Err(_) if cfg!(windows) && Instant::now() < until => std::thread::sleep(Duration::from_millis(50)),
            r => return r,
        }
    }
}

enum Event<'a> {
    /// A try begins: forget what the last one brought.
    Start,
    Bytes(&'a [u8]),
}

type Take<'a> = &'a mut dyn FnMut(Event) -> std::io::Result<()>;

/// Up to three tries at `url`, each checked against `check`.
fn retrying(url: &str, most: u64, check: &Check, take: Take) -> std::result::Result<Reply, Failed> {
    let mut tries = 1;
    loop {
        let result = once(url, most, check, take).and_then(|reply| {
            if let Some(n) = check.bytes.filter(|&n| n != reply.bytes) {
                return Err(Failed { again: reply.bytes < n, ..Failed::new(Why::NotTheFile, format!("{} bytes, expected {n}", reply.bytes)) });
            }
            match check.sha256 {
                Some(s) if !s.eq_ignore_ascii_case(&reply.sha256) => {
                    Err(Failed::new(Why::NotTheFile, format!("SHA-256 {}, expected {s}", reply.sha256)))
                }
                _ => Ok(reply),
            }
        });
        match result {
            Err(e) if e.again && tries < 3 => {
                std::thread::sleep(Duration::from_secs(tries));
                tries += 1;
            }
            r => return r,
        }
    }
}

/// The progress line of one download.
struct Meter<'a> {
    check: &'a Check<'a>,
    shown: Option<Instant>,
    live: bool,
}

impl Meter<'_> {
    fn at(&mut self, done: u64) {
        if self.live && self.shown.is_none_or(|t| t.elapsed() >= Duration::from_millis(100)) {
            self.shown = Some(Instant::now());
            let mb = |n: u64| n as f64 / 1e6;
            match self.check.progress {
                Some(n) if n > 0 => eprint!("\r  {}  {:.1} of {:.1} MB  {:>3}%  ", self.check.what, mb(done), mb(n), done * 100 / n),
                _ => eprint!("\r  {}  {:.1} MB  ", self.check.what, mb(done)),
            }
            let _ = std::io::stderr().flush();
        }
    }
}

impl Drop for Meter<'_> {
    fn drop(&mut self) {
        if self.shown.is_some() {
            eprint!("\r{:width$}\r", "", width = self.check.what.len() + 34);
            let _ = std::io::stderr().flush();
        }
    }
}

/// One try at `url` with the first downloader the system has: curl (Windows
/// 10 and later, macOS, most Linux), wget, PowerShell, Python. Each writes the
/// file to its standard output, so that only this process writes to the disk,
/// and names the server's headers on its standard error. Only https and file
/// URLs are accepted, and plain http from this computer itself (`loopback`).
///
/// The next one is tried when this one is not installed or reached nobody
/// (PowerShell knows a Windows proxy that curl does not). One that has the
/// server's answer, a 404 say, ends it.
fn once(url: &str, most: u64, check: &Check, take: Take) -> std::result::Result<Reply, Failed> {
    if !(url.starts_with("https://") || url.starts_with("file://") || loopback(url)) {
        return Err(Failed::new(Why::Network, format!("{url:?} must use https")));
    }
    let agent = concat!("crab/", env!("CARGO_PKG_VERSION"));
    let mut failed: Option<Failed> = None;
    for (tool, mut cmd) in tools(url, agent) {
        let mut child = match cmd.stdin(Stdio::null()).stdout(Stdio::piped()).stderr(Stdio::piped()).spawn() {
            Ok(child) => child,
            // Not there, or there and not to be run: the next one.
            Err(_) => continue,
        };
        let mut stderr = child.stderr.take().expect("piped");
        let said = std::thread::spawn(move || {
            let mut text = Vec::new();
            let _ = stderr.read_to_end(&mut text);
            text
        });
        let mut stdout = child.stdout.take().expect("piped");
        let mut meter = Meter { check, shown: None, live: check.progress.is_some() && std::io::IsTerminal::is_terminal(&std::io::stderr()) };
        let (mut hash, mut done, mut buf) = (Sha256::new(), 0u64, vec![0u8; 1 << 16]);
        let disk = |e: std::io::Error| Failed::new(Why::Disk(e.kind()), e.to_string());
        let mut stopped = take(Event::Start).map_err(disk).err();
        while stopped.is_none() {
            match stdout.read(&mut buf) {
                Ok(0) => break,
                Ok(n) => {
                    done += n as u64;
                    hash.update(&buf[..n]);
                    stopped = if done > most {
                        Some(Failed::new(Why::NotTheFile, format!("more than the {most} bytes expected")))
                    } else {
                        take(Event::Bytes(&buf[..n])).map_err(disk).err()
                    };
                    meter.at(done);
                }
                Err(e) if e.kind() == std::io::ErrorKind::Interrupted => {}
                Err(e) => stopped = Some(Failed { again: true, ..Failed::new(Why::Network, format!("{tool}: {e}")) }),
            }
        }
        drop((stdout, meter));
        if stopped.is_some() {
            let _ = child.kill();
        }
        let status = child.wait();
        let said = said.join().unwrap_or_default();
        if let Some(e) = stopped {
            return Err(e);
        }
        let status = match status {
            Ok(s) if s.success() => {
                let sha256 = hash.finalize().iter().map(|b| format!("{b:02x}")).collect();
                return Ok(Reply { bytes: done, sha256, stated: stated_sha256(&said) });
            }
            Ok(s) => s,
            Err(e) => return Err(Failed::new(Why::Network, format!("{tool}: {e}"))),
        };
        let why = first_line(&said, tool);
        // curl's 22 and wget's 8: the server answered, with an error.
        if matches!((tool, status.code()), ("curl", Some(22)) | ("wget", Some(8))) {
            let busy = ["429", "500", "502", "503", "504"].iter().any(|c| why.contains(c));
            return Err(Failed { again: busy, ..Failed::new(Why::Server, why) });
        }
        let e = Failed { again: done > 0, ..Failed::new(Why::Network, why) };
        if done > 0 {
            return Err(e);
        }
        // The first one's reason is the plainest.
        failed.get_or_insert(e);
    }
    Err(failed.unwrap_or_else(|| Failed::new(Why::NoTool, "this computer has no curl or wget to download with")))
}

/// `http://127.0.0.1:PORT/...`, exactly: a server on this computer, as the
/// release test runs. No redirect from it is followed.
fn loopback(url: &str) -> bool {
    url.strip_prefix("http://127.0.0.1:")
        .and_then(|rest| rest.split_once('/'))
        .is_some_and(|(port, _)| !port.is_empty() && port.bytes().all(|b| b.is_ascii_digit()))
}

fn tools(url: &str, agent: &str) -> Vec<(&'static str, Command)> {
    let mut curl = Command::new("curl");
    // -v names the headers on stderr in every version.
    if loopback(url) {
        curl.args(["--noproxy", "*", "--proto", "=http"]);
    } else {
        curl.args(["-L", "--proto", "=https,file", "--proto-redir", "=https"]);
    }
    curl.args(["-fsSv", "--connect-timeout", "10"])
        .args(["--speed-limit", "500", "--speed-time", "30", "-A", agent, url]);
    let mut wget = Command::new("wget");
    wget.args(if loopback(url) { ["--no-proxy", "--max-redirect=0"].as_slice() } else { &["--https-only"] });
    wget.args(["-nv", "-S", "--tries=1", "--timeout=15", "-U", agent, "-O", "-", url]);
    let mut tools = vec![("curl", curl), ("wget", wget)];
    let mut other = if cfg!(windows) {
        let mut ps = Command::new("powershell");
        ps.args(["-NoProfile", "-NonInteractive", "-Command", POWERSHELL]);
        ("powershell", ps)
    } else {
        let mut py = Command::new("python3");
        py.args(["-I", "-c", PYTHON]);
        ("python3", py)
    };
    other.1.env("CRAB_FETCH_URL", url).env("CRAB_FETCH_AGENT", agent);
    tools.push(other);
    tools
}

const POWERSHELL: &str = "
$ErrorActionPreference='Stop'
try {
  [Net.ServicePointManager]::SecurityProtocol = [Net.ServicePointManager]::SecurityProtocol -bor 3072
  $q=[Net.WebRequest]::Create($env:CRAB_FETCH_URL)
  if ($q -is [Net.HttpWebRequest]) { $q.UserAgent=$env:CRAB_FETCH_AGENT; $q.Timeout=10000; $q.ReadWriteTimeout=30000
    if ($q.Proxy) { $q.Proxy.Credentials=[Net.CredentialCache]::DefaultCredentials } }
  $r=$q.GetResponse()
  if ($r.ResponseUri.Scheme -eq 'http' -and -not $r.ResponseUri.IsLoopback) { throw 'the server led away from https' }
  foreach ($k in $r.Headers.AllKeys) { [Console]::Error.WriteLine($k + ': ' + $r.Headers[$k]) }
  $o=[Console]::OpenStandardOutput(); $r.GetResponseStream().CopyTo($o); $o.Flush()
} catch {
  $e=$_.Exception; while ($e.InnerException) { $e=$e.InnerException }
  [Console]::Error.WriteLine('powershell: ' + $e.Message); exit 1
}";

const PYTHON: &str = "
import os, shutil, sys, urllib.request as u
try:
    r = u.urlopen(u.Request(os.environ['CRAB_FETCH_URL'], headers={'User-Agent': os.environ['CRAB_FETCH_AGENT']}), timeout=15)
    if r.geturl().startswith('http:') and not os.environ['CRAB_FETCH_URL'].startswith('http:'): raise OSError('the server led away from https')
    sys.stderr.write(str(r.headers)); sys.stderr.flush()
    shutil.copyfileobj(r, sys.stdout.buffer)
except Exception as e:
    sys.exit('python3: %s' % e)
";

/// The last answer's `x-amz-meta-sha256`, from the headers a downloader
/// named: `< name: value` (curl), `  name: value` (wget) or `name: value`.
fn stated_sha256(said: &[u8]) -> Option<String> {
    let mut found = None;
    for line in String::from_utf8_lossy(said).lines() {
        let line = line.trim_start_matches(['<', ' ']).trim_end();
        if line.starts_with("HTTP/") {
            // Another answer begins: a redirect's headers are not the file's.
            found = None;
        } else if let Some((name, value)) = line.split_once(':')
            && name.eq_ignore_ascii_case("x-amz-meta-sha256")
        {
            found = Some(value.trim().to_ascii_lowercase()).filter(|v| v.len() == 64 && v.bytes().all(|b| b.is_ascii_hexdigit()));
        }
    }
    found
}

/// Why a downloader failed: its own `name: ...` line if it wrote one, else the
/// first line that is not a header or a note. One clean line, never a page.
fn first_line(stderr: &[u8], tool: &str) -> String {
    let text = String::from_utf8_lossy(stderr);
    let lines = || text.lines().map(str::trim).filter(|l| !l.is_empty());
    let own = lines().find(|l| l.strip_prefix(tool).is_some_and(|l| l.starts_with(':')));
    let line = own.or_else(|| lines().find(|l| !l.starts_with(['*', '<', '>', '{', '}']))).unwrap_or("no message");
    line.chars().filter(|c| !c.is_control()).take(200).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn file_url(dir: &Path) -> String {
        let s = dir.to_string_lossy().replace('\\', "/");
        if s.starts_with('/') { format!("file://{s}") } else { format!("file:///{s}") }
    }

    fn store(root: &Path, body: &[u8], sha: &str) -> Store {
        named(root, "w", "w.bin", body, sha)
    }

    fn named(root: &Path, key: &str, file: &str, body: &[u8], sha: &str) -> Store {
        let src = root.join("release");
        fs::create_dir_all(&src).unwrap();
        fs::write(src.join(file), body).unwrap();
        let json = format!(
            r#"{{"schema":1,"release":"t","base_url":"{}","files":{{
                "{key}":{{"file":"{file}","bytes":{},"sha256":"{sha}","format":"CRABSP01","description":"test"}},
                "later":{{"file":null,"bytes":null,"sha256":null,"format":null,"description":"later"}}}}}}"#,
            file_url(&src),
            body.len()
        );
        Store {
            manifest: Manifest::parse(&json).unwrap(),
            search: vec![root.join("beside")],
            save: root.join("cache"),
            mirror: None,
            offline: false,
        }
    }

    /// A server on this computer that gives this answer to whoever asks, as
    /// often as asked.
    fn server(answer: Vec<u8>) -> String {
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let url = format!("http://{}", listener.local_addr().unwrap());
        std::thread::spawn(move || {
            for stream in listener.incoming() {
                let Ok(mut stream) = stream else { return };
                let _ = stream.read(&mut [0; 4096]);
                let _ = stream.write_all(&answer);
            }
        });
        url
    }

    /// An optional file comes from its own release without a word, once. That
    /// its release is not there yet says nothing either, and leaves nothing.
    /// Any other failure is one line, and offline nothing is tried.
    #[test]
    fn an_optional_file_comes_quietly_or_not_at_all() {
        let dir = tempfile::tempdir().unwrap();
        let body = b"CRABSP01 weights for the test".to_vec();
        let at = |url: &str| {
            let mut s = store(dir.path(), &body, &hex(&body));
            let mut e = s.manifest.files.remove("w").unwrap();
            e.base_url = Some(url.into());
            s.manifest.optional.insert("w".into(), e);
            s
        };
        let cache = dir.path().join("cache");
        let files = || fs::read_dir(&cache).map_or(0, |d| d.count());

        let nowhere = at(&server(b"HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\nConnection: close\r\n\r\n".to_vec()));
        assert_eq!((nowhere.quietly("w"), files()), (None, 0));
        let other = [b"HTTP/1.1 200 OK\r\nContent-Length: 29\r\nConnection: close\r\n\r\n".as_slice(), &[b'x'; 29]].concat();
        let line = at(&server(other)).quietly("w").unwrap();
        assert!(line.contains("SHA-256") && line.lines().count() == 1 && files() == 0, "{line}");

        let mut s = at(&file_url(&dir.path().join("release")));
        s.offline = true;
        assert_eq!((s.quietly("w"), files()), (None, 0));
        s.offline = false;
        assert_eq!((s.quietly("w"), files()), (None, 1));
        fs::remove_file(dir.path().join("release/w.bin")).unwrap();
        assert_eq!(s.quietly("w"), None, "it is here");
        assert_eq!(fs::read(s.find("w").unwrap().unwrap()).unwrap(), body);
        // A mirror stands in for its release too.
        s.mirror = Some("https://mirror.invalid/crab/".into());
        assert_eq!(s.url("w").unwrap(), "https://mirror.invalid/crab/w.bin");
    }

    fn hex(body: &[u8]) -> String {
        Sha256::digest(body).iter().map(|b| format!("{b:02x}")).collect()
    }

    #[test]
    fn downloads_once_then_reads_the_cache() {
        let dir = tempfile::tempdir().unwrap();
        let body = b"CRABSP01 weights for the test".to_vec();
        let s = store(dir.path(), &body, &hex(&body));
        let got = s.resolve("w").unwrap();
        assert_eq!(got, dir.path().join("cache/w.bin"));
        assert_eq!(fs::read(&got).unwrap(), body);
        fs::remove_file(dir.path().join("release/w.bin")).unwrap();
        assert_eq!(s.resolve("w").unwrap(), got);
        assert_eq!(fs::read_dir(dir.path().join("cache")).unwrap().count(), 1);
    }

    #[test]
    fn rejects_a_wrong_hash_and_leaves_nothing() {
        let dir = tempfile::tempdir().unwrap();
        let body = b"CRABSP01 weights for the test".to_vec();
        let s = store(dir.path(), &body, &hex(b"something else"));
        let e = format!("{:#}", s.resolve("w").unwrap_err());
        assert!(e.contains("SHA-256"), "{e}");
        assert_eq!(fs::read_dir(dir.path().join("cache")).unwrap().count(), 0);
    }

    #[test]
    fn rejects_wrong_magic_and_replaces_a_corrupt_copy() {
        let dir = tempfile::tempdir().unwrap();
        let body = b"CRABSP01 weights for the test".to_vec();
        let s = store(dir.path(), &body, &hex(&body));
        fs::create_dir_all(dir.path().join("cache")).unwrap();
        let bad = b"XXXXXXXX weights for the test";
        fs::write(dir.path().join("cache/w.bin"), bad).unwrap();
        assert!(s.find("w").unwrap().is_none());
        assert_eq!(fs::read(s.resolve("w").unwrap()).unwrap(), body);
    }

    #[test]
    fn prefers_a_verified_copy_beside_the_executable() {
        let dir = tempfile::tempdir().unwrap();
        let body = b"CRABSP01 weights for the test".to_vec();
        let mut s = store(dir.path(), &body, &hex(&body));
        fs::create_dir_all(dir.path().join("beside")).unwrap();
        fs::write(dir.path().join("beside/w.bin"), &body).unwrap();
        s.offline = true;
        assert_eq!(s.resolve("w").unwrap(), dir.path().join("beside/w.bin"));
    }

    #[test]
    fn offline_and_unpublished_say_what_to_do() {
        let dir = tempfile::tempdir().unwrap();
        let body = b"CRABSP01 weights for the test".to_vec();
        let mut s = store(dir.path(), &body, &hex(&body));
        s.offline = true;
        let e = s.resolve("w").unwrap_err().to_string();
        assert!(e.contains("CRAB_OFFLINE") && e.contains("w.bin"), "{e}");
        assert!(s.resolve("later").unwrap_err().to_string().contains("not published"));
    }

    #[test]
    fn an_old_name_with_the_listed_bytes_is_renamed_and_used() {
        let dir = tempfile::tempdir().unwrap();
        let body = b"CRABSP01 weights for the test".to_vec();
        let mut s = named(dir.path(), "crab-net", "crab-net-v1.bin", &body, &hex(&body));
        s.offline = true;
        let cache = dir.path().join("cache");
        fs::create_dir_all(&cache).unwrap();
        fs::write(cache.join("crab-spatial-leaf-dae89e43.bin"), &body).unwrap();
        assert_eq!(s.resolve("crab-net").unwrap(), cache.join("crab-net-v1.bin"));
        assert!(!cache.join("crab-spatial-leaf-dae89e43.bin").exists());
        assert_eq!(fs::read(cache.join("crab-net-v1.bin")).unwrap(), body);
    }

    #[test]
    fn an_old_name_with_other_bytes_is_named_in_the_error() {
        let dir = tempfile::tempdir().unwrap();
        let body = b"CRABSP01 weights for the test".to_vec();
        let mut s = named(dir.path(), "crab-net", "crab-net-v1.bin", &body, &hex(&body));
        s.offline = true;
        let cache = dir.path().join("cache");
        fs::create_dir_all(&cache).unwrap();
        fs::write(cache.join("crab-spatial-leaf-dae89e43.bin"), b"CRABSP01 other weights, same").unwrap();
        let e = format!("{:#}", s.resolve("crab-net").unwrap_err());
        assert!(e.contains("crab-spatial-leaf-dae89e43.bin") && e.contains("delete it"), "{e}");
        assert!(e.contains("crab-net-v1.bin") && e.contains(&hex(&body)), "{e}");
        assert!(cache.join("crab-spatial-leaf-dae89e43.bin").exists(), "a mismatching copy is never deleted");
        // Another key has no earlier names.
        let w = store(dir.path(), &body, &hex(&body));
        assert!(w.stale("w").unwrap().is_empty());
    }

    #[test]
    fn first_line_keeps_one_clean_line() {
        assert_eq!(first_line(b"\r\n* Trying 1.2.3.4\r\n< HTTP/1.1 404\r\ncurl: (22) 404\r\n<html>\r\n", "curl"), "curl: (22) 404");
        assert_eq!(first_line(b"* only notes\n", "curl"), "no message");
        assert_eq!(first_line(b"a\x1b[31mb\tc", "wget"), "a[31mbc");
        assert_eq!(first_line(&[b'x'; 5000], "curl").len(), 200);
    }

    #[test]
    fn the_stated_hash_is_the_last_answers() {
        let sha = "9".repeat(64);
        for text in [format!("< HTTP/1.1 200 OK\r\n< x-amz-meta-sha256: {sha}\r\n"), format!("  HTTP/1.1 200 OK\n  X-Amz-Meta-Sha256: {sha}\n")] {
            assert_eq!(stated_sha256(text.as_bytes()), Some(sha.clone()));
            assert_eq!(stated_sha256(format!("{text}< HTTP/2 200\r\n< content-type: text/html\r\n").as_bytes()), None);
        }
        assert_eq!(stated_sha256(b"x-amz-meta-sha256: short"), None);
    }

    #[test]
    fn refuses_plain_http_and_leaves_nothing_of_a_wrong_file() {
        let dir = tempfile::tempdir().unwrap();
        let check = Check { what: "x", bytes: None, sha256: None, progress: None };
        assert!(download("http://example.invalid/w.bin", &dir.path().join("x"), &check).is_err());
        assert!(loopback("http://127.0.0.1:80/x") && !loopback("http://127.0.0.1.example.com/x") && !loopback("http://127.0.0.1:80@example.com/"));
        fs::write(dir.path().join("src"), b"0123456789").unwrap();
        let url = file_url(&dir.path().join("src"));
        let short = download(&url, &dir.path().join("x"), &Check { bytes: Some(4), ..check }).unwrap_err();
        assert_eq!(short.why, Why::NotTheFile);
        assert_eq!(fs::read_dir(dir.path()).unwrap().count(), 1);
        assert_eq!(get(&url, 10).unwrap(), b"0123456789");
    }
}
