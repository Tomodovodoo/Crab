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
//! clean.

use anyhow::{Context, Result, anyhow, bail};
use serde::Deserialize;
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;
use std::fs;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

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
}

#[derive(Debug, Clone, Deserialize)]
pub struct Entry {
    pub file: Option<String>,
    pub bytes: Option<u64>,
    pub sha256: Option<String>,
    pub format: Option<String>,
    pub description: String,
}

/// A published entry: every field the download and the check need.
#[derive(Debug, Clone)]
pub struct Published<'a> {
    pub name: &'a str,
    pub file: &'a str,
    pub bytes: u64,
    pub sha256: &'a str,
    pub format: Option<&'a str>,
}

impl Manifest {
    pub fn parse(json: &str) -> Result<Self> {
        let m: Manifest = serde_json::from_str(json).context("weights manifest")?;
        if m.schema != 1 {
            bail!("weights manifest schema {} is not supported", m.schema);
        }
        Ok(m)
    }

    pub fn published(&self, name: &str) -> Result<Published<'_>> {
        let (key, e) = self.files.get_key_value(name).ok_or_else(|| {
            let known: Vec<_> = self.files.keys().map(String::as_str).collect();
            anyhow!("unknown weights {name:?}; the manifest lists {}", known.join(", "))
        })?;
        match (&e.file, e.bytes, &e.sha256) {
            (Some(file), Some(bytes), Some(sha)) => {
                if sha.len() != 64 || !sha.bytes().all(|b| b.is_ascii_hexdigit()) {
                    bail!("weights {name}: manifest SHA-256 {sha:?} is not 64 hex digits");
                }
                if file.contains(['/', '\\']) || file.starts_with('.') {
                    bail!("weights {name}: manifest file name {file:?} must be a plain name");
                }
                Ok(Published { name: key, file, bytes, sha256: sha, format: e.format.as_deref() })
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
    pub base_url: String,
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
        let base_url = std::env::var("CRAB_WEIGHTS_URL")
            .ok()
            .filter(|u| !u.is_empty())
            .unwrap_or_else(|| manifest.base_url.clone());
        let offline = std::env::var("CRAB_OFFLINE").is_ok_and(|v| !v.is_empty() && v != "0");
        Ok(Store { manifest, search, save, base_url, offline })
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
        Ok(format!("{}/{}", self.base_url.trim_end_matches('/'), p.file))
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
        fs::create_dir_all(&self.save).with_context(|| format!("create {}", self.save.display()))?;
        eprintln!(
            "crab: downloading {name} weights ({:.1} MB) from {url} to {}",
            p.bytes as f64 / 1e6,
            self.save.display()
        );
        let part = self.save.join(format!(".{}.{}.part", p.file, std::process::id()));
        let result = download(&url, &part).and_then(|()| verify(&part, &p));
        if let Err(e) = result {
            let _ = fs::remove_file(&part);
            return Err(e.context(format!("download {url}")));
        }
        if dest.exists() {
            // A corrupt copy, or one another process finished meanwhile.
            if verify(&dest, &p).is_ok() {
                let _ = fs::remove_file(&part);
                return Ok(dest);
            }
            fs::remove_file(&dest).with_context(|| format!("replace {}", dest.display()))?;
        }
        if let Err(e) = fs::rename(&part, &dest) {
            let _ = fs::remove_file(&part);
            if verify(&dest, &p).is_ok() {
                return Ok(dest);
            }
            return Err(anyhow!(e).context(format!("save {}", dest.display())));
        }
        eprintln!("crab: verified {} (SHA-256 {})", dest.display(), p.sha256);
        Ok(dest)
    }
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

/// Fetch `url` into `out` with the first downloader the system has: curl
/// (Windows 10 and later, macOS, most Linux), then wget, then PowerShell.
/// Only https and file URLs are accepted.
fn download(url: &str, out: &Path) -> Result<()> {
    if !(url.starts_with("https://") || url.starts_with("file://")) {
        bail!("weights URL {url:?} must use https");
    }
    let mut tried = Vec::new();
    let mut curl = Command::new("curl");
    curl.args(["-fsSL", "--proto", "=https,file", "--proto-redir", "=https", "--retry", "3", "--connect-timeout", "30", "-o"])
        .arg(out)
        .arg(url);
    let mut wget = Command::new("wget");
    wget.args(["-q", "--https-only", "--tries=3", "-O"]).arg(out).arg(url);
    let mut tools = vec![("curl", curl), ("wget", wget)];
    if cfg!(windows) {
        let mut ps = Command::new("powershell");
        ps.args([
            "-NoProfile",
            "-NonInteractive",
            "-Command",
            "$ProgressPreference='SilentlyContinue'; Invoke-WebRequest -UseBasicParsing -Uri $env:CRAB_FETCH_URL -OutFile $env:CRAB_FETCH_OUT",
        ])
        .env("CRAB_FETCH_URL", url)
        .env("CRAB_FETCH_OUT", out);
        tools.push(("powershell", ps));
    }
    // The next downloader is tried only when this one is not installed. One
    // that ran and failed (a 404, no network) has the server's answer, and
    // its stderr is cut to one line so an HTML error page never reaches the
    // terminal.
    for (tool, mut cmd) in tools {
        match cmd.stdin(Stdio::null()).stdout(Stdio::null()).stderr(Stdio::piped()).output() {
            Ok(o) if o.status.success() && out.is_file() => return Ok(()),
            Ok(o) => {
                let _ = fs::remove_file(out);
                bail!("{tool} failed ({}): {}", o.status, first_line(&o.stderr));
            }
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => tried.push(format!("{tool} not found")),
            Err(e) => bail!("{tool} could not start: {e}"),
        }
    }
    bail!("no downloader found ({}); download the file by hand", tried.join(", "))
}

fn first_line(stderr: &[u8]) -> String {
    let text = String::from_utf8_lossy(stderr);
    let line = text.lines().map(str::trim).find(|l| !l.is_empty()).unwrap_or("no message");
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
            base_url: file_url(&src),
            offline: false,
        }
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
        assert_eq!(first_line(b"\r\n  \r\ncurl: (22) 404\r\n<html>\r\n"), "curl: (22) 404");
        assert_eq!(first_line(b""), "no message");
        assert_eq!(first_line(b"a\x1b[31mb\tc"), "a[31mbc");
        assert_eq!(first_line(&[b'x'; 5000]).len(), 200);
    }

    #[test]
    fn refuses_plain_http() {
        let dir = tempfile::tempdir().unwrap();
        assert!(download("http://example.invalid/w.bin", &dir.path().join("x")).is_err());
    }
}
