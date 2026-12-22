//! `crab setup gpu` and `crab doctor`: what Crab needs, what is missing, and
//! the one command that repairs it.
//!
//! The GPU engine loads three NVIDIA libraries. `gpu_libs.json` names the files,
//! the wheels on PyPI in which NVIDIA publishes them, where each file lies in its
//! wheel, and its SHA-256. Only those bytes are fetched, one file at a time. A
//! file is unpacked and checked before it gets its name, so a download that stops
//! goes on where it was, and one that is damaged never counts.
use super::{Engine, Sink, VERSION, emit, lexica::{self, Located}};
use anyhow::{Context, Result, anyhow, bail, ensure};
use crab_arena::{lexica as store, weights};
use crab_core::{klv::Klv, movegen::Kwg};
use serde::Deserialize;
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::{
    collections::BTreeMap,
    fs,
    io::{self, BufReader, IsTerminal, Read, Seek, SeekFrom, Write},
    path::{Path, PathBuf},
    process::{Command, Stdio},
    sync::{LazyLock, Mutex},
    time::{Duration, Instant},
};

const USAGE: &str = "usage crab setup gpu [--yes] [--from DIR]";
const RELEASES: &str = "https://github.com/Tomodovodoo/Crab/releases/download";
/// `<os>-<arch>` as the downloads are named, where a GPU build exists.
const PLATFORM: Option<&str> = if cfg!(all(windows, target_arch = "x86_64")) {
    Some("windows-x86_64")
} else if cfg!(all(target_os = "linux", target_arch = "x86_64")) {
    Some("linux-x86_64")
} else {
    None
};
/// This build has the GPU engine.
const GPU_BUILD: bool = cfg!(feature = "spatial");
/// Why a build without it cannot use a GPU.
pub const CPU_BUILD: &str = "this build has no CUDA support (`crab setup gpu` says which download has it)";

/// (name, one line, page) for the console's help.
pub const HELP: &[(&str, &str, &str)] = &[
    ("doctor", "check this installation and say how to repair it", "doctor          one line for everything Crab needs, and a command for what is wrong"),
    ("setup", "setup gpu: fetch the NVIDIA libraries of the GPU engine", "setup gpu       say what is fetched, from where and under which terms\nsetup gpu yes   accept the terms and fetch it"),
];

#[derive(Deserialize)]
struct Manifest {
    schema: u32,
    /// Names the folder, so that another version's libraries never mix in.
    set: String,
    platforms: BTreeMap<String, Vec<Package>>,
}

#[derive(Deserialize)]
struct Package {
    title: String,
    package: String,
    version: String,
    licence: String,
    licence_url: String,
    wheel: String,
    url: String,
    files: Vec<Library>,
}

/// One file: `packed` deflated bytes at `offset` of its wheel.
#[derive(Deserialize)]
struct Library {
    name: String,
    offset: u64,
    packed: u64,
    bytes: u64,
    sha256: String,
}

static MANIFEST: LazyLock<Manifest> = LazyLock::new(|| {
    let m: Manifest = serde_json::from_str(include_str!("../../gpu_libs.json")).expect("gpu_libs.json");
    assert_eq!(m.schema, 1, "gpu_libs.json");
    m
});

/// This platform's packages: none where no GPU build exists.
fn packages() -> &'static [Package] {
    PLATFORM.and_then(|p| MANIFEST.platforms.get(p)).map_or(&[], Vec::as_slice)
}

fn variable(name: &str) -> Option<PathBuf> {
    std::env::var_os(name).filter(|v| !v.is_empty()).map(PathBuf::from)
}

/// Crab's own data folder.
fn data_folder() -> Option<PathBuf> {
    let base = if cfg!(windows) {
        variable("LOCALAPPDATA").or_else(|| variable("USERPROFILE").map(|h| h.join("AppData").join("Local")))
    } else if cfg!(target_os = "macos") {
        variable("HOME").map(|h| h.join("Library/Application Support"))
    } else {
        variable("XDG_DATA_HOME").or_else(|| variable("HOME").map(|h| h.join(".local/share")))
    };
    base.map(|b| b.join("crab"))
}

/// Where `crab setup gpu` puts the libraries.
fn own_folder() -> Result<PathBuf> {
    variable("CRAB_GPU_DIR")
        .or_else(|| data_folder().map(|d| d.join("gpu").join(&MANIFEST.set)))
        .context("x-crab-gpu-setup this account has no data folder; set CRAB_GPU_DIR to one")
}

/// The file is there with its size. Hashes are for the download and
/// `crab setup gpu`: a gigabyte takes seconds to read.
fn in_place(dir: &Path, f: &Library) -> bool {
    fs::metadata(dir.join(&f.name)).is_ok_and(|m| m.len() == f.bytes)
}

fn complete(dir: &Path) -> bool {
    let mut files = packages().iter().flat_map(|p| &p.files).peekable();
    files.peek().is_some() && files.all(|f| in_place(dir, f))
}

/// Where a file's packed bytes gather, and how many of them are there.
fn part_path(dir: &Path, f: &Library) -> PathBuf {
    dir.join(format!(".{}.part", f.name))
}
fn part_length(dir: &Path, f: &Library) -> u64 {
    fs::metadata(part_path(dir, f)).map_or(0, |m| m.len()).min(f.packed)
}

/// The folder with a complete set: Crab's own, else `gpu` beside the program.
fn installed() -> Option<PathBuf> {
    let beside = std::env::current_exe().ok().and_then(|e| e.parent().map(|d| d.join("gpu")));
    [own_folder().ok(), beside].into_iter().flatten().find(|d| complete(d))
}

/// Whether the GPU engine can run here, with Crab's own libraries ahead of the
/// system's.
pub fn gpu_ready() -> std::result::Result<(), String> {
    use crab_inference::device_check as device;
    static USED: Mutex<Option<PathBuf>> = Mutex::new(None);
    device::driver()?;
    let mut own = Ok(());
    if let Some(dir) = installed() {
        let mut used = USED.lock().unwrap_or_else(|p| p.into_inner());
        if used.as_ref() != Some(&dir) {
            own = device::use_folder(&dir);
            if own.is_ok() {
                *used = Some(dir);
            }
        }
    }
    device::neural_device().map_err(|why| own.err().unwrap_or(why))
}

/// Linux reads the library path once, when a program starts. If Crab has its own
/// libraries, start it again in place with their folder on that path: the same
/// process and the same input, of which nothing has been read yet.
pub fn restart_with_libraries() {
    #[cfg(all(target_os = "linux", feature = "spatial"))]
    {
        use std::os::unix::process::CommandExt;
        const DONE: &str = "CRAB_GPU_RESTARTED";
        let Some(dir) = installed().filter(|_| std::env::var_os(DONE).is_none()) else { return };
        if crab_inference::device_check::use_folder(&dir).is_ok() {
            return;
        }
        let old = variable("LD_LIBRARY_PATH").map(|v| std::env::split_paths(&v).collect::<Vec<_>>()).unwrap_or_default();
        let (Ok(path), Ok(exe)) = (std::env::join_paths(std::iter::once(dir).chain(old)), std::env::current_exe()) else { return };
        let mut args = std::env::args_os();
        let name = args.next().unwrap_or_else(|| "crab".into());
        // Returns only if it fails, and then Crab goes on as it is.
        let _ = Command::new(exe).arg0(name).args(args).env("LD_LIBRARY_PATH", path).env(DONE, "1").exec();
    }
}

/// `crab setup ...` and `crab doctor ...`; false for any other command.
pub fn dispatch(args: &[String]) -> bool {
    let ran = match args.first().map(String::as_str) {
        Some("setup") => run(&args[1..]),
        Some("doctor") => match doctor(&args[1..]) {
            Ok(true) => Ok(()),
            Ok(false) => std::process::exit(1),
            Err(e) => Err(e),
        },
        _ => return false,
    };
    if let Err(e) = ran {
        let text = format!("{e:#}");
        // The page on every other command would hide the one line that helps.
        if text.starts_with("usage ") {
            eprintln!("crab: error: {text}");
            std::process::exit(2);
        }
        super::die(e);
    }
    true
}

/// The same two in the console, which has the terminal's input: a yes is part
/// of the command there.
pub fn console(_: &mut Engine, words: &[&str], out: &Sink) -> Option<Result<()>> {
    match words {
        ["doctor", ..] => Some(checks().map(|c| emit(out, &report(&c)))),
        ["setup", "gpu"] => Some(offer(None).map(|o| emit(out, &match o {
            Offer::Fetch(text) => format!("{text}\nType `setup gpu yes` to accept and fetch them."),
            Offer::Ready(text) => text,
        }))),
        ["setup", "gpu", "yes" | "--yes"] => Some(install(None).map(|text| emit(out, &text))),
        ["setup", ..] => Some(Err(anyhow!("usage setup gpu [yes]"))),
        _ => None,
    }
}

/// `crab setup gpu [--yes] [--from DIR]`.
pub fn run(args: &[String]) -> Result<()> {
    let (mut yes, mut from) = (false, None);
    let mut it = args.iter().map(String::as_str);
    ensure!(it.next() == Some("gpu"), USAGE);
    while let Some(a) = it.next() {
        match a {
            "--yes" | "-y" => yes = true,
            "--from" => from = Some(PathBuf::from(it.next().context(USAGE)?)),
            _ => bail!("{USAGE}, not {a}"),
        }
    }
    match offer(from.as_deref())? {
        Offer::Ready(text) => {
            println!("{text}");
            return Ok(());
        }
        Offer::Fetch(text) => println!("{text}"),
    }
    if !yes {
        ensure!(io::stdin().is_terminal(), "usage crab setup gpu --yes accepts NVIDIA's terms where nobody can type yes");
        print!("Accept and fetch them now? [y/N] ");
        io::stdout().flush()?;
        let mut answer = String::new();
        io::stdin().read_line(&mut answer)?;
        if !matches!(answer.trim().to_ascii_lowercase().as_str(), "y" | "yes") {
            println!("Nothing was fetched. Crab plays with its CPU engine.");
            return Ok(());
        }
    }
    println!("{}", install(from.as_deref())?);
    Ok(())
}

enum Offer {
    /// Nothing to do: the engine runs already.
    Ready(String),
    /// What would be fetched, from where and under which terms.
    Fetch(String),
}

fn mb(bytes: u64) -> String {
    if bytes >= 1_000_000_000 { format!("{:.1} GB", bytes as f64 / 1e9) } else { format!("{} MB", bytes.div_ceil(1_000_000)) }
}

fn cuda_download() -> String {
    format!("{RELEASES}/v{VERSION}/crab-v{VERSION}-{}-cuda.zip", PLATFORM.unwrap_or("<platform>"))
}

/// Refuses where no library would help; otherwise says what is to be fetched.
fn offer(from: Option<&Path>) -> Result<Offer> {
    ensure!(PLATFORM.is_some(), "x-crab-gpu-setup the GPU engine needs Windows or Linux and an NVIDIA GPU. Crab plays with its CPU engine here, which is complete without it");
    ensure!(GPU_BUILD, "x-crab-gpu-setup this is the CPU version of Crab. The version with the GPU engine is {}", cuda_download());
    let dir = own_folder()?;
    if let Some(found) = installed() {
        eprintln!("Checking the libraries in {} ...", found.display());
        if packages().iter().flat_map(|p| &p.files).all(|f| verified(&found, f)) {
            return Ok(Offer::Ready(ready(&found)));
        }
    }
    let files = || packages().iter().flat_map(|p| &p.files);
    let mut s = String::from("Crab's GPU engine uses three NVIDIA libraries that the zip does not contain:\n\n");
    for p in packages() {
        s += &format!("  {:18} {:>7}  {}\n", format!("{} {}", p.title, p.version), mb(p.files.iter().map(|f| f.packed).sum()), p.package);
    }
    let whole: u64 = files().map(|f| f.packed).sum();
    let left: u64 = files().filter(|f| !in_place(&dir, f)).map(|f| f.packed - part_length(&dir, f)).sum();
    let here = if left < whole { format!(" ({} of it is here already)", mb(whole - left)) } else { String::new() };
    s += &format!("\nTo fetch   {}{here}, then {} on disk\n", mb(whole), mb(files().map(|f| f.bytes).sum()));
    s += &match from {
        Some(d) => format!("From       NVIDIA's packages in {}\n", d.display()),
        None => "From       NVIDIA's own packages on PyPI (https://files.pythonhosted.org)\n".into(),
    };
    s += &format!("Into       {}\n", dir.display());
    if !matches!(weights::Store::from_env().and_then(|w| w.find("crab-net")), Ok(Some(_))) {
        s += "Also       CrabNet, Crab's own network for this engine (18 MB)\n";
    }
    s += "\nThey belong to NVIDIA. By fetching them you accept NVIDIA's terms:\n";
    let mut terms: Vec<(&str, &str, Vec<&str>)> = Vec::new();
    for p in packages() {
        match terms.iter_mut().find(|t| t.1 == p.licence_url) {
            Some(t) => t.2.push(&p.title),
            None => terms.push((&p.licence, &p.licence_url, vec![&p.title])),
        }
    }
    for (name, url, of) in terms {
        s += &format!("  {name} ({})\n  {url}\n", of.join(", "));
    }
    s += "A copy is kept beside the libraries. To remove everything, delete that folder.\n";
    if let Err(why) = crab_inference::device_check::driver() {
        s += &format!("\nNote: they are of no use on this computer now, because {why}.\n");
    } else if gpu_ready().is_ok() {
        s += "\nNote: this computer has such libraries already, and the GPU engine runs with them.\n";
    }
    Ok(Offer::Fetch(s))
}

/// Fetch what is missing or damaged, then try the engine.
fn install(from: Option<&Path>) -> Result<String> {
    ensure!(GPU_BUILD && !packages().is_empty(), "x-crab-gpu-setup {CPU_BUILD}");
    let dir = own_folder()?;
    fetch_all(packages(), &dir, from)?;
    Ok(ready(&dir))
}

/// The closing words, after a run on the card.
fn ready(dir: &Path) -> String {
    let mut there = format!("NVRTC, cuBLAS and cuDNN are in {}, checked file by file.", dir.display());
    // The engine's own network, so that it can start without one of the other kind.
    if let Err(e) = weights::resolve("crab-net") {
        there += &format!("\nCrabNet, the engine's network file, is still missing: {e:#}. `crab fetch crab-net` tries again.");
    }
    match gpu_test() {
        Ok(t) => {
            let again = if cfg!(windows) { "" } else { "\nA Crab that is open now must be started again to use it." };
            format!("{there}\nThe GPU engine works: {}, tested in {:.1} s. To play with it, start Crab with --engine hybrid, or type `engine hybrid` in its console.{again}", t.card, t.seconds)
        }
        Err(why) => format!("{there}\nThe GPU engine does not run yet: {why}.\nUntil then Crab plays with its CPU engine. `crab doctor` looks again."),
    }
}

fn verified(dir: &Path, f: &Library) -> bool {
    let path = &dir.join(&f.name);
    in_place(dir, f) && weights::sha256_file(path).is_ok_and(|s| s == f.sha256)
}

/// Bring `dir` to the full set. Files that are there and right are left alone.
fn fetch_all(packages: &[Package], dir: &Path, from: Option<&Path>) -> Result<()> {
    let into = || format!("x-crab-gpu-setup {} cannot be written; CRAB_GPU_DIR names another folder", dir.display());
    fs::create_dir_all(dir).with_context(into)?;
    let lock = fs::File::create(dir.join(".lock")).with_context(into)?;
    ensure!(lock.try_lock().is_ok(), "x-crab-gpu-setup another Crab is fetching the libraries into {}", dir.display());
    let wanted: Vec<(&Package, &Library)> =
        packages.iter().flat_map(|p| p.files.iter().map(move |f| (p, f))).filter(|(_, f)| !verified(dir, f)).collect();
    ensure!(
        from.is_some() || !store::offline() || wanted.is_empty(),
        "x-crab-gpu-setup CRAB_OFFLINE is set. Get these files on a computer with a network, then run `crab setup gpu --from DIR`:\n  {}",
        packages.iter().map(|p| p.url.as_str()).collect::<Vec<_>>().join("\n  ")
    );
    let mut progress = Progress::new(wanted.iter().map(|(_, f)| f.packed).sum(), wanted.iter().map(|(_, f)| part_length(dir, f)).sum());
    for (p, f) in &wanted {
        progress.file = f.name.clone();
        let part = part_path(dir, f);
        // A second round only for bytes that arrived whole and were wrong.
        for round in 0.. {
            match from {
                Some(folder) => copy_part(&folder.join(&p.wheel), p, f, &part, &mut progress)?,
                None => fetch_part(&p.url, f, &part, &mut progress)?,
            }
            match unpack(&part, f, dir) {
                Ok(()) => break,
                Err(e) if e.is::<io::Error>() => return Err(e.context(into())),
                Err(e) if round == 1 || from.is_some() => {
                    return Err(e.context(format!("x-crab-gpu-setup {} of {} is not the file NVIDIA published", f.name, p.wheel)));
                }
                Err(_) => progress.done -= f.packed,
            }
        }
        progress.finished();
    }
    // The first name cudarc asks for on Linux has no version. With it here, a
    // library of another version in the system never comes first.
    #[cfg(target_os = "linux")]
    for f in packages.iter().flat_map(|p| &p.files) {
        if let Some((name, _)) = f.name.split_once(".so.") && matches!(name, "libnvrtc" | "libcublas" | "libcudnn") {
            let link = dir.join(format!("{name}.so"));
            if fs::read_link(&link).ok().as_deref() != Some(Path::new(&f.name)) {
                let _ = fs::remove_file(&link);
                std::os::unix::fs::symlink(&f.name, &link).or_else(|_| fs::hard_link(dir.join(&f.name), &link)).with_context(into)?;
            }
        }
    }
    Ok(())
}

/// The rest of a file's packed bytes from the network, after what `part` holds.
fn fetch_part(url: &str, f: &Library, part: &Path, progress: &mut Progress) -> Result<()> {
    let mut out = fs::OpenOptions::new().create(true).append(true).open(part)?;
    if out.metadata()?.len() > f.packed {
        out.set_len(0)?;
    }
    let mut failures = 0;
    loop {
        let have = out.metadata()?.len();
        if have == f.packed {
            return Ok(());
        }
        let Err(e) = receive(url, f.offset + have, f.offset + f.packed, &mut out, progress) else { continue };
        // The disk, not the network: no other try helps.
        if e.is::<io::Error>() {
            return Err(e.context("x-crab-gpu-setup the libraries could not be written; the disk may be full. What came is kept"));
        }
        failures = if out.metadata()?.len() > have { 1 } else { failures + 1 };
        if failures == 3 {
            return Err(e.context(format!("x-crab-gpu-setup {} did not arrive. What came is kept: run `crab setup gpu` again to go on", f.name)));
        }
        std::thread::sleep(Duration::from_secs(failures * 2));
    }
}

/// The same bytes from a wheel that is on this computer.
fn copy_part(wheel: &Path, p: &Package, f: &Library, part: &Path, progress: &mut Progress) -> Result<()> {
    let mut source = fs::File::open(wheel).map_err(|e| anyhow!("x-crab-gpu-setup {}: {e}. It comes from {}", wheel.display(), p.url))?;
    source.seek(SeekFrom::Start(f.offset))?;
    progress.done -= fs::metadata(part).map_or(0, |m| m.len()).min(f.packed);
    io::copy(&mut source.take(f.packed), &mut fs::File::create(part)?)?;
    progress.add(f.packed);
    Ok(())
}

const NO_TOOL: &str = "this computer has no program to download with";
const GET_CURL: &str = if cfg!(windows) { "install curl" } else { "sudo apt install curl ca-certificates" };

/// Append bytes `from..to` of `url` to `out`, with the first downloader the
/// system has. https only.
fn receive(url: &str, from: u64, to: u64, out: &mut fs::File, progress: &mut Progress) -> Result<()> {
    let (agent, range) = (format!("crab/{VERSION}"), format!("{from}-{}", to - 1));
    let mut curl = Command::new("curl");
    curl.args(["-fsSL", "--proto", "=https,file", "--proto-redir", "=https", "--connect-timeout", "30", "--speed-limit", "1000", "--speed-time", "60"])
        .args(["-A", &agent, "-r", &range, url]);
    // wget turns down the answer to a range it did not ask for itself. Its own
    // option has no end: it is stopped when the last byte wanted is here.
    let mut wget = Command::new("wget");
    wget.args(["-q", "--https-only", "--tries=1", "--timeout=60", "-U", &agent, &format!("--start-pos={from}"), "-O", "-", url]);
    let mut tools = vec![("curl", curl), ("wget", wget)];
    if cfg!(windows) {
        let mut ps = Command::new("powershell");
        ps.args(["-NoProfile", "-NonInteractive", "-Command", "$ErrorActionPreference='Stop'; [Net.ServicePointManager]::SecurityProtocol='Tls12'; \
            $r=[Net.HttpWebRequest]::Create($env:CRAB_FETCH_URL); $r.UserAgent=$env:CRAB_FETCH_AGENT; \
            $r.AddRange([long]$env:CRAB_FETCH_FROM,[long]$env:CRAB_FETCH_TO); \
            $r.GetResponse().GetResponseStream().CopyTo([Console]::OpenStandardOutput())"])
            .envs([("CRAB_FETCH_URL", url), ("CRAB_FETCH_AGENT", &agent)])
            .envs([("CRAB_FETCH_FROM", from.to_string()), ("CRAB_FETCH_TO", (to - 1).to_string())]);
        tools.push(("PowerShell", ps));
    } else {
        let mut python = Command::new("python3");
        python.args(["-c", "import sys, shutil, urllib.request as u; q = u.Request(sys.argv[1], headers={'User-Agent': sys.argv[2], 'Range': 'bytes=' + sys.argv[3]}); \
            shutil.copyfileobj(u.urlopen(q, timeout=60), sys.stdout.buffer)", url, &agent, &range]);
        tools.push(("python3", python));
    }
    let mut failed = None;
    for (tool, mut command) in tools {
        // Not there, or there and not to be run: the next one.
        let Ok(mut child) = command.stdin(Stdio::null()).stdout(Stdio::piped()).stderr(Stdio::piped()).spawn() else { continue };
        let mut body = child.stdout.take().expect("piped").take(to - from);
        let (mut buffer, mut left) = (vec![0u8; 1 << 16], to - from);
        while left > 0 {
            let n = body.read(&mut buffer).map_err(|e| anyhow!("{tool}: {e}"))?;
            if n == 0 {
                break;
            }
            out.write_all(&buffer[..n])?;
            left -= n as u64;
            progress.add(n as u64);
        }
        drop(body);
        if left == 0 {
            // wget would go on, and so would a server that ignores the range.
            let _ = child.kill();
            let _ = child.wait();
            return Ok(());
        }
        let said = first_line(&child.wait_with_output()?.stderr);
        let why = anyhow!("{tool}: {}", said.strip_prefix(&format!("{tool}: ")).unwrap_or(&said));
        if left < to - from {
            return Err(why);
        }
        // This one reached nobody. PowerShell knows a proxy that curl does not.
        failed.get_or_insert(why);
    }
    Err(failed.unwrap_or_else(|| anyhow!("{NO_TOOL}: {GET_CURL}")))
}

fn first_line(text: &[u8]) -> String {
    let text = String::from_utf8_lossy(text);
    let line = text.lines().map(str::trim).find(|l| !l.is_empty()).unwrap_or("it stopped without a word");
    line.chars().filter(|c| !c.is_control()).take(200).collect()
}

/// Unpack `part` into `dir` under the file's name, if the result is the listed
/// file. The packed bytes are deleted either way, except when the disk failed
/// (an `io::Error`), so that a full disk costs no second download.
fn unpack(part: &Path, f: &Library, dir: &Path) -> Result<()> {
    let temporary = dir.join(format!(".{}.new", f.name));
    let mut packed = flate2::read::DeflateDecoder::new(BufReader::with_capacity(1 << 20, fs::File::open(part)?));
    let mut out = fs::File::create(&temporary)?;
    let (mut hash, mut bytes, mut buffer) = (Sha256::new(), 0u64, vec![0u8; 1 << 20]);
    let whole = loop {
        match packed.read(&mut buffer) {
            Ok(0) => break bytes == f.bytes,
            Ok(n) => {
                bytes += n as u64;
                hash.update(&buffer[..n]);
                if bytes > f.bytes {
                    break false;
                }
                if let Err(e) = out.write_all(&buffer[..n]) {
                    drop(out);
                    let _ = fs::remove_file(&temporary);
                    return Err(e.into());
                }
            }
            // Not a deflate stream.
            Err(_) => break false,
        }
    };
    drop((out, packed));
    if !whole || format!("{:x}", hash.finalize()) != f.sha256 {
        let _ = fs::remove_file(&temporary);
        let _ = fs::remove_file(part);
        bail!("its SHA-256 is not the listed one");
    }
    fs::rename(&temporary, dir.join(&f.name))?;
    let _ = fs::remove_file(part);
    Ok(())
}

/// The download's progress on stderr: one live line on a terminal, else one
/// line a file.
struct Progress {
    file: String,
    total: u64,
    done: u64,
    began: Instant,
    came: u64,
    shown: Option<Instant>,
}

impl Progress {
    fn new(total: u64, done: u64) -> Self {
        Self { file: String::new(), total, done, began: Instant::now(), came: 0, shown: None }
    }

    fn add(&mut self, bytes: u64) {
        self.done += bytes;
        self.came += bytes;
        if io::stderr().is_terminal() && self.shown.is_none_or(|t| t.elapsed() >= Duration::from_millis(250)) {
            self.shown = Some(Instant::now());
            let rate = self.came as f64 / self.began.elapsed().as_secs_f64().max(0.1);
            let left = (self.total - self.done.min(self.total)) as f64 / rate.max(1.);
            eprint!("\r  {:3}%  {} of {}, {:.1} MB/s, {} left   ", self.done * 100 / self.total.max(1), mb(self.done), mb(self.total), rate / 1e6,
                if left >= 90. { format!("{:.0} min", left / 60.) } else { format!("{left:.0} s") });
        }
    }

    fn finished(&mut self) {
        let clear = if self.shown.take().is_some() { "\r\x20\x20" } else { "  " };
        eprintln!("{clear}{:3}%  {:44}", self.done * 100 / self.total.max(1), self.file);
    }
}

/// What a run of the GPU engine's libraries said.
struct Tested {
    card: String,
    /// The folders the libraries came from.
    folders: Vec<String>,
    seconds: f64,
}

/// Try the card and the libraries in a process of their own: a driver that
/// crashes or hangs ends that one only.
fn gpu_test() -> std::result::Result<Tested, String> {
    let exe = std::env::current_exe().map_err(|e| e.to_string())?;
    let mut child = Command::new(exe).args(["doctor", "--gpu-test"])
        .stdin(Stdio::null()).stdout(Stdio::piped()).stderr(Stdio::piped()).spawn().map_err(|e| e.to_string())?;
    let began = Instant::now();
    // The first load of a gigabyte of libraries waits for the virus scanner.
    while child.try_wait().map_err(|e| e.to_string())?.is_none() {
        if began.elapsed() > Duration::from_secs(180) {
            let _ = child.kill();
            return Err("the test on the GPU did not end within three minutes".into());
        }
        std::thread::sleep(Duration::from_millis(20));
    }
    let o = child.wait_with_output().map_err(|e| e.to_string())?;
    let said = String::from_utf8_lossy(&o.stdout);
    let Some(v) = said.lines().rev().find_map(|l| serde_json::from_str::<Value>(l).ok()) else {
        return Err(format!("the test on the GPU broke off ({}): {}", o.status, first_line(&o.stderr)));
    };
    if let Some(why) = v["why"].as_str() {
        return Err(why.into());
    }
    let folders = v["folders"].as_array().into_iter().flatten().filter_map(|f| f.as_str().map(str::to_owned)).collect();
    Ok(Tested { card: v["card"].as_str().unwrap_or("the GPU").into(), folders, seconds: began.elapsed().as_secs_f64() })
}

/// The other side of [`gpu_test`]: one JSON line.
fn gpu_test_here() -> Value {
    #[cfg(feature = "spatial")]
    {
        use crab_inference::device_check as device;
        match gpu_ready().and_then(|()| device::self_test()) {
            Ok(card) => json!({ "card": card, "folders": device::loaded_from() }),
            Err(why) => json!({ "why": why }),
        }
    }
    #[cfg(not(feature = "spatial"))]
    json!({ "why": CPU_BUILD })
}

#[derive(Clone, Copy, PartialEq)]
enum Status {
    Ok,
    /// Worth knowing; Crab works.
    Note,
    /// Something is wrong, and `repair` puts it right.
    Fix,
}

struct Check {
    id: &'static str,
    status: Status,
    detail: String,
    /// A command, or what to do where no command can.
    repair: Option<String>,
}

fn check(id: &'static str, status: Status, detail: impl Into<String>, repair: Option<String>) -> Check {
    Check { id, status, detail: detail.into(), repair }
}

/// `crab doctor [--json]`: whether nothing is wrong.
pub fn doctor(args: &[String]) -> Result<bool> {
    let as_json = match args.iter().map(String::as_str).collect::<Vec<_>>()[..] {
        [] => false,
        ["--json"] => true,
        ["--gpu-test"] => {
            restart_with_libraries();
            let v = gpu_test_here();
            println!("{v}");
            return Ok(v["why"].is_null());
        }
        _ => bail!("usage crab doctor [--json]"),
    };
    let checks = checks()?;
    let well = checks.iter().all(|c| c.status != Status::Fix);
    if as_json {
        let word = |s| match s {
            Status::Ok => "ok",
            Status::Note => "note",
            Status::Fix => "fix",
        };
        let list: Vec<Value> = checks.iter().map(|c| json!({ "check": c.id, "status": word(c.status), "detail": c.detail, "repair": c.repair })).collect();
        println!("{}", json!({ "version": VERSION, "ok": well, "checks": list }));
    } else {
        println!("{}", report(&checks));
    }
    Ok(well)
}

fn report(checks: &[Check]) -> String {
    let mut s = String::new();
    for c in checks {
        let mark = match c.status {
            Status::Ok => "ok  ",
            Status::Note => "note",
            Status::Fix => "FIX ",
        };
        s += &format!("{mark}  {:11} {}", c.id, c.detail);
        if let Some(r) = &c.repair {
            s += &format!(": {r}");
        }
        s.push('\n');
    }
    s + match checks.iter().filter(|c| c.status == Status::Fix).count() {
        0 => "\nCrab is ready to play.",
        1 => "\nOne thing needs repair: do what the FIX line says.",
        _ => "\nDo what the FIX lines say, from the top.",
    }
}

fn checks() -> Result<Vec<Check>> {
    let network = std::thread::spawn(network);
    let mut checks = vec![crab(), processor()];
    let network = network.join().map_err(|p| anyhow!("{}", super::panic_text(&*p)))?;
    let online = network.status == Status::Ok;
    checks.extend(word_lists(online));
    checks.push(networks(online)?);
    checks.extend(gpu());
    checks.push(folders());
    checks.push(network);
    Ok(checks)
}

fn crab() -> Check {
    let exe = std::env::current_exe().map_or_else(|_| "?".into(), |p| p.display().to_string());
    let kind = if GPU_BUILD { "CPU and GPU engine" } else { "CPU engine" };
    check("crab", Status::Ok, format!("version {VERSION}, {kind}, {}-{}, {exe}", std::env::consts::OS, std::env::consts::ARCH), None)
}

fn processor() -> Check {
    #[cfg(target_arch = "x86_64")]
    let (name, has) = {
        use std::arch::x86_64::__cpuid;
        let mut name = Vec::new();
        #[allow(unused_unsafe)]
        // SAFETY: every x86-64 processor has cpuid, and the leaf's presence is checked.
        unsafe {
            if __cpuid(0x8000_0000).eax >= 0x8000_0004 {
                for leaf in 0x8000_0002u32..=0x8000_0004 {
                    let r = __cpuid(leaf);
                    name.extend([r.eax, r.ebx, r.ecx, r.edx].into_iter().flat_map(u32::to_le_bytes));
                }
            }
        }
        let has = [("AVX2", is_x86_feature_detected!("avx2")), ("BMI2", is_x86_feature_detected!("bmi2")), ("AVX-512", is_x86_feature_detected!("avx512f"))];
        (String::from_utf8_lossy(&name).replace('\0', "").trim().to_string(), has.into_iter().filter(|h| h.1).map(|h| h.0).collect::<Vec<_>>())
    };
    #[cfg(not(target_arch = "x86_64"))]
    let (name, has) = (std::env::consts::ARCH.to_string(), Vec::<&str>::new());
    let threads = std::thread::available_parallelism().map_or(1, |n| n.get());
    let mut detail = format!("{name}, {threads} threads, of which Crab uses {}", super::default_threads().max(1));
    if !has.is_empty() {
        detail += &format!(", with {}", has.join(", "));
    }
    check("processor", Status::Ok, detail, None)
}

/// The word lists, and the leave tables that go with them.
fn word_lists(online: bool) -> Vec<Check> {
    const MAIN: &str = store::DEFAULT;
    let lists = lexica::installed(None);
    let names = |of: &[&(String, Located)]| of.iter().map(|l| l.0.as_str()).collect::<Vec<_>>().join(", ");
    let all: Vec<_> = lists.iter().collect();
    let read = |p: &Path| fs::read(p).map_err(|e| e.to_string());
    let damaged = |p: &Path, e: String, name: &str| check(
        if p.extension().is_some_and(|x| x == "kwg") { "word lists" } else { "leaves" },
        Status::Fix, format!("{} is damaged ({e})", p.display()),
        Some(if store::fetchable(name) { format!("crab fetch --again {name}") } else { format!("crab leaves {name}") }),
    );
    let main = lists.iter().find(|l| l.0 == MAIN);
    let words = match main {
        None => {
            let here = if all.is_empty() { String::new() } else { format!(" (here: {})", names(&all)) };
            let (status, when) = if online { (Status::Note, "Crab fetches it when it is first needed, or now") } else { (Status::Fix, "Crab fetches it as soon as there is a network") };
            check("word lists", status, format!("{MAIN} is not on this computer yet{here}. {when}"), Some(format!("crab fetch {MAIN}")))
        }
        Some((_, at)) => match read(&at.kwg).and_then(|b| Kwg::from_bytes(&b).map_err(|e| e.to_string())) {
            Ok(_) => check("word lists", Status::Ok, format!("{}; {MAIN} is {}", names(&all), at.kwg.display()), None),
            Err(e) => damaged(&at.kwg, e, MAIN),
        },
    };
    let bad = lists.iter().find_map(|(name, at)| {
        let table = at.klv.as_ref()?;
        let e = read(table).and_then(|b| Klv::from_bytes(&b).map_err(|e| e.to_string())).err()?;
        Some(damaged(table, e, name))
    });
    let bare: Vec<_> = lists.iter().filter(|l| l.1.klv.is_none()).collect();
    let leaves = if let Some(bad) = bad {
        bad
    } else if all.is_empty() {
        check("leaves", Status::Note, "the leave tables come with the word lists", None)
    } else if let Some((name, _)) = bare.first() {
        check("leaves", Status::Note, format!("{}: no table of its own, so Crab uses general values. To make one", names(&bare)), Some(format!("crab leaves {name}")))
    } else {
        check("leaves", Status::Ok, format!("a table for each of {}", names(&all)), None)
    };
    vec![words, leaves]
}

/// The network files Crab plays with.
fn networks(online: bool) -> Result<Check> {
    let store = weights::Store::from_env()?;
    let wanted: &[(&str, &str)] = if GPU_BUILD { &[("racknet", "RackNet"), ("crab-net", "CrabNet")] } else { &[("racknet", "RackNet")] };
    let (mut here, mut missing) = (Vec::new(), Vec::new());
    for &(key, name) in wanted {
        match store.find(key)? {
            Some(path) => here.push(format!("{name} ({})", path.display())),
            None => missing.push((key, name, store.url(key)?)),
        }
    }
    if missing.is_empty() {
        return Ok(check("networks", Status::Ok, here.join(", "), None));
    }
    let names = missing.iter().map(|m| m.1).collect::<Vec<_>>().join(" and ");
    let keys = missing.iter().map(|m| m.0).collect::<Vec<_>>().join(" ");
    Ok(if online {
        check("networks", Status::Note, format!("{names} not on this computer yet. Crab fetches what it needs when it is first needed, or now"), Some(format!("crab fetch {keys}")))
    } else {
        let urls = missing.iter().map(|m| m.2.as_str()).collect::<Vec<_>>().join(" and ");
        check("networks", Status::Fix, format!("{names} not here, and Crab cannot fetch them without a network"), Some(format!("put {urls} into {}", store.save.display())))
    })
}

/// The first graphics card and its driver as `nvidia-smi`, part of every
/// NVIDIA driver, names them.
fn nvidia_smi() -> Option<String> {
    let o = Command::new("nvidia-smi").args(["--query-gpu=name,memory.total,driver_version", "--format=csv,noheader,nounits"])
        .stdin(Stdio::null()).stderr(Stdio::null()).output().ok().filter(|o| o.status.success())?;
    let line = first_line(&o.stdout);
    let [name, memory, driver] = line.split(", ").collect::<Vec<_>>()[..] else { return None };
    Some(format!("{name}, {:.0} GB, driver {driver}", memory.parse::<f64>().ok()? / 1024.))
}

/// Whether there is an NVIDIA card, driver or not.
fn nvidia_card() -> bool {
    if cfg!(windows) {
        Command::new("powershell").args(["-NoProfile", "-NonInteractive", "-Command", "(Get-CimInstance Win32_VideoController).Name"])
            .stdin(Stdio::null()).stderr(Stdio::null()).output().is_ok_and(|o| String::from_utf8_lossy(&o.stdout).contains("NVIDIA"))
    } else {
        let of = |d: &Path, f: &str| fs::read_to_string(d.join(f)).unwrap_or_default();
        fs::read_dir("/sys/bus/pci/devices").into_iter().flatten().flatten()
            .any(|d| of(&d.path(), "vendor").trim() == "0x10de" && of(&d.path(), "class").starts_with("0x03"))
    }
}

fn gpu() -> Vec<Check> {
    const NONE: &str = "no NVIDIA GPU here; Crab plays with its CPU engine, which is complete without one";
    if PLATFORM.is_none() {
        return vec![check("gpu", Status::Note, NONE, None)];
    }
    let card = nvidia_smi();
    if !GPU_BUILD {
        return vec![match card {
            Some(card) => check("gpu", Status::Note, format!("{card}. This is the CPU version of Crab; the version that also plays on the GPU is"), Some(cuda_download())),
            None => check("gpu", Status::Note, NONE, None),
        }];
    }
    if let Err(why) = crab_inference::device_check::driver() {
        return vec![if card.is_some() || nvidia_card() {
            const HIDES: &str = "CUDA_VISIBLE_DEVICES";
            let repair = if variable(HIDES).is_some() { format!("unset {HIDES}") } else { "install driver 560 or newer from https://www.nvidia.com/drivers".into() };
            check("gpu", Status::Fix, format!("{}{why}, so Crab plays with its CPU engine", card.map(|c| c + ", but ").unwrap_or_default()), Some(repair))
        } else {
            check("gpu", Status::Note, NONE, None)
        }];
    }
    let versions = packages().iter().map(|p| format!("{} {}", p.title, p.version)).collect::<Vec<_>>().join(", ");
    let libraries = match gpu_test() {
        Ok(t) => {
            let from = t.folders.join(" and ");
            let own = installed().is_some_and(|d| t.folders == [d.display().to_string()]);
            let what = if own { versions } else { "NVRTC, cuBLAS and cuDNN".into() };
            check("libraries", Status::Ok, format!("{what} from {from}; tested on the GPU in {:.1} s", t.seconds), None)
        }
        Err(why) => check("libraries", Status::Fix, format!("the GPU engine does not run, because {}", why.replace(" (`crab setup gpu` fetches it)", "")), Some("crab setup gpu".into())),
    };
    vec![check("gpu", Status::Ok, card.unwrap_or_else(|| "an NVIDIA GPU".into()), None), libraries]
}

/// The folders Crab writes to. Only the nearest one that exists is tried, and
/// nothing is left behind.
fn folders() -> Check {
    let mut wanted: Vec<PathBuf> = [data_folder(), store::dir().ok(), weights::Store::from_env().ok().map(|s| s.save)].into_iter().flatten().collect();
    wanted.extend(own_folder().ok().filter(|_| GPU_BUILD));
    // A folder inside another one needs no line of its own.
    let every = wanted.clone();
    wanted.retain(|w| !w.ancestors().skip(1).any(|a| every.iter().any(|e| e == a)));
    let blocked: Vec<String> = wanted.iter().filter_map(|w| {
        let there = w.ancestors().find(|p| p.exists())?;
        let e = tempfile::Builder::new().prefix(".crab-doctor").tempfile_in(there).err()?;
        Some(format!("{} ({})", w.display(), e.kind()))
    }).collect();
    let show = |v: Vec<String>| v.join(", ");
    if wanted.is_empty() {
        check("folders", Status::Fix, "this account has no folder for programs' data. Name three", Some("CRAB_LEXICA_DIR, CRAB_WEIGHTS_DIR and CRAB_GPU_DIR".into()))
    } else if blocked.is_empty() {
        check("folders", Status::Ok, format!("Crab can write to {}", show(wanted.iter().map(|w| w.display().to_string()).collect())), None)
    } else {
        check("folders", Status::Fix, format!("Crab cannot write to {}. Give yourself access, or name other folders in",
            show(blocked)), Some("CRAB_LEXICA_DIR, CRAB_WEIGHTS_DIR and CRAB_GPU_DIR".into()))
    }
}

/// Whether the places Crab fetches from answer, by one request for the headers
/// of a file it would fetch.
fn network() -> Check {
    if store::offline() {
        return check("network", Status::Note, "CRAB_OFFLINE is set, so Crab fetches nothing. To allow it, unset", Some("CRAB_OFFLINE".into()));
    }
    let lists = std::env::var("CRAB_LEXICON_URL").ok().filter(|u| !u.is_empty()).unwrap_or_else(|| store::SITE.into());
    let mut places = vec![("word lists", format!("{}/NWL23.kwg", lists.trim_end_matches('/')))];
    if let Ok(url) = weights::Store::from_env().and_then(|s| s.url("racknet")) {
        places.push(("networks", url));
    }
    if GPU_BUILD && installed().is_none() && let Some(p) = packages().first() {
        places.push(("GPU libraries", p.url.clone()));
    }
    let asked: Vec<_> = places.into_iter().map(|(what, url)| {
        let host = url.split('/').nth(2).unwrap_or(&url).to_string();
        (what, host, std::thread::spawn(move || answers(&url)))
    }).collect();
    let (mut fine, mut wrong) = (Vec::new(), Vec::new());
    for (what, host, answer) in asked {
        match answer.join().unwrap_or_else(|_| Err("the check broke off".into())) {
            Ok(()) => fine.push(host),
            Err(why) => wrong.push(format!("{host} ({what}: {why})")),
        }
    }
    if wrong.iter().any(|w| w.contains(NO_TOOL)) {
        check("network", Status::Fix, format!("{NO_TOOL}, so Crab fetches nothing"), Some(GET_CURL.into()))
    } else if wrong.is_empty() {
        check("network", Status::Ok, format!("{} answer", fine.join(", ")), None)
    } else {
        check("network", Status::Fix, format!("no answer from {}. What is on this computer already keeps working. Check the connection and the firewall, then", wrong.join(", ")), Some("crab doctor".into()))
    }
}

fn answers(url: &str) -> std::result::Result<(), String> {
    let agent = format!("crab/{VERSION}");
    let mut curl = Command::new("curl");
    curl.args(["-fsSIL", "--max-time", "10", "-A", &agent, url]);
    let mut wget = Command::new("wget");
    wget.args(["-q", "--spider", "--tries=1", "--timeout=10", "-U", &agent, url]);
    let mut python = Command::new("python3");
    python.args(["-c", "import sys, urllib.request as u; u.urlopen(u.Request(sys.argv[1], method='HEAD', headers={'User-Agent': sys.argv[2]}), timeout=10)", url, &agent]);
    for mut c in [curl, wget, python] {
        match c.stdin(Stdio::null()).stdout(Stdio::null()).stderr(Stdio::piped()).output() {
            Ok(o) if o.status.success() => return Ok(()),
            Ok(o) => return Err(first_line(&o.stderr)),
            Err(_) => {}
        }
    }
    Err(NO_TOOL.into())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A wheel on disk with one library in it, and its description.
    fn wheel(dir: &Path) -> (Package, Vec<u8>) {
        let body: Vec<u8> = (0..300_000u32).flat_map(|i| (i.wrapping_mul(2_654_435_761) >> 9).to_le_bytes()).collect();
        let mut packed = flate2::write::DeflateEncoder::new(Vec::new(), flate2::Compression::fast());
        packed.write_all(&body).unwrap();
        let packed = packed.finish().unwrap();
        let mut bytes = b"PK, and a local header".to_vec();
        let offset = bytes.len() as u64;
        bytes.extend(&packed);
        bytes.extend(b"the rest of the wheel");
        fs::write(dir.join("a.whl"), bytes).unwrap();
        let path = dir.join("a.whl").to_string_lossy().replace('\\', "/");
        let library = Library { name: "a.dll".into(), offset, packed: packed.len() as u64, bytes: body.len() as u64, sha256: format!("{:x}", Sha256::digest(&body)) };
        let text = || String::from("a");
        (Package { title: text(), package: text(), version: text(), licence: text(), licence_url: text(), wheel: "a.whl".into(),
            url: format!("file://{}{path}", if path.starts_with('/') { "" } else { "/" }), files: vec![library] }, body)
    }

    #[test]
    fn a_stopped_download_goes_on_and_a_damaged_one_starts_again() {
        let dir = tempfile::tempdir().unwrap();
        let (package, body) = wheel(dir.path());
        let into = dir.path().join("gpu");
        let packages = [package];
        let part = into.join(".a.dll.part");
        let f = &packages[0].files[0];
        let packed = fs::read(dir.path().join("a.whl")).unwrap()[f.offset as usize..][..f.packed as usize].to_vec();
        fs::create_dir_all(&into).unwrap();
        // Half of it came before; then all of it, with one byte wrong; then nothing.
        let mut damaged = packed.clone();
        damaged[packed.len() / 2] ^= 1;
        for before in [&packed[..packed.len() / 2], &damaged[..], &[]] {
            fs::write(&part, before).unwrap();
            fetch_all(&packages, &into, None).unwrap();
            assert_eq!(fs::read(into.join("a.dll")).unwrap(), body);
            assert!(!part.exists());
            fs::remove_file(into.join("a.dll")).unwrap();
        }
        // From a wheel that was fetched by hand.
        fetch_all(&packages, &into, Some(dir.path())).unwrap();
        assert_eq!(fs::read(into.join("a.dll")).unwrap(), body);
    }

    #[test]
    fn the_manifest_names_plain_files_in_https_wheels() {
        for packages in MANIFEST.platforms.values() {
            assert_eq!(packages.iter().map(|p| p.title.as_str()).collect::<Vec<_>>(), ["NVRTC", "cuBLAS", "cuDNN"]);
            for p in packages {
                assert!(p.url.starts_with("https://files.pythonhosted.org/") && p.url.ends_with(&p.wheel));
                assert!(p.files[0].name.starts_with("LICENSE-"));
                assert!(p.files.iter().all(|f| f.sha256.len() == 64 && !f.name.contains(['/', '\\'])));
            }
        }
    }
}
