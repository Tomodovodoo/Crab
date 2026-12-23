//! Finding a lexicon's files, fetching them when this computer has none, and
//! `crab fetch` and `crab lexica`. Crab's own folder and the fetching itself
//! are `crab_arena::lexica`.
use super::{Data, Engine};
use anyhow::{Result, anyhow, bail, ensure};
use crab_arena::{lexica as store, weights};
use crab_core::{klv::Klv, movegen::Kwg};
use std::path::{Path, PathBuf};

/// Where Crab keeps the lists it fetched, imported or made.
const OWN: &str = "Crab's own folder";
const EXPLICIT: &str = "--data";
const PAIR: &str = "CRAB_KWG and CRAB_KLV";

fn home() -> Option<PathBuf> {
    std::env::var_os("USERPROFILE")
        .filter(|v| !v.is_empty())
        .or_else(|| std::env::var_os("HOME").filter(|v| !v.is_empty()))
        .map(PathBuf::from)
}

/// The user's configuration folder, as each system keeps it (matches Go's
/// `os.UserConfigDir` that Macondo uses).
pub(crate) fn config_dir() -> Option<PathBuf> {
    if cfg!(windows) {
        std::env::var_os("APPDATA").filter(|v| !v.is_empty()).map(PathBuf::from)
    } else if cfg!(target_os = "macos") {
        home().map(|h| h.join("Library/Application Support"))
    } else {
        std::env::var_os("XDG_CONFIG_HOME")
            .filter(|v| !v.is_empty())
            .map(PathBuf::from)
            .or_else(|| home().map(|h| h.join(".config")))
    }
}

/// Macondo 1.0's default installed data folder.
pub(crate) fn macondo_data_dir() -> Option<PathBuf> {
    if cfg!(windows) {
        std::env::var_os("LOCALAPPDATA").filter(|v| !v.is_empty()).map(|l| PathBuf::from(l).join("Macondo").join("data"))
    } else if cfg!(target_os = "macos") {
        home().map(|h| h.join("Library/Application Support/Macondo/data"))
    } else {
        std::env::var_os("XDG_DATA_HOME")
            .filter(|v| !v.is_empty())
            .map(PathBuf::from)
            .or_else(|| home().map(|h| h.join(".local/share")))
            .map(|d| d.join("macondo").join("data"))
    }
}

/// Where crab's own config file lives: `<config>/crab/config.toml`, a line
/// `data = "DIR"` (or several DIRs separated by `;`).
pub fn config_file() -> Option<PathBuf> {
    config_dir().map(|d| d.join("crab").join("config.toml"))
}

fn config_value(path: &Path, keys: &[&str]) -> Option<String> {
    let text = std::fs::read_to_string(path).ok()?;
    text.lines().find_map(|line| {
        let (k, v) = line.split_once(['=', ':'])?;
        keys.contains(&k.trim()).then(|| v.trim().trim_matches('"').trim_matches('\'').to_string())
    })
}

fn split_dirs(s: &str) -> Vec<PathBuf> {
    s.split(';').map(str::trim).filter(|d| !d.is_empty()).map(PathBuf::from).collect()
}

/// Every folder crab may read word lists from, in order of preference.
pub fn data_roots(explicit: Option<&str>) -> Vec<(PathBuf, &'static str)> {
    let mut roots = Vec::new();
    if let Some(d) = explicit {
        roots.extend(split_dirs(d).into_iter().map(|p| (p, EXPLICIT)));
    }
    if let Ok(d) = std::env::var("CRAB_DATA") {
        roots.extend(split_dirs(&d).into_iter().map(|p| (p, "CRAB_DATA")));
    }
    if let Some(f) = config_file()
        && let Some(d) = config_value(&f, &["data", "data-path", "data_path"])
    {
        roots.extend(split_dirs(&d).into_iter().map(|p| (p, "config file")));
    }
    if let Ok(exe) = std::env::current_exe()
        && let Some(dir) = exe.parent()
    {
        roots.push((dir.join("data"), "beside crab"));
    }
    roots.push((PathBuf::from("data"), "./data"));
    if let Ok(d) = store::dir() {
        roots.push((d, OWN));
    }
    // Macondo 1.0: its config's data-path, else its installer's data folder.
    if let Some(cfg) = config_dir()
        && let Some(d) = config_value(&cfg.join("macondo").join("config.yaml"), &["data-path"])
    {
        roots.push((PathBuf::from(d), "Macondo config"));
    }
    if let Some(d) = macondo_data_dir() {
        roots.push((d, "Macondo data"));
    }
    // MAGPIE: %LOCALAPPDATA%\MAGPIE\data on Windows, ~/.magpie/data
    // elsewhere.
    if cfg!(windows) {
        if let Some(local) = std::env::var_os("LOCALAPPDATA") {
            roots.push((PathBuf::from(local).join("MAGPIE").join("data"), "MAGPIE data"));
        }
    } else if let Some(h) = home() {
        roots.push((h.join(".magpie").join("data"), "MAGPIE data"));
    }
    // MAGPIE keeps data/ beside its binary; Macondo's shell, beside its own.
    if let Some(path) = std::env::var_os("PATH") {
        for dir in std::env::split_paths(&path) {
            for exe in ["magpie", "magpie.exe", "macondo", "macondo.exe"] {
                if dir.join(exe).is_file() {
                    roots.push((dir.join("data"), "beside magpie or macondo on PATH"));
                    if let Some(up) = dir.parent() {
                        roots.push((up.join("data"), "beside magpie or macondo on PATH"));
                    }
                }
            }
        }
    }
    roots
}

/// A folder the user did not name: a damaged list in it is passed over.
fn found_by_itself(source: &str) -> bool {
    !matches!(source, EXPLICIT | PAIR | "CRAB_DATA" | "config file")
}

/// Where a lexicon's files are.
#[derive(Debug, Clone)]
pub struct Located {
    pub kwg: PathBuf,
    /// `None`: a word list without leave values yet.
    pub klv: Option<PathBuf>,
    pub root: PathBuf,
    /// What named the folder (`--data`, `Crab's own folder`, ...).
    pub source: &'static str,
}

impl Located {
    fn place(&self) -> String {
        if self.source == PAIR { PAIR.into() } else { format!("{} ({})", self.root.display(), self.source) }
    }
}

/// `lexicon`'s files under one root. Crab's own folder holds them side by
/// side, the others as Macondo's and MAGPIE's data folders do.
fn under(root: &Path, source: &'static str, lexicon: &str) -> Option<Located> {
    let first = |names: &[String]| names.iter().map(|f| root.join(f)).find(|p| p.is_file());
    if source == OWN {
        if let Some(f) = store::find(lexicon) {
            let root = f.kwg.parent().unwrap_or(root).to_path_buf();
            return Some(Located { kwg: f.kwg, klv: Some(f.klv), root, source });
        }
        return Some(Located { kwg: first(&[format!("{lexicon}.kwg")])?, klv: None, root: root.into(), source });
    }
    let kwg = first(&[format!("lexica/gaddag/{lexicon}.kwg"), format!("lexica/{lexicon}.kwg")])?;
    let klv = first(&[format!("lexica/{lexicon}.klv2"), format!("lexica/gaddag/{lexicon}.klv2"), format!("strategy/{lexicon}/leaves.klv2")]);
    Some(Located { kwg, klv, root: root.into(), source })
}

/// Every place that has `lexicon`, in the order Crab takes them: `--data`;
/// then files named directly, a pair both named for this lexicon; then the
/// other folders.
fn places(explicit: Option<&str>, lexicon: &str) -> Vec<Located> {
    let roots = data_roots(explicit);
    let named = |v: &str| std::env::var_os(v).map(PathBuf::from).filter(|p| p.file_stem().is_some_and(|s| s.to_string_lossy().eq_ignore_ascii_case(lexicon)));
    let pair = named("CRAB_KWG").zip(named("CRAB_KLV")).map(|(kwg, klv)| Located { kwg, klv: Some(klv), root: PathBuf::new(), source: PAIR });
    let of = |first: bool| roots.iter().filter(move |(_, s)| (*s == EXPLICIT) == first).filter_map(|(r, s)| under(r, s, lexicon));
    of(true).chain(pair).chain(of(false)).collect()
}

/// Where Crab would read `lexicon` from now, without fetching or reading it:
/// the first place with both files, else the first with the word graph.
pub fn locate(explicit: Option<&str>, lexicon: &str) -> Option<Located> {
    let mut all = places(explicit, &lexicon.to_ascii_uppercase());
    let at = all.iter().position(|l| l.klv.is_some()).unwrap_or(0);
    (!all.is_empty()).then(|| all.swap_remove(at))
}

/// Every lexicon on this computer, with where Crab would read it from.
pub fn installed(explicit: Option<&str>) -> Vec<(String, Located)> {
    let mut names = std::collections::BTreeSet::new();
    for (root, source) in data_roots(explicit) {
        let folders = if source == OWN { vec![root] } else { vec![root.join("lexica/gaddag"), root.join("lexica")] };
        for f in folders.iter().filter_map(|d| std::fs::read_dir(d).ok()).flatten().flatten().map(|e| e.path()) {
            if f.extension().is_some_and(|x| x == "kwg")
                && let Some(name) = f.file_stem().and_then(|s| s.to_str())
                && check_name(&name.to_ascii_uppercase()).is_ok()
            {
                names.insert(name.to_ascii_uppercase());
            }
        }
    }
    names.extend(store::PUBLISHED.iter().map(|p| p.name.to_string()));
    names.into_iter().filter_map(|n| locate(explicit, &n).map(|l| (n, l))).collect()
}

fn check_name(lexicon: &str) -> Result<()> {
    ensure!(!lexicon.is_empty() && lexicon.chars().all(|c| c.is_ascii_alphanumeric() || c == '_' || c == '-'), "bad-option lexicon {lexicon}");
    Ok(())
}

impl Data {
    /// Load `lexicon` (`NWL23`, `CSW24`, ...) from the first place that has
    /// it, fetching a published one that this computer does not have.
    pub fn find(explicit: Option<&str>, lexicon: &str) -> Result<Self> {
        Self::look(explicit, lexicon, true)
    }

    /// `find` without the network.
    pub fn local(explicit: Option<&str>, lexicon: &str) -> Result<Self> {
        Self::look(explicit, lexicon, false)
    }

    fn look(explicit: Option<&str>, lexicon: &str, fetch: bool) -> Result<Self> {
        let lexicon = lexicon.to_ascii_uppercase();
        check_name(&lexicon)?;
        let places = places(explicit, &lexicon);
        for at in places.iter().filter(|l| l.klv.is_some()) {
            match Self::read(&lexicon, at) {
                Ok(data) => {
                    if at.source == OWN && store::published(&lexicon).is_some() {
                        for (path, sha) in [(&at.kwg, data.kwg.sha256()), (&data.klv_path, data.klv.sha256())] {
                            if !store::vouched(path, &hex(&sha)) {
                                store::say(&format!("note: {} is not the published file. `crab fetch --again {lexicon}` replaces it", path.display()));
                            }
                        }
                    }
                    return Ok(data);
                }
                // A folder the user named is the one they want: say so and
                // stop. Any other is passed over, and a list of Crab's own is
                // fetched anew.
                Err(e) if found_by_itself(at.source) => store::say(&format!("passing over a damaged file: {e:#}")),
                Err(e) => return Err(e),
            }
        }
        if store::fetchable(&lexicon) {
            let files = if fetch { store::fetch(&lexicon) } else { Err(anyhow!("it is not on this computer; `crab fetch {lexicon}` brings it here")) };
            let files = files.map_err(|e| anyhow!("data-not-found {lexicon}: {e:#}. `crab import FILE` takes a word list of your own"))?;
            let root = files.kwg.parent().map(Path::to_path_buf).unwrap_or_default();
            return Self::read(&lexicon, &Located { kwg: files.kwg, klv: Some(files.klv), root, source: OWN });
        }
        // A word list without leave values, such as one just imported.
        if let Some(at) = places.first() {
            let data = Self::read(&lexicon, at)?;
            store::say(&format!("{lexicon} has no leave values of its own yet, so Crab uses general ones. `crab leaves {lexicon}` makes them and it plays better"));
            return Ok(data);
        }
        let known: Vec<_> = store::PUBLISHED.iter().map(|p| p.name).collect();
        bail!(
            "data-not-found {lexicon}: there is no word list of that name on this computer, and none that Crab can fetch. It can fetch {}. \
             `crab import FILE --name {lexicon}` makes one from your own list of words, and `crab lexica` shows what is here",
            known.join(", ")
        )
    }

    fn read(lexicon: &str, at: &Located) -> Result<Self> {
        let read = |p: &Path| std::fs::read(p).map_err(|e| anyhow!("x-crab-data-read-failed {}: {e}", p.display()));
        let kwg = Kwg::from_bytes(&read(&at.kwg)?).map_err(|e| anyhow!("x-crab-data-invalid {}: {e}", at.kwg.display()))?;
        let (klv, klv_path) = match &at.klv {
            Some(p) => (Klv::from_bytes(&read(p)?).map_err(|e| anyhow!("x-crab-data-invalid {}: {e}", p.display()))?, p.clone()),
            None => (crab_core::leaves::fallback(), crate::crab::GENERAL_LEAVES.into()),
        };
        // The word map (most of a load's time) is built afterwards on its own
        // thread (`build_words`), so the reader stays free to take `stop`.
        Ok(Self { lexicon: lexicon.into(), kwg, klv, klv_path, dir: at.place() })
    }
}

fn hex(sha: &[u8]) -> String {
    sha.iter().map(|b| format!("{b:02x}")).collect()
}

impl Engine {
    /// Load `lexicon` again from the disk: its files have changed.
    pub fn reload(&mut self, lexicon: &str) -> Result<()> {
        self.library.remove(&lexicon.to_ascii_uppercase());
        self.use_lexicon(lexicon)
    }
}

/// The console's `fetch` and `lexica`; `None` for any other word.
pub fn console(e: &mut Engine, words: &[&str], out: &super::Sink) -> Option<Result<()>> {
    let args: Vec<String> = words.iter().skip(1).map(|w| w.to_string()).collect();
    let text = match words.first().copied()? {
        "fetch" => fetch_command(&args).inspect(|_| {
            // A list fetched anew is read anew.
            for n in &args {
                e.library.remove(&n.to_ascii_uppercase());
            }
        }),
        "lexica" => list_command(e.data_dir.as_deref()),
        _ => return None,
    };
    Some(text.map(|t| super::emit(out, &t)))
}

/// Name, one line and page of each command here, for `help`.
pub const HELP: &[(&str, &str, &str)] = &[
    (
        "fetch",
        "bring a word list to this computer: fetch CSW24",
        "fetch [--again] [NAME...]\n\nBrings NWL23, or the lists you name, to this computer: NWL23, NWL20, NWL18, CSW24, CSW21, CSW19 or ECWL. \
Crab does this by itself when you first use one, so you need it only to prepare for a trip without a network. Each file is fetched once from woogles.io, \
checked, and kept. --again fetches it anew. crab-net, crab-net-2 and racknet are the network files of the engine.",
    ),
    (
        "lexica",
        "the word lists on this computer, and those you can fetch",
        "lexica\n\nShows each word list on this computer with its folder, the lists that can be fetched with their size and owner, and the folder where Crab keeps its own.",
    ),
];

/// `crab fetch [--again] [NAME...]`: word lists, and by their names the
/// network files (`crab-net`, `racknet`, `crab-net-2`). What it did, a line each.
pub fn fetch_command(args: &[String]) -> Result<String> {
    let again = args.iter().any(|a| a == "--again");
    let mut names: Vec<String> = args.iter().filter(|a| *a != "--again").cloned().collect();
    if names.is_empty() {
        names.push(store::DEFAULT.into());
    }
    let manifest = weights::Manifest::parse(weights::MANIFEST)?;
    let networks = manifest.names();
    for n in &mut names {
        ensure!(!n.starts_with('-'), "usage unknown flag {n}: crab fetch [--again] [NAME...]");
        if !networks.contains(&n.to_ascii_lowercase().as_str()) {
            n.make_ascii_uppercase();
            let known: Vec<_> = store::PUBLISHED.iter().map(|p| p.name).collect();
            ensure!(store::fetchable(n), "usage Crab cannot fetch {n}. It can fetch {}, and the network files {}", known.join(", "), networks.join(", "));
        }
    }
    let mut done = Vec::new();
    for n in &names {
        if store::fetchable(n) {
            let f = store::fetch_now(n, again).map_err(|e| anyhow!("data-not-found {n}: {e:#}"))?;
            done.push(format!("{n}: {} and {}", f.kwg.display(), f.klv.display()));
        } else {
            let n = n.to_ascii_lowercase();
            let path = weights::resolve(&n).map_err(|e| anyhow!(weights::Unavailable(format!("{e:#}"))))?;
            done.push(format!("{n}: {}", path.display()));
        }
    }
    Ok(done.join("\n"))
}

/// `crab lexica`: the word lists here and where each is, and those that can
/// be fetched.
pub fn list_command(explicit: Option<&str>) -> Result<String> {
    let here = installed(explicit);
    let mut s = String::from(if here.is_empty() { "No word list on this computer yet.\n" } else { "On this computer:\n" });
    for (name, at) in &here {
        let note = match (name.as_str(), &at.klv) {
            (store::DEFAULT, _) => ", used unless you name another",
            (_, None) => ", without leave values of its own yet",
            _ => "",
        };
        s += &format!("  {name:<8} {}{note}\n", at.place());
    }
    let more: Vec<_> = store::PUBLISHED.iter().filter(|p| !here.iter().any(|(n, _)| n == p.name)).collect();
    if !more.is_empty() {
        s += &format!("Fetched from {} when you first use them, or now with `crab fetch NAME`:\n", store::SITE);
        for p in more {
            s += &format!("  {:<8} {:>4.1} MB, belongs to {}\n", p.name, (p.kwg.0 + p.klv.0) as f64 / 1e6, store::owner(p.name));
        }
    }
    s += "Your own list: `crab import FILE`\n";
    if let Ok(d) = store::dir() {
        s += &format!("Crab keeps its lists in {} (CRAB_LEXICA_DIR moves it)", d.display());
    }
    Ok(s)
}
