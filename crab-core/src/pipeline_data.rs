//! Where the training and evaluation pipeline finds its cache and the NWL23
//! word graph and leaves. `tools/pipeline_config.py` resolves the same way.
//!
//! Cache: `$CRAB_CACHE`, else `$XDG_CACHE_HOME/crab` (not on Windows), else
//! `~/.cache/crab`.
//!
//! NWL23 files, first match wins:
//! 1. `$CRAB_KWG` and `$CRAB_KLV`, both set;
//! 2. `$CRAB_DATA`, a data folder;
//! 3. `kwg`/`klv` or `data` in `<cache>/pipeline.toml`, a machine-local file;
//! 4. Macondo 1.0's and MAGPIE's default data folders, as the CLI finds them;
//! 5. `<cache>/NWL23`;
//! 6. Crab's own folder of word lists, where `crab fetch NWL23` puts them:
//!    the two files side by side.
//!
//! A data folder holds `lexica/gaddag/NWL23.kwg` and `lexica/NWL23.klv2`
//! (Macondo's and MAGPIE-DATA's layout). `lexica/gaddag/NWL23.klv2` is a
//! different leave table and is never used.

use std::ffi::OsString;
use std::path::{Path, PathBuf};

/// One configuration source: an environment lookup, injectable for tests.
pub struct Sources<'a> {
    pub var: &'a dyn Fn(&str) -> Option<OsString>,
}

impl Sources<'_> {
    fn path(&self, key: &str) -> Option<PathBuf> {
        (self.var)(key).filter(|v| !v.is_empty()).map(PathBuf::from)
    }

    fn home(&self) -> Option<PathBuf> {
        if cfg!(windows) { self.path("USERPROFILE").or_else(|| self.path("HOME")) } else { self.path("HOME") }
    }

    pub fn cache(&self) -> Option<PathBuf> {
        if let Some(c) = self.path("CRAB_CACHE") {
            return Some(c);
        }
        if !cfg!(windows)
            && let Some(x) = self.path("XDG_CACHE_HOME")
        {
            return Some(x.join("crab"));
        }
        self.home().map(|h| h.join(".cache").join("crab"))
    }

    fn defaults(&self) -> Vec<(PathBuf, &'static str)> {
        let mut out = Vec::new();
        if cfg!(windows) {
            if let Some(l) = self.path("LOCALAPPDATA") {
                out.push((l.join("Macondo").join("data"), "Macondo data"));
                out.push((l.join("MAGPIE").join("data"), "MAGPIE data"));
            }
        } else if let Some(h) = self.home() {
            let macondo = if cfg!(target_os = "macos") {
                h.join("Library/Application Support/Macondo/data")
            } else {
                self.path("XDG_DATA_HOME").unwrap_or_else(|| h.join(".local/share")).join("macondo").join("data")
            };
            out.push((macondo, "Macondo data"));
            out.push((h.join(".magpie").join("data"), "MAGPIE data"));
        }
        out
    }

    /// Crab's own folder of word lists (`crab_arena::lexica::dir`).
    fn lexica(&self) -> Option<PathBuf> {
        if let Some(d) = self.path("CRAB_LEXICA_DIR") {
            return Some(d);
        }
        let data = if cfg!(windows) {
            self.path("LOCALAPPDATA")
        } else if cfg!(target_os = "macos") {
            self.home().map(|h| h.join("Library/Application Support"))
        } else {
            self.path("XDG_DATA_HOME").or_else(|| self.home().map(|h| h.join(".local/share")))
        };
        data.map(|d| d.join("crab").join("lexica"))
    }

    /// The NWL23 word graph and leaves, and which source named them.
    pub fn nwl23(&self) -> Result<(PathBuf, PathBuf, String), String> {
        if let (Some(k), Some(l)) = (self.path("CRAB_KWG"), self.path("CRAB_KLV")) {
            return Ok((k, l, "CRAB_KWG and CRAB_KLV".into()));
        }
        if let Some(d) = self.path("CRAB_DATA") {
            return folder(&d).ok_or_else(|| format!("CRAB_DATA={} has no {KWG} and {KLV}", d.display()))
                .map(|(k, l)| (k, l, "CRAB_DATA".into()));
        }
        let cache = self.cache();
        if let Some(file) = cache.as_ref().map(|c| c.join("pipeline.toml"))
            && let Ok(text) = std::fs::read_to_string(&file)
        {
            let (kwg, klv, data) = (setting(&text, "kwg"), setting(&text, "klv"), setting(&text, "data"));
            if let (Some(k), Some(l)) = (kwg, klv) {
                return Ok((k.into(), l.into(), file.display().to_string()));
            }
            if let Some(d) = data {
                return folder(Path::new(&d)).ok_or_else(|| format!("data = {d} in {} has no {KWG} and {KLV}", file.display()))
                    .map(|(k, l)| (k, l, file.display().to_string()));
            }
        }
        let mut looked = Vec::new();
        for (dir, what) in self.defaults().into_iter().chain(cache.map(|c| (c.join("NWL23"), "cache"))) {
            if let Some((k, l)) = folder(&dir) {
                return Ok((k, l, what.into()));
            }
            looked.push(dir.display().to_string());
        }
        if let Some(dir) = self.lexica() {
            let (k, l) = (dir.join("NWL23.kwg"), dir.join("NWL23.klv2"));
            if k.is_file() && l.is_file() {
                return Ok((k, l, "Crab's own folder".into()));
            }
            looked.push(dir.display().to_string());
        }
        Err(format!(
            "no NWL23 files: run `crab fetch NWL23`, or set CRAB_DATA to a data folder (or CRAB_KWG and CRAB_KLV); looked in {}",
            looked.join(", ")
        ))
    }
}

const KWG: &str = "lexica/gaddag/NWL23.kwg";
const KLV: &str = "lexica/NWL23.klv2";

fn folder(dir: &Path) -> Option<(PathBuf, PathBuf)> {
    let (k, l) = (dir.join(KWG), dir.join(KLV));
    (k.is_file() && l.is_file()).then_some((k, l))
}

/// `key = "value"` (or unquoted) from a pipeline.toml; `#` starts a comment.
fn setting(text: &str, key: &str) -> Option<String> {
    text.lines().find_map(|line| {
        let line = line.split('#').next()?.trim();
        let (k, v) = line.split_once('=')?;
        (k.trim() == key).then(|| v.trim().trim_matches('"').to_string()).filter(|v| !v.is_empty())
    })
}

fn env_var(key: &str) -> Option<OsString> {
    std::env::var_os(key)
}

/// The process environment's sources.
pub fn from_env() -> Sources<'static> {
    Sources { var: &env_var }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;

    fn tmp(name: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!("crab-pipeline-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        d
    }

    fn data(dir: &Path) -> PathBuf {
        std::fs::create_dir_all(dir.join("lexica/gaddag")).unwrap();
        std::fs::write(dir.join(KWG), b"k").unwrap();
        std::fs::write(dir.join(KLV), b"l").unwrap();
        dir.to_path_buf()
    }

    fn resolve(vars: &[(&str, &Path)]) -> Result<(PathBuf, PathBuf, String), String> {
        let map: HashMap<String, OsString> = vars.iter().map(|(k, v)| (k.to_string(), v.as_os_str().to_owned())).collect();
        let get = move |k: &str| map.get(k).cloned();
        Sources { var: &get }.nwl23()
    }

    #[test]
    fn order_env_then_pipeline_file_then_defaults_then_cache() {
        let root = tmp("order");
        let cache = root.join("cache");
        let home = root.join("home");
        std::fs::create_dir_all(&home).unwrap();
        // Nothing anywhere: an error naming where it looked.
        let e = resolve(&[("CRAB_CACHE", &cache), ("HOME", &home), ("USERPROFILE", &home), ("LOCALAPPDATA", &home)]).unwrap_err();
        assert!(e.contains("CRAB_DATA"), "{e}");
        // The cache's NWL23 folder.
        data(&cache.join("NWL23"));
        let (_, l, why) = resolve(&[("CRAB_CACHE", &cache), ("HOME", &home), ("USERPROFILE", &home), ("LOCALAPPDATA", &home)]).unwrap();
        assert_eq!((l, why.as_str()), (cache.join("NWL23").join(KLV), "cache"));
        // pipeline.toml beats the cache folder; separate files keep their exact paths.
        let elsewhere = data(&root.join("engines"));
        std::fs::write(cache.join("pipeline.toml"), format!(
            "# this machine\nkwg = \"{}\"\nklv = \"{}\"\n",
            cache.join("NWL23").join(KWG).display().to_string().replace('\\', "/"),
            elsewhere.join(KLV).display().to_string().replace('\\', "/"))).unwrap();
        let (k, l, _) = resolve(&[("CRAB_CACHE", &cache), ("HOME", &home), ("USERPROFILE", &home), ("LOCALAPPDATA", &home)]).unwrap();
        assert_eq!(k.display().to_string().replace('\\', "/"), cache.join("NWL23").join(KWG).display().to_string().replace('\\', "/"));
        assert_eq!(l.display().to_string().replace('\\', "/"), elsewhere.join(KLV).display().to_string().replace('\\', "/"));
        // CRAB_DATA beats the file; a CRAB_DATA without the files is an error, not a fallback.
        let other = data(&root.join("other"));
        assert_eq!(resolve(&[("CRAB_CACHE", &cache), ("CRAB_DATA", &other)]).unwrap().1, other.join(KLV));
        assert!(resolve(&[("CRAB_CACHE", &cache), ("CRAB_DATA", &root.join("empty"))]).is_err());
        // CRAB_KWG and CRAB_KLV beat everything.
        let (k, _, why) = resolve(&[("CRAB_KWG", Path::new("a.kwg")), ("CRAB_KLV", Path::new("b.klv2")), ("CRAB_DATA", &other)]).unwrap();
        assert_eq!((k, why.as_str()), (PathBuf::from("a.kwg"), "CRAB_KWG and CRAB_KLV"));
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn a_macondo_install_is_found_before_the_cache() {
        let root = tmp("macondo");
        let (cache, home) = (root.join("cache"), root.join("home"));
        data(&cache.join("NWL23"));
        let macondo = if cfg!(windows) { home.join("Macondo/data") }
            else if cfg!(target_os = "macos") { home.join("Library/Application Support/Macondo/data") }
            else { home.join(".local/share/macondo/data") };
        data(&macondo);
        let (_, l, why) = resolve(&[("CRAB_CACHE", &cache), ("HOME", &home), ("LOCALAPPDATA", &home)]).unwrap();
        assert_eq!((l, why.as_str()), (macondo.join(KLV), "Macondo data"));
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn the_gaddag_leave_table_is_not_used() {
        let root = tmp("gaddag");
        let d = root.join("data");
        std::fs::create_dir_all(d.join("lexica/gaddag")).unwrap();
        std::fs::write(d.join(KWG), b"k").unwrap();
        std::fs::write(d.join("lexica/gaddag/NWL23.klv2"), b"other").unwrap();
        assert!(folder(&d).is_none());
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn settings_parse() {
        let t = "# c\nkwg = \"C:/x/NWL23.kwg\"  # trailing\nklv=/y/NWL23.klv2\ndata = \n";
        assert_eq!(setting(t, "kwg").as_deref(), Some("C:/x/NWL23.kwg"));
        assert_eq!(setting(t, "klv").as_deref(), Some("/y/NWL23.klv2"));
        assert_eq!(setting(t, "data"), None);
    }
}
