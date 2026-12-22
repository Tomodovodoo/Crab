//! Seed domains that stay out of the source tree.
//!
//! Confirmation and sealed seed domains must not be published: a deal that
//! anyone can regenerate can leak into training and stops being held out.
//! They are read at run time from a JSON object of name to integer, at
//! `$CRAB_SEED_DOMAINS` or else `<cache>/private/seed-domains.json`, where
//! `<cache>` is the Crab cache folder (`$CRAB_CACHE`, or `~/.cache/crab`).
//! A missing file or name is an error naming the file; nothing falls back to a
//! built-in value.
//!
//! Every new confirmation or sealed panel gets a random 64-bit domain, stored
//! only in this file; never derive one from a public domain or its numbering.
use anyhow::{Context, Result};
use std::path::PathBuf;

pub const ENV: &str = "CRAB_SEED_DOMAINS";

/// The private seed-domain file, whether or not it exists.
pub fn path() -> Option<PathBuf> {
    std::env::var_os(ENV)
        .filter(|v| !v.is_empty())
        .map(PathBuf::from)
        .or_else(|| crab_core::pipeline_data::from_env().cache().map(|c| c.join("private").join("seed-domains.json")))
}

/// The private seed domain registered under `name`.
pub fn get(name: &str) -> Result<u64> {
    let path = path().with_context(|| format!("no cache folder for the private seed domains; set {ENV}"))?;
    let text = std::fs::read_to_string(&path)
        .with_context(|| format!("private seed domain {name:?} needs {}", path.display()))?;
    let map: serde_json::Value = serde_json::from_str(&text).with_context(|| format!("parse {}", path.display()))?;
    map.get(name)
        .and_then(serde_json::Value::as_u64)
        .with_context(|| format!("{} has no integer {name:?}", path.display()))
}
