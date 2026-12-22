//! Publish a new training lineage from an authenticated EMA and its lifetime
//! exposure ledger. A crash during the copy leaves the parent usable.
use super::*;

pub(crate) fn from_ema(parent: &Path, ema: &str, first_seed: u64, out: &Path) -> Result<()> {
    ensure!(ema.len() == 64 && ema.bytes().all(|c| c.is_ascii_hexdigit()));
    let lock = fs::OpenOptions::new()
        .read(true)
        .write(true)
        .open(parent.join("writer.lock"))?;
    lock.try_lock().context("parent trainer is active")?;
    let current = fs::read(parent.join("current.json"))?;
    let state: State = serde_json::from_slice(&current)?;
    ensure!(state.transaction > 0 && state.updates > 0 && state.dense_first_seed.is_none());
    ensure!(state.files.get("actor.bin").is_some_and(|sha| sha == ema));
    let receipt = format!("transaction-{:06}.json", state.transaction);
    let receipt_bytes = fs::read(parent.join(&receipt))?;
    let completed: serde_json::Value = serde_json::from_slice(&receipt_bytes)?;
    ensure!(completed["updates"] == state.updates && completed["files"] == json!(state.files));
    let catalog = state.catalog_sha256.as_deref().context("parent catalog")?;
    ensure!(catalog.len() == 64 && catalog.bytes().all(|c| c.is_ascii_hexdigit()));
    let record = json!({"source":fs::canonicalize(parent)?, "receipt_sha256":format!("{:x}",Sha256::digest(&receipt_bytes)),
        "ema":ema,"first_dense_seed":first_seed,"optimizer_origin":state.updates,
        "prior_exposures":state.files.get("exposures.bin").context("parent exposure ledger")?});
    if out.exists() {
        let saved: serde_json::Value = serde_json::from_slice(&fs::read(out.join("parent.json"))?)?;
        ensure!(saved == record, "destination is a different lineage");
        return Ok(());
    }
    let directory = out
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    fs::create_dir_all(directory)?;
    let tmp = tempfile::tempdir_in(directory)?;
    let slot = format!("slot-{}", state.transaction % 2);
    let copy = |relative: &Path, expected: &str| -> Result<()> {
        let destination = tmp.path().join(relative);
        fs::create_dir_all(destination.parent().context("destination parent")?)?;
        fs::copy(parent.join(relative), &destination)?;
        ensure!(
            factual::digest(&destination)? == expected,
            "parent hash differs for {relative:?}"
        );
        Ok(())
    };
    let names = [
        "actor.bin",
        "train.bin",
        "moments.bin",
        "exposures.bin",
        "targets.bin",
    ];
    ensure!(state.files.len() == names.len());
    for name in names {
        copy(
            &Path::new(&slot).join(name),
            state.files.get(name).context("missing parent file")?,
        )?;
    }
    copy(&Path::new("actors").join(format!("{ema}.bin")), ema)?;
    copy(
        &Path::new("catalogs").join(format!("{catalog}.json")),
        catalog,
    )?;
    fs::write(tmp.path().join(receipt), receipt_bytes)?;
    fs::write(
        tmp.path().join("parent.json"),
        serde_json::to_vec_pretty(&record)?,
    )?;
    fs::write(tmp.path().join("current.json"), current)?;
    fs::rename(tmp.path(), out)?;
    Ok(())
}
