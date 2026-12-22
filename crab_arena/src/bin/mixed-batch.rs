//! One worker owns a fixed residue class of paired-seed batches. Existing
//! manifests are the commit record; an unsealed batch needs operator recovery.
use anyhow::{Context, Result, ensure};
use serde_json::{Value, json};
use std::{fs, path::Path, process::Command, time::Instant};

fn check_policy(meta: &Value, policy: &str) -> Result<()> {
    ensure!(
        meta["config"]["policy"] == policy
            && (policy != "mixed-cap-match-v1" || meta["config"]["legs_per_seed"] == 1)
            && meta["config"]["policy_rng"] == "crab-public-fixed-v2",
        "mixed-batch needs a dedicated v2 corpus root"
    );
    Ok(())
}

fn train_count(root: &Path, policy: &str) -> Result<u64> {
    let mut total = 0;
    for entry in fs::read_dir(root)? {
        let entry = entry?;
        let path = entry.path().join("manifest.json");
        let source = entry.path().join("source.json");
        if source.is_file() {
            let metadata: Value = serde_json::from_reader(fs::File::open(source)?)?;
            check_policy(&metadata, policy)?;
        }
        if !path.is_file() {
            continue;
        }
        let m: Value = serde_json::from_reader(fs::File::open(path)?)?;
        check_policy(&m, policy)?;
        ensure!(m["schema"] == "CRABWRM2", "unexpected corpus schema");
        for s in m["shards"].as_array().context("shards")? {
            total += s["eligible"][0].as_u64().context("train full count")?;
        }
    }
    Ok(total)
}

#[cfg(windows)]
fn cpu_seconds(child: &std::process::Child) -> Result<f64> {
    use std::os::windows::io::AsRawHandle;
    use windows_sys::Win32::{Foundation::FILETIME, System::Threading::GetProcessTimes};
    let mut t = [FILETIME::default(); 4];
    if unsafe {
        GetProcessTimes(
            child.as_raw_handle(),
            &mut t[0],
            &mut t[1],
            &mut t[2],
            &mut t[3],
        )
    } == 0
    {
        return Err(std::io::Error::last_os_error().into());
    }
    Ok(t[2..]
        .iter()
        .map(|x| ((u64::from(x.dwHighDateTime) << 32) | u64::from(x.dwLowDateTime)) as f64 * 1e-7)
        .sum())
}

fn main() -> Result<()> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    let match_teacher = args.last().is_some_and(|s| s == "--match-expectation");
    let args = if match_teacher {
        &args[..args.len() - 1]
    } else {
        args.as_slice()
    };
    let [exe, root, kwg, klv, a, b, slot, slots, base, target] = args else {
        anyhow::bail!(
            "mixed-batch ARENA ROOT KWG KLV2 NET_A NET_B SLOT SLOTS FIRST_SEED TARGET_TRAIN"
        )
    };
    let root = Path::new(root);
    let (slot, slots, base, target) = (
        slot.parse::<u64>()?,
        slots.parse::<u64>()?,
        base.parse::<u64>()?,
        target.parse::<u64>()?,
    );
    ensure!(slot < slots && target > 0, "invalid slot or target");
    for i in 0.. {
        // Finish in-flight ranges, then honor the native distinct-state freezer.
        if match_teacher && root.join("train-parts.txt.ready").is_file() {
            break;
        }
        if train_count(
            root,
            if match_teacher {
                "mixed-cap-match-v1"
            } else {
                "mixed-cap-v2"
            },
        )? >= target
        {
            break;
        }
        let seed = base + 16 * (slot + slots * i);
        let dir = root.join(format!("seed-{seed}"));
        if dir.join("manifest.json").is_file() || dir.join("failed-0000.json").is_file() {
            continue;
        }
        ensure!(!dir.exists(), "unsealed batch {}", dir.display());
        let start = Instant::now();
        let mut child = Command::new(exe)
            .args(["warm-mixed", kwg, klv])
            .arg(&dir)
            .args([&seed.to_string(), "16", "1", a, b])
            .args(match_teacher.then_some("--match-expectation"))
            .spawn()?;
        if !child.wait()?.success() {
            if dir.join("failed-0000.json").is_file() {
                eprintln!("quarantined original seed range {seed}..{}", seed + 16);
                continue;
            }
            anyhow::bail!("generation failed at {seed}");
        }
        let mut stats = json!({"games":if match_teacher {16} else {32},"wall_seconds":start.elapsed().as_secs_f64()});
        #[cfg(windows)]
        {
            stats["cpu_seconds"] = cpu_seconds(&child)?.into();
        }
        let mut tmp = tempfile::NamedTempFile::new_in(&dir)?;
        serde_json::to_writer(&mut tmp, &stats)?;
        tmp.persist_noclobber(dir.join("timing.json"))?;
    }
    Ok(())
}
