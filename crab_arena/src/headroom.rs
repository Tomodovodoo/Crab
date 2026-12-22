use anyhow::{Context, Result, ensure};
use std::collections::BTreeMap;
use std::{env, fs, path::Path, process::Command};

/// A completed pair is the unit of measurement; actor 1 owns the long clock.
pub fn summary(path: &Path) -> Result<()> {
    let mut groups: BTreeMap<(String, u64), Vec<(f64, f64)>> = BTreeMap::new();
    for entry in fs::read_dir(path)? {
        let file = entry?.path();
        if file.extension().is_none_or(|ext| ext != "json") {
            continue;
        }
        let m: super::Match = serde_json::from_reader(fs::File::open(&file)?)?;
        let long = m.second_clock_ns.context("missing long clock")?;
        ensure!(
            m.clock_ns > 0
                && long % m.clock_ns == 0
                && m.players[0] == m.players[1]
                && m.games.len() == 2,
            "invalid probe pair {}",
            file.display()
        );
        let mut points = 0.0;
        let mut expired = 0.0;
        for (leg, g) in m.games.iter().enumerate() {
            ensure!(
                g.seats == [leg, 1 - leg],
                "seat order in {}",
                file.display()
            );
            let long_seat = 1 - leg;
            points += if let Some(actor) = g.expired_actor {
                expired += 1.0;
                f64::from(actor == 0)
            } else {
                match g.score[long_seat].cmp(&g.score[leg]) {
                    std::cmp::Ordering::Greater => 1.0,
                    std::cmp::Ordering::Equal => 0.5,
                    std::cmp::Ordering::Less => 0.0,
                }
            };
        }
        groups
            .entry((m.players[0].clone(), long / m.clock_ns))
            .or_default()
            .push((points / 2.0, expired));
    }
    for ((name, ratio), pairs) in groups {
        let n = pairs.len();
        let mean = pairs.iter().map(|p| p.0).sum::<f64>() / n as f64;
        let expired = pairs.iter().map(|p| p.1).sum::<f64>();
        println!(
            "{name} {ratio}x: {n} complete pairs, long-clock match points {:.1}%, time forfeits {expired}",
            mean * 100.0
        );
    }
    Ok(())
}

#[cfg(windows)]
pub fn pin_worker() -> Result<()> {
    use windows_sys::Win32::System::Threading::{GetCurrentProcess, SetProcessAffinityMask};
    if let Some(mask) = env::var_os("CRAB_ARENA_CPU_MASK") {
        let mask: usize = mask.to_str().context("invalid CPU mask")?.parse()?;
        ensure!(mask.count_ones() == 1, "expected one logical processor");
        if unsafe { SetProcessAffinityMask(GetCurrentProcess(), mask) } == 0 {
            return Err(std::io::Error::last_os_error().into());
        }
    }
    Ok(())
}

#[cfg(not(windows))]
pub fn pin_worker() -> Result<()> {
    Ok(())
}

#[cfg(windows)]
fn cores() -> Result<Vec<usize>> {
    use windows_sys::Win32::System::{
        SystemInformation::{
            GetLogicalProcessorInformation, RelationProcessorCore,
            SYSTEM_LOGICAL_PROCESSOR_INFORMATION,
        },
        Threading::{GetCurrentProcess, GetProcessAffinityMask},
    };
    let mut bytes = 0;
    let mut available = 0;
    let mut system = 0;
    unsafe {
        if GetProcessAffinityMask(GetCurrentProcess(), &mut available, &mut system) == 0 {
            return Err(std::io::Error::last_os_error().into());
        }
        GetLogicalProcessorInformation(std::ptr::null_mut(), &mut bytes);
    }
    ensure!(bytes > 0, "could not read processor topology");
    let mut entries = vec![
        SYSTEM_LOGICAL_PROCESSOR_INFORMATION::default();
        bytes as usize / size_of::<SYSTEM_LOGICAL_PROCESSOR_INFORMATION>()
    ];
    if unsafe { GetLogicalProcessorInformation(entries.as_mut_ptr(), &mut bytes) } == 0 {
        return Err(std::io::Error::last_os_error().into());
    }
    Ok(entries
        .into_iter()
        .filter(|e| e.Relationship == RelationProcessorCore)
        .map(|e| e.ProcessorMask & available)
        .filter(|&m| m != 0)
        .map(|m| 1usize << m.trailing_zeros())
        .collect())
}

#[cfg(not(windows))]
fn cores() -> Result<Vec<usize>> {
    anyhow::bail!("physical-core pinning for headroom is implemented on Windows")
}

#[cfg(feature = "searched-reply")]
pub(super) fn pin_workstation() -> Result<usize> {
    #[cfg(windows)]
    {
        use windows_sys::Win32::System::Threading::{GetCurrentProcess, SetProcessAffinityMask};
        let cores = cores()?;
        ensure!(cores.len() >= 12, "need twelve available physical cores");
        let mask = cores.into_iter().take(12).fold(0, |a, b| a | b);
        ensure!(
            unsafe { SetProcessAffinityMask(GetCurrentProcess(), mask) } != 0,
            "failed to pin twelve cores"
        );
        Ok(mask)
    }
    #[cfg(not(windows))]
    anyhow::bail!("workstation timing uses the pinned Windows host")
}

pub fn run(args: &[String]) -> Result<()> {
    ensure!(
        args.len() == 8,
        "headroom OUTPUT KWG BASE_MS PAIRS_PER_ARM FIRST_SEED MACONDO MAGPIE MAGPIE_DATA"
    );
    let output = Path::new(&args[0]);
    let base: u64 = args[2].parse()?;
    let pairs: usize = args[3].parse()?;
    let seed: u64 = args[4].parse()?;
    ensure!(
        pairs > 0 && base > 0 && base <= u64::MAX / 100_000_000,
        "invalid probe size or clock"
    );
    fs::create_dir_all(output)?;
    let exe = env::current_exe()?;
    let mut jobs = Vec::new();
    for k in 0..pairs {
        for ratio in [10u64, 100] {
            for (name, engine) in [("macondo", &args[5]), ("magpie", &args[6])] {
                jobs.push((
                    name,
                    engine,
                    ratio,
                    seed.checked_add(k as u64).context("seed overflow")?,
                ));
            }
        }
    }
    let masks = cores()?;
    ensure!(!masks.is_empty(), "no available physical cores");
    let workers = masks.len().min(jobs.len());
    println!(
        "{} pairs, {} physical cores, base {} ms/player, 10x and 100x",
        jobs.len(),
        workers,
        base
    );
    std::thread::scope(|scope| -> Result<()> {
        let mut tasks = Vec::new();
        for (worker, &mask) in masks[..workers].iter().enumerate() {
            let jobs = &jobs;
            let exe = &exe;
            tasks.push(scope.spawn(move || -> Result<()> {
                for &(name, engine, ratio, seed) in jobs.iter().skip(worker).step_by(workers) {
                    let stem = format!("{name}-{ratio}x-{seed}");
                    let record = output.join(format!("{stem}.json"));
                    ensure!(
                        !record.exists(),
                        "transcript already exists: {}",
                        record.display()
                    );
                    let log = fs::File::create_new(output.join(format!("{stem}.log")))?;
                    println!(
                        "start {stem} cpu={} clocks={base}/{}",
                        mask.trailing_zeros(),
                        base * ratio
                    );
                    let result = Command::new(exe)
                        .arg("run")
                        .arg(&record)
                        .arg(&args[1])
                        .arg(seed.to_string())
                        .arg(format!("{base}/{}", base * ratio))
                        .arg(name)
                        .arg(engine)
                        .arg(name)
                        .arg(engine)
                        .arg(&args[7])
                        .arg("phase")
                        .env("CRAB_ARENA_CPU_MASK", mask.to_string())
                        .stderr(log.try_clone()?)
                        .stdout(log)
                        .status()?;
                    ensure!(result.success(), "{stem} exited {result}; see its log");
                    println!("finished {stem}");
                }
                Ok(())
            }));
        }
        for task in tasks {
            task.join()
                .map_err(|_| anyhow::anyhow!("probe worker panicked"))??;
        }
        Ok(())
    })?;
    summary(output)
}
