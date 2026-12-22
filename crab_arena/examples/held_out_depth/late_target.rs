use super::*;

// Kernel and user time over all process threads, excluding GPU waits.
#[cfg(windows)]
pub(super) fn cpu_seconds() -> f64 {
    #[repr(C)]
    #[derive(Default, Copy, Clone)]
    struct FileTime {
        low: u32,
        high: u32,
    }
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn GetCurrentProcess() -> *mut std::ffi::c_void;
        fn GetProcessTimes(
            p: *mut std::ffi::c_void,
            created: *mut FileTime,
            ended: *mut FileTime,
            kernel: *mut FileTime,
            user: *mut FileTime,
        ) -> i32;
    }
    let mut t = [FileTime::default(); 4];
    let [a, b, c, d] = &mut t;
    assert_ne!(
        unsafe { GetProcessTimes(GetCurrentProcess(), a, b, c, d) },
        0
    );
    let ticks = |x: FileTime| (u64::from(x.high) << 32) | u64::from(x.low);
    (ticks(*c) + ticks(*d)) as f64 * 1e-7
}
#[cfg(unix)]
pub(super) fn cpu_seconds() -> f64 {
    unsafe extern "C" {
        fn clock() -> std::os::raw::c_long;
    }
    unsafe { clock() as f64 / 1e6 }
}

pub(super) fn price(
    k: &Kwg,
    l: &Klv,
    v: &View,
    arms: &[Candidate],
    known: Rack,
    seed: u64,
    ex: [u16; 2],
    pool: &rayon::ThreadPool,
    score: &impl Fn(&[LeafCriticInput]) -> std::result::Result<Vec<f32>, String>,
    evaluations: &std::cell::Cell<usize>,
    data: &mut serde_json::Value,
) -> Result<()> {
    let mut budget = 0;
    for (name, depth, greedy) in [
        ("s4", Horizon::FourFromBag(0), false),
        ("s6", Horizon::Six, false),
        ("g4", Horizon::FourFromBag(0), true),
        ("g6", Horizon::Six, true),
    ] {
        let run = |n: usize| -> Result<(usize, serde_json::Value)> {
            let before = evaluations.get();
            let start = cpu_seconds();
            let setting = if greedy {
                ReplySearch::default()
            } else {
                ReplySearch::new(4, "every")
                    .and_then(|s| s.with_later_k(Some(2)))
                    .map_err(anyhow::Error::msg)?
            };
            let ret = teacher::reply_worlds(
                k,
                l,
                v,
                arms,
                known,
                seed,
                n,
                depth,
                ex,
                setting,
                pool,
                Instant::now() + Duration::from_secs(1800),
                LeafCriticInput::from_leaf,
                score,
                |p| f64::from(*p),
            )
            .map_err(anyhow::Error::msg)?;
            let mut sums = [0.; 4];
            for (i, p) in ret.into_iter().enumerate() {
                sums[i % 4] += match p {
                    teacher::Return::Settled(s) => mp(s),
                    teacher::Return::Leaf {
                        input,
                        last_is_root,
                    } => {
                        if last_is_root {
                            f64::from(input)
                        } else {
                            1. - f64::from(input)
                        }
                    }
                };
            }
            let used = evaluations.get() - before;
            Ok((
                used,
                serde_json::json!({"values":sums.map(|x|x/n as f64),"worlds":n,"evaluations":used,"cpu":cpu_seconds()-start}),
            ))
        };
        let (charge, common) = run(64)?;
        data[format!("{name}_64")] = common.clone();
        if name == "s4" {
            budget = charge;
        }
        if charge == budget {
            data[format!("{name}_matched")] = common;
            continue;
        }
        // Fixed work includes only complete common worlds. Use the longest prefix
        // under the root's observed S4 cap. Search overhead is outside the arm.
        let mut low = if charge < budget { 64 } else { 0 };
        let mut low_charge = if low == 0 { 0 } else { charge };
        let mut best = if low > 0 { Some(common) } else { None };
        let mut high = if charge > budget {
            64
        } else {
            (budget * 64 / charge.max(1) + 2).clamp(65, 4096)
        };
        let mut high_charge = charge;
        if low > 0 {
            loop {
                let (used, r) = run(high)?;
                high_charge = used;
                if used > budget {
                    break;
                }
                low = high;
                low_charge = used;
                best = Some(r);
                if used == budget || high >= 4096 {
                    break;
                }
                high = (high * 2).min(4096);
            }
        }
        while low + 1 < high {
            let estimate = low + (high - low) * (budget - low_charge) / (high_charge - low_charge);
            let mid = estimate.clamp(low + 1, high - 1);
            let (used, r) = run(mid)?;
            if used <= budget {
                low = mid;
                low_charge = used;
                best = Some(r);
                if used == budget {
                    break;
                }
            } else {
                high = mid;
                high_charge = used;
            }
        }
        data[format!("{name}_matched")] =
            best.ok_or_else(|| anyhow::anyhow!("no common world fits"))?;
    }
    Ok(())
}
