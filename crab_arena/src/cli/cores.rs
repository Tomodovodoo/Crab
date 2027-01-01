//! How many threads search when nobody says.

/// One a core where two logical processors share each core: the second thread
/// of a core adds little, and it leaves room for everything else that runs.
/// Without such sharing, all cores but one. At most 64: nobody has
/// measured more, and `--threads` takes it.
pub(super) fn default_threads() -> usize {
    // What this process may use, which can be less than the machine has.
    let usable = std::thread::available_parallelism().map_or(4, |n| n.get());
    threads(usable, cores())
}

/// For `usable` logical processors on a machine with so many (cores, logical
/// processors). Where the machine does not say, every core counts as two.
fn threads(usable: usize, machine: Option<(usize, usize)>) -> usize {
    let threads = match machine {
        Some((cores, logical)) if 0 < cores && cores < logical => usable * cores / logical,
        Some((cores, logical)) if 0 < cores && cores == logical => usable - 1,
        _ => usable / 2,
    };
    threads.clamp(1, 64)
}

#[cfg(windows)]
fn cores() -> Option<(usize, usize)> {
    use windows_sys::Win32::System::SystemInformation::{
        GetLogicalProcessorInformation, RelationProcessorCore, SYSTEM_LOGICAL_PROCESSOR_INFORMATION,
    };
    let size = size_of::<SYSTEM_LOGICAL_PROCESSOR_INFORMATION>();
    let mut bytes = 0;
    // SAFETY: the first call only asks for the size, and the second gets a
    // buffer of that many bytes.
    let rows = unsafe {
        GetLogicalProcessorInformation(std::ptr::null_mut(), &mut bytes);
        let mut rows = vec![SYSTEM_LOGICAL_PROCESSOR_INFORMATION::default(); (bytes as usize).div_ceil(size)];
        if rows.is_empty() || GetLogicalProcessorInformation(rows.as_mut_ptr(), &mut bytes) == 0 {
            return None;
        }
        rows.truncate(bytes as usize / size);
        rows
    };
    let cores = rows.iter().filter(|r| r.Relationship == RelationProcessorCore);
    Some(cores.fold((0, 0), |(n, logical), r| (n + 1, logical + r.ProcessorMask.count_ones() as usize)))
}

#[cfg(target_os = "linux")]
fn cores() -> Option<(usize, usize)> {
    let mut cores = std::collections::HashSet::new();
    let mut logical = 0;
    for entry in std::fs::read_dir("/sys/devices/system/cpu").ok()?.flatten() {
        // The logical processors of its core, such as "0,12". Only processors
        // that are on have it.
        if let Ok(siblings) = std::fs::read_to_string(entry.path().join("topology/thread_siblings_list")) {
            cores.insert(siblings);
            logical += 1;
        }
    }
    Some((cores.len(), logical))
}

/// No Apple processor shares a core between two logical ones.
#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
fn cores() -> Option<(usize, usize)> {
    let logical = std::thread::available_parallelism().ok()?.get();
    Some((logical, logical))
}

#[cfg(not(any(windows, target_os = "linux", all(target_os = "macos", target_arch = "aarch64"))))]
fn cores() -> Option<(usize, usize)> {
    None
}

#[test]
fn one_thread_a_core() {
    // Two logical processors a core, then a process that may use only some.
    assert_eq!(threads(24, Some((12, 24))), 12);
    assert_eq!(threads(4, Some((12, 24))), 2);
    // Eight cores of two and eight of one.
    assert_eq!(threads(24, Some((16, 24))), 16);
    // Nothing shared: one core stays free.
    assert_eq!(threads(8, Some((8, 8))), 7);
    assert_eq!(threads(1, Some((1, 1))), 1);
    // Unknown, nonsense, and very many.
    assert_eq!(threads(8, None), 4);
    assert_eq!(threads(8, Some((0, 0))), 4);
    assert_eq!(threads(128, Some((64, 128))), 64);
    assert_eq!(threads(256, Some((128, 256))), 64);
    if let Some((cores, logical)) = cores() {
        assert!(0 < cores && cores <= logical, "{cores} cores, {logical} logical processors");
        println!("{cores} cores, {logical} logical processors: {} threads", default_threads());
    }
}
