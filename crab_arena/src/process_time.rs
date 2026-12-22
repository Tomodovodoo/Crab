//! Arena accounting for kernel and user time summed over all process threads.
use anyhow::Result;
#[cfg(windows)]
pub fn cpu_ns(process: Option<&std::process::Child>) -> Result<u64> {
    use std::os::windows::io::AsRawHandle;
    use windows_sys::Win32::{
        Foundation::FILETIME,
        System::Threading::{GetCurrentProcess, GetProcessTimes},
    };
    let handle = match process {
        Some(child) => child.as_raw_handle(),
        None => unsafe { GetCurrentProcess() },
    };
    let mut creation = FILETIME::default();
    let mut exit = FILETIME::default();
    let mut kernel = FILETIME::default();
    let mut user = FILETIME::default();
    if unsafe { GetProcessTimes(handle, &mut creation, &mut exit, &mut kernel, &mut user) } == 0 {
        return Err(std::io::Error::last_os_error().into());
    }
    let ticks = |t: FILETIME| (u64::from(t.dwHighDateTime) << 32) | u64::from(t.dwLowDateTime);
    Ok(100 * (ticks(kernel) + ticks(user)))
}

#[cfg(not(windows))]
pub fn cpu_ns(_: Option<&std::process::Child>) -> Result<u64> {
    anyhow::bail!("CRAB_ARENA_CPU_TIMES requires Windows")
}

/// Kernel and user time of the calling thread.
#[cfg(windows)]
pub fn thread_cpu_ns() -> Result<u64> {
    use windows_sys::Win32::{
        Foundation::FILETIME,
        System::Threading::{GetCurrentThread, GetThreadTimes},
    };
    let mut creation = FILETIME::default();
    let mut exit = FILETIME::default();
    let mut kernel = FILETIME::default();
    let mut user = FILETIME::default();
    if unsafe { GetThreadTimes(GetCurrentThread(), &mut creation, &mut exit, &mut kernel, &mut user) } == 0 {
        return Err(std::io::Error::last_os_error().into());
    }
    let ticks = |t: FILETIME| (u64::from(t.dwHighDateTime) << 32) | u64::from(t.dwLowDateTime);
    Ok(100 * (ticks(kernel) + ticks(user)))
}

#[cfg(not(windows))]
pub fn thread_cpu_ns() -> Result<u64> {
    anyhow::bail!("thread CPU time requires Windows")
}
