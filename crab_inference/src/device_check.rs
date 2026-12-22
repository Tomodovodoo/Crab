//! Whether this machine can run the neural players at all, decided without
//! touching anything that panics. cudarc loads its libraries lazily and panics
//! when one is missing, so the libraries are looked for first.
//!
//! cudarc opens NVRTC, cuBLAS and cuDNN by bare name, and each of them opens or
//! links others: cuBLAS links cuBLASLt, NVRTC opens its builtins, and cuDNN opens
//! its parts as a convolution needs them. [`use_folder`] puts Crab's own folder
//! ahead of the system's for all of these.

use std::path::Path;

/// How to get what [`neural_device`] misses.
const GET_LIBRARIES: &str = "`crab setup gpu` fetches it";
const GET_DRIVER: &str = "NVIDIA has it at https://www.nvidia.com/drivers";

/// `Err` names what is missing: the CUDA driver, a CUDA device, or a runtime
/// library the neural search loads (NVRTC, cuBLAS, cuDNN).
pub fn neural_device() -> Result<(), String> {
    driver()?;
    if let Some((_, what)) = missing_libraries().first() {
        return Err(format!("{what} was not found ({GET_LIBRARIES})"));
    }
    Ok(())
}

/// The driver and a card that the GPU engine can run on.
pub fn driver() -> Result<(), String> {
    // SAFETY: the probe only tries to open a shared library by name.
    if !unsafe { cudarc::driver::sys::is_culib_present() } {
        return Err("no NVIDIA driver (nvcuda) was found".into());
    }
    // The bindings target CUDA 12.6; an older driver lacks entry points they
    // load on first use, which would panic mid-game.
    let version = cuda_version();
    if version < 12060 {
        return Err(format!("the NVIDIA driver supports CUDA {}.{}, and 12.6 is needed (driver 560 or newer; {GET_DRIVER})", version / 1000, version % 1000 / 10));
    }
    let count = match cudarc::driver::CudaContext::device_count() {
        Ok(n) => n,
        Err(e) if e.0 == cudarc::driver::sys::CUresult::CUDA_ERROR_NO_DEVICE => 0,
        Err(e) => return Err(format!("the CUDA driver did not start ({e:?})")),
    };
    if count < 1 {
        return Err("no CUDA device is visible".into());
    }
    Ok(())
}

/// The newest CUDA the driver supports, as 1000 * major + 10 * minor. The
/// driver library must be there.
fn cuda_version() -> i32 {
    let mut version = 0;
    // SAFETY: cuDriverGetVersion needs no initialization.
    unsafe { cudarc::driver::sys::cuDriverGetVersion(&mut version) };
    version
}

/// The libraries this build loads that no search finds: short name, and the
/// words [`neural_device`] uses.
pub fn missing_libraries() -> Vec<(&'static str, &'static str)> {
    #[allow(unused_mut)]
    let mut found = vec![(
        "NVRTC",
        "the NVRTC runtime library (nvrtc64_120_0)",
        // SAFETY: each probe only tries to open a shared library by name.
        unsafe { cudarc::nvrtc::sys::is_culib_present() },
    )];
    #[cfg(feature = "searched-reply")]
    found.push(("cuBLAS", "the cuBLAS library (cublas64_12)", unsafe { cudarc::cublas::sys::is_culib_present() }));
    #[cfg(feature = "spatial")]
    found.push(("cuDNN", "the cuDNN 9 library", unsafe { cudarc::cudnn::sys::is_culib_present() }));
    found.into_iter().filter(|f| !f.2).map(|f| (f.0, f.1)).collect()
}

/// Look for libraries in `dir` before the system's folders, for the libraries
/// Crab opens and for those they open in turn. Call it before the first probe.
///
/// Windows: the folder takes the place of the current directory in the search,
/// right after the program's own folder and before PATH.
///
/// Linux: the loader reads LD_LIBRARY_PATH once, when a program starts, so
/// nothing done here can help. The program must be started again with the
/// variable set, before it reads any input.
#[cfg(windows)]
pub fn use_folder(dir: &Path) -> Result<(), String> {
    use std::os::windows::ffi::OsStrExt;
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn SetDllDirectoryW(path: *const u16) -> i32;
    }
    let wide: Vec<u16> = dir.as_os_str().encode_wide().chain([0]).collect();
    // SAFETY: a NUL-terminated string that outlives the call.
    if unsafe { SetDllDirectoryW(wide.as_ptr()) } == 0 {
        return Err(format!("{} could not be added to the library search: {}", dir.display(), std::io::Error::last_os_error()));
    }
    Ok(())
}
#[cfg(not(windows))]
pub fn use_folder(dir: &Path) -> Result<(), String> {
    let first = std::env::var_os("LD_LIBRARY_PATH").and_then(|v| std::env::split_paths(&v).next());
    if first.as_deref() == Some(dir) {
        Ok(())
    } else {
        Err(format!("Crab must be started again to use the libraries in {}", dir.display()))
    }
}

/// Compile a kernel, multiply and convolve on the card, and check both
/// results: every library, and every part they open in turn, is there and
/// works. Says which card ran it.
#[cfg(feature = "spatial")]
pub fn self_test() -> Result<String, String> {
    neural_device()?;
    let context = cudarc::driver::CudaContext::new(0).map_err(|e| format!("{e:?}"))?;
    let name = context.name().map_err(|e| format!("{e:?}"))?;
    crate::spatial::self_test()?;
    let v = cuda_version();
    Ok(format!("{name}, CUDA {}.{} driver", v / 1000, v % 1000 / 10))
}

/// The folders this process has loaded NVRTC, cuBLAS and cuDNN from.
#[cfg(feature = "spatial")]
pub fn loaded_from() -> Vec<String> {
    let mut folders = Vec::new();
    for file in loaded_files() {
        if let Some(folder) = Path::new(&file).parent().map(|f| f.display().to_string())
            && !folders.contains(&folder)
        {
            folders.push(folder);
        }
    }
    folders
}
#[cfg(all(feature = "spatial", windows))]
fn loaded_files() -> Vec<String> {
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn GetModuleHandleW(name: *const u16) -> *mut std::ffi::c_void;
        fn GetModuleFileNameW(module: *mut std::ffi::c_void, path: *mut u16, size: u32) -> u32;
    }
    ["nvrtc64_120_0.dll", "cublas64_12.dll", "cudnn64_9.dll"].iter().filter_map(|name| {
        let name: Vec<u16> = name.encode_utf16().chain([0]).collect();
        let mut path = [0u16; 1024];
        // SAFETY: a NUL-terminated name, and a buffer with its length.
        let length = unsafe {
            let module = GetModuleHandleW(name.as_ptr());
            if module.is_null() { 0 } else { GetModuleFileNameW(module, path.as_mut_ptr(), path.len() as u32) }
        };
        (length > 0).then(|| String::from_utf16_lossy(&path[..length as usize]))
    }).collect()
}
#[cfg(all(feature = "spatial", not(windows)))]
fn loaded_files() -> Vec<String> {
    let maps = std::fs::read_to_string("/proc/self/maps").unwrap_or_default();
    let ours = |f: &str| ["libnvrtc.so", "libcublas.so", "libcudnn.so"].iter().any(|n| f.contains(n));
    maps.lines().filter_map(|l| l.find('/').map(|at| l[at..].to_string())).filter(|f| ours(f)).collect()
}
