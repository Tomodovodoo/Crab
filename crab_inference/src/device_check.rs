//! Whether this machine can run the neural players at all, decided without
//! touching anything that panics. cudarc loads its libraries lazily and panics
//! when one is missing, so the libraries are looked for first.

/// `Err` names what is missing: the CUDA driver, a CUDA device, or a runtime
/// library the neural search loads (NVRTC, cuBLAS, cuDNN).
pub fn neural_device() -> Result<(), String> {
    // SAFETY: each probe only tries to open a shared library by name.
    if !unsafe { cudarc::driver::sys::is_culib_present() } {
        return Err("no NVIDIA driver (nvcuda) was found".into());
    }
    // The bindings target CUDA 12.6; an older driver lacks entry points they
    // load on first use, which would panic mid-game.
    let mut version = 0;
    // SAFETY: the driver library is present and cuDriverGetVersion needs no init.
    unsafe { cudarc::driver::sys::cuDriverGetVersion(&mut version) };
    if version < 12060 {
        return Err(format!("the NVIDIA driver supports CUDA {}.{}, and 12.6 is needed", version / 1000, version % 1000 / 10));
    }
    let count = match cudarc::driver::CudaContext::device_count() {
        Ok(n) => n,
        Err(e) if e.0 == cudarc::driver::sys::CUresult::CUDA_ERROR_NO_DEVICE => 0,
        Err(e) => return Err(format!("the CUDA driver did not start ({e:?})")),
    };
    if count < 1 {
        return Err("no CUDA device is visible".into());
    }
    if !unsafe { cudarc::nvrtc::sys::is_culib_present() } {
        return Err("the NVRTC runtime library (nvrtc64_120_0) was not found".into());
    }
    #[cfg(feature = "searched-reply")]
    if !unsafe { cudarc::cublas::sys::is_culib_present() } {
        return Err("the cuBLAS library (cublas64_12) was not found".into());
    }
    #[cfg(feature = "spatial")]
    if !unsafe { cudarc::cudnn::sys::is_culib_present() } {
        return Err("the cuDNN 9 library was not found".into());
    }
    Ok(())
}
