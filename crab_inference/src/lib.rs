//! GPU reply scoring for Crab search: packed afterboard replies from
//! `crab_core::movegen` across up to 64 rack worlds, scored on one CUDA device.
//! Kernels are compiled at startup with NVRTC. The NVRTC library
//! (nvrtc64_120_0.dll on Windows) must be on the library search path.
#[cfg(any(feature = "lane", feature = "spatial"))]
mod event_wait;
pub mod device_check;
pub mod fixture;
pub mod gpu;
pub mod model;
pub mod net2;
pub mod policy;

#[cfg(feature = "lane")]
pub mod afterboard;
#[cfg(feature = "lane")]
pub mod lane;

#[cfg(feature = "searched-reply")]
pub mod searched_reply;
#[cfg(feature = "spatial")]
pub mod spatial;
#[cfg(feature = "joint-cutoff")]
pub mod joint_cutoff;
