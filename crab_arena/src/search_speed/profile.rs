//! These hooks exist only in the diagnostic build. No allocation, locks,
//! formatting or fallible indexing in the global allocator hooks.
use crab_core::search_profile::{Session, allocating};
use std::{
    alloc::{GlobalAlloc, Layout, System},
    fs::{File, OpenOptions},
    io::Write,
};

#[global_allocator]
static ALLOC: Timed = Timed;

struct Timed;

// SAFETY: pass the caller's pointer and layout to System unchanged and return
// its exact result. The observer never dereferences or retains the pointer.
unsafe impl GlobalAlloc for Timed {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        allocating(layout.size(), 0, || unsafe { System.alloc(layout) })
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        allocating(layout.size(), 0, || unsafe { System.alloc_zeroed(layout) })
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, size: usize) -> *mut u8 {
        allocating(size, layout.size(), || unsafe {
            System.realloc(ptr, layout, size)
        })
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        allocating(0, layout.size(), || unsafe { System.dealloc(ptr, layout) })
    }
}

/// Optional diagnostic on the clocked entry point. Profiling and writing the
/// report both cost clock time. Never use this build for strength comparisons.
pub(crate) struct Live {
    session: Option<Session>,
    log: File,
    bag: usize,
    seed: u64,
}

impl Live {
    pub(crate) fn start(workers: &rayon::ThreadPool, bag: usize, seed: u64) -> Option<Self> {
        let path = std::env::var_os("CRAB_HYBRID_PROFILE")?;
        let log = OpenOptions::new()
            .create(true)
            .append(true)
            .open(path)
            .expect("profile log");
        Some(Self {
            session: Some(Session::try_start(workers, false)?),
            log,
            bag,
            seed,
        })
    }
}

impl Drop for Live {
    fn drop(&mut self) {
        let report = self.session.take().unwrap().finish();
        let row = serde_json::json!({"bag":self.bag, "seed":self.seed, "profile": report});
        if let Err(e) = writeln!(self.log, "{row}") {
            eprintln!("hybrid profile write failed: {e}");
        }
    }
}
