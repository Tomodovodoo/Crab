//! Stream-ordered workspace. A tape owns its buffers until backward consumes it.
//! Reusing a slice preserves cudarc's read/write events for cross-stream copies.
use super::{Res, err};
use cudarc::driver::*;
use std::cell::RefCell;
use std::{
    collections::HashMap,
    ops::{Deref, DerefMut},
    sync::{Arc, Mutex},
};

struct Cached<T> {
    slice: CudaSlice<T>,
    generation: u64,
}

struct Free<T> {
    sizes: HashMap<usize, Vec<Cached<T>>>,
    generation: u64,
    bytes: usize,
    allocations: usize,
    evicted: usize,
    fixed_shapes: bool,
    live_bytes: usize,
    peak_bytes: usize,
}

pub(super) struct Pool<T> {
    stream: Arc<CudaStream>,
    staging: RefCell<[Option<Pinned<T>>; 2]>,
    free: Arc<Mutex<Free<T>>>,
}

impl<T: DeviceRepr> Pool<T> {
    pub fn new(stream: &Arc<CudaStream>) -> Self {
        Self {
            stream: stream.clone(),
            staging: RefCell::new([None, None]),
            free: Arc::new(Mutex::new(Free {
                sizes: HashMap::new(),
                generation: 0,
                bytes: 0,
                allocations: 0,
                evicted: 0,
                fixed_shapes: false,
                live_bytes: 0,
                peak_bytes: 0,
            })),
        }
    }

    pub fn begin_batch(&self) {
        let mut free = self.free.lock().unwrap();
        free.generation = free.generation.wrapping_add(1);
    }

    pub fn allocations(&self) -> usize {
        self.free.lock().unwrap().allocations
    }

    pub fn retain_fixed_shapes(&self) {
        self.free.lock().unwrap().fixed_shapes = true;
    }

    pub fn allocation_stats(&self) -> [usize; 2] {
        let free = self.free.lock().unwrap();
        [free.allocations, free.evicted]
    }

    pub fn take(&self, len: usize) -> Res<Buffer<T>> {
        let mut free = self.free.lock().unwrap();
        let data = match free.sizes.get_mut(&len).and_then(Vec::pop) {
            Some(cached) => {
                free.bytes -= cached.slice.num_bytes();
                cached.slice
            }
            None => {
                // Reclaim previously warmed shapes before growing a new one.
                // Two working sets allow consecutive layers of different shapes
                // to retain their buffers even when their lifetimes do not overlap.
                let bytes = len
                    .checked_mul(size_of::<T>())
                    .ok_or("workspace size overflow")?;
                let needed = free.live_bytes + bytes;
                let budget = (2 * free.peak_bytes.max(needed)).max(64 << 20);
                if !free.fixed_shapes && needed + free.bytes > budget {
                    // Evict old shapes, preserving everything this execution or
                    // its preceding warm-up used. Clearing a whole pool here
                    // could evict early-layer buffers midway through warm-up.
                    let generation = free.generation;
                    let mut retained = 0;
                    let mut evicted = 0;
                    free.sizes.retain(|_, buffers| {
                        let old = buffers.len();
                        buffers.retain(|b| generation.wrapping_sub(b.generation) <= 1);
                        evicted += old - buffers.len();
                        retained += buffers.iter().map(|b| b.slice.num_bytes()).sum::<usize>();
                        !buffers.is_empty()
                    });
                    free.bytes = retained;
                    free.evicted += evicted;
                }
                // All callers initialize the active range before its first read.
                let allocate = || unsafe { self.stream.alloc(len) };
                let mut data = match allocate() {
                    Err(DriverError(sys::CUresult::CUDA_ERROR_OUT_OF_MEMORY)) if free.bytes > 0 => {
                        free.evicted += free.sizes.values().map(Vec::len).sum::<usize>();
                        free.sizes.clear();
                        free.bytes = 0;
                        allocate()
                    }
                    result => result,
                }
                .map_err(err)?;
                // Publish stream-ordered allocation before a transfer stream uses it.
                drop(data.device_ptr_mut(&self.stream));
                free.allocations += 1;
                data
            }
        };
        free.live_bytes += data.num_bytes();
        free.peak_bytes = free.live_bytes.max(free.peak_bytes);
        Ok(Buffer {
            data: Some(data),
            free: self.free.clone(),
        })
    }

    pub fn upload(&self, source: &[T]) -> Res<Buffer<T>>
    where
        T: ValidAsZeroBits + Copy,
    {
        self.pack(&self.stream, source.len(), |dst| {
            dst.copy_from_slice(source)
        })
    }

    pub fn pack(
        &self,
        stream: &Arc<CudaStream>,
        len: usize,
        fill: impl FnOnce(&mut [T]),
    ) -> Res<Buffer<T>>
    where
        T: ValidAsZeroBits,
    {
        let mut dst = self.take(len)?;
        if len != 0 {
            let mut staging = self.staging.borrow_mut();
            staging.swap(0, 1);
            let host = &mut staging[0];
            if host.as_ref().is_none_or(|h| h.storage.len() < len) {
                *host = Some(Pinned::new(
                    stream,
                    len.next_power_of_two(),
                    sys::CU_MEMHOSTALLOC_WRITECOMBINED,
                )?);
            }
            let host = host.as_mut().unwrap();
            host.len = len;
            fill(host.writable()?);
            host.upload(stream, &mut dst)?;
        }
        Ok(dst)
    }
}

pub(super) struct Buffer<T> {
    data: Option<CudaSlice<T>>,
    free: Arc<Mutex<Free<T>>>,
}

impl<T> Buffer<T> {
    pub fn into_raw(mut self) -> CudaSlice<T> {
        let data = self.data.take().unwrap();
        self.free.lock().unwrap().live_bytes -= data.num_bytes();
        data
    }
}

impl<T> Drop for Buffer<T> {
    fn drop(&mut self) {
        if let Some(data) = self.data.take() {
            let mut free = self.free.lock().unwrap();
            free.live_bytes -= data.num_bytes();
            free.bytes += data.num_bytes();
            let generation = free.generation;
            free.sizes.entry(data.len()).or_default().push(Cached {
                slice: data,
                generation,
            });
        }
    }
}

impl<T> Deref for Buffer<T> {
    type Target = CudaSlice<T>;
    fn deref(&self) -> &Self::Target {
        self.data.as_ref().unwrap()
    }
}

impl<T> DerefMut for Buffer<T> {
    fn deref_mut(&mut self) -> &mut Self::Target {
        self.data.as_mut().unwrap()
    }
}

// Forward kernel argument tracking to the original slice, including its events.
unsafe impl<'a, 'b: 'a, T> PushKernelArg<&'b Buffer<T>> for LaunchArgs<'a> {
    fn arg(&mut self, value: &'b Buffer<T>) -> &mut Self {
        self.arg(&**value)
    }
}
unsafe impl<'a, 'b: 'a, T> PushKernelArg<&'b mut Buffer<T>> for LaunchArgs<'a> {
    fn arg(&mut self, value: &'b mut Buffer<T>) -> &mut Self {
        self.arg(&mut **value)
    }
}

// cudarc 0.19 copies the destination length for D2H. Keep both transfer
// directions limited to the initialized prefix, including the last short chunk.
pub(super) struct Pinned<T> {
    storage: PinnedHostSlice<T>,
    ready: Arc<CudaEvent>,
    len: usize,
}

impl<T: DeviceRepr + ValidAsZeroBits> Pinned<T> {
    pub fn new(stream: &CudaStream, capacity: usize, flags: u32) -> Res<Self> {
        let mut storage = unsafe {
            stream
                .context()
                .alloc_pinned_with_flags::<T>(capacity, flags)
        }
        .map_err(err)?;
        unsafe { storage.as_mut_ptr().map_err(err)?.write_bytes(0, capacity) };
        let ready = stream
            .context()
            .new_event(Some(sys::CUevent_flags::CU_EVENT_BLOCKING_SYNC))
            .map_err(err)?;
        Ok(Self {
            storage,
            ready: Arc::new(ready),
            len: capacity,
        })
    }

    pub fn completion(&self) -> &Arc<CudaEvent> { &self.ready }

    pub fn capacity(&self) -> usize {
        self.storage.len()
    }

    pub fn read(&self) -> Res<&[T]> {
        self.ready.synchronize().map_err(err)?;
        Ok(&self.storage.as_slice().map_err(err)?[..self.len])
    }

    fn writable(&mut self) -> Res<&mut [T]> {
        self.ready.synchronize().map_err(err)?;
        Ok(&mut self.storage.as_mut_slice().map_err(err)?[..self.len])
    }

    // An explicit event also works with only the default stream. cudarc's
    // automatic event recording on host slices is conditional on multistream mode.
    fn finish_copy(&self, stream: &CudaStream) -> Res<()> {
        if let Err(error) = self.ready.record(stream) {
            stream.synchronize().map_err(err)?;
            return Err(err(error));
        }
        Ok(())
    }

    fn upload(&self, stream: &Arc<CudaStream>, dst: &mut CudaSlice<T>) -> Res<()> {
        assert_eq!(dst.len(), self.len);
        let (ptr, _written) = dst.device_ptr_mut(stream);
        let src = &self.storage.as_slice().map_err(err)?[..self.len];
        unsafe { result::memcpy_htod_async(ptr, src, stream.cu_stream()) }.map_err(err)?;
        self.finish_copy(stream)
    }

    pub fn download(&mut self, stream: &Arc<CudaStream>, src: &CudaSlice<T>) -> Res<()> {
        self.len = src.len();
        let (ptr, _read) = src.device_ptr(stream);
        let dst = self.writable()?;
        unsafe { result::memcpy_dtoh_async(dst, ptr, stream.cu_stream()) }.map_err(err)?;
        self.finish_copy(stream)
    }
}

impl<T> Drop for Pinned<T> {
    fn drop(&mut self) {
        // A failed batch may leave a host upload or download outstanding.
        let _ = self.ready.synchronize();
    }
}
