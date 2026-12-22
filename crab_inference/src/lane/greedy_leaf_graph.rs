use super::*;
#[path = "greedy_leaf_half.rs"]
mod half;

enum Workspace {
    Original(frozen::Workspace),
    Half(half::HalfWorkspace),
}

/// Upload and download slots own independent external buffers. Their graph
/// executes on one compute stream, so consecutive slots reuse this workspace.
pub(super) struct FixedAxial {
    graph: OwnedGraph,
    packed: CudaSlice<u32>,
    pred: Buf,
    size: usize,
    _cells: CudaSlice<u32>,
    _ctx: Buf,
    _logits: Buf,
    _workspace: Workspace,
    _blas: CudaSlice<u8>,
}
/// The leaf graph, movable to the thread that next scores with it.
///
/// `CudaGraph` holds raw `CUgraph`/`CUgraphExec` pointers, so it is not `Send`.
/// Moving it to another thread is sound:
/// - The wrapper owns both handles exclusively. The graph is never cloned and
///   its handles never leave it.
/// - cudarc binds the stream's context to the calling thread before each
///   launch and upload. Its `Drop` does not. This wrapper's `Drop` binds the
///   context and only then destroys the exec and graph. If the bind fails, the
///   graph is leaked on purpose rather than destroyed unbound, and the first
///   such leak is reported on stderr (`frozen::destroy_bound`).
/// - The driver accepts those calls from any thread with the context current.
///
/// The CUDA graph objects are not internally synchronized, so the wrapper is
/// `Send` only and not `Sync`. Only `FixedAxial::enqueue`, through
/// `&mut self`, launches it, so one thread uses the handles at a time.
struct OwnedGraph {
    graph: std::mem::ManuallyDrop<CudaGraph>,
    ctx: Arc<CudaContext>,
}
// SAFETY: see above. The handles are owned and never shared, used through
// `&mut` only, and destroyed only with the context bound (else leaked).
unsafe impl Send for OwnedGraph {}

impl Drop for OwnedGraph {
    fn drop(&mut self) {
        frozen::destroy_bound(&mut self.graph, &self.ctx, "the greedy leaf graph");
    }
}

impl FixedAxial {
    pub(super) fn new(m: &Model, capacity: usize, half: bool) -> Res<Self> {
        let d = &m.dev;
        let (free, _) = d.stream.context().mem_get_info().map_err(err)?;
        // Several scratch arrays are FP32, including the two SwiGLU branches.
        // Large submissions tile the same graph within available device RAM.
        let per_row = 225 * (520 + (if half { 56 } else { 100 }) * m.width) + 32 * m.width + 4_096;
        let mut size = capacity;
        while size > 1 && size * per_row > free / 2 {
            size = size.div_ceil(2);
        }
        let mut blas = d.stream.alloc_zeros::<u8>(4 * 1024 * 1024).map_err(err)?;
        {
            let (ptr, _guard) = blas.device_ptr_mut(&d.stream);
            unsafe { cublasSetWorkspace_v2(*d.blas.handle(), ptr as _, 4 * 1024 * 1024) }
                .result()
                .map_err(err)?;
        }
        let packed = d.stream.alloc_zeros::<u32>(size * WORDS).map_err(err)?;
        let mut cells = d.stream.alloc_zeros::<u32>(size * 675).map_err(err)?;
        let mut ctx = d.zeros(size * 128)?;
        let mut logits = d.zeros(size * 48)?;
        let mut pred = d.zeros(size * OUT)?;
        let mut workspace = if half {
            Workspace::Half(half::HalfWorkspace::new(m, size)?)
        } else {
            Workspace::Original(frozen::Workspace::new(m, size)?)
        };
        let mut enqueue = || -> Res<()> {
            launch!(
                d,
                "leaf_unpack",
                threads(size * 675),
                &(size as i32),
                &packed,
                &mut cells,
                &mut ctx
            );
            match &mut workspace {
                Workspace::Original(w) => w.enqueue(m, &cells, &ctx, &mut logits)?,
                Workspace::Half(w) => w.enqueue(m, &cells, &ctx, &mut logits)?,
            };
            launch!(
                d,
                "leaf_decode",
                threads(size),
                &(size as i32),
                &packed,
                &logits,
                &mut pred
            );
            Ok(())
        };
        enqueue()?;
        m.synchronize()?;
        d.stream
            .begin_capture(sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL)
            .map_err(err)?;
        let recorded = enqueue();
        let captured = d.stream.end_capture(sys::CUgraphInstantiate_flags(0));
        recorded?;
        let graph = captured.map_err(err)?.ok_or("empty greedy leaf graph")?;
        frozen::verify_static_graph(graph.cu_graph())?;
        graph.upload().map_err(err)?;
        Ok(Self {
            graph: OwnedGraph { graph: std::mem::ManuallyDrop::new(graph), ctx: d.stream.context().clone() },
            packed,
            pred,
            size,
            _cells: cells,
            _ctx: ctx,
            _logits: logits,
            _workspace: workspace,
            _blas: blas,
        })
    }
    pub(super) fn tile(&self) -> usize {
        self.size
    }
    pub(super) fn enqueue(&mut self, d: &Device, s: &mut Slot, n: usize) -> Res<()> {
        for start in (0..n).step_by(self.size) {
            let count = (n - start).min(self.size);
            d.stream
                .memcpy_dtod(
                    &s.packed.slice(start * WORDS..(start + count) * WORDS),
                    &mut self.packed.slice_mut(..count * WORDS),
                )
                .map_err(err)?;
            self.graph.graph.launch().map_err(err)?;
            d.stream
                .memcpy_dtod(
                    &self.pred.slice(..count * OUT),
                    &mut s.pred.slice_mut(start * OUT..(start + count) * OUT),
                )
                .map_err(err)?;
        }
        Ok(())
    }
}
