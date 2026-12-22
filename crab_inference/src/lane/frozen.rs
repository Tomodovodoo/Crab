use super::*;
use std::sync::Mutex;
#[path = "workspace.rs"]
mod workspace;
pub(super) use workspace::{HotspotReadout, Workspace};

/// Immutable actor weights. Each graph owns its tensors and pinned staging
/// addresses for the entire lifetime of the actor.
pub struct Frozen {
    pipeline: Mutex<Option<Pipeline>>,
    model: Model,
}
struct Pipeline {
    small: Vec<Wave>,
    double: Vec<[Wave; 2]>,
    upload: Arc<CudaStream>,
    download: Arc<CudaStream>,
    _blas_workspace: CudaSlice<u8>,
}
struct Wave {
    /// Destroyed in `Drop` only with its context bound (`destroy_bound`).
    graph: std::mem::ManuallyDrop<CudaGraph>,
    _workspace: Workspace,
    input: PinnedHostSlice<u32>,
    context: PinnedHostSlice<f32>,
    output: PinnedHostSlice<f32>,
    cells: CudaSlice<u32>,
    ctx: Buf,
    y: Buf,
    uploaded: CudaEvent,
    computed: CudaEvent,
    ready: CudaEvent,
    capacity: usize,
    /// Bound in `Drop`: cudarc destroys a `CudaGraph` without binding its
    /// context, and a wave may drop on another thread than it was built on.
    gpu: Arc<CudaContext>,
}
// SAFETY: the graph's handles are owned by this wave and never shared. The
// mutex in Frozen serializes all host access to each of them. cudarc binds the
// context before each launch and upload. `Drop` destroys the graph only after
// binding the context, and leaks it if the bind fails (`destroy_bound`).
unsafe impl Send for Wave {}

impl Drop for Wave {
    fn drop(&mut self) {
        destroy_bound(&mut self.graph, &self.gpu, "an inference wave");
    }
}

/// Destroy `graph` with `ctx` bound to this thread. cudarc 0.19.10's
/// `CudaGraph::drop` destroys the exec and graph without binding a context.
/// `bind_to_thread` fails when the context holds an error, and it consumes
/// that error. In that case the graph is not destroyed unbound: it is leaked
/// on purpose, and the first such leak in the process is reported on stderr.
pub(super) fn destroy_bound(graph: &mut std::mem::ManuallyDrop<CudaGraph>, ctx: &CudaContext, what: &str) {
    match ctx.bind_to_thread() {
        // SAFETY: called once, from the owner's `Drop`; the graph is not used after.
        Ok(()) => unsafe { std::mem::ManuallyDrop::drop(graph) },
        Err(e) => {
            static SAID: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
            if !SAID.swap(true, std::sync::atomic::Ordering::Relaxed) {
                eprintln!("crab: leaking a CUDA graph ({what}): its context could not be bound to destroy it ({e:?})");
            }
        }
    }
}

impl Wave {
    fn new(model: &Model, capacity: usize) -> Res<Self> {
        let d = &model.dev;
        let gpu = d.stream.context();
        let cells = d.stream.alloc_zeros(capacity * 675).map_err(err)?;
        let ctx = d.zeros(capacity * 128)?;
        let mut y = d.zeros(capacity * OUTPUT)?;
        let mut workspace = Workspace::new(model, capacity)?;
        // Initialize cuBLAS before recording operations against fixed addresses.
        workspace.enqueue(model, &cells, &ctx, &mut y)?;
        model.synchronize()?;
        d.stream
            .begin_capture(sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL)
            .map_err(err)?;
        let recorded = workspace.enqueue(model, &cells, &ctx, &mut y);
        let captured = d.stream.end_capture(sys::CUgraphInstantiate_flags(0));
        recorded?;
        let graph = captured.map_err(err)?.ok_or("empty inference graph")?;
        verify_static_graph(graph.cu_graph())?;
        graph.upload().map_err(err)?;
        let mut input = unsafe { gpu.alloc_pinned(capacity * 675) }.map_err(err)?;
        let mut context = unsafe { gpu.alloc_pinned(capacity * 128) }.map_err(err)?;
        let output = unsafe { gpu.alloc_pinned(capacity * OUTPUT) }.map_err(err)?;
        input.as_mut_slice().map_err(err)?.fill(0);
        context.as_mut_slice().map_err(err)?.fill(0.);
        let event = || {
            gpu.new_event(Some(sys::CUevent_flags::CU_EVENT_DISABLE_TIMING))
                .map_err(err)
        };
        Ok(Self {
            graph: std::mem::ManuallyDrop::new(graph),
            _workspace: workspace,
            input,
            context,
            output,
            cells,
            ctx,
            y,
            capacity,
            uploaded: event()?,
            computed: event()?,
            ready: event()?,
            gpu: gpu.clone(),
        })
    }

    fn submit(
        &mut self,
        model: &Model,
        upload: &Arc<CudaStream>,
        download: &Arc<CudaStream>,
        obs: &[Observation],
    ) -> Res<()> {
        for (dst, row) in self
            .input
            .as_mut_slice()
            .map_err(err)?
            .chunks_exact_mut(675)
            .zip(obs)
        {
            dst.copy_from_slice(row.cells.as_flattened());
        }
        for (dst, row) in self
            .context
            .as_mut_slice()
            .map_err(err)?
            .chunks_exact_mut(128)
            .zip(obs)
        {
            dst.copy_from_slice(&row.context);
        }
        upload
            .memcpy_htod(&self.input, &mut self.cells)
            .map_err(err)?;
        upload
            .memcpy_htod(&self.context, &mut self.ctx)
            .map_err(err)?;
        self.uploaded.record(upload).map_err(err)?;
        let compute = &model.dev.stream;
        compute.wait(&self.uploaded).map_err(err)?;
        self.graph.launch().map_err(err)?;
        self.computed.record(compute).map_err(err)?;
        download.wait(&self.computed).map_err(err)?;
        download
            .memcpy_dtoh(&self.y, &mut self.output)
            .map_err(err)?;
        self.ready.record(download).map_err(err)?;
        Ok(())
    }

    fn read(&self, model: &Model, obs: &[Observation], out: &mut Vec<f32>) -> Res<()> {
        // Device event tracking is disabled during capture. Explicitly fence
        // the last DMA before consuming or reusing these pinned addresses.
        self.ready.synchronize().map_err(err)?;
        if model.kind.public_root() {
            out.extend_from_slice(&self.output.as_slice().map_err(err)?[..obs.len() * OUTPUT]);
            return Ok(());
        }
        for (row, z) in obs
            .iter()
            .zip(self.output.as_slice().map_err(err)?.chunks_exact(OUTPUT))
        {
            let (mu, scale) = Model::spread_distribution(row, z);
            let [a, b] = model.calibration[usize::from(row.context[92] == 1.)];
            out.push((1. / (1. + (-(f64::from(a) + f64::from(b) * mu / scale)).exp())) as f32);
        }
        Ok(())
    }
}

impl SearchedScorer {
    /// Time the captured graph and its identical timestamped kernel sequence.
    /// Input and output transfers lie outside both device intervals.
    pub fn profile_feed_forward(
        &mut self,
        obs: &[Observation],
        repetitions: usize,
    ) -> Res<Vec<[f32; 3]>> {
        if self.model.kind != Architecture::SquareField
            || repetitions == 0
            || obs
                .iter()
                .any(|r| !Observation::is_public_context(&r.context))
        {
            return Err("expected public full-square observations".into());
        }
        let m = &self.model;
        let w = self
            .pipeline
            .small
            .iter_mut()
            .find(|w| w.capacity == obs.len())
            .ok_or("expected an exact graph wave")?;
        w.submit(m, &self.pipeline.upload, &self.pipeline.download, obs)?;
        let mut reference = vec![];
        w.read(m, obs, &mut reference)?;
        let event = || {
            m.dev
                .stream
                .record_event(Some(sys::CUevent_flags::CU_EVENT_DEFAULT))
                .map_err(err)
        };
        let mut samples = vec![];
        for i in 0..repetitions + 2 {
            let start = event()?;
            w.graph.launch().map_err(err)?;
            let end = event()?;
            let mut t = Vec::with_capacity(2 * m.blocks + 2);
            w._workspace
                .enqueue_profiled(m, &w.cells, &w.ctx, &mut w.y, Some(&mut t))?;
            let last = t.last().unwrap();
            last.synchronize().map_err(err)?;
            let replay = t[0].elapsed_ms(last).map_err(err)?;
            let mut ffn = 0.;
            for pair in t[1..t.len() - 1].chunks_exact(2) {
                ffn += pair[0].elapsed_ms(&pair[1]).map_err(err)?;
            }
            if i >= 2 {
                samples.push([start.elapsed_ms(&end).map_err(err)?, replay, ffn]);
            }
        }
        let actual = m.dev.read(&w.y)?;
        if actual != reference {
            return Err("instrumented square kernels differ from the captured graph".into());
        }
        Ok(samples)
    }
}

pub(super) fn verify_static_graph(graph: sys::CUgraph) -> Res<()> {
    let mut count = 0;
    unsafe { sys::cuGraphGetNodes(graph, std::ptr::null_mut(), &mut count) }
        .result()
        .map_err(err)?;
    let mut nodes = vec![std::ptr::null_mut(); count];
    unsafe { sys::cuGraphGetNodes(graph, nodes.as_mut_ptr(), &mut count) }
        .result()
        .map_err(err)?;
    for node in nodes {
        let mut kind = std::mem::MaybeUninit::uninit();
        unsafe { sys::cuGraphNodeGetType(node, kind.as_mut_ptr()) }
            .result()
            .map_err(err)?;
        let kind = unsafe { kind.assume_init() };
        if kind == sys::CUgraphNodeType::CU_GRAPH_NODE_TYPE_GRAPH {
            let mut child = std::ptr::null_mut();
            unsafe { sys::cuGraphChildGraphNodeGetGraph(node, &mut child) }
                .result()
                .map_err(err)?;
            verify_static_graph(child)?;
        }
        if matches!(
            kind,
            sys::CUgraphNodeType::CU_GRAPH_NODE_TYPE_MEM_ALLOC
                | sys::CUgraphNodeType::CU_GRAPH_NODE_TYPE_MEM_FREE
        ) {
            return Err("inference graph contains a device allocation".into());
        }
    }
    Ok(())
}

impl Pipeline {
    fn new(model: &Model, deep: bool) -> Res<Self> {
        Self::with_wave(model, deep, 64)
    }
    fn with_wave(model: &Model, deep: bool, wave: usize) -> Res<Self> {
        let d = &model.dev;
        let bytes = 4 * 1024 * 1024;
        let mut scratch = d.stream.alloc_zeros::<u8>(bytes).map_err(err)?;
        {
            let (ptr, _guard) = scratch.device_ptr_mut(&d.stream);
            unsafe { cublasSetWorkspace_v2(*d.blas.handle(), ptr as _, bytes) }
                .result()
                .map_err(err)?;
        }
        let upload = d.stream.context().new_stream().map_err(err)?;
        let download = d.stream.context().new_stream().map_err(err)?;
        let root = model.kind.public_root();
        let deep_widths = [1, 4, 16, wave];
        let widths: &[usize] = if deep {
            &deep_widths
        } else if root {
            &[1, 4, 8, 16, 32]
        } else {
            &[4, 8, 16, 32]
        };
        let small = widths
            .iter()
            .copied()
            .map(|b| Wave::new(model, b))
            .collect::<Res<Vec<_>>>()?;
        let mut double = Vec::new();
        let deep_pair = [wave];
        let paired: &[usize] = if deep {
            &deep_pair
        } else if root {
            &[]
        } else {
            &[32, 64]
        };
        for &capacity in paired {
            double.push([Wave::new(model, capacity)?, Wave::new(model, capacity)?]);
        }
        Ok(Self {
            small,
            double,
            upload,
            download,
            _blas_workspace: scratch,
        })
    }

    fn score(&mut self, model: &Model, obs: &[Observation], out: &mut Vec<f32>) -> Res<()> {
        if let Some(wave) = self.small.iter_mut().find(|w| obs.len() <= w.capacity) {
            wave.submit(model, &self.upload, &self.download, obs)?;
            return wave.read(model, obs, out);
        }
        let waves = self
            .double
            .iter_mut()
            .find(|w| obs.len() <= 2 * w[0].capacity)
            .ok_or("oversized graph batch")?;
        let (a, b) = obs.split_at(obs.len().div_ceil(2));
        waves[0].submit(model, &self.upload, &self.download, a)?;
        waves[1].submit(model, &self.upload, &self.download, b)?;
        waves[0].read(model, a, out)?;
        waves[1].read(model, b, out)
    }
}
impl Frozen {
    pub fn new(model: Model) -> Res<Self> {
        if model.kind.public_root() {
            return Err(
                "searched checkpoints return raw supervised heads; use Model::predict".into(),
            );
        }
        let pipeline = if model.kind.patch() {
            Some(Pipeline::new(&model, false)?)
        } else {
            None
        };
        Ok(Self {
            pipeline: Mutex::new(pipeline),
            model,
        })
    }
    pub fn limit(&self) -> usize {
        if self.model.kind.patch() {
            128
        } else {
            self.model.inference_batch_limit()
        }
    }
    pub fn mp(&self, obs: &[Observation], out: &mut Vec<f32>) -> Res<()> {
        if obs.is_empty() {
            return Ok(());
        }
        if self.model.kind.patch() {
            let mut guard = self
                .pipeline
                .lock()
                .map_err(|_| "inference workspace poisoned")?;
            let pipe = guard.as_mut().ok_or("missing graph workspace")?;
            let start = out.len();
            if let Err(error) = pipe.score(&self.model, obs, out) {
                let _ = pipe.upload.synchronize();
                let _ = self.model.synchronize();
                let _ = pipe.download.synchronize();
                out.truncate(start);
                return Err(error);
            }
            Ok(())
        } else {
            let y = self.model.predict(obs)?;
            out.extend(
                obs.iter()
                    .zip(y.chunks_exact(OUTPUT))
                    .map(|(o, z)| super::super::decode(o, z).expected_mp),
            );
            Ok(())
        }
    }
}

/// Immutable full-board scorer. Capture once after loading the trained weights.
/// Each row returns OUTPUT raw supervised heads in candidate order.
pub struct SearchedScorer {
    pipeline: Pipeline,
    model: Model,
    capacity: usize,
}

impl SearchedScorer {
    pub fn load(path: &Path) -> Res<Self> {
        Self::open(path, false, false)
    }

    /// Two 64-row graph workspaces overlap pinned transfers with computation.
    pub fn load_deep(path: &Path) -> Res<Self> {
        Self::open(path, true, false)
    }

    pub fn load_trajectory(path: &Path) -> Res<Self> {
        Self::open(path, false, true)
    }

    pub fn load_afterfield(path: &Path) -> Res<Self> {
        Self::load_afterfield_wave(path, 64)
    }
    pub fn load_afterfield_wave(path: &Path, wave: usize) -> Res<Self> {
        if !matches!(wave, 32 | 64 | 128 | 256) {
            return Err("afterfield graph wave must be 32, 64, 128 or 256".into());
        }
        let model = Model::load_expected(path, true, false, true)?;
        let pipeline = Pipeline::with_wave(&model, true, wave)?;
        Ok(Self {
            pipeline,
            model,
            capacity: 2 * wave,
        })
    }

    fn open(path: &Path, deep: bool, trajectory: bool) -> Res<Self> {
        let model = Model::load_expected(path, true, trajectory, false)?;
        let pipeline = Pipeline::new(&model, deep)?;
        Ok(Self {
            pipeline,
            model,
            capacity: if deep { 128 } else { 32 },
        })
    }

    /// Append the raw outputs. Reuse the output vector across turns.
    pub fn predict(&mut self, obs: &[Observation], out: &mut Vec<f32>) -> Res<()> {
        if obs
            .iter()
            .any(|r| !Observation::is_public_context(&r.context))
        {
            return Err("searched root requires a public pre-refill observation".into());
        }
        self.predict_validated(obs, out)
    }

    pub fn predict_sampled(&mut self, obs: &[Observation], out: &mut Vec<f32>) -> Res<()> {
        if self.model.kind != Architecture::SquareField
            || obs.iter().any(|r| !r.valid_sampled_context())
        {
            return Err("expected a full-square sampled responder leaf".into());
        }
        self.predict_validated(obs, out)
    }

    fn predict_validated(&mut self, obs: &[Observation], out: &mut Vec<f32>) -> Res<()> {
        let start = out.len();
        out.reserve(obs.len() * OUTPUT);
        for chunk in obs.chunks(self.capacity) {
            if let Err(error) = self.pipeline.score(&self.model, chunk, out) {
                let _ = self.pipeline.upload.synchronize();
                let _ = self.model.synchronize();
                let _ = self.pipeline.download.synchronize();
                out.truncate(start);
                return Err(error);
            }
        }
        Ok(())
    }
}
