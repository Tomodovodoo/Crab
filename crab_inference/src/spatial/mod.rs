//! One trunk over the 225 squares with interchangeable token mixers.
//! Every residual sublayer reads an RMS-normalized copy of the tokens, so a
//! specification can place convolution, axial attention, full-board attention
//! and pooling at any depth and train them against the same target.
use crate::{
    fixture::Rng,
    searched_reply::{Query, admission::slots},
};
use crab_core::movegen::Action;
use cudarc::{
    cublas::{CudaBlas, result, sys::*},
    driver::*,
};
use std::{
    cell::RefCell,
    collections::{BTreeMap, HashMap},
    path::Path,
    sync::Arc,
    time::Instant,
};

pub const FEATURES: usize = 216;
const PUBLIC: usize = 104;
const LANE: usize = 256;
const D: usize = 64;
const O: usize = 32;
const SCALE: f32 = 0.176_776_7;
type Res<T> = Result<T, String>;
mod workspace;
use workspace::{Buffer, Pool};
type Raw = CudaSlice<f32>;
type Buf = Buffer<f32>;
fn err(x: impl std::fmt::Debug) -> String {
    format!("{x:?}")
}

/// Operand format for dense products. Parameters and gradients stay FP32.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Precision {
    /// FP32 operands on the ordinary CUDA cores.
    F32,
    /// FP32 storage with tensor-core TF32 products and FP32 accumulation.
    Tf32,
    /// FP16 operands written directly by the producing kernels, FP32
    /// accumulation and output. Attention score maps are FP16 where cuBLAS allows.
    F16,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Sub {
    /// Gated feedforward layer.
    Ffn,
    /// 15-square attention. 0 and 1 split the heads between rows and columns
    /// with opposite parity, 2 reads rows only and 3 columns only.
    Axial(i32),
    /// Attention over all 225 squares with a 29 x 29 relative bias per head.
    Full,
    /// Dense k x k convolution, optionally preceded by SiLU.
    Conv { k: i32, act: bool },
    /// Depthwise k x k convolution. Zero selects the whole row and column.
    Depth(i32),
    /// Board mean and maximum projected back to every square.
    Pool,
}
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Head {
    /// One before-board pass. Each move gathers its placed squares.
    Moves,
    /// One pass per candidate afterboard with hotspot pooling.
    Boards,
    /// Raw square channels for a readout outside this module. See `Net::encode`.
    Channels,
    /// Searched terminal distribution and native four-reply control.
    Distribution,
    Leaf,
    LeafV2,
    /// Public board keys and values for four candidate-conditioned reply heads.
    Response,
    /// Apply exact post-move NWL cross checks at the query readout.
    ResponseAfter,
    /// Public admission and a control variate conditioned on two simulated racks.
    ResponseControl,
}
/// `w128;sq+lane;c3,m,a,m,f,m;moves`. Width, stems, sublayers and readout.
/// The `public` stem reads only the 104 board planes and no rack or score context.
#[derive(Clone, PartialEq, Debug)]
pub struct Spec {
    pub width: usize,
    pub expand: usize,
    pub square: bool,
    pub public: bool,
    pub lane: bool,
    pub subs: Vec<Sub>,
    pub head: Head,
    text: String,
}
struct Shape {
    rows: usize,
    cols: usize,
    /// Uniform half-width, or a constant when `fixed`.
    value: f32,
    fixed: bool,
}
impl Spec {
    pub fn parse(text: &str) -> Res<Self> {
        let fields: Vec<_> = text.split(';').collect();
        let [width, stems, subs, head] = fields.as_slice() else {
            return Err("expected WIDTH;STEMS;SUBLAYERS;HEAD".into());
        };
        let (width, expand) = match width.strip_prefix('w').and_then(|w| w.split_once('e')) {
            Some((w, e)) => (
                w.parse::<usize>().map_err(err)?,
                e.parse::<usize>().map_err(err)?,
            ),
            None => (
                width
                    .strip_prefix('w')
                    .ok_or("width")?
                    .parse::<usize>()
                    .map_err(err)?,
                2,
            ),
        };
        if width % 32 != 0 || !(32..=512).contains(&width) || !(1..=8).contains(&expand) {
            return Err("width must be a multiple of 32 up to 512".into());
        }
        let (mut square, mut lane, mut public) = (false, false, false);
        for stem in stems.split('+') {
            match stem {
                "public" => public = true,
                "sq" => square = true,
                "lane" => lane = true,
                _ => return Err(format!("unknown stem {stem}")),
            }
        }
        let mut parsed = Vec::new();
        let mut split = 0;
        for sub in subs.split(',').filter(|s| !s.is_empty() && *s != "-") {
            parsed.push(match sub {
                "m" => Sub::Ffn,
                "a" => {
                    split ^= 1;
                    Sub::Axial(split ^ 1)
                }
                "ar" => Sub::Axial(2),
                "ac" => Sub::Axial(3),
                "f" => Sub::Full,
                "c3" | "c5" => Sub::Conv {
                    k: sub[1..].parse().unwrap(),
                    act: false,
                },
                "k3" | "k5" => Sub::Conv {
                    k: sub[1..].parse().unwrap(),
                    act: true,
                },
                "d3" | "d5" | "d7" => Sub::Depth(sub[1..].parse().unwrap()),
                "dx" => Sub::Depth(0),
                "g" => Sub::Pool,
                _ => return Err(format!("unknown sublayer {sub}")),
            });
        }
        if public && (square || lane) {
            return Err("the public stem excludes the rack-conditioned stems".into());
        }
        let head = match *head {
            "moves" => Head::Moves,
            "boards" => Head::Boards,
            "channels" => Head::Channels,
            "response" if public => Head::Response,
            "response-after" if public => Head::ResponseAfter,
            "response-control" if public => Head::ResponseControl,
            "leaf-v2" | "leaf-v2-dual" if square && !lane => Head::LeafV2,
            "leaf" if square && !lane => Head::Leaf,
            "distribution" if square => Head::Distribution,
            _ => return Err("invalid readout (distribution requires sq)".into()),
        };
        Ok(Self {
            width,
            expand,
            square,
            public,
            lane,
            subs: parsed,
            head,
            text: text.into(),
        })
    }
    pub fn text(&self) -> &str {
        &self.text
    }
    fn scale(&self) -> f32 {
        (self.subs.len().max(1) as f32).sqrt().recip()
    }
    fn sub_shapes(&self, sub: Sub) -> Vec<(usize, usize)> {
        let c = self.width;
        match sub {
            Sub::Ffn => vec![(c, 2 * self.expand * c), (self.expand * c, c)],
            Sub::Axial(_) => vec![(c, 3 * c), (c / 32, 29), (c, c)],
            Sub::Full => vec![(c, 3 * c), (c / 32, 841), (c, c)],
            Sub::Conv { k, .. } => vec![((k * k) as usize * c, c)],
            Sub::Depth(k) => vec![(if k == 0 { 58 } else { (k * k) as usize }, c)],
            Sub::Pool => vec![(2 * c, c)],
        }
    }
    fn reply_heads(&self) -> usize {
        if self.text.ends_with(";leaf-v2-dual") { 2 } else { 1 }
    }
    fn square_width(&self) -> usize {
        FEATURES + if self.head == Head::LeafV2 { 56 } else { 0 }
    }
    fn channels(&self) -> usize {
        if matches!(self.head,Head::Response | Head::ResponseAfter | Head::ResponseControl) { 256 } else { O }
    }
    fn shapes(&self) -> Vec<Shape> {
        let c = self.width;
        let uniform = |rows: usize, cols, fan: usize| Shape {
            rows,
            cols,
            value: (3. / fan as f32).sqrt(),
            fixed: false,
        };
        let fixed = |rows, cols, value| Shape {
            rows,
            cols,
            value,
            fixed: true,
        };
        let mut out = Vec::new();
        if self.square {
            out.extend([
                uniform(self.square_width(), c, self.square_width()),
                uniform(64, c, 64),
                fixed(225, c, 0.),
            ]);
        }
        if self.public {
            out.extend([uniform(PUBLIC, c, PUBLIC), fixed(225, c, 0.)]);
        }
        if self.lane {
            out.extend([
                uniform(960, LANE, 480),
                uniform(64, LANE, 32),
                uniform(LANE, 15 * D, LANE / 2),
                uniform(D + 4, c, D + 4),
            ]);
        }
        for &sub in &self.subs {
            out.push(fixed(1, c, 1.));
            for (rows, cols) in self.sub_shapes(sub) {
                // Relative attention biases start at zero.
                out.push(if cols == 29 || cols == 841 {
                    fixed(rows, cols, 0.)
                } else {
                    uniform(rows, cols, rows)
                });
            }
        }
        out.push(fixed(1, c, 1.));
        if matches!(self.head, Head::Leaf | Head::LeafV2) {
            let v2 = self.head == Head::LeafV2;
            out.push(uniform(leaf::EXTRA, c, leaf::EXTRA));
            out.push(uniform(if v2 { leaf::SIDE } else { 1 }, c, 32)); // one hotspot query per 32 channels
            out.push(uniform(c + 1, 2 * self.reply_heads(), c)); // training-only reply projections with biases
            if v2 {
                out.push(uniform(c + leaf::SIDE, 2 * c, c + leaf::SIDE));
                out.push(uniform(c, leaf::OUTPUTS, c));
            } else {
                out.push(uniform(c + leaf::EXTRA, leaf::OUTPUTS, c));
            }
        } else {
            out.push(uniform(c, self.channels(), c));
        }
        out
    }
    /// First parameter of each sublayer, then the head.
    fn offsets(&self) -> Vec<usize> {
        let mut at = 3 * usize::from(self.square)
            + 2 * usize::from(self.public)
            + 4 * usize::from(self.lane);
        let mut out = Vec::new();
        for &sub in &self.subs {
            out.push(at);
            at += 1 + self.sub_shapes(sub).len();
        }
        out.push(at);
        out
    }
    pub fn parameters(&self) -> usize {
        self.shapes().iter().map(|s| s.rows * s.cols).sum()
    }
    /// Forward floating-point operations per board, two per multiply-add.
    /// The pair is (dense projections, token mixing arithmetic).
    pub fn flops(&self) -> (f64, f64) {
        let c = self.width as f64;
        let mut dense = if self.head == Head::LeafV2 {
            (leaf::EXTRA + leaf::SIDE) as f64 * c + (c + leaf::SIDE as f64) * 2. * c + c * leaf::OUTPUTS as f64
        } else if self.head == Head::Leaf {
            leaf::EXTRA as f64 * c + (c + leaf::EXTRA as f64) * leaf::OUTPUTS as f64
        } else { 225. * c * self.channels() as f64 };
        let mut mix = if matches!(self.head, Head::Leaf | Head::LeafV2) { 2. * 225. * c } else { 0. };
        if self.square {
            dense += 225. * self.square_width() as f64 * c + 64. * c;
        }
        if self.public {
            dense += 225. * PUBLIC as f64 * c;
        }
        if self.lane {
            let l = LANE as f64;
            dense += 30. * 960. * l + 64. * l + 30. * l * 15. * D as f64 + 225. * (D + 4) as f64 * c;
        }
        for &sub in &self.subs {
            match sub {
                Sub::Ffn => dense += 225. * 3. * self.expand as f64 * c * c,
                Sub::Axial(_) => {
                    dense += 225. * 4. * c * c;
                    mix += 225. * 15. * 2. * c;
                }
                Sub::Full => {
                    dense += 225. * 4. * c * c;
                    mix += 225. * 225. * 2. * c;
                }
                Sub::Conv { k, .. } => mix += 225. * f64::from(k * k) * c * c,
                Sub::Depth(k) => mix += 225. * if k == 0 { 58. } else { f64::from(k * k) } * c,
                Sub::Pool => dense += 2. * c * c,
            }
        }
        (2. * dense, 2. * mix)
    }
}

struct Profile {
    last: Instant,
    totals: BTreeMap<String, (f64, u64)>,
}
struct Device {
    stream: Arc<CudaStream>,
    blas: CudaBlas,
    functions: HashMap<String, CudaFunction>,
    scratch: Pool<f32>,
    download: RefCell<Option<workspace::Pinned<f32>>>,
    indices: Pool<i32>,
    bytes: Pool<u8>,
    packed_cells: Pool<u32>,
    packed_slots: Pool<u16>,
    precision: Precision,
    /// Kernels write the operands of dense products as FP16.
    half: bool,
    /// Attention head matrices and score maps are FP16 as well.
    half_att: bool,
    axial_lanes: bool,
    fused_norm: bool,
    packed_ops: bool,
    /// Inference products that carry FP16 sums.
    acc16: Acc16,
    /// The SM80 inference kernels of `fast.cu`, loaded for FP16 operands on a card that has them.
    fast: bool,
    /// The cuDNN state of the inference 3x3 convolution, made by the first one.
    cudnn: RefCell<Option<cudnn::Cudnn>>,
    /// Counts changes to the FP16 weight copies, so a filter derived from one is remade.
    weights_epoch: std::cell::Cell<u64>,
    last_kernel: std::cell::Cell<(&'static str, (u32, u32, u32), (u32, u32, u32))>,
    last_gemm: std::cell::Cell<([usize; 3], [u64; 3])>,
    profile: RefCell<Option<Profile>>,
    /// Stream events after each operation, for device timing without host waits.
    trace: RefCell<Option<Vec<(String, CudaEvent)>>>,
}
macro_rules! launch {($d:expr,$name:literal,$cfg:expr,$($arg:expr),+)=>{{
    let d: &Device = $d;
    let f = d.functions.get($name).ok_or(concat!("missing kernel ", $name))?;
    let cfg = $cfg;
    d.last_kernel.set(($name, cfg.grid_dim, cfg.block_dim));
    let mut call = d.stream.launch_builder(f);
    $(let arg = $arg; call.arg(arg);)+
    unsafe { call.launch(cfg) }.map_err(|e| format!("{}: {e:?}", $name))?;
    d.tick($name)?;
}}}
mod cudnn;
pub use cudnn::self_test;
pub mod distribution;
mod reference;
pub mod leaf;
pub mod policy;
pub mod response;
pub mod rack_bank;
/// The live kernels cover axial attention, fused residual normalization and
/// packed elementwise operations. With half-precision queries, keys and values,
/// eight threads share a query. The full-precision path uses a whole warp and
/// retains the probabilities needed by the backward pass.
pub const LIVE_KERNELS: [&str; 3] = ["CRAB_AXIAL_LANES", "CRAB_RESIDUAL_NORM", "CRAB_PACKED_OPS"];
/// A live kernel is on unless its variable is "0". The opt-out is for A/B tests only.
pub fn live_kernel(name: &str) -> bool {
    std::env::var(name).as_deref() != Ok("0")
}
/// Products of the leaf critic's inference forward that may carry their sums in FP16
/// instead of FP32: the feedforward expansion, the axial query-key-value product and the
/// convolution. Training forwards, every backward product, the square stem, the
/// feedforward and attention projections and the other readouts keep FP32 sums.
pub const ACC16_GROUPS: [&str; 3] = ["up", "qkv", "conv"];
/// The groups that carry FP16 sums when `CRAB_LEAF_ACC16` is unset.
pub const ACC16_DEFAULT: &str = "up,qkv,conv";
/// Whether a group carries FP16 sums at inference. A comma-separated `CRAB_LEAF_ACC16`
/// selects the groups for a test, and "0" is the A/B opt-out: FP32 sums everywhere.
pub fn leaf_acc16(group: &str) -> bool {
    std::env::var("CRAB_LEAF_ACC16").as_deref().unwrap_or(ACC16_DEFAULT).split(',').any(|g| g == group)
}
/// The groups in effect, for a receipt.
pub fn acc16_groups() -> Vec<&'static str> {
    ACC16_GROUPS.into_iter().filter(|g| leaf_acc16(g)).collect()
}
/// `ACC16_GROUPS` as switches.
#[derive(Clone, Copy, Default)]
struct Acc16 {
    up: bool,
    qkv: bool,
    conv: bool,
}
fn threads(n: usize) -> LaunchConfig {
    LaunchConfig {
        grid_dim: ((n as u32).div_ceil(256), 1, 1),
        block_dim: (256, 1, 1),
        shared_mem_bytes: 0,
    }
}
fn axial_lanes(squares: usize, heads: usize) -> LaunchConfig {
    LaunchConfig {
        grid_dim: ((squares / 15 * heads) as u32, 1, 1),
        block_dim: (15 * 32, 1, 1),
        shared_mem_bytes: 0,
    }
}
fn axial_half_lanes(squares: usize, heads: usize) -> LaunchConfig {
    // Eight threads per query. A sixteenth group completes the last warp.
    LaunchConfig { block_dim: (16 * 8, 1, 1), ..axial_lanes(squares, heads) }
}
/// Rows per block of the one-warp-per-row normalizations.
const NORM_WARPS: usize = 3;
/// `rows` warps, NORM_WARPS to a block, with `floats` of shared memory per warp.
fn norm_rows(rows: usize, floats: usize) -> LaunchConfig {
    LaunchConfig {
        grid_dim: (rows.div_ceil(NORM_WARPS) as u32, 1, 1),
        block_dim: ((32 * NORM_WARPS) as u32, 1, 1),
        shared_mem_bytes: (NORM_WARPS * floats * size_of::<f32>()) as u32,
    }
}
fn warps(n: usize) -> LaunchConfig {
    LaunchConfig {
        grid_dim: (n as u32, 1, 1),
        block_dim: (32, 1, 1),
        shared_mem_bytes: 0,
    }
}
/// A dense-product operand and how it is stored.
#[derive(Clone, Copy)]
enum Op<'a> {
    /// Written by a kernel in the product format.
    Act(&'a Raw),
    /// FP32 values, converted here when products read FP16.
    Real(&'a Raw),
    Weight(&'a Param),
}
enum Held<'a> {
    Own(Buf),
    Ref(&'a Raw),
}
impl Held<'_> {
    fn get(&self) -> &Raw {
        match self {
            Self::Own(b) => b,
            Self::Ref(b) => b,
        }
    }
}
impl Device {
    fn new(precision: Precision) -> Res<Self> {
        let ctx = CudaContext::new(0).map_err(err)?;
        let stream = ctx.default_stream();
        let blas = CudaBlas::new(stream.clone()).map_err(err)?;
        let half = precision == Precision::F16;
        let half_att = half && Self::half_batches(&stream, &blas);
        let kernels = concat!(include_str!("kernels.cu"), "\n", include_str!("distribution.cu"), "\n", include_str!("response.cu"), "\n", include_str!("leaf.cu"));
        let source = format!(
            "#define HALF {}\n#define HALF_ATT {}\n{kernels}",
            u8::from(half),
            u8::from(half_att)
        );
        let module = ctx
            .load_module(cudarc::nvrtc::compile_ptx(source).map_err(err)?)
            .map_err(err)?;
        let mut functions = HashMap::new();
        for line in kernels.lines() {
            if let Some(name) = line.strip_prefix("K ").and_then(|l| l.split('(').next()) {
                functions.insert(name.to_owned(), module.load_function(name).map_err(err)?);
            }
        }
        let fast = half && ctx.compute_capability().map_err(err)?.0 >= 8;
        if fast {
            let source = include_str!("fast.cu");
            let options = cudarc::nvrtc::CompileOptions { arch: Some("compute_80"), ..Default::default() };
            let module = ctx
                .load_module(cudarc::nvrtc::compile_ptx_with_opts(source, options).map_err(err)?)
                .map_err(err)?;
            for line in source.lines() {
                if let Some(name) = line.strip_prefix("K ").and_then(|l| l.split('(').next()) {
                    functions.insert(name.to_owned(), module.load_function(name).map_err(err)?);
                }
            }
        }
        // Keep the asynchronous allocator's blocks between steps.
        unsafe {
            let mut pool = std::ptr::null_mut();
            sys::cuDeviceGetDefaultMemPool(&mut pool, ctx.cu_device())
                .result()
                .map_err(err)?;
            let mut retained = u64::MAX;
            sys::cuMemPoolSetAttribute(
                pool,
                sys::CUmemPool_attribute::CU_MEMPOOL_ATTR_RELEASE_THRESHOLD,
                (&mut retained as *mut u64).cast(),
            )
            .result()
            .map_err(err)?;
        }
        Ok(Self {
            scratch: Pool::new(&stream),
            download: RefCell::new(None),
            indices: Pool::new(&stream),
            bytes: Pool::new(&stream),
            packed_cells: Pool::new(&stream),
            packed_slots: Pool::new(&stream),
            stream,
            blas,
            functions,
            precision,
            half,
            half_att,
            axial_lanes: live_kernel("CRAB_AXIAL_LANES"),
            fused_norm: live_kernel("CRAB_RESIDUAL_NORM"),
            packed_ops: live_kernel("CRAB_PACKED_OPS"),
            acc16: Acc16 {
                up: half && leaf_acc16("up"),
                qkv: half && leaf_acc16("qkv"),
                conv: half && leaf_acc16("conv"),
            },
            fast,
            cudnn: RefCell::new(None),
            weights_epoch: Default::default(),
            last_kernel: std::cell::Cell::new(("none", (0,0,0), (0,0,0))),
            last_gemm: Default::default(),
            profile: RefCell::new(None),
            trace: RefCell::new(None),
        })
    }
    /// Whether this cuBLAS accepts FP16 operands and output in a strided batch.
    fn half_batches(stream: &Arc<CudaStream>, blas: &CudaBlas) -> bool {
        let Ok(a) = stream.alloc_zeros::<u16>(2 * 7200) else {
            return false;
        };
        let Ok(mut c) = stream.alloc_zeros::<u16>(2 * 50625) else {
            return false;
        };
        let (ap, _ag) = a.device_ptr(stream);
        let (cp, _cg) = c.device_ptr_mut(stream);
        unsafe {
            result::gemm_strided_batched_ex(
                *blas.handle(),
                cublasOperation_t::CUBLAS_OP_T,
                cublasOperation_t::CUBLAS_OP_N,
                225,
                225,
                32,
                (&1f32 as *const f32).cast(),
                ap as _,
                cudaDataType::CUDA_R_16F,
                32,
                7200,
                ap as _,
                cudaDataType::CUDA_R_16F,
                32,
                7200,
                (&0f32 as *const f32).cast(),
                cp as _,
                cudaDataType::CUDA_R_16F,
                225,
                50625,
                2,
                cublasComputeType_t::CUBLAS_COMPUTE_32F,
                cublasGemmAlgo_t::CUBLAS_GEMM_DEFAULT_TENSOR_OP,
            )
        }
        .is_ok()
            && stream.synchronize().is_ok()
    }
    /// With profiling on, wait for the device and charge the elapsed time to `label`.
    fn tick(&self, label: &str) -> Res<()> {
        if let Some(events) = self.trace.borrow_mut().as_mut() {
            let event = self.stream.context().new_event(Some(sys::CUevent_flags::CU_EVENT_DEFAULT)).map_err(err)?;
            event.record(&self.stream).map_err(err)?;
            events.push((label.to_owned(), event));
        }
        if let Some(p) = self.profile.borrow_mut().as_mut() {
            self.stream.synchronize().map_err(err)?;
            let now = Instant::now();
            let entry = p.totals.entry(label.to_owned()).or_default();
            entry.0 += (now - p.last).as_secs_f64();
            entry.1 += 1;
            p.last = now;
        }
        Ok(())
    }
    /// Call after any write to a parameter's FP16 copy.
    fn weights_changed(&self) {
        self.weights_epoch.set(self.weights_epoch.get() + 1);
    }
    fn begin_batch(&self) {
        self.scratch.begin_batch();
        self.packed_cells.begin_batch();
        self.packed_slots.begin_batch();
        self.indices.begin_batch();
        self.bytes.begin_batch();
    }

    fn alloc(&self, n: usize) -> Res<Buf> {
        self.scratch.take(n)
    }
    // One norm across all master-weight gradients, in unscaled batch-mean
    // units. Refuse nonfinite updates before Adam changes its step or moments.
    fn clip_on_stream(&self, grads: &[Buf], unscale: f32, factor: &mut Raw) -> Res<()> {
        let mut norm2 = self.zeros(1)?;
        for g in grads {
            launch!(self, "leaf_squared_norm", threads(g.len().min(65536)),
                &(g.len() as i32), &unscale, g, &mut norm2);
        }
        launch!(self, "leaf_clip_factor", threads(1), &unscale, &norm2, factor);
        Ok(())
    }

    fn clipped_unscale(&self, grads: &[Buf], unscale: f32) -> Res<f32> {
        let mut factor = self.zeros(1)?;
        self.clip_on_stream(grads, unscale, &mut factor)?;
        let value = self.read(&factor)?[0];
        if value < 0. {
            return Err("nonfinite leaf gradient before AdamW".into());
        }
        Ok(value)
    }

    fn act_len(&self, n: usize) -> usize {
        if self.half { n.div_ceil(2) } else { n }
    }
    fn att_len(&self, n: usize) -> usize {
        if self.half_att { n.div_ceil(2) } else { n }
    }
    /// Storage for `n` product operands.
    fn act(&self, n: usize) -> Res<Buf> {
        self.alloc(self.act_len(n))
    }
    /// Storage for `n` attention head values.
    fn att(&self, n: usize) -> Res<Buf> {
        self.alloc(self.att_len(n))
    }
    fn zeros(&self, n: usize) -> Res<Buf> {
        let mut out = self.alloc(n)?;
        self.stream.memset_zeros(&mut *out).map_err(err)?;
        self.tick("zeros")?;
        Ok(out)
    }
    fn read(&self, source: &Raw) -> Res<Vec<f32>> {
        if source.is_empty() {
            return Ok(vec![]);
        }
        let mut slot = self.download.borrow_mut();
        if slot.as_ref().is_none_or(|s| s.capacity() < source.len()) {
            *slot = Some(workspace::Pinned::new(&self.stream, source.len().next_power_of_two(), 0)?);
        }
        let host = slot.as_mut().unwrap();
        host.download(&self.stream, source)?;
        Ok(host.read()?.to_vec())
    }
    fn cast(&self, x: &Raw) -> Res<Buf> {
        let mut y = self.act(x.len())?;
        if self.packed_ops && x.len() % 4 == 0 {
            let count = x.len() / 4;
            launch!(self, "to_act4", threads(count), &(count as i32), x, &mut y);
        } else {
            launch!(self, "to_act", threads(x.len()), &(x.len() as i32), x, &mut y);
        }
        Ok(y)
    }
    fn operand<'a>(&self, op: Op<'a>, n: usize) -> Res<Held<'a>> {
        Ok(match op {
            Op::Act(x) => {
                assert_eq!(x.len(), self.act_len(n));
                Held::Ref(x)
            }
            Op::Real(x) => {
                assert_eq!(x.len(), n);
                if self.half {
                    Held::Own(self.cast(x)?)
                } else {
                    Held::Ref(x)
                }
            }
            Op::Weight(p) => {
                assert_eq!(p.w.len(), n);
                Held::Ref(if self.half { &p.hw } else { &p.w })
            }
        })
    }
    /// Row-major `out[r, c] = alpha * a[r, k] b[k, c]` in FP32. A set transpose
    /// flag means that operand is stored with its two dimensions exchanged.
    #[allow(clippy::too_many_arguments)]
    fn mm(
        &self,
        r: usize,
        k: usize,
        c: usize,
        at: bool,
        bt: bool,
        a: Op,
        b: Op,
        alpha: f32,
    ) -> Res<Buf> {
        let mut out = self.alloc(r * c)?;
        self.mm_into(r, k, c, at, bt, a, b, alpha, 0., &mut out)?;
        Ok(out)
    }
    /// The product with FP16 sums and an FP16 output, for an inference kernel to read.
    fn mm_half(&self, r: usize, k: usize, c: usize, a: Op, b: Op) -> Res<Buf> {
        assert!(self.half);
        let mut out = self.act(r * c)?;
        self.product(r, k, c, false, false, a, b, 1., 0., &mut out, true)?;
        Ok(out)
    }
    #[allow(clippy::too_many_arguments)]
    fn mm_into(
        &self,
        r: usize,
        k: usize,
        c: usize,
        at: bool,
        bt: bool,
        a: Op,
        b: Op,
        alpha: f32,
        beta: f32,
        out: &mut Raw,
    ) -> Res<()> {
        self.product(r, k, c, at, bt, a, b, alpha, beta, out, false)
    }
    /// `sums16` carries the sums in FP16 and writes an FP16 output. Otherwise the sums
    /// and the output are FP32.
    #[allow(clippy::too_many_arguments)]
    fn product(
        &self,
        r: usize,
        k: usize,
        c: usize,
        at: bool,
        bt: bool,
        a: Op,
        b: Op,
        alpha: f32,
        beta: f32,
        out: &mut Raw,
        sums16: bool,
    ) -> Res<()> {
        use cublasOperation_t::*;
        use cudaDataType::*;
        assert_eq!(out.len(), if sums16 { self.act_len(r * c) } else { r * c });
        let (a, b) = (self.operand(a, r * k)?, self.operand(b, k * c)?);
        {
            let (ap, _ag) = a.get().device_ptr(&self.stream);
            let (bp, _bg) = b.get().device_ptr(&self.stream);
            let (cp, _cg) = out.device_ptr_mut(&self.stream);
            self.last_gemm.set(([r,k,c], [ap,bp,cp]));
            let kind = if self.half { CUDA_R_16F } else { CUDA_R_32F };
            let (compute, algo) = match self.precision {
                Precision::F32 => (
                    cublasComputeType_t::CUBLAS_COMPUTE_32F,
                    cublasGemmAlgo_t::CUBLAS_GEMM_DEFAULT,
                ),
                Precision::Tf32 => (
                    cublasComputeType_t::CUBLAS_COMPUTE_32F_FAST_TF32,
                    cublasGemmAlgo_t::CUBLAS_GEMM_DEFAULT_TENSOR_OP,
                ),
                Precision::F16 => (
                    if sums16 { cublasComputeType_t::CUBLAS_COMPUTE_16F }
                        else { cublasComputeType_t::CUBLAS_COMPUTE_32F },
                    cublasGemmAlgo_t::CUBLAS_GEMM_DEFAULT_TENSOR_OP,
                ),
            };
            // cuBLAS reads FP16 scale factors when it carries FP16 sums.
            assert!(!sums16 || (self.half && alpha == 1. && beta == 0.));
            let (one, zero) = (0x3c00u16, 0u16);
            let (alpha, beta): (*const std::ffi::c_void, *const std::ffi::c_void) = if sums16 {
                ((&one as *const u16).cast(), (&zero as *const u16).cast())
            } else {
                ((&alpha as *const f32).cast(), (&beta as *const f32).cast())
            };
            unsafe {
                result::gemm_ex(
                    *self.blas.handle(),
                    if bt { CUBLAS_OP_T } else { CUBLAS_OP_N },
                    if at { CUBLAS_OP_T } else { CUBLAS_OP_N },
                    c as i32,
                    r as i32,
                    k as i32,
                    alpha,
                    bp as _,
                    kind,
                    if bt { k } else { c } as i32,
                    ap as _,
                    kind,
                    if at { r } else { k } as i32,
                    beta,
                    cp as _,
                    if sums16 { CUDA_R_16F } else { CUDA_R_32F },
                    c as i32,
                    compute,
                    algo,
                )
            }
            .map_err(err)?;
        }
        if self.profile.borrow().is_some() || self.trace.borrow().is_some() {
            let flag = |t| if t { "t" } else { "" };
            let sums = if sums16 { " fp16 sums" } else { "" };
            self.tick(&format!("gemm {r}{} x {k} x {c}{}{sums}", flag(at), flag(bt)))?;
        }
        Ok(())
    }
    /// Column-major batched product over consecutive head matrices.
    #[allow(clippy::too_many_arguments)]
    fn bmm(
        &self,
        ta: bool,
        tb: bool,
        m: usize,
        n: usize,
        k: usize,
        a: &Raw,
        lda: usize,
        b: &Raw,
        ldb: usize,
        ldc: usize,
        count: usize,
    ) -> Res<Buf> {
        use cublasOperation_t::*;
        let (a_cols, b_cols) = (if ta { m } else { k }, if tb { k } else { n });
        assert_eq!(
            (a.len(), b.len()),
            (
                self.att_len(count * lda * a_cols),
                self.att_len(count * ldb * b_cols)
            )
        );
        let mut out = self.att(count * ldc * n)?;
        {
            let (ap, _ag) = a.device_ptr(&self.stream);
            let (bp, _bg) = b.device_ptr(&self.stream);
            let (cp, _cg) = out.device_ptr_mut(&self.stream);
            let kind = if self.half_att {
                cudaDataType::CUDA_R_16F
            } else {
                cudaDataType::CUDA_R_32F
            };
            let (compute, algo) = match (self.precision, self.half_att) {
                (Precision::F32, _) => (
                    cublasComputeType_t::CUBLAS_COMPUTE_32F,
                    cublasGemmAlgo_t::CUBLAS_GEMM_DEFAULT,
                ),
                (_, true) => (
                    cublasComputeType_t::CUBLAS_COMPUTE_32F,
                    cublasGemmAlgo_t::CUBLAS_GEMM_DEFAULT_TENSOR_OP,
                ),
                (_, false) => (
                    cublasComputeType_t::CUBLAS_COMPUTE_32F_FAST_TF32,
                    cublasGemmAlgo_t::CUBLAS_GEMM_DEFAULT_TENSOR_OP,
                ),
            };
            unsafe {
                result::gemm_strided_batched_ex(
                    *self.blas.handle(),
                    if ta { CUBLAS_OP_T } else { CUBLAS_OP_N },
                    if tb { CUBLAS_OP_T } else { CUBLAS_OP_N },
                    m as i32,
                    n as i32,
                    k as i32,
                    (&1f32 as *const f32).cast(),
                    ap as _,
                    kind,
                    lda as i32,
                    (lda * a_cols) as i64,
                    bp as _,
                    kind,
                    ldb as i32,
                    (ldb * b_cols) as i64,
                    (&0f32 as *const f32).cast(),
                    cp as _,
                    kind,
                    ldc as i32,
                    (ldc * n) as i64,
                    count as i32,
                    compute,
                    algo,
                )
            }
            .map_err(err)?;
        }
        self.tick(if m == 225 { "batched gemm 225x32x225" } else { "batched gemm 32x225x225" })?;
        Ok(out)
    }
    /// Whether a sublayer's inference projection carries FP16 sums: the 3x3 convolution
    /// only, which then runs as one cuDNN call. Its FP16 output joins the FP32 stream in
    /// `residual_norm_half` instead of inside the product.
    fn half_delta(&self, sub: Sub) -> bool {
        self.fused_norm && self.acc16.conv && matches!(sub, Sub::Conv { k: 3, act: false })
    }
    /// Normalized product operand and each row's reciprocal RMS.
    fn norm(&self, x: &Raw, gain: &Raw) -> Res<(Buf, Buf)> {
        let c = gain.len();
        let rows = x.len() / c;
        let mut y = self.act(x.len())?;
        let mut inv = self.alloc(rows)?;
        launch!(self, "rms_norm", norm_rows(rows, 0), &(c as i32), &(rows as i32), x, gain, &mut y, &mut inv);
        Ok((y, inv))
    }
    /// Adds the derivative through the normalization to `dx` and returns the gain derivative.
    fn norm_back(&self, x: &Raw, gain: &Raw, inv: &Raw, dn: &Raw, dx: &mut Raw) -> Res<Buf> {
        let c = gain.len();
        let rows = x.len() / c;
        let term_rows = if self.fused_norm { rows.div_ceil(32) } else { rows };
        let mut terms = self.alloc(term_rows*c)?;
        let mut grad = self.alloc(c)?;
        if self.fused_norm {
            let cfg = LaunchConfig { grid_dim: (term_rows as u32,1,1), block_dim: (256,1,1),
                shared_mem_bytes: (8*c*size_of::<f32>()) as u32 };
            launch!(self,"rms_back_tile",cfg,&(rows as i32),&(c as i32),x,gain,inv,dn,dx,&mut terms);
        } else {
            launch!(self,"rms_norm_back",warps(rows),&(c as i32),x,gain,inv,dn,dx,&mut terms);
        }
        launch!(
            self,
            "sum_columns",
            warps(c),
            &(term_rows as i32),
            &(c as i32),
            &terms,
            &mut grad
        );
        Ok(grad)
    }
}

struct Param {
    w: Raw,
    /// FP16 copy read by dense products. Unused in the FP32 formats.
    hw: Raw,
    m: Raw,
    v: Raw,
    ema: Raw,
    decay: bool,
}
enum Tape {
    Ffn { up: Buf, gated: Buf },
    Axial { qkv: Buf, prob: Buf, att: Buf },
    Full { q: Buf, k: Buf, v: Buf, prob: Buf, att: Buf },
    Conv { gathered: Buf },
    /// An inference sublayer that kept nothing for a backward pass.
    Inference,
    Depth,
    Pool { pooled: Buf, arg: Buffer<i32> },
}
struct Layer {
    x: Buf,
    n: Buf,
    inv: Buf,
    tape: Tape,
}
struct Trunk {
    b: usize,
    features: Option<Buf>,
    lane: Option<(Buf, Buf, Buf)>,
    layers: Vec<Layer>,
    last: Buf,
    normed: Buf,
    inv: Buf,
}
/// Device-resident roots with one before-board or two afterboards each.
pub struct Dataset {
    cells: CudaSlice<u32>,
    ctx: Raw,
    slots: CudaSlice<u16>,
    target: Raw,
    per: usize,
    len: usize,
}
pub struct Root<'a> {
    pub boards: &'a [Query],
    pub actions: [Action; 2],
    pub gap: f32,
}
/// Forward activations of an `encode` call, kept for `learn`.
pub struct Encoded {
    trunk: Trunk,
    context: Raw,
}
pub struct Net {
    dev: Device,
    spec: Spec,
    p: Vec<Param>,
    step: i32,
    /// Upper limit of the parameter average's decay.
    pub ema: f32,
    pub weight_decay: f32,
}

impl Net {
    pub fn new(spec: &Spec, seed: u64, precision: Precision) -> Res<Self> {
        let dev = Device::new(precision)?;
        let mut rng = Rng::new(seed);
        let shapes = spec.shapes();
        let head = shapes.len() - 1;
        let mut p = Vec::new();
        for (i, s) in shapes.into_iter().enumerate() {
            let mut host: Vec<f32> = (0..s.rows * s.cols)
                .map(|_| {
                    if s.fixed {
                        s.value
                    } else {
                        ((rng.next() >> 40) as f32 / 8388608. - 1.) * s.value
                    }
                })
                .collect();
            if i == head && matches!(spec.head, Head::Leaf | Head::LeafV2) {
                host.fill(0.);
            } else if i == head {
                // The readout starts at exactly zero. Only the pooling keys are random.
                for row in host.chunks_exact_mut(spec.channels()) {
                    for (c, w) in row.iter_mut().enumerate() {
                        let key = match spec.head {
                            Head::Response | Head::ResponseAfter | Head::ResponseControl => c % 64 < 32,
                            Head::Moves => c == 27,
                            Head::Boards => c < 8,
                            Head::Channels => true,
                            Head::Distribution => c < 6,
                            Head::Leaf | Head::LeafV2 => false,
                        };
                        if !key {
                            *w = 0.;
                        }
                    }
                }
            }
            let w = dev.stream.clone_htod(&host).map_err(err)?;
            p.push(Param {
                ema: dev.stream.clone_dtod(&w).map_err(err)?,
                hw: dev.alloc(1)?.into_raw(),
                m: dev.stream.alloc_zeros(host.len()).map_err(err)?,
                v: dev.stream.alloc_zeros(host.len()).map_err(err)?,
                w,
                decay: !s.fixed,
            });
        }
        let mut net = Self {
            dev,
            spec: spec.clone(),
            p,
            step: 0,
            ema: 0.99,
            weight_decay: 0.01,
        };
        net.refresh()?;
        Ok(net)
    }
    /// Rebuild the FP16 weight copies after the FP32 weights change outside an update.
    fn refresh(&mut self) -> Res<()> {
        if self.dev.half {
            for p in &mut self.p {
                p.hw = self.dev.cast(&p.w)?.into_raw();
            }
        }
        self.dev.weights_changed();
        Ok(())
    }
    pub fn spec(&self) -> &Spec {
        &self.spec
    }
    /// True when attention score maps are stored as FP16.
    pub fn half_attention(&self) -> bool {
        self.dev.half_att
    }
    /// Number of driver allocations made by the model's temporary device pools and by
    /// the cuDNN convolution (its workspace and filters).
    pub fn workspace_allocations(&self) -> usize {
        self.dev.scratch.allocations() + self.dev.packed_cells.allocations()
            + self.dev.packed_slots.allocations() + self.dev.indices.allocations() + self.dev.bytes.allocations()
            + self.dev.cudnn_allocations()
    }
    /// Whether a leaf scorer's inference 3x3 convolution runs through cuDNN on this
    /// device: FP16 operands, `CRAB_RESIDUAL_NORM` and the "conv" group of `CRAB_LEAF_ACC16`.
    pub fn cudnn_conv(&self) -> bool {
        self.dev.half_delta(Sub::Conv { k: 3, act: false })
    }
    /// The loaded cuDNN's version number and the convolutions run through it. None
    /// before the first one.
    pub fn cudnn_use(&self) -> Option<(usize, u64)> {
        self.dev.cudnn_version().map(|version| (version, self.dev.cudnn_calls()))
    }
    pub fn synchronize(&self) -> Res<()> {
        self.dev.stream.synchronize().map_err(err)
    }
    /// Start or stop per-operation timing. Each operation then waits for the device.
    pub fn profile(&self, on: bool) -> Vec<(String, f64, u64)> {
        let old = self.dev.profile.replace(on.then(|| Profile {
            last: Instant::now(),
            totals: BTreeMap::new(),
        }));
        old.map(|p| p.totals.into_iter().map(|(k, (t, n))| (k, t, n)).collect())
            .unwrap_or_default()
    }
    /// Start or stop event tracing. Stopping waits for the stream and returns
    /// each operation's device milliseconds in launch order. Events add no host wait.
    pub fn trace(&self, on: bool) -> Res<Vec<(String, f32)>> {
        let d = &self.dev;
        let mut out = Vec::new();
        if let Some(events) = d.trace.replace(None) {
            d.stream.synchronize().map_err(err)?;
            for pair in events.windows(2) {
                out.push((pair[1].0.clone(), pair[0].1.elapsed_ms(&pair[1].1).map_err(err)?));
            }
        }
        if on {
            let event = d.stream.context().new_event(Some(sys::CUevent_flags::CU_EVENT_DEFAULT)).map_err(err)?;
            event.record(&d.stream).map_err(err)?;
            d.trace.replace(Some(vec![("start".to_owned(), event)]));
        }
        Ok(out)
    }
    fn loss_scale(&self) -> f32 {
        if self.dev.half { 1024. } else { 1. }
    }

    /// Retain the intermediates only when a backward pass will consume them.
    fn forward_trunk(
        &self,
        cells: &CudaSlice<u32>,
        ctx: &Raw,
        b: usize,
        offset: Option<&Raw>,
        training: bool,
    ) -> Res<Trunk> {
        self.forward_trunk_private(cells,ctx,b,offset,training,None)
    }

    fn forward_trunk_private(&self, cells: &CudaSlice<u32>, ctx: &Raw, b: usize,
        offset: Option<&Raw>, training: bool, extra: Option<&Raw>) -> Res<Trunk> {
        if (self.spec.head == Head::LeafV2) != extra.is_some() {
            return Err("leaf-v2 needs both oriented rack inputs".into());
        }
        let d = &self.dev;
        d.begin_batch();
        // FP16 sums are for the leaf critic's inference forward, the one that was measured.
        let infer = !training && matches!(self.spec.head, Head::Leaf | Head::LeafV2);
        let c = self.spec.width;
        let n = b * 225;
        if offset.is_some_and(|o| !self.spec.square || o.len() != b * c) {
            return Err("a stem offset needs the sq stem and one width vector per board".into());
        }
        let mut at = 0;
        let mut x = None;
        let mut features = None;
        let mut stem_norm = None;
        if self.spec.square {
            let width = self.spec.square_width();
            let count = n * width;
            let mut f = d.act(count)?;
            if let Some(extra) = extra {
                launch!(d,"leaf_square_features",threads(n * 32),&(n as i32),cells,ctx,extra,&mut f);
            } else {
                launch!(d, "square_features", threads(count), &(count as i32), cells, ctx, &mut f);
            }
            let mut y = d.mm(n, width, c, false, false, Op::Act(&f), Op::Weight(&self.p[0]), 1.)?;
            let mut context = d.mm(b, 64, c, false, false, Op::Real(ctx), Op::Weight(&self.p[1]), 1.)?;
            if let Some(extra) = offset {
                launch!(
                    d,
                    "accumulate",
                    threads(b * c),
                    &((b * c) as i32),
                    extra,
                    &mut context
                );
            }
            // The context and position terms join the stream inside the first norm.
            let gain = &self.p[self.spec.offsets()[0]].w;
            let mut normed = d.act(n * c)?;
            let mut inv = d.alloc(n)?;
            launch!(d, "stem_norm", norm_rows(n, 0), &(c as i32), &(n as i32), &context,
                &self.p[2].w, gain, &mut y, &mut normed, &mut inv);
            stem_norm = Some((normed, inv));
            features = training.then_some(f);
            x = Some(y);
            at = 3;
        }
        if self.spec.public {
            let count = n * PUBLIC;
            let mut f = d.act(count)?;
            launch!(
                d,
                "public_features",
                threads(count),
                &(count as i32),
                cells,
                &mut f
            );
            let mut y = d.mm(n, PUBLIC, c, false, false, Op::Act(&f), Op::Weight(&self.p[0]), 1.)?;
            launch!(
                d,
                "position_add",
                threads(n * c),
                &((n * c) as i32),
                &(c as i32),
                &self.p[1].w,
                &mut y
            );
            features = training.then_some(f);
            x = Some(y);
            stem_norm = None;
            at = 2;
        }
        let mut lane = None;
        if self.spec.lane {
            let w = &self.p[at..];
            let rows = b * 30;
            let mut xl = d.act(rows * 960)?;
            launch!(
                d,
                "lane_features",
                threads(rows * 960),
                &((rows * 960) as i32),
                cells,
                &mut xl
            );
            let raw = d.mm(rows, 960, LANE, false, false, Op::Act(&xl), Op::Weight(&w[0]), 1.)?;
            let context = d.mm(b, 64, LANE, false, false, Op::Real(ctx), Op::Weight(&w[1]), 1.)?;
            let mut h = d.act(rows * LANE)?;
            launch!(
                d,
                "lane_condition",
                threads(rows * LANE),
                &((rows * LANE) as i32),
                &(LANE as i32),
                &context,
                &raw,
                &mut h
            );
            let lines = d.mm(rows, LANE, 15 * D, false, false, Op::Act(&h), Op::Weight(&w[2]), 1.)?;
            let count = n * (D + 4);
            let mut s = d.act(count)?;
            launch!(
                d,
                "lane_join",
                threads(count),
                &(count as i32),
                &lines,
                cells,
                ctx,
                &mut s
            );
            let y = d.mm(n, D + 4, c, false, false, Op::Act(&s), Op::Weight(&w[3]), 1.)?;
            x = Some(match x {
                Some(prior) => self.residual(&prior, &y, 0, 1.)?,
                None => y,
            });
            stem_norm = None;
            lane = training.then_some((xl, h, s));
        }
        let mut x = x.ok_or("specification has no stem")?;
        let offsets = self.spec.offsets();
        let mut layers = Vec::new();
        let (mut normed, mut inv) = match stem_norm {
            Some(first) => first,
            None => d.norm(&x, &self.p[offsets[0]].w)?,
        };
        for (&sub, pair) in self.spec.subs.iter().zip(offsets.windows(2)) {
            // GEMM can add its scaled projection directly to the residual.
            // Backpropagation needs the original residual. Pooled updates
            // broadcast across squares and depthwise updates use a CUDA kernel.
            let half_delta = infer && d.half_delta(sub);
            let fold_residual = !training && d.half && d.fused_norm && !half_delta
                && matches!(sub, Sub::Ffn | Sub::Axial(_) | Sub::Full | Sub::Conv { .. });
            let destination = fold_residual.then_some(&mut *x);
            let (delta, tape) = self.sublayer(sub, pair[0], &normed, b, destination, infer)?;
            let Some(f) = delta else {
                (normed, inv) = d.norm(&x, &self.p[pair[1]].w)?;
                continue;
            };
            let layer = Layer { x, n: normed, inv, tape };
            let board = i32::from(sub == Sub::Pool);
            let scale = self.spec.scale();
            let gain = &self.p[pair[1]].w;
            if d.fused_norm {
                x = d.alloc(n*c)?;
                normed = d.act(n*c)?;
                inv = d.alloc(n)?;
                let cfg = norm_rows(n, c);
                if half_delta {
                    launch!(d, "residual_norm_half", cfg, &(c as i32), &(n as i32), &scale,
                        &layer.x, &f, gain, &mut x, &mut normed, &mut inv);
                } else {
                    launch!(d, "residual_norm", cfg, &(c as i32), &(n as i32), &board, &scale,
                        &layer.x, &f, gain, &mut x, &mut normed, &mut inv);
                }
            } else {
                x = self.residual(&layer.x, &f, board, scale)?;
                drop(f);
                if training { layers.push(layer); } else { drop(layer); }
                (normed, inv) = d.norm(&x, gain)?;
                continue;
            }
            if training { layers.push(layer); }
        }
        Ok(Trunk {
            b,
            features,
            lane,
            layers,
            last: x,
            normed,
            inv,
        })
    }
    fn residual(&self, x: &Raw, f: &Raw, board: i32, s: f32) -> Res<Buf> {
        let mut y = self.dev.alloc(x.len())?;
        launch!(
            &self.dev,
            "residual",
            threads(x.len()),
            &(x.len() as i32),
            &(self.spec.width as i32),
            &board,
            &s,
            x,
            f,
            &mut y
        );
        Ok(y)
    }
    /// `at` is the sublayer's first parameter. `infer` admits the products with FP16 sums.
    fn sublayer(&self, sub: Sub, at: usize, normed: &Buf, b: usize, mut residual: Option<&mut Raw>, infer: bool) -> Res<(Option<Buf>, Tape)> {
        let d = &self.dev;
        let w = &self.p[at..];
        let c = self.spec.width;
        let ci = c as i32;
        let n = b * 225;
        let heads = c / 32;
        let mut project = |input: &Raw, weight: &Param, inner: usize| -> Res<Option<Buf>> {
            let a = Op::Act(input);
            let b = Op::Weight(weight);
            if let Some(out) = residual.as_deref_mut() {
                d.mm_into(n, inner, c, false, false, a, b, self.spec.scale(), 1., out)?;
                Ok(None)
            } else {
                d.mm(n, inner, c, false, false, a, b, 1.).map(Some)
            }
        };
        let (f, tape) = match sub {
            Sub::Ffn => {
                let e = self.spec.expand * c;
                // gate4_half reads the expansion as FP16.
                let half_up = infer && d.packed_ops && d.acc16.up;
                let mut gated = d.act(n * e)?;
                // On SM80 one kernel forms the 256 x 1024 expansion and gates it in registers.
                if half_up && d.fast && c == 256 && e == 512 {
                    let cfg = LaunchConfig { grid_dim: ((n.div_ceil(64) * 8) as u32, 1, 1), block_dim: (128, 1, 1), shared_mem_bytes: 0 };
                    launch!(d, "ffn_up_gate", cfg, &(n as i32), normed, &w[1].hw, &mut gated);
                    let f = project(&gated, &w[2], e)?;
                    return Ok((f, Tape::Inference));
                }
                let (input, weight) = (Op::Act(normed), Op::Weight(&w[1]));
                let up = if half_up { d.mm_half(n, c, 2 * e, input, weight)? }
                    else { d.mm(n, c, 2 * e, false, false, input, weight, 1.)? };
                if half_up {
                    launch!(d, "gate4_half", threads(n*e/4), &((n*e/4) as i32),
                        &((e/4) as i32), &up, &mut gated);
                } else if d.packed_ops {
                    launch!(d, "gate4", threads(n*e/4), &((n*e/4) as i32),
                        &((e/4) as i32), &up, &mut gated);
                } else {
                    launch!(
                        d,
                        "gate",
                        threads(n * e),
                        &((n * e) as i32),
                        &(e as i32),
                        &up,
                        &mut gated
                    );
                }
                let f = project(&gated, &w[2], e)?;
                (f, Tape::Ffn { up, gated })
            }
            Sub::Axial(sel) => {
                // axial_lane_half reads qkv as FP16 and writes no probabilities, which
                // only backpropagation reads.
                let half_qkv = infer && d.axial_lanes && d.acc16.qkv;
                let (input, weight) = (Op::Act(normed), Op::Weight(&w[1]));
                let qkv = if half_qkv { d.mm_half(n, c, 3 * c, input, weight)? }
                    else { d.mm(n, c, 3 * c, false, false, input, weight, 1.)? };
                let mut prob = d.alloc(if half_qkv { 1 } else { n * heads * 15 })?;
                let mut att = d.act(n * c)?;
                if half_qkv {
                    launch!(d, "axial_lane_half", axial_half_lanes(n, heads),
                        &ci, &sel, &qkv, &w[2].w, &mut att);
                } else if d.axial_lanes {
                    launch!(d, "axial_lane", axial_lanes(n, heads),
                        &ci, &sel, &qkv, &w[2].w, &mut prob, &mut att);
                } else {
                    launch!(d, "axial", warps(n * heads),
                        &ci, &sel, &qkv, &w[2].w, &mut prob, &mut att);
                }
                let f = project(&att, &w[3], c)?;
                (f, Tape::Axial { qkv, prob, att })
            }
            Sub::Full => {
                let qkv = d.mm(n, c, 3 * c, false, false, Op::Act(normed), Op::Weight(&w[1]), 1.)?;
                let count = b * heads;
                let mut q = d.att(n * c)?;
                let mut k = d.att(n * c)?;
                let mut v = d.att(n * c)?;
                launch!(
                    d,
                    "split_heads",
                    threads(n * c),
                    &((n * c) as i32),
                    &ci,
                    &3i32,
                    &SCALE,
                    &qkv,
                    &mut q,
                    &mut k,
                    &mut v
                );
                let mut prob = d.bmm(true, false, 225, 225, 32, &k, 32, &q, 32, 225, count)?;
                launch!(
                    d,
                    "full_softmax",
                    warps(count * 225),
                    &(heads as i32),
                    &w[2].w,
                    &mut prob
                );
                let y = d.bmm(false, false, 32, 225, 225, &v, 32, &prob, 225, 32, count)?;
                let mut att = d.act(n * c)?;
                launch!(
                    d,
                    "merge_heads",
                    threads(n * c),
                    &((n * c) as i32),
                    &ci,
                    &1i32,
                    &1f32,
                    &y,
                    &y,
                    &y,
                    &mut att
                );
                let f = project(&att, &w[3], c)?;
                (f, Tape::Full { q, k, v, prob, att })
            }
            // One cuDNN call with FP16 sums in place of the gather and the product. Its
            // FP16 output joins the stream in `residual_norm_half`.
            Sub::Conv { k: 3, act: false } if infer && d.half_delta(sub) => {
                (Some(d.conv3_half(at + 1, &w[1].hw, normed, b, c)?), Tape::Inference)
            }
            Sub::Conv { k, act } => {
                let taps = (k * k) as usize;
                let count = n * taps * c;
                let mut gathered = d.act(count)?;
                if d.packed_ops && k == 3 && !act {
                    launch!(d, "gather3x4", threads(count/4), &((count/4) as i32),
                        &((c/4) as i32), normed, &mut gathered);
                } else {
                    launch!(
                        d,
                        "gather",
                        threads(count),
                        &(count as i32),
                        &ci,
                        &k,
                        &i32::from(act),
                        normed,
                        &mut gathered
                    );
                }
                let f = project(&gathered, &w[1], taps * c)?;
                (f, Tape::Conv { gathered })
            }
            Sub::Depth(k) => {
                let mut f = d.alloc(n * c)?;
                launch!(
                    d,
                    "depthwise",
                    threads(n * c),
                    &((n * c) as i32),
                    &ci,
                    &k,
                    normed,
                    &w[1].w,
                    &mut f
                );
                (Some(f), Tape::Depth)
            }
            Sub::Pool => {
                let mut pooled = d.act(b * 2 * c)?;
                let mut arg = d.indices.take(b * c)?;
                launch!(
                    d,
                    "board_pool",
                    threads(b * c),
                    &((b * c) as i32),
                    &ci,
                    normed,
                    &mut pooled,
                    &mut arg
                );
                let f = d.mm(b, 2 * c, c, false, false, Op::Act(&pooled), Op::Weight(&w[1]), 1.)?;
                (Some(f), Tape::Pool { pooled, arg })
            }
        };
        Ok((f, tape))
    }
    /// Per-square readout logits.
    fn logits(&self, t: &Trunk) -> Res<Buf> {
        let head = &self.p[self.p.len() - 1];
        let (n, c) = (t.b * 225, self.spec.width);
        self.dev
            .mm(n, c, self.spec.channels(), false, false, Op::Act(&t.normed), Op::Weight(head), 1.)
    }

    /// Parameter gradients, then the derivative at the `sq` stem output summed over
    /// each board's squares, which is the derivative of a stem offset.
    fn backward(&self, t: Trunk, dz: &Raw, ctx: &Raw) -> Res<(Vec<Buf>, Option<Buf>)> {
        let (n,c) = (t.b * 225,self.spec.width);
        let outputs = self.spec.channels();
        let dz = self.dev.operand(Op::Real(dz), n * outputs)?;
        let dz = Op::Act(dz.get());
        let grad = self.dev.mm(c,n,outputs,true,false,Op::Act(&t.normed),dz,1.)?;
        let dn = self.dev.mm(n,outputs,c,false,true,dz,Op::Weight(self.p.last().unwrap()),1.)?;
        let (mut grads,stem) = self.backward_tokens(t,ctx,&dn)?;
        grads.push(grad);
        Ok((grads,stem))
    }

    fn backward_tokens(&self, t: Trunk, ctx: &Raw, dn: &Raw) -> Res<(Vec<Buf>, Option<Buf>)> {
        let d = &self.dev;
        let c = self.spec.width;
        let ci = c as i32;
        let b = t.b;
        let n = b * 225;
        let heads = c / 32;
        let s = self.spec.scale();
        let offsets = self.spec.offsets();
        let head = offsets[offsets.len() - 1];
        let mut g: Vec<Option<Buf>> = (0..=head).map(|_| None).collect();
        let mut dx = d.zeros(n * c)?;
        g[head] = Some(d.norm_back(&t.last, &self.p[head].w, &t.inv, dn, &mut dx)?);
        let subs = self.spec.subs.iter().zip(&offsets[..self.spec.subs.len()]);
        for (layer, (&sub, &j)) in t.layers.into_iter().zip(subs).rev() {
            let w = &self.p[j..];
            let normed = Op::Act(&layer.n);
            // The stream derivative as a product operand, shared by this sublayer.
            let held = d.operand(Op::Real(&dx), n * c)?;
            let dxo = Op::Act(held.get());
            let dn = match layer.tape {
                Tape::Ffn { up, gated } => {
                    let e = self.spec.expand * c;
                    g[j + 2] = Some(d.mm(e, n, c, true, false, Op::Act(&gated), dxo, s)?);
                    let dg = d.mm(n, c, e, false, true, dxo, Op::Weight(&w[2]), s)?;
                    let mut du = d.act(n * 2 * e)?;
                    if d.packed_ops {
                        launch!(d, "gate_back4", threads(n*e/4), &((n*e/4) as i32),
                            &((e/4) as i32), &up, &dg, &mut du);
                    } else {
                        launch!(
                            d,
                            "gate_back",
                            threads(n * e),
                            &((n * e) as i32),
                            &(e as i32),
                            &up,
                            &dg,
                            &mut du
                        );
                    }
                    g[j + 1] = Some(d.mm(c, n, 2 * e, true, false, normed, Op::Act(&du), 1.)?);
                    d.mm(n, 2 * e, c, false, true, Op::Act(&du), Op::Weight(&w[1]), 1.)?
                }
                Tape::Axial { qkv, prob, att } => {
                    let Sub::Axial(sel) = sub else { unreachable!() };
                    g[j + 3] = Some(d.mm(c, n, c, true, false, Op::Act(&att), dxo, s)?);
                    let da = d.mm(n, c, c, false, true, dxo, Op::Weight(&w[3]), s)?;
                    let mut dq = d.act(n * 3 * c)?;
                    let mut ds = d.alloc(n * heads * 15)?;
                    if d.axial_lanes {
                        launch!(d, "axial_lane_back", axial_lanes(n, heads),
                            &ci, &sel, &qkv, &prob, &att, &da, &mut dq, &mut ds);
                    } else {
                        launch!(d, "axial_query", warps(n * heads),
                            &ci, &sel, &qkv, &prob, &att, &da, &mut dq, &mut ds);
                        launch!(d, "axial_key", warps(n * heads),
                            &ci, &sel, &qkv, &prob, &da, &ds, &mut dq);
                    }
                    let mut db = d.alloc(heads * 29)?;
                    launch!(
                        d,
                        "axial_bias",
                        warps(heads * 29),
                        &(n as i32),
                        &ci,
                        &sel,
                        &ds,
                        &mut db
                    );
                    g[j + 2] = Some(db);
                    g[j + 1] = Some(d.mm(c, n, 3 * c, true, false, normed, Op::Act(&dq), 1.)?);
                    d.mm(n, 3 * c, c, false, true, Op::Act(&dq), Op::Weight(&w[1]), 1.)?
                }
                Tape::Full { q, k, v, prob, att } => {
                    let count = b * heads;
                    g[j + 3] = Some(d.mm(c, n, c, true, false, Op::Act(&att), dxo, s)?);
                    let da = d.mm(n, c, c, false, true, dxo, Op::Weight(&w[3]), s)?;
                    let mut dy = d.att(n * c)?;
                    let mut unused = d.alloc(1)?;
                    let mut unused2 = d.alloc(1)?;
                    launch!(
                        d,
                        "split_heads",
                        threads(n * c),
                        &((n * c) as i32),
                        &ci,
                        &1i32,
                        &1f32,
                        &da,
                        &mut dy,
                        &mut unused,
                        &mut unused2
                    );
                    let dv = d.bmm(false, true, 32, 225, 225, &dy, 32, &prob, 225, 32, count)?;
                    let mut ds = d.bmm(true, false, 225, 225, 32, &v, 32, &dy, 32, 225, count)?;
                    launch!(d, "full_softmax_back", warps(count * 225), &prob, &mut ds);
                    let mut db = d.alloc(heads * 841)?;
                    launch!(
                        d,
                        "full_bias",
                        warps(heads * 841),
                        &(b as i32),
                        &(heads as i32),
                        &ds,
                        &mut db
                    );
                    g[j + 2] = Some(db);
                    let dq = d.bmm(false, false, 32, 225, 225, &k, 32, &ds, 225, 32, count)?;
                    let dk = d.bmm(false, true, 32, 225, 225, &q, 32, &ds, 225, 32, count)?;
                    let mut dqkv = d.act(n * 3 * c)?;
                    launch!(
                        d,
                        "merge_heads",
                        threads(n * 3 * c),
                        &((n * 3 * c) as i32),
                        &ci,
                        &3i32,
                        &SCALE,
                        &dq,
                        &dk,
                        &dv,
                        &mut dqkv
                    );
                    g[j + 1] = Some(d.mm(c, n, 3 * c, true, false, normed, Op::Act(&dqkv), 1.)?);
                    d.mm(n, 3 * c, c, false, true, Op::Act(&dqkv), Op::Weight(&w[1]), 1.)?
                }
                Tape::Conv { gathered } => {
                    let Sub::Conv { k, act } = sub else { unreachable!() };
                    let taps = (k * k) as usize;
                    g[j + 1] = Some(d.mm(taps * c, n, c, true, false, Op::Act(&gathered), dxo, s)?);
                    drop(gathered);
                    let dg = d.mm(n, c, taps * c, false, true, dxo, Op::Weight(&w[1]), s)?;
                    let mut dn = d.alloc(n * c)?;
                    if d.packed_ops && k == 3 && !act {
                        launch!(d, "ungather3x4", threads(n*c/4), &((n*c/4) as i32),
                            &((c/4) as i32), &dg, &mut dn);
                    } else {
                        launch!(
                            d,
                            "ungather",
                            threads(n * c),
                            &((n * c) as i32),
                            &ci,
                            &k,
                            &i32::from(act),
                            &layer.n,
                            &dg,
                            &mut dn
                        );
                    }
                    dn
                }
                Tape::Inference => unreachable!("an inference forward has no backward pass"),
                Tape::Depth => {
                    let Sub::Depth(k) = sub else { unreachable!() };
                    let taps = w[1].w.len() / c;
                    let mut dw = d.alloc(taps * c)?;
                    launch!(
                        d,
                        "depthwise_grad",
                        warps(taps * c),
                        &(n as i32),
                        &ci,
                        &k,
                        &s,
                        &layer.n,
                        &dx,
                        &mut dw
                    );
                    g[j + 1] = Some(dw);
                    let mut dn = d.alloc(n * c)?;
                    launch!(
                        d,
                        "depthwise_back",
                        threads(n * c),
                        &((n * c) as i32),
                        &ci,
                        &k,
                        &s,
                        &dx,
                        &w[1].w,
                        &mut dn
                    );
                    dn
                }
                Tape::Pool { pooled, arg } => {
                    let mut dp = d.alloc(b * c)?;
                    launch!(
                        d,
                        "board_sum",
                        threads(b * c),
                        &((b * c) as i32),
                        &ci,
                        &s,
                        &dx,
                        &mut dp
                    );
                    g[j + 1] = Some(d.mm(2 * c, b, c, true, false, Op::Act(&pooled), Op::Real(&dp), 1.)?);
                    let dpooled = d.mm(b, c, 2 * c, false, true, Op::Real(&dp), Op::Weight(&w[1]), 1.)?;
                    let mut dn = d.alloc(n * c)?;
                    launch!(
                        d,
                        "board_pool_back",
                        threads(n * c),
                        &((n * c) as i32),
                        &ci,
                        &dpooled,
                        &arg,
                        &mut dn
                    );
                    dn
                }
            };
            drop(held);
            g[j] = Some(d.norm_back(&layer.x, &w[0].w, &layer.inv, &dn, &mut dx)?);
        }
        let held = d.operand(Op::Real(&dx), n * c)?;
        let dxo = Op::Act(held.get());
        let mut at = 0;
        let mut stem = None;
        if let Some(f) = &t.features {
            let width = if self.spec.public { PUBLIC } else { self.spec.square_width() };
            g[0] = Some(d.mm(width, n, c, true, false, Op::Act(f), dxo, 1.)?);
            if !self.spec.public {
                let mut dc = d.alloc(b * c)?;
                launch!(
                    d,
                    "board_sum",
                    threads(b * c),
                    &((b * c) as i32),
                    &ci,
                    &1f32,
                    &dx,
                    &mut dc
                );
                g[1] = Some(d.mm(64, b, c, true, false, Op::Real(ctx), Op::Real(&dc), 1.)?);
                stem = Some(dc);
            }
            let mut dp = d.alloc(225 * c)?;
            launch!(
                d,
                "position_sum",
                threads(225 * c),
                &((225 * c) as i32),
                &ci,
                &(b as i32),
                &dx,
                &mut dp
            );
            at = if self.spec.public { 2 } else { 3 };
            g[at - 1] = Some(dp);
        }
        if let Some((xl, h, sq)) = &t.lane {
            let w = &self.p[at..];
            let rows = b * 30;
            g[at + 3] = Some(d.mm(D + 4, n, c, true, false, Op::Act(sq), dxo, 1.)?);
            let ds = d.mm(n, c, D + 4, false, true, dxo, Op::Weight(&w[3]), 1.)?;
            let count = rows * 15 * D;
            let mut dl = d.act(count)?;
            launch!(
                d,
                "lane_unjoin",
                threads(count),
                &(count as i32),
                sq,
                &ds,
                &mut dl
            );
            g[at + 2] = Some(d.mm(LANE, rows, 15 * D, true, false, Op::Act(h), Op::Act(&dl), 1.)?);
            let raw = d.mm(rows, 15 * D, LANE, false, true, Op::Act(&dl), Op::Weight(&w[2]), 1.)?;
            let mut dh = d.act(rows * LANE)?;
            launch!(
                d,
                "lane_mask",
                threads(rows * LANE),
                &((rows * LANE) as i32),
                h,
                &raw,
                &mut dh
            );
            let mut dc = d.alloc(b * LANE)?;
            launch!(
                d,
                "lane_sum",
                threads(b * LANE),
                &((b * LANE) as i32),
                &(LANE as i32),
                &dh,
                &mut dc
            );
            g[at + 1] = Some(d.mm(64, b, LANE, true, false, Op::Real(ctx), Op::Real(&dc), 1.)?);
            g[at] = Some(d.mm(960, rows, LANE, true, false, Op::Act(xl), Op::Act(&dh), 1.)?);
        }
        Ok((g.into_iter().map(Option::unwrap).collect(), stem))
    }

    fn update(&mut self, grads: &[Buf], lr: f32) -> Res<()> {
        let unscale = 1. / self.loss_scale();
        let unscale = if self.spec.head == Head::LeafV2 {
            self.dev.clipped_unscale(grads, unscale)?
        } else {
            unscale
        };
        self.apply_update(grads, lr, unscale, None)
    }

    fn apply_update(&mut self, grads: &[Buf], lr: f32, unscale: f32, clip: Option<&Raw>) -> Res<()> {
        self.step += 1;
        let c1 = 1. / (1. - 0.9f32.powi(self.step));
        let c2 = 1. / (1. - 0.999f32.powi(self.step));
        let ema = self.ema.min((self.step - 1) as f32 / (self.step + 1) as f32);
        Self::update_group(&self.dev, &mut self.p[..grads.len()], grads, lr, c1, c2, ema, unscale, self.weight_decay, clip)
    }
    fn update_group(dev: &Device, params: &mut [Param], grads: &[Buf], lr: f32, c1: f32, c2: f32, ema: f32, unscale:f32, weight_decay:f32, clip: Option<&Raw>) -> Res<()> {
        if dev.half && params.iter().any(|p| p.hw.len() != p.w.len().div_ceil(2)) {
            return Err("missing FP16 weight copies".into());
        }
        // Keep the CUDA read guard alive through every launch using this pointer.
        let clip_guard = clip.map(|f| f.device_ptr(&dev.stream));
        let clip_ptr = clip_guard.as_ref().map_or(0, |(ptr, _)| *ptr);
        for (p, g) in params.iter_mut().zip(grads) {
            let decay = if p.decay { weight_decay } else { 0. };
            launch!(
                dev,
                "adam",
                threads(g.len()),
                &(g.len() as i32),
                &lr,
                &c1,
                &c2,
                &decay,
                &ema,
                &unscale,
                &clip_ptr,
                g,
                &mut p.w,
                &mut p.m,
                &mut p.v,
                &mut p.ema,
                &mut p.hw
            );
        }
        dev.weights_changed();
        Ok(())
    }
    /// Exchange the trained weights with their running average.
    pub fn swap_average(&mut self) -> Res<()> {
        for p in &mut self.p {
            std::mem::swap(&mut p.w, &mut p.ema);
        }
        self.refresh()
    }

    fn pack(&self, roots: &[Root]) -> Res<(Vec<u32>, Vec<f32>, Vec<u16>, Vec<f32>, usize)> {
        let per = match self.spec.head {
            Head::Moves => 1,
            Head::Boards => 2,
            Head::ResponseControl | Head::ResponseAfter | Head::Response | Head::Channels | Head::Distribution | Head::Leaf | Head::LeafV2 => return Err("a channel readout has no built-in target".into()),
        };
        let mut cells = Vec::with_capacity(roots.len() * per * 675);
        let mut ctx = Vec::with_capacity(roots.len() * per * 64);
        let mut packed = Vec::with_capacity(roots.len() * 14);
        let mut target = Vec::with_capacity(roots.len());
        for r in roots {
            if r.boards.len() != per || !r.gap.is_finite() {
                return Err("root does not match the readout".into());
            }
            for q in r.boards {
                cells.extend(q.cells.as_flattened());
                ctx.extend(q.context);
            }
            for a in r.actions {
                packed.extend(if per == 1 { slots(a, &r.boards[0])? } else { [0; 7] });
            }
            target.push(r.gap);
        }
        Ok((cells, ctx, packed, target, per))
    }
    pub fn upload(&self, roots: &[Root]) -> Res<Dataset> {
        let (cells, ctx, packed, target, per) = self.pack(roots)?;
        if roots.is_empty() || cells.len() > i32::MAX as usize {
            return Err("dataset is empty or exceeds the device index range".into());
        }
        let s = &self.dev.stream;
        Ok(Dataset {
            cells: s.clone_htod(&cells).map_err(err)?,
            ctx: s.clone_htod(&ctx).map_err(err)?,
            slots: s.clone_htod(&packed).map_err(err)?,
            target: s.clone_htod(&target).map_err(err)?,
            per,
            len: roots.len(),
        })
    }
    /// Gather a batch on the device, run the trunk and readout, and optionally update.
    fn batch(
        &mut self,
        data: &Dataset,
        order: &[i32],
        lr: Option<f32>,
        audit: Option<&mut Vec<Vec<f32>>>,
    ) -> Res<Vec<f32>> {
        let roots = order.len();
        if !(1..=512).contains(&roots) || !order.iter().all(|&i| i >= 0 && (i as usize) < data.len)
        {
            return Err("invalid batch".into());
        }
        let d = &self.dev;
        let per = data.per;
        let b = roots * per;
        let index = d.indices.upload(order)?;
        let mut cells = d.packed_cells.take(b * 675)?;
        let mut ctx = d.alloc(b * 64)?;
        let mut packed = d.packed_slots.take(roots * 14)?;
        let mut target = d.alloc(roots)?;
        launch!(
            d,
            "gather_roots",
            threads(b * 675),
            &(roots as i32),
            &(per as i32),
            &index,
            &data.cells,
            &data.ctx,
            &data.slots,
            &data.target,
            &mut cells,
            &mut ctx,
            &mut packed,
            &mut target
        );
        let training = lr.is_some() || audit.is_some();
        let t = self.forward_trunk(&cells, &ctx, b, None, training)?;
        let z = self.logits(&t)?;
        let mut pred = d.alloc(roots)?;
        let mut dz = if training {
            d.zeros(z.len())?
        } else {
            d.alloc(1)?
        };
        let scale = self.loss_scale();
        let count = roots as i32;
        let none = 0u64;
        match (per, training) {
            (1, true) => launch!(
                d,
                "danger_pairs",
                threads(roots),
                &count,
                &scale,
                &z,
                &packed,
                &target,
                &mut pred,
                &mut dz
            ),
            (1, false) => launch!(
                d,
                "danger_pairs",
                threads(roots),
                &count,
                &scale,
                &z,
                &packed,
                &target,
                &mut pred,
                &none
            ),
            (_, true) => launch!(
                d,
                "value_pairs",
                threads(roots),
                &count,
                &scale,
                &z,
                &target,
                &mut pred,
                &mut dz
            ),
            (_, false) => launch!(
                d,
                "value_pairs",
                threads(roots),
                &count,
                &scale,
                &z,
                &target,
                &mut pred,
                &none
            ),
        }
        if !training {
            return d.read(&pred);
        }
        let (grads, _) = self.backward(t, &dz, &ctx)?;
        if let Some(out) = audit {
            for g in &grads {
                out.push(d.read(g)?);
            }
        }
        if let Some(lr) = lr {
            if !(lr > 0. && lr.is_finite()) {
                return Err("invalid learning rate".into());
            }
            self.update(&grads, lr)?;
        }
        Ok(Vec::new())
    }
    /// The stream that owns every tensor of this model.
    pub fn stream(&self) -> &Arc<CudaStream> {
        &self.dev.stream
    }
    /// Factor an external loss applies to its readout derivative before `learn`.
    pub fn derivative_scale(&self) -> f32 {
        self.loss_scale()
    }
    /// Encode packed boards for a readout that lives outside this module.
    /// Returns FP32 `[boards, 225, channels]` square channels and the tape `learn` consumes.
    /// `context` holds 64 values per board. The public stem ignores them.
    pub fn encode(
        &self,
        cells: &CudaSlice<u32>,
        context: Raw,
        boards: usize,
    ) -> Res<(Raw, Encoded)> {
        self.encode_inner(cells, context, None, boards)
    }
    /// `encode` with `stem_offset`, FP32 `[boards, width]`. The `sq` stem adds each
    /// board's vector to all 225 of its squares before the first sublayer, as it adds
    /// the projected context. An offset built from private input makes the returned
    /// channels private. Reuse them only with the same private input.
    pub fn encode_with_stem_offset(
        &self,
        cells: &CudaSlice<u32>,
        context: Raw,
        stem_offset: &Raw,
        boards: usize,
    ) -> Res<(Raw, Encoded)> {
        self.encode_inner(cells, context, Some(stem_offset), boards)
    }
    fn encode_inner(
        &self,
        cells: &CudaSlice<u32>,
        context: Raw,
        offset: Option<&Raw>,
        boards: usize,
    ) -> Res<(Raw, Encoded)> {
        if cells.len() != boards * 675 || context.len() != boards * 64 {
            return Err("packed boards do not match the board count".into());
        }
        let trunk = self.forward_trunk(cells, &context, boards, offset, true)?;
        let z = self.logits(&trunk)?;
        Ok((z.into_raw(), Encoded { trunk, context }))
    }
    /// Backpropagate `d loss / d channels`, already multiplied by
    /// `derivative_scale`, and apply one AdamW step.
    pub fn learn(&mut self, encoded: Encoded, derivative: &Raw, lr: f32) -> Res<()> {
        self.learn_inner(encoded, derivative, lr).map(|_| ())
    }
    /// `learn` that also returns `d loss / d stem_offset`, FP32 `[boards, width]`.
    /// It is the derivative at the stem output summed over each board's squares, and
    /// it carries the factor of the input derivative, so divide by `derivative_scale`.
    pub fn learn_with_stem_offset(
        &mut self,
        encoded: Encoded,
        derivative: &Raw,
        lr: f32,
    ) -> Res<Raw> {
        if !self.spec.square {
            return Err("a stem offset needs the sq stem".into());
        }
        self.learn_inner(encoded, derivative, lr)?
            .map(Buffer::into_raw)
            .ok_or_else(|| "missing stem derivative".into())
    }
    fn learn_inner(&mut self, encoded: Encoded, derivative: &Raw, lr: f32) -> Res<Option<Buf>> {
        if derivative.len() != encoded.trunk.b * 225 * self.spec.channels() || !(lr > 0. && lr.is_finite()) {
            return Err("invalid external derivative or learning rate".into());
        }
        let (grads, stem) = self.backward(encoded.trunk, derivative, &encoded.context)?;
        self.update(&grads, lr)?;
        Ok(stem)
    }
    pub fn train(&mut self, data: &Dataset, order: &[i32], lr: f32) -> Res<()> {
        self.batch(data, order, Some(lr), None).map(|_| ())
    }
    /// Predicted reply-score gap in points for each listed root.
    pub fn predict(&mut self, data: &Dataset, order: &[i32]) -> Res<Vec<f32>> {
        self.batch(data, order, None, None)
    }
    /// Live admission: one before-board pass, then every legal move reads its squares.
    pub fn dangers(&self, query: &Query, actions: &[Action]) -> Res<Vec<f32>> {
        let d = &self.dev;
        if self.spec.head != Head::Moves || actions.is_empty() {
            return Err("expected a move readout and at least one action".into());
        }
        let mut packed = Vec::with_capacity(actions.len() * 7);
        for &a in actions {
            packed.extend(slots(a, query)?);
        }
        let cells = d.packed_cells.upload(query.cells.as_flattened())?;
        let ctx = d.scratch.upload(&query.context)?;
        let packed = d.packed_slots.upload(&packed)?;
        let t = self.forward_trunk(&cells, &ctx, 1, None, false)?;
        let z = self.logits(&t)?;
        let mut out = d.alloc(actions.len())?;
        launch!(
            d,
            "danger_moves",
            threads(actions.len()),
            &(actions.len() as i32),
            &z,
            &packed,
            &mut out
        );
        d.read(&out)
    }

    pub fn save(&self, path: &Path) -> Res<()> {
        let mut raw = b"CRABSP01".to_vec();
        raw.extend((self.spec.text.len() as u32).to_le_bytes());
        raw.extend(self.spec.text.as_bytes());
        for p in &self.p {
            let data = self.dev.read(&p.w)?;
            if !data.iter().all(|v| v.is_finite()) {
                return Err("nonfinite weights".into());
            }
            raw.extend(data.into_iter().flat_map(f32::to_le_bytes));
        }
        std::fs::write(path, raw).map_err(err)
    }
    /// Full optimizer state for continued training: Adam step, then per parameter
    /// the trained weights, both Adam moments and the running average.
    pub fn save_state(&self, path: &Path) -> Res<()> {
        let mut raw = b"CRABST01".to_vec();
        raw.extend((self.spec.text.len() as u32).to_le_bytes());
        raw.extend(self.spec.text.as_bytes());
        raw.extend(self.step.to_le_bytes());
        for p in &self.p {
            for buf in [&p.w, &p.m, &p.v, &p.ema] {
                let data = self.dev.read(buf)?;
                if !data.iter().all(|v| v.is_finite()) {
                    return Err("nonfinite optimizer state".into());
                }
                raw.extend(data.into_iter().flat_map(f32::to_le_bytes));
            }
        }
        std::fs::write(path, raw).map_err(err)
    }
    /// Restore a state written by `save_state` for the same spec.
    pub fn load_state(&mut self, path: &Path) -> Res<()> {
        let raw = std::fs::read(path).map_err(err)?;
        if self.restore_state(&raw)? != raw.len() {
            return Err("optimizer state size".into());
        }
        Ok(())
    }
    /// Restore from the front of `raw` and return the bytes consumed.
    fn restore_state(&mut self, raw: &[u8]) -> Res<usize> {
        if raw.len() < 16 || !raw.starts_with(b"CRABST01") {
            return Err("expected CRABST01 optimizer state".into());
        }
        let n = u32::from_le_bytes(raw[8..12].try_into().unwrap()) as usize;
        let text = std::str::from_utf8(raw.get(12..12 + n).ok_or("truncated")?).map_err(err)?;
        if text != self.spec.text {
            return Err("optimizer state spec differs from the network".into());
        }
        let step = i32::from_le_bytes(raw.get(12 + n..16 + n).ok_or("truncated")?.try_into().unwrap());
        let total: usize = self.p.iter().map(|p| 4 * p.w.len()).sum();
        let body = raw.get(16 + n..16 + n + 4 * total).ok_or("optimizer state size")?;
        if step < 0 {
            return Err("optimizer state size".into());
        }
        let mut values = body.chunks_exact(4).map(|b| f32::from_le_bytes(b.try_into().unwrap()));
        for p in &mut self.p {
            let len = p.w.len();
            for buf in [&mut p.w, &mut p.m, &mut p.v, &mut p.ema] {
                let host: Vec<f32> = values.by_ref().take(len).collect();
                if !host.iter().all(|v| v.is_finite()) {
                    return Err("nonfinite optimizer state".into());
                }
                self.dev.stream.memcpy_htod(&host, buf).map_err(err)?;
            }
        }
        self.step = step;
        self.refresh()?;
        Ok(16 + n + 4 * total)
    }
    pub fn load(path: &Path, precision: Precision) -> Res<Self> {
        Self::from_bytes(&std::fs::read(path).map_err(err)?, precision)
    }
    fn from_bytes(raw: &[u8], precision: Precision) -> Res<Self> {
        if raw.len() < 12 || !raw.starts_with(b"CRABSP01") {
            return Err("expected CRABSP01 weights".into());
        }
        let n = u32::from_le_bytes(raw[8..12].try_into().unwrap()) as usize;
        let text = std::str::from_utf8(raw.get(12..12 + n).ok_or("truncated")?).map_err(err)?;
        let spec = Spec::parse(text)?;
        let weights = &raw[12 + n..];
        if weights.len() != 4 * spec.parameters() {
            return Err("checkpoint size".into());
        }
        let mut net = Self::new(&spec, 0, precision)?;
        let mut values = weights
            .chunks_exact(4)
            .map(|b| f32::from_le_bytes(b.try_into().unwrap()));
        for p in &mut net.p {
            let host: Vec<_> = values.by_ref().take(p.w.len()).collect();
            if !host.iter().all(|v| v.is_finite()) {
                return Err("nonfinite checkpoint".into());
            }
            net.dev.stream.memcpy_htod(&host, &mut p.w).map_err(err)?;
            net.dev.stream.memcpy_htod(&host, &mut p.ema).map_err(err)?;
        }
        net.refresh()?;
        Ok(net)
    }
}

/// Measured device limits that bound every trunk on this workstation.
pub mod roofline {
    use super::*;
    /// Seconds per call of an empty kernel, with and without a wait after each launch.
    pub fn launch_overhead(repeats: usize) -> Res<[f64; 2]> {
        let d = Device::new(Precision::F32)?;
        let mut out = [0.; 2];
        for (slot, wait) in out.iter_mut().zip([false, true]) {
            d.stream.synchronize().map_err(err)?;
            let start = Instant::now();
            for _ in 0..repeats {
                launch!(&d, "noop", threads(1), &0i32);
                if wait {
                    d.stream.synchronize().map_err(err)?;
                }
            }
            d.stream.synchronize().map_err(err)?;
            *slot = start.elapsed().as_secs_f64() / repeats as f64;
        }
        Ok(out)
    }
    /// One device per operand format. Every timing follows half a second of
    /// sustained products, because an idle card clocks down within milliseconds.
    pub struct Bench(Device);
    impl Bench {
        pub fn new(p: Precision) -> Res<Self> {
            Ok(Self(Device::new(p)?))
        }
        pub fn half_attention(&self) -> bool {
            self.0.half_att
        }
        fn filled(&self, n: usize, attention: bool) -> Res<Buf> {
            let d = &self.0;
            let mut x = if attention { d.att(n)? } else { d.act(n)? };
            if attention {
                launch!(d, "fill_att", threads(n), &(n as i32), &0.01f32, &mut x);
            } else {
                launch!(d, "fill_act", threads(n), &(n as i32), &0.01f32, &mut x);
            }
            Ok(x)
        }
        /// Repeat `work` in groups of four until `seconds` have elapsed. Returns seconds per call.
        fn time(&self, seconds: f64, mut work: impl FnMut() -> Res<()>) -> Res<f64> {
            let d = &self.0;
            d.stream.synchronize().map_err(err)?;
            let start = Instant::now();
            let mut calls = 0;
            while start.elapsed().as_secs_f64() < seconds {
                for _ in 0..4 {
                    work()?;
                }
                calls += 4;
                d.stream.synchronize().map_err(err)?;
            }
            Ok(start.elapsed().as_secs_f64() / calls as f64)
        }
        pub fn warm(&self) -> Res<()> {
            self.gemm(14400, 256, 256, 0.5).map(|_| ())
        }
        /// Seconds for one `rows x inner` by `inner x cols` product into a reused output.
        pub fn gemm(&self, rows: usize, inner: usize, cols: usize, seconds: f64) -> Res<f64> {
            let d = &self.0;
            let a = self.filled(rows * inner, false)?;
            let b = self.filled(inner * cols, false)?;
            let mut out = d.alloc(rows * cols)?;
            self.time(seconds, || {
                d.mm_into(rows, inner, cols, false, false, Op::Act(&a), Op::Act(&b), 1., 0., &mut out)
            })
        }
        /// Bytes per second moved by a device copy of `n` floats (read plus write).
        pub fn bandwidth(&self, n: usize, seconds: f64) -> Res<f64> {
            let d = &self.0;
            let x = d.zeros(n)?;
            let mut y = d.zeros(n)?;
            let each = self.time(seconds, || {
                launch!(d, "copy", threads(n), &(n as i32), &x, &mut y);
                Ok(())
            })?;
            Ok(8. * n as f64 / each)
        }
        /// Scores and values of `count` attention heads over 225 squares:
        /// seconds for the two batched products, then for the softmax kernel.
        pub fn attention(&self, count: usize, seconds: f64) -> Res<[f64; 2]> {
            let d = &self.0;
            let q = self.filled(count * 7200, true)?;
            let bias = d.zeros(841)?;
            let mut prob = d.bmm(true, false, 225, 225, 32, &q, 32, &q, 32, 225, count)?;
            let products = self.time(seconds, || {
                let s = d.bmm(true, false, 225, 225, 32, &q, 32, &q, 32, 225, count)?;
                d.bmm(false, false, 32, 225, 225, &q, 32, &s, 225, 32, count)?;
                Ok(())
            })?;
            let softmax = self.time(seconds, || {
                launch!(d, "full_softmax", warps(count * 225), &1i32, &bias, &mut prob);
                Ok(())
            })?;
            Ok([products, softmax])
        }
        /// Median seconds for one small synchronized product after the device idles `gap`.
        pub fn wake(&self, gap: std::time::Duration, trials: usize) -> Res<f64> {
            let d = &self.0;
            let a = self.filled(225 * 256, false)?;
            let b = self.filled(256 * 256, false)?;
            let mut out = d.alloc(225 * 256)?;
            let mut seen = Vec::new();
            for _ in 0..trials {
                std::thread::sleep(gap);
                let start = Instant::now();
                d.mm_into(225, 256, 256, false, false, Op::Act(&a), Op::Act(&b), 1., 0., &mut out)?;
                d.stream.synchronize().map_err(err)?;
                seen.push(start.elapsed().as_secs_f64());
            }
            seen.sort_by(f64::total_cmp);
            Ok(seen[seen.len() / 2])
        }
    }
}
