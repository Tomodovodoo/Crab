use super::{INPUT, OUTPUT, Observation};
use crate::fixture::Rng;
use cudarc::{
    cublas::{CudaBlas, result, sys::*},
    driver::*,
};
use std::{fs, path::Path, sync::Arc};
type Res<T> = Result<T, String>;
type Buf = CudaSlice<f32>;
type Half = CudaSlice<u16>;
fn err(x: impl std::fmt::Debug) -> String {
    format!("{x:?}")
}
macro_rules! launch {($d:expr,$name:literal,$cfg:expr,$($arg:expr),+)=>{{
    let f=$d.module.load_function($name).map_err(err)?;
    let cfg=$cfg;let mut call=$d.stream.launch_builder(&f);$(let arg=$arg;call.arg(arg);)+
    unsafe{call.launch(cfg)}.map_err(|e|format!("{}: {e:?}",$name))?;
}}}
fn half_value(bits: u16) -> f64 {
    let exp = i32::from((bits >> 10) & 31);
    let frac = f64::from(bits & 1023) / 1024.;
    let magnitude = if exp == 0 {
        frac * 2f64.powi(-14)
    } else if exp == 31 {
        f64::NAN
    } else {
        (1. + frac) * 2f64.powi(exp - 15)
    };
    if bits >> 15 == 0 {
        magnitude
    } else {
        -magnitude
    }
}
fn threads(n: usize) -> LaunchConfig {
    LaunchConfig {
        grid_dim: ((n as u32).div_ceil(128), 1, 1),
        block_dim: (128, 1, 1),
        shared_mem_bytes: 0,
    }
}
fn warps(n: usize) -> LaunchConfig {
    LaunchConfig {
        grid_dim: (n as u32, 1, 1),
        block_dim: (32, 1, 1),
        shared_mem_bytes: 0,
    }
}
struct Device {
    stream: Arc<CudaStream>,
    module: Arc<CudaModule>,
    blas: CudaBlas,
}
impl Device {
    fn new(nonblocking: bool) -> Res<Self> {
        Self::from_source(nonblocking, include_str!("kernels.cu"))
    }
    fn from_source(nonblocking: bool, source: &str) -> Res<Self> {
        let ctx = CudaContext::new(0).map_err(err)?;
        // Every tensor and cuBLAS operation for this model uses one stream.
        if nonblocking {
            unsafe {
                ctx.disable_event_tracking();
            }
        }
        let stream = if nonblocking {
            ctx.new_stream().map_err(err)?
        } else {
            ctx.default_stream()
        };
        let module = ctx
            .load_module(cudarc::nvrtc::compile_ptx(source).map_err(err)?)
            .map_err(err)?;
        let blas = CudaBlas::new(stream.clone()).map_err(err)?;
        Ok(Self {
            stream,
            module,
            blas,
        })
    }
    /// Pageable host output may still be in flight when the CUDA copy returns.
    fn read(&self, source: &Buf) -> Res<Vec<f32>> {
        let out = self.stream.clone_dtoh(source).map_err(err)?;
        self.stream.synchronize().map_err(err)?;
        Ok(out)
    }

    fn zeros(&self, n: usize) -> Res<Buf> {
        self.stream.alloc_zeros(n).map_err(err)
    }
    fn cast(&self, x: &Buf) -> Res<Half> {
        let mut y = unsafe { self.stream.alloc::<u16>(x.len()) }.map_err(err)?;
        self.cast_into(x, &mut y)?;
        Ok(y)
    }
    fn cast_into(&self, x: &Buf, out: &mut Half) -> Res<()> {
        assert_eq!(x.len(), out.len());
        launch!(
            self,
            "halfcast",
            threads(x.len()),
            &(x.len() as i32),
            x,
            out
        );
        Ok(())
    }
    /// Row-major FP16 operands, FP32 accumulation and output. Autograd uses
    /// the rounded forward operands for both transposed products.
    fn mm(&self, r: usize, k: usize, c: usize, at: bool, bt: bool, a: &Half, b: &Half) -> Res<Buf> {
        let mut out = unsafe { self.stream.alloc::<f32>(r * c) }.map_err(err)?;
        self.mm_into(r, k, c, at, bt, a, b, &mut out)?;
        Ok(out)
    }
    fn mm_into(
        &self,
        r: usize,
        k: usize,
        c: usize,
        at: bool,
        bt: bool,
        a: &Half,
        b: &Half,
        out: &mut Buf,
    ) -> Res<()> {
        use cublasOperation_t::*;
        use cudaDataType::*;
        assert_eq!((a.len(), b.len(), out.len()), (r * k, k * c, r * c));
        {
            let (ap, _ag) = a.device_ptr(&self.stream);
            let (bp, _bg) = b.device_ptr(&self.stream);
            let (cp, _cg) = out.device_ptr_mut(&self.stream);
            unsafe {
                result::gemm_ex(
                    *self.blas.handle(),
                    if bt { CUBLAS_OP_T } else { CUBLAS_OP_N },
                    if at { CUBLAS_OP_T } else { CUBLAS_OP_N },
                    c as i32,
                    r as i32,
                    k as i32,
                    (&1f32 as *const f32).cast(),
                    bp as _,
                    CUDA_R_16F,
                    if bt { k } else { c } as i32,
                    ap as _,
                    CUDA_R_16F,
                    if at { r } else { k } as i32,
                    (&0f32 as *const f32).cast(),
                    cp as _,
                    CUDA_R_32F,
                    c as i32,
                    cublasComputeType_t::CUBLAS_COMPUTE_32F,
                    cublasGemmAlgo_t::CUBLAS_GEMM_DEFAULT_TENSOR_OP,
                )
            }
            .map_err(err)?;
        }
        Ok(())
    }
    /// Non-transposed FP16 operands, accumulation and output on the scoring stream.
    fn mm_half_into(
        &self,
        r: usize,
        k: usize,
        c: usize,
        a: &Half,
        b: &Half,
        out: &mut Half,
    ) -> Res<()> {
        use cublasOperation_t::CUBLAS_OP_N;
        use cudaDataType::CUDA_R_16F;
        assert_eq!((a.len(), b.len(), out.len()), (r * k, k * c, r * c));
        let (ap, _ag) = a.device_ptr(&self.stream);
        let (bp, _bg) = b.device_ptr(&self.stream);
        let (cp, _cg) = out.device_ptr_mut(&self.stream);
        // Compute type determines the scalar type too. 0x3c00 is binary16 one.
        unsafe {
            result::gemm_ex(
                *self.blas.handle(),
                CUBLAS_OP_N,
                CUBLAS_OP_N,
                c as i32,
                r as i32,
                k as i32,
                (&0x3c00u16 as *const u16).cast(),
                bp as _,
                CUDA_R_16F,
                c as i32,
                ap as _,
                CUDA_R_16F,
                k as i32,
                (&0u16 as *const u16).cast(),
                cp as _,
                CUDA_R_16F,
                c as i32,
                cublasComputeType_t::CUBLAS_COMPUTE_16F,
                cublasGemmAlgo_t::CUBLAS_GEMM_DEFAULT_TENSOR_OP,
            )
        }
        .map_err(err)
    }
    fn add(&self, x: &Buf, y: &mut Buf, s: f32) -> Res<()> {
        assert_eq!(x.len(), y.len());
        launch!(self, "add", threads(x.len()), &(x.len() as i32), x, y, &s);
        Ok(())
    }
    fn norm(&self, x: &Buf, gain: &Buf) -> Res<(Half, Buf)> {
        let h = gain.len();
        let n = x.len() / h;
        let mut y = self.zeros(x.len())?;
        let mut inv = self.zeros(n)?;
        launch!(
            self,
            "rms_norm",
            warps(n),
            &(h as i32),
            x,
            gain,
            &mut y,
            &mut inv
        );
        Ok((self.cast(&y)?, inv))
    }
}
struct Param {
    w: Buf,
    hw: Half,
    decay: f32,
}
#[derive(Clone, Copy, PartialEq, Eq)]
enum Architecture {
    Lane,
    Hotspot,
    Conditioned,
    Patch,
    PatchQuery,
    Searched,
    TrajectoryPatch,
    Afterfield,
    SquareField,
    PhysicalAxial,
    GreedyAxial,
}
impl Architecture {
    fn full_line(self) -> bool {
        matches!(self, Self::Searched | Self::SquareField | Self::PhysicalAxial | Self::GreedyAxial)
    }
    fn afterfield(self) -> bool {
        matches!(self, Self::Afterfield | Self::SquareField)
    }

    fn public_root(self) -> bool {
        matches!(
            self,
            Self::Searched | Self::TrajectoryPatch | Self::Afterfield | Self::SquareField
        )
    }
    fn hotspot(self) -> bool {
        self != Self::Lane
    }
    fn conditioned(self) -> bool {
        matches!(
            self,
            Self::Conditioned
                | Self::Patch
                | Self::PatchQuery
                | Self::TrajectoryPatch
                | Self::Afterfield
                | Self::Searched
                | Self::SquareField
                | Self::PhysicalAxial | Self::GreedyAxial
        )
    }
    fn patch(self) -> bool {
        matches!(
            self,
            Self::Patch | Self::PatchQuery | Self::TrajectoryPatch | Self::Afterfield
        )
    }
    fn input_mode(self) -> i32 {
        match self {
            Self::PhysicalAxial | Self::GreedyAxial => 6,
            Self::Lane => 0,
            Self::Hotspot => 1,
            Self::Conditioned => 2,
            Self::Patch | Self::PatchQuery => 3,
            Self::Searched | Self::SquareField => 4,
            Self::TrajectoryPatch | Self::Afterfield => 5,
        }
    }
    fn side(self) -> i32 {
        if self.patch() { 5 } else { 15 }
    }
    fn attention_mode(self, layer: usize) -> i32 {
        (layer & 1) as i32 + 2 * i32::from(self.full_line())
    }
    fn pool_width(self, h: usize) -> usize {
        if self == Self::GreedyAxial { return (h + h / 32).next_multiple_of(8); }
        if self == Self::SquareField {
            // Disjoint output columns for values, attention weights and four spatial logits.
            return (h + h / 32 + 4).next_multiple_of(8);
        }
        if matches!(
            self,
            Self::PatchQuery | Self::TrajectoryPatch | Self::Afterfield | Self::Searched | Self::PhysicalAxial | Self::GreedyAxial
        ) {
            h + h / 32
        } else {
            h
        }
    }
}
struct Upload {
    cells: PinnedHostSlice<u32>,
    context: PinnedHostSlice<f32>,
}
pub struct Model {
    uploads: std::sync::Mutex<[Option<Upload>; 2]>,
    dev: Device,
    p: Vec<Param>,
    pub width: usize,
    pub blocks: usize,
    pub calibration: [[f32; 2]; 2],
    spread_footprint_weight: f32,
    legacy_header: bool,
    kind: Architecture,
}
struct Moment {
    m: Buf,
    v: Buf,
    ema: Buf,
}
pub struct Optimizer {
    states: Vec<Moment>,
    step: i32,
}
/// FP32 gradients survive physical microbatches. The caller supplies output
/// derivatives normalized over the actual effective batch, including its tail.
pub struct Accumulator(Vec<Buf>);
#[path = "greedy_leaf.rs"]
pub mod greedy_leaf;
#[path = "physical_axial.rs"]
mod physical_axial;
pub use physical_axial::AxialFields;
#[path = "physical_lines.rs"]
mod physical_lines;
pub use physical_lines::PhysicalLines;
#[path = "afterfield.rs"]
mod afterfield;
#[path = "objective_geometry.rs"]
mod objective_geometry;
#[path = "paired.rs"]
mod paired;
pub use paired::PairedCorpus;
#[path = "frozen.rs"]
mod frozen;
pub use frozen::{Frozen, SearchedScorer};
fn layout(h: usize, l: usize) -> Vec<(usize, usize)> {
    let mut s = vec![(INPUT, h)];
    for _ in 0..l {
        s.extend([
            (0, h),
            (h, 3 * h),
            (0, h / 32 * 15),
            (h, h),
            (0, h),
            (h, 10 * h),
            (5 * h, h),
        ]);
    }
    s.push((h, OUTPUT));
    s
}
fn architecture(h: usize, l: usize, kind: Architecture) -> Vec<(usize, usize)> {
    let mut shapes = layout(h, l);
    if matches!(kind, Architecture::PhysicalAxial | Architecture::GreedyAxial) { shapes[0].0 = 256; }
    if kind.full_line() {
        for layer in 0..l {
            shapes[3 + 7 * layer].1 = h / 32 * 29;
        }
        let head = shapes.len() - 1;
        shapes.splice(head..head, std::iter::repeat_n((128, 2 * h), l));
    }
    if kind.patch() {
        shapes[0].0 *= 9;
    }
    if kind.conditioned() {
        let i = shapes.len() - 1;
        shapes.splice(i..i, [(h, kind.pool_width(h)), (128, 2 * h)]);
    }
    if kind.hotspot() {
        shapes.insert(shapes.len() - 1, (h, 2 * h));
    }
    shapes
}
struct Checkpoint<'a> {
    kind: Architecture,
    width: usize,
    blocks: usize,
    calibration: Option<[[f32; 2]; 2]>,
    weights: &'a [u8],
}

impl<'a> Checkpoint<'a> {
    fn parse(raw: &'a [u8]) -> Res<Self> {
        let (kind, header) = match raw.get(..8) {
            Some(b"CRABLN01") => (Architecture::Lane, 16),
            Some(b"CRABLN02") => (Architecture::Lane, 32),
            Some(b"CRABHT01") => (Architecture::Hotspot, 32),
            Some(b"CRABHT02") => (Architecture::Conditioned, 32),
            Some(b"CRABPT01") => (Architecture::Patch, 32),
            Some(b"CRABPT02") => (Architecture::PatchQuery, 32),
            Some(b"CRABGL01") => (Architecture::GreedyAxial, 32),
            Some(b"CRABPX04") => (Architecture::PhysicalAxial, 32),
            Some(b"CRABAF02") => (Architecture::SquareField, 32),
            Some(b"CRABAF01") => (Architecture::Afterfield, 32),
            Some(b"CRABTV02") => (Architecture::TrajectoryPatch, 32),
            Some(b"CRABAX01" | b"CRABTV01") => (Architecture::Searched, 32),
            _ => return Err("invalid checkpoint".into()),
        };
        if raw.len() < header {
            return Err("truncated checkpoint".into());
        }
        let field = |i| u32::from_le_bytes(raw[i..i + 4].try_into().unwrap()) as usize;
        let (width, blocks) = (field(8), field(12));
        validate_shape(width, blocks)?;
        let n: usize = architecture(width, blocks, kind)
            .iter()
            .map(|&(k, c)| k.max(1) * c)
            .sum();
        if raw.len() != header + n * 4 {
            return Err("checkpoint size".into());
        }
        let mut calibration = None;
        if header == 32 {
            let mut ab = [[0.; 2]; 2];
            for (c, v) in ab.iter_mut().flatten().zip(raw[16..32].chunks_exact(4)) {
                *c = f32::from_le_bytes(v.try_into().unwrap());
                if !c.is_finite() {
                    return Err("invalid calibration".into());
                }
            }
            calibration = Some(ab);
        }
        let parsed = Self {
            kind,
            width,
            blocks,
            calibration,
            weights: &raw[header..],
        };
        if !parsed.values().all(f32::is_finite) {
            return Err("nonfinite checkpoint".into());
        }
        Ok(parsed)
    }

    fn values(&self) -> impl Iterator<Item = f32> + '_ {
        self.weights
            .chunks_exact(4)
            .map(|v| f32::from_le_bytes(v.try_into().unwrap()))
    }
}

fn validate_shape(h: usize, l: usize) -> Res<()> {
    if h % 32 != 0 || !(32..=256).contains(&h) || !(1..=12).contains(&l) {
        return Err("invalid width/depth".into());
    }
    Ok(())
}
struct Layer {
    film: Option<(Buf, Buf)>,
    input: Buf,
    n1: Half,
    inv1: Buf,
    qkv: Buf,
    p: Buf,
    att: Buf,
    att16: Half,
    mid: Buf,
    n2: Half,
    inv2: Buf,
    up: Buf,
    gated: Half,
}
struct HotspotTape {
    trunk: Option<(Half, Half)>,
    tokens: Buf,
    probabilities: Buf,
    pool: Buf,
    pool_half: Half,
    projection: Buf,
}
struct Tape {
    public_context: Option<Half>,
    input: Half,
    layers: Vec<Layer>,
    pooled: Half,
    hot: Option<HotspotTape>,
    b: usize,
}
impl Model {
    pub fn new(h: usize, l: usize, seed: u64) -> Res<Self> {
        Self::construct(h, l, seed, Architecture::Lane)
    }
    pub fn integrated(h: usize, l: usize, seed: u64) -> Res<Self> {
        Self::construct(h, l, seed, Architecture::Conditioned)
    }
    pub fn patch(h: usize, l: usize, seed: u64) -> Res<Self> {
        Self::construct(h, l, seed, Architecture::Patch)
    }
    pub fn patch_query(h: usize, l: usize, seed: u64) -> Res<Self> {
        Self::construct(h, l, seed, Architecture::PatchQuery)
    }
    /// Full 15-square attention, learned per-block conditioning and independent pooling logits.
    pub fn searched(h: usize, l: usize, seed: u64) -> Res<Self> {
        Self::construct(h, l, seed, Architecture::Searched)
    }

    pub fn square_field(h: usize, l: usize, seed: u64) -> Res<Self> {
        Self::construct(h, l, seed, Architecture::SquareField)
    }
    pub fn afterfield(h: usize, l: usize, seed: u64) -> Res<Self> {
        Self::construct(h, l, seed, Architecture::Afterfield)
    }

    pub fn trajectory_patch(h: usize, l: usize, seed: u64) -> Res<Self> {
        Self::construct(h, l, seed, Architecture::TrajectoryPatch)
    }

    fn construct(h: usize, l: usize, seed: u64, kind: Architecture) -> Res<Self> {
        Self::construct_on(h, l, seed, kind, kind.patch())
    }

    fn construct_on(h: usize, l: usize, seed: u64, kind: Architecture, capture: bool) -> Res<Self> {
        validate_shape(h, l)?;
        let mut rng = Rng::new(seed);
        let dev = if kind == Architecture::GreedyAxial {
            Device::from_source(true, concat!(include_str!("kernels.cu"), "\n", include_str!("greedy_leaf.cu"), "\n", include_str!("greedy_leaf_train.cu"), "\n", include_str!("greedy_leaf_half.cu")))?
        } else if kind == Architecture::PhysicalAxial {
            Device::from_source(true, concat!(include_str!("kernels.cu"), "\n", include_str!("physical_lines.cu"), "\n", include_str!("physical_axial.cu")))?
        } else { Device::new(capture)? };
        let mut p = Vec::new();
        let shapes = architecture(h, l, kind);
        let count = shapes.len();
        for (i, (k, c)) in shapes.into_iter().enumerate() {
            let vals = if matches!(kind, Architecture::PhysicalAxial | Architecture::GreedyAxial) && i+1 == count {
                // Step zero reproduces the native cutoff on every branch and top tie.
                vec![0.; k*c]
            } else if k == 0 {
                vec![if (i - 1) % 7 == 2 { 0. } else { 1. }; c]
            } else {
                let scale = (3. / k as f32).sqrt()
                    * if i + 1 == count || (kind.full_line() && (1 + 7 * l..1 + 8 * l).contains(&i))
                    {
                        0.03
                    } else {
                        1.
                    };
                (0..k * c)
                    .map(|_| ((rng.next() >> 40) as f32 / 8388608. - 1.) * scale)
                    .collect()
            };
            let w = dev.stream.clone_htod(&vals).map_err(err)?;
            let hw = dev.cast(&w)?;
            if kind.public_root() || kind == Architecture::GreedyAxial {
                dev.stream.synchronize().map_err(err)?;
            }
            p.push(Param {
                w,
                hw,
                decay: if k == 0 { 0. } else { 0.01 },
            });
        }
        Ok(Self {
            dev,
            p,
            uploads: Default::default(),
            width: h,
            blocks: l,
            calibration: [[0., 1.]; 2],
            spread_footprint_weight: 1.,
            legacy_header: false,
            kind,
        })
    }
    pub fn set_spread_footprint_weight(&mut self, weight: f32) -> Res<()> {
        if self.kind != Architecture::SquareField || ![0.5, 1.].contains(&weight) { return Err("invalid square auxiliary weight".into()); }
        self.spread_footprint_weight = weight;
        Ok(())
    }
    pub fn parameters(&self) -> usize {
        self.p.iter().map(|p| p.w.len()).sum()
    }
    pub fn synchronize(&self) -> Res<()> {
        self.dev.stream.synchronize().map_err(err)
    }
    /// Independent physical batch versus a 4+3 tail. Compare FP32 device
    /// accumulators before AdamW, which could otherwise hide scale errors.
    pub fn audit_accumulation(&self, x: &[Observation]) -> Res<()> {
        if x.len() != 7 {
            return Err("expected seven observations".into());
        }
        let grad = |y: &[f32]| {
            y.iter()
                .enumerate()
                .map(|(i, &v)| {
                    if i % OUTPUT < 43 {
                        (0.03 + v.tanh()) / 7.
                    } else {
                        0.
                    }
                })
                .collect::<Vec<f32>>()
        };
        let (out, tape) = self.forward(x, true, None)?;
        let values = self.dev.read(&out)?;
        let all = Accumulator(self.backward(tape, &grad(&values), false)?);
        let mut split = self.accumulator()?;
        for c in x.chunks(4) {
            self.accumulate(&mut split, c, grad)?;
        }
        let mut worst = 0f64;
        for (a, b) in all.0.iter().zip(&split.0) {
            let a = self.dev.read(a)?;
            let b = self.dev.read(b)?;
            let err = a
                .iter()
                .zip(b)
                .map(|(&u, v)| f64::from(u - v).powi(2))
                .sum::<f64>();
            let norm = a.iter().map(|&u| f64::from(u).powi(2)).sum::<f64>();
            let rel = (err / norm.max(1e-20)).sqrt();
            if !rel.is_finite() || rel > 0.005 {
                return Err(format!("accumulation mismatch {rel}"));
            }
            worst = worst.max(rel);
        }
        println!("accumulation 7 vs 4+3 max_tensor_relative_l2 {worst}");
        Ok(())
    }
    /// Swap the FP32 evaluation weights and refresh their FP16 mirrors. Calling
    /// twice restores the optimizer's exact training weights and moments.
    pub fn exchange_ema(&mut self, opt: &mut Optimizer) -> Res<()> {
        if opt.states.len() != self.p.len() {
            return Err("optimizer layout mismatch".into());
        }
        for (p, state) in self.p.iter_mut().zip(&mut opt.states) {
            std::mem::swap(&mut p.w, &mut state.ema);
            self.dev.cast_into(&p.w, &mut p.hw)?;
        }
        Ok(())
    }

    pub fn optimizer(&self) -> Res<Optimizer> {
        Ok(Optimizer {
            states: self
                .p
                .iter()
                .map(|p| {
                    Ok(Moment {
                        m: self.dev.zeros(p.w.len())?,
                        v: self.dev.zeros(p.w.len())?,
                        ema: self.dev.stream.clone_dtod(&p.w).map_err(err)?,
                    })
                })
                .collect::<Res<_>>()?,
            step: 0,
        })
    }

    /// The model files contain the training weights and EMA respectively.
    /// Persist Adam's moments and step so stream resumption preserves its trajectory.
    pub fn save_moments(&self, opt: &Optimizer, path: &Path) -> Res<()> {
        use std::io::{BufWriter, Write};
        let mut file = BufWriter::new(fs::File::create(path).map_err(err)?);
        file.write_all(b"CRABOPT1").map_err(err)?;
        file.write_all(&opt.step.to_le_bytes()).map_err(err)?;
        for state in &opt.states {
            for tensor in [&state.m, &state.v] {
                let values = self.dev.read(tensor)?;
                if !values.iter().all(|v| v.is_finite()) {
                    return Err("nonfinite Adam state".into());
                }
                let bytes: Vec<_> = values.into_iter().flat_map(f32::to_le_bytes).collect();
                file.write_all(&bytes).map_err(err)?;
            }
        }
        file.flush().map_err(err)
    }

    pub fn restore_optimizer(
        &self,
        moments: &Path,
        actor: &Path,
        expected_updates: i32,
    ) -> Res<Optimizer> {
        use std::io::{BufReader, Read};
        let mut file = BufReader::new(fs::File::open(moments).map_err(err)?);
        let mut header = [0; 12];
        file.read_exact(&mut header).map_err(err)?;
        let step = i32::from_le_bytes(header[8..].try_into().map_err(err)?);
        if &header[..8] != b"CRABOPT1" || step != expected_updates || step <= 0 {
            return Err("invalid optimizer step".into());
        }
        let raw = fs::read(actor).map_err(err)?;
        let saved = Checkpoint::parse(&raw)?;
        if saved.kind != self.kind || saved.width != self.width || saved.blocks != self.blocks {
            return Err("optimizer architecture mismatch".into());
        }
        let mut opt = self.optimizer()?;
        opt.step = step;
        let mut ema = saved.values();
        for state in &mut opt.states {
            for tensor in [&mut state.m, &mut state.v] {
                let mut bytes = vec![0; tensor.len() * 4];
                file.read_exact(&mut bytes).map_err(err)?;
                let values = bytes
                    .chunks_exact(4)
                    .map(|v| f32::from_le_bytes(v.try_into().unwrap()))
                    .collect::<Vec<_>>();
                if !values.iter().all(|v| v.is_finite()) {
                    return Err("nonfinite saved moment".into());
                }
                self.dev.stream.memcpy_htod(&values, tensor).map_err(err)?;
            }
            let values = (&mut ema).take(state.ema.len()).collect::<Vec<_>>();
            self.dev
                .stream
                .memcpy_htod(&values, &mut state.ema)
                .map_err(err)?;
        }
        if file.read(&mut [0]).map_err(err)? != 0 || ema.next().is_some() {
            return Err("trailing optimizer tensors".into());
        }
        Ok(opt)
    }
    pub(super) fn inference_batch_limit(&self) -> usize {
        if self.kind.hotspot() { 64 } else { 16 }
    }
    fn forward(
        &self,
        batch: &[Observation],
        train: bool,
        mut timing: Option<&mut Vec<CudaEvent>>,
    ) -> Res<(Buf, Tape)> {
        let b = batch.len();
        if self.kind.public_root()
            && batch.iter().any(|r| {
                !Observation::is_public_context(&r.context)
                    && !(self.kind == Architecture::SquareField && r.valid_sampled_context())
            })
        {
            return Err("searched root requires a public pre-refill observation".into());
        }
        if matches!(self.kind, Architecture::PhysicalAxial | Architecture::GreedyAxial) { return Err("physical model requires a packed physical field".into()); }
        if !(1..=if train {
            256
        } else {
            self.inference_batch_limit()
        })
            .contains(&b)
        {
            return Err("unsupported physical batch size".into());
        }
        let d = &self.dev;
        let ev = || {
            d.stream
                .record_event(Some(sys::CUevent_flags::CU_EVENT_DEFAULT))
                .map_err(err)
        };
        if let Some(t) = timing.as_mut() {
            t.push(ev()?);
        }
        // PinnedHostSlice tracks its own DMA event. Only reusing a staging
        // allocation can wait for an upload, never for the subsequent network.
        let (cells, ctx) = {
            let mut slots = self.uploads.lock().map_err(err)?;
            slots.rotate_left(1);
            if slots[0].as_ref().is_none_or(|s| s.cells.len() != b * 675) {
                let context = d.stream.context();
                slots[0] = Some(Upload {
                    cells: unsafe { context.alloc_pinned(b * 675) }.map_err(err)?,
                    context: unsafe { context.alloc_pinned(b * 128) }.map_err(err)?,
                });
            }
            let slot = slots[0].as_mut().unwrap();
            for (dst, obs) in slot.cells.as_mut_slice().map_err(err)?.chunks_exact_mut(675).zip(batch) {
                dst.copy_from_slice(obs.cells.as_flattened());
            }
            for (dst, obs) in slot.context.as_mut_slice().map_err(err)?.chunks_exact_mut(128).zip(batch) {
                dst.copy_from_slice(&obs.context);
            }
            (d.stream.clone_htod(&slot.cells).map_err(err)?, d.stream.clone_htod(&slot.context).map_err(err)?)
        };
        if let Some(t) = timing.as_mut() {
            t.push(ev()?);
        }
        self.forward_packed(&cells, &ctx, b, train)
    }
    fn forward_packed(
        &self,
        cells: &CudaSlice<u32>,
        ctx: &Buf,
        b: usize,
        train: bool,
    ) -> Res<(Buf, Tape)> {
        let side = self.kind.side();
        let tokens = side * side;
        let n = b * tokens as usize;
        let input_width = self.p[0].w.len() / self.width;
        let h = self.width;
        let d = &self.dev;
        let normalized;
        let ctx = if self.kind.patch() && !self.kind.public_root() {
            let mut out = d.zeros(b * 128)?;
            launch!(
                d,
                "score_independent_context",
                threads(b * 128),
                &((b * 128) as i32),
                ctx,
                &mut out
            );
            normalized = out;
            &normalized
        } else {
            ctx
        };
        let mut input = unsafe { d.stream.alloc::<u16>(n * input_width) }.map_err(err)?;
        launch!(
            d,
            "expand",
            threads(input.len()),
            &(input.len() as i32),
            &self.kind.input_mode(),
            cells,
            ctx,
            &mut input
        );
        let mut x = d.mm(n, input_width, h, false, false, &input, &self.p[0].hw)?;
        let public_context = (self.kind.full_line()).then(|| d.cast(ctx)).transpose()?;
        let mut layers = Vec::new();
        let scale = (2. * self.blocks as f32).sqrt().recip();
        for l in 0..self.blocks {
            let j = 1 + 7 * l;
            let w = &self.p[j..];
            if matches!(
                self.kind,
                Architecture::Hotspot
                    | Architecture::Patch
                    | Architecture::PatchQuery
                    | Architecture::TrajectoryPatch
                    | Architecture::Afterfield
            ) {
                launch!(
                    d,
                    "block_context",
                    threads(x.len()),
                    &(x.len() as i32),
                    &(h as i32),
                    &(l as i32),
                    &tokens,
                    ctx,
                    &mut x
                );
            }
            let film = if let Some(c) = &public_context {
                let params = d.mm(
                    b,
                    128,
                    2 * h,
                    false,
                    false,
                    c,
                    &self.p[1 + 7 * self.blocks + l].hw,
                )?;
                let mut conditioned = d.zeros(n * h)?;
                launch!(
                    d,
                    "axial_film",
                    threads(n * h),
                    &((n * h) as i32),
                    &(h as i32),
                    &x,
                    &params,
                    &mut conditioned
                );
                let prior = std::mem::replace(&mut x, conditioned);
                Some((prior, params))
            } else {
                None
            };
            let (n1, inv1) = d.norm(&x, &w[0].w)?;
            let qkv = d.mm(n, h, 3 * h, false, false, &n1, &w[1].hw)?;
            let mut att = d.zeros(n * h)?;
            let mut p = d.zeros(n * h / 32 * 15)?;
            launch!(
                d,
                "attend",
                warps(n * h / 32),
                &(h as i32),
                &self.kind.attention_mode(l),
                &side,
                &qkv,
                &w[2].w,
                &mut p,
                &mut att
            );
            let att16 = d.cast(&att)?;
            let projected = d.mm(n, h, h, false, false, &att16, &w[3].hw)?;
            let mut mid = d.stream.clone_dtod(&x).map_err(err)?;
            d.add(&projected, &mut mid, scale)?;
            let (n2, inv2) = d.norm(&mid, &w[4].w)?;
            let up = d.mm(n, h, 10 * h, false, false, &n2, &w[5].hw)?;
            let mut gated = d.zeros(n * 5 * h)?;
            launch!(
                d,
                "gate",
                threads(gated.len()),
                &(gated.len() as i32),
                &((5 * h) as i32),
                &up,
                &mut gated
            );
            let gated = d.cast(&gated)?;
            let down = d.mm(n, 5 * h, h, false, false, &gated, &w[6].hw)?;
            let mut next = d.stream.clone_dtod(&mid).map_err(err)?;
            d.add(&down, &mut next, scale)?;
            if train {
                layers.push(Layer {
                    film,
                    input: x,
                    n1,
                    inv1,
                    qkv,
                    p,
                    att,
                    att16,
                    mid,
                    n2,
                    inv2,
                    up,
                    gated,
                })
            }
            x = next;
        }
        let mut pooled = d.zeros(b * h)?;
        let (pooled, hot) = if self.kind.hotspot() {
            let trunk = if self.kind.conditioned() {
                let tokens = d.cast(&x)?;
                x = d.mm(
                    n,
                    h,
                    self.kind.pool_width(h),
                    false,
                    false,
                    &tokens,
                    &self.p[self.p.len() - 4].hw,
                )?;
                Some((tokens, d.cast(ctx)?))
            } else {
                None
            };
            let mut prob = d.zeros(n * h / 32)?;
            launch!(
                d,
                "hotspot",
                warps(b * h / 32),
                &(if self.kind == Architecture::GreedyAxial { -tokens } else { tokens }),
                &(self.kind.pool_width(h) as i32),
                &(h as i32),
                &x,
                &mut prob,
                &mut pooled
            );
            let ph = d.cast(&pooled)?;
            let mut up = d.mm(b, h, 2 * h, false, false, &ph, &self.p[self.p.len() - 2].hw)?;
            if let Some((_, context)) = &trunk {
                let skip = d.mm(
                    b,
                    128,
                    2 * h,
                    false,
                    false,
                    context,
                    &self.p[self.p.len() - 3].hw,
                )?;
                d.add(&skip, &mut up, 1.)?;
            }
            let mut gated = d.zeros(b * h)?;
            launch!(
                d,
                "gate",
                threads(b * h),
                &((b * h) as i32),
                &(h as i32),
                &up,
                &mut gated
            );
            (
                d.cast(&gated)?,
                Some(HotspotTape {
                    trunk,
                    tokens: x,
                    probabilities: prob,
                    pool: pooled,
                    pool_half: ph,
                    projection: up,
                }),
            )
        } else {
            launch!(
                d,
                "pool",
                threads(b * h),
                &((b * h) as i32),
                &(h as i32),
                &x,
                &mut pooled
            );
            (d.cast(&pooled)?, None)
        };
        let y = d.mm(
            b,
            h,
            OUTPUT,
            false,
            false,
            &pooled,
            &self.p.last().unwrap().hw,
        )?;
        Ok((
            y,
            Tape {
                public_context,
                input,
                layers,
                pooled,
                hot,
                b,
            },
        ))
    }
    pub fn predict(&self, x: &[Observation]) -> Res<Vec<f32>> {
        let (y, _) = self.forward(x, false, None)?;
        let mut v = self.dev.read(&y)?;
        self.calibrate(x, &mut v);
        Ok(v)
    }
    /// Changing the scoreboard must translate the spread distribution by the
    /// same amount while preserving the learned residual and scale.
    pub fn audit_score_translation(&self, observations: &[Observation]) -> Res<f32> {
        if !self.kind.patch() {
            return Err("score translation requires a distribution critic".into());
        }
        let mut largest = 0f32;
        for chunk in observations.chunks(self.inference_batch_limit() / 2) {
            let mut paired = Vec::with_capacity(2 * chunk.len());
            for row in chunk {
                let mut shifted = row.clone();
                // Shift root's score by 64 board points.
                shifted.anchor += 64.;
                shifted.context[83] += 64. / 400.;
                if shifted.context[92] == 0. {
                    shifted.context[90] += 1.;
                }
                paired.push(row.clone());
                paired.push(shifted);
            }
            let (raw, _) = self.forward(&paired, false, None)?;
            let values = self.dev.read(&raw)?;
            self.synchronize()?;
            for pair in values.chunks_exact(2 * OUTPUT) {
                for channel in [41, 42] {
                    let e = (pair[channel] - pair[channel + OUTPUT]).abs();
                    if !e.is_finite() {
                        return Err("invalid score translation".into());
                    }
                    largest = largest.max(e);
                }
            }
        }
        Ok(largest)
    }
    /// Location and scale of the terminal spread distribution in board points.
    fn spread_distribution(row: &Observation, output: &[f32]) -> (f64, f64) {
        let raw = f64::from(output[41]);
        let scale = 8. + 32. * (raw.max(0.) + (-raw.abs()).exp().ln_1p());
        (row.anchor + 32. * f64::from(output[42]), scale)
    }
    fn calibrate(&self, x: &[Observation], values: &mut [f32]) {
        if self.kind.public_root() {
            return;
        }
        if self.legacy_header && self.calibration == [[0., 1.]; 2] {
            return;
        }
        for (r, v) in x.iter().zip(values.chunks_exact_mut(OUTPUT)) {
            let [a, b] = self.calibration[usize::from(r.context[92] == 1.)];
            let p = r.anchor_mp.clamp(1e-12, 1. - 1e-12);
            let base = (p / (1. - p)).ln() as f32;
            if self.kind.patch() {
                let (mu, scale) = Self::spread_distribution(r, v);
                v[41] = a + b * (mu / scale) as f32 - base;
                // Integrate the logistic density over each ten-point bin.
                let cdf = |t: f64| 1. / (1. + ((mu - t) / scale).exp());
                let mut left = 0.;
                for (i, z) in v[..41].iter_mut().enumerate() {
                    let center = super::center(i) as f64;
                    let right = if i == 40 { 1. } else { cdf(center + 5.) };
                    *z = ((right - left).max(1e-30).ln()
                        + 0.5 * ((center - r.anchor) / 65.).powi(2))
                        as f32;
                    left = right;
                }
            } else {
                v[41] = a + b * (base + v[41]) - base;
            }
        }
    }
    fn backward(&self, t: Tape, dy: &[f32], ordered: bool) -> Res<Vec<Buf>> {
        let d = &self.dev;
        // Loss scaling protects small mean-pool gradients at FP16 GEMM boundaries.
        const LS: f32 = 128.;
        let host: Vec<_> = dy.iter().map(|&v| v * LS).collect();
        self.backward_device(
            t,
            d.cast(&d.stream.clone_htod(&host).map_err(err)?)?,
            ordered,
        )
    }
    fn backward_device(&self, t: Tape, dh: Half, ordered: bool) -> Res<Vec<Buf>> {
        self.backward_with_heat(t, dh, ordered, None)
    }

    fn backward_with_heat(
        &self,
        mut t: Tape,
        dh: Half,
        ordered: bool,
        heat: Option<&CudaSlice<u8>>,
    ) -> Res<Vec<Buf>> {
        let layers = std::mem::take(&mut t.layers);
        let hot = t.hot.take();
        self.backward_layers(&t, dh, ordered, heat, hot, layers.into_iter())
    }

    fn backward_layers<L: std::borrow::Borrow<Layer>>(
        &self,
        t: &Tape,
        dh: Half,
        ordered: bool,
        heat: Option<&CudaSlice<u8>>,
        hot: Option<impl std::borrow::Borrow<HotspotTape>>,
        layers: impl DoubleEndedIterator<Item = L> + ExactSizeIterator,
    ) -> Res<Vec<Buf>> {
        let d = &self.dev;
        let h = self.width;
        let side = self.kind.side();
        let n = t.b * (side * side) as usize;
        let mut g: Vec<_> = self.p.iter().map(|_| None).collect();
        let head = self.p.len() - 1;
        g[head] = Some(d.mm(h, t.b, OUTPUT, true, false, &t.pooled, &dh)?);
        let dp = d.mm(t.b, OUTPUT, h, false, true, &dh, &self.p[head].hw)?;
        let mut dx = d.zeros(n * self.kind.pool_width(h))?;
        if let Some(hot) = hot {
            let HotspotTape {
                trunk,
                tokens,
                probabilities: prob,
                pool,
                pool_half: ph,
                projection: up,
            } = hot.borrow();
            let mut du = d.zeros(t.b * 2 * h)?;
            launch!(
                d,
                "gateback",
                threads(t.b * h),
                &((t.b * h) as i32),
                &(h as i32),
                up,
                &dp,
                &mut du
            );
            let du = d.cast(&du)?;
            g[head - 1] = Some(d.mm(h, t.b, 2 * h, true, false, ph, &du)?);
            let dp = d.mm(t.b, 2 * h, h, false, true, &du, &self.p[head - 1].hw)?;
            launch!(
                d,
                "hotspot_back",
                warps(n * h / 32),
                &((if self.kind == Architecture::GreedyAxial { -1 } else { 1 }) * side * side),
                &(self.kind.pool_width(h) as i32),
                &(h as i32),
                tokens,
                prob,
                pool,
                &dp,
                &mut dx
            );
            if let Some(targets) = heat {
                if self.kind == Architecture::SquareField {
                    let channels = targets.len() / (t.b * 225);
                    if !matches!(channels, 1 | 4) || targets.len() != t.b * 225 * channels {
                        return Err("invalid spatial target dimensions".into());
                    }
                    launch!(
                        d,
                        "afterfield_map_gradient",
                        threads(targets.len()),
                        &(targets.len() as i32),
                        &(channels as i32),
                        &(self.kind.pool_width(h) as i32),
                        &self.spread_footprint_weight,
                        tokens,
                        targets,
                        &mut dx
                    );
                } else {
                    launch!(
                        d,
                        "reply_square_gradient",
                        threads(t.b * 225),
                        &((t.b * 225) as i32),
                        &(self.kind.pool_width(h) as i32),
                        tokens,
                        targets,
                        &mut dx
                    );
                }
            }
            if let Some((tokens, context)) = trunk {
                g[head - 2] = Some(d.mm(128, t.b, 2 * h, true, false, context, &du)?);
                let dxh = d.cast(&dx)?;
                g[head - 3] =
                    Some(d.mm(h, n, self.kind.pool_width(h), true, false, tokens, &dxh)?);
                dx = d.mm(
                    n,
                    self.kind.pool_width(h),
                    h,
                    false,
                    true,
                    &dxh,
                    &self.p[head - 3].hw,
                )?;
            }
        } else {
            launch!(
                d,
                "poolback",
                threads(n * h),
                &((n * h) as i32),
                &(h as i32),
                &dp,
                &mut dx
            );
        }
        let scale = (2. * self.blocks as f32).sqrt().recip();
        let scaled_branch = |dx: &Buf| -> Res<Half> {
            if self.kind == Architecture::GreedyAxial {
                let mut br = unsafe { d.stream.alloc::<u16>(dx.len()) }.map_err(err)?;
                launch!(d, "scaled_half", threads(dx.len()), &(dx.len() as i32), dx, &scale, &mut br);
                Ok(br)
            } else {
                let mut branch = d.zeros(dx.len())?;
                d.add(dx, &mut branch, scale)?;
                d.cast(&branch)
            }
        };
        for (l, layer) in layers.enumerate().rev() {
            let a = layer.borrow();
            let j = 1 + 7 * l;
            let w = &self.p[j..];
            let br = scaled_branch(&dx)?;
            g[j + 6] = Some(d.mm(5 * h, n, h, true, false, &a.gated, &br)?);
            let dg = d.mm(n, h, 5 * h, false, true, &br, &w[6].hw)?;
            let count = n * 5 * h;
            let du = if self.kind == Architecture::GreedyAxial {
                let mut du = unsafe { d.stream.alloc::<u16>(2 * count) }.map_err(err)?;
                launch!(d, "gateback_half", threads(count), &(count as i32), &((5*h) as i32), &a.up, &dg, &mut du);
                du
            } else {
                let mut du = d.zeros(2 * count)?;
                launch!(d, "gateback", threads(count), &(count as i32), &((5*h) as i32), &a.up, &dg, &mut du);
                d.cast(&du)?
            };
            g[j + 5] = Some(d.mm(h, n, 10 * h, true, false, &a.n2, &du)?);
            let dn = d.mm(n, 10 * h, h, false, true, &du, &w[5].hw)?;
            let mut gain = d.zeros(h)?;
            if ordered {
                let mut terms = d.zeros(n * h)?;
                launch!(
                    d,
                    "normback_rows",
                    warps(n),
                    &(h as i32),
                    &a.mid,
                    &w[4].w,
                    &a.inv2,
                    &dn,
                    &mut dx,
                    &mut terms
                );
                launch!(
                    d,
                    "sum_columns",
                    warps(h),
                    &(n as i32),
                    &(h as i32),
                    &terms,
                    &mut gain
                );
            } else {
                launch!(
                    d,
                    "normback",
                    warps(n),
                    &(h as i32),
                    &a.mid,
                    &w[4].w,
                    &a.inv2,
                    &dn,
                    &mut dx,
                    &mut gain
                );
            }
            g[j + 4] = Some(gain);
            let br = scaled_branch(&dx)?;
            g[j + 3] = Some(d.mm(h, n, h, true, false, &a.att16, &br)?);
            let da = d.mm(n, h, h, false, true, &br, &w[3].hw)?;
            let mut dq = d.zeros(n * 3 * h)?;
            let mut db = d.zeros(w[2].w.len())?;
            if ordered {
                let cols = h / 32 * 15;
                let mut ds = d.zeros(n * cols)?;
                launch!(
                    d,
                    "attback_query",
                    warps(n * h / 32),
                    &(h as i32),
                    &self.kind.attention_mode(l),
                    &side,
                    &a.qkv,
                    &a.p,
                    &a.att,
                    &da,
                    &mut dq,
                    &mut ds
                );
                launch!(
                    d,
                    "attback_key",
                    warps(n * h / 32),
                    &(h as i32),
                    &self.kind.attention_mode(l),
                    &side,
                    &a.qkv,
                    &a.p,
                    &da,
                    &ds,
                    &mut dq
                );
                if self.kind.full_line() {
                    launch!(
                        d,
                        "axial_relative_grad",
                        warps(db.len()),
                        &(n as i32),
                        &(h as i32),
                        &(l as i32 & 1),
                        &ds,
                        &mut db
                    );
                } else {
                    launch!(
                        d,
                        "sum_columns",
                        warps(cols),
                        &(n as i32),
                        &(cols as i32),
                        &ds,
                        &mut db
                    );
                }
            } else {
                launch!(
                    d,
                    "attback",
                    warps(n * h / 32),
                    &(h as i32),
                    &self.kind.attention_mode(l),
                    &side,
                    &a.qkv,
                    &a.p,
                    &a.att,
                    &da,
                    &mut dq,
                    &mut db
                );
            }
            g[j + 2] = Some(db);
            let dq = d.cast(&dq)?;
            g[j + 1] = Some(d.mm(h, n, 3 * h, true, false, &a.n1, &dq)?);
            let dn = d.mm(n, 3 * h, h, false, true, &dq, &w[1].hw)?;
            let mut gain = d.zeros(h)?;
            if ordered {
                let mut terms = d.zeros(n * h)?;
                launch!(
                    d,
                    "normback_rows",
                    warps(n),
                    &(h as i32),
                    &a.input,
                    &w[0].w,
                    &a.inv1,
                    &dn,
                    &mut dx,
                    &mut terms
                );
                launch!(
                    d,
                    "sum_columns",
                    warps(h),
                    &(n as i32),
                    &(h as i32),
                    &terms,
                    &mut gain
                );
            } else {
                launch!(
                    d,
                    "normback",
                    warps(n),
                    &(h as i32),
                    &a.input,
                    &w[0].w,
                    &a.inv1,
                    &dn,
                    &mut dx,
                    &mut gain
                );
            }
            g[j] = Some(gain);
            if let Some((prior, film)) = &a.film {
                let mut dfilm = d.zeros(t.b * 2 * h)?;
                launch!(
                    d,
                    "axial_film_back",
                    warps(t.b * h),
                    &(h as i32),
                    prior,
                    film,
                    &mut dx,
                    &mut dfilm
                );
                let context = t
                    .public_context
                    .as_ref()
                    .ok_or("missing public conditioning")?;
                g[1 + 7 * self.blocks + l] =
                    Some(d.mm(128, t.b, 2 * h, true, false, context, &d.cast(&dfilm)?)?);
            }
        }
        g[0] = Some(d.mm(
            self.p[0].w.len() / h,
            n,
            h,
            true,
            false,
            &t.input,
            &d.cast(&dx)?,
        )?);
        Ok(g.into_iter().map(Option::unwrap).collect())
    }
    /// Train on pre-refill public roots and mover-oriented settled scores.
    pub fn train_trajectory(
        &mut self,
        opt: &mut Optimizer,
        x: &[Observation],
        labels: &[[f32; 4]],
        regularized: bool,
        lr: f32,
    ) -> Res<()> {
        if self.kind != Architecture::TrajectoryPatch || labels.len() != x.len() {
            return Err("trajectory batch mismatch".into());
        }
        let (y, t) = self.forward(x, true, None)?;
        let grad = self.trajectory_gradient(&y, labels, regularized)?;
        let grads = self.backward_device(t, grad, true)?;
        self.update(opt, &grads, lr)
    }

    fn trajectory_gradient(&self, y: &Buf, labels: &[[f32; 4]], regularized: bool) -> Res<Half> {
        let rows = labels.len();
        let d = &self.dev;
        let labels = d.stream.clone_htod(labels.as_flattened()).map_err(err)?;
        let mut grad = d.stream.alloc_zeros::<u16>(y.len()).map_err(err)?;
        let cfg = LaunchConfig {
            grid_dim: (rows as u32, 1, 1),
            block_dim: (64, 1, 1),
            shared_mem_bytes: 0,
        };
        launch!(
            d,
            "trajectory_gradient",
            cfg,
            &(rows as i32),
            &(regularized as i32),
            y,
            &labels,
            &mut grad
        );
        Ok(grad)
    }

    /// Independent FP64 central differences of both terminal outcome objectives.
    pub fn audit_trajectory_loss(&self, x: &[Observation]) -> Res<()> {
        let labels = [
            [13., -39., -4., 31.],
            [-55., 0., -65., 26.],
            [220., -100., 10., 0.],
            [-170., 75., 5., 13.],
        ];
        let rows = vec![x[0].clone(); labels.len()];
        let (y, _) = self.forward(&rows, false, None)?;
        let logits = self.dev.read(&y)?;
        for regularized in [false, true] {
            let grad = self.trajectory_gradient(&y, &labels, regularized)?;
            let host = self.dev.stream.clone_dtoh(&grad).map_err(err)?;
            self.synchronize()?;
            let mut worst = 0f64;
            for (row, label) in labels.iter().enumerate() {
                let mut z = logits[row * OUTPUT..(row + 1) * OUTPUT]
                    .iter()
                    .copied()
                    .map(f64::from)
                    .collect::<Vec<_>>();
                for i in 0..OUTPUT {
                    let eps = 1e-5;
                    z[i] += eps;
                    let plus = super::reference::trajectory_loss(&z, *label, regularized);
                    z[i] -= 2. * eps;
                    let minus = super::reference::trajectory_loss(&z, *label, regularized);
                    z[i] += eps;
                    let bits = host[row * OUTPUT + i];
                    let actual = half_value(bits) * labels.len() as f64 / 128.;
                    let fd = (plus - minus) / (2. * eps);
                    let err = (actual - fd).abs();
                    if !err.is_finite() || err > 3e-7 + 0.0006 * fd.abs() {
                        return Err(format!(
                            "loss gradient row {row} bin {i} GPU {actual} FP64 {fd}"
                        ));
                    }
                    worst = worst.max(err);
                }
            }
            println!(
                "regularized={regularized} logit_derivatives={} max_abs={worst}",
                labels.len() * OUTPUT
            );
        }
        Ok(())
    }
    pub fn train(
        &mut self,
        opt: &mut Optimizer,
        x: &[Observation],
        lr: f32,
        loss: impl FnOnce(&[f32]) -> Vec<f32>,
    ) -> Res<Vec<f32>> {
        let (y, t) = self.forward(x, true, None)?;
        let values = self.dev.read(&y)?;
        let dy = loss(&values);
        if dy.len() != values.len() || dy.iter().chain(&values).any(|v| !v.is_finite()) {
            return Err("invalid output gradient or activation".into());
        }
        let grads = self.backward(t, &dy, false)?;
        self.update(opt, &grads, lr)?;
        Ok(values)
    }
    pub fn retain_allocations(&self) -> Res<()> {
        // Keep the asynchronous allocator's blocks across D2H synchronization.
        // Forward and backward reuse these blocks on the same CUDA stream.
        unsafe {
            let mut pool = std::ptr::null_mut();
            sys::cuDeviceGetDefaultMemPool(&mut pool, self.dev.stream.context().cu_device())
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
        Ok(())
    }
    /// Return cached activation storage while an external actor prices a
    /// frozen epoch. Live parameters and optimizer moments stay allocated.
    pub fn trim_allocations(&self) -> Res<()> {
        self.synchronize()?;
        unsafe {
            let mut pool = std::ptr::null_mut();
            sys::cuDeviceGetDefaultMemPool(&mut pool, self.dev.stream.context().cu_device())
                .result()
                .map_err(err)?;
            sys::cuMemPoolTrimTo(pool, 0).result().map_err(err)?;
        }
        Ok(())
    }
    pub fn accumulator(&self) -> Res<Accumulator> {
        self.retain_allocations()?;
        Ok(Accumulator(
            self.p
                .iter()
                .map(|p| self.dev.zeros(p.w.len()))
                .collect::<Res<_>>()?,
        ))
    }
    pub fn accumulate(
        &self,
        acc: &mut Accumulator,
        x: &[Observation],
        loss: impl FnOnce(&[f32]) -> Vec<f32>,
    ) -> Res<()> {
        let (y, t) = self.forward(x, true, None)?;
        let values = self.dev.read(&y)?;
        let dy = loss(&values);
        if dy.len() != values.len() || dy.iter().chain(&values).any(|v| !v.is_finite()) {
            return Err("invalid output gradient or activation".into());
        }
        for (g, total) in self.backward(t, &dy, true)?.iter().zip(&mut acc.0) {
            self.dev.add(g, total, 1.)?;
        }
        Ok(())
    }
    pub fn step(&mut self, opt: &mut Optimizer, acc: &mut Accumulator, lr: f32) -> Res<()> {
        self.update(opt, &acc.0, lr)?;
        for g in &mut acc.0 {
            self.dev.stream.memset_zeros(g).map_err(err)?;
        }
        Ok(())
    }
    fn update(&mut self, opt: &mut Optimizer, grads: &[Buf], lr: f32) -> Res<()> {
        let d = &self.dev;
        opt.step += 1;
        let c1 = 1. / (1. - 0.9f32.powi(opt.step));
        let c2 = 1. / (1. - 0.999f32.powi(opt.step));
        let cap = if self.kind.full_line() {
            super::SEARCHED_EMA_DECAY
        } else {
            0.98
        };
        let ema = cap.min((opt.step - 1) as f32 / (opt.step + 1) as f32);
        for ((p, s), g) in self.p.iter_mut().zip(&mut opt.states).zip(grads) {
            launch!(
                d,
                "adam",
                threads(g.len()),
                &(g.len() as i32),
                &lr,
                &c1,
                &c2,
                &p.decay,
                &ema,
                g,
                &mut p.w,
                &mut s.m,
                &mut s.v,
                &mut s.ema
            );
            launch!(
                d,
                "halfcast",
                threads(g.len()),
                &(g.len() as i32),
                &p.w,
                &mut p.hw
            );
        }
        Ok(())
    }
    pub fn save(&self, path: &Path, ema: Option<&Optimizer>) -> Res<()> {
        self.save_as(path, ema, false)
    }
    pub fn save_trajectory(&self, path: &Path) -> Res<()> {
        if !self.kind.public_root() {
            return Err("trajectory requires axial model".into());
        }
        self.save_as(path, None, true)
    }
    fn save_as(&self, path: &Path, ema: Option<&Optimizer>, trajectory: bool) -> Res<()> {
        let calibrated_format = !self.legacy_header || self.calibration != [[0., 1.]; 2];
        let mut raw = if self.kind == Architecture::GreedyAxial {
            b"CRABGL01"
        } else if self.kind == Architecture::PhysicalAxial {
            b"CRABPX04"
        } else if self.kind == Architecture::SquareField {
            b"CRABAF02"
        } else if self.kind == Architecture::Afterfield {
            b"CRABAF01"
        } else if self.kind == Architecture::TrajectoryPatch {
            b"CRABTV02"
        } else if trajectory {
            b"CRABTV01"
        } else if self.kind.full_line() {
            b"CRABAX01"
        } else if self.kind == Architecture::PatchQuery {
            b"CRABPT02"
        } else if self.kind.patch() {
            b"CRABPT01"
        } else if self.kind.conditioned() {
            b"CRABHT02"
        } else if self.kind.hotspot() {
            b"CRABHT01"
        } else if calibrated_format {
            b"CRABLN02"
        } else {
            b"CRABLN01"
        }
        .to_vec();
        for n in [self.width, self.blocks] {
            raw.extend((n as u32).to_le_bytes());
        }
        if calibrated_format {
            raw.extend(
                self.calibration
                    .into_iter()
                    .flatten()
                    .flat_map(f32::to_le_bytes),
            );
        }
        for (i, p) in self.p.iter().enumerate() {
            let data = self.dev.read(ema.map_or(&p.w, |o| &o.states[i].ema))?;
            if !data.iter().all(|v| v.is_finite()) {
                return Err("nonfinite checkpoint".into());
            }
            raw.extend(data.into_iter().flat_map(f32::to_le_bytes));
        }
        fs::write(path, raw).map_err(err)
    }
    pub fn load_integrated(path: &Path) -> Res<Self> {
        let m = Self::load(path)?;
        if !m.kind.hotspot() || m.kind.full_line() {
            return Err("expected integrated checkpoint".into());
        }
        Ok(m)
    }
    pub fn load(path: &Path) -> Res<Self> {
        Self::load_on(path, false)
    }

    fn load_on(path: &Path, searched_graph: bool) -> Res<Self> {
        Self::load_expected(path, searched_graph, false, false)
    }

    pub fn load_trajectory(path: &Path) -> Res<Self> {
        Self::load_expected(path, false, true, false)
    }

    pub fn load_afterfield(path: &Path) -> Res<Self> {
        Self::load_expected(path, false, false, true)
    }

    fn load_expected(
        path: &Path,
        searched_graph: bool,
        trajectory: bool,
        afterfield: bool,
    ) -> Res<Self> {
        let raw = fs::read(path).map_err(err)?;
        if (raw.starts_with(b"CRABAF01") || raw.starts_with(b"CRABAF02")) != afterfield
            || (raw.starts_with(b"CRABTV01") || raw.starts_with(b"CRABTV02")) != trajectory
        {
            return Err("checkpoint output semantics mismatch".into());
        }
        let checkpoint = Checkpoint::parse(&raw)?;
        if searched_graph && !checkpoint.kind.public_root() {
            return Err("expected CRABAX01 searched checkpoint".into());
        }
        let mut m = Self::construct_on(
            checkpoint.width,
            checkpoint.blocks,
            0,
            checkpoint.kind,
            searched_graph || checkpoint.kind.patch(),
        )?;
        m.legacy_header = checkpoint.calibration.is_none();
        m.calibration = checkpoint.calibration.unwrap_or([[0., 1.]; 2]);
        let mut values = checkpoint.values();
        for p in &mut m.p {
            let host = values.by_ref().take(p.w.len()).collect::<Vec<_>>();
            m.dev.stream.memcpy_htod(&host, &mut p.w).map_err(err)?;
            p.hw = m.dev.cast(&p.w)?;
            if checkpoint.kind.public_root() || checkpoint.kind == Architecture::GreedyAxial {
                m.dev.stream.synchronize().map_err(err)?;
            }
        }
        Ok(m)
    }
}

impl Model {
    /// Compare the complete graph to an independently evaluated FP64 CPU graph,
    /// including one central difference per parameter tensor and AdamW state.
    pub fn audit(&mut self, x: &[Observation]) -> Res<()> {
        if self.width > 64 || x.len() != 1 {
            return Err("audit needs a small reference configuration and one real row".into());
        }
        let mut weights = self
            .p
            .iter()
            .map(|p| {
                self.dev
                    .read(&p.w)
                    .map(|v| v.into_iter().map(f64::from).collect::<Vec<_>>())
            })
            .collect::<Res<Vec<_>>>()?;
        let scalar = |w: &[Vec<f64>]| {
            super::reference::forward_features(
                &x[0],
                self.width,
                self.blocks,
                w,
                matches!(
                    self.kind,
                    Architecture::TrajectoryPatch | Architecture::Afterfield
                ),
            )
        };
        let (y, t) = self.forward(x, true, None)?;
        let gpu = self.dev.read(&y)?;
        let reference = scalar(&weights);
        let max = gpu
            .iter()
            .zip(&reference)
            .map(|(a, b)| (f64::from(*a) - b).abs())
            .fold(0., f64::max);
        println!("fp64_forward_max_abs {max}");
        if max > 0.0003 {
            return Err("forward reference mismatch".into());
        }
        let mut dy = vec![0.; OUTPUT];
        dy[41] = 1.;
        let grads = self.backward(
            t,
            &dy,
            self.kind.full_line()
                || matches!(
                    self.kind,
                    Architecture::TrajectoryPatch | Architecture::Afterfield
                ),
        )?;
        let mut indices = Vec::new();
        let mut worst = 0f64;
        for (i, g) in grads.iter().enumerate() {
            let host = self.dev.read(g)?;
            let (j, &grad) = host
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.abs().total_cmp(&b.1.abs()))
                .unwrap();
            let v = weights[i][j];
            let eps = 1e-4;
            weights[i][j] = v + eps;
            let plus = scalar(&weights)[41];
            weights[i][j] = v - eps;
            let minus = scalar(&weights)[41];
            weights[i][j] = v;
            let fd = (plus - minus) / (2. * eps);
            let actual = f64::from(grad) / 128.;
            let rel = (actual - fd).abs() / fd.abs().max(1e-8);
            worst = worst.max(rel);
            if !(rel < 0.035 && fd.abs() > 1e-9) {
                return Err(format!(
                    "gradient {i}:{j} gpu {actual} f64 {fd} relative {rel}"
                ));
            }
            if self.kind.full_line() && i >= 3 && i < 1 + 7 * self.blocks && (i - 3) % 7 == 0 {
                // Extreme relative offsets occur only at the two ends of a full line.
                for endpoint in [0, 28] {
                    let original = weights[i][endpoint];
                    weights[i][endpoint] = original + eps;
                    let plus = scalar(&weights)[41];
                    weights[i][endpoint] = original - eps;
                    let minus = scalar(&weights)[41];
                    weights[i][endpoint] = original;
                    let fd = (plus - minus) / (2. * eps);
                    let device = f64::from(host[endpoint]) / 128.;
                    if (fd - device).abs() > 2e-7 + 0.035 * fd.abs() {
                        return Err(format!(
                            "full-line endpoint gradient {i}:{endpoint} gpu {device} f64 {fd}"
                        ));
                    }
                    println!("full-line bias {i}:{endpoint} gpu {device} f64 {fd}");
                }
            }
            indices.push((j, actual));
        }
        let mut opt = self.optimizer()?;
        self.train(&mut opt, x, 0.0003, |_| dy)?;
        let mut adam = 0f64;
        for (i, (j, g)) in indices.into_iter().enumerate() {
            let w = weights[i][j];
            let target = w - 0.0003 * (g / (g.abs() + 1e-8) + f64::from(self.p[i].decay) * w);
            let got = self.dev.read(&self.p[i].w)?[j];
            adam = adam.max((f64::from(got) - target).abs());
        }
        println!(
            "gradient_tensors {} max_relative {worst} adamw_max_abs {adam}",
            grads.len()
        );
        if adam > 2e-6 {
            return Err("AdamW mismatch".into());
        }
        Ok(())
    }
}
impl Model {
    pub fn predict_profiled(&self, x: &[Observation]) -> Res<(Vec<f32>, [f32; 3], u64)> {
        let mut t = Vec::new();
        let (y, _) = self.forward(x, false, Some(&mut t))?;
        let s = &self.dev.stream;
        let ev = || {
            s.record_event(Some(sys::CUevent_flags::CU_EVENT_DEFAULT))
                .map_err(err)
        };
        t.push(ev()?);
        let values = self.dev.read(&y)?;
        t.push(ev()?);
        let times = [
            t[0].elapsed_ms(&t[1]).map_err(err)?,
            t[1].elapsed_ms(&t[2]).map_err(err)?,
            t[2].elapsed_ms(&t[3]).map_err(err)?,
        ];
        let mut values = values;
        self.calibrate(x, &mut values);
        Ok((values, times, self.pool_peak()?))
    }
    pub fn pool_peak(&self) -> Res<u64> {
        let s = &self.dev.stream;
        let mut high = 0u64;
        let mut pool = std::ptr::null_mut();
        unsafe {
            sys::cuDeviceGetDefaultMemPool(&mut pool, s.context().cu_device())
                .result()
                .map_err(err)?;
            sys::cuMemPoolGetAttribute(
                pool,
                sys::CUmemPool_attribute::CU_MEMPOOL_ATTR_USED_MEM_HIGH,
                (&mut high as *mut u64).cast(),
            )
            .result()
            .map_err(err)?;
        }
        Ok(high)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lane::{RootAfterboard, decode, reference};
    use crab_core::{
        klv::Klv,
        movegen::{self, Action, Kwg},
        player::View,
    };
    use serde_json::Value;

    #[test]
    fn legacy_header_has_no_calibration_block() {
        let params: usize = layout(32, 1).iter().map(|&(k, c)| k.max(1) * c).sum();
        let mut raw = b"CRABLN01".to_vec();
        raw.extend(32u32.to_le_bytes());
        raw.extend(1u32.to_le_bytes());
        raw.resize(16 + params * 4, 0);
        assert_eq!(Checkpoint::parse(&raw).unwrap().calibration, None);
        raw.extend(0f32.to_le_bytes());
        assert!(Checkpoint::parse(&raw).is_err());
        raw.truncate(16 + params * 4);
        raw[16..20].copy_from_slice(&f32::NAN.to_le_bytes());
        assert!(Checkpoint::parse(&raw).is_err());
    }

    // Replays an archived union on the diagnostic FP64 graph without creating a CUDA context.
    #[test]
    #[ignore = "needs the frozen NWL23 frame and lane checkpoint under <cache>/foundation-v1, and the NWL23 files"]
    fn frozen_nwl23_reference_choice() -> Result<(), Box<dyn std::error::Error>> {
        let sources = crab_core::pipeline_data::from_env();
        let cache = sources.cache().ok_or("no cache folder: set CRAB_CACHE")?;
        let base = cache.join("foundation-v1/full-volume-ln03");
        // The frozen frame and checkpoint are workstation data, not shipped with the
        // source. Without them the test says what it needs and does not run.
        let needs = [base.join("frame/frame.jsonl"), cache.join("foundation-v1/lane-ln01/cheap.ema")];
        if let Some(missing) = needs.iter().find(|p| !p.is_file()) {
            eprintln!("skipped: frozen_nwl23_reference_choice needs {}", missing.display());
            return Ok(());
        }
        let (kwg, table, _) = sources.nwl23()?;
        let lex = Kwg::from_bytes(&fs::read(kwg)?)?;
        let klv = Klv::from_bytes(&fs::read(table)?)?;
        let raw = fs::read(cache.join("foundation-v1/lane-ln01/cheap.ema"))?;
        let checkpoint = Checkpoint::parse(&raw)?;
        assert_eq!((checkpoint.width, checkpoint.blocks), (64, 2));
        assert_eq!(checkpoint.calibration, Some([[0., 1.]; 2]));
        let mut iter = checkpoint.values().map(f64::from);
        let weights = layout(64, 2)
            .iter()
            .map(|&(k, c)| iter.by_ref().take(k.max(1) * c).collect())
            .collect::<Vec<Vec<f64>>>();
        let frame = fs::read_to_string(base.join("frame/frame.jsonl"))?;
        let root: Value = serde_json::from_str(frame.lines().next().unwrap())?;
        assert_eq!(
            (root["seed"].as_u64(), root["ply"].as_u64()),
            (Some(7103648), Some(15))
        );
        let view = View {
            board: serde_json::from_value::<Vec<u8>>(root["board"].clone())?
                .try_into()
                .unwrap(),
            rack: serde_json::from_value(root["rack"].clone())?,
            unseen: serde_json::from_value(root["unseen"].clone())?,
            scores: serde_json::from_value(root["scores"].clone())?,
            scoreless: serde_json::from_value(root["scoreless"].clone())?,
            opponent_rack_size: serde_json::from_value(root["opponent_count"].clone())?,
            last: None,
        };
        let legal = movegen::generate(
            &lex,
            &view.board,
            &[view.rack],
            serde_json::from_value(root["bag"].clone())?,
        );
        let mut best = None;
        let candidates = root["candidates"].as_array().unwrap();
        for c in candidates {
            let m = &legal[c["legal_row"].as_u64().unwrap() as usize];
            let identity = match m.action {
                Action::Place(s) => serde_json::json!({"place":s}),
                Action::Exchange(r) => serde_json::json!({"exchange":r}),
                Action::Pass => serde_json::json!({"pass":true}),
            };
            assert_eq!(
                (identity, m.score),
                (c["action"].clone(), c["score"].as_i64().unwrap() as i32)
            );
            let x = RootAfterboard::encode(&lex, &klv, &view, m)?.0;
            let y = reference::forward(&x, 64, 2, &weights)
                .into_iter()
                .map(|v| v as f32)
                .collect::<Vec<_>>();
            let mp = decode(&x, &y).expected_mp;
            assert!(mp.is_finite());
            if best.is_none_or(|(v, _)| mp > v) {
                best = Some((mp, m.action));
            }
        }
        let (mp, action) = best.unwrap();
        assert_eq!(action, Action::Place([7395, 7504, 7572, 7616, 7699, 0, 0]));
        println!(
            "NWL23 seed 7103648 ply 15, {} legal, {} admitted, reference MP {mp}, frozen choice {action:?}",
            legal.len(),
            candidates.len()
        );
        let raw = fs::read(base.join("broad.ema"))?;
        let broad = Checkpoint::parse(&raw)?;
        assert_eq!(
            (broad.width, broad.blocks, broad.values().count()),
            (256, 3, 3807080)
        );
        assert_eq!(broad.calibration, Some([[0., 1.]; 2]));
        Ok(())
    }
}
