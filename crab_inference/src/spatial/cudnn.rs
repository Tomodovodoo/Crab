//! The leaf critic's inference 3x3 convolution as one cuDNN call that accumulates in FP16.
//!
//! A gather-plus-product convolution copies nine taps (0.277 ms at 128 boards) and runs
//! one cuBLAS product with FP16 sums (0.449 ms). cuDNN 9.10.2 takes 0.41 ms for the same
//! convolution on the RTX 3070 Ti: `IMPLICIT_PRECOMP_GEMM`, FP16 NHWC in and out, and a
//! `HALF` convolution descriptor, which makes the sums FP16 as well. It
//! moved the outcome archive's losses by at most 3.2e-5 in any bag band, so it is the
//! only convolution with FP16 sums. `CRAB_LEAF_ACC16` without its "conv" group gives the
//! gather and a product with FP32 sums, which is also what training runs, and loads no
//! cuDNN library.
//!
//! Layout. Tokens are `[board, square, channel]` with square `15 * row + col`, which is
//! NHWC `[boards, 15, 15, c]`. `gather3x4` fills tap `t` of square `(row, col)` from
//! `(row + t / 3 - 1, col + t % 3 - 1)`, zero outside the board, and the weight is
//! `[t * c + cin, cout]`. cuDNN's cross-correlation with padding 1 reads
//! `x[row + kh - 1, col + kw - 1]` against the NHWC filter `[cout, kh, kw, cin]`. So
//! `kh = t / 3`, `kw = t % 3`, and the filter is the transpose of the weight matrix.
use super::{Buf, Device, Op, Precision, Raw, Res, err, threads};
use cudarc::{cudnn::sys as dnn, driver::*};
use std::{collections::HashMap, ffi::c_void, ptr::null_mut, sync::Arc};

const ALGORITHM: dnn::cudnnConvolutionFwdAlgo_t =
    dnn::cudnnConvolutionFwdAlgo_t::CUDNN_CONVOLUTION_FWD_ALGO_IMPLICIT_PRECOMP_GEMM;
/// The trace label of the call, so leaf-bench lists it apart from the cuBLAS products.
pub(super) const LABEL: &str = "cudnn conv3x3 fp16 sums";

fn check(status: dnn::cudnnStatus_t, call: &str) -> Res<()> {
    if status == dnn::cudnnStatus_t::CUDNN_STATUS_SUCCESS {
        Ok(())
    } else {
        Err(format!("{call}: {status:?}"))
    }
}

/// Input and output descriptors of one physical batch.
#[derive(Clone, Copy)]
struct Shape {
    x: dnn::cudnnTensorDescriptor_t,
    y: dnn::cudnnTensorDescriptor_t,
}
/// One convolution weight in cuDNN's order, and the weight revision it was made from.
struct Filter {
    data: Raw,
    epoch: Option<u64>,
}
/// A cuDNN handle on the device's stream with everything the convolution reuses.
pub(super) struct Cudnn {
    // Keeps the context alive until the handle is destroyed.
    stream: Arc<CudaStream>,
    handle: dnn::cudnnHandle_t,
    conv: dnn::cudnnConvolutionDescriptor_t,
    filter: dnn::cudnnFilterDescriptor_t,
    width: usize,
    version: usize,
    shapes: HashMap<usize, Shape>,
    /// By parameter index.
    filters: HashMap<usize, Filter>,
    workspace: Option<CudaSlice<u8>>,
    allocations: usize,
    calls: u64,
}
// cuDNN allows a handle on any thread as long as one thread uses it at a time. The owning
// `Device` is not `Sync`, and every call binds the context first.
unsafe impl Send for Cudnn {}

impl Cudnn {
    fn new(stream: &Arc<CudaStream>, width: usize) -> Res<Self> {
        // cudarc panics when the library is absent, so look before the first call.
        if !unsafe { dnn::is_culib_present() } {
            return Err("the cuDNN 9 library was not found (`crab setup gpu` fetches it)".into());
        }
        let version = unsafe { dnn::cudnnGetVersion() };
        if version / 10_000 != 9 {
            return Err(format!("cuDNN version {version} loaded, and the bindings are for cuDNN 9.10"));
        }
        stream.context().bind_to_thread().map_err(err)?;
        let mut state = Self {
            stream: stream.clone(),
            handle: null_mut(),
            conv: null_mut(),
            filter: null_mut(),
            width,
            version,
            shapes: HashMap::new(),
            filters: HashMap::new(),
            workspace: None,
            allocations: 0,
            calls: 0,
        };
        let c = width as i32;
        unsafe {
            check(dnn::cudnnCreate(&mut state.handle), "cudnnCreate")?;
            // The call joins the stream between the kernels around it.
            check(dnn::cudnnSetStream(state.handle, stream.cu_stream().cast()), "cudnnSetStream")?;
            check(dnn::cudnnCreateConvolutionDescriptor(&mut state.conv), "cudnnCreateConvolutionDescriptor")?;
            // Padding 1, stride 1, dilation 1. HALF makes the accumulation FP16.
            check(
                dnn::cudnnSetConvolution2dDescriptor(state.conv, 1, 1, 1, 1, 1, 1,
                    dnn::cudnnConvolutionMode_t::CUDNN_CROSS_CORRELATION, dnn::cudnnDataType_t::CUDNN_DATA_HALF),
                "cudnnSetConvolution2dDescriptor",
            )?;
            check(
                dnn::cudnnSetConvolutionMathType(state.conv, dnn::cudnnMathType_t::CUDNN_TENSOR_OP_MATH),
                "cudnnSetConvolutionMathType",
            )?;
            check(dnn::cudnnCreateFilterDescriptor(&mut state.filter), "cudnnCreateFilterDescriptor")?;
            check(
                dnn::cudnnSetFilter4dDescriptor(state.filter, dnn::cudnnDataType_t::CUDNN_DATA_HALF,
                    dnn::cudnnTensorFormat_t::CUDNN_TENSOR_NHWC, c, c, 3, 3),
                "cudnnSetFilter4dDescriptor",
            )?;
        }
        Ok(state)
    }

    /// Descriptors for `boards`, made on first use. A shape that needs more workspace
    /// than every earlier one replaces the buffer, so priming from the largest shape down
    /// allocates it once.
    fn shape(&mut self, boards: usize) -> Res<Shape> {
        if let Some(shape) = self.shapes.get(&boards) {
            return Ok(*shape);
        }
        let (b, c) = (boards as i32, self.width as i32);
        let mut shape = Shape { x: null_mut(), y: null_mut() };
        let mut bytes = 0usize;
        let made = unsafe { self.describe(&mut shape, b, c, &mut bytes) };
        if let Err(error) = made {
            unsafe {
                dnn::cudnnDestroyTensorDescriptor(shape.x);
                dnn::cudnnDestroyTensorDescriptor(shape.y);
            }
            return Err(format!("{error} at {boards} boards"));
        }
        if bytes > self.workspace.as_ref().map_or(0, CudaSlice::len) {
            self.workspace = Some(unsafe { self.stream.alloc::<u8>(bytes) }.map_err(err)?);
            self.allocations += 1;
        }
        self.shapes.insert(boards, shape);
        Ok(shape)
    }

    unsafe fn describe(&self, shape: &mut Shape, b: i32, c: i32, bytes: &mut usize) -> Res<()> {
        use dnn::{cudnnDataType_t::CUDNN_DATA_HALF, cudnnTensorFormat_t::CUDNN_TENSOR_NHWC};
        unsafe {
            for (desc, name) in [(&mut shape.x, "input"), (&mut shape.y, "output")] {
                check(dnn::cudnnCreateTensorDescriptor(desc), "cudnnCreateTensorDescriptor")?;
                // The arguments are n, c, h, w in every format. The memory is NHWC.
                check(
                    dnn::cudnnSetTensor4dDescriptor(*desc, CUDNN_TENSOR_NHWC, CUDNN_DATA_HALF, b, c, 15, 15),
                    &format!("cudnnSetTensor4dDescriptor ({name})"),
                )?;
            }
            let mut dims = [0i32; 4];
            let [n, k, h, w] = &mut dims;
            check(
                dnn::cudnnGetConvolution2dForwardOutputDim(self.conv, shape.x, self.filter, n, k, h, w),
                "cudnnGetConvolution2dForwardOutputDim",
            )?;
            if dims != [b, c, 15, 15] {
                return Err(format!("cuDNN output shape {dims:?}"));
            }
            check(
                dnn::cudnnGetConvolutionForwardWorkspaceSize(self.handle, shape.x, self.filter, self.conv, shape.y, ALGORITHM, bytes),
                "cudnnGetConvolutionForwardWorkspaceSize",
            )
        }
    }
}

impl Drop for Cudnn {
    fn drop(&mut self) {
        // The workspace and filters free themselves on the stream after the last call.
        if self.stream.context().bind_to_thread().is_err() {
            return;
        }
        unsafe {
            for shape in self.shapes.values() {
                dnn::cudnnDestroyTensorDescriptor(shape.x);
                dnn::cudnnDestroyTensorDescriptor(shape.y);
            }
            if !self.filter.is_null() {
                dnn::cudnnDestroyFilterDescriptor(self.filter);
            }
            if !self.conv.is_null() {
                dnn::cudnnDestroyConvolutionDescriptor(self.conv);
            }
            if !self.handle.is_null() {
                dnn::cudnnDestroy(self.handle);
            }
        }
    }
}

impl Device {
    /// The 3x3 convolution of FP16 `x`, `[boards, 15, 15, c]`, by the FP16 weight
    /// `[9 * c, c]`, as an FP16 output with FP16 sums: the product of the gathered taps
    /// and the weight. `key` names the weight. Its filter is rebuilt when the weights have
    /// changed since it was made. The first call loads cuDNN and makes the handle.
    pub(super) fn conv3_half(&self, key: usize, weight: &Raw, x: &Raw, boards: usize, c: usize) -> Res<Buf> {
        assert!(self.half);
        let (n, taps) = (boards * 225, 9 * c);
        assert_eq!((x.len(), weight.len()), (self.act_len(n * c), self.act_len(taps * c)));
        let mut slot = self.cudnn.borrow_mut();
        if slot.is_none() {
            *slot = Some(Cudnn::new(&self.stream, c)?);
        }
        let state = slot.as_mut().unwrap();
        if state.width != c {
            return Err(format!("cuDNN convolution made for width {}, called with {c}", state.width));
        }
        let shape = state.shape(boards)?;
        let epoch = self.weights_epoch.get();
        if !state.filters.contains_key(&key) {
            let data = unsafe { self.stream.alloc::<f32>(weight.len()) }.map_err(err)?;
            state.allocations += 1;
            state.filters.insert(key, Filter { data, epoch: None });
        }
        let filter = state.filters.get_mut(&key).unwrap();
        if filter.epoch != Some(epoch) {
            let count = taps * c;
            launch!(self, "conv_filter", threads(count), &(count as i32), &(taps as i32), &(c as i32),
                weight, &mut filter.data);
            filter.epoch = Some(epoch);
        }
        let mut out = self.act(n * c)?;
        self.stream.context().bind_to_thread().map_err(err)?;
        self.last_kernel.set(("cudnn_conv3", (boards as u32, 0, 0), (0, 0, 0)));
        {
            let (xp, _x) = x.device_ptr(&self.stream);
            let (wp, _w) = filter.data.device_ptr(&self.stream);
            let (yp, _y) = out.device_ptr_mut(&self.stream);
            let bytes = state.workspace.as_ref().map_or(0, CudaSlice::len);
            let work = state.workspace.as_mut().map(|w| w.device_ptr_mut(&self.stream));
            let sp = work.as_ref().map_or(0, |(ptr, _)| *ptr);
            // cuDNN reads FP32 scale factors for FP16 tensors. The residual scale is
            // applied by `residual_norm_half`, as for the cuBLAS product.
            let (one, zero) = (1f32, 0f32);
            check(
                unsafe {
                    dnn::cudnnConvolutionForward(
                        state.handle,
                        (&one as *const f32).cast(),
                        shape.x,
                        xp as *const c_void,
                        state.filter,
                        wp as *const c_void,
                        state.conv,
                        ALGORITHM,
                        sp as *mut c_void,
                        bytes,
                        (&zero as *const f32).cast(),
                        shape.y,
                        yp as *mut c_void,
                    )
                },
                "cudnnConvolutionForward",
            )
            .map_err(|e| format!("{e} at {boards} boards"))?;
        }
        state.calls += 1;
        self.tick(LABEL)?;
        Ok(out)
    }
    /// Device allocations made for cuDNN: the workspace and one filter per weight.
    pub(super) fn cudnn_allocations(&self) -> usize {
        self.cudnn.borrow().as_ref().map_or(0, |c| c.allocations)
    }
    /// Convolutions run through cuDNN so far.
    pub(super) fn cudnn_calls(&self) -> u64 {
        self.cudnn.borrow().as_ref().map_or(0, |c| c.calls)
    }
    /// `cudnnGetVersion` of the loaded library, or none before the first convolution.
    pub(super) fn cudnn_version(&self) -> Option<usize> {
        self.cudnn.borrow().as_ref().map(|c| c.version)
    }
    /// The FP16 bits of the filter made for the weight `key`, when one exists.
    #[cfg(test)]
    pub(super) fn conv_filter_bits(&self, key: usize) -> Res<Option<Vec<u16>>> {
        let state = self.cudnn.borrow();
        let Some(filter) = state.as_ref().and_then(|s| s.filters.get(&key)) else {
            return Ok(None);
        };
        Ok(Some(halves(&self.read(&filter.data)?)))
    }
}

/// A convolution and a product, each by an identity weight at the network's width, must
/// give back their input. This runs a kernel that NVRTC compiled, cuBLAS and cuDNN.
pub fn self_test() -> Res<()> {
    let (boards, c) = (4, 256);
    let d = Device::new(Precision::F16)?;
    let operand = |host: Vec<f32>| -> Res<Buf> { d.cast(&d.stream.clone_htod(&host).map_err(err)?) };
    let eye = |rows: usize, first: usize| (0..rows * c).map(|i| f32::from(u8::from(i / c == first + i % c))).collect();
    let x = operand((0..boards * 225 * c).map(|i| (i * 7 % 31) as f32 / 16. - 1.).collect())?;
    let sent = d.read(&x)?;
    let convolved = d.conv3_half(0, &*operand(eye(9 * c, 4 * c))?, &x, boards, c)?;
    if d.read(&convolved)? != sent {
        return Err("the cuDNN test convolution gave a wrong result".into());
    }
    let weight = operand(eye(c, 0))?;
    let product = d.mm_half(boards * 225, c, c, Op::Act(&x), Op::Act(&weight))?;
    if d.read(&product)? != sent {
        return Err("the cuBLAS test product gave a wrong result".into());
    }
    Ok(())
}

/// The FP16 values packed two to an FP32 slot, as the device stores product operands.
#[cfg(test)]
pub(super) fn halves(packed: &[f32]) -> Vec<u16> {
    packed.iter().flat_map(|v| [v.to_bits() as u16, (v.to_bits() >> 16) as u16]).collect()
}
/// What the `conv_filter` kernel computes: the weight `[rows, cols]` as `[cols, rows]`.
#[cfg(test)]
pub(super) fn filter_layout<T: Copy>(weight: &[T], rows: usize, cols: usize) -> Vec<T> {
    (0..rows * cols).map(|i| weight[(i % rows) * cols + i / rows]).collect()
}
#[cfg(test)]
fn half_to_f32(h: u16) -> f32 {
    let sign = if h & 0x8000 != 0 { -1f32 } else { 1. };
    let (exponent, fraction) = (i32::from((h >> 10) & 31), f32::from(h & 0x3ff));
    sign * match exponent {
        0 => fraction * 2f32.powi(-24),
        31 if fraction == 0. => f32::INFINITY,
        31 => f32::NAN,
        e => (1. + fraction / 1024.) * 2f32.powi(e - 15),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fixture::Rng;

    fn uniform(rng: &mut Rng, n: usize, bound: f32) -> Vec<f32> {
        (0..n).map(|_| ((rng.next() >> 40) as f32 / 8388608. - 1.) * bound).collect()
    }
    /// The weight with tap `t` moved to `tap(t)`.
    fn retapped(weight: &[f32], c: usize, tap: impl Fn(usize) -> usize) -> Vec<f32> {
        let mut out = vec![0.; weight.len()];
        for t in 0..9 {
            out[tap(t) * c * c..][..c * c].copy_from_slice(&weight[t * c * c..][..c * c]);
        }
        out
    }
    /// `gather3x4` and the row-major product, as the device computes the convolution today.
    fn gathered_product(x: &[f64], weight: &[f64], boards: usize, c: usize) -> Vec<f64> {
        let mut out = vec![0.; boards * 225 * c];
        for r in 0..boards * 225 {
            let q = r % 225;
            let mut gathered = vec![0.; 9 * c];
            for t in 0..9 {
                let (row, col) = ((q / 15 + t / 3) as i32 - 1, (q % 15 + t % 3) as i32 - 1);
                if (0..15).contains(&row) && (0..15).contains(&col) {
                    let source = r - q + (row * 15 + col) as usize;
                    gathered[t * c..][..c].copy_from_slice(&x[source * c..][..c]);
                }
            }
            for (k, g) in gathered.iter().enumerate() {
                for cout in 0..c {
                    out[r * c + cout] += g * weight[k * c + cout];
                }
            }
        }
        out
    }
    /// cuDNN's cross-correlation with padding 1 on NHWC input and an NHWC filter
    /// `[cout, kh, kw, cin]`. `flip` gives its convolution mode instead.
    fn cross_correlation(x: &[f64], filter: &[f64], boards: usize, c: usize, flip: bool) -> Vec<f64> {
        let mut out = vec![0.; boards * 225 * c];
        for n in 0..boards {
            for (p, q, k) in (0..15).flat_map(|p| (0..15).flat_map(move |q| (0..c).map(move |k| (p, q, k)))) {
                let mut sum = 0.;
                for (i, j) in (0..3).flat_map(|i| (0..3).map(move |j| (i, j))) {
                    let (h, w) = ((p + i) as i32 - 1, (q + j) as i32 - 1);
                    if !(0..15).contains(&h) || !(0..15).contains(&w) {
                        continue;
                    }
                    let (fi, fj) = if flip { (2 - i, 2 - j) } else { (i, j) };
                    for ch in 0..c {
                        sum += x[((n * 15 + h as usize) * 15 + w as usize) * c + ch] * filter[((k * 3 + fi) * 3 + fj) * c + ch];
                    }
                }
                out[((n * 15 + p) * 15 + q) * c + k] = sum;
            }
        }
        out
    }
    fn worst(a: &[f64], b: &[f64]) -> f64 {
        a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0., f64::max)
    }

    #[test]
    fn transposed_weight_is_the_cross_correlation_filter() {
        let (boards, c) = (2, 4);
        let mut rng = Rng::new(11);
        let wide = |v: Vec<f32>| v.into_iter().map(f64::from).collect::<Vec<_>>();
        let x = wide(uniform(&mut rng, boards * 225 * c, 1.));
        let weight = wide(uniform(&mut rng, 9 * c * c, 1.));
        let reference = gathered_product(&x, &weight, boards, c);
        let filter = filter_layout(&weight, 9 * c, c);
        assert!(worst(&reference, &cross_correlation(&x, &filter, boards, c, false)) < 1e-12);
        // The check has teeth: a flipped kernel and exchanged kernel axes both miss.
        assert!(worst(&reference, &cross_correlation(&x, &filter, boards, c, true)) > 0.5);
        let exchanged: Vec<f64> = (0..filter.len()).map(|i| {
            let (ch, j, i3, k) = (i % c, i / c % 3, i / (3 * c) % 3, i / (9 * c));
            filter[((k * 3 + j) * 3 + i3) * c + ch]
        }).collect();
        assert!(worst(&reference, &cross_correlation(&x, &exchanged, boards, c, false)) > 0.5);
    }

    #[test]
    fn half_decoding_matches_known_values() {
        for (bits, value) in [(0x3c00, 1.), (0xc000, -2.), (0x3800, 0.5), (0x7bff, 65504.), (0x0001, 5.960_464_5e-8),
            (0x3555, 0.333_251_95), (0x0000, 0.)] {
            assert_eq!(half_to_f32(bits), value, "{bits:#06x}");
        }
        assert_eq!(half_to_f32(0xfc00), f32::NEG_INFINITY);
        assert!(half_to_f32(0x7e00).is_nan());
        assert_eq!(halves(&[f32::from_bits(0xc000_3c00)]), [0x3c00, 0xc000]);
    }

    /// The loader finds the library and its version is 9.x. No CUDA call is made: the
    /// cuDNN entry library imports only the system kernel and loads the rest on demand.
    #[test]
    #[ignore = "needs the cuDNN 9 libraries on PATH"]
    fn cudnn_library_loads_and_reports_version_nine() {
        assert!(unsafe { dnn::is_culib_present() }, "no cuDNN library on PATH");
        let version = unsafe { dnn::cudnnGetVersion() };
        eprintln!("cudnn version {version}");
        assert_eq!(version / 10_000, 9);
    }

    /// cuDNN against the gather and the product with FP32 sums, on the same FP16 inputs
    /// and the same FP16 weight, at the physical shapes 1, 4, 64 and 128 and at 256, the
    /// largest a scorer accepts.
    ///
    /// The bound. Inputs are uniform with unit variance, like normalised tokens, and the
    /// weight has the initialiser's range, so an output is a sum of 2,304 products with
    /// standard deviation near one. FP16 rounds an addition by at most half a step, and
    /// the step is 2^-11 for a partial sum below 1, 2^-10 below 2 and 2^-8 below 8. If
    /// every one of the 2,304 additions rounded in FP16, the error would be a random walk
    /// of 48 * 0.29 steps: 0.007 for a typical output, 0.014 for one that stays above 1,
    /// and at most 0.054 for the few hundred outputs beyond 4. So the mean stays under
    /// 0.02 and the largest of 14.7 million outputs under 0.25. Tensor cores add in wider
    /// blocks and should land well below both. A wrong tap order, a flipped kernel or
    /// wrong edge padding makes whole taps disagree: the mean error is then 0.1 or more
    /// and the largest above 1, which the two controls at the end show for this data.
    #[test]
    #[ignore = "requires a coordinated CUDA slot"]
    fn cudnn_conv_matches_the_gathered_product() -> Res<()> {
        let stop = std::env::var_os("CRAB_CARD_STOP_FILE").map(std::path::PathBuf::from);
        let check = || match &stop {
            Some(path) if path.exists() => Err("stopped by the card slot guard".to_owned()),
            _ => Ok(()),
        };
        let d = Device::new(Precision::F16)?;
        let c = 256;
        let taps = 9 * c;
        let mut rng = Rng::new(20261210);
        let weight = uniform(&mut rng, taps * c, (3. / taps as f32).sqrt());
        let operand = |host: &[f32]| -> Res<Buf> { d.cast(&d.stream.clone_htod(host).map_err(err)?) };
        let hw = operand(&weight)?;
        let reference = |x: &Raw, w: &Raw, boards: usize, sums16: bool| -> Res<Vec<f32>> {
            let (n, count) = (boards * 225, boards * 225 * taps);
            let mut gathered = d.act(count)?;
            launch!(&d, "gather3x4", threads(count / 4), &((count / 4) as i32), &((c / 4) as i32), x, &mut gathered);
            if sums16 {
                let out = d.mm_half(n, taps, c, Op::Act(&gathered), Op::Act(w))?;
                Ok(halves(&d.read(&out)?).into_iter().map(half_to_f32).collect())
            } else {
                d.read(&*d.mm(n, taps, c, false, false, Op::Act(&gathered), Op::Act(w), 1.)?)
            }
        };
        let difference = |a: &[f32], b: &[f32]| {
            assert_eq!(a.len(), b.len());
            let (mut worst, mut sum) = (0f32, 0f64);
            for (x, y) in a.iter().zip(b) {
                worst = worst.max((x - y).abs());
                sum += f64::from((x - y).abs());
            }
            (worst, (sum / a.len() as f64) as f32)
        };
        for (key, boards) in [1usize, 4, 64, 128, 256].into_iter().enumerate() {
            check()?;
            let x = operand(&uniform(&mut rng, boards * 225 * c, 3f32.sqrt()))?;
            let wide = reference(&x, &hw, boards, false)?;
            check()?;
            // A new key each time makes the filter again. The weight is the same.
            let out = d.conv3_half(key, &hw, &x, boards, c)?;
            let narrow: Vec<f32> = halves(&d.read(&out)?).into_iter().map(half_to_f32).collect();
            assert!(narrow.iter().all(|v| v.is_finite()), "nonfinite cuDNN output at {boards} boards");
            let (worst, mean) = difference(&wide, &narrow);
            let largest = wide.iter().fold(0f32, |m, v| m.max(v.abs()));
            let (blas_worst, blas_mean) = difference(&wide, &reference(&x, &hw, boards, true)?);
            eprintln!("boards={boards} outputs={} largest_output={largest:.3} cudnn_fp16_sums: max_abs={worst:e} mean_abs={mean:e} \
                cublas_fp16_sums: max_abs={blas_worst:e} mean_abs={blas_mean:e}", wide.len());
            assert!(worst < 0.25 && mean < 0.02, "cuDNN convolution differs at {boards} boards: max {worst}, mean {mean}");
            if boards == 4 {
                // Controls: the bound separates a flipped kernel and exchanged kernel axes.
                let controls: [(&str, fn(usize) -> usize); 2] =
                    [("flipped", (|t| 8 - t) as fn(usize) -> usize), ("axes exchanged", (|t| 3 * (t % 3) + t / 3) as fn(usize) -> usize)];
                for (name, tap) in controls {
                    check()?;
                    let moved = operand(&retapped(&weight, c, tap))?;
                    let wrong = reference(&x, &moved, boards, false)?;
                    let (worst, mean) = difference(&wrong, &narrow);
                    eprintln!("control {name}: max_abs={worst:e} mean_abs={mean:e}");
                    assert!(worst > 1. && mean > 0.1, "the bound would pass a {name} kernel");
                }
            }
        }
        // The device filter is the transposed weight, bit for bit.
        let filter = d.conv_filter_bits(0)?.ok_or("no filter")?;
        assert!(filter == filter_layout(&halves(&d.read(&hw)?), taps, c), "device filter is not the transposed weight");
        eprintln!("cudnn version {:?}, {} calls, {} device allocations", d.cudnn_version(), d.cudnn_calls(), d.cudnn_allocations());
        Ok(())
    }
}
