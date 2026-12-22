//! A full-board evaluator of native greedy leaves before either rack refill is
//! revealed. Three axial hotspot pools per square feed one global residual MLP.
use super::*;
use crate::event_wait::{Notice, Waiter};
use crab_core::{Rack, movegen::Prepared, player::match_expectation};
const CELLS: usize = 675;
const CTX: usize = 96;
const WORDS: usize = CELLS + CTX;
const STEM: usize = 40;
const POOLED: usize = 91 * 32 + CTX;
const HEAD: usize = 48;
const OUT: usize = 46;

#[derive(Clone)]
pub struct Leaf {
    words: [u32; WORDS],
}
impl Leaf {
    pub fn from_prepared(
        board: &[u8; 225],
        prepared: &Prepared,
        kept: &[Rack; 2],
        unassigned: &Rack,
        margin: i16,
        bag: u8,
        scoreless: u8,
        native_mp: f32,
        native_spread: f32,
    ) -> Self {
        let mut words = [0; WORDS];
        let cells = crate::afterboard::prepared_cells(prepared, board);
        words[..CELLS].copy_from_slice(cells.as_flattened());
        let ctx = &mut words[CELLS..];
        for t in 0..27 {
            ctx[t] = (f32::from(kept[0][t]) / 4.).to_bits();
            ctx[27 + t] = (f32::from(kept[1][t]) / 4.).to_bits();
            ctx[54 + t] = (f32::from(unassigned[t]) / 8.).to_bits();
        }
        ctx[81] = (f32::from(margin) / 100.).to_bits();
        ctx[82] = (f32::from(bag) / 86.).to_bits();
        ctx[83] = (f32::from(scoreless) / 6.).to_bits();
        // Empty-bag native rack penalties may depend on realized refills.
        // Those fixed branches bypass the model in play. When training their
        // absolute heads use just the observable score and both kept leaves.
        let (p, spread) = if bag == 0 {
            let points = |k: &Rack| {
                k.iter()
                    .zip(crab_core::referee::VALUES)
                    .map(|(&n, x)| i32::from(n) * i32::from(x))
                    .sum::<i32>()
            };
            let s = f64::from(margin) + f64::from(points(&kept[1]) - points(&kept[0]));
            (match_expectation::value(s, 0, 1, false) as f32, s as f32)
        } else {
            (native_mp, native_spread)
        };
        ctx[84] = p.to_bits();
        ctx[85] = (spread / 100.).to_bits();
        ctx[86] = 1f32.to_bits();
        ctx[87] = spread.to_bits();
        for (seat, r) in kept.iter().enumerate() {
            ctx[90 + seat] = if r[26] > 0 {
                0x07ff_fffe
            } else {
                (0..26)
                    .filter(|&t| r[t] > 0)
                    .fold(0, |a, t| a | (2u32 << t))
            };
        }
        Self { words }
    }
    pub fn native_mp(&self) -> f32 {
        f32::from_bits(self.words[CELLS + 84])
    }
    pub fn native_spread(&self) -> f32 {
        f32::from_bits(self.words[CELLS + 87])
    }
    pub fn write_packed(&self, out: &mut impl std::io::Write) -> std::io::Result<()> {
        let mut bytes = [0u8; WORDS * 4];
        for (w, dst) in self.words.iter().zip(bytes.chunks_exact_mut(4)) {
            dst.copy_from_slice(&w.to_le_bytes());
        }
        out.write_all(&bytes)
    }
    pub fn read_packed(input: &mut impl std::io::Read) -> std::io::Result<Self> {
        let mut bytes = [0u8; WORDS * 4];
        input.read_exact(&mut bytes)?;
        Ok(Self {
            words: std::array::from_fn(|i| {
                u32::from_le_bytes(bytes[i * 4..i * 4 + 4].try_into().unwrap())
            }),
        })
    }
    pub fn transposed(&self) -> Self {
        let mut result = self.clone();
        for q in 0..225 {
            let p = (q % 15) * 15 + q / 15;
            let x = self.words[3 * p];
            result.words[3 * q..3 * q + 3].copy_from_slice(&[
                (x & 8191) | (((x >> 21) & 255) << 13) | (((x >> 13) & 255) << 21),
                self.words[3 * p + 2],
                self.words[3 * p + 1],
            ]);
        }
        result
    }
}

#[derive(Clone, Debug)]
pub struct Forecast {
    pub win: f32,
    pub draw: f32,
    pub loss: f32,
    pub mp: f32,
    pub spread: f32,
    pub volatility: f32,
    pub spread_bins: [f32; 40],
}

/// MP, maximum WDL probability, spread, volatility, maximum spread-bin probability.
pub const PRECISION_LIMITS: [f32; 5] = [0.001, 0.002, 0.2, 0.25, 0.002];

impl Forecast {
    fn from_slice(x: &[f32]) -> Self {
        Self {
            win: x[0],
            draw: x[1],
            loss: x[2],
            mp: x[3],
            spread: x[4],
            volatility: x[5],
            spread_bins: x[6..].try_into().unwrap(),
        }
    }

    pub fn absolute_errors(&self, other: &Self) -> [f32; 5] {
        let wdl = (self.win - other.win)
            .abs()
            .max((self.draw - other.draw).abs())
            .max((self.loss - other.loss).abs());
        let bins = self
            .spread_bins
            .iter()
            .zip(other.spread_bins)
            .map(|(a, b)| (a - b).abs())
            .fold(0f32, f32::max);
        [
            (self.mp - other.mp).abs(),
            wdl,
            (self.spread - other.spread).abs(),
            (self.volatility - other.volatility).abs(),
            bins,
        ]
    }
}

pub struct LeafModel {
    dev: Device,
    p: Vec<Param>,
    width: usize,
}
struct LeafTape {
    features: Half,
    context: Half,
    projection: Buf,
    film: Buf,
    tokens: Buf,
    pool: Half,
    inverse: Buf,
    hidden: Buf,
    normalized: Half,
    inv: Buf,
    up: Buf,
    gated: Half,
    output_hidden: Buf,
    output_norm: Half,
    output_inv: Buf,
    logits: Buf,
}
impl LeafModel {
    pub fn new(width: usize, seed: u64) -> Res<Self> {
        if ![768, 1024, 1152].contains(&width) {
            return Err("expected head width 768, 1024 or 1152".into());
        }
        let dev = Device::from_source(
            true,
            concat!(
                include_str!("kernels.cu"),
                "\n",
                include_str!("greedy_leaf.cu"),
                "\n",
                include_str!("greedy_leaf_train.cu")
            ),
        )?;
        let shapes = [
            (96, STEM),
            (CTX, 2 * STEM),
            (POOLED, width),
            (0, width),
            (width, 2 * width),
            (width, width),
            (0, width),
            (width, HEAD),
        ];
        let mut rng = Rng::new(seed);
        let mut p = Vec::new();
        for (index, (k, c)) in shapes.into_iter().enumerate() {
            let data = if k == 0 {
                vec![1.; c]
            } else if index == 7 {
                vec![0.; k * c]
            } else {
                let scale = (3. / k as f32).sqrt();
                (0..k * c)
                    .map(|_| ((rng.next() >> 40) as f32 / 8388608. - 1.) * scale)
                    .collect()
            };
            let w = dev.stream.clone_htod(&data).map_err(err)?;
            let hw = dev.cast(&w)?;
            dev.stream.synchronize().map_err(err)?;
            p.push(Param {
                w,
                hw,
                decay: if k == 0 { 0. } else { 0.01 },
            });
        }
        Ok(Self { dev, p, width })
    }
    pub fn parameters(&self) -> usize {
        self.p.iter().map(|p| p.w.len()).sum()
    }
    pub fn width(&self) -> usize {
        self.width
    }
    fn forward(&self, packed: &CudaSlice<u32>, b: usize) -> Res<LeafTape> {
        let d = &self.dev;
        let w = |i: usize| &self.p[i].hw;
        let n = b * 225;
        let h = self.width;
        let mut features = unsafe { d.stream.alloc::<u16>(n * 96) }.map_err(err)?;
        let mut context = unsafe { d.stream.alloc::<u16>(b * CTX) }.map_err(err)?;
        launch!(
            d,
            "leaf_expand",
            threads(n * 96),
            &(b as i32),
            packed,
            &mut features,
            &mut context
        );
        let projection = d.mm(n, 96, STEM, false, false, &features, w(0))?;
        let film = d.mm(b, CTX, 2 * STEM, false, false, &context, w(1))?;
        let mut tokens = unsafe { d.stream.alloc::<f32>(n * STEM) }.map_err(err)?;
        launch!(
            d,
            "leaf_condition",
            threads(n * STEM),
            &((n * STEM) as i32),
            &projection,
            &film,
            &mut tokens
        );
        let mut pool = unsafe { d.stream.alloc::<u16>(b * POOLED) }.map_err(err)?;
        let mut inverse = d.zeros(b * 91)?;
        launch!(
            d,
            "leaf_pool",
            LaunchConfig {
                grid_dim: (91, b as u32, 1),
                block_dim: (32, 1, 1),
                shared_mem_bytes: 0
            },
            &tokens,
            &context,
            &mut pool,
            &mut inverse
        );
        let hidden = d.mm(b, POOLED, h, false, false, &pool, w(2))?;
        let (normalized, inv) = d.norm(&hidden, &self.p[3].w)?;
        let up = d.mm(b, h, 2 * h, false, false, &normalized, w(4))?;
        let mut gatedf = d.zeros(b * h)?;
        launch!(
            d,
            "gate",
            threads(b * h),
            &((b * h) as i32),
            &(h as i32),
            &up,
            &mut gatedf
        );
        let gated = d.cast(&gatedf)?;
        let mut output_hidden = d.mm(b, h, h, false, false, &gated, w(5))?;
        d.add(&hidden, &mut output_hidden, 1.)?;
        let (output_norm, output_inv) = d.norm(&output_hidden, &self.p[6].w)?;
        let logits = d.mm(b, h, HEAD, false, false, &output_norm, w(7))?;
        Ok(LeafTape {
            features,
            context,
            projection,
            film,
            tokens,
            pool,
            inverse,
            hidden,
            normalized,
            inv,
            up,
            gated,
            output_hidden,
            output_norm,
            output_inv,
            logits,
        })
    }
}
pub enum Network {
    Pooled(LeafModel),
    Axial(Model),
}
impl From<LeafModel> for Network {
    fn from(m: LeafModel) -> Self {
        Self::Pooled(m)
    }
}
impl Network {
    pub fn axial(width: usize, blocks: usize, seed: u64) -> Res<Self> {
        if width < 96 || blocks < 2 {
            return Err(
                "full row, column and global heads require width >= 96 and two axes".into(),
            );
        }
        Ok(Self::Axial(Model::construct(
            width,
            blocks,
            seed,
            Architecture::GreedyAxial,
        )?))
    }
    /// Price a nonconstant model at random weights without reading any grade.
    pub fn random_benchmark_head(&mut self, seed: u64) -> Res<()> {
        let (d, p) = match self {
            Self::Pooled(m) => (&m.dev, &mut m.p),
            Self::Axial(m) => (&m.dev, &mut m.p),
        };
        let head = p.last_mut().unwrap();
        let mut rng = Rng::new(seed);
        let scale = (3. * HEAD as f32 / head.w.len() as f32).sqrt() * 0.1;
        let values: Vec<_> = (0..head.w.len())
            .map(|_| ((rng.next() >> 40) as f32 / 8388608. - 1.) * scale)
            .collect();
        d.stream.memcpy_htod(&values, &mut head.w).map_err(err)?;
        d.cast_into(&head.w, &mut head.hw)?;
        d.stream.synchronize().map_err(err)
    }
    pub fn gemm_reference(&self, batch: usize, width: usize) -> Res<(usize, f64)> {
        self.gemm_precision_reference(batch, width, false)
    }
    pub fn gemm_precision_reference(
        &self,
        batch: usize,
        width: usize,
        fp16: bool,
    ) -> Res<(usize, f64)> {
        let d = self.dev();
        let rows = batch * 225;
        let cols = 10 * width;
        let mut a = unsafe { d.stream.alloc::<u16>(rows * width) }.map_err(err)?;
        let mut b = unsafe { d.stream.alloc::<u16>(width * cols) }.map_err(err)?;
        for x in [&mut a, &mut b] {
            let n = x.len();
            launch!(d, "leaf_bench_data", threads(n), &(n as i32), x);
        }
        let mut full = d.zeros(if fp16 { 1 } else { rows * cols })?;
        let mut half = d
            .stream
            .alloc_zeros::<u16>(if fp16 { rows * cols } else { 1 })
            .map_err(err)?;
        let mut run = || {
            if fp16 {
                d.mm_half_into(rows, width, cols, &a, &b, &mut half)
            } else {
                d.mm_into(rows, width, cols, false, false, &a, &b, &mut full)
            }
        };
        run()?;
        d.stream.synchronize().map_err(err)?;
        let start = std::time::Instant::now();
        let mut calls = 0;
        while start.elapsed().as_secs_f64() < 2.0 {
            for _ in 0..16 {
                run()?;
            }
            d.stream.synchronize().map_err(err)?;
            calls += 16;
        }
        Ok((calls, start.elapsed().as_secs_f64()))
    }
    pub fn synchronize(&self) -> Res<()> {
        self.dev().stream.synchronize().map_err(err)
    }
    fn dev(&self) -> &Device {
        match self {
            Self::Pooled(m) => &m.dev,
            Self::Axial(m) => &m.dev,
        }
    }
    fn params(&self) -> &[Param] {
        match self {
            Self::Pooled(m) => &m.p,
            Self::Axial(m) => &m.p,
        }
    }
    /// Tensor parameters before pooling, those after pooling, and MACs/leaf.
    /// FiLM matrices execute once per board. QK and AV see fifteen squares.
    pub fn cost(&self) -> (usize, usize, usize) {
        let n: usize = self.params().iter().map(|p| p.w.len()).sum();
        match self {
            Self::Pooled(m) => {
                let spatial = m.p[0].w.len() + m.p[1].w.len();
                (
                    spatial,
                    n - spatial,
                    225 * m.p[0].w.len() + n - m.p[0].w.len() - 2 * m.width + 3 * 225 * 32,
                )
            }
            Self::Axial(m) => {
                let h = m.width;
                let l = m.blocks;
                let spatial: usize = m.p[..m.p.len() - 3].iter().map(|p| p.w.len()).sum();
                let per_token = 256 * h + l * (19 * h * h + 30 * h) + h * m.kind.pool_width(h);
                let per_board = l * 128 * 2 * h + 128 * 2 * h + 2 * h * h + h * OUTPUT;
                (spatial, n - spatial, 225 * per_token + per_board)
            }
        }
    }
    fn axial_forward(
        m: &Model,
        packed: &CudaSlice<u32>,
        b: usize,
        train: bool,
    ) -> Res<(Buf, Tape)> {
        let d = &m.dev;
        let mut cells = unsafe { d.stream.alloc::<u32>(675 * b) }.map_err(err)?;
        let mut context = d.zeros(128 * b)?;
        launch!(
            d,
            "leaf_unpack",
            threads(675 * b),
            &(b as i32),
            packed,
            &mut cells,
            &mut context
        );
        m.forward_packed(&cells, &context, b, train)
    }
    fn logits(&self, packed: &CudaSlice<u32>, b: usize) -> Res<Buf> {
        match self {
            Self::Pooled(m) => Ok(m.forward(packed, b)?.logits),
            Self::Axial(m) => Ok(Self::axial_forward(m, packed, b, false)?.0),
        }
    }
}
#[path = "greedy_leaf_slots.rs"]
mod slot_events;
pub use slot_events::SlotTiming;

struct Slot {
    input: PinnedHostSlice<u32>,
    output: PinnedHostSlice<f32>,
    packed: CudaSlice<u32>,
    pred: Buf,
    uploaded: CudaEvent,
    computed: CudaEvent,
    done: Arc<CudaEvent>,
    query_after_submit: bool,
    notice: Option<Notice>,
    clock: Option<slot_events::Clock>,
    rows: usize,
}
#[path = "greedy_leaf_audit.rs"]
mod audit;
#[path = "greedy_leaf_training.rs"]
mod training;
pub use training::{Target, TrainReport};
#[path = "greedy_leaf_graph.rs"]
mod graph;
pub struct LeafScorer {
    failure: Option<String>,
    fixed: Option<graph::FixedAxial>,
    model: Network,
    slots: Vec<Slot>,
    waiter: Option<Waiter>,
    last_compute: Option<Arc<CudaEvent>>,
    upload: Arc<CudaStream>,
    download: Arc<CudaStream>,
    capacity: usize,
}
impl LeafScorer {
    pub fn new(model: impl Into<Network>, capacity: usize) -> Res<Self> {
        Self::with_slots(model.into(), capacity, 2)
    }
    pub fn with_half_trunk(model: Network, capacity: usize, half: bool) -> Res<Self> {
        Self::with_options(model, capacity, 2, Some(half))
    }
    pub fn with_slots(model: Network, capacity: usize, slots: usize) -> Res<Self> {
        Self::with_options(model, capacity, slots, None)
    }
    pub fn with_options(
        model: Network,
        capacity: usize,
        slots: usize,
        half: Option<bool>,
    ) -> Res<Self> {
        if !(2..=4).contains(&slots) {
            return Err("in-flight slot count must be 2..=4".into());
        }
        let half = half.unwrap_or(matches!(model, Network::Axial(_)));
        if half && !matches!(model, Network::Axial(_)) {
            return Err("FP16 trunk requires an axial checkpoint".into());
        }
        if !(1..=2048).contains(&capacity) {
            return Err("batch capacity must be 1..2048".into());
        }
        let d = model.dev();
        let ctx = d.stream.context();
        #[cfg(windows)]
        let query_after_submit = matches!(model, Network::Axial(_))
            && ctx.attribute(sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_TCC_DRIVER) == Ok(0);
        #[cfg(not(windows))]
        let query_after_submit = false;
        let completion_flag = if query_after_submit {
            sys::CUevent_flags::CU_EVENT_DISABLE_TIMING
        } else {
            sys::CUevent_flags::CU_EVENT_BLOCKING_SYNC
        };
        let upload = ctx.new_stream().map_err(err)?;
        let download = ctx.new_stream().map_err(err)?;
        let slot = || -> Res<Slot> {
            let event = || {
                ctx.new_event(Some(sys::CUevent_flags::CU_EVENT_DISABLE_TIMING))
                    .map_err(err)
            };
            let mut input = unsafe { ctx.alloc_pinned(capacity * WORDS) }.map_err(err)?;
            input.as_mut_slice().map_err(err)?.fill(0);
            let mut output =
                unsafe { ctx.alloc_pinned_with_flags(capacity * OUT, 0) }.map_err(err)?;
            output.as_mut_slice().map_err(err)?.fill(0.);
            Ok(Slot {
                input,
                output,
                packed: d.stream.alloc_zeros(capacity * WORDS).map_err(err)?,
                pred: d.zeros(capacity * OUT)?,
                uploaded: event()?,
                computed: event()?,
                done: Arc::new(ctx.new_event(Some(completion_flag)).map_err(err)?),
                query_after_submit,
                notice: None,
                clock: None,
                rows: 0,
            })
        };
        let slots = (0..slots).map(|_| slot()).collect::<Res<Vec<_>>>()?;
        let fixed = match &model {
            Network::Axial(m) => Some(graph::FixedAxial::new(m, capacity, half)?),
            _ => None,
        };
        d.stream.synchronize().map_err(err)?;
        let mut scorer = Self {
            failure: None,
            fixed,
            model,
            slots,
            waiter: None,
            last_compute: None,
            upload,
            download,
            capacity,
        };
        if half {
            scorer.verify_half_precision()?;
        }
        Ok(scorer)
    }
    pub fn begin_turn_timing(&mut self) -> Res<()> {
        self.last_compute = None;
        let ctx = self.upload.context();
        for (id, slot) in self.slots.iter_mut().enumerate() {
            match &mut slot.clock {
                Some(clock) => clock.begin_turn(),
                None => slot.clock = Some(slot_events::Clock::new(ctx, id)?),
            }
        }
        Ok(())
    }

    pub fn turn_timing(&self) -> Vec<SlotTiming> {
        self.slots
            .iter()
            .filter_map(|s| s.clock.as_ref().map(|c| c.stats.clone()))
            .collect()
    }

    pub fn tile(&self) -> usize {
        self.fixed.as_ref().map_or(self.capacity, |f| f.tile())
    }
    fn verify_half_precision(&mut self) -> Res<()> {
        let mut data = include_bytes!("greedy_leaf_parity.bin").as_slice();
        let mut leaves = Vec::new();
        while !data.is_empty() {
            leaves.push(Leaf::read_packed(&mut data).map_err(err)?);
        }
        // Bound eager reference allocations independently of the playing batch size.
        for chunk in leaves.chunks(self.capacity.min(16)) {
            let errors = self.graph_errors(chunk)?;
            if errors
                .iter()
                .zip(PRECISION_LIMITS)
                .any(|(e, limit)| *e > limit)
            {
                return Err(format!(
                    "checkpoint FP16 parity exceeded: {errors:?}, limits {PRECISION_LIMITS:?}"
                ));
            }
        }
        Ok(())
    }

    pub fn audit_graph(&mut self, rows: &[Leaf]) -> Res<f32> {
        let maxerr = self.graph_errors(rows)?.into_iter().fold(0f32, f32::max);
        if maxerr > 0.02 {
            return Err(format!("nonzero graph parity error {maxerr:e}"));
        }
        Ok(maxerr)
    }

    fn graph_errors(&mut self, rows: &[Leaf]) -> Res<[f32; 5]> {
        self.submit(0, rows)?;
        let mut out = Vec::new();
        self.collect(0, &mut out)?;
        let d = self.model.dev();
        let packed = &self.slots[0].packed;
        let b = rows.len();
        let logits = self.model.logits(packed, b)?;
        let mut refout = d.zeros(b * OUT)?;
        launch!(
            d,
            "leaf_decode",
            threads(b),
            &(b as i32),
            packed,
            &logits,
            &mut refout
        );
        let values = d.read(&refout)?;
        if !values.iter().all(|v| v.is_finite()) {
            return Err("nonfinite eager reference forecast".into());
        }
        let mut maximum = [0f32; 5];
        for (r, s) in out.iter().zip(values.chunks_exact(OUT)) {
            for (m, error) in maximum
                .iter_mut()
                .zip(r.absolute_errors(&Forecast::from_slice(s)))
            {
                *m = m.max(error);
            }
        }
        Ok(maximum)
    }
    pub fn capacity(&self) -> usize {
        self.capacity
    }
    pub fn submit(&mut self, id: usize, rows: &[Leaf]) -> Res<()> {
        if let Some(e) = &self.failure {
            return Err(e.clone());
        }
        let s = self.slots.get(id).ok_or("invalid slot")?;
        if s.rows != 0 || rows.is_empty() || rows.len() > self.capacity {
            return Err("occupied slot or invalid batch size".into());
        }
        let result = self.enqueue(id, rows);
        if let Err(e) = &result {
            self.failure = Some(e.clone());
        }
        result
    }
    fn enqueue(&mut self, id: usize, rows: &[Leaf]) -> Res<()> {
        let s = &mut self.slots[id];
        for (dst, row) in s
            .input
            .as_mut_slice()
            .map_err(err)?
            .chunks_exact_mut(WORDS)
            .zip(rows)
        {
            dst.copy_from_slice(&row.words);
        }
        if let Some(clock) = &mut s.clock {
            clock.upload(&self.upload)?;
        }
        self.upload
            .memcpy_htod(&s.input, &mut s.packed)
            .map_err(err)?;
        s.uploaded.record(&self.upload).map_err(err)?;
        let d = self.model.dev();
        d.stream.wait(&s.uploaded).map_err(err)?;
        if let Some(clock) = &mut s.clock {
            clock.start(&d.stream, &mut self.last_compute)?;
        }
        let b = rows.len();
        if let Some(fixed) = &mut self.fixed {
            fixed.enqueue(d, s, b)?;
        } else {
            let logits = self.model.logits(&s.packed, b)?;
            launch!(
                d,
                "leaf_decode",
                threads(b),
                &(b as i32),
                &s.packed,
                &logits,
                &mut s.pred
            );
        }
        if let Some(clock) = &mut s.clock {
            clock.end(&d.stream, &mut self.last_compute)?;
        }
        s.computed.record(&d.stream).map_err(err)?;
        self.download.wait(&s.computed).map_err(err)?;
        self.download
            .memcpy_dtoh(&s.pred, &mut s.output)
            .map_err(err)?;
        if let Some(clock) = &mut s.clock {
            clock.downloaded(&self.download)?;
        }
        // A timed-out waiter may still hold the old event across a turn boundary.
        if Arc::strong_count(&s.done) > 1 {
            s.done = Arc::new(
                self.download
                    .context()
                    .new_event(Some(sys::CUevent_flags::CU_EVENT_BLOCKING_SYNC))
                    .map_err(err)?,
            );
        }
        s.done.record(&self.download).map_err(err)?;
        if s.query_after_submit {
            // A single nonblocking query improved delivery on the measured WDDM driver.
            s.done.try_is_complete().map_err(err)?;
        }
        s.rows = b;
        Ok(())
    }
    pub fn ready(&self, id: usize) -> Res<bool> {
        if let Some(e) = &self.failure {
            return Err(e.clone());
        }
        let s = self.slots.get(id).ok_or("invalid slot")?;
        if s.rows == 0 {
            return Err("empty slot".into());
        }
        s.done.try_is_complete().map_err(err)
    }
    pub fn wait_ready(&mut self, id: usize, until: std::time::Instant) -> Res<bool> {
        let ready = self.ready(id)?;
        if std::time::Instant::now() >= until {
            return Ok(false);
        }
        if ready {
            return Ok(true);
        }
        if self.waiter.is_none() {
            self.waiter = Some(Waiter::start()?);
        }
        let slot = &mut self.slots[id];
        if slot.query_after_submit {
            // Bridge this outstanding download once. Subsequent submissions record
            // the blocking event directly and the host worker sleeps in the driver.
            self.upload.wait(&slot.done).map_err(err)?;
            let blocking = self
                .upload
                .record_event(Some(sys::CUevent_flags::CU_EVENT_BLOCKING_SYNC))
                .map_err(err)?;
            slot.done = Arc::new(blocking);
            slot.query_after_submit = false;
        }
        self.waiter.as_ref().unwrap().wait(&slot.done, &mut slot.notice, until)
    }
    pub fn collect(&mut self, id: usize, out: &mut Vec<Forecast>) -> Res<()> {
        if let Some(e) = &self.failure {
            return Err(e.clone());
        }
        let s = self.slots.get_mut(id).ok_or("invalid slot")?;
        if s.rows == 0 {
            return Err("empty slot".into());
        }
        s.done.synchronize().map_err(err)?;
        s.notice = None;
        if let Some(clock) = &mut s.clock {
            clock.collected()?;
        }
        let values = &s.output.as_slice().map_err(err)?[..s.rows * OUT];
        if !values.iter().all(|v| v.is_finite()) {
            self.failure = Some("nonfinite leaf output".into());
            return Err("nonfinite leaf output".into());
        }
        for x in values.chunks_exact(OUT) {
            out.push(Forecast::from_slice(x));
        }
        s.rows = 0;
        Ok(())
    }
}
impl Drop for LeafScorer {
    fn drop(&mut self) {
        // The scorer owns the staging allocations. Fence outstanding copies if
        // the caller abandons a partial turn or an earlier launch failed.
        let _ = self.upload.synchronize();
        let _ = self.model.dev().stream.synchronize();
        let _ = self.download.synchronize();
    }
}
