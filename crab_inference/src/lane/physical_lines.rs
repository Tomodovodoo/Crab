use super::super::PhysicalInput;
use super::*;

const SHAPES: [(usize, usize); 6] = [
    (960, 128),
    (192, 256),
    (256, 256),
    (256, 256),
    (448, 512),
    (256, 8),
];

struct CrossBlock {
    input: Half,
    gate: Buf,
}

struct Tape {
    n: usize,
    features: Half,
    context: Buf,
    half_context: Half,
    geometry: Buf,
    film: Buf,
    blocks: Vec<CrossBlock>,
    lines: Buf,
    pooled: Half,
    readout: Buf,
    hidden: Half,
    logits: Buf,
}

/// All weights and both crossing blocks are shared across axes. Line positions
/// are ordered, and pooling happens only after the two intersection exchanges.
pub struct PhysicalLines {
    device: Device,
    weights: Vec<Param>,
    residual: bool,
}

/// A page of fully observed 4-action, 32-deal fields in the authenticated
/// export order. The arena never creates these training pages.
pub struct PhysicalFields {
    raw: CudaSlice<u8>,
    roots: usize,
}

impl PhysicalLines {
    fn from_weights(values: Vec<Vec<f32>>, residual: bool) -> Res<Self> {
        let device = Device::from_source(
            false,
            concat!(
                include_str!("kernels.cu"),
                "\n",
                include_str!("physical_lines.cu")
            ),
        )?;
        let mut weights = Vec::new();
        for (v, (a, b)) in values.into_iter().zip(SHAPES) {
            if v.len() != a * b || !v.iter().all(|x| x.is_finite()) {
                return Err("invalid physical model weights".into());
            }
            let w = device.stream.clone_htod(&v).map_err(err)?;
            weights.push(Param {
                hw: device.cast(&w)?,
                w,
                decay: 0.01,
            });
        }
        Ok(Self {
            device,
            weights,
            residual,
        })
    }
    pub fn new(seed: u64) -> Res<Self> {
        Self::initialize(seed, false)
    }

    pub fn new_residual(seed: u64) -> Res<Self> {
        Self::initialize(seed, true)
    }

    fn initialize(seed: u64, residual: bool) -> Res<Self> {
        let mut rng = Rng::new(seed);
        let mut values = Vec::new();
        for (i, (a, b)) in SHAPES.into_iter().enumerate() {
            let gain = if i != 5 {
                1.5
            } else if residual {
                0.
            } else {
                0.025
            };
            let scale = gain * (3. / a as f64).sqrt();
            values.push(
                (0..a * b)
                    .map(|_| {
                        ((2. * ((rng.next() >> 11) as f64 / (1u64 << 53) as f64) - 1.) * scale)
                            as f32
                    })
                    .collect(),
            );
        }
        Self::from_weights(values, residual)
    }
    pub fn optimizer(&self) -> Res<Optimizer> {
        let mut states = Vec::new();
        let d = &self.device;
        for w in &self.weights {
            states.push(Moment {
                m: d.zeros(w.w.len())?,
                v: d.zeros(w.w.len())?,
                ema: w.w.clone(),
            });
        }
        Ok(Optimizer { states, step: 0 })
    }
    pub fn synchronize(&self) -> Res<()> {
        self.device.stream.synchronize().map_err(err)
    }
    pub fn save(&self, path: &Path, opt: Option<&Optimizer>) -> Res<()> {
        let mut bytes = if self.residual {
            b"CRABPR01"
        } else {
            b"CRABPL01"
        }
        .to_vec();
        for (i, w) in self.weights.iter().enumerate() {
            for f in self.device.read(opt.map_or(&w.w, |o| &o.states[i].ema))? {
                bytes.extend(f.to_le_bytes());
            }
        }
        fs::write(path, bytes).map_err(err)
    }
    pub fn load(path: &Path) -> Res<Self> {
        let bytes = fs::read(path).map_err(err)?;
        let residual = bytes.starts_with(b"CRABPR01");
        if (!residual && !bytes.starts_with(b"CRABPL01"))
            || bytes.len() != 8 + 4 * SHAPES.iter().map(|(a, b)| a * b).sum::<usize>()
        {
            return Err("invalid physical model file".into());
        }
        let mut words = bytes[8..]
            .chunks_exact(4)
            .map(|b| f32::from_le_bytes(b.try_into().unwrap()));
        Self::from_weights(
            SHAPES
                .iter()
                .map(|(a, b)| words.by_ref().take(a * b).collect())
                .collect(),
            residual,
        )
    }
    fn forward(&self, rows: &[PhysicalInput]) -> Res<Tape> {
        let n = rows.len();
        if n == 0 {
            return Err("empty physical batch".into());
        }
        let d = &self.device;
        let mut board = Vec::with_capacity(675 * n);
        let mut contexts = Vec::with_capacity(192 * n);
        for row in rows {
            if !PhysicalInput::valid_branch(row.context[127], row.context[187], row.context[188]) {
                return Err(
                    "expected a sampled rack and positive scale, or a fixed boundary probability"
                        .into(),
                );
            }
            board.extend(row.cells.iter().flatten().copied());
            contexts.extend(row.context);
        }
        let cells = d.stream.clone_htod(&board).map_err(err)?;
        let context = d.stream.clone_htod(&contexts).map_err(err)?;
        self.forward_device(n, cells, context)
    }

    fn forward_device(&self, n: usize, cells: CudaSlice<u32>, context: Buf) -> Res<Tape> {
        let d = &self.device;
        let mut features = unsafe { d.stream.alloc::<u16>(30 * n * 960) }.map_err(err)?;
        let count = features.len();
        launch!(
            d,
            "physical_expand",
            threads(count),
            &(count as i32),
            &cells,
            &context,
            &mut features
        );
        let half_context = d.cast(&context)?;
        let geometry = d.mm(
            n * 30,
            960,
            128,
            false,
            false,
            &features,
            &self.weights[0].hw,
        )?;
        let film = d.mm(
            n,
            192,
            256,
            false,
            false,
            &half_context,
            &self.weights[1].hw,
        )?;
        let count = n * 30 * 128;
        let mut lines = d.zeros(count)?;
        launch!(
            d,
            "physical_condition",
            threads(count),
            &(count as i32),
            &geometry,
            &film,
            &mut lines
        );
        let mut blocks = Vec::with_capacity(2);
        for j in [2, 3] {
            let mut input = unsafe { d.stream.alloc::<u16>(2 * count) }.map_err(err)?;
            launch!(
                d,
                "physical_cross",
                threads(2 * count),
                &((2 * count) as i32),
                &lines,
                &mut input
            );
            let gate = d.mm(n * 30, 256, 256, false, false, &input, &self.weights[j].hw)?;
            let mut residual = d.zeros(count)?;
            launch!(
                d,
                "gate",
                threads(count),
                &(count as i32),
                &128i32,
                &gate,
                &mut residual
            );
            d.add(&residual, &mut lines, 1.)?;
            blocks.push(CrossBlock { input, gate });
        }
        let mut pooled = unsafe { d.stream.alloc::<u16>(n * 448) }.map_err(err)?;
        launch!(
            d,
            "physical_pool",
            threads(n * 448),
            &((n * 448) as i32),
            &lines,
            &context,
            &mut pooled
        );
        let readout = d.mm(n, 448, 512, false, false, &pooled, &self.weights[4].hw)?;
        let mut gated = d.zeros(n * 256)?;
        launch!(
            d,
            "gate",
            threads(n * 256),
            &((n * 256) as i32),
            &256i32,
            &readout,
            &mut gated
        );
        let hidden = d.cast(&gated)?;
        let logits = d.mm(n, 256, 8, false, false, &hidden, &self.weights[5].hw)?;
        Ok(Tape {
            n,
            features,
            context,
            half_context,
            geometry,
            film,
            blocks,
            lines,
            pooled,
            readout,
            hidden,
            logits,
        })
    }
    fn forecast_device(&self, t: &Tape) -> Res<Buf> {
        let d = &self.device;
        let n = t.n;
        let mut forecast = d.zeros(4 * n)?;
        launch!(
            d,
            "physical_forecast",
            threads(n),
            &(n as i32),
            &i32::from(self.residual),
            &t.logits,
            &t.context,
            &mut forecast
        );
        Ok(forecast)
    }

    /// The first two columns are used together by match_points in both supported formats.
    pub fn predict(&self, rows: &[PhysicalInput]) -> Res<Vec<[f32; 4]>> {
        let t = self.forward(rows)?;
        let forecast = self.forecast_device(&t)?;
        Ok(self
            .device
            .read(&forecast)?
            .chunks_exact(4)
            .map(|p| p.try_into().unwrap())
            .collect())
    }

    /// Wall time to submit a host batch and wait for its values, measured separately.
    /// Keep the same temporary allocations and copy path as ordinary prediction.
    pub fn profile_forecast(&self, rows: &[PhysicalInput]) -> Res<(f64, f64, f32)> {
        let begin = std::time::Instant::now();
        let tape = self.forward(rows)?;
        let forecast = self.forecast_device(&tape)?;
        let submitted = std::time::Instant::now();
        let values = self.device.read(&forecast)?;
        let done = std::time::Instant::now();
        Ok((
            (submitted - begin).as_secs_f64(),
            (done - submitted).as_secs_f64(),
            values[0],
        ))
    }

    /// For the residual format, the GPU returns both the corrected and the
    /// uncorrected sigmoid with identical precision. Add their difference to
    /// the native odds in double precision. A zero correction preserves ties.
    pub fn match_points(&self, input: &PhysicalInput, value: [f32; 4]) -> f64 {
        if input.is_boundary() {
            return input.native_probability();
        }
        if self.residual {
            let native = input.native_probability();
            (native + f64::from(value[0] - value[1])).clamp(0., 1.)
        } else {
            0.5 * f64::from(value[0] + value[1])
        }
    }

    fn linear_back(&self, j: usize, rows: usize, x: &Half, dy: &Buf) -> Res<(Buf, Buf)> {
        let d = &self.device;
        let (a, b) = SHAPES[j];
        let g = d.cast(dy)?;
        Ok((
            d.mm(a, rows, b, true, false, x, &g)?,
            d.mm(rows, b, a, false, true, &g, &self.weights[j].hw)?,
        ))
    }
    fn weight_grads(&self, t: &Tape, scores: &[f32]) -> Res<Vec<Buf>> {
        let d = &self.device;
        let n = t.n;
        if scores.len() != n || n % 2 != 0 {
            return Err("expected complete paired physical worlds".into());
        }
        let targets = d.stream.clone_htod(scores).map_err(err)?;
        self.grads_device(t, &targets, 0.)
    }

    fn grads_device(&self, t: &Tape, targets: &Buf, field_weight: f32) -> Res<Vec<Buf>> {
        let d = &self.device;
        let n = t.n;
        let count = n * 30 * 128;
        let mut out = d.zeros(n * 8)?;
        launch!(
            d,
            "physical_loss",
            threads(n),
            &(n as i32),
            &i32::from(self.residual),
            &t.logits,
            &t.context,
            targets,
            &mut out
        );
        if field_weight > 0. {
            launch!(
                d,
                "physical_field_gradient",
                warps(n / 128),
                &(n as i32),
                &i32::from(self.residual),
                &field_weight,
                &t.logits,
                &t.context,
                targets,
                &mut out
            );
        }
        let (g5, h) = self.linear_back(5, n, &t.hidden, &out)?;
        let mut grad = d.zeros(n * 512)?;
        launch!(
            d,
            "gateback",
            threads(n * 256),
            &((n * 256) as i32),
            &256i32,
            &t.readout,
            &h,
            &mut grad
        );
        let (g4, p) = self.linear_back(4, n, &t.pooled, &grad)?;
        let mut lines = d.zeros(count)?;
        launch!(
            d,
            "physical_pool_back",
            threads(n * 128),
            &((n * 128) as i32),
            &t.lines,
            &p,
            &mut lines
        );
        let mut reversed = vec![g5, g4];
        for (idx, block) in t.blocks.iter().enumerate().rev() {
            let mut grad = d.zeros(2 * count)?;
            launch!(
                d,
                "gateback",
                threads(count),
                &(count as i32),
                &128i32,
                &block.gate,
                &lines,
                &mut grad
            );
            let (g, x) = self.linear_back(idx + 2, n * 30, &block.input, &grad)?;
            launch!(
                d,
                "physical_cross_back",
                threads(count),
                &(count as i32),
                &x,
                &mut lines
            );
            reversed.push(g);
        }
        let mut z = d.zeros(count)?;
        let mut f = d.zeros(n * 256)?;
        launch!(
            d,
            "physical_condition_back",
            threads(n * 128),
            &((n * 128) as i32),
            &t.geometry,
            &t.film,
            &lines,
            &mut z,
            &mut f
        );
        reversed.push(d.mm(192, n, 256, true, false, &t.half_context, &d.cast(&f)?)?);
        reversed.push(d.mm(960, n * 30, 128, true, false, &t.features, &d.cast(&z)?)?);
        reversed.reverse();
        Ok(reversed)
    }
    pub fn upload_fields(&self, packed: &[u8]) -> Res<PhysicalFields> {
        const FIELD: usize = 64 * (8 + 2 * (4 + PhysicalInput::BYTES));
        if packed.is_empty() || packed.len() % FIELD != 0 {
            return Err("expected whole four-action physical fields".into());
        }
        for pair in packed.chunks_exact(FIELD / 64) {
            for row in pair[8..].chunks_exact(4 + PhysicalInput::BYTES) {
                let context = |i: usize| {
                    let offset = 4 * (1 + 675 + i);
                    f32::from_le_bytes(row[offset..offset + 4].try_into().unwrap())
                };
                if !PhysicalInput::valid_branch(context(127), context(187), context(188)) {
                    return Err("invalid sampled or fixed branch in searched training field".into());
                }
            }
        }
        let raw = self.device.stream.clone_htod(packed).map_err(err)?;
        Ok(PhysicalFields {
            raw,
            roots: packed.len() / FIELD,
        })
    }

    fn field_tape(&self, page: &PhysicalFields, ids: &[u32]) -> Res<(Tape, Buf)> {
        if ids.is_empty() || ids.iter().any(|&j| j as usize >= page.roots) {
            return Err("field index beyond uploaded page".into());
        }
        let d = &self.device;
        let n = ids.len() * 128;
        let ids = d.stream.clone_htod(ids).map_err(err)?;
        let mut cells = unsafe { d.stream.alloc::<u32>(675 * n) }.map_err(err)?;
        let mut context = d.zeros(192 * n)?;
        let mut targets = d.zeros(n)?;
        launch!(
            d,
            "physical_field_gather",
            LaunchConfig {
                grid_dim: (n as u32, 1, 1),
                block_dim: (128, 1, 1),
                shared_mem_bytes: 0
            },
            &page.raw,
            &ids,
            &mut cells,
            &mut context,
            &mut targets
        );
        Ok((self.forward_device(n, cells, context)?, targets))
    }

    pub fn train_fields(
        &mut self,
        opt: &mut Optimizer,
        page: &PhysicalFields,
        ids: &[u32],
        weight: f32,
        lr: f32,
    ) -> Res<()> {
        if !weight.is_finite() || weight < 0. {
            return Err("invalid field weight".into());
        }
        let (t, targets) = self.field_tape(page, ids)?;
        let grads = self.grads_device(&t, &targets, weight)?;
        self.update(opt, grads, lr)
    }

    pub fn dump_field_gradient(&self, page: &PhysicalFields, path: &Path) -> Res<()> {
        let (t, targets) = self.field_tape(page, &[0])?;
        let mut bytes = vec![];
        for g in self.grads_device(&t, &targets, 8.)? {
            for v in self.device.read(&g)? {
                bytes.extend((v / 128.).to_le_bytes());
            }
        }
        fs::write(path, bytes).map_err(err)
    }

    pub fn dump_gradient(&self, rows: &[PhysicalInput], scores: &[f32], path: &Path) -> Res<()> {
        let t = self.forward(rows)?;
        let mut bytes = Vec::new();
        for g in self.weight_grads(&t, scores)? {
            for v in self.device.read(&g)? {
                bytes.extend((v / 128.).to_le_bytes());
            }
        }
        fs::write(path, bytes).map_err(err)
    }
    pub fn train(
        &mut self,
        opt: &mut Optimizer,
        rows: &[PhysicalInput],
        scores: &[f32],
        lr: f32,
    ) -> Res<()> {
        let t = self.forward(rows)?;
        let grads = self.weight_grads(&t, scores)?;
        self.update(opt, grads, lr)
    }

    fn update(&mut self, opt: &mut Optimizer, grads: Vec<Buf>, lr: f32) -> Res<()> {
        let d = &self.device;
        opt.step += 1;
        let c1 = 1. / (1. - 0.9f32.powi(opt.step));
        let c2 = 1. / (1. - 0.999f32.powi(opt.step));
        for ((p, m), g) in self.weights.iter_mut().zip(&mut opt.states).zip(grads) {
            let len = p.w.len();
            launch!(
                d,
                "adam",
                threads(len),
                &(len as i32),
                &lr,
                &c1,
                &c2,
                &p.decay,
                &0.995f32,
                &g,
                &mut p.w,
                &mut m.m,
                &mut m.v,
                &mut m.ema
            );
            d.cast_into(&p.w, &mut p.hw)?;
        }
        Ok(())
    }
}
