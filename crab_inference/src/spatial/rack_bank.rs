use super::*;
use crab_core::Rack;

pub struct RackCritic {
    net: Net,
    transfers: RefCell<Option<move_value::FieldTransfers>>,
    head: Vec<Param>,
    density: bool,
    reply: bool,
}

pub fn rack_mask(rack: &Rack) -> u32 {
    if rack[26] > 0 {
        return 0x07ff_fffe;
    }
    rack[..26]
        .iter()
        .enumerate()
        .fold(0, |mask, (t, &n)| mask | ((n > 0) as u32) << (1 + t))
}

/// Private features in last-mover order, independent of the board encoding.
#[derive(Clone)]
pub struct SettlementQuery {
    pub context: [f32; 128],
    pub next_mask: u32,
    pub location: f64,
}

impl SettlementQuery {
    /// Blend the native location with one static reply at the current phase.
    /// The native sign of tempo reverses after that reply. Its kept value
    /// replaces the previous opposing leave already included in the anchor.
    pub fn include_reply(&mut self, equity: f32, previous_leave: f32) {
        let bag = (self.context[108] * 86.).round() as usize;
        let [tempo, slope] = crab_core::player::match_expectation::coefficients(bag, 0);
        let scale = 50. / slope;
        let shift = 0.5 * (2. * tempo * scale + f64::from(previous_leave) - f64::from(equity));
        self.location += shift;
        self.context[111] += (shift / scale) as f32;
        self.context[113] = equity / 50.;
        self.context[114] = 1.;
    }

    pub fn new(
        klv: &crab_core::klv::Klv,
        racks: [Rack; 2],
        kept: [Option<Rack>; 2],
        margin: i32,
        bag: usize,
        scoreless: u8,
    ) -> Self {
        let mut context = [0.; 128];
        let leaves = kept.map(Option::unwrap_or_default);
        for (dst, rack) in context[..108]
            .chunks_exact_mut(27)
            .zip([racks[0], racks[1], leaves[0], leaves[1]])
        {
            for (v, n) in dst.iter_mut().zip(rack) {
                *v = f32::from(n) / 4.;
            }
        }
        let anchor = f64::from(margin) + f64::from(klv.leave_value(&leaves[0]))
            - f64::from(klv.leave_value(&leaves[1]));
        let [bias, slope] = crab_core::player::match_expectation::coefficients(bag, 1);
        context[108] = bag as f32 / 86.;
        context[109] = margin as f32 / 100.;
        context[110] = f32::from(scoreless) / 6.;
        context[111] = (bias + slope * anchor / 50.) as f32;
        context[112] = f32::from(kept[1].is_some());
        Self {
            context,
            next_mask: rack_mask(&racks[1]),
            location: anchor + bias * 50. / slope,
        }
    }
}

pub fn private_query(mut context: [f32; 128], rack: &Rack, blind: bool) -> ([f32; 128], u32) {
    let unseen: f32 = context[27..54].iter().sum();
    for t in 0..27 {
        context[96 + t] = if blind {
            context[82] * 7. * context[27 + t] / (4. * unseen)
        } else {
            f32::from(rack[t]) / 4.
        };
    }
    (context, if blind { 0 } else { rack_mask(rack) })
}

struct Readout {
    slots: Option<Buffer<u16>>,
    inputs: Buf,
    q: Buf,
    k: Arc<Buf>,
    v: Arc<Buf>,
    prob: Buf,
    combined: Buf,
    up: Buf,
    gated: Buf,
    pred: Buf,
}

impl Device {
    fn rack_att(&self, x: &Raw) -> Res<Buf> {
        if !self.half_att {
            let mut a = self.alloc(x.len())?;
            self.stream.memcpy_dtod(x, &mut *a).map_err(err)?;
            return Ok(a);
        }
        let mut a = self.att(x.len())?;
        launch!(
            self,
            "rack_to_att",
            threads(x.len()),
            &(x.len() as i32),
            x,
            &mut a
        );
        Ok(a)
    }
    fn rack_real(&self, n: usize, x: &Raw, scale: f32) -> Res<Buf> {
        let mut y = self.alloc(n)?;
        launch!(
            self,
            "rack_att_real",
            threads(n),
            &(n as i32),
            &scale,
            x,
            &mut y
        );
        Ok(y)
    }
}

impl RackCritic {
    pub fn new(spec: &str, precision: Precision) -> Res<Self> {
        Self::with_move_embeddings(spec, precision, false)
    }

    fn with_move_embeddings(spec: &str, precision: Precision, moves: bool) -> Res<Self> {
        Self::query_network(spec, precision, moves, 2)
    }

    fn query_network(spec: &str, precision: Precision, moves: bool, outputs: usize) -> Res<Self> {
        let spec = Spec::parse(spec)?;
        if !spec.public {
            return Err("rack bank needs a public stem".into());
        }
        let net = Net::new(&spec, 77052, precision)?;
        let c = spec.width;
        let mut rng = Rng::new(77053);
        let mut head = Vec::new();
        for (input, output) in [(128, c), (c, c), (c, c), (c, 4 * c), (2 * c, outputs)]
            .into_iter()
            .chain(moves.then_some((52, c)))
        {
            let init: Vec<_> = (0..input * output)
                .map(|_| ((rng.next() >> 40) as f32 / 8388608. - 1.) / (input as f32).sqrt())
                .collect();
            let w = net.dev.stream.clone_htod(&init).map_err(err)?;
            head.push(Param {
                hw: net.dev.cast(&w)?.into_raw(),
                ema: net.dev.stream.clone_dtod(&w).map_err(err)?,
                m: net.dev.zeros(init.len())?.into_raw(),
                v: net.dev.zeros(init.len())?.into_raw(),
                w,
                decay: true,
            });
        }
        Ok(Self {
            net,
            transfers: RefCell::new(None),
            head,
            density: false,
            reply: false,
        })
    }

    pub fn new_settled(spec: &str, precision: Precision) -> Res<Self> {
        let mut model = Self::new(spec, precision)?;
        // Zero residual means exactly native predictions across every world.
        let head = model.head.last_mut().unwrap();
        head.w = model.net.dev.zeros(head.w.len())?.into_raw();
        head.hw = model.net.dev.cast(&head.w)?.into_raw();
        head.ema = model.net.dev.zeros(head.w.len())?.into_raw();
        Ok(model)
    }

    pub fn new_density(spec: &str, precision: Precision, reply: bool) -> Res<Self> {
        let mut net = Self::new_settled(spec, precision)?;
        net.density = true;
        net.reply = reply;
        Ok(net)
    }

    fn readout(
        &self,
        b: usize,
        r: usize,
        tokens: &Raw,
        cells: &CudaSlice<u32>,
        inputs: Buf,
        masks: &CudaSlice<u32>,
        slots: Option<Buffer<u16>>,
    ) -> Res<Readout> {
        let (k, v) = self.project_board(b, tokens)?;
        self.attend(b, r, tokens, cells, inputs, masks, slots, k, v)
    }

    fn project_board(&self, b: usize, tokens: &Raw) -> Res<(Arc<Buf>, Arc<Buf>)> {
        let d = &self.net.dev;
        let c = self.net.spec.width;
        let project = |i| {
            d.rack_att(&*d.mm(
                b * 225,
                c,
                c,
                false,
                false,
                Op::Act(tokens),
                Op::Weight(&self.head[i]),
                1.,
            )?)
        };
        Ok((Arc::new(project(1)?), Arc::new(project(2)?)))
    }
    fn attend(
        &self,
        b: usize,
        r: usize,
        tokens: &Raw,
        cells: &CudaSlice<u32>,
        inputs: Buf,
        masks: &CudaSlice<u32>,
        slots: Option<Buffer<u16>>,
        k: Arc<Buf>,
        v: Arc<Buf>,
    ) -> Res<Readout> {
        let d = &self.net.dev;
        let c = self.net.spec.width;
        let w = |i: usize| Op::Weight(&self.head[i]);
        let mut qraw = d.mm(b * r, 128, c, false, false, Op::Real(&inputs), w(0), 1.)?;
        if let Some(s) = &slots {
            launch!(
                d,
                "move_message",
                threads(b * r * c),
                &((b * r) as i32),
                &(r as i32),
                &(c as i32),
                s,
                tokens,
                &self.head[5].w,
                &mut qraw,
                &0u64,
                &0u64,
                &0u64
            );
        }
        let q = d.rack_att(&qraw)?;
        let mut prob = d.bmm(true, false, 225, r, c, &k, c, &q, c, 225, b)?;
        launch!(
            d,
            "rack_softmax",
            warps(b * r),
            &(r as i32),
            &(1. / (c as f32).sqrt()),
            cells,
            masks,
            &mut prob
        );
        let pooled = d.bmm(false, false, c, r, 225, &v, c, &prob, 225, c, b)?;
        let n = b * r * c;
        let mut combined = d.act(n)?;
        launch!(
            d,
            "rack_residual",
            threads(n),
            &(n as i32),
            &qraw,
            &pooled,
            &mut combined
        );
        let up = d.mm(b * r, c, 4 * c, false, false, Op::Act(&combined), w(3), 1.)?;
        let mut gated = d.act(2 * n)?;
        launch!(
            d,
            "gate",
            threads(2 * n),
            &((2 * n) as i32),
            &((2 * c) as i32),
            &up,
            &mut gated
        );
        let pred = d.mm(b * r, 2 * c, self.head[4].w.len() / (2 * c), false, false, Op::Act(&gated), w(4), 1.)?;
        Ok(Readout {
            slots,
            inputs,
            q,
            k,
            v,
            prob,
            combined,
            up,
            gated,
            pred,
        })
    }
    fn forward_slots(
        &self,
        cells: &[[[u32; 3]; 225]],
        inputs: &[[f32; 128]],
        masks: &[u32],
        slots: Option<&[[u16; 7]]>,
        training: bool,
    ) -> Res<(Trunk, Buf, Readout)> {
        let b = cells.len();
        if !(1..=512).contains(&b) || inputs.len() % b != 0 || inputs.len() != masks.len() {
            return Err("invalid input shape".into());
        }
        let r = inputs.len() / b;
        if !(1..=512).contains(&r) {
            return Err("invalid rack count".into());
        }
        let d = &self.net.dev;
        let cells = d.packed_cells.upload(cells.as_flattened().as_flattened())?;
        let ctx = d.zeros(b * 64)?;
        let trunk = self.net.forward_trunk(&cells, &ctx, b, None, training)?;
        let inputs = d.scratch.upload(inputs.as_flattened())?;
        let masks = d.packed_cells.upload(masks)?;
        let slots = slots
            .map(|s| d.packed_slots.upload(s.as_flattened()))
            .transpose()?;
        let y = self.readout(b, r, &trunk.normed, &cells, inputs, &masks, slots)?;
        Ok((trunk, ctx, y))
    }
    pub fn predict_rows(
        &self,
        cells: &[[[u32; 3]; 225]],
        inputs: &[[f32; 128]],
        masks: &[u32],
    ) -> Res<Vec<f32>> {
        let (_, _, y) = self.forward_slots(cells, inputs, masks, None, false)?;
        self.net.dev.read(&y.pred)
    }
    pub fn uses_reply(&self) -> bool {
        self.reply
    }

    /// Adjacent queries share a board encoding. Forecasts give terminal
    /// match points (ties count half) and spread from the last mover's seat.
    pub fn predict_settled(
        &self,
        cells: &[[[u32; 3]; 225]],
        queries: &[&SettlementQuery],
    ) -> Res<Vec<[f64; 2]>> {
        if queries.iter().any(|q| (q.context[114] == 1.) != self.reply) {
            return Err("reply context mismatch".into());
        }
        let inputs = queries.iter().map(|q| q.context).collect::<Vec<_>>();
        let masks = queries.iter().map(|q| q.next_mask).collect::<Vec<_>>();
        let raw = self.predict_rows(cells, &inputs, &masks)?;
        if raw.len() != 2 * queries.len() || raw.iter().any(|v| !v.is_finite()) {
            return Err("invalid settlement output".into());
        }
        Ok(queries
            .iter()
            .zip(raw.chunks_exact(2))
            .map(|(q, y)| {
                let odds = if self.density {
                    let bag = (q.context[108] * 86.).round() as usize;
                    let slope = crab_core::player::match_expectation::coefficients(bag, 1)[1];
                    (f64::from(q.context[111]) + slope * f64::from(y[1]))
                        * (-f64::from(y[0]).tanh()).exp()
                } else {
                    f64::from(q.context[111]) + f64::from(y[0])
                };
                [
                    1. / (1. + (-odds).exp()),
                    q.location + 50. * f64::from(y[1]),
                ]
            })
            .collect())
    }

    pub fn predict(
        &self,
        cells: &[[[u32; 3]; 225]],
        contexts: &[[f32; 128]],
        racks: &[Rack],
    ) -> Res<Vec<f32>> {
        if cells.len() != contexts.len() {
            return Err("board/context count".into());
        }
        let (inputs, masks): (Vec<_>, Vec<_>) = contexts
            .iter()
            .flat_map(|ctx| racks.iter().map(|rack| private_query(*ctx, rack, false)))
            .unzip();
        self.predict_rows(cells, &inputs, &masks)
    }

    fn head_grad(
        &self,
        b: usize,
        r: usize,
        tokens: &Raw,
        read: &Readout,
        dy: &Raw,
    ) -> Res<(Vec<Buf>, Buf)> {
        let (d, c, n) = (&self.net.dev, self.net.spec.width, b * r);
        let w = |i: usize| Op::Weight(&self.head[i]);
        let outputs = self.head[4].w.len() / (2 * c);
        let go = d.mm(
            2 * c,
            n,
            outputs,
            true,
            false,
            Op::Act(&read.gated),
            Op::Real(dy),
            1.,
        )?;
        let dg = d.mm(n, outputs, 2 * c, false, true, Op::Real(dy), w(4), 1.)?;
        let mut du = d.act(n * 4 * c)?;
        launch!(
            d,
            "gate_back",
            threads(n * 2 * c),
            &((n * 2 * c) as i32),
            &((2 * c) as i32),
            &read.up,
            &dg,
            &mut du
        );
        let gu = d.mm(
            c,
            n,
            4 * c,
            true,
            false,
            Op::Act(&read.combined),
            Op::Act(&du),
            1.,
        )?;
        let dx = d.mm(n, 4 * c, c, false, true, Op::Act(&du), w(3), 1.)?;
        let da = d.rack_att(&dx)?;
        let dv = d.bmm(false, true, c, 225, r, &da, c, &read.prob, 225, c, b)?;
        let mut ds = d.bmm(true, false, 225, r, c, &read.v, c, &da, c, 225, b)?;
        launch!(d, "full_softmax_back", warps(n), &read.prob, &mut ds);
        let dk = d.bmm(false, true, c, 225, r, &read.q, c, &ds, 225, c, b)?;
        let dq = d.bmm(false, false, c, r, 225, &read.k, c, &ds, 225, c, b)?;
        let scale = 1. / (c as f32).sqrt();
        let mut query_grad = d.alloc(n * c)?;
        launch!(
            d,
            "rack_att_grad",
            threads(n * c),
            &((n * c) as i32),
            &scale,
            &dq,
            &dx,
            &mut query_grad
        );
        let gq = d.mm(
            128,
            n,
            c,
            true,
            false,
            Op::Real(&read.inputs),
            Op::Real(&query_grad),
            1.,
        )?;
        let key_grad = d.rack_real(b * 225 * c, &dk, scale)?;
        let value_grad = d.rack_real(b * 225 * c, &dv, 1.)?;
        let gk = d.mm(
            c,
            b * 225,
            c,
            true,
            false,
            Op::Act(tokens),
            Op::Real(&key_grad),
            1.,
        )?;
        let gv = d.mm(
            c,
            b * 225,
            c,
            true,
            false,
            Op::Act(tokens),
            Op::Real(&value_grad),
            1.,
        )?;
        let mut dn = d.mm(b * 225, c, c, false, true, Op::Real(&key_grad), w(1), 1.)?;
        let dn_v = d.mm(b * 225, c, c, false, true, Op::Real(&value_grad), w(2), 1.)?;
        launch!(
            d,
            "accumulate",
            threads(dn.len()),
            &(dn.len() as i32),
            &dn_v,
            &mut dn
        );
        let mut grads = vec![gq, gk, gv, gu, go];
        if let Some(slots) = &read.slots {
            let mut ge = d.zeros(52 * c)?;
            launch!(
                d,
                "move_message",
                threads(n * c),
                &(n as i32),
                &(r as i32),
                &(c as i32),
                slots,
                tokens,
                &self.head[5].w,
                &0u64,
                &query_grad,
                &mut dn,
                &mut ge
            );
            grads.push(ge);
        }
        Ok((grads, dn))
    }
    pub fn train(
        &mut self,
        cells: &[[[u32; 3]; 225]],
        inputs: &[[f32; 128]],
        masks: &[u32],
        labels: &[[f32; 2]],
        lr: f32,
    ) -> Res<()> {
        if cells.len() % 2 != 0 || labels.len() != inputs.len() || !(lr > 0. && lr.is_finite()) {
            return Err("expected paired boards with labels".into());
        }
        let (trunk, ctx, y) = self.forward_slots(cells, inputs, masks, None, true)?;
        let (n, b) = (inputs.len(), cells.len());
        let d = &self.net.dev;
        let target = d.scratch.upload(labels.as_flattened())?;
        let mut dy = d.alloc(2 * n)?;
        let scale = self.net.derivative_scale();
        launch!(
            d,
            "rack_loss",
            threads(n),
            &(n as i32),
            &((n / b) as i32),
            &scale,
            &target,
            &y.pred,
            &mut dy
        );
        self.update_from_readout(trunk, ctx, y, dy, b, n, lr)
    }

    /// One factual outcome per board. Labels are terminal MP and terminal
    /// spread minus the logistic location in units of 50 points.
    pub fn train_settled(
        &mut self,
        cells: &[[[u32; 3]; 225]],
        inputs: &[[f32; 128]],
        masks: &[u32],
        labels: &[[f32; 2]],
        lr: f32,
    ) -> Res<()> {
        let n = cells.len();
        if labels.len() != n || inputs.len() != n || !(lr > 0. && lr.is_finite()) {
            return Err("expected one settlement per afterboard".into());
        }
        let (trunk, ctx, y) = self.forward_slots(cells, inputs, masks, None, true)?;
        let d = &self.net.dev;
        let target = d.scratch.upload(labels.as_flattened())?;
        let mut dy = d.alloc(2 * n)?;
        if self.density {
            // Supply native slopes explicitly so CUDA and Rust share a single calibration table.
            let slopes = inputs
                .iter()
                .map(|q| {
                    crab_core::player::match_expectation::coefficients(
                        (q[108] * 86.).round() as usize,
                        1,
                    )[1] as f32
                })
                .collect::<Vec<_>>();
            let slopes = d.scratch.upload(&slopes)?;
            launch!(
                d,
                "density_loss",
                threads(n),
                &(n as i32),
                &self.net.derivative_scale(),
                &target,
                &y.inputs,
                &slopes,
                &y.pred,
                &mut dy
            );
        } else {
            launch!(
                d,
                "settled_rack_loss",
                threads(n),
                &(n as i32),
                &self.net.derivative_scale(),
                &target,
                &y.inputs,
                &y.pred,
                &mut dy
            );
        }
        self.update_from_readout(trunk, ctx, y, dy, n, n, lr)
    }

    fn update_from_readout(
        &mut self,
        trunk: Trunk,
        ctx: Buf,
        y: Readout,
        dy: Buf,
        b: usize,
        n: usize,
        lr: f32,
    ) -> Res<()> {
        let scale = self.net.derivative_scale();
        let (gh, dn) = self.head_grad(b, n / b, &trunk.normed, &y, &dy)?;
        let (gt, _) = self.net.backward_tokens(trunk, &ctx, &dn)?;
        self.net.update(&gt, lr)?;
        let step = self.net.step;
        Net::update_group(
            &self.net.dev,
            &mut self.head,
            &gh,
            lr,
            1. / (1. - 0.9f32.powi(step)),
            1. / (1. - 0.999f32.powi(step)),
            self.net.ema.min((step - 1) as f32 / (step + 1) as f32),
            1. / scale,
            self.net.weight_decay,
            None,
        )
    }
    pub fn synchronize(&self) -> Res<()> {
        self.net.synchronize()
    }
    pub fn save(&self, path: &Path, blind: bool) -> Res<()> {
        self.save_as(path, blind, b"CRABRK01")
    }
    pub fn save_settled(&self, path: &Path) -> Res<()> {
        self.save_as(
            path,
            false,
            if self.reply {
                b"CRABJD02"
            } else if self.density {
                b"CRABJD01"
            } else {
                b"CRABJR01"
            },
        )
    }
    fn save_as(&self, path: &Path, blind: bool, magic: &[u8; 8]) -> Res<()> {
        let mut bytes = magic.to_vec();
        bytes.push(u8::from(blind));
        let spec = self.net.spec.text();
        bytes.extend((spec.len() as u32).to_le_bytes());
        bytes.extend(spec.as_bytes());
        for p in self.net.p.iter().chain(&self.head) {
            for x in self.net.dev.read(&p.w)? {
                if !x.is_finite() {
                    return Err("nonfinite rack critic".into());
                }
                bytes.extend(x.to_le_bytes());
            }
        }
        std::fs::write(path, bytes).map_err(err)
    }
    pub fn load(path: &Path, precision: Precision) -> Res<(Self, bool)> {
        Self::load_as(path, precision, b"CRABRK01")
    }
    pub fn load_settled(path: &Path, precision: Precision) -> Res<Self> {
        use std::io::Read;
        let mut magic = [0; 8];
        std::fs::File::open(path)
            .and_then(|mut f| f.read_exact(&mut magic))
            .map_err(err)?;
        if magic != *b"CRABJR01" && magic != *b"CRABJD01" && magic != *b"CRABJD02" {
            return Err("invalid settlement model".into());
        }
        let (mut model, blind) = Self::load_as(path, precision, &magic)?;
        model.reply = magic == *b"CRABJD02";
        model.density = magic == *b"CRABJD01" || model.reply;
        if blind {
            return Err("unexpected blind settlement model".into());
        }
        Ok(model)
    }
    fn load_as(path: &Path, precision: Precision, magic: &[u8; 8]) -> Res<(Self, bool)> {
        let bytes = std::fs::read(path).map_err(err)?;
        if bytes.len() < 13 || &bytes[..8] != magic || bytes[8] > 1 {
            return Err("invalid rack critic header".into());
        }
        let end = 13 + u32::from_le_bytes(bytes[9..13].try_into().unwrap()) as usize;
        let spec = std::str::from_utf8(bytes.get(13..end).ok_or("spec length")?).map_err(err)?;
        let mut model = if magic == b"CRABRP03" {
            Self::query_network(spec, precision, true, 4)?
        } else {
            Self::with_move_embeddings(spec, precision, magic == b"CRABMV01")?
        };
        let n: usize = model
            .net
            .p
            .iter()
            .chain(&model.head)
            .map(|p| p.w.len())
            .sum();
        if bytes.len() - end != n * 4 {
            return Err("invalid rack critic checkpoint size".into());
        }
        let mut values = bytes[end..]
            .chunks_exact(4)
            .map(|b| f32::from_le_bytes(b.try_into().unwrap()));
        for p in model.net.p.iter_mut().chain(&mut model.head) {
            let host: Vec<_> = values.by_ref().take(p.w.len()).collect();
            if !host.iter().all(|x| x.is_finite()) {
                return Err("nonfinite rack critic".into());
            }
            model
                .net
                .dev
                .stream
                .memcpy_htod(&host, &mut p.w)
                .map_err(err)?;
            p.hw = model.net.dev.cast(&p.w)?.into_raw();
        }
        model.net.dev.weights_changed();
        Ok((model, bytes[8] != 0))
    }
}
mod audit;
pub mod move_value;
pub use audit::{audit, audit_moves};
