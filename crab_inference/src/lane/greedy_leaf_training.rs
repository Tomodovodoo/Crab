use super::*;
#[derive(Clone)]
pub struct Target {
    pub terminal_spread: i16,
    pub root_sign: i8,
    pub learnable: bool,
    pub exposed: bool,
    pub native_mp: f32,
}
pub struct TrainReport {
    pub wdl_ce: f32,
    pub spread_ce: f32,
    pub gap_mse: f32,
    pub absolute_norm: f64,
    pub absolute_contrast_dot: f64,
    pub contrast_norm: f64,
    pub combined_norm: f64,
    pub contrast_weight: f64,
    pub contrast_share: f64,
}
impl LeafModel {
    pub(super) fn backward(&self, t: &LeafTape, dy: &Buf, b: usize) -> Res<Vec<Buf>> {
        let d = &self.dev;
        let h = self.width;
        let n = 225 * b;
        let linear =
            |idx: usize, rows: usize, k: usize, c: usize, x: &Half, dy: &Buf| -> Res<(Buf, Buf)> {
                let delta = d.cast(dy)?;
                Ok((
                    d.mm(k, rows, c, true, false, x, &delta)?,
                    d.mm(rows, c, k, false, true, &delta, &self.p[idx].hw)?,
                ))
            };
        let norm = |idx: usize, x: &Buf, inv: &Buf, dy: &Buf| -> Res<(Buf, Buf)> {
            let mut dx = d.zeros(x.len())?;
            let mut dg = d.zeros(h)?;
            launch!(
                d,
                "normback",
                warps(b),
                &(h as i32),
                x,
                &self.p[idx].w,
                inv,
                dy,
                &mut dx,
                &mut dg
            );
            Ok((dg, dx))
        };
        let (g7, dout) = linear(7, b, h, HEAD, &t.output_norm, dy)?;
        let (g6, residual) = norm(6, &t.output_hidden, &t.output_inv, &dout)?;
        let (g5, gate) = linear(5, b, h, h, &t.gated, &residual)?;
        let mut up = d.zeros(2 * b * h)?;
        launch!(
            d,
            "gateback",
            threads(b * h),
            &((b * h) as i32),
            &(h as i32),
            &t.up,
            &gate,
            &mut up
        );
        let (g4, dn) = linear(4, b, h, 2 * h, &t.normalized, &up)?;
        let (g3, mut dx) = norm(3, &t.hidden, &t.inv, &dn)?;
        d.add(&residual, &mut dx, 1.)?;
        let (g2, dp) = linear(2, b, POOLED, h, &t.pool, &dx)?;
        let mut dz = d.zeros(n * STEM)?;
        let mut da = d.zeros(n * STEM)?;
        launch!(
            d,
            "leaf_token_back",
            warps(n),
            &(n as i32),
            &t.projection,
            &t.film,
            &t.tokens,
            &t.pool,
            &t.inverse,
            &dp,
            &mut dz,
            &mut da
        );
        let mut df = d.zeros(b * 2 * STEM)?;
        launch!(
            d,
            "leaf_film_back",
            threads(b * STEM),
            &(b as i32),
            &t.projection,
            &t.film,
            &da,
            &mut df
        );
        let g0 = d.mm(96, n, STEM, true, false, &t.features, &d.cast(&dz)?)?;
        let g1 = d.mm(CTX, b, 2 * STEM, true, false, &t.context, &d.cast(&df)?)?;
        Ok(vec![g0, g1, g2, g3, g4, g5, g6, g7])
    }
}
impl Network {
    pub fn optimizer(&self) -> Res<Optimizer> {
        let d = self.dev();
        Ok(Optimizer {
            states: self
                .params()
                .iter()
                .map(|p| {
                    Ok(Moment {
                        m: d.zeros(p.w.len())?,
                        v: d.zeros(p.w.len())?,
                        ema: d.stream.clone_dtod(&p.w).map_err(err)?,
                    })
                })
                .collect::<Res<_>>()?,
            step: 0,
        })
    }
    pub(super) fn objectives(
        &self,
        packed: &CudaSlice<u32>,
        meta: &Buf,
        raw: &Buf,
        b: usize,
        exposed: usize,
    ) -> Res<(Buf, Buf, Buf)> {
        let d = self.dev();
        let mut pred = d.zeros(b * OUT)?;
        launch!(
            d,
            "leaf_decode",
            threads(b),
            &(b as i32),
            packed,
            raw,
            &mut pred
        );
        let mut absolute = d.zeros(b * HEAD)?;
        let mut contrast = d.zeros(b * HEAD)?;
        let mut losses = d.zeros(3)?;
        launch!(
            d,
            "leaf_objective",
            threads(b),
            &(b as i32),
            &(128. / exposed as f32),
            packed,
            meta,
            &pred,
            &mut absolute,
            &mut contrast,
            &mut losses
        );
        Ok((absolute, contrast, losses))
    }
    /// A batch contains contiguous complete same-deal, same-depth sibling groups.
    pub fn train(
        &mut self,
        opt: &mut Optimizer,
        leaves: &[Leaf],
        targets: &[Target],
        lengths: &[usize],
        lr: f32,
    ) -> Res<TrainReport> {
        let b = leaves.len();
        if b == 0
            || b != targets.len()
            || lengths.iter().sum::<usize>() != b
            || lengths.iter().any(|&n| !(2..=12).contains(&n))
            || !lr.is_finite()
            || lr <= 0.
        {
            return Err("invalid greedy leaf training batch".into());
        }
        let exposed = targets.iter().filter(|t| t.exposed).count();
        if exposed == 0 {
            return Err("batch has no absolute exposures".into());
        }
        let mut offset = 0;
        let mut labels = Vec::with_capacity(b * 7);
        for &n in lengths {
            for t in &targets[offset..offset + n] {
                if t.terminal_spread == i16::MIN
                    || t.root_sign.abs() != 1
                    || !t.native_mp.is_finite()
                    || !(0.0..=1.0).contains(&t.native_mp)
                    || (t.learnable && !t.exposed)
                {
                    return Err("invalid greedy leaf target".into());
                }
                labels.extend([
                    t.terminal_spread as f32,
                    t.root_sign as f32,
                    u8::from(t.learnable) as f32,
                    u8::from(t.exposed) as f32,
                    t.native_mp,
                    offset as f32,
                    n as f32,
                ]);
            }
            offset += n;
        }
        let words: Vec<_> = leaves
            .iter()
            .flat_map(|s| s.words.iter().copied())
            .collect();
        let d = self.dev();
        let packed = d.stream.clone_htod(&words).map_err(err)?;
        let meta = d.stream.clone_htod(&labels).map_err(err)?;
        let (mut a, g, losses) = match self {
            Self::Pooled(m) => {
                let tape = m.forward(&packed, b)?;
                let (a, g, losses) = self.objectives(&packed, &meta, &tape.logits, b, exposed)?;
                let Self::Pooled(m) = self else {
                    unreachable!()
                };
                (m.backward(&tape, &a, b)?, m.backward(&tape, &g, b)?, losses)
            }
            Self::Axial(m) => {
                let (raw, t) = Self::axial_forward(m, &packed, b, true)?;
                let (a, g, losses) = self.objectives(&packed, &meta, &raw, b, exposed)?;
                let Self::Axial(m) = self else { unreachable!() };
                let a = m.backward_layers(
                    &t,
                    m.dev.cast(&a)?,
                    true,
                    None,
                    t.hot.as_ref(),
                    t.layers.iter(),
                )?;
                (a, m.backward_device(t, m.dev.cast(&g)?, true)?, losses)
            }
        };
        let d = self.dev();
        let mut norms = d.zeros(3)?;
        // For the pooled control only its actual spatial stem is the trunk.
        let trunk = match self {
            Self::Pooled(_) => 2,
            Self::Axial(m) => m.p.len() - 3,
        };
        let d = self.dev();
        for (u, v) in a[..trunk].iter().zip(&g) {
            launch!(
                d,
                "leaf_grad_metrics",
                threads(u.len()),
                &(u.len() as i32),
                u,
                v,
                &mut norms
            );
        }
        let v = d.read(&norms)?;
        let metrics = d.read(&losses)?;
        let (aa, gg, ag) = (v[0] as f64, v[1] as f64, v[2] as f64);
        let t = 0.15f64.powi(2);
        // Solve ||lambda*g|| / ||a+lambda*g|| = 0.15, including the measured
        // gradient inner product. At initialization both trunk gradients vanish.
        let weight = if aa > 0. && gg > 0. {
            (t * ag + ((t * ag).powi(2) + t * (1. - t) * aa * gg).sqrt()) / ((1. - t) * gg)
        } else {
            0.
        };
        let mixed = (aa + 2. * weight * ag + weight * weight * gg)
            .max(0.)
            .sqrt();
        if ![aa, gg, ag, weight, mixed].iter().all(|v| v.is_finite()) {
            return Err("nonfinite trunk gradient".into());
        }
        for (u, v) in a.iter_mut().zip(&g) {
            d.add(v, u, weight as f32)?;
        }
        let (d, p) = match self {
            Self::Axial(m) => (&m.dev, &mut m.p),
            Self::Pooled(m) => (&m.dev, &mut m.p),
        };
        if opt.states.len() != p.len() {
            return Err("optimizer shape mismatch".into());
        }
        opt.step += 1;
        let (c1, c2) = (
            1. / (1. - 0.9f32.powi(opt.step)),
            1. / (1. - 0.999f32.powi(opt.step)),
        );
        let ema =
            crate::lane::SEARCHED_EMA_DECAY.min((opt.step - 1) as f32 / (opt.step + 1) as f32);
        for ((p, s), u) in p.iter_mut().zip(&mut opt.states).zip(&a) {
            launch!(
                d,
                "adam",
                threads(u.len()),
                &(u.len() as i32),
                &lr,
                &c1,
                &c2,
                &p.decay,
                &ema,
                u,
                &mut p.w,
                &mut s.m,
                &mut s.v,
                &mut s.ema
            );
            d.cast_into(&p.w, &mut p.hw)?;
        }
        Ok(TrainReport {
            wdl_ce: metrics[0],
            spread_ce: metrics[1],
            gap_mse: metrics[2],
            absolute_norm: aa.sqrt(),
            absolute_contrast_dot: ag,
            contrast_norm: gg.sqrt(),
            combined_norm: mixed,
            contrast_weight: weight,
            contrast_share: if mixed > 0. {
                weight * gg.sqrt() / mixed
            } else {
                0.
            },
        })
    }
    pub fn save_training(&self, opt: &Optimizer, path: &Path) -> Res<()> {
        use std::io::{BufWriter, Write};
        let mut f = BufWriter::new(fs::File::create_new(path).map_err(err)?);
        let tag = match self {
            Self::Axial(_) => 1u8,
            Self::Pooled(_) => 0,
        };
        f.write_all(b"CRABGO01")
            .and_then(|_| f.write_all(&[tag]))
            .and_then(|_| f.write_all(&opt.step.to_le_bytes()))
            .map_err(err)?;
        for (p, s) in self.params().iter().zip(&opt.states) {
            f.write_all(&(p.w.len() as u64).to_le_bytes())
                .map_err(err)?;
            for a in [&p.w, &s.m, &s.v, &s.ema] {
                let values = self.dev().read(a)?;
                let bytes: Vec<_> = values.into_iter().flat_map(f32::to_le_bytes).collect();
                f.write_all(&bytes).map_err(err)?;
            }
        }
        f.flush().map_err(err)
    }
    pub fn restore_training(&mut self, opt: &mut Optimizer, path: &Path) -> Res<usize> {
        use std::io::{BufReader, Read};
        let mut f = BufReader::new(fs::File::open(path).map_err(err)?);
        let mut header = [0u8; 13];
        f.read_exact(&mut header).map_err(err)?;
        let tag = match self {
            Self::Axial(_) => 1,
            Self::Pooled(_) => 0,
        };
        if &header[..8] != b"CRABGO01" || header[8] != tag {
            return Err("invalid greedy optimizer snapshot".into());
        }
        opt.step = i32::from_le_bytes(header[9..13].try_into().unwrap());
        let steps = usize::try_from(opt.step).map_err(err)?;
        let (d, params) = match self {
            Self::Axial(m) => (&m.dev, &mut m.p),
            Self::Pooled(m) => (&m.dev, &mut m.p),
        };
        for (p, s) in params.iter_mut().zip(&mut opt.states) {
            let mut len = [0; 8];
            f.read_exact(&mut len).map_err(err)?;
            if u64::from_le_bytes(len) != p.w.len() as u64 {
                return Err("snapshot tensor shape mismatch".into());
            }
            for a in [&mut p.w, &mut s.m, &mut s.v, &mut s.ema] {
                let mut bytes = vec![0; a.len() * 4];
                f.read_exact(&mut bytes).map_err(err)?;
                let values: Vec<_> = bytes
                    .chunks_exact(4)
                    .map(|r| f32::from_le_bytes(r.try_into().unwrap()))
                    .collect();
                if !values.iter().all(|x| x.is_finite()) {
                    return Err("nonfinite snapshot".into());
                }
                d.stream.memcpy_htod(&values, a).map_err(err)?;
                d.stream.synchronize().map_err(err)?;
            }
            d.cast_into(&p.w, &mut p.hw)?;
        }
        if f.read(&mut [0u8; 1]).map_err(err)? != 0 {
            return Err("trailing optimizer data".into());
        }
        Ok(steps)
    }
    pub fn save_ema(&self, opt: &Optimizer, path: &Path) -> Res<()> {
        if path.exists() {
            return Err("checkpoint exists".into());
        }
        match self {
            Self::Axial(m) => m.save(path, Some(opt)),
            Self::Pooled(m) => {
                let mut data = b"CRABGP01".to_vec();
                data.extend((m.width as u32).to_le_bytes());
                for state in &opt.states {
                    for val in m.dev.read(&state.ema)? {
                        data.extend(val.to_le_bytes());
                    }
                }
                fs::write(path, data).map_err(err)
            }
        }
    }
    pub fn load(path: &Path) -> Res<Self> {
        use std::io::Read;
        let mut f = fs::File::open(path).map_err(err)?;
        let mut magic = [0; 8];
        f.read_exact(&mut magic).map_err(err)?;
        if &magic == b"CRABGL01" {
            return Ok(Self::Axial(Model::load(path)?));
        }
        if &magic != b"CRABGP01" {
            return Err("expected greedy leaf checkpoint".into());
        }
        let mut width = [0u8; 4];
        f.read_exact(&mut width).map_err(err)?;
        let mut m = LeafModel::new(u32::from_le_bytes(width) as usize, 0)?;
        for p in &mut m.p {
            let mut bytes = vec![0; p.w.len() * 4];
            f.read_exact(&mut bytes).map_err(err)?;
            let v: Vec<_> = bytes
                .chunks_exact(4)
                .map(|r| f32::from_le_bytes(r.try_into().unwrap()))
                .collect();
            if !v.iter().all(|x| x.is_finite()) {
                return Err("nonfinite weights".into());
            }
            m.dev.stream.memcpy_htod(&v, &mut p.w).map_err(err)?;
            m.dev.cast_into(&p.w, &mut p.hw)?;
            m.dev.stream.synchronize().map_err(err)?;
        }
        if f.read(&mut [0u8; 1]).map_err(err)? != 0 {
            return Err("trailing checkpoint".into());
        }
        Ok(Self::Pooled(m))
    }
}
