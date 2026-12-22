use super::*;

/// Captured kernels reuse these addresses across layers and graph launches.
/// Backward activations and their lifetimes belong only to the trainer.
pub(in crate::lane::device) struct Workspace {
    context: Buf,
    input: Half,
    x: Buf,
    token: Buf,
    token16: Half,
    inv: Buf,
    qkv: Buf,
    attention: Buf,
    up: Buf,
    gated: Buf,
    gated16: Half,
    head: HotspotReadout,
    context16: Half,
    skip: Buf,
}

impl Workspace {
    pub(in crate::lane::device) fn new(model: &Model, b: usize) -> Res<Self> {
        let d = &model.dev;
        let side = model.kind.side() as usize;
        let n = b * side * side;
        let h = model.width;
        let f = |len| d.zeros(len);
        let half = |len| d.stream.alloc_zeros::<u16>(len).map_err(err);
        Ok(Self {
            context: f(b * 128)?,
            input: half(n * (model.p[0].w.len() / h))?,
            x: f(n * h)?,
            token: f(n * h)?,
            token16: half(n * h)?,
            inv: f(n)?,
            qkv: f(n * 3 * h)?,
            attention: f(n * (h / 32) * 15)?,
            up: f(n * 10 * h)?,
            gated: f(n * 5 * h)?,
            gated16: half(n * 5 * h)?,
            head: HotspotReadout::new(model, b)?,
            context16: half(b * 128)?,
            skip: f(b * 2 * h)?,
        })
    }
    pub(in crate::lane::device) fn enqueue(
        &mut self,
        m: &Model,
        cells: &CudaSlice<u32>,
        raw: &Buf,
        y: &mut Buf,
    ) -> Res<()> {
        self.enqueue_profiled(m, cells, raw, y, None)
    }

    pub(super) fn enqueue_profiled(
        &mut self,
        m: &Model,
        cells: &CudaSlice<u32>,
        raw: &Buf,
        y: &mut Buf,
        mut timestamps: Option<&mut Vec<CudaEvent>>,
    ) -> Res<()> {
        let d = &m.dev;
        let mut mark = || -> Res<()> {
            if let Some(t) = timestamps.as_mut() {
                t.push(
                    d.stream
                        .record_event(Some(sys::CUevent_flags::CU_EVENT_DEFAULT))
                        .map_err(err)?,
                );
            }
            Ok(())
        };
        mark()?;
        let b = raw.len() / 128;
        let searched = m.kind.full_line();
        let side = m.kind.side();
        let tokens = side * side;
        let n = b * tokens as usize;
        let h = m.width;
        let scale = (2. * m.blocks as f32).sqrt().recip();
        let ctx = if m.kind.public_root() || m.kind == Architecture::GreedyAxial {
            raw
        } else {
            launch!(
                d,
                "score_independent_context",
                threads(b * 128),
                &((b * 128) as i32),
                raw,
                &mut self.context
            );
            &self.context
        };
        d.cast_into(ctx, &mut self.context16)?;
        launch!(
            d,
            "expand",
            threads(self.input.len()),
            &(self.input.len() as i32),
            &m.kind.input_mode(),
            cells,
            ctx,
            &mut self.input
        );
        d.mm_into(
            n,
            m.p[0].w.len() / h,
            h,
            false,
            false,
            &self.input,
            &m.p[0].hw,
            &mut self.x,
        )?;
        for layer in 0..m.blocks {
            let w = &m.p[1 + 7 * layer..];
            if searched {
                d.mm_into(
                    b,
                    128,
                    2 * h,
                    false,
                    false,
                    &self.context16,
                    &m.p[1 + 7 * m.blocks + layer].hw,
                    &mut self.skip,
                )?;
                launch!(
                    d,
                    "axial_film",
                    threads(n * h),
                    &((n * h) as i32),
                    &(h as i32),
                    &self.x,
                    &self.skip,
                    &mut self.token
                );
                std::mem::swap(&mut self.x, &mut self.token);
            } else {
                launch!(
                    d,
                    "block_context",
                    threads(n * h),
                    &((n * h) as i32),
                    &(h as i32),
                    &(layer as i32),
                    &tokens,
                    ctx,
                    &mut self.x
                );
            }
            launch!(
                d,
                "rms_norm",
                warps(n),
                &(h as i32),
                &self.x,
                &w[0].w,
                &mut self.token,
                &mut self.inv
            );
            d.cast_into(&self.token, &mut self.token16)?;
            d.mm_into(
                n,
                h,
                3 * h,
                false,
                false,
                &self.token16,
                &w[1].hw,
                &mut self.qkv,
            )?;
            launch!(
                d,
                "attend",
                warps(n * h / 32),
                &(h as i32),
                &m.kind.attention_mode(layer),
                &side,
                &self.qkv,
                &w[2].w,
                &mut self.attention,
                &mut self.token
            );
            d.cast_into(&self.token, &mut self.token16)?;
            d.mm_into(
                n,
                h,
                h,
                false,
                false,
                &self.token16,
                &w[3].hw,
                &mut self.token,
            )?;
            d.add(&self.token, &mut self.x, scale)?;
            mark()?;
            launch!(
                d,
                "rms_norm",
                warps(n),
                &(h as i32),
                &self.x,
                &w[4].w,
                &mut self.token,
                &mut self.inv
            );
            d.cast_into(&self.token, &mut self.token16)?;
            d.mm_into(
                n,
                h,
                10 * h,
                false,
                false,
                &self.token16,
                &w[5].hw,
                &mut self.up,
            )?;
            launch!(
                d,
                "gate",
                threads(n * 5 * h),
                &((n * 5 * h) as i32),
                &((5 * h) as i32),
                &self.up,
                &mut self.gated
            );
            d.cast_into(&self.gated, &mut self.gated16)?;
            d.mm_into(
                n,
                5 * h,
                h,
                false,
                false,
                &self.gated16,
                &w[6].hw,
                &mut self.token,
            )?;
            d.add(&self.token, &mut self.x, scale)?;
            mark()?;
        }
        self.head.score(
            m,
            &self.x,
            &self.context16,
            &mut self.token16,
            &mut self.skip,
            y,
        )?;
        mark()
    }
}

/// Identical FP32 hotspot pooling and output heads for both inference precisions.
pub(in crate::lane::device) struct HotspotReadout {
    read_tokens: Buf,
    prob: Buf,
    pooled: Buf,
    pooled16: Half,
    readout: Buf,
}
impl HotspotReadout {
    pub(in crate::lane::device) fn new(model: &Model, b: usize) -> Res<Self> {
        let d = &model.dev;
        let h = model.width;
        let n = b * (model.kind.side() * model.kind.side()) as usize;
        Ok(Self {
            read_tokens: d.zeros(n * model.kind.pool_width(h))?,
            prob: d.zeros(n * h / 32)?,
            pooled: d.zeros(b * h)?,
            pooled16: d.stream.alloc_zeros::<u16>(b * h).map_err(err)?,
            readout: d.zeros(b * 2 * h)?,
        })
    }
    pub(in crate::lane::device) fn score(
        &mut self,
        m: &Model,
        residual: &Buf,
        context16: &Half,
        tokens16: &mut Half,
        skip: &mut Buf,
        y: &mut Buf,
    ) -> Res<()> {
        let d = &m.dev;
        let h = m.width;
        let b = context16.len() / 128;
        let tokens = m.kind.side() * m.kind.side();
        let n = b * tokens as usize;
        let width = m.kind.pool_width(h);
        let read = &m.p[m.p.len() - 4..];
        d.cast_into(residual, tokens16)?;
        d.mm_into(
            n,
            h,
            width,
            false,
            false,
            tokens16,
            &read[0].hw,
            &mut self.read_tokens,
        )?;
        launch!(
            d,
            "hotspot",
            warps(b * h / 32),
            &(if m.kind == Architecture::GreedyAxial {
                -tokens
            } else {
                tokens
            }),
            &(width as i32),
            &(h as i32),
            &self.read_tokens,
            &mut self.prob,
            &mut self.pooled
        );
        d.cast_into(&self.pooled, &mut self.pooled16)?;
        d.mm_into(
            b,
            h,
            2 * h,
            false,
            false,
            &self.pooled16,
            &read[2].hw,
            &mut self.readout,
        )?;
        d.mm_into(b, 128, 2 * h, false, false, context16, &read[1].hw, skip)?;
        d.add(skip, &mut self.readout, 1.)?;
        launch!(
            d,
            "gate",
            threads(b * h),
            &((b * h) as i32),
            &(h as i32),
            &self.readout,
            &mut self.pooled
        );
        d.cast_into(&self.pooled, &mut self.pooled16)?;
        d.mm_into(b, h, OUTPUT, false, false, &self.pooled16, &read[3].hw, y)
    }
}
