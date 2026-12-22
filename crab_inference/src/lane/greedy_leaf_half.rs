use super::*;

pub(super) struct HalfWorkspace {
    input: Half,
    context: Half,
    residual: Buf,
    normalized: Half,
    qkv: Half,
    delta: Half,
    up: Half,
    gated: Half,
    film: Buf,
    head: frozen::HotspotReadout,
}
impl HalfWorkspace {
    pub(super) fn new(m: &Model, b: usize) -> Res<Self> {
        let d = &m.dev;
        let n = 225 * b;
        let h = m.width;
        let half = |len| d.stream.alloc_zeros::<u16>(len).map_err(err);
        Ok(Self {
            input: half(n * m.p[0].w.len() / h)?,
            context: half(b * 128)?,
            residual: d.zeros(n * h)?,
            normalized: half(n * h)?,
            qkv: half(n * 3 * h)?,
            delta: half(n * h)?,
            up: half(n * 10 * h)?,
            gated: half(n * 5 * h)?,
            film: d.zeros(b * 2 * h)?,
            head: frozen::HotspotReadout::new(m, b)?,
        })
    }
    pub(super) fn enqueue(
        &mut self,
        m: &Model,
        cells: &CudaSlice<u32>,
        ctx: &Buf,
        y: &mut Buf,
    ) -> Res<()> {
        let d = &m.dev;
        let b = ctx.len() / 128;
        let n = b * 225;
        let h = m.width;
        let scale = (2. * m.blocks as f32).sqrt().recip();
        d.cast_into(ctx, &mut self.context)?;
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
            &mut self.residual,
        )?;
        for layer in 0..m.blocks {
            let w = &m.p[1 + 7 * layer..];
            d.mm_into(
                b,
                128,
                2 * h,
                false,
                false,
                &self.context,
                &m.p[1 + 7 * m.blocks + layer].hw,
                &mut self.film,
            )?;
            launch!(
                d,
                "leaf_film_inplace",
                threads(n * h),
                &((n * h) as i32),
                &(h as i32),
                &self.film,
                &mut self.residual
            );
            launch!(
                d,
                "leaf_norm16",
                warps(n),
                &(h as i32),
                &self.residual,
                &w[0].w,
                &mut self.normalized
            );
            d.mm_half_into(n, h, 3 * h, &self.normalized, &w[1].hw, &mut self.qkv)?;
            launch!(
                d,
                "leaf_attend16",
                warps(n * h / 32),
                &(h as i32),
                &m.kind.attention_mode(layer),
                &self.qkv,
                &w[2].w,
                &mut self.normalized
            );
            d.mm_half_into(n, h, h, &self.normalized, &w[3].hw, &mut self.delta)?;
            launch!(
                d,
                "leaf_residual",
                threads(n * h),
                &((n * h) as i32),
                &scale,
                &self.delta,
                &mut self.residual
            );
            launch!(
                d,
                "leaf_norm16",
                warps(n),
                &(h as i32),
                &self.residual,
                &w[4].w,
                &mut self.normalized
            );
            d.mm_half_into(n, h, 10 * h, &self.normalized, &w[5].hw, &mut self.up)?;
            launch!(
                d,
                "leaf_gate16",
                threads(n * 5 * h),
                &((n * 5 * h) as i32),
                &((5 * h) as i32),
                &self.up,
                &mut self.gated
            );
            d.mm_half_into(n, 5 * h, h, &self.gated, &w[6].hw, &mut self.delta)?;
            launch!(
                d,
                "leaf_residual",
                threads(n * h),
                &((n * h) as i32),
                &scale,
                &self.delta,
                &mut self.residual
            );
        }
        self.head.score(
            m,
            &self.residual,
            &self.context,
            &mut self.normalized,
            &mut self.film,
            y,
        )
    }
}
