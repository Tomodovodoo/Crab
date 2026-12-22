use super::*;
pub struct PairedCorpus {
    packed: CudaSlice<u32>,
    stats: CudaSlice<f64>,
    additional: Option<CudaSlice<i32>>,
    buffers: Option<LossBuffers>,
    pairs: usize,
}
struct LossBuffers {
    indices: CudaSlice<u32>,
    cells: CudaSlice<u32>,
    context: Buf,
    original_meta: Buf,
    output: Buf,
    meta: Buf,
    repeated_grad: Buf,
    grad: Buf,
    norm: Buf,
}
impl Model {
    pub fn set_continuations(&self, corpus: &mut PairedCorpus, scores: &[i32]) -> Res<()> {
        if ![4, 16]
            .into_iter()
            .any(|n| scores.len() == corpus.pairs * 2 * n)
            || !Arc::ptr_eq(corpus.packed.stream(), &self.dev.stream)
        {
            return Err("continuation scores do not match training pairs".into());
        }
        corpus.additional = Some(self.dev.stream.clone_htod(scores).map_err(err)?);
        corpus.buffers = None;
        Ok(())
    }
    pub fn upload_pairs(&self, pairs: &[[(Observation, i32); 2]]) -> Res<PairedCorpus> {
        if self.kind == Architecture::Searched || !self.kind.hotspot() || pairs.is_empty() {
            return Err("expected integrated model and training pairs".into());
        }
        let mut words = Vec::with_capacity(1616 * pairs.len());
        for (o, s) in pairs.iter().flatten() {
            words.extend(o.cells.iter().flatten().copied());
            words.extend(o.context.map(f32::to_bits));
            let p = o.anchor_mp.clamp(1e-12, 1. - 1e-12);
            words.extend(
                [
                    0.,
                    *s as f32,
                    (p / (1. - p)).ln() as f32,
                    1.,
                    o.anchor as f32,
                ]
                .map(f32::to_bits),
            );
        }
        let stream = &self.dev.stream;
        Ok(PairedCorpus {
            additional: None,
            buffers: None,
            packed: stream.clone_htod(&words).map_err(err)?,
            stats: stream.alloc_zeros(4).map_err(err)?,
            pairs: pairs.len(),
        })
    }
    pub fn fit_pairs(
        &mut self,
        opt: &mut Optimizer,
        corpus: &mut PairedCorpus,
        ids: &[u32],
        lr: f32,
    ) -> Res<()> {
        if self.kind == Architecture::Searched
            || !self.kind.hotspot()
            || ids.is_empty()
            || ids.len() > 128
            || ids.iter().any(|&id| id as usize >= corpus.pairs)
            || !Arc::ptr_eq(corpus.packed.stream(), &self.dev.stream)
        {
            return Err("invalid paired batch".into());
        }
        let d = &self.dev;
        let b = ids.len() * 2;
        let repeats = 1 + corpus
            .additional
            .as_ref()
            .map_or(0, |x| x.len() / (2 * corpus.pairs));
        let rows = b * repeats;
        if corpus
            .buffers
            .as_ref()
            .is_none_or(|w| w.grad.len() != b * OUTPUT)
        {
            corpus.buffers = Some(LossBuffers {
                indices: d.stream.alloc_zeros(ids.len()).map_err(err)?,
                cells: d.stream.alloc_zeros(b * 675).map_err(err)?,
                context: d.zeros(b * 128)?,
                original_meta: d.zeros(b * 5)?,
                output: d.zeros(if repeats > 1 { rows * OUTPUT } else { 1 })?,
                meta: d.zeros(if repeats > 1 { rows * 5 } else { 1 })?,
                repeated_grad: d.zeros(rows * OUTPUT)?,
                grad: d.zeros(b * OUTPUT)?,
                norm: d.zeros(1)?,
            });
        }
        let w = corpus.buffers.as_mut().unwrap();
        d.stream.memcpy_htod(ids, &mut w.indices).map_err(err)?;
        launch!(
            d,
            "gather_pairs",
            threads(b * 808),
            &((b * 808) as i32),
            &w.indices,
            &corpus.packed,
            &mut w.cells,
            &mut w.context,
            &mut w.original_meta
        );
        let (y, t) = self.forward_packed(&w.cells, &w.context, b, true)?;
        let (out, meta) = if let Some(scores) = &corpus.additional {
            launch!(
                d,
                "draw_readouts",
                threads(rows * OUTPUT),
                &(repeats as i32),
                &(b as i32),
                &w.indices,
                scores,
                &y,
                &w.original_meta,
                &mut w.output,
                &mut w.meta
            );
            (&w.output, &w.meta)
        } else {
            (&y, &w.original_meta)
        };
        launch!(
            d,
            "cutoff_grad",
            threads(rows),
            &(rows as i32),
            &((rows / 2) as i32),
            &(self.kind.patch() as i32),
            &1f32,
            out,
            meta,
            &mut w.repeated_grad
        );
        launch!(
            d,
            "cutoff_objective",
            warps(1),
            &(rows as i32),
            &(self.kind.patch() as i32),
            &1f32,
            out,
            meta,
            &mut corpus.stats
        );
        let grad = if repeats > 1 {
            launch!(
                d,
                "combine_draw_grad",
                threads(b * OUTPUT),
                &(repeats as i32),
                &((b * OUTPUT) as i32),
                &w.repeated_grad,
                &mut w.grad
            );
            &w.grad
        } else {
            &w.repeated_grad
        };
        let grads = self.backward_device(t, d.cast(grad)?, true)?;
        d.stream.memset_zeros(&mut w.norm).map_err(err)?;
        for g in &grads {
            launch!(
                d,
                "grad_squared",
                threads(g.len()),
                &(g.len() as i32),
                g,
                &mut w.norm
            );
        }
        launch!(d, "record_norm", warps(1), &w.norm, &mut corpus.stats);
        self.update(opt, &grads, lr)
    }
    pub fn epoch_stats(&self, corpus: &mut PairedCorpus) -> Res<(f64, f64)> {
        let d = &self.dev;
        let s = d.stream.clone_dtoh(&corpus.stats).map_err(err)?;
        let groups = corpus.pairs + corpus.additional.as_ref().map_or(0, |x| x.len() / 2);
        if s[1] != groups as f64 || s[3] <= 0. || !s.iter().all(|v| v.is_finite()) {
            return Err(format!("invalid epoch statistics {s:?}"));
        }
        d.stream.memset_zeros(&mut corpus.stats).map_err(err)?;
        Ok((s[0] / s[1], s[2] / s[3]))
    }
}

// Check the combined native objective independently at the logits of a real
// pair. The trunk audit covers propagation back through every weight tensor.
impl Model {
    pub fn audit_pair_loss(&self, pair: &[(Observation, i32); 2]) -> Res<()> {
        let obs = pair.clone().map(|(o, _)| o);
        let (y, _) = self.forward(&obs, false, None)?;
        let d = &self.dev;
        let mut m = Vec::new();
        for (o, s) in pair {
            let p = o.anchor_mp.clamp(1e-12, 1. - 1e-12);
            m.extend([
                0.,
                *s as f32,
                (p / (1. - p)).ln() as f32,
                1.,
                o.anchor as f32,
            ]);
        }
        let meta = d.stream.clone_htod(&m).map_err(err)?;
        // Repeat this real pair with deliberately different completed outcomes.
        // Include a tie, both winners and a clipped endpoint for the spread bins.
        let scores = [
            [pair[0].1, pair[1].1],
            [0, -2],
            [116, 8],
            [-309, 0],
            [44, -76],
        ];
        let extras: Vec<i32> = scores[1..].iter().flatten().copied().collect();
        let extra = d.stream.clone_htod(&extras).map_err(err)?;
        let idx = d.stream.clone_htod(&[0u32]).map_err(err)?;
        let mut repeated = d.zeros(10 * OUTPUT)?;
        let mut labels = d.zeros(10 * 5)?;
        launch!(
            d,
            "draw_readouts",
            threads(10 * OUTPUT),
            &5i32,
            &2i32,
            &idx,
            &extra,
            &y,
            &meta,
            &mut repeated,
            &mut labels
        );
        let mut repeated_grad = d.zeros(10 * OUTPUT)?;
        let mut grad = d.zeros(2 * OUTPUT)?;
        launch!(
            d,
            "cutoff_grad",
            threads(10),
            &10i32,
            &5i32,
            &(self.kind.patch() as i32),
            &1f32,
            &repeated,
            &labels,
            &mut repeated_grad
        );
        let mut stats = d.stream.alloc_zeros::<f64>(2).map_err(err)?;
        launch!(
            d,
            "cutoff_objective",
            warps(1),
            &10i32,
            &(self.kind.patch() as i32),
            &1f32,
            &repeated,
            &labels,
            &mut stats
        );
        launch!(
            d,
            "combine_draw_grad",
            threads(2 * OUTPUT),
            &5i32,
            &((2 * OUTPUT) as i32),
            &repeated_grad,
            &mut grad
        );
        let stats = d.stream.clone_dtoh(&stats).map_err(err)?;
        let gradient = d.stream.clone_dtoh(&grad).map_err(err)?;
        let mut values = d
            .stream
            .clone_dtoh(&y)
            .map_err(err)?
            .into_iter()
            .map(f64::from)
            .collect::<Vec<_>>();
        let loss = |x: &[f64]| {
            scores
                .iter()
                .map(|targets| {
                    let mut error = [0.; 2];
                    let mut spread = [0.; 2];
                    let mut mean = 0.;
                    let logcosh = |e: f64| e.abs() + (-2. * e.abs()).exp().ln_1p() - 2f64.ln();
                    for (i, z) in x.chunks_exact(OUTPUT).enumerate() {
                        let s = targets[i];
                        let target = f64::from(super::super::settled_mp(s));
                        if self.kind.patch() {
                            let scale = 8. + 32. * (z[41].max(0.) + (-z[41].abs()).exp().ln_1p());
                            let mu = f64::from(m[5 * i + 4]) + 32. * z[42];
                            let v = mu / scale;
                            let e = (mu - f64::from(s)) / scale;
                            mean += 0.5
                                * (scale.ln()
                                    + e.abs()
                                    + 2. * (-e.abs()).exp().ln_1p()
                                    + v.max(0.)
                                    - v * target
                                    + (-v.abs()).exp().ln_1p());
                            error[i] = 1. / (1. + (-v).exp()) - target;
                            continue;
                        }
                        let logit = f64::from(m[5 * i + 2]) + z[41];
                        let p = 1. / (1. + (-logit).exp());
                        error[i] = p - target;
                        spread[i] = (f64::from(m[5 * i + 4]) - f64::from(s)) / 32. + z[42];
                        let bins: Vec<_> = (0..41)
                            .map(|k| {
                                z[k] - 0.5
                                    * ((super::super::center(k) as f64 - f64::from(m[5 * i + 4]))
                                        / 65.)
                                        .powi(2)
                            })
                            .collect();
                        let mx = bins.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                        let den = bins.iter().map(|x| (x - mx).exp()).sum::<f64>();
                        let bin = ((f64::from(s) / 10.).round() as i32 + 20).clamp(0, 40) as usize;
                        mean += 0.5
                            * (logit.max(0.) - logit * target
                                + (-logit.abs()).exp().ln_1p()
                                + mx
                                + den.ln()
                                - bins[bin]
                                + 0.2 * logcosh(spread[i]));
                    }
                    mean + (error[0] - error[1]).powi(2) + 0.1 * logcosh(spread[0] - spread[1])
                })
                .sum::<f64>()
                / 5.
        };
        let diff = (stats[0] / 5. - loss(&values)).abs();
        let mut worst = 0f64;
        for i in 0..values.len() {
            let orig = values[i];
            values[i] = orig + 1e-5;
            let hi = loss(&values);
            values[i] = orig - 1e-5;
            let lo = loss(&values);
            values[i] = orig;
            worst = worst.max(((hi - lo) / 2e-5 - f64::from(gradient[i]) / 128.).abs());
        }
        println!("paired loss absolute error {diff} gradient max absolute {worst}");
        if diff > 1e-5 || worst > 1e-5 {
            return Err("paired objective or gradient disagrees with FP64".into());
        }
        Ok(())
    }
}
