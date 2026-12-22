use super::*;
fn reference(raw: &[f64], leaves: &[Leaf], targets: &[Target]) -> f64 {
    let mut absolute = 0.;
    let mut err = Vec::new();
    let mut shift = 0.;
    for ((y, x), s) in raw.chunks_exact(48).zip(leaves).zip(targets) {
        let p = f64::from(x.native_mp()).clamp(1e-6, 1. - 1e-6);
        let tie = 0.02 * p.min(1. - p);
        let mut probs = [p - tie / 2., tie, 1. - p - tie / 2.];
        for (p, y) in probs.iter_mut().zip(y) {
            *p *= y.exp();
        }
        let sum = probs.iter().sum::<f64>();
        for p in &mut probs {
            *p /= sum;
        }
        let target = f64::from(s.terminal_spread);
        let mp = if s.learnable {
            probs[0] + 0.5 * probs[1]
        } else {
            f64::from(s.native_mp)
        };
        let sign = f64::from(s.root_sign);
        err.push(sign * (mp - 0.5 * (1. + f64::from(s.terminal_spread.signum()))));
        shift += sign * (mp - f64::from(s.native_mp));
        if s.exposed {
            let cls = if target > 0. {
                0
            } else if target < 0. {
                2
            } else {
                1
            };
            let sum = y[3..43].iter().map(|v| v.exp()).sum::<f64>();
            let bin = ((target - f64::from(x.native_spread())) / 10. + 19.5).clamp(0., 39.);
            let spread_ce = (0..40)
                .map(|j| (1. - (bin - j as f64).abs()).max(0.) * (sum.ln() - y[3 + j]))
                .sum::<f64>();
            absolute += -probs[cls].ln() + 0.5 * spread_ce;
        }
    }
    let n = targets.len() as f64;
    let e = err.iter().sum::<f64>() / n;
    let relative = err.iter().map(|v| 0.5 * (v - e).powi(2)).sum::<f64>();
    (absolute + relative + 0.5 * shift * shift / n)
        / targets.iter().filter(|x| x.exposed).count() as f64
}
impl Network {
    pub fn audit_gradients(
        &mut self,
        leaves: &[Leaf],
        targets: &[Target],
    ) -> Res<(f64, Vec<(usize, f64, f64)>)> {
        let b = leaves.len();
        if b != targets.len() || !(2..=12).contains(&b) {
            return Err("audit requires one complete group".into());
        }
        self.random_benchmark_head(99713)?;
        let words: Vec<_> = leaves
            .iter()
            .flat_map(|s| s.words.iter().copied())
            .collect();
        let labels: Vec<_> = targets
            .iter()
            .flat_map(|t| {
                [
                    t.terminal_spread as f32,
                    t.root_sign as f32,
                    u8::from(t.learnable) as f32,
                    u8::from(t.exposed) as f32,
                    t.native_mp,
                    0.,
                    b as f32,
                ]
            })
            .collect();
        let d = self.dev();
        let packed = d.stream.clone_htod(&words).map_err(err)?;
        let meta = d.stream.clone_htod(&labels).map_err(err)?;
        let raw = self.logits(&packed, b)?;
        let mut logits: Vec<_> = d.read(&raw)?.into_iter().map(f64::from).collect();
        let (mut a, g, _) = self.objectives(
            &packed,
            &meta,
            &raw,
            b,
            targets.iter().filter(|t| t.exposed).count(),
        )?;
        d.add(&g, &mut a, 1.)?;
        let grads = d.read(&a)?;
        let mut worst = 0f64;
        for j in 0..logits.len() {
            let old = logits[j];
            logits[j] = old + 1e-4;
            let plus = reference(&logits, leaves, targets);
            logits[j] = old - 1e-4;
            let minus = reference(&logits, leaves, targets);
            logits[j] = old;
            worst = worst.max(((plus - minus) / 2e-4 - grads[j] as f64 / 128.).abs());
        }
        if worst > 2e-6 {
            return Err(format!("CUDA objective derivative mismatch {worst:e}"));
        }
        let weight_grads = match self {
            Self::Pooled(m) => m.backward(&m.forward(&packed, b)?, &a, b)?,
            Self::Axial(m) => {
                let (_, t) = Self::axial_forward(m, &packed, b, true)?;
                m.backward_device(t, m.dev.cast(&a)?, true)?
            }
        };
        let indices = match self {
            Self::Pooled(_) => vec![0, 1, 2, 3, 4, 5, 6, 7],
            Self::Axial(m) => vec![0, 2, 6, 1 + 7 * m.blocks, m.p.len() - 4, m.p.len() - 1],
        };
        let mut differences = Vec::new();
        for j in indices {
            let old = self.dev().read(&self.params()[j].w)?;
            let grad = self.dev().read(&weight_grads[j])?;
            let norm = grad
                .iter()
                .map(|&v| (v as f64 / 128.).powi(2))
                .sum::<f64>()
                .sqrt();
            if norm < 1e-9 {
                return Err(format!("zero parameter gradient {j}"));
            }
            let peak = grad
                .iter()
                .map(|v| (v / 128.).abs() as f64)
                .fold(0., f64::max);
            let step = (0.003 / norm).min(0.015 * norm / peak);
            let mut loss = [0.; 2];
            for (i, direction) in [1., -1., 0.].into_iter().enumerate() {
                let vals: Vec<_> = old
                    .iter()
                    .zip(&grad)
                    .map(|(&v, &g)| v + (direction * step * g as f64 / (128. * norm)) as f32)
                    .collect();
                let (d, p) = match self {
                    Self::Axial(m) => (&m.dev, &mut m.p[j]),
                    Self::Pooled(m) => (&m.dev, &mut m.p[j]),
                };
                d.stream.memcpy_htod(&vals, &mut p.w).map_err(err)?;
                d.cast_into(&p.w, &mut p.hw)?;
                d.stream.synchronize().map_err(err)?;
                if i < 2 {
                    let y = self
                        .dev()
                        .read(&self.logits(&packed, b)?)?
                        .into_iter()
                        .map(f64::from)
                        .collect::<Vec<_>>();
                    loss[i] = reference(&y, leaves, targets);
                }
            }
            let measured = (loss[0] - loss[1]) / (2. * step);
            differences.push((j, norm, measured));
            // FP16 roundoff in every GEMM limits finite differences through the trunk.
            if (measured - norm).abs() > 0.12 * norm + 0.0002 {
                return Err(format!(
                    "tensor {j} gradient {norm:e} finite difference {measured:e}"
                ));
            }
        }
        Ok((worst, differences))
    }
}
