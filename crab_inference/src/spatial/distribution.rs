use super::*;
use crab_core::{
    lanes::apply_place,
    movegen::Kwg,
    player::{Candidate, View},
};

/// Public observation before replacement tiles are drawn. Preserve the original
/// unseen pool on an exchange: returned tiles cannot be replacement draws.
pub struct OutcomeInput {
    query: Query,
    pub baseline: f32,
}
impl OutcomeInput {
    pub fn new(lex: &Kwg, root: &View, c: &Candidate) -> Self {
        let mut after = root.clone();
        if let Action::Place(s) = c.action {
            after.board = apply_place(&root.board, &s);
        }
        let used = c.action.consumed();
        for (n, u) in after.rack.iter_mut().zip(used) {
            *n -= u;
        }
        after.scores[0] += c.score;
        after.scoreless = if c.score == 0 { root.scoreless + 1 } else { 0 };
        let mut query = Query::new(lex, &after);
        query.context[61] = f32::from(matches!(c.action, Action::Exchange(_)));
        query.context[62] = f32::from(matches!(c.action, Action::Pass));
        query.context[63] = (c.prior - c.score as f32) / 32.;
        let baseline = (root.scores[0] - root.scores[1]) as f32 + c.prior - 30.;
        Self { query, baseline }
    }
}

/// The searched and control estimates refer to the same mover and afterboard.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Outcome {
    pub spread_mean: f32,
    pub spread_sd: f32,
    pub native_mp: f32,
    pub searched_mp: f32,
    pub four_reply_margin: f32,
    pub first_reply_score: f32,
}

impl Net {
    /// Each row is a pre-refill finalist, shared by every sampled world.
    /// Limit physical batch size so a 512-board request fits the 8 GiB device.
    pub fn score_afterboards(&mut self, inputs: &[&OutcomeInput]) -> Res<Vec<Outcome>> {
        let mut result = Vec::with_capacity(inputs.len());
        for rows in inputs.chunks(32) {
            for y in self.outcome_batch(rows, None)? {
                if !y.iter().all(|x| x.is_finite()) {
                    return Err("nonfinite outcome estimate".into());
                }
                let [
                    spread_mean,
                    spread_sd,
                    native_mp,
                    searched_mp,
                    four_reply_margin,
                    first_reply_score,
                ] = y;
                result.push(Outcome {
                    spread_mean,
                    spread_sd,
                    native_mp,
                    searched_mp,
                    four_reply_margin,
                    first_reply_score,
                });
            }
        }
        Ok(result)
    }

    /// Predicted terminal mean and SD (points), native and searched MP, searched
    /// four-reply margin and first response score. The paired loss consumes the
    /// first two moments of searched terminal spread about a public baseline.
    pub fn outcome_batch(
        &mut self,
        inputs: &[&OutcomeInput],
        targets: Option<(&[[f32; 6]], f32)>,
    ) -> Res<Vec<[f32; 6]>> {
        self.outcome_with_replies(inputs, targets, None)
            .map(|p| p.0)
    }

    /// The optional 227-way target combines square mass and exchange/pass mass.
    /// Without an update, also return the mean unweighted searched-reply NLL.
    pub fn outcome_with_replies(
        &mut self,
        inputs: &[&OutcomeInput],
        targets: Option<(&[[f32; 6]], f32)>,
        replies: Option<&[[f32; 227]]>,
    ) -> Res<(Vec<[f32; 6]>, Option<f32>)> {
        if targets.is_some_and(|(_, lr)| !(lr > 0. && lr.is_finite())) {
            return Err("invalid learning rate".into());
        }
        self.outcome_step(inputs, targets, replies)
    }

    fn outcome_step(
        &mut self,
        inputs: &[&OutcomeInput],
        targets: Option<(&[[f32; 6]], f32)>,
        replies: Option<&[[f32; 227]]>,
    ) -> Res<(Vec<[f32; 6]>, Option<f32>)> {
        let n = inputs.len();
        if self.spec.head != Head::Distribution || !(1..=512).contains(&n) {
            return Err("invalid distribution batch".into());
        }
        if targets.is_some_and(|(t, _)| n % 2 != 0 || t.len() != n) {
            return Err("invalid distribution target pairs".into());
        }
        if replies.is_some_and(|r| r.len() != n || n % 2 != 0) {
            return Err("invalid reply target shape".into());
        }
        // Only inference on an odd field needs padding for the pair kernel.
        let mut rows = inputs.to_vec();
        if n % 2 != 0 {
            rows.push(inputs[n - 1]);
        }
        let b = rows.len();
        let d = &self.dev;
        let mut cells = Vec::with_capacity(b * 675);
        let mut contexts = Vec::with_capacity(b * 64);
        let mut labels = Vec::with_capacity(b * 7);
        for (i, row) in rows.iter().enumerate() {
            cells.extend_from_slice(row.query.cells.as_flattened());
            contexts.extend_from_slice(&row.query.context);
            labels.extend_from_slice(targets.map_or(&[0.; 6], |(t, _)| &t[i]));
            labels.push(row.baseline / 64.);
        }
        let cells = d.packed_cells.upload(&cells)?;
        let ctx = d.scratch.upload(&contexts)?;
        let labels = d.scratch.upload(&labels)?;
        let trunk = self.forward_trunk(&cells, &ctx, b, None, targets.is_some())?;
        let z = self.logits(&trunk)?;
        let mut pooled = d.alloc(b * 6)?;
        let mut output = d.alloc(b * 6)?;
        let none = 0u64;
        launch!(
            d,
            "outcome_pool",
            warps(b * 6),
            &(b as i32),
            &z,
            &mut pooled,
            &none,
            &none
        );
        let pairs = (b / 2) as i32;
        let scale = self.loss_scale();
        let reply_labels = replies
            .map(|rows| d.scratch.upload(rows.as_flattened()))
            .transpose()?;
        if let Some((_, lr)) = targets {
            let mut upstream = d.alloc(b * 6)?;
            let mut dz = d.zeros(z.len())?;
            launch!(
                d,
                "outcome_loss",
                threads(b / 2),
                &pairs,
                &scale,
                &pooled,
                &labels,
                &mut output,
                &mut upstream
            );
            launch!(
                d,
                "outcome_pool",
                warps(b * 6),
                &(b as i32),
                &z,
                &mut pooled,
                &upstream,
                &mut dz
            );
            if let Some(labels) = reply_labels {
                let mut losses = d.alloc(b * 2)?;
                launch!(
                    d,
                    "outcome_reply",
                    warps(b * 2),
                    &(b as i32),
                    &scale,
                    &z,
                    &labels,
                    &mut losses,
                    &mut dz
                );
            }
            let (grads, _) = self.backward(trunk, &dz, &ctx)?;
            self.update(&grads, lr)?;
            Ok((vec![], None))
        } else {
            launch!(
                d,
                "outcome_loss",
                threads(b / 2),
                &pairs,
                &scale,
                &pooled,
                &labels,
                &mut output,
                &none
            );
            let nll = if let Some(labels) = reply_labels {
                let mut losses = d.alloc(b * 2)?;
                launch!(
                    d,
                    "outcome_reply",
                    warps(b * 2),
                    &(b as i32),
                    &scale,
                    &z,
                    &labels,
                    &mut losses,
                    &none
                );
                Some(d.read(&losses)?.iter().sum::<f32>() / (b * 2) as f32)
            } else {
                None
            };
            let values = d
                .read(&output)?
                .chunks_exact(6)
                .take(n)
                .map(|v| v.try_into().unwrap())
                .collect();
            Ok((values, nll))
        }
    }
}

/// Isolated fixed-weight benchmark for the complete forward, backward and AdamW
/// kernels. The optimizer executes with zero step size. No checkpoint is exported.
pub struct FixedOutcomeBench {
    model: Net,
    synthetic: Vec<[f32; 6]>,
    reply: Vec<[f32; 227]>,
}

impl FixedOutcomeBench {
    pub fn new(spec: &Spec, batch: usize) -> Res<Self> {
        if spec.head != Head::Distribution || batch % 2 != 0 || !(2..=512).contains(&batch) {
            return Err("benchmark needs an even distribution batch in 2..512".into());
        }
        let mut model = Net::new(spec, 2701, Precision::F16)?;
        // Give every value head a nonzero derivative into the spatial trunk on
        // the first step, as it would have after loading a trained checkpoint.
        let mut rng = Rng::new(2702);
        let head = model.p.last_mut().unwrap();
        let weights: Vec<_> = (0..head.w.len())
            .map(|_| ((rng.next() >> 40) as f32 / 8388608. - 1.) / (spec.width as f32).sqrt())
            .collect();
        model
            .dev
            .stream
            .memcpy_htod(&weights, &mut head.w)
            .map_err(err)?;
        model.refresh()?;
        let synthetic = (0..batch)
            .map(|i| {
                let sign = if i % 2 == 0 { 1. } else { -1. };
                [0.25 * sign, 1., 0.5 + 0.25 * sign, 0.5, 0.1 * sign, 0.25]
            })
            .collect();
        let reply = (0..batch)
            .map(|i| {
                let mut heat = [0.; 227];
                heat[(17 * i) % 227] = 1.;
                heat
            })
            .collect();
        Ok(Self {
            model,
            synthetic,
            reply,
        })
    }

    pub fn score(&mut self, inputs: &[&OutcomeInput]) -> Res<Vec<Outcome>> {
        self.model.score_afterboards(inputs)
    }

    /// One physical batch for pricing the allocation and VRAM boundary.
    pub fn score_physical(&mut self, inputs: &[&OutcomeInput]) -> Res<Vec<[f32; 6]>> {
        self.model.outcome_batch(inputs, None)
    }

    pub fn step(&mut self, inputs: &[&OutcomeInput]) -> Res<()> {
        self.model
            .outcome_step(inputs, Some((&self.synthetic, 0.)), Some(&self.reply))?;
        Ok(())
    }

    pub fn synchronize(&self) -> Res<()> {
        self.model.synchronize()
    }
    pub fn allocations(&self) -> usize {
        self.model.workspace_allocations()
    }
}
#[cfg(test)]
mod tests {
    use super::*;

    /// Independent scalar loss on logits. Check both sibling signs, each head's
    /// attention and value channels, and several square coordinates on CUDA.
    fn objective(z: &[f64], targets: &[[f32; 7]; 2]) -> f64 {
        let mut total = 0.;
        let mut correction = [0.; 2];
        let mut four = [0.; 2];
        for (i, ts) in targets.iter().enumerate() {
            let t = ts.map(f64::from);
            let x: [f64; 6] = std::array::from_fn(|h| {
                let mut weighted = 0.;
                let mut den = 0.;
                for q in 0..225 {
                    let j = (i * 225 + q) * O + h;
                    let weight = z[j].exp();
                    weighted += weight * z[j + 6];
                    den += weight;
                }
                weighted / den
            });
            let sd = 0.25 + x[1].exp().ln_1p();
            let native = 1. / (1. + (-(1.6 * t[6] + x[2])).exp());
            let searched = 1. / (1. + (-(1.6 * t[6] + x[2] + x[3])).exp());
            let ce = |p: f64, y: f64| -y * p.ln() - (1. - y) * (-p).ln_1p();
            correction[i] = searched - native - t[2] + t[3];
            four[i] = x[4] - t[4];
            total += sd.ln()
                + (x[0] * x[0] - 2. * x[0] * t[0] + t[1]) / (2. * sd * sd)
                + ce(searched, t[2])
                + ce(native, t[3])
                + 0.5 * (four[i].powi(2) + (x[5] - t[5]).powi(2));
        }
        (total + 4. * (correction[0] - correction[1]).powi(2) + 0.5 * (four[0] - four[1]).powi(2))
            / 2.
    }

    #[test]
    #[ignore = "requires CUDA"]
    fn paired_distribution_central_differences() -> Res<()> {
        let d = Device::new(Precision::F32)?;
        let z: Vec<f32> = (0..450 * O)
            .map(|i| ((i as f64 * 1.279).sin() * 0.68) as f32)
            .collect();
        let target = [
            [0.3, 1.7, 0.25, 0.61, -0.07, 0.8, -0.53],
            [-0.2, 0.8, 0.5, 0.21, 0.74, -0.4, 0.82],
        ];
        let zg = d.stream.clone_htod(&z).map_err(err)?;
        let tg = d.stream.clone_htod(target.as_flattened()).map_err(err)?;
        let mut pool = d.alloc(12)?;
        let mut out = d.alloc(12)?;
        let mut upstream = d.alloc(12)?;
        let mut dz = d.zeros(z.len())?;
        launch!(
            &d,
            "outcome_pool",
            warps(12),
            &2i32,
            &zg,
            &mut pool,
            &0u64,
            &0u64
        );
        launch!(
            &d,
            "outcome_loss",
            threads(1),
            &1i32,
            &1f32,
            &pool,
            &tg,
            &mut out,
            &mut upstream
        );
        launch!(
            &d,
            "outcome_pool",
            warps(12),
            &2i32,
            &zg,
            &mut pool,
            &upstream,
            &mut dz
        );
        let actual = d.read(&dz)?;
        let mut input: Vec<_> = z.into_iter().map(f64::from).collect();
        for b in 0..2 {
            for q in [0, 31, 32, 112, 224] {
                for h in 0..O {
                    let j = (225 * b + q) * O + h;
                    let old = input[j];
                    let eps = 1e-4;
                    input[j] = old + eps;
                    let plus = objective(&input, &target);
                    input[j] = old - eps;
                    let minus = objective(&input, &target);
                    input[j] = old;
                    let want = (plus - minus) / (2. * eps);
                    assert!(
                        (f64::from(actual[j]) - want).abs() < 1e-7,
                        "derivative at {j}: {} vs {want}",
                        actual[j]
                    );
                }
            }
        }
        Ok(())
    }
    #[test]
    #[ignore = "requires CUDA"]
    fn reply_heat_central_differences() -> Res<()> {
        let d = Device::new(Precision::F32)?;
        let z: Vec<f32> = (0..450 * O)
            .map(|i| ((i as f64 * 0.713).cos() * 0.65) as f32)
            .collect();
        let mut target = [[0f32; 227]; 2];
        target[0][31] = 0.25;
        target[0][224] = 0.25;
        target[0][225] = 0.375;
        target[0][226] = 0.125;
        target[1][225] = 1.;
        let zg = d.stream.clone_htod(&z).map_err(err)?;
        let tg = d.stream.clone_htod(target.as_flattened()).map_err(err)?;
        let mut losses = d.alloc(4)?;
        let mut dz = d.zeros(z.len())?;
        launch!(
            &d,
            "outcome_reply",
            warps(4),
            &2i32,
            &1f32,
            &zg,
            &tg,
            &mut losses,
            &mut dz
        );
        let actual = d.read(&dz)?;
        let objective = |x: &[f64]| {
            let mut loss = 0.;
            for (b, t) in target.iter().enumerate() {
                for (k, h) in [3, 5].into_iter().enumerate() {
                    let get = |q: usize, j: usize| x[(225 * b + q) * O + j];
                    let ex = (0..225).map(|q| get(q, 12 + 2 * k)).sum::<f64>() / 225.;
                    let pass = (0..225).map(|q| get(q, 13 + 2 * k)).sum::<f64>() / 225.;
                    let kind = 1. + ex.exp() + pass.exp();
                    let square = (0..225).map(|q| get(q, h).exp()).sum::<f64>();
                    for q in 0..225 {
                        loss -= f64::from(t[q]) * (get(q, h) - square.ln() - kind.ln());
                    }
                    loss -= f64::from(t[225]) * (ex - kind.ln())
                        + f64::from(t[226]) * (pass - kind.ln());
                }
            }
            0.25 * loss / 4.
        };
        let mut x: Vec<_> = z.into_iter().map(f64::from).collect();
        assert!(
            (objective(&x) - 0.25 * f64::from(d.read(&losses)?.iter().sum::<f32>()) / 4.).abs()
                < 1e-6
        );
        for b in 0..2 {
            for q in [0, 31, 112, 224] {
                for h in [0, 3, 5, 12, 13, 14, 15] {
                    let j = (225 * b + q) * O + h;
                    let old = x[j];
                    x[j] = old + 1e-4;
                    let plus = objective(&x);
                    x[j] = old - 1e-4;
                    let minus = objective(&x);
                    x[j] = old;
                    assert!((f64::from(actual[j]) - (plus - minus) / 2e-4).abs() < 1e-7);
                }
            }
        }
        Ok(())
    }
}
