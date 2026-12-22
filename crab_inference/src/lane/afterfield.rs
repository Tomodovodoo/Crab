//! CUDA objectives and FP64 derivative checks for public afterboard fields.
use super::*;

impl Model {
    /// Each contiguous field ends at its exclusive row index (label column 0).
    /// Columns 1..6 are equity prior, anchor logit, D3 MP, reply score and
    /// terminal MP (-1 for unobserved). Column 6 is the normalized target policy.
    pub fn train_afterfield(
        &mut self,
        opt: &mut Optimizer,
        x: &[Observation],
        labels: &[[f32; 12]],
        heat: &[[u8; 225]],
        lr: f32,
    ) -> Res<()> {
        self.train_afterfield_pairs(opt, x, labels, heat, &[], lr)
    }

    /// Signed conservative MP gaps from two independent draw halves.
    /// Columns are sibling indices local to the row's (possibly transposed) root.
    pub fn train_afterfield_pairs(
        &mut self,
        opt: &mut Optimizer,
        x: &[Observation],
        labels: &[[f32; 12]],
        heat: &[[u8; 225]],
        gaps: &[[f32; 16]],
        lr: f32,
    ) -> Res<()> {
        if !self.kind.afterfield()
            || x.is_empty()
            || labels.len() != x.len()
            || heat.len() != x.len()
            || (!gaps.is_empty()
                && (gaps.len() != x.len() || self.kind != Architecture::SquareField))
        {
            return Err("afterfield batch mismatch".into());
        }
        let mut start = 0;
        let mut groups = 0;
        while start < labels.len() {
            let end = labels[start][0] as usize;
            if end <= start
                || end > labels.len()
                || labels[start..end].iter().any(|r| {
                    r[0] != end as f32
                        || !r.iter().all(|v| v.is_finite())
                        || !(0.0..=1.0).contains(&r[3])
                })
            {
                return Err("invalid afterfield group".into());
            }
            if labels[start..end].iter().any(|r| r[6] < 0.)
                || (labels[start..end].iter().map(|r| r[6]).sum::<f32>() - 1.).abs() > 1e-5
            {
                return Err("invalid afterfield policy mass".into());
            }
            if labels[start..end].iter().any(|r| r[11] >= 0.)
                && (labels[start..end].iter().any(|r| r[11] < 0. || r[7] < 0.)
                    || (labels[start..end].iter().map(|r| r[11]).sum::<f32>() - 1.).abs() > 1e-5)
            {
                return Err("invalid teacher field distribution".into());
            }
            if !gaps.is_empty()
                && (end - start > 16
                    || gaps[start..end]
                        .iter()
                        .any(|g| g.iter().any(|x| !(-1.0..=1.0).contains(x))))
            {
                return Err("invalid confirmed sibling gaps".into());
            }
            start = end;
            groups += 1;
        }
        let (y, t) = self.forward(x, true, None)?;
        let d = &self.dev;
        let ys = d.stream.clone_htod(labels.as_flattened()).map_err(err)?;
        let squares = d.stream.clone_htod(heat.as_flattened()).map_err(err)?;
        let mut grad = d.stream.alloc_zeros::<u16>(y.len()).map_err(err)?;
        launch!(
            d,
            "afterfield_gradient",
            threads(x.len()),
            &(x.len() as i32),
            &groups,
            &0i32,
            &y,
            &ys,
            &mut grad
        );
        if !gaps.is_empty() {
            let pairs = d.stream.clone_htod(gaps.as_flattened()).map_err(err)?;
            launch!(
                d,
                "replicated_pair_gradient",
                threads(x.len()),
                &(x.len() as i32),
                &groups,
                &y,
                &ys,
                &pairs,
                &mut grad
            );
        }
        let g = self.backward_with_heat(t, grad, true, Some(&squares))?;
        self.update(opt, &g, lr)
    }

    /// Check the added pair gradient separately, including ties, a saturated
    /// hinge, an empty-confirmation group and both signs of a gap.
    pub fn audit_replicated_pairs(&self) -> Res<()> {
        let d = &self.dev;
        let mut z = [0.3, -0.5, 0.25, 0.04, -0.6];
        let meta: [[f32; 12]; 5] = std::array::from_fn(|i| {
            let mut a = [0.; 12];
            a[0] = if i < 3 { 3. } else { 5. };
            a[2] = (i as f32 - 2.) * 0.1;
            a
        });
        let mut gaps = [[0f32; 16]; 5];
        gaps[0][1] = 0.02;
        gaps[1][0] = -0.02;
        gaps[0][2] = -0.12;
        gaps[2][0] = 0.12;
        let loss = |z: &[f64; 5]| {
            let p = |i: usize| 1. / (1. + (-z[i] - f64::from(meta[i][2])).exp());
            let mut sum = 0.;
            for i in 0..3 {
                for j in i + 1..3 {
                    let g = f64::from(gaps[i][j]);
                    if g != 0. {
                        sum += (g.abs() - g.signum() * (p(i) - p(j))).max(0.).powi(2);
                    }
                }
            }
            8. * sum / 2. / 2.
        };
        let mut raw = vec![0f32; 5 * OUTPUT];
        for (i, &v) in z.iter().enumerate() {
            raw[i * OUTPUT + 1] = v as f32;
        }
        let y = d.stream.clone_htod(&raw).map_err(err)?;
        let labels = d.stream.clone_htod(meta.as_flattened()).map_err(err)?;
        let pairs = d.stream.clone_htod(gaps.as_flattened()).map_err(err)?;
        let mut out = d.stream.alloc_zeros::<u16>(raw.len()).map_err(err)?;
        launch!(
            d,
            "replicated_pair_gradient",
            threads(5),
            &5i32,
            &2i32,
            &y,
            &labels,
            &pairs,
            &mut out
        );
        let grad = d.stream.clone_dtoh(&out).map_err(err)?;
        self.synchronize()?;
        for i in 0..5 {
            let orig = z[i];
            z[i] = orig + 1e-5;
            let hi = loss(&z);
            z[i] = orig - 1e-5;
            let lo = loss(&z);
            z[i] = orig;
            let derivative = (hi - lo) / 2e-5;
            let measured = half_value(grad[i * OUTPUT + 1]) / 128.;
            if (measured - derivative).abs() > 1e-7 + 0.0006 * derivative.abs() {
                return Err(format!(
                    "replicated pair gradient {i}: expected {derivative}, CUDA {measured}"
                ));
            }
        }
        Ok(())
    }

    /// WDL and swing use the same terminal spread. Metadata is
    /// [public anchor logit, postmove margin, resolved final spread].
    pub fn train_settled_field(
        &mut self,
        opt: &mut Optimizer,
        rows: &[Observation],
        labels: &[[f32; 3]],
        maps: &[[u8; 900]],
        lr: f32,
    ) -> Res<()> {
        if self.kind != Architecture::SquareField
            || rows.is_empty()
            || rows.len() != labels.len()
            || maps.len() != rows.len()
            || !labels.iter().flatten().all(|x| x.is_finite())
        {
            return Err("invalid full-square outcome batch".into());
        }
        let (y, tape) = self.forward(rows, true, None)?;
        let d = &self.dev;
        let target = d.stream.clone_htod(labels.as_flattened()).map_err(err)?;
        let maps = d.stream.clone_htod(maps.as_flattened()).map_err(err)?;
        let mut dy = d.stream.alloc_zeros::<u16>(y.len()).map_err(err)?;
        launch!(
            d,
            "settled_field_gradient",
            threads(rows.len()),
            &(rows.len() as i32),
            &self.spread_footprint_weight,
            &y,
            &target,
            &mut dy
        );
        let gradients = self.backward_with_heat(tape, dy, true, Some(&maps))?;
        self.update(opt, &gradients, lr)
    }

    pub fn train_confirmed_field(
        &mut self,
        opt: &mut Optimizer,
        rows: &[Observation],
        targets: &[[f32; 43]],
        maps: &[[u8; 900]],
        lr: f32,
    ) -> Res<()> {
        let groups = rows.len() / 4;
        self.train_confirmed_gaps(
            opt,
            rows,
            targets,
            maps,
            &vec![[0.; 6]; groups],
            &vec![4; groups],
            lr,
        )
    }

    /// The six upper-triangular entries contain conservative replicated MP
    /// differences. A zero masks an unconfirmed pair.
    pub fn train_confirmed_gaps(
        &mut self,
        opt: &mut Optimizer,
        rows: &[Observation],
        targets: &[[f32; 43]],
        maps: &[[u8; 900]],
        gaps: &[[f32; 6]],
        widths: &[u8],
        lr: f32,
    ) -> Res<()> {
        self.train_weighted_sibling_gaps(opt, rows, targets, maps, gaps, widths, 1., lr)
    }

    pub fn train_weighted_sibling_gaps(
        &mut self,
        opt: &mut Optimizer,
        rows: &[Observation],
        targets: &[[f32; 43]],
        maps: &[[u8; 900]],
        gaps: &[[f32; 6]],
        widths: &[u8],
        gap_weight: f32,
        lr: f32,
    ) -> Res<()> {
        if self.kind != Architecture::SquareField
            || !gap_weight.is_finite()
            || gap_weight < 0.
            || rows.is_empty()
            || rows.len() % 4 != 0
            || targets.len() != rows.len()
            || maps.len() != rows.len()
            || gaps.len() != rows.len() / 4
            || widths.len() != gaps.len()
            || widths.iter().any(|n| !(2..=4).contains(n))
            || gaps
                .as_flattened()
                .iter()
                .any(|v| !(-1.0..=1.0).contains(v))
            || targets.iter().any(|t| {
                !t.iter().all(|x| x.is_finite())
                    || !(0.0..=1.0).contains(&t[1])
                    || (t[2..42].iter().sum::<f32>() - 1.).abs() > 1e-5
                    || t[2..42].iter().any(|v| *v < 0.)
            })
        {
            return Err("invalid confirmed field".into());
        }
        let (y, tape) = self.forward(rows, true, None)?;
        let d = &self.dev;
        let labels = d.stream.clone_htod(targets.as_flattened()).map_err(err)?;
        let pairs = d.stream.clone_htod(gaps.as_flattened()).map_err(err)?;
        let widths = d.stream.clone_htod(widths).map_err(err)?;
        let spatial = d.stream.clone_htod(maps.as_flattened()).map_err(err)?;
        let mut grad = d.stream.alloc_zeros::<u16>(y.len()).map_err(err)?;
        launch!(
            d,
            "confirmed_field_gradient",
            threads(rows.len() / 4),
            &(rows.len() as i32),
            &15i32,
            &gap_weight,
            &self.spread_footprint_weight,
            &y,
            &labels,
            &pairs,
            &widths,
            &mut grad
        );
        let g = self.backward_with_heat(tape, grad, true, Some(&spatial))?;
        self.update(opt, &g, lr)
    }

    pub fn audit_confirmed_field(&self) -> Res<()> {
        self.audit_gap_weight(0.)?;
        self.audit_gap_weight(1.)?;
        self.audit_gap_weight(2.)
    }

    fn audit_gap_weight(&self, gap_weight: f32) -> Res<()> {
        let d = &self.dev;
        let gaps = [
            [0., 0., 0., 0., 0., 0.],
            [0.125f32, -0.25, 0., 0.0625, 0., 0.],
        ];
        let widths = [4u8, 3];
        let mut z = (0..8 * OUTPUT)
            .map(|i| 0.3 * (i as f64).cos())
            .collect::<Vec<_>>();
        let targets: [[_; 43]; 8] = std::array::from_fn(|i| {
            let mut t = [0f32; 43];
            t[0] = i as f32 * 0.7 - 2.;
            t[1] = i as f32 / 8.;
            t[2 + i] = 0.75;
            t[3 + i] = 0.25;
            t[42] = [-191., -190., -189., -4., 0., 15., 189., 190.][i];
            t
        });
        let loss = |z: &[f64]| {
            let mut value = 0.;
            for group in 0..2 {
                let width = usize::from(widths[group]);
                let mut group_loss = 0.;
                let mut err = [0.; 4];
                for (j, e) in err.iter_mut().take(width).enumerate() {
                    let i = 4 * group + j;
                    let y = &z[OUTPUT * i..OUTPUT * (i + 1)];
                    let t = &targets[i];
                    let v = f64::from(t[0]) + y[3];
                    let p = 1. / (1. + (-v).exp());
                    let weights = y[8..].iter().map(|z| z.exp()).collect::<Vec<_>>();
                    let sum = weights.iter().sum::<f64>();
                    let hist = weights
                        .iter()
                        .enumerate()
                        .map(|(k, w)| {
                            w * ((f64::from(t[42]) + (k as f64 - 19.) * 10.) / 10.).clamp(0., 1.)
                        })
                        .sum::<f64>()
                        / sum;
                    let blend = if t[42].abs() >= 190. {
                        p
                    } else {
                        0.5 * (p + hist)
                    };
                    *e = blend - f64::from(t[1]);
                    group_loss += v.max(0.) + (-v.abs()).exp().ln_1p() - v * f64::from(t[1]);
                    group_loss += f64::from(self.spread_footprint_weight)
                        * (y[8..].iter().map(|v| v.exp()).sum::<f64>().ln()
                            - y[8..]
                                .iter()
                                .zip(&t[2..42])
                                .map(|(z, p)| z * f64::from(*p))
                                .sum::<f64>());
                }
                let mean = err[..width].iter().sum::<f64>() / width as f64;
                group_loss += f64::from(gap_weight)
                    * 16.
                    * err[..width].iter().map(|e| (e - mean).powi(2)).sum::<f64>();
                let mut k = 0;
                let active = gaps[group].iter().filter(|&&t| t != 0.).count();
                for a in 0..4 {
                    for b in a + 1..4 {
                        let g = gaps[group][k];
                        if b < width && g != 0. {
                            let pa = err[a] + f64::from(targets[4 * group + a][1]);
                            let pb = err[b] + f64::from(targets[4 * group + b][1]);
                            group_loss +=
                                f64::from(gap_weight) * 4. * (pa - pb - f64::from(g)).powi(2)
                                    / active as f64;
                        }
                        k += 1;
                    }
                }
                value += 4. * group_loss / width as f64;
            }
            value / 8.
        };
        let raw = d
            .stream
            .clone_htod(&z.iter().map(|&v| v as f32).collect::<Vec<_>>())
            .map_err(err)?;
        let meta = d.stream.clone_htod(targets.as_flattened()).map_err(err)?;
        let pairs = d.stream.clone_htod(gaps.as_flattened()).map_err(err)?;
        let widths = d.stream.clone_htod(&widths).map_err(err)?;
        let mut grad = d.stream.alloc_zeros::<u16>(z.len()).map_err(err)?;
        launch!(
            d,
            "confirmed_field_gradient",
            threads(8),
            &8i32,
            &15i32,
            &gap_weight,
            &self.spread_footprint_weight,
            &raw,
            &meta,
            &pairs,
            &widths,
            &mut grad
        );
        let derivative = d.stream.clone_dtoh(&grad).map_err(err)?;
        self.synchronize()?;
        let mut worst = 0f64;
        for (i, bits) in derivative.into_iter().enumerate() {
            let original = z[i];
            z[i] = original + 1e-5;
            let high = loss(&z);
            z[i] = original - 1e-5;
            let low = loss(&z);
            z[i] = original;
            let expected = (high - low) / 2e-5;
            let actual = half_value(bits) / 128.;
            let e = (actual - expected).abs();
            worst = worst.max(e);
            if !e.is_finite() || e > 1e-7 + 0.0006 * expected.abs() {
                return Err(format!(
                    "confirmed gradient {i}: FP64 {expected}, CUDA {actual}"
                ));
            }
        }
        println!(
            "confirmed_field_derivatives={} gap_weight={gap_weight} max_abs={worst}",
            z.len()
        );
        Ok(())
    }

    /// Central differences on the full independent FP64 graph, including
    /// the four spatial columns and the factual swing distribution.
    pub fn audit_square_field(&self, x: &Observation) -> Res<()> {
        if self.kind != Architecture::SquareField || self.width > 64 {
            return Err("expected small square-field reference".into());
        }
        let (y, tape) = self.forward(std::slice::from_ref(x), true, None)?;
        // The played win has a replay-proved loss at the empty-bag boundary.
        let label = crate::lane::terminal_target([0.7f32, 33., 7.], Some(-17));
        let counts: Vec<u8> = (0..900)
            .map(|i| if i % 23 == 0 { 255 } else { (i % 33) as u8 })
            .collect();
        let d = &self.dev;
        let mut grad = d.stream.alloc_zeros::<u16>(OUTPUT).map_err(err)?;
        let labels = d.stream.clone_htod(&label).map_err(err)?;
        let heat = d.stream.clone_htod(&counts).map_err(err)?;
        launch!(
            d,
            "settled_field_gradient",
            threads(1),
            &1i32,
            &self.spread_footprint_weight,
            &y,
            &labels,
            &mut grad
        );
        let gradients = self.backward_with_heat(tape, grad, true, Some(&heat))?;
        let mut weights = self
            .p
            .iter()
            .map(|p| {
                d.read(&p.w)
                    .map(|xs| xs.into_iter().map(f64::from).collect::<Vec<_>>())
            })
            .collect::<Res<Vec<_>>>()?;
        let loss = |w: &[Vec<f64>]| {
            let (y, spatial) =
                super::super::reference::forward_with_spatial(x, self.width, self.blocks, w, false);
            let softplus = |z: f64| z.max(0.) + (-z.abs()).exp().ln_1p();
            let mut value = 0.;
            let bin = (-17. - 33.) / 10. + 19.5;
            value += y[8..].iter().map(|v| v.exp()).sum::<f64>().ln();
            for (k, &z) in y[8..].iter().enumerate() {
                value -= (1. - (bin - k as f64).abs()).max(0.) * z;
            }
            for (i, &z) in spatial.iter().enumerate() {
                if counts[i] == 255 {
                    continue;
                }
                let (bias, weight) = if i % 4 < 2 { (-3.5, 8.) } else { (-5., 4.) };
                value +=
                    weight * (softplus(z + bias) - f64::from(counts[i]) / 32. * (z + bias)) / 225.;
            }
            softplus(y[3] + 0.7) + f64::from(self.spread_footprint_weight) * value
        };
        let mut worst = 0f64;
        for (i, g) in gradients.iter().enumerate() {
            let host = d.read(g)?;
            let max_index = |indices: &[usize]| {
                *indices
                    .iter()
                    .max_by(|&&a, &&b| host[a].abs().total_cmp(&host[b].abs()))
                    .unwrap()
            };
            let mut indices = vec![max_index(&(0..host.len()).collect::<Vec<_>>())];
            if i + 4 == weights.len() {
                let width = self.kind.pool_width(self.width);
                for k in width - 4..width {
                    indices.push(max_index(
                        &(k..host.len()).step_by(width).collect::<Vec<_>>(),
                    ));
                }
            }
            for j in indices {
                let old = weights[i][j];
                let eps = 1e-4;
                weights[i][j] = old + eps;
                let high = loss(&weights);
                weights[i][j] = old - eps;
                let low = loss(&weights);
                weights[i][j] = old;
                let exact = (high - low) / (2. * eps);
                let actual = f64::from(host[j]) / 128.;
                let error = (actual - exact).abs();
                if !error.is_finite() || error > 2e-6 + 0.035 * exact.abs() {
                    return Err(format!(
                        "full-square gradient {i}:{j}: CUDA {actual}, FP64 {exact}"
                    ));
                }
                worst = worst.max(error);
            }
        }
        println!(
            "full_square_objective_tensors={} max_abs={worst}",
            weights.len()
        );
        Ok(())
    }

    /// Differentiate the scalar field objective independently of the CUDA backward kernel.
    pub fn audit_afterfield_loss(&self) -> Res<()> {
        let d = &self.dev;
        let meta: [[f32; 12]; 5] = [
            [3., 4., 1.2, 0.8, 42., 1., 0.7, 0.8, 0.32, 0.2, 32., -1.],
            [3., 5., 1.5, 0.55, 50., 0.25, 0.2, 0.5, 0.2, 0.1, 39., -1.],
            [3., 2., 0.2, 0.65, 28., -1., 0.1, -1., 0., 0., 0., -1.],
            [5., 8., -3., 0.1, 21., 0., 1., 0.1, -0.3, 0.04, 33., 0.35],
            [5., 7., -2., 0.3, 52., 0.5, 0., 0.2, -0.1, 0.4, 52., 0.65],
        ];
        let mut host = vec![0.; 5 * OUTPUT];
        for (i, v) in host.iter_mut().enumerate() {
            *v = (i as f64 * 0.37).sin();
        }
        let loss = |z: &[f64]| {
            let softplus = |v: f64| v.max(0.) + (-v.abs()).exp().ln_1p();
            let mut total = 0.;
            for group in [0..3, 3..5] {
                let n = group.len() as f64;
                let logit = |i: usize| f64::from(meta[i][1]) + z[i * OUTPUT];
                total += group.clone().map(|i| logit(i).exp()).sum::<f64>().ln()
                    - group
                        .clone()
                        .map(|i| f64::from(meta[i][6]) * logit(i))
                        .sum::<f64>();
                let mut e = vec![];
                if meta[group.start][11] >= 0. {
                    let teacher_logit =
                        |i: usize| (f64::from(meta[i][2]) + z[i * OUTPUT + 4]) / 0.18;
                    total += 0.5
                        * (group
                            .clone()
                            .map(|i| teacher_logit(i).exp())
                            .sum::<f64>()
                            .ln()
                            - group
                                .clone()
                                .map(|i| f64::from(meta[i][11]) * teacher_logit(i))
                                .sum::<f64>());
                }
                for i in group {
                    let [
                        _,
                        _,
                        anchor,
                        target,
                        score,
                        term,
                        _,
                        teacher,
                        spread,
                        bingo,
                        opp_score,
                        _,
                    ] = meta[i].map(f64::from);
                    let a = anchor + z[i * OUTPUT + 1];
                    let t = anchor + z[i * OUTPUT + 3];
                    let p = 1. / (1. + (-a).exp());
                    total += (softplus(a) - target * a
                        + 0.5 * (z[i * OUTPUT + 2] - (score - 40.) / 16.).powi(2))
                        / n;
                    if term >= 0. {
                        total += 0.5 * (softplus(t) - term * t);
                    }
                    if teacher >= 0. {
                        let z = &z[i * OUTPUT..];
                        let odds = anchor + z[4];
                        total += (softplus(odds) - teacher * odds
                            + 0.5 * (z[5] - spread).powi(2)
                            + softplus(z[6])
                            - bingo * z[6]
                            + 0.5 * (z[7] - (opp_score - 40.) / 16.).powi(2))
                            / n;
                    }
                    e.push(p - target);
                }
                let mean = e.iter().sum::<f64>() / n;
                total += 32. * e.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / n;
            }
            total / 2.
        };
        let y = d
            .stream
            .clone_htod(&host.iter().map(|&v| v as f32).collect::<Vec<_>>())
            .map_err(err)?;
        let ys = d.stream.clone_htod(meta.as_flattened()).map_err(err)?;
        let mut grad = d.stream.alloc_zeros::<u16>(host.len()).map_err(err)?;
        launch!(
            d,
            "afterfield_gradient",
            threads(5),
            &5i32,
            &2i32,
            &0i32,
            &y,
            &ys,
            &mut grad
        );
        let raw = d.stream.clone_dtoh(&grad).map_err(err)?;
        self.synchronize()?;
        let mut max = 0f64;
        for (i, half) in raw.into_iter().enumerate() {
            let old = host[i];
            host[i] = old + 1e-5;
            let hi = loss(&host);
            host[i] = old - 1e-5;
            let lo = loss(&host);
            host[i] = old;
            let actual = half_value(half) / 128.;
            if !actual.is_finite() {
                return Err("nonfinite field gradient".into());
            }
            max = max.max((actual - (hi - lo) / 2e-5).abs());
        }
        let width = self.kind.pool_width(self.width);
        let x: Vec<_> = (0..25 * width)
            .map(|i| ((i as f32) * 0.037).sin())
            .collect();
        let counts: Vec<_> = (0..225).map(|i| (i % 33) as u8).collect();
        let tokens = d.stream.clone_htod(&x).map_err(err)?;
        let targets = d.stream.clone_htod(&counts).map_err(err)?;
        let mut dx = d.zeros(x.len())?;
        launch!(
            d,
            "reply_square_gradient",
            threads(225),
            &225i32,
            &(width as i32),
            &tokens,
            &targets,
            &mut dx
        );
        let dx = d.read(&dx)?;
        let mut square_max = 0f64;
        for (i, &value) in x.iter().enumerate() {
            let ch = i % width;
            let expected = if ch < 9 {
                let patch = i / width;
                let q = (patch / 5 * 3 + ch / 3) * 15 + patch % 5 * 3 + ch % 3;
                let t = f64::from(counts[q]) / 32.;
                let f = |v: f64| {
                    let z = v - 3.5;
                    (z.exp().ln_1p() - t * z) * 8. / 225.
                };
                (f(f64::from(value) + 1e-5) - f(f64::from(value) - 1e-5)) / 2e-5
            } else {
                0.
            };
            square_max = square_max.max((expected - f64::from(dx[i]) / 128.).abs());
        }
        println!("field_gradient_max_abs={max} square_gradient_max_abs={square_max}");
        if max > 0.0002 || square_max > 1e-7 {
            return Err("afterfield loss gradient mismatch".into());
        }
        Ok(())
    }
}
