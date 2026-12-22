use super::*;

fn linear(x: &[f64], w: &[f64], cols: usize) -> Vec<f64> {
    x.chunks_exact(w.len() / cols)
        .flat_map(|row| {
            (0..cols).map(move |j| {
                row.iter()
                    .enumerate()
                    .map(|(i, a)| a * w[i * cols + j])
                    .sum::<f64>()
            })
        })
        .collect()
}

// Scalar FP64 graph. Cross-check letters are enumerated individually.
fn reference(
    data: &[Vec<f64>],
    ctx: &[[f32; 128]],
    cells: &[u32],
    masks: &[u32],
    labels: &[[f32; 2]],
    slots: Option<&[[u16; 7]]>,
) -> (Vec<f64>, f64) {
    let c = 32;
    let (r, b) = (2, 2);
    let tok = data.last().unwrap();
    let mut q = linear(
        &ctx.as_flattened()
            .iter()
            .map(|&x| f64::from(x))
            .collect::<Vec<_>>(),
        &data[0],
        c,
    );
    if let Some(moves) = slots {
        for (row, placed) in moves.iter().enumerate() {
            for &slot in placed.iter().take_while(|&&s| s != 0) {
                let sq = row / r * 225 + usize::from(slot >> 6) - 1;
                let letter = usize::from(slot & 31) + 26 * usize::from(slot & 32 != 0);
                for ch in 0..c {
                    q[row * c + ch] += tok[sq * c + ch] * data[5][letter * c + ch];
                }
            }
        }
    }
    let k = linear(tok, &data[1], c);
    let v = linear(tok, &data[2], c);
    let mut combined = q.clone();
    for row in 0..r * b {
        let first = (row / r) * 225;
        let mut probs = Vec::with_capacity(225);
        for sq in first..first + 225 {
            let dot: f64 = (0..c).map(|ch| k[sq * c + ch] * q[row * c + ch]).sum();
            let mut hits = 0;
            for t in 1..=26 {
                if masks[row] & (1 << t) != 0 {
                    for dir in 1..=2 {
                        hits += usize::from(cells[sq * 3 + dir] & (1 << t) != 0);
                    }
                }
            }
            probs.push((dot / (c as f64).sqrt() + hits as f64 * 0.125).exp());
        }
        let den = probs.iter().sum::<f64>();
        for (s, w) in probs.into_iter().enumerate() {
            for ch in 0..c {
                combined[row * c + ch] += w / den * v[(first + s) * c + ch];
            }
        }
    }
    let up = linear(&combined, &data[3], 4 * c);
    let gated: Vec<_> = up
        .chunks_exact(4 * c)
        .flat_map(|x| (0..2 * c).map(move |j| x[j] / (1. + (-x[j]).exp()) * x[2 * c + j]))
        .collect();
    let pred = linear(&gated, &data[4], 2);
    let n = labels.len();
    let mut loss = 0.;
    for i in 0..n {
        if slots.is_some() {
            let e = |j: usize| f64::from(ctx[j][111]) + pred[2 * j] - f64::from(labels[j][0]);
            let z = f64::from(ctx[i][111]) + pred[2 * i + 1];
            loss += 0.125 * e(i).powi(2)
                + (e(i) - e(i ^ 1)).powi(2)
                + 0.25 * (z.max(0.) + (-z.abs()).exp().ln_1p() - z * f64::from(labels[i][1]));
            continue;
        }
        let a = pred[2 * i];
        let p = 1. / (1. + (-a).exp());
        let other = i ^ r;
        let gap = p
            - f64::from(labels[i][0])
            - (1. / (1. + (-pred[2 * other]).exp()) - f64::from(labels[other][0]));
        loss += a.max(0.) - a * f64::from(labels[i][0])
            + (-a.abs()).exp().ln_1p()
            + 0.25 * gap * gap
            + 0.05 * (pred[2 * i + 1] - f64::from(labels[i][1])).powi(2);
    }
    (pred, loss / n as f64)
}

pub fn audit() -> Res<Vec<(String, f64)>> {
    audit_mode(false)
}
pub fn audit_moves() -> Res<Vec<(String, f64)>> {
    audit_mode(true)
}
fn audit_mode(moves: bool) -> Res<Vec<(String, f64)>> {
    let mut report = Vec::new();
    for precision in [Precision::F32, Precision::F16] {
        report.extend(
            check(precision, moves)?
                .into_iter()
                .map(|(name, value)| (format!("{precision:?}_{name}"), value)),
        );
    }
    Ok(report)
}
fn check(precision: Precision, moves: bool) -> Res<Vec<(String, f64)>> {
    let model = RackCritic::with_move_embeddings("w32;public;-;channels", precision, moves)?;
    let d = &model.net.dev;
    let mut rng = Rng::new(88651);
    let mut random = || (rng.next() >> 40) as f32 / 8388608. - 1.;
    let tokens: Vec<_> = (0..2 * 225 * 32).map(|_| random()).collect();
    let ctx: Vec<[f32; 128]> = (0..4).map(|_| std::array::from_fn(|_| random())).collect();
    let cells: Vec<_> = (0..2 * 225 * 3).map(|_| rng.next() as u32).collect();
    let mut edge = [0u8; 27];
    edge[0] = 1;
    edge[25] = 1;
    if rack_mask(&edge) != 0x04000002 {
        return Err("A/Z mask failed".into());
    }
    edge[26] = 1;
    if rack_mask(&edge) != 0x07fffffe {
        return Err("blank mask failed".into());
    }
    let mut context = [0.; 128];
    context[27] = 1.;
    context[52] = 1.;
    context[82] = 1.;
    if private_query(context, &edge, true) != private_query(context, &[0; 27], true) {
        return Err("blind query depends on realized rack".into());
    }
    let masks = [2, 1 << 26, 0x07ff_fffe, 0];
    let labels = if moves {
        [[0.3, 0.5], [-1.2, 0.], [2., 1.], [0.8, 0.35]]
    } else {
        [[0.3, 0.21], [0.8, -0.88], [0.7, -0.44], [0.5, 0.55]]
    };
    let dt = d.cast(&d.stream.clone_htod(&tokens).map_err(err)?)?;
    let dc = d.stream.clone_htod(&cells).map_err(err)?;
    let dm = d.stream.clone_htod(&masks).map_err(err)?;
    let dx = d.scratch.upload(ctx.as_flattened())?;
    let placements = [
        [64, 128 + 32 + 25, 0, 0, 0, 0, 0],
        [64 + 32, 0, 0, 0, 0, 0, 0],
        [0; 7],
        [225 * 64 + 25, 0, 0, 0, 0, 0, 0],
    ];
    let slots = moves.then_some(placements.as_slice());
    let ds = slots
        .map(|s| d.packed_slots.upload(s.as_flattened()))
        .transpose()?;
    let read = model.readout(2, 2, &dt, &dc, dx, &dm, ds)?;
    let target = d.stream.clone_htod(labels.as_flattened()).map_err(err)?;
    let mut dy = d.zeros(8)?;
    let scale = model.net.derivative_scale();
    if moves {
        launch!(
            d,
            "move_distill",
            threads(4),
            &4i32,
            &scale,
            &read.inputs,
            &target,
            &read.pred,
            &mut dy
        );
    } else {
        launch!(
            d,
            "rack_loss",
            threads(4),
            &4i32,
            &2i32,
            &scale,
            &target,
            &read.pred,
            &mut dy
        );
    }
    let (mut grads, dtoken) = model.head_grad(2, 2, &dt, &read, &dy)?;
    grads.push(dtoken);
    let mut data: Vec<Vec<f64>> = model
        .head
        .iter()
        .map(|p| Ok(d.read(&p.w)?.into_iter().map(f64::from).collect()))
        .collect::<Res<_>>()?;
    data.push(tokens.into_iter().map(f64::from).collect());
    let (expected, _) = reference(&data, &ctx, &cells, &masks, &labels, slots);
    let max = expected
        .iter()
        .zip(d.read(&read.pred)?)
        .map(|(x, y)| (x - f64::from(y)).abs())
        .fold(0., f64::max);
    if !max.is_finite() || max > if d.half { 2e-4 } else { 2e-6 } {
        return Err(format!("forward discrepancy {max}"));
    }
    let mut report = vec![("forward_max_abs".into(), max)];
    // Differentiate the settlement objective independently at the CUDA logits.
    // The weight and token derivatives below exercise the shared graph.
    launch!(
        d,
        "settled_rack_loss",
        threads(4),
        &4i32,
        &scale,
        &target,
        &read.inputs,
        &read.pred,
        &mut dy
    );
    let deriv = d.read(&dy)?;
    let raw = d.read(&read.pred)?;
    let mut largest = 0f64;
    for i in 0..8 {
        let row = i / 2;
        let loss = |step: f64| {
            let z = f64::from(raw[2 * row])
                + f64::from(ctx[row][111])
                + if i % 2 == 0 { step } else { 0. };
            let e = f64::from(raw[2 * row + 1]) - f64::from(labels[row][1])
                + if i % 2 == 1 { step } else { 0. };
            let huber = if e.abs() <= 1. {
                0.5 * e * e
            } else {
                e.abs() - 0.5
            };
            (z.max(0.) + (-z.abs()).exp().ln_1p() - z * f64::from(labels[row][0]) + 0.25 * huber)
                / 4.
        };
        let diff = ((loss(1e-5) - loss(-1e-5)) / 2e-5 - f64::from(deriv[i] / scale)).abs();
        if !diff.is_finite() || diff > 1e-6 {
            return Err(format!("settled gradient {i}: {diff}"));
        }
        largest = largest.max(diff);
    }
    report.push(("settled_logits".into(), largest));
    let slopes = [1.12f32, 1.62, 2.25, 3.67];
    let ds = d.stream.clone_htod(&slopes).map_err(err)?;
    launch!(
        d,
        "density_loss",
        threads(4),
        &4i32,
        &scale,
        &target,
        &read.inputs,
        &ds,
        &read.pred,
        &mut dy
    );
    let deriv = d.read(&dy)?;
    let mut largest = 0f64;
    for i in 0..8 {
        let row = i / 2;
        let loss = |step: f64| {
            let a = (f64::from(raw[2 * row]) + if i % 2 == 0 { step } else { 0. }).tanh();
            let shift = f64::from(raw[2 * row + 1]) + if i % 2 == 1 { step } else { 0. };
            let slope = f64::from(slopes[row]);
            let odds = (f64::from(ctx[row][111]) + shift * slope) * (-a).exp();
            let z = (f64::from(labels[row][1]) - shift) * slope * (-a).exp();
            let softplus = |x: f64| x.max(0.) + (-x.abs()).exp().ln_1p();
            (a + z + 2. * softplus(-z) + softplus(odds) - odds * f64::from(labels[row][0])) / 4.
        };
        let diff = ((loss(1e-5) - loss(-1e-5)) / 2e-5 - f64::from(deriv[i] / scale)).abs();
        if !diff.is_finite() || diff > 1e-6 {
            return Err(format!("density gradient {i}: {diff}"));
        }
        largest = largest.max(diff);
    }
    report.push(("density_logits".into(), largest));
    for (i, name) in ["query", "keys", "values", "gate", "output"]
        .into_iter()
        .chain(moves.then_some("embedding"))
        .chain(["tokens"])
        .enumerate()
    {
        let grad = d.read(&grads[i])?;
        let dirs: Vec<_> = grad
            .iter()
            .map(|_| if rng.next() >> 63 == 0 { -1. } else { 1. })
            .collect();
        let analytic = grad
            .iter()
            .zip(&dirs)
            .map(|(g, v)| f64::from(*g) * v)
            .sum::<f64>()
            / f64::from(scale);
        let evaluate = |step: f64| {
            let mut changed = data.clone();
            for (x, v) in changed[i].iter_mut().zip(&dirs) {
                *x += step * v;
            }
            reference(&changed, &ctx, &cells, &masks, &labels, slots).1
        };
        let eps = 1e-5;
        let numeric = (evaluate(eps) - evaluate(-eps)) / (2. * eps);
        let diff = (analytic - numeric).abs();
        let limit = if d.half {
            1e-5 + 0.015 * numeric.abs()
        } else {
            1e-7 + 0.0005 * numeric.abs()
        };
        if !diff.is_finite() || diff > limit {
            return Err(format!("{name} analytic {analytic} numerical {numeric}"));
        }
        report.push((name.into(), diff));
    }
    Ok(report)
}
