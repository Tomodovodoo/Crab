use super::*;

// Independent scalar FP64 readout, including private projections and cache indices.
fn readout(
    mode: Conditioning,
    boards: &[usize],
    x: &[[f32; FEATURES]],
    z: &[f64],
    w: &[f64],
) -> Vec<f64> {
    let mut result = Vec::new();
    for (&board, inputs) in boards.iter().zip(x) {
        let mut y = [w[WEIGHTS - 2], w[WEIGHTS - 1]];
        for t in 0..4 {
            let start = t * 28;
            let end = (start + 28).min(FEATURES);
            let v: [f64; 32] = std::array::from_fn(|k| {
                (start..end)
                    .map(|i| f64::from(inputs[i]) * w[i * 32 + k])
                    .sum()
            });
            let mut kv = Vec::new();
            for sq in z[board * 7200..(board + 1) * 7200].chunks_exact(32) {
                let mut key = 0.;
                let mut value = [0.; 2];
                for i in 0..16 {
                    let (q, h) = (v[i], v[i + 16]);
                    match mode {
                        Conditioning::Attention => {
                            key += q * sq[i];
                            value[i / 8] += (1. + h) * sq[16 + i];
                        }
                        Conditioning::Film => {
                            key += ((1. + q) * sq[i] + h).tanh();
                            value[i / 8] += ((1. + q) * sq[16 + i] + h).tanh();
                        }
                    }
                }
                kv.push((key / 4., value));
            }
            let high = kv.iter().map(|(k, _)| *k).fold(f64::NEG_INFINITY, f64::max);
            let sum: f64 = kv.iter().map(|(k, _)| (k - high).exp()).sum();
            for (k, val) in kv {
                for c in 0..2 {
                    y[c] +=
                        (k - high).exp() / sum * val[c] * w[FEATURES * CHANNELS + 2 * t + c] / 8.;
                }
            }
        }
        result.extend(y);
    }
    result
}

#[test]
#[ignore = "requires reserved CUDA device"]
fn private_head_matches_fp64_with_shared_board() -> Res<()> {
    let ctx = CudaContext::new(0).map_err(err)?;
    let stream = ctx.default_stream();
    let mut rng = Rng::new(77051);
    let mut draw = || (rng.next() >> 40) as f32 / 8388608. - 1.;
    let z: Vec<_> = (0..14400).map(|_| draw()).collect();
    let inputs: Vec<_> = (0..3).map(|_| std::array::from_fn(|_| draw())).collect();
    let incoming = [1.2, -0.8, -0.25, 0.74, 0.9, -0.54];
    let zdev = stream.clone_htod(&z).map_err(err)?;
    let dy = stream
        .clone_htod(&incoming.map(|x| x as f32))
        .map_err(err)?;
    for mode in [Conditioning::Attention, Conditioning::Film] {
        let head = Head::new(stream.clone(), mode, 44)?;
        let w = stream.clone_dtoh(&head.weights).map_err(err)?;
        let mut w: Vec<_> = w.into_iter().map(f64::from).collect();
        let mut z: Vec<_> = z.iter().copied().map(f64::from).collect();
        let result = head.forward(&zdev, &[1, 0, 1], &inputs)?;
        let eval = |z: &[f64], w: &[f64]| readout(mode, &[1, 0, 1], &inputs, z, w);
        let loss = |z: &[f64], w: &[f64]| {
            eval(z, w)
                .iter()
                .zip(incoming)
                .map(|(a, b)| a * b)
                .sum::<f64>()
        };
        let observed = head.predictions(&result)?;
        for (&gpu, cpu) in observed.iter().zip(eval(&z, &w)) {
            assert!((f64::from(gpu) - cpu).abs() < 2e-6, "{mode:?} forward");
        }
        let (dz, dw) = head.gradients(&zdev, &result, &dy)?;
        let gradients = [
            stream.clone_dtoh(&dz).map_err(err)?,
            stream.clone_dtoh(&dw).map_err(err)?,
        ];
        let eps = 1e-5;
        for (source, grad) in gradients.iter().enumerate() {
            let mut probes: Vec<_> = (0..grad.len()).step_by((grad.len() / 37).max(1)).collect();
            if source == 1 {
                probes.extend(WEIGHTS - 10..WEIGHTS);
            }
            for i in probes {
                let diff = if source == 0 {
                    let orig = z[i];
                    z[i] = orig + eps;
                    let plus = loss(&z, &w);
                    z[i] = orig - eps;
                    let minus = loss(&z, &w);
                    z[i] = orig;
                    (plus - minus) / (2. * eps)
                } else {
                    let orig = w[i];
                    w[i] = orig + eps;
                    let plus = loss(&z, &w);
                    w[i] = orig - eps;
                    let minus = loss(&z, &w);
                    w[i] = orig;
                    (plus - minus) / (2. * eps)
                };
                let got = f64::from(grad[i]);
                assert!(
                    (diff - got).abs() < 2e-6 + 2e-4 * diff.abs(),
                    "{mode:?} tensor {source} [{i}] {diff} {got}"
                );
            }
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires reserved CUDA device"]
fn unseen_projection_matches_fp64() -> Res<()> {
    let stream = CudaContext::new(0).map_err(err)?.default_stream();
    let width = 64usize;
    let rows = 5usize;
    let head = Head::with_pool_width(stream.clone(), Conditioning::Attention, 42, width)?;
    let mut rng = Rng::new(24051);
    let mut random = || (rng.next() >> 40) as f32 / 8388608. - 1.;
    let inputs: Vec<_> = (0..rows * FEATURES).map(|_| random()).collect();
    let incoming: Vec<_> = (0..rows * width).map(|_| random()).collect();
    let x = stream.clone_htod(&inputs).map_err(err)?;
    let dy = stream.clone_htod(&incoming).map_err(err)?;
    let forward = head.pool_offset(&x, rows, width)?;
    let gpu = stream.clone_dtoh(&forward).map_err(err)?;
    let weights = stream.clone_dtoh(&head.weights).map_err(err)?;
    let weights: Vec<_> = weights[WEIGHTS..].iter().copied().map(f64::from).collect();
    let value = |r: usize, c: usize, w: &[f64]| {
        (0..27)
            .map(|t| f64::from(inputs[r * FEATURES + 56 + t]) * w[t * width + c])
            .sum::<f64>()
    };
    for (i, &g) in gpu.iter().enumerate() {
        assert!((value(i / width, i % width, &weights) - f64::from(g)).abs() < 2e-6);
    }
    let mut grad = stream.alloc_zeros::<f32>(27 * width).map_err(err)?;
    kernel!(
        head,
        "pool_weight_grad",
        threads(grad.len()),
        &(rows as i32),
        &(width as i32),
        &x,
        &dy,
        &mut grad
    );
    let got = stream.clone_dtoh(&grad).map_err(err)?;
    let loss_column = |c: usize, w: &[f64]| {
        (0..rows)
            .map(|r| f64::from(incoming[r * width + c]) * value(r, c, w))
            .sum::<f64>()
    };
    let mut w = weights;
    for i in 0..w.len() {
        let orig = w[i];
        w[i] = orig + 1e-5;
        let hi = loss_column(i % width, &w);
        w[i] = orig - 1e-5;
        let lo = loss_column(i % width, &w);
        w[i] = orig;
        assert!(((hi - lo) / 2e-5 - f64::from(got[i])).abs() < 2e-6);
    }
    Ok(())
}

#[test]
#[ignore = "requires reserved CUDA device"]
fn paired_terminal_loss_matches_fp64() -> Res<()> {
    let stream = CudaContext::new(0).map_err(err)?.default_stream();
    let head = Head::new(stream.clone(), Conditioning::Attention, 11)?;
    let labels = [0.75, 0.625, -0.7, -0.125, 0.25, 1.75];
    let mut pred = [0.13, 0.2, -0.05, -0.07];
    let mut dy = stream.alloc_zeros::<f32>(4).map_err(err)?;
    let x = stream.clone_htod(&pred.map(|v| v as f32)).map_err(err)?;
    let y = stream.clone_htod(&labels.map(|v| v as f32)).map_err(err)?;
    kernel!(
        head,
        "loss_grad",
        threads(2),
        &2i32,
        &1024f32,
        &y,
        &x,
        &mut dy
    );
    let gpu = stream.clone_dtoh(&dy).map_err(err)?;
    let loss = |x: [f64; 4]| {
        let mut spread = [0.; 2];
        let mut mp = [0.; 2];
        let mut total = 0.;
        for i in 0..2 {
            spread[i] = x[2 * i] - labels[3 * i];
            let logit = x[2 * i + 1] + labels[3 * i + 2];
            let probability = 1. / (1. + (-logit).exp());
            mp[i] = probability - labels[3 * i + 1];
            total += 0.05 * spread[i].powi(2) + logit.exp().ln_1p() - labels[3 * i + 1] * logit;
        }
        (total + 0.05 * (spread[0] - spread[1]).powi(2) + 0.5 * (mp[0] - mp[1]).powi(2)) / 2.
    };
    for i in 0..4 {
        let orig = pred[i];
        pred[i] = orig + 1e-5;
        let plus = loss(pred);
        pred[i] = orig - 1e-5;
        let minus = loss(pred);
        pred[i] = orig;
        assert!(((plus - minus) / 2e-5 - f64::from(gpu[i]) / 1024.).abs() < 1e-6);
    }
    Ok(())
}
