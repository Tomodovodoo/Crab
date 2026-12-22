//! Independent FP64 forward graph and centered differences for every operator.
use super::*;
use rayon::prelude::*;

/// Row-major `x[rows, k] w[k, c]`.
fn linear(x: &[f64], k: usize, w: &[f64], c: usize) -> Vec<f64> {
    let mut out = vec![0.; x.len() / k * c];
    for (row, dst) in x.chunks_exact(k).zip(out.chunks_exact_mut(c)) {
        for (v, weights) in row.iter().zip(w.chunks_exact(c)) {
            if *v != 0. {
                for (d, w) in dst.iter_mut().zip(weights) {
                    *d += v * w;
                }
            }
        }
    }
    out
}
fn rms(x: &[f64], gain: &[f64]) -> Vec<f64> {
    let c = gain.len();
    let mut out = Vec::with_capacity(x.len());
    for row in x.chunks_exact(c) {
        let k = (row.iter().map(|v| v * v).sum::<f64>() / c as f64 + 1e-5).sqrt().recip();
        out.extend(row.iter().zip(gain).map(|(v, g)| v * k * g));
    }
    out
}
fn softmax(z: &mut [f64]) {
    let m = z.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let mut sum = 0.;
    for v in z.iter_mut() {
        *v = (*v - m).exp();
        sum += *v;
    }
    for v in z {
        *v /= sum;
    }
}
fn silu(v: f64) -> f64 {
    v / (1. + (-v).exp())
}
fn offset(q: usize, dr: i32, dc: i32) -> Option<usize> {
    let (row, col) = ((q / 15) as i32 + dr, (q % 15) as i32 + dc);
    ((0..15).contains(&row) && (0..15).contains(&col)).then(|| (row * 15 + col) as usize)
}
fn masked(mask: u32) -> u32 {
    mask & 0x07ff_fffe
}
fn compatible(mask: u32, inventory: &[f64]) -> f64 {
    let mut count = if masked(mask) != 0 { inventory[26] } else { 0. };
    for t in 0..26 {
        if mask & (2 << t) != 0 {
            count += inventory[t];
        }
    }
    count
}
pub(super) fn square_features(query: &Query) -> Vec<f64> {
    let ctx = query.context.map(f64::from);
    let bit = |word: u32, shift: usize| f64::from(word >> shift & 1);
    let mut out = vec![0.; 225 * FEATURES];
    for (q, x) in out.chunks_exact_mut(FEATURES).enumerate() {
        let [w, across, down] = query.cells[q];
        let masks = [across, down];
        let tile = (w & 127) as usize;
        if tile < 27 {
            x[tile] = 1.;
        }
        x[27] = bit(w, 7);
        if tile == 0 {
            x[28] = f64::from(w >> 9 & 3) * 0.5;
            x[29] = f64::from(w >> 11 & 3) * 0.5;
        }
        for c in 30..82 {
            x[c] = bit(masks[(c - 30) / 26], 1 + (c - 30) % 26);
        }
        x[82] = f64::from(w >> 13 & 255) / 32.;
        x[83] = f64::from(w >> 21 & 255) / 32.;
        x[84] = ((q / 15) as f64 - 7.) / 7.;
        x[85] = ((q % 15) as f64 - 7.) / 7.;
        x[86] = 1.;
        for c in 87..90 {
            x[c] = bit(w, 29 + c - 87);
        }
        for axis in 0..2 {
            x[90 + axis] = f64::from(masks[axis] >> 27 & 15) / 15.;
            x[92 + axis] = f64::from(masks[axis] >> 31);
            x[94 + axis] = f64::from(masked(masks[axis]).count_ones()) / 26.;
        }
        for plane in 0..104 {
            let letter = plane % 26;
            let inventory = if plane >= 52 { 27 } else { 0 };
            x[96 + plane] = bit(masks[plane / 26 % 2], 1 + letter) * ctx[inventory + letter];
        }
        for plane in 0..4 {
            if masked(masks[plane & 1]) != 0 {
                x[200 + plane] = ctx[if plane >= 2 { 53 } else { 26 }];
            }
        }
        for span in 0..8 {
            let axis = span / 2 % 2;
            let step = if span & 1 == 1 { 1 } else { -1 };
            let mut count = 0;
            for distance in 1..15 {
                let d = step * distance;
                let Some(other) = (if axis == 1 { offset(q, d, 0) } else { offset(q, 0, d) })
                else {
                    break;
                };
                if (query.cells[other][0] & 127 != 0) != (span < 4) {
                    break;
                }
                count += 1;
            }
            x[204 + span] = f64::from(count) / 14.;
        }
        for plane in 0..4 {
            x[212 + plane] = compatible(masks[plane / 2], &ctx[27 * (plane % 2)..]);
        }
    }
    out
}
/// Shared row and column projection of the PR 74 admission encoder.
fn lane_features(query: &Query, w: &[Vec<f64>]) -> Vec<f64> {
    let ctx = query.context.map(f64::from);
    let bias = linear(&ctx, 64, &w[1], LANE);
    let mut board = vec![0.; 225 * (D + 4)];
    for lane in 0..30 {
        let axis = usize::from(lane >= 15);
        let square = |j: usize| if axis == 0 { lane * 15 + j } else { j * 15 + lane - 15 };
        let mut input = vec![0.; 960];
        for j in 0..15 {
            let q = square(j);
            let [packed, across, down] = query.cells[q];
            let mask = [across, down][axis];
            let tile = (packed & 127) as usize;
            let x = &mut input[64 * j..64 * (j + 1)];
            if tile < 27 {
                x[tile] = 1.;
            }
            for t in 0..26 {
                x[27 + t] = f64::from(mask >> (1 + t) & 1);
            }
            x[53] = f64::from(packed >> 7 & 1);
            x[54] = f64::from(packed >> (13 + 8 * axis) & 255) / 32.;
            if tile == 0 {
                x[55] = f64::from(packed >> 9 & 3) / 2.;
                x[56] = f64::from(packed >> 11 & 3) / 2.;
            }
            x[57] = (lane % 15) as f64 / 14.;
            x[58] = 1.;
            x[59] = f64::from(packed >> 29 & 1);
            x[60] = f64::from(packed >> (30 + axis) & 1);
            x[61] = f64::from(mask >> 27 & 15) / 15.;
            x[62] = f64::from(mask >> 31);
            x[63] = f64::from(masked(mask).count_ones()) / 26.;
            for inventory in 0..2 {
                board[q * (D + 4) + D + 2 * axis + inventory] =
                    compatible(mask, &ctx[27 * inventory..]);
            }
        }
        let mut h = linear(&input, 960, &w[0], LANE);
        for (x, b) in h.iter_mut().zip(&bias) {
            *x = (*x + b).max(0.);
        }
        for (j, line) in linear(&h, LANE, &w[2], 15 * D).chunks_exact(D).enumerate() {
            for (dst, v) in board[square(j) * (D + 4)..].iter_mut().zip(line) {
                *dst += v;
            }
        }
    }
    for cell in board.chunks_exact_mut(D + 4) {
        for v in &mut cell[..D] {
            *v = v.max(0.);
        }
    }
    board
}
fn attention(
    n: &[f64],
    c: usize,
    w: &[Vec<f64>],
    keys: impl Fn(usize, usize) -> Vec<(usize, usize)>,
) -> Vec<f64> {
    let qkv = linear(n, c, &w[1], 3 * c);
    let mut att = vec![0.; 225 * c];
    for r in 0..225 {
        for head in 0..c / 32 {
            let at = |square: usize, part: usize| {
                &qkv[square * 3 * c + part * c + head * 32..][..32]
            };
            let reach = keys(r, head);
            let mut p: Vec<f64> = reach
                .iter()
                .map(|&(key, bias)| {
                    let dot: f64 = at(r, 0).iter().zip(at(key, 1)).map(|(a, b)| a * b).sum();
                    dot * f64::from(SCALE) + w[2][bias]
                })
                .collect();
            softmax(&mut p);
            for (&(key, _), p) in reach.iter().zip(p) {
                for (dst, v) in att[r * c + head * 32..][..32].iter_mut().zip(at(key, 2)) {
                    *dst += p * v;
                }
            }
        }
    }
    linear(&att, c, &w[3], c)
}
fn sublayer(
    spec: &Spec, sub: Sub, w: &[Vec<f64>], x: &[f64],
    pool_arg: Option<&[i32]>, pool_gaps: &mut Vec<f64>,
) -> Vec<f64> {
    let c = spec.width;
    let n = rms(x, &w[0]);
    match sub {
        Sub::Ffn => {
            let e = spec.expand * c;
            let up = linear(&n, c, &w[1], 2 * e);
            let gated: Vec<f64> = up
                .chunks_exact(2 * e)
                .flat_map(|row| (0..e).map(|j| silu(row[j]) * row[e + j]))
                .collect();
            linear(&gated, e, &w[2], c)
        }
        Sub::Axial(sel) => attention(&n, c, w, |r, head| {
            let vertical = if sel >= 2 { sel == 3 } else { (head as i32 + sel) & 1 == 1 };
            let pos = if vertical { r / 15 } else { r % 15 };
            (0..15)
                .map(|j| {
                    let key = if vertical { j * 15 + r % 15 } else { r / 15 * 15 + j };
                    (key, head * 29 + j + 14 - pos)
                })
                .collect()
        }),
        Sub::Full => attention(&n, c, w, |r, head| {
            (0..225)
                .map(|j| {
                    let dr = j / 15 + 14 - r / 15;
                    let dc = j % 15 + 14 - r % 15;
                    (j, head * 841 + dr * 29 + dc)
                })
                .collect()
        }),
        Sub::Conv { k, act } => {
            let taps = (k * k) as usize;
            let mut g = vec![0.; 225 * taps * c];
            for q in 0..225 {
                for t in 0..taps as i32 {
                    if let Some(src) = offset(q, t / k - k / 2, t % k - k / 2) {
                        for ch in 0..c {
                            let v = n[src * c + ch];
                            g[(q * taps + t as usize) * c + ch] = if act { silu(v) } else { v };
                        }
                    }
                }
            }
            linear(&g, taps * c, &w[1], c)
        }
        Sub::Depth(k) => {
            let taps = if k == 0 { 58 } else { k * k };
            let mut out = vec![0.; 225 * c];
            for q in 0..225 {
                for t in 0..taps {
                    let src = if k != 0 {
                        offset(q, t / k - k / 2, t % k - k / 2)
                    } else if t < 29 {
                        offset(q, 0, t - 14)
                    } else {
                        offset(q, t - 43, 0)
                    };
                    if let Some(src) = src {
                        for ch in 0..c {
                            out[q * c + ch] += w[1][t as usize * c + ch] * n[src * c + ch];
                        }
                    }
                }
            }
            out
        }
        Sub::Pool => {
            let mut pooled = vec![0.; 2 * c];
            for ch in 0..c {
                let column = (0..225).map(|q| n[q * c + ch]);
                pooled[ch] = column.clone().sum::<f64>() / 225.;
                let maximum = column.fold(f64::NEG_INFINITY, f64::max);
                pooled[c + ch] = match pool_arg {
                    Some(indices) => {
                        let selected = n[indices[ch] as usize * c + ch];
                        pool_gaps.push(maximum - selected);
                        selected
                    }
                    None => maximum,
                };
            }
            linear(&pooled, 2 * c, &w[1], c).repeat(225)
        }
    }
}
/// Readout logits of one board, 225 rows of `O`. `offset` is a stem offset of
/// one value per channel.
pub(super) fn logits(spec: &Spec, w: &[Vec<f64>], query: &Query, offset: Option<&[f64]>) -> Vec<f64> {
    logits_with_pool(spec, w, query, offset, None, &mut vec![])
}

/// Differentiate through a supplied max-pool branch when checking a
/// reduced-precision forward tape. Record its distance from the free FP64 max.
pub(super) fn logits_with_pool(
    spec: &Spec, w: &[Vec<f64>], query: &Query, offset: Option<&[f64]>,
    pool_arg: Option<&[i32]>, pool_gaps: &mut Vec<f64>,
) -> Vec<f64> {
    logits_private(spec,w,query,offset,pool_arg,pool_gaps,None)
}

fn logits_private(spec: &Spec, w: &[Vec<f64>], query: &Query, offset: Option<&[f64]>,
    pool_arg: Option<&[i32]>, pool_gaps: &mut Vec<f64>, last_rack: Option<&[f64]>) -> Vec<f64> {
    let c = spec.width;
    let mut x = vec![0.; 225 * c];
    let mut at = 0;
    if spec.square {
        let ctx = query.context.map(f64::from);
        let context = linear(&ctx, 64, &w[1], c);
        let ordinary = square_features(query);
        let planes = if let Some(rack) = last_rack {
            let mut planes = Vec::with_capacity(225*spec.square_width());
            for (square, cell) in ordinary.chunks_exact(FEATURES).zip(&query.cells) {
                planes.extend_from_slice(square);
                for axis in 0..2 {
                    for letter in 0..26 { planes.push(square[30+26*axis+letter]*rack[letter]); }
                }
                for mask in &cell[1..3] {
                    planes.push(if mask&0x07fffffe != 0 { rack[26] } else { 0. });
                }
                for mask in &cell[1..3] { planes.push(compatible(*mask,rack)); }
            }
            planes
        } else { ordinary };
        x = linear(&planes, spec.square_width(), &w[0], c);
        for (i, v) in x.iter_mut().enumerate() {
            *v += context[i % c] + w[2][i] + offset.map_or(0., |o| o[i % c]);
        }
        at = 3;
    }
    if spec.public {
        let planes: Vec<f64> = square_features(query)
            .chunks_exact(FEATURES)
            .flat_map(|v| v[..96].iter().chain(&v[204..212]).copied())
            .collect();
        x = linear(&planes, PUBLIC, &w[0], c);
        for (v, position) in x.iter_mut().zip(&w[1]) {
            *v += position;
        }
        at = 2;
    }
    if spec.lane {
        let lane = linear(&lane_features(query, &w[at..]), D + 4, &w[at + 3], c);
        for (v, l) in x.iter_mut().zip(lane) {
            *v += l;
        }
    }
    let offsets = spec.offsets();
    for (&sub, &j) in spec.subs.iter().zip(&offsets) {
        let f = sublayer(spec, sub, &w[j..], &x, pool_arg, pool_gaps);
        for (v, f) in x.iter_mut().zip(f) {
            *v += f64::from(spec.scale()) * f;
        }
    }
    let head = offsets[offsets.len() - 1];
    let tokens = rms(&x, &w[head]);
    if matches!(spec.head, Head::Leaf | Head::LeafV2) { return tokens; }
    linear(&tokens, c, &w[head + 1], spec.channels())
}
pub(super) fn move_danger(z: &[f64], slots: &[u16]) -> f64 {
    let mut linear = 0.;
    let (mut keys, mut values) = (Vec::new(), Vec::new());
    for &slot in slots.iter().take_while(|&&s| s != 0) {
        let cell = &z[(usize::from(slot >> 6) - 1) * O..][..O];
        linear += cell[usize::from(slot & 31)] + if slot & 32 != 0 { cell[26] } else { 0. };
        keys.push(cell[27]);
        values.push(cell[28]);
    }
    if keys.is_empty() {
        return 0.;
    }
    softmax(&mut keys);
    linear + keys.iter().zip(values).map(|(p, v)| p * v).sum::<f64>()
}
fn board_value(z: &[f64]) -> f64 {
    (0..8)
        .map(|h| {
            let mut p: Vec<f64> = (0..225).map(|q| z[q * O + h]).collect();
            softmax(&mut p);
            p.iter().enumerate().map(|(q, p)| p * z[q * O + 8 + h]).sum::<f64>()
        })
        .sum()
}
/// Predicted gap of one root in the readout's internal unit of eight points.
fn gap(spec: &Spec, w: &[Vec<f64>], root: &Root) -> Res<f64> {
    Ok(match spec.head {
        Head::Moves => {
            let z = logits(spec, w, &root.boards[0], None);
            let [a, b] = root.actions;
            move_danger(&z, &slots(a, &root.boards[0])?)
                - move_danger(&z, &slots(b, &root.boards[0])?)
        }
        Head::Boards => {
            board_value(&logits(spec, w, &root.boards[0], None))
                - board_value(&logits(spec, w, &root.boards[1], None))
        }
        Head::ResponseControl | Head::ResponseAfter | Head::Response | Head::Channels | Head::Distribution | Head::Leaf | Head::LeafV2 => return Err("a channel readout has no built-in target".into()),
    })
}
fn objective(spec: &Spec, w: &[Vec<f64>], roots: &[Root]) -> Res<f64> {
    let mut loss = 0.;
    for r in roots {
        loss += 0.5 * (gap(spec, w, r)? - f64::from(r.gap) / 8.).powi(2);
    }
    Ok(loss / roots.len() as f64)
}

fn uniform(rng: &mut Rng, scale: f32) -> f32 {
    ((rng.next() >> 40) as f32 / 8388608. - 1.) * scale
}
#[derive(Debug)]
pub struct OffsetAudit {
    pub probes: usize,
    /// Largest channel error against the FP64 graph with the offset applied.
    pub forward: f64,
    /// Largest derivative error divided by its tolerance.
    pub worst: f64,
}
#[derive(Debug)]
pub struct Audit {
    pub tensors: usize,
    pub probes: usize,
    /// Largest prediction error in points.
    pub forward: f64,
    /// Largest derivative error divided by its tolerance.
    pub worst: f64,
}
impl Net {
    /// Compare predictions and derivatives of every parameter tensor with the
    /// FP64 graph on real roots. The readout is randomized first because its
    /// zero start blocks every trunk derivative.
    pub fn audit(&mut self, roots: &[Root], relative: f64) -> Res<Audit> {
        let mut rng = Rng::new(0x5eed);
        let head = self.p.len() - 1;
        let host: Vec<f32> = (0..self.p[head].w.len())
            .map(|_| ((rng.next() >> 40) as f32 / 8388608. - 1.) * 0.3)
            .collect();
        self.dev.stream.memcpy_htod(&host, &mut self.p[head].w).map_err(err)?;
        self.refresh()?;
        let mut w = Vec::new();
        for p in &self.p {
            w.push(self.dev.read(&p.w)?.into_iter().map(f64::from).collect::<Vec<_>>());
        }
        let data = self.upload(roots)?;
        let order: Vec<i32> = (0..roots.len() as i32).collect();
        let spec = self.spec.clone();
        let mut forward = 0f64;
        for (r, p) in roots.iter().zip(self.predict(&data, &order)?) {
            let expected = 8. * gap(&spec, &w, r)?;
            let error = (f64::from(p) - expected).abs();
            if !(error <= relative * (1. + expected.abs())) {
                return Err(format!("forward mismatch: CUDA {p}, FP64 {expected}"));
            }
            forward = forward.max(error);
        }
        let mut grads = Vec::new();
        self.batch(&data, &order, None, Some(&mut grads))?;
        let unscale = f64::from(self.loss_scale()).recip();
        let mut probes = Vec::new();
        for (i, g) in grads.iter().enumerate() {
            let largest = g
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.abs().total_cmp(&b.1.abs()))
                .unwrap()
                .0;
            let scale = f64::from(g[largest].abs()) * unscale;
            if !(scale > 1e-9) {
                return Err(format!("tensor {i} receives no derivative"));
            }
            probes.push((i, largest, scale));
            for _ in 0..2 {
                probes.push((i, rng.next() as usize % g.len(), scale));
            }
        }
        let checked: Vec<Res<f64>> = probes
            .par_iter()
            .map(|&(i, j, scale)| {
                let mut w = w.clone();
                let eps = 1e-5;
                let old = w[i][j];
                w[i][j] = old + eps;
                let plus = objective(&spec, &w, roots)?;
                w[i][j] = old - eps;
                let minus = objective(&spec, &w, roots)?;
                let numerical = (plus - minus) / (2. * eps);
                let analytic = f64::from(grads[i][j]) * unscale;
                let tolerance = relative * numerical.abs() + 0.02 * relative * scale + 1e-10;
                let ratio = (analytic - numerical).abs() / tolerance;
                if !(ratio <= 1.) {
                    return Err(format!(
                        "tensor {i} index {j}: CUDA {analytic:e}, FP64 {numerical:e}"
                    ));
                }
                Ok(ratio)
            })
            .collect();
        let mut worst = 0f64;
        for ratio in checked {
            worst = worst.max(ratio?);
        }
        Ok(Audit {
            tensors: grads.len(),
            probes: probes.len(),
            forward,
            worst,
        })
    }
}

impl Net {
    /// Audit `encode_with_stem_offset` and the derivative `learn_with_stem_offset`
    /// returns, on a random linear function of the output channels. A zero offset
    /// must reproduce `encode` exactly. One board's offset must change that board's
    /// channels and derivative and no other board's. The offset derivative must match
    /// centered FP64 differences.
    pub fn audit_stem_offset(&mut self, queries: &[Query], relative: f64) -> Res<OffsetAudit> {
        let (b, c, row) = (queries.len(), self.spec.width, 225 * O);
        if b < 2 || !self.spec.square {
            return Err("the offset audit needs the sq stem and two boards".into());
        }
        let mut rng = Rng::new(0x0ff5e7);
        let head = self.p.len() - 1;
        let host: Vec<f32> = (0..self.p[head].w.len())
            .map(|_| uniform(&mut rng, 0.3))
            .collect();
        self.dev.stream.memcpy_htod(&host, &mut self.p[head].w).map_err(err)?;
        self.refresh()?;
        let mut w = Vec::new();
        for p in &self.p {
            w.push(self.dev.read(&p.w)?.into_iter().map(f64::from).collect::<Vec<_>>());
        }
        let mut cells_host = Vec::with_capacity(b * 675);
        let mut ctx_host = Vec::with_capacity(b * 64);
        for q in queries {
            cells_host.extend(q.cells.as_flattened());
            ctx_host.extend(q.context);
        }
        let offset: Vec<f32> = (0..b * c).map(|_| uniform(&mut rng, 0.5)).collect();
        let weights: Vec<f32> = (0..b * row).map(|_| uniform(&mut rng, 1.)).collect();
        let stream = self.dev.stream.clone();
        let up = |v: &[f32]| stream.clone_htod(v).map_err(err);
        let cells = stream.clone_htod(&cells_host).map_err(err)?;
        let channels = |net: &Self, offset: Option<&[f32]>| -> Res<(Vec<f32>, Encoded)> {
            let (z, tape) = match offset {
                Some(o) => net.encode_with_stem_offset(&cells, up(&ctx_host)?, &up(o)?, b)?,
                None => net.encode(&cells, up(&ctx_host)?, b)?,
            };
            Ok((net.dev.read(&z)?, tape))
        };
        let same = |x: &[f32], y: &[f32]| x.iter().zip(y).all(|(p, q)| p == q);

        let (plain, _) = channels(&*self, None)?;
        let (zeroed, _) = channels(&*self, Some(vec![0f32; b * c].as_slice()))?;
        if !same(&plain, &zeroed) {
            return Err("a zero stem offset changed the channels".into());
        }

        let (shifted, tape) = channels(&*self, Some(&offset[..]))?;
        let spec = self.spec.clone();
        let offset64: Vec<f64> = offset.iter().map(|&v| f64::from(v)).collect();
        let mut forward = 0f64;
        for (k, q) in queries.iter().enumerate() {
            let expected = logits(&spec, &w, q, Some(&offset64[k * c..][..c]));
            for (e, &z) in expected.iter().zip(&shifted[k * row..]) {
                let error = (f64::from(z) - e).abs();
                if !(error <= relative * (1. + e.abs())) {
                    return Err(format!("offset forward mismatch: CUDA {z}, FP64 {e}"));
                }
                forward = forward.max(error);
            }
        }

        let mut moved = offset.clone();
        for v in &mut moved[..c] {
            *v = uniform(&mut rng, 0.5);
        }
        let (other, _) = channels(&*self, Some(&moved[..]))?;
        if same(&shifted[..row], &other[..row]) || !same(&shifted[row..], &other[row..]) {
            return Err("a board's stem offset must change that board's channels and no other".into());
        }

        let scale = self.loss_scale();
        let dz: Vec<f32> = weights.iter().map(|v| v * scale).collect();
        let (_, stem) = self.backward(tape.trunk, &up(&dz)?, &tape.context)?;
        let analytic = self.dev.read(&*stem.ok_or("missing stem derivative")?)?;

        let mut first = dz.clone();
        first[row..].fill(0.);
        let (_, tape) = channels(&*self, Some(&offset[..]))?;
        let (_, stem) = self.backward(tape.trunk, &up(&first)?, &tape.context)?;
        let alone = self.dev.read(&*stem.ok_or("missing stem derivative")?)?;
        if alone[c..].iter().any(|&v| v != 0.) || alone[..c].iter().all(|&v| v == 0.) {
            return Err("a board's loss must reach that board's stem offset and no other".into());
        }

        let unscale = f64::from(scale).recip();
        let mut probes = Vec::new();
        for k in 0..b {
            let part = &analytic[k * c..][..c];
            let largest = (0..c)
                .max_by(|&i, &j| part[i].abs().total_cmp(&part[j].abs()))
                .unwrap();
            let size = f64::from(part[largest].abs()) * unscale;
            if !(size > 1e-9) {
                return Err(format!("the stem offset of board {k} receives no derivative"));
            }
            probes.push((k, largest, size));
            for _ in 0..3 {
                probes.push((k, rng.next() as usize % c, size));
            }
        }
        let value = |k: usize, offset: &[f64]| -> f64 {
            logits(&spec, &w, &queries[k], Some(offset))
                .iter()
                .zip(&weights[k * row..])
                .map(|(z, r)| z * f64::from(*r))
                .sum()
        };
        let checked: Vec<Res<f64>> = probes
            .par_iter()
            .map(|&(k, j, size)| {
                let mut o = offset64[k * c..][..c].to_vec();
                let eps = 1e-5;
                let old = o[j];
                o[j] = old + eps;
                let plus = value(k, &o);
                o[j] = old - eps;
                let minus = value(k, &o);
                let numerical = (plus - minus) / (2. * eps);
                let got = f64::from(analytic[k * c + j]) * unscale;
                let tolerance = relative * numerical.abs() + 0.02 * relative * size + 1e-10;
                let ratio = (got - numerical).abs() / tolerance;
                if !(ratio <= 1.) {
                    return Err(format!(
                        "board {k} stem offset {j}: CUDA {got:e}, FP64 {numerical:e}"
                    ));
                }
                Ok(ratio)
            })
            .collect();
        let mut worst = 0f64;
        for ratio in checked {
            worst = worst.max(ratio?);
        }
        Ok(OffsetAudit {
            probes: probes.len(),
            forward,
            worst,
        })
    }
}

#[cfg(test)]
mod kernel_parity {
    use super::*;

    /// Values whose signed mantissas fit FP16 exactly, over eight exponents.
    fn representable(seed: u32, count: usize, shift: i32) -> Vec<f32> {
        let mut rng = seed;
        (0..count).map(|_| {
            rng = rng.wrapping_mul(1664525).wrapping_add(1013904223);
            let mantissa = (rng >> 20) as i32 - 2048;
            mantissa as f32 * 2f32.powi(-shift - ((rng >> 8) & 7) as i32)
        }).collect()
    }

    fn compare(label: &str, a: &[f32], b: &[f32], halves: bool) -> (usize, f32) {
        assert_eq!(a.len(), b.len(), "{label}");
        let (mut differing, mut worst) = (0, 0f32);
        for (&x, &y) in a.iter().zip(b) {
            if halves {
                for shift in [0, 16] {
                    let (p, q) = ((x.to_bits() >> shift) as u16, (y.to_bits() >> shift) as u16);
                    if p != q {
                        differing += 1;
                        let (p, q) = (half_value(p), half_value(q));
                        worst = worst.max((p - q).abs());
                    }
                }
            } else if x.to_bits() != y.to_bits() {
                differing += 1;
                worst = worst.max((x - y).abs());
            }
        }
        eprintln!("{label}: differing={differing} of {} max_abs={worst:e}", a.len() * if halves { 2 } else { 1 });
        (differing, worst)
    }

    fn half_value(h: u16) -> f32 {
        let sign = if h >> 15 == 1 { -1. } else { 1. };
        let (e, m) = ((h >> 10) & 31, f32::from(h & 1023));
        sign * match e {
            0 => m * 2f32.powi(-24),
            31 => f32::NAN,
            _ => (1. + m / 1024.) * 2f32.powi(i32::from(e) - 15),
        }
    }

    /// The SM80 expansion-and-gate kernel against cuBLAS with FP16 sums and gate4_half.
    #[test]
    #[ignore = "requires CUDA"]
    fn fused_inference_kernels_match_cublas_on_the_same_half_values() -> Res<()> {
        let d = &Device::new(Precision::F16)?;
        assert!(d.fast, "needs an SM80 card");
        for boards in [1usize, 3, 128] {
            let n = boards * 225;
            let x = d.cast(&d.stream.clone_htod(&representable(7, n * 256, 9)).map_err(err)?)?;
            let up = d.cast(&d.stream.clone_htod(&representable(11, 256 * 1024, 12)).map_err(err)?)?;
            let expanded = d.mm_half(n, 256, 1024, Op::Act(&x), Op::Act(&up))?;
            let mut expected = d.act(n * 512)?;
            launch!(d, "gate4_half", threads(n * 128), &((n * 128) as i32), &128i32, &expanded, &mut expected);
            let mut actual = d.act(n * 512)?;
            let cfg = LaunchConfig { grid_dim: ((n.div_ceil(64) * 8) as u32, 1, 1), block_dim: (128, 1, 1), shared_mem_bytes: 0 };
            launch!(d, "ffn_up_gate", cfg, &(n as i32), &x, &up, &mut actual);
            let (gate_diff, _) = compare(&format!("up+gate B{boards}"), &d.read(&expected)?, &d.read(&actual)?, true);
            assert_eq!(gate_diff, 0);

        }
        Ok(())
    }

    /// Which trunk outputs depend on the number of boards in the batch: rows of a B128
    /// forward against the same rows forwarded alone in smaller batches.
    #[test]
    #[ignore = "requires CUDA"]
    fn leaf_trunk_rows_against_batch_size() -> Res<()> {
        let spec = Spec::parse("w256;sq;c3,a,m,a,m,c3,a,m,a,g,m;leaf-v2")?;
        let mut net = Net::new(&spec, 358, Precision::F16)?;
        let b = 128usize;
        let words: Vec<_> = (0..b * 225 * 3).map(|i| match i % 3 {
            0 => if i % 7 == 0 { (i % 27) as u32 } else { 0 },
            _ => (2u32 << (i % 26)) | (1 << (i % 5)),
        }).collect();
        let values = |n: usize, k: i32| (0..n).map(|i| ((i as i32 * k) % 29 - 14) as f32 / 64.).collect::<Vec<_>>();
        let (ctx, extra) = (values(b * 64, 7), values(b * 128, 11));
        for fast in [false, true] {
            net.dev.fast = fast;
            let mut run = |boards: usize| -> Res<Vec<Vec<f32>>> {
                let cells = net.dev.stream.clone_htod(&words[..boards * 675]).map_err(err)?;
                let c = net.dev.stream.clone_htod(&ctx[..boards * 64]).map_err(err)?;
                let e = net.dev.stream.clone_htod(&extra[..boards * 128]).map_err(err)?;
                let t = net.forward_trunk_private(&cells, &c, boards, None, false, Some(&e))?;
                Ok(vec![net.dev.read(&t.last)?, net.dev.read(&t.normed)?])
            };
            let full = run(b)?;
            for boards in [1usize, 2, 4, 8, 16, 32, 64, 96, 127] {
                let part = run(boards)?;
                compare(&format!("fast={fast} B{boards} vs B128 stream"), &full[0][..part[0].len()], &part[0], false);
                compare(&format!("fast={fast} B{boards} vs B128 normed"), &full[1][..part[1].len()], &part[1], true);
            }
        }
        net.dev.fast = true;
        Ok(())
    }

    /// Which library products of the leaf forward give a row a different result when
    /// the batch around it has another size: B128 against its own leading rows.
    #[test]
    #[ignore = "requires CUDA"]
    fn library_products_against_batch_size() -> Res<()> {
        let d = &Device::new(Precision::F16)?;
        let half = |seed, count, shift| -> Res<Buf> {
            d.cast(&d.stream.clone_htod(&representable(seed, count, shift)).map_err(err)?)
        };
        let full = 128usize;
        // (label, rows per board, inner, cols, FP16 sums)
        for (label, per, inner, cols, sums16) in [("stem 272", 225, 272, 256, false), ("qkv", 225, 256, 768, true),
            ("down 512", 225, 512, 256, false), ("head 448", 1, 448, 512, false), ("head 128", 1, 128, 256, false)] {
            let values = representable(31, full * per * inner, 8);
            let w = half(37, inner * cols, 10)?;
            let run = |boards: usize| -> Res<Vec<f32>> {
                let n = boards * per;
                let input = d.cast(&d.stream.clone_htod(&values[..n * inner]).map_err(err)?)?;
                let y = if sums16 { d.mm_half(n, inner, cols, Op::Act(&input), Op::Act(&w))? }
                    else { d.mm(n, inner, cols, false, false, Op::Act(&input), Op::Act(&w), 1.)? };
                d.read(&y)
            };
            let reference = run(full)?;
            for boards in [1usize, 37, 64, 96] {
                let part = run(boards)?;
                compare(&format!("{label} B{boards} vs B128"), &reference[..part.len()], &part, sums16);
            }
        }
        let c = 256;
        let xs = representable(41, full * 225 * c, 8);
        let filter = half(43, 9 * c * c, 11)?;
        let conv = |boards: usize| -> Res<Vec<f32>> {
            let x = d.cast(&d.stream.clone_htod(&xs[..boards * 225 * c]).map_err(err)?)?;
            let y = d.conv3_half(9_999, &filter, &x, boards, c)?;
            d.read(&y)
        };
        let reference = conv(full)?;
        for boards in [1usize, 37, 64, 96] {
            let part = conv(boards)?;
            compare(&format!("cudnn conv B{boards} vs B128"), &reference[..part.len()], &part, true);
        }
        Ok(())
    }

    /// The live LeafV2 trunk with and without the SM80 kernels, on the same weights and rows.
    #[test]
    #[ignore = "requires CUDA"]
    fn fast_leaf_trunk_matches_cublas_trunk() -> Res<()> {
        let spec = Spec::parse("w256;sq;c3,a,m,a,m,c3,a,m,a,g,m;leaf-v2")?;
        let mut net = Net::new(&spec, 357, Precision::F16)?;
        for b in [1usize, 5, 128] {
            let words: Vec<_> = (0..b * 225 * 3).map(|i| match i % 3 {
                0 => if i % 7 == 0 { (i % 27) as u32 } else { 0 },
                _ => (2u32 << (i % 26)) | (1 << (i % 5)),
            }).collect();
            let values = |n: usize, k: i32| (0..n).map(|i| ((i as i32 * k) % 29 - 14) as f32 / 64.).collect::<Vec<_>>();
            let cells = net.dev.stream.clone_htod(&words).map_err(err)?;
            let ctx = net.dev.stream.clone_htod(&values(b * 64, 7)).map_err(err)?;
            let extra = net.dev.stream.clone_htod(&values(b * 128, 11)).map_err(err)?;
            let mut run = |fast: bool| -> Res<Vec<Vec<f32>>> {
                net.dev.fast = fast;
                let t = net.forward_trunk_private(&cells, &ctx, b, None, false, Some(&extra))?;
                Ok(vec![net.dev.read(&t.last)?, net.dev.read(&t.normed)?, net.dev.read(&t.inv)?])
            };
            let (slow, fast) = (run(false)?, run(true)?);
            net.dev.fast = true;
            for (k, name) in ["stream", "normed", "inv"].into_iter().enumerate() {
                let (_, worst) = compare(&format!("trunk B{b} {name}"), &slow[k], &fast[k], k == 1);
                assert!(worst <= 1e-3, "{name} {worst}");
            }
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires CUDA"]
    fn axial_inference_matches_training_on_the_same_half_values() -> Res<()> {
        let d = &Device::new(Precision::F16)?;
        for width in [128, 192, 256, 320] {
            let heads = width / 32;
            let n = 2 * 225;
            // Each signed mantissa fits exactly in FP16. Vary exponents too,
            // so changes to the order of the dot product can affect rounding.
            let mut rng = 1243u32;
            let mut values = |count: usize| {
                (0..count).map(|_| {
                    rng = rng.wrapping_mul(1664525).wrapping_add(1013904223);
                    let mantissa = (rng >> 20) as i32 - 2048;
                    mantissa as f32 * 2f32.powi(-10 - ((rng >> 8) & 7) as i32)
                }).collect::<Vec<_>>()
            };
            let full = d.stream.clone_htod(&values(n * 3 * width)).map_err(err)?;
            let half = d.cast(&full)?;
            let bias = d.stream.clone_htod(&values(heads * 29)).map_err(err)?;
            let mut probabilities = d.alloc(n * heads * 15)?;
            let mut expected = d.act(n * width)?;
            let mut actual = d.act(n * width)?;
            for axis in 0..4i32 {
                let w = width as i32;
                launch!(d, "axial_lane", axial_lanes(n, heads), &w, &axis,
                    &full, &bias, &mut probabilities, &mut expected);
                launch!(d, "axial_lane_half", axial_half_lanes(n, heads), &w, &axis,
                    &half, &bias, &mut actual);
                // A workspace word owns two halves. Compare their raw bits.
                for (i, (x, y)) in d.read(&expected)?.iter().zip(d.read(&actual)?).enumerate() {
                    assert_eq!(x.to_bits(), y.to_bits(), "width {width}, axis {axis}, word {i}");
                }
            }
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires CUDA"]
    fn optimized_trunk_matches_scalar_forward_and_backward() -> Res<()> {
        let b = 2;
        for width in [256, 320] {
            let spec = Spec::parse(&format!("w{width};sq;c3,ar,ac,g,m;channels"))?;
            for precision in [Precision::F32, Precision::F16] {
                let mut net = Net::new(&spec, 243, precision)?;
                let words: Vec<_> = (0..b*225*3).map(|i| match i%3 {
                    0 => (i%27) as u32,
                    _ => 2u32 << (i%26),
                }).collect();
                let values = |n: usize| (0..n).map(|i| (i as i32%29-14) as f32/64.).collect::<Vec<_>>();
                let cells = net.dev.stream.clone_htod(&words).map_err(err)?;
                let ctx = net.dev.stream.clone_htod(&values(b*64)).map_err(err)?;
                let dn = net.dev.stream.clone_htod(&values(b*225*width)).map_err(err)?;
                let mut evaluate = |lanes, fused, packed| -> Res<Vec<Vec<f32>>> {
                    net.dev.axial_lanes = lanes;
                    net.dev.fused_norm = fused;
                    net.dev.packed_ops = packed;
                    let tape = net.forward_trunk(&cells, &ctx, b, None, true)?;
                    let mut arrays = vec![net.dev.read(&tape.last)?, net.dev.read(&tape.inv)?];
                    let (grads, _) = net.backward_tokens(tape, &ctx, &dn)?;
                    for g in grads { arrays.push(net.dev.read(&g)?); }
                    Ok(arrays)
                };
                let reference = evaluate(false, false, false)?;
                for flags in [(true,false,false), (false,true,false), (false,false,true), (true,true,true)] {
                    let current = evaluate(flags.0, flags.1, flags.2)?;
                    assert_eq!(current.len(), reference.len());
                    let mut different = 0usize;
                    let mut compared = 0usize;
                    let mut max_error = 0f32;
                    for (tensor,(a,b)) in reference.iter().zip(current).enumerate() {
                        assert_eq!(a.len(), b.len());
                        compared += a.len();
                        // Only the reduction into RMS gain gradients changes
                        // summation order. All forward arrays must be exact.
                        let gain = tensor >= 2 && spec.offsets().contains(&(tensor-2));
                        for (i,(&x,y)) in a.iter().zip(b).enumerate() {
                            let mismatch = x.to_bits() != y.to_bits();
                            assert!(!mismatch || flags.1 && gain,
                                "{precision:?} w{width} flags={flags:?} unexpected difference tensor={tensor}[{i}]");
                            different += usize::from(mismatch);
                            max_error = max_error.max((x-y).abs());
                            assert!(x.is_finite() && y.is_finite() && (x-y).abs() <= 2e-6*(1.+x.abs()),
                                "{precision:?} w{width} flags={flags:?} tensor={tensor}[{i}] {x} vs {y}");
                        }
                    }
                    eprintln!("{precision:?} w{width} {flags:?} entries={compared} differing={different} max_abs={max_error:e}");
                }
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod optimizer_test {
    use super::*;

    #[test]
    #[ignore = "requires CUDA"]
    fn device_clip_matches_checked_adam_and_latches_nonfinite() -> Res<()> {
        for precision in [Precision::F32, Precision::F16] {
            let d = Device::new(precision)?;
            let param = || -> Res<Param> {
                let w = d.stream.clone_htod(&[0.4f32, -0.75, 0., 1.125]).map_err(err)?;
                Ok(Param {
                    hw: if d.half { d.cast(&w)?.into_raw() } else { d.zeros(1)?.into_raw() },
                    m: d.zeros(4)?.into_raw(), v: d.zeros(4)?.into_raw(),
                    ema: d.stream.clone_dtod(&w).map_err(err)?, w, decay: true,
                })
            };
            let snapshot = |p: &Param| -> Res<Vec<u32>> {
                let mut bits = Vec::new();
                for a in [&p.w, &p.m, &p.v, &p.ema, &p.hw] {
                    bits.extend(d.read(a)?.into_iter().map(f32::to_bits));
                }
                Ok(bits)
            };
            for invalid in [f32::NAN, f32::INFINITY, f32::MAX] {
                let mut checked = param()?;
                let mut queued = param()?;
                let mut factor = d.zeros(1)?;
                let mut previous = snapshot(&queued)?;
                for (x, expected_factor) in [([6., 8., 0., 0.], 0.1), ([0.1, 0., 0., 0.], 0.5)] {
                    let grads = [d.scratch.upload(&x)?];
                    let scalar = d.clipped_unscale(&grads, 0.5)?;
                    if (scalar - expected_factor).abs() > 1e-6 {
                        return Err("incorrect finite clip factor".into());
                    }
                    d.clip_on_stream(&grads, 0.5, &mut factor)?;
                    Net::update_group(&d, std::slice::from_mut(&mut checked), &grads,
                        0.001, 10., 1000., 0.5, scalar, 0.01, None)?;
                    Net::update_group(&d, std::slice::from_mut(&mut queued), &grads,
                        0.001, 10., 1000., 0.5, 0.5, 0.01, Some(&factor))?;
                    let current = snapshot(&queued)?;
                    if current[..4] == previous[..4] || current != snapshot(&checked)? {
                        return Err("finite AdamW step failed to advance and match checked master weights".into());
                    }
                    previous = current;
                }
                let expected = snapshot(&checked)?;
                if snapshot(&queued)? != expected { return Err("device clip changed finite AdamW".into()); }
                // A finite submission after a bad one must not clear the latch.
                for g in [invalid, 0.5] {
                    let grads = [d.scratch.upload(&[1., 0., g, -2.])?];
                    d.clip_on_stream(&grads, 0.5, &mut factor)?;
                    Net::update_group(&d, std::slice::from_mut(&mut queued), &grads,
                        0.001, 10., 1000., 0.5, 0.5, 0.01, Some(&factor))?;
                }
                if d.read(&factor)?[0] >= 0. || snapshot(&queued)? != expected {
                    return Err("nonfinite batch or successor changed optimizer state".into());
                }
                eprintln!("{precision:?}: two finite updates advanced and matched; input {invalid:?} and queued successor preserved all state");
            }
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires CUDA"]
    fn pooled_gradient_updates_master_half_moments_and_average() -> Res<()> {
        let d = Device::new(Precision::F16)?;
        let initial = [0.4f32, -0.75, 0.0, 1.125];
        let w = d.stream.clone_htod(&initial).map_err(err)?;
        let mut p = Param {
            hw: d.cast(&w)?.into_raw(),
            m: d.zeros(4)?.into_raw(), v: d.zeros(4)?.into_raw(),
            ema: d.stream.clone_dtod(&w).map_err(err)?, w, decay: true,
        };
        let mut master = initial.map(f64::from);
        let mut m = [0.; 4];
        let mut v = [0.; 4];
        let mut average = master;
        for (i, g) in [[12., -5., 3., 0.], [-3., 8., 0., 4.]].into_iter().enumerate() {
            let grad = d.scratch.upload(&g)?;
            let t = i as i32 + 1;
            let c1 = (1. - 0.9f64.powi(t)).recip();
            let c2 = (1. - 0.999f64.powi(t)).recip();
            Net::update_group(&d, std::slice::from_mut(&mut p), &[grad],
                0.003, c1 as f32, c2 as f32, 0.5, 0.25, 0.01, None)?;
            for j in 0..4 {
                let x = 0.25 * f64::from(g[j]);
                m[j] = 0.9*m[j] + 0.1*x;
                v[j] = 0.999*v[j] + 0.001*x*x;
                master[j] -= 0.003 * (c1*m[j]/((c2*v[j]).sqrt()+1e-8) + 0.01*master[j]);
                average[j] += 0.5 * (master[j]-average[j]);
            }
            for (tensor, expected) in [(&p.w,master),(&p.m,m),(&p.v,v),(&p.ema,average)] {
                for (got,want) in d.read(tensor)?.into_iter().zip(expected) {
                    assert!((f64::from(got)-want).abs() < 2e-7);
                }
            }
            let refreshed = d.cast(&p.w)?;
            assert!(d.read(&refreshed)?.iter().zip(d.read(&p.hw)?)
                .all(|(a,b)| a.to_bits()==b.to_bits()));
        }
        Ok(())
    }
}

// Integrate a logistic times a piecewise-constant correction. Intersect each
// reported integer outcome interval with the relative intervals it touches.
fn delta_probabilities(correction: &[f64], anchor: f64, width: f64) -> Vec<f64> {
    let center = anchor.round() as i32;
    let bin = |point:i32| (point-center+129).clamp(0,258);
    let bounds = |k:i32, offset:i32| (
        if k==0 { -1_000_000 } else { offset+k-129 },
        if k==258 { 1_000_000 } else { offset+k-129 },
    );
    let sigmoid = |v:f64| 1./(1.+(-v).exp());
    let max = correction[..259].iter().copied().fold(f64::NEG_INFINITY,f64::max);
    let mut result = vec![0.;259];
    for (j,mass) in result.iter_mut().enumerate() {
        let (a,b)=bounds(j as i32,0);
        for k in bin(a)..=bin(b) {
            let (c,d)=bounds(k,center);
            let hi=(f64::from(b.min(d))+0.5-anchor)/width;
            let lo=(f64::from(a.max(c))-0.5-anchor)/width;
            let prior=if lo>0. {sigmoid(-lo)-sigmoid(-hi)} else {sigmoid(hi)-sigmoid(lo)};
            *mass+=prior*(correction[k as usize]-max).exp();
        }
    }
    let sum=result.iter().sum::<f64>();
    result.iter_mut().for_each(|p| *p/=sum);
    result
}

// Independent double-precision loss of one physical row. The cumulative
// logistic differences below do not call the device's log-prior formula.
fn leaf_objective(
    spec: &Spec,
    weights: &[Vec<f64>],
    input: &leaf::LeafCriticInput,
    target: &leaf::LeafTarget,
    placement_weight: f32,
) -> (Vec<f64>, f64, f64) {
    leaf_objective_probe(spec, weights, input, target, placement_weight, None, false)
}
fn leaf_objective_probe(
    spec: &Spec,
    weights: &[Vec<f64>],
    input: &leaf::LeafCriticInput,
    target: &leaf::LeafTarget,
    placement_weight: f32,
    perturb: Option<(usize, f64)>,
    pmf_only: bool,
) -> (Vec<f64>, f64, f64) {
    let c = spec.width;
    let q = Query {
        cells: input.cells,
        context: input.ctx,
    };
    let v2 = spec.head == Head::LeafV2;
    let count = if v2 { 5 } else { 4 };
    let params = &weights[weights.len() - count..];
    let ctx = input.ctx.map(f64::from);
    let mut extra = input.extra.map(f64::from);
    if v2 {
        extra[125..127].copy_from_slice(&leaf::prior_parameters(input.bag()).map(f64::from));
    }
    let hidden = linear(&extra, leaf::EXTRA, &params[0], c);
    let mut tokens = logits_private(spec, weights, &q, Some(&hidden),None,&mut vec![],
        v2.then_some(&extra[1..28]));
    if let Some((j, shift)) = perturb { tokens[j] += shift; }
    let side: Vec<_> = ctx.iter().chain(&extra).copied().collect();
    let mut x = vec![0.; c];
    let keys = if v2 {
        linear(&side, leaf::SIDE, &params[1], c)
    } else {
        params[1].clone()
    };
    for (group, query) in keys.chunks_exact(32).enumerate() {
        let start = 32 * group;
        let mut attention: Vec<f64> = tokens
            .chunks_exact(c)
            .map(|sq| sq[start..].iter().zip(query).map(|(v, k)| v * k).sum())
            .collect();
        softmax(&mut attention);
        for (sq, a) in tokens.chunks_exact(c).zip(attention) {
            for ch in start..start + 32 {
                x[ch] += a * sq[ch];
            }
        }
    }
    let y = if v2 {
        x.extend(side);
        let up = linear(&x, x.len(), &params[3], 2 * c);
        let gated: Vec<_> = (0..c).map(|j| silu(up[j]) * up[c + j]).collect();
        linear(&gated, c, &params[4], leaf::OUTPUTS)
    } else {
        x.extend(extra);
        linear(&x, x.len(), &params[3], leaf::OUTPUTS)
    };
    let anchor = f64::from(64. * (input.extra[0] + if v2 { extra[126] as f32 } else { 0. }));
    let width = if v2 { 64. * extra[125] } else { 40. };
    // Subtract in the smaller tail to avoid rounding two adjacent CDFs to one.
    let sigmoid = |v: f64| 1. / (1. + (-v).exp());
    let p = if v2 { delta_probabilities(&y,anchor,width) } else {
    let mut p: Vec<_> = (0..leaf::BINS)
        .map(|i| {
            let hi = (i as f64 - 128.5 - anchor) / width;
            let lo = hi - 1. / width;
            let mass = match i {
                0 => sigmoid(hi),
                258 => sigmoid(-lo),
                _ if lo > 0. => sigmoid(-lo) - sigmoid(-hi),
                _ => sigmoid(hi) - sigmoid(lo),
            };
            mass.ln() + y[i]
        })
        .collect();
    softmax(&mut p);
        p
    };
    let huber = |v: f64| {
        if v.abs() < 1. {
            0.5 * v * v
        } else {
            v.abs() - 0.5
        }
    };
    let spread = anchor + 64. * y[leaf::BINS];
    let mut loss = -p[(target.spread.clamp(-129, 129) + 129) as usize].ln()
        + if pmf_only { 0. } else { huber((spread - target.spread as f64) / 64.) };
    if v2 {
        let mp = p[130..].iter().sum::<f64>() + 0.5 * p[129];
        let observed = match target.spread.cmp(&0) {
            std::cmp::Ordering::Less => 0.,
            std::cmp::Ordering::Equal => 0.5,
            std::cmp::Ordering::Greater => 1.,
        };
        loss += (mp - observed).powi(2);
    }
    let heads = spec.reply_heads();
    for (event, reply) in [&target.reply, &target.reply2].into_iter().take(heads).enumerate() {
        let Some((squares, score)) = reply else { continue };
        let aux = &params[2];
        let predict = |features: &[f64], output: usize| {
            aux[2 * (c * heads + event) + output]
                + (0..c)
                    .map(|ch| features[ch] * aux[2 * (ch * heads + event) + output])
                    .sum::<f64>()
        };
        loss += huber(predict(&x, 1) - *score as f64 / 64.);
        for (&bit, sq) in squares.iter().zip(tokens.chunks_exact(c)) {
            let z = predict(sq, 0);
            loss += f64::from(placement_weight) * (z.max(0.) - z * f64::from(bit) + (-z.abs()).exp().ln_1p()) / 225.;
        }
    }
    (p, spread, loss)
}

// Check every relative column, including many-to-one aggregate tail
// derivatives. This runs only inside the explicit audit command.
fn audit_delta_kernel(d: &Device) -> Res<()> {
    // Two parameter tensors of a loss-scaled (3,4) gradient must clip
    // together to length one. Small gradients pass through unmodified.
    let mut first=d.alloc(1)?;
    let mut second=d.alloc(1)?;
    d.stream.memcpy_htod(&[6f32], &mut *first).map_err(err)?;
    d.stream.memcpy_htod(&[8f32], &mut *second).map_err(err)?;
    let mut gradients=[first,second];
    let factor=d.clipped_unscale(&gradients,0.5)?;
    if (factor-0.1).abs()>1e-6 || d.clipped_unscale(&gradients,0.0625)? != 0.0625 {
        return Err("global leaf gradient clipping mismatch".into());
    }
    d.stream.memcpy_htod(&[f32::INFINITY], &mut *gradients[0]).map_err(err)?;
    if d.clipped_unscale(&gradients,0.5).is_ok() {
        return Err("nonfinite leaf gradient accepted".into());
    }
    let anchors = [-400.,-129.5,-0.5,0.,0.5,129.5,400.];
    let b=anchors.len();
    let mut extra=vec![0f32;b*leaf::EXTRA];
    let mut labels=vec![0f32;b*228];
    let mut logits=vec![0f32;b*leaf::OUTPUTS];
    for (r,&anchor) in anchors.iter().enumerate() {
        extra[r*leaf::EXTRA]=anchor/64.;
        extra[r*leaf::EXTRA+125]=24./64.;
        labels[r*228]=[0.,129.,258.][r%3];
        for k in 0..259 { logits[r*260+k]=((k%11) as f32-5.)/12.; }
    }
    let upload=|v:&[f32]| d.stream.clone_htod(v).map_err(err);
    let (x,y,z)=(upload(&extra)?,upload(&labels)?,upload(&logits)?);
    let mut mp=d.alloc(b)?;
    let mut detail=d.alloc(b*260)?;
    let mut grad=d.alloc(b*260)?;
    launch!(d,"leaf_pmf",warps(b),&(b as i32),&1i32,&z,&x,&y,&1f32,&mut mp,&mut detail,&mut grad);
    let mut ce = d.alloc(b * 260)?;
    let mut brier = d.alloc(b * 260)?;
    launch!(d,"leaf_split_loss",warps(b),&z,&x,&y,&mp,&grad,&1f32,&mut ce,&mut brier);
    let (ce, brier) = (d.read(&ce)?, d.read(&brier)?);
    let (detail,grad,mp)=(d.read(&detail)?,d.read(&grad)?,d.read(&mp)?);
    for (r,&anchor) in anchors.iter().enumerate() {
        let target=labels[r*228] as usize;
        let observed=if target==129 {0.5} else {f64::from(u8::from(target>129))};
        let mut correction:Vec<_>=logits[r*260..r*260+259].iter().copied().map(f64::from).collect();
        let probs=|c:&[f64]| delta_probabilities(c,f64::from(anchor),24.);
        let points=|p:&[f64]| p[130..].iter().sum::<f64>()+0.5*p[129];
        let loss=|c:&[f64]| { let p=probs(c); (-p[target].ln(), (points(&p)-observed).powi(2)) };
        if ce[r*260+259] != 0. || brier[r*260+259] != 0. {
            return Err(format!("spread-location gradient in PMF diagnostic at anchor {anchor}"));
        }
        let p=probs(&correction);
        if !(p.iter().zip(&detail[r*260..]).all(|(a,&v)|(a-f64::from(v)).abs()<2e-5)
            && (points(&p)-f64::from(mp[r])).abs()<2e-5) {
            return Err(format!("delta PMF/tie/tail mismatch at anchor {anchor}"));
        }
        for k in 0..259 {
            let original=correction[k];
            let h=1e-5;
            correction[k]=original+h;
            let plus=loss(&correction);
            correction[k]=original-h;
            let minus=loss(&correction);
            correction[k]=original;
            let d_ce = (plus.0-minus.0)/(2.*h);
            let d_brier = (plus.1-minus.1)/(2.*h);
            for (name, expected, actual) in [
                ("combined", d_ce+d_brier, grad[r*260+k]),
                ("spread CE", d_ce, ce[r*260+k]),
                ("MP Brier", d_brier, brier[r*260+k]),
            ] {
                if !((expected-f64::from(actual)).abs()<3e-5) {
                    return Err(format!("{name} gradient mismatch at anchor {anchor}, column {k}: {expected} vs {actual}"));
                }
            }
        }
    }
    Ok(())
}

// Compare the extended CUDA adjoint to a separately normalized FP64
// distribution, including both overflow tails and the half-credit tie.
fn audit_change_kernel(d: &Device) -> Res<()> {
    let b = 4usize;
    let c = 64usize;
    // Dyadic operands survive FP16 conversion exactly. All four horizon masks
    // occur, including a witnessed zero and a saturated Huber derivative.
    let x: Vec<f32> = (0..b * c).map(|i| ((i % 7) as f32 - 3.) / 8.).collect();
    let w: Vec<f32> = (0..2 * (c + 1))
        .map(|i| ((i % 13) as f32 - 6.) / 32.)
        .collect();
    let y = [f32::NAN, f32::NAN, 0., f32::NAN, f32::NAN, -120., 8., 12.];
    let upload = |v: &[f32]| d.stream.clone_htod(v).map_err(err);
    let (a, weights, target) = (d.cast(&upload(&x)?)?, upload(&w)?, upload(&y)?);
    let (mut del, mut dw, mut dx) = (d.alloc(2 * b)?, d.alloc(w.len())?, d.zeros(x.len())?);
    launch!(
        d,
        "leaf_change_delta",
        warps(2 * b),
        &(c as i32),
        &a,
        &weights,
        &target,
        &1f32,
        &mut del
    );
    launch!(
        d,
        "leaf_change_weights",
        warps(w.len()),
        &(b as i32),
        &(c as i32),
        &a,
        &del,
        &mut dw
    );
    launch!(
        d,
        "leaf_change_hidden",
        threads(x.len()),
        &(x.len() as i32),
        &(c as i32),
        &del,
        &weights,
        &mut dx
    );
    let mut xx: Vec<_> = x.into_iter().map(f64::from).collect();
    let mut ww: Vec<_> = w.into_iter().map(f64::from).collect();
    let loss = |x: &[f64], w: &[f64]| -> f64 {
        let mut total = 0.;
        for r in 0..b {
            for h in 0..2 {
                if y[2 * r + h].is_nan() {
                    continue;
                }
                let prediction =
                    (0..c).map(|i| x[r * c + i] * w[2 * i + h]).sum::<f64>() + w[2 * c + h];
                let gap = (prediction - f64::from(y[2 * r + h]) / 64.).abs();
                total += if gap < 1. { 0.5 * gap * gap } else { gap - 0.5 };
            }
        }
        total
    };
    for (weight, gradient) in [(true, d.read(&dw)?), (false, d.read(&dx)?)] {
        for (j, g) in gradient.into_iter().enumerate() {
            let h = 1e-5;
            let eval = |offset: f64| {
                if weight {
                    ww[j] += offset;
                } else {
                    xx[j] += offset;
                }
                let result = loss(&xx, &ww);
                if weight {
                    ww[j] -= offset;
                } else {
                    xx[j] -= offset;
                }
                result
            };
            let mut eval = eval;
            let fd = (eval(h) - eval(-h)) / (2. * h);
            if !((fd - f64::from(g)).abs() < 3e-6) {
                return Err(format!(
                    "change gradient weights={weight} index {j}: GPU {g}, FP64 {fd}"
                ));
            }
        }
    }
    Ok(())
}

fn audit_return_kernel(d: &Device) -> Res<()> {
    let anchor = [-140f32, 3.5, 147., -32., 12., 3., 90., -180., 0., 200., 18.];
    let b = anchor.len();
    let mut extra = vec![0f32; b * leaf::EXTRA];
    let mut target = vec![0f32; b * 260];
    let logits: Vec<_> = (0..b * 260).map(|i| ((i % 15) as f32 - 7.) / 32.).collect();
    for (r, &a) in anchor.iter().enumerate() {
        extra[r * 128] = a / 64.;
        extra[r * 128 + 125] = 24. / 64.;
        for (j, p) in [(0, 0.125), (129, 0.25), (155, 0.5), (258, 0.125)] {
            target[r * 260 + j] = p;
        }
        target[r * 260 + 259] = -115.;
    }
    let upload = |v: &[f32]| d.stream.clone_htod(v).map_err(err);
    let (z, x, y) = (
        upload(&logits)?,
        upload(&extra)?,
        upload(&vec![0.; 228 * b])?,
    );
    let mut group_rows = vec![0f32; 3 * b];
    for (first, n) in [(1usize, 2usize), (3, 3), (6, 4)] {
        for r in first..first + n {
            group_rows[3 * r..3 * r + 3].copy_from_slice(&[
                first as f32,
                n as f32,
                ((5 * r) % 9) as f32 / 8.,
            ]);
        }
    }
    // MP deliberately differs from the credit of the distribution; precision is below the cap.
    group_rows[30..33].copy_from_slice(&[0.375, -1., 0.125]);
    let groups = upload(&group_rows)?;
    let soft = upload(&target)?;
    let (mut mp, mut result, mut deriv) = (d.alloc(b)?, d.alloc(b)?, d.alloc(260 * b)?);
    let none = 0u64;
    launch!(
        d,
        "leaf_pmf",
        warps(b),
        &(b as i32),
        &1i32,
        &z,
        &x,
        &y,
        &1f32,
        &mut mp,
        &none,
        &none
    );
    launch!(
        d,
        "leaf_return_back",
        warps(b),
        &z,
        &x,
        &y,
        &soft,
        &groups,
        &mp,
        &1f32,
        &1f32,
        &mut result,
        &mut deriv
    );
    let actual = d.read(&deriv)?;
    let points = |p: &[f64]| p[130..].iter().sum::<f64>() + 0.5 * p[129];
    let fixed: Vec<_> = logits
        .chunks_exact(260)
        .zip(anchor)
        .map(|(row, a)| {
            let c: Vec<_> = row.iter().copied().map(f64::from).collect();
            points(&delta_probabilities(&c[..259], a.into(), 24.))
        })
        .collect();
    for r in 0..b {
        let mut v: Vec<_> = logits[r * 260..(r + 1) * 260]
            .iter()
            .copied()
            .map(f64::from)
            .collect();
        let loss = |z: &[f64]| {
            let p = delta_probabilities(&z[..259], anchor[r].into(), 24.);
            let m = points(&p);
            if r == 0 || r == 10 {
                let expected = &target[..259];
                let ce = expected
                    .iter()
                    .zip(&p)
                    .filter(|(t, _)| **t > 0.)
                    .map(|(&t, p)| -f64::from(t) * p.ln())
                    .sum::<f64>();
                if r == 10 { return 0.375 * (ce + (m - 0.125).powi(2)); }
                let error = (f64::from(anchor[r]) + 64. * z[259] + 115.) / 64.;
                ce + (m - 0.75).powi(2)
                    + if error.abs() < 1. {
                        0.5 * error * error
                    } else {
                        error.abs() - 0.5
                    }
            } else {
                let first = group_rows[3 * r] as usize;
                let n = group_rows[3 * r + 1] as usize;
                (first..first + n)
                    .filter(|&j| j != r)
                    .map(|j| {
                        let searched = f64::from(group_rows[3 * r + 2] - group_rows[3 * j + 2]);
                        (m - fixed[j] - searched).powi(2)
                    })
                    .sum::<f64>()
                    / (n * (n - 1)) as f64
            }
        };
        for j in 0..260 {
            let old = v[j];
            let h = 1e-5;
            v[j] = old + h;
            let plus = loss(&v);
            v[j] = old - h;
            let minus = loss(&v);
            v[j] = old;
            let fd = (plus - minus) / (2. * h);
            let gpu = f64::from(actual[260 * r + j]);
            if !((fd - gpu).abs() < 3e-5) {
                return Err(format!(
                    "return gradient row {r} col {j}: GPU {gpu}, FP64 {fd}"
                ));
            }
        }
    }
    Ok(())
}

impl leaf::LeafCritic {
    /// Return raw unscaled gradients and the additional scalar AdamW clipping
    /// multiplier without changing weights, step or optimizer state.
    pub fn audit_step_grads(&mut self, rows: &[leaf::LeafCriticInput], targets: &[leaf::LeafTarget], fast: bool) -> Res<(Vec<Vec<f32>>,f32)> {
        let flags = (self.net.dev.axial_lanes,self.net.dev.fused_norm,self.net.dev.packed_ops);
        (self.net.dev.axial_lanes,self.net.dev.fused_norm,self.net.dev.packed_ops) = (fast,fast,fast);
        let grads = self.gradients(rows,targets);
        (self.net.dev.axial_lanes,self.net.dev.fused_norm,self.net.dev.packed_ops) = flags;
        let grads = grads?;
        let unscale = self.net.loss_scale().recip();
        let clipped = self.net.dev.clipped_unscale(&grads,unscale)?;
        let host = grads.iter().map(|g| self.net.dev.read(g).map(|mut v| {
            for x in &mut v { *x *= unscale; }
            v
        })).collect::<Res<Vec<_>>>()?;
        Ok((host,clipped/unscale))
    }

    /// Run after the ordinary centered audit perturbs the live PMF readout.
    /// The saved bootstrap model must therefore differ from the student.
    pub fn audit_return_model(
        &mut self,
        input: &leaf::LeafCriticInput,
        target: &leaf::LeafTarget,
        path: &Path,
    ) -> Res<(usize, f64)> {
        self.save_ema(path)?;
        let teacher = Self::load(path, self.net.dev.precision)?;
        let mut distinct = false;
        for (src, copy) in self.net.p.iter().zip(&teacher.net.p) {
            let ema = self.net.dev.read(&src.ema)?;
            if teacher.net.dev.read(&copy.w)? != ema {
                return Err("bootstrap file differs from EMA".into());
            }
            distinct |= self.net.dev.read(&src.w)? != ema;
        }
        if !distinct {
            return Err("audit requires distinguishable student and teacher".into());
        }
        let row = std::slice::from_ref(input);
        let pred = teacher.predict(row)?.remove(0);
        // The parent leads by 20; the other seat scores 70 and leads by 50.
        // This frozen audit EMA has zero residual and location columns. Compare
        // its emitted distribution and the actual recursive mix with the
        // absolute-mass FP64 reference, including both tails.
        let mut parent = input.clone();
        let mut child = input.clone();
        parent.extra[0] = 20. / 64.;
        child.extra[0] = 50. / 64.;
        let [width, tempo] = leaf::prior_parameters(child.bag());
        let pp = teacher.predict(&[parent, child])?;
        if (pp[0].spread - (20. + 64. * tempo)).abs() > 1e-4
            || (pp[1].spread - (50. + 64. * tempo)).abs() > 1e-4
        {
            return Err("scored transition anchor".into());
        }
        let child_value = leaf::ReturnLabel {
            pmf: pp[1].pmf,
            location: pp[1].spread,
            change: [None; 2],
            sibling: None,
            searched: None,
        };
        let mixed =
            leaf::ReturnLabel::from_successor(&leaf::ReturnLabel::settled(170), &child_value, 0.25);
        let reference = delta_probabilities(
            &[0.; 259],
            f64::from(50. + 64. * tempo),
            f64::from(64. * width),
        );
        for j in 0..259 {
            let expected = 0.75 * reference[258 - j] + if j == 0 { 0.25 } else { 0. };
            if (f64::from(mixed.pmf[j]) - expected).abs() > 2e-5 {
                return Err(format!("cross-anchor target at absolute column {j}"));
            }
        }
        if (mixed.location + 0.25 * 170. + 0.75 * (50. + 64. * tempo)).abs() > 1e-4 {
            return Err("scored transition counted the move twice".into());
        }
        self.enable_change_heads()?;
        // Nonzero fixed projections exercise the adjoint into the gated MLP.
        let aux = self.change_head.as_mut().unwrap();
        let init: Vec<_> = (0..aux.w.len())
            .map(|i| ((i % 7) as f32 - 3.) / 64.)
            .collect();
        self.net
            .dev
            .stream
            .memcpy_htod(&init, &mut aux.w)
            .map_err(err)?;
        let mut second = input.clone();
        second.extra[0] += 0.5;
        let rows = [input.clone(), second, input.clone()];
        let targets: Vec<_> = rows
            .iter()
            .map(|_| leaf::LeafTarget {
                spread: target.spread,
                reply: None,
                reply2: None,
            })
            .collect();
        let labels = [
            leaf::ReturnLabel {
                pmf: pred.pmf,
                location: pred.spread,
                change: [Some(13.), Some(-9.)],
                sibling: None,
                searched: None,
            },
            leaf::ReturnLabel {
                sibling: Some((1, 2, 0.2)),
                ..leaf::ReturnLabel::settled(0)
            },
            leaf::ReturnLabel {
                sibling: Some((1, 2, 0.8)),
                ..leaf::ReturnLabel::settled(0)
            },
        ];
        let flags = (
            self.net.dev.axial_lanes,
            self.net.dev.fused_norm,
            self.net.dev.packed_ops,
        );
        let mut gradients = |fast| {
            (
                self.net.dev.axial_lanes,
                self.net.dev.fused_norm,
                self.net.dev.packed_ops,
            ) = (fast, fast, fast);
            self.gradient_impl(&rows, &targets, None, false, Some(&labels))
        };
        let scalar = gradients(false);
        let optimized = gradients(true);
        (
            self.net.dev.axial_lanes,
            self.net.dev.fused_norm,
            self.net.dev.packed_ops,
        ) = flags;
        let (a, b) = (scalar?, optimized?);
        if a.len() != b.len() || a.len() != self.net.p.len() + 1 {
            return Err("return gradient tensor count".into());
        }
        let mut worst = 0f64;
        let mut entries = 0;
        let scale = f64::from(self.net.loss_scale());
        for (i, (x, y)) in a.iter().zip(&b).enumerate() {
            if x.len() != y.len() {
                return Err(format!("return gradient shape at {i}"));
            }
            for (j, (s, o)) in self
                .net
                .dev
                .read(x)?
                .into_iter()
                .zip(self.net.dev.read(y)?)
                .enumerate()
            {
                let error = (f64::from(s) - f64::from(o)).abs() / scale;
                let bound = if self.net.dev.half { 2e-4 } else { 3e-6 };
                if !(error <= bound * (1. + f64::from(s).abs() / scale)) {
                    return Err(format!("return tensor {i}[{j}] scalar {s}, optimized {o}"));
                }
                entries += 1;
                worst = worst.max(error);
            }
        }
        let split = self.accumulated_return_gradients(&rows, &targets, &labels, 2)?;
        let direct = self.gradient_impl(&rows, &targets, None, false, Some(&labels))?;
        let mut max_error = 0f64;
        for (total, parts) in direct.iter().zip(&split) {
            for (expected, actual) in self.net.dev.read(total)?.into_iter().zip(self.net.dev.read(parts)?) {
                let error = (f64::from(expected)-f64::from(actual)).abs()/scale;
                let bound = if self.net.dev.half { 2e-4 } else { 3e-6 };
                if !(error <= bound * (1. + f64::from(expected).abs()/scale)) {
                    return Err(format!("accumulated return gradient {actual}, full batch {expected}"));
                }
                max_error = max_error.max(error);
            }
        }
        eprintln!("full vs accumulated return gradients {entries} entries, max absolute error {max_error}");
        let bytes = std::fs::read(path).map_err(err)?;
        teacher.net.save(path)?;
        if std::fs::read(path).map_err(err)? != bytes || teacher.predict(row)?[0].pmf != pred.pmf {
            return Err("student backward mutated bootstrap checkpoint".into());
        }
        Ok((entries, worst))
    }

    /// Verify the serialized spec, all master weights and the live prediction.
    /// The caller supplies the path in its diagnostic receipt directory.
    pub fn audit_format(&self, input: &leaf::LeafCriticInput, path: &Path) -> Res<()> {
        self.check_updates()?;
        self.net.save(path)?;
        let copy = Self::load(path, self.net.dev.precision)?;
        if copy.net.spec != self.net.spec || copy.net.p.len() != self.net.p.len() {
            return Err("leaf format changed the model spec".into());
        }
        for (a,b) in self.net.p.iter().zip(&copy.net.p) {
            if self.net.dev.read(&a.w)? != copy.net.dev.read(&b.w)? {
                return Err("leaf format changed weights".into());
            }
        }
        let row = std::slice::from_ref(input);
        let a = self.predict(row)?.remove(0);
        let b = copy.predict(row)?.remove(0);
        if a.pmf != b.pmf || a.mp != b.mp || a.spread != b.spread {
            return Err("leaf checkpoint changed prediction".into());
        }
        Ok(())
    }

    /// Audit-only model. Perturb its initially zero PMF readout so every
    /// production sublayer receives a derivative, without an optimizer step.
    pub fn audit(
        &mut self,
        input: &leaf::LeafCriticInput,
        target: &leaf::LeafTarget,
    ) -> Res<(usize, f64)> {
        if self.is_v2() {
            audit_delta_kernel(&self.net.dev)?;
            audit_return_kernel(&self.net.dev)?;
            audit_change_kernel(&self.net.dev)?;
        }
        let n = &mut self.net;
        let head = n.p.last_mut().unwrap();
        let mut rng = Rng::new(0x243);
        let init: Vec<_> = (0..head.w.len())
            .map(|_| uniform(&mut rng, 0.015))
            .collect();
        n.dev.stream.memcpy_htod(&init, &mut head.w).map_err(err)?;
        n.refresh()?;
        let mut weights =
            n.p.iter()
                .map(|p| {
                    n.dev
                        .read(&p.w)
                        .map(|w| w.into_iter().map(f64::from).collect::<Vec<_>>())
                })
                .collect::<Res<Vec<_>>>()?;
        let spec = n.spec.clone();
        let half = n.dev.half;
        let scale = f64::from(n.loss_scale());
        let mut rows = vec![input.clone()];
        let mut targets = vec![leaf::LeafTarget {
            reply2: target.reply2,
            spread: target.spread,
            reply: target.reply,
        }];
        if spec.head == Head::LeafV2 {
            // Same physical board and racks at two counterfactual scores. Distinct
            // contexts catch accidental sharing of the first row's pooling query.
            // Opposite overflow bins, a tie and a masked reply exercise the losses.
            for (shift, label) in [(-48., -150), (48., 150)] {
                let mut row = input.clone();
                row.ctx[55] += shift / 400.;
                row.ctx[57] += shift / 100.;
                row.extra[0] += shift / 64.;
                rows.push(row);
                targets.push(leaf::LeafTarget {
                    reply2: (spec.reply_heads() == 2 && label > 0).then_some(([0; 225], 0)),
                    spread: label,
                    reply: None,
                });
            }
        }
        if spec.reply_heads() == 2 {
            let first = target.reply.ok_or("dual audit needs a witnessed reply")?;
            let second = target.reply2.unwrap_or(([0; 225], 0));
            let mut gradients = Vec::new();
            for (name, a, b, pmf_only) in [
                ("pmf", None, None, true), ("value", None, None, false),
                ("first", Some(first), None, false), ("second", None, Some(second), false),
                ("both", Some(first), Some(second), false), ("zero", Some(([0; 225], 0)), None, false)
            ] {
                let t = leaf::LeafTarget { spread: target.spread, reply: a, reply2: b };
                let mut g = Vec::new();
                self.gradients_with_probe(std::slice::from_ref(input), std::slice::from_ref(&t), Some(&mut g), pmf_only)?;
                for x in &mut g { *x /= scale as f32; }
                let (j, &analytic) = g.iter().enumerate().max_by(|a,b| a.1.abs().total_cmp(&b.1.abs())).unwrap();
                let eval = |h| leaf_objective_probe(&spec, &weights, input, &t, self.placement_weight, Some((j,h)), pmf_only).2;
                let numerical = (eval(1e-5) - eval(-1e-5)) / 2e-5;
                let error = (f64::from(analytic) - numerical).abs();
                if !error.is_finite() || error > (if half { 2e-4 } else { 2e-6 }) + 0.035 * numerical.abs() {
                    return Err(format!("shared token {name}[{j}] CUDA {analytic}, FP64 {numerical}"));
                }
                eprintln!("token audit {name} index={j} fd_error={error:e}");
                gradients.push(g);
            }
            let mut delta = 0f32;
            let mut change = [0f64; 3];
            for i in 0..gradients[0].len() {
                let value = gradients[1][i];
                delta = delta.max((gradients[4][i] - gradients[2][i] - gradients[3][i] + value).abs());
                for (d, g) in change.iter_mut().zip([2,3,5]) { *d += f64::from(gradients[g][i] - value).powi(2); }
            }
            if delta > 1e-5 || !change.iter().all(|n| n.is_finite() && *n > 0.) {
                return Err(format!("token superposition error {delta} or missing event {change:?}"));
            }
            eprintln!("token audit dual superposition max={delta:e} first/second/witnessed-zero L2={:?}", change.map(f64::sqrt));
            // First-only complements the neither, second-only, and both rows above.
            rows.push(input.clone());
            targets.push(leaf::LeafTarget { spread: 0, reply: Some(first), reply2: None });
        }
        let tolerance = if half { 0.002 } else { 2e-5 };
        for ((row, target), pred) in rows.iter().zip(&targets).zip(self.predict(&rows)?) {
            let (pmf, spread, _) = leaf_objective(&spec, &weights, row, target, self.placement_weight);
            let mp = pmf[130..].iter().sum::<f64>() + 0.5 * pmf[129];
            if !(pmf
                .iter()
                .zip(pred.pmf)
                .all(|(p, y)| (p - f64::from(y)).abs() <= tolerance)
                && (mp - f64::from(pred.mp)).abs() <= tolerance
                && (spread - f64::from(pred.spread)).abs() <= 64. * tolerance)
            {
                return Err("leaf FP64 forward mismatch".into());
            }
        }
        let mean_loss = |weights: &[Vec<f64>]| {
            rows.iter()
                .zip(&targets)
                .map(|(row, target)| leaf_objective(&spec, weights, row, target, self.placement_weight).2)
                .sum::<f64>()
                / rows.len() as f64
        };
        let grads = self.gradients(&rows, &targets)?;
        // The centered checks below sample coordinates. Also compare every
        // gradient entry to the scalar implementation on this same fixture.
        let flags = (self.net.dev.axial_lanes, self.net.dev.fused_norm, self.net.dev.packed_ops);
        if flags != (false,false,false) {
            let predictions = self.predict(&rows)?;
            (self.net.dev.axial_lanes, self.net.dev.fused_norm, self.net.dev.packed_ops) = (false,false,false);
            let baseline = self.gradients(&rows, &targets);
            let scalar_predictions = self.predict(&rows);
            (self.net.dev.axial_lanes, self.net.dev.fused_norm, self.net.dev.packed_ops) = flags;
            for (p,s) in predictions.iter().zip(scalar_predictions?) {
                if p.mp.to_bits()!=s.mp.to_bits() || p.spread.to_bits()!=s.spread.to_bits()
                    || p.pmf.iter().zip(s.pmf).any(|(x,y)| x.to_bits()!=y.to_bits()) {
                    return Err("optimized leaf prediction differs from scalar bits".into());
                }
            }
            let baseline = baseline?;
            if baseline.len() != grads.len() { return Err("leaf baseline tensor count".into()); }
            let mut max_error=0f64;
            let mut entries=0usize;
            let mut different=0usize;
            for (tensor,(a,b)) in grads.iter().zip(&baseline).enumerate() {
                if a.len() != b.len() { return Err(format!("leaf baseline shape at {tensor}")); }
                let expected = self.net.dev.read(b)?;
                for (j,(x,y)) in self.net.dev.read(a)?.into_iter().zip(expected).enumerate() {
                    let error = (f64::from(x)-f64::from(y)).abs()/scale;
                    max_error=max_error.max(error);
                    different+=usize::from(x.to_bits()!=y.to_bits());
                    entries+=1;
                    let tolerance = if half { 2e-4 } else { 3e-6 };
                    if !(error <= tolerance*(1.+f64::from(y).abs()/scale)) {
                        return Err(format!("leaf scalar parity tensor {tensor}[{j}] error {error:e}"));
                    }
                }
            }
            eprintln!("scalar comparison fp16={half} flags={flags:?} forward=bit_exact entries={entries} differing={different} max_unscaled_error={max_error:e}");
        }
        if grads.len() != weights.len() {
            return Err("leaf parameter/gradient count mismatch".into());
        }
        let mut worst = 0f64;
        for (i, g) in grads.iter().enumerate() {
            if g.len() != weights[i].len() {
                return Err(format!("leaf parameter/gradient shape mismatch at {i}"));
            }
            let g = self.net.dev.read(g)?;
            // The strongest coordinate of the entire auxiliary matrix can lie
            // in just one output. Probe each placement and score column.
            let groups = if spec.reply_heads() == 2 && i == grads.len() - 3 {
                4
            } else { 1 };
            let mut coordinates = (0..groups).map(|offset| {
                (offset..g.len()).step_by(groups).max_by(|&a, &b| g[a].abs().total_cmp(&g[b].abs())).unwrap()
            }).collect::<Vec<_>>();
            if spec.reply_heads() == 2 && i + 1 == grads.len() {
                coordinates.push((leaf::BINS..g.len()).step_by(leaf::OUTPUTS)
                    .max_by(|&a, &b| g[a].abs().total_cmp(&g[b].abs())).unwrap());
            }
            for j in coordinates {
                let gradient = g[j];
                let original = weights[i][j];
                let h = 1e-5;
                weights[i][j] = original + h;
                let plus = mean_loss(&weights);
                weights[i][j] = original - h;
                let minus = mean_loss(&weights);
                weights[i][j] = original;
                let numerical = (plus - minus) / (2. * h);
                let analytic = f64::from(gradient) / scale;
                let error = (numerical - analytic).abs();
                let tolerance = if half {
                    2e-4 + 0.035 * numerical.abs()
                } else {
                    3e-6 + 0.002 * numerical.abs()
                };
                if !(error <= tolerance) {
                    return Err(format!(
                        "leaf tensor {i}[{j}] CUDA {analytic}, FP64 {numerical}"
                    ));
                }
                worst = worst.max(error);
            }
        }
        Ok((grads.len(), worst))
    }
}

#[cfg(test)]
mod searched_loss_tests {
    use super::*;
    #[test]
    #[ignore = "requires CUDA"]
    fn searched_and_return_gradients_match_fp64() {
        let device = Device::new(Precision::F16).unwrap();
        audit_return_kernel(&device).unwrap();
    }
}
