use super::*;
use crab_core::player::{Candidate, View, match_expectation};

pub type BoardCells = [[u32; 3]; 225];

#[derive(Clone)]
pub struct ReplyQuery {
    slots: [u16; 7],
    context: [f32; 59],
    anchor: f32,
    changes: Option<Arc<[[u32; 4]]>>,
}

impl ReplyQuery {
    /// Verify the exact channels consumed by the sparse readout against
    /// independent full-board regeneration on a real legal move.
    pub fn verify_cells(&self, before: &BoardCells, after: &BoardCells) -> Res<()> {
        let mut computed = *before;
        let patches = self.changes.as_ref().ok_or("missing afterboard patches")?;
        for &[square, word, row, col] in patches.iter() {
            let cell = &mut computed[square as usize];
            *cell = [word | (cell[0] & (15 << 9)), row, col];
        }
        // The public trunk sees the parent bingo spans. The sparse readout
        // consumes only the 26 legality bits from each orientation.
        for (square, (a, b)) in computed.iter().zip(after).enumerate() {
            let mask = 0x07ff_fffe;
            if a[0] != b[0] || (a[1] ^ b[1]) & mask != 0 || (a[2] ^ b[2]) & mask != 0 {
                return Err(format!("afterboard readout differs at square {square}"));
            }
        }
        Ok(())
    }
    /// Recompute just the cells affected by the candidate. The growing word
    /// can change a cross set on its far side as well as at the placed tile.
    pub fn on_board(
        head: Head,
        lex: &crab_core::movegen::Kwg,
        before: &crab_core::movegen::Prepared<'_>,
        view: &View,
        candidate: &Candidate,
    ) -> Res<Self> {
        let mut q = Self::new(view, candidate)?;
        if matches!(head, Head::ResponseAfter | Head::ResponseControl) {
            let mut changed = vec![];
            if let Action::Place(slots) = candidate.action {
                let after = crab_core::lanes::child_cells(lex, &view.board, &before.cells, &slots);
                for sq in 0..225 {
                    let [a, b] = [after.cells[0][sq], after.cells[1][sq]];
                    if a == before.cells[0][sq] && b == before.cells[1][sq] {
                        continue;
                    }
                    let w = u32::from(after.board[sq])
                        | (u32::from(a.cross_score) << 13)
                        | (u32::from(b.cross_score) << 21)
                        | (u32::from(a.anchor) << 29)
                        | (u32::from(a.cross) << 30)
                        | (u32::from(b.cross) << 31);
                    changed.push([sq as u32, w, a.mask, b.mask]);
                }
            }
            q.changes = Some(changed.into());
        }
        Ok(q)
    }
    /// A Monte Carlo control sees the two racks in a sampled deal. The public
    /// selector only receives the postulated distribution integrated over deals.
    pub fn sampled_racks(
        &self,
        mover: &crab_core::Rack,
        responder: &crab_core::Rack,
        bingo_counts: [usize; 2],
    ) -> Self {
        let mut q = self.clone();
        for (j, r) in [mover, responder].into_iter().enumerate() {
            for (i, &count) in r.iter().enumerate() {
                q.context[27 * j + i] = f32::from(count) / 2.;
            }
            q.context[57 + j] = -(1. + (bingo_counts[j] as f32).ln_1p());
        }
        q.anchor = 0.5;
        q
    }
    /// A responder knows this keep, unseen pool and scoreboard before the refill.
    pub fn new(view: &View, candidate: &Candidate) -> Res<Self> {
        let action = candidate.action;
        let slots = match action {
            Action::Place(s) => s,
            _ => [0; 7],
        };
        // Check square indices before handing the sparse scatter to CUDA.
        let mut used = [false; 225];
        let count = slots.iter().take_while(|&&v| v != 0).count();
        if matches!(action, Action::Place(_))
            && (count == 0 || slots[count..].iter().any(|&s| s != 0))
        {
            return Err("noncontiguous or empty response placement".into());
        }
        for &slot in &slots[..count] {
            let q = usize::from(slot >> 6);
            if !(1..=225).contains(&q) || used[q - 1] || view.board[q - 1] != 0 || slot & 31 >= 26 {
                return Err("invalid response placement".into());
            }
            used[q - 1] = true;
        }
        let mut context = [0.; 59];
        context[57..].fill(1.);
        let consumed = action.consumed();
        for i in 0..27 {
            context[i] = f32::from(view.rack[i].checked_sub(consumed[i]).ok_or("reply rack")?) / 2.;
            context[27 + i] = f32::from(view.unseen[i]) / 6.;
        }
        let bag = view
            .unseen
            .iter()
            .map(|&v| usize::from(v))
            .sum::<usize>()
            .checked_sub(view.opponent_rack_size)
            .ok_or("reply inventory")?;
        let placed = slots.iter().filter(|&&s| s != 0).count();
        let remaining = bag.saturating_sub(placed);
        let margin = view.scores[0] - view.scores[1];
        context[54] = (margin + candidate.score) as f32 / 100.;
        context[55] = remaining as f32 / 86.;
        context[56] = (candidate.prior - candidate.score as f32) / 32.;
        let anchor = match_expectation::value(
            f64::from(margin) + f64::from(candidate.prior),
            remaining,
            1,
            false,
        ) as f32;
        Ok(Self {
            slots,
            context,
            anchor,
            changes: None,
        })
    }
}

pub struct ReplyField<'a> {
    pub board: usize,
    pub queries: &'a [ReplyQuery],
}

pub struct ResponseBank<'a> {
    device: &'a Device,
    cells: Buffer<u32>,
    z: Buf,
    boards: usize,
    after: bool,
    control: bool,
}

impl Net {
    fn encode_responses(&self, boards: &[BoardCells], training: bool) -> Res<(ResponseBank<'_>, Trunk, Buf)> {
        if !matches!(
            self.spec.head,
            Head::Response | Head::ResponseAfter | Head::ResponseControl
        ) || !(1..=512).contains(&boards.len())
        {
            return Err("invalid response board count or checkpoint".into());
        }
        let d = &self.dev;
        let cells = d.packed_cells.upload(boards.as_flattened().as_flattened())?;
        let ctx = d.zeros(boards.len() * 64)?;
        let trunk = self.forward_trunk(&cells, &ctx, boards.len(), None, training)?;
        let z = self.logits(&trunk)?;
        Ok((
            ResponseBank {
                device: d,
                cells,
                z,
                boards: boards.len(),
                control: self.spec.head == Head::ResponseControl,
                after: matches!(self.spec.head, Head::ResponseAfter | Head::ResponseControl),
            },
            trunk, ctx,
        ))
    }

    /// Encode once per distinct board and retain the map on the CUDA device.
    pub fn response_bank(&self, boards: &[BoardCells]) -> Res<ResponseBank<'_>> {
        Ok(self.encode_responses(boards, false)?.0)
    }

    pub fn response_fields(
        &mut self,
        boards: &[BoardCells],
        fields: &[ReplyField],
        training: Option<(&[f32], f32)>,
    ) -> Res<Vec<f32>> {
        let (bank, trunk, ctx) = self.encode_responses(boards, training.is_some())?;
        let (pred, dz) = bank.batch(fields, training.map(|(y, _)| (y, self.derivative_scale())))?;
        if let (Some(dz), Some((_, lr))) = (dz, training) {
            let (grads, _) = self.backward(trunk, &dz, &ctx)?;
            self.update(&grads, lr)?;
        }
        Ok(pred)
    }
}

impl ResponseBank<'_> {
    pub fn predict(&self, fields: &[ReplyField]) -> Res<Vec<f32>> {
        Ok(self.batch(fields, None)?.0)
    }
    fn batch(
        &self,
        fields: &[ReplyField],
        training: Option<(&[f32], f32)>,
    ) -> Res<(Vec<f32>, Option<Buf>)> {
        if fields.is_empty() {
            return Err("empty response batch".into());
        }
        let (d, cells, z) = (self.device, &self.cells, &self.z);
        let mut changed: Vec<[u32; 4]> = vec![];
        let mut ends = vec![0i32];
        let mut indices = vec![];
        let mut slots = vec![];
        let mut queries = vec![];
        let mut anchors = vec![];
        let mut offsets = vec![0i32];
        for field in fields {
            if field.board >= self.boards || field.queries.is_empty() {
                return Err("empty field or missing response board".into());
            }
            for q in field.queries {
                if self.after != q.changes.is_some() || (!self.control && q.context[57] < 0.) {
                    return Err("response board feature mismatch".into());
                }
                if let Some(diff) = &q.changes {
                    changed.extend_from_slice(diff);
                    ends.push(i32::try_from(changed.len()).map_err(err)?);
                }
                indices.push(field.board as i32);
                slots.extend_from_slice(&q.slots);
                queries.extend_from_slice(&q.context);
                anchors.push(q.anchor);
            }
            offsets.push(i32::try_from(indices.len()).map_err(err)?);
        }
        let n = anchors.len();
        if n > (i32::MAX as usize) / 256 {
            return Err("response batch too large".into());
        }
        let ids = d.indices.upload(&indices)?;
        let moves = d.packed_slots.upload(&slots)?;
        let private = d.scratch.upload(&queries)?;
        // A zero count is valid for an all-exchange field.
        if changed.is_empty() {
            changed.push([0; 4]);
        }
        let patches = d.packed_cells.upload(changed.as_flattened())?;
        let ends = d.indices.upload(&ends)?;
        let use_after = i32::from(self.after);
        let mut heads = d.alloc(n * 4)?;
        let cfg = LaunchConfig {
            grid_dim: ((n * 4) as u32, 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        launch!(
            d,
            "response_pool",
            cfg,
            z,
            cells,
            &ids,
            &moves,
            &private,
            &use_after,
            &ends,
            &patches,
            &mut heads,
            &0u64,
            &0u64
        );
        if let Some((labels, scale)) = training {
            if labels.len() != n || labels.iter().any(|p| !(0.0..=1.0).contains(p)) {
                return Err("invalid response targets or learning rate".into());
            }
            let residual: Vec<_> = labels
                .iter()
                .zip(anchors)
                .map(|(y, a)| 20. * (y - a))
                .collect();
            let target = d.scratch.upload(&residual)?;
            let off = d.indices.upload(&offsets)?;
            let mut up = d.alloc(n)?;
            let mut dz = d.zeros(z.len())?;
            launch!(
                d,
                "response_loss",
                threads(fields.len()),
                &(fields.len() as i32),
                &scale,
                &off,
                &heads,
                &target,
                &mut up
            );
            launch!(
                d,
                "response_pool",
                cfg,
                z,
                cells,
                &ids,
                &moves,
                &private,
                &use_after,
                &ends,
                &patches,
                &mut heads,
                &up,
                &mut dz
            );
            Ok((vec![], Some(dz)))
        } else {
            let heads = d.read(&heads)?;
            if !heads.iter().all(|v| v.is_finite()) {
                return Err("nonfinite reply scores".into());
            }
            Ok((
                anchors
                    .into_iter()
                    .zip(heads.chunks_exact(4))
                    .map(|(a, h)| a + 0.05 * h.iter().sum::<f32>())
                    .collect(),
                None,
            ))
        }
    }
}

/// Check the four attention heads and the within-field loss together against
/// central differences of an independent FP64 scalar program. Rows zero and
/// one share their board and have different actions and keep vectors.
pub fn audit() -> Res<[(f64, f64); 2]> {
    Ok([audit_features(false)?, audit_features(true)?])
}
fn audit_features(after: bool) -> Res<(f64, f64)> {
    let dev = Device::new(Precision::F16)?;
    let mut rng = Rng::new(897123);
    let mut random = || (rng.next() >> 40) as f32 / 8_388_608. - 1.;
    let values: Vec<f32> = (0..2 * 225 * 256).map(|_| random() * 0.1).collect();
    let cells: Vec<u32> = (0..450)
        .flat_map(|s| {
            [
                ((s % 5) << 13)
                    | ((s % 7) << 21)
                    | ((s % 2) << 29)
                    | ((s % 3) << 9)
                    | (((s / 3) % 3) << 11)
                    | u32::from(s % 7 == 0),
                if s % 2 == 0 { 0x5a5a5a } else { 0x7fffffe },
                if s % 3 == 0 { 0x312b54 } else { 0x76fff6 },
            ]
        })
        .collect();
    let board = [0i32, 0, 1, 1];
    let moves: [[u16; 7]; 4] = [
        [128 + 32 + 25, 192, 0, 0, 0, 0, 0],
        [0; 7],
        [256 + 16, 0, 0, 0, 0, 0, 0],
        [0; 7],
    ];
    let context: Vec<f32> = (0..4 * 59).map(|_| random()).collect();
    let targets = [0.4f32, -1.7, 0.09, 0.16];
    let patches: [[u32; 4]; 3] = [
        [3, (1 << 29) | (7 << 13), 0x7ffe, 0x1e],
        [13, (1 << 29) | (4 << 21), 0x13e, 0x74],
        [12, 0, 0x77a, 0x408],
    ];
    let ends = [0i32, 2, 2, 3, 3];
    let features = |row: usize, h: usize, s: usize| {
        let base = (225 * board[row] as usize + s) * 3;
        let mut w = cells[base];
        let mut mask = cells[base + 1 + h % 2];
        if after {
            for patch in &patches[ends[row] as usize..ends[row + 1] as usize] {
                if patch[0] as usize == s {
                    w = (w & (15 << 9)) | patch[1];
                    mask = patch[2 + h % 2];
                }
            }
        }
        let mask = mask & 0x07ff_fffe;
        let placed = moves[row]
            .iter()
            .copied()
            .find(|slot| usize::from(slot >> 6) == s + 1);
        let ctx = &context[row * 59..];
        let from = if h < 2 { 0 } else { 27 };
        let weight = if after && placed.is_none() {
            if w & (1 << 29) != 0 {
                1. + f64::from(((w >> (13 + 8 * (h % 2))) & 255) * (1 + ((w >> 11) & 3))) / 10.
            } else {
                0.25
            }
        } else {
            1.
        };
        std::array::from_fn::<_, 32, _>(|i| match i {
            0..26 => {
                let bonus = f64::from(crab_core::referee::VALUES[i])
                    * f64::from((1 + ((w >> 9) & 3)) * (1 + ((w >> 11) & 3)) - 1)
                    / 10.;
                if let Some(slot) = placed {
                    if usize::from(slot & 31) != i {
                        0.
                    } else if slot & 32 != 0 {
                        1.
                    } else {
                        1. + bonus
                    }
                } else if w & 127 == 0 && mask & (2 << i) != 0 {
                    weight * f64::from(ctx[from + i]) * (1. + bonus)
                } else {
                    0.
                }
            }
            26 => {
                if let Some(slot) = placed {
                    f64::from(slot & 32 != 0)
                } else if w & 127 == 0 && mask != 0 {
                    weight * f64::from(ctx[from + 26])
                } else {
                    0.
                }
            }
            27 => f64::from(placed.is_some()),
            28..31 => f64::from(ctx[54 + i - 28]),
            _ => f64::from(ctx[57 + usize::from(h >= 2)]),
        })
    };
    let scalar = |z: &[f64]| {
        let mut heads = vec![];
        for (row, &b) in board.iter().enumerate() {
            for h in 0..4 {
                let mut mass = 0.;
                let mut sum = 0.;
                for s in 0..225 {
                    let i = ((225 * b as usize + s) * 4 + h) * 64;
                    let f = features(row, h, s);
                    let project = |offset: usize| {
                        f.iter()
                            .zip(&z[i + offset..])
                            .map(|(a, b)| a * b)
                            .sum::<f64>()
                    };
                    let att = (project(0) + if h < 2 && f[27] > 0. { 4. } else { 0. }).exp();
                    mass += att;
                    sum += att * project(32);
                }
                heads.push(sum / mass);
            }
        }
        let errors: Vec<_> = heads
            .chunks_exact(4)
            .zip(targets)
            .map(|(p, t)| p.iter().sum::<f64>() - f64::from(t))
            .collect();
        let loss = errors
            .chunks_exact(2)
            .map(|p| (p[0] - p[1]).powi(2) / 16.)
            .sum::<f64>();
        (heads, loss)
    };
    let z = dev.stream.clone_htod(&values).map_err(err)?;
    let c = dev.stream.clone_htod(&cells).map_err(err)?;
    let ids = dev.stream.clone_htod(&board).map_err(err)?;
    let slots = dev.stream.clone_htod(moves.as_flattened()).map_err(err)?;
    let q = dev.stream.clone_htod(&context).map_err(err)?;
    let t = dev.stream.clone_htod(&targets).map_err(err)?;
    let off = dev.stream.clone_htod(&[0i32, 2, 4]).map_err(err)?;
    let cfg = LaunchConfig {
        grid_dim: (16, 1, 1),
        block_dim: (256, 1, 1),
        shared_mem_bytes: 0,
    };
    let ends = dev.stream.clone_htod(&ends).map_err(err)?;
    let patches = dev.stream.clone_htod(patches.as_flattened()).map_err(err)?;
    let use_after = i32::from(after);
    let mut pooled = dev.alloc(16)?;
    let mut up = dev.alloc(4)?;
    let mut dz = dev.zeros(z.len())?;
    launch!(
        &dev,
        "response_pool",
        cfg,
        &z,
        &c,
        &ids,
        &slots,
        &q,
        &use_after,
        &ends,
        &patches,
        &mut pooled,
        &0u64,
        &0u64
    );
    launch!(
        &dev,
        "response_loss",
        threads(2),
        &2i32,
        &1f32,
        &off,
        &pooled,
        &t,
        &mut up
    );
    launch!(
        &dev,
        "response_pool",
        cfg,
        &z,
        &c,
        &ids,
        &slots,
        &q,
        &use_after,
        &ends,
        &patches,
        &mut pooled,
        &up,
        &mut dz
    );
    let z64: Vec<_> = values.into_iter().map(f64::from).collect();
    let pred = dev.read(&pooled)?;
    let forward = scalar(&z64)
        .0
        .iter()
        .zip(pred)
        .map(|(a, b)| (a - f64::from(b)).abs())
        .fold(0., f64::max);
    let grad = dev.read(&dz)?;
    let mut max_err = 0f64;
    for block in 0..8 {
        let dir: Vec<_> = (0..grad.len())
            .map(|i| {
                if i / 32 % 8 != block {
                    0.
                } else {
                    f64::from(random().signum())
                }
            })
            .collect();
        let evaluate = |eps: f64| {
            scalar(
                &z64.iter()
                    .zip(&dir)
                    .map(|(x, d)| x + d * eps)
                    .collect::<Vec<_>>(),
            )
            .1
        };
        let numerical = (evaluate(1e-5) - evaluate(-1e-5)) / 2e-5;
        let analytic = grad
            .iter()
            .zip(dir)
            .map(|(&g, d)| f64::from(g) * d)
            .sum::<f64>();
        max_err = max_err.max((numerical - analytic).abs());
    }
    if !(forward < 2e-6 && max_err < 5e-6) {
        return Err(format!(
            "response FP64 check forward {forward}, derivative {max_err}"
        ));
    }
    Ok((forward, max_err))
}

/// Check the 256-channel projection and its path back through the public trunk.
/// Hold the audited response-loss adjoint fixed and differentiate its FP64
/// inner product with the FP64 trunk. The chain rule gives the loss derivative.
pub fn audit_trunk(
    board: &BoardCells,
    queries: &[ReplyQuery],
    precision: Precision,
    checkpoint: Option<&Path>,
) -> Res<(usize, f64, f64, usize, f64)> {
    if queries.len() < 2 {
        return Err("trunk witness needs sibling actions".into());
    }
    let net = if let Some(path) = checkpoint {
        Net::load(path, precision)?
    } else {
        let spec = Spec::parse("w32e4;public;c3,m,a,m,a,m,g,m,a,m;response-control")?;
        let mut net = Net::new(&spec, 81728, precision)?;
        // The initialized projection is zero, which would block all trunk gradients.
        let mut rng = Rng::new(9239);
        let last = net.p.last_mut().unwrap();
        let weights: Vec<_> = (0..last.w.len())
            .map(|_| ((rng.next() >> 40) as f32 / 8388608. - 1.) * 0.03)
            .collect();
        net.dev
            .stream
            .memcpy_htod(&weights, &mut last.w)
            .map_err(err)?;
        net.refresh()?;
        net
    };
    let spec = net.spec().clone();
    if spec.head != Head::ResponseControl
        || spec.subs.iter().filter(|s| matches!(s, Sub::Pool)).count() != 1
    {
        return Err(
            "the response trunk audit requires one public max pool and the control head".into(),
        );
    }
    let (bank, trunk, ctx) = net.encode_responses(std::slice::from_ref(board), true)?;
    let raw = net.dev.read(&bank.z)?;
    let scale = net.derivative_scale();
    let targets: Vec<_> = (0..queries.len())
        .map(|i| if i % 2 == 0 { 0.35 } else { 0.65 })
        .collect();
    let (_, dz) = bank.batch(&[ReplyField { board: 0, queries }], Some((&targets, scale)))?;
    let dz = dz.ok_or("missing response derivative")?;
    let adjoint: Vec<_> = net
        .dev
        .read(&dz)?
        .into_iter()
        .map(|v| f64::from(v) / f64::from(scale))
        .collect();
    let pool_arg = trunk
        .layers
        .iter()
        .find_map(|layer| match &layer.tape {
            Tape::Pool { arg, .. } => Some(net.dev.stream.clone_dtoh(&**arg).map_err(err)),
            _ => None,
        })
        .ok_or("missing spatial max pool")??;
    net.dev.stream.synchronize().map_err(err)?;
    let (grads, _) = net.backward(trunk, &dz, &ctx)?;
    let mut params: Vec<Vec<f64>> = net
        .p
        .iter()
        .map(|p| {
            net.dev
                .read(&p.w)
                .map(|v| v.into_iter().map(f64::from).collect())
        })
        .collect::<Res<_>>()?;
    let q = Query {
        cells: *board,
        context: [0.; 64],
    };
    let expected = super::reference::logits(&spec, &params, &q, None);
    let mut gaps = vec![];
    super::reference::logits_with_pool(&spec, &params, &q, None, Some(&pool_arg), &mut gaps);
    let switched = gaps.iter().filter(|&&g| g > 0.).count();
    let max_gap = gaps.into_iter().fold(0., f64::max);
    let forward = raw
        .iter()
        .zip(expected)
        .map(|(&x, y)| (f64::from(x) - y).abs())
        .fold(0., f64::max);
    let tolerance = if precision == Precision::F16 {
        0.04
    } else {
        0.001
    };
    if forward > tolerance {
        return Err(format!("public trunk forward error {forward}"));
    }
    let objective = |w: &[Vec<f64>]| {
        super::reference::logits_with_pool(&spec, w, &q, None, Some(&pool_arg), &mut vec![])
            .iter()
            .zip(&adjoint)
            .map(|(z, g)| z * g)
            .sum::<f64>()
    };
    let mut worst = 0f64;
    for (i, g) in grads.iter().enumerate() {
        let grad = net.dev.read(g)?;
        let (j, analytic) = grad
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.abs().total_cmp(&b.1.abs()))
            .unwrap();
        let analytic = f64::from(*analytic) / f64::from(scale);
        if analytic.abs() < 1e-9 {
            return Err(format!("inactive response parameter tensor {i}"));
        }
        let original = params[i][j];
        let eps = 1e-5;
        params[i][j] = original + eps;
        let plus = objective(&params);
        params[i][j] = original - eps;
        let minus = objective(&params);
        params[i][j] = original;
        let numerical = (plus - minus) / (2. * eps);
        let relative = (analytic - numerical).abs() / (numerical.abs() + 1e-8);
        if !(relative <= tolerance) {
            return Err(format!(
                "response tensor {i}/{j}: analytic {analytic}, FP64 {numerical}, relative {relative}; {switched} changed max-pool channels, max gap {max_gap}"
            ));
        }
        worst = worst.max(relative);
    }
    Ok((grads.len(), forward, worst, switched, max_gap))
}
/// Precompiled dot products for a fixed legal action field on one encoded board.
pub struct ControlMatrix<'a> {
    device: &'a Device,
    coefficients: Buf,
    arms: usize,
}

pub struct SampledRacks {
    tiles: [crab_core::Rack; 2],
    bias: [f32; 2],
}
impl SampledRacks {
    pub fn new(mover: crab_core::Rack, opponent: crab_core::Rack, counts: [usize; 2]) -> Self {
        Self {
            tiles: [mover, opponent],
            bias: counts.map(|c| -(1. + (c as f32).ln_1p())),
        }
    }
}

impl<'a> ResponseBank<'a> {
    pub fn control_matrix(&self, public: &[&ReplyQuery]) -> Res<ControlMatrix<'a>> {
        if !self.control || self.boards != 1 || !(1..=64).contains(&public.len()) {
            return Err("control matrix needs one board and 1-64 public candidates".into());
        }
        let d = self.device;
        let mut slots = vec![];
        let mut context = vec![];
        let mut patches = Vec::<[u32; 4]>::new();
        let mut ends = vec![0i32];
        for q in public {
            if q.context[57] != 1. {
                return Err("control matrix needs public action queries".into());
            }
            slots.extend_from_slice(&q.slots);
            context.extend_from_slice(&q.context);
            patches.extend_from_slice(q.changes.as_ref().ok_or("missing control patches")?);
            ends.push(i32::try_from(patches.len()).map_err(err)?);
        }
        if patches.is_empty() {
            patches.push([0; 4]);
        }
        let moves = d.packed_slots.upload(&slots)?;
        let contexts = d.scratch.upload(&context)?;
        let ends = d.indices.upload(&ends)?;
        let patches = d.packed_cells.upload(patches.as_flattened())?;
        let arms = public.len();
        let mut coefficients = d.att(arms * 4 * 32 * 512)?;
        launch!(
            d,
            "response_coefficients",
            LaunchConfig {
                grid_dim: ((arms * 4) as u32, 1, 1),
                block_dim: (256, 1, 1),
                shared_mem_bytes: 0
            },
            &self.z,
            &self.cells,
            &moves,
            &contexts,
            &ends,
            &patches,
            &mut coefficients
        );
        Ok(ControlMatrix {
            device: d,
            arms,
            coefficients,
        })
    }

    pub fn audit_control_matrix(
        &self,
        public: &[ReplyQuery],
        physical: &[ReplyQuery],
    ) -> Res<(usize, f64)> {
        if public.is_empty()
            || physical.is_empty()
            || physical.len() % public.len() != 0
            || physical.iter().any(|q| q.context[57] >= 0.)
        {
            return Err("invalid matrix audit fields".into());
        }
        let groups: Vec<_> = physical
            .chunks_exact(public.len())
            .map(|q| ReplyField {
                board: 0,
                queries: q,
            })
            .collect();
        let ordinary = self.predict(&groups)?;
        let matrix = self.control_matrix(&public.iter().collect::<Vec<_>>())?;
        let sample: Vec<_> = physical
            .iter()
            .map(|q| SampledRacks {
                tiles: std::array::from_fn(|r| {
                    std::array::from_fn(|t| (2. * q.context[27 * r + t]) as u8)
                }),
                bias: [q.context[57], q.context[58]],
            })
            .collect();
        let compact = matrix.predict(&sample)?;
        let max = ordinary
            .iter()
            .zip(compact)
            .map(|(&x, y)| f64::from((x - y).abs()))
            .fold(0., f64::max);
        if max > 0.001 {
            return Err(format!("control matrix score changed by {max}"));
        }
        Ok((ordinary.len(), max))
    }
}
impl ControlMatrix<'_> {
    /// World-major samples. Return raw scores in the same order as the ordinary four-head scorer.
    pub fn predict(&self, samples: &[SampledRacks]) -> Res<Vec<f32>> {
        let d = self.device;
        let arms = self.arms;
        let worlds = samples.len() / arms;
        if !(1..=512).contains(&worlds) || samples.len() != worlds * arms {
            return Err("invalid sampled rack dimensions".into());
        }
        let racks: Vec<_> = samples.iter().map(|s| s.tiles).collect();
        let bias: Vec<_> = samples.iter().map(|s| s.bias).collect();
        let racks = d.bytes.upload(racks.as_flattened().as_flattened())?;
        let bias = d.scratch.upload(bias.as_flattened())?;
        let n = arms * 4 * worlds * 32;
        let mut x = d.att(n)?;
        launch!(
            d,
            "response_vectors",
            threads(n),
            &(arms as i32),
            &(worlds as i32),
            &racks,
            &bias,
            &mut x
        );
        let products = d.bmm(
            false,
            false,
            512,
            worlds,
            32,
            &self.coefficients,
            512,
            &x,
            32,
            512,
            arms * 4,
        )?;
        let mut scores = d.alloc(samples.len())?;
        launch!(
            d,
            "response_matrix_pool",
            LaunchConfig {
                grid_dim: (samples.len() as u32, 1, 1),
                block_dim: (128, 1, 1),
                shared_mem_bytes: 0
            },
            &(arms as i32),
            &(worlds as i32),
            &products,
            &mut scores
        );
        let out = d.read(&scores)?;
        if out.iter().any(|s| !s.is_finite()) {
            return Err("nonfinite control matrix prediction".into());
        }
        Ok(out)
    }
}
