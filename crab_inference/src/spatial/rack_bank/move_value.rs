//! One shared board encoding per decision, followed by one query per legal move.
use super::*;
use crab_core::player::{Candidate, View, match_expectation::coefficients};

#[derive(Clone)]
pub struct MoveQuery {
    inputs: [f32; 128],
    slots: [u16; 7],
    mask: u32,
}

impl MoveQuery {
    pub fn new(v: &View, candidate: &Candidate) -> Res<Self> {
        let action = candidate.action;
        let slots = if let Action::Place(s) = action {
            s
        } else {
            [0; 7]
        };
        let used = slots.iter().take_while(|&&s| s != 0).count();
        if slots[used..].iter().any(|&s| s != 0) {
            return Err("invalid placement padding".into());
        }
        for &s in &slots[..used] {
            let q = usize::from(s >> 6);
            if !(1..=225).contains(&q) || s & 31 >= 26 || v.board[q - 1] != 0 {
                return Err("invalid proposal square or letter".into());
            }
        }
        let used = action.consumed();
        let mut x = [0.; 128];
        let mut kept = v.rack;
        for i in 0..27 {
            kept[i] = kept[i]
                .checked_sub(used[i])
                .ok_or("invalid candidate leave")?;
            x[i] = f32::from(kept[i]) / 4.;
            x[27 + i] = f32::from(v.unseen[i]) / 12.;
            x[54 + i] = f32::from(v.rack[i]) / 4.;
        }
        let bag = v.unseen.iter().map(|&n| usize::from(n)).sum::<usize>() - v.opponent_rack_size;
        let margin = (v.scores[0] - v.scores[1]) as f32;
        x[81] = bag as f32 / 86.;
        x[82] = margin / 100.;
        x[83] = candidate.score as f32 / 50.;
        x[84] = (candidate.prior - candidate.score as f32) / 20.;
        x[85] = f32::from(matches!(action, Action::Exchange(_)));
        x[86] = f32::from(matches!(action, Action::Pass));
        x[87] = f32::from(v.scoreless) / 6.;
        x[88] = v.opponent_rack_size as f32 / 7.;
        x[89] = 1.;
        let [bias, slope] = coefficients(bag, 1);
        x[111] = (bias + slope * f64::from(margin + candidate.prior) / 50.) as f32;
        Ok(Self {
            inputs: x,
            slots,
            mask: rack_mask(&kept),
        })
    }
    /// Cutoff query after the root action, before a responder chooses. The
    /// static reply is a deterministic feature of that responder's public view.
    pub fn cutoff(&self, root_keep: &crab_core::Rack, root_klv: f32, remaining: usize) -> Self {
        let mut state = self.clone();
        let x = &mut state.inputs;
        for (i, &count) in root_keep.iter().enumerate() {
            x[90 + i] = f32::from(count) / 4.;
        }
        x[117] = root_klv / 50.;
        x[118] = 1.;
        let [bias, slope] = coefficients(remaining, 1);
        let scale = 1. / slope;
        x[119] = 2. * x[82] + x[83] + 0.4 * x[84] - x[117] + (bias * scale) as f32;
        x[120] = ((scale - 0.15).exp_m1().ln()) as f32;
        state
    }
    pub fn anchor(&self) -> f32 {
        self.inputs[111]
    }
}

pub struct MoveValue(RackCritic);
impl MoveValue {
    pub fn new(spec: &str, precision: Precision) -> Res<Self> {
        Ok(Self(RackCritic::with_move_embeddings(
            spec, precision, true,
        )?))
    }
    pub fn parameters(&self) -> usize {
        self.0
            .net
            .p
            .iter()
            .chain(&self.0.head)
            .map(|p| p.w.len())
            .sum()
    }
    pub fn save(&self, path: &Path) -> Res<()> {
        self.0.save_as(path, false, b"CRABMV01")
    }
    pub fn load(path: &Path, precision: Precision) -> Res<Self> {
        Ok(Self(RackCritic::load_as(path, precision, b"CRABMV01")?.0))
    }
    pub fn synchronize(&self) -> Res<()> {
        self.0.synchronize()
    }

    /// Rows for one board must be contiguous. Training takes two siblings per board.
    pub fn batch(
        &mut self,
        cells: &[[[u32; 3]; 225]],
        moves: &[&MoveQuery],
        update: Option<(&[[f32; 2]], f32)>,
    ) -> Res<Vec<[f32; 2]>> {
        if let Some((labels, lr)) = update {
            if moves.len() != 2 * cells.len()
                || labels.len() != moves.len()
                || !(lr > 0. && lr.is_finite())
                || labels
                    .iter()
                    .any(|y| !y[0].is_finite() || !(0. ..=1.).contains(&y[1]))
            {
                return Err("invalid paired update".into());
            }
        }
        let inputs = moves.iter().map(|q| q.inputs).collect::<Vec<_>>();
        let masks = moves.iter().map(|q| q.mask).collect::<Vec<_>>();
        let slots = moves.iter().map(|q| q.slots).collect::<Vec<_>>();
        let model = &mut self.0;
        let (t, ctx, y) =
            model.forward_slots(cells, &inputs, &masks, Some(&slots), update.is_some())?;
        let d = &model.net.dev;
        if let Some((labels, lr)) = update {
            let n = moves.len();
            let target = d.scratch.upload(labels.as_flattened())?;
            let mut dy = d.alloc(2 * n)?;
            launch!(
                d,
                "move_distill",
                threads(n),
                &(n as i32),
                &model.net.derivative_scale(),
                &y.inputs,
                &target,
                &y.pred,
                &mut dy
            );
            model.update_from_readout(t, ctx, y, dy, cells.len(), n, lr)?;
            Ok(vec![])
        } else {
            let z = d.read(&y.pred)?;
            Ok(moves
                .iter()
                .zip(z.chunks_exact(2))
                .map(|(q, h)| [h[0] + q.anchor(), h[1] + q.anchor()])
                .collect())
        }
    }
}

/// Reuse one public board's axial tokens and attention keys/values across racks and
/// candidate fields. A query carries only the information of the player on turn.
pub struct MoveBoard<'a>(BoardKeys<'a>);
pub struct ReplyBoard<'a>(BoardKeys<'a>);
struct BoardKeys<'a> {
    model: &'a RackCritic,
    cells: Buffer<u32>,
    tokens: Buf,
    k: Arc<Buf>,
    v: Arc<Buf>,
}

impl MoveValue {
    pub fn board<'a>(&'a self, cells: &[[u32; 3]; 225]) -> Res<MoveBoard<'a>> {
        Ok(MoveBoard(BoardKeys::new(&self.0, cells)?))
    }
    /// Encode the distinct finalist boards together. A board handle can serve
    /// any number of racks until the search drops the handle.
    pub fn boards<'a>(&'a self, boards: &[[[u32; 3]; 225]]) -> Res<Vec<MoveBoard<'a>>> {
        let model = &self.0;
        let d = &model.net.dev;
        let mut out = Vec::with_capacity(boards.len());
        // A live root has at most 32 union candidates. Keep larger callers'
        // transient trunk storage bounded independently of their field size.
        for rows in boards.chunks(32) {
            if rows.len() == 1 {
                out.push(self.board(&rows[0])?);
                continue;
            }
            let n = rows.len();
            let cells = d.packed_cells.upload(rows.as_flattened().as_flattened())?;
            let context = d.zeros(n * 64)?;
            let trunk = model.net.forward_trunk(&cells, &context, n, None, false)?;
            let (keys, values) = model.project_board(n, &trunk.normed)?;
            for i in 0..n {
                // Compact each handle so dropping one finalist releases its
                // portion independently. All four copies stay on the GPU.
                let select = |x: &Raw| -> Res<Buf> {
                    let width = x.len() / n;
                    let mut dst = d.alloc(width)?;
                    d.stream
                        .memcpy_dtod(&x.slice(i * width..(i + 1) * width), &mut *dst)
                        .map_err(err)?;
                    Ok(dst)
                };
                let mut packed = d.packed_cells.take(675)?;
                d.stream
                    .memcpy_dtod(&cells.slice(i * 675..(i + 1) * 675), &mut *packed)
                    .map_err(err)?;
                out.push(MoveBoard(BoardKeys {
                    model,
                    cells: packed,
                    tokens: select(&trunk.normed)?,
                    k: Arc::new(select(&keys)?),
                    v: Arc::new(select(&values)?),
                }));
            }
        }
        Ok(out)
    }
}
impl<'a> BoardKeys<'a> {
    fn new(model: &'a RackCritic, cells: &[[u32; 3]; 225]) -> Res<Self> {
        let d = &model.net.dev;
        let cells = d.packed_cells.upload(cells.as_flattened())?;
        let context = d.zeros(64)?;
        let tokens = model
            .net
            .forward_trunk(&cells, &context, 1, None, false)?
            .normed;
        let (k, v) = model.project_board(1, &tokens)?;
        Ok(Self {
            model,
            cells,
            tokens,
            k,
            v,
        })
    }
}

const FIELD_CHUNK: usize = 512;

pub(super) struct FieldTransfers {
    upload: Arc<CudaStream>,
    results: [workspace::Pinned<f32>; 2],
}

impl FieldTransfers {
    fn new(device: &Device, channels: usize) -> Res<Self> {
        let upload = device.stream.fork().map_err(err)?;
        let slot = || workspace::Pinned::new(&device.stream, FIELD_CHUNK * channels, 0);
        Ok(Self {
            upload,
            results: [slot()?, slot()?],
        })
    }
}

impl BoardKeys<'_> {
    fn raw(&self, moves: &[MoveQuery]) -> Res<Vec<f32>> {
        if moves.is_empty() {
            return Ok(Vec::new());
        }
        let model = self.model;
        let d = &model.net.dev;
        let channels = model.head[4].w.len() / (2 * model.net.spec.width);
        let mut transfers = model.transfers.borrow_mut();
        if transfers.is_none() {
            *transfers = Some(FieldTransfers::new(d, channels)?);
        }
        let ring = transfers.as_mut().unwrap();
        let mut out = vec![0.; moves.len() * channels];
        let mut pending = [None, None];
        // Retaining the preceding inputs lets the other slot upload while the
        // compute stream still reads them. The third chunk reuses the first slot.
        let mut previous = None;
        let drain =
            |host: &workspace::Pinned<f32>, offset: Option<usize>, out: &mut [f32]| -> Res<()> {
                if let Some(start) = offset {
                    let values = host.read()?;
                    out[start..start + values.len()].copy_from_slice(values);
                }
                Ok(())
            };
        for (i, batch) in moves.chunks(FIELD_CHUNK).enumerate() {
            d.begin_batch();
            let count = batch.len();
            let inputs = d.scratch.pack(&ring.upload, count * 128, |dst| {
                for (row, q) in dst.chunks_exact_mut(128).zip(batch) {
                    row.copy_from_slice(&q.inputs);
                }
            })?;
            let masks = d.packed_cells.pack(&ring.upload, count, |dst| {
                for (mask, q) in dst.iter_mut().zip(batch) {
                    *mask = q.mask;
                }
            })?;
            let slots = d.packed_slots.pack(&ring.upload, count * 7, |dst| {
                for (row, q) in dst.chunks_exact_mut(7).zip(batch) {
                    row.copy_from_slice(&q.slots);
                }
            })?;
            let y = model.attend(
                1,
                count,
                &self.tokens,
                &self.cells,
                inputs,
                &masks,
                Some(slots),
                self.k.clone(),
                self.v.clone(),
            )?;
            let slot = i % 2;
            let host = &mut ring.results[slot];
            drain(host, pending[slot], &mut out)?;
            host.download(&d.stream, &y.pred)?;
            pending[slot] = Some(i * FIELD_CHUNK * channels);
            previous.replace((y.inputs, masks, y.slots));
        }
        for (host, offset) in ring.results.iter().zip(pending) {
            drain(host, offset, &mut out)?;
        }
        if out.iter().any(|v| !v.is_finite()) {
            return Err("nonfinite move value".into());
        }
        Ok(out)
    }
}

impl MoveBoard<'_> {
    pub fn logits(&self, moves: &[MoveQuery]) -> Res<Vec<[f32; 2]>> {
        Ok(moves
            .iter()
            .zip(self.0.raw(moves)?.chunks_exact(2))
            .map(|(q, h)| [h[0] + q.anchor(), h[1] + q.anchor()])
            .collect())
    }
}

fn reply_outputs(x: &[f32; 128], h: &[f32]) -> [f32; 4] {
    let prior = 50. * x[83] + 20. * x[84];
    [
        prior / 5. + h[0],
        50. * (x[119] + h[1]),
        50. * (0.15 + (x[120] + h[2]).max(0.) + (-(x[120] + h[2]).abs()).exp().ln_1p()),
        h[3],
    ]
}
impl ReplyBoard<'_> {
    pub fn predict(&self, moves: &[MoveQuery]) -> Res<Vec<[f32; 4]>> {
        Ok(moves
            .iter()
            .zip(self.0.raw(moves)?.chunks_exact(4))
            .map(|(q, h)| reply_outputs(&q.inputs, h))
            .collect())
    }
}

/// Joint public reply policy, searched terminal spread, and match-point error of native D6.
/// The scorer projects the board once for all rack/action queries on that board.
pub struct ReplyApprentice(RackCritic);

impl ReplyApprentice {
    pub fn board(&self, cells: &[[u32; 3]; 225]) -> Res<ReplyBoard<'_>> {
        Ok(ReplyBoard(BoardKeys::new(&self.0, cells)?))
    }
    pub fn synchronize(&self) -> Res<()> {
        self.0.synchronize()
    }

    pub fn new(spec: &str) -> Res<Self> {
        let mut model = RackCritic::query_network(spec, Precision::F16, true, 4)?;
        let output = &mut model.head[4];
        output.w = model.net.dev.zeros(output.w.len())?.into_raw();
        output.hw = model.net.dev.cast(&output.w)?.into_raw();
        output.ema = model.net.dev.zeros(output.w.len())?.into_raw();
        Ok(Self(model))
    }

    pub fn save(&self, path: &Path) -> Res<()> {
        self.0.save_as(path, false, b"CRABRP03")
    }

    pub fn load(path: &Path) -> Res<Self> {
        Ok(Self(
            RackCritic::load_as(path, Precision::F16, b"CRABRP03")?.0,
        ))
    }

    pub fn parameters(&self) -> usize {
        self.0
            .net
            .p
            .iter()
            .chain(&self.0.head)
            .map(|p| p.w.len())
            .sum()
    }

    /// Each board has an equal number of rack queries. Each training rack
    /// supplies four public actions and one conditional value query. The target
    /// records menu size, chosen action, searched responder spread and native MP.
    pub fn batch(
        &mut self,
        cells: &[[[u32; 3]; 225]],
        moves: &[&MoveQuery],
        update: Option<(&[[f32; 4]], f32)>,
    ) -> Res<Vec<[f32; 4]>> {
        let model = &mut self.0;
        if let Some((targets, lr)) = update {
            if cells.is_empty()
                || targets.len() % 4 != 0
                || moves.len() != 5 * targets.len()
                || targets.len() % cells.len() != 0
                || !(lr.is_finite() && lr > 0.)
                || targets.iter().any(|&[width, chosen, spread, d6]| {
                    !(1. ..=4.).contains(&width)
                        || width.fract() != 0.
                        || !(0. ..width).contains(&chosen)
                        || chosen.fract() != 0.
                        || !spread.is_finite()
                        || !(0. ..=1.).contains(&d6)
                })
            {
                return Err("invalid searched reply batch".into());
            }
        }
        let inputs = moves.iter().map(|q| q.inputs).collect::<Vec<_>>();
        let masks = moves.iter().map(|q| q.mask).collect::<Vec<_>>();
        let slots = moves.iter().map(|q| q.slots).collect::<Vec<_>>();
        let (t, ctx, y) =
            model.forward_slots(cells, &inputs, &masks, Some(&slots), update.is_some())?;
        let d = &model.net.dev;
        if let Some((targets, lr)) = update {
            let target = d.scratch.upload(targets.as_flattened())?;
            let mut dy = d.alloc(y.pred.len())?;
            launch!(
                d,
                "prefix_reply_gradient",
                threads(targets.len()),
                &(targets.len() as i32),
                &model.net.derivative_scale(),
                &y.inputs,
                &y.pred,
                &target,
                &mut dy
            );
            model.update_from_readout(t, ctx, y, dy, cells.len(), moves.len(), lr)?;
            Ok(Vec::new())
        } else {
            let raw = d.read(&y.pred)?;
            if raw.iter().any(|v| !v.is_finite()) {
                return Err("nonfinite reply outputs".into());
            }
            Ok(inputs
                .iter()
                .zip(raw.chunks_exact(4))
                .map(|(x, h)| reply_outputs(x, h))
                .collect())
        }
    }
}

/// Compare every output derivative to central differences of a scalar FP64 loss.
/// Covers a ragged menu, a forced choice, a tied settlement and both outcome signs.
pub fn audit_reply_objective() -> Res<f64> {
    let d = Device::new(Precision::F16)?;
    let targets: [[f32; 4]; 4] = [
        [3., 2., -44., 0.12],
        [1., 0., 0., 0.8],
        [4., 1., 51., 0.52],
        [2., 1., 17., 0.96],
    ];
    let groups = targets.len();
    let x: Vec<[f32; 128]> = (0..5 * groups)
        .map(|i| {
            let mut v = [0.; 128];
            v[82] = (i as f32 - 5.) / 4.;
            v[83] = i as f32 / 8.;
            v[84] = (i % 3) as f32 / 2.;
            v[119] = (i as f32 - 7.) / 5.;
            v[120] = (i % 4) as f32 / 3.;
            v
        })
        .collect();
    let raw: Vec<f32> = (0..20 * groups)
        .map(|i| ((i * 37) % 41) as f32 / 12. - 1.7)
        .collect();
    let loss = |v: &[f64]| {
        let mut total = 0.;
        let mut errors = Vec::new();
        let mut corrections = Vec::new();
        for (i, &[width, pick, spread, d6]) in targets.iter().enumerate() {
            let logits: Vec<_> = (0..width as usize)
                .map(|j| {
                    let k = 5 * i + j;
                    v[4 * k] + 10. * f64::from(x[k][83]) + 4. * f64::from(x[k][84])
                })
                .collect();
            let k = 5 * i + 4;
            total +=
                0.25 * (logits.iter().map(|a| a.exp()).sum::<f64>().ln() - logits[pick as usize]);
            let mu = f64::from(x[k][119]) + v[4 * k + 1];
            let s = 0.15 + (f64::from(x[k][120]) + v[4 * k + 2]).exp().ln_1p();
            let r = (f64::from(spread) / 50. - mu) / s;
            let z = mu / s;
            let mp = f64::from((spread as i32).signum() + 1) * 0.5;
            total +=
                0.25 * (s.ln() + r + 2. * (-r).exp().ln_1p()) + 0.5 * (z.exp().ln_1p() - mp * z);
            let correction = v[4 * k + 3] - (mp - f64::from(d6));
            total += 0.5 * correction.powi(2);
            corrections.push(correction);
            errors.push(1. / (1. + (-z).exp()) - mp);
        }
        let avg = corrections.iter().sum::<f64>() / groups as f64;
        total += corrections
            .iter()
            .map(|e| 4. * (e - avg).powi(2))
            .sum::<f64>();
        let mean = errors.iter().sum::<f64>() / groups as f64;
        total += errors.iter().map(|e| 2. * (e - mean).powi(2)).sum::<f64>();
        total / groups as f64
    };
    let dx = d.stream.clone_htod(x.as_flattened()).map_err(err)?;
    let dy = d.stream.clone_htod(&raw).map_err(err)?;
    let dt = d.scratch.upload(targets.as_flattened())?;
    let mut grad = d.alloc(raw.len())?;
    launch!(
        &d,
        "prefix_reply_gradient",
        threads(groups),
        &(groups as i32),
        &1f32,
        &dx,
        &dy,
        &dt,
        &mut grad
    );
    let grad = d.read(&grad)?;
    let mut point: Vec<_> = raw.into_iter().map(f64::from).collect();
    let mut max = 0f64;
    for (i, g) in grad.into_iter().enumerate() {
        let old = point[i];
        point[i] = old + 1e-5;
        let hi = loss(&point);
        point[i] = old - 1e-5;
        let lo = loss(&point);
        point[i] = old;
        let diff = ((hi - lo) / 2e-5 - f64::from(g)).abs();
        if !diff.is_finite() || diff > 1e-5 {
            return Err(format!("reply derivative {i} differs by {diff}"));
        }
        max = max.max(diff);
    }
    Ok(max)
}
