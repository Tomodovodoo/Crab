use super::*;

/// The completed search choice is first. Equities are in Scrabble points.
pub struct PolicyExample {
    board: Query,
    moves: Vec<([u16; 7], f32)>,
}

impl PolicyExample {
    pub fn new(board: Query, field: &[(Action, f32)]) -> Res<Self> {
        if field.is_empty() || field.iter().any(|(_, e)| !e.is_finite()) {
            return Err("empty or nonfinite policy field".into());
        }
        let moves = field
            .iter()
            .map(|&(a, e)| Ok((slots(a, &board)?, e)))
            .collect::<Res<_>>()?;
        Ok(Self { board, moves })
    }
}

impl Net {
    pub fn policy_batch(&mut self, roots: &[&PolicyExample], lr: Option<f32>) -> Res<Vec<f32>> {
        let n = roots.len();
        if self.spec.head != Head::Moves
            || !(1..=512).contains(&n)
            || lr.is_some_and(|v| !v.is_finite() || v <= 0.)
        {
            return Err("invalid policy update".into());
        }
        let mut cells = Vec::with_capacity(n * 675);
        let mut contexts = Vec::with_capacity(n * 64);
        let mut packed = Vec::new();
        let mut equities = Vec::new();
        let mut offsets = vec![0i32];
        for r in roots {
            cells.extend_from_slice(r.board.cells.as_flattened());
            contexts.extend_from_slice(&r.board.context);
            for (action, equity) in &r.moves {
                packed.extend_from_slice(action);
                equities.push(*equity);
            }
            offsets.push(i32::try_from(equities.len()).map_err(err)?);
        }
        let d = &self.dev;
        let cells = d.packed_cells.upload(&cells)?;
        let ctx = d.scratch.upload(&contexts)?;
        let packed = d.packed_slots.upload(&packed)?;
        let offsets = d.indices.upload(&offsets)?;
        let equities = d.scratch.upload(&equities)?;
        let t = self.forward_trunk(&cells, &ctx, n, None, lr.is_some())?;
        let z = self.logits(&t)?;
        let mut losses = d.alloc(n)?;
        let scale = self.loss_scale();
        if let Some(lr) = lr {
            let mut dz = d.zeros(z.len())?;
            launch!(
                d,
                "searched_policy",
                threads(n),
                &(n as i32),
                &scale,
                &z,
                &packed,
                &offsets,
                &equities,
                &mut losses,
                &mut dz
            );
            let (grads, _) = self.backward(t, &dz, &ctx)?;
            self.update(&grads, lr)?;
            Ok(Vec::new())
        } else {
            launch!(
                d,
                "searched_policy",
                threads(n),
                &(n as i32),
                &scale,
                &z,
                &packed,
                &offsets,
                &equities,
                &mut losses,
                &0u64
            );
            d.read(&losses)
        }
    }
}

/// Check ragged fields, including a forced pass, an assigned blank, and moves
/// with shared squares. Use an independent FP64 central difference at every
/// active square channel, including ones whose analytic derivative is zero.
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    #[ignore = "requires CUDA"]
    fn listwise_loss_and_derivative() -> Res<()> {
        let d = Device::new(Precision::F16).unwrap();
        let m = |tiles: &[u16]| {
            let mut s = [0; 7];
            s[..tiles.len()].copy_from_slice(tiles);
            s
        };
        let moves = [
            m(&[]),
            m(&[64 + 32 + 2, 128 + 3]),
            m(&[64 + 2]),
            m(&[64 + 5, 128 + 3]),
            m(&[]),
            m(&[128 + 3]),
        ];
        let equity: [f32; 6] = [-20., 1., 2., 3., -8., -7.];
        let offsets = [0i32, 1, 4, 6];
        let n = 3;
        let mut z: Vec<f64> = (0..n * 225 * O)
            .map(|i| f64::from(((i * 137 % 253) as f32 - 126.) / 256.))
            .collect();
        let loss = |z: &[f64], i: usize| {
            let mut logits = Vec::new();
            for j in offsets[i] as usize..offsets[i + 1] as usize {
                logits.push(
                    (f64::from(equity[j])
                        - 8. * reference::move_danger(&z[i * 225 * O..], &moves[j]))
                        / 3.,
                );
            }
            logits
                .iter()
                .map(|x| (x - logits[0]).exp())
                .sum::<f64>()
                .ln()
        };
        let device_z = d
            .stream
            .clone_htod(&z.iter().map(|x| *x as f32).collect::<Vec<_>>())
            .unwrap();
        let packed = d.stream.clone_htod(moves.as_flattened()).unwrap();
        let off = d.stream.clone_htod(&offsets).unwrap();
        let eq = d.stream.clone_htod(&equity).unwrap();
        let mut losses = d.alloc(n).unwrap();
        let mut dz = d.zeros(z.len()).unwrap();
        let scale = 1024f32;
        launch!(
            &d,
            "searched_policy",
            threads(n),
            &(n as i32),
            &scale,
            &device_z,
            &packed,
            &off,
            &eq,
            &mut losses,
            &mut dz
        );
        let pred = d.read(&losses).unwrap();
        let grad = d.read(&dz).unwrap();
        for i in 0..n {
            assert!((f64::from(pred[i]) - loss(&z, i)).abs() < 2e-6);
            for j in 0..2 * O {
                let k = i * 225 * O + j;
                let x = z[k];
                z[k] = x + 1e-5;
                let hi = loss(&z, i);
                z[k] = x - 1e-5;
                let lo = loss(&z, i);
                z[k] = x;
                let native = f64::from(grad[k] / scale) * n as f64;
                assert!((native - (hi - lo) / 2e-5).abs() < 2e-6);
            }
            assert!(
                grad[i * 225 * O + 2 * O..(i + 1) * 225 * O]
                    .iter()
                    .all(|&x| x == 0.)
            );
        }
        Ok(())
    }
}

/// CPU gather over board channels produced once on the GPU for one afterboard.
/// Every sampled rack uses the same channels with its own legal action field.
pub struct MoveMap(Vec<f32>);
impl MoveMap {
    /// Score a legal action generated for this board.
    pub fn danger(&self, action: Action) -> f32 {
        let Action::Place(slots) = action else {
            return 0.;
        };
        let mut linear = 0.;
        let mut pooled = 0.;
        let mut mass = 0.;
        let mut maximum = f32::NEG_INFINITY;
        for slot in slots.into_iter().take_while(|&s| s != 0) {
            let cell = &self.0[(usize::from(slot >> 6) - 1) * O..];
            linear += cell[usize::from(slot & 31)] + if slot & 32 != 0 { cell[26] } else { 0. };
            let next = maximum.max(cell[27]);
            let a = (maximum - next).exp();
            let b = (cell[27] - next).exp();
            pooled = a * pooled + b * cell[28];
            mass = a * mass + b;
            maximum = next;
        }
        8. * (linear + pooled / mass)
    }
}
impl Net {
    pub fn public_move_maps(&self, boards: &[[[u32; 3]; 225]]) -> Res<Vec<MoveMap>> {
        if self.spec.head != Head::Moves
            || !self.spec.public
            || boards.is_empty()
            || boards.len() > 128
        {
            return Err("public move maps require 1..128 boards and a public move head".into());
        }
        let n = boards.len();
        let d = &self.dev;
        let cells = d.packed_cells.upload(boards.as_flattened().as_flattened())?;
        let ctx = d.zeros(n * 64)?;
        let t = self.forward_trunk(&cells, &ctx, n, None, false)?;
        let z = d.read(&*self.logits(&t)?)?;
        if !z.iter().all(|v| v.is_finite()) {
            return Err("nonfinite policy channels".into());
        }
        Ok(z.chunks_exact(225 * O)
            .map(|v| MoveMap(v.to_vec()))
            .collect())
    }
}
