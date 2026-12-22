//! One axial encoding per root. Each legal move reads at most seven squares.
//! The fitted gap is opponent reply score in points. Subtract it from KLV equity.
use super::*;
use crab_core::movegen::Action;

pub struct Admission(Model);
pub struct Pair {
    pub board: Query,
    pub actions: [Action; 2],
    pub gap: f32,
}
pub(crate) fn slots(a: Action, query: &Query) -> Result<[u16; 7]> {
    let Action::Place(s) = a else {
        return Ok([0; 7]);
    };
    if s[0] == 0 {
        return Err("empty admission placement".into());
    }
    let mut end = false;
    let mut seen = [false; 225];
    for v in s {
        if v == 0 {
            end = true;
            continue;
        }
        let sq = usize::from(v >> 6);
        if end
            || !(1..=225).contains(&sq)
            || v & 31 >= 26
            || seen[sq - 1]
            || query.cells[sq - 1][0] & 127 != 0
        {
            return Err("invalid admission placement".into());
        }
        seen[sq - 1] = true;
    }
    Ok(s)
}
impl Admission {
    pub fn new(seed: u64) -> Result<Self> {
        // Zero initial danger preserves score-plus-leave at epoch zero.
        // Keep the initial attention keys distinct when the value projection starts learning.
        let mut model = Model::new(seed, true)?;
        let head = model.w.last_mut().unwrap();
        let mut host = model.stream.clone_dtoh(head).map_err(err)?;
        for row in host.chunks_exact_mut(O) {
            for (c, w) in row.iter_mut().enumerate() {
                if c != 27 {
                    *w = 0.;
                }
            }
        }
        model.stream.memcpy_htod(&host, head).map_err(err)?;
        Ok(Self(model))
    }
    pub fn synchronize(&self) -> Result<()> {
        self.0.synchronize()
    }
    pub fn load(path: &Path) -> Result<Self> {
        let bytes = std::fs::read(path).map_err(err)?;
        if !bytes.starts_with(b"CRABAD01") {
            return Err("expected CRABAD01 weights".into());
        }
        let actor = Self(Model::decode_weights(&bytes, true)?);
        // Initialize CUDA's lazy GEMM modules outside the playing clock.
        let empty = Query {
            cells: [[0; 3]; 225],
            context: [0.; 64],
        };
        actor.dangers(&empty, &[Action::Pass])?;
        Ok(actor)
    }
    pub fn save(&self, path: &Path) -> Result<()> {
        self.0.save_weights(path, b"CRABAD01")
    }
    pub fn dangers(&self, query: &Query, actions: &[Action]) -> Result<Vec<f32>> {
        let model = &self.0;
        let n = actions.len();
        if n == 0 || n > i32::MAX as usize / 7 {
            return Err("invalid action count".into());
        }
        let mut packed = Vec::with_capacity(n * 7);
        for &action in actions {
            packed.extend(slots(action, query)?);
        }
        let slots = model.stream.clone_htod(&packed).map_err(err)?;
        let tape = model.forward(&[query])?;
        let mut out = model.zeros(n)?;
        let count = n as i32;
        kernel!(
            model,
            "danger_moves",
            threads(n),
            &count,
            &tape.z,
            &slots,
            &mut out
        );
        model.stream.clone_dtoh(&out).map_err(err)
    }
    /// Compare the single-root scorer and all four trained matrices against
    /// an independent FP64 computation before the first optimizer step.
    pub fn audit(p: &Pair) -> Result<()> {
        Self(Model::new(869231, true)?).audit_weights(p)
    }
    fn audit_weights(&mut self, p: &Pair) -> Result<()> {
        let mut weights = self
            .0
            .w
            .iter()
            .map(|w| {
                self.0
                    .stream
                    .clone_dtoh(w)
                    .map(|v| v.into_iter().map(f64::from).collect())
                    .map_err(err)
            })
            .collect::<Result<Vec<Vec<f64>>>>()?;
        let slots = [
            slots(p.actions[0], &p.board)?,
            slots(p.actions[1], &p.board)?,
        ];
        let score = |weights: &[Vec<f64>]| {
            let board = super::reference::board_logits(&p.board, weights, true);
            slots.map(|s| {
                let mut linear = 0.;
                let mut local = Vec::new();
                for slot in s.into_iter().take_while(|&v| v != 0) {
                    let z = &board[(slot >> 6) as usize - 1];
                    linear += z[(slot & 31) as usize] + if slot & 32 != 0 { z[26] } else { 0. };
                    local.push((z[27], z[28]));
                }
                let mx = local.iter().map(|x| x.0).fold(f64::NEG_INFINITY, f64::max);
                let sum = local.iter().map(|x| (x.0 - mx).exp()).sum::<f64>();
                linear
                    + local
                        .iter()
                        .map(|x| (x.0 - mx).exp() * x.1 / sum)
                        .sum::<f64>()
            })
        };
        let actual = self.dangers(&p.board, &p.actions)?;
        for (a, v) in actual.into_iter().zip(score(&weights)) {
            if !a.is_finite()
                || !v.is_finite()
                || (f64::from(a) / 8. - v).abs() >= 2e-4 * (1. + v.abs())
            {
                return Err("admission forward mismatch".into());
            }
        }
        let objective = |weights: &[Vec<f64>]| {
            let [a, b] = score(weights);
            0.5 * (a - b - f64::from(p.gap) / 8.).powi(2)
        };
        let mut grads = Vec::new();
        self.step(&[p], None, Some(&mut grads))?;
        for (i, g) in grads.iter().enumerate() {
            let (j, &analytic) = g
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.abs().total_cmp(&b.1.abs()))
                .unwrap();
            let v = weights[i][j];
            let eps = 1e-6;
            weights[i][j] = v + eps;
            let plus = objective(&weights);
            weights[i][j] = v - eps;
            let minus = objective(&weights);
            weights[i][j] = v;
            let numerical = (plus - minus) / (2. * eps);
            if !numerical.is_finite()
                || !analytic.is_finite()
                || analytic.abs() < 1e-8
                || (f64::from(analytic) - numerical).abs() > 3e-4 * (1. + numerical.abs())
            {
                return Err(format!(
                    "admission matrix {i} coordinate {j}: CUDA {analytic} vs FP64 {numerical}"
                ));
            }
        }
        Ok(())
    }
    pub fn batch(&mut self, pairs: &[&Pair], lr: Option<f32>) -> Result<Vec<f32>> {
        self.step(pairs, lr, None)
    }
    fn step(
        &mut self,
        pairs: &[&Pair],
        lr: Option<f32>,
        audit: Option<&mut Vec<Vec<f32>>>,
    ) -> Result<Vec<f32>> {
        let model = &mut self.0;
        let n = pairs.len();
        if !(1..=512).contains(&n) || lr.is_some_and(|x| !x.is_finite() || x <= 0.) {
            return Err("invalid admission batch".into());
        }
        let mut packed = Vec::with_capacity(14 * n);
        let mut targets = Vec::with_capacity(n);
        for p in pairs {
            for a in p.actions {
                packed.extend(slots(a, &p.board)?);
            }
            if !p.gap.is_finite() {
                return Err("nonfinite target".into());
            }
            targets.push(p.gap);
        }
        let tape = model.forward(&pairs.iter().map(|p| &p.board).collect::<Vec<_>>())?;
        let targets = model.stream.clone_htod(&targets).map_err(err)?;
        let slots = model.stream.clone_htod(&packed).map_err(err)?;
        let mut out = model.zeros(n)?;
        let mut dz = model.zeros(tape.z.len())?;
        let count = n as i32;
        kernel!(
            model,
            "danger_pairs",
            threads(n),
            &count,
            &tape.z,
            &slots,
            &targets,
            &mut out,
            &mut dz
        );
        if lr.is_some() || audit.is_some() {
            model.backward(tape, dz, lr, audit)?;
            Ok(Vec::new())
        } else {
            model.stream.clone_dtoh(&out).map_err(err)
        }
    }
}
