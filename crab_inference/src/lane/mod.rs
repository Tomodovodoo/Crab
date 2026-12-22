use crate::afterboard;
use crab_core::{
    klv::Klv,
    movegen::{Action, Kwg, PackedMove},
    player::{View, cutoff::joint::JointLeaf, match_expectation},
};
pub use device::{AxialFields, PhysicalLines, Accumulator, Frozen, Model, Optimizer, PairedCorpus, SearchedScorer};
mod device;
mod physical_input;
pub use physical_input::PhysicalInput;
pub use device::greedy_leaf;
pub const BINS: usize = 41;
pub const OUTPUT: usize = 48;
pub const INPUT: usize = 224;
pub const SEARCHED_EMA_DECAY: f32 = 0.998;

/// Resolve the last mover's terminal spread once for both outcome heads.
pub fn terminal_target(played: [f32; 3], proved: Option<i32>) -> [f32; 3] {
    let [anchor, margin, factual] = played;
    [anchor, margin, proved.map_or(factual, |spread| spread as f32)]
}

#[derive(Clone)]
pub struct Observation {
    cells: [[u32; 3]; 225],
    context: [f32; 128],
    pub anchor: f64,
    pub anchor_mp: f64,
}
impl Observation {
    pub const PACKED: usize = 225 * 12 + 128 * 4 + 16;
    /// Root-visible features for a searched candidate. Channels 95 onward
    /// are reserved for future public features. A sampled rack belongs to a query.
    pub fn public_afterboard(cells: [[u32; 3]; 225], context: [f32; 128]) -> Result<Self, String> {
        if !Self::is_public_context(&context)
            || cells
                .iter()
                .any(|p| (p[0] & 127) > 26 || (p[1] | p[2]) & !0x07ff_fffe != 0)
        {
            return Err("invalid public afterboard features".into());
        }
        Ok(Self {
            cells,
            context,
            anchor: 0.,
            anchor_mp: 0.5,
        })
    }

    fn is_public_context(context: &[f32; 128]) -> bool {
        context.iter().all(|v| v.is_finite())
            && context[93] == 1.
            && context[94] == 1.
            && context[95..].iter().all(|&v| v == 0.)
    }

    fn valid_sampled_context(&self) -> bool {
        let c = &self.context;
        let slots = &c[96..123];
        c.iter().all(|v| v.is_finite())
            && c[93..96] == [1., 1., 0.]
            && c[126..] == [0., 1.]
            && slots.iter().enumerate().all(|(i, &v)| {
                let n = 4. * v;
                n >= 0. && n <= (8. * c[27 + i]).round() && n == n.round()
            })
            && 4. * slots.iter().sum::<f32>() == (7. * c[82]).round()
            && c[123] >= 0.
            && (0. ..=1.).contains(&c[125])
    }

    /// Condition a simulated afterboard on the next player's sampled rack
    /// and its immediate score-plus-leave reply. The last mover's refill
    /// remains unknown. Public admission never constructs this observation.
    pub fn with_sampled_responder(
        &self,
        rack: &crab_core::Rack,
        reply_score: i32,
        reply_leave: f32,
        placed: u8,
    ) -> Result<Self, String> {
        if !Self::is_public_context(&self.context)
            || rack.iter().map(|&t| u32::from(t)).sum::<u32>()
                != (7. * self.context[82]).round() as u32
            || rack
                .iter()
                .enumerate()
                .any(|(t, &n)| f32::from(n) > (8. * self.context[27 + t]).round())
            || reply_score < 0
            || !reply_leave.is_finite()
            || placed > 7
        {
            return Err("invalid sampled responder observation".into());
        }
        let mut conditioned = self.clone();
        for (v, &count) in conditioned.context[96..123].iter_mut().zip(rack) {
            *v = f32::from(count) / 4.;
        }
        conditioned.context[123] = reply_score as f32 / 64.;
        conditioned.context[124] = reply_leave / 32.;
        conditioned.context[125] = f32::from(placed) / 7.;
        conditioned.context[127] = 1.;
        Ok(conditioned)
    }

    /// Diagonal reflection interchanges both directional permissions and cross scores.
    pub fn transposed(&self) -> Self {
        let cells = afterboard::transposed_cells(&self.cells);
        Self {
            cells,
            context: self.context,
            anchor: self.anchor,
            anchor_mp: self.anchor_mp,
        }
    }

    /// Intervene on empty-square letter permissions only. The last-placement
    /// bit identifies every tile to remove to reconstruct the parent board.
    pub fn with_parent_permissions(&self, lex: &Kwg) -> (Self, usize) {
        let parent = self.cells.map(
            |[word, _, _]| {
                if word & (1 << 8) != 0 { 0 } else { word as u8 }
            },
        );
        let before = afterboard::cells(lex, &parent, &parent);
        let mut other = self.clone();
        let mut changed = 0;
        for (child, old) in other.cells.iter_mut().zip(before) {
            if child[0] as u8 == 0 && child[1..] != old[1..] {
                changed += 1;
                child[1..].copy_from_slice(&old[1..]);
            }
        }
        (other, changed)
    }
    /// Select one packed orientation for scalar inference. Both directional
    /// cross checks participate in the ordering, including on symmetric boards.
    pub fn canonicalize(&mut self) -> bool {
        let other = self.transposed();
        if other.cells < self.cells {
            self.cells = other.cells;
            true
        } else {
            false
        }
    }

    pub fn pack(&self, out: &mut Vec<u8>) {
        out.extend(self.cells.iter().flatten().flat_map(|v| v.to_le_bytes()));
        out.extend(self.context.iter().flat_map(|v| v.to_le_bytes()));
        out.extend(self.anchor.to_le_bytes());
        out.extend(self.anchor_mp.to_le_bytes());
    }
    pub fn unpack(raw: &[u8]) -> Result<Self, String> {
        if raw.len() != Self::PACKED {
            return Err("packed observation length".into());
        }
        let mut words = raw
            .chunks_exact(4)
            .map(|x| u32::from_le_bytes(x.try_into().unwrap()));
        let cells = std::array::from_fn(|_| std::array::from_fn(|_| words.next().unwrap()));
        let context = std::array::from_fn(|_| f32::from_bits(words.next().unwrap()));
        let anchor = f64::from_le_bytes(raw[3212..3220].try_into().unwrap());
        let anchor_mp = f64::from_le_bytes(raw[3220..3228].try_into().unwrap());
        Ok(Self {
            cells,
            context,
            anchor,
            anchor_mp,
        })
    }
}
/// The mover's action has been applied but its refill has not been observed.
/// Settled positions belong to the exact native evaluator.
pub struct RootAfterboard(pub Observation);
impl RootAfterboard {
    pub fn encode(kwg: &Kwg, klv: &Klv, view: &View, m: &PackedMove) -> Result<Self, String> {
        let bag = view.unseen.iter().map(|&x| x as usize).sum::<usize>() - view.opponent_rack_size;
        let used = m.consumed.iter().map(|&x| x as usize).sum::<usize>();
        let bag_after = if matches!(m.action, Action::Place(_)) {
            bag.saturating_sub(used)
        } else {
            bag
        };
        if bag == 0 || (view.scoreless >= 5 && m.score == 0) {
            return Err("native bag-empty or scoreless settlement required".into());
        }
        let f = afterboard::encode(kwg, klv, view, m);
        let mut context = [0.; 128];
        context[..96].copy_from_slice(&f.context);
        context[92] = 1.;
        context[93] = 1.;
        context[94] = 1.; // root type, own kept present, opponent next
        let anchor = f64::from(view.scores[0] - view.scores[1]) + f64::from(f.equity);
        Ok(Self(Observation {
            cells: f.cells,
            context,
            anchor,
            anchor_mp: match_expectation::value(anchor, bag_after, 1, false),
        }))
    }
}
pub struct SampledLeaf(pub Observation);
impl SampledLeaf {
    pub fn encode(kwg: &Kwg, l: &JointLeaf) -> Result<Self, String> {
        Self::encode_at(kwg, l, 3)
    }
    pub fn encode_at(kwg: &Kwg, l: &JointLeaf, depth: usize) -> Result<Self, String> {
        Self::with_cells(l, depth, || afterboard::cells(kwg, &l.board, &l.board))
    }
    pub fn from_prepared(
        l: &JointLeaf,
        prepared: &crab_core::movegen::Prepared<'_>,
    ) -> Result<Self, String> {
        Self::with_cells(l, 3, || {
            std::array::from_fn(|q| {
                afterboard::pack_cell(q, false, prepared.cells[0][q], prepared.cells[1][q])
            })
        })
    }
    fn with_cells(
        l: &JointLeaf,
        depth: usize,
        cells: impl FnOnce() -> [[u32; 3]; 225],
    ) -> Result<Self, String> {
        if !matches!(depth, 3 | 5)
            || l.bag == 0
            || l.scoreless >= 6
            || l.next > 1
            || !l.baseline.is_finite()
            || (0..2).any(|s| l.present[s] > 1 || (l.present[s] == 0 && l.kept[s] != [0; 27]))
        {
            return Err("invalid nonterminal JointLeaf".into());
        }
        let mut context = [0.; 128];
        for t in 0..27 {
            context[t] = l.kept[0][t] as f32 / 4.;
            context[27 + t] = l.unseen[t] as f32 / 8.;
            context[96 + t] = l.kept[1][t] as f32 / 4.;
        }
        context[81] = l.bag as f32 / 86.;
        context[83] = l.scores[0] as f32 / 400.;
        context[84] = l.scores[1] as f32 / 400.;
        context[86] = l.scoreless as f32 / 6.;
        context[90] = l.baseline as f32 / 64.;
        context[93] = l.present[0] as f32;
        context[94] = l.next as f32;
        context[95] = l.present[1] as f32;
        context[123] = f32::from(depth == 5);
        Ok(Self(Observation {
            cells: cells(),
            context,
            anchor: l.baseline,
            anchor_mp: match_expectation::value(l.baseline, l.bag.into(), l.next.into(), false),
        }))
    }
}
pub struct Prediction {
    pub bins: [f32; BINS],
    pub expected_mp: f32,
    pub spread: f32,
    pub dispersion: f32,
}
pub fn decode(x: &Observation, y: &[f32]) -> Prediction {
    let logits: [f32; BINS] =
        std::array::from_fn(|i| y[i] - 0.5 * ((center(i) - x.anchor as f32) / 65.).powi(2));
    let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let e = logits.map(|v| (v - max).exp());
    let den = e.iter().sum::<f32>();
    let bins = e.map(|v| v / den);
    let mean = (0..BINS).map(|i| bins[i] * center(i)).sum::<f32>();
    let var = (0..BINS)
        .map(|i| bins[i] * (center(i) - mean).powi(2))
        .sum::<f32>();
    let p = x.anchor_mp.clamp(1e-12, 1. - 1e-12);
    let logit = (p / (1. - p)).ln() + f64::from(y[41]);
    Prediction {
        bins,
        expected_mp: (1. / (1. + (-logit).exp())) as f32,
        spread: x.anchor as f32 + 32. * y[42],
        dispersion: var.sqrt(),
    }
}
pub fn center(i: usize) -> f32 {
    (i as f32 - 20.) * 10.
}
/// Terminal match points for a played public afterboard. Both validation and
/// four-ply search consume this estimate in the last mover's perspective.
pub fn square_match_points(raw: &[f32], anchor: f32, margin: i32) -> f32 {
    let direct = 1. / (1. + (-anchor - raw[3]).exp());
    if margin.abs() >= 190 {
        return direct;
    }
    let highest = raw[8..OUTPUT]
        .iter()
        .copied()
        .fold(f32::NEG_INFINITY, f32::max);
    let (mut den, mut mp) = (0., 0.);
    for (k, &z) in raw[8..OUTPUT].iter().enumerate() {
        let weight = (z - highest).exp();
        let upper = (k as f32 - 19.) * 10.;
        mp += weight * ((margin as f32 + upper) / 10.).clamp(0., 1.);
        den += weight;
    }
    0.5 * (direct + mp / den)
}

pub fn settled_mp(spread: i32) -> f32 {
    match spread.cmp(&0) {
        std::cmp::Ordering::Greater => 1.,
        std::cmp::Ordering::Equal => 0.5,
        _ => 0.,
    }
}
impl Model {
    pub fn joint_mp(&self, kwg: &Kwg, rows: &[JointLeaf]) -> Result<Vec<f32>, String> {
        self.joint_mp_at(kwg, rows, 3)
    }
    pub fn joint_mp_at(
        &self,
        kwg: &Kwg,
        rows: &[JointLeaf],
        depth: usize,
    ) -> Result<Vec<f32>, String> {
        let mut out = Vec::with_capacity(rows.len());
        for wave in rows.chunks(self.inference_batch_limit()) {
            let batch = wave
                .iter()
                .map(|r| Ok(SampledLeaf::encode_at(kwg, r, depth)?.0))
                .collect::<Result<Vec<_>, String>>()?;
            let y = self.predict(&batch)?;
            out.extend(
                batch
                    .iter()
                    .zip(y.chunks_exact(OUTPUT))
                    .map(|(x, z)| decode(x, z).expected_mp),
            );
        }
        Ok(out)
    }
}

mod reference;

impl Prediction {
    /// Bypass the network after both racks have been settled by the referee.
    /// Scores are root-first even when the opponent made the terminal action.
    pub fn settled(scores: [i32; 2]) -> Self {
        let spread = scores[0] - scores[1];
        let mut bins = [0.; BINS];
        bins[((spread as f32 / 10.).round() as i32 + 20).clamp(0, 40) as usize] = 1.;
        Self {
            bins,
            expected_mp: settled_mp(spread),
            spread: spread as f32,
            dispersion: 0.,
        }
    }
    pub fn next_mp(&self, next: usize) -> f32 {
        match next {
            0 => self.expected_mp,
            1 => 1. - self.expected_mp,
            _ => panic!("invalid relative seat"),
        }
    }
}
pub mod trajectory;
