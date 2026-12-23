//! Private sampled-world value function. Rows and targets use last-mover perspective.
use super::*;
use crab_core::{
    Rack,
    movegen::{Kwg, Prepared},
    player::cutoff::greedy,
};
pub use greedy::LeafMove;

pub(super) const EXTRA: usize = 128;
pub(super) const SIDE: usize = 64 + EXTRA;
pub const BINS: usize = 259;
pub(super) const OUTPUTS: usize = BINS + 1;
const LABELS: usize = 228;
const SCALAR_STATE: &[u8] = b"CRABAUX1";

/// Exact trunk identifiers in the registered Stage 1A whole-turn sweep.
pub const REGISTERED_SPECS: &[&str] = &[
    "w64;sq;c3,dx,g,m;leaf",
    "w64;sq;c3,a,g,m;leaf",
    "w96;sq;c3,dx,g,m;leaf",
    "w96;sq;c3,a,g,m;leaf",
    "w128;sq;c3,dx,g,m;leaf",
    "w128;sq;c3,a,g,m;leaf",
    "w160;sq;c3,dx,g,m;leaf",
    "w160;sq;c3,a,g,m;leaf",
    "w128;sq;c3,a,m,a,g,m;leaf",
    "w128;sq;c3,dx,m,a,g,m;leaf",
    "w192;sq;c3,a,g,m;leaf",
];

/// Candidate widths for the comparative D2/D4/D6 replay. Axial attention
/// avoids storing a quadratic square-by-square tensor at the large widths.
pub const EXPRESSIVE_SPECS: &[&str] = &[
    "w128;sq;c3,dx,m,a,g,m;leaf-v2",
    "w192;sq;c3,a,m,a,m,c3,a,m,a,m,c3,a,m,a,g,m;leaf-v2",
    "w256;sq;c3,a,m,a,m,c3,a,m,a,g,m;leaf-v2",
    "w320;sq;c3,a,m,a,m,c3,a,m,a,m,a,g,m;leaf-v2",
];

pub fn diagonal<T: Copy>(squares: &[T; 225]) -> [T; 225] {
    std::array::from_fn(|q| squares[(q % 15) * 15 + q / 15])
}

pub fn transpose_action(action: Action) -> Action {
    let Action::Place(mut slots) = action else {
        return action;
    };
    for s in slots.iter_mut().filter(|s| **s != 0) {
        let q = (*s >> 6) - 1;
        *s = ((q % 15 * 15 + q / 15 + 1) << 6) | (*s & 63);
    }
    Action::Place(slots)
}

pub fn transpose_history(history: [LeafMove; 2]) -> [LeafMove; 2] {
    history.map(|m| match m {
        LeafMove::Place(slots, points) => {
            LeafMove::from_action(transpose_action(Action::Place(slots)), points)
        }
        other => other,
    })
}

// Smoothly interpolate native calibration between representative bags of its
// four fitted phases. Native log-odds = bias + slope*margin/50. In last-mover
// coordinates the negative next-seat intercept shifts the location down.
pub(super) fn prior_parameters(bag: u8) -> [f32; 2] {
    use std::sync::LazyLock;
    static PHASE: LazyLock<[[f32; 2]; 87]> = LazyLock::new(|| {
        let knots = [0usize, 4, 19, 58];
        let values = knots.map(|b| {
            let [bias, slope] = crab_core::player::match_expectation::coefficients(b, 1);
            let width = 50. / slope;
            [width / 64., bias * width / 64.]
        });
        std::array::from_fn(|b| {
            let hi = knots.partition_point(|&k| k < b).min(3);
            let lo = hi.saturating_sub(1);
            let t = if hi == lo {
                0.
            } else {
                ((b - knots[lo]) as f64 / (knots[hi] - knots[lo]) as f64).min(1.)
            };
            let u = t * t * (3. - 2. * t);
            std::array::from_fn(|i| (values[lo][i] + u * (values[hi][i] - values[lo][i])) as f32)
        })
    });
    PHASE[usize::from(bag)]
}

#[derive(Debug, Clone, Copy, PartialEq)]
enum RackPhase {
    PublicChoice(u8),
    PreRefill(u8),
    LastRefill,
    EmptyAfterRefill,
}

// Disk/replay callers must account for all 100 physical tiles. Live search
// already pays for this inventory pass in JointLeaf::pack and passes its pool.
fn known_empty_racks(board: &[u8; 225], racks: &[Rack; 2]) -> bool {
    if racks
        .iter()
        .any(|r| !(1..=7).contains(&r.iter().map(|&n| u16::from(n)).sum::<u16>()))
    {
        return false;
    }
    complete_inventory(board, racks, &[0; 27])
}

fn complete_inventory(board: &[u8; 225], racks: &[Rack; 2], pool: &Rack) -> bool {
    let mut count: [u16; 27] =
        std::array::from_fn(|i| u16::from(racks[0][i]) + u16::from(racks[1][i]) + u16::from(pool[i]));
    for &tile in board.iter().filter(|&&t| t != 0) {
        let face = tile & 127;
        if !(1..=26).contains(&face) {
            return false;
        }
        let physical = if tile & 128 != 0 {
            26
        } else {
            usize::from(face - 1)
        };
        count[physical] += 1;
    }
    count == crab_core::referee::DISTRIBUTION.map(u16::from)
}

#[derive(Debug, Clone, PartialEq)]
pub struct LeafCriticInput {
    phase: RackPhase,
    pub(super) cells: [[u32; 3]; 225],
    pub(super) ctx: [f32; 64],
    pub(super) extra: [f32; EXTRA],
}
impl LeafCriticInput {
    /// Seat-indexed fields are [last mover, next player]. The prediction and
    /// spread target both use the last mover's perspective.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        prepared: &Prepared<'_>,
        board: &[u8; 225],
        kept: [Rack; 2],
        unassigned: Rack,
        scores: [i32; 2],
        bag: u8,
        scoreless: u8,
        history: [LeafMove; 2],
        exchanges: [u16; 2],
        native_spread: f32,
    ) -> Self {
        let mut ctx = [0.; 64];
        let mut extra = [0.; EXTRA];
        extra[0] = native_spread / 64.;
        for i in 0..27 {
            // The next player sees these cross-checks before the board changes.
            ctx[i] = f32::from(kept[1][i]) / 7.;
            ctx[27 + i] = f32::from(unassigned[i]) / 12.;
            extra[1 + i] = f32::from(kept[0][i]) / 7.;
        }
        ctx[54] = f32::from(bag) / 86.;
        ctx[55] = scores[0] as f32 / 400.;
        ctx[56] = scores[1] as f32 / 400.;
        ctx[57] = (scores[0] - scores[1]) as f32 / 100.;
        ctx[58] = f32::from(scoreless) / 6.;
        ctx[59] = kept[1].iter().sum::<u8>() as f32 / 7.;
        ctx[60] = 1.;
        ctx[61] = f32::from(exchanges[0]) / 8.;
        ctx[62] = f32::from(exchanges[1]) / 8.;
        for (index, m) in history.into_iter().enumerate() {
            let at = 28 + index * 32;
            match m {
                LeafMove::Missing => extra[at] = 1.,
                LeafMove::Pass => extra[at + 1] = 1.,
                LeafMove::Exchange(n) => extra[at + 2] = n as f32 / 7.,
                LeafMove::Place(slots, points) => {
                    extra[at + 3] = 1.;
                    extra[at + 4] = points as f32 / 64.;
                    for (i, s) in slots.into_iter().take_while(|&s| s != 0).enumerate() {
                        let q = (s >> 6) - 1;
                        let j = at + 5 + 3 * i;
                        extra[j] = (q / 15 + 1) as f32 / 15.;
                        extra[j + 1] = (q % 15 + 1) as f32 / 15.;
                        extra[j + 2] = ((s & 63) + 1) as f32 / 64.;
                    }
                }
            }
        }
        extra[EXTRA - 1] = 1.;
        Self {
            phase: RackPhase::PreRefill(bag),
            cells: Query::public_cells(prepared, board),
            ctx,
            extra,
        }
    }

    /// The last placement drains the bag. Keep the two unresolved draws pooled.
    pub fn last_refill_afterboard(
        prepared: &Prepared<'_>, board: &[u8; 225], kept: [Rack; 2], pool: Rack,
        scores: [i32; 2], root_bag: u8, scoreless: u8,
        history: [LeafMove; 2], exchanges: [u16; 2],
    ) -> Res<Self> {
        use crab_core::player::points;
        let size = |rack: &Rack| rack.iter().map(|&n| i32::from(n)).sum::<i32>();
        let draw = i32::from(root_bag);
        let other_draw = 7 - size(&kept[1]);
        if !(2..=7).contains(&root_bag) || size(&kept[0]) + draw > 7
            || other_draw < 0 || size(&pool) != draw + other_draw
            || scoreless > 6 || !complete_inventory(board, &kept, &pool)
        {
            return Err("invalid inventory for final refill".into());
        }
        let spread = (scores[0] - scores[1] + points(&kept[1]) - points(&kept[0])) as f32
            + (other_draw - draw) as f32 * points(&pool) as f32 / size(&pool) as f32;
        let mut row = Self::new(prepared, board, kept, pool, scores, 0, scoreless,
            history, exchanges, spread);
        row.phase = RackPhase::LastRefill;
        Ok(row)
    }

    /// Both post-refill racks in [last, next] order, on a nonterminal empty bag.
    /// No replacement tiles remain unassigned to a seat.
    pub fn empty_afterboard(
        prepared: &Prepared<'_>,
        board: &[u8; 225],
        racks: [Rack; 2],
        scores: [i32; 2],
        scoreless: u8,
        history: [LeafMove; 2],
        exchanges: [u16; 2],
        native_spread: f32,
    ) -> Res<Self> {
        if scoreless >= 6 || !known_empty_racks(board, &racks) {
            return Err("empty-bag input needs a live board and both complete racks".into());
        }
        let mut row = Self::new(
            prepared,
            board,
            racks,
            [0; 27],
            scores,
            0,
            scoreless,
            history,
            exchanges,
            native_spread,
        );
        row.phase = RackPhase::EmptyAfterRefill;
        Ok(row)
    }

    /// Diagonal augmentation of a known-rack cutoff keeps the seats fixed.
    pub fn empty_transposed(
        lex: &Kwg,
        board: &[u8; 225],
        racks: [Rack; 2],
        scores: [i32; 2],
        scoreless: u8,
        history: [LeafMove; 2],
        exchanges: [u16; 2],
        native_spread: f32,
    ) -> Res<Self> {
        let board = diagonal(board);
        Self::empty_afterboard(
            &Prepared::new(lex, &board),
            &board,
            racks,
            scores,
            scoreless,
            transpose_history(history),
            exchanges,
            native_spread,
        )
    }

    /// Location and width in points when all LeafV2 residual logits are zero.
    /// Use the same packed anchor and f32 operations as leaf_delta_pmf.
    pub fn v2_prior_location_width(&self) -> (f64, f64) {
        let [width, shift] = prior_parameters(self.bag());
        (f64::from(64. * (self.extra[0] + shift)), f64::from(64. * width))
    }

    pub(super) fn bag(&self) -> u8 {
        match self.phase {
            RackPhase::PreRefill(bag) | RackPhase::PublicChoice(bag) => bag,
            RackPhase::LastRefill | RackPhase::EmptyAfterRefill => 0,
        }
    }

    pub fn from_leaf(row: greedy::Leaf<'_, '_>) -> Self {
        let mut input = Self::new(
            row.prepared,
            row.board,
            row.kept,
            row.unassigned,
            row.scores,
            row.bag,
            row.scoreless,
            row.history,
            row.exchanges,
            row.native_spread,
        );
        if row.public_choice {
            debug_assert_eq!(row.kept[1], [0; 27]);
            input.phase = RackPhase::PublicChoice(row.bag);
        } else if row.bag == 0 {
            debug_assert_eq!(row.unassigned, [0; 27]);
            input.phase = RackPhase::EmptyAfterRefill;
        }
        input
    }

    /// `from_leaf` with rows and columns exchanged: the same position to the
    /// rules, and another view of it to the net.
    pub fn mirrored(lex: &Kwg, row: greedy::Leaf<'_, '_>) -> Self {
        let board = diagonal(row.board);
        let prepared = Prepared::new(lex, &board);
        Self::from_leaf(greedy::Leaf { board: &board, prepared: &prepared, history: transpose_history(row.history), ..row })
    }

    /// Recompute all directional metadata, including cross/anchor and bingo bits.
    pub fn transposed(
        lex: &Kwg,
        board: &[u8; 225],
        kept: [Rack; 2],
        unassigned: Rack,
        scores: [i32; 2],
        bag: u8,
        scoreless: u8,
        history: [LeafMove; 2],
        exchanges: [u16; 2],
        native_spread: f32,
    ) -> Self {
        let board = diagonal(board);
        Self::new(
            &Prepared::new(lex, &board),
            &board,
            kept,
            unassigned,
            scores,
            bag,
            scoreless,
            transpose_history(history),
            exchanges,
            native_spread,
        )
    }
}

pub struct LeafTarget {
    pub spread: i32,
    pub reply: Option<([u8; 225], i32)>,
    pub reply2: Option<([u8; 225], i32)>,
}
/// Host-owned, detached labels. Bin indices are absolute last-mover spreads;
/// the scalar location is in points, including values beyond the PMF tails.
#[derive(Clone)]
pub struct ReturnLabel {
    pub pmf: [f32; BINS],
    pub location: f32,
    pub change: [Option<f32>; 2],
    /// First batch index, group length and root-oriented searched MP.
    pub sibling: Option<(usize, usize, f32)>,
    /// Independent searched match points and capped precision for distribution CE and MP Brier.
    pub searched: Option<(f32, f32)>,
}
impl ReturnLabel {
    /// Both inputs are exported absolute final-spread distributions for the
    /// successor. Reverse perspective once, including the overflow bins.
    pub fn from_successor(next: &Self, teacher: &Self, retention: f32) -> Self {
        Self {
            pmf: std::array::from_fn(|j| {
                retention * next.pmf[BINS - 1 - j] + (1. - retention) * teacher.pmf[BINS - 1 - j]
            }),
            location: -(retention * next.location + (1. - retention) * teacher.location),
            change: [None; 2],
            sibling: None,
            searched: None,
        }
    }
    pub fn settled(spread: i32) -> Self {
        let mut pmf = [0.; BINS];
        pmf[(spread.clamp(-129, 129) + 129) as usize] = 1.;
        Self {
            pmf,
            location: spread as f32,
            change: [None; 2],
            sibling: None,
            searched: None,
        }
    }
}

impl LeafTarget {
    pub fn transposed(&self) -> Self {
        Self {
            spread: self.spread,
            reply2: self.reply2.as_ref().map(|(sq, score)| (diagonal(sq), *score)),
            reply: self
                .reply
                .as_ref()
                .map(|(sq, score)| (diagonal(sq), *score)),
        }
    }
}
#[derive(Clone)]
pub struct LeafPrediction {
    pub pmf: [f32; BINS],
    pub mp: f32,
    pub spread: f32,
}
pub struct LeafCritic {
    pub(super) change_head: Option<Param>,
    queued_clip: Option<Buf>,
    return_batch_limit: usize,
    sibling_weight: f32,
    unchecked_updates: std::cell::Cell<bool>,
    pub(super) net: Net,
    pub(super) placement_weight: f32,
    norm_interval: usize,
    split_loss_probe: bool,
    /// Loss weight of the two scalar heads, and their learning rate as a multiple of the trunk's.
    scalar_weight: f32,
    scalar_lr_scale: f32,
}

struct Forward {
    trunk: Trunk,
    context: Buf,
    extra: Buf,
    pooled: Buf,
    attention: Buf,
    logits: Buf,
    side: Option<Buf>,
    queries: Option<Buf>,
    mlp: Option<(Buf, Buf)>,
}

impl LeafCritic {
    pub fn new(spec: &str, seed: u64, precision: Precision) -> Res<Self> {
        Self::from_net(Net::new(&Spec::parse(spec)?, seed, precision)?)
    }
    fn from_net(mut net: Net) -> Res<Self> {
        if !matches!(net.spec.head, Head::Leaf | Head::LeafV2) {
            return Err("expected spatial leaf checkpoint".into());
        }
        net.ema = 0.999;
        let placement_weight = if net.spec.head == Head::LeafV2 { 8. } else { 1. };
        let norm_interval = if net.spec.head == Head::LeafV2 { 128 } else { 0 };
        let split_loss_probe = std::env::var_os("CRAB_LEAF_SPLIT_LOSS").as_deref() == Some(std::ffi::OsStr::new("1"));
        Ok(Self { net, placement_weight, norm_interval, split_loss_probe, change_head:None, scalar_weight:1., scalar_lr_scale:1., return_batch_limit:256, sibling_weight:1., queued_clip: None, unchecked_updates: false.into() })
    }
    pub fn load(path: &Path, precision: Precision) -> Res<Self> {
        Self::from_net(Net::load(path, precision)?)
    }
    /// Load the same bytes whose digest is recorded by the playing actor.
    pub fn from_bytes(raw: &[u8], precision: Precision) -> Res<Self> {
        Self::from_net(Net::from_bytes(raw, precision)?)
    }
    pub fn save_ema(&mut self, path: &Path) -> Res<()> {
        self.check_updates()?;
        self.net.swap_average()?;
        let saved = self.net.save(path);
        self.net.swap_average()?;
        saved
    }
    pub fn swap_average(&mut self) -> Res<()> {
        self.check_updates()?;
        self.net.swap_average()
    }
    /// Weights, Adam moments, step count and running average, for the next fit to continue from.
    /// The scalar heads, when enabled, follow the network state in the same file:
    /// "CRABAUX1", their length, then weights, both moments and the running average.
    pub fn save_state(&mut self, path: &Path) -> Res<()> {
        self.check_updates()?;
        self.net.save_state(path)?;
        let Some(p) = &self.change_head else { return Ok(()) };
        let mut raw = SCALAR_STATE.to_vec();
        raw.extend((p.w.len() as u32).to_le_bytes());
        for buf in [&p.w, &p.m, &p.v, &p.ema] {
            let data = self.net.dev.read(buf)?;
            if !data.iter().all(|v| v.is_finite()) {
                return Err("nonfinite scalar head state".into());
            }
            raw.extend(data.into_iter().flat_map(f32::to_le_bytes));
        }
        use std::io::Write;
        std::fs::OpenOptions::new().append(true).open(path).and_then(|mut f| f.write_all(&raw)).map_err(err)
    }
    /// A state written before the scalar heads existed leaves them at zero. A fit
    /// without the heads ignores a carried copy.
    pub fn load_state(&mut self, path: &Path) -> Res<()> {
        self.check_updates()?;
        let raw = std::fs::read(path).map_err(err)?;
        let used = self.net.restore_state(&raw)?;
        let tail = &raw[used..];
        if tail.is_empty() {
            return Ok(());
        }
        if tail.len() < 12 || !tail.starts_with(SCALAR_STATE) {
            return Err("optimizer state size".into());
        }
        let n = u32::from_le_bytes(tail[8..12].try_into().unwrap()) as usize;
        if tail.len() != 12 + 16 * n {
            return Err("scalar head state size".into());
        }
        let Some(p) = &mut self.change_head else { return Ok(()) };
        if n != p.w.len() {
            return Err("scalar head state differs from the network width".into());
        }
        let mut values = tail[12..].chunks_exact(4).map(|b| f32::from_le_bytes(b.try_into().unwrap()));
        for buf in [&mut p.w, &mut p.m, &mut p.v, &mut p.ema] {
            let host: Vec<f32> = values.by_ref().take(n).collect();
            if !host.iter().all(|v| v.is_finite()) {
                return Err("nonfinite scalar head state".into());
            }
            self.net.dev.stream.memcpy_htod(&host, buf).map_err(err)?;
        }
        Ok(())
    }
    pub fn workspace_allocations(&self) -> usize {
        self.net.workspace_allocations()
    }
    /// Whether the inference 3x3 convolution runs through cuDNN, for a receipt.
    pub fn cudnn_conv(&self) -> bool {
        self.net.cudnn_conv()
    }

    /// Local updates since construction or load. A restored streaming trainer
    /// adds its persisted update offset when identifying a bootstrap revision.
    pub fn optimizer_updates(&self) -> u64 { self.net.step as u64 }

    pub fn synchronize(&self) -> Res<()> {
        self.check_updates()?;
        self.net.synchronize()
    }

    pub(super) fn check_updates(&self) -> Res<()> {
        if self.unchecked_updates.get() {
            let factor = self.queued_clip.as_ref().expect("queued clip factor");
            if self.net.dev.read(factor)?[0] < 0. {
                return Err("nonfinite leaf gradient: queued optimizer stopped before AdamW".into());
            }
            self.unchecked_updates.set(false);
        }
        Ok(())
    }

    /// Weight on mean square BCE. A nonzero interval reports pre-clipping,
    /// unscaled token-gradient norms every N optimizer steps.
    pub fn configure_auxiliary(&mut self, placement_weight: f32, norm_interval: usize) -> Res<()> {
        self.set_placement_weight(placement_weight)?;
        self.norm_interval = norm_interval;
        Ok(())
    }

    pub fn set_placement_weight(&mut self, placement_weight: f32) -> Res<()> {
        if !self.is_v2() || !placement_weight.is_finite() || placement_weight < 0. {
            return Err("invalid leaf-v2 auxiliary weight".into());
        }
        self.placement_weight = placement_weight;
        Ok(())
    }

    pub fn set_ema_decay(&mut self, decay: f32) -> Res<()> {
        if !(0.0..1.0).contains(&decay) { return Err("invalid EMA decay".into()); }
        self.net.ema = decay;
        Ok(())
    }

    pub fn set_weight_decay(&mut self, decay: f32) -> Res<()> {
        if !decay.is_finite() || decay < 0. { return Err("invalid AdamW decay".into()); }
        self.net.weight_decay = decay;
        Ok(())
    }

    pub fn is_v2(&self) -> bool {
        self.net.spec.head == Head::LeafV2
    }

    // Private stem, hotspot query, auxiliary projection, optional gated MLP,
    // then spread readout. The Stage 1 layout has no MLP parameter.
    fn parameters(&self) -> &[Param] {
        let count = if self.is_v2() { 5 } else { 4 };
        &self.net.p[self.net.p.len() - count..]
    }

    fn forward(&self, rows: &[LeafCriticInput], b: usize, train: bool) -> Res<Forward> {
        self.forward_marked(rows, b, train, #[cfg(feature = "search-profile")] None)
    }

    fn forward_marked(&self, rows: &[LeafCriticInput], b: usize, train: bool,
                      #[cfg(feature = "search-profile")] after_upload: Option<&CudaEvent>) -> Res<Forward> {
        if rows.is_empty() || rows.len() > b || b > 256 {
            return Err("invalid spatial leaf batch".into());
        }
        let d = &self.net.dev;
        let v2 = self.is_v2();
        if rows.iter().any(|r| match r.phase {
            RackPhase::PreRefill(bag) => v2 && !(1..=86).contains(&bag),
            RackPhase::LastRefill | RackPhase::EmptyAfterRefill => !v2,
            RackPhase::PublicChoice(bag) => bag > 86,
        }) {
            return Err("invalid rack phase for leaf checkpoint".into());
        }
        let side = if v2 { SIDE } else { EXTRA };
        let params = self.parameters();
        let row = |i: usize| &rows[i.min(rows.len() - 1)];
        let cells = d.packed_cells.pack(&d.stream, b * 675, |dst| {
            for (i, chunk) in dst.chunks_exact_mut(675).enumerate() {
                chunk.copy_from_slice(row(i).cells.as_flattened());
            }
        })?;
        let context = d.scratch.pack(&d.stream, b * 64, |dst| {
            for (i, chunk) in dst.chunks_exact_mut(64).enumerate() {
                chunk.copy_from_slice(&row(i).ctx);
            }
        })?;
        let extra = d.scratch.pack(&d.stream, b * EXTRA, |dst| {
            for (i, chunk) in dst.chunks_exact_mut(EXTRA).enumerate() {
                let input = row(i);
                chunk.copy_from_slice(&input.extra);
                if v2 {
                    chunk[125..127].copy_from_slice(&prior_parameters(input.bag()));
                }
            }
        })?;
        d.tick("upload")?;
        // The normal start event precedes host packing. Bound the interval
        // after all three uploads separately, before the first matrix multiply.
        #[cfg(feature = "search-profile")]
        if let Some(mark) = after_upload {
            mark.record(&d.stream).map_err(err)?;
        }
        let c = self.net.spec.width;
        let hidden = d.mm(
            b,
            EXTRA,
            c,
            false,
            false,
            Op::Real(&extra),
            Op::Weight(&params[0]),
            1.,
        )?;
        let trunk = self
            .net
            .forward_trunk_private(&cells, &context, b, Some(&hidden), train, v2.then_some(&*extra))?;
        let mut pooled = d.alloc(b * (c + side))?;
        let joined = if v2 {
            let mut joined = d.alloc(b*SIDE)?;
            launch!(d,"leaf_join",threads(b*SIDE),&((b*SIDE) as i32),&context,&extra,&mut joined);
            Some(joined)
        } else { None };
        let queries = if let Some(input) = &joined {
            Some(d.mm(
                b,
                SIDE,
                c,
                false,
                false,
                Op::Real(input),
                Op::Weight(&params[1]),
                1.,
            )?)
        } else {
            None
        };
        let keys: &Raw = queries.as_ref().map_or(&params[1].w, |q| &**q);
        let heads = c / 32;
        let mut attention = d.alloc(b * heads * 225)?;
        launch!(
            d,
            "leaf_attention",
            threads(256 * b * heads),
            &(heads as i32),
            &i32::from(v2),
            &trunk.normed,
            keys,
            &mut attention
        );
        launch!(
            d,
            "leaf_pool",
            threads(pooled.len()),
            &(b as i32),
            &(c as i32),
            &(side as i32),
            &trunk.normed,
            &attention,
            joined.as_ref().unwrap_or(&extra),
            &mut pooled
        );
        let mlp = if v2 {
            let up = d.mm(
                b,
                c + side,
                2 * c,
                false,
                false,
                Op::Real(&pooled),
                Op::Weight(&params[3]),
                1.,
            )?;
            let mut gated = d.act(b * c)?;
            launch!(
                d,
                "gate",
                threads(b * c),
                &((b * c) as i32),
                &(c as i32),
                &up,
                &mut gated
            );
            Some((up, gated))
        } else {
            None
        };
        let (width, readout) = match &mlp {
            Some((_, gated)) => (c, Op::Act(gated)),
            None => (c + side, Op::Real(&pooled)),
        };
        let logits = d.mm(
            b,
            width,
            OUTPUTS,
            false,
            false,
            readout,
            Op::Weight(self.net.p.last().unwrap()),
            1.,
        )?;
        Ok(Forward {
            trunk,
            context,
            extra,
            pooled,
            mlp,
            side: joined,
            queries,
            attention,
            logits,
        })
    }

    pub fn predict(&self, rows: &[LeafCriticInput]) -> Res<Vec<LeafPrediction>> {
        self.check_updates()?;
        self.predict_shape(rows, rows.len())
    }

    fn predict_shape(&self, rows: &[LeafCriticInput], b: usize) -> Res<Vec<LeafPrediction>> {
        let f = self.forward(rows, b, false)?;
        let d = &self.net.dev;
        let mut mp = d.alloc(b)?;
        let mut values = d.alloc(b * OUTPUTS)?;
        let none = 0u64;
        launch!(
            d,
            "leaf_pmf",
            warps(b),
            &(b as i32),
            &i32::from(self.is_v2()),
            &f.logits,
            &f.extra,
            &none,
            &0f32,
            &mut mp,
            &mut values,
            &none
        );
        let values = d.read(&values)?;
        let mp = d.read(&mp)?;
        Ok(values
            .chunks_exact(OUTPUTS)
            .zip(mp)
            .take(rows.len())
            .map(|(v, mp)| LeafPrediction {
                pmf: v[..BINS].try_into().unwrap(),
                mp,
                spread: v[BINS],
            })
            .collect())
    }

    pub fn train(&mut self, rows: &[LeafCriticInput], targets: &[LeafTarget], lr: f32) -> Res<()> {
        self.check_updates()?;
        if !(lr.is_finite() && lr >= 0.) {
            return Err("invalid learning rate".into());
        }
        let grads = self.gradients(rows, targets)?;
        self.net.update(&grads, lr)
    }
    /// Enqueue a production batch. A nonfinite norm suppresses this and all
    /// subsequent AdamW writes. Call synchronize at the reporting boundary
    /// to observe the error; validation and checkpoint creation also check it.
    pub fn enqueue_train(&mut self, rows: &[LeafCriticInput], targets: &[LeafTarget], lr: f32) -> Res<()> {
        self.enqueue_extended(rows, targets, None, lr)
    }
    pub fn enable_change_heads(&mut self) -> Res<()> {
        if !self.is_v2() {
            return Err("spread changes require LeafV2".into());
        }
        if self.change_head.is_none() {
            let d = &self.net.dev;
            let n = 2 * (self.net.spec.width + 1);
            self.change_head = Some(Param {
                w: d.zeros(n)?.into_raw(),
                m: d.zeros(n)?.into_raw(),
                v: d.zeros(n)?.into_raw(),
                ema: d.zeros(n)?.into_raw(),
                hw: d.zeros(d.act_len(n))?.into_raw(),
                decay: false,
            });
        }
        Ok(())
    }
    /// Two zero-initialised scalars read from the gated features, for training only.
    /// Each has a Huber loss with delta one on `change / 64`, times `weight`. Their
    /// gradient reaches the trunk and never the spread readout. No checkpoint holds them.
    pub fn enable_scalar_heads(&mut self, weight: f32, lr_scale: f32) -> Res<()> {
        if !(weight.is_finite() && weight > 0. && lr_scale.is_finite() && lr_scale > 0.) {
            return Err("invalid scalar head weight or learning rate scale".into());
        }
        self.enable_change_heads()?;
        self.scalar_weight = weight;
        self.scalar_lr_scale = lr_scale;
        Ok(())
    }
    /// Diagnostic only. Unclipped gradient norms on the gated layer, in loss units:
    /// the main loss alone, then the scalar heads alone.
    pub fn scalar_gradient_norms(&self, rows: &[LeafCriticInput], labels: &[ReturnLabel]) -> Res<(f32, f32)> {
        if self.change_head.is_none() {
            return Err("scalar heads are not enabled".into());
        }
        let targets: Vec<_> = rows.iter().map(|_| LeafTarget { spread: 0, reply: None, reply2: None }).collect();
        let mut plain = labels.to_vec();
        for label in &mut plain {
            label.change = [None; 2];
        }
        let all = self.return_gradient(rows, &targets, labels, rows.len(), 0)?;
        let main = self.return_gradient(rows, &targets, &plain, rows.len(), 0)?;
        let c = self.net.spec.width;
        let end = all.len().checked_sub(2 * (c + 1) + c * OUTPUTS).ok_or("unexpected gradient layout")?;
        let start = end.checked_sub((c + SIDE) * 2 * c).ok_or("unexpected gradient layout")?;
        if main.len() != all.len() {
            return Err("unexpected gradient layout".into());
        }
        let norm = |v: &mut dyn Iterator<Item = f32>| v.map(|x| f64::from(x).powi(2)).sum::<f64>().sqrt() as f32;
        Ok((
            norm(&mut main[start..end].iter().copied()),
            norm(&mut all[start..end].iter().zip(&main[start..end]).map(|(a, b)| a - b)),
        ))
    }
    /// Physical batch for the backward pass. AdamW, clipping and EMA still see
    /// one summed gradient per logical update, including complete sibling groups.
    pub fn set_return_batch_limit(&mut self, limit: usize) -> Res<()> {
        if !(4..=256).contains(&limit) { return Err("return batch limit must be 4..256".into()); }
        self.return_batch_limit = limit;
        Ok(())
    }
    /// Multiplies the common-world sibling contrast, whose own scale is a
    /// mean over the sibling roots of a logical batch. One by default.
    pub fn set_sibling_weight(&mut self, weight: f32) -> Res<()> {
        if !(weight.is_finite() && (0. ..=1000.).contains(&weight)) {
            return Err("sibling weight must be 0..1000".into());
        }
        self.sibling_weight = weight;
        Ok(())
    }
    pub fn enqueue_returns(
        &mut self,
        rows: &[LeafCriticInput],
        targets: &[LeafTarget],
        returns: &[ReturnLabel],
        lr: f32,
    ) -> Res<()> {
        if !self.is_v2() || returns.len() != rows.len() || returns.is_empty() {
            return Err("return labels require one row each on LeafV2".into());
        }
        for (i, t) in returns.iter().enumerate() {
            if !t.location.is_finite()
                || t.pmf.iter().any(|&v| !v.is_finite() || v < 0.)
                || (t.pmf.iter().sum::<f32>() - 1.).abs() > 1e-4
                || t.change.iter().flatten().any(|v| !v.is_finite())
            {
                return Err("invalid return distribution".into());
            }
            if let Some((mp, weight)) = t.searched {
                if !(0. ..=1.).contains(&mp) || !weight.is_finite() || weight <= 0. || t.sibling.is_some() {
                    return Err("invalid searched value or precision".into());
                }
            }
            if let Some((start, n, mp)) = t.sibling {
                if !(2..=4).contains(&n)
                    || start > i
                    || i - start >= n
                    || start.checked_add(n).is_none_or(|end| end > returns.len())
                    || !(0. ..=1.).contains(&mp)
                    || returns[start..start + n]
                        .iter()
                        .any(|s| s.sibling.map(|(a, b, _)| (a, b)) != Some((start, n)))
                {
                    return Err("invalid searched sibling group".into());
                }
            }
        }
        self.enqueue_extended(rows, targets, Some(returns), lr)
    }
    fn enqueue_extended(
        &mut self,
        rows: &[LeafCriticInput],
        targets: &[LeafTarget],
        returns: Option<&[ReturnLabel]>,
        lr: f32,
    ) -> Res<()> {
        if !self.is_v2() {
            return self.train(rows, targets, lr);
        }
        if !(lr.is_finite() && lr >= 0.) {
            return Err("invalid learning rate".into());
        }
        let mut grads = match returns {
            Some(labels) if rows.len() > self.return_batch_limit =>
                self.accumulated_return_gradients(rows, targets, labels, self.return_batch_limit)?,
            _ => self.gradient_impl(rows, targets, None, false, returns)?,
        };
        let unscale = self.net.loss_scale().recip();
        if self.queued_clip.is_none() {
            self.queued_clip = Some(self.net.dev.zeros(1)?);
        }
        let factor = self.queued_clip.as_mut().unwrap();
        // The clip factor is set by the network's own gradient. The scalar heads'
        // readout gradient takes the same factor and leaves the norm alone.
        let aux = if returns.is_some() && self.change_head.is_some() {
            grads.pop()
        } else {
            None
        };
        self.net.dev.clip_on_stream(&grads, unscale, factor)?;
        self.unchecked_updates.set(true);
        self.net.apply_update(&grads, lr, unscale, Some(factor))?;
        if let (Some(g), Some(p)) = (aux, self.change_head.as_mut()) {
            let n = &self.net;
            Net::update_group(
                &n.dev,
                std::slice::from_mut(p),
                &[g],
                lr * self.scalar_lr_scale,
                1. / (1. - 0.9f32.powi(n.step)),
                1. / (1. - 0.999f32.powi(n.step)),
                n.ema.min((n.step - 1) as f32 / (n.step + 1) as f32),
                unscale,
                n.weight_decay,
                Some(factor),
            )?;
        }
        Ok(())
    }

    pub(super) fn gradients(
        &self,
        rows: &[LeafCriticInput],
        targets: &[LeafTarget],
    ) -> Res<Vec<Buf>> {
        self.gradients_with_probe(rows, targets, None, false)
    }
    pub(super) fn gradients_with_probe(&self, rows: &[LeafCriticInput], targets: &[LeafTarget],
        token_gradient: Option<&mut Vec<f32>>, pmf_only: bool) -> Res<Vec<Buf>> {
        self.gradient_impl(rows,targets,token_gradient,pmf_only,None)
    }
    pub(super) fn accumulated_return_gradients(&self, rows: &[LeafCriticInput],
        targets: &[LeafTarget], labels: &[ReturnLabel], limit: usize) -> Res<Vec<Buf>> {
        let n = rows.len();
        if n == 0 || n > 256 || labels.len() != n || targets.len() != n {
            return Err("invalid logical return batch".into());
        }
        let roots = labels.iter().enumerate()
            .filter(|(i, label)| label.sibling.is_some_and(|(start, _, _)| start == *i)).count();
        let mut sum: Option<Vec<Buf>> = None;
        let mut first = 0;
        while first < n {
            let mut end = (first + limit).min(n);
            if end < n && let Some((group, _, _)) = labels[end].sibling {
                end = group;
            }
            if end <= first { return Err("sibling group exceeds physical batch".into()); }
            let mut part = labels[first..end].to_vec();
            for label in &mut part {
                if let Some((group, _, _)) = &mut label.sibling { *group -= first; }
            }
            let grads = self.gradient_normalized(&rows[first..end], &targets[first..end], None,
                false, Some(&part), n, roots)?;
            if let Some(total) = &mut sum {
                let d = &self.net.dev;
                for (dst, src) in total.iter_mut().zip(&grads) {
                    let len = dst.len();
                    launch!(d, "accumulate", threads(len), &(len as i32), src, dst);
                }
            } else {
                sum = Some(grads);
            }
            first = end;
        }
        sum.ok_or_else(|| "empty logical return batch".into())
    }

    /// Diagnostic only. The unclipped gradient of one physical part of a
    /// logical return batch, in loss units, flattened in parameter order.
    /// Parts of the same logical batch add up to the gradient AdamW receives
    /// before clipping, so a caller can separate the loss terms by rows.
    pub fn return_gradient(&self, rows: &[LeafCriticInput], targets: &[LeafTarget],
        labels: &[ReturnLabel], logical_rows: usize, logical_roots: usize) -> Res<Vec<f32>> {
        self.check_updates()?;
        if rows.is_empty() || labels.len() != rows.len() || logical_rows < rows.len() {
            return Err("invalid gradient part".into());
        }
        let grads = self.gradient_normalized(rows, targets, None, false, Some(labels),
            logical_rows, logical_roots)?;
        let unscale = self.net.loss_scale().recip();
        let mut flat = Vec::new();
        for g in &grads {
            flat.extend(self.net.dev.read(g)?.into_iter().map(|v| v * unscale));
        }
        Ok(flat)
    }

    pub(super) fn gradient_impl(&self,rows:&[LeafCriticInput],targets:&[LeafTarget],
        token_gradient:Option<&mut Vec<f32>>,pmf_only:bool,returns:Option<&[ReturnLabel]>)->Res<Vec<Buf>> {
        let roots = returns.map_or(0, |labels| labels.iter().enumerate()
            .filter(|(i,t)| t.sibling.is_some_and(|(start,_,_)|start==*i)).count());
        self.gradient_normalized(rows, targets, token_gradient, pmf_only, returns, rows.len(), roots)
    }

    fn gradient_normalized(&self,rows:&[LeafCriticInput],targets:&[LeafTarget],
        token_gradient:Option<&mut Vec<f32>>,pmf_only:bool,returns:Option<&[ReturnLabel]>,
        logical_rows:usize, logical_roots:usize)->Res<Vec<Buf>> {
        let b = rows.len();
        if targets.len() != b
            || targets
                .iter()
                .flat_map(|t| [t.reply.as_ref(), t.reply2.as_ref()]).flatten()
                .any(|(s, p)| *p < 0 || s.iter().any(|&v| v > 1))
        {
            return Err("invalid leaf targets or learning rate".into());
        }
        let f = self.forward(rows, b, true)?;
        let d = &self.net.dev;
        let heads = self.net.spec.reply_heads();
        let labels = d.scratch.pack(&d.stream, b * LABELS * heads, |dst| {
            for (i, row) in dst.chunks_exact_mut(LABELS).enumerate() {
                let t = &targets[i % b];
                let reply = if i < b { &t.reply } else { &t.reply2 };
                row[0] = (t.spread.clamp(-129, 129) + 129) as f32;
                row[1] = t.spread as f32;
                row[2] = reply.as_ref().map_or(-1., |(_, score)| *score as f32);
                if let Some((squares, _)) = reply {
                    for (y, &v) in row[3..].iter_mut().zip(squares) {
                        *y = f32::from(v);
                    }
                } else {
                    row[3..].fill(0.);
                }
            }
        })?;
        let c = self.net.spec.width;
        let v2 = self.is_v2();
        let k = c + if v2 { SIDE } else { EXTRA };
        let params = self.parameters();
        let scale = self.net.loss_scale() / logical_rows as f32;
        let mut mp = d.alloc(b)?;
        let mut dy = d.alloc(b * OUTPUTS)?;
        let none = 0u64;
        launch!(
            d,
            "leaf_pmf",
            warps(b),
            &(b as i32),
            &i32::from(self.is_v2()),
            &f.logits,
            &f.extra,
            &labels,
            &scale,
            &mut mp,
            &none,
            &mut dy
        );
        if pmf_only {
            let mut only = d.alloc(dy.len())?;
            launch!(d,"leaf_pmf_only",threads(dy.len()),&(dy.len() as i32),&dy,&mut only);
            dy = only;
        }
        if let Some(returns)=returns {
            let soft=d.scratch.pack(&d.stream,b*OUTPUTS,|dst|{
                for (p,t) in dst.chunks_exact_mut(OUTPUTS).zip(returns) {
                    p[..BINS].copy_from_slice(&t.pmf); p[BINS]=t.location;
                }
            })?;
            let groups=d.scratch.pack(&d.stream,b*3,|dst|{
                for (p,t) in dst.chunks_exact_mut(3).zip(returns) {
                    if let Some((mp, weight)) = t.searched {
                        p.copy_from_slice(&[weight, -1., mp]);
                    } else {
                        let (i,n,mp)=t.sibling.unwrap_or((0,0,0.));
                        p.copy_from_slice(&[i as f32,n as f32,mp]);
                    }
                }
            })?;
            let mut out=d.alloc(b)?;
            let contrast_scale=self.sibling_weight*logical_rows as f32/logical_roots.max(1) as f32;
            launch!(d,"leaf_return_back",warps(b),&f.logits,&f.extra,&labels,&soft,&groups,&mp,
                &scale,&contrast_scale,&mut out,&mut dy);
        }
        let (width, readout) = match &f.mlp {
            Some((_, gated)) => (c, Op::Act(gated)),
            None => (k, Op::Real(&f.pooled)),
        };
        let g = d.mm(width, b, OUTPUTS, true, false, readout, Op::Real(&dy), 1.)?;
        let mut dx = d.mm(
            b,
            OUTPUTS,
            width,
            false,
            true,
            Op::Real(&dy),
            Op::Weight(params.last().unwrap()),
            1.,
        )?;
        let change_gradient=if let (Some(params),Some(targets))=(&self.change_head,returns) {
            let hidden=&f.mlp.as_ref().unwrap().1;
            let y=d.scratch.pack(&d.stream,2*b,|dst|{
                for (p,t) in dst.chunks_exact_mut(2).zip(targets) {p.copy_from_slice(&t.change.map(|v|v.unwrap_or(f32::NAN)));}
            })?;
            let mut delta=d.alloc(2*b)?;
            let mut dw=d.alloc(params.w.len())?;
            let weighted = scale * self.scalar_weight;
            launch!(d,"leaf_change_delta",warps(2*b),&(c as i32),hidden,&params.w,&y,&weighted,&mut delta);
            launch!(d,"leaf_change_weights",warps(dw.len()),&(b as i32),&(c as i32),hidden,&delta,&mut dw);
            launch!(d,"leaf_change_hidden",threads(b*c),&((b*c) as i32),&(c as i32),&delta,&params.w,&mut dx);
            Some(dw)
        } else {None};
        let (mut dp, mlp_grad) = if let Some((up, _)) = &f.mlp {
            let mut du = d.act(b * 2 * c)?;
            launch!(
                d,
                "gate_back",
                threads(b * c),
                &((b * c) as i32),
                &(c as i32),
                up,
                &dx,
                &mut du
            );
            let dw = d.mm(
                k,
                b,
                2 * c,
                true,
                false,
                Op::Real(&f.pooled),
                Op::Act(&du),
                1.,
            )?;
            let dp = d.mm(
                b,
                2 * c,
                k,
                false,
                true,
                Op::Act(&du),
                Op::Weight(&params[3]),
                1.,
            )?;
            (dp, Some(dw))
        } else {
            (dx, None)
        };
        let mut dn = d.alloc(b * 225 * c)?;
        let keys: &Raw = f.queries.as_ref().map_or(&params[1].w, |q| &**q);
        let aux = &params[2].w;
        let mut da = d.alloc(b * heads * 226)?;
        let tile = |blocks: usize| LaunchConfig {
            grid_dim: (blocks as u32,1,1), block_dim: (256,1,1), shared_mem_bytes: 0,
        };
        let tiled_aux = d.packed_ops && v2;
        if tiled_aux {
            launch!(d,"leaf_aux_tile",tile((b*226).div_ceil(8)),&(heads as i32),&(b as i32),
                &(c as i32),&(k as i32),&f.trunk.normed,&f.pooled,aux,&labels,&scale,
                &self.placement_weight,&mut da);
        } else {
            launch!(d,"leaf_aux_back",warps(b*heads*226),&(heads as i32),&(b as i32),
                &(c as i32),&(k as i32),&f.trunk.normed,&f.pooled,aux,&labels,&scale,
                &self.placement_weight,&mut da);
        }
        if v2 && self.norm_interval != 0 && self.net.step as usize % self.norm_interval == 0 {
            let mut pmf = d.alloc(dy.len())?;
            launch!(d,"leaf_pmf_only",threads(dy.len()),&(dy.len() as i32),&dy,&mut pmf);
            let token_norms_squared = |output: &Raw| -> Res<Vec<f32>> {
                let dh = d.mm(b,OUTPUTS,c,false,true,Op::Real(output),Op::Weight(params.last().unwrap()),1.)?;
                let mut du = d.act(b*2*c)?;
                let up = &f.mlp.as_ref().unwrap().0;
                launch!(d,"gate_back",threads(b*c),&((b*c) as i32),&(c as i32),up,&dh,&mut du);
                let pmf_dp = d.mm(b,2*c,k,false,true,Op::Act(&du),Op::Weight(&params[3]),1.)?;
                let mut norms = d.zeros(3)?;
                launch!(d,"leaf_head_norms",warps(b*225*(c/32)),&(heads as i32),&(c as i32),&(k as i32),
                    &f.trunk.normed,&f.pooled,&pmf_dp,&f.attention,keys,aux,&da,
                    &self.net.loss_scale().recip(),&mut norms);
                d.read(&norms)
            };
            let norms = token_norms_squared(&pmf)?;
            eprintln!("leaf_token_l2 step={} pmf={} place={} score={}", self.net.step,
                norms[0].sqrt(), norms[1].sqrt(), norms[2].sqrt());
            if self.split_loss_probe && returns.is_none() {
                let mut ce = d.alloc(dy.len())?;
                let mut brier = d.alloc(dy.len())?;
                launch!(d,"leaf_split_loss",warps(b),&f.logits,&f.extra,&labels,&mp,&dy,
                    &scale,&mut ce,&mut brier);
                let ce2 = token_norms_squared(&ce)?[0];
                let brier2 = token_norms_squared(&brier)?[0];
                eprintln!("leaf_value_token_l2 step={} spread_ce={} mp_brier={}",
                    self.net.step, ce2.sqrt(), brier2.sqrt());
            }
        }
        launch!(
            d,
            "leaf_score_back",
            threads(b * c),
            &(heads as i32),
            &((b * c) as i32),
            &(c as i32),
            &(k as i32),
            &da,
            aux,
            &mut dp
        );
        let mut ds = d.alloc(b * 225 * (c / 32))?;
        launch!(
            d,
            "leaf_token_back",
            warps(ds.len()),
            &(heads as i32),
            &(c as i32),
            &(k as i32),
            &i32::from(v2),
            &f.trunk.normed,
            &dp,
            &f.pooled,
            &f.attention,
            keys,
            aux,
            &da,
            &mut ds,
            &mut dn
        );
        if let Some(tokens) = token_gradient { *tokens = d.read(&dn)?; }
        let mut dkeys = d.alloc(if v2 { b * c } else { c })?;
        let mut daux = d.alloc(2 * heads * (c + 1))?;
        if tiled_aux {
            let cols = daux.len();
            let mut partial = d.alloc(b*cols)?;
            launch!(d,"leaf_readout_tile",tile(b*(c/32+1)*heads),&(heads as i32),&(c as i32),
                &(k as i32),&f.trunk.normed,&f.pooled,&ds,&da,&mut dkeys,&mut partial);
            launch!(d,"sum_columns",warps(cols),&(b as i32),&(cols as i32),&partial,&mut daux);
        } else {
            launch!(d,"leaf_readout_back",warps((c+1)*heads),&(heads as i32),&(b as i32),
                &(c as i32),&(k as i32),&i32::from(v2),&f.trunk.normed,&f.pooled,
                &ds,&da,&mut dkeys,&mut daux);
        }
        let dkeys = if v2 {
            if !tiled_aux {
                launch!(d,"leaf_query_back",warps(b*c),&(c as i32),&f.trunk.normed,&ds,&mut dkeys);
            }
            d.mm(
                SIDE,
                b,
                c,
                true,
                false,
                Op::Real(f.side.as_ref().unwrap()),
                Op::Real(&dkeys),
                1.,
            )?
        } else {
            dkeys
        };
        let (mut grads, stem) = self.net.backward_tokens(f.trunk, &f.context, &dn)?;
        let stem = stem.ok_or("missing private stem derivative")?;
        grads.push(d.mm(
            EXTRA,
            b,
            c,
            true,
            false,
            Op::Real(&f.extra),
            Op::Real(&stem),
            1.,
        )?);
        grads.extend([dkeys, daux]);
        grads.extend(mlp_grad);
        grads.push(g);
        grads.extend(change_gradient);
        Ok(grads)
    }
}

/// Each device slot owns its pinned return buffer until the race retires it.
/// Sparse submits use power-of-two shapes to bound padding and workspace shapes.
pub struct LeafSlots {
    model: LeafCritic,
    batch: usize,
    output: [workspace::Pinned<f32>; 2],
    lengths: [usize; 2],
    waiter: crate::event_wait::Waiter,
    notices: [Option<crate::event_wait::Notice>; 2],
    allocation_trace: bool,
    profile_full_submission: bool,
    clock_marks: Option<[CudaEvent; 2]>,
    #[cfg(feature = "search-profile")]
    after_upload: [CudaEvent; 2],
    timed_slot: [bool; 2],
    pub collected_device_us: u64,
    pub timed_batches: u64,
    fixed_shape: bool,
    /// Whether a CUDA error asks Windows for a display-driver reset, which
    /// can take over 2 seconds.
    pub explain_resets: bool,
}
fn submission_size(rows: usize, capacity: usize) -> Res<usize> {
    if rows == 0 || rows > capacity {
        return Err("invalid spatial leaf submission length".into());
    }
    Ok(rows.next_power_of_two())
}

impl LeafSlots {
    pub fn new(model: LeafCritic, batch: usize) -> Res<Self> {
        model.check_updates()?;
        if !matches!(batch, 128 | 256) {
            return Err("leaf batch must be 128 or 256".into());
        }
        let stream = &model.net.dev.stream;
        let output = [
            workspace::Pinned::new(stream, batch, 0)?,
            workspace::Pinned::new(stream, batch, 0)?,
        ];
        let clock_marks = if std::env::var("CRAB_CLOCKED_TRACE").as_deref() == Ok("1") {
            let mark = || stream.context().new_event(Some(sys::CUevent_flags::CU_EVENT_DEFAULT)).map_err(err);
            Some([mark()?, mark()?])
        } else { None };
        Ok(Self {
            #[cfg(feature = "search-profile")]
            after_upload: [
                stream.context().new_event(Some(sys::CUevent_flags::CU_EVENT_DEFAULT)).map_err(err)?,
                stream.context().new_event(Some(sys::CUevent_flags::CU_EVENT_DEFAULT)).map_err(err)?,
            ],
            clock_marks, timed_slot: [false; 2], collected_device_us: 0, timed_batches: 0,
            model,
            batch,
            output,
            lengths: [0; 2],
            waiter: crate::event_wait::Waiter::start()?,
            notices: [None, None],
            profile_full_submission: false,
            fixed_shape: false,
            explain_resets: true,
            allocation_trace: std::env::var_os("CRAB_LEAF_ALLOC_TRACE").is_some(),
        })
    }
    /// Use the same physical CUDA shape for solo and coalesced submissions.
    pub fn use_fixed_shape(&mut self) { self.fixed_shape = true; }

    /// Return the full leaf distribution at the same physical shape as scalar search.
    pub fn predict_distributions(&self, rows: &[LeafCriticInput]) -> Res<Vec<LeafPrediction>> {
        let natural = submission_size(rows.len(), self.batch)?;
        let b = if self.fixed_shape { self.batch } else { natural };
        self.model.predict_shape(rows, b).map_err(|e| self.device_error("distribution", rows.len(), b, e))
    }

    fn device_error(&self, site: &str, live: usize, physical: usize, error: String) -> String {
        let d = &self.model.net.dev;
        let reset = cfg!(windows) && self.explain_resets && error.contains("CUDA_ERROR") && {
            // The incident's recovery event arrived just after the CUDA error.
            // Query only on failure, and preserve the original error in every case.
            let recent_reset = || std::process::Command::new("wevtutil").args(["qe", "System",
                "/q:*[System[Provider[@Name='Display'] and EventID=4101 and TimeCreated[timediff(@SystemTime) <= 10000]]]",
                "/rd:true", "/c:1", "/f:xml"]).output().ok().is_some_and(|o|
                    o.status.success() && String::from_utf8_lossy(&o.stdout).contains("nvlddmkm"));
            recent_reset() || {
                std::thread::sleep(std::time::Duration::from_secs(2));
                recent_reset()
            }
        };
        let status = if reset { "device reset observed" } else { "device error" };
        let (kernel, grid, block) = d.last_kernel.get();
        let (gemm, pointers) = d.last_gemm.get();
        let memory = d.stream.context().mem_get_info();
        format!("{status} pid={} site={site} live={live} physical={physical} last_kernel={kernel} grid={grid:?} block={block:?} last_gemm_rkc={gemm:?} last_gemm_abc={pointers:x?} free_total_bytes={memory:?}: {error}", std::process::id())
    }

    /// Ignore pending returns from previous turns. A turn ending at its deadline
    /// can leave up to two submissions without a collected device duration.
    pub fn begin_turn_timing(&mut self) {
        self.timed_slot = [false; 2];
        self.collected_device_us = 0;
        self.timed_batches = 0;
    }

    pub fn profile_next_full_submission(&mut self) {
        self.profile_full_submission = true;
    }

    /// Reserve the shapes this scorer can submit. No output is exposed to search.
    pub fn prime_workspace(&mut self) -> Res<()> {
        // This scorer owns one immutable network and only accepts powers of
        // two up to its fixed capacity. Once primed, every inference shape is
        // reusable. OOM recovery still applies. Training keeps the LRU policy.
        let d = &self.model.net.dev;
        d.scratch.retain_fixed_shapes();
        d.packed_cells.retain_fixed_shapes();
        d.indices.retain_fixed_shapes();
        // Tensor sizes depend only on the network and physical batch.
        let row = LeafCriticInput {
            phase: RackPhase::PreRefill(86),
            cells: [[0; 3]; 225],
            ctx: [0.; 64],
            extra: [0.; EXTRA],
        };
        // Both pinned upload buffers must see the maximum size before cycling
        // down through the device workspace's power-of-two shapes. The cuDNN
        // convolution sizes its workspace on the same first, largest forward and
        // makes its descriptors for each shape on the way down.
        self.submit_shape(1, std::slice::from_ref(&row), self.batch)?;
        self.output[1].read()?;
        let smallest = if self.fixed_shape { self.batch } else { 1 };
        let mut size = self.batch;
        while size >= smallest {
            self.submit_shape(0, std::slice::from_ref(&row), size)?;
            self.output[0].read()?;
            size /= 2;
        }
        self.lengths = [0; 2];
        Ok(())
    }

    pub fn workspace_allocations(&self) -> usize {
        self.model.workspace_allocations()
    }
    /// Whether the inference 3x3 convolution runs through cuDNN, for a receipt.
    pub fn cudnn_conv(&self) -> bool {
        self.model.cudnn_conv()
    }
    /// The loaded cuDNN's version number and the convolutions run through it. None
    /// before the first forward that used it.
    pub fn cudnn_use(&self) -> Option<(usize, u64)> {
        self.model.net.cudnn_use()
    }

    /// Device milliseconds of every operation in one forward at physical shape `b`,
    /// in launch order. The slot is collected before returning.
    pub fn trace_forward(&mut self, rows: &[LeafCriticInput], b: usize) -> Res<Vec<(String, f32)>> {
        self.model.synchronize()?;
        self.model.net.trace(true)?;
        let result = self.submit_shape(0, rows, b);
        let trace = self.model.net.trace(false)?;
        result?;
        self.output[0].read()?;
        Ok(trace)
    }

    /// Submit at an explicit physical shape, bypassing the natural or fixed rule.
    pub fn submit_physical(&mut self, slot: usize, rows: &[LeafCriticInput], b: usize) -> Res<()> {
        self.submit_shape(slot, rows, b)
    }

    /// Used and total device bytes as the driver reports them. Under Windows
    /// WDDM this is the process's view, not the whole card.
    pub fn card_memory(&self) -> Res<(usize, usize)> {
        let (free, total) = self.model.net.dev.stream.context().mem_get_info().map_err(err)?;
        Ok((total - free, total))
    }
}
impl LeafCriticInput {
    /// A timing-only row with arbitrary valid contents. It is not a position.
    pub fn synthetic(seed: u64) -> Self {
        let mut state = seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1;
        let mut next = move || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        let mut cells = [[0u32; 3]; 225];
        for cell in &mut cells {
            let r = next();
            let tile = if r % 10 < 3 { 1 + (r >> 8) as u32 % 26 } else { 0 };
            *cell = [tile | ((r >> 16) as u32 & 0x1e00), (next() as u32) & 0x07ff_fffe, (next() as u32) & 0x07ff_fffe];
        }
        let unit = |v: u64| (v >> 40) as f32 / (1u64 << 24) as f32;
        let ctx = std::array::from_fn(|_| unit(next()) * 0.25);
        let extra = std::array::from_fn(|_| unit(next()) * 0.25);
        Self { phase: RackPhase::PreRefill(1 + (next() % 86) as u8), cells, ctx, extra }
    }
}
impl LeafSlots {
    fn submit_shape(&mut self, slot: usize, rows: &[LeafCriticInput], b: usize) -> Res<()> {
        let d = &self.model.net.dev;
        let stats = |d: &Device| [
            d.scratch.allocation_stats(),
            d.packed_cells.allocation_stats(),
            d.indices.allocation_stats(),
        ];
        let before = self.allocation_trace.then(|| stats(d));
        #[cfg(not(feature = "search-profile"))]
        let f = self.model.forward(rows, b, false)?;
        #[cfg(feature = "search-profile")]
        let f = self.model.forward_marked(rows, b, false,
            self.timed_slot[slot].then_some(&self.after_upload[slot]))?;
        let d = &self.model.net.dev;
        let mut mp = d.alloc(b)?;
        let none = 0u64;
        launch!(
            d,
            "leaf_pmf",
            warps(b),
            &(b as i32),
            &i32::from(self.model.is_v2()),
            &f.logits,
            &f.extra,
            &none,
            &0f32,
            &mut mp,
            &none,
            &none
        );
        self.output[slot].download(&d.stream, &mp)?;
        d.tick("download")?;
        if let Some(before) = before {
            let after = stats(d);
            if before != after {
                eprintln!("leaf_alloc physical={} live={} scratch={} scratch_evicted={} cells={} cells_evicted={} indices={} indices_evicted={}",
                    b,rows.len(),after[0][0]-before[0][0],after[0][1]-before[0][1],
                    after[1][0]-before[1][0],after[1][1]-before[1][1],after[2][0]-before[2][0],after[2][1]-before[2][1]);
            }
        }
        self.lengths[slot] = rows.len();
        Ok(())
    }
}
impl greedy::Scorer<LeafCriticInput> for LeafSlots {
    fn can_pack_by_shape(&self) -> bool { !self.fixed_shape }
    fn begin_turn_timing(&mut self) {
        LeafSlots::begin_turn_timing(self)
    }
    fn turn_device_timing(&self) -> (u64, u64) {
        (self.collected_device_us, self.timed_batches)
    }
    fn submit(&mut self, slot: usize, rows: &[LeafCriticInput]) -> Res<()> {
        if let Some(marks) = &self.clock_marks {
            marks[slot].record(&self.model.net.dev.stream).map_err(err)?;
            self.timed_slot[slot] = true;
        }
        let natural = submission_size(rows.len(), self.batch)?;
        let b = if self.fixed_shape { self.batch } else { natural };
        #[cfg(feature = "search-profile")]
        crab_core::search_profile::submitted(slot, rows.len(), b);
        if b == self.batch && std::mem::take(&mut self.profile_full_submission) {
            self.model.synchronize()?;
            self.model.net.profile(true);
            let result = self.submit_shape(slot, rows, b);
            for (op, seconds, calls) in self.model.net.profile(false) {
                eprintln!("leaf_op {op} seconds={seconds:.8} calls={calls}");
            }
            result
        } else {
            self.submit_shape(slot, rows, b).map_err(|e| self.device_error("submit", rows.len(), b, e))
        }
    }
    fn ready(&mut self, slot: usize) -> Res<bool> {
        self.output[slot]
            .completion()
            .try_is_complete()
            .map_err(err)
    }
    fn wait_ready(&mut self, slot: usize, until: Instant) -> Res<bool> {
        // Consume an existing notice after a timeout before reusing its event.
        if self.notices[slot].is_none() && self.ready(slot)? {
            return Ok(true);
        }
        self.waiter.wait(
            self.output[slot].completion(),
            &mut self.notices[slot],
            until,
        )
    }
    fn collect(&mut self, slot: usize, out: &mut Vec<f32>) -> Res<()> {
        let n = self.lengths[slot];
        let b = if self.fixed_shape { self.batch } else { n.next_power_of_two() };
        let values = self.output[slot].read().map_err(|e| self.device_error("collect", n, b, e))?;
        out.extend_from_slice(&values[..n]);
        if std::mem::take(&mut self.timed_slot[slot]) {
            let start = &self.clock_marks.as_ref().unwrap()[slot];
            let ms = start.elapsed_ms(self.output[slot].completion()).map_err(err)?;
            #[cfg(feature = "search-profile")]
            {
                let post = self.after_upload[slot].elapsed_ms(self.output[slot].completion()).map_err(err)?;
                crab_core::search_profile::collected(slot, ms, post, &values[..n]);
            }
            self.collected_device_us += (ms * 1000.).round() as u64;
            self.timed_batches += 1;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// FP16 sums are an inference setting. With every group on, the gradients of a
    /// training pass keep every bit, and the inference values change. Under
    /// tools/card_slot.py the test stops between steps when the stop file appears.
    #[test]
    #[ignore = "requires a coordinated CUDA slot"]
    fn fp16_sums_leave_training_gradients_untouched() -> Res<()> {
        let mut model = LeafCritic::new("w256;sq;c3,a,m,a,m,c3,a,m,a,g,m;leaf-v2-dual", 243, Precision::F16)?;
        let mut rows = Vec::new();
        let mut targets = Vec::new();
        for i in 0..4 {
            let mut row = LeafCriticInput {
                phase: RackPhase::PreRefill(34), cells: [[0;3];225], ctx: [0.;64], extra: [0.;EXTRA],
            };
            for (q, cell) in row.cells.iter_mut().enumerate() {
                *cell = [((q+i)%27) as u32, 2<<((q+i)%26), 2<<((2*q+i)%26)];
            }
            row.ctx[54]=34./86.;
            row.ctx[60]=1.;
            row.extra[0]=(i as f32-32.)/64.;
            row.extra[EXTRA-1]=1.;
            rows.push(row);
            let mut squares=[0;225];
            squares[i%225]=1;
            targets.push(LeafTarget {spread: (i as i32*7)%91-45,
                reply: Some((squares,24)), reply2: Some((diagonal(&squares),32))});
        }
        let stop = std::env::var_os("CRAB_CARD_STOP_FILE").map(std::path::PathBuf::from);
        let check = || match &stop {
            Some(path) if path.exists() => Err("stopped by the card slot guard".to_owned()),
            _ => Ok(()),
        };
        let none = Acc16::default();
        let all = Acc16 { up: true, qkv: true, conv: true };
        // A new critic has a zero readout. A few steps make its gradients reach the trunk.
        model.net.dev.acc16 = none;
        for _ in 0..6 {
            check()?;
            model.train(&rows, &targets, 3e-3)?;
        }
        let mut gradients = |groups| -> Res<Vec<Vec<f32>>> {
            check()?;
            model.net.dev.acc16 = groups;
            model.gradient_impl(&rows, &targets, None, false, None)?.iter().map(|g| model.net.dev.read(g)).collect()
        };
        let (reference, current) = (gradients(none)?, gradients(all)?);
        assert!(reference.len() == current.len() && reference.iter().flatten().any(|v| *v != 0.));
        for (tensor, (a, b)) in reference.iter().zip(&current).enumerate() {
            assert!(a.len() == b.len() && a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits()),
                "FP16 sums changed training gradient {tensor}");
        }
        // Every probability and the match-point value of each row.
        let mut values = |groups| -> Res<Vec<f32>> {
            check()?;
            model.net.dev.acc16 = groups;
            Ok(model.predict(&rows)?.iter().flat_map(|p| p.pmf.iter().copied().chain([p.mp])).collect())
        };
        let (wide, narrow) = (values(none)?, values(all)?);
        assert!(narrow.iter().all(|v| v.is_finite()));
        let differing = wide.iter().zip(&narrow).filter(|(x, y)| x.to_bits() != y.to_bits()).count();
        let worst = wide.iter().zip(&narrow).map(|(x, y)| (x - y).abs()).fold(0f32, f32::max);
        eprintln!("gradient tensors={} bit-identical, inference values={} differing={differing} max_abs={worst:e}",
            reference.len(), wide.len());
        assert!(differing > 0, "FP16 sums did not reach the inference forward");
        Ok(())
    }

    /// The clamp to [0, 1] once read a NaN as 0, a certain loss, which the
    /// search's range check accepts.
    #[test]
    #[ignore = "requires a coordinated CUDA slot"]
    fn a_nan_logit_reaches_the_host_as_a_nan() -> Res<()> {
        let model = LeafCritic::new("w256;sq;c3,a,m,a,m,c3,a,m,a,g,m;leaf-v2-dual", 243, Precision::F16)?;
        let d = &model.net.dev;
        let b = 4;
        let mut extra = vec![0f32; b * EXTRA];
        for row in extra.chunks_exact_mut(EXTRA) {
            row[125] = 24. / 64.;
        }
        let extra = d.stream.clone_htod(&extra).map_err(err)?;
        let logits: Vec<f32> = (0..b * OUTPUTS).map(|k| ((k % 11) as f32 - 5.) / 12.).collect();
        let mut broken = logits.clone();
        broken[OUTPUTS + 7] = f32::NAN;
        let none = 0u64;
        for v2 in [0i32, 1] {
            let points = |logits: &[f32]| -> Res<Vec<f32>> {
                let logits = d.stream.clone_htod(logits).map_err(err)?;
                let mut mp = d.alloc(b)?;
                launch!(d, "leaf_pmf", warps(b), &(b as i32), &v2, &logits, &extra, &none, &0f32, &mut mp, &none, &none);
                d.read(&mp)
            };
            let (clean, seen) = (points(&logits)?, points(&broken)?);
            assert!(clean.iter().all(|p| (0.0..=1.0).contains(p)), "{clean:?}");
            assert!(seen[1].is_nan(), "v2={v2}: {seen:?}");
            for r in [0, 2, 3] {
                assert_eq!(seen[r].to_bits(), clean[r].to_bits(), "v2={v2} row {r}");
            }
        }
        Ok(())
    }

    /// With the cuDNN convolution on, a primed scorer allocates nothing at any shape,
    /// in either slot or with both in flight. The filters also follow the weights
    /// through optimizer steps, which matters to a fit that validates in one process.
    #[test]
    #[ignore = "requires a coordinated CUDA slot"]
    fn cudnn_conv_keeps_the_workspace_and_follows_the_weights() -> Res<()> {
        use super::super::cudnn::{filter_layout, halves};
        use greedy::Scorer;
        let mut model = LeafCritic::new("w256;sq;c3,a,m,a,m,c3,a,m,a,g,m;leaf-v2-dual", 243, Precision::F16)?;
        let (mut rows, mut targets) = (Vec::new(), Vec::new());
        for i in 0..128 {
            let mut row = LeafCriticInput {
                phase: RackPhase::PreRefill(34), cells: [[0;3];225], ctx: [0.;64], extra: [0.;EXTRA],
            };
            for (q, cell) in row.cells.iter_mut().enumerate() {
                *cell = [((q+i)%27) as u32, 2<<((q+i)%26), 2<<((2*q+i)%26)];
            }
            row.ctx[54]=34./86.;
            row.ctx[60]=1.;
            row.extra[0]=(i as f32-32.)/64.;
            row.extra[EXTRA-1]=1.;
            rows.push(row);
            let mut squares=[0;225];
            squares[i%225]=1;
            targets.push(LeafTarget {spread: (i as i32*7)%91-45,
                reply: Some((squares,24)), reply2: Some((diagonal(&squares),32))});
        }
        let stop = std::env::var_os("CRAB_CARD_STOP_FILE").map(std::path::PathBuf::from);
        let check = || match &stop {
            Some(path) if path.exists() => Err("stopped by the card slot guard".to_owned()),
            _ => Ok(()),
        };
        let groups = model.net.dev.acc16;
        if !(groups.conv && model.net.dev.fused_norm) {
            return Err("the cuDNN convolution needs CRAB_RESIDUAL_NORM and the conv group of CRAB_LEAF_ACC16".into());
        }
        model.predict(&rows[..8])?;
        assert_eq!(model.net.dev.cudnn_calls(), 2, "two convolutions a forward");
        // Six steps move every weight. The filters made above are now out of date.
        for _ in 0..6 {
            check()?;
            model.train(&rows[..4], &targets[..4], 3e-3)?;
        }
        assert_eq!(model.net.dev.cudnn_calls(), 2, "a training forward reached cuDNN");
        let values = |model: &LeafCritic| -> Res<Vec<f32>> {
            check()?;
            Ok(model.predict(&rows[..8])?.iter().flat_map(|p| p.pmf.iter().copied().chain([p.mp])).collect())
        };
        let through_cudnn = values(&model)?;
        assert_eq!(model.net.dev.cudnn_calls(), 4);
        let c = model.net.spec.width;
        let mut filters = 0;
        for (index, p) in model.net.p.iter().enumerate() {
            let Some(filter) = model.net.dev.conv_filter_bits(index)? else { continue };
            let weight = halves(&model.net.dev.read(&p.hw)?);
            assert!(filter == filter_layout(&weight, 9 * c, c), "the filter of parameter {index} is not its trained weight");
            filters += 1;
        }
        assert_eq!(filters, 2);
        // Without the conv group the convolution is the gather and a product with FP32 sums.
        model.net.dev.acc16 = Acc16 { conv: false, ..groups };
        let wide = values(&model)?;
        assert_eq!(model.net.dev.cudnn_calls(), 4, "a convolution with FP32 sums reached cuDNN");
        let worst = |a: &[f32], b: &[f32]| a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0f32, f32::max);
        eprintln!("values={} cudnn_vs_fp32_sum_conv={:e}", wide.len(), worst(&through_cudnn, &wide));
        assert!(through_cudnn.iter().all(|v| v.is_finite()));
        // A loose sanity bound on probabilities and match points of a barely trained
        // critic. The element-by-element check is `cudnn_conv_matches_the_gathered_product`.
        assert!(worst(&through_cudnn, &wide) < 0.02, "the cuDNN forward left the FP32-sum values");

        model.net.dev.acc16 = groups;
        let mut slots = LeafSlots::new(model, 128)?;
        slots.prime_workspace()?;
        let before = slots.workspace_allocations();
        let calls = slots.model.net.dev.cudnn_calls();
        assert!(slots.model.net.dev.cudnn_allocations() >= 3, "a workspace and two filters");
        let mut out = Vec::new();
        for n in [1, 2, 3, 4, 5, 9, 17, 33, 64, 65, 100, 128, 1, 128] {
            check()?;
            slots.submit(0, &rows[..n])?;
            slots.submit(1, &rows[..n.div_ceil(2)])?;
            slots.collect(0, &mut out)?;
            slots.collect(1, &mut out)?;
        }
        assert_eq!(slots.model.net.dev.cudnn_calls(), calls + 14 * 2 * 2);
        assert_eq!(slots.workspace_allocations(), before, "an allocation after priming");
        assert!(out.iter().all(|v| v.is_finite()));
        eprintln!("cudnn (version, calls) {:?}, {} device allocations for cuDNN, {} in all, flat after priming",
            slots.cudnn_use(), slots.model.net.dev.cudnn_allocations(), before);
        Ok(())
    }

    /// Fixed arrays only. The optional price mode fences the same complete
    /// optimizer step that the trainer enqueues; it never saves weights.
    #[test]
    #[ignore = "requires a coordinated CUDA slot"]
    fn w256_warm_training_workspace() -> Res<()> {
        let price = std::env::var("CRAB_PRICE_KERNEL_STEP").as_deref() == Ok("1");
        let batch = if price { 128 } else { 4 };
        let spec = "w256;sq;c3,a,m,a,m,c3,a,m,a,g,m;leaf-v2-dual";
        let mut model = LeafCritic::new(spec, 243, Precision::F16)?;
        let mut rows = Vec::new();
        let mut targets = Vec::new();
        for i in 0..batch {
            let mut row = LeafCriticInput {
                phase: RackPhase::PreRefill(34), cells: [[0;3];225], ctx: [0.;64], extra: [0.;EXTRA],
            };
            for (q, cell) in row.cells.iter_mut().enumerate() {
                *cell = [((q+i)%27) as u32, 2<<((q+i)%26), 2<<((2*q+i)%26)];
            }
            row.ctx[54]=34./86.;
            row.ctx[60]=1.;
            row.extra[0]=(i as f32-32.)/64.;
            row.extra[EXTRA-1]=1.;
            rows.push(row);
            let mut squares=[0;225];
            squares[i%225]=1;
            targets.push(LeafTarget {spread: (i as i32*7)%91-45,
                reply: Some((squares,24)), reply2: Some((diagonal(&squares),32))});
        }
        for _ in 0..4 { model.enqueue_train(&rows,&targets,0.)?; }
        model.synchronize()?;
        let before=model.workspace_allocations();
        let steps=if price { 32 } else { 3 };
        let start=Instant::now();
        for _ in 0..steps { model.enqueue_train(&rows,&targets,0.)?; }
        model.synchronize()?;
        assert_eq!(model.workspace_allocations(),before,"post-warm training allocations");
        if price {
            eprintln!("kernel_step batch={batch} steps={steps} steps_s={} warm_allocations=0",
                steps as f64/start.elapsed().as_secs_f64());
        } else {
            use greedy::Scorer;
            let mut slots=LeafSlots::new(model,128)?;
            let mut values=Vec::new();
            for pass in 0..2 {
                let before=slots.workspace_allocations();
                for n in [1,2,4,3] {
                    slots.submit(0,&rows[..n])?;
                    slots.collect(0,&mut values)?;
                }
                if pass==1 { assert_eq!(slots.workspace_allocations(),before); }
            }
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires CRAB_KWG and CRAB_KLV English NWL23"]
    fn empty_six_ply_leaf_contains_both_real_racks() {
        use crab_core::{
            Seat,
            klv::Klv,
            player::{View, cutoff, static_choice},
            referee,
        };
        use std::time::{Duration, Instant};

        // Use the six-ply playing search and packed scorer interface. No
        // network is needed to check the ABI at the point of submission.
        #[derive(Default)]
        struct Inspect {
            pending: [Vec<f32>; 2],
            empty: usize,
        }
        impl greedy::Scorer<(bool, f32)> for Inspect {
            fn can_pack_by_shape(&self) -> bool { true }
            fn submit(&mut self, slot: usize, rows: &[(bool, f32)]) -> Res<()> {
                assert!(self.pending[slot].is_empty());
                for &(empty, mp) in rows {
                    self.empty += usize::from(empty);
                    self.pending[slot].push(mp);
                }
                Ok(())
            }
            fn ready(&mut self, _: usize) -> Res<bool> { Ok(true) }
            fn collect(&mut self, slot: usize, out: &mut Vec<f32>) -> Res<()> {
                out.append(&mut self.pending[slot]);
                Ok(())
            }
        }

        let load = |name| std::fs::read(std::env::var(name).unwrap()).unwrap();
        let lex = Kwg::from_bytes(&load("CRAB_KWG")).unwrap();
        let klv = Klv::from_bytes(&load("CRAB_KLV")).unwrap();
        let mut game = referee::Referee::new(73);
        let mut first = true;
        let view = loop {
            let obs = game.observation(if first { Seat::First } else { Seat::Second });
            let view = View::of(&obs);
            assert!(obs.bag_size >= 8);
            if obs.bag_size <= 14 { break view; }
            let mv = static_choice(&lex, &klv, &view);
            let action = referee::Action::try_from(mv.action).unwrap();
            assert_eq!(game.play(action, |w| lex.contains_word(w)), Ok(mv.score));
            first = !first;
        };
        let pool = rayon::ThreadPoolBuilder::new().num_threads(2).build().unwrap();
        let mut slots = greedy::Slots::new(Inspect::default());
        slots.paired_stopping = true;
        greedy::search_fixed_halving(
            &lex, &klv, &view, cutoff::deep_candidates(&lex, &klv, &view),
            73, Instant::now() + Duration::from_secs(60), 3072, &pool,
            greedy::Horizon::Six, 128, greedy::Valuation::ModelWithEmptyLeaves,
            &mut slots, &cutoff::PipelineTiming::default(), |row| {
                assert!(!row.public_choice);
                if row.bag == 0 {
                    // Ply six was played by the root opponent. The root
                    // player moves next and can account for every unseen tile.
                    let [opponent, next] = row.kept;
                    let input = LeafCriticInput::from_leaf(row);
                    assert!(known_empty_racks(row.board, &row.kept));
                    assert_eq!(row.unassigned, [0; 27]);
                    assert_eq!(input.phase, RackPhase::EmptyAfterRefill);
                    assert_eq!(input.ctx[..27], next.map(|n| f32::from(n) / 7.));
                    assert_eq!(input.ctx[27..54], [0.; 27]);
                    assert_eq!(input.extra[1..28], opponent.map(|n| f32::from(n) / 7.));
                }
                (row.bag == 0, row.native_mp)
            },
        ).unwrap();
        assert!(slots.scorer().empty > 0);
    }

    #[test]
    fn empty_inventory_counts_assigned_blanks_as_physical_blanks() {
        let mut racks = [[0; 27]; 2];
        racks[0][16] = 1;
        racks[1][18] = 1;
        let mut tiles = crab_core::referee::DISTRIBUTION;
        tiles[16] -= 1;
        tiles[18] -= 1;
        let mut board = [0; 225];
        let mut q = 0;
        for (face, count) in tiles.into_iter().enumerate() {
            for _ in 0..count {
                board[q] = if face == 26 {
                    128 | 1
                } else {
                    (face + 1) as u8
                };
                q += 1;
            }
        }
        assert!(known_empty_racks(&board, &racks));
        assert!(known_empty_racks(&diagonal(&board), &racks));
        board[q - 1] = 1;
        assert!(!known_empty_racks(&board, &racks));
        // Restored guard: prior_matches_native_last_mover_odds_at_phase_centers
        {
                for bag in [0, 4, 19, 58, 86] {
                    let [width, shift] = prior_parameters(bag);
                    assert!(shift < 0.);
                    for margin in [-60., 0., 33.] {
                        let log_odds = (margin + 64. * f64::from(shift)) / (64. * f64::from(width));
                        let mp = 1. / (1. + (-log_odds).exp());
                        let native =
                            crab_core::player::match_expectation::value(margin, bag as usize, 1, false);
                        assert!((mp - native).abs() < 1e-6);
                    }
                }
                for bag in 1..=86 {
                    assert!(prior_parameters(bag)[0] >= prior_parameters(bag - 1)[0]);
                }
        }

    }

    #[test]
    fn sparse_submissions_bound_padding_at_every_supported_length() {
        for capacity in [128, 256] {
            for rows in 1..=capacity {
                let physical = submission_size(rows, capacity).unwrap();
                assert!(physical >= rows && physical < 2 * rows && physical <= capacity);
                assert!(physical.is_power_of_two());
            }
            assert!(submission_size(0, capacity).is_err());
            assert!(submission_size(capacity + 1, capacity).is_err());
        }
    }

    #[test]
    #[ignore = "requires CRAB_KWG (NWL23)"]
    fn cross_checks_use_the_next_players_keep_in_both_orientations() {
        let lex =
            Kwg::from_bytes(&std::fs::read(std::env::var("CRAB_KWG").unwrap()).unwrap()).unwrap();
        let mut board = [0; 225];
        board[112..115].copy_from_slice(&[3, 1, 20]); // CAT across the center
        let mut kept = [[0; 27]; 2];
        kept[0][16] = 1; // Q left by the last mover
        kept[1][18] = 1; // next player's S
        let mut pool = [0; 27];
        pool[4] = 4;
        let prepared = Prepared::new(&lex, &board);
        let history = [LeafMove::Missing; 2];
        let input = LeafCriticInput::new(
            &prepared,
            &board,
            kept,
            pool,
            [50, 20],
            3,
            0,
            history,
            [2, 1],
            30.,
        );
        let transpose = LeafCriticInput::transposed(
            &lex,
            &board,
            kept,
            pool,
            [50, 20],
            3,
            0,
            history,
            [2, 1],
            30.,
        );
        let hook = 115;
        for (row, q) in [(input, hook), (transpose, hook % 15 * 15 + hook / 15)] {
            assert_eq!(row.ctx[..27], kept[1].map(|n| f32::from(n) / 7.));
            assert_eq!(row.ctx[27..54], pool.map(|n| f32::from(n) / 12.));
            assert_eq!(row.extra[1..28], kept[0].map(|n| f32::from(n) / 7.));
            assert_eq!(row.extra[0], 30. / 64.);
            assert_eq!(row.ctx[57], 30. / 100.);
            let features = reference::square_features(&Query {
                cells: row.cells,
                context: row.ctx,
            });
            for axis in 0..2 {
                let at = q * FEATURES + 96 + 26 * axis;
                assert_eq!(features[at + 18], f64::from(1f32 / 7.)); // S makes CATS
                assert_eq!(features[at + 16], 0.); // Q belongs to the last mover
            }
        }
    }
}
