//! CRABNET2 weights, optimizer state and the kernel sequence for one forward
//! or training step. See kernels2.cu.
//!
//! The dataset stays on the host as `Packed` records: exactly the arrays the
//! kernels read, about 26 KB per decision. Each step gathers its decisions into
//! one of two pinned staging slots, uploads them into per-batch device buffers
//! sized for the largest possible batch, and indexes them batch-locally, so
//! device memory does not grow with the corpus. `step` gathers the next batch on
//! the CPU while the current step runs on the GPU.
use super::data::Views;
use crate::data::Position;
use crab_core::movegen::Action;
use crab_inference::model::{D, SQUARES, board_code, physical_tiles};
use crab_inference::net2::{F, LAYER, Layout, spread_bin};
use cudarc::driver::sys::CUevent_flags;
use cudarc::driver::{CudaContext, CudaEvent, CudaFunction, CudaSlice, CudaStream, LaunchConfig, PinnedHostSlice, PushKernelArg};
use std::sync::Arc;
use std::time::Instant;

const ROW_WORDS: usize = 12;
const ROWS_PER_BLOCK: usize = 64;
const WEIGHT_CHUNK: usize = 1024;
const HEAT: usize = 2 * SQUARES;

const KERNELS: [&str; 19] = [
    "embed_fwd",
    "nbr_sum",
    "res_fwd",
    "mean_squares",
    "obs_fwd",
    "heat_fwd",
    "rows_fwd2",
    "softmax_grad",
    "quartet_grad",
    "match_grad",
    "heads_grad",
    "rows_back2",
    "obs_back",
    "heat_back",
    "mean_back",
    "layer_back_weights",
    "res_back_input",
    "embed_back",
    "adam2",
];

/// Outputs for one decision: the actor's policy logits and each seat's wdl,
/// spread and heat logits concatenated.
pub type Outputs = (Vec<f32>, [Vec<f32>; 2]);

/// Kernel inputs of every decision. Built once at load; legal moves are not kept.
#[derive(Default)]
pub struct Packed {
    codes: Vec<u8>,
    racks: Vec<u8>,
    feats: Vec<f32>,
    labels: Vec<u32>,
    heat: Vec<u8>,
    rows: Vec<u16>,
    row_start: Vec<u64>,
    chosen: Vec<u32>,
    actor: Vec<u8>,
    heat_labelled: Vec<[bool; 2]>,
    /// The played move is a policy target (Views::policy).
    policy: Vec<bool>,
}

impl Packed {
    pub fn push(&mut self, bins: usize, p: &Position, v: &Views) {
        if self.row_start.is_empty() {
            self.row_start.push(0);
        }
        self.codes.extend(p.board.iter().map(|&b| board_code(b) as u8));
        for seat in &v.seats {
            self.racks.extend(seat.rack);
            self.feats.extend(seat.x);
            self.labels.extend([seat.wdl() as u32, spread_bin(seat.spread, bins) as u32, u32::from(seat.heat.is_some()), 0]);
            self.heat.extend(seat.heat.unwrap_or([false; 225]).map(u8::from));
        }
        assert!(p.klv.is_empty() || p.klv.len() == p.moves.len(), "one static leave term per move");
        for (r, m) in p.moves.iter().enumerate() {
            let mut row = [0u16; ROW_WORDS];
            row[0] = m.score as u16;
            row[1] = (m.score >> 16) as u16;
            let tiles: Vec<u16> = match m.action {
                Action::Place(slots) => slots.into_iter().take_while(|&s| s != 0).collect(),
                Action::Exchange(_) => {
                    row[2] = 1;
                    physical_tiles(&m.action).into_iter().map(u16::from).collect()
                }
                Action::Pass => {
                    row[2] = 2;
                    Vec::new()
                }
            };
            row[3] = tiles.len() as u16;
            // Word 11: the static leave term in 1/128 points (net2::klv_term rounds to that).
            row[11] = (p.klv.get(r).copied().unwrap_or(0.0) * 128.0).round() as i16 as u16;
            row[4..4 + tiles.len()].copy_from_slice(&tiles);
            self.rows.extend(row);
        }
        self.row_start.push(self.row_start.last().unwrap() + p.moves.len() as u64);
        self.chosen.push(p.chosen as u32);
        self.actor.push(v.actor as u8);
        self.heat_labelled.push([v.seats[0].heat.is_some(), v.seats[1].heat.is_some()]);
        self.policy.push(v.policy);
    }

    /// Concatenates `parts` in order into exactly sized buffers, freeing each
    /// part as soon as it is copied.
    pub fn concat(parts: Vec<Packed>) -> Packed {
        let sum = |f: fn(&Packed) -> usize| parts.iter().map(f).sum::<usize>();
        let mut out = Packed {
            codes: Vec::with_capacity(sum(|p| p.codes.len())),
            racks: Vec::with_capacity(sum(|p| p.racks.len())),
            feats: Vec::with_capacity(sum(|p| p.feats.len())),
            labels: Vec::with_capacity(sum(|p| p.labels.len())),
            heat: Vec::with_capacity(sum(|p| p.heat.len())),
            rows: Vec::with_capacity(sum(|p| p.rows.len())),
            row_start: Vec::with_capacity(sum(|p| p.chosen.len()) + 1),
            chosen: Vec::with_capacity(sum(|p| p.chosen.len())),
            actor: Vec::with_capacity(sum(|p| p.chosen.len())),
            heat_labelled: Vec::with_capacity(sum(|p| p.chosen.len())),
            policy: Vec::with_capacity(sum(|p| p.chosen.len())),
        };
        for part in parts {
            out.append(part);
        }
        out
    }

    /// Appends `other`'s decisions after this one's, in order.
    pub fn append(&mut self, other: Packed) {
        if other.chosen.is_empty() {
            return;
        }
        let base = self.row_start.last().copied().unwrap_or(0);
        if self.row_start.is_empty() {
            self.row_start.push(0);
        }
        self.row_start.extend(other.row_start[1..].iter().map(|r| r + base));
        self.codes.extend(other.codes);
        self.racks.extend(other.racks);
        self.feats.extend(other.feats);
        self.labels.extend(other.labels);
        self.heat.extend(other.heat);
        self.rows.extend(other.rows);
        self.chosen.extend(other.chosen);
        self.actor.extend(other.actor);
        self.heat_labelled.extend(other.heat_labelled);
        self.policy.extend(other.policy);
    }

    pub fn len(&self) -> usize {
        self.chosen.len()
    }

    pub fn legal(&self, id: usize) -> usize {
        (self.row_start[id + 1] - self.row_start[id]) as usize
    }

    pub fn total_rows(&self) -> usize {
        self.row_start.last().copied().unwrap_or(0) as usize
    }

    /// Host bytes held.
    pub fn bytes(&self) -> usize {
        self.codes.len() + self.racks.len() + 4 * self.feats.len() + 4 * self.labels.len() + self.heat.len() + 2 * self.rows.len() + 8 * self.row_start.len() + 10 * self.chosen.len()
    }

    /// Most legal rows any batch of `n` decisions can hold.
    fn max_rows(&self, n: usize) -> usize {
        let mut counts: Vec<usize> = (0..self.len()).map(|i| self.legal(i)).collect();
        counts.sort_unstable_by(|a, b| b.cmp(a));
        counts.iter().take(n).sum()
    }
}

/// One batch gathered into pinned memory, plus its batch-local tables.
struct Staging {
    codes: PinnedHostSlice<u8>,
    racks: PinnedHostSlice<u8>,
    feats: PinnedHostSlice<f32>,
    labels: PinnedHostSlice<u32>,
    heat: PinnedHostSlice<u8>,
    rows: PinnedHostSlice<u16>,
    states: Vec<u32>,
    observers: Vec<u32>,
    actors: Vec<u32>,
    blocks: Vec<u32>,
    ids: Vec<usize>,
    n_rows: usize,
    /// Recorded after this slot's upload; the slot is rewritten only once it completes.
    uploaded: CudaEvent,
}

/// What one training step minimizes.
#[derive(Clone, Copy)]
pub enum Loss {
    /// Listwise policy, wdl, spread and heat losses with these weights.
    Heads([f32; 4]),
    /// For decisions with four rows and `set_quartets` targets, no head loss:
    /// `spread` weights the squared error between the centered policy logits
    /// and the centered spread targets; `outcome` weights the cross-entropy of
    /// the match logits against the expected match points.
    Quartet { spread: f32, outcome: f32 },
    /// For decisions with at most four rows and `set_outcomes` targets, no
    /// head or policy loss: `outcome` weights the mean cross-entropy of each
    /// row's match logit against its match points and, on two-row decisions,
    /// `difference` weights the cross-entropy of the difference of their
    /// match logits against the difference of their match points.
    Outcome { outcome: f32, difference: f32 },
}

/// Accumulated step timings. GPU phases come from CUDA events on the training stream.
#[derive(Clone, Copy, Debug, Default)]
pub struct Timing {
    pub steps: usize,
    pub decisions: usize,
    pub rows: usize,
    pub upload_bytes: usize,
    /// CPU time gathering batches into pinned memory, and how many of those
    /// gathers overlapped a running GPU step.
    pub gather_ms: f64,
    pub gathers_overlapped: usize,
    /// Host time blocked on the step's loss readback.
    pub wait_ms: f64,
    pub upload_ms: f64,
    pub forward_ms: f64,
    pub backward_ms: f64,
    pub adam_ms: f64,
    /// Host wall time inside `step`.
    pub step_ms: f64,
}

pub struct Trainer {
    stream: Arc<CudaStream>,
    k: Vec<CudaFunction>,
    name: String,
    l: Layout,
    /// Loss weights for policy, wdl, spread and heat.
    mix: [f32; 4],
    data: Arc<Packed>,
    max_batch: usize,
    max_rows: usize,
    steps: i32,
    staging: [Staging; 2],
    /// Staging slot holding the current batch.
    cur: usize,
    events: [CudaEvent; 5],
    pub timing: Timing,
    /// Rows and bytes of the last forward, counted into `timing` only by `step`.
    last_forward: (usize, usize),
    device_bytes: usize,
    w: CudaSlice<f32>,
    grad: CudaSlice<f32>,
    m: CudaSlice<f32>,
    v: CudaSlice<f32>,
    codes: CudaSlice<u8>,
    racks: CudaSlice<u8>,
    feats: CudaSlice<f32>,
    labels: CudaSlice<u32>,
    heat_targets: CudaSlice<u8>,
    rows: CudaSlice<u16>,
    logits: CudaSlice<f32>,
    row_grad: CudaSlice<f32>,
    states: CudaSlice<u32>,
    observers: CudaSlice<u32>,
    actors: CudaSlice<u32>,
    blocks: CudaSlice<u32>,
    policy_loss: CudaSlice<f32>,
    /// Four action targets per decision from `quartet_base` on, in logits.
    quartets: Vec<[f32; 4]>,
    /// Expected match points of the same actions.
    outcomes: Vec<[f32; 4]>,
    quartet_base: usize,
    quartet_targets: CudaSlice<f32>,
    outcome_targets: CudaSlice<f32>,
    match_logits: CudaSlice<f32>,
    match_grad: CudaSlice<f32>,
    match_loss: CudaSlice<f32>,
    head_loss: CudaSlice<f32>,
    /// Layer inputs then the final H; neighbour sums; ReLU outputs.
    h: Vec<CudaSlice<f32>>,
    nbr: Vec<CudaSlice<f32>>,
    relu: Vec<CudaSlice<f32>>,
    dh: [CudaSlice<f32>; 2],
    mean: CudaSlice<f32>,
    dmean: CudaSlice<f32>,
    /// Per observer: p1, p, query base, z, r, and the query gradient.
    p1: CudaSlice<f32>,
    p: CudaSlice<f32>,
    query: CudaSlice<f32>,
    z: CudaSlice<f32>,
    r: CudaSlice<f32>,
    dquery: CudaSlice<f32>,
    head: CudaSlice<f32>,
    dhead: CudaSlice<f32>,
}

fn grid(x: usize, y: usize, threads: usize) -> LaunchConfig {
    LaunchConfig { grid_dim: (x as u32, y as u32, 1), block_dim: (threads as u32, 1, 1), shared_mem_bytes: 0 }
}

fn layer_at(l: &Layout, layer: usize) -> (i32, i32, i32) {
    let at = l.trunk + layer * LAYER;
    (at as i32, (at + D * D) as i32, (at + 2 * D * D) as i32)
}

fn blocks_cap(max_rows: usize, max_batch: usize) -> usize {
    max_rows / ROWS_PER_BLOCK + max_batch
}

impl Trainer {
    pub fn new(l: Layout, weights: &[f32], data: Arc<Packed>, max_batch: usize, mix: [f32; 4]) -> Self {
        assert!(weights.len() == l.len && F == D && max_batch > 0 && data.len() > 0);
        let ctx = CudaContext::new(0).expect("CUDA device");
        let head_width = l.head_width();
        let mut src = format!("#define D {D}\n#define F {F}\n#define BINS {}\n#define HW {head_width}\n", l.bins);
        for (name, off) in [
            ("EMBED", l.embed),
            ("POSITION", l.position),
            ("WP1", l.wp1),
            ("BP1", l.bp1),
            ("WP2", l.wp2),
            ("BP2", l.bp2),
            ("PLACED", l.placed),
            ("EXCHANGED", l.exchanged),
            ("KIND", l.kind),
            ("WR", l.wr),
            ("WL", l.wl),
            ("WPQ", l.wpq),
            ("BQ", l.bq),
            ("LEAVE_V", l.leave_v),
            ("DUP_G", l.dup_g),
            ("ALPHA", l.alpha),
            ("WVG", l.wvg),
            ("WVP", l.wvp),
            ("BV", l.bv),
            ("WWDL", l.wwdl),
            ("BWDL", l.bwdl),
            ("WSP", l.wsp),
            ("BSP", l.bsp),
            ("WHEAT", l.wheat),
            ("BHEAT", l.bheat),
            ("MATCH_G", l.match_g),
            ("MATCH_M", l.match_m),
            ("MATCH_B0", l.match_b0),
            ("MATCH_BETA", l.match_beta),
            ("MATCH_LEAVE", l.match_leave),
            ("KLV_BETA", l.klv_beta),
        ] {
            src += &format!("#define OFF_{name} {off}\n");
        }
        src += include_str!("../kernels.cu");
        src += include_str!("../kernels2.cu");
        let module = ctx.load_module(cudarc::nvrtc::compile_ptx(src).expect("NVRTC compile")).expect("load module");
        let k = KERNELS.iter().map(|name| module.load_function(name).expect(name)).collect();

        // The requested capacity: `set_data` may bring larger data later.
        let max_rows = data.max_rows(max_batch);
        let stream = ctx.default_stream();
        let zeros = |n: usize| stream.alloc_zeros::<f32>(n).expect("device memory");
        let squares = max_batch * SQUARES * D;
        let seats = 2 * max_batch;
        let staging = || unsafe {
            Staging {
                codes: ctx.alloc_pinned_with_flags(max_batch * SQUARES, 0).unwrap(),
                racks: ctx.alloc_pinned_with_flags(seats * 27, 0).unwrap(),
                feats: ctx.alloc_pinned_with_flags(seats * F, 0).unwrap(),
                labels: ctx.alloc_pinned_with_flags(seats * 4, 0).unwrap(),
                heat: ctx.alloc_pinned_with_flags(max_batch * HEAT, 0).unwrap(),
                rows: ctx.alloc_pinned_with_flags(max_rows * ROW_WORDS, 0).unwrap(),
                states: Vec::new(),
                observers: Vec::new(),
                actors: Vec::new(),
                blocks: Vec::new(),
                ids: Vec::new(),
                n_rows: 0,
                uploaded: ctx.new_event(None).unwrap(),
            }
        };
        let event = || ctx.new_event(Some(CUevent_flags::CU_EVENT_DEFAULT)).unwrap();
        let mut t = Self {
            name: ctx.name().unwrap(),
            k,
            l,
            mix,
            data,
            max_batch,
            max_rows,
            steps: 0,
            staging: [staging(), staging()],
            cur: 0,
            events: std::array::from_fn(|_| event()),
            timing: Timing::default(),
            last_forward: (0, 0),
            device_bytes: 0,
            w: stream.clone_htod(weights).unwrap(),
            grad: zeros(l.len),
            m: zeros(l.len),
            v: zeros(l.len),
            codes: stream.alloc_zeros(max_batch * SQUARES).unwrap(),
            racks: stream.alloc_zeros(seats * 27).unwrap(),
            feats: zeros(seats * F),
            labels: stream.alloc_zeros(seats * 4).unwrap(),
            heat_targets: stream.alloc_zeros(max_batch * HEAT).unwrap(),
            rows: stream.alloc_zeros(max_rows * ROW_WORDS).unwrap(),
            logits: zeros(max_rows),
            row_grad: zeros(max_rows),
            states: stream.alloc_zeros(4 * max_batch).unwrap(),
            observers: stream.alloc_zeros(4 * seats).unwrap(),
            actors: stream.alloc_zeros(4 * max_batch).unwrap(),
            blocks: stream.alloc_zeros(4 * blocks_cap(max_rows, max_batch)).unwrap(),
            policy_loss: zeros(max_batch),
            quartets: Vec::new(),
            outcomes: Vec::new(),
            quartet_base: 0,
            quartet_targets: zeros(4 * max_batch),
            outcome_targets: zeros(4 * max_batch),
            match_logits: zeros(max_rows),
            match_grad: zeros(max_rows),
            match_loss: zeros(max_batch),
            head_loss: zeros(3 * seats),
            h: (0..=l.layers).map(|_| zeros(squares)).collect(),
            nbr: (0..l.layers).map(|_| zeros(squares)).collect(),
            relu: (0..l.layers).map(|_| zeros(squares)).collect(),
            dh: [zeros(squares), zeros(squares)],
            mean: zeros(max_batch * D),
            dmean: zeros(max_batch * D),
            p1: zeros(seats * D),
            p: zeros(seats * D),
            query: zeros(seats * D),
            z: zeros(seats * D),
            r: zeros(seats * D),
            dquery: zeros(seats * D),
            head: zeros(seats * head_width),
            dhead: zeros(seats * head_width),
            stream: stream.clone(),
        };
        let f32s = 4 * (4 * l.len + seats * F + 2 * max_rows + max_batch + 3 * seats + (3 * l.layers + 3) * squares + 2 * max_batch * D + 6 * seats * D + 2 * seats * head_width);
        let others = max_batch * SQUARES + seats * 27 + 16 * seats + max_batch * HEAT + 2 * max_rows * ROW_WORDS + 4 * (4 * max_batch + 4 * seats + 4 * max_batch + 4 * blocks_cap(max_rows, max_batch));
        t.device_bytes = f32s + others;
        t
    }

    pub fn name(&self) -> &str {
        &self.name
    }

    /// Bytes allocated on the device; fixed for the trainer's lifetime.
    pub fn device_bytes(&self) -> usize {
        self.device_bytes
    }

    /// Replaces the decisions batches are drawn from, keeping the weights,
    /// Adam moments and step count, so training can stream the corpus in
    /// windows. Row-sized buffers grow when the new data needs more legal rows
    /// per batch; the batch capacity stays fixed.
    pub fn set_data(&mut self, data: Arc<Packed>) {
        assert!(self.quartets.is_empty() && self.outcomes.is_empty(), "set_data does not carry quartet targets");
        self.stream.synchronize().unwrap();
        let need = data.max_rows(self.max_batch.min(data.len()));
        if need > self.max_rows {
            let (old, ctx) = (self.max_rows, self.stream.context().clone());
            let zeros = |n: usize| self.stream.alloc_zeros::<f32>(n).expect("device memory");
            (self.logits, self.row_grad, self.match_logits, self.match_grad) = (zeros(need), zeros(need), zeros(need), zeros(need));
            self.rows = self.stream.alloc_zeros(need * ROW_WORDS).unwrap();
            self.blocks = self.stream.alloc_zeros(4 * blocks_cap(need, self.max_batch)).unwrap();
            for s in &mut self.staging {
                // SAFETY: pinned host memory, written only by `gather` before upload.
                s.rows = unsafe { ctx.alloc_pinned_with_flags(need * ROW_WORDS, 0).unwrap() };
            }
            self.device_bytes += 4 * 2 * (need - old) + 2 * (need - old) * ROW_WORDS + 4 * 4 * (blocks_cap(need, self.max_batch) - blocks_cap(old, self.max_batch));
            self.max_rows = need;
        }
        self.data = data;
        for s in &mut self.staging {
            s.ids.clear();
        }
    }

    /// Batch capacity: decisions and legal rows.
    pub fn capacity(&self) -> (usize, usize) {
        (self.max_batch, self.max_rows)
    }

    pub fn weights(&self) -> Vec<f32> {
        self.stream.clone_dtoh(&self.w).unwrap()
    }

    /// Spread targets in logits and expected match points for decisions
    /// `base..base + targets.len()`, each of which has exactly four legal rows
    /// in target order.
    pub fn set_quartets(&mut self, base: usize, targets: Vec<[f32; 4]>, outcomes: Vec<[f32; 4]>) {
        assert!((base..base + targets.len()).all(|id| self.data.legal(id) == 4), "a quartet decision has four rows");
        assert!(outcomes.len() == targets.len() && outcomes.iter().flatten().all(|y| (0.0..=1.0).contains(y)));
        (self.quartet_base, self.quartets, self.outcomes) = (base, targets, outcomes);
    }

    fn kernel(&self, name: &str) -> &CudaFunction {
        &self.k[KERNELS.iter().position(|k| *k == name).unwrap()]
    }

    /// Gathers `ids` into staging slot `slot` with batch-local indices.
    fn gather(&mut self, slot: usize, ids: &[usize]) {
        assert!(!ids.is_empty() && ids.len() <= self.max_batch);
        let t = Instant::now();
        let d = self.data.clone();
        let s = &mut self.staging[slot];
        // The previous upload from this slot must have finished before it is rewritten.
        s.uploaded.synchronize().unwrap();
        let (codes, racks, feats, labels, heat, rows) = (
            s.codes.as_mut_slice().unwrap(),
            s.racks.as_mut_slice().unwrap(),
            s.feats.as_mut_slice().unwrap(),
            s.labels.as_mut_slice().unwrap(),
            s.heat.as_mut_slice().unwrap(),
            s.rows.as_mut_slice().unwrap(),
        );
        s.states.clear();
        s.observers.clear();
        s.actors.clear();
        s.blocks.clear();
        let mut n_rows = 0u32;
        for (slot, &id) in ids.iter().enumerate() {
            codes[slot * SQUARES..][..SQUARES].copy_from_slice(&d.codes[id * SQUARES..][..SQUARES]);
            racks[slot * 54..][..54].copy_from_slice(&d.racks[id * 54..][..54]);
            feats[slot * 2 * F..][..2 * F].copy_from_slice(&d.feats[id * 2 * F..][..2 * F]);
            labels[slot * 8..][..8].copy_from_slice(&d.labels[id * 8..][..8]);
            heat[slot * HEAT..][..HEAT].copy_from_slice(&d.heat[id * HEAT..][..HEAT]);
            let (b, e) = (d.row_start[id] as usize, d.row_start[id + 1] as usize);
            let (begin, end) = (n_rows, n_rows + (e - b) as u32);
            rows[begin as usize * ROW_WORDS..end as usize * ROW_WORDS].copy_from_slice(&d.rows[b * ROW_WORDS..e * ROW_WORDS]);
            let actor = 2 * slot as u32 + u32::from(d.actor[id]);
            s.states.extend([slot as u32, 0, 0, 0]);
            for seat in 0..2 {
                s.observers.extend([2 * slot as u32 + seat, slot as u32, 0, 0]);
            }
            // u32::MAX in place of the played row masks the policy loss.
            s.actors.extend([actor, begin, end, if d.policy[id] { begin + d.chosen[id] } else { u32::MAX }]);
            for first in (begin..end).step_by(ROWS_PER_BLOCK) {
                s.blocks.extend([slot as u32, first, end.min(first + ROWS_PER_BLOCK as u32), actor]);
            }
            n_rows = end;
        }
        s.n_rows = n_rows as usize;
        s.ids = ids.to_vec();
        self.timing.gather_ms += t.elapsed().as_secs_f64() * 1e3;
    }

    /// Uploads the staged batch for `ids` (gathering it now if it was not
    /// prefetched) and runs every head. Returns the block count.
    fn forward(&mut self, ids: &[usize]) -> usize {
        if self.staging[self.cur].ids != ids {
            self.gather(self.cur, ids);
        }
        let st = self.stream.clone();
        self.events[0].record(&st).unwrap();
        let s = &self.staging[self.cur];
        let n = ids.len();
        // Pinned sources: these copies are asynchronous; `uploaded` guards slot reuse.
        st.memcpy_htod(&s.codes.as_slice().unwrap()[..n * SQUARES], &mut self.codes.slice_mut(..n * SQUARES)).unwrap();
        st.memcpy_htod(&s.racks.as_slice().unwrap()[..n * 54], &mut self.racks.slice_mut(..n * 54)).unwrap();
        st.memcpy_htod(&s.feats.as_slice().unwrap()[..n * 2 * F], &mut self.feats.slice_mut(..n * 2 * F)).unwrap();
        st.memcpy_htod(&s.labels.as_slice().unwrap()[..n * 8], &mut self.labels.slice_mut(..n * 8)).unwrap();
        st.memcpy_htod(&s.heat.as_slice().unwrap()[..n * HEAT], &mut self.heat_targets.slice_mut(..n * HEAT)).unwrap();
        st.memcpy_htod(&s.rows.as_slice().unwrap()[..s.n_rows * ROW_WORDS], &mut self.rows.slice_mut(..s.n_rows * ROW_WORDS)).unwrap();
        st.memcpy_htod(&s.states, &mut self.states.slice_mut(..s.states.len())).unwrap();
        st.memcpy_htod(&s.observers, &mut self.observers.slice_mut(..s.observers.len())).unwrap();
        st.memcpy_htod(&s.actors, &mut self.actors.slice_mut(..s.actors.len())).unwrap();
        st.memcpy_htod(&s.blocks, &mut self.blocks.slice_mut(..s.blocks.len())).unwrap();
        s.uploaded.record(&st).unwrap();
        self.events[1].record(&st).unwrap();
        self.last_forward.1 = n * (SQUARES + 54 + 8 * F + 32 + HEAT) + 2 * s.n_rows * ROW_WORDS + 4 * (s.states.len() + s.observers.len() + s.actors.len() + s.blocks.len());
        self.last_forward.0 = s.n_rows;
        let n_blocks = s.blocks.len() / 4;
        let (batch, seats) = (n, 2 * n);
        let squares = grid(batch, SQUARES, D);
        let k = |name| self.kernel(name).clone();
        let (embed, nbr_sum, res, mean, obs, heat, rows) =
            (k("embed_fwd"), k("nbr_sum"), k("res_fwd"), k("mean_squares"), k("obs_fwd"), k("heat_fwd"), k("rows_fwd2"));
        // SAFETY: every kernel indexes within the buffers sized in `new` for
        // max_batch states and max_rows rows; tables are batch-local.
        unsafe {
            st.launch_builder(&embed).arg(&self.w).arg(&self.codes).arg(&self.states).arg(&mut self.h[0]).launch(squares).unwrap();
            for layer in 0..self.l.layers {
                let (ws, wn, b) = layer_at(&self.l, layer);
                let (lower, upper) = self.h.split_at_mut(layer + 1);
                let (input, out) = (&lower[layer], &mut upper[0]);
                st.launch_builder(&nbr_sum).arg(input).arg(&mut self.nbr[layer]).launch(squares).unwrap();
                st.launch_builder(&res)
                    .arg(&self.w)
                    .arg(&ws)
                    .arg(&wn)
                    .arg(&b)
                    .arg(input)
                    .arg(&self.nbr[layer])
                    .arg(&mut self.relu[layer])
                    .arg(out)
                    .launch(squares)
                    .unwrap();
            }
            let top = &self.h[self.l.layers];
            st.launch_builder(&mean).arg(top).arg(&mut self.mean).launch(grid(batch, 1, D)).unwrap();
            st.launch_builder(&obs)
                .arg(&self.w)
                .arg(&self.feats)
                .arg(&self.racks)
                .arg(&self.observers)
                .arg(&self.mean)
                .arg(&mut self.p1)
                .arg(&mut self.p)
                .arg(&mut self.query)
                .arg(&mut self.z)
                .arg(&mut self.r)
                .arg(&mut self.head)
                .launch(grid(seats, 1, D))
                .unwrap();
            st.launch_builder(&heat).arg(&self.w).arg(&self.observers).arg(top).arg(&self.r).arg(&mut self.head).launch(grid(seats, 1, SQUARES)).unwrap();
            st.launch_builder(&rows)
                .arg(&self.w)
                .arg(&self.rows)
                .arg(&self.blocks)
                .arg(&self.observers)
                .arg(&self.racks)
                .arg(top)
                .arg(&self.query)
                .arg(&mut self.logits)
                .arg(&mut self.match_logits)
                .launch(grid(n_blocks, 1, 32))
                .unwrap();
        }
        self.events[2].record(&st).unwrap();
        n_blocks
    }

    /// Policy logits and both seats' head logits for each decision.
    pub fn outputs(&mut self, ids: &[usize]) -> Vec<Outputs> {
        let width = self.l.head_width();
        let mut out = Vec::with_capacity(ids.len());
        for batch in ids.chunks(self.max_batch) {
            self.forward(batch);
            let heads = self.stream.clone_dtoh(&self.head).unwrap();
            let logits = self.stream.clone_dtoh(&self.logits.slice(..self.staging[self.cur].n_rows)).unwrap();
            let actors = &self.staging[self.cur].actors;
            for slot in 0..batch.len() {
                let rows = actors[4 * slot + 1] as usize..actors[4 * slot + 2] as usize;
                let seat = |i: usize| heads[(2 * slot + i) * width..][..width].to_vec();
                out.push((logits[rows].to_vec(), [seat(0), seat(1)]));
            }
        }
        out
    }

    /// Match logits of each decision's rows.
    pub fn match_outputs(&mut self, ids: &[usize]) -> Vec<Vec<f32>> {
        let mut out = Vec::with_capacity(ids.len());
        for batch in ids.chunks(self.max_batch) {
            self.forward(batch);
            let logits = self.stream.clone_dtoh(&self.match_logits.slice(..self.staging[self.cur].n_rows)).unwrap();
            let actors = &self.staging[self.cur].actors;
            out.extend((0..batch.len()).map(|slot| logits[actors[4 * slot + 1] as usize..actors[4 * slot + 2] as usize].to_vec()));
        }
        out
    }

    /// Match points of decisions `base..base + outcomes.len()`, which have at
    /// most four legal rows each, in row order; unused entries are ignored.
    pub fn set_outcomes(&mut self, base: usize, outcomes: Vec<[f32; 4]>) {
        assert!((base..base + outcomes.len()).all(|id| (1..=4).contains(&self.data.legal(id))), "an outcome decision has one to four rows");
        assert!(outcomes.iter().flatten().all(|y| (0.0..=1.0).contains(y)));
        (self.quartet_base, self.quartets, self.outcomes) = (base, Vec::new(), outcomes);
    }

    /// Mean match loss of the last launched quartet or outcome step: the mean
    /// row cross-entropy plus, for outcome steps, the difference weight times
    /// the pair-difference cross-entropy.
    pub fn outcome_loss(&mut self, batch: usize) -> f32 {
        self.stream.clone_dtoh(&self.match_loss).unwrap()[..batch].iter().sum::<f32>() / batch as f32
    }

    /// Enqueues the losses and the gradient of their weighted sum. Returns the
    /// number of heat-labelled observers, needed to scale the read-back losses.
    fn launch_backward(&mut self, ids: &[usize], loss: Loss) -> (usize, usize) {
        let blocks = self.forward(ids);
        let st = self.stream.clone();
        let (batch, seats) = (ids.len(), 2 * ids.len());
        let labelled = ids.iter().flat_map(|&id| self.data.heat_labelled[id]).filter(|&x| x).count().max(1);
        let targets = ids.iter().filter(|&&id| self.data.policy[id]).count().max(1);
        // Spread scale (None: no quartet term); match and pair gradient scales
        // and the pair term's weight in the read-back loss.
        let (mix, spread_term, matched) = match loss {
            Loss::Heads(mix) => (mix, None, None),
            Loss::Quartet { spread, outcome } => ([0.0; 4], Some(spread / batch as f32), Some((outcome / batch as f32, 0.0f32, 0.0f32))),
            Loss::Outcome { outcome, difference } => ([0.0; 4], None, Some((outcome / batch as f32, difference / batch as f32, difference))),
        };
        if spread_term.is_some() {
            // Every decision has four rows, so batch rows are 4 * slot + action.
            let targets: Vec<f32> = ids.iter().flat_map(|&id| self.quartets[id - self.quartet_base]).collect();
            st.memcpy_htod(&targets, &mut self.quartet_targets).unwrap();
        }
        if matched.is_some() {
            let outcomes: Vec<f32> = ids.iter().flat_map(|&id| self.outcomes[id - self.quartet_base]).collect();
            st.memcpy_htod(&outcomes, &mut self.outcome_targets).unwrap();
        }
        let policy_scale = mix[0] / targets as f32;
        let (wdl_scale, spread_scale) = (mix[1] / seats as f32, mix[2] / seats as f32);
        let heat_scale = mix[3] / (labelled * SQUARES) as f32;
        let (batch_i, total, chunk) = (batch as i32, (batch * SQUARES) as i32, WEIGHT_CHUNK as i32);
        let squares = grid(batch, SQUARES, D);
        let k = |name| self.kernel(name).clone();
        let (softmax, quartet_grad, match_grad, heads, rows, obs, heat, mean) =
            (k("softmax_grad"), k("quartet_grad"), k("match_grad"), k("heads_grad"), k("rows_back2"), k("obs_back"), k("heat_back"), k("mean_back"));
        let (layer_weights, layer_input, embed) = (k("layer_back_weights"), k("res_back_input"), k("embed_back"));
        let top = &self.h[self.l.layers];
        let [da, db] = &mut self.dh;
        let (mut cur, mut next) = (da, db);
        st.memset_zeros(&mut self.grad).unwrap();
        st.memset_zeros(&mut self.match_grad).unwrap();
        st.memset_zeros(cur).unwrap();
        st.memset_zeros(&mut self.dquery).unwrap();
        st.memset_zeros(&mut self.dmean).unwrap();
        // SAFETY: as in `forward`.
        unsafe {
            if let Some((outcome, difference, pair_weight)) = &matched {
                match &spread_term {
                    Some(spread) => {
                        st.launch_builder(&quartet_grad)
                            .arg(&self.actors)
                            .arg(&self.logits)
                            .arg(&self.quartet_targets)
                            .arg(&mut self.row_grad)
                            .arg(&mut self.policy_loss)
                            .arg(spread)
                            .launch(grid(batch, 1, 1))
                            .unwrap();
                    }
                    None => {
                        st.memset_zeros(&mut self.row_grad).unwrap();
                        st.memset_zeros(&mut self.policy_loss).unwrap();
                    }
                }
                st.launch_builder(&match_grad)
                    .arg(&self.actors)
                    .arg(&self.match_logits)
                    .arg(&self.outcome_targets)
                    .arg(&mut self.match_grad)
                    .arg(&mut self.match_loss)
                    .arg(outcome)
                    .arg(difference)
                    .arg(pair_weight)
                    .launch(grid(batch, 1, 1))
                    .unwrap();
            } else {
                st.launch_builder(&softmax)
                    .arg(&self.actors)
                    .arg(&self.logits)
                    .arg(&mut self.row_grad)
                    .arg(&mut self.policy_loss)
                    .arg(&policy_scale)
                    .launch(grid(batch, 1, 256))
                    .unwrap();
            }
            st.launch_builder(&heads)
                .arg(&self.observers)
                .arg(&self.labels)
                .arg(&self.heat_targets)
                .arg(&self.head)
                .arg(&mut self.dhead)
                .arg(&mut self.head_loss)
                .arg(&wdl_scale)
                .arg(&spread_scale)
                .arg(&heat_scale)
                .launch(grid(seats, 1, 1))
                .unwrap();
            st.launch_builder(&rows)
                .arg(&self.w)
                .arg(&self.rows)
                .arg(&self.blocks)
                .arg(&self.observers)
                .arg(&self.racks)
                .arg(top)
                .arg(&self.query)
                .arg(&self.row_grad)
                .arg(&self.match_grad)
                .arg(&mut self.grad)
                .arg(&mut *cur)
                .arg(&mut self.dquery)
                .launch(grid(blocks, 1, 32))
                .unwrap();
            st.launch_builder(&obs)
                .arg(&self.w)
                .arg(&self.feats)
                .arg(&self.racks)
                .arg(&self.observers)
                .arg(top)
                .arg(&self.mean)
                .arg(&self.p1)
                .arg(&self.p)
                .arg(&self.z)
                .arg(&self.dhead)
                .arg(&self.dquery)
                .arg(&mut self.grad)
                .arg(&mut self.dmean)
                .launch(grid(seats, 1, D))
                .unwrap();
            st.launch_builder(&heat).arg(&self.observers).arg(&self.r).arg(&self.dhead).arg(&mut *cur).launch(grid(seats, SQUARES, D)).unwrap();
            st.launch_builder(&mean).arg(&self.dmean).arg(&mut *cur).launch(squares).unwrap();
            for layer in (0..self.l.layers).rev() {
                let (ws, wn, b) = layer_at(&self.l, layer);
                st.launch_builder(&layer_weights)
                    .arg(&ws)
                    .arg(&wn)
                    .arg(&b)
                    .arg(&self.h[layer])
                    .arg(&self.nbr[layer])
                    .arg(&self.relu[layer])
                    .arg(&*cur)
                    .arg(&mut self.grad)
                    .arg(&total)
                    .arg(&chunk)
                    .launch(grid(D, (batch * SQUARES).div_ceil(WEIGHT_CHUNK), D))
                    .unwrap();
                st.launch_builder(&layer_input).arg(&self.w).arg(&ws).arg(&wn).arg(&self.relu[layer]).arg(&*cur).arg(&mut *next).launch(squares).unwrap();
                std::mem::swap(&mut cur, &mut next);
            }
            st.launch_builder(&embed).arg(&self.codes).arg(&self.states).arg(&*cur).arg(&mut self.grad).arg(&batch_i).launch(grid(SQUARES, 1, D)).unwrap();
        }
        self.events[3].record(&st).unwrap();
        (labelled, targets)
    }

    /// Mean policy (or centered quartet), wdl, spread and heat losses of the last launched step.
    fn read_losses(&mut self, batch: usize, (labelled, targets): (usize, usize)) -> [f32; 4] {
        let seats = 2 * batch;
        let policy = self.stream.clone_dtoh(&self.policy_loss).unwrap();
        let head = self.stream.clone_dtoh(&self.head_loss).unwrap();
        let part = |i: usize| (0..seats).map(|o| head[3 * o + i]).sum::<f32>();
        [policy[..batch].iter().sum::<f32>() / targets as f32, part(0) / seats as f32, part(1) / seats as f32, part(2) / labelled as f32]
    }

    pub fn loss_and_gradient(&mut self, ids: &[usize]) -> ([f32; 4], Vec<f32>) {
        self.loss_and_gradient_on(ids, Loss::Heads(self.mix))
    }

    pub fn loss_and_gradient_on(&mut self, ids: &[usize], loss: Loss) -> ([f32; 4], Vec<f32>) {
        let labelled = self.launch_backward(ids, loss);
        let loss = self.read_losses(ids.len(), labelled);
        (loss, self.stream.clone_dtoh(&self.grad).unwrap())
    }

    /// One Adam step. Decay skips the leave values and alpha. When `next` is
    /// given, its batch is gathered on the CPU while this step runs.
    pub fn step(&mut self, ids: &[usize], next: Option<&[usize]>, lr: f32, decay: f32) -> [f32; 4] {
        self.step_on(ids, next, lr, decay, Loss::Heads(self.mix))
    }

    /// One Adam step on `loss`.
    pub fn step_on(&mut self, ids: &[usize], next: Option<&[usize]>, lr: f32, decay: f32, loss: Loss) -> [f32; 4] {
        let t = Instant::now();
        let labelled = self.launch_backward(ids, loss);
        self.steps += 1;
        let n = self.l.len as i32;
        let bias1 = 1.0 - 0.9f32.powi(self.steps);
        let bias2 = 1.0 - 0.999f32.powi(self.steps);
        let (keep_begin, keep_end) = (self.l.leave_v as i32, self.l.alpha as i32 + 1);
        let adam = self.kernel("adam2").clone();
        // The static-equity temperature is fitted before training and never updated.
        let fixed = self.l.klv_beta as i32;
        // SAFETY: the four buffers hold `n` elements.
        unsafe {
            self.stream
                .launch_builder(&adam)
                .arg(&mut self.w)
                .arg(&self.grad)
                .arg(&mut self.m)
                .arg(&mut self.v)
                .arg(&n)
                .arg(&lr)
                .arg(&bias1)
                .arg(&bias2)
                .arg(&decay)
                .arg(&keep_begin)
                .arg(&keep_end)
                .arg(&fixed)
                .launch(grid(self.l.len.div_ceil(256), 1, 256))
                .unwrap();
        }
        self.events[4].record(&self.stream).unwrap();
        if let Some(next) = next {
            let other = 1 - self.cur;
            self.gather(other, next);
            self.timing.gathers_overlapped += 1;
        }
        let w = Instant::now();
        let loss = self.read_losses(ids.len(), labelled);
        self.timing.wait_ms += w.elapsed().as_secs_f64() * 1e3;
        let e = &self.events;
        let ms = |a: usize, b: usize| f64::from(e[a].elapsed_ms(&e[b]).unwrap());
        self.timing.upload_ms += ms(0, 1);
        self.timing.forward_ms += ms(1, 2);
        self.timing.backward_ms += ms(2, 3);
        self.timing.adam_ms += ms(3, 4);
        self.timing.steps += 1;
        self.timing.decisions += ids.len();
        self.timing.rows += self.last_forward.0;
        self.timing.upload_bytes += self.last_forward.1;
        if next.is_some() {
            self.cur = 1 - self.cur;
        }
        self.timing.step_ms += t.elapsed().as_secs_f64() * 1e3;
        loss
    }
}
