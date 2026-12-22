//! Continuous GPU reply scoring on one device.
//!
//! CPU workers submit packed afterboards through [`Client`]. Oversized boards are
//! split with `batching::shard_ranges`. One dispatcher thread owns the
//! `batching::BatchQueue`. It takes a free staging slot, drains a batch into that
//! slot's pinned buffer, and enqueues upload, trunk, rack queries, scoring and
//! readback on the slot's own stream, then records a completion event. A separate
//! completion thread waits on those events, delivers results and returns the
//! slot, so readbacks arrive even while the dispatcher blocks on an idle queue.
//! Every buffer is sized once from the batch limits; nothing is allocated per batch.
use crate::model::{D, LAYOUT, SQUARES, Weights};
use crate::net2::{self, F, Heads, Net, Private};
use crab_core::Rack;
use crab_core::batching::{self, BatchQueue, Limits, Mode, Producer, Work};
use crab_core::movegen::{Action, PackedMove};
use crossbeam_channel::{Receiver, Sender, bounded, unbounded};
use cudarc::driver::sys::CUevent_flags;
use cudarc::driver::{
    CudaContext, CudaEvent, CudaFunction, CudaSlice, CudaStream, DevicePtr, LaunchConfig,
    PinnedHostSlice, PushKernelArg, result,
};
use std::collections::HashMap;
use std::ops::Range;
use std::sync::Arc;
use std::thread::JoinHandle;
use std::time::Instant;

/// Rows covered by one scoring block of `WARPS` warps.
const ROWS_PER_BLOCK: usize = 64;
const WARPS: u32 = 8;

/// One candidate afterboard and its packed opponent replies.
pub struct Afterboard {
    pub board: [u8; 225],
    pub moves: Vec<PackedMove>,
}

/// Highest-scoring action for one world. `action` indexes `Afterboard::moves`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Best {
    pub action: u32,
    pub logit: f32,
}

/// Opt-in per-action readback for one world: total logit, leave-only term and,
/// for CRABNET2, the match-point logit (net2::Layout; NaN under CRABPOL1).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Traced {
    pub action: u32,
    pub logit: f32,
    pub leave: f32,
    pub matched: f32,
}

#[derive(Clone, Copy, Default)]
pub struct Submit {
    /// Last afterboard of a live root: dispatch without waiting for more work.
    pub flush: bool,
    pub dispatch_by: Option<Instant>,
    /// Read back every eligible action's logit and leave value for this world.
    pub trace: Option<usize>,
    /// CRABNET2 only: read back WDL, spread and heatmap logits for every world.
    pub heads: bool,
}

pub struct Reply {
    /// Indexed by world; `None` only if the world had no eligible action.
    pub best: Vec<Option<Best>>,
    /// Ascending action order; empty unless `Submit::trace` was set.
    pub trace: Vec<Traced>,
    /// Indexed by world; empty unless `Submit::heads` was set.
    pub heads: Vec<Heads>,
}

// Device image: 32 bytes of mixed-radix strides followed by 128 signed
// little-endian leave terms. The key counts physical tiles consumed.
const TABLE_BYTES: usize = 32 + 128 * 2;
fn leave_table(klv: &crab_core::klv::Klv, board: &[u8;225], rack: &Rack, bag: usize) -> [u8; TABLE_BYTES] {
    let mut table = [0; TABLE_BYTES];
    let opponent = net2::static_opponent(board, rack, bag);
    let mut size = 1;
    for (t, &n) in rack.iter().enumerate().filter(|(_, n)| **n != 0) {
        table[t] = size as u8;
        size *= usize::from(n) + 1;
    }
    assert!(size <= 128);
    for key in 0..size {
        let leave = std::array::from_fn(|t| {
            if rack[t] == 0 { return 0; }
            let used = key / usize::from(table[t]) % (usize::from(rack[t]) + 1);
            rack[t] - used as u8
        });
        let q = (128.0 * net2::klv_term(klv, &leave, opponent.as_ref())) as i16;
        table[32+2*key..34+2*key].copy_from_slice(&q.to_le_bytes());
    }
    table
}

/// Decode the actual packed device table for comparison with a trainer export.
pub fn packed_klv_terms(klv: &crab_core::klv::Klv, board: &[u8; 225], rack: &Rack,
    bag: usize, moves: &[crab_core::movegen::PackedMove]) -> Vec<i16> {
    let table = leave_table(klv, board, rack, bag);
    moves.iter().map(|m| {
        let key: usize = m.consumed.iter().zip(&table[..27])
            .map(|(&n, &stride)| usize::from(n) * usize::from(stride)).sum();
        let offset = 32 + 2 * key;
        i16::from_le_bytes([table[offset], table[offset + 1]])
    }).collect()
}

struct Shard {
    board: Arc<Afterboard>,
    tables: Option<Arc<Vec<[u8; TABLE_BYTES]>>>,
    /// Device row images for the whole afterboard, built by the submitting worker.
    packed: Arc<Vec<Row>>,
    racks: Arc<Vec<Rack>>,
    private: Option<Arc<Vec<Private>>>,
    rows: Range<usize>,
    pairs: usize,
    trace: Option<usize>,
    /// Set on the first shard of an afterboard whose heads were requested.
    heads: bool,
    reply: Sender<ShardReply>,
    submitted: Instant,
}

struct ShardReply {
    best: [u64; 64],
    trace: Vec<Traced>,
    heads: Vec<Heads>,
}

#[derive(Debug)]
pub struct Closed;

#[derive(Clone)]
pub struct Client {
    producer: Producer<Shard>,
    limits: Limits,
    residual: bool,
    net2: bool,
}

pub struct Pending {
    rx: Receiver<ShardReply>,
    shards: usize,
    worlds: usize,
}

impl Client {
    pub fn uses_private_features(&self) -> bool {
        self.net2
    }

    /// CRABPOL1 engines: racks are the only private input.
    pub fn submit(&self, board: &Arc<Afterboard>, racks: &Arc<Vec<Rack>>, opts: Submit) -> Result<Pending, Closed> {
        assert!(!self.net2, "a CRABNET2 engine needs private features; use submit_observed");
        self.send(board, racks, None, None, opts)
    }

    /// CRABNET2 engines: `private[i]` holds world i's observer features from
    /// `net2::observe` or `net2::private_features`, consistent with `racks[i]`.
    pub fn submit_observed(
        &self,
        board: &Arc<Afterboard>,
        racks: &Arc<Vec<Rack>>,
        private: &Arc<Vec<Private>>,
        opts: Submit,
    ) -> Result<Pending, Closed> {
        assert!(self.net2, "a CRABPOL1 engine takes no private features; use submit");
        assert_eq!(private.len(), racks.len());
        assert!(
            racks.iter().zip(private.iter()).all(|(r, x)| (0..27).all(|t| x[t] == f32::from(r[t]))),
            "private features disagree with racks"
        );
        assert!(!self.residual, "residual checkpoint requires observed rack, bag and KLV");
        self.send(board, racks, Some(private), None, opts)
    }

    pub fn submit_observed_with_klv(&self, board: &Arc<Afterboard>, racks: &Arc<Vec<Rack>>,
        private: &Arc<Vec<Private>>, bag: usize, klv: &crab_core::klv::Klv, opts: Submit) -> Result<Pending, Closed> {
        if !self.residual { return self.submit_observed(board, racks, private, opts); }
        assert_eq!(racks.len(), private.len());
        for (rack, x) in racks.iter().zip(private.iter()) {
            assert!((0..27).all(|t| x[t] == f32::from(rack[t])));
            assert_eq!(x[54], bag as f32 / 100.0);
        }
        let tables = racks.iter().map(|r| leave_table(klv, &board.board, r, bag)).collect();
        self.send(board, racks, Some(private), Some(Arc::new(tables)), opts)
    }

    fn send(
        &self,
        board: &Arc<Afterboard>,
        racks: &Arc<Vec<Rack>>,
        private: Option<&Arc<Vec<Private>>>,
        tables: Option<Arc<Vec<[u8; TABLE_BYTES]>>>,
        opts: Submit,
    ) -> Result<Pending, Closed> {
        assert!(!opts.heads || self.net2, "heads need a CRABNET2 engine");
        let worlds = racks.len();
        assert!((1..=64).contains(&worlds));
        let allowed = if worlds == 64 { u64::MAX } else { (1 << worlds) - 1 };
        let masks: Vec<u64> = board.moves.iter().map(|m| m.worlds).collect();
        assert!(masks.iter().all(|&m| m & !allowed == 0), "action eligible in a world without a rack");
        assert!(opts.trace.is_none_or(|w| w < worlds));
        let ranges = batching::shard_ranges(&masks, self.limits);
        use rayon::prelude::*;
        let packed: Arc<Vec<Row>> = Arc::new(if board.moves.len() >= 8192 {
            board.moves.par_iter().with_min_len(512).map(pack_row).collect()
        } else {
            board.moves.iter().map(pack_row).collect()
        });
        let (tx, rx) = unbounded();
        let shards = ranges.len();
        for (i, (rows, pairs)) in ranges.into_iter().enumerate() {
            let work = Work {
                rows: rows.len(),
                pairs,
                flush: opts.flush && i + 1 == shards,
                dispatch_by: opts.dispatch_by,
                payload: Shard {
                    board: board.clone(),
                    packed: packed.clone(),
                    tables: tables.clone(),
                    racks: racks.clone(),
                    private: private.cloned(),
                    rows,
                    pairs,
                    trace: opts.trace,
                    heads: opts.heads && i == 0,
                    reply: tx.clone(),
                    submitted: Instant::now(),
                },
            };
            self.producer.submit(work).map_err(|_| Closed)?;
        }
        Ok(Pending { rx, shards, worlds })
    }
}

impl Pending {
    /// Reduces the per-world maximum over every shard of the afterboard.
    pub fn wait(self) -> Reply {
        self.collect(None).expect("unbounded GPU wait")
    }

    pub fn wait_until(self, deadline: Instant) -> Option<Reply> {
        self.collect(Some(deadline))
    }

    fn collect(self, deadline: Option<Instant>) -> Option<Reply> {
        let mut best = [0u64; 64];
        let (mut trace, mut heads) = (Vec::new(), Vec::new());
        for _ in 0..self.shards {
            let shard = match deadline {
                Some(d) => match self.rx.recv_deadline(d) {
                    Ok(s) => s,
                    Err(crossbeam_channel::RecvTimeoutError::Timeout) => return None,
                    Err(crossbeam_channel::RecvTimeoutError::Disconnected) => panic!("GPU consumer dropped a shard"),
                },
                None => self.rx.recv().expect("GPU consumer dropped a shard"),
            };
            for (b, s) in best.iter_mut().zip(shard.best) {
                *b = (*b).max(s);
            }
            trace.extend(shard.trace);
            heads.extend(shard.heads);
        }
        trace.sort_unstable_by_key(|t| t.action);
        Some(Reply {
            best: best[..self.worlds].iter().map(|&k| unpack_key(k)).collect(),
            trace,
            heads,
        })
    }
}

fn unpack_key(key: u64) -> Option<Best> {
    if key == 0 {
        return None;
    }
    let bits = (key >> 32) as u32;
    let bits = if bits & 0x8000_0000 != 0 { bits & 0x7fff_ffff } else { !bits };
    Some(Best {
        action: u32::MAX - key as u32,
        logit: f32::from_bits(bits),
    })
}

#[repr(C)]
#[derive(Clone, Copy)]
struct Row {
    mask: u64,
    score: i32,
    kind: u8,
    n: u8,
    slot: [u16; 7],
    pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct WorkRec {
    board: u32,
    rackset: u32,
    id_base: u32,
    row_start: u32,
    trace: u32,
    pad: [u32; 3],
}

#[repr(C)]
#[derive(Clone, Copy)]
struct BlockRec {
    work: u32,
    begin: u32,
    end: u32,
    pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct HeadRec {
    board: u32,
    rackset: u32,
    out: u32,
    worlds: u32,
}

const _: () = assert!(
    size_of::<Row>() == 32 && size_of::<WorkRec>() == 32 && size_of::<BlockRec>() == 16 && size_of::<HeadRec>() == 16
);

fn pack_row(m: &PackedMove) -> Row {
    let mut slot = [0u16; 7];
    let (kind, n) = match m.action {
        Action::Place(s) => {
            slot = s;
            (0, s.iter().take_while(|&&x| x != 0).count())
        }
        Action::Exchange(r) => {
            let mut n = 0;
            for t in 0..27 {
                for _ in 0..r[t] {
                    slot[n] = t as u16;
                    n += 1;
                }
            }
            (1, n)
        }
        Action::Pass => (2, 0),
    };
    Row {
        mask: m.worlds,
        score: m.score,
        kind,
        n: n as u8,
        slot,
        pad: 0,
    }
}

enum Arch {
    V1 {
        trunk1: CudaFunction,
        trunk2: CudaFunction,
        rack_query: CudaFunction,
    },
    V2 {
        layout: net2::Layout,
        embed: CudaFunction,
        res: CudaFunction,
        pool: CudaFunction,
        private_query: CudaFunction,
        heads: CudaFunction,
    },
}

/// Compiled kernels and device-resident weights, shared by engines.
pub struct Device {
    residual: bool,
    ctx: Arc<CudaContext>,
    arch: Arch,
    score: CudaFunction,
    weights: CudaSlice<f32>,
}

fn context(ordinal: usize) -> Arc<CudaContext> {
    let ctx = CudaContext::new(ordinal).expect("CUDA device");
    // Streams order their own work. Slot reuse is ordered by completion events.
    unsafe { ctx.disable_event_tracking() };
    ctx
}

fn source(defines: &[(&str, usize)], sources: &[&str]) -> String {
    let mut src = format!("#define D {D}
#define SQUARES {SQUARES}
");
    for (name, v) in defines {
        src += &format!("#define {name} {v}
");
    }
    for s in sources {
        src += s;
    }
    src
}

fn compile(ctx: &Arc<CudaContext>, src: String) -> Arc<cudarc::driver::CudaModule> {
    let ptx = cudarc::nvrtc::compile_ptx(src).expect("NVRTC compile");
    ctx.load_module(ptx).expect("load module")
}

/// NVRTC-compiles both architectures' kernels without touching a device.
pub fn check_kernels(net: &net2::Layout) -> Result<(), String> {
    for src in [v1_source(), v2_source(net), format!("#define KLV_BETA {}\n{}", net.klv_beta, v2_source(net))] {
        cudarc::nvrtc::compile_ptx(src).map_err(|e| format!("{e:?}"))?;
    }
    Ok(())
}

fn v1_source() -> String {
    let l = LAYOUT;
    source(
        &[
            ("OFF_EMBED", l.embed),
            ("OFF_POSITION", l.position),
            ("OFF_W1_SELF", l.w1_self),
            ("OFF_W1_NBR", l.w1_nbr),
            ("OFF_B1", l.b1),
            ("OFF_W2_SELF", l.w2_self),
            ("OFF_W2_NBR", l.w2_nbr),
            ("OFF_B2", l.b2),
            ("OFF_PLACED", l.placed),
            ("OFF_EXCHANGED", l.exchanged),
            ("OFF_KIND", l.kind),
            ("OFF_WR", l.wr),
            ("OFF_WL", l.wl),
            ("OFF_BQ", l.bq),
            ("OFF_LEAVE_V", l.leave_v),
            ("OFF_DUP_G", l.dup_g),
            ("OFF_ALPHA", l.alpha),
        ],
        &[include_str!("kernels.cu")],
    )
}

fn v2_source(l: &net2::Layout) -> String {
    source(
        &[
            ("F", F),
            ("BINS", l.bins),
            ("LAYER", net2::LAYER),
            ("OFF_EMBED", l.embed),
            ("OFF_POSITION", l.position),
            ("OFF_TRUNK", l.trunk),
            ("OFF_WP1", l.wp1),
            ("OFF_BP1", l.bp1),
            ("OFF_WP2", l.wp2),
            ("OFF_BP2", l.bp2),
            ("OFF_PLACED", l.placed),
            ("OFF_EXCHANGED", l.exchanged),
            ("OFF_KIND", l.kind),
            ("OFF_WR", l.wr),
            ("OFF_WL", l.wl),
            ("OFF_WPQ", l.wpq),
            ("OFF_BQ", l.bq),
            ("OFF_LEAVE_V", l.leave_v),
            ("OFF_DUP_G", l.dup_g),
            ("OFF_ALPHA", l.alpha),
            ("OFF_WVG", l.wvg),
            ("OFF_WVP", l.wvp),
            ("OFF_BV", l.bv),
            ("OFF_WWDL", l.wwdl),
            ("OFF_BWDL", l.bwdl),
            ("OFF_WSP", l.wsp),
            ("OFF_BSP", l.bsp),
            ("OFF_WHEAT", l.wheat),
            ("OFF_BHEAT", l.bheat),
            ("OFF_MATCH_G", l.match_g),
            ("OFF_MATCH_M", l.match_m),
            ("OFF_MATCH_B0", l.match_b0),
            ("OFF_MATCH_BETA", l.match_beta),
            ("OFF_MATCH_LEAVE", l.match_leave),
            // kernels.cu's CRABPOL1 trunk and rack_query need these; they are never launched here.
            ("OFF_W1_SELF", 0),
            ("OFF_W1_NBR", 0),
            ("OFF_B1", 0),
            ("OFF_W2_SELF", 0),
            ("OFF_W2_NBR", 0),
            ("OFF_B2", 0),
        ],
        &[include_str!("kernels.cu"), include_str!("kernels2.cu")],
    )
}

fn upload(ctx: &Arc<CudaContext>, w: &[f32]) -> CudaSlice<f32> {
    let stream = ctx.default_stream();
    let dev = stream.clone_htod(w).expect("upload weights");
    stream.synchronize().unwrap();
    dev
}

impl Device {
    /// CRABPOL1 policy scorer.
    pub fn new(ordinal: usize, weights: &Weights) -> Self {
        let ctx = context(ordinal);
        let module = compile(&ctx, v1_source());
        let f = |name| module.load_function(name).expect(name);
        Self {
            residual: false,
            arch: Arch::V1 { trunk1: f("trunk1"), trunk2: f("trunk2"), rack_query: f("rack_query") },
            score: f("score"),
            weights: upload(&ctx, &weights.0),
            ctx,
        }
    }

    /// CRABNET2 multi-head network.
    pub fn new_net2(ordinal: usize, net: &Net) -> Self {

        let ctx = context(ordinal);
        let l = net.layout;
        let mut src = v2_source(&l);
        if net.has_klv() { src.insert_str(0, &format!("#define KLV_BETA {}\n", l.klv_beta)); }
        let module = compile(&ctx, src);
        let f = |name| module.load_function(name).expect(name);
        Self {
            residual: net.has_klv(),
            arch: Arch::V2 {
                layout: l,
                embed: f("trunk_embed"),
                res: f("trunk_res"),
                pool: f("pool"),
                private_query: f("private_query"),
                heads: f("heads"),
            },
            score: f("score"),
            weights: upload(&ctx, &net.w),
            ctx,
        }
    }

    fn net2(&self) -> Option<net2::Layout> {
        match self.arch {
            Arch::V2 { layout, .. } => Some(layout),
            Arch::V1 { .. } => None,
        }
    }

    /// Trunk kernel launches per batch.
    fn trunk_launches(&self) -> usize {
        self.net2().map_or(2, |l| l.layers + 1)
    }

    pub fn name(&self) -> String {
        self.ctx.name().unwrap()
    }

    /// Free and total device memory in bytes.
    pub fn mem_info(&self) -> (usize, usize) {
        self.ctx.mem_get_info().unwrap()
    }
}

#[derive(Clone, Copy)]
pub struct Config {
    pub limits: Limits,
    pub mode: Mode,
    /// Bounded ring of submitted shards between CPU workers and the dispatcher.
    pub ring: usize,
    /// Two for the pipelined path; one serializes upload, compute and readback.
    pub slots: usize,
    /// Keep every batch's timings for a finite benchmark. Totals are always kept.
    pub record_batches: bool,
    /// Record CUDA events between GPU stages. Off in production.
    pub profile: bool,
}

struct Slot {
    stream: Arc<CudaStream>,
    start: CudaEvent,
    done: CudaEvent,
    /// After upload, trunk, rack queries, scoring and heads; recorded only when profiling.
    marks: [CudaEvent; 5],
    host_in: PinnedHostSlice<u8>,
    host_best: PinnedHostSlice<u64>,
    host_trace: PinnedHostSlice<f32>,
    host_err: PinnedHostSlice<u32>,
    d_in: CudaSlice<u8>,
    d_h1: CudaSlice<f32>,
    d_h2: CudaSlice<f32>,
    d_q: CudaSlice<f32>,
    d_best: CudaSlice<u64>,
    d_trace: CudaSlice<f32>,
    d_err: CudaSlice<u32>,
    /// CRABNET2 private state, pooled board and head outputs.
    net2: Option<Net2Buffers>,
}

struct Net2Buffers {
    d_p: CudaSlice<f32>,
    d_g: CudaSlice<f32>,
    d_heads: CudaSlice<f32>,
    host_heads: PinnedHostSlice<f32>,
    width: usize,
}

struct Layout {
    rows: usize,
    works: usize,
    blocks: usize,
    codes: usize,
    racks: usize,
    feats: usize,
    heads: usize,
    len: usize,
}

fn align(x: usize) -> usize {
    x.div_ceil(32) * 32
}

impl Layout {
    /// `feats` counts racksets carrying private features and `heads` head jobs.
    fn new(rows: usize, works: usize, blocks: usize, boards: usize, racksets: usize, feats: usize, heads: usize) -> Self {
        let works_off = align(rows * 32);
        let blocks_off = align(works_off + works * 32);
        let codes = align(blocks_off + blocks * 16);
        let racks = align(codes + boards * SQUARES);
        let feats_off = align(racks + racksets * 64 * 27);
        let heads_off = align(feats_off + feats * 64 * F * 4);
        Self {
            rows: 0,
            works: works_off,
            blocks: blocks_off,
            codes,
            racks,
            feats: feats_off,
            heads: heads_off,
            len: heads_off + heads * 16,
        }
    }
}

fn max_blocks(l: Limits) -> usize {
    l.rows / ROWS_PER_BLOCK + l.boards
}

impl Slot {
    fn new(dev: &Device, l: Limits) -> Self {
        let ctx = &dev.ctx;
        let stream = ctx.new_stream().unwrap();
        let v2 = dev.net2();
        let n2 = usize::from(v2.is_some()) * l.boards;
        let input = Layout::new(l.rows, l.boards, max_blocks(l), l.boards, l.boards, n2, n2).len + usize::from(dev.residual) * l.boards * 64 * TABLE_BYTES;
        let sq = l.boards * SQUARES * D;
        unsafe {
            Self {
                start: ctx.new_event(Some(CUevent_flags::CU_EVENT_DEFAULT)).unwrap(),
                done: ctx.new_event(Some(CUevent_flags::CU_EVENT_BLOCKING_SYNC)).unwrap(),
                marks: std::array::from_fn(|_| ctx.new_event(Some(CUevent_flags::CU_EVENT_DEFAULT)).unwrap()),
                host_in: ctx
                    .alloc_pinned_with_flags(input, cudarc::driver::sys::CU_MEMHOSTALLOC_WRITECOMBINED)
                    .unwrap(),
                host_best: ctx.alloc_pinned_with_flags(l.boards * 64, 0).unwrap(),
                host_trace: ctx.alloc_pinned_with_flags(3 * l.rows, 0).unwrap(),
                host_err: ctx.alloc_pinned_with_flags(1, 0).unwrap(),
                d_in: stream.alloc(input).unwrap(),
                d_h1: stream.alloc(sq).unwrap(),
                d_h2: stream.alloc(sq).unwrap(),
                d_q: stream.alloc(l.boards * 64 * D).unwrap(),
                d_best: stream.alloc(l.boards * 64).unwrap(),
                d_trace: stream.alloc(3 * l.rows).unwrap(),
                d_err: stream.alloc(1).unwrap(),
                net2: v2.map(|n| {
                    let width = n.head_width();
                    Net2Buffers {
                        d_p: stream.alloc(l.boards * 64 * D).unwrap(),
                        d_g: stream.alloc(l.boards * D).unwrap(),
                        d_heads: stream.alloc(l.boards * 64 * width).unwrap(),
                        host_heads: ctx.alloc_pinned_with_flags(l.boards * 64 * width, 0).unwrap(),
                        width,
                    }
                }),
                stream,
            }
        }
    }

    fn device_bytes(&self) -> usize {
        self.d_in.num_bytes()
            + self.d_h1.num_bytes()
            + self.d_h2.num_bytes()
            + self.d_q.num_bytes()
            + self.d_best.num_bytes()
            + self.d_trace.num_bytes()
            + self.d_err.num_bytes()
            + self.net2.as_ref().map_or(0, |n| n.d_p.num_bytes() + n.d_g.num_bytes() + n.d_heads.num_bytes())
    }
}

/// Per-batch measurements recorded by the completion thread.
#[derive(Clone, Copy, Debug)]
pub struct BatchStat {
    pub works: usize,
    pub boards: usize,
    pub rows: usize,
    pub pairs: usize,
    pub bytes_up: usize,
    /// Longest wait of a shard in the ring before its batch was staged, in ms.
    pub queue_delay_ms: f64,
    /// Dispatcher CPU time to pack the pinned slot and enqueue the GPU work.
    pub stage_ms: f64,
    /// Present when `Config::profile` is set.
    pub gpu: Option<GpuStages>,
    /// GPU timeline from upload start to readback end, relative to engine start.
    pub gpu_begin_ms: f32,
    pub gpu_end_ms: f32,
}

/// GPU time between stream events, in ms. With two slots a stage can include
/// time spent sharing the device with the other stream.
#[derive(Clone, Copy, Debug, Default)]
pub struct GpuStages {
    /// Pinned input upload plus output zeroing.
    pub h2d: f32,
    /// Both square-trunk layers over every unique board in the batch.
    pub trunk: f32,
    /// Private rack queries (CRABNET2: private MLP and query) for every unique rack set.
    pub rack_query: f32,
    /// One fused kernel: board-square gather per unique row plus the
    /// rack-conditioned head and per-world reduction over eligible pairs.
    pub score: f32,
    /// CRABNET2 WDL, spread and heatmap heads.
    pub heads: f32,
    /// Winner (and optional trace and head) readback.
    pub d2h: f32,
}

impl std::ops::AddAssign for GpuStages {
    fn add_assign(&mut self, o: Self) {
        self.h2d += o.h2d;
        self.trunk += o.trunk;
        self.rack_query += o.rack_query;
        self.score += o.score;
        self.heads += o.heads;
        self.d2h += o.d2h;
    }
}

/// Bounded running totals over the engine's lifetime.
#[derive(Clone, Copy, Debug, Default)]
pub struct Totals {
    pub batches: usize,
    pub shards: usize,
    pub rows: usize,
    pub pairs: usize,
    pub bytes_up: usize,
    pub gpu_ms: f64,
    pub max_queue_delay_ms: f64,
    /// Board encodings: unique boards per batch, summed. A board split across
    /// batches is encoded once per batch it appears in.
    pub trunk_boards: usize,
    /// Trunk kernel launches (two layers per batch).
    pub trunk_launches: usize,
    /// Sums over batches when profiling.
    pub gpu_stages: GpuStages,
}

pub struct Stats {
    pub totals: Totals,
    /// Empty unless `Config::record_batches`.
    pub batches: Vec<BatchStat>,
    pub device_bytes: usize,
    pub pinned_bytes: usize,
}

impl Stats {
    /// Fraction of the span from first upload to last readback during which a
    /// stream had work in flight.
    pub fn duty_cycle(&self) -> f64 {
        let mut spans: Vec<(f32, f32)> = self.batches.iter().map(|b| (b.gpu_begin_ms, b.gpu_end_ms)).collect();
        spans.sort_by(|a, b| a.0.total_cmp(&b.0));
        let (mut busy, mut cur) = (0.0f64, None::<(f32, f32)>);
        for (s, e) in spans {
            cur = match cur {
                Some((cs, ce)) if s <= ce => Some((cs, ce.max(e))),
                Some((cs, ce)) => {
                    busy += f64::from(ce - cs);
                    Some((s, e))
                }
                None => Some((s, e)),
            };
        }
        let Some((cs, ce)) = cur else { return 0.0 };
        busy += f64::from(ce - cs);
        let first = self.batches.iter().map(|b| b.gpu_begin_ms).fold(f32::MAX, f32::min);
        let last = self.batches.iter().map(|b| b.gpu_end_ms).fold(0.0, f32::max);
        busy / f64::from(last - first)
    }
}

/// Live coalescing waits are sub-millisecond, but Windows rounds timed waits up
/// to its default 15.6 ms tick. Request 1 ms resolution while a live engine runs.
struct TimerResolution(bool);

#[cfg(windows)]
#[link(name = "winmm")]
unsafe extern "system" {
    fn timeBeginPeriod(ms: u32) -> u32;
    fn timeEndPeriod(ms: u32) -> u32;
}

impl TimerResolution {
    fn new(mode: Mode) -> Self {
        let live = matches!(mode, Mode::Live { .. });
        #[cfg(windows)]
        if live {
            assert_eq!(unsafe { timeBeginPeriod(1) }, 0, "timeBeginPeriod(1)");
        }
        Self(live)
    }
}

impl Drop for TimerResolution {
    fn drop(&mut self) {
        #[cfg(windows)]
        if self.0 {
            unsafe { timeEndPeriod(1) };
        }
    }
}

pub struct Engine {
    _timer: TimerResolution,
    dispatcher: JoinHandle<()>,
    completion: JoinHandle<(Totals, Vec<BatchStat>)>,
    device_bytes: usize,
    pinned_bytes: usize,
}

struct InFlight {
    slot: Slot,
    shards: Vec<Shard>,
    stat: BatchStat,
}

impl Engine {
    pub fn start(dev: &Arc<Device>, cfg: Config) -> (Client, Engine) {
        assert!(matches!(cfg.slots, 1 | 2));
        assert!(cfg.limits.rows < u32::MAX as usize);
        let (producer, queue) = batching::queue(cfg.ring, cfg.limits, cfg.mode);
        let slots: Vec<Slot> = (0..cfg.slots).map(|_| Slot::new(dev, cfg.limits)).collect();
        let device_bytes = slots.iter().map(Slot::device_bytes).sum();
        let pinned_bytes = slots
            .iter()
            .map(|s| {
                s.host_in.num_bytes()
                    + s.host_best.num_bytes()
                    + s.host_trace.num_bytes()
                    + 4
                    + s.net2.as_ref().map_or(0, |n| n.host_heads.num_bytes())
            })
            .sum();
        let origin = dev.ctx.new_event(Some(CUevent_flags::CU_EVENT_DEFAULT)).unwrap();
        origin.record(&dev.ctx.default_stream()).unwrap();
        origin.synchronize().unwrap();
        let (free_tx, free_rx) = bounded(cfg.slots);
        for s in slots {
            free_tx.send(s).unwrap();
        }
        let (done_tx, done_rx) = bounded::<InFlight>(cfg.slots);
        let d = dev.clone();
        let (limits, profile, record) = (cfg.limits, cfg.profile, cfg.record_batches);
        let dispatcher = std::thread::spawn(move || dispatch(&d, limits, profile, queue, free_rx, done_tx));
        let d = dev.clone();
        let completion = std::thread::spawn(move || complete(&d, origin, done_rx, free_tx, record));
        (
            Client { producer, limits: cfg.limits, residual: dev.residual, net2: dev.net2().is_some() },
            Engine { _timer: TimerResolution::new(cfg.mode), dispatcher, completion, device_bytes, pinned_bytes },
        )
    }

    /// Returns after every client is dropped and all submitted work is delivered.
    pub fn join(self) -> Stats {
        self.dispatcher.join().expect("dispatcher panicked");
        let (totals, batches) = self.completion.join().expect("completion thread panicked");
        Stats {
            totals,
            batches,
            device_bytes: self.device_bytes,
            pinned_bytes: self.pinned_bytes,
        }
    }
}

fn dispatch(
    dev: &Device,
    limits: Limits,
    profile: bool,
    mut queue: BatchQueue<Shard>,
    free: Receiver<Slot>,
    done: Sender<InFlight>,
) {
    dev.ctx.bind_to_thread().unwrap();
    loop {
        let Ok(mut slot) = free.recv() else { return };
        let Some(batch) = queue.next_batch() else { return };
        let staged = Instant::now();
        let shards: Vec<Shard> = batch.into_iter().map(|w| w.payload).collect();
        let queue_delay_ms = shards
            .iter()
            .map(|s| (staged - s.submitted).as_secs_f64() * 1e3)
            .fold(0.0, f64::max);

        let mut boards: HashMap<*const Afterboard, u32> = HashMap::new();
        // A rack set is its racks together with their private features.
        let key = |s: &Shard| (s.tables.as_ref().map(Arc::as_ptr), Arc::as_ptr(&s.racks), s.private.as_ref().map_or(std::ptr::null(), Arc::as_ptr));
        let mut racksets: HashMap<_, u32> = HashMap::new();
        let mut head_jobs = Vec::new();
        let mut works = Vec::with_capacity(shards.len());
        let mut blocks = Vec::new();
        let (mut rows, mut pairs, mut trace) = (0usize, 0usize, false);
        for (i, s) in shards.iter().enumerate() {
            let nb = boards.len() as u32;
            let board = *boards.entry(Arc::as_ptr(&s.board)).or_insert(nb);
            let nr = racksets.len() as u32;
            let rackset = *racksets.entry(key(s)).or_insert(nr);
            if s.heads {
                head_jobs.push(HeadRec { board, rackset, out: head_jobs.len() as u32, worlds: s.racks.len() as u32 });
            }
            works.push(WorkRec {
                board,
                rackset,
                id_base: s.rows.start as u32,
                row_start: rows as u32,
                trace: s.trace.map_or(u32::MAX, |w| w as u32),
                pad: [0; 3],
            });
            trace |= s.trace.is_some();
            let end = rows + s.rows.len();
            for begin in (rows..end).step_by(ROWS_PER_BLOCK) {
                blocks.push(BlockRec {
                    work: i as u32,
                    begin: begin as u32,
                    end: end.min(begin + ROWS_PER_BLOCK) as u32,
                    pad: 0,
                });
            }
            pairs += s.pairs;
            rows = end;
        }
        assert!(rows <= limits.rows && works.len() <= limits.boards && blocks.len() <= max_blocks(limits));
        let v2 = dev.net2().is_some();
        let feats = if v2 { racksets.len() } else { 0 };
        let mut layout = Layout::new(rows, works.len(), blocks.len(), boards.len(), racksets.len(), feats, head_jobs.len());

        let table_offset = layout.len;
        if dev.residual { layout.len += racksets.len() * 64 * TABLE_BYTES; }

        // The slot came back through the completion thread, so its previous
        // upload and readback have finished and the pinned buffers are free.
        let buf = slot.host_in.as_mut_slice().unwrap();
        unsafe {
            let base = buf.as_mut_ptr();
            let mut r = base.add(layout.rows) as *mut Row;
            for s in &shards {
                let src = &s.packed[s.rows.clone()];
                std::ptr::copy_nonoverlapping(src.as_ptr(), r, src.len());
                r = r.add(src.len());
            }
            std::ptr::copy_nonoverlapping(works.as_ptr(), base.add(layout.works) as *mut WorkRec, works.len());
            std::ptr::copy_nonoverlapping(blocks.as_ptr(), base.add(layout.blocks) as *mut BlockRec, blocks.len());
            std::ptr::copy_nonoverlapping(head_jobs.as_ptr(), base.add(layout.heads) as *mut HeadRec, head_jobs.len());
        }
        for s in &shards {
            let b = boards[&Arc::as_ptr(&s.board)] as usize;
            buf[layout.codes + b * SQUARES..][..SQUARES].copy_from_slice(&s.board.board);
            let rs = racksets[&key(s)] as usize;
            let dst = &mut buf[layout.racks + rs * 64 * 27..][..64 * 27];
            dst.fill(0);
            for (w, rack) in s.racks.iter().enumerate() {
                dst[w * 27..][..27].copy_from_slice(rack);
            }
            if let Some(tables) = &s.tables {
                let offset = table_offset + rs * 64 * TABLE_BYTES;
                for (i, tab) in tables.iter().enumerate() { buf[offset+i*TABLE_BYTES..][..TABLE_BYTES].copy_from_slice(tab); }
            }
            if let Some(private) = &s.private {
                let dst = &mut buf[layout.feats + rs * 64 * F * 4..][..64 * F * 4];
                dst.fill(0);
                for (w, x) in private.iter().enumerate() {
                    for (k, v) in x.iter().enumerate() {
                        dst[(w * F + k) * 4..][..4].copy_from_slice(&v.to_le_bytes());
                    }
                }
            }
        }
        assert!(v2 == shards.iter().all(|s| s.private.is_some()), "private features must match the engine version");

        let st = &slot.stream;
        let cu = st.cu_stream();
        let ptr = |s: &CudaSlice<u8>| s.device_ptr(st).0;
        let din = ptr(&slot.d_in);
        let (w, h1, h2, q) = (
            dev.weights.device_ptr(st).0,
            slot.d_h1.device_ptr(st).0,
            slot.d_h2.device_ptr(st).0,
            slot.d_q.device_ptr(st).0,
        );
        let (best, tr, err) = (
            slot.d_best.device_ptr(st).0,
            slot.d_trace.device_ptr(st).0,
            slot.d_err.device_ptr(st).0,
        );
        let (tr_leave, tr_match) = (tr + (limits.rows * 4) as u64, tr + (limits.rows * 8) as u64);
        let at = |off: usize| din + off as u64;
        let (rows_p, works_p, blocks_p, codes_p, racks_p) =
            (at(layout.rows), at(layout.works), at(layout.blocks), at(layout.codes), at(layout.racks));
        let (feats_p, heads_p) = (at(layout.feats), at(layout.heads));
        let (nb, nrs) = (boards.len() as u32, racksets.len() as u32);
        slot.start.record(st).unwrap();
        let mark = |i: usize| {
            if profile {
                slot.marks[i].record(st).unwrap();
            }
        };
        unsafe {
            result::memcpy_htod_async(din, &buf[..layout.len], cu).unwrap();
            result::memset_d8_async(best, 0, works.len() * 64 * 8, cu).unwrap();
            result::memset_d8_async(err, 0, 4, cu).unwrap();
            mark(0);
            let block = |x: u32| LaunchConfig { grid_dim: (x, 1, 1), block_dim: (1, 1, 1), shared_mem_bytes: 0 };
            let trunk = LaunchConfig { grid_dim: (nb, SQUARES as u32, 1), block_dim: (D as u32, 1, 1), shared_mem_bytes: 0 };
            let rq = LaunchConfig { grid_dim: (nrs, 64, 1), block_dim: (D as u32, 1, 1), ..block(0) };
            // The board encoding the score and head kernels read.
            let mut h = h2;
            match &dev.arch {
                Arch::V1 { trunk1, trunk2, rack_query } => {
                    st.launch_builder(trunk1).arg(&w).arg(&codes_p).arg(&h1).launch(trunk).unwrap();
                    st.launch_builder(trunk2).arg(&w).arg(&h1).arg(&h2).launch(trunk).unwrap();
                    mark(1);
                    st.launch_builder(rack_query).arg(&w).arg(&racks_p).arg(&q).launch(rq).unwrap();
                }
                Arch::V2 { layout: l, embed, res, pool, private_query, .. } => {
                    let n = slot.net2.as_ref().unwrap();
                    let (p, g) = (n.d_p.device_ptr(st).0, n.d_g.device_ptr(st).0);
                    st.launch_builder(embed).arg(&w).arg(&codes_p).arg(&h1).launch(trunk).unwrap();
                    let (mut src, mut dst) = (h1, h2);
                    for layer in 0..l.layers as u32 {
                        st.launch_builder(res).arg(&w).arg(&layer).arg(&src).arg(&dst).launch(trunk).unwrap();
                        std::mem::swap(&mut src, &mut dst);
                    }
                    h = src;
                    st.launch_builder(pool).arg(&h).arg(&g).launch(LaunchConfig { block_dim: (D as u32, 1, 1), ..block(nb) }).unwrap();
                    mark(1);
                    st.launch_builder(private_query).arg(&w).arg(&racks_p).arg(&feats_p).arg(&p).arg(&q).launch(rq).unwrap();
                }
            }
            mark(2);
            let sc = LaunchConfig { block_dim: (32 * WARPS, 1, 1), ..block(blocks.len() as u32) };
            st.launch_builder(&dev.score)
                .arg(&w)
                .arg(&at(table_offset))
                .arg(&rows_p)
                .arg(&works_p)
                .arg(&blocks_p)
                .arg(&racks_p)
                .arg(&h)
                .arg(&q)
                .arg(&best)
                .arg(&tr)
                .arg(&tr_leave)
                .arg(&tr_match)
                .arg(&err)
                .launch(sc)
                .unwrap();
            mark(3);
            if let (Arch::V2 { heads, .. }, false) = (&dev.arch, head_jobs.is_empty()) {
                let n = slot.net2.as_mut().unwrap();
                let (p, g, out) = (n.d_p.device_ptr(st).0, n.d_g.device_ptr(st).0, n.d_heads.device_ptr(st).0);
                let hc = LaunchConfig { grid_dim: (head_jobs.len() as u32, 64, 1), block_dim: (D as u32, 1, 1), shared_mem_bytes: 0 };
                st.launch_builder(heads).arg(&w).arg(&heads_p).arg(&h).arg(&g).arg(&p).arg(&out).launch(hc).unwrap();
                let len = head_jobs.len() * 64 * n.width;
                result::memcpy_dtoh_async(&mut n.host_heads.as_mut_slice().unwrap()[..len], out, cu).unwrap();
            }
            mark(4);
            result::memcpy_dtoh_async(&mut slot.host_best.as_mut_slice().unwrap()[..works.len() * 64], best, cu).unwrap();
            result::memcpy_dtoh_async(slot.host_err.as_mut_slice().unwrap(), err, cu).unwrap();
            if trace {
                let host = slot.host_trace.as_mut_slice().unwrap();
                let (logit, rest) = host.split_at_mut(limits.rows);
                let (leave, matched) = rest.split_at_mut(limits.rows);
                result::memcpy_dtoh_async(&mut logit[..rows], tr, cu).unwrap();
                result::memcpy_dtoh_async(&mut leave[..rows], tr_leave, cu).unwrap();
                result::memcpy_dtoh_async(&mut matched[..rows], tr_match, cu).unwrap();
            }
        }
        slot.done.record(st).unwrap();
        let stat = BatchStat {
            works: works.len(),
            boards: boards.len(),
            rows,
            pairs,
            bytes_up: layout.len,
            queue_delay_ms,
            stage_ms: staged.elapsed().as_secs_f64() * 1e3,
            gpu: profile.then(GpuStages::default),
            gpu_begin_ms: 0.0,
            gpu_end_ms: 0.0,
        };
        if done.send(InFlight { slot, shards, stat }).is_err() {
            return;
        }
    }
}

fn complete(
    dev: &Device,
    origin: CudaEvent,
    inflight: Receiver<InFlight>,
    free: Sender<Slot>,
    record: bool,
) -> (Totals, Vec<BatchStat>) {
    dev.ctx.bind_to_thread().unwrap();
    let mut totals = Totals::default();
    let mut stats = Vec::new();
    for InFlight { slot, shards, mut stat } in inflight {
        slot.done.synchronize().unwrap();
        let err = slot.host_err.as_slice().unwrap()[0];
        assert!(err == 0, "GPU scorer error flags {err:#x}: 1 = negative leave, 2 = NaN logit");
        stat.gpu_begin_ms = origin.elapsed_ms(&slot.start).unwrap();
        stat.gpu_end_ms = origin.elapsed_ms(&slot.done).unwrap();
        if let Some(g) = &mut stat.gpu {
            let m = &slot.marks;
            let t = |a: &CudaEvent, b: &CudaEvent| a.elapsed_ms(b).unwrap();
            *g = GpuStages {
                h2d: t(&slot.start, &m[0]),
                trunk: t(&m[0], &m[1]),
                rack_query: t(&m[1], &m[2]),
                score: t(&m[2], &m[3]),
                heads: t(&m[3], &m[4]),
                d2h: t(&m[4], &slot.done),
            };
            totals.gpu_stages += *g;
        }
        let best = slot.host_best.as_slice().unwrap();
        let trace = slot.host_trace.as_slice().unwrap();
        let (logits, rest) = trace.split_at(trace.len() / 3);
        let (leaves, matches) = rest.split_at(trace.len() / 3);
        let (mut row, mut job) = (0, 0);
        for (i, s) in shards.into_iter().enumerate() {
            let mut heads = Vec::new();
            if s.heads {
                let n = slot.net2.as_ref().unwrap();
                let out = &n.host_heads.as_slice().unwrap()[job * 64 * n.width..][..64 * n.width];
                let bins = n.width - 3 - SQUARES;
                heads = (0..s.racks.len())
                    .map(|w| {
                        let o = &out[w * n.width..][..n.width];
                        Heads { wdl: [o[0], o[1], o[2]], spread: o[3..3 + bins].to_vec(), heat: o[3 + bins..].to_vec() }
                    })
                    .collect();
                job += 1;
            }
            let mut traced = Vec::new();
            if let Some(world) = s.trace {
                for (j, m) in s.board.moves[s.rows.clone()].iter().enumerate() {
                    if m.worlds >> world & 1 != 0 {
                        traced.push(Traced {
                            action: (s.rows.start + j) as u32,
                            logit: logits[row + j],
                            leave: leaves[row + j],
                            matched: matches[row + j],
                        });
                    }
                }
            }
            row += s.rows.len();
            // A requester that gave up on its reply is not an error here.
            let _ = s.reply.send(ShardReply {
                best: best[i * 64..][..64].try_into().unwrap(),
                trace: traced,
                heads,
            });
        }
        totals.batches += 1;
        totals.shards += stat.works;
        totals.rows += stat.rows;
        totals.pairs += stat.pairs;
        totals.bytes_up += stat.bytes_up;
        totals.trunk_boards += stat.boards;
        totals.trunk_launches += dev.trunk_launches();
        totals.gpu_ms += f64::from(stat.gpu_end_ms - stat.gpu_begin_ms);
        totals.max_queue_delay_ms = totals.max_queue_delay_ms.max(stat.queue_delay_ms);
        if record {
            stats.push(stat);
        }
        // The dispatcher may already have exited; keep delivering the rest.
        let _ = free.send(slot);
    }
    (totals, stats)
}
