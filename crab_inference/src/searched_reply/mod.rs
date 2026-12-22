//! Predict a searched response from its exact afterboard and the responder's rack.
//! An oriented lane projection shares weights across all 15 rows and 15 columns.
mod reference;
use crate::fixture::Rng;
use crab_core::{
    movegen::{Kwg, Prepared},
    player::View,
    referee::premium,
};
use cudarc::{
    cublas::{CudaBlas, Gemm, GemmConfig, sys::cublasOperation_t::*},
    driver::*,
};
use std::{path::Path, sync::Arc};

const H: usize = 256;
const D: usize = 64;
const O: usize = 32;
const SHAPES: [(usize, usize); 4] = [(960, H), (64, H), (H, 15 * D), (D + 4, O)];
type Buf = CudaSlice<f32>;
type Result<T> = std::result::Result<T, String>;
fn err(e: impl std::fmt::Debug) -> String {
    format!("{e:?}")
}

#[derive(Clone)]
pub struct Query {
    pub(crate) cells: [[u32; 3]; 225],
    pub(crate) context: [f32; 64],
}
impl Query {
    /// The responding player's own rack, public afterboard and deduced unseen pool.
    pub fn new(lex: &Kwg, v: &View) -> Self {
        let board = Prepared::new(lex, &v.board);
        Self { cells: Self::public_cells(&board, &v.board), context: Self::context(v) }
    }
    /// Shared packed board inputs for the private-query and public-trunk scorers.
    pub fn public_cells(board: &Prepared<'_>, tiles: &[u8;225]) -> [[u32;3];225] {
        let mut cells = std::array::from_fn(|q| {
            let (l, w) = premium(q as u8);
            let a = board.cells[0][q];
            let b = board.cells[1][q];
            [
                u32::from(tiles[q])
                    | (u32::from(l - 1) << 9)
                    | (u32::from(w - 1) << 11)
                    | ((a.cross_score as u32) << 13)
                    | ((b.cross_score as u32) << 21)
                    | (u32::from(a.anchor) << 29)
                    | (u32::from(a.cross) << 30)
                    | (u32::from(b.cross) << 31),
                a.mask,
                b.mask,
            ]
        });
        // A main word must start and end at a boundary. A feasible bingo
        // span needs seven empty squares, an anchor and nonempty cross sets.
        // Letter order and rack feasibility remain for the learned scorer.
        for lane in 0..30 {
            let axis = usize::from(lane >= 15);
            let square = |offset| crab_core::lanes::lane_square(lane, offset);
            for start in 0..9 {
                if start > 0 && tiles[square(start - 1)] != 0 {
                    continue;
                }
                let (mut holes, mut anchored, mut triple) = (0, false, false);
                for end in start..15 {
                    let q = square(end);
                    let cell = board.cells[axis][q];
                    if cell.tile == 0 {
                        if holes == 7 || cell.mask == 0 {
                            break;
                        }
                        holes += 1;
                        anchored |= cell.anchor;
                        triple |= ((cells[q][0] >> 11) & 3) == 2;
                    }
                    if holes == 7 && anchored && (end == 14 || tiles[square(end + 1)] == 0) {
                        for j in start..=end {
                            let q = square(j);
                            if tiles[q] == 0 {
                                let mask = &mut cells[q][1 + axis];
                                let longest = ((*mask >> 27) & 15).max((end - start + 1) as u32);
                                *mask = (*mask & !(15 << 27))
                                    | (longest << 27)
                                    | (u32::from(triple) << 31);
                            }
                        }
                        break;
                    }
                }
            }
        }
        cells
    }
    fn context(v: &View) -> [f32; 64] {
        let mut context = [0.; 64];
        for t in 0..27 {
            context[t] = v.rack[t] as f32 / 7.;
            context[27 + t] = v.unseen[t] as f32 / 12.;
        }
        let bag = v.unseen.iter().map(|&n| usize::from(n)).sum::<usize>() - v.opponent_rack_size;
        context[54] = bag as f32 / 86.;
        context[55] = v.scores[0] as f32 / 400.;
        context[56] = v.scores[1] as f32 / 400.;
        context[57] = (v.scores[0] - v.scores[1]) as f32 / 100.;
        context[58] = v.scoreless as f32 / 6.;
        context[59] = v.opponent_rack_size as f32 / 7.;
        context[60] = 1.;
        context
    }
}

pub struct Example {
    pub query: Query,
    pub slots: [u16; 7],
    pub score: i16,
    pub twice_mp: u8,
}
impl Example {
    fn validate(&self) -> Result<()> {
        let used = self.slots.iter().position(|&s| s == 0).unwrap_or(7);
        let mut squares = [false; 225];
        if self.twice_mp > 2 || self.slots[used..].iter().any(|&s| s != 0) {
            return Err("invalid match or placement target".into());
        }
        for &slot in &self.slots[..used] {
            let q = usize::from(slot >> 6);
            if !(1..=225).contains(&q)
                || slot & 31 >= 26
                || squares[q - 1]
                || self.query.cells[q - 1][0] & 127 != 0
            {
                return Err("invalid placement square or letter".into());
            }
            squares[q - 1] = true;
        }
        Ok(())
    }
    fn labels(&self) -> [i32; 11] {
        let mut t = [0; 11];
        for (dst, slot) in t.iter_mut().zip(self.slots) {
            *dst = i32::from(slot);
        }
        t[7] = self.score.into();
        t[8] = self.slots.iter().take_while(|&&s| s != 0).count() as i32;
        t[9] = self.twice_mp.into();
        t
    }
}
pub struct Dataset {
    cells: CudaSlice<u32>,
    context: Buf,
    labels: CudaSlice<i32>,
    len: usize,
}
struct Tape {
    batch: usize,
    x: Buf,
    context: Buf,
    h: Buf,
    lines: Buf,
    s: Buf,
    z: Buf,
}
pub struct Model {
    stream: Arc<CudaStream>,
    module: Arc<CudaModule>,
    blas: CudaBlas,
    w: Vec<Buf>,
    moments: Vec<(Buf, Buf)>,
    step: i32,
    bingo_spans: bool,
}
macro_rules! kernel {
    ($model:expr, $name:literal, $config:expr, $($argument:expr),*) => {{
        let config = $config;
        let function = $model.module.load_function($name).map_err(err)?;
        let mut call = $model.stream.launch_builder(&function);
        $(call.arg($argument);)*
        unsafe { call.launch(config) }.map_err(err)?;
    }}
}
pub mod admission;
fn threads(n: usize) -> LaunchConfig {
    LaunchConfig::for_num_elems(n as u32)
}
impl Model {
    pub fn new(seed: u64, bingo_spans: bool) -> Result<Self> {
        let ctx = CudaContext::new(0).map_err(err)?;
        let stream = ctx.default_stream();
        let source = format!(
            "#define H {H}\n#define D {D}\n#define O {O}\n#define SPANS {}\n{}",
            u8::from(bingo_spans),
            include_str!("kernels.cu")
        );
        let ptx = cudarc::nvrtc::compile_ptx(source).map_err(err)?;
        let module = ctx.load_module(ptx).map_err(err)?;
        let blas = CudaBlas::new(stream.clone()).map_err(err)?;
        let mut rng = Rng::new(seed);
        let mut w = Vec::new();
        let mut moments = Vec::new();
        for (k, c) in SHAPES {
            let scale = (6. / k as f32).sqrt();
            let init = (0..k * c)
                .map(|_| ((rng.next() >> 40) as f32 / 8388608. - 1.) * scale)
                .collect::<Vec<_>>();
            w.push(stream.clone_htod(&init).map_err(err)?);
            moments.push((
                stream.alloc_zeros(k * c).map_err(err)?,
                stream.alloc_zeros(k * c).map_err(err)?,
            ));
        }
        Ok(Self {
            stream,
            module,
            blas,
            w,
            moments,
            step: 0,
            bingo_spans,
        })
    }
    fn zeros(&self, n: usize) -> Result<Buf> {
        self.stream.alloc_zeros(n).map_err(err)
    }
    fn mm(
        &self,
        r: usize,
        k: usize,
        c: usize,
        ta: bool,
        tb: bool,
        a: &Buf,
        b: &Buf,
    ) -> Result<Buf> {
        assert_eq!((a.len(), b.len()), (r * k, k * c));
        let cfg = GemmConfig {
            transa: if tb { CUBLAS_OP_T } else { CUBLAS_OP_N },
            transb: if ta { CUBLAS_OP_T } else { CUBLAS_OP_N },
            m: c as i32,
            n: r as i32,
            k: k as i32,
            alpha: 1.,
            beta: 0.,
            lda: if tb { k } else { c } as i32,
            ldb: if ta { r } else { k } as i32,
            ldc: c as i32,
        };
        let mut out = self.zeros(r * c)?;
        unsafe { self.blas.gemm(cfg, b, a, &mut out) }.map_err(err)?;
        Ok(out)
    }
    fn forward(&self, batch: &[&Query]) -> Result<Tape> {
        let b = batch.len();
        if !(1..=512).contains(&b) {
            return Err("expected 1..512 queries".into());
        }
        let cells = self
            .stream
            .clone_htod(
                &batch
                    .iter()
                    .flat_map(|e| e.cells.iter().flatten().copied())
                    .collect::<Vec<_>>(),
            )
            .map_err(err)?;
        let context = self
            .stream
            .clone_htod(&batch.iter().flat_map(|e| e.context).collect::<Vec<_>>())
            .map_err(err)?;
        self.board_forward(b, cells, context)
    }
    fn board_forward(&self, b: usize, cells: CudaSlice<u32>, context: Buf) -> Result<Tape> {
        let bi = b as i32;
        let rows = b * 30;
        let mut x = self.zeros(rows * 960)?;
        kernel!(self, "expand", threads(x.len()), &bi, &cells, &mut x);
        let h = self.mm(rows, 960, H, false, false, &x, &self.w[0])?;
        let (h, lines, s, z) = self.conditioned(b, &cells, &context, h)?;
        Ok(Tape {
            batch: b,
            x,
            context,
            h,
            lines,
            s,
            z,
        })
    }
    fn conditioned(
        &self,
        b: usize,
        cells: &CudaSlice<u32>,
        context: &Buf,
        mut h: Buf,
    ) -> Result<(Buf, Buf, Buf, Buf)> {
        let rows = b * 30;
        let squares = b * 225;
        let ctx = self.mm(b, 64, H, false, false, &context, &self.w[1])?;
        let n = h.len() as i32;
        kernel!(self, "condition", threads(h.len()), &n, &mut h, &ctx);
        let lines = self.mm(rows, H, 15 * D, false, false, &h, &self.w[2])?;
        let mut s = self.zeros(squares * (D + 4))?;
        let n = s.len() as i32;
        kernel!(
            self,
            "join",
            threads(s.len()),
            &n,
            &lines,
            cells,
            context,
            &mut s
        );
        let z = self.mm(squares, D + 4, O, false, false, &s, &self.w[3])?;
        Ok((h, lines, s, z))
    }
    /// Share each afterboard's two directional encodings across its sampled responders.
    /// Output order is group order followed by rack order within each group.
    pub fn predict_racks(&self, lex: &Kwg, boards: &[Vec<View>]) -> Result<Vec<[f32; 3]>> {
        let b = boards.iter().map(Vec::len).sum::<usize>();
        if !(1..=512).contains(&b) || boards.iter().any(Vec::is_empty) {
            return Err("expected 1..512 rack queries and nonempty board groups".into());
        }
        let representatives = boards.iter().map(|views| &views[0]).collect::<Vec<_>>();
        let bank = self.prepare_boards(lex, &representatives)?;
        let mut index = Vec::with_capacity(b);
        let mut contexts = Vec::with_capacity(b * 64);
        for (i, views) in boards.iter().enumerate() {
            for v in views {
                if v.board != views[0].board {
                    return Err("mixed boards in rack group".into());
                }
                index.push(i as i32);
                contexts.extend(Query::context(v));
            }
        }
        bank.forward(&index, &contexts)
    }
    pub fn prepare_boards(&self, lex: &Kwg, views: &[&View]) -> Result<BoardBank<'_>> {
        if !(1..=512).contains(&views.len()) {
            return Err("expected 1..512 afterboards".into());
        }
        let queries = views.iter().map(|v| Query::new(lex, v)).collect::<Vec<_>>();
        let unique = self
            .stream
            .clone_htod(
                &queries
                    .iter()
                    .flat_map(|q| q.cells.iter().flatten().copied())
                    .collect::<Vec<_>>(),
            )
            .map_err(err)?;
        let k = views.len();
        let ki = k as i32;
        let mut x = self.zeros(k * 30 * 960)?;
        kernel!(self, "expand", threads(x.len()), &ki, &unique, &mut x);
        let stem = self.mm(k * 30, 960, H, false, false, &x, &self.w[0])?;
        let boards = views
            .iter()
            .zip(queries)
            .map(|(view, query)| BankContext {
                inventory: std::array::from_fn(|t| view.rack[t] + view.unseen[t]),
                rack_size: view.rack.iter().map(|&n| usize::from(n)).sum(),
                context: query.context,
            })
            .collect();
        Ok(BoardBank {
            model: self,
            unique,
            stem,
            boards,
        })
    }
    fn bank_forward(
        &self,
        bank: &BoardBank<'_>,
        index: &[i32],
        contexts: &[f32],
    ) -> Result<Vec<[f32; 3]>> {
        let b = index.len();
        let bi = b as i32;
        let index = self.stream.clone_htod(index).map_err(err)?;
        let context = self.stream.clone_htod(contexts).map_err(err)?;
        let mut cells = self.stream.alloc_zeros::<u32>(b * 675).map_err(err)?;
        let mut h = self.zeros(b * 30 * H)?;
        kernel!(
            self,
            "repeat_board",
            threads(h.len()),
            &bi,
            &index,
            &bank.stem,
            &bank.unique,
            &mut h,
            &mut cells
        );
        let (_, _, _, z) = self.conditioned(b, &cells, &context, h)?;
        self.read_predictions(b, &z)
    }
    pub fn predict(&self, queries: &[&Query]) -> Result<Vec<[f32; 3]>> {
        let tape = self.forward(queries)?;
        self.read_predictions(tape.batch, &tape.z)
    }
    fn read_predictions(&self, b: usize, z: &Buf) -> Result<Vec<[f32; 3]>> {
        let mut out = self.zeros(b * 4)?;
        let dummy = self.stream.alloc_zeros::<i32>(1).map_err(err)?;
        let mut unused = self.zeros(1)?;
        let cfg = LaunchConfig {
            grid_dim: (b as u32, 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        let bi = b as i32;
        kernel!(
            self,
            "loss",
            cfg,
            z,
            &dummy,
            &mut unused,
            &mut out,
            &bi,
            &0i32
        );
        Ok(self
            .stream
            .clone_dtoh(&out)
            .map_err(err)?
            .chunks_exact(4)
            .map(|r| [64. * r[0], r[1], r[2]])
            .collect())
    }
    pub fn evaluate(&mut self, batch: &[&Example]) -> Result<Vec<[f32; 4]>> {
        self.step_batch(batch, None, false)
    }
    fn step_batch(
        &mut self,
        batch: &[&Example],
        audit: Option<&mut Vec<Vec<f32>>>,
        paired: bool,
    ) -> Result<Vec<[f32; 4]>> {
        for ex in batch {
            ex.validate()?;
        }
        let tape = self.forward(&batch.iter().map(|ex| &ex.query).collect::<Vec<_>>())?;
        let labels = self
            .stream
            .clone_htod(&batch.iter().flat_map(|e| e.labels()).collect::<Vec<_>>())
            .map_err(err)?;
        self.loss(tape, labels, None, audit, paired)
    }
    fn loss(
        &mut self,
        tape: Tape,
        labels: CudaSlice<i32>,
        lr: Option<f32>,
        audit: Option<&mut Vec<Vec<f32>>>,
        paired: bool,
    ) -> Result<Vec<[f32; 4]>> {
        let b = tape.batch;
        let bi = b as i32;
        let z = &tape.z;
        let mut dz = self.zeros(z.len())?;
        let mut out = self.zeros(b * 4)?;
        let cfg = LaunchConfig {
            grid_dim: (b as u32, 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        kernel!(self, "loss", cfg, z, &labels, &mut dz, &mut out, &bi, &1i32);
        if paired {
            kernel!(self, "pairgrad", cfg, z, &labels, &out, &mut dz, &bi);
        }
        if lr.is_some() || audit.is_some() {
            self.backward(tape, dz, lr, audit)?;
        }
        if lr.is_some() {
            return Ok(Vec::new());
        }
        Ok(self
            .stream
            .clone_dtoh(&out)
            .map_err(err)?
            .chunks_exact(4)
            .map(|r| r.try_into().unwrap())
            .collect())
    }
    fn backward(
        &mut self,
        tape: Tape,
        dz: Buf,
        lr: Option<f32>,
        mut audit: Option<&mut Vec<Vec<f32>>>,
    ) -> Result<()> {
        let Tape {
            batch: b,
            x,
            context,
            h,
            lines,
            s,
            ..
        } = tape;
        let rows = b * 30;
        let squares = b * 225;
        let g3 = self.mm(D + 4, squares, O, true, false, &s, &dz)?;
        let ds = self.mm(squares, O, D + 4, false, true, &dz, &self.w[3])?;
        let mut dl = self.zeros(lines.len())?;
        let n = dl.len() as i32;
        kernel!(self, "unjoin", threads(dl.len()), &n, &s, &ds, &mut dl);
        let g2 = self.mm(H, rows, 15 * D, true, false, &h, &dl)?;
        let mut dh = self.mm(rows, 15 * D, H, false, true, &dl, &self.w[2])?;
        let mut dc = self.zeros(b * H)?;
        let n = dh.len() as i32;
        kernel!(
            self,
            "splitgrad",
            threads(dh.len()),
            &n,
            &h,
            &mut dh,
            &mut dc
        );
        let g1 = self.mm(64, b, H, true, false, &context, &dc)?;
        let g0 = self.mm(960, rows, H, true, false, &x, &dh)?;
        if lr.is_some() {
            self.step += 1;
        }
        let bc1 = 1. - 0.9f32.powi(self.step);
        let bc2 = 1. - 0.999f32.powi(self.step);
        for (i, g) in [g0, g1, g2, g3].iter().enumerate() {
            if let Some(dst) = audit.as_deref_mut() {
                dst.push(self.stream.clone_dtoh(g).map_err(err)?);
            }
            let Some(lr) = lr else { continue };
            let (m, v) = &mut self.moments[i];
            let n = g.len() as i32;
            kernel!(
                self,
                "adam",
                threads(g.len()),
                &n,
                &lr,
                &bc1,
                &bc2,
                g,
                m,
                v,
                &mut self.w[i]
            );
        }
        Ok(())
    }
    pub fn upload(&self, examples: &[Example]) -> Result<Dataset> {
        if examples.is_empty() || examples.len() > i32::MAX as usize / 675 {
            return Err("dataset exceeds the device index range or is empty".into());
        }
        for ex in examples {
            ex.validate()?;
        }
        Ok(Dataset {
            cells: self
                .stream
                .clone_htod(
                    &examples
                        .iter()
                        .flat_map(|e| e.query.cells.iter().flatten().copied())
                        .collect::<Vec<_>>(),
                )
                .map_err(err)?,
            context: self
                .stream
                .clone_htod(
                    &examples
                        .iter()
                        .flat_map(|e| e.query.context)
                        .collect::<Vec<_>>(),
                )
                .map_err(err)?,
            labels: self
                .stream
                .clone_htod(
                    &examples
                        .iter()
                        .flat_map(Example::labels)
                        .collect::<Vec<_>>(),
                )
                .map_err(err)?,
            len: examples.len(),
        })
    }
    pub fn train(&mut self, data: &Dataset, ord: &[i32], lr: f32, paired: bool) -> Result<()> {
        let b = ord.len();
        if !(1..=512).contains(&b)
            || !ord.iter().all(|&i| i >= 0 && (i as usize) < data.len)
            || !(lr > 0. && lr.is_finite())
        {
            return Err("invalid train batch".into());
        }
        if paired
            && (!b.is_multiple_of(2)
                || !ord
                    .chunks_exact(2)
                    .all(|p| p[0] % 2 == 0 && p[1] == p[0] + 1))
        {
            return Err("broken sibling pair".into());
        }
        let bi = b as i32;
        let index = self.stream.clone_htod(ord).map_err(err)?;
        let mut cells = self.stream.alloc_zeros::<u32>(b * 675).map_err(err)?;
        let mut context = self.zeros(b * 64)?;
        let mut labels = self.stream.alloc_zeros::<i32>(b * 11).map_err(err)?;
        kernel!(
            self,
            "gather",
            threads(b * 675),
            &bi,
            &index,
            &data.cells,
            &data.context,
            &data.labels,
            &mut cells,
            &mut context,
            &mut labels
        );
        let tape = self.board_forward(b, cells, context)?;
        self.loss(tape, labels, Some(lr), None, paired)?;
        Ok(())
    }
    pub fn synchronize(&self) -> Result<()> {
        self.stream.synchronize().map_err(err)
    }
    pub fn load(path: &Path) -> Result<Self> {
        let bytes = std::fs::read(path).map_err(err)?;
        if !(bytes.starts_with(b"CRABSR02") || bytes.starts_with(b"CRABSR03")) {
            return Err("checkpoint version mismatch".into());
        }
        Self::decode_weights(&bytes, bytes.starts_with(b"CRABSR03"))
    }
    fn decode_weights(bytes: &[u8], spans: bool) -> Result<Self> {
        if bytes.len() != 8 + 4 * SHAPES.iter().map(|(k, c)| k * c).sum::<usize>() {
            return Err("wrong checkpoint size".into());
        }
        let mut model = Self::new(0, spans)?;
        let mut weights = bytes[8..]
            .chunks_exact(4)
            .map(|b| f32::from_le_bytes(b.try_into().unwrap()));
        for w in &mut model.w {
            let host = weights.by_ref().take(w.len()).collect::<Vec<_>>();
            if !host.iter().all(|v| v.is_finite()) {
                return Err("nonfinite checkpoint".into());
            }
            model.stream.memcpy_htod(&host, w).map_err(err)?;
        }
        Ok(model)
    }
    pub fn save(&self, path: &Path) -> Result<()> {
        let magic = if self.bingo_spans {
            b"CRABSR03"
        } else {
            b"CRABSR02"
        };
        self.save_weights(path, magic)
    }
    fn save_weights(&self, path: &Path, magic: &[u8; 8]) -> Result<()> {
        let mut bytes = magic.to_vec();
        for w in &self.w {
            let v = self.stream.clone_dtoh(w).map_err(err)?;
            if !v.iter().all(|x| x.is_finite()) {
                return Err("nonfinite weights".into());
            }
            bytes.extend(v.into_iter().flat_map(f32::to_le_bytes));
        }
        std::fs::write(path, bytes).map_err(err)
    }
}

/// GPU-resident public features. A rack query only changes the responder's
/// rack and the complementary unseen counts. Each board holds its own scores,
/// bag size and scoreless count. Preparing a new turn resets these fields.
pub struct BoardBank<'a> {
    model: &'a Model,
    unique: CudaSlice<u32>,
    stem: Buf,
    boards: Vec<BankContext>,
}
struct BankContext {
    inventory: crab_core::Rack,
    rack_size: usize,
    context: [f32; 64],
}
impl BoardBank<'_> {
    fn forward(&self, index: &[i32], contexts: &[f32]) -> Result<Vec<[f32; 3]>> {
        self.model.bank_forward(self, index, contexts)
    }
    /// World-major output, then candidate order within each common deal.
    pub fn common_racks(&self, racks: &[crab_core::Rack]) -> Result<Vec<[f32; 3]>> {
        let count = racks
            .len()
            .checked_mul(self.boards.len())
            .ok_or("rack batch overflow")?;
        if !(1..=512).contains(&count) {
            return Err("expected 1..512 board/rack queries".into());
        }
        let mut index = Vec::with_capacity(count);
        let mut contexts = Vec::with_capacity(64 * count);
        for rack in racks {
            let size = rack.iter().map(|&n| usize::from(n)).sum::<usize>();
            for (i, board) in self.boards.iter().enumerate() {
                if size != board.rack_size {
                    return Err("rack count differs from board template".into());
                }
                let mut c = board.context;
                for t in 0..27 {
                    c[t] = f32::from(rack[t]) / 7.;
                    c[t + 27] = f32::from(
                        board.inventory[t]
                            .checked_sub(rack[t])
                            .ok_or("rack exceeds board inventory")?,
                    ) / 12.;
                }
                index.push(i as i32);
                contexts.extend(c);
            }
        }
        self.forward(&index, &contexts)
    }
}
