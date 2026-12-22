//! Device-resident dataset, weights and optimizer state, and the kernel
//! sequence for one forward or training step. See kernels.cu.
use crate::data::Position;
use crab_core::movegen::Action;
use crab_inference::model::{D, LAYOUT as L, SQUARES, board_code, physical_tiles};
use cudarc::driver::{CudaContext, CudaFunction, CudaSlice, CudaStream, LaunchConfig, PushKernelArg};
use std::sync::Arc;

const ROW_WORDS: usize = 12;
const ROWS_PER_BLOCK: usize = 64;
const WEIGHT_CHUNK: usize = 1024;

struct Kernels {
    embed_fwd: CudaFunction,
    nbr_sum: CudaFunction,
    layer_fwd: CudaFunction,
    rack_query: CudaFunction,
    rows_fwd: CudaFunction,
    softmax_grad: CudaFunction,
    quartet_grad: CudaFunction,
    rows_back: CudaFunction,
    layer_back_weights: CudaFunction,
    layer_back_input: CudaFunction,
    embed_back: CudaFunction,
    adam: CudaFunction,
}

pub struct Trainer {
    stream: Arc<CudaStream>,
    k: Kernels,
    name: String,
    /// First row of each dataset position, plus the total.
    row_start: Vec<u32>,
    chosen: Vec<u32>,
    quartet_targets: Option<CudaSlice<f32>>,
    max_batch: usize,
    steps: i32,
    w: CudaSlice<f32>,
    grad: CudaSlice<f32>,
    m: CudaSlice<f32>,
    v: CudaSlice<f32>,
    codes: CudaSlice<u8>,
    racks: CudaSlice<u8>,
    rows: CudaSlice<u16>,
    logits: CudaSlice<f32>,
    g: CudaSlice<f32>,
    pos: CudaSlice<u32>,
    blocks: CudaSlice<u32>,
    loss: CudaSlice<f32>,
    query: CudaSlice<f32>,
    /// h0, its neighbour sums, h1, its neighbour sums, h2.
    h: [CudaSlice<f32>; 5],
    /// Gradients of h2, h1 and h0.
    dh: [CudaSlice<f32>; 3],
}

/// Self weights, neighbour weights and bias of the two trunk layers.
const LAYERS: [(usize, usize, usize); 2] = [(L.w1_self, L.w1_nbr, L.b1), (L.w2_self, L.w2_nbr, L.b2)];

/// SAFETY: buffers hold `cfg.grid_dim.0` slots of SQUARES * D values.
#[allow(clippy::too_many_arguments)]
unsafe fn layer_forward(
    st: &CudaStream,
    k: &Kernels,
    w: &CudaSlice<f32>,
    (ws, wn, b): (usize, usize, usize),
    input: &CudaSlice<f32>,
    nbr: &mut CudaSlice<f32>,
    out: &mut CudaSlice<f32>,
    cfg: LaunchConfig,
) {
    let (ws, wn, b) = (ws as i32, wn as i32, b as i32);
    unsafe {
        st.launch_builder(&k.nbr_sum).arg(input).arg(&mut *nbr).launch(cfg).unwrap();
        st.launch_builder(&k.layer_fwd).arg(w).arg(&ws).arg(&wn).arg(&b).arg(input).arg(&*nbr).arg(out).launch(cfg).unwrap();
    }
}

/// SAFETY: buffers hold `batch` slots of SQUARES * D values.
#[allow(clippy::too_many_arguments)]
unsafe fn layer_backward(
    st: &CudaStream,
    k: &Kernels,
    w: &CudaSlice<f32>,
    grad: &mut CudaSlice<f32>,
    (ws, wn, b): (usize, usize, usize),
    [input, nbr, out, dout]: [&CudaSlice<f32>; 4],
    din: &mut CudaSlice<f32>,
    batch: usize,
) {
    let (ws, wn, b) = (ws as i32, wn as i32, b as i32);
    let total = (batch * SQUARES) as i32;
    let chunk = WEIGHT_CHUNK as i32;
    unsafe {
        st.launch_builder(&k.layer_back_weights)
            .arg(&ws)
            .arg(&wn)
            .arg(&b)
            .arg(input)
            .arg(nbr)
            .arg(out)
            .arg(dout)
            .arg(grad)
            .arg(&total)
            .arg(&chunk)
            .launch(grid(D, (batch * SQUARES).div_ceil(WEIGHT_CHUNK), D))
            .unwrap();
        st.launch_builder(&k.layer_back_input).arg(w).arg(&ws).arg(&wn).arg(out).arg(dout).arg(din).launch(grid(batch, SQUARES, D)).unwrap();
    }
}

fn grid(x: usize, y: usize, threads: usize) -> LaunchConfig {
    LaunchConfig { grid_dim: (x as u32, y as u32, 1), block_dim: (threads as u32, 1, 1), shared_mem_bytes: 0 }
}

impl Trainer {
    pub fn new(weights: &[f32], data: &[Position], max_batch: usize) -> Self {
        assert_eq!(weights.len(), L.len);
        let ctx = CudaContext::new(0).expect("CUDA device");
        let mut src = format!("#define D {D}\n");
        for (name, off) in [
            ("EMBED", L.embed),
            ("POSITION", L.position),
            ("PLACED", L.placed),
            ("EXCHANGED", L.exchanged),
            ("KIND", L.kind),
            ("WR", L.wr),
            ("WL", L.wl),
            ("BQ", L.bq),
            ("LEAVE_V", L.leave_v),
            ("DUP_G", L.dup_g),
            ("ALPHA", L.alpha),
        ] {
            src += &format!("#define OFF_{name} {off}\n");
        }
        src += include_str!("kernels.cu");
        let module = ctx.load_module(cudarc::nvrtc::compile_ptx(src).expect("NVRTC compile")).expect("load module");
        let f = |name| module.load_function(name).expect(name);
        let k = Kernels {
            embed_fwd: f("embed_fwd"),
            nbr_sum: f("nbr_sum"),
            layer_fwd: f("layer_fwd"),
            rack_query: f("rack_query"),
            rows_fwd: f("rows_fwd"),
            softmax_grad: f("softmax_grad"),
            quartet_grad: f("quartet_grad"),
            rows_back: f("rows_back"),
            layer_back_weights: f("layer_back_weights"),
            layer_back_input: f("layer_back_input"),
            embed_back: f("embed_back"),
            adam: f("adam"),
        };

        let mut row_start = vec![0u32];
        let (mut codes, mut racks, mut rows) = (Vec::new(), Vec::new(), Vec::new());
        for p in data {
            codes.extend(p.board.iter().map(|&b| board_code(b) as u8));
            racks.extend(p.rack);
            for m in &p.moves {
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
                row[4..4 + tiles.len()].copy_from_slice(&tiles);
                rows.extend(row);
            }
            row_start.push(row_start.last().unwrap() + p.moves.len() as u32);
        }
        let total_rows = *row_start.last().unwrap() as usize;
        let chosen = data.iter().zip(&row_start).map(|(p, &start)| start + p.chosen as u32).collect();
        let stream = ctx.default_stream();
        let zeros = |n: usize| stream.alloc_zeros::<f32>(n).expect("device memory");
        let squares = max_batch * SQUARES * D;
        let block_cap = 4 * (total_rows / ROWS_PER_BLOCK + data.len());
        let this = Self {
            name: ctx.name().unwrap(),
            k,
            chosen,
            max_batch,
            steps: 0,
            w: stream.clone_htod(weights).unwrap(),
            grad: zeros(L.len),
            m: zeros(L.len),
            v: zeros(L.len),
            codes: stream.clone_htod(&codes).unwrap(),
            racks: stream.clone_htod(&racks).unwrap(),
            rows: stream.clone_htod(&rows).unwrap(),
            logits: zeros(total_rows),
            g: zeros(total_rows),
            pos: stream.alloc_zeros(4 * max_batch).unwrap(),
            blocks: stream.alloc_zeros(block_cap).unwrap(),
            loss: zeros(max_batch),
            query: zeros(max_batch * D),
            h: std::array::from_fn(|_| zeros(squares)),
            dh: std::array::from_fn(|_| zeros(squares)),
            row_start,
            quartet_targets: None,
            stream: stream.clone(),
        };
        this
    }

    pub fn name(&self) -> &str {
        &self.name
    }

    pub fn set_quartet_targets(&mut self, targets: &[f32]) {
        assert!(self.row_start.windows(2).all(|r| r[1] - r[0] == 4));
        assert_eq!(targets.len(), *self.row_start.last().unwrap() as usize);
        self.quartet_targets = Some(self.stream.clone_htod(targets).unwrap());
    }

    pub fn weights(&self) -> Vec<f32> {
        self.stream.clone_dtoh(&self.w).unwrap()
    }

    /// Uploads the batch tables and computes every row's logit. Returns the block count.
    fn forward(&mut self, ids: &[usize]) -> usize {
        assert!(!ids.is_empty() && ids.len() <= self.max_batch);
        let (mut pos, mut blocks) = (Vec::new(), Vec::new());
        for (slot, &id) in ids.iter().enumerate() {
            let (begin, end) = (self.row_start[id], self.row_start[id + 1]);
            pos.extend([id as u32, begin, end, self.chosen[id]]);
            for first in (begin..end).step_by(ROWS_PER_BLOCK) {
                blocks.extend([slot as u32, first, end.min(first + ROWS_PER_BLOCK as u32), 0]);
            }
        }
        let st = &self.stream;
        st.memcpy_htod(&pos, &mut self.pos).unwrap();
        st.memcpy_htod(&blocks, &mut self.blocks).unwrap();
        let squares = grid(ids.len(), SQUARES, D);
        let [h0, n0, h1, n1, h2] = &mut self.h;
        // SAFETY: every kernel indexes within the buffers sized in `new` for
        // max_batch slots and the dataset's rows; argument lists match kernels.cu.
        unsafe {
            st.launch_builder(&self.k.embed_fwd).arg(&self.w).arg(&self.codes).arg(&self.pos).arg(&mut *h0).launch(squares).unwrap();
            layer_forward(st, &self.k, &self.w, LAYERS[0], h0, n0, h1, squares);
            layer_forward(st, &self.k, &self.w, LAYERS[1], h1, n1, h2, squares);
            st.launch_builder(&self.k.rack_query)
                .arg(&self.w)
                .arg(&self.racks)
                .arg(&self.pos)
                .arg(&mut self.query)
                .launch(grid(ids.len(), 1, D))
                .unwrap();
            st.launch_builder(&self.k.rows_fwd)
                .arg(&self.w)
                .arg(&self.rows)
                .arg(&self.blocks)
                .arg(&self.pos)
                .arg(&self.racks)
                .arg(&*h2)
                .arg(&self.query)
                .arg(&mut self.logits)
                .launch(grid(blocks.len() / 4, 1, 32))
                .unwrap();
        }
        blocks.len() / 4
    }

    /// Logits for each position, in its row order.
    pub fn logits(&mut self, ids: &[usize]) -> Vec<Vec<f32>> {
        let mut out = Vec::with_capacity(ids.len());
        for batch in ids.chunks(self.max_batch) {
            self.forward(batch);
            for &id in batch {
                let rows = self.row_start[id] as usize..self.row_start[id + 1] as usize;
                out.push(self.stream.clone_dtoh(&self.logits.slice(rows)).unwrap());
            }
        }
        out
    }

    /// Mean loss over the batch, leaving its gradient in the device buffer.
    fn backward(&mut self, ids: &[usize]) -> f32 {
        let blocks = self.forward(ids);
        let st = &self.stream;
        let scale = 1.0 / ids.len() as f32;
        let batch = ids.len() as i32;
        let [h0, n0, h1, n1, h2] = &self.h;
        let [d2, d1, d0] = &mut self.dh;
        st.memset_zeros(&mut self.grad).unwrap();
        st.memset_zeros(d2).unwrap();
        // SAFETY: as in `forward`.
        unsafe {
            if let Some(targets) = &self.quartet_targets {
                st.launch_builder(&self.k.quartet_grad)
                    .arg(&self.pos).arg(&self.logits).arg(targets)
                    .arg(&mut self.g).arg(&mut self.loss).arg(&scale)
                    .launch(grid(ids.len(), 1, 1)).unwrap();
            } else {
                st.launch_builder(&self.k.softmax_grad)
                    .arg(&self.pos)
                    .arg(&self.logits)
                    .arg(&mut self.g)
                    .arg(&mut self.loss)
                    .arg(&scale)
                    .launch(grid(ids.len(), 1, 256))
                    .unwrap();
            }
            st.launch_builder(&self.k.rows_back)
                .arg(&self.w)
                .arg(&self.rows)
                .arg(&self.blocks)
                .arg(&self.pos)
                .arg(&self.racks)
                .arg(h2)
                .arg(&self.query)
                .arg(&self.g)
                .arg(&mut self.grad)
                .arg(&mut *d2)
                .launch(grid(blocks, 1, 32))
                .unwrap();
            layer_backward(st, &self.k, &self.w, &mut self.grad, LAYERS[1], [h1, n1, h2, &*d2], d1, ids.len());
            layer_backward(st, &self.k, &self.w, &mut self.grad, LAYERS[0], [h0, n0, h1, &*d1], d0, ids.len());
            st.launch_builder(&self.k.embed_back)
                .arg(&self.codes)
                .arg(&self.pos)
                .arg(&*d0)
                .arg(&mut self.grad)
                .arg(&batch)
                .launch(grid(SQUARES, 1, D))
                .unwrap();
        }
        let loss = st.clone_dtoh(&self.loss).unwrap();
        loss[..ids.len()].iter().sum::<f32>() * scale
    }

    pub fn loss_and_gradient(&mut self, ids: &[usize]) -> (f32, Vec<f32>) {
        let loss = self.backward(ids);
        (loss, self.stream.clone_dtoh(&self.grad).unwrap())
    }

    /// One Adam step on the batch. Decay skips the leave values and alpha.
    pub fn step(&mut self, ids: &[usize], lr: f32, decay: f32) -> f32 {
        let loss = self.backward(ids);
        self.steps += 1;
        let n = L.len as i32;
        let bias1 = 1.0 - 0.9f32.powi(self.steps);
        let bias2 = 1.0 - 0.999f32.powi(self.steps);
        let decay_end = L.leave_v as i32;
        // SAFETY: the four buffers hold `n` elements.
        unsafe {
            self.stream
                .launch_builder(&self.k.adam)
                .arg(&mut self.w)
                .arg(&self.grad)
                .arg(&mut self.m)
                .arg(&mut self.v)
                .arg(&n)
                .arg(&lr)
                .arg(&bias1)
                .arg(&bias2)
                .arg(&decay)
                .arg(&decay_end)
                .launch(grid(L.len.div_ceil(256), 1, 256))
                .unwrap();
        }
        loss
    }
}
