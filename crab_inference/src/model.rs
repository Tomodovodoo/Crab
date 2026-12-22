//! Fixed-weight instance of the intended reply scorer and its expanded per-rack
//! CPU reference. A board-only trunk embeds every square of an afterboard once.
//! Each placement gathers the embeddings of its new squares. Each eligible
//! world then scores the action against a query built from that actor's
//! private rack and the resulting leave.
//!
//! value(row, world) = alpha * score
//!     + sum_c a[row][c] * tanh(bq[c] + rack.wr[c] + leave.wl[c])
//!     + sum_t v[t] * leave[t] + g[t] * max(leave[t] - 1, 0)
use crab_core::Rack;
use crab_core::movegen::{Action, PackedMove};

/// Channel width of square, action and query embeddings (f32 throughout).
pub const D: usize = 64;
pub const SQUARES: usize = 225;
/// Board codes: 0 empty, 1..=26 natural, 27..=52 blank-as-letter.
const BOARD_CODES: usize = 53;
/// Placed tile codes: letter 0..26, plus 26 for a blank-as-letter.
const PLACED_CODES: usize = 52;

/// Offsets into the flat f32 weight buffer, in elements.
#[derive(Clone, Copy)]
pub struct Layout {
    pub embed: usize,
    pub position: usize,
    pub w1_self: usize,
    pub w1_nbr: usize,
    pub b1: usize,
    pub w2_self: usize,
    pub w2_nbr: usize,
    pub b2: usize,
    pub placed: usize,
    pub exchanged: usize,
    pub kind: usize,
    pub wr: usize,
    pub wl: usize,
    pub bq: usize,
    pub leave_v: usize,
    pub dup_g: usize,
    pub alpha: usize,
    pub len: usize,
}

pub const LAYOUT: Layout = {
    let embed = 0;
    let position = embed + BOARD_CODES * D;
    let w1_self = position + SQUARES * D;
    let w1_nbr = w1_self + D * D;
    let b1 = w1_nbr + D * D;
    let w2_self = b1 + D;
    let w2_nbr = w2_self + D * D;
    let b2 = w2_nbr + D * D;
    let placed = b2 + D;
    let exchanged = placed + PLACED_CODES * D;
    let kind = exchanged + 27 * D;
    let wr = kind + 3 * D;
    let wl = wr + 27 * D;
    let bq = wl + 27 * D;
    let leave_v = bq + D;
    let dup_g = leave_v + 27;
    let alpha = dup_g + 27;
    Layout {
        embed,
        position,
        w1_self,
        w1_nbr,
        b1,
        w2_self,
        w2_nbr,
        b2,
        placed,
        exchanged,
        kind,
        wr,
        wl,
        bq,
        leave_v,
        dup_g,
        alpha,
        len: alpha + 1,
    }
};

pub struct Weights(pub Vec<f32>);

/// Checkpoint magic. A file is `CRABPOL1`, u32 D, u32 element count, then that
/// many f32 values, all little-endian, in LAYOUT order, and nothing after.
pub const MAGIC: &[u8; 8] = b"CRABPOL1";

impl Weights {
    pub fn load(path: &std::path::Path) -> Result<Self, String> {
        let bytes = std::fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
        Self::from_bytes(&bytes).map_err(|e| format!("{}: {e}", path.display()))
    }

    pub fn from_bytes(bytes: &[u8]) -> Result<Self, String> {
        if bytes.len() < 16 || &bytes[..8] != MAGIC {
            return Err("not a CRABPOL1 checkpoint".into());
        }
        let word = |i: usize| u32::from_le_bytes(bytes[i..i + 4].try_into().unwrap()) as usize;
        let (d, n) = (word(8), word(12));
        if d != D || n != LAYOUT.len {
            return Err(format!("expected D={D} and {} weights, found D={d} and {n}", LAYOUT.len));
        }
        if bytes.len() != 16 + 4 * n {
            return Err(format!("expected {} bytes, found {}", 16 + 4 * n, bytes.len()));
        }
        let w: Vec<f32> = bytes[16..].chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect();
        if let Some(i) = w.iter().position(|x| !x.is_finite()) {
            return Err(format!("non-finite weight at element {i}"));
        }
        Ok(Self(w))
    }

    pub fn to_bytes(&self) -> Vec<u8> {
        assert_eq!(self.0.len(), LAYOUT.len);
        let mut out = Vec::with_capacity(16 + 4 * self.0.len());
        out.extend(MAGIC);
        out.extend((D as u32).to_le_bytes());
        out.extend((self.0.len() as u32).to_le_bytes());
        out.extend(self.0.iter().flat_map(|x| x.to_le_bytes()));
        out
    }

    /// FNV-1a over the checkpoint bytes, to identify weights in logs.
    pub fn fingerprint(&self) -> u64 {
        self.to_bytes().iter().fold(0xcbf2_9ce4_8422_2325, |h, &b| (h ^ u64::from(b)).wrapping_mul(0x100_0000_01b3))
    }

    /// Deterministic untrained initialization from a seed.
    pub fn fixed(seed: u64) -> Self {
        let mut state = seed;
        let mut next = || {
            state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
            let mut z = state;
            z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            ((z ^ (z >> 31)) >> 40) as f32 / (1u64 << 24) as f32 * 2.0 - 1.0
        };
        let l = LAYOUT;
        let mut w: Vec<f32> = (0..l.len).map(|_| next()).collect();
        let scale = |w: &mut Vec<f32>, start: usize, len: usize, s: f32| {
            w[start..start + len].iter_mut().for_each(|x| *x *= s)
        };
        let fan = (1.0 / (2.0 * D as f32)).sqrt();
        scale(&mut w, l.w1_self, 2 * D * D, fan);
        scale(&mut w, l.w2_self, 2 * D * D, fan);
        scale(&mut w, l.placed, PLACED_CODES * D, 0.5);
        scale(&mut w, l.wr, 2 * 27 * D, 0.4);
        scale(&mut w, l.leave_v, 54, 2.0);
        w[l.alpha] = 1.0;
        Self(w)
    }
}

pub fn board_code(byte: u8) -> usize {
    match byte {
        0 => 0,
        b if b & 128 != 0 => 26 + usize::from(b & 127),
        b => usize::from(b),
    }
}

/// Two-layer square trunk over the 4-neighbourhood: [SQUARES][D].
pub fn embed_board(w: &Weights, board: &[u8; 225]) -> Vec<f32> {
    let l = LAYOUT;
    let w = &w.0;
    let mut h: Vec<f32> = (0..SQUARES * D)
        .map(|i| w[l.embed + board_code(board[i / D]) * D + i % D] + w[l.position + i])
        .collect();
    for (ws, wn, b) in [(l.w1_self, l.w1_nbr, l.b1), (l.w2_self, l.w2_nbr, l.b2)] {
        let mut out = vec![0.0f32; SQUARES * D];
        for s in 0..SQUARES {
            let mut nbr = [0.0f32; D];
            for n in neighbours(s) {
                for c in 0..D {
                    nbr[c] += h[n * D + c];
                }
            }
            for c in 0..D {
                let mut o = w[b + c];
                for k in 0..D {
                    o += w[ws + k * D + c] * h[s * D + k] + w[wn + k * D + c] * nbr[k];
                }
                out[s * D + c] = o.max(0.0);
            }
        }
        h = out;
    }
    h
}

/// Same visiting order as the kernel: up, left, right, down.
fn neighbours(s: usize) -> impl Iterator<Item = usize> {
    let (r, c) = (s / 15, s % 15);
    [
        (r > 0).then(|| s - 15),
        (c > 0).then(|| s - 1),
        (c < 14).then(|| s + 1),
        (r < 14).then(|| s + 15),
    ]
    .into_iter()
    .flatten()
}

/// Physical tiles consumed by an action, one entry per tile.
pub fn physical_tiles(action: &Action) -> Vec<u8> {
    match action {
        Action::Place(slots) => slots
            .iter()
            .take_while(|&&s| s != 0)
            .map(|&s| if s & 32 != 0 { 26 } else { (s & 31) as u8 })
            .collect(),
        Action::Exchange(r) => (0..27u8)
            .flat_map(|t| std::iter::repeat_n(t, usize::from(r[usize::from(t)])))
            .collect(),
        Action::Pass => Vec::new(),
    }
}

/// Expanded per-world reference over every eligible action of every world.
pub struct Reference {
    actions: Vec<[f32; D]>,
}

/// One scored action-world pair: total logit and its leave-only term.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Scored {
    pub action: u32,
    pub logit: f32,
    pub leave: f32,
}

impl Reference {
    pub fn new(w: &Weights, board: &[u8; 225], moves: &[PackedMove]) -> Self {
        let l = LAYOUT;
        let h = embed_board(w, board);
        let w = &w.0;
        let actions = moves
            .iter()
            .map(|m| {
                let mut a = [0.0f32; D];
                let kind = match m.action {
                    Action::Place(_) => 0,
                    Action::Exchange(_) => 1,
                    Action::Pass => 2,
                };
                a.copy_from_slice(&w[l.kind + kind * D..][..D]);
                if let Action::Place(slots) = m.action {
                    for &s in slots.iter().take_while(|&&s| s != 0) {
                        let square = usize::from(s >> 6) - 1;
                        let code = usize::from(s & 31) + if s & 32 != 0 { 26 } else { 0 };
                        for c in 0..D {
                            a[c] += h[square * D + c] + w[l.placed + code * D + c];
                        }
                    }
                } else {
                    for t in physical_tiles(&m.action) {
                        for c in 0..D {
                            a[c] += w[l.exchanged + usize::from(t) * D + c];
                        }
                    }
                }
                a
            })
            .collect();
        Self { actions }
    }

    /// All eligible actions for one world in action order.
    pub fn scores(&self, w: &Weights, moves: &[PackedMove], rack: &Rack, world: usize) -> Vec<Scored> {
        let l = LAYOUT;
        let w = &w.0;
        let mut out = Vec::new();
        for (id, m) in moves.iter().enumerate() {
            if m.worlds >> world & 1 == 0 {
                continue;
            }
            let leave: Vec<i32> = (0..27).map(|t| i32::from(rack[t]) - i32::from(m.consumed[t])).collect();
            assert!(leave.iter().all(|&x| x >= 0), "world {world} cannot supply action {id}");
            let mut logit = w[l.alpha] * m.score as f32;
            for c in 0..D {
                let mut q = w[l.bq + c];
                for t in 0..27 {
                    q += rack[t] as f32 * w[l.wr + t * D + c] + leave[t] as f32 * w[l.wl + t * D + c];
                }
                logit += self.actions[id][c] * q.tanh();
            }
            let mut leave_value = 0.0;
            for t in 0..27 {
                leave_value += w[l.leave_v + t] * leave[t] as f32 + w[l.dup_g + t] * (leave[t] - 1).max(0) as f32;
            }
            out.push(Scored { action: id as u32, logit: logit + leave_value, leave: leave_value });
        }
        out
    }

    /// Argmax per world, ties to the lowest action index.
    pub fn best(&self, w: &Weights, moves: &[PackedMove], racks: &[Rack]) -> Vec<Option<Scored>> {
        (0..racks.len())
            .map(|world| {
                self.scores(w, moves, &racks[world], world)
                    .into_iter()
                    .reduce(|b, s| if s.logit > b.logit { s } else { b })
            })
            .collect()
    }
}
