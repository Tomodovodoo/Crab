//! CRABNET2: multi-head scorer over the same packed rows as CRABPOL1.
//!
//! Inputs are one observer's view only: the public board, and per world a
//! private feature vector built from that observer's `Observation` (own rack,
//! unseen pool, scores, bag, scoreless count, whether the observer is to move).
//!
//! Board trunk (shared by every world and row of an afterboard):
//!   h0[s] = embed[code(board[s])] + position[s]
//!   for each layer: h[s] += relu(b + h[s].w_self + (sum of in-board 4-neighbours of h).w_nbr)
//!   H = final h, g = mean over squares of H
//! Private state per world: p = relu(relu(x.wp1 + bp1).wp2 + bp2)
//! Legal-move policy, per eligible (row, world):
//!   a = kind[k] + sum over placed tiles (H[square] + placed[code]) | sum over exchanged tiles exchanged[tile]
//!   q = bq + rack.(wr + wl) + p.wpq - consumed.wl      (= bq + rack.wr + leave.wl + p.wpq)
//!   logit = alpha * score + sum_c a[c] tanh(q[c]) + sum_t leave_v[t] leave[t] + dup_g[t] max(leave[t] - 1, 0)
//! Position heads, per world, from the observer's perspective:
//!   z = relu(bv + g.wvg + p.wvp)
//!   wdl = z.wwdl + bwdl                        (win, draw, loss logits)
//!   spread = z.wsp + bsp                       (final spread bins, see `spread_bin`)
//!   heat[s] = bheat[s] + sum_c H[s][c] (z.wheat)[c]   (logit that the side to move's next move places a tile on s)
use crate::model::{D, SQUARES, board_code, physical_tiles};
use crab_core::Rack;
use crab_core::klv::Klv;
use crab_core::movegen::{Action, PackedMove};
use crab_core::referee::Public;
use crab_core::{Observation, Seat};

pub const MAGIC: &[u8; 8] = b"CRABNET2";
/// Private feature width (zero padded).
pub const F: usize = 64;
/// Spread bins are `BIN_WIDTH` points wide, centred on multiples of it.
pub const BIN_WIDTH: i32 = 10;

/// Private inputs of the observer for one world.
pub type Private = [f32; F];

/// Feature order: rack[27], unseen[27], bag/100, opponent rack size/7,
/// own score/100, opponent score/100, spread/100, scoreless/6, to-move flag.
pub fn private_features(rack: &Rack, unseen: &Rack, bag: usize, opponent_rack: usize, scores: [i32; 2], scoreless: u8, to_move: bool) -> Private {
    let mut x = [0.0; F];
    for t in 0..27 {
        x[t] = f32::from(rack[t]);
        x[27 + t] = f32::from(unseen[t]);
    }
    x[54] = bag as f32 / 100.0;
    x[55] = opponent_rack as f32 / 7.0;
    x[56] = scores[0] as f32 / 100.0;
    x[57] = scores[1] as f32 / 100.0;
    x[58] = (scores[0] - scores[1]) as f32 / 100.0;
    x[59] = f32::from(scoreless) / 6.0;
    x[60] = f32::from(u8::from(to_move));
    x
}

/// Encodes exactly what `seat` observes. Scores are observer first.
pub fn observe<H>(obs: &Observation<'_, Public, H>, seat: Seat) -> ([u8; 225], Private) {
    let me = seat as usize;
    let p = obs.public;
    let x = private_features(
        &obs.own.rack,
        &obs.unseen,
        obs.bag_size,
        obs.opponent_rack_size,
        [p.scores[me], p.scores[1 - me]],
        p.scoreless,
        p.turn == me,
    );
    (crab_core::referee::scalar_board(&p.board), x)
}

/// The static policy's leave term for `leave`, as `crab_core::player::leave_term`
/// with `opponent` (`static_opponent`), rounded to 1/128 point as the trainer
/// packs it. Static equity is score plus this term.
pub fn klv_term(klv: &Klv, leave: &Rack, opponent: Option<&Rack>) -> f32 {
    quantize(crab_core::player::leave_term(klv, opponent)(leave))
}

fn quantize(x: f32) -> f32 {
    (x * 128.0).round().clamp(-32768.0, 32767.0) / 128.0
}

/// The static policy's exact leave term of every move, for the mover holding `rack`.
pub fn static_leave_terms(klv: &Klv, rack: &Rack, moves: &[PackedMove], opponent: Option<&Rack>) -> Vec<f32> {
    let term = crab_core::player::leave_term(klv, opponent);
    moves
        .iter()
        .map(|m| {
            let leave: Rack = std::array::from_fn(|t| rack[t].checked_sub(m.consumed[t]).expect("the rack supplies the move"));
            term(&leave)
        })
        .collect()
}

/// `klv_term` of every move: `static_leave_terms` rounded to 1/128 point.
pub fn klv_terms(klv: &Klv, rack: &Rack, moves: &[PackedMove], opponent: Option<&Rack>) -> Vec<f32> {
    static_leave_terms(klv, rack, moves, opponent).into_iter().map(quantize).collect()
}

/// What the static policy treats as the opponent's rack: with an empty bag,
/// every tile the mover cannot see (all of it is on the opponent's rack).
pub fn static_opponent(board: &[u8; 225], rack: &Rack, bag: usize) -> Option<Rack> {
    (bag == 0).then(|| {
        let mut unseen = [0u8; 27];
        for tile in crate::fixture::unseen(board, rack) {
            unseen[usize::from(tile)] += 1;
        }
        unseen
    })
}

/// Spread bin for a final spread (observer minus opponent), clamped to the ends.
pub fn spread_bin(spread: i32, bins: usize) -> usize {
    let half = (bins / 2) as i32;
    ((spread as f64 / BIN_WIDTH as f64).round() as i32).clamp(-half, half) as usize + bins / 2
}

#[derive(Clone, Copy, Debug)]
pub struct Layout {
    pub layers: usize,
    pub bins: usize,
    pub embed: usize,
    pub position: usize,
    /// Per layer: w_self [D][D], w_nbr [D][D], b [D].
    pub trunk: usize,
    pub wp1: usize,
    pub bp1: usize,
    pub wp2: usize,
    pub bp2: usize,
    pub placed: usize,
    pub exchanged: usize,
    pub kind: usize,
    pub wr: usize,
    pub wl: usize,
    pub wpq: usize,
    pub bq: usize,
    pub leave_v: usize,
    pub dup_g: usize,
    pub alpha: usize,
    pub wvg: usize,
    pub wvp: usize,
    pub bv: usize,
    pub wwdl: usize,
    pub bwdl: usize,
    pub wsp: usize,
    pub bsp: usize,
    pub wheat: usize,
    pub bheat: usize,
    /// Candidate match-point head, appended last: per legal row,
    /// match_logit = sum_c (g[c] a[c] + m[c]) t[c] + b0 + beta * score
    ///               + sum_tile leave_w[tile] * (rack[tile] - consumed[tile]),
    /// with a the row embedding and t the tanh'd rack query of the policy
    /// logit. sigmoid(match_logit) is the root mover's expected match points
    /// (win 1, draw 0.5, loss 0). Checkpoints written before the head end at
    /// `match_g`; they load with the block zeroed and keep their bytes.
    pub match_g: usize,
    pub match_m: usize,
    pub match_b0: usize,
    pub match_beta: usize,
    pub match_leave: usize,
    /// Opt-in static-equity base of the policy logit, appended after the
    /// match-point head: every row's policy logit adds
    /// klv_beta * (score + klv_term), with `klv_term` the static policy's
    /// leave term (see `klv_term`). Zero, or absent from the checkpoint, is
    /// the plain CRABNET2 logit.
    pub klv_beta: usize,
    pub len: usize,
}

/// Floats in the match-point block.
pub const MATCH: usize = 2 * D + 2 + 27;

pub const LAYER: usize = 2 * D * D + D;

impl Layout {
    pub fn new(layers: usize, bins: usize) -> Self {
        assert!(layers >= 1 && bins % 2 == 1);
        let mut at = 0;
        let mut take = |n: usize| {
            let o = at;
            at += n;
            o
        };
        let embed = take(53 * D);
        let position = take(SQUARES * D);
        let trunk = take(layers * LAYER);
        let (wp1, bp1, wp2, bp2) = (take(F * D), take(D), take(D * D), take(D));
        let (placed, exchanged, kind) = (take(52 * D), take(27 * D), take(3 * D));
        let (wr, wl, wpq, bq) = (take(27 * D), take(27 * D), take(D * D), take(D));
        let (leave_v, dup_g, alpha) = (take(27), take(27), take(1));
        let (wvg, wvp, bv) = (take(D * D), take(D * D), take(D));
        let (wwdl, bwdl) = (take(D * 3), take(3));
        let (wsp, bsp) = (take(D * bins), take(bins));
        let (wheat, bheat) = (take(D * D), take(SQUARES));
        let (match_g, match_m, match_b0, match_beta, match_leave) = (take(D), take(D), take(1), take(1), take(27));
        let klv_beta = take(1);
        let len = take(0);
        Self {
            layers, bins, embed, position, trunk, wp1, bp1, wp2, bp2, placed, exchanged, kind, wr, wl, wpq, bq,
            leave_v, dup_g, alpha, wvg, wvp, bv, wwdl, bwdl, wsp, bsp, wheat, bheat,
            match_g, match_m, match_b0, match_beta, match_leave, klv_beta, len,
        }
    }

    /// Floats returned per world when heads are read back.
    pub fn head_width(&self) -> usize {
        3 + self.bins + SQUARES
    }
}

pub struct Net {
    pub layout: Layout,
    pub w: Vec<f32>,
}

impl Net {
    /// Deterministic untrained initialization.
    pub fn init(layers: usize, bins: usize, seed: u64) -> Self {
        let l = Layout::new(layers, bins);
        let mut rng = crate::fixture::Rng::new(seed);
        let mut w: Vec<f32> = (0..l.len).map(|_| (rng.next() >> 40) as f32 / (1u64 << 24) as f32 * 2.0 - 1.0).collect();
        let mut scale = |start: usize, len: usize, s: f32| w[start..start + len].iter_mut().for_each(|x| *x *= s);
        let fan = |n: usize| (1.0 / n as f32).sqrt();
        scale(l.trunk, layers * LAYER, fan(2 * D) / (layers as f32).sqrt());
        scale(l.wp1, F * D, fan(F));
        scale(l.wp2, D * D, fan(D));
        scale(l.placed, 52 * D, 0.5);
        scale(l.wr, 2 * 27 * D, 0.4);
        scale(l.wpq, D * D, fan(D));
        scale(l.wvg, 2 * D * D, fan(2 * D));
        scale(l.wwdl, 3 * D, fan(D));
        scale(l.wsp, bins * D, fan(D));
        scale(l.wheat, D * D, fan(D) * 0.1);
        w[l.alpha] = 1.0;
        w[l.match_g..l.len].fill(0.0);
        Self { layout: l, w }
    }

    /// Whether the match-point head has any non-zero weight. A zero head
    /// predicts 0.5 for every row.
    pub fn has_match(&self) -> bool {
        self.w[self.layout.match_g..self.layout.klv_beta].iter().any(|&x| x != 0.0)
    }

    /// Whether the policy logit carries the static-equity base.
    pub fn has_klv(&self) -> bool {
        self.w[self.layout.klv_beta] != 0.0
    }

    /// Trailing all-zero blocks (the static-equity base, then the match-point
    /// head) are left out, so older checkpoints round-trip byte for byte and
    /// keep their fingerprints.
    pub fn to_bytes(&self) -> Vec<u8> {
        let l = &self.layout;
        let n = if self.has_klv() {
            l.len
        } else if self.has_match() {
            l.klv_beta
        } else {
            l.match_g
        };
        let mut out = Vec::with_capacity(28 + 4 * n);
        out.extend(MAGIC);
        for v in [D, l.layers, l.bins, BIN_WIDTH as usize, n] {
            out.extend((v as u32).to_le_bytes());
        }
        out.extend(self.w[..n].iter().flat_map(|x| x.to_le_bytes()));
        out
    }

    /// `CRABNET2`, u32 D, u32 layers, u32 bins, u32 bin width, u32 count, then count f32, little-endian.
    /// The count is the full layout, the layout without the static-equity
    /// base, or without that and the match-point head; missing blocks load as zero.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, String> {
        if bytes.len() < 28 || &bytes[..8] != MAGIC {
            return Err("not a CRABNET2 checkpoint".into());
        }
        let word = |i: usize| u32::from_le_bytes(bytes[8 + 4 * i..12 + 4 * i].try_into().unwrap()) as usize;
        let (d, layers, bins, width, n) = (word(0), word(1), word(2), word(3), word(4));
        if d != D || width != BIN_WIDTH as usize || layers == 0 || layers > 32 || bins % 2 == 0 || bins > 401 {
            return Err(format!("unsupported D={d}, layers={layers}, bins={bins}, bin width={width}"));
        }
        let layout = Layout::new(layers, bins);
        if ![layout.len, layout.klv_beta, layout.match_g].contains(&n) || bytes.len() != 28 + 4 * n {
            return Err(format!("expected {}, {} or {} weights, found {n} in {} bytes", layout.len, layout.klv_beta, layout.match_g, bytes.len()));
        }
        let mut w: Vec<f32> = bytes[28..].chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect();
        w.resize(layout.len, 0.0);
        if let Some(i) = w.iter().position(|x| !x.is_finite()) {
            return Err(format!("non-finite weight at element {i}"));
        }
        Ok(Self { layout, w })
    }

    pub fn load(path: &std::path::Path) -> Result<Self, String> {
        let bytes = std::fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
        Self::from_bytes(&bytes).map_err(|e| format!("{}: {e}", path.display()))
    }

    pub fn fingerprint(&self) -> u64 {
        self.to_bytes().iter().fold(0xcbf2_9ce4_8422_2325, |h, &b| (h ^ u64::from(b)).wrapping_mul(0x100_0000_01b3))
    }
}

/// Position-head outputs for one world (raw logits).
#[derive(Clone, Debug, PartialEq)]
pub struct Heads {
    pub wdl: [f32; 3],
    pub spread: Vec<f32>,
    pub heat: Vec<f32>,
}

/// CPU forward in f32, in the same order of operations as the kernels where practical.
pub struct Reference<'a> {
    net: &'a Net,
    h: Vec<f32>,
    g: [f32; D],
    actions: Vec<[f32; D]>,
}

fn relu(x: f32) -> f32 {
    x.max(0.0)
}

impl<'a> Reference<'a> {
    pub fn new(net: &'a Net, board: &[u8; 225], moves: &[PackedMove]) -> Self {
        let (l, w) = (&net.layout, &net.w);
        let mut h: Vec<f32> = (0..SQUARES * D).map(|i| w[l.embed + board_code(board[i / D]) * D + i % D] + w[l.position + i]).collect();
        for layer in 0..l.layers {
            let (ws, wn, b) = (l.trunk + layer * LAYER, l.trunk + layer * LAYER + D * D, l.trunk + layer * LAYER + 2 * D * D);
            let prev = h.clone();
            for s in 0..SQUARES {
                let mut nbr = [0.0f32; D];
                let (r, c) = (s / 15, s % 15);
                for n in [(r > 0).then(|| s - 15), (c > 0).then(|| s - 1), (c < 14).then(|| s + 1), (r < 14).then(|| s + 15)].into_iter().flatten() {
                    for k in 0..D {
                        nbr[k] += prev[n * D + k];
                    }
                }
                for c in 0..D {
                    let mut o = w[b + c];
                    for k in 0..D {
                        o += w[ws + k * D + c] * prev[s * D + k] + w[wn + k * D + c] * nbr[k];
                    }
                    h[s * D + c] = prev[s * D + c] + relu(o);
                }
            }
        }
        let mut g = [0.0f32; D];
        for c in 0..D {
            g[c] = (0..SQUARES).map(|s| h[s * D + c]).sum::<f32>() / SQUARES as f32;
        }
        let actions = moves
            .iter()
            .map(|m| {
                let kind = match m.action {
                    Action::Place(_) => 0,
                    Action::Exchange(_) => 1,
                    Action::Pass => 2,
                };
                let mut a = [0.0f32; D];
                a.copy_from_slice(&w[l.kind + kind * D..][..D]);
                if let Action::Place(slots) = m.action {
                    for &s in slots.iter().take_while(|&&s| s != 0) {
                        let (square, code) = (usize::from(s >> 6) - 1, usize::from(s & 31) + if s & 32 != 0 { 26 } else { 0 });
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
        Self { net, h, g, actions }
    }

    pub fn private(&self, x: &Private) -> [f32; D] {
        let (l, w) = (&self.net.layout, &self.net.w);
        let mut p1 = [0.0f32; D];
        for c in 0..D {
            let mut o = w[l.bp1 + c];
            for k in 0..F {
                o += x[k] * w[l.wp1 + k * D + c];
            }
            p1[c] = relu(o);
        }
        let mut p = [0.0f32; D];
        for c in 0..D {
            let mut o = w[l.bp2 + c];
            for k in 0..D {
                o += p1[k] * w[l.wp2 + k * D + c];
            }
            p[c] = relu(o);
        }
        p
    }

    /// Policy logits of every action eligible for `world`, in action order.
    pub fn logits(&self, moves: &[PackedMove], rack: &Rack, x: &Private, world: usize) -> Vec<(u32, f32)> {
        self.rows(moves, rack, x, world).into_iter().map(|(id, logit, _)| (id, logit)).collect()
    }

    /// Rack query base for a rack and private state: the query before each
    /// action subtracts its consumed tiles.
    fn query_base(&self, rack: &Rack, x: &Private) -> [f32; D] {
        let (l, w) = (&self.net.layout, &self.net.w);
        let p = self.private(x);
        let mut base = [0.0f32; D];
        for c in 0..D {
            let mut o = w[l.bq + c];
            for t in 0..27 {
                o += f32::from(rack[t]) * (w[l.wr + t * D + c] + w[l.wl + t * D + c]);
            }
            for k in 0..D {
                o += p[k] * w[l.wpq + k * D + c];
            }
            base[c] = o;
        }
        base
    }

    /// Row embedding a and tanh'd query t of action `id` (the policy logit's
    /// dot product is sum_c a[c] t[c]); the match-point head reads both.
    pub fn row_terms(&self, base: &[f32; D], m: &PackedMove, id: usize) -> ([f32; D], [f32; D]) {
        let (l, w) = (&self.net.layout, &self.net.w);
        let t = std::array::from_fn(|c| {
            let qc: f32 = (0..27).map(|t| f32::from(m.consumed[t]) * w[l.wl + t * D + c]).sum();
            (base[c] - qc).tanh()
        });
        (self.actions[id], t)
    }

    /// `row_terms` of every action, for the actor holding `rack`.
    pub fn all_row_terms(&self, moves: &[PackedMove], rack: &Rack, x: &Private) -> Vec<([f32; D], [f32; D])> {
        let base = self.query_base(rack, x);
        moves.iter().enumerate().map(|(id, m)| self.row_terms(&base, m, id)).collect()
    }

    /// Policy logit and match-point logit of every action eligible for `world`.
    /// A net with the static-equity base needs `rows_with_klv`.
    pub fn rows(&self, moves: &[PackedMove], rack: &Rack, x: &Private, world: usize) -> Vec<(u32, f32, f32)> {
        assert!(!self.net.has_klv(), "this net's policy logit needs the static leave terms: use rows_with_klv");
        self.rows_with_klv(moves, rack, x, world, &[])
    }

    /// As `rows`, with `terms[id]` the `klv_term` of action `id` (empty: all zero).
    pub fn rows_with_klv(&self, moves: &[PackedMove], rack: &Rack, x: &Private, world: usize, terms: &[f32]) -> Vec<(u32, f32, f32)> {
        let (l, w) = (&self.net.layout, &self.net.w);
        assert!(terms.is_empty() || terms.len() == moves.len(), "one static leave term per action");
        let base = self.query_base(rack, x);
        let mut out = Vec::new();
        for (id, m) in moves.iter().enumerate() {
            if m.worlds >> world & 1 == 0 {
                continue;
            }
            let (a, t) = self.row_terms(&base, m, id);
            let (mut dot, mut mdot) = (0.0f32, 0.0f32);
            for c in 0..D {
                dot += a[c] * t[c];
                mdot += (w[l.match_g + c] * a[c] + w[l.match_m + c]) * t[c];
            }
            let (mut lv, mut mlv) = (0.0f32, 0.0f32);
            for t in 0..27 {
                let leave = i32::from(rack[t]) - i32::from(m.consumed[t]);
                assert!(leave >= 0, "world {world} cannot supply action {id}");
                lv += w[l.leave_v + t] * leave as f32 + w[l.dup_g + t] * (leave - 1).max(0) as f32;
                mlv += w[l.match_leave + t] * leave as f32;
            }
            let matched = w[l.match_b0] + w[l.match_beta] * m.score as f32 + mdot + mlv;
            let base = w[l.klv_beta] * (m.score as f32 + terms.get(id).copied().unwrap_or(0.0));
            out.push((id as u32, w[l.alpha] * m.score as f32 + dot + lv + base, matched));
        }
        out
    }

    pub fn heads(&self, x: &Private) -> Heads {
        let (l, w) = (&self.net.layout, &self.net.w);
        let p = self.private(x);
        let mut z = [0.0f32; D];
        for c in 0..D {
            let mut o = w[l.bv + c];
            for k in 0..D {
                o += self.g[k] * w[l.wvg + k * D + c] + p[k] * w[l.wvp + k * D + c];
            }
            z[c] = relu(o);
        }
        let lin = |m: usize, b: usize, n: usize| -> Vec<f32> {
            (0..n).map(|j| w[b + j] + (0..D).map(|k| z[k] * w[m + k * n + j]).sum::<f32>()).collect()
        };
        let wdl = lin(l.wwdl, l.bwdl, 3);
        let spread = lin(l.wsp, l.bsp, l.bins);
        let r: Vec<f32> = (0..D).map(|c| (0..D).map(|k| z[k] * w[l.wheat + k * D + c]).sum()).collect();
        let heat = (0..SQUARES).map(|s| w[l.bheat + s] + (0..D).map(|c| self.h[s * D + c] * r[c]).sum::<f32>()).collect();
        Heads { wdl: [wdl[0], wdl[1], wdl[2]], spread, heat }
    }
}
