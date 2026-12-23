//! RackNet V2: an exact autoregressive model of the opponent's kept multiset.
//!
//! A kept leave of size k is read as its non-decreasing sequence of tiles in
//! a fixed canonical order. Each step multiplies the exact uniform
//! (multivariate hypergeometric) conditional weight of the next tile by a
//! learned factor exp(delta). With delta = 0 the product of the steps is the
//! physical law prod_t C(U_t, L_t) / C(|U|, k) exactly, so the network only
//! learns a residual. The density of any leave, sampling and the training
//! loss all take k small steps with no partition function.
//!
//! Uniform step weights. Let n_q be the pool count of canonical tile q and
//! N_{>q} the pool count of every tile after q. Suppose the prefix ends in
//! tile p, held c times, with r tiles still to place. The completions of that
//! prefix weigh, up to the fixed factor of the tiles before p,
//!
//!   G(p, c, r) = sum_j C(n_p, c + j) C(N_{>p}, r - j),
//!
//! counting physical subsets. The next tile is p again with weight
//! G(p, c + 1, r - 1), or a later tile u with weight C(n_p, c) G(u, 1, r - 1).
//! These sum to G(p, c, r): split on whether p gains another copy, and in
//! C(N_{>p}, r) on the first later tile drawn (Vandermonde). Before the first
//! step there is no p, and the weights G(u, 1, k - 1) sum to C(|U|, k).
use super::{LastMove, Seen, count, racknet};
use crate::{
    Rack,
    klv::Klv,
    lanes::apply_place,
    movegen::{Action, Kwg, Prepared, best},
    player::Rng,
};
use std::sync::OnceLock;

/// Most informative tiles first.
pub const ORDER: [usize; 27] = [
    26, 18, 16, 25, 23, 9, 10, 21, 22, 24, 1, 2, 5, 7, 12, 15, 20, 6, 3, 11, 13, 17, 19, 14, 8,
    0, 4,
];
/// Canonical position of each tile.
pub const POSITION: [usize; 27] = {
    let mut p = [0; 27];
    let mut i = 0;
    while i < 27 {
        p[ORDER[i]] = i;
        i += 1;
    }
    p
};
const VOWELS: [usize; 5] = [0, 4, 8, 14, 20];

/// C(n, m) for n < 128 and m <= 7.
fn choose(n: usize, m: usize) -> f64 {
    static TABLE: OnceLock<Vec<[f64; 8]>> = OnceLock::new();
    let t = TABLE.get_or_init(|| {
        let mut t = vec![[0.; 8]; 128];
        for n in 0..128 {
            t[n][0] = 1.;
            for m in 1..8 {
                t[n][m] = if n == 0 { 0. } else { t[n - 1][m - 1] + t[n - 1][m] };
            }
        }
        t
    });
    if m > 7 || n >= 128 { panic!("choose({n}, {m}) outside the table") }
    t[n][m]
}

/// Canonical pool counts and the count after each position.
#[derive(Clone, Copy)]
pub struct Counts {
    pub n: [usize; 27],
    pub after: [usize; 27],
}
impl Counts {
    pub fn new(pool: &Rack) -> Self {
        let n = std::array::from_fn(|q| usize::from(pool[ORDER[q]]));
        let mut after = [0; 27];
        for q in (0..26).rev() {
            after[q] = after[q + 1] + n[q + 1];
        }
        Self { n, after }
    }
    fn g(&self, q: usize, c: usize, r: usize) -> f64 {
        (0..=r).map(|j| {
            if c + j > self.n[q] { 0. } else { choose(self.n[q], c + j) * choose(self.after[q], r - j) }
        }).sum()
    }
    /// Uniform weights of the next canonical tile given the last tile `p`
    /// (held `c` times) and `r` tiles left to place, this one included.
    pub fn weights(&self, last: Option<(usize, usize)>, r: usize) -> [f64; 27] {
        let mut w = [0.; 27];
        debug_assert!(r >= 1);
        let (from, base) = match last {
            None => (0, 1.),
            Some((p, c)) => {
                w[p] = self.g(p, c + 1, r - 1);
                (p + 1, choose(self.n[p], c))
            }
        };
        for q in from..27 {
            if self.n[q] > 0 {
                w[q] = base * self.g(q, 1, r - 1);
            }
        }
        w
    }
}

/// Leaves of one pinned split that V2 sums exactly.
/// Past it the split's mass is an importance estimate from V2's
/// own proposal, `sample_rest`, weighted by `log_mass_rest`. A V2 leave
/// costs about 8.5 µs, so the cap holds an exact split near 17 ms; the
/// pins default (`pins::EXACT_SPLIT`, 20,000) stays for other models.
/// V2's `LeaveModel::exact_split` returns it.
pub const EXACT_SPLIT: u64 = 2_000;

// ---------------------------------------------------------------------------
// Network shapes. Every weight lives in one flat f32 array.

/// Per-tile context features, global features and board features.
pub const PER_TILE: usize = 12;
pub const GLOBAL: usize = 13 + 8 + 2;
pub const CTX: usize = 27 * PER_TILE + GLOBAL;
pub const E: usize = 256;
pub const C: usize = 128;
pub const D: usize = 128;
pub const STATE: usize = 27 + 27 + 5 + 27;
pub mod at {
    use super::{C, CTX, D, E, STATE};
    pub const W0: usize = 0;
    pub const B0: usize = W0 + CTX * E;
    pub const W1: usize = B0 + E;
    pub const B1: usize = W1 + E * E;
    pub const WP: usize = B1 + E;
    pub const BP: usize = WP + E * C;
    pub const WG: usize = BP + C;
    pub const BG: usize = WG + E;
    pub const WC: usize = BG + 1;
    pub const WS: usize = WC + C * D;
    pub const BD: usize = WS + STATE * D;
    pub const WO: usize = BD + D;
    pub const BO: usize = WO + D * 27;
    pub const LEN: usize = BO + 27;
}
pub const PARAMETERS: usize = at::LEN;

// ---------------------------------------------------------------------------
// Weights ship as a release asset, not in the binary. A host registers a
// loader once; the first RackNet root calls it. Without verified weights
// `--rack-model racknet` runs the built-in V1 model instead.

/// File header: magic, format version, parameter count, the shape, the
/// residual scale fitted on held-out external games, then the SHA-256 of the
/// KWG and KLV2 files the model was trained with.
pub const MAGIC: &[u8; 8] = b"CRABRN02";
const VERSION: u32 = 2;
const SHAPE: [u32; 6] = [CTX as u32, E as u32, C as u32, D as u32, STATE as u32, 27];
const HEADER: usize = 8 + 4 * (2 + 6 + 1) + 64;

/// What a weights file says besides its weights.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Meta {
    /// Default residual scale for play.
    pub alpha: f32,
    pub kwg_sha256: [u8; 32],
    pub klv_sha256: [u8; 32],
}

pub fn encode_weights(w: &[f32], meta: &Meta) -> Vec<u8> {
    assert_eq!(w.len(), PARAMETERS);
    let mut out = MAGIC.to_vec();
    out.extend_from_slice(&VERSION.to_le_bytes());
    out.extend_from_slice(&(PARAMETERS as u32).to_le_bytes());
    for s in SHAPE {
        out.extend_from_slice(&s.to_le_bytes());
    }
    out.extend_from_slice(&meta.alpha.to_le_bytes());
    out.extend_from_slice(&meta.kwg_sha256);
    out.extend_from_slice(&meta.klv_sha256);
    for v in w {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

pub fn decode_weights(bytes: &[u8]) -> Result<(Vec<f32>, Meta), String> {
    if bytes.len() < HEADER || &bytes[..8] != MAGIC {
        return Err("not a CRABRN02 RackNet weights file".into());
    }
    let word = |i: usize| u32::from_le_bytes(bytes[8 + 4 * i..12 + 4 * i].try_into().unwrap());
    if word(0) != VERSION {
        return Err(format!("RackNet weights version {} is not {VERSION}", word(0)));
    }
    let shape: Vec<u32> = (0..SHAPE.len()).map(|i| word(2 + i)).collect();
    if word(1) as usize != PARAMETERS || shape != SHAPE {
        return Err(format!("RackNet weights shape {shape:?} with {} parameters, this build expects {SHAPE:?} with {PARAMETERS}", word(1)));
    }
    if bytes.len() != HEADER + 4 * PARAMETERS {
        return Err("RackNet weights file is truncated or padded".into());
    }
    let alpha = f32::from_bits(word(8));
    if !alpha.is_finite() || alpha < 0. {
        return Err(format!("RackNet weights residual scale {alpha} is not a nonnegative number"));
    }
    let at = 8 + 4 * 9;
    let meta = Meta {
        alpha,
        kwg_sha256: bytes[at..at + 32].try_into().unwrap(),
        klv_sha256: bytes[at + 32..at + 64].try_into().unwrap(),
    };
    let w: Vec<f32> = bytes[HEADER..].chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect();
    if w.iter().any(|v| !v.is_finite()) {
        return Err("RackNet weights hold a non-finite value".into());
    }
    Ok((w, meta))
}

/// Returns the weights file's bytes and a short provenance, such as its
/// SHA-256 prefix.
pub type Loader = fn() -> Result<(Vec<u8>, String), String>;
static LOADER: OnceLock<Loader> = OnceLock::new();
struct Installed {
    w: &'static [f32],
    meta: Meta,
    origin: String,
}
static INSTALLED: OnceLock<Result<Installed, String>> = OnceLock::new();

/// Register how to find V2 weights. Only the first registration counts.
pub fn set_loader(loader: Loader) {
    let _ = LOADER.set(loader);
}

/// A background resolution is running (`resolve_in_background`).
static RESOLVING: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
/// Roots that dealt from the fallback because V2 was still resolving.
static RESOLVING_FALLBACKS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Start resolving V2 (which may download it) on a background thread, and
/// return at once. While it runs, a root that would use V2 deals from the
/// fallback instead of waiting (`resolving`); `load` still waits for it.
/// Without a background resolution a root's first use resolves V2 itself,
/// as before.
pub fn resolve_in_background() {
    use std::sync::atomic::Ordering::SeqCst;
    if INSTALLED.get().is_some() || LOADER.get().is_none() || RESOLVING.swap(true, SeqCst) {
        return;
    }
    let started = std::thread::Builder::new().name("crab-racknet-resolve".into()).spawn(|| {
        let _ = loaded();
        RESOLVING.store(false, SeqCst);
    });
    if started.is_err() {
        RESOLVING.store(false, SeqCst);
    }
}

/// A background resolution is still running: a choice made now is the
/// fallback's (`choose_model`).
pub fn resolving() -> bool {
    RESOLVING.load(std::sync::atomic::Ordering::SeqCst) && INSTALLED.get().is_none()
}

/// Roots so far that dealt from the fallback because V2 was still
/// resolving.
pub fn resolving_fallbacks() -> u64 {
    RESOLVING_FALLBACKS.load(std::sync::atomic::Ordering::SeqCst)
}

/// Count one root that dealt from the fallback while V2 resolved.
pub(crate) fn note_resolving_fallback() {
    RESOLVING_FALLBACKS.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
}

/// Tests on real positions: install V2 from `CRAB_RACKNET_MODEL` when it is
/// set, so `racknet` and the SNIS proposal run V2. Unset, they run V1.
#[cfg(test)]
pub(crate) fn install_from_env() {
    if std::env::var_os("CRAB_RACKNET_MODEL").is_none() { return }
    set_loader(|| {
        let path = std::env::var("CRAB_RACKNET_MODEL").map_err(|e| e.to_string())?;
        std::fs::read(&path).map(|b| (b, path.clone())).map_err(|e| e.to_string())
    });
    let origin = load().expect("CRAB_RACKNET_MODEL holds V2 weights");
    eprintln!("racknet v2 {origin}");
}

fn loaded() -> Result<&'static Installed, String> {
    let Some(loader) = LOADER.get() else {
        return Err("no RackNet V2 loader registered".into());
    };
    INSTALLED
        .get_or_init(|| {
            let (bytes, origin) = loader()?;
            let (w, meta) = decode_weights(&bytes)?;
            Ok(Installed { w: Box::leak(w.into_boxed_slice()), meta, origin })
        })
        .as_ref()
        .map_err(Clone::clone)
}

/// Load V2 weights once: their provenance, or why they are unavailable.
/// Prints nothing; callers decide between a notice and a hard stop. Before
/// any loader is registered nothing is cached, so a later registration
/// still counts.
pub fn load() -> Result<&'static str, String> {
    loaded().map(|i| i.origin.as_str())
}

/// The installed weights' metadata. None while a background resolution
/// runs: the choice it makes then is the fallback's, never a wait.
pub fn meta() -> Option<Meta> {
    if resolving() {
        return None;
    }
    loaded().ok().map(|i| i.meta)
}


/// What `--rack-model racknet` runs on a lexicon.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Choice {
    /// V2 weights trained on this KWG and KLV2, or on another pair of
    /// published NWL23 files when these are such a pair too.
    V2,
    /// No matching V2, on published NWL23 files.
    V1,
    /// Neither model was fitted on this lexicon: uniform worlds.
    Uniform,
}

/// The single rule: V2 when its file names this KWG and KLV2, where the
/// published NWL23 files (`racknet::published_nwl23`) count as one lexicon;
/// else V1 on published NWL23 files; else uniform.
pub fn decide(v2: Option<&Meta>, kwg: &[u8; 32], klv: &[u8; 32]) -> Choice {
    let published = racknet::published_nwl23(kwg, klv);
    if v2.is_some_and(|m| {
        &m.kwg_sha256 == kwg && &m.klv_sha256 == klv
            || published && racknet::published_nwl23(&m.kwg_sha256, &m.klv_sha256)
    }) {
        Choice::V2
    } else if published {
        Choice::V1
    } else {
        Choice::Uniform
    }
}

/// `decide` with the installed V2 weights, if any load.
pub fn choose_model(kwg: &[u8; 32], klv: &[u8; 32]) -> Choice {
    decide(meta().as_ref(), kwg, klv)
}

/// The same, with the hashes given as hex.
pub fn choose_hex(kwg: &str, klv: &str) -> Choice {
    let parse = |h: &str| -> Option<[u8; 32]> {
        (h.len() == 64 && h.bytes().all(|b| b.is_ascii_hexdigit())).then(|| racknet::hex32(h))
    };
    match (parse(kwg), parse(klv)) {
        (Some(a), Some(b)) => choose_model(&a, &b),
        _ => Choice::Uniform,
    }
}

/// How a run reports `choice`: `v2 <file> sha256:<12> alpha <a>`,
/// `v1 built-in` or `uniform (racknet lexicon mismatch)`.
pub fn describe(choice: Choice) -> String {
    match choice {
        Choice::V2 => provenance(),
        Choice::V1 => "v1 built-in".into(),
        Choice::Uniform => "uniform (racknet lexicon mismatch)".into(),
    }
}

/// Which RackNet runs, ignoring the lexicon: `v2 <origin> alpha <a>` or
/// `v1 built-in`.
pub fn provenance() -> String {
    match loaded() {
        Ok(i) => format!("v2 {} alpha {}", i.origin, i.meta.alpha),
        Err(_) => "v1 built-in".into(),
    }
}

/// Which RackNet runs on this lexicon, or that V2 is still resolving.
pub fn provenance_for(kwg: &[u8; 32], klv: &[u8; 32]) -> String {
    if resolving() {
        return "resolving (RackNet V2 is still loading)".into();
    }
    describe(choose_model(kwg, klv))
}

/// The installed V2 weights, when they match this lexicon.
fn weights_for(kwg: &[u8; 32], klv: &[u8; 32]) -> Option<(&'static [f32], Meta)> {
    let i = loaded().ok()?;
    (decide(Some(&i.meta), kwg, klv) == Choice::V2).then_some((i.w, i.meta))
}

/// y[j] += sum_i x[i] W[i][j], with W stored by input rows of width `out`.
#[inline]
pub fn affine(y: &mut [f32], x: &[f32], w: &[f32]) {
    let out = y.len();
    for (i, &v) in x.iter().enumerate() {
        if v != 0. {
            for (y, w) in y.iter_mut().zip(&w[i * out..(i + 1) * out]) {
                *y += v * w;
            }
        }
    }
}
#[inline]
pub fn silu(x: f32) -> f32 {
    x / (1. + (-x).exp())
}
pub fn softplus(z: f32) -> f32 {
    if z > 20. { z } else { z.exp().ln_1p() }
}
/// Normalize in place without an affine part. Returns 1/sigma.
pub fn layer_norm(x: &mut [f32]) -> f32 {
    let n = x.len() as f32;
    let mean = x.iter().sum::<f32>() / n;
    let var = x.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>() / n;
    let inv = 1. / (var + 1e-5).sqrt();
    for v in x.iter_mut() {
        *v = (*v - mean) * inv;
    }
    inv
}

/// Encoder activations, kept for training.
pub struct Encoded {
    pub a1: [f32; E],
    pub inv1: f32,
    pub h1: [f32; E],
    pub a2: [f32; E],
    pub inv2: f32,
    pub h2: [f32; E],
    pub ctx: [f32; C],
    pub zg: f32,
}

pub fn encode(x: &[f32; CTX], w: &[f32]) -> Encoded {
    let mut a1 = [0f32; E];
    a1.copy_from_slice(&w[at::B0..at::B0 + E]);
    affine(&mut a1, x, &w[at::W0..at::B0]);
    let mut n1 = a1;
    let inv1 = layer_norm(&mut n1);
    let h1 = n1.map(silu);
    let mut a2 = [0f32; E];
    a2.copy_from_slice(&w[at::B1..at::B1 + E]);
    affine(&mut a2, &h1, &w[at::W1..at::B1]);
    let mut n2 = a2;
    let inv2 = layer_norm(&mut n2);
    let h2: [f32; E] = std::array::from_fn(|j| h1[j] + silu(n2[j]));
    let mut ctx = [0f32; C];
    ctx.copy_from_slice(&w[at::BP..at::BP + C]);
    affine(&mut ctx, &h2, &w[at::WP..at::BP]);
    let zg = w[at::BG] + h2.iter().zip(&w[at::WG..at::BG]).map(|(a, b)| a * b).sum::<f32>();
    Encoded { a1, inv1, h1, a2, inv2, h2, ctx, zg }
}

/// The context's fixed share of the decoder's hidden pre-activation.
pub fn decoder_base(ctx: &[f32; C], w: &[f32]) -> [f32; D] {
    let mut b = [0f32; D];
    b.copy_from_slice(&w[at::BD..at::BD + D]);
    affine(&mut b, ctx, &w[at::WC..at::WS]);
    b
}

/// Decoder input at one step, and the raw KLV2 increments in points.
pub fn state(klv: &Klv, acc: &Rack, rem: &Rack, r: usize, last: Option<(usize, usize)>) -> ([f32; STATE], [f32; 27]) {
    let mut s = [0f32; STATE];
    let mut dk = [0f32; 27];
    let base = klv.leave_value(acc);
    // Only tiles the sorted sequence may take next. KLV2 holds no seven-tile
    // leaves, so a sixth kept tile gets no increment.
    let from = last.map_or(0, |(p, _)| p);
    let six = count(acc) >= 6;
    for t in 0..27 {
        s[t] = f32::from(acc[t]) / 3.;
        s[27 + t] = f32::from(rem[t]) / 6.;
        if rem[t] > 0 && POSITION[t] >= from && !six {
            let mut more = *acc;
            more[t] += 1;
            dk[t] = klv.leave_value(&more) - base;
            s[59 + t] = dk[t] / 10.;
        }
    }
    let vowels: u8 = VOWELS.iter().map(|&v| acc[v]).sum();
    s[54] = r as f32 / 7.;
    s[55] = f32::from(vowels) / 7.;
    s[56] = (count(acc) as f32 - f32::from(vowels) - f32::from(acc[26])) / 7.;
    let (p, c) = last.map_or((0., 0.), |(p, c)| ((p + 1) as f32 / 27., c as f32 / 3.));
    s[57] = p;
    s[58] = c;
    (s, dk)
}

/// Decoder hidden pre-activation and the 27 raw residuals by tile.
pub fn decode(base: &[f32; D], s: &[f32; STATE], w: &[f32]) -> ([f32; D], [f32; 27]) {
    let mut pre = *base;
    affine(&mut pre, s, &w[at::WS..at::BD]);
    let h = pre.map(silu);
    let mut out = [0f32; 27];
    out.copy_from_slice(&w[at::BO..at::BO + 27]);
    affine(&mut out, &h, &w[at::WO..at::BO]);
    (pre, out)
}

// ---------------------------------------------------------------------------
// Context features. Everything comes from the board before the move, the
// public move and the unseen pool. The opponent's rack never enters.

/// The board before and after the move: open triple and double word
/// squares, anchors and empty lanes of seven next to an anchor.
fn board_features(board: &[u8; 225]) -> [f32; 4] {
    let filled = |r: usize, c: usize| board[r * 15 + c] != 0;
    let empty_board = board.iter().all(|&v| v == 0);
    let anchor = |r: usize, c: usize| {
        if filled(r, c) {
            return false;
        }
        if empty_board {
            return r == 7 && c == 7;
        }
        (r > 0 && filled(r - 1, c)) || (r < 14 && filled(r + 1, c)) || (c > 0 && filled(r, c - 1)) || (c < 14 && filled(r, c + 1))
    };
    let (mut tws, mut dws, mut anchors, mut lanes) = (0, 0, 0, 0);
    for q in 0..225 {
        if board[q] == 0 {
            let (_, wm) = crate::referee::premium(q as u8);
            tws += usize::from(wm == 3);
            dws += usize::from(wm == 2);
            anchors += usize::from(anchor(q / 15, q % 15));
        }
    }
    for lane in 0..30 {
        let at = |i: usize| if lane < 15 { (lane, i) } else { (i, lane - 15) };
        let (mut run, mut touched, mut found) = (0, false, false);
        for i in 0..15 {
            let (r, c) = at(i);
            if filled(r, c) {
                run = 0;
                touched = false;
                continue;
            }
            run += 1;
            touched |= anchor(r, c);
            found |= run >= 7 && touched;
        }
        lanes += usize::from(found);
    }
    [tws as f32 / 8., dws as f32 / 17., anchors as f32 / 60., lanes as f32 / 10.]
}

/// Indices into V1's per-tile rows: tile-specific inputs, then inputs that
/// are the same for every tile.
const LOCAL_TILE: [usize; 8] = [8, 9, 13, 14, 15, 21, 22, 25];
const LOCAL_GLOBAL: [usize; 13] = [0, 1, 2, 3, 4, 5, 6, 7, 16, 17, 18, 23, 24];

/// The encoder input. `spread` is in the mover's orientation before the play.
pub fn context(lex: &Kwg, klv: &Klv, last: &LastMove, spread: i32) -> ([f32; CTX], Rack, usize) {
    let pre = Prepared::new(lex, &last.board);
    let f = racknet::Features::with_prepared(&pre, klv, last, spread);
    let mut x = [0f32; CTX];
    for t in 0..27 {
        for (j, &i) in LOCAL_TILE.iter().enumerate() {
            x[t * PER_TILE + j] = f.local[t][i];
        }
        if f.pool[t] == 0 {
            continue;
        }
        // What holding t would have offered: the best play with the shown
        // tiles plus t, its gap to the actual play, and where t hooks.
        let (hooks, bonus) = pre.hook_squares(t as u8);
        let o = t * PER_TILE + LOCAL_TILE.len();
        x[o] = f.alternative[t] / 50.;
        x[o + 1] = ((f.alternative[t] - f.score) / 20.).clamp(-3., 3.);
        x[o + 2] = hooks as f32 / 20.;
        x[o + 3] = bonus as f32 / 10.;
    }
    let any = (0..27).find(|&t| f.pool[t] > 0).expect("nonempty pool");
    let g = 27 * PER_TILE;
    for (j, &i) in LOCAL_GLOBAL.iter().enumerate() {
        x[g + j] = f.local[any][i];
    }
    x[g + 13..g + 17].copy_from_slice(&board_features(&last.board));
    let mut efficiency = 0.;
    if let Seen::Place(Action::Place(slots), used) = &last.seen {
        let after = apply_place(&last.board, slots);
        x[g + 17..g + 21].copy_from_slice(&board_features(&after));
        // Points given up against the best play of the same tiles: setups
        // and defence show up here.
        let alone = best::best(&pre, used, 0, |_| 0.);
        efficiency = ((racknet::points(last) as f32 - alone.equity) / 20.).clamp(-3., 0.);
        // Share of placed tiles touching the board before the move: hooks,
        // parallels and extensions.
        let touching = crate::lanes::placed_tiles(slots).filter(|&(q, _)| {
            let (r, c) = (q / 15, q % 15);
            (r > 0 && last.board[q - 15] != 0) || (r < 14 && last.board[q + 15] != 0)
                || (c > 0 && last.board[q - 1] != 0) || (c < 14 && last.board[q + 1] != 0)
        }).count();
        x[g + 22] = touching as f32 / count(used) as f32;
    } else {
        x[g + 17..g + 21].copy_from_slice(&board_features(&last.board));
    }
    x[g + 21] = efficiency;
    // Training stores inputs as bfloat16; round here so play sees exactly
    // the values the network was fitted on.
    (x.map(round_bf16), f.pool, f.k)
}

fn uniform01(rng: &mut Rng) -> f64 {
    (rng.next() >> 11) as f64 / (1u64 << 53) as f64
}

/// Round to the nearest bfloat16, ties to even, as the trainer stores rows.
pub fn round_bf16(x: f32) -> f32 {
    let b = x.to_bits();
    f32::from_bits(((b + 0x7fff + ((b >> 16) & 1)) >> 16) << 16)
}

// ---------------------------------------------------------------------------
// The law.

/// The opponent's kept leave as a learned residual on the exact uniform law.
#[derive(Clone)]
pub struct Law {
    /// Kept tiles plus the bag before the refill.
    pub pool: Rack,
    pub k: usize,
    klv: Klv,
    base: [f32; D],
    gate: f32,
    /// Scales every residual; zero gives the uniform law exactly.
    pub alpha: f32,
    w: &'static [f32],
    /// Unpinned normalized log probabilities of the first step and, after
    /// each possible first tile, of the second. Every world shares them.
    first: Option<[f64; 27]>,
    second: Vec<Option<[f64; 27]>>,
    /// Later unpinned steps by prefix, shared by every world of this root
    /// and its clones. A hit returns exactly what the decoder would.
    prefixes: Option<Prefixes>,
}

/// Normalized step log probabilities keyed by the canonical prefix, in
/// shards so search threads rarely meet. They never wait on each other: on a
/// full machine the thread that holds a shard may not run for seconds.
#[derive(Clone)]
struct Prefixes(std::sync::Arc<[std::sync::RwLock<std::collections::HashMap<Rack, [f64; 27]>>; SHARDS]>);
const SHARDS: usize = 16;
/// Entries kept per shard; later prefixes are computed without storing.
const SHARD_ENTRIES: usize = 8192;
impl Prefixes {
    fn new() -> Self {
        Self(std::sync::Arc::new(std::array::from_fn(|_| Default::default())))
    }
    fn shard(acc: &Rack) -> usize {
        let h = acc.iter().fold(0u64, |h, &c| (h ^ u64::from(c)).wrapping_mul(0x100000001b3));
        (h >> 59) as usize % SHARDS
    }
    fn get_or(&self, acc: &Rack, f: impl FnOnce() -> [f64; 27]) -> [f64; 27] {
        let shard = &self.0[Self::shard(acc)];
        if let Ok(map) = shard.try_read()
            && let Some(lp) = map.get(acc)
        {
            return *lp;
        }
        let lp = f();
        if let Ok(mut map) = shard.try_write()
            && map.len() < SHARD_ENTRIES
        {
            map.insert(*acc, lp);
        }
        lp
    }
}

fn normalized(logits: [f64; 27]) -> [f64; 27] {
    let peak = logits.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let z = peak + logits.iter().map(|&l| (l - peak).exp()).sum::<f64>().ln();
    logits.map(|l| l - z)
}
fn advance(last: Option<(usize, usize)>, q: usize) -> Option<(usize, usize)> {
    Some(match last {
        Some((p, c)) if p == q => (q, c + 1),
        _ => (q, 1),
    })
}

impl Law {
    /// The V2 law with the installed weights for this lexicon. `alpha`
    /// overrides the file's fitted residual scale.
    pub fn predict(lex: &Kwg, klv: &Klv, last: &LastMove, spread: i32, alpha: Option<f32>) -> Option<Self> {
        let (w, meta) = weights_for(&lex.sha256(), &klv.sha256())?;
        let (x, pool, k) = context(lex, klv, last, spread);
        Some(Self::from_context(klv, &x, pool, k, alpha.unwrap_or(meta.alpha), w))
    }
    pub fn from_context(klv: &Klv, x: &[f32; CTX], pool: Rack, k: usize, alpha: f32, w: &'static [f32]) -> Self {
        let e = encode(x, w);
        let mut law = Self {
            pool, k, klv: klv.clone(), base: decoder_base(&e.ctx, w), gate: softplus(e.zg), alpha, w,
            first: None, second: Vec::new(), prefixes: Some(Prefixes::new()),
        };
        law.cache();
        law
    }
    /// The physical law: every residual zero.
    pub fn uniform(klv: &Klv, pool: Rack, k: usize) -> Self {
        let mut law = Self { pool, k, klv: klv.clone(), base: [0.; D], gate: 0., alpha: 0., w: &[], first: None, second: Vec::new(), prefixes: None };
        law.cache();
        law
    }
    fn cache(&mut self) {
        if self.k == 0 {
            return;
        }
        let counts = Counts::new(&self.pool);
        let first = self.step(&counts, &[0; 27], &self.pool, self.k, None);
        let mut second = vec![None; 27];
        if self.k >= 2 {
            for q in (0..27).filter(|&q| first[q] > f64::NEG_INFINITY) {
                let mut acc = [0; 27];
                acc[ORDER[q]] = 1;
                let pool = super::single::minus(&self.pool, &acc).unwrap();
                second[q] = Some(self.step(&counts, &acc, &pool, self.k - 1, Some((q, 1))));
            }
        }
        self.first = Some(first);
        self.second = second;
    }

    /// Normalized log probability of each canonical next tile; -inf where
    /// the sorted sequence cannot go.
    fn step(&self, counts: &Counts, acc: &Rack, pool: &Rack, r: usize, last: Option<(usize, usize)>) -> [f64; 27] {
        let w = counts.weights(last, r);
        let delta = if self.alpha == 0. {
            [0f32; 27]
        } else {
            let (s, dk) = state(&self.klv, acc, pool, r, last);
            let (_, raw) = decode(&self.base, &s, self.w);
            std::array::from_fn(|t| self.alpha * (raw[t] + self.gate * dk[t]))
        };
        normalized(std::array::from_fn(|q| if w[q] > 0. { w[q].ln() + f64::from(delta[ORDER[q]]) } else { f64::NEG_INFINITY }))
    }

    /// The step's log probabilities, from the shared caches when unpinned.
    fn cached(&self, counts: &Counts, acc: &Rack, pool: &Rack, r: usize, last: Option<(usize, usize)>, unpinned: bool) -> [f64; 27] {
        if unpinned {
            match (count(acc), last) {
                (0, _) => if let Some(f) = &self.first { return *f },
                (1, Some((q, 1))) => if let Some(Some(s)) = self.second.get(q) { return *s },
                _ => if let Some(p) = &self.prefixes {
                    return p.get_or(acc, || self.step(counts, acc, pool, r, last));
                },
            }
        }
        self.step(counts, acc, pool, r, last)
    }

    /// Turn the shared prefix cache on or off (benchmarks). Values never
    /// change, only the time to compute them.
    pub fn set_prefix_cache(&mut self, on: bool) {
        self.prefixes = on.then(Prefixes::new);
    }

    /// Walk the canonical sequence of `target` when given, otherwise sample.
    /// None when the pins or the target are impossible.
    fn walk(&self, kept: &Rack, avoid: &Rack, target: Option<&Rack>, rng: Option<&mut Rng>) -> Option<(Rack, f64)> {
        let mut pool = super::single::minus(&super::single::minus(&self.pool, kept)?, avoid)?;
        let k = self.k.checked_sub(count(kept))?;
        if count(&pool) < k {
            return None;
        }
        if let Some(t) = target {
            if count(t) != k || super::single::minus(&pool, t).is_none() {
                return None;
            }
        }
        let counts = Counts::new(&pool);
        let unpinned = count(kept) == 0 && count(avoid) == 0;
        let mut acc = *kept;
        let mut drawn = [0u8; 27];
        let mut last: Option<(usize, usize)> = None;
        let mut log_q = 0.;
        let mut rng = rng;
        let mut sequence = Vec::with_capacity(k);
        if let Some(t) = target {
            for q in 0..27 {
                for _ in 0..t[ORDER[q]] {
                    sequence.push(q);
                }
            }
        }
        for step in 0..k {
            let lp = self.cached(&counts, &acc, &pool, k - step, last, unpinned);
            let q = match rng.as_deref_mut() {
                None => sequence[step],
                Some(rng) => {
                    let mut u = uniform01(rng);
                    let mut pick = None;
                    for q in (0..27).filter(|&q| lp[q] > f64::NEG_INFINITY) {
                        pick = Some(q);
                        u -= lp[q].exp();
                        if u < 0. {
                            break;
                        }
                    }
                    pick?
                }
            };
            if lp[q] == f64::NEG_INFINITY {
                return None;
            }
            log_q += lp[q];
            let t = ORDER[q];
            acc[t] += 1;
            drawn[t] += 1;
            pool[t] -= 1;
            last = advance(last, q);
        }
        Some((drawn, log_q))
    }

    /// The other `k - |kept|` kept tiles, from `pool - kept - avoid`, and
    /// ln q(L' | kept, avoid), normalized within the split. Callers pass
    /// only pins that `pins::check` accepted; impossible pins panic.
    /// Deterministic in `rng`.
    pub fn sample_rest(&self, kept: &Rack, avoid: &Rack, rng: &mut Rng) -> (Rack, f64) {
        self.walk(kept, avoid, None, Some(rng)).expect("pins accepted by pins::check")
    }
    pub fn log_q_rest(&self, kept: &Rack, avoid: &Rack, rest: &Rack) -> f64 {
        self.walk(kept, avoid, Some(rest), None).map_or(f64::NEG_INFINITY, |x| x.1)
    }
    /// A whole kept leave and its log density.
    pub fn sample(&self, rng: &mut Rng) -> (Rack, f64) {
        self.sample_rest(&[0; 27], &[0; 27], rng)
    }
    pub fn log_q(&self, leave: &Rack) -> f64 {
        self.log_q_rest(&[0; 27], &[0; 27], leave)
    }
    /// Unpinned log densities of many whole leaves. Leaves that share a
    /// canonical prefix share its decoder step, so a split mass over every
    /// completion of a pinned K costs one step per distinct prefix,
    /// wherever K's tiles fall in the canonical order.
    pub fn log_q_many(&self, leaves: &[Rack]) -> Vec<f64> {
        let mut cache: std::collections::HashMap<Rack, [f64; 27]> = std::collections::HashMap::new();
        let counts = Counts::new(&self.pool);
        leaves.iter().map(|leave| {
            if count(leave) != self.k || super::single::minus(&self.pool, leave).is_none() {
                return f64::NEG_INFINITY;
            }
            let mut acc = [0u8; 27];
            let mut last: Option<(usize, usize)> = None;
            let mut log_q = 0.;
            for q in 0..27 {
                for _ in 0..leave[ORDER[q]] {
                    let lp = match cache.get(&acc) {
                        Some(lp) => *lp,
                        None => {
                            let pool = super::single::minus(&self.pool, &acc).unwrap();
                            let lp = self.cached(&counts, &acc, &pool, self.k - count(&acc), last, true);
                            cache.insert(acc, lp);
                            lp
                        }
                    };
                    log_q += lp[q];
                    acc[ORDER[q]] += 1;
                    last = advance(last, q);
                }
            }
            log_q
        }).collect()
    }

    /// The world-level mixture with a uniform share, as `RootBelief` deals.
    pub fn log_q_mix(&self, leave: &Rack) -> f64 {
        let e = super::UNIFORM_SHARE;
        let u = super::physical_probability(&self.pool, leave);
        ((1. - e) * self.log_q(leave).exp() + e * u).ln()
    }
    /// A whole rack: the sampled keep, then a uniform refill from the rest
    /// of the pool. Exchanges and plays refill alike: replacements precede
    /// the return of any discard.
    pub fn sample_rack(&self, rng: &mut Rng) -> Rack {
        let (kept, _) = self.sample(rng);
        let mut rack = kept;
        let left = super::single::minus(&self.pool, &kept).unwrap();
        let fill = super::single::draw(&left, 7 - self.k, rng);
        for t in 0..27 {
            rack[t] += fill[t];
        }
        rack
    }
}


/// V2 for the pinned dealer: the unpinned law is `log_q` (the 5% uniform
/// share is the dealer's own), and the proposal is the decoder walked with
/// the pins (`sample_rest`), which is not the joint's exact conditional.
impl super::LeaveModel for Law {
    fn kept_size(&self) -> usize {
        self.k
    }
    fn pool(&self) -> &Rack {
        &self.pool
    }
    fn log_p(&self, leave: &Rack) -> f64 {
        self.log_q(leave)
    }
    fn log_p_many(&self, leaves: &[Rack]) -> Vec<f64> {
        self.log_q_many(leaves)
    }
    fn sample_rest(&self, kept: &Rack, avoid: &Rack, rng: &mut Rng) -> (Rack, f64) {
        Law::sample_rest(self, kept, avoid, rng)
    }
    fn log_q_rest(&self, kept: &Rack, avoid: &Rack, rest: &Rack) -> f64 {
        Law::log_q_rest(self, kept, avoid, rest)
    }
    fn exact_split(&self) -> u64 {
        EXACT_SPLIT
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::belief::{physical_probability, single::leaves};

    fn klv() -> Klv {
        // A one-leave KLV2: A is worth 2.5 points.
        let mut bytes = Vec::new();
        for word in [2u32, 1 | 1 << 22, 1 << 24 | 1 << 23 | 1 << 22, 1, 2.5f32.to_bits()] {
            bytes.extend_from_slice(&word.to_le_bytes());
        }
        Klv::from_bytes(&bytes).expect("one-leave KLV2")
    }
    fn pools() -> Vec<Rack> {
        let mut a = [0; 27];
        a[0] = 3; a[4] = 2; a[18] = 3; a[26] = 1;
        let mut b = [0; 27];
        b[4] = 6; b[14] = 1;
        let mut c = [0; 27];
        for t in [0, 1, 2, 3, 4, 16, 18, 20, 25, 26] { c[t] = 1 + (t % 3) as u8; }
        vec![a, b, c]
    }

    #[test]
    fn weights_file_round_trips_and_rejects_bad_headers() {
        let w: Vec<f32> = (0..PARAMETERS).map(|i| i as f32 * 1e-3).collect();
        let meta = Meta { alpha: 0.8, kwg_sha256: [3; 32], klv_sha256: [7; 32] };
        let bytes = encode_weights(&w, &meta);
        assert_eq!(decode_weights(&bytes).unwrap(), (w, meta));
        assert!(decode_weights(&bytes[..bytes.len() - 4]).is_err());
        let mut bad = bytes.clone();
        bad[8] = 9;
        assert!(decode_weights(&bad).is_err());
        let mut bad = bytes;
        bad[0] = b'X';
        assert!(decode_weights(&bad).is_err());
    }
    #[test]
    fn one_rule_picks_v2_v1_or_uniform_by_lexicon() {
        let (nwl_kwg, nwl_klv) = (racknet::NWL23_KWG_SHA256[0], racknet::NWL23_KLV_SHA256[0]);
        let other = [9u8; 32];
        let v2_nwl = Meta { alpha: 1., kwg_sha256: nwl_kwg, klv_sha256: nwl_klv };
        let v2_other = Meta { alpha: 1., kwg_sha256: other, klv_sha256: other };
        // NWL23: V2 when its weights match, else V1.
        assert_eq!(decide(Some(&v2_nwl), &nwl_kwg, &nwl_klv), Choice::V2);
        assert_eq!(decide(None, &nwl_kwg, &nwl_klv), Choice::V1);
        assert_eq!(decide(Some(&v2_other), &nwl_kwg, &nwl_klv), Choice::V1);
        // Another lexicon: V2 only if trained on it, never V1.
        assert_eq!(decide(Some(&v2_other), &other, &other), Choice::V2);
        assert_eq!(decide(None, &other, &other), Choice::Uniform);
        assert_eq!(decide(Some(&v2_nwl), &other, &other), Choice::Uniform);
        // A KLV2 or KWG alone does not match.
        assert_eq!(decide(None, &nwl_kwg, &other), Choice::Uniform);
        assert_eq!(decide(Some(&v2_nwl), &nwl_kwg, &other), Choice::Uniform);
        // Macondo's and MAGPIE's NWL23 files work in every combination.
        for kwg in &racknet::NWL23_KWG_SHA256 {
            for klv in &racknet::NWL23_KLV_SHA256 {
                assert_eq!(decide(Some(&v2_nwl), kwg, klv), Choice::V2);
                assert_eq!(decide(None, kwg, klv), Choice::V1);
                assert_eq!(decide(Some(&v2_other), kwg, klv), Choice::V1);
                // One published file beside another lexicon's does not.
                assert_eq!(decide(Some(&v2_nwl), kwg, &other), Choice::Uniform);
                assert_eq!(decide(Some(&v2_nwl), &other, klv), Choice::Uniform);
                // The word graph's hash is not a leave table's.
                assert_eq!(decide(Some(&v2_nwl), klv, kwg), Choice::Uniform);
            }
        }
        assert_eq!(describe(Choice::V1), "v1 built-in");
        assert_eq!(describe(Choice::Uniform), "uniform (racknet lexicon mismatch)");
    }
    #[test]
    fn canonical_order_is_a_permutation() {
        let mut seen = [false; 27];
        for &t in &ORDER { assert!(!seen[t]); seen[t] = true; }
        for t in 0..27 { assert_eq!(ORDER[POSITION[t]], t); }
    }
    #[test]
    fn zero_residual_is_the_exact_physical_law() {
        let klv = klv();
        for pool in pools() {
            for k in 1..=6.min(count(&pool)) {
                let law = Law::uniform(&klv, pool, k);
                let mut total = 0.;
                for l in leaves(&pool, k) {
                    let q = law.log_q(&l).exp();
                    let exact = physical_probability(&pool, &l);
                    assert!((q - exact).abs() < 1e-9, "k {k} {l:?} {q} {exact}");
                    total += q;
                }
                assert!((total - 1.).abs() < 1e-9);
            }
        }
    }
    #[test]
    fn v2_caps_exact_splits_below_the_pins_default() {
        use super::super::LeaveModel;
        let law = Law::uniform(&klv(), pools()[0], 4);
        assert_eq!((law.exact_split(), super::super::pins::EXACT_SPLIT), (EXACT_SPLIT, 20_000));
        assert!((LeaveModel::log_p(&law, &leaves(&pools()[0], 4)[0]) - law.log_q(&leaves(&pools()[0], 4)[0])).abs() < 1e-12);
    }
    #[test]
    fn the_pinned_dealer_sums_v2_splits_exactly_only_up_to_its_cap() {
        use super::super::pins::{PinnedRack, Pins, Shape};
        // One kept E pinned in the full bag: 3 more kept tiles leave about
        // 3,500 completions (past V2's cap, under the pins default), 2 leave
        // about 350.
        let pool = crate::referee::DISTRIBUTION;
        let pins = Pins { kept: { let mut e = [0; 27]; e[4] = 1; e }, ..Pins::default() };
        for (k, estimated) in [(4, true), (3, false)] {
            let law = Law::uniform(&klv(), pool, k);
            let mut deal = PinnedRack::uniform_only(&pool, 7, &pins);
            deal.add_model(std::sync::Arc::new(law), Shape { kept: k, drawn: 7 - k }, vec![(pins.kept, [0; 27], 1.)], 7);
            assert_eq!(deal.approximate(), estimated, "k {k}");
        }
    }
    #[test]
    fn pinned_zero_residual_is_uniform_over_the_rest() {
        let klv = klv();
        let pool = pools()[0];
        let mut kept = [0; 27];
        kept[18] = 1;
        let mut avoid = [0; 27];
        avoid[0] = 1;
        let law = Law::uniform(&klv, pool, 4);
        let rest_pool = super::super::single::minus(&super::super::single::minus(&pool, &kept).unwrap(), &avoid).unwrap();
        let mut total = 0.;
        for l in leaves(&rest_pool, 3) {
            let q = law.log_q_rest(&kept, &avoid, &l).exp();
            assert!((q - physical_probability(&rest_pool, &l)).abs() < 1e-9);
            total += q;
        }
        assert!((total - 1.).abs() < 1e-9);
    }
    #[test]
    fn learned_residuals_stay_normalized_with_pins() {
        let klv = klv();
        assert_eq!(klv.leave_value(&{ let mut a = [0; 27]; a[0] = 1; a }), 2.5);
        let mut rng = Rng::new(9);
        let w: &'static [f32] = Box::leak((0..PARAMETERS).map(|_| (rng.below(2001) as f32 - 1000.) * 1e-4).collect::<Vec<_>>().into_boxed_slice());
        let x: [f32; CTX] = std::array::from_fn(|i| (i % 7) as f32 / 7.);
        for pool in pools() {
            for k in 1..=5.min(count(&pool)) {
                let law = Law::from_context(&klv, &x, pool, k, 1.5, w);
                let total: f64 = leaves(&pool, k).iter().map(|l| law.log_q(l).exp()).sum();
                assert!((total - 1.).abs() < 1e-9, "k {k} total {total}");
                let mut kept = [0; 27];
                let t = (0..27).find(|&t| pool[t] > 0).unwrap();
                kept[t] = 1;
                let rest = crate::belief::single::minus(&pool, &kept).unwrap();
                let total: f64 = leaves(&rest, k - 1).iter().map(|l| law.log_q_rest(&kept, &[0; 27], l).exp()).sum();
                assert!((total - 1.).abs() < 1e-9, "pinned k {k} total {total}");
                let (l, lq) = law.sample(&mut rng);
                assert!((lq - law.log_q(&l)).abs() < 1e-9);
                let all = leaves(&pool, k);
                for (l, m) in all.iter().zip(law.log_q_many(&all)) {
                    assert!((m - law.log_q(l)).abs() < 1e-12);
                }
            }
        }
    }
    #[test]
    fn learned_samples_follow_the_density() {
        learned_chi_square(200_000);
    }
    /// The spec's million draws.
    #[test]
    #[ignore = "1,000,000 draws"]
    fn learned_samples_follow_the_density_full() {
        learned_chi_square(1_000_000);
    }
    fn learned_chi_square(n: u32) {
        let klv = klv();
        let mut rng = Rng::new(17);
        let w: &'static [f32] = Box::leak((0..PARAMETERS).map(|_| (rng.below(2001) as f32 - 1000.) * 3e-4).collect::<Vec<_>>().into_boxed_slice());
        let x: [f32; CTX] = std::array::from_fn(|i| (i % 5) as f32 / 5.);
        let pool = pools()[0];
        let law = Law::from_context(&klv, &x, pool, 4, 1.0, w);
        let mut seen = std::collections::BTreeMap::new();
        for _ in 0..n {
            *seen.entry(law.sample(&mut rng).0).or_insert(0u32) += 1;
        }
        let all = leaves(&pool, 4);
        let mut chi = 0.;
        for l in &all {
            let e = law.log_q(l).exp() * f64::from(n);
            let o = f64::from(*seen.get(l).unwrap_or(&0));
            chi += (o - e) * (o - e) / e;
        }
        let df = (all.len() - 1) as f64;
        assert!(chi < df + 5. * (2. * df).sqrt(), "chi-square {chi} on {df}");
    }
    #[test]
    fn prefix_cache_never_changes_a_sample() {
        let klv = klv();
        let mut rng = Rng::new(23);
        let w: &'static [f32] = Box::leak((0..PARAMETERS).map(|_| (rng.below(2001) as f32 - 1000.) * 3e-4).collect::<Vec<_>>().into_boxed_slice());
        let x: [f32; CTX] = std::array::from_fn(|i| (i % 3) as f32 / 3.);
        let cached = Law::from_context(&klv, &x, pools()[2], 5, 1.0, w);
        let mut plain = cached.clone();
        plain.set_prefix_cache(false);
        let (mut a, mut b) = (Rng::new(5), Rng::new(5));
        for _ in 0..5000 {
            let (x, lx) = cached.sample(&mut a);
            let (y, ly) = plain.sample(&mut b);
            assert_eq!((x, lx.to_bits()), (y, ly.to_bits()));
        }
    }
    #[test]
    fn samples_follow_the_density() {
        uniform_chi_square(200_000);
    }
    /// The spec's million draws.
    #[test]
    #[ignore = "1,000,000 draws"]
    fn samples_follow_the_density_full() {
        uniform_chi_square(1_000_000);
    }
    fn uniform_chi_square(n: u32) {
        let klv = klv();
        let pool = pools()[2];
        let law = Law::uniform(&klv, pool, 3);
        let mut rng = Rng::new(0x51);
        let mut seen = std::collections::BTreeMap::new();
        for _ in 0..n {
            let (l, lq) = law.sample(&mut rng);
            assert!((lq - law.log_q(&l)).abs() < 1e-12);
            *seen.entry(l).or_insert(0u32) += 1;
        }
        let all = leaves(&pool, 3);
        let mut chi = 0.;
        for l in &all {
            let e = law.log_q(l).exp() * f64::from(n);
            let o = f64::from(*seen.get(l).unwrap_or(&0));
            chi += (o - e) * (o - e) / e;
        }
        // Mean df, sd sqrt(2 df): a generous five-sigma bound.
        let df = (all.len() - 1) as f64;
        assert!(chi < df + 5. * (2. * df).sqrt(), "chi-square {chi} on {df}");
    }
}
