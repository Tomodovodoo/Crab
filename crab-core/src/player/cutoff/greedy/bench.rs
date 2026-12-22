//! `crab bench`: fixed work on fixed NWL23 positions from recorded games.
//!
//! Every workload is bounded by deals, rollouts or nodes, never by wall time,
//! so its signature is the same on every build, thread count and machine that
//! computes the same thing. A changed signature means a changed result. The
//! rates are the speed figures. `d6-search` is crab-deep-v2's own bag 8+ search.
use super::*;
use crate::{
    movegen::Kwg,
    player::{count, cutoff, endgame},
    referee::DISTRIBUTION,
};
use std::{
    hash::{Hash, Hasher},
    time::Duration,
};

/// Real positions: 16 each at bags 31+, 15–30, 8–14 and 2–7, and 24 first
/// empty-bag turns. Columns: band, id, bag, CGP, scores, scoreless, seed.
const ROOTS: &str = include_str!("bench_roots.txt");

/// One workload's fixed work and result.
pub struct Workload {
    pub name: &'static str,
    pub positions: usize,
    /// Rollouts, generated moves or search nodes, whichever the workload counts.
    pub work: u64,
    pub unit: &'static str,
    pub signature: u64,
    pub elapsed: Duration,
}

/// FNV-1a: stable across Rust versions, unlike `DefaultHasher`.
struct Fnv(u64);
impl Default for Fnv {
    fn default() -> Self {
        Self(0xcbf2_9ce4_8422_2325)
    }
}
impl Hasher for Fnv {
    fn write(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.0 = (self.0 ^ u64::from(b)).wrapping_mul(0x100_0000_01b3);
        }
    }
    fn finish(&self) -> u64 {
        self.0
    }
}

fn parse(row: &str) -> (View, u64) {
    let fields: Vec<_> = row.split_whitespace().collect();
    let mut board = [0u8; 225];
    let mut unseen = DISTRIBUTION;
    let mut rack = [0; 27];
    let bag = fields[2].parse::<usize>().unwrap();
    let mut loc = 0;
    for line in fields[3].split('/') {
        let start = loc;
        let mut skip = 0;
        for c in line.bytes() {
            if c.is_ascii_digit() {
                skip = 10 * skip + (c - b'0') as usize;
                continue;
            }
            loc += skip;
            skip = 0;
            let letter = c.to_ascii_uppercase() - b'A' + 1;
            let blank = c.is_ascii_lowercase();
            board[loc] = letter | if blank { 128 } else { 0 };
            let t = if blank { 26 } else { letter as usize - 1 };
            unseen[t] -= 1;
            loc += 1;
        }
        loc += skip;
        assert_eq!(loc - start, 15);
    }
    for c in fields[4].split('/').next().unwrap().bytes() {
        let t = if c == b'?' { 26 } else { (c - b'A') as usize };
        rack[t] += 1;
        unseen[t] -= 1;
    }
    let scores: Vec<i32> = fields[5].split('/').map(|x| x.parse().unwrap()).collect();
    let opponent_rack_size = count(&unseen) - bag;
    let view = View {
        board,
        rack,
        unseen,
        opponent_rack_size,
        scores: scores.try_into().unwrap(),
        scoreless: fields[6].parse().unwrap(),
        last: None,
    };
    (view, fields[7].parse().unwrap())
}

pub(crate) fn roots(band: &str) -> Vec<(View, u64)> {
    ROOTS.lines().filter(|l| l.split_whitespace().next() == Some(band)).map(parse).collect()
}

/// Every legal move for random racks drawn from the unseen tiles.
fn movegen(lex: &Kwg, v: &View, seed: u64, draws: usize, h: &mut Fnv) -> u64 {
    let mut off = v.unseen;
    for (n, t) in off.iter_mut().zip(v.rack) {
        *n += t;
    }
    let bag = count(&v.unseen) - v.opponent_rack_size;
    let mut rng = crate::player::Rng::new(seed);
    let mut tiles: Vec<_> = off
        .iter()
        .enumerate()
        .flat_map(|(i, &n)| std::iter::repeat_n(i as u8, n as usize))
        .collect();
    let mut moves = 0;
    for d in 0..draws {
        let mut rack = v.rack;
        if d > 0 {
            rack = [0; 27];
            for i in 0..count(&v.rack) {
                let j = i + rng.below(tiles.len() - i);
                tiles.swap(i, j);
                rack[tiles[i] as usize] += 1;
            }
        }
        let legal = crate::movegen::generate(lex, &v.board, &[rack], bag);
        moves += legal.len() as u64;
        for m in &legal {
            (m.action, m.score).hash(h);
        }
    }
    moves
}

#[derive(Default)]
struct Identity([Vec<f32>; 2]);
impl Scorer<f32> for Identity {
    fn submit(&mut self, slot: usize, rows: &[f32]) -> Result<(), String> {
        self.0[slot].extend(rows);
        Ok(())
    }
    fn ready(&mut self, _: usize) -> Result<bool, String> {
        Ok(true)
    }
    fn collect(&mut self, slot: usize, v: &mut Vec<f32>) -> Result<(), String> {
        v.append(&mut self.0[slot]);
        Ok(())
    }
}

/// `scale` multiplies the work of every workload; 1 is the default bench.
pub fn run(lex: &Kwg, klv: &Klv, threads: usize, scale: usize, mut report: impl FnMut(&Workload)) -> Vec<Workload> {
    let pool = rayon::ThreadPoolBuilder::new().num_threads(threads).build().expect("bench pool");
    let until = Instant::now() + Duration::from_secs(24 * 3600);
    let mut out = Vec::new();
    let mut emit = |w: Workload| {
        report(&w);
        out.push(w);
    };
    // Move generation: 64 racks per position at every nonempty band.
    {
        let (mut h, mut work, mut n) = (Fnv::default(), 0, 0);
        let start = Instant::now();
        for band in ["high", "mid", "low", "peg"] {
            for (v, seed) in roots(band) {
                work += movegen(lex, &v, seed, 64 * scale, &mut h);
                n += 1;
            }
        }
        emit(Workload { name: "movegen", positions: n, work, unit: "moves", signature: h.finish(), elapsed: start.elapsed() });
    }
    // crab-deep-v2's D4/D6 rollouts on the native screen field at bags 15+.
    {
        let (mut h, mut work, mut n) = (Fnv::default(), 0, 0);
        let start = Instant::now();
        for band in ["high", "mid"] {
            for (v, seed) in roots(band) {
                let field = cutoff::deep_candidates(lex, klv, &v);
                let deals: Vec<_> = teacher::deal_stream(&v, [0; 27], control::screen_seed(seed))
                    .expect("deals")
                    .1
                    .take(32 * scale)
                    .collect();
                for chunk in deals.chunks(32) {
                    let prices = control::prices(lex, klv, &v, &field, chunk, &pool, until, control::Stage::Search)
                        .expect("unbounded controls");
                    work += prices.len() as u64;
                    for p in prices {
                        p.map(f64::to_bits).hash(&mut h);
                    }
                }
                n += 1;
            }
        }
        emit(Workload { name: "d6-rollouts", positions: n, work, unit: "rollouts", signature: h.finish(), elapsed: start.elapsed() });
    }
    // crab-deep-v2's own search at bags 8+: native D6 over its 64 ranked roots.
    {
        let (mut h, mut work, mut n) = (Fnv::default(), 0, 0);
        let start = Instant::now();
        for band in ["high", "mid", "low"] {
            for (v, seed) in roots(band) {
                let c = cutoff::search_deep(lex, klv, &v, seed, until, 32 * scale as u64, &pool);
                (c.action, c.score, c.rounds).hash(&mut h);
                for k in &c.candidates {
                    (k.action, k.score, k.samples, k.mean.to_bits()).hash(&mut h);
                    work += k.samples;
                }
                n += 1;
            }
        }
        emit(Workload { name: "d6-search", positions: n, work, unit: "worlds", signature: h.finish(), elapsed: start.elapsed() });
    }
    // A native two-ply search at bags 2–7. crab-deep-v2 itself searches six
    // plies there before its PEG refinement, so this row tracks shared code only:
    // 16 candidates, two plies, one thread per position, positions in parallel.
    {
        let start = Instant::now();
        let rows: Vec<_> = pool.install(|| {
            use rayon::prelude::*;
            roots("peg").par_iter().map(|(v, seed)| {
                let field = crate::player::shortlist(lex, klv, v, 16);
                let c = crate::player::search_fixed(lex, klv, v, 1024 * scale as u64, 2, *seed, field);
                let mut h = Fnv::default();
                (c.action, c.score, c.rounds).hash(&mut h);
                let mut work = 0;
                for k in &c.candidates {
                    (k.action, k.score, k.samples, k.mean.to_bits()).hash(&mut h);
                    work += k.samples;
                }
                (h.finish(), work)
            }).collect()
        });
        let mut h = Fnv::default();
        rows.iter().for_each(|(sig, _)| sig.hash(&mut h));
        let work = rows.iter().map(|r| r.1).sum();
        emit(Workload { name: "peg-native", positions: rows.len(), work, unit: "worlds", signature: h.finish(), elapsed: start.elapsed() });
    }
    // crab-deep-v2's PEG refinement at bags 2–7: empty-bag leaves solved by
    // the v1 endgame, a fixed number of worker batches, positions in parallel.
    {
        let start = Instant::now();
        let rows: Vec<_> = pool.install(|| {
            use rayon::prelude::*;
            roots("peg").par_iter().map(|(v, seed)| {
                let field = crate::player::shortlist(lex, klv, v, 16);
                let base = crate::player::search_fixed(lex, klv, v, 256, 2, *seed, field);
                let batches = std::num::NonZeroUsize::new(2 * scale).unwrap();
                let d = crate::player::depletion::refine_fixed(lex, klv, v, base, *seed, until, 1, batches);
                let mut h = Fnv::default();
                (d.action, d.score, d.total_pairs, d.nodes, d.solves, d.proofs, d.finalists).hash(&mut h);
                (d.bounds[0].to_bits(), d.bounds[1].to_bits(), d.estimated_delta.to_bits()).hash(&mut h);
                (h.finish(), d.nodes)
            }).collect()
        });
        let mut h = Fnv::default();
        rows.iter().for_each(|(sig, _)| sig.hash(&mut h));
        let work = rows.iter().map(|r| r.1).sum();
        emit(Workload { name: "peg-refine", positions: rows.len(), work, unit: "nodes", signature: h.finish(), elapsed: start.elapsed() });
    }
    // The hybrid's K4/2/2 reply search at bags 15+, scored by native match points.
    {
        let (mut h, mut work, mut n) = (Fnv::default(), 0, 0);
        let start = Instant::now();
        let settings = reply::ReplySearch::new(4, "every").unwrap().with_later_k(Some(2)).unwrap();
        for band in ["high", "mid"] {
            for (v, seed) in roots(band) {
                let mut field = cutoff::deep_candidates(lex, klv, &v);
                field.truncate(32);
                let deals: Vec<_> = teacher::deal_stream(&v, [0; 27], seed).expect("deals").1.take(16 * scale).collect();
                for chunk in deals.chunks(4) {
                    let mut score = |r: &[f32]| Ok(r.to_vec());
                    let rows = reply::batch(
                        lex, klv, &v, &field, chunk, [0; 27], 4, settings, None, [0; 2],
                        Valuation::ModelWithEmptyLeaves, &pool, until, None, &|leaf| leaf.native_mp,
                        &mut score, &|x: &f32| f64::from(*x),
                    )
                    .expect("reply batch")
                    .expect("unbounded batch");
                    work += rows.len() as u64;
                    for row in rows {
                        row.root_mp(&|x: &f32| f64::from(*x)).to_bits().hash(&mut h);
                    }
                }
                n += 1;
            }
        }
        emit(Workload { name: "k422-rollouts", positions: n, work, unit: "branches", signature: h.finish(), elapsed: start.elapsed() });
    }
    // The six-ply greedy halving search at bags 8–14, scored by native match points.
    {
        let (mut h, mut work, mut n) = (Fnv::default(), 0, 0);
        let start = Instant::now();
        for (v, seed) in roots("low") {
            let field = cutoff::deep_candidates(lex, klv, &v);
            let timing = PipelineTiming::default();
            let mut slots = Slots::new(Identity::default());
            let res = search_fixed_halving(
                lex, klv, &v, field, seed, until, (8 * scale * 128) as u64, &pool, Horizon::Six, 128,
                Valuation::ModelWithEmptyLeaves, &mut slots, &timing, |leaf| leaf.native_mp,
            )
            .expect("six-ply search");
            (res.action, res.score, res.rounds).hash(&mut h);
            for c in res.candidates {
                (c.action, c.score, c.samples, c.mean.to_bits()).hash(&mut h);
                work += u64::from(c.samples);
            }
            n += 1;
        }
        emit(Workload { name: "six-ply", positions: n, work, unit: "rollouts", signature: h.finish(), elapsed: start.elapsed() });
    }
    // Empty-bag v2 WDL solves, one thread, at a node cap.
    {
        let (mut h, mut work, mut n) = (Fnv::default(), 0, 0);
        let start = Instant::now();
        for (v, _) in roots("empty") {
            let s = endgame::v2::solve_wdl_threads(lex, &v, until, 100_000 * scale as u64, 1);
            (s.best, s.wdl.map(|o| o as i8), s.estimate, s.depth, s.nodes).hash(&mut h);
            work += s.nodes;
            n += 1;
        }
        emit(Workload { name: "endgame", positions: n, work, unit: "nodes", signature: h.finish(), elapsed: start.elapsed() });
    }
    out
}

/// One signature over every workload, for a single-line parity check.
pub fn signature(workloads: &[Workload]) -> u64 {
    let mut h = Fnv::default();
    for w in workloads {
        (w.name, w.work, w.signature).hash(&mut h);
    }
    h.finish()
}
