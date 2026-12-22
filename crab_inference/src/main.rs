//! crab_inference init <out.crabpol>
//! crab_inference verify|bench <NWL23.kwg> <position.json> <weights.crabpol> [sweeps]
//! crab_inference heldout <NWL23.kwg> <weights.crabpol> <reference.jsonl>
//! crab_inference evaluate <NWL23.kwg> <NWL23.klv2> <labels.jsonl> <corpus dir> <split> <weights.crabpol>...
//! crab_inference net2-init <out.crabnet> [layers bins]
//! crab_inference net2-verify <NWL23.kwg> <position.json> <net.crabnet> <labels.jsonl> <corpus dir>
//! crab_inference net2-bench <NWL23.kwg> <position.json> <net.crabnet> <weights.crabpol> [roots]
//! crab_inference net2-heldout <NWL23.kwg> <net.crabnet> <reference.jsonl>
//! crab_inference net2-info <net.crabnet>...
//! crab_inference play <NWL23.kwg> <NWL23.klv2> <weights.crabpol> <opponent.crabpol|score+leave> <seed> <pairs> <out.jsonl>
//!
//! verify: GPU replies against the expanded per-rack CPU reference, forced
//! sharding, per-actor batch invariance, opt-in trace readback and one isolated
//! live request. bench: end-to-end root queries through the scalar generator and
//! the GPU consumer, plus scoring-only replay, for one and two staging slots.
use crab_core::Rack;
use crab_core::batching::{Limits, Mode};
use crab_core::movegen::{self, Kwg};
use crab_inference::fixture::{self, Candidate, Rng};
use crab_inference::gpu::{Afterboard, Best, Client, Config, Device, Engine, GpuStages, Reply, Stats, Submit};
use crab_inference::model::{D, Reference, Scored, Weights};
use crossbeam_channel::unbounded;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::{Duration, Instant};

mod net2_cli;
mod play;

const WORLDS: usize = 64;
const CANDIDATES: usize = 24;
const PRODUCTION: Limits = Limits { boards: 64, rows: 32_768, action_world_pairs: 262_144 };
const LIVE: Mode = Mode::Live { target_boards: 4, max_wait: Duration::from_micros(500) };
const TOL_ABS: f32 = 1e-3;
const TOL_REL: f32 = 1e-5;

struct Case {
    name: String,
    candidates: Vec<Candidate>,
    racks: Arc<Vec<Rack>>,
}

fn cases(kwg: &Kwg, root: &fixture::Root, seed: u64) -> Vec<Case> {
    root.racks
        .iter()
        .enumerate()
        .map(|(i, rack)| {
            let pool = fixture::unseen(&root.board, rack);
            let mut rng = Rng::new(seed * 31 + i as u64);
            Case {
                name: format!("{} world {i}", root.game_id),
                candidates: fixture::candidates(kwg, root, rack, CANDIDATES),
                racks: Arc::new(fixture::sample_racks(&pool, WORLDS, &mut rng)),
            }
        })
        .collect()
}

fn afterboard(kwg: &Kwg, c: &Candidate, racks: &[Rack]) -> Arc<Afterboard> {
    Arc::new(Afterboard { board: c.board, moves: movegen::generate(kwg, &c.board, racks, c.bag) })
}

fn generate_all(kwg: &Kwg, case: &Case) -> Vec<Arc<Afterboard>> {
    std::thread::scope(|s| {
        let handles: Vec<_> = case
            .candidates
            .iter()
            .map(|c| s.spawn(|| afterboard(kwg, c, &case.racks)))
            .collect();
        handles.into_iter().map(|h| h.join().unwrap()).collect()
    })
}

fn engine(dev: &Arc<Device>, limits: Limits, mode: Mode, slots: usize) -> (Client, Engine) {
    Engine::start(dev, Config { limits, mode, ring: 256, slots, record_batches: true, profile: true })
}

fn score_all(dev: &Arc<Device>, limits: Limits, boards: &[Arc<Afterboard>], racks: &Arc<Vec<Rack>>, trace: Option<usize>) -> (Vec<Reply>, Stats) {
    let (client, eng) = engine(dev, limits, Mode::SelfPlay, 2);
    let pending: Vec<_> = boards
        .iter()
        .map(|b| client.submit(b, racks, Submit { trace, ..Submit::default() }).unwrap())
        .collect();
    let replies = pending.into_iter().map(|p| p.wait()).collect();
    drop(client);
    (replies, eng.join())
}

fn close(a: f32, b: f32) -> bool {
    (a - b).abs() <= TOL_ABS + TOL_REL * b.abs()
}

fn verify(kwg: &Kwg, root: &fixture::Root, weights: &Weights) {
    let dev = Arc::new(Device::new(0, &weights));
    println!("device {}; scorer D={D}, 2-layer square trunk, f32; tolerance {TOL_ABS} + {TOL_REL}*|ref|", dev.name());
    for case in cases(kwg, root, 1) {
        let boards = generate_all(kwg, &case);
        let rows: usize = boards.iter().map(|b| b.moves.len()).sum();
        let pairs: u64 = boards.iter().flat_map(|b| &b.moves).map(|m| u64::from(m.worlds.count_ones())).sum();
        println!("{}: {} afterboards, {rows} unique rows, {pairs} action-world pairs", case.name, boards.len());

        let refs: Vec<Vec<Vec<Scored>>> = std::thread::scope(|s| {
            let hs: Vec<_> = boards
                .iter()
                .map(|b| {
                    let (w, racks) = (&weights, &case.racks);
                    s.spawn(move || {
                        let r = Reference::new(w, &b.board, &b.moves);
                        (0..racks.len()).map(|i| r.scores(w, &b.moves, &racks[i], i)).collect()
                    })
                })
                .collect();
            hs.into_iter().map(|h| h.join().unwrap()).collect()
        });

        let (prod, _) = score_all(&dev, PRODUCTION, &boards, &case.racks, Some(0));
        let (mut ties, mut max_diff) = (0, 0.0f32);
        for (b, (reply, r)) in prod.iter().zip(&refs).enumerate() {
            for (w, (g, scores)) in reply.best.iter().zip(r).enumerate() {
                let g = g.unwrap_or_else(|| panic!("board {b} world {w}: no reply"));
                let c = scores.iter().copied().reduce(|x, y| if y.logit > x.logit { y } else { x }).unwrap();
                let at = scores.iter().find(|s| s.action == g.action).unwrap_or_else(|| {
                    panic!("board {b} world {w}: GPU chose ineligible action {}", g.action)
                });
                max_diff = max_diff.max((at.logit - g.logit).abs());
                assert!(close(g.logit, at.logit), "board {b} world {w}: logit {} vs {}", g.logit, at.logit);
                if g.action != c.action {
                    assert!(close(at.logit, c.logit), "board {b} world {w}: chose {} ({}) over {} ({})", g.action, at.logit, c.action, c.logit);
                    ties += 1;
                }
            }
            // Opt-in trace of world 0: every eligible action, logit and leave value.
            assert_eq!(reply.trace.len(), r[0].len(), "board {b}: trace length");
            for (t, s) in reply.trace.iter().zip(&r[0]) {
                assert_eq!(t.action, s.action);
                assert!(close(t.logit, s.logit) && close(t.leave, s.leave), "board {b} action {}: trace", t.action);
            }
        }
        println!("  production caps: argmax parity over {} worlds, {ties} within-tolerance ties, max |gpu-cpu| {max_diff:.2e}; world-0 trace parity", boards.len() * WORLDS);

        let small = Limits { boards: 64, rows: 512, action_world_pairs: 2048 };
        let (sharded, stats) = score_all(&dev, small, &boards, &case.racks, None);
        let masks: Vec<Vec<u64>> = boards.iter().map(|b| b.moves.iter().map(|m| m.worlds).collect()).collect();
        let shard_counts: Vec<usize> = masks.iter().map(|m| crab_core::batching::shard_ranges(m, small).len()).collect();
        let mut late = 0;
        for (b, (x, y)) in sharded.iter().zip(&prod).enumerate() {
            let first = crab_core::batching::shard_ranges(&masks[b], small)[0].0.end as u32;
            for (w, (p, q)) in x.best.iter().zip(&y.best).enumerate() {
                let (p, q): (Best, Best) = (p.unwrap(), q.unwrap());
                assert!(p.action == q.action && p.logit.to_bits() == q.logit.to_bits(), "board {b} world {w}: sharded {p:?} vs {q:?}");
                late += usize::from(p.action >= first);
            }
            assert!(x.best[63].is_some(), "board {b}: world 63 lost");
        }
        println!(
            "  forced shards (rows<=512, pairs<=2048): {}-{} shards per board in {} batches; bitwise equal to production incl. world 63; {late} winners outside the first shard",
            shard_counts.iter().min().unwrap(),
            shard_counts.iter().max().unwrap(),
            stats.batches.len()
        );

        // Hold world 0 fixed, replace and reorder every other world, regenerate and compare world 0.
        let pool = fixture::unseen(&root.board, &root.racks[0]);
        let mut others = fixture::sample_racks(&pool, WORLDS - 1, &mut Rng::new(999));
        others.reverse();
        let mut alt = vec![case.racks[0]];
        alt.extend(others);
        let alt_case = Case { name: String::new(), candidates: Vec::new(), racks: Arc::new(alt) };
        let alt_boards: Vec<_> = std::thread::scope(|s| {
            let hs: Vec<_> = case.candidates.iter().map(|c| s.spawn(|| afterboard(kwg, c, &alt_case.racks))).collect();
            hs.into_iter().map(|h| h.join().unwrap()).collect()
        });
        let (alt_reply, _) = score_all(&dev, PRODUCTION, &alt_boards, &alt_case.racks, Some(0));
        for b in 0..boards.len() {
            let (x, y) = (prod[b].best[0].unwrap(), alt_reply[b].best[0].unwrap());
            assert_eq!(boards[b].moves[x.action as usize].action, alt_boards[b].moves[y.action as usize].action);
            assert_eq!(x.logit.to_bits(), y.logit.to_bits());
            let key = |bs: &Afterboard, r: &Reply| -> Vec<_> {
                r.trace.iter().map(|t| (bs.moves[t.action as usize].action, t.logit.to_bits(), t.leave.to_bits())).collect()
            };
            let (mut kx, mut ky) = (key(&boards[b], &prod[b]), key(&alt_boards[b], &alt_reply[b]));
            kx.sort_unstable();
            ky.sort_unstable();
            assert_eq!(kx, ky, "board {b}: world-0 logits depend on other worlds");
        }
        println!("  world 0 fixed, worlds 1-63 resampled and reordered: canonical choice and all world-0 logits bitwise identical");

        let (client, eng) = engine(&dev, PRODUCTION, LIVE, 2);
        let mut ms = Vec::new();
        for _ in 0..3 {
            let t = Instant::now();
            let pending = client.submit(&boards[0], &case.racks, Submit::default()).unwrap();
            let (tx, rx) = unbounded();
            std::thread::spawn(move || tx.send(pending.wait()).unwrap());
            let reply = rx.recv_timeout(Duration::from_secs(2)).expect("isolated live request did not complete");
            ms.push(format!("{:.2}", t.elapsed().as_secs_f64() * 1e3));
            assert_eq!(reply.best, prod[0].best);
        }
        drop(client);
        eng.join();
        println!("  isolated live requests without flush, producer connected: completed in {} ms", ms.join(", "));
    }
    println!("verify ok");
}

fn pct(v: &mut [f64], p: f64) -> f64 {
    v.sort_by(f64::total_cmp);
    v[((v.len() - 1) as f64 * p).round() as usize]
}

struct Run {
    roots: Vec<f64>,
    wall: f64,
    gen_ms: f64,
    stats: Stats,
    free: usize,
}

/// Workers apply candidates, generate replies and submit; the caller collects.
/// Live runs one root at a time; self-play keeps every root in flight.
fn run(kwg: &Kwg, dev: &Arc<Device>, cases: &[Case], pregen: Option<&[Vec<Arc<Afterboard>>]>, mode: Mode, slots: usize, workers: usize) -> Run {
    let (client, eng) = engine(dev, PRODUCTION, mode, slots);
    let free = dev.mem_info().0;
    let live = matches!(mode, Mode::Live { .. });
    let gen_ns = AtomicUsize::new(0);
    let start = Instant::now();
    let mut roots = Vec::new();
    let groups: Vec<Vec<usize>> = if live { (0..cases.len()).map(|i| vec![i]).collect() } else { vec![(0..cases.len()).collect()] };
    for group in groups {
        let (jobs_tx, jobs_rx) = unbounded::<(usize, usize)>();
        let (out_tx, out_rx) = unbounded();
        let t0 = Instant::now();
        let remaining: Vec<AtomicUsize> = cases.iter().map(|c| AtomicUsize::new(c.candidates.len())).collect();
        for &r in &group {
            for b in 0..cases[r].candidates.len() {
                jobs_tx.send((r, b)).unwrap();
            }
        }
        drop(jobs_tx);
        std::thread::scope(|s| {
            for _ in 0..workers {
                let (jobs, out, client, remaining, gen_ns) = (jobs_rx.clone(), out_tx.clone(), client.clone(), &remaining, &gen_ns);
                s.spawn(move || {
                    for (r, b) in jobs {
                        let case = &cases[r];
                        let board = match pregen {
                            Some(p) => p[r][b].clone(),
                            None => {
                                let g = Instant::now();
                                let a = afterboard(kwg, &case.candidates[b], &case.racks);
                                gen_ns.fetch_add(g.elapsed().as_nanos() as usize, Ordering::Relaxed);
                                a
                            }
                        };
                        let last = remaining[r].fetch_sub(1, Ordering::AcqRel) == 1;
                        let p = client.submit(&board, &case.racks, Submit { flush: live && last, ..Submit::default() }).unwrap();
                        out.send((r, p)).unwrap();
                    }
                });
            }
            drop(out_tx);
            let mut left: Vec<usize> = cases.iter().map(|c| c.candidates.len()).collect();
            for (r, p) in out_rx {
                p.wait();
                left[r] -= 1;
                if left[r] == 0 {
                    roots.push(t0.elapsed().as_secs_f64() * 1e3);
                }
            }
        });
    }
    let wall = start.elapsed().as_secs_f64();
    drop(client);
    Run { roots, wall, gen_ms: gen_ns.into_inner() as f64 / 1e6, stats: eng.join(), free }
}

#[derive(Default)]
struct Acc {
    roots: Vec<f64>,
    queue: Vec<f64>,
    stage: Vec<f64>,
    gpu: Vec<f64>,
    stages: GpuStages,
    batches: usize,
    trunk_boards: usize,
    trunk_launches: usize,
    duty: Vec<f64>,
    boards: Vec<f64>,
    wall: f64,
    gen_ms: f64,
}

fn bench(kwg: &Kwg, root: &fixture::Root, weights: &Weights, sweeps: usize) {
    let dev = Arc::new(Device::new(0, &weights));
    let workers = std::thread::available_parallelism().map_or(8, |n| n.get()).min(24) - 2;
    let (free0, total) = dev.mem_info();
    println!(
        "device {}, {workers} CPU workers, caps {} boards, {} rows, {} action-world pairs",
        dev.name(),
        PRODUCTION.boards,
        PRODUCTION.rows,
        PRODUCTION.action_world_pairs
    );
    let mut variants = Vec::new();
    for scoring in [false, true] {
        for (mode, m) in [("live", LIVE), ("self-play", Mode::SelfPlay)] {
            for (slots, k) in [(1, "sync"), (2, "2-stream")] {
                let name = format!("{} {mode} {k}", if scoring { "scoring" } else { "e2e" });
                variants.push((name, m, slots, scoring));
            }
        }
    }
    let mut acc: Vec<Acc> = variants.iter().map(|_| Acc::default()).collect();
    let (mut min_free, mut buffers) = (free0, (0, 0));
    let (mut boards, mut rows, mut pairs) = (0usize, 0usize, 0u64);
    for sweep in 0..sweeps {
        // Fresh racks per sweep: every root query starts with no reply cache.
        let mut cs = cases(kwg, root, 100 + sweep as u64);
        cs.extend(cases(kwg, root, 200 + sweep as u64));
        let pregen: Vec<_> = cs.iter().map(|c| generate_all(kwg, c)).collect();
        boards += pregen.iter().map(Vec::len).sum::<usize>();
        rows += pregen.iter().flatten().map(|b| b.moves.len()).sum::<usize>();
        pairs += pregen.iter().flatten().flat_map(|b| &b.moves).map(|m| u64::from(m.worlds.count_ones())).sum::<u64>();
        // Interleave variants within each sweep.
        for (v, (_, mode, slots, scoring)) in variants.iter().enumerate() {
            let r = run(kwg, &dev, &cs, scoring.then_some(&pregen[..]), *mode, *slots, workers);
            min_free = min_free.min(r.free);
            buffers = (r.stats.device_bytes, r.stats.pinned_bytes);
            let a = &mut acc[v];
            a.roots.extend(&r.roots);
            a.queue.extend(r.stats.batches.iter().map(|b| b.queue_delay_ms));
            a.stage.extend(r.stats.batches.iter().map(|b| b.stage_ms));
            a.gpu.extend(r.stats.batches.iter().map(|b| f64::from(b.gpu_end_ms - b.gpu_begin_ms)));
            a.stages += r.stats.totals.gpu_stages;
            a.batches += r.stats.totals.batches;
            a.trunk_boards += r.stats.totals.trunk_boards;
            a.trunk_launches += r.stats.totals.trunk_launches;
            a.boards.extend(r.stats.batches.iter().map(|b| b.boards as f64));
            a.duty.push(r.stats.duty_cycle());
            a.wall += r.wall;
            a.gen_ms += r.gen_ms;
        }
    }
    println!(
        "workload: {sweeps} sweeps x {} roots x {CANDIDATES} afterboards x {WORLDS} worlds; per afterboard {:.0} unique rows, {:.0} action-world pairs",
        boards / sweeps / CANDIDATES,
        rows as f64 / boards as f64,
        pairs as f64 / boards as f64
    );
    println!(
        "{:<26} {:>8} {:>8} {:>8} {:>8} {:>8} {:>8} {:>8} {:>7} {:>6} {:>9}",
        "variant (ms)", "root p50", "root p95", "roots/s", "queue50", "queue95", "stage", "gpu/bat", "boards", "duty", "gen/root"
    );
    let mean = |v: &[f64]| v.iter().sum::<f64>() / v.len() as f64;
    for ((name, ..), a) in variants.iter().zip(&mut acc) {
        println!(
            "{name:<26} {:>8.2} {:>8.2} {:>8.2} {:>8.3} {:>8.3} {:>8.3} {:>8.3} {:>7.2} {:>5.1}% {:>9.0}",
            pct(&mut a.roots, 0.5),
            pct(&mut a.roots, 0.95),
            a.roots.len() as f64 / a.wall,
            pct(&mut a.queue, 0.5),
            pct(&mut a.queue, 0.95),
            mean(&a.stage),
            mean(&a.gpu),
            mean(&a.boards),
            100.0 * mean(&a.duty),
            a.gen_ms / a.roots.len() as f64
        );
    }
    println!(
        "{:<26} {:>8} {:>8} {:>8} {:>8} {:>8} {:>10} {:>10}",
        "GPU stages (ms/batch)", "h2d", "trunk", "rackq", "score*", "d2h", "trunk/rt", "launch/rt"
    );
    for ((name, ..), a) in variants.iter().zip(&acc) {
        let n = a.batches as f32;
        let roots = a.roots.len() as f64;
        println!(
            "{name:<26} {:>8.3} {:>8.3} {:>8.3} {:>8.3} {:>8.3} {:>10.1} {:>10.1}",
            a.stages.h2d / n,
            a.stages.trunk / n,
            a.stages.rack_query / n,
            a.stages.score / n,
            a.stages.d2h / n,
            a.trunk_boards as f64 / roots,
            a.trunk_launches as f64 / roots
        );
    }
    println!("score* = fused board-square gather + rack-conditioned head + per-world reduction");
    println!(
        "2-slot engine: {:.1} MiB device + {:.1} MiB pinned host, allocated once; weights {:.2} MiB; driver-reported growth {:.1} MiB of {:.0} MiB",
        buffers.0 as f64 / 1048576.0,
        buffers.1 as f64 / 1048576.0,
        (weights.0.len() * 4) as f64 / 1048576.0,
        free0.saturating_sub(min_free) as f64 / 1048576.0,
        total as f64 / 1048576.0
    );
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let usage = "usage: crab_inference init OUT | verify|bench KWG POSITION WEIGHTS [SWEEPS] | heldout KWG WEIGHTS REFERENCE | play KWG KLV2 WEIGHTS OPPONENT SEED PAIRS OUT | evaluate KWG KLV2 LABELS CORPUS SPLIT WEIGHTS... | net2-init OUT [LAYERS BINS] | net2-verify KWG POSITION NET LABELS CORPUS | net2-bench KWG POSITION NET CRABPOL1 [ROOTS] | net2-heldout KWG NET REFERENCE [KLV2] | net2-info NET...";
    let kwg = || Kwg::from_bytes(&std::fs::read(&args[2]).expect("KWG")).unwrap();
    let weights = |i: usize| {
        let w = Weights::load(std::path::Path::new(&args[i])).unwrap_or_else(|e| panic!("{e}"));
        println!("weights {}: fingerprint {:016x}", args[i], w.fingerprint());
        w
    };
    match (args.get(1).map(String::as_str), args.len()) {
        (Some("init"), 3) => play::init(&args[2]),
        (Some("verify"), 5) => verify(&kwg(), &fixture::load(&args[3]), &weights(4)),
        (Some("bench"), 5 | 6) => bench(&kwg(), &fixture::load(&args[3]), &weights(4), args.get(5).map_or(5, |s| s.parse().unwrap())),
        (Some("heldout"), 5) => play::heldout(&kwg(), &args[3], &args[4]),
        (Some("evaluate"), n) if n >= 8 => play::evaluate(&kwg(), &args[3], &args[4], &args[5], &args[6], &args[7..]),
        (Some("net2-init"), 3) => net2_cli::init(&args[2], 8, 51),
        (Some("net2-init"), 5) => net2_cli::init(&args[2], args[3].parse().unwrap(), args[4].parse().unwrap()),
        (Some("net2-verify"), 7) => net2_cli::verify(&kwg(), &fixture::load(&args[3]), &args[4], &args[5], &args[6]),
        (Some("net2-bench"), 6 | 7) => net2_cli::bench(&kwg(), &fixture::load(&args[3]), &args[4], &args[5], args.get(6).map_or(8, |s| s.parse().unwrap())),
        (Some("net2-grade-top8"), 6) => net2_cli::grade_top8(&kwg(), &args[3], &args[4], &args[5]),
        (Some("net2-info"), n) if n >= 3 => args[2..].iter().for_each(|p| net2_cli::info(p)),
        (Some("net2-heldout"), 5 | 6) => net2_cli::heldout(&kwg(), &args[3], &args[4], args.get(5).map(String::as_str)),
        (Some("play"), 9) => play::play(&kwg(), &args[3], &args[4], &args[5], args[6].parse().unwrap(), args[7].parse().unwrap(), &args[8]),
        _ => panic!("{usage}"),
    }
}
