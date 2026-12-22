//! CRABNET2 commands: initialization, GPU-vs-CPU parity of every head,
//! observer visibility on a recorded decision, and throughput.
use crab_core::batching::{Limits, Mode, shard_ranges};
use crab_core::movegen::{self, Kwg};
use crab_core::referee::{Board, Public, Tile};
use crab_core::{Player, Rack, Seat, World};
use crab_inference::fixture::{self, Rng};
use crab_inference::gpu::{Afterboard, Client, Config, Device, Engine, Reply, Stats, Submit};
use crab_inference::model::{SQUARES, Weights};
use crab_inference::net2::{self, Net, Private, Reference};
use std::path::Path;
use std::sync::Arc;
use std::time::Instant;

const TOL_ABS: f32 = 1e-3;
const TOL_REL: f32 = 1e-4;
const PRODUCTION: Limits = Limits { boards: 64, rows: 32_768, action_world_pairs: 262_144 };

fn close(a: f32, b: f32) -> bool {
    (a - b).abs() <= TOL_ABS + TOL_REL * b.abs()
}

/// CPU only: the checkpoint's layout, whether it has a trained match-point
/// head, that re-serialising it reproduces the file byte for byte, and that
/// the kernels compile for its layout.
pub fn info(path: &str) {
    let bytes = std::fs::read(path).unwrap_or_else(|e| panic!("{path}: {e}"));
    let net = Net::from_bytes(&bytes).unwrap_or_else(|e| panic!("{path}: {e}"));
    let l = &net.layout;
    let stored = (bytes.len() - 28) / 4;
    assert!(net.to_bytes() == bytes, "{path}: re-serialised bytes differ from the file");
    crab_inference::gpu::check_kernels(l).unwrap_or_else(|e| panic!("NVRTC: {e}"));
    println!(
        "{path}: CRABNET2 layers {} bins {}, {stored} weights stored of {}, match-point head {}; fingerprint {:016x}; round trip byte-identical; CRABPOL1 and CRABNET2 kernels compile (NVRTC, no device)",
        l.layers,
        l.bins,
        l.len,
        if net.has_match() { "trained" } else { "absent (zero)" },
        net.fingerprint()
    );
}

fn load(path: &str) -> Net {
    let n = Net::load(Path::new(path)).unwrap_or_else(|e| panic!("{e}"));
    println!(
        "loaded {path}: CRABNET2 layers {} bins {} ({} weights), fingerprint {:016x}",
        n.layout.layers,
        n.layout.bins,
        n.layout.len,
        n.fingerprint()
    );
    n
}

pub fn init(out: &str, layers: usize, bins: usize) {
    let n = Net::init(layers, bins, 7);
    std::fs::write(out, n.to_bytes()).unwrap();
    println!("wrote untrained CRABNET2 (layers {layers}, bins {bins}, {} weights) to {out}", n.layout.len);
}

fn engine(dev: &Arc<Device>, limits: Limits, mode: Mode, slots: usize) -> (Client, Engine) {
    Engine::start(dev, Config { limits, mode, ring: 256, slots, record_batches: true, profile: true })
}

/// Reply worlds of the fixture: the opponent observes each afterboard with its own
/// sampled rack, the root mover's refilled rack size, and the scores after the candidate.
struct Case {
    boards: Vec<Arc<Afterboard>>,
    racks: Arc<Vec<Rack>>,
    private: Vec<Arc<Vec<Private>>>,
}

fn case(kwg: &Kwg, root: &fixture::Root, seed: u64) -> Case {
    let rack = root.racks[0];
    let pool = fixture::unseen(&root.board, &rack);
    let racks = Arc::new(fixture::sample_racks(&pool, 64, &mut Rng::new(seed)));
    let candidates = fixture::candidates(kwg, root, &rack, 24);
    let scores = [root.scores[0], root.scores[1]];
    let (boards, private) = std::thread::scope(|s| {
        let hs: Vec<_> = candidates
            .iter()
            .map(|c| {
                let racks = racks.clone();
                s.spawn(move || {
                    let b = Arc::new(Afterboard { board: c.board, moves: movegen::generate(kwg, &c.board, &racks, c.bag) });
                    let x: Vec<Private> = racks
                        .iter()
                        .map(|r| {
                            let unseen = counts(&fixture::unseen(&c.board, r));
                            net2::private_features(r, &unseen, c.bag, 7, [scores[1], scores[0] + c.score], 0, true)
                        })
                        .collect();
                    (b, Arc::new(x))
                })
            })
            .collect();
        hs.into_iter().map(|h| h.join().unwrap()).unzip()
    });
    Case { boards, racks, private }
}

fn score_all(client: &Client, c: &Case, opts: Submit) -> Vec<Reply> {
    let pending: Vec<_> = c
        .boards
        .iter()
        .zip(&c.private)
        .map(|(b, x)| client.submit_observed(b, &c.racks, x, opts).unwrap())
        .collect();
    pending.into_iter().map(|p| p.wait()).collect()
}

pub fn verify(kwg: &Kwg, root: &fixture::Root, net_path: &str, labels: &str, corpus: &str) {
    let mut net = load(net_path);
    if !net.has_match() {
        // Kernel parity only: deterministic values stand in for the untrained
        // match-point block so its readback is exercised. Not a model.
        let mut rng = Rng::new(0x6d61_7463);
        let l = net.layout;
        for x in &mut net.w[l.match_g..l.klv_beta] {
            *x = ((rng.next() >> 40) as f32 / (1u64 << 24) as f32 - 0.5) * 0.25;
        }
        println!("match-point head absent: parity uses deterministic stand-in values for that block only");
    }
    let dev = Arc::new(Device::new_net2(0, &net));
    println!("device {}; tolerance {TOL_ABS} + {TOL_REL}*|ref|", dev.name());
    let c = case(kwg, root, 1);
    let rows: usize = c.boards.iter().map(|b| b.moves.len()).sum();
    println!("fixture {}: {} afterboards x {} opponent worlds, {rows} unique rows", root.game_id, c.boards.len(), c.racks.len());

    let (client, eng) = engine(&dev, PRODUCTION, Mode::SelfPlay, 2);
    let prod = score_all(&client, &c, Submit { heads: true, trace: Some(0), ..Submit::default() });
    drop(client);
    eng.join();
    let (mut max_logit, mut max_head, mut max_match, mut ties) = (0f32, 0f32, 0f32, 0);
    std::thread::scope(|s| {
        let results: Vec<_> = c
            .boards
            .iter()
            .zip(&c.private)
            .zip(&prod)
            .map(|((b, x), reply)| {
                let (net, racks) = (&net, &c.racks);
                s.spawn(move || {
                    let r = Reference::new(net, &b.board, &b.moves);
                    let (mut ml, mut mh, mut mm, mut t) = (0f32, 0f32, 0f32, 0);
                    for w in 0..racks.len() {
                        let cpu = r.logits(&b.moves, &racks[w], &x[w], w);
                        let best = cpu.iter().copied().reduce(|a, b| if b.1 > a.1 { b } else { a }).unwrap();
                        let g = reply.best[w].unwrap();
                        let at = cpu.iter().find(|e| e.0 == g.action).expect("GPU chose an ineligible action");
                        assert!(close(g.logit, at.1), "world {w}: GPU logit {} vs CPU {}", g.logit, at.1);
                        ml = ml.max((g.logit - at.1).abs());
                        if g.action != best.0 {
                            assert!(close(at.1, best.1), "world {w}: GPU chose {} ({}) over {} ({})", g.action, at.1, best.0, best.1);
                            t += 1;
                        }
                        if w == 0 {
                            let rows = r.rows(&b.moves, &racks[w], &x[w], w);
                            assert_eq!(reply.trace.len(), rows.len());
                            for (tr, e) in reply.trace.iter().zip(&rows) {
                                assert!(tr.action == e.0 && close(tr.logit, e.1), "trace action {}", e.0);
                                assert!(close(tr.matched, e.2), "trace action {}: GPU match logit {} vs CPU {}", e.0, tr.matched, e.2);
                                ml = ml.max((tr.logit - e.1).abs());
                                mm = mm.max((tr.matched - e.2).abs());
                            }
                        }
                        let ch = r.heads(&x[w]);
                        let gh = &reply.heads[w];
                        for (a, b) in gh.wdl.iter().chain(&gh.spread).chain(&gh.heat).zip(ch.wdl.iter().chain(&ch.spread).chain(&ch.heat)) {
                            assert!(close(*a, *b), "world {w}: head {a} vs {b}");
                            mh = mh.max((a - b).abs());
                        }
                    }
                    (ml, mh, mm, t)
                })
            })
            .collect();
        for h in results {
            let (ml, mh, mm, t) = h.join().unwrap();
            max_logit = max_logit.max(ml);
            max_match = max_match.max(mm);
            max_head = max_head.max(mh);
            ties += t;
        }
    });
    let width = net.layout.head_width();
    println!(
        "  GPU vs CPU: argmax over {} worlds ({ties} within-tolerance ties), world-0 trace; max |logit diff| {max_logit:.2e}, max |match logit diff| {max_match:.2e}; {} head values per world, max |diff| {max_head:.2e}",
        c.boards.len() * c.racks.len(),
        width
    );

    let small = Limits { boards: 64, rows: 512, action_world_pairs: 2048 };
    let (client, eng) = engine(&dev, small, Mode::SelfPlay, 2);
    let sharded = score_all(&client, &c, Submit { heads: true, ..Submit::default() });
    drop(client);
    let stats = eng.join();
    let shards = c.boards.iter().map(|b| shard_ranges(&b.moves.iter().map(|m| m.worlds).collect::<Vec<_>>(), small).len()).max().unwrap();
    for (x, y) in sharded.iter().zip(&prod) {
        assert_eq!(x.best, y.best);
        assert_eq!(x.heads, y.heads);
    }
    println!("  forced shards (up to {shards} per board, {} batches): winners and heads bitwise equal to production", stats.totals.batches);

    visibility(kwg, &dev, labels, corpus);
    println!("net2 verify ok");
}

fn counts(tiles: &[u8]) -> Rack {
    let mut r = [0; 27];
    for &t in tiles {
        r[usize::from(t)] += 1;
    }
    r
}

fn board_from_scalar(b: &[u8; 225]) -> Board {
    b.map(|x| (x != 0).then(|| Tile { letter: (x & 127) - 1, blank: x & 128 != 0 }))
}

/// Takes the first validation decision of the recorded arena corpus. Two hidden
/// deals consistent with the actor's view (different opponent racks and bag
/// order) must give the actor bitwise identical features, policy logits and
/// heads, alone or packed with 63 other worlds, while the opponent's view differs.
fn visibility(kwg: &Kwg, dev: &Arc<Device>, labels: &str, corpus: &str) {
    let text = std::fs::read_to_string(labels).unwrap_or_else(|e| panic!("{labels}: {e}"));
    let label: serde_json::Value = text
        .lines()
        .map(|l| serde_json::from_str::<serde_json::Value>(l).unwrap())
        .find(|v| v["split"] == "validation" && v["ply"].as_u64() > Some(8))
        .expect("a validation decision");
    let root = fixture::load(&format!("{corpus}/{}", label["file"].as_str().unwrap()));
    let rack = root.racks[0];
    let unseen = fixture::unseen(&root.board, &rack);
    let actor = Seat::Second as usize;
    let deal = |seed: u64| {
        let mut pool = unseen.clone();
        let mut rng = Rng::new(seed);
        for i in (1..pool.len()).rev() {
            pool.swap(i, rng.below(i + 1));
        }
        let n = 7.min(pool.len().saturating_sub(root.bag));
        let mut opponent = [0u8; 27];
        for &t in &pool[..n] {
            opponent[usize::from(t)] += 1;
        }
        let history: Vec<crab_core::referee::Draw> = vec![];
        let mut players = [Player { rack, private_history: history.clone() }, Player { rack: opponent, private_history: history }];
        players.swap(0, 1); // the actor sits second
        let mut scores = [0; 2];
        scores[actor] = root.scores[0];
        scores[1 - actor] = root.scores[1];
        World {
            public: Public {
                board: board_from_scalar(&root.board),
                scores,
                turn: actor,
                scoreless: root.scoreless,
                terminal: false,
                history: vec![],
            },
            players,
            bag: pool[n..].to_vec(),
        }
    };
    let (a, b) = (deal(11), deal(12));
    assert_ne!(a.players[1 - actor].rack, b.players[1 - actor].rack, "deals must differ in hidden tiles");
    let (board, xa) = net2::observe(&a.observation(Seat::Second), Seat::Second);
    let (board_b, xb) = net2::observe(&b.observation(Seat::Second), Seat::Second);
    assert!(board == board_b && xa.iter().zip(&xb).all(|(p, q)| p.to_bits() == q.to_bits()), "actor features depend on hidden tiles");
    let opp_a = net2::observe(&a.observation(Seat::First), Seat::First).1;
    let opp_b = net2::observe(&b.observation(Seat::First), Seat::First).1;
    assert_ne!(opp_a, opp_b, "the opponent observes its own redeal");

    let legal = Arc::new(Afterboard { board, moves: movegen::generate(kwg, &board, &[rack], root.bag) });
    assert_eq!(legal.moves.len() as u64, label["legal_count"].as_u64().unwrap());
    let (client, eng) = engine(dev, PRODUCTION, Mode::SelfPlay, 2);
    let run = |x: Private| client.submit_observed(&legal, &Arc::new(vec![rack]), &Arc::new(vec![x]), Submit { heads: true, trace: Some(0), ..Submit::default() }).unwrap().wait();
    let (ra, rb) = (run(xa), run(xb));
    // Pack the actor as world 0 among 63 other observers with their own racks.
    let pool = unseen.clone();
    let others = fixture::sample_racks(&pool, 63, &mut Rng::new(99));
    let mut racks = vec![rack];
    racks.extend(others);
    let private: Vec<Private> = racks
        .iter()
        .enumerate()
        .map(|(i, r)| if i == 0 { xa } else { net2::private_features(r, &counts(&fixture::unseen(&board, r)), root.bag, 7, [root.scores[1], root.scores[0]], root.scoreless, true) })
        .collect();
    let packed = Arc::new(Afterboard { board, moves: movegen::generate(kwg, &board, &racks, root.bag) });
    let rp = client.submit_observed(&packed, &Arc::new(racks), &Arc::new(private), Submit { heads: true, trace: Some(0), ..Submit::default() }).unwrap().wait();
    drop(client);
    eng.join();
    let bits = |r: &Reply, moves: &[movegen::PackedMove]| {
        let mut v: Vec<_> = r.trace.iter().map(|t| (moves[t.action as usize].action, t.logit.to_bits())).collect();
        v.sort_unstable();
        v
    };
    let (ka, kb, kp) = (bits(&ra, &legal.moves), bits(&rb, &legal.moves), bits(&rp, &packed.moves));
    assert!(ka == kb && ka == kp, "actor policy logits depend on hidden tiles or batch membership");
    assert!(ra.heads[0] == rb.heads[0] && ra.heads[0] == rp.heads[0], "actor heads depend on hidden tiles or batch membership");
    println!(
        "  visibility on {} ply {} ({} legal moves): two hidden deals and a 64-world packing give identical actor features, all {} policy logits and {} head values bitwise; the opponent's own view differs",
        label["file"].as_str().unwrap(),
        label["ply"],
        legal.moves.len(),
        ka.len(),
        3 + ra.heads[0].spread.len() + SQUARES
    );
}

fn report(name: &str, roots: usize, wall: f64, stats: &Stats) {
    let t = &stats.totals;
    let s = t.gpu_stages;
    let n = t.batches as f32;
    println!(
        "  {name:<24} {:>7.1} roots/s {:>8.0} boards/s | per batch ms: trunk {:.3} query {:.3} score {:.3} heads {:.3} h2d {:.3} d2h {:.3} | {:.1} MiB device + {:.1} MiB pinned",
        roots as f64 / wall,
        (roots * 24) as f64 / wall,
        s.trunk / n,
        s.rack_query / n,
        s.score / n,
        s.heads / n,
        s.h2d / n,
        s.d2h / n,
        stats.device_bytes as f64 / 1048576.0,
        stats.pinned_bytes as f64 / 1048576.0
    );
}

/// Scoring-only replay of pre-generated fixture roots (24 afterboards x 64 worlds each).
pub fn bench(kwg: &Kwg, root: &fixture::Root, net_path: &str, v1_path: &str, roots: usize) {
    let net = load(net_path);
    let v1 = Weights::load(Path::new(v1_path)).unwrap_or_else(|e| panic!("{e}"));
    let cases: Vec<Case> = (0..roots as u64).map(|i| case(kwg, root, 100 + i)).collect();
    let rows: usize = cases.iter().flat_map(|c| &c.boards).map(|b| b.moves.len()).sum();
    println!("{roots} roots, {} afterboards, mean {:.0} unique rows per afterboard", roots * 24, rows as f64 / (roots * 24) as f64);
    let d2 = Arc::new(Device::new_net2(0, &net));
    let d1 = Arc::new(Device::new(0, &v1));
    for (name, dev, heads) in [("CRABPOL1", &d1, false), ("CRABNET2 policy", &d2, false), ("CRABNET2 policy+heads", &d2, true)] {
        let v2 = !std::ptr::eq(dev.as_ref(), d1.as_ref());
        for warm in [true, false] {
            let (client, eng) = engine(dev, PRODUCTION, Mode::SelfPlay, 2);
            let t = Instant::now();
            let use_cases = if warm { &cases[..1] } else { &cases[..] };
            let pending: Vec<_> = use_cases
                .iter()
                .flat_map(|c| {
                    let client = &client;
                    c.boards.iter().zip(&c.private).map(move |(b, x)| {
                        if v2 {
                            client.submit_observed(b, &c.racks, x, Submit { heads, ..Submit::default() }).unwrap()
                        } else {
                            client.submit(b, &c.racks, Submit::default()).unwrap()
                        }
                    })
                })
                .collect();
            for p in pending {
                p.wait();
            }
            let wall = t.elapsed().as_secs_f64();
            drop(client);
            let stats = eng.join();
            if !warm {
                report(name, use_cases.len(), wall, &stats);
            }
        }
    }
}

fn bits(v: &serde_json::Value, key: &str) -> Vec<f32> {
    v[key].as_array().unwrap_or_else(|| panic!("missing {key}")).iter().map(|x| f32::from_bits(x.as_u64().unwrap() as u32)).collect()
}

/// Trainer reference decisions: board (450 hex), rack (27 counts), bag,
/// features (64 f32 bit patterns), logits (f32 bits, generate() order) and
/// optionally wdl, spread and heat, and match (per-row match-point logits),
/// all f32 bits. Rows are regenerated here.
pub fn heldout(kwg: &Kwg, net_path: &str, reference: &str, klv_path: Option<&str>) {
    let klv = klv_path.map(|p| crab_core::klv::Klv::from_bytes(&std::fs::read(p).unwrap()).unwrap());
    let net = load(net_path);
    let dev = Arc::new(Device::new_net2(0, &net));
    let (client, eng) = engine(&dev, PRODUCTION, Mode::Live { target_boards: 1, max_wait: std::time::Duration::from_micros(500) }, 2);
    let text = std::fs::read_to_string(reference).unwrap_or_else(|e| panic!("{reference}: {e}"));
    let (mut n, mut rows, mut agree, mut max_logit, mut max_head, mut heads_n) = (0, 0, 0, 0f32, 0f32, 0);
    let (mut max_match, mut match_n) = (0f32, 0);
    for (i, line) in text.lines().enumerate().filter(|(_, l)| !l.trim().is_empty()) {
        let v: serde_json::Value = serde_json::from_str(line).unwrap();
        let hex = v["board"].as_str().unwrap();
        assert_eq!(hex.len(), 450);
        let board: [u8; 225] = std::array::from_fn(|k| u8::from_str_radix(&hex[2 * k..2 * k + 2], 16).unwrap());
        let rack: Rack = std::array::from_fn(|t| v["rack"][t].as_u64().unwrap() as u8);
        let x: Private = bits(&v, "features").try_into().expect("64 features");
        let theirs = bits(&v, "logits");
        let legal = Arc::new(Afterboard { board, moves: movegen::generate(kwg, &board, &[rack], v["bag"].as_u64().unwrap() as usize) });
        assert_eq!(legal.moves.len(), theirs.len(), "line {}: legal row count", i + 1);
        if net.has_klv() {
            let terms = crab_inference::gpu::packed_klv_terms(klv.as_ref().expect("supply KLV2 for residual parity"),
                &board, &rack, v["bag"].as_u64().unwrap() as usize, &legal.moves);
            let expected = v["klv"].as_array().expect("residual reference needs signed KLV terms");
            assert_eq!(terms.len(), expected.len());
            for (row, (term, want)) in terms.iter().zip(expected).enumerate() {
                assert_eq!(Some(i64::from(*term)), want.as_i64(), "line {} row {row}: packed KLV term", i + 1);
            }
        }
        let racks = Arc::new(vec![rack]);
        let private = Arc::new(vec![x]);
        let opts = Submit { flush: true, trace: Some(0), heads: true, ..Submit::default() };
        let r = match &klv {
            Some(k) => client.submit_observed_with_klv(&legal, &racks, &private, v["bag"].as_u64().unwrap() as usize, k, opts),
            None => client.submit_observed(&legal, &racks, &private, opts),
        }.unwrap().wait();
        if v.get("match").is_some() {
            let want = bits(&v, "match");
            assert_eq!(want.len(), theirs.len(), "line {}: match row count", i + 1);
            for (t, &y) in r.trace.iter().zip(&want) {
                assert!(close(t.matched, y), "line {} action {}: GPU match logit {} vs trainer {y}", i + 1, t.action, t.matched);
                max_match = max_match.max((t.matched - y).abs());
            }
            match_n += 1;
        }
        for (t, &y) in r.trace.iter().zip(&theirs) {
            assert!(close(t.logit, y), "line {} action {}: GPU {} vs trainer {y}", i + 1, t.action, t.logit);
            max_logit = max_logit.max((t.logit - y).abs());
        }
        let peak = (0..theirs.len()).fold(0, |b, k| if theirs[k] > theirs[b] { k } else { b });
        let g = r.best[0].unwrap().action as usize;
        assert!(g == peak || close(theirs[g], theirs[peak]), "line {}: argmax {g} vs {peak}", i + 1);
        agree += usize::from(g == peak);
        if g != peak {
            println!(
                "line {}: argmax differs; GPU picks row {g} (GPU {:.7}, trainer {:.7}), trainer picks row {peak} (GPU {:.7}, trainer {:.7}); trainer gap {:.2e}, GPU gap {:.2e}",
                i + 1,
                r.trace[g].logit,
                theirs[g],
                r.trace[peak].logit,
                theirs[peak],
                theirs[peak] - theirs[g],
                r.trace[g].logit - r.trace[peak].logit
            );
        }
        if v.get("wdl").is_some() {
            let h = &r.heads[0];
            let want: Vec<f32> = ["wdl", "spread", "heat"].iter().flat_map(|k| bits(&v, k)).collect();
            let got: Vec<f32> = h.wdl.iter().chain(&h.spread).chain(&h.heat).copied().collect();
            assert_eq!(want.len(), got.len(), "line {}: head width", i + 1);
            for (a, b) in got.iter().zip(&want) {
                assert!(close(*a, *b), "line {}: head {a} vs trainer {b}", i + 1);
                max_head = max_head.max((a - b).abs());
            }
            heads_n += 1;
        }
        rows += theirs.len();
        n += 1;
    }
    drop(client);
    eng.join();
    assert!(n > 0);
    println!("{n} decisions, {rows} legal rows regenerated; GPU vs trainer max |logit diff| {max_logit:.2e}, argmax identical on {agree}/{n}; heads checked on {heads_n}, max |diff| {max_head:.2e}; match-point logits checked on {match_n}, max |diff| {max_match:.2e}");
    println!("net2 heldout ok");
}

/// Grade both deployed GPU winner paths on the same recorded decisions.
pub fn grade_top8(kwg: &Kwg, leaves: &str, net_path: &str, list: &str) {
    let klv = crab_core::klv::Klv::from_bytes(&std::fs::read(leaves).unwrap()).unwrap();
    let dev = Arc::new(Device::new_net2(0, &load(net_path)));
    let (client, eng) = engine(&dev, PRODUCTION, Mode::Live { target_boards: 1, max_wait: std::time::Duration::ZERO }, 2);
    let (mut n, mut total_rows, mut same, mut full_teacher, mut eight_teacher, mut covered) = (0u64, 0u64, 0u64, 0u64, 0u64, 0u64);
    for file in std::fs::read_to_string(list).unwrap().lines().map(str::trim).filter(|s| !s.is_empty()) {
        for r in crab_core::warm::read_observers(Path::new(file)).unwrap().into_iter()
            .filter(|r| r.split == 1 && r.to_move && r.policy_eligible && r.fork_ply.is_none()) {
            let bag = usize::from(r.bag);
            let racks = Arc::new(vec![r.rack]);
            let x = Arc::new(vec![net2::private_features(&r.rack, &r.unseen, bag, usize::from(r.opponent_rack_size),
                r.scores.map(i32::from), r.scoreless, true)]);
            let teacher = r.chosen.expect("played decision").0;
            let best = |moves| {
                let b = Arc::new(Afterboard { board: r.board, moves });
                let scores = client.submit_observed_with_klv(&b, &racks, &x, bag, &klv,
                    Submit { flush: true, ..Default::default() }).unwrap().wait();
                b.moves[scores.best[0].unwrap().action as usize].action
            };
            let full = movegen::generate(kwg, &r.board, &racks, bag);
            total_rows += full.len() as u64;
            let short = crab_inference::policy::static_top8(kwg, &klv, &r.board, &racks, bag);
            covered += u64::from(short.iter().any(|m| m.action == teacher));
            let (a,b) = (best(full), best(short));
            same += u64::from(a == b);
            full_teacher += u64::from(a == teacher);
            eight_teacher += u64::from(b == teacher);
            n += 1;
        }
    }
    drop(client);
    eng.join();
    assert!(n > 0);
    println!("net={net_path} validation={n} legal_rows={total_rows} same={same} full_teacher={full_teacher} top8_teacher={eight_teacher} teacher_in_top8={covered}");
}
