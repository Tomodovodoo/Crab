//! Checkpoint commands: held-out logit parity against the trainer, and complete
//! local games where a loaded checkpoint selects every move for its seat.
use crab_core::batching::{Limits, Mode};
use crab_core::klv::Klv;
use crab_core::movegen::{Action, Kwg, PackedMove};
use crab_core::referee::{self, Referee};
use crab_core::{Rack, Seat};
use crab_inference::gpu::{Afterboard, Client, Config, Device, Engine};
use crab_inference::model::{Reference, Weights};
use crab_inference::policy::{self, Decision};
use serde_json::{Value, json};
use std::io::Write;
use std::path::Path;
use std::sync::Arc;
use std::time::{Duration, Instant};

const TOL_ABS: f32 = 1e-3;
const TOL_REL: f32 = 1e-5;
/// One decision per batch: the live path flushes each root immediately.
const LIMITS: Limits = Limits { boards: 64, rows: 32_768, action_world_pairs: 262_144 };

fn engine(weights: &Weights) -> (Arc<Device>, Client, Engine) {
    let dev = Arc::new(Device::new(0, weights));
    let mode = Mode::Live { target_boards: 1, max_wait: Duration::from_micros(500) };
    let (client, eng) = Engine::start(&dev, Config { limits: LIMITS, mode, ring: 64, slots: 2, record_batches: false, profile: false });
    (dev, client, eng)
}

fn load(path: &str) -> Weights {
    let w = Weights::load(Path::new(path)).unwrap_or_else(|e| panic!("{e}"));
    println!("loaded {path}: {} weights, fingerprint {:016x}", w.0.len(), w.fingerprint());
    w
}

fn close(a: f32, b: f32) -> bool {
    (a - b).abs() <= TOL_ABS + TOL_REL * b.abs()
}

fn hex_board(s: &str) -> [u8; 225] {
    assert_eq!(s.len(), 450, "board hex length");
    std::array::from_fn(|i| u8::from_str_radix(&s[2 * i..2 * i + 2], 16).expect("board hex"))
}

fn rack_counts(v: &Value) -> Rack {
    let a = v.as_array().expect("rack counts");
    assert_eq!(a.len(), 27);
    std::array::from_fn(|i| a[i].as_u64().unwrap() as u8)
}

fn argmax(x: &[f32]) -> usize {
    (0..x.len()).fold(0, |b, i| if x[i] > x[b] { i } else { b })
}

pub fn init(out: &str) {
    let w = Weights::fixed(7);
    std::fs::write(out, w.to_bytes()).unwrap();
    println!("wrote untrained seed-7 initialization to {out}, fingerprint {:016x}", w.fingerprint());
}

/// Regenerates every held-out decision, requires identical legal rows, and
/// compares the GPU logits with the trainer's and with the CPU reference.
pub fn heldout(kwg: &Kwg, ckpt: &str, reference: &str) {
    let weights = load(ckpt);
    let (dev, client, eng) = engine(&weights);
    println!("device {}", dev.name());
    let text = std::fs::read_to_string(reference).unwrap_or_else(|e| panic!("{reference}: {e}"));
    let (mut decisions, mut rows, mut agree, mut ties, mut chosen_n, mut top1) = (0, 0, 0, 0, 0, 0);
    let (mut gpu_trainer, mut cpu_trainer, mut nll, mut ms) = (0f32, 0f32, 0f64, Vec::new());
    for (line_no, line) in text.lines().enumerate().filter(|(_, l)| !l.trim().is_empty()) {
        let v: Value = serde_json::from_str(line).unwrap_or_else(|e| panic!("line {}: {e}", line_no + 1));
        let board = hex_board(v["board"].as_str().expect("board"));
        let rack = rack_counts(&v["rack"]);
        let bag = v["bag"].as_u64().expect("bag") as usize;
        let theirs: Vec<f32> = v["logits"].as_array().expect("logits").iter().map(|x| f32::from_bits(x.as_u64().unwrap() as u32)).collect();
        let d = policy::decide(&client, kwg, &board, &rack, bag);
        let moves = &d.legal.moves;
        let at = || format!("line {} (seed {} leg {} ply {})", line_no + 1, v["seed"], v["leg"], v["ply"]);
        assert_eq!(moves.len(), theirs.len(), "{}: legal row count differs", at());
        if let Some(scores) = v.get("scores").and_then(Value::as_array) {
            assert!(scores.iter().zip(moves).all(|(s, m)| s.as_i64() == Some(i64::from(m.score))), "{}: legal rows differ", at());
        }
        let cpu = Reference::new(&weights, &board, moves).scores(&weights, moves, &rack, 0);
        for i in 0..moves.len() {
            assert!(close(d.logits[i], theirs[i]), "{} row {i}: GPU {} vs trainer {}", at(), d.logits[i], theirs[i]);
            gpu_trainer = gpu_trainer.max((d.logits[i] - theirs[i]).abs());
            cpu_trainer = cpu_trainer.max((cpu[i].logit - theirs[i]).abs());
        }
        let t = argmax(&theirs);
        if d.chosen == t {
            agree += 1;
        } else {
            assert!(close(theirs[d.chosen], theirs[t]), "{}: GPU chose {} over trainer argmax {t}", at(), d.chosen);
            ties += 1;
        }
        if let Some(c) = v.get("chosen").and_then(Value::as_u64) {
            let c = c as usize;
            nll -= policy::log_softmax(&d.logits)[c];
            chosen_n += 1;
            top1 += usize::from(d.chosen == c);
        }
        rows += moves.len();
        decisions += 1;
        ms.push(d.gpu_ms);
    }
    drop(client);
    eng.join();
    assert!(decisions > 0, "no decisions in {reference}");
    ms.sort_by(f64::total_cmp);
    println!("{decisions} held-out decisions, {rows} legal rows regenerated identically");
    println!("GPU vs trainer logits: max |diff| {gpu_trainer:.2e} (tolerance {TOL_ABS} + {TOL_REL}*|x|); CPU reference vs trainer {cpu_trainer:.2e}");
    println!("greedy argmax: {agree} identical, {ties} within-tolerance ties");
    if chosen_n > 0 {
        println!("chosen moves: {chosen_n}, GPU log loss {:.4}, top-1 {:.1}%", nll / chosen_n as f64, 100.0 * top1 as f64 / chosen_n as f64);
    }
    println!("decision latency (generate excluded): p50 {:.2} ms, p95 {:.2} ms", ms[ms.len() / 2], ms[ms.len() * 95 / 100]);
    println!("heldout ok");
}

enum Player {
    Policy { name: String, client: Client },
    ScoreLeave(Klv),
}

impl Player {
    fn name(&self) -> &str {
        match self {
            Player::Policy { name, .. } => name,
            Player::ScoreLeave(_) => "score+leave",
        }
    }
}

fn rack_text(r: &Rack) -> String {
    (0..27).flat_map(|t| std::iter::repeat_n(if t == 26 { '?' } else { (b'A' + t as u8) as char }, usize::from(r[t]))).collect()
}

/// GCG-style move text, e.g. "8H CAT" across or "H8 C.T" down with '.' for existing tiles.
fn move_text(board: &[u8; 225], a: &Action) -> String {
    match a {
        Action::Pass => "pass".into(),
        Action::Exchange(r) => format!("exch {}", rack_text(r)),
        Action::Place(slots) => {
            let tiles: Vec<(usize, u16)> = slots.iter().take_while(|&&s| s != 0).map(|&s| (usize::from(s >> 6) - 1, s)).collect();
            let (r0, c0) = (tiles[0].0 / 15, tiles[0].0 % 15);
            let across = if tiles.len() > 1 {
                tiles.iter().all(|t| t.0 / 15 == r0)
            } else {
                (c0 > 0 && board[tiles[0].0 - 1] != 0) || (c0 < 14 && board[tiles[0].0 + 1] != 0)
            };
            let step = if across { 1 } else { 15 };
            let in_line = |q: usize, d: isize| {
                let n = q as isize + d;
                if !(0..225).contains(&n) || (across && (n as usize) / 15 != q / 15) {
                    return None;
                }
                Some(n as usize)
            };
            let mut start = tiles[0].0;
            while let Some(p) = in_line(start, -(step as isize)).filter(|&p| board[p] != 0) {
                start = p;
            }
            let mut word = String::new();
            let mut q = Some(start);
            while let Some(p) = q {
                if let Some(&(_, s)) = tiles.iter().find(|t| t.0 == p) {
                    let ch = (b'A' + (s & 31) as u8) as char;
                    word.push(if s & 32 != 0 { ch.to_ascii_lowercase() } else { ch });
                } else if board[p] != 0 {
                    word.push('.');
                } else {
                    break;
                }
                q = in_line(p, step as isize);
            }
            let (row, col) = (start / 15 + 1, (b'A' + (start % 15) as u8) as char);
            if across { format!("{row}{col} {word}") } else { format!("{col}{row} {word}") }
        }
    }
}

fn choose(player: &Player, kwg: &Kwg, board: &[u8; 225], rack: &Rack, bag: usize) -> (Arc<Afterboard>, usize, Option<f32>, f64) {
    match player {
        Player::Policy { client, .. } => {
            let Decision { legal, chosen, logits, gpu_ms, .. } = policy::decide(client, kwg, board, rack, bag);
            (legal, chosen, Some(logits[chosen]), gpu_ms)
        }
        Player::ScoreLeave(klv) => {
            let moves = crab_core::movegen::generate(kwg, board, &[*rack], bag);
            let value = |m: &PackedMove| {
                let leave: Rack = std::array::from_fn(|t| rack[t] - m.consumed[t]);
                m.score as f32 + klv.leave_value(&leave)
            };
            let best = (0..moves.len()).fold(0, |b, i| if value(&moves[i]) > value(&moves[b]) { i } else { b });
            (Arc::new(Afterboard { board: *board, moves }), best, None, 0.0)
        }
    }
}

fn game(kwg: &Kwg, players: [&Player; 2], seed: u64) -> Value {
    let mut g = Referee::new(seed);
    let mut turns = Vec::new();
    loop {
        let obs = g.observation(Seat::First);
        if obs.public.terminal {
            break;
        }
        let seat = obs.public.turn;
        let view = g.observation(if seat == 0 { Seat::First } else { Seat::Second });
        let board = referee::scalar_board(&view.public.board);
        let rack = view.own.rack;
        let bag = view.bag_size;
        let t = Instant::now();
        let (legal, i, logit, gpu_ms) = choose(players[seat], kwg, &board, &rack, bag);
        let decide_ms = t.elapsed().as_secs_f64() * 1e3;
        let m = &legal.moves[i];
        let action = referee::Action::try_from(m.action).expect("generator action converts");
        let points = g.play(action, |w| kwg.contains_word(w)).expect("referee accepts the generated move");
        assert_eq!(points, m.score, "referee and generator scores differ");
        turns.push(json!({
            "seat": seat, "rack": rack_text(&rack), "bag": bag, "legal": legal.moves.len(),
            "move": move_text(&board, &m.action), "score": points, "logit": logit,
            "decide_ms": decide_ms, "gpu_ms": gpu_ms,
        }));
    }
    let scores = g.observation(Seat::First).public.scores;
    json!({ "seed": seed, "players": [players[0].name(), players[1].name()], "scores": scores, "turns": turns })
}

/// Seat-swapped pairs on the same referee seed. `opponent` is a checkpoint path or `score+leave`.
pub fn play(kwg: &Kwg, klv: &str, ckpt: &str, opponent: &str, seed: u64, pairs: u64, out: &str) {
    let crab_w = load(ckpt);
    let (dev, client, eng) = engine(&crab_w);
    println!("device {}", dev.name());
    let crab = Player::Policy { name: format!("crab:{}", file_name(ckpt)), client };
    let mut opp_engine = None;
    let opp = if opponent == "score+leave" {
        Player::ScoreLeave(Klv::from_bytes(&std::fs::read(klv).expect("KLV2")).expect("KLV2"))
    } else {
        let (_, c, e) = engine(&load(opponent));
        opp_engine = Some(e);
        Player::Policy { name: format!("crab:{}", file_name(opponent)), client: c }
    };
    let mut file = std::fs::File::create_new(out).unwrap_or_else(|e| panic!("{out}: {e}"));
    let (mut points, mut spread, mut ms, mut turns_n) = (0.0, 0i64, Vec::new(), 0);
    for s in seed..seed + pairs {
        for leg in 0..2 {
            let seats = if leg == 0 { [&crab, &opp] } else { [&opp, &crab] };
            let rec = game(kwg, seats, s);
            let sc: Vec<i64> = rec["scores"].as_array().unwrap().iter().map(|x| x.as_i64().unwrap()).collect();
            let (me, them) = (sc[leg], sc[1 - leg]);
            points += match me.cmp(&them) {
                std::cmp::Ordering::Greater => 1.0,
                std::cmp::Ordering::Equal => 0.5,
                std::cmp::Ordering::Less => 0.0,
            };
            spread += me - them;
            for t in rec["turns"].as_array().unwrap() {
                turns_n += 1;
                if t["seat"].as_u64() == Some(leg as u64) {
                    ms.push(t["decide_ms"].as_f64().unwrap());
                }
            }
            println!("seed {s} leg {leg}: {} {} - {} {} ({} turns)", rec["players"][0], sc[0], sc[1], rec["players"][1], rec["turns"].as_array().unwrap().len());
            writeln!(file, "{rec}").unwrap();
        }
    }
    let games = 2 * pairs;
    ms.sort_by(f64::total_cmp);
    println!(
        "crab {ckpt} vs {opponent}: {points}/{games} match points, mean spread {:+.1}, {turns_n} turns refereed",
        spread as f64 / games as f64
    );
    println!("crab decision (generate + GPU + readback): p50 {:.2} ms, p95 {:.2} ms over {} decisions", ms[ms.len() / 2], ms[ms.len() * 95 / 100], ms.len());
    drop(crab);
    drop(opp);
    eng.join();
    if let Some(e) = opp_engine {
        e.join();
    }
}

fn file_name(path: &str) -> String {
    Path::new(path).file_name().map_or(path.into(), |f| f.to_string_lossy().into_owned())
}

/// Held-out ranking of the recorded arena choices on the GPU path for each
/// checkpoint, beside the KLV2 score+leave control, on one labeled split.
pub fn evaluate(kwg: &Kwg, klv: &str, labels: &str, corpus: &str, split: &str, ckpts: &[String]) {
    let klv = Klv::from_bytes(&std::fs::read(klv).expect("KLV2")).expect("KLV2");
    let models: Vec<(String, Arc<Device>, Client, Engine)> = ckpts
        .iter()
        .map(|c| {
            let (d, cl, e) = engine(&load(c));
            (file_name(c), d, cl, e)
        })
        .collect();
    let text = std::fs::read_to_string(labels).unwrap_or_else(|e| panic!("{labels}: {e}"));
    // Per model: (log loss sum, top-1, rank sum); control: (top-1, rank sum).
    let mut stats = vec![(0f64, 0usize, 0usize); models.len()];
    let (mut control, mut n, mut rows) = ((0usize, 0usize), 0usize, 0usize);
    let rank = |values: &[f32], c: usize| 1 + values.iter().filter(|&&x| x > values[c]).count();
    for line in text.lines().filter(|l| !l.trim().is_empty()) {
        let v: Value = serde_json::from_str(line).unwrap();
        if v["split"].as_str() != Some(split) {
            continue;
        }
        let root = crab_inference::fixture::load(&format!("{corpus}/{}", v["file"].as_str().unwrap()));
        let rack = root.racks[0];
        let moves = crab_core::movegen::generate(kwg, &root.board, &[rack], root.bag);
        assert_eq!(moves.len() as u64, v["legal_count"].as_u64().unwrap(), "{}: legal count", v["file"]);
        let c = v["chosen_index"].as_u64().unwrap() as usize;
        let legal = Arc::new(Afterboard { board: root.board, moves });
        for (m, s) in models.iter().zip(&mut stats) {
            let d = policy::score(&m.2, legal.clone(), &rack);
            s.0 -= policy::log_softmax(&d.logits)[c];
            s.1 += usize::from(d.chosen == c);
            s.2 += rank(&d.logits, c);
        }
        let sl: Vec<f32> = legal
            .moves
            .iter()
            .map(|m| m.score as f32 + klv.leave_value(&std::array::from_fn(|t| rack[t] - m.consumed[t])))
            .collect();
        control.0 += usize::from(argmax(&sl) == c);
        control.1 += rank(&sl, c);
        rows += legal.moves.len();
        n += 1;
    }
    assert!(n > 0, "no {split} decisions");
    println!("{split}: {n} recorded arena decisions, {rows} legal rows regenerated with matching counts");
    for ((name, ..), s) in models.iter().zip(&stats) {
        println!(
            "  {name:<28} log loss {:.4}  top-1 {:5.1}%  mean rank {:.1}",
            s.0 / n as f64,
            100.0 * s.1 as f64 / n as f64,
            s.2 as f64 / n as f64
        );
    }
    println!("  {:<28} log loss    n/a  top-1 {:5.1}%  mean rank {:.1}", "score+leave (KLV2)", 100.0 * control.0 as f64 / n as f64, control.1 as f64 / n as f64);
    for (_, _, client, eng) in models {
        drop(client);
        eng.join();
    }
}
