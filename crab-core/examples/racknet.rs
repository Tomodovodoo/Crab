//! CPU RackNet fit and held-out root diagnostics. See docs/training.md.
use crab_core::{
    Rack,
    belief::{LastMove, Seen, physical_probability, racknet::*, single::minus},
    klv::Klv,
    lanes::apply_place,
    movegen::{Action, Kwg},
    player::{Rng, View},
    referee::DISTRIBUTION,
};
use rayon::prelude::*;
use serde::Deserialize;
use std::{fs, path::Path, time::Instant};

#[derive(Deserialize)]
struct Record {
    seed: u64,
    engine: String,
    test: bool,
    board: Vec<u8>,
    pool: Rack,
    slots: [u16; 7],
    exchange: u8,
    kept: Rack,
    scores: [i32; 2],
    scoreless: u8,
    /// Tiles drawn after the move, when the record knows them.
    #[serde(default)]
    drawn: Option<Rack>,
}
fn count(r: &Rack) -> usize {
    r.iter().map(|&x| x as usize).sum()
}
fn unseen(board: &[u8]) -> Rack {
    let mut pool = DISTRIBUTION;
    for &v in board.iter().filter(|&&v| v != 0) {
        pool[if v & 128 != 0 { 26 } else { v as usize - 1 }] -= 1;
    }
    pool
}
impl Record {
    fn last(&self) -> LastMove {
        let seen = if self.slots[0] != 0 {
            let action = Action::Place(self.slots);
            Seen::Place(action, action.consumed())
        } else if self.exchange != 0 {
            Seen::Exchange(self.exchange)
        } else {
            Seen::Pass
        };
        let last = LastMove::new(
            self.board[..].try_into().unwrap(),
            self.pool,
            count(&self.pool) - 7,
            seen,
        )
        .unwrap();
        assert_eq!(count(&self.kept), 7 - last.draws());
        assert!(minus(&minus(&self.pool, &last.placed()).unwrap(), &self.kept).is_some());
        last
    }
    fn view(&self) -> View {
        let last = self.last();
        let rack = minus(&unseen(&self.board), &self.pool).unwrap();
        assert_eq!(count(&rack), 7);
        let board = if self.slots[0] == 0 {
            last.board
        } else {
            apply_place(&last.board, &self.slots)
        };
        let score = points(&last);
        View {
            board,
            rack,
            unseen: minus(&self.pool, &last.placed()).unwrap(),
            opponent_rack_size: 7,
            scores: [self.scores[1], self.scores[0] + score],
            scoreless: if score == 0 { self.scoreless + 1 } else { 0 },
            last: Some(last),
        }
    }
}

#[derive(Deserialize)]
struct Entry {
    dir: String,
    seed: u64,
    source: u64,
    split: String,
    stream: String,
    origin: String,
}
#[derive(Deserialize)]
struct Turn {
    seed: u64,
    ply: usize,
    seat: usize,
    bag: usize,
    action: Option<Move>,
    explore: Option<usize>,
    explore_rank: Option<usize>,
    search_mode: String,
    #[serde(default)]
    forced: bool,
}
#[derive(Deserialize)]
struct Move {
    action: Public,
    exchanged_tiles: Option<Rack>,
    score: i32,
}
#[derive(Deserialize)]
enum Public {
    Place([u16; 7]),
    Exchange(u8),
    Pass,
}

// Replay the recorded draw stream. In particular the final move draining
// the bag need not have a searched training row, and a proof has no move.
fn game(lex: &Kwg, klv: &Klv, e: &Entry) -> Vec<Record> {
    use crab_core::{
        Seat,
        referee::{Referee, scalar_board},
    };
    let s = fs::read_to_string(Path::new(&e.dir).join("turns.jsonl")).unwrap();
    let mut game = Referee::with_opening_scores(e.seed, [0, 0]);
    let mut records = Vec::new();
    for (ply, line) in s.lines().enumerate() {
        let turn: Turn = serde_json::from_str(line).unwrap();
        let mover = if turn.seat == 0 {
            Seat::First
        } else {
            Seat::Second
        };
        let obs = game.observation(mover);
        assert_eq!(
            (turn.seed, turn.ply, turn.seat, turn.bag),
            (e.seed, ply, obs.public.turn, obs.bag_size)
        );
        if turn.bag == 0 {
            break;
        }
        let a = turn.action.expect("missing action before bag exhaustion");
        let (slots, exchange, action) = match a.action {
            Public::Place(slots) => (slots, 0, Action::Place(slots)),
            Public::Exchange(n) => {
                let tiles = a.exchanged_tiles.unwrap();
                assert_eq!(count(&tiles), n as usize);
                ([0; 7], n, Action::Exchange(tiles))
            }
            Public::Pass => ([0; 7], 0, Action::Pass),
        };
        let kept = minus(&obs.own.rack, &action.consumed()).expect("recorded play outside rack");
        let observer = if turn.seat == 0 {
            Seat::Second
        } else {
            Seat::First
        };
        let other = game.observation(observer);
        let row = Record {
            seed: e.seed,
            engine: "selfplay".into(),
            test: e.split == "holdout",
            board: scalar_board(&obs.public.board).to_vec(),
            pool: other.unseen,
            slots,
            exchange,
            kept,
            scores: [
                obs.public.scores[turn.seat],
                obs.public.scores[1 - turn.seat],
            ],
            scoreless: obs.public.scoreless,
            drawn: None,
        };
        let forced_pass = matches!(action, Action::Pass)
            && turn.bag < 7
            && crab_core::player::shortlist(lex, klv, &View::of(&obs), 2).len() == 1;
        let points = game
            .play(action.try_into().unwrap(), |word| lex.contains_word(word))
            .unwrap();
        assert_eq!(points, a.score);
        let after = game.observation(Seat::First);
        if after.bag_size == 0 || after.public.terminal {
            break;
        }
        let mut row = row;
        let again = if turn.seat == 0 { Seat::First } else { Seat::Second };
        row.drawn = Some(minus(&game.observation(again).own.rack, &kept).expect("refill keeps the kept tiles"));
        // Even a rank-zero draw from the exploration prefix is an
        // exploration decision. Replay it for state, never as supervision.
        if !turn.forced
            && !forced_pass
            && turn.explore.is_none()
            && turn.explore_rank.is_none()
            && turn.search_mode != "actor-rival"
            && turn.search_mode != "forced"
        {
            records.push(row);
        }
    }
    records
}
fn data(lex: &Kwg, klv: &Klv, opponents: &str, buffer: &str, limit: usize) -> Vec<Record> {
    data_entries(lex, klv, opponents, buffer, limit, false)
}
fn data_entries(lex: &Kwg, klv: &Klv, opponents: &str, buffer: &str, limit: usize, holdout_only: bool) -> Vec<Record> {
    let mut rows: Vec<Record> = fs::read_to_string(opponents)
        .unwrap()
        .lines()
        .map(|l| serde_json::from_str(l).unwrap())
        .collect();
    let mut seeds = std::collections::HashMap::new();
    for r in &rows {
        assert_eq!(*seeds.entry(r.seed).or_insert(r.test), r.test);
    }
    let entries: Vec<_> = fs::read_to_string(buffer)
        .unwrap()
        .lines()
        .rev()
        .map(|s| serde_json::from_str::<Entry>(s).unwrap())
        .filter(|e| {
            e.stream == "whole"
                && e.origin.starts_with('b')
                && e.source == e.seed
                && matches!(e.split.as_str(), "holdout" | "train")
                && seeds.insert(e.seed, e.split == "holdout").is_none()
        })
        .take(limit)
        .filter(|e| !holdout_only || e.split == "holdout")
        .collect();
    assert!(holdout_only || entries.len() == limit);
    eprintln!(
        "{} external turns, {} whole games, newest {} oldest {}",
        rows.len(),
        entries.len(),
        entries[0].seed,
        entries.last().unwrap().seed
    );
    for part in entries
        .par_iter()
        .map(|e| game(lex, klv, e))
        .collect::<Vec<_>>()
    {
        rows.extend(part);
    }
    rows.retain(|r| count(&r.kept) > 0);
    rows
}
/// Held-out rows only: test externals and the loop's holdout games.
fn data_test(lex: &Kwg, klv: &Klv, opponents: &str, buffer: &str, limit: usize) -> Vec<Record> {
    let mut rows = data_entries(lex, klv, opponents, buffer, limit, true);
    rows.retain(|r| r.test);
    rows
}
fn validation(r: &Record) -> bool {
    // One deterministic split per physical seed, including both legs.
    Rng::new(r.seed ^ 0xb136).below(10) == 0
}
struct Example {
    f: Features,
    kept: Rack,
}
impl Example {
    fn backward(&self, w: &Weights, g: &mut Weights) -> f64 {
        let mut hidden = [[0.; HIDDEN]; 27];
        let law = self.f.forward(w, &mut hidden);
        let d = law.gradient(&self.kept);
        for t in 0..27 {
            if self.f.pool[t] == 0 {
                continue;
            }
            let mut dh = [0.; HIDDEN];
            let mut delta = 0.;
            for c in (1..=self.f.k.min(self.f.pool[t] as usize)).rev() {
                delta += d[t][c] as f32;
                let start = OUTPUT + (c - 1) * HIDDEN;
                for j in 0..HIDDEN {
                    dh[j] += delta * w[start + j];
                    g[start + j] += delta * hidden[t][j];
                }
            }
            for j in 0..HIDDEN {
                if hidden[t][j] == 0. {
                    dh[j] = 0.;
                }
                g[t * HIDDEN + j] += dh[j];
            }
            for (i, &x) in self.f.local[t].iter().enumerate() {
                if x == 0. {
                    continue;
                }
                for j in 0..HIDDEN {
                    g[(27 + i) * HIDDEN + j] += x * dh[j];
                }
            }
        }
        -law.probability(&self.kept).ln()
    }
}
fn train(lex: &Kwg, klv: &Klv, rows: &[Record], out: &str, epochs: usize) {
    let start = Instant::now();
    let (mut train, valid): (Vec<_>, Vec<_>) = rows
        .iter()
        .filter(|r| !r.test)
        .partition(|r| !validation(r));
    eprintln!(
        "train {} validation {} reserved {}",
        train.len(),
        valid.len(),
        rows.len() - train.len() - valid.len()
    );
    let pack = |r: &&Record| Example {
        f: Features::new(lex, klv, &r.last(), r.scores[0] - r.scores[1]),
        kept: r.kept,
    };
    let valid: Vec<_> = valid.par_iter().map(pack).collect();
    let mut examples = Vec::new();
    for chunk in train.chunks_mut(20000) {
        examples.extend(chunk.par_iter().map(pack).collect::<Vec<_>>());
        eprintln!(
            "features {} in {:.1}s",
            examples.len(),
            start.elapsed().as_secs_f32()
        );
    }
    let mut rng = Rng::new(113);
    let mut w = std::array::from_fn(|_| (rng.below(2000) as f32 - 1000.) * 0.0002);
    let (mut m, mut v) = ([0f32; PARAMETERS], [0f32; PARAMETERS]);
    let mut best = f64::INFINITY;
    let mut step = 0;
    for epoch in 0..epochs {
        for i in 1..examples.len() {
            examples.swap(i, rng.below(i + 1));
        }
        let mut loss = 0.;
        let lr = 0.005 * (0.1 + 0.9 * (1. - epoch as f32 / epochs as f32));
        for batch in examples.chunks(256) {
            let mut grad = [0.; PARAMETERS];
            let chunks: Vec<_> = batch
                .par_chunks(48)
                .map(|part| {
                    let mut g = [0.; PARAMETERS];
                    let l = part.iter().map(|e| e.backward(&w, &mut g)).sum::<f64>();
                    (g, l)
                })
                .collect();
            for (g, l) in chunks {
                loss += l;
                for j in 0..PARAMETERS {
                    grad[j] += g[j];
                }
            }
            step += 1;
            let rate = lr * (1. - 0.999f32.powi(step)).sqrt() / (1. - 0.9f32.powi(step));
            for j in 0..PARAMETERS {
                let g = grad[j] / batch.len() as f32;
                m[j] = 0.9 * m[j] + 0.1 * g;
                v[j] = 0.999 * v[j] + 0.001 * g * g;
                w[j] -= rate * m[j] / (v[j].sqrt() + 1e-8);
            }
        }
        let val = valid
            .par_iter()
            .map(|e| {
                -e.f.forward(&w, &mut [[0.; HIDDEN]; 27])
                    .mixed_probability(&e.kept)
                    .ln()
            })
            .sum::<f64>()
            / valid.len() as f64;
        eprintln!(
            "epoch {} train {:.6} valid {:.6} {:.1}s",
            epoch + 1,
            loss / examples.len() as f64,
            val,
            start.elapsed().as_secs_f32()
        );
        assert!(val.is_finite());
        if val < best {
            best = val;
            fs::write(out, format!("{w:?}\n")).unwrap();
        }
    }
}

// Exact KLV-tilted multiset baseline. KLV2 has no seven-tile entries,
// so on a pass this is precisely the uniform distribution.
fn klv_support(klv: &Klv, pool: &Rack, k: usize) -> Vec<(f32, u32)> {
    fn visit(
        klv: &Klv,
        pool: &Rack,
        held: &mut Rack,
        start: usize,
        left: usize,
        weight: u32,
        rows: &mut Vec<(f32, u32)>,
    ) {
        if left == 0 {
            rows.push((klv.leave_value(held), weight));
            return;
        }
        for t in start..27 {
            let mut ways = weight;
            for n in 1..=left.min(pool[t] as usize) {
                held[t] = n as u8;
                ways = ways * (1 + u32::from(pool[t]) - n as u32) / n as u32;
                visit(klv, pool, held, t + 1, left - n, ways, rows);
            }
            held[t] = 0;
        }
    }
    let mut support = Vec::new();
    if k < 7 {
        visit(klv, pool, &mut [0; 27], 0, k, 1, &mut support);
    }
    support
}

// Fit on a fixed random sample of training turns. Newton's derivative
// is E_beta[KLV] - observed KLV, with variance as second derivative.
fn fit_beta(klv: &Klv, rows: &[Record]) -> f64 {
    let mut train: Vec<_> = rows
        .iter()
        .filter(|r| !r.test && !validation(r) && count(&r.kept) < 7)
        .collect();
    let mut rng = Rng::new(0xb37a);
    for i in 1..train.len() {
        train.swap(i, rng.below(i + 1));
    }
    train.truncate(1024);
    let sample: Vec<_> = train
        .par_iter()
        .map(|r| {
            let pool = minus(&r.pool, &r.last().placed()).unwrap();
            (
                klv_support(klv, &pool, count(&r.kept)),
                f64::from(klv.leave_value(&r.kept)),
            )
        })
        .collect();
    let mut beta = 0.;
    for _ in 0..12 {
        let (g, h) = sample
            .par_iter()
            .map(|(support, truth)| {
                let (mut z, mut mean, mut square) = (0., 0., 0.);
                for &(v, n) in support {
                    let v = f64::from(v);
                    let mass = f64::from(n) * f64::exp(beta * v);
                    z += mass;
                    mean += mass * v;
                    square += mass * v * v;
                }
                (mean / z - truth, square / z - (mean / z).powi(2))
            })
            .reduce(|| (0., 0.), |(a, b), (c, d)| (a + c, b + d));
        let step = g / h;
        beta -= step;
        if step.abs() < 1e-9 {
            break;
        }
    }
    assert!(beta.is_finite());
    eprintln!("KLV beta {beta:.9} on {} training turns", sample.len());
    beta
}
fn klv_loss(klv: &Klv, r: &Record, beta: f64) -> f64 {
    let last = r.last();
    let k = count(&r.kept);
    if k == 7 {
        return -last.uniform(&r.kept).log2();
    }
    let pool = minus(&r.pool, &last.placed()).unwrap();
    let z = klv_support(klv, &pool, k)
        .iter()
        .map(|&(v, n)| f64::from(n) * (beta * f64::from(v)).exp())
        .sum::<f64>();
    let numerator = crab_core::belief::ways(&pool, &r.kept)
        * (beta * f64::from(klv.leave_value(&r.kept))).exp();
    (z / numerator).log2()
}

// The static choice model uses the live policy. Estimate the evidence with
// physical proposals, enumerating small supports exactly. Evaluate the played
// leave directly, never by hits in a finite particle cloud.
fn static_loss(lex: &Kwg, klv: &Klv, last: &LastMove, kept: &Rack, seed: u64) -> f64 {
    use crab_core::belief::{
        Predictor, Scored, Settings, proposals,
        single::{binomial, plus},
        ways,
    };
    let mut rng = Rng::new(seed);
    let predictor = Predictor::new(lex, klv, last);
    let policy = Settings::default().policy;
    let mut scored = Scored::default();
    let h = last.hypotheses(2048, &mut rng);
    let z = h
        .racks
        .iter()
        .map(|(rack, w)| {
            predictor.score(rack, &mut scored);
            w * scored.weight(&policy, rack)
        })
        .sum::<f64>()
        / (h.mass * h.racks.len() as f64);
    let ratio = if let Seen::Exchange(n) = last.seen {
        // Conditional on this leave, propose the hidden discards from its
        // complement. Undo the physical split of the seven-tile rack.
        let pool = minus(&last.unseen, kept).unwrap();
        let discards = proposals(&pool, n as usize, kept, 2048, &mut rng);
        let sum = discards
            .racks
            .iter()
            .map(|(rack, w)| {
                let gone = minus(rack, kept).unwrap();
                predictor.score(rack, &mut scored);
                let (_, equity) = scored.seen.iter().find(|(d, _)| *d == gone).unwrap();
                w * policy.probability(&scored.equities, *equity) * binomial(7, n as usize)
                    / ways(rack, &gone)
            })
            .sum::<f64>();
        sum / (discards.mass * discards.racks.len() as f64)
    } else {
        let rack = plus(&last.placed(), kept);
        predictor.score(&rack, &mut scored);
        scored.weight(&policy, &rack)
    };
    let p = last.uniform(kept) * ratio / z;
    assert!(p > 0. && p.is_finite());
    -p.log2()
}

fn held_out(rows: &[Record]) -> Vec<&Record> {
    let mut held: Vec<_> = rows.iter().filter(|r| r.test).collect();
    let mut rng = Rng::new(0x61219);
    for i in 1..held.len() {
        held.swap(i, rng.below(i + 1));
    }
    held
}

fn calibrate(lex: &Kwg, klv: &Klv, rows: &[Record], out: &str, n: usize) {
    use std::io::Write;
    let dir = Path::new(out);
    fs::create_dir_all(dir).unwrap();
    let start = Instant::now();
    let mut eligible: Vec<_> = rows.iter().filter(|r| !r.test).collect();
    let mut rng = Rng::new(0xb136);
    for i in 1..eligible.len() {
        eligible.swap(i, rng.below(i + 1));
    }
    let mut train = Vec::new();
    let mut valid = Vec::new();
    for r in eligible {
        if validation(r) {
            if valid.len() < n / 5 {
                valid.push(r);
            }
        } else if train.len() < n {
            train.push(r);
        }
    }
    let prepare = |r: &Record| Combined::new(lex, klv, &r.last(), r.scores[0] - r.scores[1]);
    let pack = |rows: Vec<&Record>| {
        let mut examples = Vec::new();
        for chunk in rows.chunks(2048) {
            examples.extend(
                chunk
                    .par_iter()
                    .map(|r| (prepare(r), r.kept))
                    .collect::<Vec<_>>(),
            );
            eprintln!(
                "softmax features {} in {:.1}s",
                examples.len(),
                start.elapsed().as_secs_f32()
            );
        }
        examples
    };
    let train = pack(train);
    let valid = pack(valid);
    let mut best = f64::INFINITY;
    let mut w = [[1., 0.]; 8];
    let mut chosen = w;
    let mut m = [[0f64; 2]; 8];
    let mut v = m;
    for epoch in 0..=50 {
        let loss = valid
            .par_iter()
            .map(|(e, kept)| -e.law(&w).mixed_probability(kept).log2())
            .sum::<f64>()
            / valid.len() as f64;
        if loss < best {
            best = loss;
            chosen = w;
            fs::write(dir.join("blend.in"), format!("{w:?}\n")).unwrap();
        }
        if epoch % 5 == 0 {
            eprintln!("epoch {epoch} validation {loss:.6} bits");
        }
        let mut gradient = [[0.; 2]; 8];
        let parts: Vec<_> = train
            .par_chunks(128)
            .map(|batch| {
                let mut g = [[0.; 2]; 8];
                for (e, kept) in batch {
                    let law = e.law(&w);
                    let d = law.gradient(kept);
                    let share = (1. - crab_core::belief::UNIFORM_SHARE) * law.probability(kept)
                        / law.mixed_probability(kept);
                    for t in 0..27 {
                        for j in 1..=7 {
                            g[e.group][0] += share * d[t][j] * e.neural[t][j];
                            g[e.group][1] += share * d[t][j] * e.choice[t][j];
                        }
                    }
                }
                g
            })
            .collect();
        for part in parts {
            for i in 0..8 {
                for j in 0..2 {
                    gradient[i][j] += part[i][j];
                }
            }
        }
        // Keep the original estimate on scarce passes. Shrink the remaining
        // coefficients toward the original model, especially in small groups.
        for i in 0..7 {
            for j in 0..2 {
                let g = gradient[i][j] + 4. * (w[i][j] - [1., 0.][j]);
                m[i][j] = 0.9 * m[i][j] + 0.1 * g;
                v[i][j] = 0.999 * v[i][j] + 0.001 * g * g;
                let rate =
                    0.035 * (1. - 0.999f64.powi(epoch + 1)).sqrt() / (1. - 0.9f64.powi(epoch + 1));
                w[i][j] -= rate * m[i][j] / (v[i][j].sqrt() + 1e-8);
            }
        }
    }
    eprintln!("selected validation {best:.6} bits {chosen:?}");
    let mut file = fs::File::create(dir.join("combined.jsonl")).unwrap();
    let held = held_out(rows);
    for (chunk, part) in held.chunks(1024).enumerate() {
        let values: Vec<_> = part
            .par_iter()
            .enumerate()
            .map(|(i, r)| {
                let id = chunk * 1024 + i;
                let start = Instant::now();
                let law = prepare(r).law(&chosen);
                let ns = start.elapsed().as_nanos();
                let loss = -law.mixed_probability(&r.kept).log2();
                assert!(loss.is_finite());
                serde_json::json!({"id":id,"seed":r.seed,"combined":loss,"ns":ns})
            })
            .collect();
        for value in values {
            writeln!(file, "{value}").unwrap();
        }
    }
    eprintln!(
        "{} held out in {:.1}s total",
        held.len(),
        start.elapsed().as_secs_f32()
    );
}

fn evaluate(lex: &Kwg, klv: &Klv, rows: &[Record], out: &str, n: usize) {
    use std::io::Write;
    let out = Path::new(out);
    fs::create_dir_all(out).unwrap();
    let held = held_out(rows);
    let mut file = fs::File::create(out.join("loss.jsonl")).unwrap();
    let beta = fit_beta(klv, rows);
    fs::write(out.join("beta.txt"), format!("{beta}\n")).unwrap();
    let prior: Vec<_> = held.par_iter().map(|r| klv_loss(klv, r, beta)).collect();
    let mut cases = fs::File::create(out.join("cases.jsonl")).unwrap();
    let mut quotas = std::collections::BTreeMap::new();
    let mut subset = Vec::new();
    for (i, &r) in held.iter().enumerate() {
        let last = r.last();
        let start = Instant::now();
        let law = Law::neural(lex, klv, &last, r.scores[0] - r.scores[1]);
        let ns = start.elapsed().as_nanos();
        let k = count(&r.kept);
        let kind = match last.seen {
            Seen::Place(..) => "place",
            Seen::Exchange(_) => "exchange",
            Seen::Pass => "pass",
        };
        let uni = -last.uniform(&r.kept).log2();
        let net = -law.mixed_probability(&r.kept).log2();
        let raw = -law.probability(&r.kept).log2();
        assert!(net.is_finite());
        let pool = minus(&last.unseen, &last.placed()).unwrap();
        let row = serde_json::json!({"id":i,"seed":r.seed,"engine":r.engine,"kind":kind,"k":k,
            "bag":count(&pool)-7,"uniform":uni,"klv":prior[i],"raw":raw,"racknet":net,"ns":ns});
        writeln!(file, "{row}").unwrap();
        let quota = quotas.entry(&r.engine).or_insert(0);
        if *quota < n {
            *quota += 1;
            subset.push((i, r));
            writeln!(
                cases,
                "{}",
                serde_json::json!({"id":i,"board":r.board,"slots":r.slots,
                "pool":pool,"points":points(&last),"kept":r.kept})
            )
            .unwrap();
        }
    }
    drop(cases);
    eprintln!("{} losses, {} comparison cases", held.len(), subset.len());
    let mut static_file = fs::File::create(out.join("static.jsonl")).unwrap();
    for group in subset.chunks(32) {
        let results: Vec<_> = group
            .par_iter()
            .map(|&(i, r)| {
                let start = Instant::now();
                let loss = static_loss(lex, klv, &r.last(), &r.kept, 0x196 + i as u64);
                serde_json::json!({"id":i,"static":loss,"ns":start.elapsed().as_nanos()})
            })
            .collect();
        for row in results {
            writeln!(static_file, "{row}").unwrap();
        }
    }
}

fn live(lex: &Kwg, klv: &Klv, rows: &[Record], out: &str, n: usize) {
    use crab_core::{
        belief::{RackBelief, RootBelief},
        player::{cutoff::search_deep_traced_with_deals, searched_settlement::Deals},
    };
    use std::io::Write;
    use std::time::Duration;
    let out = Path::new(out);
    let held = held_out(rows);
    let mut timings = fs::File::create(out.join("live.jsonl")).unwrap();
    let mut subset = Vec::new();
    for line in fs::read_to_string(out.join("cases.jsonl")).unwrap().lines() {
        let case: serde_json::Value = serde_json::from_str(line).unwrap();
        let i = case["id"].as_u64().unwrap() as usize;
        let r = held[i];
        assert_eq!(case["kept"], serde_json::json!(r.kept));
        assert_eq!(case["board"], serde_json::json!(r.board));
        let view = r.view();
        let time = |mode| {
            let start = Instant::now();
            let law = RootBelief::prepare(
                lex,
                klv,
                &view,
                mode,
                0x196 + i as u64,
                start + Duration::from_secs(600),
            )
            .unwrap();
            let ns = start.elapsed().as_nanos();
            let rack = law.sample_traced(&mut Rng::new(0x196)).rack;
            assert!(minus(&view.unseen, &rack).is_some());
            ns
        };
        let root = time(RackBelief::RackNet);
        let bayesian = time(RackBelief::Bayesian(3.));
        let snis = time(RackBelief::BayesianSnis(3.));
        let loss = -Law::predict(
            lex,
            klv,
            view.last.as_ref().unwrap(),
            r.scores[0] - r.scores[1],
        )
        .mixed_probability(&r.kept)
        .log2();
        let row =
            serde_json::json!({"id":i,"seed":r.seed,"root":root,"bayesian":bayesian,"snis":snis,"loss":loss});
        writeln!(timings, "{row}").unwrap();
        subset.push((i, r));
    }
    // Same physical root, seed, field, and fixed number of worlds for
    // every arm. A second uniform tape estimates ordinary resampling noise.
    let mut roots = fs::File::create(out.join("roots.jsonl")).unwrap();
    let workers = rayon::ThreadPoolBuilder::new()
        .num_threads(rayon::current_num_threads())
        .build()
        .unwrap();
    let mut used = std::collections::HashSet::new();
    let panel: Vec<_> = subset
        .into_iter()
        .filter(|&(_, r)| {
            r.engine != "macondo-ml" && count(&r.view().unseen) >= 15 && used.insert(r.seed)
        })
        .take(n)
        .collect();
    lex.word_map();
    for (i, r) in panel {
        let view = r.view();
        let run = |mode, seed| {
            let start = Instant::now();
            let until = start + Duration::from_secs(600);
            let deals = Deals::with_belief(lex, klv, &view, mode, seed, until);
            assert_eq!(deals.is_some(), mode != RackBelief::Uniform);
            let (choice, _) = search_deep_traced_with_deals(
                lex,
                klv,
                &view,
                seed,
                until,
                32,
                &workers,
                None,
                deals.as_ref(),
            );
            let micros = start.elapsed().as_micros();
            assert_eq!(choice.rounds, 32);
            assert!(choice.candidates.iter().all(|c| c.samples == 32));
            // Choice returns the field in posterior rank order.
            let mut field = choice
                .candidates
                .iter()
                .map(|c| (c.action, c.score))
                .collect::<Vec<_>>();
            field.sort_unstable();
            ((format!("{:?}", choice.action), micros, field.len()), field)
        };
        let seed = 0x181 + i as u64;
        let (uniform, field) = run(RackBelief::Uniform, seed);
        let (net, net_field) = run(RackBelief::RackNet, seed);
        let (fresh, fresh_field) = run(RackBelief::Uniform, seed ^ 0xe7d61);
        // Gate 1: SNIS with unit weights runs every stage and must match the
        // bare proposal exactly.
        let (unit, unit_field) = run(RackBelief::SnisUnit, seed);
        assert_eq!((&unit.0, &unit_field), (&net.0, &net_field), "snis-unit diverged from racknet");
        assert_eq!(field, net_field);
        assert_eq!(field, fresh_field);
        let row = serde_json::json!({"id":i,"seed":r.seed,"engine":r.engine,"worlds":32,
            "search_seed":seed,"uniform":uniform,"racknet":net,"fresh":fresh});
        writeln!(roots, "{row}").unwrap();
    }
}

const VOWEL: [bool; 27] = {
    let mut v = [false; 27];
    v[0] = true; v[4] = true; v[8] = true; v[14] = true; v[20] = true;
    v
};
// Exact count model with an extra energy on the number of kept vowels.
struct Aug { pool: Rack, k: usize, coeff: [[f64; 8]; 27], phi: [f64; 8], f: Vec<[[f64; 8]; 8]>, b: Vec<[[f64; 8]; 8]> }
impl Aug {
    fn new(pool: Rack, k: usize, theta: &Energies, phi: &[f64; 8]) -> Self {
        let mut coeff = [[0.; 8]; 27];
        for t in 0..27 { for j in 0..=k.min(pool[t] as usize) {
            coeff[t][j] = crab_core::belief::single::binomial(pool[t] as usize, j) * theta[t][j].exp(); } }
        let phi = std::array::from_fn(|u| phi[u].exp());
        let mut f = vec![[[0.; 8]; 8]; 28];
        f[0][0][0] = 1.;
        for t in 0..27 { for r in 0..=k { for v in 0..=r { let x = f[t][r][v]; if x == 0. { continue }
            for j in 0..=(k - r).min(pool[t] as usize) { let nv = if VOWEL[t] { v + j } else { v };
                f[t + 1][r + j][nv] += x * coeff[t][j]; } } } }
        let mut b = vec![[[0.; 8]; 8]; 28];
        for v in 0..=k { b[27][k][v] = phi[v]; }
        for t in (0..27).rev() { for r in 0..=k { for v in 0..=r {
            let mut s = 0.;
            for j in 0..=(k - r).min(pool[t] as usize) { let nv = if VOWEL[t] { v + j } else { v };
                s += coeff[t][j] * b[t + 1][r + j][nv]; }
            b[t][r][v] = s; } } }
        Self { pool, k, coeff, phi, f, b }
    }
    fn z(&self) -> f64 { self.b[0][0][0] }
    fn probability(&self, l: &Rack) -> f64 {
        if count(l) != self.k || minus(&self.pool, l).is_none() { return 0. }
        let v: usize = (0..27).filter(|&t| VOWEL[t]).map(|t| l[t] as usize).sum();
        (0..27).map(|t| self.coeff[t][l[t] as usize]).product::<f64>() * self.phi[v] / self.z()
    }
    // Expected indicators of each count and of each vowel total.
    fn expected(&self) -> (Energies, [f64; 8]) {
        let z = self.z();
        let mut e = [[0.; 8]; 27];
        for t in 0..27 { for r in 0..=self.k { for v in 0..=r { let x = self.f[t][r][v]; if x == 0. { continue }
            for j in 0..=(self.k - r).min(self.pool[t] as usize) { let nv = if VOWEL[t] { v + j } else { v };
                e[t][j] += x * self.coeff[t][j] * self.b[t + 1][r + j][nv] / z; } } } }
        let ev = std::array::from_fn(|u| if u <= self.k { self.f[27][self.k][u] * self.phi[u] / z } else { 0. });
        (e, ev)
    }
}
fn aug_fit(pool: Rack, k: usize, parts: &[(Rack, f64)], total: f64, l2: f64, kept: &Rack) -> f64 {
    let mut theta = [[0.; 8]; 27];
    let mut phi = [0.; 8];
    let mut hits = [[0.; 8]; 27];
    let mut hv = [0.; 8];
    for (l, w) in parts {
        for t in 0..27 { hits[t][l[t] as usize] += w / total; }
        let v: usize = (0..27).filter(|&t| VOWEL[t]).map(|t| l[t] as usize).sum();
        hv[v] += w / total;
    }
    let (mut m, mut vv) = ([[0f64; 8]; 27], [[0f64; 8]; 27]);
    let (mut mp, mut vp) = ([0f64; 8], [0f64; 8]);
    for it in 0..400 {
        let law = Aug::new(pool, k, &theta, &phi);
        let (e, ev) = law.expected();
        let rate = 0.1 * (1. - 0.999f64.powi(it + 1)).sqrt() / (1. - 0.9f64.powi(it + 1));
        for t in 0..27 { for j in 1..8 {
            let g = e[t][j] - hits[t][j] + l2 * theta[t][j];
            m[t][j] = 0.9 * m[t][j] + 0.1 * g; vv[t][j] = 0.999 * vv[t][j] + 0.001 * g * g;
            theta[t][j] -= rate * m[t][j] / (vv[t][j].sqrt() + 1e-9); } }
        for u in 1..=k { let g = ev[u] - hv[u] + l2 * phi[u];
            mp[u] = 0.9 * mp[u] + 0.1 * g; vp[u] = 0.999 * vp[u] + 0.001 * g * g;
            phi[u] -= rate * mp[u] / (vp[u].sqrt() + 1e-9); }
    }
    let p = Aug::new(pool, k, &theta, &phi).probability(kept);
    let u = physical_probability(&pool, kept);
    -((1. - crab_core::belief::UNIFORM_SHARE) * p + crab_core::belief::UNIFORM_SHARE * u).log2()
}

// How much of KLV2 does each exact-DP family represent? Weighted least
// squares over every leave of size k drawn from the full distribution.
fn klv_families(klv: &Klv) -> Vec<Vec<f64>> {
    let mut coefs = vec![vec![]; 7];
    for k in 2..=6 {
        let support = klv_support(klv, &DISTRIBUTION, k);
        let mut leaves = Vec::new();
        fn visit(pool: &Rack, held: &mut Rack, start: usize, left: usize, out: &mut Vec<Rack>) {
            if left == 0 { out.push(*held); return }
            for t in start..27 { for n in 1..=left.min(pool[t] as usize) { held[t] = n as u8; visit(pool, held, t + 1, left - n, out); } held[t] = 0; }
        }
        visit(&DISTRIBUTION, &mut [0; 27], 0, k, &mut leaves);
        assert_eq!(leaves.len(), support.len());
        for family in [0usize, 1, 3] {
            // features: count indicators (t, c>=1..), vowel total, then blank+S total, then pairs
            let nf = 27 * 7 + 8 + 8 + 27 * 27;
            let feat = |l: &Rack| {
                let mut x = vec![];
                for t in 0..27 { for c in 1..=7 { if l[t] as usize >= c { x.push(t * 7 + c - 1) } } }
                if family >= 1 { let v: usize = (0..27).filter(|&t| VOWEL[t]).map(|t| l[t] as usize).sum(); x.push(189 + v); }
                if family == 2 { let p = (l[26] + l[18]) as usize; x.push(197 + p); }
                if family == 3 { for t in 0..27 { if l[t] == 0 { continue } for u in t + 1..27 { if l[u] > 0 { x.push(205 + t * 27 + u) } } } }
                x
            };
            let mut a = vec![vec![0f64; nf + 1]; nf + 1];
            let mut b = vec![0f64; nf + 1];
            let mut wsum = 0.;
            for (l, &(v, w)) in leaves.iter().zip(&support) {
                let mut x = feat(l); x.push(nf);
                let w = w as f64; wsum += w;
                for &i in &x { b[i] += w * v as f64; for &j in &x { a[i][j] += w; } }
            }
            for i in 0..=nf { a[i][i] += 1e-6 * wsum; }
            // Cholesky solve
            let n = nf + 1;
            let mut l = vec![vec![0f64; n]; n];
            for i in 0..n { for j in 0..=i { let mut s = a[i][j]; for q in 0..j { s -= l[i][q] * l[j][q]; }
                if i == j { l[i][i] = s.sqrt(); } else { l[i][j] = s / l[j][j]; } } }
            let mut y = vec![0f64; n];
            for i in 0..n { let mut s = b[i]; for q in 0..i { s -= l[i][q] * y[q]; } y[i] = s / l[i][i]; }
            let mut beta = vec![0f64; n];
            for i in (0..n).rev() { let mut s = y[i]; for q in i + 1..n { s -= l[q][i] * beta[q]; } beta[i] = s / l[i][i]; }
            let (mut se, mut mean, mut sq) = (0., 0., 0.);
            for (lv, &(v, w)) in leaves.iter().zip(&support) {
                let mut x = feat(lv); x.push(nf);
                let pred: f64 = x.iter().map(|&i| beta[i]).sum();
                let w = w as f64; se += w * (v as f64 - pred).powi(2); mean += w * v as f64; sq += w * (v as f64).powi(2);
            }
            let var = sq / wsum - (mean / wsum).powi(2);
            eprintln!("k {k} leaves {} family {family} KLV sd {:.3} residual sd {:.3}", leaves.len(), var.sqrt(), (se / wsum).sqrt());
            if family == 0 { coefs[k] = beta.clone(); }
        }
    }
    coefs
}
fn additive(c: &[f64], l: &Rack) -> f64 {
    let mut s = *c.last().unwrap();
    for t in 0..27 { for n in 1..=l[t] as usize { s += c[t * 7 + n - 1]; } }
    s
}
fn all_leaves(pool: &Rack, k: usize) -> Vec<Rack> {
    fn visit(pool: &Rack, held: &mut Rack, start: usize, left: usize, out: &mut Vec<Rack>) {
        if left == 0 { out.push(*held); return }
        for t in start..27 { for n in 1..=left.min(pool[t] as usize) { held[t] = n as u8; visit(pool, held, t + 1, left - n, out); } held[t] = 0; }
    }
    let mut out = vec![];
    visit(pool, &mut [0; 27], 0, k, &mut out);
    out
}
// V1 energies plus beta_k * (raw KLV, residual KLV). Exact normalizers.
fn kfit(lex: &Kwg, klv: &Klv, rows: &[Record], out: &str, n: usize) {
    use std::io::Write;
    let coefs = klv_families(klv);
    let prep = |r: &Record| {
        let last = r.last();
        let law = Law::neural(lex, klv, &last, r.scores[0] - r.scores[1]);
        let pool = minus(&last.unseen, &last.placed()).unwrap();
        let k = count(&r.kept);
        let leaves = all_leaves(&pool, k);
        let feats = |l: &Rack| { let v = klv.leave_value(l) as f64; [v, v - if k >= 2 { additive(&coefs[k], l) } else { v }] };
        let mut rows: Vec<(f64, [f64; 2])> = leaves.iter().map(|l| (law.probability(l), feats(l))).collect();
        rows.retain(|x| x.0 > 0.);
        (rows, feats(&r.kept), law.probability(&r.kept), physical_probability(&pool, &r.kept), k)
    };
    let mut train: Vec<_> = rows.iter().filter(|r| !r.test && !validation(r) && count(&r.kept) < 7).collect();
    let mut rng = Rng::new(0x4b1);
    for i in 1..train.len() { train.swap(i, rng.below(i + 1)); }
    let mut per = [0usize; 8];
    train.retain(|r| { let k = count(&r.kept); per[k] += 1; per[k] <= n });
    let data: Vec<_> = train.par_iter().map(|r| prep(r)).collect();
    eprintln!("prepared {} training rows", data.len());
    let mut betas = [[0f64; 2]; 8];
    for k in 1..7 {
        for which in 0..2 {
            let mut b = 0f64;
            for _ in 0..30 {
                let (g, h) = data.iter().filter(|d| d.4 == k).map(|d| {
                    let (mut z, mut m, mut q) = (0., 0., 0.);
                    for (p, f) in &d.0 { let w = p * (b * f[which]).exp(); z += w; m += w * f[which]; q += w * f[which] * f[which]; }
                    (m / z - d.1[which], q / z - (m / z).powi(2))
                }).fold((0., 0.), |a, x| (a.0 + x.0, a.1 + x.1));
                let step = g / h.max(1e-9); b -= step; if step.abs() < 1e-7 { break }
            }
            betas[k][which] = b;
        }
        eprintln!("k {k} beta raw {:.4} residual {:.4}", betas[k][0], betas[k][1]);
    }
    let held = held_out(rows);
    let mut f = fs::File::create(Path::new(out).join("kfit.jsonl")).unwrap();
    let sel: Vec<_> = held.iter().enumerate().take(n.max(512) * 4).collect();
    let res: Vec<_> = sel.par_iter().map(|&(i, r)| {
        let (rows, fk, pk, u, k) = prep(r);
        let mut losses = vec![-((1. - 0.05) * pk + 0.05 * u).log2()];
        for which in 0..2 {
            let b = betas[k][which];
            let z: f64 = rows.iter().map(|(p, f)| p * (b * f[which]).exp()).sum();
            let p = pk * (b * fk[which]).exp() / z;
            losses.push(-((1. - 0.05) * p + 0.05 * u).log2());
        }
        serde_json::json!({"id":i,"engine":r.engine,"k":k,"loss":losses})
    }).collect();
    for r in res { writeln!(f, "{r}").unwrap(); }
}

fn bench(lex: &Kwg, klv: &Klv, rows: &[Record], n: usize) {
    use crab_core::belief::{Predictor, Scored, single::plus};
    use crab_core::movegen::{Prepared, best};
    let held = held_out(rows);
    let mut t_prep = vec![]; let mut t_best = vec![]; let mut t_full = vec![]; let mut t_feat = vec![];
    lex.word_map();
    for r in held.iter().take(n) {
        let last = r.last();
        let pool = minus(&last.unseen, &last.placed()).unwrap();
        let k = count(&r.kept);
        let s = Instant::now(); let pre = Prepared::new(lex, &last.board); t_prep.push(s.elapsed().as_nanos() as f64);
        let s = Instant::now(); let _ = Features::new(lex, klv, &last, 0); t_feat.push(s.elapsed().as_nanos() as f64);
        let mut rng = Rng::new(5);
        let predictor = Predictor::new(lex, klv, &last);
        let mut sc = Scored::default();
        for _ in 0..16 {
            let leave = crab_core::belief::single::draw(&pool, k, &mut rng);
            let rack = plus(&last.placed(), &leave);
            let s = Instant::now(); let b = best::best(&pre, &rack, last.bag, |x| klv.leave_value(x)); t_best.push(s.elapsed().as_nanos() as f64);
            std::hint::black_box(b.equity);
            let s = Instant::now(); predictor.score(&rack, &mut sc); t_full.push(s.elapsed().as_nanos() as f64);
        }
    }
    for (name, v) in [("prepared", &mut t_prep), ("v1 features", &mut t_feat), ("best 7-tile", &mut t_best), ("full score", &mut t_full)] {
        v.sort_by(|a, b| a.partial_cmp(b).unwrap());
        eprintln!("{name}: p50 {:.1} us p90 {:.1} us p99 {:.1} us", v[v.len() / 2] / 1e3, v[v.len() * 9 / 10] / 1e3, v[v.len() * 99 / 100] / 1e3);
    }
}

fn bingo_diag(lex: &Kwg, klv: &Klv, rows: &[Record], out: &str, n: usize) {
    use crab_core::belief::{Predictor, Scored, Settings, single::plus};
    use crab_core::movegen::Prepared;
    use std::io::Write;
    let held = held_out(rows);
    let mut quotas = std::collections::BTreeMap::new();
    let mut subset = Vec::new();
    for (i, &r) in held.iter().enumerate() {
        let q = quotas.entry(&r.engine).or_insert(0);
        if *q < n { *q += 1; subset.push((i, r)); }
    }
    let res: Vec<_> = subset.par_iter().map(|&(i, r)| {
        let last = r.last();
        let pool = minus(&last.unseen, &last.placed()).unwrap();
        let pre = Prepared::new(lex, &last.board);
        let is_bingo = |rack: &Rack| {
            let mut b = false;
            for lane in 0..30 { pre.walk_lane(lane, *rack, |_, _, leave: Rack| { if count(&leave) == 0 { b = true } }); }
            b
        };
        let law = Law::neural(lex, klv, &last, r.scores[0] - r.scores[1]);
        let mut rng = Rng::new(0x196 + i as u64);
        let h = last.hypotheses(2048, &mut rng);
        let predictor = Predictor::new(lex, klv, &last);
        let policy = Settings::default().policy;
        let mut scored = Scored::default();
        let (mut u, mut ub, mut v, mut vb, mut st, mut sb) = (0., 0., 0., 0., 0., 0.);
        for (rack, prop) in &h.racks {
            let b = f64::from(is_bingo(rack));
            predictor.score(rack, &mut scored);
            let leave = minus(rack, &last.placed());
            u += prop; ub += prop * b;
            if let Some(l) = leave { if !matches!(last.seen, Seen::Exchange(_)) {
                let ratio = law.probability(&l) / physical_probability(&pool, &l).max(1e-300);
                v += prop * ratio; vb += prop * ratio * b; } }
            let w = prop * scored.weight(&policy, rack);
            st += w; sb += w * b;
        }
        let truth = is_bingo(&plus(&last.placed(), &r.kept));
        serde_json::json!({"id":i,"engine":r.engine,"k":count(&r.kept),"enumerated":h.enumerated,
            "uniform":ub/u,"v1":if v > 0. {vb/v} else {0.},"static":if st > 0. {sb/st} else {0.},"truth":truth})
    }).collect();
    let mut f = fs::File::create(Path::new(out).join("bingo.jsonl")).unwrap();
    for r in res { writeln!(f, "{r}").unwrap(); }
}

fn expected(law: &Law) -> Energies {
    let mut g = law.gradient(&[0; 27]);
    for t in 0..27 { g[t][0] += 1.; }
    g
}
// Mixture of exact count models fitted by Adam on weighted particles.
fn mixture_fit(pool: Rack, k: usize, parts: &[(Rack, f64)], total: f64, m: usize, l2: f64, kept: &Rack) -> f64 {
    let mut rng = Rng::new(7);
    let mut theta: Vec<Energies> = (0..m).map(|_| std::array::from_fn(|_| std::array::from_fn(|j|
        if j == 0 || m == 1 { 0. } else { (rng.below(2001) as f64 - 1000.) * 0.001 }))).collect();
    let mut logit = vec![0f64; m];
    let mut mt = vec![[[0f64; 8]; 27]; m];
    let mut vt = mt.clone();
    let (mut ml, mut vl) = (vec![0f64; m], vec![0f64; m]);
    let mix = |theta: &[Energies], logit: &[f64]| {
        let laws: Vec<Law> = theta.iter().map(|t| Law::new(pool, k, *t)).collect();
        let mx = logit.iter().cloned().fold(f64::MIN, f64::max);
        let z: f64 = logit.iter().map(|l| (l - mx).exp()).sum();
        let pi: Vec<f64> = logit.iter().map(|l| (l - mx).exp() / z).collect();
        (laws, pi)
    };
    for it in 0..400 {
        let (laws, pi) = mix(&theta, &logit);
        let mut resp_sum = vec![0f64; m];
        let mut hits = vec![[[0f64; 8]; 27]; m];
        for (l, w) in parts {
            let ps: Vec<f64> = (0..m).map(|c| pi[c] * laws[c].probability(l)).collect();
            let s: f64 = ps.iter().sum();
            if s <= 0. { continue; }
            for c in 0..m {
                let r = w / total * ps[c] / s;
                resp_sum[c] += r;
                for t in 0..27 { hits[c][t][l[t] as usize] += r; }
            }
        }
        let rate = 0.1 * (1. - 0.999f64.powi(it + 1)).sqrt() / (1. - 0.9f64.powi(it + 1));
        for c in 0..m {
            let e = expected(&laws[c]);
            for t in 0..27 { for j in 1..8 {
                let g = resp_sum[c] * e[t][j] - hits[c][t][j] + l2 * theta[c][t][j];
                mt[c][t][j] = 0.9 * mt[c][t][j] + 0.1 * g;
                vt[c][t][j] = 0.999 * vt[c][t][j] + 0.001 * g * g;
                theta[c][t][j] -= rate * mt[c][t][j] / (vt[c][t][j].sqrt() + 1e-9);
            }}
            let g = pi[c] - resp_sum[c];
            ml[c] = 0.9 * ml[c] + 0.1 * g;
            vl[c] = 0.999 * vl[c] + 0.001 * g * g;
            logit[c] -= rate * ml[c] / (vl[c].sqrt() + 1e-9);
        }
    }
    let (laws, pi) = mix(&theta, &logit);
    let p: f64 = (0..m).map(|c| pi[c] * laws[c].probability(kept)).sum();
    let u = physical_probability(&pool, kept);
    -((1. - crab_core::belief::UNIFORM_SHARE) * p + crab_core::belief::UNIFORM_SHARE * u).log2()
}

// Fit the per-count energy family to the static posterior on its own
// particles (weighted MLE = moment matching) and score the true keep.
fn project(lex: &Kwg, klv: &Klv, rows: &[Record], out: &str, n: usize) {
    use crab_core::belief::{Predictor, Scored, Settings};
    use std::io::Write;
    let out = Path::new(out);
    fs::create_dir_all(out).unwrap();
    let held = held_out(rows);
    let mut quotas = std::collections::BTreeMap::new();
    let mut subset = Vec::new();
    for (i, &r) in held.iter().enumerate() {
        let q = quotas.entry(&r.engine).or_insert(0);
        if *q < n { *q += 1; subset.push((i, r)); }
    }
    let results: Vec<_> = subset.par_iter().map(|&(i, r)| {
        let last = r.last();
        let pool = minus(&last.unseen, &last.placed()).unwrap();
        let k = count(&r.kept);
        let mut rng = Rng::new(0x196 + i as u64);
        let predictor = Predictor::new(lex, klv, &last);
        let policy = Settings::default().policy;
        let mut scored = Scored::default();
        let h = last.hypotheses(2048, &mut rng);
        let mut parts: Vec<(Rack, f64)> = Vec::new();
        for (rack, prop) in &h.racks {
            predictor.score(rack, &mut scored);
            for (gone, eq) in &scored.seen {
                let w = prop * scored.part(&policy, rack, gone, *eq);
                if w > 0. { parts.push((minus(rack, gone).unwrap(), w)); }
            }
        }
        let total: f64 = parts.iter().map(|p| p.1).sum();
        let mut res = vec![];
        for &mixtures in &[1usize, 4, 16] {
            res.push(mixture_fit(pool, k, &parts, total, mixtures, 0.01, &r.kept));
        }
        res.push(aug_fit(pool, k, &parts, total, 0.01, &r.kept));
        for &l2 in &[] as &[f64] {
            let mut theta = [[0.; 8]; 27];
            let (mut m, mut v) = ([[0f64; 8]; 27], [[0f64; 8]; 27]);
            for it in 0..300 {
                let law = Law::new(pool, k, theta);
                let mut g = [[0.; 8]; 27];
                for (l, w) in &parts {
                    let d = law.gradient(l);
                    for t in 0..27 { for j in 0..8 { g[t][j] += w / total * d[t][j]; } }
                }
                for t in 0..27 { for j in 1..8 {
                    let gg = g[t][j] + l2 * theta[t][j];
                    m[t][j] = 0.9 * m[t][j] + 0.1 * gg;
                    v[t][j] = 0.999 * v[t][j] + 0.001 * gg * gg;
                    let rate = 0.1 * (1. - 0.999f64.powi(it + 1)).sqrt() / (1. - 0.9f64.powi(it + 1));
                    theta[t][j] -= rate * m[t][j] / (v[t][j].sqrt() + 1e-9);
                }}
            }
            let law = Law::new(pool, k, theta);
            res.push(-law.mixed_probability(&r.kept).log2());
        }
        serde_json::json!({"id":i,"engine":r.engine,"k":k,"particles":parts.len(),
            "enumerated":h.enumerated,"proj":res,"uniform":-last.uniform(&r.kept).log2()})
    }).collect();
    let mut f = fs::File::create(out.join("project.jsonl")).unwrap();
    for r in results { writeln!(f, "{r}").unwrap(); }
}

// RackNet V2 training and evaluation: the autoregressive multiset head.
use crab_core::belief::multiset::{self as ms, at as mat};

const ENGINES: [&str; 4] = ["selfplay", "macondo", "magpie", "macondo-ml"];
fn engine_id(e: &str) -> u8 {
    ENGINES.iter().position(|&x| x == e).unwrap_or_else(|| panic!("unknown engine {e}")) as u8
}
/// Split: 0 train, 1 validation, 2 test.
fn split(r: &Record) -> u8 {
    if r.test { 2 } else if validation(r) { 1 } else { 0 }
}
fn bf16(x: f32) -> u16 {
    let b = x.to_bits();
    ((b + 0x7fff + ((b >> 16) & 1)) >> 16) as u16
}
fn from_bf16(h: u16) -> f32 {
    f32::from_bits(u32::from(h) << 16)
}

/// One stored row: the encoder input and the keep, without the board.
struct Row {
    engine: u8,
    split: u8,
    k: u8,
    seed: u64,
    pool: Rack,
    kept: Rack,
    /// Zero when the refill is unknown (external turns).
    drawn: Rack,
    x: [u16; ms::CTX],
}
impl Row {
    fn x(&self) -> [f32; ms::CTX] {
        std::array::from_fn(|i| from_bf16(self.x[i]))
    }
}
const ROW_BYTES: usize = 4 + 8 + 27 + 27 + 27 + 2 * ms::CTX;
fn write_row(out: &mut Vec<u8>, r: &Row) {
    out.extend_from_slice(&[r.engine, r.split, r.k, 0]);
    out.extend_from_slice(&r.seed.to_le_bytes());
    out.extend_from_slice(&r.pool);
    out.extend_from_slice(&r.kept);
    out.extend_from_slice(&r.drawn);
    for &v in &r.x {
        out.extend_from_slice(&v.to_le_bytes());
    }
}
fn read_rows(bytes: &[u8], keep: impl Fn(u8) -> bool) -> Vec<Row> {
    assert_eq!(bytes.len() % ROW_BYTES, 0);
    bytes.chunks_exact(ROW_BYTES).filter(|b| keep(b[1])).map(|b| Row {
        engine: b[0],
        split: b[1],
        k: b[2],
        seed: u64::from_le_bytes(b[4..12].try_into().unwrap()),
        pool: b[12..39].try_into().unwrap(),
        kept: b[39..66].try_into().unwrap(),
        drawn: b[66..93].try_into().unwrap(),
        x: std::array::from_fn(|i| u16::from_le_bytes([b[93 + 2 * i], b[94 + 2 * i]])),
    }).collect()
}
fn featurize(lex: &Kwg, klv: &Klv, r: &Record) -> Row {
    let (x, pool, k) = ms::context(lex, klv, &r.last(), r.scores[0] - r.scores[1]);
    assert_eq!(k, count(&r.kept));
    Row { engine: engine_id(&r.engine), split: split(r), k: k as u8, seed: r.seed, pool, kept: r.kept, drawn: r.drawn.unwrap_or([0; 27]), x: x.map(bf16) }
}

/// Every whole self-play game in the buffer plus the external turns,
/// featurized in chunks and written as shards. Empty keeps are dropped.
fn export(lex: &Kwg, klv: &Klv, opponents: &str, buffer: &str, limit: usize, out: &str) {
    use std::io::Write;
    let dir = Path::new(out);
    fs::create_dir_all(dir).unwrap();
    let start = Instant::now();
    let externals: Vec<Record> = fs::read_to_string(opponents).unwrap().lines().map(|l| serde_json::from_str(l).unwrap()).collect();
    let mut seeds = std::collections::HashMap::new();
    for r in &externals {
        assert_eq!(*seeds.entry(r.seed).or_insert(r.test), r.test);
    }
    let entries: Vec<_> = fs::read_to_string(buffer).unwrap().lines().rev()
        .map(|s| serde_json::from_str::<Entry>(s).unwrap())
        .filter(|e| e.stream == "whole" && e.origin.starts_with('b') && e.source == e.seed
            && matches!(e.split.as_str(), "holdout" | "train") && seeds.insert(e.seed, e.split == "holdout").is_none())
        .take(limit).collect();
    eprintln!("{} external turns, {} whole games", externals.len(), entries.len());
    let mut counts = [[0usize; 3]; 4];
    let mut write = |rows: Vec<Row>, shard: usize| {
        let mut buf = Vec::with_capacity(rows.len() * ROW_BYTES);
        for r in &rows {
            counts[r.engine as usize][r.split as usize] += 1;
            write_row(&mut buf, r);
        }
        fs::File::create(dir.join(format!("shard-{shard:04}.bin"))).unwrap().write_all(&buf).unwrap();
        eprintln!("shard {shard} {counts:?} {:.0}s", start.elapsed().as_secs_f32());
    };
    let ext: Vec<&Record> = externals.iter().filter(|r| count(&r.kept) > 0).collect();
    write(ext.par_iter().map(|r| featurize(lex, klv, r)).collect(), 0);
    for (shard, chunk) in entries.chunks(8000).enumerate() {
        let rows: Vec<Row> = chunk.par_iter()
            .flat_map_iter(|e| game(lex, klv, e).into_iter().filter(|r| count(&r.kept) > 0).map(|r| featurize(lex, klv, &r)).collect::<Vec<_>>())
            .collect();
        write(rows, shard + 1);
    }
}

fn shards(dir: &str) -> Vec<std::path::PathBuf> {
    let mut v: Vec<_> = fs::read_dir(dir).unwrap().map(|e| e.unwrap().path())
        .filter(|p| p.extension().is_some_and(|x| x == "bin")).collect();
    v.sort();
    v
}
/// External rows count more so each family is visible next to millions
/// of self-play rows. Set once from the command line.
static EXTERNAL_WEIGHT: std::sync::OnceLock<f32> = std::sync::OnceLock::new();
fn row_weight(r: &Row) -> f32 {
    if r.engine == 0 { 1. } else { *EXTERNAL_WEIGHT.get().unwrap_or(&16.) }
}

fn sigmoid(x: f32) -> f32 { 1. / (1. + (-x).exp()) }
fn dsilu(x: f32) -> f32 { let s = sigmoid(x); s * (1. + x * (1. - s)) }
/// Gradient of a normalization without affine part.
fn layer_norm_back(dy: &[f32], y: &[f32], inv: f32, dx: &mut [f32]) {
    let n = dy.len() as f32;
    let m = dy.iter().sum::<f32>() / n;
    let my = dy.iter().zip(y).map(|(a, b)| a * b).sum::<f32>() / n;
    for i in 0..dy.len() {
        dx[i] = inv * (dy[i] - m - y[i] * my);
    }
}
/// g[i][j] += x[i] * d[j] over rows of width d.len().
fn outer(g: &mut [f32], x: &[f32], d: &[f32]) {
    let out = d.len();
    for (i, &v) in x.iter().enumerate() {
        if v != 0. {
            for (g, d) in g[i * out..(i + 1) * out].iter_mut().zip(d) {
                *g += v * d;
            }
        }
    }
}
/// dx[i] += sum_j W[i][j] d[j].
fn back(dx: &mut [f32], w: &[f32], d: &[f32]) {
    let out = d.len();
    for (i, dx) in dx.iter_mut().enumerate() {
        *dx += w[i * out..(i + 1) * out].iter().zip(d).map(|(a, b)| a * b).sum::<f32>();
    }
}

/// Exact NLL in nats of the true keep after the pinned tiles, and its
/// gradient scaled by `scale` when `g` is given.
fn nll(klv: &Klv, r: &Row, pins: &Rack, avoid: &Rack, w: &[f32], g: Option<&mut [f32]>, scale: f32) -> f64 {
    let x = r.x();
    let e = ms::encode(&x, w);
    let base = ms::decoder_base(&e.ctx, w);
    let gate = ms::softplus(e.zg);
    let rest = minus(&r.kept, pins).unwrap();
    let mut pool = minus(&minus(&r.pool, pins).unwrap(), avoid).unwrap();
    let k = count(&rest);
    let counts = ms::Counts::new(&pool);
    let mut sequence = Vec::new();
    for q in 0..27 {
        for _ in 0..rest[ms::ORDER[q]] {
            sequence.push(q);
        }
    }
    let mut acc = *pins;
    let mut last: Option<(usize, usize)> = None;
    let mut loss = 0.;
    let mut dbase = [0f32; ms::D];
    let mut dgate = 0f32;
    let mut g = g;
    for (step, &target) in sequence.iter().enumerate() {
        let rr = k - step;
        let wu = counts.weights(last, rr);
        let (s, dk) = ms::state(klv, &acc, &pool, rr, last);
        let (pre, raw) = ms::decode(&base, &s, w);
        let mut logits = [f64::NEG_INFINITY; 27];
        let mut peak = f64::NEG_INFINITY;
        for q in 0..27 {
            if wu[q] > 0. {
                let t = ms::ORDER[q];
                logits[q] = wu[q].ln() + f64::from(raw[t] + gate * dk[t]);
                peak = peak.max(logits[q]);
            }
        }
        let mass: f64 = logits.iter().map(|&l| (l - peak).exp()).sum();
        loss -= logits[target] - peak - mass.ln();
        if let Some(g) = g.as_deref_mut() {
            let mut draw = [0f32; 27];
            for q in 0..27 {
                if logits[q] > f64::NEG_INFINITY {
                    let p = ((logits[q] - peak).exp() / mass) as f32;
                    let d = (p - f32::from(u8::from(q == target))) * scale;
                    let t = ms::ORDER[q];
                    draw[t] = d;
                    dgate += d * dk[t];
                }
            }
            let h = pre.map(ms::silu);
            outer(&mut g[mat::WO..mat::BO], &h, &draw);
            for t in 0..27 { g[mat::BO + t] += draw[t]; }
            let mut dh = [0f32; ms::D];
            back(&mut dh, &w[mat::WO..mat::BO], &draw);
            let dpre: [f32; ms::D] = std::array::from_fn(|i| dh[i] * dsilu(pre[i]));
            outer(&mut g[mat::WS..mat::BD], &s, &dpre);
            for i in 0..ms::D { dbase[i] += dpre[i]; }
        }
        let t = ms::ORDER[target];
        acc[t] += 1;
        pool[t] -= 1;
        last = Some(match last { Some((p, c)) if p == target => (target, c + 1), _ => (target, 1) });
    }
    if let Some(g) = g {
        for i in 0..ms::D { g[mat::BD + i] += dbase[i]; }
        outer(&mut g[mat::WC..mat::WS], &e.ctx, &dbase);
        let mut dctx = [0f32; ms::C];
        back(&mut dctx, &w[mat::WC..mat::WS], &dbase);
        let dzg = dgate * sigmoid(e.zg);
        outer(&mut g[mat::WP..mat::BP], &e.h2, &dctx);
        for i in 0..ms::C { g[mat::BP + i] += dctx[i]; }
        for i in 0..ms::E { g[mat::WG + i] += e.h2[i] * dzg; }
        g[mat::BG] += dzg;
        let mut dh2 = [0f32; ms::E];
        back(&mut dh2, &w[mat::WP..mat::BP], &dctx);
        for i in 0..ms::E { dh2[i] += w[mat::WG + i] * dzg; }
        let mut n2 = e.a2;
        ms::layer_norm(&mut n2);
        let dn2: [f32; ms::E] = std::array::from_fn(|i| dh2[i] * dsilu(n2[i]));
        let mut da2 = [0f32; ms::E];
        layer_norm_back(&dn2, &n2, e.inv2, &mut da2);
        outer(&mut g[mat::W1..mat::B1], &e.h1, &da2);
        for i in 0..ms::E { g[mat::B1 + i] += da2[i]; }
        let mut dh1 = dh2;
        back(&mut dh1, &w[mat::W1..mat::B1], &da2);
        let mut n1 = e.a1;
        ms::layer_norm(&mut n1);
        let dn1: [f32; ms::E] = std::array::from_fn(|i| dh1[i] * dsilu(n1[i]));
        let mut da1 = [0f32; ms::E];
        layer_norm_back(&dn1, &n1, e.inv1, &mut da1);
        outer(&mut g[mat::W0..mat::B0], &x, &da1);
        for i in 0..ms::E { g[mat::B0 + i] += da1[i]; }
    }
    loss
}

fn init(rng: &mut Rng) -> Vec<f32> {
    let mut w = vec![0f32; ms::PARAMETERS];
    let mut fill = |w: &mut [f32], fan_in: usize, gain: f32| {
        let s = gain * (3. / fan_in as f32).sqrt();
        for v in w.iter_mut() {
            *v = (rng.below(20001) as f32 / 10000. - 1.) * s;
        }
    };
    fill(&mut w[mat::W0..mat::B0], ms::CTX, 1.);
    fill(&mut w[mat::W1..mat::B1], ms::E, 0.5);
    fill(&mut w[mat::WP..mat::BP], ms::E, 1.);
    fill(&mut w[mat::WC..mat::WS], ms::C, 1.);
    fill(&mut w[mat::WS..mat::BD], ms::STATE, 1.);
    // Start at the uniform law, plus a mild KLV2 tilt through the gate.
    w[mat::BG] = (0.1f32.exp() - 1.).ln();
    w
}
/// The release file format, `crab-racknet-v2.bin`, bound to the lexicon
/// the rows were featurized with.
static META: std::sync::OnceLock<ms::Meta> = std::sync::OnceLock::new();
fn save(path: &Path, w: &[f32]) {
    fs::write(path, ms::encode_weights(w, META.get().expect("lexicon set"))).unwrap();
}
fn load(path: &str) -> Vec<f32> {
    ms::decode_weights(&fs::read(path).unwrap()).unwrap().0
}
fn set_lexicon(kwg: &str, klv: &str, alpha: f32) {
    use sha2::Digest;
    let sha = |p: &str| -> [u8; 32] { sha2::Sha256::digest(fs::read(p).unwrap()).into() };
    META.set(ms::Meta { alpha, kwg_sha256: sha(kwg), klv_sha256: sha(klv) }).unwrap();
}
/// Serve a local weights file through the same loader the engine uses.
static WEIGHTS_FILE: std::sync::OnceLock<String> = std::sync::OnceLock::new();
fn install(path: &str) {
    WEIGHTS_FILE.set(path.to_string()).unwrap();
    ms::set_loader(|| {
        let path = WEIGHTS_FILE.get().unwrap();
        fs::read(path).map(|b| (b, path.clone())).map_err(|e| e.to_string())
    });
    if let Err(e) = ms::load() { panic!("weights did not load: {e}") }
}
struct Adam { m: Vec<f32>, v: Vec<f32>, step: i32 }
impl Adam {
    fn new(n: usize) -> Self { Self { m: vec![0.; n], v: vec![0.; n], step: 0 } }
    fn update(&mut self, w: &mut [f32], g: &[f32], lr: f32, decay: f32) {
        self.step += 1;
        if decay > 0. {
            // Matrices only: no decay on biases.
            for r in [mat::W0..mat::B0, mat::W1..mat::B1, mat::WP..mat::BP, mat::WG..mat::BG, mat::WC..mat::BD, mat::WO..mat::BO] {
                for v in &mut w[r] { *v -= lr * decay * *v; }
            }
        }
        let rate = lr * (1. - 0.999f32.powi(self.step)).sqrt() / (1. - 0.9f32.powi(self.step));
        for j in 0..w.len() {
            self.m[j] = 0.9 * self.m[j] + 0.1 * g[j];
            self.v[j] = 0.999 * self.v[j] + 0.001 * g[j] * g[j];
            w[j] -= rate * self.m[j] / (self.v[j].sqrt() + 1e-8);
        }
    }
}

/// Bits per leave with the deployed 5% uniform share: the family-balanced
/// score (half self-play, half the mean of the external families), the
/// plain row mean, and each engine.
fn validation_bits(klv: &Klv, rows: &[Row], w: &[f32]) -> (f64, f64, [f64; 4]) {
    let per: Vec<(u8, f64)> = rows.par_iter().map(|r| {
        let q = (-nll(klv, r, &[0; 27], &[0; 27], w, None, 0.)).exp();
        let u = physical_probability(&r.pool, &r.kept);
        let e = crab_core::belief::UNIFORM_SHARE;
        (r.engine, -((1. - e) * q + e * u).log2())
    }).collect();
    let mut sums = [(0f64, 0usize); 4];
    for (e, l) in &per { sums[*e as usize].0 += l; sums[*e as usize].1 += 1; }
    let each: [f64; 4] = std::array::from_fn(|e| sums[e].0 / sums[e].1.max(1) as f64);
    let external: Vec<f64> = (1..4).filter(|&e| sums[e].1 > 0).map(|e| each[e]).collect();
    let balanced = if external.is_empty() { each[0] } else { 0.5 * each[0] + 0.5 * external.iter().sum::<f64>() / external.len() as f64 };
    (balanced, per.iter().map(|x| x.1).sum::<f64>() / per.len() as f64, each)
}

/// A random sub-multiset of `n` tiles.
fn some_tiles(of: &Rack, n: usize, rng: &mut Rng) -> Rack {
    let mut tiles: Vec<usize> = (0..27).flat_map(|t| std::iter::repeat_n(t, of[t] as usize)).collect();
    for i in (1..tiles.len()).rev() { tiles.swap(i, rng.below(i + 1)); }
    let mut out = [0; 27];
    for &t in &tiles[..n] { out[t] += 1; }
    out
}
/// Pins on a quarter of training rows each: 0 < j < k true kept tiles, and
/// 0 < r <= d true drawn tiles where the refill is known.
fn pins_for(r: &Row, rng: &mut Rng) -> (Rack, Rack) {
    let k = usize::from(r.k);
    let kept = if k >= 2 && rng.below(4) == 0 { some_tiles(&r.kept, 1 + rng.below(k - 1), rng) } else { [0; 27] };
    let d = count(&r.drawn);
    let drawn = if d > 0 && rng.below(4) == 0 { some_tiles(&r.drawn, 1 + rng.below(d), rng) } else { [0; 27] };
    (kept, drawn)
}

fn fit(klv: &Klv, data: &str, out: &str, epochs: usize, sample: usize, decay: f32) {
    let start = Instant::now();
    let mut train = Vec::new();
    let mut valid = Vec::new();
    for f in shards(data) {
        let bytes = fs::read(&f).unwrap();
        train.extend(read_rows(&bytes, |s| s == 0));
        let rows = read_rows(&bytes, |s| s == 1);
        // Every external validation row; self-play up to 60k.
        let selfplay = valid.iter().filter(|r: &&Row| r.engine == 0).count();
        valid.extend(rows.into_iter().filter(|r| r.engine != 0 || selfplay < 60_000));
    }
    eprintln!("train {} validation {} in {:.0}s", train.len(), valid.len(), start.elapsed().as_secs_f32());
    let mut rng = Rng::new(0x2a2);
    let mut w = init(&mut rng);
    let mut adam = Adam::new(ms::PARAMETERS);
    let mut best = f64::INFINITY;
    let batch = 1024;
    let (val, mean, per) = validation_bits(klv, &valid, &w);
    eprintln!("start valid balanced {val:.5} mean {mean:.5} bits {per:?}");
    for epoch in 0..epochs {
        for i in 1..train.len() { train.swap(i, rng.below(i + 1)); }
        let take = train.len().min(sample);
        let lr = 0.001 * (0.05 + 0.95 * 0.5 * (1. + (std::f32::consts::PI * epoch as f32 / epochs as f32).cos()));
        let (mut loss, mut seen) = (0f64, 0usize);
        for (bi, b) in train[..take].chunks(batch).enumerate() {
            let wsum: f32 = b.iter().map(row_weight).sum();
            let seed = (epoch as u64) << 40 | bi as u64;
            let (g, l) = b.par_chunks(b.len().div_ceil(12).max(1)).enumerate().map(|(ci, part)| {
                let mut g = vec![0f32; ms::PARAMETERS];
                let mut prng = Rng::new(seed ^ (ci as u64) << 20);
                let l: f64 = part.iter().map(|r| {
                    let (pins, avoid) = pins_for(r, &mut prng);
                    nll(klv, r, &pins, &avoid, &w, Some(&mut g), row_weight(r) / wsum)
                }).sum();
                (g, l)
            }).reduce(|| (vec![0f32; ms::PARAMETERS], 0.), |(mut a, la), (b, lb)| {
                for (x, y) in a.iter_mut().zip(&b) { *x += y; }
                (a, la + lb)
            });
            loss += l;
            seen += b.len();
            adam.update(&mut w, &g, lr, decay);
            if bi % 500 == 0 {
                eprintln!("epoch {} batch {bi} train {:.5} nats {:.0}s", epoch + 1, loss / seen as f64, start.elapsed().as_secs_f32());
            }
            if bi % 1500 == 1499 {
                // Watch each external family for reuse overfitting mid-epoch.
                let (val, mean, per) = validation_bits(klv, &valid, &w);
                eprintln!("epoch {} batch {bi} valid balanced {val:.5} mean {mean:.5} bits {per:?}", epoch + 1);
            }
        }
        let (val, mean, per) = validation_bits(klv, &valid, &w);
        eprintln!("epoch {} train {:.5} nats valid balanced {val:.5} mean {mean:.5} bits {per:?} {:.0}s", epoch + 1, loss / seen as f64, start.elapsed().as_secs_f32());
        assert!(val.is_finite());
        if val < best {
            best = val;
            save(Path::new(out), &w);
        }
    }
}

fn gradcheck(klv: &Klv, data: &str) {
    let rows = read_rows(&fs::read(&shards(data)[1]).unwrap(), |_| true);
    let mut rng = Rng::new(3);
    let mut w = init(&mut rng);
    for v in w.iter_mut() { *v += (rng.below(2001) as f32 - 1000.) * 2e-5; }
    let mut worst = 0f64;
    let mut checked = 0;
    for r in rows.iter().filter(|r| r.k >= 3 && count(&r.drawn) > 0).take(4) {
        // Unpinned, then one kept and one drawn tile pinned.
        let kept = some_tiles(&r.kept, 1, &mut rng);
        let avoid = some_tiles(&r.drawn, 1, &mut rng);
        for (pins, avoid) in [([0; 27], [0; 27]), (kept, avoid)] {
            let mut g = vec![0f32; ms::PARAMETERS];
            nll(klv, r, &pins, &avoid, &w, Some(&mut g), 1.);
            for _ in 0..16 {
                let j = loop { let j = rng.below(ms::PARAMETERS); if g[j].abs() > 1e-2 { break j } };
                let f = |d: f32| { let mut a = w.clone(); a[j] += d; nll(klv, r, &pins, &avoid, &a, None, 0.) };
                let numeric = (f(1e-2) - f(-1e-2)) / 2e-2;
                let err = (f64::from(g[j]) - numeric).abs() / numeric.abs().max(1e-2);
                worst = worst.max(err);
                checked += 1;
                eprintln!("param {j} analytic {:.6} numeric {numeric:.6} relative error {err:.4}", g[j]);
            }
        }
    }
    eprintln!("{checked} gradients checked, worst relative error {worst:.4}");
    assert!(checked > 0 && worst < 0.05, "gradient check failed");
}

/// Fit the residual scale on family-balanced validation bits and write the
/// shipped file with it. Reports every family at alpha 1 and the fit.
fn fit_alpha(klv: &Klv, data: &str, weights: &str, out: &str) {
    let w = leak(load(weights));
    let mut valid = Vec::new();
    for f in shards(data) {
        let rows = read_rows(&fs::read(&f).unwrap(), |s| s == 1);
        let selfplay = valid.iter().filter(|r: &&Row| r.engine == 0).count();
        valid.extend(rows.into_iter().filter(|r| r.engine != 0 || selfplay < 60_000));
    }
    let bits = |alpha: f32| {
        let per: Vec<(u8, f64)> = valid.par_iter().map(|r| {
            let law = ms::Law::from_context(klv, &r.x(), r.pool, usize::from(r.k), alpha, w);
            let e = crab_core::belief::UNIFORM_SHARE;
            let u = physical_probability(&r.pool, &r.kept);
            (r.engine, -((1. - e) * law.log_q(&r.kept).exp() + e * u).log2())
        }).collect();
        let mut sums = [(0f64, 0usize); 4];
        for (e, l) in &per { sums[*e as usize].0 += l; sums[*e as usize].1 += 1; }
        let each: [f64; 4] = std::array::from_fn(|e| sums[e].0 / sums[e].1.max(1) as f64);
        let ext: Vec<f64> = (1..4).filter(|&e| sums[e].1 > 0).map(|e| each[e]).collect();
        (0.5 * each[0] + 0.5 * ext.iter().sum::<f64>() / ext.len().max(1) as f64, each)
    };
    // Golden-section search on [0, 2].
    let (mut a, mut b) = (0f32, 2f32);
    let g = 0.618034f32;
    for _ in 0..18 {
        let (c, d) = (b - g * (b - a), a + g * (b - a));
        if bits(c).0 < bits(d).0 { b = d } else { a = c }
    }
    let alpha = 0.5 * (a + b);
    let (one, each_one) = bits(1.);
    let (fit, each_fit) = bits(alpha);
    eprintln!("alpha 1: balanced {one:.5} by family {each_one:?}");
    eprintln!("alpha {alpha:.4}: balanced {fit:.5} by family {each_fit:?}");
    let meta = ms::decode_weights(&fs::read(weights).unwrap()).unwrap().1;
    fs::write(out, ms::encode_weights(w, &ms::Meta { alpha, ..meta })).unwrap();
}

fn leak(w: Vec<f32>) -> &'static [f32] {
    Box::leak(w.into_boxed_slice())
}

/// Held-out bits per leave: V2, V1 bare and combined, uniform and static
/// softmax on every row. Synthetic one-tile pins: V2 against uniform over
/// the rest of the pool.
fn eval_v2(lex: &Kwg, klv: &Klv, rows: &[Record], weights: &str, out: &str, with_static: bool) {
    use std::io::Write;
    let w = leak(load(weights));
    let alpha = ms::decode_weights(&fs::read(weights).unwrap()).unwrap().1.alpha;
    let held = held_out(rows);
    eprintln!("{} held-out rows, fitted alpha {alpha}", held.len());
    let start = Instant::now();
    let mut file = fs::File::create(Path::new(out).join("eval-v2.jsonl")).unwrap();
    for (c, part) in held.chunks(2048).enumerate() {
        let res: Vec<_> = part.par_iter().enumerate().map(|(i, r)| {
            let id = c * 2048 + i;
            let last = r.last();
            let spread = r.scores[0] - r.scores[1];
            let (x, pool, k) = ms::context(lex, klv, &last, spread);
            let law = ms::Law::from_context(klv, &x, pool, k, alpha, w);
            let e = crab_core::belief::UNIFORM_SHARE;
            let u = physical_probability(&pool, &r.kept);
            let v2 = -((1. - e) * law.log_q(&r.kept).exp() + e * u).log2();
            let one = ms::Law::from_context(klv, &x, pool, k, 1.0, w);
            let v2_alpha1 = -((1. - e) * one.log_q(&r.kept).exp() + e * u).log2();
            let bare = -Law::neural(lex, klv, &last, spread).mixed_probability(&r.kept).log2();
            let combined = -Law::predict(lex, klv, &last, spread).mixed_probability(&r.kept).log2();
            let st = with_static.then(|| static_loss(lex, klv, &last, &r.kept, 0x196 + id as u64));
            // Pin one true kept tile, chosen by the row id.
            let pinned = (k >= 2).then(|| {
                let tiles: Vec<usize> = (0..27).flat_map(|t| std::iter::repeat_n(t, r.kept[t] as usize)).collect();
                let mut pin = [0; 27];
                pin[tiles[id % tiles.len()]] = 1;
                let rest = minus(&r.kept, &pin).unwrap();
                let rest_pool = minus(&pool, &pin).unwrap();
                (-law.log_q_rest(&pin, &[0; 27], &rest) / std::f64::consts::LN_2, -physical_probability(&rest_pool, &rest).log2())
            });
            // Pin one true drawn tile where the replay knows the refill.
            let drawn_pinned = r.drawn.filter(|d| count(d) > 0).map(|d| {
                let tiles: Vec<usize> = (0..27).flat_map(|t| std::iter::repeat_n(t, d[t] as usize)).collect();
                let mut avoid = [0; 27];
                avoid[tiles[id % tiles.len()]] = 1;
                let rest_pool = minus(&pool, &avoid).unwrap();
                (-law.log_q_rest(&[0; 27], &avoid, &r.kept) / std::f64::consts::LN_2, -physical_probability(&rest_pool, &r.kept).log2())
            });
            let kind = match last.seen { Seen::Place(..) => "place", Seen::Exchange(_) => "exchange", Seen::Pass => "pass" };
            serde_json::json!({"drawn_pinned":drawn_pinned,"id":id,"seed":r.seed,"engine":r.engine,"kind":kind,"k":k,"bag":count(&pool)-7,
                "uniform":-last.uniform(&r.kept).log2(),"v2":v2,"v2_alpha1":v2_alpha1,"bare":bare,"combined":combined,"static":st,"pinned":pinned})
        }).collect();
        for v in res { writeln!(file, "{v}").unwrap(); }
        eprintln!("{} rows {:.0}s", (c + 1) * 2048, start.elapsed().as_secs_f32());
    }
}

/// One root at a time on one core: preparation, then the cost of a world.
fn bench_v2(lex: &Kwg, klv: &Klv, rows: &[Record], out: &str, n: usize) {
    use std::io::Write;
    let held = held_out(rows);
    lex.word_map();
    let mut file = fs::File::create(Path::new(out).join("bench-v2.jsonl")).unwrap();
    for (i, r) in held.iter().enumerate().take(n) {
        let last = r.last();
        let spread = r.scores[0] - r.scores[1];
        let s = Instant::now();
        let law = ms::Law::predict(lex, klv, &last, spread, None).expect("installed weights for this lexicon");
        let prepare = s.elapsed().as_nanos();
        // Per world: the shared prefix cache warm after 200 worlds, then
        // the same worlds without it. The racks must agree.
        let mut plain = law.clone();
        plain.set_prefix_cache(false);
        let worlds = |law: &ms::Law| {
            let mut rng = Rng::new(i as u64);
            let s = Instant::now();
            let racks: Vec<Rack> = (0..400).map(|_| law.sample_rack(&mut rng)).collect();
            (racks, s.elapsed().as_nanos() / 400)
        };
        let (racks, _) = worlds(&law);
        let (again, sample) = worlds(&law);
        let (uncached, sample_uncached) = worlds(&plain);
        assert!(racks == again && racks == uncached);
        // A split mass: every whole leave holding one pinned true tile,
        // summed exactly up to V2's cap, else estimated from 32 proposal
        // draws (the pins module's MASS_SAMPLES).
        let k = count(&r.kept);
        let split = (k >= 2).then(|| {
            let t = (0..27).find(|&t| r.kept[t] > 0).unwrap();
            let mut pin = [0; 27];
            pin[t] = 1;
            let rest = minus(&law.pool, &pin).unwrap();
            let leaves = all_leaves(&rest, k - 1).len() as u64;
            let s = Instant::now();
            let mode = if leaves <= ms::EXACT_SPLIT {
                let all: Vec<Rack> = all_leaves(&rest, k - 1).into_iter().map(|mut l| { l[t] += 1; l }).collect();
                let z: f64 = law.log_q_many(&all).iter().map(|x| x.exp()).sum();
                std::hint::black_box(z);
                "exact"
            } else {
                let mut rng = Rng::new(i as u64 ^ 0x5eed);
                let (fulls, log_q): (Vec<Rack>, Vec<f64>) = (0..32).map(|_| { let (mut l, q) = law.sample_rest(&pin, &[0; 27], &mut rng); l[t] += 1; (l, q) }).unzip();
                let z: f64 = law.log_q_many(&fulls).iter().zip(&log_q).map(|(p, q)| (p - q).exp()).sum::<f64>() / 32.;
                std::hint::black_box(z);
                "is"
            };
            (leaves, mode, s.elapsed().as_nanos())
        });
        writeln!(file, "{}", serde_json::json!({"id":i,"engine":r.engine,"k":k,"bag":count(&law.pool)-7,
            "prepare_ns":prepare,"sample_ns":sample,"sample_uncached_ns":sample_uncached,"split":split})).unwrap();
    }
}

/// Gate 4: held-out NLL of the reweighted belief against its proposal, on
/// the comparison cases written by `eval`. The SNIS density of a leave is
/// q_mix(L) W(L)^gamma / mean_i W_i^gamma over N proposal worlds.
fn snis_nll(lex: &Kwg, klv: &Klv, rows: &[Record], out: &str, n: usize) {
    use crab_core::belief::{RackBelief, RootBelief, Settings, snis};
    use std::io::Write;
    use std::time::Duration;
    let out = Path::new(out);
    let held = held_out(rows);
    let mut file = fs::File::create(out.join(format!("snis-{n}.jsonl"))).unwrap();
    // The V1 eval's comparison cases: the same holdout rows, checked.
    let cases: Vec<usize> = fs::read_to_string(out.join("cases.jsonl")).unwrap().lines()
        .map(|l| {
            let case = serde_json::from_str::<serde_json::Value>(l).unwrap();
            let i = case["id"].as_u64().unwrap() as usize;
            assert_eq!(case["kept"], serde_json::json!(held[i].kept), "holdout rows moved since the eval");
            assert_eq!(case["board"], serde_json::json!(held[i].board), "holdout rows moved since the eval");
            i
        })
        .collect();
    for group in cases.chunks(32) {
        let results: Vec<_> = group.par_iter().map(|&i| {
            let r = held[i];
            let view = r.view();
            let last = view.last.clone().unwrap();
            let start = Instant::now();
            let belief = RootBelief::prepare(lex, klv, &view, RackBelief::BayesianSnis(3.), 0x196 + i as u64,
                start + Duration::from_secs(600));
            // The proposal's mixture density: V2's where it is installed for
            // this lexicon (as the belief's proposal is), else V1's.
            let spread = r.scores[0] - r.scores[1];
            let v1 = Law::predict(lex, klv, &last, spread);
            let q = match crab_core::belief::multiset::Law::predict(lex, klv, &last, spread, None) {
                Some(v2) if count(&r.kept) == v1.k => (1. - crab_core::belief::UNIFORM_SHARE) * v2.log_q(&r.kept).exp()
                    + crab_core::belief::UNIFORM_SHARE * physical_probability(&v1.pool, &r.kept),
                _ => v1.mixed_probability(&r.kept),
            };
            let racknet = -q.log2();
            let Some(belief) = belief else {
                return serde_json::json!({"id":i,"k":count(&r.kept),"racknet":racknet,"snis":racknet,"gamma":1.0});
            };
            let weigher = belief.weigher(lex, klv, 1).unwrap();
            let mut rng = Rng::new(0x5a15 + i as u64);
            let traces: Vec<_> = (0..n).map(|_| belief.sample_traced(&mut rng)).collect();
            // Score every distinct leave: the cap is chosen from this curve.
            let log_w = weigher.log_weights(&traces);
            let mut book = snis::WorldBook::default();
            book.record(&traces, &log_w);
            book.settle();
            let gamma = book.gamma();
            // Particle diversity if the posterior froze after these N worlds.
            let leaf_ess = book.clone().freeze().leaf_ess;
            // As the live search freezes: 32-world waves, settled at each
            // boundary, frozen at the first one with SCORE_CAP unique leaves.
            let (mut live, mut seen, mut frozen) = (snis::WorldBook::default(), std::collections::HashSet::new(), None);
            for (worlds, weights) in traces.chunks(32).zip(log_w.chunks(32)) {
                live.record(worlds, weights);
                live.settle();
                seen.extend(worlds.iter().filter(|t| t.scored).map(|t| t.leave));
                if seen.len() >= snis::SCORE_CAP {
                    let p = live.clone().freeze();
                    frozen = Some((p.from, p.leaf_ess));
                    break;
                }
            }
            let z = (0..n as u32).map(|w| book.weight(w)).sum::<f64>() / n as f64;
            let kind = match last.seen { crab_core::belief::Seen::Place(..) => "place", crab_core::belief::Seen::Exchange(_) => "exchange", _ => "pass" };
            let bits = if kind == "place" {
                let likelihood = snis::Likelihood::new(lex, klv, &last, Settings::default().policy, false);
                let log_true = last.uniform(&r.kept).ln() - q.ln() + likelihood.log_psi(&r.kept);
                // At gamma 0 the belief is the proposal, even where the true
                // leave has Psi 0: never 0 * -inf = NaN.
                let tilt = if gamma == 0. { 0. } else { gamma * log_true };
                -(q.ln() + tilt - z.ln()) / std::f64::consts::LN_2
            } else {
                racknet
            };
            serde_json::json!({"id":i,"seed":r.seed,"engine":r.engine,"kind":kind,"k":count(&r.kept),"worlds":n,
                "racknet":racknet,"snis":bits,"gamma":gamma,"ess":book.ess(),
                "unique":weigher.likelihood.cached(),"leaf_ess":leaf_ess,"bag":count(&view.unseen)-7,
                "frozen_at":frozen.map(|f| f.0),"frozen_ess":frozen.map(|f| f.1),
                "us":start.elapsed().as_micros()})
        }).collect();
        for row in results {
            writeln!(file, "{row}").unwrap();
        }
    }
}

fn main() {
    let args: Vec<_> = std::env::args().skip(1).collect();
    let load_lex = |kwg: &str, klv: &str| {
        (Kwg::from_bytes(&fs::read(kwg).unwrap()).unwrap(), Klv::from_bytes(&fs::read(klv).unwrap()).unwrap())
    };
    match args.first().map(String::as_str) {
        Some("export") => {
            let [_, kwg, klv, opponents, buffer, limit, out] = &args[..] else { panic!("export KWG KLV OPPONENTS BUFFER GAMES DIR") };
            let (lex, klv) = load_lex(kwg, klv);
            return export(&lex, &klv, opponents, buffer, limit.parse().unwrap(), out);
        }
        Some("gradcheck") => {
            let [_, klv, data] = &args[..] else { panic!("gradcheck KLV DIR") };
            let klv = Klv::from_bytes(&fs::read(klv).unwrap()).unwrap();
            return gradcheck(&klv, data);
        }
        Some("fit2") => {
            let [_, kwg, klv, data, out, epochs, sample, external, decay] = &args[..] else { panic!("fit2 KWG KLV DIR OUT EPOCHS ROWS-PER-EPOCH EXTERNAL-WEIGHT DECAY") };
            set_lexicon(kwg, klv, 1.0);
            let klv = Klv::from_bytes(&fs::read(klv).unwrap()).unwrap();
            EXTERNAL_WEIGHT.set(external.parse().unwrap()).unwrap();
            return fit(&klv, data, out, epochs.parse().unwrap(), sample.parse().unwrap(), decay.parse().unwrap());
        }
        Some("alpha") => {
            let [_, klv, data, weights, out] = &args[..] else { panic!("alpha KLV DIR WEIGHTS OUT") };
            let klv = Klv::from_bytes(&fs::read(klv).unwrap()).unwrap();
            return fit_alpha(&klv, data, weights, out);
        }
        Some("eval2") => {
            let [_, kwg, klv, opponents, buffer, limit, out, weights, with_static] = &args[..] else { panic!("eval2 KWG KLV OPPONENTS BUFFER GAMES OUT WEIGHTS STATIC") };
            let (lex, klv) = load_lex(kwg, klv);
            let rows = data_test(&lex, &klv, opponents, buffer, limit.parse().unwrap());
            fs::create_dir_all(out).unwrap();
            return eval_v2(&lex, &klv, &rows, weights, out, with_static == "1");
        }
        Some("bench2") => {
            let [_, kwg, klv, opponents, buffer, limit, out, n, weights] = &args[..] else { panic!("bench2 KWG KLV OPPONENTS BUFFER GAMES OUT N WEIGHTS") };
            let (lex, klv) = load_lex(kwg, klv);
            install(weights);
            let rows = data_test(&lex, &klv, opponents, buffer, limit.parse().unwrap());
            fs::create_dir_all(out).unwrap();
            return bench_v2(&lex, &klv, &rows, out, n.parse().unwrap());
        }
        _ => {}
    }
    let [mode, kwg, klv, opponents, buffer, limit, out, n] = &args[..] else {
        panic!("fit|eval|blend|live|snis KWG KLV OPPONENTS BUFFER GAMES OUT EPOCHS|ROOTS|TURNS|WORLDS")
    };
    let lex = Kwg::from_bytes(&fs::read(kwg).unwrap()).unwrap();
    let klv = Klv::from_bytes(&fs::read(klv).unwrap()).unwrap();
    if mode == "klv" { klv_families(&klv); return }
    let rows = data(&lex, &klv, opponents, buffer, limit.parse().unwrap());
    let n = n.parse().unwrap();
    match mode.as_str() {
        "fit" => train(&lex, &klv, &rows, out, n),
        "blend" => calibrate(&lex, &klv, &rows, out, n),
        "live" => live(&lex, &klv, &rows, out, n),
        "eval" => evaluate(&lex, &klv, &rows, out, n),
        "project" => project(&lex, &klv, &rows, out, n),
        "kfit" => kfit(&lex, &klv, &rows, out, n),
        "bench" => bench(&lex, &klv, &rows, n),
        "bingo" => bingo_diag(&lex, &klv, &rows, out, n),
        "snis" => {
            // CRAB_RACKNET_MODEL: V2 as the proposal; unset, V1.
            if let Ok(path) = std::env::var("CRAB_RACKNET_MODEL") { install(&path) }
            snis_nll(&lex, &klv, &rows, out, n)
        }
        _ => panic!("unknown mode"),
    }
}
