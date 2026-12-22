//! Does weighing the hidden racks by the opponent's last move choose better
//! late in the game? And what do the switch rules do on recorded turns?
//!
//! late_belief KWG KLV RACKNET THREADS SECONDS DIR...            belief test
//! late_belief --rules KWG KLV RACKNET THREADS SECONDS DIR...    rule replay
//!
//! Reads every `pair-*.json` of finished matches under the folders: turns at
//! bags 1 to 7 whose last move can be read. The belief test lets the player's
//! late search choose twice, once with every draw alike and once under the
//! rack belief, on the same screen and work. Where the two moves differ both
//! are priced on the rack the opponent really held, over the orders of the
//! tiles then in the bag, by the solver that did not choose: an exact last
//! draw at bag 1, `refine_conditioned` above, each way round. Turns come in a
//! fixed random order until SECONDS run out, so a longer run extends a
//! shorter one.
//!
//! The rule replay takes the recorded turns that played a move lost on every
//! draw, refused a rival proved no worse, or charged a finished count for
//! sampling, and prices today's choice under uniform draws against the
//! recorded move the same way.
use crab_core::{
    Rack,
    belief::{LastMove, RackBelief, Seen, late::RackWeights, multiset, readable},
    klv::Klv,
    movegen::{Action, Kwg},
    player::{Candidate, Choice, View, cutoff, depletion, endgame, last_draw, pre_endgame, shortlist},
    referee::{DISTRIBUTION, Placed, Tile},
};
use serde_json::Value;
use std::{
    path::{Path, PathBuf},
    sync::{Mutex, atomic::{AtomicUsize, Ordering::Relaxed}},
    time::{Duration, Instant},
};

fn count(r: &Rack) -> usize {
    r.iter().map(|&n| usize::from(n)).sum()
}

fn rack(text: &str) -> Rack {
    let mut r = [0; 27];
    text.bytes().for_each(|b| r[if b == b'?' { 26 } else { usize::from(b - b'A') }] += 1);
    r
}

fn board(cgp: &str) -> [u8; 225] {
    let mut board = [0; 225];
    for (r, row) in cgp.split_whitespace().next().unwrap().split('/').enumerate() {
        let (mut c, mut gap) = (0, 0);
        for b in row.bytes() {
            if b.is_ascii_digit() {
                gap = gap * 10 + usize::from(b - b'0');
                continue;
            }
            c += std::mem::take(&mut gap);
            board[r * 15 + c] = if b.is_ascii_uppercase() { b - b'A' + 1 } else { (b - b'a' + 1) | 0x80 };
            c += 1;
        }
    }
    board
}

struct Turn {
    id: String,
    bag: usize,
    view: View,
    truth: Rack,
    row: String,
}

/// Turn `i` of a game as its player saw it, with the move before it.
fn turn(id: String, turns: &[Value], i: usize) -> Option<Turn> {
    let t = &turns[i];
    let bag = t["bag_count"].as_u64()? as usize;
    if !(1..=7).contains(&bag) || i == 0 {
        return None;
    }
    let actor = t["actor"].as_u64()? as usize;
    let (cgp, before) = (t["cgp"].as_str()?, turns[i - 1]["cgp"].as_str()?);
    let mut parts = cgp.split_whitespace().skip(1);
    let own = rack(parts.next()?.split('/').next()?);
    // Racks are listed by actor or by seat: the other one is the opponent's.
    let racks: Vec<Rack> = t["racks"].as_array()?.iter().map(|r| rack(r.as_str().unwrap())).collect();
    let truth = racks[usize::from(racks[0] == own)];
    if racks[0] == racks[1] || turns[i - 1]["actor"].as_u64()? as usize == actor {
        return None;
    }
    let (a, b) = parts.next()?.split_once('/')?;
    let (now, was) = (board(cgp), board(before));
    let mut unseen = DISTRIBUTION;
    now.iter().filter(|&&c| c != 0).for_each(|&c| unseen[if c & 0x80 != 0 { 26 } else { usize::from(c) - 1 }] -= 1);
    unseen.iter_mut().zip(own).for_each(|(u, r)| *u -= r);
    let placed: Vec<Placed> = (0..225).filter(|&q| was[q] == 0 && now[q] != 0)
        .map(|q| Placed { square: q as u8, tile: Tile { letter: (now[q] & 0x7f) - 1, blank: now[q] & 0x80 != 0 } }).collect();
    let row = turns[i - 1]["row"].as_str()?;
    let (seen, used) = if !placed.is_empty() {
        let seen = Seen::placed(&placed);
        let Seen::Place(_, used) = &seen else { unreachable!() };
        let used = *used;
        (seen, used)
    } else if let Some(gone) = row.strip_prefix('-') {
        (Seen::Exchange(gone.split(' ').next()?.len() as u8), [0; 27])
    } else {
        (Seen::Pass, [0; 27])
    };
    let mut pool = unseen;
    pool.iter_mut().zip(used).for_each(|(p, u)| *p += u);
    let view = View {
        board: now, rack: own, unseen, opponent_rack_size: 7,
        scores: [a.parse().ok()?, b.parse().ok()?],
        scoreless: parts.next()?.parse().ok()?,
        last: LastMove::new(was, pool, bag + count(&used), seen).ok(),
    };
    (count(&unseen) == 7 + bag && count(&truth) == 7).then(|| Turn { id, bag, view, truth, row: t["row"].as_str().unwrap().into() })
}

fn files(dir: &Path, out: &mut Vec<PathBuf>) {
    for e in std::fs::read_dir(dir).unwrap().map(|e| e.unwrap().path()) {
        let name = e.file_name().unwrap().to_string_lossy().into_owned();
        if e.is_dir() {
            files(&e, out);
        } else if name.strip_prefix("pair-").and_then(|n| n.strip_suffix(".json")).is_some_and(|n| n.bytes().all(|b| b.is_ascii_digit())) {
            out.push(e);
        }
    }
}

/// One tested turn: its group, whether the move changed, the gain on the
/// real rack and over every draw, and what it took.
struct Row {
    group: String,
    changed: bool,
    real: f64,
    every: f64,
    seconds: f64,
}

struct Data {
    lex: Kwg,
    klv: Klv,
}

fn far() -> Instant {
    Instant::now() + Duration::from_secs(3600)
}

const SEED: u64 = 0x1a7e;

impl Data {
    fn field(&self, v: &View, moves: [&(Action, i32); 2]) -> Vec<Candidate> {
        moves.map(|m| Candidate { action: m.0, score: m.1, prior: 0., samples: 1, mean: 0. }).to_vec().into_iter()
            .inspect(|c| assert!(shortlist(&self.lex, &self.klv, v, usize::MAX).iter().any(|f| f.action == c.action), "an illegal move")).collect()
    }

    /// The move of the late search under each weighting, on one thread.
    fn choose(&self, t: &Turn, weights: &[&RackWeights], pool: &rayon::ThreadPool) -> Vec<(Action, i32)> {
        if t.bag <= 4 {
            return weights.iter().map(|&w| {
                let settings = pre_endgame::Settings { threads: 1, passes: Some(2), racks: Some(w), ..Default::default() };
                let report = pre_endgame::solve(&self.lex, &self.klv, &t.view, &settings, |_| {});
                (report.best().action, report.best().score)
            }).collect();
        }
        let screen = cutoff::search_deep(&self.lex, &self.klv, &t.view, SEED, far(), 384, pool);
        weights.iter().map(|w| {
            let d = depletion::refine_replies(&self.lex, &self.klv, &t.view, w, screen.clone(), SEED, Instant::now() + Duration::from_secs(2), 1, 6, false);
            (d.action, d.score)
        }).collect()
    }

    /// What `new` wins over `old` in match points: on the rack the opponent
    /// held, or with `truth` false over every draw alike.
    fn gain(&self, t: &Turn, old: &(Action, i32), new: &(Action, i32), truth: bool, table: &endgame::v2::Table) -> f64 {
        if t.bag == 1 {
            let d = last_draw::peg(table, &self.lex, &self.klv, &t.view, Instant::now() + Duration::from_secs(20), 1, Some(self.field(&t.view, [old, new])), None);
            let value = |m: &(Action, i32)| {
                let arm = d.arms.iter().find(|a| a.row.0 == m.0).unwrap();
                let draws = arm.draws.iter().filter(|x| !truth || t.view.unseen[usize::from(x.tile)] > t.truth[usize::from(x.tile)]);
                let (sum, n) = draws.fold((0., 0.), |(s, n), x| (s + f64::from(x.copies) * f64::from(x.outcome.unwrap_or(1)), n + f64::from(x.copies)));
                sum / n / 2.
            };
            return value(new) - value(old);
        }
        let lead = |a, b| {
            let c = self.field(&t.view, [a, b]);
            let baseline = Choice { action: c[0].action, score: c[0].score, candidates: c, rounds: 1, challenge: None, belief: None };
            depletion::refine_conditioned(&self.lex, &self.klv, &t.view, baseline, SEED + 1, Instant::now() + Duration::from_secs(4), 1, 6, false, truth.then_some(t.truth)).estimated_delta
        };
        (lead(old, new) - lead(new, old)) / 2.
    }
}

/// The recorded move text as the generator's action.
fn recorded(v: &View, row: &str, lex: &Kwg, klv: &Klv) -> Option<(Action, i32)> {
    let mut parts = row.split(' ');
    let (at, word) = (parts.next()?, parts.next()?);
    if at.starts_with('-') || at.starts_with('(') {
        return None;
    }
    let down = at.as_bytes()[0].is_ascii_alphabetic();
    let digits: usize = at.chars().filter(char::is_ascii_digit).collect::<String>().parse().ok()?;
    let column = usize::from(at.bytes().find(u8::is_ascii_alphabetic)? - b'A');
    let from = (digits - 1) * 15 + column;
    let tiles: Vec<Placed> = word.bytes().enumerate().filter(|(i, b)| *b != b'.' && v.board[from + i * if down { 15 } else { 1 }] == 0)
        .map(|(i, b)| Placed { square: (from + i * if down { 15 } else { 1 }) as u8, tile: Tile { letter: b.to_ascii_uppercase() - b'A', blank: b.is_ascii_lowercase() } }).collect();
    let Seen::Place(action, _) = Seen::placed(&tiles) else { return None };
    shortlist(lex, klv, v, usize::MAX).iter().find(|c| c.action == action).map(|c| (c.action, c.score))
}

fn field<'a>(row: &'a str, key: &str) -> Option<&'a str> {
    let rest = &row[row.find(&format!("{key}="))? + key.len() + 1..];
    Some(if let Some(list) = rest.strip_prefix('[') { &list[..list.find(']')?] } else { &rest[..rest.find([' ', ']']).unwrap_or(rest.len())] })
}

/// A move as its squares and tiles.
fn name((action, score): &(Action, i32)) -> String {
    match action {
        Action::Place(slots) => {
            let tiles: String = slots.iter().take_while(|&&s| s != 0).map(|s| char::from(if s & 32 != 0 { b'a' } else { b'A' } + (s & 31) as u8)).collect();
            let at = usize::from(slots[0] >> 6) - 1;
            format!("{}{}:{tiles} {score}", at / 15 + 1, char::from(b'A' + (at % 15) as u8))
        }
        Action::Exchange(r) => format!("exchange {}", count(r)),
        Action::Pass => "pass".into(),
    }
}

/// Which rule a recorded turn shows, if any.
fn rule(t: &Turn) -> Option<&'static str> {
    if t.bag == 1 {
        return (field(&t.row, "guard-stop") == Some("deadline") && field(&t.row, "played-bounds") == Some("0, 0")).then_some("lost-on-every-draw");
    }
    let (low, high) = field(&t.row, "bounds")?.split_once(", ")?;
    if field(&t.row, "switched") != Some("false") {
        return None;
    }
    if low.parse::<f64>().ok()? == 0. && high.parse::<f64>().ok()? > 0. {
        return Some("proved-no-worse");
    }
    let (n, pairs): (usize, usize) = (7 + t.bag, field(&t.row, "peg-pairs")?.parse().ok()?);
    let ordered: usize = (0..t.bag).map(|i| n - i).product();
    let full = pairs == ordered / (1..=t.bag).product::<usize>() || t.bag <= 4 && pairs == ordered;
    (full && field(&t.row, "rival-delta")?.parse::<f64>().ok()? > 0.01).then_some("finished-count")
}

fn main() {
    let mut args: Vec<String> = std::env::args().skip(1).collect();
    let rules = args.first().is_some_and(|a| a == "--rules");
    if rules {
        args.remove(0);
    }
    assert!(args.len() >= 6, "late_belief [--rules] KWG KLV RACKNET THREADS SECONDS DIR...");
    let data = Data { lex: Kwg::from_bytes(&std::fs::read(&args[0]).unwrap()).unwrap(), klv: Klv::from_bytes(&std::fs::read(&args[1]).unwrap()).unwrap() };
    static NET: std::sync::OnceLock<String> = std::sync::OnceLock::new();
    NET.set(args[2].clone()).unwrap();
    multiset::set_loader(|| std::fs::read(NET.get().unwrap()).map(|b| (b, NET.get().unwrap().clone())).map_err(|e| e.to_string()));
    data.lex.word_map();
    println!("racknet {}", multiset::load().expect("RackNet V2 weights"));
    let (threads, seconds): (usize, u64) = (args[3].parse().unwrap(), args[4].parse().unwrap());
    let mut paths = Vec::new();
    args[5..].iter().for_each(|d| files(Path::new(d), &mut paths));
    paths.sort();
    let mut turns = Vec::new();
    for p in &paths {
        let pair: Value = serde_json::from_slice(&std::fs::read(p).unwrap()).unwrap();
        let Some(games) = pair["games"].as_array() else { continue };
        for (leg, g) in games.iter().enumerate() {
            let list = g["turns"].as_array().unwrap();
            turns.extend((0..list.len()).filter_map(|i| turn(format!("{}#{leg}.{i}", p.display()), list, i)));
        }
    }
    let read = turns.len();
    turns.retain(|t| if rules { rule(t).is_some() } else { readable(&t.view) });
    // A fixed random order.
    turns.sort_by_cached_key(|t| t.id.bytes().fold(0xcbf29ce484222325u64, |h, b| (h ^ u64::from(b)).wrapping_mul(0x100000001b3)).rotate_left(29).wrapping_mul(0x9e3779b97f4a7c15));
    println!("{} files, {read} turns at bags 1 to 7, {} to test", paths.len(), turns.len());
    let (until, next, rows) = (Instant::now() + Duration::from_secs(seconds), AtomicUsize::new(0), Mutex::new(Vec::new()));
    std::thread::scope(|scope| {
        for _ in 0..threads {
            scope.spawn(|| {
                let pool = rayon::ThreadPoolBuilder::new().num_threads(1).build().unwrap();
                let table = endgame::v2::Table::new(1 << 18);
                while Instant::now() < until {
                    let Some(t) = turns.get(next.fetch_add(1, Relaxed)) else { return };
                    let uniform = RackWeights::uniform(&t.view);
                    let start = Instant::now();
                    let say = |group: String, old: &(Action, i32), new: &(Action, i32), real: f64, every: f64| {
                        if old.0 != new.0 {
                            println!("{group} {} | {} -> {} | real rack {real:+.3} every draw {every:+.3}", t.id, name(old), name(new));
                        }
                        rows.lock().unwrap().push(Row { group, changed: old.0 != new.0, real, every, seconds: start.elapsed().as_secs_f64() });
                    };
                    if rules {
                        let Some(old) = recorded(&t.view, &t.row, &data.lex, &data.klv) else { continue };
                        let new = if t.bag == 1 {
                            last_draw::guard_v2(&data.lex, &data.klv, &t.view, Instant::now() + Duration::from_secs(3), 1, old.0).row
                        } else {
                            data.choose(t, &[&uniform], &pool)[0]
                        };
                        let gain = |truth| if old.0 == new.0 { 0. } else { data.gain(t, &old, &new, truth, &table) };
                        say(rule(t).unwrap().into(), &old, &new, gain(true), gain(false));
                    } else {
                        let belief = RackWeights::of(&data.lex, &data.klv, &t.view, RackBelief::searched_default(), None, far(), 1);
                        let moves = data.choose(t, &[&uniform, &belief], &pool);
                        let gain = if moves[0].0 != moves[1].0 { data.gain(t, &moves[0], &moves[1], true, &table) } else { 0. };
                        say(format!("bag {}", t.bag), &moves[0], &moves[1], gain, 0.);
                    }
                }
            });
        }
    });
    let mut rows = rows.into_inner().unwrap();
    rows.sort_by(|a, b| a.group.cmp(&b.group));
    let mut groups: Vec<String> = rows.iter().map(|r| r.group.clone()).collect();
    groups.dedup();
    groups.push("all".into());
    for group in groups {
        let of: Vec<&Row> = rows.iter().filter(|r| group == "all" || r.group == group).collect();
        let n = of.len() as f64;
        let line = |pick: fn(&Row) -> f64| {
            let sum: f64 = of.iter().map(|r| pick(r)).sum();
            let var = of.iter().map(|r| (pick(r) - sum / n).powi(2)).sum::<f64>() / (n - 1.).max(1.);
            format!("{:+.2} per 100 turns (SE {:.2}), up {} down {}", 100. * sum / n, 100. * (var / n).sqrt(),
                of.iter().filter(|r| pick(r) > 1e-9).count(), of.iter().filter(|r| pick(r) < -1e-9).count())
        };
        println!("{group}: turns {n} changed {} seconds a turn {:.1} | match points on the real rack {}{}",
            of.iter().filter(|r| r.changed).count(), of.iter().map(|r| r.seconds).sum::<f64>() / n, line(|r| r.real),
            if rules { format!(" | over every draw {}", line(|r| r.every)) } else { String::new() });
    }
}
