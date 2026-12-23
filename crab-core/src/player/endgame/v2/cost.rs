//! Cycles and results of fixed work on real endgames:
//! `CRAB_KWG=.. cargo test --release --lib v2::cost -- --ignored --nocapture`.
//! The signature covers every field a caller reads, so two builds that search
//! alike print the same one.
use super::*;
use crate::movegen::{Kwg, Prepared};
use crate::player::{DrawBag, Rng, State};
use crate::{Rack, Seat, referee::Referee};
use std::time::{Duration, Instant};

#[cfg(windows)]
fn cycles() -> u64 {
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn GetCurrentThread() -> *mut std::ffi::c_void;
        fn QueryThreadCycleTime(thread: *mut std::ffi::c_void, cycles: *mut u64) -> i32;
    }
    let mut n = 0;
    // SAFETY: the pseudo handle needs no closing and `n` outlives the call.
    unsafe { QueryThreadCycleTime(GetCurrentThread(), &mut n) };
    n
}
#[cfg(not(windows))]
fn cycles() -> u64 {
    static START: std::sync::OnceLock<Instant> = std::sync::OnceLock::new();
    START.get_or_init(Instant::now).elapsed().as_nanos() as u64
}

/// Greedy play from `seed` until at most `bag` tiles are left to draw.
fn late(lex: &Kwg, seed: u64, bag: usize) -> Option<(View, usize)> {
    let mut game = Referee::new(seed);
    for _ in 0..200 {
        let public = game.observation(Seat::First).public.clone();
        if public.terminal {
            return None;
        }
        let obs = game.observation(if public.turn == 0 { Seat::First } else { Seat::Second });
        let view = View::of(&obs);
        if obs.bag_size <= bag {
            return Some((view, obs.bag_size));
        }
        let rows = crate::movegen::generate(lex, &view.board, &[view.rack], obs.bag_size);
        let row = rows
            .iter()
            .filter(|r| matches!(r.action, Action::Place(_)))
            .max_by_key(|r| (r.score, std::cmp::Reverse(r.action)))
            .or_else(|| rows.iter().find(|r| r.action == Action::Pass))?;
        game.play(crate::referee::Action::try_from(row.action).ok()?, |w| lex.contains_word(w)).ok()?;
    }
    None
}

/// Empty-bag positions as a pre-endgame meets them: one or two tiles left,
/// every split of the unseen tiles, after each of the best few moves that
/// empty the bag.
fn after_draws(lex: &Kwg, seed: u64) -> (Rack, Vec<State<'_>>) {
    let mut out = Vec::new();
    let Some((view, bag)) = late(lex, seed, 2).filter(|v| v.1 > 0) else { return ([0; 27], out) };
    let pool = std::array::from_fn(|t| view.rack[t] + view.unseen[t]);
    let mut rows: Vec<_> = crate::movegen::generate(lex, &view.board, &[view.rack], bag)
        .into_iter()
        .filter(|r| r.consumed.iter().map(|&n| usize::from(n)).sum::<usize>() >= bag)
        .collect();
    rows.sort_by_key(|r| (std::cmp::Reverse(r.score), r.action));
    let letters: Vec<u8> = (0..27).filter(|&t| view.unseen[usize::from(t)] > 0).collect();
    for row in rows.iter().take(6) {
        for (i, &a) in letters.iter().enumerate() {
            for &b in if bag == 2 { &letters[i..] } else { &[27][..] } {
                let mut theirs: Rack = view.unseen;
                theirs[usize::from(a)] -= 1;
                if b < 27 {
                    if theirs[usize::from(b)] == 0 {
                        continue;
                    }
                    theirs[usize::from(b)] -= 1;
                }
                let mut s = State {
                    kwg: lex,
                    board: view.board,
                    prepared: Prepared::new(lex, &view.board),
                    racks: [view.rack, theirs],
                    bag: DrawBag::new(&[a, b][..bag]),
                    scores: view.scores,
                    turn: 0,
                    scoreless: view.scoreless,
                    terminal: false,
                };
                s.play(row.action, row.score, &mut Rng::new(0));
                if !s.terminal {
                    out.push(s);
                }
            }
        }
    }
    (pool, out)
}

#[derive(Default)]
struct Tally {
    solves: u64,
    proved: u64,
    nodes: u64,
    leaves: u64,
    cycles: u64,
    stats: [u64; 8],
    signature: u64,
}

impl Tally {
    fn add(&mut self, s: &Solution, cycles: u64) {
        self.solves += 1;
        self.proved += u64::from(s.wdl.is_some());
        self.nodes += s.nodes;
        self.leaves += s.leaves;
        self.cycles += cycles;
        for (sum, n) in self.stats.iter_mut().zip(s.stats) {
            *sum += n;
        }
        let text = format!("{:?} {:?} {:?} {} {} {} {}", s.best, s.wdl, s.spread, s.estimate, s.depth, s.nodes, s.leaves);
        for b in text.bytes() {
            self.signature = (self.signature ^ u64::from(b)).wrapping_mul(0x100000001b3);
        }
    }
    fn print(&self, name: &str) {
        println!(
            "{name}: {} solves, {} proved, {} nodes, {} leaves, {:.0} cycles/node, {:.0} kcycles/solve, stats {:?}, signature {:016x}",
            self.solves, self.proved, self.nodes, self.leaves,
            self.cycles as f64 / self.nodes as f64, self.cycles as f64 / self.solves as f64 / 1e3, self.stats, self.signature,
        );
    }
}

#[test]
#[ignore = "requires CRAB_KWG; a measurement"]
fn cost() {
    let lex = Kwg::from_bytes(&std::fs::read(std::env::var("CRAB_KWG").unwrap()).unwrap()).unwrap();
    let env = |name: &str, or: u64| std::env::var(name).ok().and_then(|v| v.parse().ok()).unwrap_or(or);
    let far = || Instant::now() + Duration::from_secs(600);
    let firsts: Vec<View> = (1..=env("COST_LONG", 40)).filter_map(|seed| late(&lex, seed, 0)).map(|v| v.0).collect();
    let groups: Vec<(Rack, Vec<State>)> = (1..=env("COST_SHORT", 24)).map(|seed| after_draws(&lex, seed)).collect();
    let round = |name: &str| {
        // One solver for each position, as a turn at an empty bag has.
        let mut long = Tally::default();
        for view in &firsts {
            let table = Table::new(1 << 16);
            let start = cycles();
            let s = solve_wdl_in(&table, &lex, view, far(), 30_000);
            long.add(&s, cycles() - start);
        }
        long.print(&format!("{name} long"));
        // One worker for each group of draws, as a pre-endgame turn has.
        for cap in [300, 5_000] {
            let mut short = Tally::default();
            for (pool, group) in &groups {
                let mut solver = Leaves::new(&lex, pool);
                for s in group {
                    let view = s.reply_view();
                    let start = cycles();
                    let r = solver.solve(&view, &s.prepared, cap, far(), [None; 3]).unwrap();
                    short.add(&r, cycles() - start);
                }
            }
            short.print(&format!("{name} short {cap}"));
        }
    };
    for i in 0..env("COST_ROUNDS", 2) {
        round(&format!("round {i}"));
    }
}

/// One line for each solve, to compare two builds: `COST_SAME=file`. The
/// table is far larger than the solves, so that how a build names its
/// positions does not matter.
#[test]
#[ignore = "requires CRAB_KWG; compares two builds"]
fn same() {
    let lex = Kwg::from_bytes(&std::fs::read(std::env::var("CRAB_KWG").unwrap()).unwrap()).unwrap();
    let far = || Instant::now() + Duration::from_secs(600);
    let mut out = String::new();
    let mut solve = |name: String, view: &View, cap: u64| {
        let table = Table::new(1 << 20);
        let s = solve_wdl_in(&table, &lex, view, far(), cap);
        out += &format!("{name} {cap}: {:?} {:?} {:?} {} {} {} {}\n", s.best, s.wdl, s.spread, s.estimate, s.depth, s.nodes, s.leaves);
    };
    for seed in 1..=30 {
        if let Some((view, _)) = late(&lex, seed, 0) {
            solve(format!("long {seed}"), &view, 20_000);
        }
        let group = after_draws(&lex, seed);
        for (i, s) in group.1.iter().enumerate().step_by(5) {
            solve(format!("short {seed}.{i}"), &s.reply_view(), 1_000);
        }
    }
    std::fs::write(std::env::var("COST_SAME").unwrap(), out).unwrap();
}
