//! Leave tables on the bench: make one, compare two, fit the built-in one.
//!
//!   leaves make KWG OUT SECONDS THREADS LOWEST-BAG
//!   leaves play KWG A B DEALS THREADS     A and B are KLV2 files or `built-in`
//!   leaves near A B                       how close the values are
//!   leaves fit KLV2                       prints src/leaves/built_in.rs's numbers
use crab_core::{Rack, klv::Klv, leaves, movegen::Kwg, referee::DISTRIBUTION};
use std::{sync::atomic::AtomicBool, time::{Duration, Instant}};

fn table(path: &str) -> Klv {
    if path == "built-in" { leaves::fallback() } else { Klv::from_bytes(&std::fs::read(path).unwrap()).unwrap() }
}

/// Every leave, with the odds of it among random leaves of its size.
fn all() -> Vec<(Rack, usize, f64)> {
    fn visit(t: usize, size: usize, odds: f64, leave: &mut Rack, out: &mut Vec<(Rack, usize, f64)>) {
        if t == 27 {
            if size > 0 {
                out.push((*leave, size, odds));
            }
            return;
        }
        let mut ways = 1.;
        for copies in 0..=(6 - size).min(usize::from(DISTRIBUTION[t])) {
            leave[t] = copies as u8;
            visit(t + 1, size + copies, odds * ways, leave, out);
            ways *= (usize::from(DISTRIBUTION[t]) - copies) as f64 / (copies + 1) as f64;
        }
        leave[t] = 0;
    }
    let mut out = Vec::new();
    visit(0, 0, 1., &mut [0; 27], &mut out);
    let mut sums = [0.; 7];
    for x in &out { sums[x.1] += x.2; }
    for x in &mut out { x.2 /= sums[x.1]; }
    out
}

fn text(leave: &Rack) -> String {
    (0..27).map(|t| (t + 26) % 27).flat_map(|t| std::iter::repeat_n(if t == 26 { '?' } else { (b'A' + t as u8) as char }, leave[t].into())).collect()
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let kwg = |p: &str| Kwg::from_bytes(&std::fs::read(p).unwrap()).unwrap();
    let number = |i: usize| args[i].parse::<u64>().unwrap();
    match args[0].as_str() {
        "make" => {
            let start = Instant::now();
            let settings = leaves::Settings { time: Duration::from_secs(number(3)), threads: number(4) as usize, seed: 1, lowest_bag: number(5) as usize };
            let mut racks = 0;
            let bytes = leaves::generate(&kwg(&args[1]), &settings, &AtomicBool::new(false), |p| {
                racks = p.racks;
                if p.elapsed.as_millis() % 10_000 < 500 {
                    eprintln!("round {} of {}: {} racks, {:.0?}", p.round, p.rounds, p.racks, p.elapsed);
                }
            }).expect("too little time");
            std::fs::write(&args[2], bytes).unwrap();
            println!("{}: {:.1} million racks in {:.1?}", args[2], racks as f64 / 1e6, start.elapsed());
        }
        "play" => {
            let start = Instant::now();
            let c = leaves::compare(&kwg(&args[1]), &table(&args[2]), &table(&args[3]), number(4), number(5) as usize, 1, &|| false);
            println!("{} against {}: {:+.3} points a game (SE {:.3}), {:.3}% won (SE {:.3}), {} games in {:.1?}",
                args[2], args[3], c.margin, c.margin_se, 100. * c.wins, 100. * c.wins_se, c.games, start.elapsed());
        }
        "near" => {
            let (a, b) = (table(&args[1]), table(&args[2]));
            let leaves = all();
            for size in 1..7 {
                let rows: Vec<_> = leaves.iter().filter(|x| x.1 == size).map(|x| (f64::from(a.leave_value(&x.0)), f64::from(b.leave_value(&x.0)), x)).collect();
                for by_odds in [false, true] {
                    let w = |x: &(Rack, usize, f64)| if by_odds { x.2 } else { 1. / rows.len() as f64 };
                    let mean = |f: &dyn Fn(f64, f64) -> f64| rows.iter().map(|r| w(r.2) * f(r.0, r.1)).sum::<f64>();
                    let (ma, mb) = (mean(&|a, _| a), mean(&|_, b| b));
                    let (va, vb) = (mean(&|a, _| (a - ma).powi(2)), mean(&|_, b| (b - mb).powi(2)));
                    let r = mean(&|a, b| (a - ma) * (b - mb)) / (va * vb).sqrt();
                    println!("{size} tiles, {}: means {ma:.2} {mb:.2}, SDs {:.2} {:.2}, correlation {r:.4}, RMS gap {:.2}",
                        if by_odds { "by odds" } else { "all equal" }, va.sqrt(), vb.sqrt(), mean(&|a, b| (a - b).powi(2)).sqrt());
                }
                let mut far: Vec<_> = rows.iter().collect();
                far.sort_by(|x, y| ((y.0 - y.1).abs()).total_cmp(&(x.0 - x.1).abs()));
                println!("  furthest apart: {}", far.iter().take(8).map(|r| format!("{} {:.1} {:.1}", text(&r.2.0), r.0, r.1)).collect::<Vec<_>>().join(", "));
            }
        }
        "fit" => fit(&table(&args[1])),
        other => panic!("unknown command {other}"),
    }
}

/// Least squares of the table on single tiles and pairs of tiles.
fn fit(klv: &Klv) {
    const N: usize = 27 + 378;
    let pair = |a: usize, b: usize| 27 + b * (b + 1) / 2 + a;
    let leaves = all();
    let mut normal = vec![vec![0f64; N + 1]; N];
    let sizes: Vec<f64> = (0..7).map(|k| leaves.iter().filter(|x| x.1 == k).count() as f64).collect();
    let columns = |leave: &Rack| {
        let mut x: Vec<(usize, f64)> = Vec::new();
        for b in 0..27 {
            let n = f64::from(leave[b]);
            if n > 0. {
                x.push((b, n));
                for a in 0..b {
                    if leave[a] > 0 { x.push((pair(a, b), n * f64::from(leave[a]))); }
                }
                if n > 1. { x.push((pair(b, b), n * (n - 1.) / 2.)); }
            }
        }
        x
    };
    let weight = |x: &(Rack, usize, f64)| x.2.sqrt() / sizes[x.1].sqrt();
    for leave in &leaves {
        let x = columns(&leave.0);
        let w = weight(leave);
        let y = f64::from(klv.leave_value(&leave.0));
        for &(i, a) in &x {
            for &(j, b) in &x { normal[i][j] += w * a * b; }
            normal[i][N] += w * a * y;
        }
    }
    for i in 0..N { normal[i][i] += 1e-9; }
    for i in 0..N {
        let row = normal[i].clone();
        for (k, other) in normal.iter_mut().enumerate() {
            if k != i {
                let f = other[i] / row[i];
                for j in i..=N { other[j] -= f * row[j]; }
            }
        }
    }
    let line: Vec<f64> = (0..N).map(|i| normal[i][N] / normal[i][i]).collect();
    let (mut off, mut sum) = (0., 0.);
    for leave in &leaves {
        let y = f64::from(klv.leave_value(&leave.0));
        let e = columns(&leave.0).iter().map(|&(i, a)| line[i] * a).sum::<f64>();
        off += weight(leave) * (y - e).powi(2);
        sum += weight(leave);
    }
    eprintln!("RMS gap {:.3}", (off / sum).sqrt());
    println!("const SINGLE: [i16; 27] = {:?};", line[..27].iter().map(|x| (x * 10.).round() as i32).collect::<Vec<_>>());
    println!("const PAIRS: [[i16; 27]; 27] = [");
    for b in 0..27 {
        println!("    {:?},", (0..27).map(|a| if a <= b { (line[pair(a, b)] * 10.).round() as i32 } else { 0 }).collect::<Vec<_>>());
    }
    println!("];");
}
