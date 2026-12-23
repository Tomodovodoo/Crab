//! Endings through the analysis, every move: `endings KWG KLV POSITIONS.jsonl
//! SECONDS THREADS OUT`. A line of OUT for each: its id, the milliseconds to
//! the first move proved the best and to the end, why it ended, and the final
//! spread of every move, `?` behind one that is not exact. Two versions are
//! compared by their OUT files, and with the known values by POSITIONS.exact.
use crab_core::{Rack, klv::Klv, movegen::Kwg, player::{View, analysis::{self, Limits, Settings}}};
use std::{io::Write, sync::atomic::AtomicBool, time::{Duration, Instant}};

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let kwg = Kwg::from_bytes(&std::fs::read(&a[1]).unwrap()).unwrap();
    let klv = Klv::from_bytes(&std::fs::read(&a[2]).unwrap()).unwrap();
    let (seconds, threads): (f64, usize) = (a[4].parse().unwrap(), a[5].parse().unwrap());
    let known: std::collections::HashMap<String, f64> = std::fs::read_to_string(format!("{}.exact", a[3])).unwrap_or_default()
        .lines().filter_map(|l| l.rsplit_once(' ')).map(|(id, v)| (id.into(), v.parse().unwrap())).collect();
    let mut out = std::io::BufWriter::new(std::fs::File::create(&a[6]).unwrap());
    let (mut proved, mut ended, mut wrong, mut n) = (Vec::new(), Vec::new(), 0, 0);
    for text in std::fs::read_to_string(&a[3]).unwrap().lines() {
        let v: serde_json::Value = serde_json::from_str(text).unwrap();
        let int = |v: &serde_json::Value| v.as_i64().unwrap();
        let tiles = |k: &str| -> Rack { std::array::from_fn(|i| int(&v[k][i]) as u8) };
        let view = View {
            board: std::array::from_fn(|i| int(&v["board"][i]) as u8), rack: tiles("rack"), unseen: tiles("unseen"),
            opponent_rack_size: tiles("unseen").iter().map(|&n| usize::from(n)).sum(), scores: [int(&v["scores"][0]) as i32, int(&v["scores"][1]) as i32],
            scoreless: int(&v["scoreless"]) as u8, last: None,
        };
        let id = v["id"].as_str().unwrap_or("?");
        let stop = AtomicBool::new(false);
        let start = Instant::now();
        let limits = Limits { stop: &stop, until: Some(start + Duration::from_secs_f64(seconds)), leader_worlds: None, threshold_z: None };
        let settings = Settings { width: usize::MAX, threads, at_once: true, ..Settings::default() };
        let mut best = None;
        let r = analysis::analyze(&kwg, &klv, &view, &settings, &limits, |r| {
            if r.best_proved() && best.is_none() {
                best = Some(start.elapsed().as_secs_f64() * 1e3);
            }
        });
        let ms = start.elapsed().as_secs_f64() * 1e3;
        n += 1;
        proved.extend(best);
        if r.stop == Some("exact") {
            ended.push(ms);
        }
        if let Some(&x) = known.get(id).filter(|x| **x > -1e6) && r.best_proved() && r.lines[0].spread != x {
            wrong += 1;
            println!("WRONG {id}: {} for {x}", r.lines[0].spread);
        }
        let mut lines: Vec<String> = r.lines.iter().map(|l| format!("{:?}={}{}", l.action, l.spread, if l.exact { "" } else { "?" }).replace(' ', "")).collect();
        lines.sort();
        writeln!(out, "{id} {} {ms:.1} {} {}", best.map_or("-".into(), |b| format!("{b:.1}")), r.stop.unwrap_or("-"), lines.join(" ")).unwrap();
    }
    for (what, times) in [("best move proved", &mut proved), ("every move exact", &mut ended)] {
        times.sort_by(f64::total_cmp);
        let at = |p: f64| times.get((p * times.len() as f64) as usize).or(times.last()).copied().unwrap_or(f64::NAN);
        println!("{what}: {} of {n}; ms median {:.1}, nine tenths {:.1}, last {:.1}, sum {:.0}", times.len(), at(0.5), at(0.9), at(1.), times.iter().sum::<f64>());
    }
    println!("wrong {wrong}");
}
