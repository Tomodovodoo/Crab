//! Compare rollout budgets on matched four-action, four-ply calibration records.
//! One half of the worlds chooses a move. The other half grades it.
use anyhow::{Context, Result, ensure};
use rand::{Rng, SeedableRng, rngs::StdRng, seq::SliceRandom};
use serde::Deserialize;
use serde_json::json;
use std::collections::BTreeMap;
use std::io::{BufRead, BufReader};
use std::{env, fs::File};

const BASE: usize = 2;
type Measures = [f64; 3]; // match points, final spread, evaluated continuation plies

#[derive(Clone, Copy, Deserialize)]
struct Branch {
    spread: i32,
    corrected: f64,
    terminal: i32,
    terminal_ply: u32,
    world_seed: u64,
    row: usize,
}
#[derive(Deserialize)]
struct Input {
    game: String,
    ply: u32,
    seed: u64,
    world: usize,
    pick: usize,
    #[serde(flatten)]
    b: Branch,
}

/// With eight worlds use every order of the four used for selection. For
/// larger budgets use paired complementary splits to keep the work bounded.
fn world_orders(n: usize) -> Vec<Vec<usize>> {
    if n == 8 {
        let mut orders = Vec::new();
        for a in 0..n {
            for b in 0..n {
                for c in 0..n {
                    for d in 0..n {
                        let mut order = vec![a, b, c, d];
                        let used = order.iter().fold(0u8, |m, i| m | (1 << i));
                        if used.count_ones() == 4 {
                            order.extend((0..n).filter(|w| used & (1 << w) == 0));
                            orders.push(order);
                        }
                    }
                }
            }
        }
        return orders;
    }
    let mut rng = StdRng::seed_from_u64(1729);
    let mut orders = Vec::new();
    for _ in 0..512 {
        let mut order: Vec<_> = (0..n).collect();
        order.shuffle(&mut rng);
        orders.push(order.clone());
        order.rotate_left(n / 2);
        orders.push(order);
    }
    orders
}

fn grade(worlds: &[[Branch; 4]], orders: &[Vec<usize>]) -> [Measures; 6] {
    let mut totals = [[0.0; 3]; 6];
    let full = worlds.len() / 2;
    let half = full / 2;
    let middle = full * 3 / 4;
    for order in orders {
        let (search, heldout) = order.split_at(full);
        let mut estimates = [[0.0; 4]; 6];
        for (k, &w) in search.iter().enumerate() {
            for (j, branch) in worlds[w].iter().enumerate() {
                let t = f64::from(branch.terminal);
                let h = branch.corrected;
                let long = f64::from(branch.terminal_ply - 1);
                let short = long.min(3.0); // the root move counts as ply one
                estimates[1][j] += h / full as f64;
                estimates[3][j] += h / full as f64;
                totals[1][2] += short;
                if k < half {
                    estimates[2][j] += t / half as f64;
                    estimates[3][j] += (t - h) / half as f64;
                    totals[2][2] += long;
                    totals[3][2] += long;
                } else {
                    totals[3][2] += short;
                }
                if k < middle {
                    estimates[4][j] += t / middle as f64;
                    totals[4][2] += long;
                }
                estimates[5][j] += t / full as f64;
                totals[5][2] += long;
            }
        }
        for (i, scores) in estimates.iter().enumerate() {
            let mut selected = 0;
            for j in 1..4 {
                if scores[j] > scores[selected] {
                    selected = j;
                }
            }
            for &w in heldout {
                let branch = worlds[w][selected];
                let v = branch.spread + branch.terminal;
                let points = if v > 0 {
                    1.
                } else if v == 0 {
                    0.5
                } else {
                    0.
                };
                totals[i][0] += points / heldout.len() as f64;
                totals[i][1] += f64::from(v) / heldout.len() as f64;
            }
        }
    }
    for m in &mut totals {
        for v in m {
            *v /= orders.len() as f64;
        }
    }
    totals
}
fn main() -> Result<()> {
    let path = env::args()
        .nth(1)
        .context("usage: world_budget terminal-256r-8w.jsonl")?;
    let mut roots: BTreeMap<_, Vec<[Option<Branch>; 4]>> = BTreeMap::new();
    for line in BufReader::new(File::open(path)?).lines() {
        let r: Input = serde_json::from_str(&line?)?;
        ensure!(
            r.pick < 4 && r.b.terminal_ply >= 1 && r.b.corrected.is_finite(),
            "invalid branch"
        );
        let root = roots.entry((r.seed, r.game, r.ply)).or_default();
        if r.world >= root.len() {
            root.resize(r.world + 1, [None; 4]);
        }
        ensure!(
            root[r.world][r.pick].replace(r.b).is_none(),
            "duplicate branch"
        );
    }
    let n = roots.len();
    ensure!(n > 0, "empty input");
    let nw = roots.values().next().unwrap().len();
    ensure!(
        nw >= 8 && nw % 8 == 0,
        "world count must be a multiple of eight"
    );
    let orders = world_orders(nw);
    let full = nw / 2;
    let (half, middle) = (full / 2, full * 3 / 4);
    let methods = [
        "prior".into(),
        format!("cutoff{full}"),
        format!("terminal{half}"),
        format!("corrected{full}_terminal{half}"),
        format!("terminal{middle}"),
        format!("terminal{full}"),
    ];
    let mut seeds: BTreeMap<u64, (usize, [Measures; 6])> = BTreeMap::new();
    for ((seed, _, _), rows) in roots {
        ensure!(
            rows.len() == nw && rows.iter().flatten().all(Option::is_some),
            "incomplete root"
        );
        let worlds: Vec<_> = rows.into_iter().map(|w| w.map(Option::unwrap)).collect();
        let spread = worlds[0][0].spread;
        for (w, row) in worlds.iter().enumerate() {
            ensure!(
                worlds[..w]
                    .iter()
                    .all(|prev| prev[0].world_seed != row[0].world_seed),
                "duplicate world seed"
            );
            for (j, x) in row.iter().enumerate() {
                ensure!(
                    x.spread == spread
                        && x.world_seed == row[0].world_seed
                        && x.row == worlds[0][j].row
                        && row[..j].iter().all(|v| v.row != x.row),
                    "inconsistent matched quartet"
                );
            }
        }
        let (count, sum) = seeds.entry(seed).or_insert((0, [[0.; 3]; 6]));
        *count += 1;
        for (out, m) in sum.iter_mut().zip(grade(&worlds, &orders)) {
            for (o, v) in out.iter_mut().zip(m) {
                *o += v;
            }
        }
    }
    let groups: Vec<_> = seeds.into_values().collect();
    let mut results = Vec::new();
    for (i, name) in methods.iter().enumerate() {
        let mean: Measures =
            std::array::from_fn(|k| groups.iter().map(|(_, g)| g[i][k]).sum::<f64>() / n as f64);
        let mut rng = StdRng::seed_from_u64(233);
        let mut deltas = Vec::new();
        for _ in 0..10_000 {
            let (mut roots, mut diff) = (0, 0.0);
            for _ in &groups {
                let (count, g) = &groups[rng.gen_range(0..groups.len())];
                roots += count;
                diff += g[i][0] - g[BASE][0];
            }
            deltas.push(diff / roots as f64);
        }
        deltas.sort_unstable_by(f64::total_cmp);
        results.push(json!({"method":name,"heldout_match_points":mean[0],"heldout_spread":mean[1],"continuation_plies":mean[2],"match_points_difference_vs_base_95pct":[deltas[249],deltas[9749]]}));
    }
    println!(
        "{}",
        serde_json::to_string_pretty(
            &json!({"roots":n,"paired_seeds":groups.len(),"worlds":nw,"selection_splits":orders.len(),"base":methods[BASE],"methods":results})
        )?
    );
    Ok(())
}
