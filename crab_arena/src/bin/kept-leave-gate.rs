use anyhow::{Result, ensure};
use crab_core::{
    Rack,
    belief::kept::{Head, LeaveLaw, START},
};
use serde::Deserialize;
use serde_json::json;
use std::{
    fs,
    io::{BufRead, BufReader, BufWriter, Write},
    path::Path,
};

#[derive(Deserialize)]
struct Row {
    test: bool,
    engine: String,
    kind: String,
    game: String,
    seed: u64,
    ply: usize,
    pool: Rack,
    kept: Rack,
}
impl Row {
    fn size(&self) -> usize {
        self.kept.iter().map(|&n| usize::from(n)).sum()
    }
}

// Full-batch Adam, deterministic file order. Parameters are log weights.
#[derive(Default, Clone, Copy)]
struct Weight {
    log: f64,
    mean: f64,
    square: f64,
}
impl Weight {
    fn step(&mut self, gradient: f64, epoch: i32, penalty: f64) -> f64 {
        let g = gradient - penalty * self.log;
        self.mean = 0.9 * self.mean + 0.1 * g;
        self.square = 0.999 * self.square + 0.001 * g * g;
        self.log += 0.07 * (self.mean / (1. - 0.9f64.powi(epoch)))
            / ((self.square / (1. - 0.999f64.powi(epoch))).sqrt() + 1e-8);
        self.log.exp()
    }
}
fn walk(law: &LeaveLaw, row: &Row, mut visit: impl FnMut(usize, usize, [f64; 27])) {
    let (mut last, mut run, mut remaining) = (START, 0, row.size());
    for (tile, &copies) in row.kept.iter().enumerate() {
        for _ in 0..copies {
            visit(last, tile, law.next(last, run, remaining));
            run = if last == tile { run + 1 } else { 1 };
            last = tile;
            remaining -= 1;
        }
    }
}

fn fit(rows: &[&Row]) -> Head {
    let mut head = Head::default();
    let mut bias = [Weight::default(); 27];
    for epoch in 1..=48 {
        let mut grad = [0.; 27];
        for r in rows {
            let expected = LeaveLaw::new(&head, r.pool, r.size()).marginal_counts();
            for i in 0..27 {
                grad[i] += f64::from(r.kept[i]) - expected[i];
            }
        }
        for i in 0..27 {
            head.odds[i] = bias[i].step(grad[i] / rows.len() as f64, epoch, 0.002);
        }
    }
    let mut transition = [[Weight::default(); 27]; 28];
    for epoch in 1..=32 {
        let mut grad = [[0.; 27]; 28];
        for r in rows {
            let law = LeaveLaw::new(&head, r.pool, r.size());
            walk(&law, r, |last, tile, p| {
                grad[last][tile] += 1.;
                for i in 0..27 {
                    grad[last][i] -= p[i];
                }
            });
        }
        for last in 0..28 {
            for t in 0..27 {
                head.transition[last][t] =
                    transition[last][t].step(grad[last][t] / rows.len() as f64, epoch, 0.001);
            }
        }
    }
    head
}
// Enumerate every legal kept multiset on recorded small-pool positions.
// Multiply its likelihood by the analytical marginal of the uniform refill.
fn audit(head: &Head, row: &Row) -> Result<serde_json::Value> {
    let m = row.size();
    let total = row.pool.iter().map(|&n| usize::from(n)).sum::<usize>();
    let law = LeaveLaw::new(head, row.pool, m);
    struct Exact {
        mass: f64,
        mean: [f64; 27],
        leaves: usize,
    }
    fn visit(
        pool: &Rack,
        law: &LeaveLaw,
        remaining: usize,
        last: usize,
        run: usize,
        prefix: &mut Rack,
        mass: f64,
        exact: &mut Exact,
    ) {
        if remaining == 0 {
            exact.mass += mass;
            exact.leaves += 1;
            for (i, &n) in prefix.iter().enumerate() {
                exact.mean[i] += mass * f64::from(n);
            }
            return;
        }
        let p = law.next(last, run, remaining);
        for t in (if last == START { 0 } else { last })..27 {
            if prefix[t] == pool[t] {
                assert_eq!(p[t], 0.);
                continue;
            }
            let suffix: usize = (t..27).map(|j| usize::from(pool[j] - prefix[j])).sum();
            if suffix < remaining {
                assert_eq!(p[t], 0.);
                continue;
            }
            assert!(p[t] > 0.);
            prefix[t] += 1;
            visit(
                pool,
                law,
                remaining - 1,
                t,
                if last == t { run + 1 } else { 1 },
                prefix,
                mass * p[t],
                exact,
            );
            prefix[t] -= 1;
        }
    }
    let mut exact = Exact {
        mass: 0.,
        mean: [0.; 27],
        leaves: 0,
    };
    visit(&row.pool, &law, m, START, 0, &mut [0; 27], 1., &mut exact);
    ensure!((exact.mass - 1.).abs() < 1e-10);
    let expected: [f64; 27] = std::array::from_fn(|t| {
        exact.mean[t]
            + (f64::from(row.pool[t]) - exact.mean[t]) * (7 - m) as f64 / (total - m) as f64
    });
    let mut sum = [0.; 27];
    let mut square = [0.; 27];
    let mut rng = crab_core::player::Rng::new(row.seed ^ row.ply as u64);
    let samples = 100_000;
    for _ in 0..samples {
        let rack = law.sample_rack(7, &mut rng);
        ensure!(rack.iter().sum::<u8>() == 7 && rack.iter().zip(row.pool).all(|(&v, n)| v <= n));
        for (t, &v) in rack.iter().enumerate() {
            sum[t] += f64::from(v);
            square[t] += f64::from(v).powi(2);
        }
    }
    let observed = sum.map(|n| n / f64::from(samples));
    let mut max_z = 0f64;
    for t in 0..27 {
        let se = ((square[t] / f64::from(samples) - observed[t].powi(2)).max(0.)
            / f64::from(samples))
        .sqrt();
        let error = (observed[t] - expected[t]).abs();
        ensure!(error <= 6. * se + 1e-10);
        if se > 0. {
            max_z = max_z.max(error / se);
        }
    }
    Ok(
        json!({"game":row.game,"ply":row.ply,"engine":row.engine,"m":m,"pool":row.pool,"leaves":exact.leaves,
        "law_mass":exact.mass,"expected_rack_counts":expected,"sampled_rack_counts":observed,
        "max_standard_errors":max_z,"samples":samples,"impossible":0}),
    )
}

fn main() -> Result<()> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    let [src, out] = args.as_slice() else {
        anyhow::bail!("kept-leave-gate ROWS.jsonl OUT")
    };
    let out = Path::new(out);
    fs::create_dir_all(out)?;
    let rows: Vec<Row> = BufReader::new(fs::File::open(src)?)
        .lines()
        .map(|s| Ok(serde_json::from_str(&s?)?))
        .collect::<Result<_>>()?;
    let mut scores = BufWriter::new(fs::File::create(out.join("held-out.jsonl"))?);
    let mut models = json!({"schema":"kept-leave-head-v1"});
    for kind in ["placement", "exchange"] {
        let train = rows
            .iter()
            .filter(|r| !r.test && r.kind == kind)
            .collect::<Vec<_>>();
        ensure!(!train.is_empty());
        let head = fit(&train);
        if kind == "placement" {
            let mut audits = Vec::new();
            for engine in ["macondo", "magpie"] {
                for m in 0..7 {
                    let sample = rows
                        .iter()
                        .filter(|r| {
                            r.test
                                && r.kind == kind
                                && r.engine == engine
                                && r.size() == m
                                && r.pool.iter().sum::<u8>() > 7
                        })
                        .min_by_key(|r| r.pool.iter().sum::<u8>())
                        .unwrap();
                    audits.push(audit(&head, sample)?);
                }
            }
            fs::write(
                out.join("sampler.json"),
                serde_json::to_vec_pretty(&audits)?,
            )?;
        }
        let uniform = Head::default();
        for r in rows.iter().filter(|r| r.test && r.kind == kind) {
            let law = LeaveLaw::new(&head, r.pool, r.size());
            let baseline = LeaveLaw::new(&uniform, r.pool, r.size());
            let mut ar = 0.;
            let mut check = 0.;
            walk(&law, r, |_, t, p| ar -= p[t].ln());
            walk(&baseline, r, |_, t, p| check -= p[t].ln());
            let u = baseline.marginal_nll(&r.kept);
            ensure!((u - check).abs() < 1e-10);
            let nll = [u, law.marginal_nll(&r.kept), ar];
            ensure!(nll.iter().all(|v| v.is_finite()));
            writeln!(
                scores,
                "{}",
                json!({"kind":kind,"game":r.game,"seed":r.seed,"engine":r.engine,
                "ply":r.ply,"m":r.size(),"nll":nll})
            )?;
        }
        models[kind] = json!({"odds":head.odds,"transition":head.transition});
    }
    scores.flush()?;
    fs::write(out.join("head.json"), serde_json::to_vec(&models)?)?;
    Ok(())
}
