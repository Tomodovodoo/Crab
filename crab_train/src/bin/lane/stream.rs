use super::{data::Example, stream_data::*, *};
use crab_inference::{
    fixture::Rng,
    lane::{OUTPUT, Observation, decode},
};
use serde_json::json;
use sha2::{Digest, Sha256};

/// Bijective keyed permutation over a power-of-two domain. Cycle walking
/// restricts it to the source's exact length without a RAM shuffle vector.
pub struct Order {
    keys: [usize; 4],
    mask: usize,
    shift: usize,
    n: usize,
}
impl Order {
    pub fn new(n: usize, seed: u64) -> Self {
        assert!(n > 0);
        let mut rng = Rng::new(seed);
        let mask = n.next_power_of_two() - 1;
        Self {
            keys: std::array::from_fn(|_| rng.next() as usize),
            mask,
            shift: (mask.count_ones() as usize).div_ceil(2).max(1),
            n,
        }
    }
    pub fn at(&self, mut x: usize) -> usize {
        assert!(x < self.n);
        loop {
            for k in self.keys {
                x = x.wrapping_add(k) & self.mask;
                x ^= x >> self.shift;
                x = x.wrapping_mul(k.rotate_left(29) | 1) & self.mask;
            }
            if x < self.n {
                return x;
            }
        }
    }
}
const SEED: u64 = 0x47b2981;
fn seed(source: usize, epoch: usize) -> u64 {
    SEED ^ ((source as u64 + 1) << 48) ^ (epoch as u64).wrapping_mul(0x9e3779b97f4a7c15)
}
pub fn census(c: &Corpus) -> Res<()> {
    for (s, index) in c.indices.iter().enumerate() {
        let n = index.len();
        let p = Order::new(n, seed(s, 0));
        let start = Instant::now();
        // Independent coverage witness for the audit only (one bit per ordinal).
        let mut seen = vec![0u8; n.div_ceil(8)];
        let mut digest = Sha256::new();
        let mut transition = [0usize; 16];
        let mut last = None;
        let mut bytes = 0;
        let mut label_sum = 0.;
        for j in 0..n {
            let k = p.at(j);
            let bit = 1 << (k % 8);
            assert_eq!(seen[k / 8] & bit, 0);
            seen[k / 8] |= bit;
            let id = index.get(k);
            let q = k * 4 / n;
            if let Some(prev) = last {
                transition[prev * 4 + q] += 1;
            }
            last = Some(q);
            let rows = c.sample(s, id, j as u64)?;
            bytes += rows.len() * size_of::<Observation>();
            label_sum += rows.iter().map(|r| r.mp as f64).sum::<f64>();
            digest.update((id as u64).to_le_bytes());
        }
        let sec = start.elapsed().as_secs_f64();
        println!(
            "{}",
            json!({"source":NAMES[s],"raw_units":c.raw_counts[s],"eligible_units":n,"source_payload_bytes":c.payload_bytes[s],"encoded_observation_bytes":bytes,"epoch_order_sha256":format!("{:x}",digest.finalize()),"quartile_transitions":transition,"label_sum":label_sum,"seconds":sec,"units_per_sec":n as f64/sec})
        );
    }
    Ok(())
}
struct Item {
    source: usize,
    example: Example,
}
fn append(c: &Corpus, rows: &mut Vec<Item>, source: usize, index: usize, alt: u64) -> Res<()> {
    let id = c.indices[source].get(index);
    rows.extend(
        c.sample(source, id, alt)?
            .into_iter()
            .map(|example| Item { source, example }),
    );
    Ok(())
}
pub(super) struct Cursor {
    cycle: usize,
    pos: usize,
    order: Order,
    population: Order,
    cap: usize,
    source: usize,
}
impl Cursor {
    pub(super) fn new(c: &Corpus, source: usize, narrow: bool) -> Self {
        let n = c.indices[source].len();
        let cap = if narrow && source < 2 { 256.min(n) } else { n };
        Self {
            cycle: 0,
            pos: 0,
            order: Order::new(cap, seed(source, 1)),
            population: Order::new(n, seed(source, 0)),
            cap,
            source,
        }
    }
    pub(super) fn draw(&mut self) -> (usize, u64) {
        if self.pos == self.cap {
            self.pos = 0;
            self.cycle += 1;
            self.order = Order::new(self.cap, seed(self.source, self.cycle + 1));
        }
        let i = self.population.at(self.order.at(self.pos));
        self.pos += 1;
        (i, self.cycle as u64)
    }
}
fn gradient(rows: &[Item], y: &[f32], absolute: &[f32; 6], pair: &[f32; 6]) -> Vec<f32> {
    let mut grad = vec![0.; y.len()];
    let mut prev = None;
    for (i, (r, z)) in rows.iter().zip(y.chunks_exact(OUTPUT)).enumerate() {
        let s = r.source;
        let e = &r.example;
        let p = decode(&e.x, z);
        let a = absolute[s];
        let off = i * OUTPUT;
        for k in 0..41 {
            grad[off + k] = a * 0.2 * (p.bins[k] - e.bins[k]);
        }
        grad[off + 41] = a * (p.expected_mp - e.mp);
        grad[off + 42] = a * 0.1 * ((p.spread - e.spread) / 32.).clamp(-1., 1.);
        if s >= 4 {
            let v = p.expected_mp;
            if let Some((first, t)) = prev.take() {
                let diff = (first - v) - (t - e.mp);
                grad[off - OUTPUT + 41] += pair[s] * diff * first * (1. - first);
                grad[off + 41] -= pair[s] * diff * v * (1. - v);
            } else {
                prev = Some((v, e.mp));
            }
        }
    }
    assert!(prev.is_none());
    grad
}
struct Trainer {
    model: Model,
    opt: crab_inference::lane::Optimizer,
    acc: crab_inference::lane::Accumulator,
    physical: usize,
    inputs: Vec<Observation>,
    seen: [usize; 6],
    steps: usize,
}
impl Trainer {
    fn new(physical: usize, shape: [usize; 2]) -> Res<Self> {
        if !(2..=256).contains(&physical) || physical % 2 != 0 {
            return Err("physical batch must be even, 2..256".into());
        }
        let model = Model::new(shape[0], shape[1], 714)?;
        let opt = model.optimizer()?;
        let acc = model.accumulator()?;
        Ok(Self {
            model,
            opt,
            acc,
            physical,
            inputs: Vec::with_capacity(physical),
            seen: [0; 6],
            steps: 0,
        })
    }
    fn update(
        &mut self,
        rows: &mut [Item],
        absolute: [f32; 6],
        pair: [f32; 6],
        lr: f32,
    ) -> Res<()> {
        // Stable partition leaves each common-deal pair adjacent before singleton rows.
        rows.sort_by_key(|r| usize::from(r.source < 4));
        for chunk in rows.chunks(self.physical) {
            self.inputs.clear();
            self.inputs
                .extend(chunk.iter().map(|r| r.example.x.clone()));
            self.model.accumulate(&mut self.acc, &self.inputs, |y| {
                gradient(chunk, y, &absolute, &pair)
            })?;
        }
        self.model.step(&mut self.opt, &mut self.acc, lr)?;
        self.steps += 1;
        for r in rows {
            self.seen[r.source] += 1;
        }
        Ok(())
    }
}
pub fn probe(c: &Corpus, shape: [usize; 2]) -> Res<()> {
    let mut rows = Vec::new();
    for i in 0..128 {
        append(c, &mut rows, 0, i, 0)?;
    }
    Model::new(32, 1, 714)?.audit_accumulation(
        &rows[..7]
            .iter()
            .map(|r| r.example.x.clone())
            .collect::<Vec<_>>(),
    )?;
    for physical in [8, 16, 32, 64, 128] {
        let mut t = Trainer::new(physical, shape)?;
        let test =
            |t: &mut Trainer, rows: &mut [Item]| t.update(rows, [1. / 128.; 6], [0.; 6], 0.00035);
        test(&mut t, &mut rows)?;
        let start = Instant::now();
        for _ in 0..8 {
            test(&mut t, &mut rows)?;
        }
        t.model.synchronize()?;
        let sec = start.elapsed().as_secs_f64();
        println!(
            "{}",
            json!({"physical":physical,"effective":128,"peak_used_bytes":t.model.pool_peak()?,"examples_per_s":1024./sec})
        );
    }
    Ok(())
}
pub fn train(
    c: &Corpus,
    arm: &str,
    budget: usize,
    effective: usize,
    physical: usize,
    path: &Path,
    shape: [usize; 2],
) -> Res<()> {
    if !matches!(arm, "broad" | "narrow" | "epoch")
        || !matches!(effective, 128 | 256)
        || physical > effective
        || budget == 0
        || path.exists()
        || path.with_extension("receipt.json").exists()
    {
        return Err(
            "expected broad/narrow STEPS or epoch EPOCHS, effective 128/256, and a new output path"
                .into(),
        );
    }
    let mut t = Trainer::new(physical, shape)?;
    let mut cursors: Vec<_> = (0..6).map(|s| Cursor::new(c, s, arm == "narrow")).collect();
    let mut batch = Vec::with_capacity(effective);
    let counts: [usize; 6] = std::array::from_fn(|s| c.indices[s].len());
    let epoch_rows: usize = counts
        .iter()
        .enumerate()
        .map(|(s, n)| n * (1 + usize::from(s >= 4)))
        .sum();
    let start = Instant::now();
    for rep in 0..budget {
        if arm == "epoch" {
            let total = counts.iter().sum::<usize>();
            let order = Order::new(total, seed(6, rep));
            let weights = |n: usize| {
                let absolute = std::array::from_fn(|s| {
                    QUOTA[s] as f32 / 128. * epoch_rows as f32 / counts[s] as f32 / n as f32
                });
                let pair = std::array::from_fn(|s| {
                    24. * QUOTA[s] as f32 / 12. * epoch_rows as f32 / counts[s] as f32 / n as f32
                });
                (absolute, pair)
            };
            for j in 0..total {
                let mut k = order.at(j);
                let mut s = 0;
                while k >= counts[s] {
                    k -= counts[s];
                    s += 1;
                }
                if batch.len() + 1 + usize::from(s >= 4) > effective {
                    let (a, p) = weights(batch.len());
                    t.update(&mut batch, a, p, 0.00035)?;
                    batch.clear();
                }
                append(c, &mut batch, s, k, rep as u64)?;
            }
            if !batch.is_empty() {
                let (a, p) = weights(batch.len());
                t.update(&mut batch, a, p, 0.00035)?;
                batch.clear();
            }
        } else {
            for s in 0..6 {
                for _ in 0..QUOTA[s] * effective / 128 {
                    let (k, alt) = cursors[s].draw();
                    append(c, &mut batch, s, k, alt)?;
                }
            }
            let pair = 24. / (12 * effective / 128) as f32;
            t.update(&mut batch, [1. / effective as f32; 6], [pair; 6], 0.00035)?;
            batch.clear();
        }
    }
    t.model.synchronize()?;
    let sec = start.elapsed().as_secs_f64();
    let tmp = tempfile::NamedTempFile::new_in(path.parent().unwrap())?;
    t.model.save(tmp.path(), Some(&t.opt))?;
    tmp.persist_noclobber(path)?;
    let distinct: [usize; 6] = std::array::from_fn(|s| {
        if arm == "epoch" {
            counts[s]
        } else {
            (t.seen[s] / (1 + usize::from(s >= 4))).min(cursors[s].cap)
        }
    });
    let receipt = json!({
        "arm":arm,"shape":shape,"steps":t.steps,"physical":physical,"effective":effective,
        "examples":t.seen,"distinct_units":distinct,"source_order":NAMES,
        "seconds":sec,"examples_per_s":t.seen.iter().sum::<usize>() as f64/sec,
        "peak_used_bytes":t.model.pool_peak()?,"checkpoint_sha256":data::hash(&fs::read(path)?)
    });
    println!("{receipt}");
    let mut output = tempfile::NamedTempFile::new_in(path.parent().unwrap())?;
    serde_json::to_writer(output.as_file_mut(), &receipt)?;
    output.persist_noclobber(path.with_extension("receipt.json"))?;
    Ok(())
}

// Deal contiguous source ranges round-robin across steps. Every auxiliary ordinal is used
// once per broad pass, and every effective batch has at most the requested number of rows.
pub fn volume(
    c: &Corpus,
    arm: &str,
    epochs: usize,
    effective: usize,
    physical: usize,
    path: &Path,
) -> Res<()> {
    if !matches!(arm, "price" | "broad" | "narrow")
        || !matches!(effective, 128 | 256)
        || epochs == 0
        || physical > effective
        || path.exists()
        || path.with_extension("receipt.json").exists()
    {
        return Err("volume price/broad/narrow EPOCHS 128/256 PHYSICAL NEW_PATH".into());
    }
    let mut trainer = Trainer::new(physical, [256, 3])?;
    let counts: Vec<_> = c.indices.iter().map(Index::len).collect();
    let mut observed: Vec<_> = counts.iter().map(|&n| vec![false; n]).collect();
    let mut cursors: Vec<_> = (0..6).map(|s| Cursor::new(c, s, arm == "narrow")).collect();
    let pair_groups = [effective / 64, effective / 128];
    let steps = counts[..4]
        .iter()
        .sum::<usize>()
        .div_ceil(effective - 2 * pair_groups.iter().sum::<usize>());
    let planned = steps * epochs;
    let limit = if arm == "price" { 12 } else { planned };
    let mut batch = Vec::with_capacity(effective);
    let mut hard_order = Sha256::new();
    let mut warm_seconds = 0.;
    let mut warm_rows = 0;
    let start = Instant::now();
    for step in 0..limit {
        let j = step % steps;
        let mut offset = 0;
        let mut absolute = [0.; 6];
        let mut pair = [0.; 6];
        for s in 0..6 {
            let n = if s < 4 {
                let first = (j + steps - offset % steps) % steps;
                offset += counts[s];
                counts[s].saturating_sub(first).div_ceil(steps)
            } else {
                pair_groups[s - 4]
            };
            let arity = 1 + usize::from(s >= 4);
            // Each source contributes a fixed mass per update regardless of its row count.
            absolute[s] = [0.24, 0.24, 0.08, 0.08, 0.08, 0.04][s] / (arity * n) as f32;
            if s >= 4 {
                pair[s] = [0.16, 0.08][s - 4] / n as f32;
            }
            for _ in 0..n {
                let (k, alt) = cursors[s].draw();
                observed[s][k] = true;
                if s >= 4 {
                    hard_order.update([s as u8]);
                    hard_order.update((c.indices[s].get(k) as u64).to_le_bytes());
                    hard_order.update(alt.to_le_bytes());
                }
                append(c, &mut batch, s, k, alt)?;
            }
        }
        assert!(batch.len() <= effective);
        let warm = (planned / 20).max(1);
        let lr = if step < warm {
            0.00025 * (step + 1) as f32 / warm as f32
        } else {
            0.000025
                + 0.0001125
                    * (1.
                        + (std::f32::consts::PI * (step - warm) as f32
                            / (planned - 1 - warm) as f32)
                            .cos())
        };
        trainer.update(&mut batch, absolute, pair, lr)?;
        batch.clear();
        if step == 1 {
            trainer.model.synchronize()?;
            warm_seconds = start.elapsed().as_secs_f64();
            warm_rows = trainer.seen.iter().sum();
        }
        if (step + 1) % 250 == 0 {
            eprintln!(
                "updates {} elapsed_s {:.2}",
                step + 1,
                start.elapsed().as_secs_f64()
            );
        }
    }
    trainer.model.synchronize()?;
    let seconds = start.elapsed().as_secs_f64();
    let examples = trainer.seen.iter().sum::<usize>();
    let distinct: Vec<_> = observed
        .iter()
        .map(|bits| bits.iter().filter(|v| **v).count())
        .collect();
    let mut receipt = json!({"arm":arm,"parameters":trainer.model.parameters(),"epochs":epochs,"steps_per_epoch":steps,"steps":limit,"physical":physical,"effective":effective,"source_order":NAMES,"examples":trainer.seen,"distinct_units":distinct,"pair_order_sha256":format!("{:x}",hard_order.finalize()),"seconds":seconds,"steady_examples_s":(examples-warm_rows) as f64/(seconds-warm_seconds),"peak_used_bytes":trainer.model.pool_peak()?});
    if arm != "price" {
        assert!((0..6).all(|s| distinct[s] == cursors[s].cap));
        let tmp = tempfile::NamedTempFile::new_in(path.parent().unwrap())?;
        trainer.model.save(tmp.path(), Some(&trainer.opt))?;
        tmp.persist_noclobber(path)?;
        receipt["checkpoint_sha256"] = json!(data::hash(&fs::read(path)?));
        let mut output = tempfile::NamedTempFile::new_in(path.parent().unwrap())?;
        serde_json::to_writer(output.as_file_mut(), &receipt)?;
        output.persist_noclobber(path.with_extension("receipt.json"))?;
    }
    println!("{receipt}");
    Ok(())
}
