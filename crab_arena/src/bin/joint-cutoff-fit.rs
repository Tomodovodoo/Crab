use anyhow::{Context, Result, ensure};
use crab_arena::{factual, joint_shard::Shard};
use crab_core::movegen::{Kwg, Prepared};
use crab_inference::{
    joint_cutoff::{Conditioning, JointModel, private_inputs, target},
    searched_reply::Query,
    spatial::Precision,
};
use rand::{SeedableRng, seq::SliceRandom};
use serde_json::{Value, json};
use std::{
    collections::{BTreeMap, HashSet},
    fs,
    io::{BufRead, BufReader},
    path::Path,
    time::Instant,
};

struct Row {
    id: crab_arena::joint_shard::Identity,
    next: u8,
    cells: [[u32; 3]; 225],
    private: [f32; 93],
    target: [f32; 3],
}
struct Frame {
    rows: Vec<Row>,
    pairs: Vec<[usize; 2]>,
    singletons: usize,
    roots: usize,
    seeds: HashSet<u64>,
}
impl Frame {
    fn read(kwg: &Kwg, dir: &Path, sidecar: &Path, split: &str) -> Result<Self> {
        let shard = Shard::open(dir, split)?;
        let source = factual::digest(&dir.join("manifest.json"))?;
        let mut files = if sidecar.is_dir() {
            fs::read_dir(sidecar)?
                .map(|e| e.map(|f| f.path()))
                .collect::<std::io::Result<Vec<_>>>()?
        } else {
            vec![sidecar.to_owned()]
        };
        if sidecar.is_dir() {
            files.retain(|p| p.extension().is_some_and(|ext| ext == "jsonl"));
        }
        files.sort();
        let mut previous = None;
        let mut rows = Vec::new();
        let mut seeds = HashSet::new();
        let mut groups = BTreeMap::new();
        for sidecar in files {
            let mut lines = BufReader::new(fs::File::open(sidecar)?).lines();
            let m: Value = serde_json::from_str(&lines.next().context("missing label header")??)?;
            ensure!(
                m["schema"] == "joint-common-refills-v1"
                    && m["partition"] == split
                    && m["source_manifest_sha256"] == source
                    && m["graph"] == factual::GRAPH
                    && m["leaves"]
                        == "8ff8db0d2eacf3482041e6dd51957bdc0ccc777184f91ea29d868c253c45fa03",
                "sidecar mismatch"
            );
            let integer = |key: &str| -> Result<usize> {
                Ok(m[key].as_u64().context("integer field")?.try_into()?)
            };
            let first = integer("first")?;
            let count = integer("count")?;
            let draws = integer("draws")?;
            ensure!(
                (2..=4096).contains(&draws)
                    && draws % 2 == 0
                    && count > 0
                    && first
                        .checked_add(count)
                        .is_some_and(|n| n <= shard.rows().len())
            );
            let salt = m["salt"].as_u64().context("missing teacher seed")?;
            if let Some((end, d, s)) = previous {
                ensure!(
                    first == end && (draws, salt) == (d, s),
                    "noncontiguous or incompatible label shards"
                );
            }
            previous = Some((first + count, draws, salt));
            let before = rows.len();
            rows.reserve(count);
            for (j, line) in lines.enumerate() {
                ensure!(j < count, "trailing labels");
                let prefix: Vec<[i64; 4]> = serde_json::from_str(&line?)?;
                let counts = m["prefix_draws"]
                    .as_array()
                    .context("missing prefix counts")?;
                ensure!(
                    prefix.len() == counts.len()
                        && counts.last().and_then(|v| v.as_u64()) == Some(draws as u64)
                );
                let q = prefix.last().context("missing full draw sums")?;
                ensure!(q[2..].iter().all(|&v| (0..=draws as i64).contains(&v)));
                let ex = shard.get(first + j);
                let id = ex.id;
                seeds.insert(id.seed);
                let siblings = groups
                    .entry((id.seed, id.leg, id.seat, id.ply, id.deal))
                    .or_insert_with(BTreeMap::new);
                ensure!(
                    siblings.insert(id.rank, rows.len()).is_none(),
                    "duplicate sibling"
                );
                rows.push(Row {
                    id,
                    next: ex.leaf.next,
                    cells: Query::public_cells(&Prepared::new(kwg, &ex.leaf.board), &ex.leaf.board),
                    private: private_inputs(&ex.leaf),
                    target: target(
                        &ex.leaf,
                        (q[0] + q[1]) as f64 / draws as f64,
                        (q[2] + q[3]) as f64 / (2 * draws) as f64,
                    ),
                });
            }
            ensure!(rows.len() - before == count);
        }
        let mut pairs = Vec::new();
        let mut singletons = 0;
        for group in groups.values() {
            if group.len() > 1
                && let Some(&leader) = group.get(&0)
            {
                for (_, &j) in group.range(1..) {
                    ensure!(rows[j].next == rows[leader].next, "mixed sibling horizons");
                    pairs.push([leader, j]);
                }
            } else if split == "train" {
                // Both copies have identical targets and predictions, so the gap
                // derivative vanishes. These rows still supervise absolute MP.
                for &j in group.values() {
                    pairs.push([j, j]);
                    singletons += 1;
                }
            }
        }
        ensure!(!pairs.is_empty(), "frame has no matched sibling pairs");
        let roots = groups
            .keys()
            .map(|&(seed, leg, seat, ply, _)| (seed, leg, seat, ply))
            .collect::<HashSet<_>>()
            .len();
        Ok(Self {
            rows,
            pairs,
            singletons,
            seeds,
            roots,
        })
    }
    fn batch(&self, pairs: &[usize]) -> Batch {
        let mut b = Batch::default();
        let mut unique = BTreeMap::new();
        for &p in pairs {
            for j in self.pairs[p] {
                let row = &self.rows[j];
                let index = *unique.entry(j).or_insert_with(|| {
                    let i = b.cells.len() as i32;
                    b.cells.push(row.cells);
                    i
                });
                b.index.push(index);
                b.private.push(row.private);
                b.labels.push(row.target);
            }
        }
        b
    }
}
#[derive(Default)]
struct Batch {
    cells: Vec<[[u32; 3]; 225]>,
    index: Vec<i32>,
    private: Vec<[f32; 93]>,
    labels: Vec<[f32; 3]>,
}
fn sigmoid(x: f32) -> f64 {
    1. / (1. + (-f64::from(x)).exp())
}
fn grade_rows(frame: &Frame, model: &JointModel) -> Result<()> {
    for rows in frame.rows.chunks(64) {
        let cells = rows.iter().map(|r| r.cells).collect::<Vec<_>>();
        let private = rows.iter().map(|r| r.private).collect::<Vec<_>>();
        let indices = (0..rows.len() as i32).collect::<Vec<_>>();
        let outputs = model
            .predict(&cells, &indices, &private)
            .map_err(anyhow::Error::msg)?;
        ensure!(outputs.len() == 2 * rows.len() && outputs.iter().all(|x| x.is_finite()));
        for (r, y) in rows.iter().zip(outputs.chunks_exact(2)) {
            let id = r.id;
            println!(
                "{}",
                json!({"record":"leaf","seed":id.seed,"leg":id.leg,"seat":id.seat,
                "ply":id.ply,"deal":id.deal,"rank":id.rank,"source":id.source,"ordinal":id.ordinal,
                "root_is_next":r.next==0,"native_next_mp":sigmoid(r.target[2]),
                "selected_next_mp":sigmoid(r.target[2]+y[1]),"settled_next_mp":r.target[1],
                "predicted_spread_residual_points":32.*y[0],"settled_spread_residual_points":32.*r.target[0]})
            );
        }
    }
    Ok(())
}
fn grade(frame: &Frame, model: Option<&JointModel>, batch: usize, per_pair: bool) -> Result<Value> {
    let mut sums = [0.; 3];
    let order: Vec<_> = (0..frame.pairs.len()).collect();
    for ids in order.chunks(batch) {
        let b = frame.batch(ids);
        let outputs = if let Some(model) = model {
            model
                .predict(&b.cells, &b.index, &b.private)
                .map_err(anyhow::Error::msg)?
        } else {
            vec![0.; 4 * ids.len()]
        };
        ensure!(outputs.iter().all(|x| x.is_finite()));
        for ((pred, labels), &pair) in outputs
            .chunks_exact(4)
            .zip(b.labels.chunks_exact(2))
            .zip(ids)
        {
            let margin_diff = 32. * f64::from(pred[0] - pred[2] - (labels[0][0] - labels[1][0]));
            let p = [
                sigmoid(pred[1] + labels[0][2]),
                sigmoid(pred[3] + labels[1][2]),
            ];
            let actual = [f64::from(labels[0][1]), f64::from(labels[1][1])];
            let gap_error = p[0] - p[1] - (actual[0] - actual[1]);
            sums[0] += margin_diff.powi(2);
            sums[1] += gap_error.powi(2);
            // Siblings have the same next seat. Ties select rank zero.
            // Selection uses root MP, which reverses at odd rollout depth.
            let root_is_next = frame.rows[frame.pairs[pair][0]].next == 0;
            let chosen = usize::from(if root_is_next {
                p[1] > p[0]
            } else {
                p[1] < p[0]
            });
            sums[2] += if root_is_next {
                actual[0].max(actual[1]) - actual[chosen]
            } else {
                actual[chosen] - actual[0].min(actual[1])
            };
            if per_pair {
                let id = frame.rows[frame.pairs[pair][1]].id;
                println!(
                    "{}",
                    json!({"seed":id.seed,"leg":id.leg,"seat":id.seat,"ply":id.ply,
                    "deal":id.deal,"rank":id.rank,"arm":if model.is_some() {"selected"} else {"native"},
                    "next_player_mp":p,"settled_next_player_mp":actual,"root_is_next":root_is_next,
                    "selected_sibling":chosen,"mp_gap_error":gap_error,"spread_gap_error":margin_diff})
                );
            }
        }
    }
    let n = order.len() as f64;
    Ok(
        json!({"pairs":order.len(),"spread_gap_rmse_points":(sums[0]/n).sqrt(),"mp_gap_mse":sums[1]/n,
        "regret_mp_per_100":100.*sums[2]/n}),
    )
}
fn main() -> Result<()> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    if let [cmd, graph, dir, labels, checkpoint] = args.as_slice()
        && cmd == "evaluate"
    {
        ensure!(factual::digest(Path::new(graph))? == factual::GRAPH);
        let kwg = Kwg::from_bytes(&fs::read(graph)?).map_err(anyhow::Error::msg)?;
        let frame = Frame::read(&kwg, dir.as_ref(), labels.as_ref(), "dev")?;
        let model =
            JointModel::load(checkpoint.as_ref(), Precision::F16).map_err(anyhow::Error::msg)?;
        grade_rows(&frame, &model)?;
        let native = grade(&frame, None, 32, true)?;
        let selected = grade(&frame, Some(&model), 32, true)?;
        println!(
            "{}",
            json!({"native":native,"selected":selected,"roots":frame.roots,
            "seeds":frame.seeds.len(),"checkpoint_sha256":factual::digest(checkpoint.as_ref())?})
        );
        return Ok(());
    }
    let [
        graph,
        train_dir,
        train_labels,
        dev_dir,
        dev_labels,
        conditioning,
        spec,
        epochs,
        pair_batch,
        seed,
        lr,
        budget,
        checkpoint,
    ] = args.as_slice()
    else {
        anyhow::bail!(
            "joint-cutoff-fit KWG TRAIN_SHARD TRAIN_LABELS DEV_SHARD DEV_LABELS attention|film SPEC MAX_EPOCHS PAIRS_PER_STEP SEED LR SECONDS NEW_CHECKPOINT"
        );
    };
    ensure!(
        factual::digest(Path::new(graph))? == factual::GRAPH && !Path::new(checkpoint).exists()
    );
    let kwg = Kwg::from_bytes(&fs::read(graph)?).map_err(anyhow::Error::msg)?;
    let train = Frame::read(&kwg, train_dir.as_ref(), train_labels.as_ref(), "train")?;
    let dev = Frame::read(&kwg, dev_dir.as_ref(), dev_labels.as_ref(), "dev")?;
    ensure!(
        train.seeds.is_disjoint(&dev.seeds),
        "physical game seed overlap"
    );
    let mode = match conditioning.as_str() {
        "film" => Conditioning::Film,
        "attention" => Conditioning::Attention,
        _ => anyhow::bail!("unknown conditioning"),
    };
    let epochs: usize = epochs.parse()?;
    let batch: usize = pair_batch.parse()?;
    let seed: u64 = seed.parse()?;
    let lr: f32 = lr.parse()?;
    let budget = std::time::Duration::from_secs(budget.parse()?);
    ensure!(!budget.is_zero());
    ensure!(epochs >= 2 && (1..=256).contains(&batch) && lr > 0. && lr.is_finite());
    let mut net = JointModel::new(spec, mode, seed, Precision::F16).map_err(anyhow::Error::msg)?;
    let mut rng = rand::rngs::StdRng::seed_from_u64(seed);
    let mut order: Vec<_> = (0..train.pairs.len()).collect();
    println!(
        "{}",
        json!({"native":grade(&dev,None,batch,false)?,"parameters":net.parameters(),
        "train_rows":train.rows.len(),"train_roots":train.roots,"train_pairs":order.len()-train.singletons,"absolute_only_rows":train.singletons,"train_seeds":train.seeds.len(),"dev_seeds":dev.seeds.len(),"spec":spec,"mode":conditioning,"seed":seed})
    );
    let mut best = f64::INFINITY;
    let clock = Instant::now();
    for epoch in 1..=epochs {
        let start = Instant::now();
        let unix = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)?
            .as_secs_f64();
        order.shuffle(&mut rng);
        for ids in order.chunks(batch) {
            if clock.elapsed() >= budget {
                println!(
                    "{}",
                    json!({"budget_expired_during_epoch":epoch,"elapsed_s":clock.elapsed().as_secs_f64()})
                );
                return Ok(());
            }
            let b = train.batch(ids);
            net.train(&b.cells, &b.index, &b.private, &b.labels, lr)
                .map_err(anyhow::Error::msg)?;
        }
        net.synchronize().map_err(anyhow::Error::msg)?;
        let seconds = start.elapsed().as_secs_f64();
        let val = grade(&dev, Some(&net), batch, false)?;
        let score = val["mp_gap_mse"].as_f64().context("nonfinite validation")?;
        let within_budget = clock.elapsed() < budget;
        if within_budget && score < best {
            net.save(checkpoint.as_ref()).map_err(anyhow::Error::msg)?;
            best = score;
        }
        println!(
            "{}",
            json!({"epoch":epoch,"unix_start":unix,"training_seconds":seconds,"within_budget":within_budget,"elapsed_s":clock.elapsed().as_secs_f64(),
            "examples_per_second":2.*order.len() as f64/seconds,"validation":val})
        );
    }
    Ok(())
}
