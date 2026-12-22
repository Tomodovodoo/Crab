//! Read producer-format greedy leaves and price the complete two-slot scorer.
use anyhow::{Result, ensure};
use crab_arena::{
    factual,
    greedy_leaf::{ROW_BYTES, Row},
};
use crab_core::movegen::{Kwg, Prepared};
use crab_inference::lane::greedy_leaf::{Leaf, LeafModel, LeafScorer, Network};
use serde_json::{Value, json};
use std::{
    fs,
    io::{BufReader, Write},
    path::Path,
    time::Instant,
};

#[path = "greedy_leaf_net/corpus.rs"]
mod corpus;
#[path = "greedy_leaf_net/data.rs"]
mod data;
#[path = "greedy_leaf_net/fit.rs"]
mod fit;
#[path = "shared/gpu_samples.rs"]
mod gpu_samples;
#[path = "greedy_leaf_net/judge.rs"]
mod judge;
#[path = "greedy_leaf_net/precision.rs"]
mod precision;
#[path = "greedy_leaf_net/probe.rs"]
mod probe;
#[path = "greedy_leaf_net/rolling.rs"]
mod rolling;
#[path = "greedy_leaf_net/slot_parity.rs"]
mod slot_parity;
#[path = "greedy_leaf_net/smoke.rs"]
mod smoke;
fn gpu<T>(v: Result<T, String>) -> Result<T> {
    v.map_err(anyhow::Error::msg)
}
fn rows(dir: &Path) -> Result<Vec<Row>> {
    let meta: Value = serde_json::from_slice(&fs::read(dir.join("receipt.json"))?)?;
    ensure!(meta["schema"] == "greedy-leaf-v1");
    for name in ["fields.json", "cells.bin"] {
        ensure!(meta["files"][name]["sha256"] == factual::digest(&dir.join(name))?);
    }
    let path = dir.join("cells.bin");
    let length = usize::try_from(path.metadata()?.len())?;
    ensure!(length > 0 && length % ROW_BYTES == 0);
    let mut r = BufReader::new(fs::File::open(path)?);
    (0..length / ROW_BYTES).map(|_| Row::read(&mut r)).collect()
}
fn make(row: &Row, board: &Prepared) -> Leaf {
    let x = &row.input;
    Leaf::from_prepared(
        &x.board,
        board,
        &x.kept,
        &x.unassigned,
        x.margin,
        x.bag,
        x.scoreless,
        row.native_mp,
        row.native_spread,
    )
}
fn bench(k: &Path, dir: &Path, out: &Path, axial: bool, half: bool) -> Result<()> {
    ensure!(factual::digest(k)? == factual::GRAPH);
    let lex = gpu(Kwg::from_bytes(&fs::read(k)?))?;
    let data = rows(dir)?;
    let nonempty: Vec<_> = data
        .iter()
        .filter(|r| r.input.bag > 0 && r.flags & 1 == 0)
        .take(2048)
        .collect();
    ensure!(!nonempty.is_empty());
    let prepared: Vec<_> = nonempty
        .iter()
        .map(|r| Prepared::new(&lex, &r.input.board))
        .collect();
    let mut report = vec![];
    let sizes = if axial {
        vec![(96, 2), (96, 4), (128, 4), (160, 8), (192, 10)]
    } else {
        vec![(768, 0), (1024, 0), (1152, 0)]
    };
    for (width, blocks) in sizes {
        for &batch in if axial {
            &[128usize, 512, 2048][..]
        } else {
            &[128][..]
        } {
            let mut model = if axial {
                gpu(Network::axial(width, blocks, 81923))?
            } else {
                Network::from(gpu(LeafModel::new(width, 81923))?)
            };
            let (spatial, head, macs) = model.cost();
            let parameters = spatial + head;
            gpu(model.random_benchmark_head(99713))?;
            if axial && !half && batch == 128 {
                let (calls, seconds) = gpu(model.gemm_reference(batch, width))?;
                let macs = (batch * 225 * width * 10 * width) as f64 * calls as f64;
                let row = json!({"kind":"gemm","m":batch*225,"k":width,"n":10*width,"calls":calls,"seconds":seconds,"macs_per_s":macs/seconds});
                println!("{row}");
                report.push(row);
            }
            let mut scorer = gpu(LeafScorer::with_half_trunk(model, batch, half))?;
            let mut forecasts = Vec::new();
            let mut count = 0usize;
            let mut max_parity = 0f32;
            for iteration in 0..4 {
                forecasts.clear();
                let start = Instant::now();
                let mut batches = if iteration == 0 { 4 } else { usize::MAX };
                let mut submitted = [Instant::now(); 2];
                let mut latencies = Vec::new();
                let mut anchors: [Vec<f32>; 2] = [Vec::new(), Vec::new()];
                let mut wave = 0;
                loop {
                    if wave >= batches.saturating_add(2) {
                        break;
                    }
                    if iteration > 0
                        && batches == usize::MAX
                        && start.elapsed().as_secs_f64() >= 2.5
                        && wave >= 4
                    {
                        batches = wave;
                    }
                    let id = wave % 2;
                    if wave >= 2 {
                        let offset = forecasts.len();
                        gpu(scorer.collect(id, &mut forecasts))?;
                        latencies.push(submitted[id].elapsed().as_secs_f64() * 1000.);
                        for (f, &a) in forecasts[offset..].iter().zip(&anchors[id]) {
                            max_parity = max_parity.max((f.mp - a).abs());
                        }
                    }
                    if wave < batches {
                        submitted[id] = Instant::now();
                        let leaves: Vec<_> = (0..batch)
                            .map(|i| {
                                let index = (wave * batch + i) % nonempty.len();
                                make(nonempty[index], &prepared[index])
                            })
                            .collect();
                        anchors[id] = leaves.iter().map(Leaf::native_mp).collect();
                        gpu(scorer.submit(id, &leaves))?;
                    }
                    wave += 1;
                }
                let seconds = start.elapsed().as_secs_f64();
                count += forecasts.len();
                ensure!(forecasts.len() == batches * batch && max_parity > 0.);
                ensure!(
                    forecasts
                        .iter()
                        .all(|f| (f.win + f.draw + f.loss - 1.).abs() < 1e-5
                            && (f.spread_bins.iter().sum::<f32>() - 1.).abs() < 1e-5)
                );
                if iteration > 0 {
                    latencies.sort_by(f64::total_cmp);
                    let row = json!({"width":width,"parameters":parameters,"repetition":iteration,"leaves":forecasts.len(),"seconds":seconds,"leaves_per_s":forecasts.len() as f64/seconds,"max_random_head_mp_change":max_parity,"spatial_parameters":spatial,"head_parameters":head,"macs_per_leaf":macs,"blocks":blocks,"batch":batch,"tile":scorer.tile(),"macs_per_s":macs as f64*forecasts.len() as f64/seconds,"mean_service_ms":seconds*1000./batches as f64,"p50_queued_latency_ms":latencies[latencies.len()/2],"p95_queued_latency_ms":latencies[latencies.len()*95/100]});
                    println!("{row}");
                    report.push(row);
                }
            }
            ensure!(count > 0);
        }
    }
    fs::File::create_new(out)?.write_all(&serde_json::to_vec(&json!({"schema":"greedy-leaf-throughput-v1","half_trunk":half,"shard":factual::digest(&dir.join("receipt.json"))?,"measurements":report}))?)?;
    Ok(())
}
fn main() -> Result<()> {
    let args = std::env::args().skip(1).collect::<Vec<_>>();
    match args.as_slice() {
        [cmd, index, net, out] if cmd == "slot-parity" => {
            slot_parity::run(index.as_ref(), net.as_ref(), out.as_ref())
        }
        [cmd, width, blocks, out] if cmd == "price-checkpoint" => {
            let mut model = gpu(Network::axial(width.parse()?, blocks.parse()?, 81923))?;
            gpu(model.random_benchmark_head(99713))?;
            let initial = gpu(model.optimizer())?;
            gpu(model.save_ema(&initial, out.as_ref()))
        }
        [cmd, index, net, out] if cmd == "half-parity" => {
            precision::parity(index.as_ref(), net.as_ref(), out.as_ref())
        }
        [cmd, out] if cmd == "gemm-precision" => {
            let model = gpu(Network::axial(96, 2, 81923))?;
            let mut table = vec![];
            for width in [96, 128, 160, 192] {
                for i in 0..3 {
                    for fp16 in [i % 2 == 1, i % 2 == 0] {
                        let (calls, seconds) = gpu(model.gemm_precision_reference(128, width, fp16))?;
                        let tmac =
                            (128 * 225 * width * width * 10) as f64 * calls as f64 / seconds / 1e12;
                        let row = json!({"m":28800,"k":width,"n":10*width,"output_and_compute_bits":if fp16{16}else{32},"calls":calls,"seconds":seconds,"tmac_s":tmac,"repetition":i});
                        println!("{row}");
                        table.push(row);
                    }
                }
            }
            rolling::record(out.as_ref(), &json!(table))
        }
        [cmd, index, selection, grade, selected, out] if cmd == "deal-curve" => {
            let idx = data::jsonfile(index.as_ref())?;
            rolling::record(
                out.as_ref(),
                &judge::Judge::deal_curve(
                    &idx,
                    selection.as_ref(),
                    grade.as_ref(),
                    selected.as_ref(),
                )?,
            )
        }
        [cmd, index, selection, grade, out] if cmd == "menu-opportunity" => {
            let idx = data::jsonfile(index.as_ref())?;
            rolling::record(
                out.as_ref(),
                &judge::Judge::opportunity(&idx, selection.as_ref(), grade.as_ref())?,
            )
        }
        [cmd, index, checkpoint, out] if cmd == "check-policies" => {
            let idx = data::jsonfile(index.as_ref())?;
            rolling::record(
                out.as_ref(),
                &judge::Judge::check_policies(&idx, checkpoint.as_ref())?,
            )
        }
        [cmd, index, arm, out] if cmd == "probe-audit" => {
            probe::audit(index.as_ref(), arm, out.as_ref())
        }
        [cmd, train, dev, arm, out] if cmd == "pilot-price" => {
            let index: corpus::Index = data::jsonfile(train.as_ref())?;
            ensure!(
                index.split == "pilot",
                "pilot price requires the labeled pilot"
            );
            fit::warm(train.as_ref(), dev.as_ref(), arm, out.as_ref(), 2)
        }
        [cmd, k, cache, runs] if cmd == "follow" => {
            rolling::run(k.as_ref(), cache.as_ref(), runs.as_ref())
        }
        [cmd, k, dir, out] if cmd == "measure-fit" => {
            smoke::measure(k.as_ref(), dir.as_ref(), out.as_ref())
        }
        [cmd, train, dev, selection, grade, arm, out] if cmd == "fit" => fit::run(
            train.as_ref(),
            dev.as_ref(),
            selection.as_ref(),
            grade.as_ref(),
            arm,
            out.as_ref(),
        ),
        [cmd, k, dir, out] if cmd == "smoke" => smoke::run(k.as_ref(), dir.as_ref(), out.as_ref()),
        [cmd, k, source, cache, split, out] if cmd == "prepare" => {
            corpus::prepare(
                k.as_ref(),
                source.as_ref(),
                cache.as_ref(),
                split,
                out.as_ref(),
            )?;
            Ok(())
        }
        [cmd, k, c, out] if cmd == "pilot-signoff" || cmd == "dev-parity" => {
            data::step_zero(k.as_ref(), c.as_ref(), out.as_ref(), cmd == "pilot-signoff")
        }
        [cmd, k, d, out] if matches!(cmd.as_str(), "bench" | "bench-axial" | "bench-half") => {
            bench(
                k.as_ref(),
                d.as_ref(),
                out.as_ref(),
                cmd != "bench",
                cmd == "bench-half",
            )
        }
        _ => anyhow::bail!(
            "expected slot-parity DEV_INDEX EMA RECEIPT | price-checkpoint WIDTH BLOCKS OUTPUT | gemm-precision OUTPUT | half-parity DEV_INDEX EMA RECEIPT | bench-half KWG SELECTION_SHARD OUTPUT | deal-curve DEV_INDEX SELECTION_CATALOG GRADE_CATALOG SELECTED RECEIPT | menu-opportunity DEV_INDEX SELECTION_CATALOG GRADE_CATALOG RECEIPT | check-policies DEV_INDEX EMA RECEIPT | probe-audit PILOT_INDEX ARM OUTPUT | pilot-price PILOT_INDEX DEV_INDEX ARM OUT_DIR | follow KWG PRODUCER_CACHE RUN_DIR | bench[-axial] KWG SELECTION_SHARD OUTPUT | smoke/measure-fit KWG TRAIN_SHARD OUT_DIR | dev-parity/pilot-signoff KWG CATALOG OUTPUT | prepare KWG CATALOG CACHE SPLIT INDEX | fit TRAIN_INDEX DEV_INDEX DEV_SELECTION_CATALOG DEV_GRADE_CATALOG ARM OUT_DIR"
        ),
    }
}
