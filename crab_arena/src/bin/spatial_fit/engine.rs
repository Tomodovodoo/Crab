//! Fixed-input systems benchmark. Reads recorded public positions and never saves weights.
use super::*;
use crab_arena::move_value_search::{encode, queries};
use crab_core::{klv::Klv, movegen::Prepared, player::Candidate};
use crab_inference::spatial::{
    distribution::{FixedOutcomeBench, OutcomeInput},
    rack_bank::move_value::MoveValue,
};
use std::time::Duration;

const SPEC: &str = "w320e4;sq;a,m,a,m,f,m,a,m;distribution";

fn field(lex: &Kwg, klv: &Klv, v: &View, bag: usize) -> Vec<Candidate> {
    let moves = generate(lex, &v.board, &[v.rack], bag);
    let priors = crab_arena::root_field::root_equity(klv, &v.rack, &moves);
    moves
        .iter()
        .zip(priors)
        .map(|(m, prior)| Candidate {
            action: m.action,
            score: m.score,
            prior,
            samples: 0,
            mean: 0.,
        })
        .collect()
}

pub(super) fn run(args: &[String]) -> Result<()> {
    let [mode, graph, leaves, recorded, checkpoint, rest @ ..] = args else {
        anyhow::bail!(
            "engine-audit KWG KLV GROUPS_JSONL MOVE_CHECKPOINT or engine-bench KWG KLV GROUPS_JSONL MOVE_CHECKPOINT SECONDS NEW_GPU_CSV"
        );
    };
    let timed = mode == "engine-bench";
    ensure!(rest.len() == if timed { 2 } else { 0 });
    ensure!(factual::digest(graph.as_ref())? == factual::GRAPH);
    let lex = text(Kwg::from_bytes(&fs::read(graph)?))?;
    let klv = text(Klv::from_bytes(&fs::read(leaves)?))?;
    let mut positions = vec![];
    let mut after = vec![];
    for line in BufReader::new(fs::File::open(recorded)?).lines() {
        let g: Group = serde_json::from_str(&line?)?;
        let (v, siblings) = g.view_and_candidates()?;
        if g.bag <= 7 {
            continue;
        }
        after.extend(siblings.iter().map(|c| OutcomeInput::new(&lex, &v, c)));
        positions.push((v, usize::from(g.bag)));
        if positions.len() == 16 {
            break;
        }
    }
    ensure!(positions.len() == 16);
    let spec = text(Spec::parse(SPEC))?;
    let refs: Vec<_> = after.iter().cycle().take(512).collect();
    let mut bench = text(FixedOutcomeBench::new(&spec, 16))?;
    if matches!(mode.as_str(), "engine-shapes" | "engine-allocation-audit") {
        for n in [16, 32, 64, 128, 256, 512] {
            let expected = text(bench.score(&refs[..n]))?;
            let actual = text(bench.score_physical(&refs[..n]))?;
            ensure!(actual.len() == n && expected.len() == n);
            let mut max = [0f32; 6];
            for (prediction, row) in expected.iter().zip(&actual) {
                let targets = [
                    prediction.spread_mean,
                    prediction.spread_sd,
                    prediction.native_mp,
                    prediction.searched_mp,
                    prediction.four_reply_margin,
                    prediction.first_reply_score,
                ];
                for j in 0..6 {
                    ensure!(row[j].is_finite());
                    max[j] = max[j].max((targets[j] - row[j]).abs());
                }
            }
            ensure!(
                max[2] <= 0.002 && max[3] <= 0.002 && max.iter().all(|&x| x <= 0.15),
                "physical batch {n} output drift {max:?}"
            );
            let alloc = bench.allocations();
            if mode == "engine-allocation-audit" {
                for _ in 0..2 {
                    text(bench.score_physical(&refs[..n]))?;
                }
                let extra = bench.allocations() - alloc;
                println!(
                    "{}",
                    json!({"physical_boards":n,"extra_allocations":extra,"max_error":max})
                );
                ensure!(
                    extra == 0,
                    "warmed physical batch {n} allocated {extra} buffers"
                );
                continue;
            }
            let start = Instant::now();
            for _ in 0..4 {
                text(bench.score_physical(&refs[..n]))?;
            }
            let seconds = start.elapsed().as_secs_f64();
            println!(
                "{}",
                json!({"measure":"physical_forward","boards":n,"ms":250.*seconds,
                "boards_per_s":4.*n as f64/seconds,"allocations":bench.allocations()-alloc,"max_error":max})
            );
        }
        return Ok(());
    }
    let control = text(bench.score(&refs[..16]))?;
    text(bench.step(&refs[..16]))?;
    text(bench.synchronize())?;
    let allocations = bench.allocations();
    text(bench.step(&refs[..16]))?;
    text(bench.synchronize())?;
    ensure!(
        allocations == bench.allocations(),
        "fixed backward allocated again"
    );
    ensure!(
        control == text(bench.score(&refs[..16]))?,
        "stationary step changed predictions"
    );
    let mut frozen = text(MoveValue::load(checkpoint.as_ref(), Precision::F16))?;
    // Exercise partial transfers, both ring slots, their reuse and zero rows.
    let (v, bag) = &positions[0];
    let candidates = field(&lex, &klv, v, *bag);
    let rows = queries(v, &candidates)?;
    let ragged: Vec<_> = rows.iter().cycle().take(1543).cloned().collect();
    let cells = Query::public_cells(&Prepared::new(&lex, &v.board), &v.board);
    let mut reference = vec![];
    for chunk in ragged.chunks(512) {
        reference.extend(text(frozen.batch(
            &[cells],
            &chunk.iter().collect::<Vec<_>>(),
            None,
        ))?);
    }
    let board = encode(&frozen, &lex, &v.board)?;
    ensure!(text(board.logits(&[]))?.is_empty());
    let mut max_error = 0f32;
    for _ in 0..2 {
        let actual = text(board.logits(&ragged))?;
        ensure!(actual.len() == reference.len());
        for (x, y) in actual.iter().flatten().zip(reference.iter().flatten()) {
            ensure!(x.is_finite() && y.is_finite());
            max_error = max_error.max((x - y).abs());
        }
    }
    ensure!(max_error <= 0.0005, "pinned field logit error {max_error}");
    println!(
        "{}",
        json!({"measure":"parity","spec":SPEC,"parameters":spec.parameters(),
        "flops_per_board":spec.flops(),"legal":rows.len(),"ragged_queries":ragged.len(),
        "max_abs_logit":max_error,"fixed_predictions_unchanged":true,"warm_backward_allocations":0})
    );
    if !timed {
        let board_cells: Vec<_> = positions
            .iter()
            .map(|(v, _)| Query::public_cells(&Prepared::new(&lex, &v.board), &v.board))
            .collect();
        let grouped = text(frozen.boards(&board_cells))?;
        let mut max = 0f32;
        let mut top_changes = 0;
        for ((v, bag), handle) in positions.iter().zip(grouped) {
            let moves = field(&lex, &klv, v, *bag);
            let q = queries(v, &moves)?;
            let single = text(encode(&frozen, &lex, &v.board)?.logits(&q))?;
            let batch = text(handle.logits(&q))?;
            ensure!(batch.len() == single.len());
            let best = crab_arena::move_value_search::best;
            top_changes += usize::from(best(&single, &moves) != best(&batch, &moves));
            for (a, b) in single.iter().flatten().zip(batch.iter().flatten()) {
                max = max.max((a - b).abs());
            }
        }
        println!(
            "{}",
            json!({"measure":"batched_board_logit_parity","boards":positions.len(),"max":max,"top_changes":top_changes})
        );
        ensure!(max <= 0.005);
        return Ok(());
    }

    let seconds: u64 = rest[0].parse()?;
    ensure!((120..=600).contains(&seconds));
    let sampler = gpu_samples::Sampler::start(rest[1].as_ref())?;
    for n in [16, 32, 64, 128, 256, 512] {
        text(bench.score(&refs[..n]))?;
        let alloc = bench.allocations();
        let mut ms = vec![];
        for _ in 0..8 {
            let start = Instant::now();
            let pred = text(bench.score(&refs[..n]))?;
            ensure!(pred.len() == n);
            ms.push(1000. * start.elapsed().as_secs_f64());
        }
        let total: f64 = ms.iter().sum();
        ms.sort_by(f64::total_cmp);
        ensure!(bench.allocations() == alloc);
        println!(
            "{}",
            json!({"measure":"forward","logical_boards":n,"physical_boards":n.min(32),
            "boards_per_s":1000.*8.*n as f64/total,"median_ms":(ms[3]+ms[4])/2.,"max_ms":ms[7],
            "workspace_allocations":0})
        );
    }
    let start = Instant::now();
    let mut legal = 0;
    for (v, bag) in &positions {
        let (_, _, n) = crab_arena::move_value_search::root_field(&frozen, &lex, &klv, v, *bag)?;
        legal += n;
    }
    println!(
        "{}",
        json!({"measure":"generator_and_frozen_root","roots":positions.len(),"legal":legal,
        "elapsed_ms":start.elapsed().as_secs_f64()*1000.})
    );
    text(bench.step(&refs[..16]))?;
    text(bench.synchronize())?;
    let alloc = bench.allocations();
    let stamp = gpu_samples::unix_ms();
    let start = Instant::now();
    let mut steps = 0;
    while start.elapsed() < Duration::from_secs(seconds) {
        for _ in 0..4 {
            text(bench.step(&refs[..16]))?;
            steps += 1;
        }
        text(bench.synchronize())?;
    }
    let elapsed = start.elapsed().as_secs_f64();
    let end = gpu_samples::unix_ms();
    let (util, memory, samples) = sampler.window(stamp, end);
    let bins: Vec<_> = (0..(end - stamp) / 10000)
        .map(|i| {
            let begin = stamp + i * 10000;
            sampler.window(begin, begin + 10000)
        })
        .collect();
    ensure!(alloc == bench.allocations());
    ensure!(control == text(bench.score(&refs[..16]))?);
    println!(
        "{}",
        json!({"measure":"stationary_forward_backward_adamw","labels":"synthetic; learning rate zero",
        "start_ms":stamp,"end_ms":end,"seconds":elapsed,"steps":steps,"batch":16,
        "boards_per_s":16.*steps as f64/elapsed,"mean_gpu_pct":util,"peak_mib":memory,"samples":samples,
        "ten_second_windows":bins,"workspace_allocations":0})
    );
    Ok(())
}
