use super::{
    Res,
    integrated::{Telemetry, now},
};
use crab_arena::{factual, searched_root::root_input};
use crab_core::{movegen::Kwg, player::Rng};
use crab_inference::{
    afterboard,
    lane::{
        Model, OUTPUT, Observation,
        trajectory::{STEP, probabilities, win_fraction},
    },
};
use serde_json::json;
use std::{fs, io::Write, path::Path};

struct Example {
    board: Observation,
    margin: i32,
    spread: i32,
}

// Each label supervises every cumulative spread threshold plus the observed
// terminal match points at the actual post-action margin.
fn objective(raw: &[f32], margin: i32, spread: i32) -> ([f32; 3], [f32; OUTPUT]) {
    let p = probabilities(raw);
    let delta = (spread - margin) as f32;
    let mut cdf = 0.;
    let mut ranked = 0.;
    let mut errors = [0.; OUTPUT];
    let mut mp = 0.;
    let mut mean = 0.;
    for i in 0..OUTPUT {
        cdf += p[i];
        let upper = (i as f32 + 1. - OUTPUT as f32 / 2.) * STEP;
        if i + 1 < OUTPUT {
            errors[i] = cdf - f32::from(delta < upper);
            ranked += errors[i] * errors[i] / (OUTPUT - 1) as f32;
        }
        mp += p[i] * win_fraction(i, margin);
        mean += p[i] * (upper - STEP / 2.);
    }
    let err = mp - (1 + spread.signum()) as f32 / 2.;
    let mut suffix = 0.;
    let mut g = [0.; OUTPUT];
    for i in (0..OUTPUT).rev() {
        suffix += errors[i] * 2. / (OUTPUT - 1) as f32;
        g[i] = suffix + 2. * err * win_fraction(i, margin);
    }
    let dot: f32 = p.iter().zip(g).map(|(p, v)| p * v).sum();
    (
        [ranked, err * err, (mean - delta).abs()],
        std::array::from_fn(|i| p[i] * (g[i] - dot)),
    )
}

fn read(kwg: &Kwg, dir: &Path, split: &str) -> Res<Vec<Example>> {
    let manifest: serde_json::Value =
        serde_json::from_slice(&fs::read(dir.join("manifest.json"))?)?;
    let bytes = fs::read(dir.join(format!("{split}.rows")))?;
    let partition = &manifest["splits"][split];
    if manifest["schema"] != "strong-trajectory-v1"
        || manifest["width"] != factual::WIDTH
        || manifest["kwg"] != factual::GRAPH
        || partition["sha256"] != super::data::hash(&bytes)
        || partition["rows"] != bytes.len() / factual::WIDTH
    {
        return Err("strong trajectory manifest mismatch".into());
    }
    if bytes.is_empty() || bytes.len() % factual::WIDTH != 0 {
        return Err("empty or partial factual partition".into());
    }
    bytes
        .chunks_exact(factual::WIDTH)
        .map(|row| {
            let r = factual::decode(row.try_into()?)?;
            if !match split {
                "train" => r.seed % 10 < 8,
                "dev" => r.seed % 10 == 8,
                "test" => r.seed % 10 == 9,
                _ => false,
            } {
                return Err("physical seed in wrong partition".into());
            }
            let (after, context, margin) = root_input(&r.input, r.played, i32::from(r.score))?;
            let board = Observation::public_afterboard(
                afterboard::cells(kwg, &after, &r.input.board),
                context,
            )?;
            Ok(Example {
                board,
                margin,
                spread: i32::from(r.spread),
            })
        })
        .collect()
}

fn evaluate(net: &Model, rows: &[Example]) -> Res<[f64; 3]> {
    let mut total = [0.; 3];
    for batch in rows.chunks(32) {
        let boards: Vec<_> = batch.iter().map(|r| r.board.clone()).collect();
        let y = net.predict(&boards)?;
        for (r, raw) in batch.iter().zip(y.chunks_exact(OUTPUT)) {
            let (loss, _) = objective(raw, r.margin, r.spread);
            for (dst, v) in total.iter_mut().zip(loss) {
                *dst += f64::from(v);
            }
        }
    }
    Ok(total.map(|v| v / rows.len() as f64))
}

/// Score arbitrary factual-format rows in file order. Targets are never used
/// to construct features or either prediction.
pub(super) fn score(
    kwg: &Kwg,
    klv: &super::Klv,
    rows: &Path,
    path: &Path,
    output: &Path,
) -> Res<()> {
    use crab_core::player::{leave_term, match_expectation};
    use crab_inference::lane::{SearchedScorer, trajectory::match_points};
    use std::io::{BufReader, BufWriter, Read};
    let mut scorer = SearchedScorer::load_trajectory(path)?;
    let mut input = BufReader::new(fs::File::open(rows)?);
    let len = usize::try_from(input.get_ref().metadata()?.len())?;
    if len % factual::WIDTH != 0 {
        return Err("partial factual row".into());
    }
    let mut out = BufWriter::new(fs::File::create_new(output)?);
    let count = len / factual::WIDTH;
    for start in (0..count).step_by(32) {
        let mut boards = Vec::new();
        let mut metadata = Vec::new();
        for _ in start..count.min(start + 32) {
            let mut buf = [0; factual::WIDTH];
            input.read_exact(&mut buf)?;
            let r = factual::decode(&buf)?;
            let (after, ctx, margin) = root_input(&r.input, r.played, i32::from(r.score))?;
            let kept = std::array::from_fn(|i| (4. * ctx[i]) as u8);
            let bag = usize::from(r.input.bag);
            let native_spread = f64::from(margin)
                + f64::from(leave_term(klv, (bag == 0).then_some(&r.input.unseen))(
                    &kept,
                ));
            let native_mp = match_expectation::value(
                native_spread,
                bag.saturating_sub(ctx[91] as usize),
                1,
                bag == 0 && kept.iter().all(|&n| n == 0),
            );
            let [bias, slope] =
                match_expectation::coefficients(bag.saturating_sub(ctx[91] as usize), 1);
            let scale = 50. / slope;
            metadata.push((
                r.seed,
                r.leg,
                r.ply,
                margin,
                native_mp,
                native_spread,
                native_spread + bias * scale,
                scale,
            ));
            boards.push(Observation::public_afterboard(
                afterboard::cells(kwg, &after, &r.input.board),
                ctx,
            )?);
        }
        let mut raw = Vec::new();
        scorer.predict(&boards, &mut raw)?;
        for (j, ((seed, leg, ply, margin, native_mp, native_spread, native_mean, scale), y)) in
            metadata
                .into_iter()
                .zip(raw.chunks_exact(OUTPUT))
                .enumerate()
        {
            let p = probabilities(y);
            let spread = margin as f32
                + p.into_iter()
                    .enumerate()
                    .map(|(i, p)| p * (i as f32 + 0.5 - OUTPUT as f32 / 2.) * STEP)
                    .sum::<f32>();
            let native_location_mp = p
                .into_iter()
                .enumerate()
                .map(|(i, p)| {
                    let upper = (i as f64 + 1. - OUTPUT as f64 / 2.) * f64::from(STEP);
                    f64::from(p)
                        * ((upper + f64::from(margin) + native_mean - f64::from(spread))
                            / f64::from(STEP))
                        .clamp(0., 1.)
                })
                .sum::<f64>();
            let variance = p
                .into_iter()
                .enumerate()
                .map(|(i, p)| {
                    let center = (i as f32 + 0.5 - OUTPUT as f32 / 2.) * STEP;
                    p * ((margin as f32 + center - spread).powi(2) + STEP * STEP / 12.)
                })
                .sum::<f32>();
            writeln!(
                out,
                "{}",
                json!({"row":start+j,"seed":seed,"leg":leg,"ply":ply,"post_action_margin":margin,"mp":match_points(y,margin),"native_mp":native_mp,"predicted_spread":spread,"remaining_spread_sd":variance.sqrt(),"native_spread":native_spread,"native_logistic_mean":native_mean,"mp_native_location":native_location_mp,"mp_native_scale":1./(1.+(-f64::from(spread)/scale).exp())})
            )?;
        }
    }
    out.flush()?;
    Ok(())
}

/// Exercise the full trunk gradient on a factual afterboard and measure
/// single-thread scalar NWL23 generation plus a complete 16-candidate score.
pub(super) fn audit(kwg: &Kwg, rows: &Path, checkpoint: Option<&Path>) -> Res<()> {
    use crab_core::movegen::generate;
    use crab_inference::lane::SearchedScorer;
    use std::{
        io::{BufReader, Read},
        time::Instant,
    };
    let mut reader = BufReader::new(fs::File::open(rows)?);
    let mut buf = [0u8; factual::WIDTH];
    let record = loop {
        reader.read_exact(&mut buf)?;
        let r = factual::decode(&buf)?;
        if (20..60).contains(&r.input.bag) {
            break r;
        }
    };
    let input = &record.input;
    let (after, ctx, _) = root_input(input, record.played, i32::from(record.score))?;
    let obs = Observation::public_afterboard(afterboard::cells(kwg, &after, &input.board), ctx)?;
    if let Some(path) = checkpoint {
        let mut scorer = SearchedScorer::load_trajectory(path)?;
        let mut raw = Vec::new();
        let start = Instant::now();
        let legal = generate(kwg, &input.board, &[input.rack], input.bag.into());
        let mut boards = Vec::new();
        for m in legal.iter().take(16) {
            let (after, ctx, _) = root_input(input, m.action, m.score)?;
            boards.push(Observation::public_afterboard(
                afterboard::cells(kwg, &after, &input.board),
                ctx,
            )?);
        }
        scorer.predict(&boards, &mut raw)?;
        let micros = start.elapsed().as_micros();
        let predicted = Model::load_trajectory(path)?.predict(&boards)?;
        let diff = predicted
            .iter()
            .zip(&raw)
            .map(|(a, b)| (a - b).abs())
            .fold(0., f32::max);
        if diff > 0.0005 || raw.len() != predicted.len() {
            return Err("trajectory graph replay differs".into());
        }
        println!(
            "seed={} legal={} scored={} generate_encode_score_us={} eager_max_abs={diff}",
            record.seed,
            legal.len(),
            boards.len(),
            micros
        );
    } else {
        Model::searched(32, 2, 9501)?.audit(std::slice::from_ref(&obs))?;
        let mut patch = Model::trajectory_patch(32, 2, 9501)?;
        patch.audit_trajectory_loss(std::slice::from_ref(&obs))?;
        patch.audit(&[obs])?;
    }
    Ok(())
}

pub(super) fn fit(kwg: &Kwg, data: &Path, out: &Path, epochs: usize) -> Res<()> {
    if epochs < 2 {
        return Err("need two or more epochs".into());
    }
    let train = read(kwg, data, "train")?;
    let dev = read(kwg, data, "dev")?;
    fs::create_dir(out)?;
    let mut log = fs::File::create_new(out.join("epochs.jsonl"))?;
    let mut net = Model::searched(96, 3, 9501)?;
    net.retain_allocations()?;
    let mut opt = net.optimizer()?;
    let mut rng = Rng::new(90355);
    let mut order: Vec<_> = (0..train.len()).collect();
    let initial = evaluate(&net, &dev)?;
    writeln!(
        log,
        "{}",
        json!({"epoch":0,"metrics":["ranked_probability_score","mp_brier","spread_mae"],"dev":initial,"train_rows":train.len(),"dev_rows":dev.len(),"parameters":net.parameters()})
    )?;
    let telemetry = Telemetry::start(out)?;
    let mut best = f64::INFINITY;
    for epoch in 1..=epochs {
        for i in (1..order.len()).rev() {
            order.swap(i, rng.below(i + 1));
        }
        let start = now();
        let mut sums = [0.; 3];
        for batch in order.chunks(32) {
            let boards: Vec<_> = batch.iter().map(|&i| train[i].board.clone()).collect();
            net.train(&mut opt, &boards, 0.0004 / (epoch as f32).sqrt(), |raw| {
                let mut dy = Vec::with_capacity(raw.len());
                for (&i, logits) in batch.iter().zip(raw.chunks_exact(OUTPUT)) {
                    let r = &train[i];
                    let (metrics, g) = objective(logits, r.margin, r.spread);
                    for (dst, v) in sums.iter_mut().zip(metrics) {
                        *dst += f64::from(v);
                    }
                    dy.extend(g.map(|v| v / batch.len() as f32));
                }
                dy
            })?;
        }
        net.synchronize()?;
        let end = now();
        let dv = evaluate(&net, &dev)?;
        let record = json!({"epoch":epoch,"train":sums.map(|v| v/train.len() as f64),"dev":dv,"start_ms":start,"end_ms":end,"examples_s":1000. * train.len() as f64 / (end-start) as f64,"gpu_util":telemetry.mean(start,end)?});
        println!("{record}");
        writeln!(log, "{record}")?;
        log.flush()?;
        if dv[0] + dv[1] < best {
            best = dv[0] + dv[1];
            net.save_trajectory(&out.join("best.crabtv"))?;
        }
    }
    drop(net);
    let test = read(kwg, data, "test")?;
    let selected = Model::load_trajectory(&out.join("best.crabtv"))?;
    let result = json!({"selected_test":evaluate(&selected,&test)?,"test_rows":test.len()});
    writeln!(log, "{result}")?;
    println!("{result}");
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn score_and_distribution_gradients() {
        for (margin, spread) in [(-31, 0), (75, -42), (-230, 38), (0, 12)] {
            let mut raw = std::array::from_fn::<_, OUTPUT, _>(|i| (i as f32).cos());
            let (_, grad) = objective(&raw, margin, spread);
            for i in 0..OUTPUT {
                let mut loss = |delta| {
                    raw[i] += delta;
                    let (x, _) = objective(&raw, margin, spread);
                    raw[i] -= delta;
                    x[0] + x[1]
                };
                let numerical = (loss(0.01) - loss(-0.01)) / 0.02;
                assert!((grad[i] - numerical).abs() < 0.00004);
            }
        }
    }
}
