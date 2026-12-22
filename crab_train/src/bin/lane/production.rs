use super::{
    Klv, Kwg, Res, data,
    integrated::{Telemetry, now},
};
use crab_arena::{factual, searched_root::root_input};
use crab_core::player::{Rng, match_expectation};
use crab_inference::{
    afterboard,
    lane::{
        Model, OUTPUT, Observation,
        trajectory::{STEP, probabilities, win_fraction},
    },
};
use serde_json::json;
use std::{fs, io::Write, path::Path};

struct Row {
    x: Observation,
    label: [i32; 2],
    prior: [f32; 2],
    seed: u64,
    native: [f64; 2],
}

fn load(base: &Path, source: &str, split: &str, kwg: &Kwg, klv: &Klv) -> Res<Vec<Row>> {
    let dir = base.join(source);
    let manifest: serde_json::Value =
        serde_json::from_slice(&fs::read(dir.join("manifest.json"))?)?;
    let bytes = fs::read(dir.join(format!("{split}.rows")))?;
    let external = source == "strong-trajectory-v1";
    let part = if external {
        &manifest["splits"][split]
    } else {
        &manifest[split]
    };
    let expected_schema = if external {
        "strong-trajectory-v1"
    } else {
        factual::SCHEMA
    };
    if manifest["schema"] != expected_schema
        || manifest["kwg"] != factual::GRAPH
        || manifest["width"] != factual::WIDTH
        || part["sha256"] != data::hash(&bytes)
        || part["rows"] != bytes.len() / factual::WIDTH
        || bytes.len() % factual::WIDTH != 0
    {
        return Err("factual manifest mismatch".into());
    }
    let mut rows = Vec::with_capacity(bytes.len() / factual::WIDTH);
    for raw in bytes.chunks_exact(factual::WIDTH) {
        let r = factual::decode(raw.try_into()?)?;
        if !match split {
            "train" => r.seed % 10 < 8,
            "dev" => r.seed % 10 == 8,
            _ => false,
        } {
            return Err("seed partition mismatch".into());
        }
        // The D2 actor captures the public final mover only in this domain.
        if split == "dev" && (r.input.bag < 8 || r.input.scoreless >= 5) {
            continue;
        }
        let (board, ctx, margin) = root_input(&r.input, r.played, r.score.into())?;
        let kept = std::array::from_fn(|i| (4. * ctx[i]) as u8);
        let spread = f64::from(margin) + f64::from(klv.leave_value(&kept));
        let bag = usize::from(r.input.bag).saturating_sub(ctx[91] as usize);
        let [bias, slope] = match_expectation::coefficients(bag, 1);
        let scale = 50. / slope;
        let live = r.input.bag >= 8 && r.input.scoreless < 5;
        rows.push(Row {
            prior: [
                (spread + bias * scale) as f32,
                if live { scale as f32 } else { 0. },
            ],
            x: Observation::public_afterboard(afterboard::cells(kwg, &board, &r.input.board), ctx)?,
            label: [margin, r.spread.into()],
            seed: r.seed,
            native: [match_expectation::value(spread, bag, 1, false), spread],
        });
    }
    Ok(rows)
}

// Brier and remaining-spread MAE, with native and margin-only ablations.
fn metrics(net: &Model, rows: &[Row]) -> Res<[f64; 6]> {
    let mut sums = [0.; 6];
    for batch in rows.chunks(64) {
        let obs: Vec<_> = batch.iter().map(|r| r.x.clone()).collect();
        let ys = net.predict(&obs)?;
        for (r, y) in batch.iter().zip(ys.chunks_exact(OUTPUT)) {
            let [m, s] = r.label;
            let p = probabilities(y);
            let mp: f64 = p
                .iter()
                .enumerate()
                .map(|(i, &p)| f64::from(p * win_fraction(i, m)))
                .sum();
            let shift: f64 = p
                .iter()
                .enumerate()
                .map(|(i, &p)| f64::from(p * (i as f32 + 0.5 - OUTPUT as f32 / 2.) * STEP))
                .sum();
            let t = f64::from(1 + s.signum()) / 2.;
            let vals = [
                (mp - t).powi(2),
                (shift - f64::from(s - m)).abs(),
                (r.native[0] - t).powi(2),
                (r.native[1] - f64::from(s)).abs(),
                (f64::from((m > 0) as u8) + 0.5 * f64::from((m == 0) as u8) - t).powi(2),
                f64::from((s - m).abs()),
            ];
            if vals.iter().any(|v| !v.is_finite()) {
                return Err("nonfinite validation".into());
            }
            for (v, sum) in vals.into_iter().zip(&mut sums) {
                *sum += v;
            }
        }
    }
    Ok(sums.map(|x| x / rows.len() as f64))
}

pub(super) fn fit(base: &Path, kwg: &Kwg, klv: &Klv, out: &Path, regularized: bool) -> Res<()> {
    fs::create_dir(out)?;
    let mut log = fs::File::create_new(out.join("epochs.jsonl"))?;
    let mut net = Model::trajectory_patch(192, 4, 9501)?;
    net.retain_allocations()?;
    let mut rng = Rng::new(90355);
    let mut opt = net.optimizer()?;
    let (select, held): (Vec<_>, Vec<_>) = load(base, "strong-trajectory-v1", "dev", kwg, klv)?
        .into_iter()
        .partition(|r| (r.seed / 10) % 2 == 0);
    if select.is_empty() || held.is_empty() {
        return Err("empty independent dev fold".into());
    }
    let factual_dev = load(base, "dual-root-v1", "dev", kwg, klv)?;
    let telemetry = Telemetry::start(out)?;
    let mut best = f64::INFINITY;
    let initial = metrics(&net, &select)?;
    writeln!(
        log,
        "{}",
        json!({"regularized":regularized,"parameters":net.parameters(),"select_rows":select.len(),"holdout_rows":held.len(),"epoch":0,"select":initial,
        "selection":"lowest external even-decade dev Brier; earliest tie; odd-decade dev opened once after selection",
        "metrics":["brier","remaining_mae","native_brier","native_remaining_mae","margin_only_brier","zero_remaining_mae"]})
    )?;
    for (source, epochs, rate) in [
        ("dual-root-v1", 3, 0.00025),
        ("strong-trajectory-v1", 6, 0.00006),
    ] {
        if source == "strong-trajectory-v1" {
            net = Model::load_trajectory(&out.join("best.crabtv"))?;
            net.retain_allocations()?;
            opt = net.optimizer()?;
        }
        let train = load(base, source, "train", kwg, klv)?;
        let mut order: Vec<_> = (0..train.len()).collect();
        for epoch in 1..=epochs {
            for i in (1..order.len()).rev() {
                order.swap(i, rng.below(i + 1));
            }
            net.synchronize()?;
            let start = now();
            for ids in order.chunks(128) {
                let x: Vec<_> = ids.iter().map(|&i| train[i].x.clone()).collect();
                let labels: Vec<_> = ids
                    .iter()
                    .map(|&i| {
                        let r = &train[i];
                        [r.label[0] as f32, r.label[1] as f32, r.prior[0], r.prior[1]]
                    })
                    .collect();
                net.train_trajectory(
                    &mut opt,
                    &x,
                    &labels,
                    regularized,
                    rate / (epoch as f32).sqrt(),
                )?;
            }
            net.synchronize()?;
            let end = now();
            // Short transfer epochs may fall between two hardware samples.
            let util = if end - start >= 2000 {
                Some(telemetry.mean(start, end)?)
            } else {
                telemetry.mean(start, end).ok()
            };
            let dev = metrics(&net, &select)?;
            let factual = metrics(&net, &factual_dev)?;
            let record = json!({"source":source,"epoch":epoch,"train_rows":train.len(),"start_ms":start,"end_ms":end,
                "optimizer_gpu_util":util,"active_rows_s":1000.*train.len() as f64/(end-start) as f64,"select":dev,"factual_dev":factual});
            println!("{record}");
            writeln!(log, "{record}")?;
            log.flush()?;
            if dev[0] < best {
                let next = tempfile::NamedTempFile::new_in(out)?;
                net.save_trajectory(next.path())?;
                next.persist(out.join("best.crabtv"))?;
                best = dev[0];
            }
        }
    }
    drop(net);
    // The initial arm already reported the odd-decade fold. Reserve the separate external confirmation.
    if regularized {
        return Ok(());
    }
    let winner = Model::load_trajectory(&out.join("best.crabtv"))?;
    let result = json!({"held_external_dev":metrics(&winner,&held)?,"selected_sha256":factual::digest(&out.join("best.crabtv"))?});
    writeln!(log, "{result}")?;
    println!("{result}");
    Ok(())
}
