//! Reassign only refill tiles. Keep both actual pre-refill leaves, board,
//! margin, bag size and the signed outcome of the original world in place.
use super::*;
use crab_inference::lane::{PhysicalInput, PhysicalLines};
use memmap2::Mmap;
use physical_lines::STRIDE;
use serde_json::Value;

use searched_root::afterfield::refills::{Refill, shuffle_refills};

pub(super) fn run(l: &Path, src: &Path, weights: &Path, out: &Path) -> Result<()> {
    let doc: Value = serde_json::from_slice(&fs::read(src.join("manifest.json"))?)?;
    ensure!(
        doc["split"] == "dev"
            && doc["source"] == "generation-one D6, four siblings"
            && doc["sampled_ctx127"] == 1
    );
    let net = PhysicalLines::load(weights).map_err(anyhow::Error::msg)?;
    let klv = Klv::from_bytes(&fs::read(l)?).map_err(anyhow::Error::msg)?;
    let mut writer = tempfile::NamedTempFile::new_in(out.parent().context("output directory")?)?;
    let mut total = 0;
    let mut rng = StdRng::seed_from_u64(6910853192);
    for part in doc["parts"].as_array().context("parts")? {
        let file = src.join(part["file"].as_str().context("file")?);
        ensure!(part["sha256"] == factual::digest(&file)?);
        let f = fs::File::open(file)?;
        if f.metadata()?.len() == 0 {
            continue;
        }
        let data = unsafe { Mmap::map(&f)? };
        let mut offset = 0;
        for group in part["groups"].as_array().context("groups")? {
            let count = group[4].as_u64().context("paired worlds")? as usize;
            let mut sums = [[0.; 4]; 4];
            let mut changed = 0;
            let mut fixed_branches = 0;
            let mut games = [[0f64; 4]; 2];
            let mut predicted = [[[0f64; 4]; 2]; 4];
            let mut pair_index = 0;
            for batch in data[offset..offset + count * STRIDE].chunks(64 * STRIDE) {
                let mut x = vec![];
                let mut scores = vec![];
                let mut perm = vec![];
                let mut next_only = vec![];
                for pair in batch.chunks_exact(STRIDE) {
                    let seed = rng.next_u64();
                    for row in pair[8..].chunks_exact(PhysicalInput::BYTES + 4) {
                        let s = f32::from_le_bytes(row[..4].try_into()?);
                        let o = PhysicalInput::unpack(&row[4..]);
                        fixed_branches += usize::from(o.is_boundary());
                        let alt = shuffle_refills(&o, &klv, seed, Refill::Both);
                        next_only.push(shuffle_refills(&o, &klv, seed, Refill::Next));
                        changed += usize::from(alt.context[96..123] != o.context[96..123]);
                        perm.push(alt);
                        x.push(o);
                        scores.push(s);
                    }
                }
                let a = net.predict(&x).map_err(anyhow::Error::msg)?;
                let responder = net.predict(&next_only).map_err(anyhow::Error::msg)?;
                let b = net.predict(&perm).map_err(anyhow::Error::msg)?;
                for i in (0..x.len()).step_by(2) {
                    let ordinal = pair_index / 2;
                    let half = ordinal % 2;
                    let order = match ordinal % 3 {
                        0 => [0, 1, 2, 3],
                        1 => [0, 2, 1, 3],
                        _ => [0, 3, 1, 2],
                    };
                    let mut gaps = [0.; 4];
                    for k in 0..2 {
                        let j = i + k;
                        let t = if scores[j] > 0. {
                            1.
                        } else if scores[j] < 0. {
                            0.
                        } else {
                            0.5
                        };
                        let action = order[2 * (pair_index % 2) + k];
                        games[half][action] += 1. - t;
                        let c = &x[j].context;
                        let native = x[j].native_probability();
                        let preds = [
                            (
                                native,
                                if x[j].is_boundary() {
                                    64. * c[190]
                                } else {
                                    32. * c[188] * c[189]
                                },
                            ),
                            (net.match_points(&x[j], a[j]), a[j][2]),
                            (net.match_points(&perm[j], b[j]), b[j][2]),
                            (
                                net.match_points(&next_only[j], responder[j]),
                                responder[j][2],
                            ),
                        ];
                        for (arm, (p, m)) in preds.into_iter().enumerate() {
                            let p = p.clamp(1e-9, 1. - 1e-9);
                            predicted[arm][half][action] += 1. - p;
                            sums[arm][0] += -t * p.ln() - (1. - t) * (1. - p).ln();
                            sums[arm][1] += (p - t).powi(2);
                            sums[arm][3] += f64::from(m - scores[j]).powi(2);
                            gaps[arm] += (if k == 0 { 1. } else { -1. }) * (p - t);
                        }
                    }
                    pair_index += 1;
                    for arm in 0..4 {
                        sums[arm][2] += 2. * gaps[arm] * gaps[arm];
                    }
                }
            }
            offset += count * STRIDE;
            total += count;
            let field=(count==64).then_some(json!({"root_terminal_sums":games,"root_forecast_sums":predicted,"draws_per_half":16}));
            writeln!(
                writer,
                "{}",
                json!({"seed":group[0],"ply":group[2],"identity":group[3],"rows":count*2,"changed_responder":changed,"fixed_branches":fixed_branches,"complete_four_action_field":field,"sums":sums,"arms":["native","actual","permuted_refills","permuted_next_refill"],"metrics":["nll","brier","same_deal_gap_mse","spread_mse"],"sampled_ctx127":1})
            )?;
        }
        ensure!(offset == data.len());
    }
    ensure!(total as u64 == doc["pairs"].as_u64().unwrap());
    writer.persist_noclobber(out)?;
    Ok(())
}

pub(super) fn refill_average(l: &Path, src: &Path, weights: &Path, out: &Path) -> Result<()> {
    let doc: Value = serde_json::from_slice(&fs::read(src.join("manifest.json"))?)?;
    ensure!(doc["split"] == "dev" && doc["fixed_boundaries"] == true && doc["sampled_ctx127"] == 1);
    let net = PhysicalLines::load(weights).map_err(anyhow::Error::msg)?;
    let klv = Klv::from_bytes(&fs::read(l)?).map_err(anyhow::Error::msg)?;
    let mut writer = tempfile::NamedTempFile::new_in(out.parent().context("output directory")?)?;
    for part in doc["parts"].as_array().context("parts")? {
        let file = src.join(part["file"].as_str().context("file")?);
        ensure!(factual::digest(&file)? == part["sha256"]);
        let map = unsafe { Mmap::map(&fs::File::open(&file)?)? };
        let mut offset = 0;
        for group in part["groups"].as_array().context("groups")? {
            ensure!(group[4] == 64);
            let seed = group[0].as_u64().context("seed")?;
            let data = &map[offset..offset + 64 * STRIDE];
            offset += 64 * STRIDE;
            let mut original = Vec::with_capacity(128);
            for pair in data.chunks_exact(STRIDE) {
                ensure!(pair[..8] == seed.to_le_bytes());
                for row in pair[8..].chunks_exact(4 + PhysicalInput::BYTES) {
                    original.push(PhysicalInput::unpack(&row[4..]));
                }
            }
            let pure = net.predict(&original).map_err(anyhow::Error::msg)?;
            let mut estimates = original
                .iter()
                .zip(pure)
                .map(|(row, y)| net.match_points(row, y))
                .collect::<Vec<_>>();
            let initial = estimates.clone();
            // Common RNG for the four siblings at a fixed ordinal and replica.
            let mut seeds = StdRng::seed_from_u64(
                seed ^ group[2].as_u64().context("ply")?.rotate_left(32) ^ 0x106b3fa7da21cc83,
            );
            let mut changed = 0;
            for _ in 0..3 {
                let mut redraw = vec![];
                for siblings in original.chunks_exact(4) {
                    let draw = seeds.next_u64();
                    for input in siblings {
                        let sampled = shuffle_refills(input, &klv, draw, Refill::Last);
                        ensure!(input.context[96..123] == sampled.context[96..123]);
                        changed +=
                            usize::from(input.context[128..155] != sampled.context[128..155]);
                        redraw.push(sampled);
                    }
                }
                let predictions = net.predict(&redraw).map_err(anyhow::Error::msg)?;
                for ((sum, row), y) in estimates.iter_mut().zip(redraw.iter()).zip(predictions) {
                    *sum += net.match_points(row, y);
                }
            }
            let mut actual = [[0.; 4]; 32];
            let mut averaged = actual;
            for j in 0..32 {
                let order = match j % 3 {
                    0 => [0, 1, 2, 3],
                    1 => [0, 2, 1, 3],
                    _ => [0, 3, 1, 2],
                };
                for (k, move_id) in order.into_iter().enumerate() {
                    actual[j][move_id] = 1. - initial[4 * j + k];
                    averaged[j][move_id] = 1. - estimates[4 * j + k] / 4.;
                }
            }
            writeln!(
                writer,
                "{}",
                json!({"seed":seed,"ply":group[2],"identity":group[3],
                "actual":actual,"averaged":averaged,"changed_refills":changed,
                "fixed_branches":original.iter().filter(|p|p.is_boundary()).count(),
                "sampled_ctx127":1,"replicas":4})
            )?;
        }
        ensure!(offset == map.len());
    }
    writer.persist_noclobber(out)?;
    Ok(())
}

pub(super) fn refill_price(l: &Path, src: &Path, weights: &Path, out: &Path) -> Result<()> {
    let doc: Value = serde_json::from_slice(&fs::read(src.join("manifest.json"))?)?;
    ensure!(doc["split"] == "dev" && doc["fixed_boundaries"] == true);
    let klv = Klv::from_bytes(&fs::read(l)?).map_err(anyhow::Error::msg)?;
    let model = PhysicalLines::load(weights).map_err(anyhow::Error::msg)?;
    let mut fields = Vec::new();
    for p in doc["parts"].as_array().context("parts")? {
        let file = src.join(p["file"].as_str().context("file")?);
        ensure!(factual::digest(&file)? == p["sha256"]);
        let data = fs::read(file)?;
        let mut offset = 0;
        for group in p["groups"].as_array().context("groups")? {
            ensure!(group[4] == 64);
            let block = &data[offset..offset + 64 * STRIDE];
            offset += 64 * STRIDE;
            // The caller supplies just the original 8–14 root bag fields.
            for pair in block.chunks_exact(STRIDE) {
                for row in pair[8..].chunks_exact(4 + PhysicalInput::BYTES) {
                    fields.push(PhysicalInput::unpack(&row[4..]));
                }
            }
        }
        ensure!(offset == data.len());
    }
    let mut results = vec![];
    for replicas in [1, 4] {
        for cap in [32, 128, 256, 512, 1024] {
            let mut elapsed = Vec::new();
            model
                .predict(&[fields
                    .iter()
                    .find(|r| !r.is_boundary())
                    .context("no model leaves")?
                    .clone()])
                .map_err(anyhow::Error::msg)?;
            for _ in 0..4 {
                let mut rng = StdRng::seed_from_u64(29188624);
                let mut inputs = Vec::with_capacity(cap);
                let mut rows = 0;
                let mut submit = 0.;
                let mut wait = 0.;
                let mut checksum = 0.;
                let start = Instant::now();
                let mut drain = |batch: &mut Vec<PhysicalInput>| -> Result<()> {
                    if !batch.is_empty() {
                        let (s, w, p) =
                            model.profile_forecast(batch).map_err(anyhow::Error::msg)?;
                        submit += s;
                        wait += w;
                        rows += batch.len();
                        checksum += f64::from(p);
                        batch.clear();
                    }
                    Ok(())
                };
                for field in fields.chunks_exact(4) {
                    let seeds = [rng.next_u64(), rng.next_u64(), rng.next_u64()];
                    for input in field.iter().filter(|r| !r.is_boundary()) {
                        inputs.push(input.clone());
                        if inputs.len() == cap {
                            drain(&mut inputs)?;
                        }
                        if replicas == 4 && input.context[87] == 1. {
                            for &seed in &seeds {
                                inputs.push(shuffle_refills(input, &klv, seed, Refill::Last));
                                if inputs.len() == cap {
                                    drain(&mut inputs)?;
                                }
                            }
                        }
                    }
                }
                drain(&mut inputs)?;
                let wall = start.elapsed().as_secs_f64();
                ensure!(checksum.is_finite() && rows > 0);
                elapsed.push(
                    json!({"wall_s":wall,"host_submit_s":submit,"copy_and_wait_s":wait,
                    "rows":rows,"evaluations_s":rows as f64/wall,
                    "candidate_worlds_s":fields.len() as f64/wall,"checksum":checksum}),
                );
            }
            results.push(json!({"replicas":replicas,"batch":cap,"measurements":elapsed}));
        }
    }
    fs::write(
        out,
        serde_json::to_vec(
            &json!({"weights":factual::digest(weights)?,"sampled_ctx127":1,
        "scope":"Actual D2 physical leaves from 8-14 bag fields, in host RAM; includes conditional rack sampling, input staging, CUDA forward and synchronous result copy. Excludes prefix search and boundary solve.",
        "physical_branches":fields.len(),"fixed_branches":fields.iter().filter(|r|r.is_boundary()).count(),
        "results":results}),
        )?,
    )?;
    Ok(())
}
