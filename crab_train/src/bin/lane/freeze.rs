use super::{data::*, *};
use crab_core::player::View;
use crab_inference::lane::{OUTPUT, RootAfterboard, decode};
use serde_json::{Value, json};
use std::{collections::HashSet, io::Write};
pub fn choose_frame(
    frame_path: &Path,
    sha: &str,
    kwg: &Kwg,
    klv: &Klv,
    path: &Path,
    prefix: &Path,
) -> Res<()> {
    let model = Model::load(path)?;
    let frame = fs::read(frame_path)?;
    assert_eq!(hash(&frame), sha);
    let mut outputs = [Vec::new(), Vec::new()];
    let mut total = 0;
    let mut seen = HashSet::new();
    let mut changed = [0; 2];
    let mut service = Vec::new();
    let mut gen_time = 0.;
    let mut high = 0u64;
    let mut stages = [0f64; 3];
    let mut batches = 0;
    for line in std::str::from_utf8(&frame)?.lines() {
        let j: Value = serde_json::from_str(line)?;
        let seed = j["seed"].as_u64().unwrap();
        assert!(seed % 10 == 8 && seen.insert(seed));
        let v = View {
            board: serde_json::from_value::<Vec<u8>>(j["board"].clone())?
                .try_into()
                .unwrap(),
            rack: serde_json::from_value(j["rack"].clone())?,
            unseen: serde_json::from_value(j["unseen"].clone())?,
            scores: serde_json::from_value(j["scores"].clone())?,
            scoreless: j["scoreless"].as_u64().unwrap() as u8,
            opponent_rack_size: j["opponent_count"].as_u64().unwrap() as usize,
            last: None,
        };
        let tic = Instant::now();
        let legal = crab_core::movegen::generate(
            kwg,
            &v.board,
            &[v.rack],
            j["bag"].as_u64().unwrap() as usize,
        );
        gen_time += tic.elapsed().as_secs_f64();
        let tic = Instant::now();
        let cs = j["candidates"].as_array().unwrap();
        let mut scores = Vec::new();
        for chunk in cs.chunks(16) {
            let mut x = Vec::new();
            for c in chunk {
                let m = &legal[c["legal_row"].as_u64().unwrap() as usize];
                assert_eq!(
                    (m.action, m.score),
                    (action(&c["action"])?, c["score"].as_i64().unwrap() as i32)
                );
                x.push(RootAfterboard::encode(kwg, klv, &v, m)?.0);
            }
            let (y, t, mem) = model.predict_profiled(&x)?;
            high = high.max(mem);
            batches += 1;
            for i in 0..3 {
                stages[i] += f64::from(t[i]);
            }
            scores.extend(
                x.iter()
                    .zip(y.chunks_exact(OUTPUT))
                    .map(|(x, z)| decode(x, z).expected_mp),
            );
        }
        service.push(tic.elapsed().as_secs_f64());
        assert!(scores.iter().all(|p| p.is_finite()));
        for (i, n) in [cs.len(), j["finalist_count"].as_u64().unwrap() as usize]
            .into_iter()
            .enumerate()
        {
            let mut best = 0;
            for k in 1..n {
                if scores[k] > scores[best] {
                    best = k;
                }
            }
            changed[i] += usize::from(best != 0);
            writeln!(
                outputs[i],
                "{}",
                json!({"seed":seed,"leg":j["leg"],"ply":j["ply"],"action":cs[best]["action"]})
            )?;
        }
        total += cs.len();
    }
    let roots = seen.len();
    assert!(roots > 0);
    for (i, bytes) in outputs.iter().enumerate() {
        let out = prefix.with_extension(["full.jsonl", "restricted.jsonl"][i]);
        fs::File::create_new(&out)?.write_all(bytes)?;
        println!("{} {}", out.display(), hash(bytes));
    }
    service.sort_by(f64::total_cmp);
    println!(
        "roots {} actions {total} differences {:?} gen_total_s {gen_time} service_total_s {} service_p50_ms {} p95_ms {} microbatches {batches} h2d_compute_d2h_ms {:?} cuda_pool_used_peak_bytes {high}",
        seen.len(),
        changed,
        service.iter().sum::<f64>(),
        service[roots / 2] * 1000.,
        service[(roots - 1) * 95 / 100] * 1000.,
        stages
    );
    Ok(())
}
