use super::{data::*, stream_data::*, *};
use crab_inference::lane::{OUTPUT, RootAfterboard};
use serde_json::{Value, json};
use std::collections::HashSet;

#[derive(Clone, Copy)]
struct Point {
    logit: f64,
    target: f64,
    native: f64,
}
fn points(m: &Model, rows: &[Example]) -> Res<Vec<Point>> {
    let mut result = vec![];
    for batch in rows.chunks(16) {
        let x = batch.iter().map(|r| r.x.clone()).collect::<Vec<_>>();
        let y = m.predict(&x)?;
        for (r, z) in batch.iter().zip(y.chunks_exact(OUTPUT)) {
            let p = r.x.anchor_mp.clamp(1e-12, 1. - 1e-12);
            result.push(Point {
                logit: (p / (1. - p)).ln() + f64::from(z[41]),
                target: f64::from(r.mp),
                native: p,
            });
        }
    }
    Ok(result)
}
fn pred(p: &Point, ab: [f64; 2]) -> f64 {
    1. / (1. + (-(ab[0] + ab[1] * p.logit)).exp())
}
fn calibrate(rows: &[Point]) -> [f64; 2] {
    let mut ab = [0., 1.];
    for _ in 0..16 {
        let (mut a, mut b, mut aa, mut cross, mut bb) = (0., 0., 0.1, 0., 0.1);
        for r in rows {
            let p = pred(r, ab);
            let d = p - r.target;
            let w = p * (1. - p);
            a += d;
            b += r.logit * d;
            aa += w;
            cross += w * r.logit;
            bb += w * r.logit * r.logit;
        }
        let det = aa * bb - cross * cross;
        ab[0] -= ((bb * a - cross * b) / det).clamp(-0.25, 0.25);
        ab[1] = (ab[1] - ((aa * b - cross * a) / det).clamp(-0.25, 0.25)).clamp(0.05, 5.);
    }
    ab
}
fn metrics(rows: &[Point], ab: [f64; 2]) -> Value {
    let mut bins = [0.; 10];
    let (mut mse, mut bias, mut native) = (0., 0., 0.);
    for r in rows {
        let p = pred(r, ab);
        let err = p - r.target;
        bins[((p * 10.) as usize).min(9)] += err;
        mse += err * err;
        bias += err;
        native += (r.native - r.target).powi(2);
    }
    let n = rows.len() as f64;
    json!({"rows":rows.len(),"mse_mp":mse/n,"native_mse_mp":native/n,"bias":bias/n,"ece10":bins.iter().map(|x|x.abs()).sum::<f64>()/n})
}
fn emit(name: &str, rows: &[Point], ab: [f64; 2]) {
    println!(
        "{}",
        json!({"set":name,"raw_ema":metrics(rows,[0.,1.]),"fixed_calibrated_ema":metrics(rows,ab)})
    );
}
fn hard(base: &Path, c: &Corpus, m: &Model, split: &str, ab: [f64; 2]) -> Res<()> {
    let dir = base.join(format!("dual-finalists-{split}-v1"));
    if split == "dev" {
        assert_eq!(
            crab_arena::factual::digest(&dir.join("manifest.json"))?,
            "1d58faf75556b98872419705a9e0303df596075525bf8a5fc9dd84e0eeaf9c09"
        );
    }
    let manifest: Value = serde_json::from_slice(&fs::read(dir.join("manifest.json"))?)?;
    let file = fs::read(dir.join("groups.jsonl"))?;
    assert_eq!(hash(&file), manifest["files"]["groups.jsonl"]);
    let raw = factual_bytes(base, split)?;
    let (mut all, mut leaders, mut diffs, mut costs, mut natives, mut wins) =
        (vec![], vec![], [0.; 2], 0., 0., 0);
    for l in std::str::from_utf8(&file)?.lines() {
        let g: Value = serde_json::from_str(l)?;
        let ord = number(&g, "factual_ordinal")?;
        if split == "train" && c.factual_keys[ord * 48 + 13] != 1 {
            continue;
        }
        let r = factual_record(&raw, ord)?;
        assert!(
            r.eligible
                && r.seed == g["seed"].as_u64().unwrap()
                && r.ply as usize == number(&g, "ply")?
                && r.leg as usize == number(&g, "leg")?
        );
        let v = view(&r);
        let mut rows = vec![];
        for (i, a) in g["candidates"].as_array().unwrap().iter().enumerate() {
            let pm = packed(action(&a["action"])?, a["score"].as_i64().unwrap() as i32);
            let labels = world_spreads(
                &g,
                if split == "dev" {
                    "dev-select"
                } else {
                    "train"
                },
                i,
            )?;
            assert_eq!(labels.len(), 32);
            rows.push(Example::new(
                RootAfterboard::encode(c.kwg, c.klv, &v, &pm)?.0,
                &labels,
            ));
        }
        let p = points(m, &rows)?;
        let n = p.len();
        for (k, cal) in [[0., 1.], ab].into_iter().enumerate() {
            diffs[k] += p[1..]
                .iter()
                .map(|r| ((pred(r, cal) - pred(&p[0], cal)) - (r.target - p[0].target)).powi(2))
                .sum::<f64>()
                / (n - 1) as f64;
        }
        let mut best = 0;
        let mut anchor = 0;
        for i in 1..n {
            if p[i].logit > p[best].logit {
                best = i;
            }
            if p[i].native > p[anchor].native {
                anchor = i;
            }
        }
        let top = p.iter().map(|r| r.target).fold(0., f64::max);
        costs += top - p[best].target;
        natives += top - p[anchor].target;
        wins += usize::from(top == p[best].target);
        leaders.push(p[0]);
        all.extend(p);
    }
    let n = leaders.len() as f64;
    emit(&format!("{split}_paired_32_leader"), &leaders, ab);
    emit(&format!("{split}_paired_32_candidates"), &all, ab);
    println!(
        "{}",
        json!({"set":format!("{split}_paired_32_groups"),"groups":leaders.len(),"root_weighted_delta_rmse_raw_cal":diffs.map(|d|(d/n).sqrt()),"empirical_finalist_regret_mp":costs/n,"anchor_empirical_finalist_regret_mp":natives/n,"empirical_top1":wins as f64/n})
    );
    Ok(())
}
fn historical_seeds(base: &Path) -> Res<HashSet<u64>> {
    let mut excluded = HashSet::new();
    for file in fs::read_dir(base.join("root-afterboard-v1"))? {
        let file = file?;
        let name = file.file_name();
        let name = name.to_string_lossy();
        if name.starts_with("train-") && name.len() == 14 && name.ends_with(".jsonl") {
            for l in fs::read_to_string(file.path())?.lines() {
                let j: Value = serde_json::from_str(l)?;
                excluded.insert(j["root"]["seed"].as_u64().unwrap());
            }
        }
    }
    Ok(excluded)
}
pub fn run(base: &Path, c: &Corpus, arm: &str, path: &Path) -> Res<()> {
    let digest = hash(&fs::read(path)?);
    let receipt = match arm {
        "cheap" if digest == "965bd6d46a2a3ea517c7fc5ca86a4a754752b270b063eb05091781b2968504b2" => {
            Value::Null
        }
        "broad" | "narrow" => {
            let r: Value = serde_json::from_slice(&fs::read(path.with_extension("receipt.json"))?)?;
            if r["arm"] != arm || r["checkpoint_sha256"] != digest {
                return Err("fit receipt does not match arm and EMA".into());
            }
            r
        }
        _ => return Err("expected registered arm or SHA-pinned cheap EMA".into()),
    };
    let m = Model::load(path)?;
    assert_eq!(m.calibration, [[0., 1.]; 2]);
    let mut cal = [[0., 1.]; 2];
    for s in 0..2 {
        let mut obs = vec![];
        let mut rows = vec![];
        let n = if s == 0 {
            c.raw_counts[0]
        } else {
            c.joint_cal.len()
        };
        for i in 0..n {
            let id = if s == 0 {
                if !c.cal_factual(i)? {
                    continue;
                }
                i
            } else {
                c.joint_cal.get(i)
            };
            rows.extend(c.sample(s, id, 0)?);
            if rows.len() == 16 {
                obs.extend(points(&m, &rows)?);
                rows.clear();
            }
        }
        obs.extend(points(&m, &rows)?);
        cal[s] = calibrate(&obs);
        println!(
            "{}",
            json!({"source":NAMES[s],"calibration_only_n":obs.len(),"affine_logit":cal[s]})
        );
        if arm == "cheap" {
            continue;
        }
        let mut cursor = super::stream::Cursor::new(c, s, arm == "narrow");
        let n = usize::try_from(
            receipt["distinct_units"][s]
                .as_u64()
                .ok_or("missing source exposure")?,
        )?;
        let mut seen = vec![];
        let volume = receipt["parameters"].as_u64() == Some(3807080);
        let n = if volume { n.min(4096) } else { n };
        for _ in 0..n {
            let (k, alt) = cursor.draw();
            seen.push((c.indices[s].get(k), alt));
        }
        let mut obs = vec![];
        for wave in seen.chunks(16) {
            rows.clear();
            for &(id, alt) in wave {
                rows.extend(c.sample(s, id, alt)?);
            }
            obs.extend(points(&m, &rows)?);
        }
        emit(
            &format!("{}_fit_distinct_single_outcomes", NAMES[s]),
            &obs,
            cal[s],
        );
    }
    let raw = factual_bytes(base, "dev")?;
    let mut held = HashSet::new();
    let frame = fs::read_to_string(base.join("dual-union-dev-v1/frame.jsonl"))?;
    assert_eq!(
        hash(frame.as_bytes()),
        "2bbda5745dbb72106ab5c546b11955dfe346b2aba887fc05ffc7f4e108de0cbf"
    );
    for line in frame.lines() {
        let j: Value = serde_json::from_str(line)?;
        held.insert(j["seed"].as_u64().unwrap());
    }
    let order = super::stream::Order::new(raw.len() / 337, 70244);
    let mut obs = vec![];
    let mut rows = vec![];
    for k in 0..raw.len() / 337 {
        let r = factual_record(&raw, order.at(k))?;
        if r.input.bag == 0 || (r.input.scoreless >= 5 && r.score == 0) || !held.insert(r.seed) {
            continue;
        }
        rows.push(Example::new(
            RootAfterboard::encode(c.kwg, c.klv, &view(&r), &packed(r.played, r.score.into()))?.0,
            &[r.spread.into()],
        ));
        if rows.len() == 16 {
            obs.extend(points(&m, &rows)?);
            rows.clear();
        }
        if obs.len() == 1024 {
            break;
        }
    }
    emit("dev_factual_single_outcomes", &obs, cal[0]);
    let recovered = base.join("joint-teacher-v1/recovered");
    assert_eq!(
        crab_arena::factual::digest(&recovered.join("manifest.json"))?,
        "0860aeb7fd1cb3bbba8c64592f712e78b12aa8ec5a0ce701c559c3b90ad4c7b9"
    );
    let shard = Shard::open(&recovered, "dev")?;
    obs.clear();
    rows.clear();
    let volume_study = arm == "cheap" || receipt["parameters"].is_number();
    let excluded = if volume_study {
        historical_seeds(base)?
    } else {
        HashSet::new()
    };
    for i in 0..shard.rows().len() {
        let e = shard.get(i);
        if excluded.contains(&e.id.seed) {
            continue;
        }
        rows.push(Example::new(
            SampledLeaf::encode(c.kwg, &e.leaf)?.0,
            &[e.scores[0] - e.scores[1]],
        ));
        if rows.len() == 16 {
            obs.extend(points(&m, &rows)?);
            rows.clear();
        }
    }
    obs.extend(points(&m, &rows)?);
    emit("dev_recovered_joint_single_outcomes", &obs, cal[1]);
    // The paired targets are 32-world selection means, not single-game labels.
    let paired_cal = if volume_study { [0., 1.] } else { cal[0] };
    hard(base, c, &m, "train", paired_cal)?;
    hard(base, c, &m, "dev", paired_cal)
}
