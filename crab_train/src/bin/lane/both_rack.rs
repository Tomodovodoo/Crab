//! Deal-conditioned settlement training. Hidden racks come from deterministic
//! referee replay and can only be used in sampled-world inference.
use super::{
    Klv, Kwg, Res, data,
    integrated::{Telemetry, now},
};
use crab_arena::factual;
use crab_core::{
    Seat,
    movegen::Prepared,
    player::{Rng, View, match_expectation, searched_settlement::Deals},
    referee::{self, Referee},
};
use crab_inference::{
    searched_reply::Query,
    spatial::{
        Precision,
        rack_bank::{self, RackCritic, SettlementQuery},
    },
};
use serde_json::{Value, json};
use std::{
    collections::{HashMap, HashSet},
    fs,
    io::Write,
    path::Path,
};

const SPEC: &str = "w96;public;a,m,a,m;channels";
const BATCH: usize = 64;

struct Row {
    cells: [[u32; 3]; 225],
    physical: SettlementQuery,
    settled: i32,
    td_spread: f64,
    future_draw_value: f64,
    public_mp: f64,
    state_mp: f64,
    joint_native_mp: f64,
    root_only: SettlementQuery,
    sampled: Vec<SettlementQuery>,
    sampled_state_mp: f64,
    seed: u64,
    leg: u8,
    ply: u16,
    margin: i32,
    bag: usize,
    open: usize,
}

fn seat(s: usize) -> Seat {
    if s == 0 { Seat::First } else { Seat::Second }
}

#[path = "both_rack/audit.rs"]
mod audit;
#[path = "both_rack/bingo.rs"]
pub(super) mod bingo;
#[path = "both_rack/replay.rs"]
mod replay;
use audit::{collision, evaluate, public_metrics};
use replay::{load, mixed};

pub(super) fn fit(base: &Path, lex: &Kwg, klv: &Klv, out: &Path, mode: &str) -> Res<()> {
    let pretrain = matches!(
        mode,
        "both-rack-pretrain" | "both-rack-density-mixed" | "both-rack-reply-mixed"
    );
    let td = matches!(mode, "both-rack-td" | "both-rack-pretrain");
    let chance_control = mode == "both-rack-draw-control";
    let reply = mode.starts_with("both-rack-reply");
    let density = mode.starts_with("both-rack-density") || reply;
    let dir = base.join("strong-trajectory-v1");
    let mut seen = HashSet::new();
    let train = load(&dir, "train", lex, klv, &mut seen, reply)?;
    let dev = load(&dir, "dev", lex, klv, &mut seen, reply)?;
    // The two catalogs provide seed IDs without opening confirmation labels.
    let mut reserved = HashSet::new();
    for release in [&dir, &base.join("strong-trajectory-confirmation-v1")] {
        let seeds = catalog_seeds(release)?;
        if !reserved.is_disjoint(&seeds) {
            return Err("overlapping external catalogs".into());
        }
        reserved.extend(seeds);
    }
    let noise = |rows: &[Row]| {
        let mut raw = 0.;
        let mut corrected = 0.;
        let mut luck = 0.;
        for r in rows {
            let error = f64::from(r.settled) - r.physical.location;
            raw += error * error;
            corrected += (error - r.future_draw_value).powi(2);
            luck += r.future_draw_value;
        }
        [raw, corrected, luck].map(|x| x / rows.len() as f64)
    };
    let warm = if pretrain {
        mixed(
            base,
            lex,
            klv,
            &reserved,
            if density { usize::MAX } else { 96 },
            reply,
        )?
    } else {
        vec![]
    };
    fs::create_dir(out)?;
    let mut log = fs::File::create_new(out.join("epochs.jsonl"))?;
    writeln!(
        log,
        "{}",
        json!({"head_audit":rack_bank::audit()?,"spec":SPEC,"td":td,"density":density,"metrics":["joint_model_brier","public_logistic","joint_logistic","state_value","model_mae"]})
    )?;
    writeln!(
        log,
        "{}",
        json!({"future_draw_control":{"train":noise(&train),"dev":noise(&dev),
        "metrics":["raw_squared_error","adjusted_squared_error","mean_future_draw_value"]}})
    )?;
    let mut net = if density {
        RackCritic::new_density(SPEC, Precision::F16, reply)?
    } else {
        RackCritic::new_settled(SPEC, Precision::F16)?
    };
    writeln!(
        log,
        "{}",
        json!({"native_collision":collision(&net,lex,klv,true)?})
    )?;
    let mut rng = Rng::new(314159);
    let telemetry = Telemetry::start(out)?;
    let initial = evaluate(&net, &dev, None)?;
    writeln!(
        log,
        "{}",
        json!({"epoch":0,"dev":initial,"train_rows":train.len(),"dev_rows":dev.len()})
    )?;
    let baseline = public_metrics(&net, &dev, None)?;
    if (!reply && (baseline[0] - baseline[1]).abs() > 1e-7)
        || (initial[0] - initial[2]).abs() > 1e-7
    {
        return Err("zero residual failed to recover native baseline".into());
    }
    writeln!(log, "{}", json!({"public_initial":baseline}))?;
    let mut best_physical = initial[0];
    let mut best = baseline[0];
    if density {
        net.save_settled(&out.join("cutoff.best"))?;
    }
    net.save_settled(&out.join("joint.best"))?;
    for (stage, rows, epochs) in [
        ("mixed", warm.as_slice(), 3),
        ("external", train.as_slice(), 6),
    ] {
        if rows.is_empty() {
            continue;
        }
        let mut order: Vec<_> = (0..rows.len()).collect();
        for epoch in 1..=epochs {
            for i in (1..order.len()).rev() {
                order.swap(i, rng.below(i + 1));
            }
            let start = now();
            for batch in order.chunks(BATCH) {
                let mut cells = Vec::new();
                let mut query = Vec::new();
                let mut mask = Vec::new();
                let mut labels = Vec::new();
                for &i in batch {
                    let r = &rows[i];
                    cells.push(r.cells);
                    let root_mode = (epoch + i) % 2 == 0;
                    let q = if root_mode { &r.root_only } else { &r.physical };
                    query.push(q.context);
                    mask.push(q.next_mask);
                    let target_spread = if chance_control {
                        f64::from(r.settled) - r.future_draw_value
                    } else if td {
                        r.td_spread
                    } else {
                        f64::from(r.settled)
                    };
                    labels.push([
                        (1 + r.settled.signum()) as f32 / 2.,
                        ((target_spread - q.location) / 50.) as f32,
                    ]);
                }
                net.train_settled(
                    &cells,
                    &query,
                    &mask,
                    &labels,
                    0.0001 / (epoch as f32).sqrt(),
                )?;
            }
            net.synchronize()?;
            let end = now();
            // nvidia-smi samples every 500 ms. A subsecond transfer epoch
            // cannot establish sustained utilization.
            let util = if end - start >= 1000 {
                Some(telemetry.mean(start, end)?)
            } else {
                None
            };
            let dv = evaluate(&net, &dev, None)?;
            let public = public_metrics(&net, &dev, None)?;
            let rec = json!({"stage":stage,"rows":rows.len(),"epoch":epoch,"dev":dv,"public":public,"gpu_util":util,"start_ms":start,"end_ms":end,
            "examples_s":1000.*rows.len() as f64/(end-start) as f64});
            println!("{rec}");
            writeln!(log, "{rec}")?;
            if density && dv[0] < best_physical {
                best_physical = dv[0];
                net.save_settled(&out.join("cutoff.best"))?;
            }
            if public[0] < best {
                best = public[0];
                net.save_settled(&out.join("joint.best"))?;
            }
        }
        if stage == "mixed" {
            net = RackCritic::load_settled(&out.join("joint.best"), Precision::F16)?;
        }
    }
    let selected = RackCritic::load_settled(&out.join("joint.best"), Precision::F16)?;
    writeln!(
        log,
        "{}",
        json!({"selected_collision":collision(&selected,lex,klv,false)?})
    )?;
    let mut file = fs::File::create_new(out.join("dev.jsonl"))?;
    public_metrics(&selected, &dev, Some(&mut file))?;
    Ok(())
}

fn catalog_seeds(dir: &Path) -> Res<HashSet<u64>> {
    let manifest: Value = serde_json::from_slice(&fs::read(dir.join("manifest.json"))?)?;
    let mut seeds = HashSet::new();
    for entry in manifest["sources"].as_array().ok_or("missing source list")? {
        let seed = entry["seed"].as_u64().ok_or("missing source seed")?;
        if !seeds.insert(seed) {
            return Err("duplicate physical deal in strong catalog".into());
        }
    }
    Ok(seeds)
}

pub(super) fn check_fresh_release(base: &Path, dir: &Path) -> Res<()> {
    let seeds = catalog_seeds(dir)?;
    for name in ["strong-trajectory-v1", "strong-trajectory-confirmation-v1"] {
        if !seeds.is_disjoint(&catalog_seeds(&base.join(name))?) {
            return Err("fresh release overlaps a strong catalog".into());
        }
    }
    let mut overlaps_training = false;
    factual::read(&base.join("dual-root-v1"), "train", |r| {
        overlaps_training |= seeds.contains(&r.seed);
        Ok(())
    })?;
    if overlaps_training {
        return Err("fresh release overlaps mixed training data".into());
    }
    Ok(())
}

/// Score one frozen release without using its outcomes to select weights.
pub(super) fn grade(
    dir: &Path,
    lex: &Kwg,
    klv: &Klv,
    checkpoint: &Path,
    split: &str,
    path: &Path,
    physical: bool,
) -> Res<()> {
    let net = RackCritic::load_settled(checkpoint, Precision::F16)?;
    let rows = load(dir, split, lex, klv, &mut HashSet::new(), net.uses_reply())?;
    let mut file = fs::File::create_new(path)?;
    let mut file_arg = Some(&mut file);
    let joint = evaluate(&net, &rows, if physical { file_arg.take() } else { None })?;
    let public = public_metrics(&net, &rows, file_arg)?;
    println!(
        "{}",
        json!({"split":split,"rows":rows.len(),"public":public,"joint":joint,
            "collision":collision(&net,lex,klv,false)?})
    );
    Ok(())
}
