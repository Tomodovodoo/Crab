#[path = "lane/reply_teacher.rs"]
mod reply_teacher;
#[cfg(feature = "both-rack")]
#[path = "lane/both_rack.rs"]
mod both_rack;
#[path = "lane/production.rs"]
mod production;
#[path = "lane/trajectory.rs"]
mod trajectory;
#[path = "lane/data.rs"]
mod data;
#[path = "lane/decision_panel.rs"]
mod decision_panel;
#[path = "lane/freeze.rs"]
mod freeze;
#[path = "lane/integrated.rs"]
mod integrated;
#[path = "lane/integrated_data.rs"]
mod integrated_data;
#[path = "lane/searched_audit.rs"]
mod searched_audit;
#[path = "lane/stream.rs"]
mod stream;
#[path = "lane/stream_data.rs"]
mod stream_data;
#[path = "lane/stream_eval.rs"]
mod stream_eval;
use crab_arena::joint_shard::Shard;
use crab_core::{klv::Klv, movegen::Kwg};
use crab_inference::lane::{Model, SampledLeaf};
use std::{
    env, fs,
    path::{Path, PathBuf},
    time::Instant,
};
type Res<T> = Result<T, Box<dyn std::error::Error>>;
fn assets() -> Res<(PathBuf, Kwg, Klv)> {
    // The cache and the NWL23 files, resolved as crab_core::pipeline_data documents.
    let sources = crab_core::pipeline_data::from_env();
    let cache = sources.cache().ok_or("no cache folder: set CRAB_CACHE")?;
    let (kwg, klv, _) = sources.nwl23()?;
    let graph = fs::read(kwg)?;
    if data::hash(&graph) != crab_arena::factual::GRAPH {
        return Err("NWL23 graph digest mismatch".into());
    }
    let lex = Kwg::from_bytes(&graph)?;
    let table = fs::read(klv)?;
    if data::hash(&table) != "8ff8db0d2eacf3482041e6dd51957bdc0ccc777184f91ea29d868c253c45fa03" {
        return Err("NWL23 KLV digest mismatch".into());
    }
    let klv = Klv::from_bytes(&table)?;
    Ok((cache.join("foundation-v1"), lex, klv))
}
fn main() -> Res<()> {
    let a: Vec<_> = env::args().collect();
    let (base, kwg, klv) = assets()?;
    #[cfg(feature = "both-rack")]
    if let [_, mode, checkpoint] = a.as_slice()
        && mode == "both-rack-bingo"
    {
        return both_rack::bingo::run(&base, &kwg, &klv, Path::new(checkpoint));
    }
    if let [_, mode, out] = a.as_slice() && mode == "reply-teacher-dev" {
        return reply_teacher::run(&base, &kwg, &klv, Path::new(out));
    }
    #[cfg(feature = "both-rack")]
    if let [_, mode, checkpoint, split, output, release @ ..] = a.as_slice()
        && matches!(mode.as_str(), "both-rack-grade" | "both-rack-cutoff-grade")
    {
        let dir = match (split.as_str(), release) {
            ("dev" | "test", []) => base.join("strong-trajectory-v1"),
            ("confirm", []) => base.join("strong-trajectory-confirmation-v1"),
            ("confirm", [path]) => {
                let dir = PathBuf::from(path);
                both_rack::check_fresh_release(&base, &dir)?;
                dir
            }
            _ => return Err("expected dev, test, or confirm with optional fresh release".into()),
        };
        return both_rack::grade(
            &dir, &kwg, &klv, Path::new(checkpoint), split, Path::new(output),
            mode == "both-rack-cutoff-grade",
        );
    }
    #[cfg(feature = "both-rack")]
    if let [_, mode, out] = a.as_slice()
        && matches!(
            mode.as_str(),
            "both-rack-fit" | "both-rack-td" | "both-rack-pretrain" |
            "both-rack-density" | "both-rack-density-mixed" | "both-rack-draw-control" |
            "both-rack-reply" | "both-rack-reply-mixed"
        )
    {
        return both_rack::fit(&base, &kwg, &klv, Path::new(out), mode);
    }
    if let [_, mode, dir] = a.as_slice() && matches!(mode.as_str(),"production-trajectory-fit"|"production-trajectory-regularized") {
        return production::fit(&base, &kwg, &klv, Path::new(dir),mode=="production-trajectory-regularized");
    }
    if let [_, mode, checkpoint, rows, output] = a.as_slice()
        && mode == "trajectory-score"
    {
        return trajectory::score(&kwg, &klv, Path::new(rows), Path::new(checkpoint), Path::new(output));
    }
    if let [_, mode, rows, rest @ ..] = a.as_slice()
        && mode == "trajectory-audit" && rest.len() <= 1
    {
        return trajectory::audit(&kwg, Path::new(rows), rest.first().map(Path::new));
    }
    if let [_, mode, rows, output, epochs] = a.as_slice()
        && mode == "trajectory-fit"
    {
        return trajectory::fit(&kwg, Path::new(rows), Path::new(output), epochs.parse()?);
    }
    if let [_, mode, fixture, dir] = a.as_slice()
        && mode == "searched-axial-audit"
    {
        return searched_audit::run(&kwg, Path::new(fixture), Path::new(dir));
    }
    if let [_, mode, path] = a.as_slice()
        && matches!(
            mode.as_str(),
            "integrated-continuations" | "patch-continuations"
        )
    {
        return integrated_data::continuations(
            &base,
            &kwg,
            &klv,
            Path::new(path),
            if mode == "patch-continuations" { 16 } else { 4 },
        );
    }
    if a.get(1).map(String::as_str) == Some("integrated-branch-audit") {
        return integrated_data::branch_audit(&base, &kwg, &klv);
    }
    if let [_, mode, path] = a.as_slice()
        && mode == "integrated-pack"
    {
        return integrated::pack(&base, &kwg, &klv, Path::new(path));
    }
    if let [_, mode, path, dir, extra @ ..] = a.as_slice()
        && (mode == "integrated-fit" || mode == "patch-fit" || mode == "patch-query-fit")
        && extra.len() <= 1
    {
        return integrated::run(
            Path::new(path),
            Path::new(dir),
            extra.first().map(Path::new),
            mode.as_str(),
        );
    }
    if let [_, mode, pack, checkpoint] = a.as_slice()
        && mode == "patch-graph-audit"
    {
        return integrated::graph_audit(Path::new(pack), Path::new(checkpoint));
    }
    if let [_, mode, pack, panel, weights, out] = a.as_slice()
        && mode == "decision-grade"
    {
        return decision_panel::grade(
            Path::new(pack),
            Path::new(panel),
            Path::new(weights),
            Path::new(out),
        );
    }
    if let [_, mode, path] = a.as_slice()
        && matches!(
            mode.as_str(),
            "integrated-decision-panel" | "integrated-confirm-panel"
        )
    {
        return decision_panel::generate(
            &base,
            &kwg,
            &klv,
            Path::new(path),
            u64::from(mode == "integrated-confirm-panel"),
        );
    }
    if let [_, mode, path] = a.as_slice()
        && mode == "rack-control-panel"
    {
        return decision_panel::rack_panel(&base, &kwg, &klv, Path::new(path));
    }
    if a.get(1).map(String::as_str) == Some("integrated-census") {
        let pairs = integrated_data::corpus(&base)?;
        println!("authenticated {} distinct paired parents", pairs.len());
        return Ok(());
    }
    if let [_, mode, frame, sha, checkpoint, prefix] = a.as_slice()
        && mode == "choose-frame"
    {
        return freeze::choose_frame(
            Path::new(frame),
            sha,
            &kwg,
            &klv,
            Path::new(checkpoint),
            Path::new(prefix),
        );
    }
    let joint = Shard::open(&base.join("joint-teacher-v1/mixed"), "train")?;
    match a.get(1).map(String::as_str) {
        Some("volume" | "stream-census" | "stream-probe" | "stream-fit" | "stream-eval") => {
            let c = stream_data::Corpus::open(&base, &kwg, &klv, &joint)?;
            let shape = |n: usize| -> Res<[usize; 2]> {
                if a.len() == n {
                    return Ok([32, 1]);
                }
                if a.len() != n + 2 {
                    return Err("expected WIDTH BLOCKS".into());
                }
                Ok([a[n].parse()?, a[n + 1].parse()?])
            };
            match a[1].as_str() {
                "volume" if a.len() == 7 => stream::volume(
                    &c,
                    &a[2],
                    a[3].parse()?,
                    a[4].parse()?,
                    a[5].parse()?,
                    Path::new(&a[6]),
                )?,
                "stream-census" => stream::census(&c)?,
                "stream-probe" => stream::probe(&c, shape(2)?)?,
                "stream-eval" if a.len() == 4 => {
                    stream_eval::run(&base, &c, &a[2], Path::new(&a[3]))?
                }
                "stream-fit" if a.len() >= 7 => stream::train(
                    &c,
                    &a[2],
                    a[3].parse()?,
                    a[4].parse()?,
                    a[5].parse()?,
                    Path::new(&a[6]),
                    shape(7)?,
                )?,
                _ => return Err("stream-fit ARM BUDGET EFFECTIVE PHYSICAL OUT".into()),
            }
        }
        _ => {
            return Err(
                "expected volume, stream-census, stream-probe, stream-fit, or stream-eval".into(),
            );
        }
    }
    Ok(())
}
