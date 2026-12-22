//! Fixed-work replay of the named 60-second hybrid on recorded NWL23 turns.
//! Input is written by tools/search_speed_bench.py. Transcript replay, output,
//! model initialization and legality checks are outside the measured interval.
use super::{
    Kwg, Match, Referee, Seat, action, cgp, crab, hash, rack, spatial_leaf, turn_search_seed,
};
use anyhow::{Context, Result, ensure};
use crab_core::{
    klv::Klv,
    player::{Choice, View, cutoff, depletion},
};
use serde::Deserialize;
use serde_json::{Value, json};
#[cfg(feature = "search-profile")]
pub(super) mod profile;
use std::{
    fs,
    io::{Write, stdout},
    num::NonZeroUsize,
    path::PathBuf,
    time::{Duration, Instant},
};

#[derive(Deserialize)]
struct Asset {
    path: PathBuf,
    sha256: String,
}

impl Asset {
    fn bytes(&self) -> Result<Vec<u8>> {
        let bytes = fs::read(&self.path)?;
        ensure!(hash(&bytes) == self.sha256, "changed input {:?}", self.path);
        Ok(bytes)
    }
}

#[derive(Deserialize)]
struct Inputs {
    kwg: Asset,
    klv: Asset,
    model: Asset,
    executor: Asset,
}

#[derive(Deserialize)]
struct Work {
    upper_waves: u64,
    greedy_branches: u64,
    native_rounds: u64,
    peg_batches: NonZeroUsize,
}

#[derive(Deserialize)]
struct Root {
    id: String,
    pair: PathBuf,
    pair_sha256: String,
    leg: usize,
    ply: usize,
    bag: usize,
    seed: u64,
    search_seed: u64,
    cgp: String,
}

#[derive(Deserialize)]
struct Job {
    inputs: Inputs,
    roots: Vec<Root>,
    work: Work,
    threads: usize,
    repeats: usize,
    profile: bool,
    /// The hybrid's opponent rack model, in the command line's text form
    /// (`uniform`, `racknet`, `bayesian[:T]`, `snis-unit`). Absent: uniform,
    /// as every earlier job ran.
    #[serde(default)]
    rack_model: Option<String>,
}

impl Root {
    fn restore(&self, lex: &Kwg, files: &Inputs) -> Result<Referee> {
        let data = fs::read(&self.pair)?;
        ensure!(hash(&data) == self.pair_sha256, "transcript changed");
        let m: Match = serde_json::from_slice(&data)?;
        let game = m.games.get(self.leg).context("leg missing")?;
        let t = game.turns.get(self.ply).context("turn missing")?;
        ensure!(
            self.id == format!("{}/{}/{}", m.seed, self.leg, self.ply)
                && self.seed == m.seed
                && m.kwg_sha256 == files.kwg.sha256
                && m.builds_sha256.iter().all(|sha| *sha == files.klv.sha256)
                && m.crab_exe_sha256.as_ref() == Some(&files.executor.sha256)
                && m.players == ["crab-deep-spatial-leaf", "crab-deep-v2"]
                && m.clock_ns == 60_000_000_000
                && t.actor == 0
                && game.seats == [self.leg, 1 - self.leg]
                && game.seats[self.ply % 2] == t.actor
                && t.bag_count == self.bag
                && (2..=86).contains(&self.bag)
                && self.search_seed
                    == turn_search_seed(
                        &m.players,
                        m.policy_seed.context("policy seed missing")?,
                        self.ply,
                        t.actor
                    ),
            "root identity mismatch"
        );
        let mut state = Referee::new(m.seed);
        for played in &game.turns[..self.ply] {
            let board = &state.observation(Seat::First).public.board;
            let (mv, points) =
                action(played.row.as_deref().context("missing move")?, board, false)?;
            ensure!(
                state.play(mv, |w| lex.contains_word(w)) == Ok(points),
                "illegal prefix"
            );
        }
        let obs = state.observation(self.seat());
        ensure!(
            obs.bag_size == self.bag
                && self.cgp == t.cgp
                && cgp(obs.public, &rack(obs.own.rack)) == self.cgp,
            "referee restored a different observation"
        );
        Ok(state)
    }

    fn seat(&self) -> Seat {
        if self.ply % 2 == 0 {
            Seat::First
        } else {
            Seat::Second
        }
    }
}

fn label(mv: crab_core::movegen::Action, points: i32) -> String {
    let mut row = crab::render_row(mv, points, "");
    row.truncate(row.len() - " []".len());
    row
}

fn candidates(choice: &Choice) -> Vec<Value> {
    choice
        .candidates
        .iter()
        .map(|c| {
            json!({
                "action": label(c.action, c.score), "samples": c.samples, "value": c.mean,
            })
        })
        .collect()
}

/// The job's rack model: absent is uniform. The native route below bag 8
/// deals uniform worlds whatever the model, so any other model there would be
/// recorded but never used, and is refused.
fn job_rack_model(text: Option<&str>, bags: impl IntoIterator<Item = usize>) -> Result<crab_core::belief::RackBelief> {
    let model: crab_core::belief::RackBelief = match text {
        Some(text) => text.parse().map_err(|e| anyhow::anyhow!("rack_model {text}: {e}"))?,
        None => Default::default(),
    };
    ensure!(model == crab_core::belief::RackBelief::Uniform || bags.into_iter().all(|bag| bag >= 8),
        "rack_model {model} applies to the hybrid's roots (bags 8 and up) only");
    Ok(model)
}

pub(super) fn run(args: &[String]) -> Result<()> {
    let [path] = args else {
        anyhow::bail!("search-speed JOB.json")
    };
    let job: Job = serde_json::from_slice(&fs::read(path)?)?;
    ensure!(
        !job.profile || cfg!(feature = "search-profile"),
        "build has no profiler"
    );
    let work = &job.work;
    ensure!(!job.roots.is_empty() && job.repeats > 0 && (1..=64).contains(&job.threads));
    ensure!(
        (1..=1024).contains(&work.upper_waves)
            && (384..=100_000_000).contains(&work.greedy_branches)
            && (1..=1_000_000).contains(&work.native_rounds)
    );
    let rack_model = job_rack_model(job.rack_model.as_deref(), job.roots.iter().map(|r| r.bag))?;
    // racknet, and the SNIS proposal, run V2 or stop with exit 4 unless V1 is allowed.
    let racknet = (rack_model != crab_core::belief::RackBelief::Uniform)
        .then(|| super::bind_racknet(&job.inputs.kwg.sha256, &job.inputs.klv.sha256, 0))
        .transpose()?;
    let setup = Instant::now();
    let lex = Kwg::from_bytes(&job.inputs.kwg.bytes()?).map_err(anyhow::Error::msg)?;
    lex.word_map();
    let kwg_ns = setup.elapsed().as_nanos();
    let klv = Klv::from_bytes(&job.inputs.klv.bytes()?).map_err(anyhow::Error::msg)?;
    let klv_ns = setup.elapsed().as_nanos() - kwg_ns;
    let workers = rayon::ThreadPoolBuilder::new()
        .num_threads(job.threads)
        .build()?;
    let pool_ns = setup.elapsed().as_nanos() - kwg_ns - klv_ns;
    let mut actor = if job.roots.iter().any(|r| r.bag >= 8) {
        let path = std::env::var_os("CRAB_SPATIAL_LEAF_MODEL").context("missing model")?;
        ensure!(
            PathBuf::from(path) == job.inputs.model.path,
            "model path mismatch"
        );
        let mut actor = spatial_leaf::Actor::load_hybrid()?;
        actor.rack_model = rack_model;
        Some(actor)
    } else {
        None
    };
    if job.profile {
        let actor_ns = setup.elapsed().as_nanos() - kwg_ns - klv_ns - pool_ns;
        eprintln!("search-speed setup kwg_ns={kwg_ns} klv_ns={klv_ns} pool_ns={pool_ns} actor_ns={actor_ns}");
    }
    let positions = job
        .roots
        .iter()
        .map(|root| {
            root.restore(&lex, &job.inputs)
                .with_context(|| root.id.clone())
        })
        .collect::<Result<Vec<_>>>()?;
    let mut output = stdout().lock();
    for repeat in 0..job.repeats {
        for (root, original) in job.roots.iter().zip(&positions) {
            let mut state = original.clone();
            let obs = state.observation(root.seat());
            let seed = root.search_seed;
            // A safety bound only. A timeout invalidates the run.
            let until = Instant::now() + Duration::from_secs(600);
            #[cfg(feature = "search-profile")]
            let session = job
                .profile
                .then(|| crab_core::search_profile::Session::start(&workers, true));
            let start = Instant::now();
            let view = View::of(&obs);
            let (choice, trace, peg) = if root.bag >= 8 {
                let actor = actor.as_mut().unwrap();
                actor.set_playing_depth(root.bag);
                let cap = if root.bag >= 15 {
                    work.upper_waves
                } else {
                    work.greedy_branches
                };
                let (choice, trace) = actor.turn(
                    &lex, &klv, &view, obs.public, seed, until, cap, &workers, None,
                )?;
                (choice, trace, None)
            } else {
                let (choice, _) = cutoff::search_deep_traced(
                    &lex,
                    &klv,
                    &view,
                    seed,
                    until,
                    work.native_rounds,
                    &workers,
                    None,
                );
                let d = depletion::refine_fixed(
                    &lex,
                    &klv,
                    &view,
                    choice.clone(),
                    seed,
                    until,
                    job.threads,
                    work.peg_batches,
                );
                (choice, String::new(), Some(d))
            };
            let elapsed_ns = start.elapsed().as_nanos() as u64;
            #[cfg(feature = "search-profile")]
            let profile = session.map(|s| s.finish());
            ensure!(
                Instant::now() + Duration::from_millis(100) < until && choice.rounds > 0,
                "incomplete decision at {}",
                root.id
            );
            let (mv, points) = peg
                .as_ref()
                .map_or((choice.action, choice.score), |d| (d.action, d.score));
            if let Some(d) = &peg {
                ensure!(
                    choice.rounds == work.native_rounds && (d.total_pairs > 0 || d.finalists == 1)
                );
            } else {
                ensure!(trace.contains(&format!("model-sha256={}", job.inputs.model.sha256)));
            }
            ensure!(
                state.play(mv.try_into().map_err(anyhow::Error::msg)?, |w| lex
                    .contains_word(w))
                    == Ok(points),
                "wrong score or illegal decision at {}",
                root.id
            );
            let branches: u64 = choice.candidates.iter().map(|c| c.samples).sum();
            let refinement = peg.map(|d| {
                json!({
                    "rank": d.selected_rank, "delta": d.estimated_delta, "bounds": d.bounds,
                    "pairs": d.total_pairs, "worlds": d.worlds, "completed": d.completed,
                    "nodes": d.nodes, "solves": d.solves, "proofs": d.proofs,
                    "deepened": d.deepened, "finalists": d.finalists,
                })
            });
            #[cfg(not(feature = "search-profile"))]
            let profile: Option<Value> = None;
            writeln!(
                output,
                "{}",
                json!({
                    "id": root.id, "bag": root.bag, "repeat": repeat, "seed": seed,
                    "action": label(mv, points), "elapsed_ns": elapsed_ns,
                    "rounds": choice.rounds, "worlds": branches, "trace": trace,
                    "candidates": candidates(&choice), "peg": refinement, "profile": profile,
                    "rack_model": rack_model.to_string(), "racknet": racknet,
                    "readable": crab_core::belief::readable(&view),
                })
            )?;
            output.flush()?;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crab_core::belief::RackBelief;

    #[test]
    fn jobs_name_the_hybrids_rack_model_in_the_command_line_grammar() {
        assert_eq!(job_rack_model(None, [3, 10]).unwrap(), RackBelief::Uniform);
        assert_eq!(job_rack_model(Some("racknet"), [10, 40]).unwrap(), RackBelief::RackNet);
        assert_eq!(job_rack_model(Some("bayesian:3"), [8]).unwrap(), RackBelief::BayesianSnis(3.));
        assert_eq!(job_rack_model(Some("snis-unit"), [20]).unwrap(), RackBelief::SnisUnit);
        // The blocking path has no name; the native route ignores a model.
        assert!(job_rack_model(Some("bayesian-blocking"), [10]).is_err());
        assert!(job_rack_model(Some("bayesian"), [10, 7]).is_err());
        assert!(job_rack_model(Some("uniform"), [7]).is_ok());
        // A job written before the field still parses, as uniform.
        let old: Option<String> = serde_json::from_str::<serde_json::Value>(r#"{"threads":1}"#).unwrap()
            .get("rack_model").and_then(|v| v.as_str().map(String::from));
        assert_eq!(job_rack_model(old.as_deref(), [10]).unwrap(), RackBelief::Uniform);
    }
}
