//! Frozen referee and public shortlist in the parent. A separately built
//! actor ranks those moves. Neither actor receives the deal seed or its leg.
use super::{Checkpoints, FixedObjective, PolicyRng, generate, hash, publish_json};
use anyhow::{Context, Result, ensure};
use crab_core::{
    Rack,
    belief::{LastMove, Seen},
    klv::Klv,
    movegen::{Action, Kwg},
    player::{Candidate, Choice, View, search_fixed_scored},
};
use serde::{Deserialize, Serialize};
use serde_json::json;
use std::{
    fs,
    io::{self, BufRead, BufReader, Write},
    path::Path,
    process::{Child, ChildStdin, ChildStdout, Command, Stdio},
    time::{Duration, Instant},
};

const KWG: &str = "950492fe8d4c75ad5e595c756d10c5ec671a711fe5b21a5dd05eef63b21d688f";
const KLV: &str = "8ff8db0d2eacf3482041e6dd51957bdc0ccc777184f91ea29d868c253c45fa03";
const Q50K: &str = "172465f36b0b2cbd644995984268a9c5e4c7c0642d9ed2d896fbbc69e8028c4e";

#[derive(Serialize, Deserialize)]
#[serde(remote = "Action")]
enum WireAction {
    Place([u16; 7]),
    Exchange(Rack),
    Pass,
}

#[derive(Serialize, Deserialize)]
#[serde(remote = "Seen")]
enum WireSeen {
    Place(#[serde(with = "WireAction")] Action, Rack),
    Exchange(u8),
    Pass,
}

#[derive(Serialize, Deserialize)]
struct Previous(Vec<u8>, Rack, usize, #[serde(with = "WireSeen")] Seen);

#[derive(Serialize, Deserialize)]
struct Row(#[serde(with = "WireAction")] Action, i32, f32);

#[derive(Serialize, Deserialize)]
struct Request {
    board: Vec<u8>,
    rack: Rack,
    unseen: Rack,
    opponent_rack_size: usize,
    scores: [i32; 2],
    scoreless: u8,
    last: Option<Previous>,
    worlds: u16,
    world_seed: u64,
    rows: Vec<Row>,
}

impl Request {
    fn new(view: &View, worlds: u16, world_seed: u64, shortlist: &[Candidate]) -> Self {
        Self {
            board: view.board.to_vec(),
            rack: view.rack,
            unseen: view.unseen,
            opponent_rack_size: view.opponent_rack_size,
            scores: view.scores,
            scoreless: view.scoreless,
            last: view
                .last
                .as_ref()
                .map(|m| Previous(m.board.to_vec(), m.unseen, m.bag, m.seen.clone())),
            worlds,
            world_seed,
            rows: shortlist
                .iter()
                .map(|c| Row(c.action, c.score, c.prior))
                .collect(),
        }
    }

    fn view(&self) -> Result<View> {
        let last = self
            .last
            .as_ref()
            .map(|m| -> Result<_> {
                Ok(LastMove {
                    board: m.0.as_slice().try_into()?,
                    unseen: m.1,
                    bag: m.2,
                    seen: m.3.clone(),
                    hidden: 0,
                })
            })
            .transpose()?;
        Ok(View {
            board: self.board.as_slice().try_into()?,
            rack: self.rack,
            unseen: self.unseen,
            opponent_rack_size: self.opponent_rack_size,
            scores: self.scores,
            scoreless: self.scoreless,
            last,
        })
    }
}

fn pinned(path: &str, digest: &str) -> Result<Vec<u8>> {
    let bytes = fs::read(path).with_context(|| path.to_owned())?;
    ensure!(hash(&bytes) == digest, "fixture SHA-256 mismatch: {path}");
    Ok(bytes)
}

pub(crate) fn actor(args: &[String]) -> Result<()> {
    let [graph, table, config] = args else {
        anyhow::bail!("fixed-actor KWG KLV CONFIG")
    };
    let config_bytes = fs::read(config)?;
    #[cfg(feature = "joint-cutoff")]
    {
        let value: serde_json::Value = serde_json::from_slice(&config_bytes)?;
        if value == "native-six" || value.get("joint_cutoff").is_some() {
            let model = if value == "native-six" {
                None
            } else {
                #[derive(Deserialize)]
                #[serde(deny_unknown_fields)]
                struct Config {
                    joint_cutoff: std::path::PathBuf,
                    sha256: String,
                }
                let spec: Config = serde_json::from_value(value)?;
                let path = Path::new(config).parent().unwrap().join(spec.joint_cutoff);
                ensure!(
                    hash(&fs::read(&path)?) == spec.sha256,
                    "joint checkpoint digest mismatch"
                );
                Some(
                    crab_inference::joint_cutoff::JointModel::load(
                        &path,
                        crab_inference::spatial::Precision::F16,
                    )
                    .map_err(anyhow::Error::msg)?,
                )
            };
            let pool = rayon::ThreadPoolBuilder::new().num_threads(1).build()?;
            return serve(graph, table, |kwg, klv, view, rounds, _, seed, field| {
                let until = Instant::now() + Duration::from_secs(300);
                let unseen: usize = view.unseen.iter().map(|&n| usize::from(n)).sum();
                if unseen >= view.opponent_rack_size + 8
                    && let Some(net) = &model
                {
                    return crab_arena::joint_actor::search_field(
                        net, kwg, klv, view, field, seed, until, rounds, &pool,
                    )
                    .map(|(choice, _)| choice)
                    .map_err(anyhow::Error::msg);
                }
                Ok(crab_core::player::cutoff::search_deep_field(
                    kwg, klv, view, field, seed, until, rounds, &pool,
                ))
            });
        }
    }
    #[cfg(feature = "integrated")]
    if serde_json::from_slice::<serde_json::Value>(&config_bytes)?.is_object() {
        #[derive(serde::Deserialize)]
        #[serde(deny_unknown_fields)]
        struct CutoffConfig {
            cutoff: String,
            sha256: String,
            #[serde(default)]
            placement: crate::crab::integrated_actor::Placement,
        }
        let spec: CutoffConfig = serde_json::from_slice(&config_bytes)?;
        let path = std::path::Path::new(config)
            .parent()
            .unwrap()
            .join(spec.cutoff);
        ensure!(
            hash(&fs::read(&path)?) == spec.sha256,
            "cutoff checkpoint digest mismatch"
        );
        let model =
            crab_inference::lane::Model::load_integrated(&path).map_err(anyhow::Error::msg)?;
        model.retain_allocations().map_err(anyhow::Error::msg)?;
        let frozen = crab_inference::lane::Frozen::new(model).map_err(anyhow::Error::msg)?;
        let pool = rayon::ThreadPoolBuilder::new().num_threads(1).build()?;
        return serve(
            graph,
            table,
            |kwg, klv, view, rounds, _, seed, candidates| {
                Ok(crate::crab::integrated_actor::cutoff_choice(
                    &frozen,
                    spec.placement,
                    &pool,
                    kwg,
                    klv,
                    view,
                    candidates,
                    seed,
                    std::time::Instant::now() + std::time::Duration::from_secs(300),
                    rounds,
                )
                .0)
            },
        );
    }
    let mode: String = serde_json::from_slice(&config_bytes)?;
    let objective = match mode.as_str() {
        "spread" => FixedObjective::Spread,
        "expect" => FixedObjective::MatchExpectation,
        "state-expect" => FixedObjective::StateExpectation,
        _ => anyhow::bail!("unknown fixed-work objective {mode}"),
    };
    serve(
        graph,
        table,
        |kwg, klv, view, rounds, plies, seed, candidates| {
            Ok(search_fixed_scored(
                kwg, klv, view, rounds, plies, seed, candidates, objective,
            ))
        },
    )
}

/// Candidate-only entry point. Load its frozen config once, then supply a
/// chooser. The parent process owns the reference player and the referee.
pub(crate) fn serve(
    graph: &str,
    table: &str,
    mut choose: impl FnMut(&Kwg, &Klv, &View, u64, usize, u64, Vec<Candidate>) -> Result<Choice>,
) -> Result<()> {
    crate::headroom::pin_worker()?;
    let lex = Kwg::from_bytes(&pinned(graph, KWG)?).map_err(anyhow::Error::msg)?;
    let klv = Klv::from_bytes(&pinned(table, KLV)?).map_err(anyhow::Error::msg)?;
    lex.word_map();
    let mut output = io::stdout().lock();
    writeln!(output, "fixed-actor-v1")?;
    output.flush()?;
    for line in io::stdin().lock().lines() {
        let req: Request = serde_json::from_str(&line?)?;
        let view = req.view()?;
        let candidates = req
            .rows
            .iter()
            .map(|row| Candidate {
                action: row.0,
                score: row.1,
                prior: row.2,
                samples: 0,
                mean: 0.,
            })
            .collect();
        let choice = choose(
            &lex,
            &klv,
            &view,
            req.worlds.into(),
            2,
            req.world_seed,
            candidates,
        )?;
        let i = req
            .rows
            .iter()
            .position(|row| (row.0, row.1) == (choice.action, choice.score))
            .context("search chose an unadmitted row")?;
        writeln!(output, "[{i},{}]", choice.rounds)?;
        output.flush()?;
    }
    Ok(())
}

struct Process {
    child: Child,
    input: ChildStdin,
    output: BufReader<ChildStdout>,
}

impl Process {
    fn start(exe: &str, graph: &str, table: &str, config: &str) -> Result<Self> {
        let mut child = Command::new(exe)
            .args(["fixed-actor", graph, table, config])
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .spawn()?;
        let mut process = Self {
            input: child.stdin.take().unwrap(),
            output: BufReader::new(child.stdout.take().unwrap()),
            child,
        };
        let mut ready = String::new();
        process.output.read_line(&mut ready)?;
        ensure!(
            ready.trim_end() == "fixed-actor-v1",
            "actor failed startup: {exe}"
        );
        Ok(process)
    }
}

impl Drop for Process {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

pub(super) struct Players {
    actors: [Process; 2],
    decision_ns: [u64; 2],
    rounds: [u64; 2],
    ordinary_turns: [u64; 2],
    ordinary_ns: [u64; 2],
    candidate_worlds: [u64; 2],
}

impl Players {
    pub(super) fn choose(
        &mut self,
        slot: usize,
        view: &View,
        worlds: u16,
        seed: u64,
        shortlist: Vec<Candidate>,
    ) -> Result<(Action, i32)> {
        let p = &mut self.actors[slot];
        serde_json::to_writer(&mut p.input, &Request::new(view, worlds, seed, &shortlist))?;
        p.input.write_all(b"\n")?;
        p.input.flush()?;
        let mut reply = String::new();
        p.output.read_line(&mut reply)?;
        let (index, completed): (usize, u64) = serde_json::from_str(&reply)?;
        ensure!(completed == u64::from(worlds), "incomplete ordinary search");
        let chosen = shortlist.get(index).context("invalid shortlist index")?;
        self.ordinary_turns[slot] += 1;
        self.candidate_worlds[slot] += shortlist.len() as u64 * completed;
        Ok((chosen.action, chosen.score))
    }

    pub(super) fn charge(&mut self, slot: usize, elapsed: Duration, worlds: u16) {
        let ns = elapsed.as_nanos() as u64;
        self.decision_ns[slot] += ns;
        if worlds > 0 {
            self.ordinary_ns[slot] += ns;
        }
        self.rounds[slot] += u64::from(worlds);
    }
}

pub(crate) fn run(args: &[String]) -> Result<()> {
    let [
        graph,
        table,
        net,
        out,
        first,
        count,
        candidate,
        proposal,
        baseline,
        control,
    ] = args
    else {
        anyhow::bail!(
            "fixed-judge KWG KLV NET OUT FIRST PAIRS CANDIDATE_EXE CONFIG BASELINE_EXE CONFIG"
        )
    };
    let mask = std::env::var("CRAB_ARENA_CPU_MASK").context("set the released lane mask")?;
    crate::headroom::pin_worker()?;
    let start = Instant::now();
    let first: u64 = first.parse()?;
    let count: u64 = count.parse()?;
    let end = first.checked_add(count).context("seed overflow")?;
    ensure!(count > 0, "empty seed range");
    let lex = Kwg::from_bytes(&pinned(graph, KWG)?).map_err(anyhow::Error::msg)?;
    lex.word_map();
    let klv = Klv::from_bytes(&pinned(table, KLV)?).map_err(anyhow::Error::msg)?;
    let bytes = pinned(net, Q50K)?;
    let load = || crab_inference::net2::Net::from_bytes(&bytes).map_err(anyhow::Error::msg);
    let models = Checkpoints {
        nets: [load()?, load()?],
        hashes: [Q50K.into(), Q50K.into()],
        rounds: 16,
        plies: 2,
        rng: PolicyRng::Observation,
        objective: FixedObjective::Spread,
    };
    let digest = |path: &str| -> Result<String> { Ok(hash(&fs::read(path)?)) };
    let executables = [digest(candidate)?, digest(baseline)?];
    let configs = [digest(proposal)?, digest(control)?];
    let identity = executables[0] == executables[1] && configs[0] == configs[1];
    let manifest = json!({
        "protocol":"fixed-judge-v1", "sampling":"public-fixed-v2", "first":first, "pairs":count,
        "judge_sha256":hash(&fs::read(std::env::current_exe()?)?), "cpu_mask":mask,
        "actor_sha256":executables, "config_sha256":configs,
        "kwg_sha256":KWG, "klv_sha256":KLV, "q50k_sha256":Q50K,
    });
    let out = Path::new(out);
    fs::create_dir(out).context("judge requires a fresh output directory")?;
    publish_json(&out.join("manifest.json"), &manifest)?;
    let pairs = out.join("pairs");
    fs::create_dir(&pairs)?;
    for seed in first..end {
        let pair_start = Instant::now();
        let mut scores = Vec::new();
        let mut cost_ns = [0; 2];
        let mut rounds = [0; 2];
        let mut ordinary_turns = [0; 2];
        let mut ordinary_ns = [0; 2];
        let mut candidate_worlds = [0; 2];
        for leg in 0..2 {
            // A new process per leg also clears candidate caches and private history.
            let mut players = Players {
                actors: [
                    Process::start(candidate, graph, table, proposal)?,
                    Process::start(baseline, graph, table, control)?,
                ],
                decision_ns: [0; 2],
                rounds: [0; 2],
                ordinary_turns: [0; 2],
                ordinary_ns: [0; 2],
                candidate_worlds: [0; 2],
            };
            let game = generate(
                &lex,
                &klv,
                seed,
                leg,
                Some(&models),
                true,
                None,
                Some(&mut players),
            )
            .with_context(|| format!("seed {seed} leg {leg}"))?;
            scores.push(game.final_scores);
            for i in 0..2 {
                cost_ns[i] += players.decision_ns[i];
                rounds[i] += players.rounds[i];
                ordinary_turns[i] += players.ordinary_turns[i];
                ordinary_ns[i] += players.ordinary_ns[i];
                candidate_worlds[i] += players.candidate_worlds[i];
            }
        }
        ensure!(
            !identity || scores[0] == scores[1],
            "identity diverged on seed {seed}"
        );
        publish_json(
            &pairs.join(format!("{seed}.json")),
            &json!({
                "protocol":"fixed-judge-v1", "seed":seed, "scores":scores, "decision_ns":cost_ns,
                "rounds":rounds, "ordinary_turns":ordinary_turns, "ordinary_ns":ordinary_ns,
                "offered_candidate_worlds":candidate_worlds, "wall_seconds":pair_start.elapsed().as_secs_f64(),
            }),
        )?;
    }
    ensure!(
        executables == [digest(candidate)?, digest(baseline)?]
            && configs == [digest(proposal)?, digest(control)?],
        "actor or configuration changed"
    );
    publish_json(
        &out.join("complete.json"),
        &json!({"wall_seconds":start.elapsed().as_secs_f64()}),
    )
}
