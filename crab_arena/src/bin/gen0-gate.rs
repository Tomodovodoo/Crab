//! Registered 360-deal comparison against stock clocked crab-deep-v2.
use anyhow::{Context, Result, ensure};
use crab_arena::{
    factual,
    gen0,
};
use serde::Deserialize;
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::{
    fs,
    io::Write,
    path::{Path, PathBuf},
    process::Command,
};

#[path = "shared/clocked_match.rs"]
mod clocked_match;

const PAIRS: usize = 360;
const PLAYERS: [&str; 2] = ["crab-deep-spatial-leaf", "crab-deep-v2"];

fn policy(seed: u64) -> u64 {
    let mut h = Sha256::new();
    h.update(b"gen0-gate1-common-policy-v1");
    h.update(seed.to_le_bytes());
    u64::from_le_bytes(h.finalize()[..8].try_into().unwrap())
}

fn publish(path: &Path, v: &Value) -> Result<()> {
    let mut f = tempfile::NamedTempFile::new_in(path.parent().context("output directory")?)?;
    f.write_all(&serde_json::to_vec_pretty(v)?)?;
    f.as_file().sync_all()?;
    f.persist(path)?;
    Ok(())
}

#[derive(Deserialize)]
struct Turn {
    actor: usize,
    bag_count: u8,
    budget_ms: Option<u64>,
    elapsed_ns: u64,
    row: Option<String>,
}
#[derive(Deserialize)]
struct Leg {
    seats: [usize; 2],
    score: [i32; 2],
    expired_actor: Option<usize>,
    turns: Vec<Turn>,
}
#[derive(Deserialize)]
struct Record {
    players: [String; 2],
    games: Vec<Leg>,
    seed: u64,
    policy_seed: Option<u64>,
    clock_ns: u64,
    cap_ms: Option<u64>,
    second_clock_ns: Option<u64>,
    kwg_sha256: String,
    builds_sha256: [String; 2],
    crab_exe_sha256: String,
    crab_clock_v1: Option<[bool; 2]>,
    crab_clock_v2: Option<[bool; 2]>,
    args: Vec<String>,
}

fn field<'a>(row: &'a str, name: &str) -> Option<&'a str> {
    row.split(|c: char| c.is_ascii_whitespace() || c == '[' || c == ']')
        .find_map(|s| s.strip_prefix(name))
}

struct Gate {
    clocked: bool,
    arena: PathBuf,
    kwg: PathBuf,
    klv: PathBuf,
    checkpoint: PathBuf,
    root: PathBuf,
    depth: u64,
    batch: u64,
    registration: Value,
    pairs: usize,
    first_seed: u64,
    clock_ms: u64,
    clock_price: Option<f64>,
}

#[derive(Default)]
struct UpperBagTurns {
    control_worlds: Vec<u64>,
    candidate_worlds: Vec<u64>,
    candidate_leaves: Vec<u64>,
}

impl UpperBagTurns {
    fn attach(&mut self, result: &mut Value) {
        for (prefix, values) in [
            ("worlds", &mut self.control_worlds),
            ("candidate_rounds", &mut self.candidate_worlds),
            ("candidate_committed_leaves", &mut self.candidate_leaves),
        ] {
            values.sort_unstable();
            for (name, pct) in [("p10", 10), ("median", 50), ("p90", 90)] {
                let index = values.len().saturating_sub(1) * pct / 100;
                result[format!("{prefix}_{name}")] = json!(values.get(index));
            }
        }
        result["native_upper_bag_turns"] = json!(self.control_worlds.len());
        result["candidate_upper_bag_turns"] = json!(self.candidate_worlds.len());
        result["turns_at_least_1024"] =
            json!(self.control_worlds.iter().filter(|&&n| n >= 1024).count());
    }
}

impl Gate {
    fn new(a: &[String]) -> Result<Self> {
        let kwg = fs::canonicalize(&a[1])?;
        let klv = fs::canonicalize(&a[2])?;
        let train = Path::new(&a[3]);
        let receipt = train.join("tier0.json");
        let t: Value = serde_json::from_slice(&fs::read(&receipt)?)?;
        let checkpoint = fs::canonicalize(train.join("gen0-ema.bin"))?;
        let arena = std::env::current_exe()?
            .with_file_name(format!("crab-arena{}", std::env::consts::EXE_SUFFIX));
        let k = factual::digest(&kwg)?;
        let l = factual::digest(&klv)?;
        let model = factual::digest(&checkpoint)?;
        ensure!(
            k == factual::GRAPH
                && t["kwg"] == k
                && t["klv"] == l
                && t["ema_sha256"] == model
                && t["schema"] == "gen0-tier0-v1"
                && t["qualified"] == true,
            "Tier 0 or checkpoint mismatch"
        );
        let sizing = &t["sizing"];
        let batch = sizing["selected_batch"].as_u64().context("batch")?;
        ensure!(matches!(batch, 128 | 256), "unregistered batch");
        let (depth, pairs, first_seed, clock_ms, clock_price) = if a.len() == 9 {
            let depth: u64 = a[5].parse()?;
            let pairs: usize = a[6].parse()?;
            let price: f64 = a[7].parse()?;
            let decision: Value = serde_json::from_slice(&fs::read(&a[8])?)?;
            ensure!(
                matches!(depth, 2 | 4)
                    && (240..=360).contains(&pairs)
                    && price.is_finite()
                    && price > 0.,
                "screen needs D2 or D4, 240..360 fixed pairs and positive clock price"
            );
            ensure!(
                t["spec"] == "w256;sq;c3,a,m,a,m,c3,a,m,a,g,m;leaf-v2-dual"
                    && t["train_exact_empty_rows"].as_u64().unwrap_or(0) > 0
                    && decision["archive_passed"] == true
                    && decision["ema_sha256"] == model,
                "screen requires a matching Stage 1.5C archive decision and trained empty rows"
            );
            (depth, pairs, gen0::screen_seed()?, 12_000, Some(price))
        } else {
            let depth = sizing["selected_depth"].as_u64().context("depth")?;
            ensure!(matches!(depth, 4 | 6), "unregistered candidate");
            (depth, PAIRS, gen0::match_seed()?, 60_000, None)
        };
        let root = std::path::absolute(&a[4])?;
        let mut registration = json!({"schema":"gen0-gate1-v1","players":PLAYERS,"pairs":PAIRS,"first_seed":gen0::match_seed()?,
            "last_seed":gen0::match_seed()?+PAIRS as u64-1,"policy_seed_scheme":"gen0-gate1-common-policy-v1",
            "candidate_empty_rollout_nodes":0,"bag0_1":"shared v2 and certified late handling",
            "games_per_deal":2,"parallel_games":1,"clock_ms":60000,"threads":12,"affinity":"0x555555",
            "control":"stock crab-deep-v2, timed separation and halving","kwg":k,"klv":l,"model":model,
            "arena":factual::digest(&arena)?,"harness":factual::digest(&std::env::current_exe()?)?,
            "tier0":factual::digest(&receipt)?,"spec":t["spec"],"depth":depth,"batch":batch,
            "pair48_kill_at_or_below":0.44,"pass_lower95_above":0.50,"fail_upper95_below":0.52,
            "interval":"one-sided Student bounds on independent deal averages",
            "fault_stop":"clock forfeit, fallback or replay fault"});
        if let Some(price) = clock_price {
            registration["schema"] = json!("leafv2-stage15-screen-v2");
            registration["clock_ms"] = json!(clock_ms);
            registration["first_seed"] = json!(first_seed);
            registration["pairs"] = json!(pairs);
            registration["last_seed"] = json!(first_seed + pairs as u64 - 1);
            registration["aivat_commit"] = json!("f4d521cf1baa64fe67a1c8a7569c80bacdd77f29");
            registration["adjusted_lower_multiplier"] = json!(1.66);
            registration["screen_pass_rule"] =
                json!("per-depth one-sided circular-adjusted lower bound above 0.5");
            registration["allocator"] = json!("top-two");
            registration["max_packet_deals"] = json!(batch);
            registration["score_empty"] = json!(true);
            registration["clock_price"] = json!(price);
            registration["archive_decision_sha256"] = json!(factual::digest(Path::new(&a[8]))?);
            registration["analysis"] =
                json!("fixed-horizon raw MP and frozen circular refill adjustment");
            for key in [
                "pair48_kill_at_or_below",
                "pass_lower95_above",
                "fail_upper95_below",
                "interval",
            ] {
                registration.as_object_mut().unwrap().remove(key);
            }
        }
        Ok(Self {
            clocked: false,
            arena,
            kwg,
            klv,
            checkpoint,
            root,
            depth,
            batch,
            registration,
            pairs,
            first_seed,
            clock_ms,
            clock_price,
        })
    }

    fn play_pair(&self, i: usize) -> Result<Record> {
        let seed = self.first_seed + i as u64;
        let path = self.root.join(format!("pair-{:03}.json", i + 1));
        if !path.exists() {
            ensure!(
                factual::digest(&self.checkpoint)? == self.registration["model"],
                "checkpoint changed"
            );
            let mut command = Command::new(&self.arena);
            if self.clocked {
                // Inherited experiment switches can silently change either player.
                for (key, _) in std::env::vars_os() {
                    if key.to_string_lossy().to_ascii_uppercase().starts_with("CRAB_") {
                        command.env_remove(key);
                    }
                }
                for (key, value) in self.registration["switches"].as_object().unwrap() {
                    if let Some(value) = value.as_str() {
                        command.env(key, value);
                    }
                }
                command.stdout(std::process::Stdio::null());
            } else if let Some(price) = self.clock_price {
                command
                    .env("CRAB_SPATIAL_LEAF_TOP_TWO", "1")
                    .env("CRAB_SPATIAL_LEAF_SCORE_EMPTY", "1")
                    .env("CRAB_SPATIAL_LEAF_CLOCK_PRICE", price.to_string());
            } else {
                // Gate 1 registers the native cutoff value at empty-bag leaves
                // (zero empty rollout nodes), so it opts out of network scoring
                // there for any checkpoint.
                command
                    .env_remove("CRAB_SPATIAL_LEAF_TOP_TWO")
                    .env("CRAB_SPATIAL_LEAF_SCORE_EMPTY", "0")
                    .env_remove("CRAB_SPATIAL_LEAF_CLOCK_PRICE");
            }
            let status = command
                .arg("run")
                .arg(&path)
                .arg(&self.kwg)
                .arg(seed.to_string())
                .arg(self.clock_ms.to_string())
                .arg(PLAYERS[0])
                .arg(&self.klv)
                .arg(PLAYERS[1])
                .arg(&self.klv)
                .arg(&self.root)
                .args(["strong", "12"])
                .env("CRAB_ARENA_POLICY_SEED", policy(seed).to_string())
                .env("CRAB_SPATIAL_LEAF_MODEL", &self.checkpoint)
                .env("CRAB_SPATIAL_LEAF_DEPTH", self.depth.to_string())
                .env("CRAB_SPATIAL_LEAF_BATCH", self.batch.to_string())
                .env_remove("CRAB_ARENA_CPU_MASK")
                .env_remove("CRAB_CLOCK_V1")
                .env_remove("CRAB_CLOCK_V2")
                .status()?;
            ensure!(status.success(), "arena failed at deal {seed}: {status}");
        }
        let m: Record = serde_json::from_slice(&fs::read(&path)?)?;
        ensure!(
            m.seed == seed
                && m.policy_seed == Some(policy(seed))
                && m.players == PLAYERS
                && m.clock_ns == self.clock_ms * 1_000_000
                && m.cap_ms.is_none()
                && m.second_clock_ns.is_none()
                && m.crab_clock_v1.is_none()
                && m.crab_clock_v2.is_none()
                && m.games.len() == 2
                && m.kwg_sha256 == self.registration["kwg"]
                && m.crab_exe_sha256 == self.registration["arena"]
                && m.builds_sha256
                    .iter()
                    .all(|s| self.registration["klv"] == s.as_str())
                && m.args.len() == 12
                && m.args[10..] == ["strong", "12"],
            "wrong pair settings"
        );
        let replay = Command::new(&self.arena)
            .arg("replay")
            .arg(&path)
            .arg(&self.kwg)
            .env_remove("CRAB_ARENA_CPU_MASK")
            .status()?;
        ensure!(replay.success(), "referee replay failed");
        Ok(m)
    }

    fn pair(&self, i: usize, turns: &mut UpperBagTurns) -> Result<f64> {
        let m = self.play_pair(i)?;
        let mut points = 0.;
        let mut leaf_turns = 0;
        for (leg, g) in m.games.iter().enumerate() {
            ensure!(
                g.seats == [leg, 1 - leg] && g.expired_actor.is_none(),
                "seat mismatch or clock forfeit"
            );
            points += f64::from((g.score[leg] - g.score[1 - leg]).signum() + 1) * 0.5;
            for t in &g.turns {
                let row = t.row.as_deref().context("missing played move")?;
                if t.bag_count >= 8 && t.actor == 0 {
                    ensure!(
                        field(row, "spatial-leaf-fallback=") == Some("0")
                            && field(row, "plies=").and_then(|v| v.parse::<u64>().ok())
                                == Some(self.depth),
                        "missing spatial trace, fallback or wrong depth"
                    );
                    if self.clock_price.is_some() {
                        ensure!(
                            field(row, "allocator=") == Some("top-two")
                                && field(row, "score-empty-leaves=") == Some("1")
                                && field(row, "packet=").and_then(|x| x.parse::<u64>().ok())
                                    == Some(self.batch),
                            "screen routing mismatch"
                        );
                    }
                    let rounds = field(row, "crab-rounds=")
                        .context("missing candidate world count")?
                        .parse()?;
                    let leaves = field(row, "committed-leaves=")
                        .context("missing candidate committed leaves")?
                        .parse()?;
                    turns.candidate_worlds.push(rounds);
                    turns.candidate_leaves.push(leaves);
                    leaf_turns += 1;
                } else if t.bag_count >= 8 {
                    // A nonterminal rack can always pass or exchange at this bag
                    // size. Stock D6 emits crab-rounds even if the race returns
                    // immediately. A missing count means the trace is incomplete.
                    let n = field(row, "crab-rounds=")
                        .context("missing native world count")?
                        .parse()?;
                    turns.control_worlds.push(n);
                }
            }
        }
        ensure!(
            leaf_turns > 0,
            "candidate never attempted spatial evaluation"
        );
        Ok(points / 2.)
    }

    fn run(&self) -> Result<()> {
        gen0::pin_workstation()?;
        let locked = fs::OpenOptions::new()
            .create(true)
            .truncate(false)
            .write(true)
            .open(self.root.join("run.lock"))?;
        locked
            .try_lock()
            .context("another Gate 1 run holds the match directory")?;
        let stored: Value =
            serde_json::from_slice(&fs::read(self.root.join("registration.json"))?)?;
        ensure!(
            stored == self.registration,
            "registration changed before resume"
        );
        let report = self.root.join("result.json");
        if report.exists() {
            let finished: Value = serde_json::from_slice(&fs::read(&report)?)?;
            println!("{finished}");
            return Ok(());
        }
        let mut points = vec![];
        let mut turns = UpperBagTurns::default();
        for i in 0..self.pairs {
            match self.pair(i, &mut turns) {
                Ok(p) => points.push(p),
                Err(e) => {
                    let mut result = json!({"verdict":"FAULT","pair":i+1,"completed_pairs":points.len(),
                                           "reason":format!("{e:#}")});
                    turns.attach(&mut result);
                    publish(&report, &result)?;
                    return Err(e);
                }
            }
            let n = points.len();
            let mean = points.iter().sum::<f64>() / n as f64;
            if self.clock_price.is_none() && n == 48 && mean <= 0.44 {
                let mut result = json!({"verdict":"CLEAR FAIL","reason":"pair-48 blowout","pairs":n,
                    "games_replayed":2*n,"terminal_mp":mean});
                turns.attach(&mut result);
                publish(&report, &result)?;
                return Ok(());
            }
        }
        if self.clock_price.is_some() {
            let hashes = (1..=self.pairs)
                .map(|i| factual::digest(&self.root.join(format!("pair-{i:03}.json"))))
                .collect::<Result<Vec<_>>>()?;
            let mut result = json!({"status":"awaiting_aivat","terminal_mp":points.iter().sum::<f64>() / self.pairs as f64,
                "pairs":self.pairs,"forfeits":0,"games_replayed":2*self.pairs,"pair_sha256":hashes,
                "registration_sha256":factual::digest(&self.root.join("registration.json"))?});
            turns.attach(&mut result);
            return publish(&report, &result);
        }
        let n = PAIRS as f64;
        let mean = points.iter().sum::<f64>() / n;
        let se = (points.iter().map(|p| (p - mean).powi(2)).sum::<f64>() / (n * (n - 1.))).sqrt();
        // Student t(.95, df=359), rounded to seven significant figures.
        let half = 1.649109 * se;
        let (lo, hi) = (mean - half, mean + half);
        let verdict = if lo > 0.5 {
            "PASS"
        } else if mean <= 0.5 || hi < 0.52 {
            "CLEAR FAIL"
        } else {
            "INCONCLUSIVE / SUB-THRESHOLD"
        };
        ensure!(
            !turns.control_worlds.is_empty(),
            "no upper-bag control turns"
        );
        let mut final_result = json!({"verdict":verdict,"pairs":PAIRS,"terminal_mp":mean,"lower95":lo,
            "upper95":hi,"games_replayed":2*PAIRS,"forfeits":0,"fallback_faults":0});
        turns.attach(&mut final_result);
        publish(&report, &final_result)?;
        println!("{final_result}");
        Ok(())
    }
}

fn main() -> Result<()> {
    let a: Vec<_> = std::env::args().skip(1).collect();
    if a.first().is_some_and(|s| s == "clocked") {
        return clocked_match::run(&a);
    }
    ensure!(
        (a.len() == 5 && matches!(a[0].as_str(), "register" | "run"))
            || (a.len() == 9 && matches!(a[0].as_str(), "screen-register" | "screen-run")),
        "gen0-gate register|run KWG KLV TRAIN_OUTPUT MATCH_DIRECTORY or screen-register|screen-run KWG KLV TRAIN_OUTPUT MATCH_DIRECTORY DEPTH PAIRS CLOCK_PRICE ARCHIVE_DECISION_JSON"
    );
    let gate = Gate::new(&a)?;
    match a[0].as_str() {
        "register" | "screen-register" => {
            fs::create_dir(&gate.root)?;
            publish(&gate.root.join("registration.json"), &gate.registration)
        }
        "run" | "screen-run" => gate.run(),
        _ => anyhow::bail!("expected register or run"),
    }
}
