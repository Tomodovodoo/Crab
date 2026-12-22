mod belief;
mod cli;
mod rack_recovery;
// Reads fixed-pair entry states, so it builds where fixed_pair does.
#[cfg(all(feature="spatial",feature="training-data"))]
mod late_posterior;
#[cfg(feature = "spatial")]
mod rack_recovery_net;
mod crab;
#[cfg(feature="searched-axial")]
mod midgame_square;
mod clock;
mod clock_replay;
#[cfg(feature = "training-data")]
mod trajectory;
#[cfg(feature = "trajectory")]
mod trajectory_finalists;
mod neural_search;
mod endgame_replay;
mod endgame_export;
mod late_replay;
mod opportunities;
mod admission_replay;
mod preranker_fit;
#[cfg(feature="spatial")]
mod policy_panel;
#[cfg(feature = "trajectory")]
mod afterfield_price;
#[cfg(feature = "spatial")]
mod rack_bank_cost;
#[cfg(feature = "spatial")]
mod rack_fit;
#[cfg(feature = "spatial")]
mod rack_placement;
#[cfg(feature = "spatial")]
mod rack_replay;
#[cfg(feature = "joint-data")]
mod archive_grade;
#[cfg(feature="integrated")]
mod placement_study;
#[cfg(feature = "joint-data")]
mod clock_grade;
#[cfg(feature = "searched-forks")]
mod searched_gap;
#[cfg(feature = "searched-forks")]
mod pass_bound;
#[cfg(feature = "searched-reply")]
mod searched_union;
#[cfg(feature = "searched-reply")]
mod searched_workstation;
mod challenge_replay;
mod depletion_fork;
mod certified_replay;
mod decision_survey;
mod decision_gap;
mod decision_fork;
mod move_audit;
mod midgame_duel;
mod midgame_prefix;
mod midgame_rack;
mod rack_information;
mod greedy_leaf_replay;
#[cfg(feature="spatial")]
mod spatial_leaf;
#[cfg(feature="spatial")]
mod search_speed;
#[cfg(feature = "stage2")]
mod pinned_seat;
#[cfg(all(feature="spatial",feature="training-data"))]
mod fixed_pair;
#[cfg(feature = "stage2")]
mod decision_ruler;
#[cfg(feature = "stage2")]
mod sibling_values;
mod gate;
mod headroom;
mod labels;
mod counterfactual;
mod search;
#[cfg(test)]
mod external_probe;
mod warm;
use anyhow::{Context, Result, anyhow, ensure};
use crab_core::{
    Rack, Seat,
    movegen::Kwg,
    referee::{Action, Board, Placed, Public, PublicMove, Referee, Tile},
};
use serde::{Deserialize, Serialize};
use std::{
    env, fs,
    io::Write,
    path::PathBuf,
    time::{Duration, Instant},
};

use crab_arena::arena_record::*;
/// Why a turn ended, measured against the grant the player searched to.
/// A search that polls its deadline returns a few ms past it, so anything
/// within 10 ms of the grant counts as running to it.
fn grant_stop(elapsed_ns: u64, grant_us: u64, late: bool) -> &'static str {
    if late {
        "expired"
    } else if elapsed_ns.saturating_add(10_000_000) < grant_us.saturating_mul(1000) {
        "early"
    } else {
        "grant"
    }
}

#[test]
fn grant_stop_classifies_against_the_effective_grant() {
    assert_eq!(grant_stop(4_000_000_000, 5_000_000, false), "early");
    assert_eq!(grant_stop(4_995_000_000, 5_000_000, false), "grant");
    assert_eq!(grant_stop(5_040_000_000, 5_000_000, false), "grant");
    assert_eq!(grant_stop(9_000_000_000, 5_000_000, true), "expired");
}

fn matched_search(players: &[String; 2]) -> bool {
    matches!((players[0].as_str(), players[1].as_str()),
        ("crab-deep-v2", "crab-deep-spatial-leaf" | "crab-deep-hybrid") | ("crab-deep-spatial-leaf" | "crab-deep-hybrid", "crab-deep-v2") | ("crab-q50k-expect", "crab-q50k-spread") | ("crab-q50k-spread", "crab-q50k-expect")
        | ("crab-deep","crab-deep-kept" | "crab-counterplay" | "crab-counterplay-uniform" | "crab-deep-boundary" | "crab-deep-seat-draws" | "crab-deep-nested" | "crab-deep-drain-proof" | "crab-deep-depletion" | "crab-deep-refills" | "crab-deep-finite" | "crab-deep-certified" | "crab-deep-v2" | "crab-deep-refill-search" | "crab-deep-pass-replies" | "crab-deep-last-draw" | "crab-deep-state" | "crab-deep-joint" | "crab-deep-spatial-leaf" | "crab-deep-hybrid" | "crab-deep-axial" | "crab-afterfield" | "crab-afterfield-nested" | "crab-afterfield-terminal" | "crab-afterfield-cutoff" | "crab-afterfield-counterplay" | "crab-trajectory" | "crab-reply-backup" | "crab-move-value" | "crab-distribution" | "crab-deep-admission" | "crab-searched-policy" | "crab-cached-response") | ("crab-deep-kept" | "crab-counterplay" | "crab-counterplay-uniform" | "crab-deep-boundary" | "crab-deep-seat-draws" | "crab-deep-nested" | "crab-deep-drain-proof" | "crab-deep-depletion" | "crab-deep-refills" | "crab-deep-finite" | "crab-deep-certified" | "crab-deep-v2" | "crab-deep-refill-search" | "crab-deep-pass-replies" | "crab-deep-last-draw" | "crab-deep-state" | "crab-deep-joint" | "crab-deep-spatial-leaf" | "crab-deep-hybrid" | "crab-deep-axial" | "crab-afterfield" | "crab-afterfield-nested" | "crab-afterfield-terminal" | "crab-afterfield-cutoff" | "crab-afterfield-counterplay" | "crab-trajectory" | "crab-reply-backup" | "crab-move-value" | "crab-distribution" | "crab-deep-admission" | "crab-searched-policy" | "crab-cached-response","crab-deep")
        | ("crab-searched-root","crab-q50k-four") | ("crab-q50k-four","crab-searched-root")
        | ("crab-rack-prior","crab-rack-native") | ("crab-rack-native","crab-rack-prior"))
}

/// The saved independent pair seed is unrelated to the physical deal seed.
fn turn_search_seed(players: &[String; 2], pair_seed: u64, ply: usize, actor: usize) -> u64 {
    let key = pair_seed ^ ((ply as u64) << 1);
    if matched_search(players) { key } else { key ^ actor as u64 }
}

#[test]
fn hybrid_and_champion_share_the_original_policy_stream_in_both_seats() {
    for pair in [["crab-deep-hybrid", "crab-deep-v2"], ["crab-deep-v2", "crab-deep-hybrid"]] {
        let names = pair.map(str::to_owned);
        let original = ["crab-deep-spatial-leaf".to_string(), "crab-deep-v2".to_string()];
        for actor in 0..=1 {
            assert_eq!(turn_search_seed(&names, 773, 17, actor), turn_search_seed(&original, 773, 17, actor));
        }
    }
}

fn new_policy_seed(players: &[String; 2]) -> Result<Option<u64>> {
    if players.iter().any(|p|p.starts_with("crab")) {
        match env::var("CRAB_ARENA_POLICY_SEED") {
            Ok(s)=>return Ok(Some(s.parse().context("CRAB_ARENA_POLICY_SEED requires a decimal u64")?)),
            Err(env::VarError::NotPresent)=>(),
            Err(e)=>return Err(e.into()),
        }
    }
    Ok(players.iter().any(|p| p.starts_with("crab")).then(rand::random))
}

// Inference engines need a played event. Rebuild the preceding public position
// from actor-visible tiles, then commit just the public move in the native shell.
fn inference_history(
    previous: &Turn,
    after: &Board,
    placed: &[Placed],
    own: &str,
    unseen: Rack,
    macondo: bool,
) -> Result<search::History> {
    let [board, _, scores, zeros]: [&str; 4] = previous
        .cgp
        .split_whitespace()
        .collect::<Vec<_>>()
        .try_into()
        .map_err(|_| anyhow!("invalid previous CGP"))?;
    let mut tiles: String = placed
        .iter()
        .map(|p| {
            if p.tile.blank {
                '?'
            } else {
                char::from(b'A' + p.tile.letter)
            }
        })
        .collect();
    // Macondo needs two full racks to get the physical bag size right. Its
    // rangefinder throws both racks back before enumerating possible leaves.
    if macondo {
        tiles.extend(rack(unseen).chars().take(7 - placed.len()));
    }
    let cgp = format!("{board} {tiles}/{own} {scores} {zeros}");
    // The arena row can omit old tiles at either end. Native commit expects
    // the full occupied span, with dots for every tile already on the board.
    let first = usize::from(placed[0].square);
    let horizontal = placed
        .iter()
        .all(|p| usize::from(p.square) / 15 == first / 15);
    let square_at = |i: usize| {
        if horizontal {
            first / 15 * 15 + i
        } else {
            i * 15 + first % 15
        }
    };
    let mut i = if horizontal { first % 15 } else { first / 15 };
    while i > 0 && after[square_at(i - 1)].is_some() {
        i -= 1;
    }
    let start = square_at(i);
    let row = start / 15 + 1;
    let col = char::from(b'A' + (start % 15) as u8);
    let mut play = if horizontal {
        format!("{row}{col} ")
    } else {
        format!("{col}{row} ")
    };
    while i < 15 {
        let square = square_at(i);
        let Some(tile) = after[square] else { break };
        play.push(if placed.iter().any(|p| usize::from(p.square) == square) {
            char::from((if tile.blank { b'a' } else { b'A' }) + tile.letter)
        } else {
            '.'
        });
        i += 1;
    }
    Ok(search::History {
        cgp,
        play,
        rack: own.into(),
    })
}

fn external_mode(profile: &str, engine: &str, bag: usize, ms: u64) -> &'static str {
    match bag {
        8.. if engine == "macondo-ml" => "ml",
        0 => "strongend",
        1 if matches!(engine, "macondo" | "macondo-ml") && ms >= 1000 => {
            if matches!(profile, "strong-peg-guard" | "strong-hybrid") {
                "elitepeg"
            } else {
                "peg"
            }
        }
        3..=4 if engine == "magpie" && profile == "strong-peg-guard" => "guardpeg",
        3..=4 if engine == "magpie" && profile == "strong-hybrid" => "late",
        1..=4 if engine == "magpie" && profile != "strong-simlate" => "peg",
        1..=7 => "late",
        _ => "mid",
    }
}

fn strong_threads(spec: &str) -> Result<[usize; 2]> {
    let (first, second) = spec.split_once('/').unwrap_or((spec, spec));
    let counts = [first.parse()?, second.parse()?];
    ensure!(
        counts.iter().all(|n| (1..=12).contains(n)),
        "strong search threads must be in 1..=12 for each player"
    );
    Ok(counts)
}

enum Player {
    External { shell: search::Search, ml: Option<search::Search>, _work: tempfile::TempDir },
    Crab(crab::Crab),
}

impl Player {
    fn process(&self, mode: &str) -> Option<&std::process::Child> {
        match self {
            Self::Crab(_) => None,
            Self::External { ml: Some(ml), .. } if mode == "ml" => Some(ml.process()),
            Self::External { shell, .. } => Some(shell.process()),
        }
    }
}

use crab_arena::process_time::cpu_ns;
struct Engines {
    exe: [PathBuf; 2],
    data: PathBuf,
    dir: tempfile::TempDir,
}
fn game(
    m: &Match,
    leg: usize,
    lexicon: &Kwg,
    engines: Option<&Engines>,
    saved: Option<&Game>,
) -> Result<Game> {
    game_with_observer(m, leg, lexicon, engines, saved, |_, _, _| Ok(()))
}

fn game_with_observer(
    m: &Match,
    leg: usize,
    lexicon: &Kwg,
    engines: Option<&Engines>,
    saved: Option<&Game>,
    observe: impl FnMut(&crab_core::Observation<'_, Public, Vec<crab_core::referee::Draw>>, &Action, i32) -> Result<()>,
) -> Result<Game> {
    game_from_prefix(m, leg, lexicon, engines, saved, &[], observe)
}

fn game_from_prefix(
    m: &Match,
    leg: usize,
    lexicon: &Kwg,
    engines: Option<&Engines>,
    saved: Option<&Game>,
    prefix: &[Turn],
    observe: impl FnMut(&crab_core::Observation<'_, Public, Vec<crab_core::referee::Draw>>, &Action, i32) -> Result<()>,
) -> Result<Game> {
    game_forked(m, leg, lexicon, engines, saved, prefix, None, observe)
}

/// A fork after the prefix: the hidden tiles are redealt from the mover's
/// information with `world`, and `forced` (a row) replaces the mover's first
/// live choice, charged `forced_ns` of its clock.
struct Fork {
    world: u64,
    forced: Option<String>,
    forced_ns: u64,
    /// Replace the mover's remaining clock at the fork (lower it only).
    mover_clock_ns: Option<u64>,
}

#[allow(clippy::too_many_arguments)]
/// The D6 family, built by name; None for any other player.
/// Whether a neural player without a CUDA device may run as crab-deep-v2.
/// Off for every match and benchmark unless `--allow-cpu-fallback` is given;
/// the interactive command line and analysis modes turn it on.
pub(crate) static ALLOW_CPU_FALLBACK: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
/// Lets a match run `--rack-model racknet` on the built-in V1 model when the
/// V2 weights do not resolve. `--allow-cpu-fallback` allows it too.
pub(crate) static ALLOW_RACKNET_V1: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Why the neural players cannot run here, or Ok when a usable CUDA device
/// is present. Probes the driver only: no weights, no network.
pub(crate) fn neural_device() -> std::result::Result<(), String> {
    if crab::gpu_failed() {
        Err("the GPU failed earlier in this session".into())
    } else if cfg!(feature = "spatial") {
        crab_inference::device_check::neural_device()
    } else {
        Err("this build has no CUDA support".into())
    }
}

fn deep_variant(name: &str, klv: &std::path::Path, threads: usize) -> Result<Option<crab::Crab>> {
    deep_variant_with(name, klv, threads, None)
}

/// Player 2's hybrid checkpoint in a match, when it differs from player 1's.
/// The switch follows the player id across seats, as numbered switches do.
const PLAYER2_MODEL: &str = "CRAB_SPATIAL_LEAF_MODEL_PLAYER2";

/// The checkpoint `actor` (a player id) loads in place of CRAB_SPATIAL_LEAF_MODEL, if any.
fn seat_model(actor: usize, name: &str) -> Result<Option<std::path::PathBuf>> {
    seat_model_from(env::var_os(PLAYER2_MODEL), actor, name)
}

fn seat_model_from(switch: Option<std::ffi::OsString>, actor: usize, name: &str) -> Result<Option<std::path::PathBuf>> {
    let Some(path) = switch else { return Ok(None) };
    if actor != 1 {
        return Ok(None);
    }
    ensure!(name == "crab-deep-hybrid", "{PLAYER2_MODEL} applies to crab-deep-hybrid only, not {name}");
    Ok(Some(path.into()))
}

fn deep_variant_with(name: &str, klv: &std::path::Path, threads: usize, model: Option<&std::path::Path>) -> Result<Option<crab::Crab>> {
    deep_variant_allowing(name, klv, threads, model, ALLOW_CPU_FALLBACK.load(std::sync::atomic::Ordering::Relaxed))
}

/// `deep_variant_with`, with the CPU fallback allowed or not by `fallback`
/// (`ALLOW_CPU_FALLBACK` there).
fn deep_variant_allowing(name: &str, klv: &std::path::Path, threads: usize, model: Option<&std::path::Path>, fallback: bool) -> Result<Option<crab::Crab>> {
    if !matches!(name, "crab-deep" | "crab-deep-kept" | "crab-counterplay" | "crab-counterplay-uniform" | "crab-deep-boundary" | "crab-deep-seat-draws" | "crab-deep-nested" | "crab-deep-drain-proof" | "crab-deep-depletion" | "crab-deep-refills" | "crab-deep-last-draw" | "crab-deep-finite" | "crab-deep-certified" | "crab-deep-pass-replies" | "crab-deep-v2" | "crab-deep-refill-search" | "crab-deep-spatial-leaf" | "crab-deep-hybrid") {
        return Ok(None);
    }
    // The neural players' device and weights are checked before anything is
    // built. Without a usable CUDA device they run as crab-deep-v2, which
    // they already are apart from the network, where the caller allows it.
    // Missing weights, or a missing device otherwise, are exit 4; any other
    // load fault stays an error, so a measurement never changes player silently.
    let neural = if matches!(name, "crab-deep-spatial-leaf" | "crab-deep-hybrid") {
        match neural_device() {
            Ok(()) => {
                let named = model.map(std::path::Path::to_path_buf).or_else(|| env::var_os("CRAB_SPATIAL_LEAF_MODEL").filter(|v| !v.is_empty()).map(Into::into));
                let Some(path) = named else {
                    return Err(crab_arena::weights::Unavailable(format!("{name} needs CRAB_SPATIAL_LEAF_MODEL, the weights file to load")).into());
                };
                crab_arena::weights::require_file(&path, "the weights file (CRAB_SPATIAL_LEAF_MODEL)")?;
                Some(true)
            }
            Err(why) if fallback => {
                eprintln!("crab: {name} needs a CUDA GPU, but {why}; playing crab-deep-v2 on the CPU instead");
                Some(false)
            }
            Err(why) => {
                return Err(crab_arena::weights::Unavailable(format!("{name} needs a CUDA GPU, but {why}. Pass --allow-cpu-fallback to play crab-deep-v2 instead")).into())
            }
        }
    } else {
        None
    };
    let mut cpu = crab::Crab::deep(klv, threads)?;
    cpu.refill_search = name == "crab-deep-refill-search";
    match neural {
        Some(true) => cpu.enable_spatial_leaf(name == "crab-deep-hybrid", model)?,
        Some(false) => cpu.cpu_fallback = true,
        None => {}
    }
    if matches!(name, "crab-deep-v2" | "crab-deep-refill-search" | "crab-deep-spatial-leaf" | "crab-deep-hybrid") {
        // About 80 MB, kept for the session. Writing it once here maps its
        // pages before the first turn, off the clock.
        let table = crab_core::player::endgame::v2::Table::new(1 << 20);
        table.clear();
        cpu.v2_primary = Some((table, Default::default()));
    }
    cpu.guard_last_draw = matches!(name, "crab-deep-last-draw" | "crab-deep-finite");
    // crab-deep-v2 keeps the certified path at bag one.
    cpu.certified_late = matches!(name, "crab-deep-certified" | "crab-deep-v2" | "crab-deep-refill-search" | "crab-deep-spatial-leaf" | "crab-deep-hybrid");
    if name == "crab-deep-pass-replies" { cpu.pass_replies = 8; }
    if name == "crab-deep-kept" { cpu.enable_kept()?; }
    cpu.cached_refills = name == "crab-deep-refills";
    cpu.seat_draws = name == "crab-deep-seat-draws";
    cpu.midgame_nested = name == "crab-deep-nested";
    cpu.boundary = name == "crab-deep-boundary";
    if matches!(name, "crab-counterplay" | "crab-counterplay-uniform") {
        cpu.counterplay = Some(midgame_prefix::Counterplay::new(name == "crab-counterplay"));
    }
    cpu.depletion_tree = name == "crab-deep-depletion";
    cpu.drain_proof = name == "crab-deep-drain-proof";
    cpu.finite_two = name == "crab-deep-finite";
    Ok(Some(cpu))
}

// Numbered switches refer to the player id, which follows the player across seats.
fn strict_guard(actor: usize, cpu: &mut crab::Crab) -> Result<()> {
    cpu.strict_bag_one = match env::var("CRAB_BAG_ONE_STRICT").as_deref() {
        Err(env::VarError::NotPresent) | Ok("0") => false,
        Ok("1") => actor == 0,
        Ok("2") => actor == 1,
        Ok("both") => true,
        _ => anyhow::bail!("CRAB_BAG_ONE_STRICT expects 0, player 1, player 2 or both"),
    };
    ensure!(!cpu.strict_bag_one || cpu.v2_primary.is_some(), "strict bag-one requires a v2 player");
    Ok(())
}

/// `deepen-probe LIST.json OUT.jsonl`: replay recorded spatial-leaf turns.
/// Each job has pair, leg, ply and a mode. `deepen` (bags 15+, the default)
/// runs `Actor::deepen_probe` with first_ms and deep_cap. `extend` (bags 8+)
/// runs `Actor::extend_probe` at first_ms and ext_ms. `late` (bags 2-7)
/// replays the shared native late policy through `crab-deep-v2`, which uses
/// no card, at first_ms and ext_ms. One JSON line per turn is appended to OUT, and
/// turns already in OUT are skipped.
#[cfg(feature="spatial")]
fn deepen_probe(args: &[String]) -> Result<()> {
    let [list, out] = args else { anyhow::bail!("deepen-probe LIST.json OUT.jsonl") };
    #[derive(Deserialize)]
    struct Job { pair: String, leg: usize, ply: usize, first_ms: u64, #[serde(default)] deep_cap: u64,
        #[serde(default)] mode: Option<String>, #[serde(default)] ext_ms: u64 }
    let jobs: Vec<Job> = serde_json::from_slice(&fs::read(list)?)?;
    let done: std::collections::HashSet<(String, usize, usize)> = fs::read_to_string(out).unwrap_or_default().lines()
        .filter_map(|l| serde_json::from_str::<serde_json::Value>(l).ok())
        .map(|v| (v["pair"].as_str().unwrap_or("").to_owned(), v["leg"].as_u64().unwrap_or(0) as usize, v["ply"].as_u64().unwrap_or(0) as usize))
        .collect();
    let mut sink = fs::OpenOptions::new().create(true).append(true).open(out)?;
    let mut player: Option<crab::Crab> = None;
    let mut native: Option<crab::Crab> = None;
    let mut kwg_cache: Option<(String, Kwg)> = None;
    let stop = env::var_os("CRAB_SCORER_STOP_FILE").map(std::path::PathBuf::from);
    for job in jobs {
        if stop.as_ref().is_some_and(|p| p.exists()) { break; }
        if done.contains(&(job.pair.clone(), job.leg, job.ply)) { continue; }
        let m: Match = serde_json::from_slice(&fs::read(&job.pair)?)?;
        let game = m.games.get(job.leg).context("leg absent from pair")?;
        let turn = game.turns.get(job.ply).context("ply absent from game")?;
        let actor = turn.actor;
        let mode = job.mode.as_deref().unwrap_or("deepen");
        let floor = match mode { "deepen" => 15, "extend" => 8, "late" => 2, _ => anyhow::bail!("unknown probe mode {mode}") };
        ensure!(m.players[actor] == "crab-deep-spatial-leaf" && turn.bag_count >= floor && (mode != "late" || turn.bag_count < 8),
            "expected a challenger turn in the {mode} band");
        if kwg_cache.as_ref().is_none_or(|(path, _)| path != &m.args[2]) {
            let bytes = fs::read(&m.args[2])?;
            ensure!(hash(&bytes) == m.kwg_sha256, "recorded KWG mismatch");
            let k = Kwg::from_bytes(&bytes).map_err(anyhow::Error::msg)?;
            k.word_map();
            kwg_cache = Some((m.args[2].clone(), k));
        }
        let kwg = &kwg_cache.as_ref().unwrap().1;
        let klv = std::path::PathBuf::from(&m.args[if actor == 0 { 6 } else { 8 }]);
        let threads = strong_threads(&m.args[11])?[actor];
        if mode == "late" {
            if native.is_none() { native = Some(deep_variant("crab-deep-v2", &klv, threads)?.context("native player")?); }
        } else if player.is_none() {
            player = Some(deep_variant("crab-deep-spatial-leaf", &klv, threads)?.context("spatial player")?);
        }
        let mut state = Referee::new(m.seed);
        for t in &game.turns[..job.ply] {
            let board = &state.observation(Seat::First).public.board;
            let row = t.row.as_deref().context("missing played move")?;
            let (mv, score) = action(row, board, false)?;
            ensure!(state.play(mv, |w| kwg.contains_word(w)) == Ok(score), "recorded move diverged");
        }
        let seat = if job.ply % 2 == 0 { Seat::First } else { Seat::Second };
        let obs = state.observation(seat);
        ensure!(obs.bag_size == turn.bag_count && cgp(obs.public, &rack(obs.own.rack)) == turn.cgp, "recorded position diverged");
        let seed = turn_search_seed(&m.players, m.policy_seed.context("missing policy seed")?, job.ply, actor);
        let strip = |r: &str| r.split(" [").next().unwrap_or("").split_whitespace().take(2).collect::<Vec<_>>().join(" ");
        let (first, deep, margin, r1, r2) = match mode {
            "deepen" => player.as_ref().unwrap().spatial_deepen_probe(kwg, &obs, seed, job.first_ms, job.deep_cap)?,
            "extend" => player.as_ref().unwrap().spatial_extend_probe(kwg, &obs, seed, job.first_ms, job.ext_ms)?,
            _ => {
                let cpu = native.as_ref().unwrap();
                let a = cpu.choose(kwg, &obs, "mc", Instant::now() + Duration::from_millis(job.first_ms), seed);
                let b = cpu.choose(kwg, &obs, "mc", Instant::now() + Duration::from_millis(job.ext_ms), seed);
                (a, b, f64::NAN, 0, 0)
            }
        };
        let recorded = turn.row.as_deref().map(strip);
        writeln!(sink, "{}", serde_json::json!({"pair":job.pair,"leg":job.leg,"ply":job.ply,"bag":turn.bag_count,
            "mode":mode,"first_ms":job.first_ms,"deep_cap":job.deep_cap,"ext_ms":job.ext_ms,"recorded":recorded,"first":strip(&first),"deep":strip(&deep),
            "first_matches_recorded": recorded.as_deref() == Some(strip(&first).as_str()),
            "switched": strip(&first) != strip(&deep),"margin_mp":margin,"first_rounds":r1,"deep_rounds":r2,
            "rows": if mode == "late" { serde_json::json!([first, deep]) } else { serde_json::Value::Null }}))?;
        sink.flush()?;
    }
    Ok(())
}

/// `player-turn PAIR LEG PLY NAME [--budget-ms MS]`: one recorded turn of the archived D6 seat,
/// replayed through the named D6-family player (`crab-default` resolves as in
/// `run`) with the archived mode, threads, search seed and budget. Prints the
/// archived row, the new row and the trace.
/// `bench [--data DIR | --kwg FILE --klv FILE] [--threads N] [--scale N]`:
/// fixed work on embedded NWL23 positions. The signature is the parity
/// check between builds; the rates are the speed.
fn bench(args: &[String]) -> Result<()> {
    let (mut data, mut kwg, mut klv, mut threads, mut scale) = (None, None, None, 6usize, 1usize);
    let mut it = args.iter();
    while let Some(flag) = it.next() {
        let value = it.next().with_context(|| format!("{flag} needs a value"))?;
        match flag.as_str() {
            "--data" => data = Some(std::path::PathBuf::from(value)),
            "--kwg" => kwg = Some(std::path::PathBuf::from(value)),
            "--klv" => klv = Some(std::path::PathBuf::from(value)),
            "--threads" => threads = value.parse()?,
            "--scale" => scale = value.parse()?,
            _ => anyhow::bail!("bench [--data DIR | --kwg FILE --klv FILE] [--threads N] [--scale N]"),
        }
    }
    ensure!(threads >= 1 && scale >= 1, "threads and scale must be positive");
    let data = data.or_else(|| env::var_os("CRAB_DATA").map(Into::into));
    let kwg = kwg.or_else(|| data.as_ref().map(|d| d.join("lexica/gaddag/NWL23.kwg"))).context("give --data or --kwg")?;
    let klv = klv.or_else(|| data.as_ref().and_then(|d| [d.join("lexica/NWL23.klv2"), d.join("lexica/gaddag/NWL23.klv2")]
        .into_iter().find(|p| p.exists()))).context("give --data or --klv")?;
    let lex = Kwg::from_bytes(&fs::read(&kwg)?).map_err(anyhow::Error::msg)?;
    lex.word_map();
    let leaves = crab_core::klv::Klv::from_bytes(&fs::read(&klv)?).map_err(anyhow::Error::msg)?;
    println!("{:<14} {:>9} {:>12} {:>10} {:>14} {:>16}", "workload", "positions", "work", "seconds", "work/s", "signature");
    let all = crab_core::player::cutoff::greedy::bench::run(&lex, &leaves, threads, scale, |w| {
        let s = w.elapsed.as_secs_f64();
        println!("{:<14} {:>9} {:>12} {:>10.3} {:>14.0} {:>16x}  {}", w.name, w.positions, w.work, s, w.work as f64 / s, w.signature, w.unit);
    });
    let total: f64 = all.iter().map(|w| w.elapsed.as_secs_f64()).sum();
    println!("total {total:.3} s, {threads} threads, scale {scale}, signature {:016x}", crab_core::player::cutoff::greedy::bench::signature(&all));
    Ok(())
}

fn player_turn(args: &[String]) -> Result<()> {
    let [pair, leg, ply, name, extra @ ..] = args else {
        anyhow::bail!("player-turn PAIR LEG PLY NAME [--budget-ms MS]")
    };
    let m: Match = serde_json::from_slice(&fs::read(pair)?)?;
    let (leg, ply): (usize, usize) = (leg.parse()?, ply.parse()?);
    let game = m.games.get(leg).context("leg absent from pair")?;
    let turn = game.turns.get(ply).context("ply absent from game")?;
    let actor = turn.actor;
    ensure!(matches!(m.players[actor].as_str(), "crab-deep" | "crab-deep-v2")
        || turn.bag_count == 1 && matches!(m.players[actor].as_str(), "crab-deep-spatial-leaf" | "crab-deep-hybrid"),
        "expected the archived D6 seat or shared certified bag-one turn");
    let name = resolve_player(name);
    let kwg = fs::read(&m.args[2])?;
    ensure!(hash(&kwg) == m.kwg_sha256, "recorded KWG mismatch");
    let kwg = Kwg::from_bytes(&kwg).map_err(anyhow::Error::msg)?;
    kwg.word_map();
    let klv = std::path::PathBuf::from(&m.args[if actor == 0 { 6 } else { 8 }]);
    let threads = if strong_mode(&m.args[10]) { strong_threads(&m.args[11])?[actor] } else { 1 };
    let mut cpu = deep_variant(&name, &klv, threads)?.context("not a D6-family player")?;
    let mut racknet = None;
    if matches!(name.as_str(), "crab-deep" | "crab-deep-v2" | "crab-deep-hybrid") {
        cpu.rack_belief = m.rack_belief.unwrap_or_default()[actor];
        if cpu.rack_belief.uses_racknet() {
            racknet = Some(bind_recorded(&m, &hash(&fs::read(&klv)?), actor)?);
        }
    }
    strict_guard(actor, &mut cpu)?;
    let mut players = m.players.clone();
    players[actor] = name.clone();
    let mut state = Referee::new(m.seed);
    for t in &game.turns[..ply] {
        let board = &state.observation(Seat::First).public.board;
        let row = t.row.as_deref().context("missing played move")?;
        let (mv, score) = action(row, board, false)?;
        ensure!(state.play(mv, |w| kwg.contains_word(w)) == Ok(score), "recorded move diverged");
    }
    let seat = if ply % 2 == 0 { Seat::First } else { Seat::Second };
    let obs = state.observation(seat);
    ensure!(obs.bag_size == turn.bag_count && cgp(obs.public, &rack(obs.own.rack)) == turn.cgp, "recorded position diverged");
    // As the game loop sets it for a Crab seat.
    let mode = match m.args[10].as_str() {
        profile if profile == "phase" || strong_mode(profile) => if turn.bag_count == 0 { "end" } else { "mc" },
        "full" => "legacy",
        _ => "static",
    };
    let budget = match extra {
        [] => turn.budget_ms.context("replay requires a searched turn")?,
        [flag, ms] if flag == "--budget-ms" => ms.parse()?,
        _ => anyhow::bail!("expected --budget-ms MS"),
    };
    ensure!(budget > 0, "positive grant required");
    let seed = turn_search_seed(&players, m.policy_seed.context("missing policy seed")?, ply, actor);
    let mut cleanup = Default::default();
    let tick = Instant::now();
    let row = cpu.choose_with_clock(&kwg, &obs, mode, tick + Duration::from_millis(budget), seed, None, &mut cleanup);
    let elapsed_ms = tick.elapsed().as_secs_f64() * 1e3;
    drop(cleanup);
    let (selected, points) = action(&row, &obs.public.board, false)?;
    ensure!(state.play(selected, |w| kwg.contains_word(w)) == Ok(points), "player returned an illegal move or wrong score");
    let strip = |r: &str| r.split(" [").next().unwrap_or("").to_string();
    let archived = turn.row.as_deref().map(strip);
    println!("{}", serde_json::json!({
        "pair": pair, "leg": leg, "ply": ply, "bag": turn.bag_count, "player": name, "budget_ms": budget,
        "elapsed_ms": elapsed_ms, "archived": archived, "row": strip(&row), "racknet": racknet,
        "matches_archive": archived.as_deref() == Some(strip(&row).as_str()), "trace": row,
    }));
    Ok(())
}

fn game_forked(
    m: &Match,
    leg: usize,
    lexicon: &Kwg,
    engines: Option<&Engines>,
    saved: Option<&Game>,
    prefix: &[Turn],
    fork: Option<&Fork>,
    mut observe: impl FnMut(&crab_core::Observation<'_, Public, Vec<crab_core::referee::Draw>>, &Action, i32) -> Result<()>,
) -> Result<Game> {
    let mut sessions = Vec::new();
    let mut actual: [Option<crab_arena::arena_record::Actual>; 2] = [None, None];
    if let Some(e) = engines {
        for (actor, name) in m.players.iter().enumerate() {
            let threads = if strong_mode(&m.args[10]) { strong_threads(&m.args[11])?[actor] } else { 1 };
            // Crab runs in process; its executable argument is the KLV2 file.
            if matches!(name.as_str(), "crab" | "crab-belief") {
                sessions.push(Player::Crab(crab::Crab::start(&e.exe[actor], name == "crab-belief")?.configure(threads, false)?));
                continue;
            }
            if let Some(mut cpu) = deep_variant_with(name, &e.exe[actor], threads, seat_model(actor, name)?.as_deref())? {
                cpu.rack_belief = m.rack_belief.unwrap_or_default()[actor];
                // Forks and resumed records bind as a new match does, to the
                // RackNet the record ran, and name it in the game they write.
                let racknet = cpu.rack_belief.uses_racknet()
                    .then(|| bind_recorded(m, &m.builds_sha256[actor], actor)).transpose()?;
                strict_guard(actor, &mut cpu)?;
                actual[actor] = Some(crab_arena::arena_record::Actual { racknet, ..cpu.actual(name) });
                sessions.push(Player::Crab(cpu));
                continue;
            }
            if name == "crab-deep-joint" {
                sessions.push(Player::Crab(crab::Crab::deep_joint(&e.data.join("lexica/NWL23.klv2"), &e.exe[actor], threads)?));
                continue;
            }
            if name == "crab-deep-state" {
                let actor = crab::Crab::deep_state(&e.data.join("lexica/NWL23.klv2"), &e.exe[actor], threads)?;
                sessions.push(Player::Crab(actor));
                continue;
            }
            if name == "crab-reply-backup" {
                sessions.push(Player::Crab(crab::Crab::reply_backup(&e.data.join("lexica/NWL23.klv2"), &e.exe[actor], threads)?));
                continue;
            }
            if name == "crab-move-value" {
                sessions.push(Player::Crab(crab::Crab::move_value(&e.data.join("lexica/NWL23.klv2"), &e.exe[actor], threads)?));
                continue;
            }
            if name == "crab-distribution" {
                sessions.push(Player::Crab(crab::Crab::distribution(&e.data.join("lexica/NWL23.klv2"), &e.exe[actor], threads)?));
                continue;
            }
            if matches!(name.as_str(), "crab-searched-policy" | "crab-cached-response") {
                sessions.push(Player::Crab(crab::Crab::searched_policy(&e.data.join("lexica/NWL23.klv2"), &e.exe[actor], threads, name == "crab-cached-response")?));
                continue;
            }
            if name == "crab-deep-admission" {
                sessions.push(Player::Crab(crab::Crab::deep_admission(&e.data.join("lexica/NWL23.klv2"), &e.exe[actor], threads)?));
                continue;
            }
            if name == "crab-trajectory" {
                let actor = crab::Crab::trajectory(&e.data.join("lexica/NWL23.klv2"), &e.exe[actor], threads)?;
                sessions.push(Player::Crab(actor));
                continue;
            }
            if matches!(name.as_str(), "crab-afterfield" | "crab-afterfield-nested" | "crab-afterfield-terminal" | "crab-afterfield-cutoff" | "crab-afterfield-counterplay") {
                sessions.push(Player::Crab(crab::Crab::afterfield(&e.data.join("lexica/NWL23.klv2"), &e.exe[actor], threads, name.as_str())?));
                continue;
            }
            if name == "crab-deep-axial" {
                let actor = crab::Crab::deep_axial(&e.data.join("lexica/NWL23.klv2"), &e.exe[actor], threads)?;
                sessions.push(Player::Crab(actor));
                continue;
            }
            if name == "crab-integrated" {
                let player = crab::Crab::integrated(&e.data.join("lexica/NWL23.klv2"), &e.exe[actor])?;
                sessions.push(Player::Crab(player.configure(threads, false)?));
                continue;
            }
            if name == "crab-searched-root" {
                let player=crab::Crab::searched_root(&e.data.join("lexica/NWL23.klv2"), &e.exe[actor])?;
                sessions.push(Player::Crab(player.configure(threads,false)?));
                continue;
            }
            if matches!(name.as_str(),"crab-rack-prior"|"crab-rack-native") {
                #[cfg(feature="spatial")]
                {
                    let actor=crab::Crab::rack_prior(&e.data.join("lexica/NWL23.klv2"), &e.exe[actor], name=="crab-rack-native",threads)?;
                    sessions.push(Player::Crab(actor));
                    continue;
                }
                #[cfg(not(feature="spatial"))]
                anyhow::bail!("rack-prior comparison requires the spatial feature");
            }
            if matches!(name.as_str(), "crab-q50k-spread" | "crab-q50k-expect" | "crab-q50k-state" | "crab-q50k-peg" | "crab-q50k-four") {
                let actor = crab::Crab::cpu_q50k(&e.data.join("lexica/NWL23.klv2"), &e.exe[actor], name)?;
                sessions.push(Player::Crab(actor.configure(threads, false)?));
                continue;
            }
            if matches!(name.as_str(), "crab-gpu" | "crab-gpu-wdl" | "crab-gpu-match" | "crab-gpu-reply" | "crab-gpu-reply-expect") {
                let leaves = e.data.join("lexica/NWL23.klv2");
                let player = if matches!(name.as_str(), "crab-gpu-reply" | "crab-gpu-reply-expect") {
                    crab::Crab::from_reply_pair(&leaves, &e.exe[actor], name == "crab-gpu-reply-expect")?
                } else {
                    crab::Crab::from_checkpoint(&leaves, &e.exe[actor])?
                }.configure(threads, name == "crab-gpu-wdl")?;
                sessions.push(Player::Crab(if name == "crab-gpu-match" { player.rank_by_match()? } else { player }));
                continue;
            }
            let work = tempfile::tempdir_in(e.dir.path())?;
            let (shell, ml) = if name == "macondo-ml" {
                let (shell, ml) = search::Search::start_ml(&e.exe[actor], &e.data, work.path(), threads)?;
                (shell, Some(ml))
            } else {
                (e.exe[actor].clone(), None)
            };
            sessions.push(Player::External {
                shell: search::Search::start(name, &shell, &e.data, work.path(), threads, strong_mode(&m.args[10]))?,
                ml,
                _work: work,
            });
        }
    }
    let start = Instant::now();
    let seats = [leg, 1 - leg];
    let measure_cpu = env::var_os("CRAB_ARENA_CPU_TIMES").as_deref() == Some("1".as_ref());
    let mut referee = Referee::new(m.seed);
    let mut turns = Vec::new();
    let player_clocks = [m.clock_ns, m.second_clock_ns.unwrap_or(m.clock_ns)];
    let mut clocks = seats.map(|actor| player_clocks[actor]);
    let mut banks = [clock::Bank::default(); 2];
    let hard_cap = m.args.last().is_some_and(|arg| arg.starts_with("hard:"));
    let mut expired_actor = None;
    loop {
        if let Some(f) = fork
            && turns.len() == prefix.len()
            && f.world != u64::MAX
        {
            let mover = referee.observation(if referee.observation(Seat::First).public.turn == 0 { Seat::First } else { Seat::Second });
            let public = mover.public.clone();
            let (own, bag) = (mover.own.rack, mover.bag_size);
            referee = Referee::sample_hidden(&public, own, bag, f.world).map_err(anyhow::Error::msg)?;
        }
        if let Some(f) = fork
            && turns.len() == prefix.len()
            && let Some(ns) = f.mover_clock_ns
        {
            let seat = referee.observation(Seat::First).public.turn;
            ensure!(ns <= clocks[seat], "a fork may only lower the mover's clock");
            clocks[seat] = ns;
        }
        let first = referee.observation(Seat::First);
        let p = first.public;
        if p.terminal {
            break;
        }
        let seat = p.turn;
        let actor = seats[seat];
        let racks = [
            rack(first.own.rack),
            rack(referee.observation(Seat::Second).own.rack),
        ];
        let pos = cgp(p, &racks[seat]);
        let remaining_ms = clocks[seat] / 1_000_000;
        let turn_ns = if hard_cap {
            clocks[seat].min(m.cap_ms.context("missing hard turn cap")?.saturating_mul(1_000_000))
        } else {
            clocks[seat]
        };
        let bank_plan = m.crab_clock_v2.is_some_and(|enabled| enabled[actor])
            .then(|| banks[seat].plan(remaining_ms, first.bag_size, m.cap_ms));
        let budget_ms = m
            .args
            .get(10)
            .filter(|s| matches!(s.as_str(), "full" | "phase") || strong_mode(s))
            .map(|_| {
                if hard_cap {
                    let ms = turn_ns / 1_000_000;
                    return ms.saturating_sub((ms / 100).min(250)).max(1);
                }
                if let Some(plan) = bank_plan { return plan.total; }
                let budget = if m.crab_clock_v1.is_some_and(|enabled| enabled[actor]) {
                    clock::ordinary(remaining_ms, first.bag_size)
                } else {
                    let turns_left = first.bag_size.div_ceil(9) as u64 + 4;
                    remaining_ms * 3 / (4 * turns_left)
                };
                budget.max(1).min(m.cap_ms.unwrap_or(u64::MAX))
            });
        let recorded = prefix
            .get(turns.len())
            .or_else(|| saved.and_then(|g| g.turns.get(turns.len())));
        let forced = fork.filter(|_| turns.len() == prefix.len()).and_then(|f| f.forced.clone().map(|r| (r, f.forced_ns)));
        let (elapsed_ns, cpu_used, dispatch_unix_ms, row, granted, consulted) = if let Some((row, ns)) = forced {
            (ns, None, None, Some(row), None, None)
        } else if engines.is_some() && turns.len() >= prefix.len() {
            let mode = match m.args[10].as_str() {
                setting if strong_mode(setting) && !m.players[actor].starts_with("crab") => {
                    external_mode(setting, &m.players[actor], first.bag_size, budget_ms.unwrap())
                }
                profile if profile == "phase" || strong_mode(profile) => {
                    if first.bag_size == 0 { "end" } else { "mc" }
                }
                "full" => "legacy",
                _ => "static",
            };
            let query = if matches!(mode, "end" | "strongend") {
                pos.replace(
                    "/ ",
                    &format!(
                        "/{} ",
                        rack(
                            referee
                                .observation(if seat == 0 { Seat::First } else { Seat::Second })
                                .unseen
                        )
                    ),
                )
            } else {
                pos.clone()
            };
            let history = match (mode, p.history.last(), turns.last()) {
                _ if m.players[actor] == "macondo-siu" => None,
                ("mid" | "late", Some((PublicMove::Place(placed), _)), Some(previous))
                    if (5..=6).contains(&placed.len())
                        && budget_ms.unwrap()
                            >= if matches!(m.players[actor].as_str(), "macondo" | "macondo-ml") {
                                3000
                            } else {
                                1000
                            } =>
                {
                    let obs =
                        referee.observation(if seat == 0 { Seat::First } else { Seat::Second });
                    Some(inference_history(
                        previous,
                        &p.board,
                        placed,
                        &racks[seat],
                        obs.unseen,
                        matches!(m.players[actor].as_str(), "macondo" | "macondo-ml"),
                    )?)
                }
                _ => None,
            };
            let cpu_start = measure_cpu.then(|| cpu_ns(sessions[actor].process(mode))).transpose()?;
            let dispatch = if measure_cpu {
                Some(std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH)?.as_millis() as u64)
            } else {
                None
            };
            let mut cleanup = Default::default();
            let tick = Instant::now();
            let row = match &mut sessions[actor] {
                Player::Crab(crab) => Ok(Some(crab.choose_with_clock(
                    lexicon,
                    &referee.observation(if seat == 0 { Seat::First } else { Seat::Second }),
                    mode,
                    tick + Duration::from_millis(budget_ms.unwrap_or(0)),
                    turn_search_seed(&m.players, m.policy_seed.context("missing policy seed for live Crab")?, turns.len(), actor),
                    Some(crab::GameClock {
                        start: tick,
                        remaining: Duration::from_nanos(clocks[seat]),
                        hard: tick + Duration::from_nanos(turn_ns)
                            .min(m.cap_ms.map(Duration::from_millis).unwrap_or(Duration::MAX)),
                        // The player's registered clock, also in a fork, whose
                        // game began on it.
                        initial: Duration::from_nanos(player_clocks[actor]),
                    }),
                    &mut cleanup,
                ))),
                Player::External { shell, .. } if m.players[actor] == "macondo-siu" =>
                    shell.choose_siu(&pos, &p.board, p.history.last(), budget_ms.unwrap(),
                        tick + Duration::from_nanos(turn_ns)),
                Player::External { ml: Some(ml), .. } if mode == "ml" =>
                    ml.choose_ml(&query, &p.history, tick + Duration::from_nanos(turn_ns)),
                Player::External { shell, .. } => shell.choose(
                    &query,
                    first.bag_size,
                    history.as_ref(),
                    budget_ms.unwrap_or(0),
                    mode,
                    tick + Duration::from_nanos(turn_ns),
                ),
            }
            .with_context(|| {
                format!(
                    "seed {} leg {leg} turn {} {} {mode} {query}",
                    m.seed,
                    turns.len(),
                    m.players[actor]
                )
            })?;
            let elapsed = tick.elapsed().as_nanos() as u64;
            if first.bag_size >= 8 && m.players[actor] == "crab-deep-spatial-leaf"
                && let Ok(empty) = env::var("CRAB_CLOCKED_EXPECT_EMPTY")
            {
                let trace = row.as_deref().context("missing live challenger trace")?;
                let expected = format!("score-empty-leaves={empty}");
                let mut fields = trace.trim_end_matches(']').split_ascii_whitespace();
                ensure!(fields.clone().any(|f| f == "allocator=top-two") && fields.any(|f| f == expected),
                    "clocked challenger routed incorrectly on ply {}: {trace}", turns.len());
            }
            let used = cpu_start.map(|before| cpu_ns(sessions[actor].process(mode)).map(|after| after - before)).transpose()?;
            // The complete row and its elapsed time are final. Free only retired
            // guard storage, synchronously, before dispatching the other seat.
            drop(cleanup);
            let granted = match &sessions[actor] {
                Player::Crab(crab) => crab.take_grant().map(|(deadline, source)| {
                    (deadline.saturating_duration_since(tick).as_micros() as u64, source)
                }),
                _ => None,
            };
            // Whether Crab's search read its root with the rack model, by its own account.
            let consulted = match &sessions[actor] {
                Player::Crab(crab) => crab.take_belief_used(),
                _ => None,
            };
            (elapsed, used, dispatch, row, granted, consulted)
        } else {
            let t = recorded
                .context("missing turn")?;
            (t.elapsed_ns, t.cpu_ns, t.dispatch_unix_ms, t.row.clone(), None, t.belief_used)
        };
        if let Some(plan) = bank_plan { banks[seat].debit(plan, first.bag_size, elapsed_ns); }
        let late = elapsed_ns >= turn_ns;
        let grant = match granted {
            Some((us, source)) => Some(Grant {
                us,
                source: source.into(),
                stop: grant_stop(elapsed_ns, us, late).into(),
            }),
            None => recorded.and_then(|t| t.grant.clone()),
        };
        // The mover's own view, before its move: an older record without
        // the flag replays without it.
        let readable = crab_core::belief::readable(&crab_core::player::View::of(
            &referee.observation(if seat == 0 { Seat::First } else { Seat::Second })));
        let turn = Turn {
            actor,
            cgp: pos,
            racks,
            bag_count: first.bag_size,
            budget_ms,
            grant,
            elapsed_ns,
            cpu_ns: cpu_used,
            dispatch_unix_ms,
            row: if late { None } else { row },
            readable: if recorded.is_some_and(|t| t.readable.is_none()) { None } else { Some(readable) },
            belief_used: if recorded.is_some_and(|t| t.belief_used.is_none()) { None } else { consulted },
        };
        if let Some(t) = recorded {
            ensure!(
                &turn == t,
                "turn {} diverged",
                turns.len() + 1
            )
        }
        if !late {
            clocks[seat] -= elapsed_ns;
            let row = turn.row.as_deref().context("missing engine move")?;
            let (mv, expected) = action(
                row,
                &p.board,
                first.bag_size == 0
                    && m.players[actor] == "magpie"
                    && m.args
                        .get(10)
                        .is_some_and(|s| s == "phase" || strong_mode(s)),
            )
            .with_context(|| format!("parse {row}"))?;
            let acting = if seat == 0 { Seat::First } else { Seat::Second };
            observe(&referee.observation(acting), &mv, expected)?;
            let points = referee
                .play(mv, |w| lexicon.contains_word(w))
                .map_err(|e| anyhow!("{row}: {e}"))?;
            ensure!(points == expected, "{row}: referee scored {points}");
        }
        turns.push(turn);
        if late {
            expired_actor = Some(actor);
            break;
        }
    }
    let score = referee.observation(Seat::First).public.scores;
    if let Some(g) = saved {
        ensure!(
            g.seats == seats
                && g.score == score
                && g.expired_actor == expired_actor
                && g.turns.len() == turns.len(),
            "game result diverged"
        );
        ensure!(
            g.wall_ns
                >= turns
                    .iter()
                    .map(|t| u128::from(t.elapsed_ns))
                    .sum::<u128>()
                    .try_into()?,
            "invalid game wall time"
        );
    }
    Ok(Game {
        seats,
        turns,
        score,
        expired_actor,
        wall_ns: start.elapsed().as_nanos() as u64 + prefix.iter().map(|t| t.elapsed_ns).sum::<u64>(),
        actual: engines.is_some().then(|| std::array::from_fn(|actor| actual[actor].clone().unwrap_or_else(||
            crab_arena::arena_record::Actual { player: m.players[actor].clone(), model_sha256: None, racknet: None }))),
    })
}
/// The player "Crab" means when a caller names `crab-default`. The alias is
/// resolved before a match starts, so every archive records the concrete
/// player. `crab-deep` keeps its meaning (D6, the control), and changing the
/// default never changes what an existing receipt or seed derivation names.
const DEFAULT_CRAB: &str = "crab-deep-v2";

fn resolve_player(name: &str) -> String {
    if name == "crab-default" { DEFAULT_CRAB.to_string() } else { name.to_string() }
}

fn rack_option(args: &mut Vec<String>) -> Result<Option<[crab_core::belief::RackBelief; 2]>> {
    use crab_core::belief::RackBelief;
    let [prefix @ .., flag, value] = args.as_slice() else { return Ok(None) };
    if flag != "--rack-model" { return Ok(None) }
    let parse = |s: &str| s.parse::<RackBelief>().map_err(anyhow::Error::msg);
    let modes = match prefix.first().map(String::as_str) {
        Some("deep-turn") => [parse(value)?, RackBelief::Uniform],
        Some("run") => {
            let (a, b) = value.split_once('/').context("run requires --rack-model PLAYER1/PLAYER2")?;
            [parse(a)?, parse(b)?]
        }
        _ => anyhow::bail!("--rack-model is supported by deep-turn and run"),
    };
    args.truncate(prefix.len());
    Ok(Some(modes))
}

/// A match's rack models when `--rack-model` is not given: bayesian (live
/// SNIS on RackNet V2) for each searched crab-deep, crab-deep-v2 or
/// crab-deep-hybrid seat, uniform for every other. None when both are
/// uniform, as a record without the field means. The record stores the
/// modes, so a replay never reads this default.
fn default_rack_models(players: &[String; 2], mode: &str) -> Option<[crab_core::belief::RackBelief; 2]> {
    use crab_core::belief::RackBelief;
    let modes = players.clone().map(|p| {
        if mode != "static" && matches!(p.as_str(), "crab-deep" | "crab-deep-v2" | "crab-deep-hybrid") {
            RackBelief::searched_default()
        } else {
            RackBelief::Uniform
        }
    });
    modes.iter().any(|&m| m != RackBelief::Uniform).then_some(modes)
}

/// Resolve RackNet V2 before the first clocked turn, for racknet and bayesian
/// seats alike (V2 is the SNIS proposal). A match never tests V1
/// by accident: without V2 weights it stops with exit code 4 unless
/// `--allow-racknet-v1` or `--allow-cpu-fallback` was given.
fn check_racknet(modes: &Option<[crab_core::belief::RackBelief; 2]>, command: Option<&str>) -> std::result::Result<(), String> {
    if !modes.is_some_and(|m| m.iter().any(|b| b.uses_racknet())) {
        return Ok(());
    }
    let allowed = ALLOW_CPU_FALLBACK.load(std::sync::atomic::Ordering::Relaxed)
        || ALLOW_RACKNET_V1.load(std::sync::atomic::Ordering::Relaxed);
    match crab_core::belief::multiset::load() {
        Ok(origin) => eprintln!("crab: racknet v2 {origin}"),
        // Which model then runs depends on the KWG and KLV2, checked per player.
        Err(e) if allowed => eprintln!("crab: RackNet V2 weights unavailable ({e}); as allowed, racknet and bayesian's proposal fall back by lexicon: the built-in V1 model on NWL23, otherwise uniform worlds (racknet) or the physical prior (bayesian)"),
        Err(e) => {
            // `run` takes a model per player; `deep-turn` one for its seat.
            let uniform = match command {
                Some("run") => ", or --rack-model uniform/uniform",
                Some("deep-turn") => ", or --rack-model uniform",
                _ => "",
            };
            return Err(format!("x-crab-weights-unavailable RackNet V2 weights did not resolve ({e}). Pass --allow-racknet-v1 to allow the built-in V1 model{uniform}"));
        }
    }
    Ok(())
}

/// The RackNet a racknet or bayesian (SNIS) player runs on this KWG and KLV2 (hex SHA-256s),
/// by the one lexicon rule. Anything but V2 is an x-crab-weights-unavailable
/// error (exit 4) unless `--allow-racknet-v1` or `--allow-cpu-fallback` was
/// given. Matches and every replay path bind through here.
fn bind_racknet(kwg_sha256: &str, klv_sha256: &str, seat: usize) -> Result<String> {
    use crab_core::belief::multiset::{Choice, choose_hex, describe};
    let choice = choose_hex(kwg_sha256, klv_sha256);
    let allowed = ALLOW_CPU_FALLBACK.load(std::sync::atomic::Ordering::Relaxed)
        || ALLOW_RACKNET_V1.load(std::sync::atomic::Ordering::Relaxed);
    ensure!(choice == Choice::V2 || allowed,
        "x-crab-weights-unavailable player {} would run racknet as {}, not V2 on this KWG and KLV2. Pass --allow-racknet-v1 to allow it",
        seat + 1, describe(choice));
    Ok(describe(choice))
}

fn rack_model_defaults() -> serde_json::Value {
    let t = crab_core::belief::Settings::default().policy.temperature;
    debug_assert_eq!("bayesian".parse::<crab_core::belief::RackBelief>().ok(), Some(crab_core::belief::RackBelief::BayesianSnis(t)));
    serde_json::json!({"bayesian": {"temperature": t}})
}

/// `bind_racknet` for a seat of a recorded match: the RackNet it binds now must
/// be the one the record ran, where the record names one. A replay or fork on
/// other V2 weights that load fine is refused, never silently mixed.
fn bind_recorded(m: &Match, klv_sha256: &str, actor: usize) -> Result<String> {
    let got = bind_racknet(&m.kwg_sha256, klv_sha256, actor)?;
    same_racknet(m.racknet.as_ref(), actor, &got)?;
    Ok(got)
}

fn same_racknet(recorded: Option<&[Option<String>; 2]>, actor: usize, got: &str) -> Result<()> {
    if let Some(want) = recorded.and_then(|r| r[actor].as_deref()) {
        ensure!(want == got, "player {} would replay on RackNet {got}, but the record ran {want}", actor + 1);
    }
    Ok(())
}

/// The arena's exit status for an error: 4 when the weights (or the device
/// they need) are unavailable, else 1.
fn arena_exit_code(e: &anyhow::Error) -> i32 {
    if crab_arena::weights::is_unavailable(e) || format!("{e:#}").starts_with("x-crab-weights-unavailable") { 4 } else { 1 }
}

fn main() {
    if let Err(e) = arena_main() {
        // As `fn main() -> Result` reports it, with the status mapped.
        eprintln!("Error: {e:?}");
        std::process::exit(arena_exit_code(&e));
    }
}

fn arena_main() -> Result<()> {
    crab_arena::weights::register_racknet();
    let mut args: Vec<_> = env::args().skip(1).collect();
    if cli::dispatch(&args)? {
        return Ok(());
    }
    if args.first().map(String::as_str) == Some("rack-model-defaults") {
        // What `--rack-model bayesian` means in this build, for a registration
        // to compare against (tools/external_release.py).
        println!("{}", rack_model_defaults());
        return Ok(());
    }
    if let Some(i) = args.iter().position(|a| a == "--allow-cpu-fallback") {
        args.remove(i);
        ALLOW_CPU_FALLBACK.store(true, std::sync::atomic::Ordering::Relaxed);
    }
    if let Some(i) = args.iter().position(|a| a == "--allow-racknet-v1") {
        args.remove(i);
        ALLOW_RACKNET_V1.store(true, std::sync::atomic::Ordering::Relaxed);
    }
    let mut rack_belief = rack_option(&mut args)?;
    if args.first().is_some_and(|cmd| cmd == "run") && args.len() > 10 && rack_belief.is_none() {
        rack_belief = default_rack_models(&[resolve_player(&args[5]), resolve_player(&args[7])], &args[10]);
    }
    if let Err(e) = check_racknet(&rack_belief, args.first().map(String::as_str)) {
        eprintln!("crab: {e}");
        std::process::exit(4);
    }
    #[cfg(feature = "stage2")]
    match args.first().map(String::as_str) {
        Some("pinned-v2") => return pinned_seat::run(&args[1..]),
        Some("script") if args.get(1).map(String::as_str) == Some("search.lua") => {
            return pinned_seat::serve();
        }
        Some("pinned-replay") => return pinned_seat::archive(&args[1..]),
        _ => {}
    }
    #[cfg(all(feature="spatial",feature="training-data"))]
    if args.first().is_some_and(|cmd| cmd == "fixed-late-audit") {
        return fixed_pair::late_audit(&args[1..]);
    }
    #[cfg(feature = "stage2")]
    if args.first().is_some_and(|cmd| cmd == "decision-ruler") {
        return decision_ruler::run(&args[1..]);
    }
    #[cfg(feature = "stage2")]
    if args.first().is_some_and(|cmd| cmd == "fixed-pair-batch") {
        return fixed_pair::batch::run(&args[1..]);
    }
    #[cfg(all(feature="spatial",feature="training-data"))]
    if args.first().is_some_and(|cmd| cmd == "extension-price") {
        return fixed_pair::extension_price::run(&args[1..]);
    }
    #[cfg(all(feature="spatial",feature="training-data"))]
    if args.first().is_some_and(|cmd| cmd == "fixed-depth-price") {
        return fixed_pair::depth_price(&args[1..]);
    }
    #[cfg(all(feature="spatial",feature="training-data"))]
    if args.first().is_some_and(|cmd| cmd == "fixed-rank-census") {
        return fixed_pair::rank_census(&args[1..]);
    }
    #[cfg(all(feature="spatial",feature="training-data"))]
    if args.first().is_some_and(|cmd| cmd == "fixed-saturation") {
        return fixed_pair::saturation(&args[1..]);
    }
    #[cfg(all(feature="spatial",feature="training-data"))]
    if args.first().is_some_and(|cmd|cmd=="late-screen-recall") {
        return fixed_pair::late_price::recall(&args[1..]);
    }
    #[cfg(all(feature="spatial",feature="training-data"))]
    if args.first().is_some_and(|cmd|cmd=="late-cutoff-price") {
        return fixed_pair::late_price::run(&args[1..]);
    }
    #[cfg(all(feature="spatial",feature="training-data"))]
    if args.first().is_some_and(|cmd|matches!(cmd.as_str(),"fixed-pair"|"fixed-pair-price")) {
        return fixed_pair::run(&args[1..], args[0]=="fixed-pair-price");
    }
    if args.first().is_some_and(|cmd| cmd == "run") && args.len() > 7 {
        args[5] = resolve_player(&args[5]);
        args[7] = resolve_player(&args[7]);
    }
    #[cfg(feature="spatial")]
    if args.first().is_some_and(|cmd| cmd == "leaf-archive-eval") {
        return crab_arena::spatial_leaf_archive::run(&args[1..]);
    }
    #[cfg(feature="spatial")]
    if args.first().is_some_and(|cmd| cmd == "search-speed") {
        return search_speed::run(&args[1..]);
    }
    #[cfg(feature = "stage2")]
    if args.first().is_some_and(|cmd| cmd == "sibling-values") {
        return sibling_values::run(&args[1..]);
    }
    #[cfg(feature="spatial")]
    if args.first().is_some_and(|cmd| cmd == "deepen-probe") {
        return deepen_probe(&args[1..]);
    }
    if args.first().is_some_and(|cmd| cmd == "bench") {
        return bench(&args[1..]);
    }
    if args.first().is_some_and(|cmd| cmd == "player-turn") {
        return player_turn(&args[1..]);
    }
    if args.first().is_some_and(|cmd| cmd == "certified-replay") {
        return certified_replay::run(&args[1..]);
    }
    if args.first().is_some_and(|cmd| cmd == "move-audit") {
        return move_audit::run(&args[1..]);
    }
    if args.first().is_some_and(|cmd| cmd == "decision-fork") {
        return decision_fork::run(&args[1..]);
    }
    if args.first().is_some_and(|cmd| cmd == "decision-gap") {
        return decision_gap::run(&args[1..]);
    }
    if args.first().is_some_and(|cmd| cmd == "decision-survey") {
        return decision_survey::run(&args[1..]);
    }
    if args.first().is_some_and(|cmd| cmd == "depletion-fork") {
        return depletion_fork::run(&args[1..]);
    }
    #[cfg(feature = "training-data")]
    if args.first().is_some_and(|m| matches!(m.as_str(),"trajectory-finalists"|"physical-finalists"|"afterfield-finalists"|"afterfield-nested-finalists"|"afterfield-terminal-finalists")) {
        #[cfg(feature = "trajectory")]
        return trajectory_finalists::run(&args[1..], &args[0]);
        #[cfg(not(feature = "trajectory"))]
        anyhow::bail!("rebuild with --features trajectory");
    }
    #[cfg(feature = "training-data")]
    if let [mode, kwg, foundation, list, output] = args.as_slice()
        && matches!(mode.as_str(), "strong-trajectories" | "trajectory-confirmation")
    {
        return trajectory::export(kwg, foundation, list, output, mode == "trajectory-confirmation");
    }
    #[cfg(feature = "spatial")]
    if args.first().is_some_and(|m| m == "rack-replay") {
        return rack_replay::run(&args[1..]);
    }
    #[cfg(feature = "spatial")]
    if args.first().is_some_and(|m| m == "rack-fit") {
        return rack_fit::run(&args[1..]);
    }
    #[cfg(feature = "spatial")]
    if args.first().is_some_and(|m| m == "rack-bank-cost") {
        return rack_bank_cost::run(&args[1..]);
    }
    if let [mode, rest @ ..] = args.as_slice() {
        match mode.as_str() {
            "fixed-judge" => return warm::fixed_judge::run(rest),
            "fixed-actor" => return warm::fixed_judge::actor(rest),
            _ => {}
        }
    }
    #[cfg(feature="integrated")]
    if let [mode,graph,table,choices,paths @ ..]=args.as_slice() && mode=="placement-labels" && !paths.is_empty() {
        return placement_study::searched_labels(graph,table,choices,paths);
    }
    #[cfg(feature = "integrated")]
    if let [mode, graph, table, manifest, reply, paths @ ..] = args.as_slice()
        && mode == "placement-study-replies" && !paths.is_empty()
    {
        return placement_study::run(graph, table, manifest, Some(reply), paths);
    }
    #[cfg(feature="integrated")]
    if let [mode,graph,table,manifest,paths @ ..]=args.as_slice() && mode=="placement-study" && !paths.is_empty() {
        return placement_study::run(graph,table,manifest,None,paths);
    }
    if let [mode, kwg, klv, net, worlds, paths @ ..] = args.as_slice()
        && matches!(mode.as_str(), "clock-replay" | "peg-replay" | "one-replay" | "reply-peg-replay") && !paths.is_empty()
    {
        headroom::pin_worker()?;
        return clock_replay::run(kwg, klv, net, worlds.parse()?, paths, mode);
    }
    if let [cmd, pair, leg, ply, engine, exe, data, profile, threads, ms] = args.as_slice()
        && matches!(cmd.as_str(), "peg-probe" | "decision-probe")
    {
        let bag_one_guard = engine == "magpie" && profile == "probe-bag-one-guard";
        let uniform_d5 = cmd == "decision-probe" && profile == "probe-d5";
        ensure!(
            matches!(engine.as_str(), "magpie" | "macondo") && (strong_mode(profile) || bag_one_guard || uniform_d5),
            "expected a strong external profile"
        );
        let record: Match = serde_json::from_slice(&fs::read(pair)?)?;
        let leg = leg.parse::<usize>()?;
        let ply = ply.parse::<usize>()?;
        let turn = record.games.get(leg).context("leg absent")?
            .turns.get(ply).context("ply absent")?;
        ensure!(turn.bag_count > 0 && (cmd == "decision-probe" || turn.bag_count <= 7),
            "expected a nonempty bag (1 to 7 tiles for peg-probe)");
        let ms = ms.parse::<u64>()?;
        let threads = threads.parse::<usize>()?;
        ensure!(ms > 0 && (1..=12).contains(&threads), "expected positive budget and 1 to 12 workers");
        let mode = if uniform_d5 {
            "mid"
        } else if bag_one_guard {
            ensure!(turn.bag_count == 1, "the bag-one guard probe requires bag one");
            "guardpeg"
        } else {
            external_mode(profile, engine, turn.bag_count, ms)
        };
        let dir = tempfile::tempdir()?;
        let mut search = search::Search::start(
            engine, &fs::canonicalize(exe)?, &std::path::absolute(data)?, dir.path(), threads, true,
        )?;
        let start = Instant::now();
        // Charge setup after warmup and retain overruns in the receipt. All
        // alternatives see the mover's public position with inference off.
        let deadline = start + Duration::from_millis(ms) + Duration::from_secs(10);
        let row = search.choose(&turn.cgp, turn.bag_count, None, ms, mode, deadline)?
            .context("probe exceeded watchdog")?;
        println!("{}", serde_json::json!({"mode":mode,"row":row,"budget_ms":ms,
            "elapsed_us":start.elapsed().as_micros(),"seed":record.seed,"leg":leg,"ply":ply}));
        return Ok(());
    }
    if let [mode, series] = args.as_slice() && mode == "challenge-replay" {
        return challenge_replay::run(std::path::Path::new(series));
    }
    #[cfg(feature="trajectory")]
    if let [mode, rest @ ..] = args.as_slice() && matches!(mode.as_str(), "afterfield-price" | "afterfield-price-duel") {
        return afterfield_price::run(rest, mode == "afterfield-price-duel");
    }
    #[cfg(feature="spatial")]
    if let [mode, rest @ ..] = args.as_slice() && matches!(mode.as_str(),"policy-panel" | "move-value-panel") {
        return policy_panel::run(rest,mode=="move-value-panel");
    }
    if let [mode, pair, leg, ply, kwg, leaves, tail @ ..] = args.as_slice()
        && matches!(mode.as_str(), "leaf-size-bench" | "leaf-gradient-audit" | "greedy-leaf-device-turn" | "greedy-leaf-replay" | "rack-order-grade" | "oracle-rack-turn" | "square-stage" | "square-cache-turn" | "square-counterplay-live-turn" | "square-counterplay-turn" | "rack-posterior" | "fidelity-turn" | "nested-wide-duel" | "prefix-duel" | "settlement-rack-duel" | "nomination-turn" | "reply-grade" | "reply-decisions" | "nested-duel" | "boundary-duel" | "native-confirm-duel" | "refill-duel" | "settlement-duel" | "one-witness" | "deep-finite-turn" | "deep-last-draw-turn" | "deep-kept-turn" | "counterplay-turn" | "counterplay-uniform-turn" | "deep-boundary-turn" | "deep-seat-draws-turn" | "deep-nested-turn" | "deep-drain-proof-turn" | "deep-depletion-turn" | "deep-turn" | "deep-state-turn" | "deep-joint-turn" | "deep-axial-turn" | "trajectory-turn" | "reply-backup-turn" | "move-value-turn" | "distribution-turn" | "deep-admission-turn" | "searched-policy-turn" | "cached-response-turn" | "integrated-turn" | "reply-turn" | "reply-expect-turn"
            | "late-widths" | "late-injection" | "native-cutoff-witness" | "reply-precision" | "projection-turn" | "crab-q50k-spread-turn" | "crab-q50k-expect-turn" | "crab-q50k-state-turn" | "crab-q50k-peg-turn" | "crab-q50k-four-turn" | "crab-searched-root-turn")
    {
        let m: Match = serde_json::from_slice(&fs::read(pair)?)?;
        let leg: usize = leg.parse()?;
        let ply: usize = ply.parse()?;
        let game = m.games.get(leg).context("leg absent from pair")?;
        let turn = game.turns.get(ply).context("ply absent from game")?;
        let recorded_budget = turn.budget_ms.context("replay requires a searched turn")?;
        let (budget, tail) = match tail {
            [flag, ms, rest @ ..] if matches!(mode.as_str(), "deep-kept-turn" | "counterplay-turn" | "counterplay-uniform-turn" | "deep-boundary-turn" | "deep-seat-draws-turn" | "deep-nested-turn" | "deep-drain-proof-turn" | "deep-turn") && flag == "--budget-ms" => {
                let ms: u64 = ms.parse()?;
                ensure!(ms > 0 && (rest.is_empty() || matches!(rest, [flag, _] if flag == "--threads")),
                    "a budget override requires timed replay");
                (ms, rest)
            }
            _ => (recorded_budget, tail),
        };
        let bytes = fs::read(kwg)?;
        ensure!(hash(&bytes) == m.kwg_sha256, "recorded KWG mismatch");
        let kwg = Kwg::from_bytes(&bytes).map_err(anyhow::Error::msg)?;
        kwg.word_map();
        let mut state = Referee::new(m.seed);
        for t in &game.turns[..ply] {
            let board = &state.observation(Seat::First).public.board;
            let row = t.row.as_deref().context("missing played move")?;
            let (mv, score) = action(row, board, false)?;
            ensure!(state.play(mv, |w| kwg.contains_word(w)) == Ok(score), "recorded move diverged");
        }
        let seat = if ply % 2 == 0 { Seat::First } else { Seat::Second };
        let obs = state.observation(seat);
        ensure!(obs.bag_size == turn.bag_count && cgp(obs.public, &rack(obs.own.rack)) == turn.cgp,
            "recorded position diverged");
        if matches!(mode.as_str(), "late-widths" | "late-injection") {
            ensure!((2..=7).contains(&obs.bag_size) && turn.actor == 0);
            let klv = fs::read(leaves)?;
            ensure!(hash(&klv) == m.builds_sha256[0]);
            let klv = crab_core::klv::Klv::from_bytes(&klv).map_err(anyhow::Error::msg)?;
            if mode == "late-widths" {
                let [seed] = tail else { anyhow::bail!("expected common tape seed"); };
                return decision_gap::widths(&kwg, &klv, &crab_core::player::View::of(&obs), seed.parse()?);
            }
            let [rank, rival, ordinal] = tail else { anyhow::bail!("expected static rank, rival row and panel ordinal"); };
            let seed = turn_search_seed(&m.players, m.policy_seed.context("missing policy seed")?, ply, 0) ^ 0x3c7f54e60d4b28a1;
            return decision_gap::injection(&kwg, &klv, &crab_core::player::View::of(&obs),
                &obs.public.board, rank.parse()?, rival, seed, budget, ordinal.parse()?);
        }
        if matches!(mode.as_str(), "native-cutoff-witness" | "reply-precision" | "projection-turn") {
            let klv = crab_core::klv::Klv::from_bytes(&fs::read(leaves)?).map_err(anyhow::Error::msg)?;
            if mode == "native-cutoff-witness" {
                return midgame_duel::native_cutoff(&kwg, &klv, &obs, tail);
            }
            let [seed, threads] = tail else { anyhow::bail!("expected an independent tape seed and worker count"); };
            let (seed, threads) = (seed.parse()?, threads.parse()?);
            if mode == "reply-precision" {
                return midgame_duel::precision(&kwg, &klv, &crab_core::player::View::of(&obs), seed, threads);
            }
            return midgame_rack::run(&kwg, &klv, &obs, (m.seed, leg, ply), seed, threads);
        }
        if mode == "rack-order-grade" {
            let [workers, nodes, a, b] = tail else { anyhow::bail!("expected workers, WDL cap and two actions") };
            let truth = state.observation(if ply % 2 == 0 { Seat::Second } else { Seat::First }).own.rack;
            let klv = crab_core::klv::Klv::from_bytes(&fs::read(leaves)?).map_err(anyhow::Error::msg)?;
            return rack_information::order_grade(&kwg, &klv, &obs, truth, workers.parse()?, nodes.parse()?, [a,b]);
        }
        #[cfg(feature="spatial")]
        if mode == "leaf-size-bench" || mode == "leaf-gradient-audit" {
            let klv = crab_core::klv::Klv::from_bytes(&fs::read(leaves)?).map_err(anyhow::Error::msg)?;
            ensure!(obs.bag_size >= 8 && hash(&fs::read(leaves)?) == m.builds_sha256[0], "expected an audited native upper-bag turn and its KLV");
            return spatial_leaf::bench(&kwg, &klv, &obs, m.seed, budget, tail, mode == "leaf-gradient-audit");
        }
        if mode == "greedy-leaf-device-turn" {
            #[cfg(feature = "searched-axial")]
            {
                let klv = crab_core::klv::Klv::from_bytes(&fs::read(leaves)?).map_err(anyhow::Error::msg)?;
                return greedy_leaf_replay::device(&kwg, &klv, &crab_core::player::View::of(&obs), m.seed, tail);
            }
            #[cfg(not(feature = "searched-axial"))]
            anyhow::bail!("requires searched-axial");
        }
        if mode == "greedy-leaf-replay" {
            let klv = crab_core::klv::Klv::from_bytes(&fs::read(leaves)?).map_err(anyhow::Error::msg)?;
            return greedy_leaf_replay::run(&kwg, &klv, &crab_core::player::View::of(&obs), m.seed, tail);
        }
        if mode == "oracle-rack-turn" {
            let [ms, workers, seed] = tail else { anyhow::bail!("expected milliseconds per arm, workers and seed") };
            let truth = state.observation(if ply % 2 == 0 { Seat::Second } else { Seat::First }).own.rack;
            let klv = crab_core::klv::Klv::from_bytes(&fs::read(leaves)?).map_err(anyhow::Error::msg)?;
            return rack_information::oracle(&kwg, &klv, &obs, truth, ms.parse()?, workers.parse()?, seed.parse()?);
        }
        if mode == "rack-posterior" {
            ensure!(tail.is_empty() && obs.bag_size >= 8, "expected a midgame posterior audit");
            let truth = state.observation(if ply % 2 == 0 { Seat::Second } else { Seat::First }).own.rack;
            return midgame_duel::rack_grade(&kwg, leaves, &obs, truth, (m.seed, leg, ply));
        }
        if mode == "fidelity-turn" {
            let [screen, rounds, threads] = tail else { anyhow::bail!("expected D6_WORLDS TERMINAL_WORLDS THREADS"); };
            ensure!(obs.bag_size >= 8, "fidelity comparison requires a midgame position");
            let klv = crab_core::klv::Klv::from_bytes(&fs::read(leaves)?).map_err(anyhow::Error::msg)?;
            let seed = turn_search_seed(&m.players, m.policy_seed.context("missing recorded policy seed")?, ply, turn.actor);
            return midgame_duel::fidelity(&kwg, &klv, &crab_core::player::View::of(&obs), seed, screen.parse()?, rounds.parse()?, threads.parse()?);
        }
        if mode == "nomination-turn" {
            let [rounds, threads] = tail else { anyhow::bail!("expected fixed WORLDS THREADS"); };
            ensure!(obs.bag_size >= 8, "nomination requires a midgame position");
            let klv = crab_core::klv::Klv::from_bytes(&fs::read(leaves)?).map_err(anyhow::Error::msg)?;
            let seed = turn_search_seed(&m.players, m.policy_seed.context("missing recorded policy seed")?, ply, turn.actor);
            return midgame_duel::nomination(&kwg, &klv, &crab_core::player::View::of(&obs), seed, rounds.parse()?, threads.parse()?);
        }
        if matches!(mode.as_str(), "reply-decisions" | "reply-grade") {
            let [n, seed, threads, profile @ ..] = tail else { anyhow::bail!("expected WORLDS SEED THREADS [wide|verified|narrow]"); };
            use crab_core::player::midgame::ReplySearch;
            let policy = match profile {
                [] => ReplySearch::ThroughDepletion,
                [p] if p=="wide" => ReplySearch::ThroughDepletion,
                [p] if p=="verified" => ReplySearch::Verified,
                [p] if p=="narrow" => ReplySearch::Narrow,
                _ => anyhow::bail!("unknown reply policy"),
            };
            let klv = crab_core::klv::Klv::from_bytes(&fs::read(leaves)?).map_err(anyhow::Error::msg)?;
            if mode == "reply-grade" {
                return midgame_duel::grade(&kwg, &klv, &crab_core::player::View::of(&obs),
                                           n.parse()?, seed.parse()?, threads.parse()?, policy);
            }
            return midgame_duel::decisions(&kwg, &klv, &crab_core::player::View::of(&obs),
                                           n.parse()?, seed.parse()?, threads.parse()?, policy);
        }
        if matches!(mode.as_str(), "nested-duel" | "nested-wide-duel" | "native-confirm-duel" | "boundary-duel" | "refill-duel" | "settlement-duel" | "settlement-rack-duel" | "prefix-duel") {
            // Only this retrospective judge can use the recorded responding rack.
            // All selector modes sample that rack from the acting seat's information.
            let responder = (mode=="settlement-rack-duel").then(||state.observation(
                if ply%2==0 {Seat::Second} else {Seat::First}).own.rack);
            return midgame_duel::run(mode, &kwg, leaves, &obs, (m.seed, leg, ply), tail, responder);
        }
        #[cfg(feature="searched-axial")]
        if matches!(mode.as_str(), "square-stage" | "square-cache-turn") {
            let tag = hash(&fs::read(pair)?);
            let s = turn_search_seed(&m.players, m.policy_seed.context("missing recorded policy seed")?, ply, turn.actor);
            return midgame_square::run(mode,&kwg,leaves,&obs,s,(m.seed,leg,ply),&tag,tail);
        }
        if mode == "square-counterplay-live-turn" {
            let [model, rounds, workers] = tail else { anyhow::bail!("expected checkpoint, common worlds and workers"); };
            let workers: usize = workers.parse()?;
            let rounds: u64 = rounds.parse()?;
            ensure!(obs.bag_size >= 8 && rounds > 0 && (1..=12).contains(&workers));
            let mut actor = crab::Crab::afterfield(leaves.as_ref(), model.as_ref(), workers, "crab-afterfield-counterplay")?;
            actor.set_replay_worlds(rounds)?;
            let seed = turn_search_seed(&m.players, m.policy_seed.context("missing recorded policy seed")?, ply, turn.actor);
            let row = actor.choose(&kwg, &obs, "mc", Instant::now() + Duration::from_secs(3600), seed);
            let (mv, score) = action(&row, &obs.public.board, false)?;
            ensure!(state.play(mv, |w| kwg.contains_word(w)) == Ok(score));
            println!("{row}");
            return Ok(())
        }
        #[cfg(not(feature="searched-axial"))]
        if matches!(mode.as_str(),"square-counterplay-turn" | "square-stage" | "square-cache-turn") { anyhow::bail!("requires searched-axial"); }
        #[cfg(feature="searched-axial")]
        if mode == "square-counterplay-turn" {
            use crab_arena::{
                root_field::shortlist_by_equity,
                searched_root::afterfield::{Scorer, Work},
            };
            use crab_core::{belief::{Settings, history::History}, player::{View, cutoff::PublicReplies, midgame::ReplySearch}};
            let [model, rounds, threads] = tail else {
                anyhow::bail!("expected native square checkpoint, common worlds and workers");
            };
            let rounds: u64 = rounds.parse()?;
            let threads: usize = threads.parse()?;
            ensure!(obs.bag_size >= 8 && rounds > 1 && (1..=12).contains(&threads));
            let until = Instant::now()+Duration::from_secs(3600);
            let workers = rayon::ThreadPoolBuilder::new().num_threads(threads).build()?;
            let klv = crab_core::klv::Klv::from_bytes(&fs::read(leaves)?).map_err(anyhow::Error::msg)?;
            let v = View::of(&obs);
            let seed = turn_search_seed(&m.players, m.policy_seed.context("missing recorded policy seed")?, ply, turn.actor);
            let mut net = Scorer::load_cutoff(model.as_ref())?;
            let mut work=Work::default();
            let (moves, equities, ranks)=net.rank(&kwg,&klv,&v,&workers,until,&mut work)?.context("incomplete root field")?;
            let field=shortlist_by_equity(&moves,&equities,&equities,&ranks,16);
            let poster=History::new(Settings::default(),0x4c40555d19f104dd)
                .posterior(&kwg,&klv,&obs,until).map_err(anyhow::Error::msg)?;
            let render=|c:&crab_core::player::Candidate| crab::render_row(c.action,c.score,"");
            let mut arms=vec![];
            for (prior,b) in [("uniform",None),("carried",poster.as_deref())] {
                for (name,policy) in [("static",ReplySearch::Static),("counterplay",ReplySearch::Counterplay)] {
                    let mut work=Work::default();
                    let start=Instant::now();
                    let choice=net.counterplay_field(&kwg,&klv,&v,field.clone(),seed,until,rounds,&workers,
                        &mut work,Some(PublicReplies{policy,belief:b}))?;
                    ensure!(choice.rounds==rounds && choice.candidates.iter().all(|c|c.samples==rounds));
                    arms.push(serde_json::json!({"prior":prior,"policy":name,"worlds":rounds,
                        "value_rows":work.reply_rows,"elapsed_ms":start.elapsed().as_millis(),
                        "ranked":choice.candidates.iter().map(|c|(render(c),c.mean)).collect::<Vec<_>>()}));
                }
            }
            println!("{}",serde_json::json!({"position":[m.seed,leg as u64,ply as u64],"seed":seed,
                "bag":obs.bag_size,"legal":moves.len(),"actions":field.iter().map(render).collect::<Vec<_>>(),
                "racks":poster.as_ref().map(|p|p.racks),"arms":arms}));
            return Ok(());
        }
        if mode == "one-witness" {
            ensure!(obs.bag_size == 1, "one-witness requires a bag-one position");
            let (row, proof_time) = match tail {
                [row] => (row, None),
                [row, flag, ms] if flag == "--wdl-ms" => {
                    let ms: u64 = ms.parse()?;
                    ensure!(ms > 0, "positive WDL proof budget required");
                    (row, Some(Duration::from_millis(ms)))
                }
                _ => anyhow::bail!("expected quoted action row and optional --wdl-ms N"),
            };
            let leaves = crab_core::klv::Klv::from_bytes(&fs::read(leaves)?).map_err(anyhow::Error::msg)?;
            let mv = action(row, &obs.public.board, false)?;
            let children = clock_replay::last_draw_children(&kwg, &obs, &[mv], Some(&leaves), proof_time)?;
            println!("{}", serde_json::to_string(&children)?);
            return Ok(());
        }
        let plain_deep = matches!(mode.as_str(), "deep-kept-turn" | "counterplay-turn" | "counterplay-uniform-turn" | "deep-boundary-turn" | "deep-seat-draws-turn" | "deep-nested-turn" | "deep-drain-proof-turn" | "deep-depletion-turn" | "deep-turn" | "deep-last-draw-turn" | "deep-finite-turn");
        let (checkpoints, extra) = if plain_deep {
            (None, tail)
        } else {
            let (path, flags) = tail.split_first().context("missing checkpoint")?;
            (Some(PathBuf::from(path)), flags)
        };
        let (worlds, worker_override) = match extra {
            [] => (None, None),
            [flag, n] if flag == "--threads" => (None, Some(n)),
            [count] if matches!(mode.as_str(), "deep-kept-turn" | "counterplay-turn" | "counterplay-uniform-turn" | "deep-boundary-turn" | "deep-seat-draws-turn" | "deep-nested-turn" | "deep-drain-proof-turn" | "deep-depletion-turn" | "deep-turn" | "deep-state-turn" | "deep-joint-turn" | "deep-axial-turn" | "trajectory-turn" | "reply-backup-turn" | "move-value-turn" | "distribution-turn" | "deep-admission-turn" | "searched-policy-turn" | "cached-response-turn" | "integrated-turn" | "reply-turn" | "reply-expect-turn" | "crab-q50k-four-turn" | "crab-searched-root-turn") => (Some(count), None),
            [count, n] if matches!(mode.as_str(), "integrated-turn" | "deep-kept-turn" | "counterplay-turn" | "counterplay-uniform-turn" | "deep-boundary-turn" | "deep-seat-draws-turn" | "deep-nested-turn" | "deep-drain-proof-turn" | "deep-depletion-turn" | "deep-turn" | "deep-state-turn" | "deep-joint-turn" | "deep-axial-turn" | "trajectory-turn" | "reply-backup-turn" | "move-value-turn" | "distribution-turn" | "deep-admission-turn" | "searched-policy-turn" | "cached-response-turn") => (Some(count), Some(n)),
            _ => anyhow::bail!("expected --threads N for a timed replay or a supported fixed-world budget"),
        };
        ensure!(turn.bag_count > 1 || (plain_deep && worlds.is_none()) || mode.starts_with("crab-q50k-") || mode=="crab-searched-root-turn", "this replay mode requires a midgame searched turn");
        let threads = if strong_mode(&m.args[10]) { strong_threads(&m.args[11])?[turn.actor] } else { 1 };
        let threads = if let Some(count) = worker_override {
            let n:usize=count.parse()?;
            ensure!((1..=12).contains(&n), "expected 1 to 12 search workers");
            n
        } else { threads };
        let mut actor = if let Some(path) = checkpoints {
            if mode == "deep-joint-turn" {
                crab::Crab::deep_joint(leaves.as_ref(), &path, threads)?
            } else if mode == "deep-state-turn" {
                crab::Crab::deep_state(leaves.as_ref(), &path, threads)?
            } else if mode == "reply-backup-turn" {
                crab::Crab::reply_backup(leaves.as_ref(), &path, threads)?
            } else if mode == "move-value-turn" {
                crab::Crab::move_value(leaves.as_ref(), &path, threads)?
            } else if mode == "distribution-turn" {
                crab::Crab::distribution(leaves.as_ref(), &path, threads)?
            } else if matches!(mode.as_str(), "searched-policy-turn" | "cached-response-turn") {
                crab::Crab::searched_policy(leaves.as_ref(), &path, threads, mode == "cached-response-turn")?
            } else if mode == "deep-admission-turn" {
                crab::Crab::deep_admission(leaves.as_ref(), &path, threads)?
            } else if mode == "trajectory-turn" {
                crab::Crab::trajectory(leaves.as_ref(), &path, threads)?
            } else if mode == "deep-axial-turn" {
                crab::Crab::deep_axial(leaves.as_ref(), &path, threads)?
            } else if mode == "integrated-turn" {
                crab::Crab::integrated(leaves.as_ref(), &path)?
            } else if mode == "crab-searched-root-turn" {
                crab::Crab::searched_root(leaves.as_ref(), &path)?
            } else if matches!(mode.as_str(), "reply-turn" | "reply-expect-turn") {
                crab::Crab::from_reply_pair(leaves.as_ref(), &path, mode == "reply-expect-turn")?
            } else {
                crab::Crab::cpu_q50k(leaves.as_ref(), &path, mode.strip_suffix("-turn").context("CPU replay mode")?)?
            }.configure(threads, false)?
        } else if mode == "deep-turn" && std::env::var("CRAB_REPLAY_PLAYER").is_ok_and(|p| p == "crab-deep-hybrid") {
            // The neural hybrid on the same replay, for fixed-work speed
            // comparisons of root settings such as the rack model. Its
            // finite worlds become whole K4 waves per cut above bag 14 and a
            // branch allowance below.
            deep_variant("crab-deep-hybrid", leaves.as_ref(), threads)?.context("hybrid player")?
        } else {
            crab::Crab::deep(leaves.as_ref(), threads)?
        };
        if mode == "deep-turn" {
            actor.rack_belief = rack_belief.unwrap_or_default()[0];
            if actor.rack_belief.uses_racknet() {
                bind_recorded(&m, &hash(&fs::read(leaves)?), turn.actor)?;
            }
        }
        if mode == "deep-kept-turn" { actor.enable_kept()?; }
        actor.guard_last_draw = matches!(mode.as_str(), "deep-last-draw-turn" | "deep-finite-turn");
        actor.finite_two = mode == "deep-finite-turn";
        actor.seat_draws = mode == "deep-seat-draws-turn";
        actor.midgame_nested = mode == "deep-nested-turn";
        actor.boundary = mode == "deep-boundary-turn";
        if matches!(mode.as_str(),"counterplay-turn" | "counterplay-uniform-turn") {
            actor.counterplay = Some(midgame_prefix::Counterplay::new(mode == "counterplay-turn"));
        }
        actor.depletion_tree = mode == "deep-depletion-turn";
        actor.drain_proof = mode == "deep-drain-proof-turn";
        if let Some(worlds) = worlds { actor.set_replay_worlds(worlds.parse()?)?; }
        let seed = turn_search_seed(&m.players, m.policy_seed.context("missing recorded policy seed")?, ply, turn.actor);
        let cpu_before = cfg!(windows).then(|| cpu_ns(None)).transpose()?;
        let start = Instant::now();
        let allowance = if matches!(mode.as_str(), "deep-kept-turn" | "counterplay-turn" | "counterplay-uniform-turn" | "deep-boundary-turn" | "deep-seat-draws-turn" | "deep-nested-turn" | "deep-drain-proof-turn" | "deep-depletion-turn" | "deep-turn" | "deep-state-turn" | "deep-joint-turn" | "deep-axial-turn" | "trajectory-turn" | "reply-backup-turn" | "move-value-turn" | "distribution-turn" | "deep-admission-turn" | "searched-policy-turn" | "cached-response-turn") && worlds.is_some() {
            Duration::from_secs(600)
        } else {
            Duration::from_millis(budget)
        };
        let row = actor.choose(&kwg, &obs, "mc", start + allowance, seed);
        let elapsed = start.elapsed();
        let cpu = if let Some(before) = cpu_before {
            let seconds = (cpu_ns(None)? - before) as f64 * 1e-9;
            format!(" cpu_ms={:.1} mean_cores={:.2}", seconds * 1000., seconds / elapsed.as_secs_f64())
        } else {
            String::new()
        };
        let (mv, score) = action(&row, &obs.public.board, false)?;
        ensure!(state.play(mv, |w| kwg.contains_word(w)) == Ok(score), "actor returned an invalid move");
        println!("seed={} leg={leg} ply={ply} threads={threads} budget_ms={budget}{cpu} elapsed_ms={:.2} {row}",
            m.seed, elapsed.as_secs_f64() * 1000.0);
        return Ok(());
    }
    #[cfg(feature = "searched-forks")]
    if args.first().is_some_and(|m| m == "searched-gap") {
        return searched_gap::run(&args[1..]);
    }
    #[cfg(feature = "searched-forks")]
    if args.first().is_some_and(|m| m == "pass-bound") {
        return pass_bound::run(&args[1..]);
    }
    #[cfg(feature = "joint-data")]
    if let [mode, kwg, klv, alternate, pair, proposals, worlds] = args.as_slice()
        && mode == "clock-grade"
    {
        return clock_grade::run(kwg, klv, alternate, pair, proposals, worlds.parse()?);
    }
    #[cfg(feature = "joint-data")]
    if let [mode, kwg, klv, pairs @ ..] = args.as_slice()
        && mode == "archive-grade" && !pairs.is_empty()
    {
        return archive_grade::run(kwg, klv, pairs);
    }
    if let [mode, kwg, out, min_bag, pairs @ ..] = args.as_slice()
        && mode == "preranker-extract" && !pairs.is_empty()
    {
        return preranker_fit::extract(kwg, out, min_bag.parse()?, pairs);
    }
    if let [mode, dir, out] = args.as_slice()
        && mode == "preranker-wide"
    {
        return preranker_fit::wide(dir, out);
    }
    if let [mode, kwg, klv, out, width, lists @ ..] = args.as_slice()
        && mode == "preranker-fit" && !lists.is_empty()
    {
        return preranker_fit::fit(kwg, klv, out, width.parse()?, lists);
    }
    if let [mode, kwg, klv, net, pairs @ ..] = args.as_slice()
        && matches!(mode.as_str(), "archive-admission" | "archive-horizons") && !pairs.is_empty()
    {
        return admission_replay::run(kwg, klv, net, pairs, mode == "archive-horizons");
    }
    if let [mode, kwg, klv, pairs @ ..] = args.as_slice()
        && mode == "archive-opportunities" && !pairs.is_empty()
    {
        return opportunities::run(kwg, klv, pairs);
    }
    if let [mode, kwg, rest @ ..] = args.as_slice()
        && mode == "endgame-export"
    {
        return endgame_export::run(kwg, rest);
    }
    if let [mode, kwg, ms, pairs @ ..] = args.as_slice()
        && matches!(mode.as_str(), "endgame-replay" | "endgame-match-replay") && !pairs.is_empty()
    {
        return endgame_replay::run(kwg, ms.parse()?, pairs, mode == "endgame-match-replay");
    }
    if let [mode, kwg, klv, ms, pairs @ ..] = args.as_slice()
        && matches!(mode.as_str(), "last-draw-replay" | "endgame-policy-replay") && !pairs.is_empty()
    {
        return late_replay::run(kwg, klv, ms.parse()?, pairs, mode == "last-draw-replay");
    }
    #[cfg(feature = "searched-reply")]
    if args.first().is_some_and(|m| m == "searched-union") {
        return searched_union::run(&args[1..]);
    }
    if args.first().is_some_and(|mode| mode=="paired-search") { return warm::paired_search(&args[1..]); }
    if args.first().is_some_and(|mode| mode=="counterfactual") { return counterfactual::run(&args[1..]); }
    if args.first().is_some_and(|s| s == "warm-audit") {
        return warm::audit(&args[1..]);
    }
    #[cfg(feature = "training-data")]
    if args.first().is_some_and(|m| matches!(m.as_str(), "magpie-cohort" | "magpie-cgp-audit")) {
        return warm::magpie_cgp::run(&args);
    }
    if args.first().is_some_and(|mode| matches!(mode.as_str(), "warm-mixed" | "warm-generate" | "warm-checkpoint" | "warm-teachers" | "warm-searched")) {
        return warm::run(&args);
    }
    if let [mode, manifest, kwg, output, pairs @ ..] = args.as_slice()
        && mode == "training-rows"
        && !pairs.is_empty()
    {
        return labels::training_rows(manifest, kwg, output, pairs);
    }
    if let [mode, manifest, arena, kwg, output] = args.as_slice()
        && mode == "labels"
    {
        return labels::export(manifest, arena, kwg, output);
    }
    if let [mode, kwg, klv, racks, threads, pairs @ ..] = args.as_slice()
        && mode == "belief-eval" && !pairs.is_empty()
    {
        return belief::eval(kwg, klv, racks, threads, pairs);
    }
    if args.first().is_some_and(|s| s == "racknet-export") {
        return rack_recovery::export_keeps(&args[1..]);
    }
    if args.first().is_some_and(|s| s == "rack-recovery") {
        return rack_recovery::run(&args[1..]);
    }
    #[cfg(all(feature="spatial",feature="training-data"))]
    if args.first().is_some_and(|s| s == "late-posterior") {
        return late_posterior::run(&args[1..]);
    }
    #[cfg(feature = "spatial")]
    if args.first().is_some_and(|s| s == "rack-recovery-net") {
        return rack_recovery_net::run(&args[1..]);
    }
    if let [mode, pairs @ ..] = args.as_slice()
        && mode == "belief-overhead" && !pairs.is_empty()
    {
        return belief::overhead(pairs);
    }
    if args.first().is_some_and(|s| s == "headroom") {
        return headroom::run(&args[1..]);
    }
    if let [mode, path] = args.as_slice()
        && mode == "headroom-summary"
    {
        return headroom::summary(std::path::Path::new(path));
    }
    headroom::pin_worker()?;
    ensure!(
        matches!(args.as_slice(),[mode,..] if mode=="run" && (args.len()==11 || args.len()==12 || args.len()==13 && strong_mode(&args[10])) || matches!(mode.as_str(),"replay"|"gate") && args.len()==3),
        "run RECORD KWG SEED CLOCK_MS ENGINE1 EXE1 ENGINE2 EXE2 MAGPIE_DATA static|full|phase [CAP_MS|hard:CAP_MS] or strong|strong-simlate|strong-peg-guard|strong-hybrid THREADS [CAP_MS|hard:CAP_MS] | replay RECORD KWG | gate ROOT KWG"
    );
    let bytes = fs::read(&args[2])?;
    let lexicon = Kwg::from_bytes(&bytes).map_err(anyhow::Error::msg)?;
    let kwg_sha256 = hash(&bytes);
    if args[0] == "gate" {
        return gate::verify(&args[1], &lexicon, &kwg_sha256);
    }
    if args[0] == "replay" {
        let m: Match = serde_json::from_slice(&fs::read(&args[1])?)?;
        ensure!(
            m.games.len() == 2 && m.kwg_sha256 == kwg_sha256,
            "pair or KWG mismatch"
        );
        for (leg, g) in m.games.iter().enumerate() {
            game(&m, leg, &lexicon, None, Some(g))?;
        }
        println!("Verified both games");
        return Ok(());
    }
    let players = [args[5].clone(), args[7].clone()];
    if let Some(modes) = rack_belief {
        for (name, mode) in players.iter().zip(modes) {
            ensure!(mode == crab_core::belief::RackBelief::Uniform ||
                (args[10] != "static" && matches!(name.as_str(), "crab-deep" | "crab-deep-v2" | "crab-deep-hybrid")),
                "nonuniform rack belief requires searched crab-deep, crab-deep-v2 or crab-deep-hybrid");
        }
    }
    ensure!(
        players
            .iter()
            .all(|p| matches!(p.as_str(), "crab-rack-prior" | "crab-rack-native" | "crab-searched-root" | "crab-q50k-four" | "crab-deep" | "crab-deep-kept" | "crab-counterplay" | "crab-counterplay-uniform" | "crab-deep-boundary" | "crab-deep-seat-draws" | "crab-deep-nested" | "crab-deep-drain-proof" | "crab-deep-depletion" | "crab-deep-refills" | "crab-deep-finite" | "crab-deep-certified" | "crab-deep-v2" | "crab-deep-refill-search" | "crab-deep-pass-replies" | "crab-deep-last-draw" | "crab-deep-state" | "crab-deep-joint" | "crab-deep-spatial-leaf" | "crab-deep-hybrid" | "crab-deep-axial" | "crab-afterfield" | "crab-afterfield-nested" | "crab-afterfield-terminal" | "crab-afterfield-cutoff" | "crab-afterfield-counterplay" | "crab-trajectory" | "crab-reply-backup" | "crab-move-value" | "crab-distribution" | "crab-deep-admission" | "crab-searched-policy" | "crab-cached-response" | "crab-integrated" | "crab-q50k-spread" | "crab-q50k-expect" | "crab-q50k-state" | "crab-q50k-peg" | "magpie" | "macondo" | "macondo-siu" | "macondo-ml" | "crab" | "crab-belief" | "crab-gpu" | "crab-gpu-wdl" | "crab-gpu-match" | "crab-gpu-reply" | "crab-gpu-reply-expect"))
            && (matches!(args[10].as_str(), "static" | "full" | "phase") || strong_mode(&args[10])),
        "unsupported settings"
    );
    ensure!(!players.iter().any(|p| p == "macondo-siu") || args[10] == "strong",
            "macondo-siu requires strong (SIU go auto)");
    ensure!(!players.iter().any(|p| p == "macondo-ml") || args[10] == "strong-hybrid",
            "macondo-ml requires strong-hybrid late search");
    ensure!(args[10] != "static" || !players.iter().any(|p| p.starts_with("crab-q50k-") || matches!(p.as_str(), "crab-rack-prior" | "crab-rack-native" | "crab-integrated" | "crab-deep" | "crab-deep-kept" | "crab-counterplay" | "crab-counterplay-uniform" | "crab-deep-boundary" | "crab-deep-seat-draws" | "crab-deep-nested" | "crab-deep-drain-proof" | "crab-deep-depletion" | "crab-deep-refills" | "crab-deep-finite" | "crab-deep-certified" | "crab-deep-v2" | "crab-deep-refill-search" | "crab-deep-pass-replies" | "crab-deep-last-draw" | "crab-deep-state" | "crab-deep-joint" | "crab-deep-spatial-leaf" | "crab-deep-hybrid" | "crab-deep-axial" | "crab-afterfield" | "crab-afterfield-nested" | "crab-afterfield-terminal" | "crab-afterfield-cutoff" | "crab-afterfield-counterplay" | "crab-trajectory" | "crab-reply-backup" | "crab-move-value" | "crab-distribution" | "crab-deep-admission" | "crab-searched-policy" | "crab-cached-response" | "crab-searched-root")), "selected actor requires searched play");
    if args[10] != "static" && players.iter().any(|p| p.starts_with("crab")) {
        lexicon.word_map();
    }
    let e = Engines {
        exe: [fs::canonicalize(&args[6])?, fs::canonicalize(&args[8])?],
        data: std::path::absolute(&args[9])?,
        dir: tempfile::tempdir()?,
    };
    let read_clock = |s: &str| -> Result<u64> {
        s.parse::<u64>()?
            .checked_mul(1_000_000)
            .filter(|&n| n > 0)
            .context("invalid clock")
    };
    let (clock_a, clock_b) = args[4]
        .split_once('/')
        .map_or((args[4].as_str(), None), |(a, b)| (a, Some(b)));
    let clock_ns = read_clock(clock_a)?;
    let strong = strong_mode(&args[10]);
    if args[10] == "strong-simlate" {
        ensure!(players.iter().any(|p| p == "magpie"), "strong-simlate requires MAGPIE");
    }
    if strong {
        strong_threads(
            args.get(11)
                .context("strong requires THREADS or THREADS1/THREADS2")?,
        )?;
    }
    let cap_ms = args
        .get(if strong { 12 } else { 11 })
        .map(|s| s.strip_prefix("hard:").unwrap_or(s).parse::<u64>())
        .transpose()?;
    ensure!(
        cap_ms.is_none_or(|v| v > 0 && args[10] != "static"),
        "cap must be positive and apply to search"
    );
    let clock_players = |name: &str| -> Result<Option<[bool; 2]>> {
        let enabled = match env::var(name) {
            Err(env::VarError::NotPresent) => return Ok(None),
            Ok(value) => match value.as_str() {
                "1" => [true, false], "2" => [false, true], "both" => [true, true],
                _ => anyhow::bail!("{name} expects player 1, 2, or both"),
            },
            Err(e) => return Err(e.into()),
        };
        ensure!(args[10] != "static" && enabled.iter().zip(&players)
            .all(|(&on, player)| !on || player.starts_with("crab")),
            "{name} applies to searched Crab players only");
        Ok(Some(enabled))
    };
    let crab_clock_v1 = clock_players("CRAB_CLOCK_V1")?;
    let crab_clock_v2 = clock_players("CRAB_CLOCK_V2")?;
    if args.last().is_some_and(|arg| arg.starts_with("hard:")) {
        ensure!(crab_clock_v1.is_none() && crab_clock_v2.is_none(),
            "hard turn clocks cannot use a game-clock allocator");
    }
    if let (Some(old), Some(new)) = (crab_clock_v1, crab_clock_v2) {
        ensure!(!(0..2).any(|i| old[i] && new[i]), "select one clock per player");
    }
    let builds_sha256 = [hash(&fs::read(&e.exe[0])?), hash(&fs::read(&e.exe[1])?)];
    // A searched Crab seat's "build" is its KLV2 file: V2 runs only when the
    // weights were trained on this KWG and that KLV2.
    let mut racknet = [None, None];
    for (seat, mode) in rack_belief.unwrap_or_default().into_iter().enumerate() {
        if mode.uses_racknet() {
            racknet[seat] = Some(bind_racknet(&kwg_sha256, &builds_sha256[seat], seat)?);
        }
    }
    let racknet = racknet.iter().any(Option::is_some).then_some(racknet);
    let mut m = Match {
        rack_belief,
        racknet,
        crab_clock_v1,
        crab_clock_v2,
        cap_ms,
        seed: args[3].parse()?,
        policy_seed: new_policy_seed(&players)?,
        clock_ns,
        second_clock_ns: clock_b.map(read_clock).transpose()?,
        players,
        crab_exe_sha256: if args[5].starts_with("crab") || args[7].starts_with("crab") {
            Some(hash(&fs::read(env::current_exe()?)?))
        } else {
            None
        },
        builds_sha256,
        kwg_sha256,
        args: args.clone(),
        games: Vec::new(),
    };
    for leg in 0..2 {
        let g = game(&m, leg, &lexicon, Some(&e), None)?;
        println!(
            "seats {:?}, scores {:?}, {} turns, expired {:?}, {:.3}s",
            g.seats,
            g.score,
            g.turns.len(),
            g.expired_actor,
            g.wall_ns as f64 / 1e9
        );
        game(&m, leg, &lexicon, None, Some(&g))?;
        m.games.push(g);
    }
    let dest = std::path::Path::new(&args[1]);
    let mut tmp = tempfile::NamedTempFile::new_in(
        dest.parent()
            .filter(|p| !p.as_os_str().is_empty())
            .unwrap_or(std::path::Path::new(".")),
    )?;
    tmp.write_all(&serde_json::to_vec_pretty(&m)?)?;
    tmp.as_file().sync_all()?;
    tmp.persist_noclobber(dest)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The default a registration pins: what plain `bayesian` parses to.
    #[test]
    fn rack_model_defaults_name_what_bayesian_means() {
        let t = rack_model_defaults()["bayesian"]["temperature"].as_f64().unwrap() as f32;
        assert_eq!("bayesian".parse::<crab_core::belief::RackBelief>().unwrap(), crab_core::belief::RackBelief::BayesianSnis(t));
        assert_eq!(format!("bayesian:{t}").parse::<crab_core::belief::RackBelief>().unwrap(),
                   crab_core::belief::RackBelief::BayesianSnis(t));
    }

    /// Each turn carries the engine's own readable flag; a
    /// record from before it loads with none and writes none.
    #[test]
    fn a_turn_records_whether_its_root_is_readable() {
        let old = r#"{"actor":0,"cgp":"x","racks":["A",""],"bag_count":40,"elapsed_ns":1,"row":"8H A 2"}"#;
        let t: Turn = serde_json::from_str(old).unwrap();
        assert_eq!(t.readable, None);
        assert!(!serde_json::to_string(&t).unwrap().contains("readable"));
        assert_eq!(t.belief_used, None);
        let flagged = Turn { readable: Some(true), belief_used: Some(false), ..t };
        let back: Turn = serde_json::from_str(&serde_json::to_string(&flagged).unwrap()).unwrap();
        assert_eq!((back.readable, back.belief_used), (Some(true), Some(false)));
    }

    /// A replay or fork on another V2 asset is refused.
    #[test]
    fn a_replay_binds_the_racknet_its_record_ran() {
        let ran = [Some("v2 crab-racknet-v2.bin sha256:fba37bfe8056 alpha 0.5".to_string()), None];
        assert!(same_racknet(Some(&ran), 0, ran[0].as_deref().unwrap()).is_ok());
        let e = same_racknet(Some(&ran), 0, "v2 other.bin sha256:000000000000 alpha 0.5").unwrap_err();
        assert!(format!("{e}").contains("the record ran v2 crab-racknet-v2.bin"), "{e}");
        assert!(same_racknet(Some(&ran), 0, "v1 built-in").is_err());
        // A seat the record did not bind, or a record from before the field, has nothing to compare.
        assert!(same_racknet(Some(&ran), 1, "v1 built-in").is_ok());
        assert!(same_racknet(None, 0, "v1 built-in").is_ok());
    }

    /// Missing weights end every arena command with exit 4,
    /// not anyhow's 1. Each row runs the command's own entry point on a
    /// request that names a model file that is not there.
    #[test]
    fn missing_weights_exit_4_in_every_arena_command() {
        let dir = std::env::temp_dir().join(format!("crab-arena-no-weights-{}", std::process::id()));
        fs::create_dir_all(&dir).unwrap();
        let missing = dir.join("missing-model.bin");
        let mut rows: Vec<(&str, Result<()>)> = Vec::new();
        // The clocked match (and its mirror) build seats here, with a
        // per-seat model or CRAB_SPATIAL_LEAF_MODEL. Without a device the
        // GPU refusal comes first, with it the missing file: exit 4 either way.
        rows.push(("clocked match", deep_variant_allowing("crab-deep-hybrid", &dir.join("unused.klv2"), 1, Some(&missing), false).map(|_| ())));
        #[cfg(feature = "stage2")]
        {
            let actor = |sha: &str, policy: u64| serde_json::json!({"player":"crab-deep-spatial-leaf","late_nodes":4096,
                "policy_seed":policy,"model":{"path":missing,"sha256":sha}});
            let pair = dir.join("pair.json");
            fs::write(&pair, serde_json::to_vec(&serde_json::json!({"schema":"crab-fixed-pair-v1","seed":7,
                "kwg":{"path":"k","sha256":"k"},"klv":{"path":"l","sha256":"l"},"workers":3,
                "shared_late":"native-1024-bag2-7/v2-fixed-nodes-bag0-1",
                "actors":[actor(&"b".repeat(64),11),actor(&"a".repeat(64),12)]})).unwrap()).unwrap();
            let out = dir.join("pair-out.json").display().to_string();
            rows.push(("fixed-pair", fixed_pair::run(&[pair.display().to_string(), out], false)));
            let asset = |p: &str| serde_json::json!({"path":dir.join(p),"sha256":"0".repeat(64)});
            let ruler = dir.join("ruler.json");
            fs::write(&ruler, serde_json::to_vec(&serde_json::json!({"schema":"crab-decision-ruler-v1",
                "panel":asset("panel.json"),"kwg":asset("k"),"klv":asset("l"),
                "candidate":{"model":{"path":missing,"sha256":"0".repeat(64)}},
                "control":{"model":{"path":missing,"sha256":"0".repeat(64)}},
                "cache":dir.join("cache")})).unwrap()).unwrap();
            rows.push(("decision-ruler", decision_ruler::run(&["compare".into(), ruler.display().to_string(), dir.join("ruler-out").display().to_string()])));
            // decision-ruler move-choice: a nomination's model.
            let choice = dir.join("choice.json");
            fs::write(&choice, serde_json::to_vec(&serde_json::json!({"kwg":asset("k"),"klv":asset("l"),"workers":1,
                "task":"nominate","jobs":[],"model":{"path":missing,"sha256":"0".repeat(64)},"in_flight":1})).unwrap()).unwrap();
            rows.push(("decision-ruler move-choice", decision_ruler::run(&["move-choice".into(), choice.display().to_string(), dir.join("choice-out.json").display().to_string()])));
            // fixed-pair-batch: a job's actor model.
            let manifest = dir.join("batch.json");
            fs::write(&manifest, serde_json::to_vec(&serde_json::json!({"games_in_flight":1,
                "jobs":[{"request":pair,"output":dir.join("batch-pair-out.json")}]})).unwrap()).unwrap();
            rows.push(("fixed-pair-batch", fixed_pair::batch::run(&[manifest.display().to_string(), dir.join("serving.json").display().to_string()])));
            // fixed-pair: a neural actor that names no model.
            let modelless = dir.join("pair-no-model.json");
            let bare = |policy: u64| serde_json::json!({"player":"crab-deep-spatial-leaf","late_nodes":4096,"policy_seed":policy});
            fs::write(&modelless, serde_json::to_vec(&serde_json::json!({"schema":"crab-fixed-pair-v1","seed":7,
                "kwg":{"path":"k","sha256":"k"},"klv":{"path":"l","sha256":"l"},"workers":3,
                "shared_late":"native-1024-bag2-7/v2-fixed-nodes-bag0-1",
                "actors":[bare(11),bare(12)]})).unwrap()).unwrap();
            rows.push(("fixed-pair, no model", fixed_pair::run(&[modelless.display().to_string(), dir.join("pair-no-model-out.json").display().to_string()], false)));
        }
        let _ = fs::remove_dir_all(&dir);
        let report = rows.iter().map(|(n, r)| format!("{n}: {:?}", r.as_ref().err())).collect::<Vec<_>>().join("\n");
        for (name, row) in &rows {
            let e = row.as_ref().map(|_| ()).expect_err(name);
            assert_eq!(arena_exit_code(e), 4, "{name}\n{report}");
            assert!(format!("{e:#}").starts_with("x-crab-weights-unavailable"), "{name}\n{report}");
        }
        // Context added on the way up keeps the code; any other error is 1.
        let wrapped = anyhow::Error::from(crab_arena::weights::Unavailable("x".into())).context("while seating player 1");
        assert_eq!(arena_exit_code(&wrapped), 4);
        assert_eq!(arena_exit_code(&anyhow!("something broke")), 1);
    }

    #[test]
    fn player2_model_reaches_player2_hybrid_only() -> Result<()> {
        let hybrid = "crab-deep-hybrid";
        let fit = || Some(std::ffi::OsString::from("fit.bin"));
        // Unset: both players load CRAB_SPATIAL_LEAF_MODEL, as before.
        assert_eq!(seat_model_from(None, 0, hybrid)?, None);
        assert_eq!(seat_model_from(None, 1, hybrid)?, None);
        assert_eq!(seat_model_from(None, 1, "crab-deep-v2")?, None);
        // Set: player 2's hybrid takes it, player 1 keeps the shared model.
        assert_eq!(seat_model_from(fit(), 0, hybrid)?, None);
        assert_eq!(seat_model_from(fit(), 1, hybrid)?, Some(PathBuf::from("fit.bin")));
        assert_eq!(seat_model_from(fit(), 0, "crab-deep-v2")?, None);
        // A model for a player that cannot use it is refused, never ignored.
        assert!(seat_model_from(fit(), 1, "crab-deep-v2").is_err());
        assert!(seat_model_from(fit(), 1, "crab-deep-spatial-leaf").is_err());
        Ok(())
    }

    #[test]
    #[ignore = "requires CRAB_KWG and CRAB_KLV"]
    fn gate1_stock_upper_bag_zero_work_still_reports_rounds() -> Result<()> {
        let kwg = Kwg::from_bytes(&fs::read(env::var("CRAB_KWG")?)?).map_err(anyhow::Error::msg)?;
        let klv = PathBuf::from(env::var("CRAB_KLV")?);
        let actor = deep_variant("crab-deep-v2", &klv, 1)?.context("missing stock D6")?;
        let recorded: Match = serde_json::from_str(include_str!("../fixtures/search42.json"))?;
        let game = Referee::new(recorded.seed);
        let obs = game.observation(Seat::First);
        ensure!(obs.bag_size >= 8);
        let row = actor.choose(&kwg, &obs, "mc", Instant::now(), 17);
        ensure!(row.split(|c: char| c.is_ascii_whitespace() || c == '[' || c == ']')
            .any(|token| token == "crab-rounds=0"), "unexpected control trace: {row}");
        Ok(())
    }

    #[test]
    fn matched_turn_seed_follows_ply_across_swapped_actors() {
        let players = ["crab-q50k-expect".to_owned(), "crab-q50k-spread".to_owned()];
        let archived = ["crab-gpu".to_owned(), "crab-v0".to_owned()];
        let pair_seed = u64::MAX - 17;
        for ply in 0..30 {
            let first_actor = ply % 2;
            let swapped_actor = 1 - first_actor;
            let expected = pair_seed ^ (ply as u64 * 2);
            assert_eq!(turn_search_seed(&players, pair_seed, ply, first_actor), expected);
            assert_eq!(turn_search_seed(&players, pair_seed, ply, swapped_actor), expected);
            assert_eq!(turn_search_seed(&archived, pair_seed, ply, swapped_actor), expected ^ swapped_actor as u64);
        }
    }

    #[test]
    #[ignore = "requires pinned executables and NWL23 data in CRAB_ENGINE_DIR"]
    fn inference_after_dautie() -> Result<()> {
        headroom::pin_worker()?;
        let dir = PathBuf::from(env::var("CRAB_ENGINE_DIR")?);
        let mut board = [None; 225];
        let mut unseen = crab_core::referee::DISTRIBUTION;
        let mut put = |square: usize, c: u8| {
            let tile = Tile {
                letter: c - b'A',
                blank: false,
            };
            board[square] = Some(tile);
            unseen[usize::from(tile.letter)] -= 1;
            Placed {
                square: square as u8,
                tile,
            }
        };
        for (i, &c) in b"OVOID".iter().enumerate() {
            put(7 * 15 + 7 + i, c);
        }
        let placed: Vec<_> = b"AUTIE"
            .iter()
            .enumerate()
            .map(|(i, &c)| put((8 + i) * 15 + 11, c))
            .collect();
        for c in b"ADELMNO" {
            unseen[(c - b'A') as usize] -= 1;
        }
        let before = format!("{}7OVOID3/{}15", "15/".repeat(7), "15/".repeat(6));
        let prev = Turn {
            actor: 0,
            cgp: format!("{before} PRIVATE/ 0/22 0"),
            racks: Default::default(),
            bag_count: 81,
            elapsed_ns: 0,
            cpu_ns: None,
            dispatch_unix_ms: None,
            budget_ms: None, grant: None,
            row: Some("L9 AUTIE 14".into()), readable: None, belief_used: None,
        };
        let after = "15/15/15/15/15/15/15/7OVOID3/11A3/11U3/11T3/11I3/11E3/15/15 ADELMNO/ 22/14 0";
        for engine in ["macondo", "magpie"] {
            let history = inference_history(
                &prev,
                &board,
                &placed,
                "ADELMNO",
                unseen,
                engine == "macondo",
            )?;
            assert_eq!(history.play, "L8 .AUTIE");
            let tmp = tempfile::tempdir()?;
            let mut native = search::Search::start(
                engine,
                &dir.join(format!("{engine}.exe")),
                &dir.join("data"),
                tmp.path(),
                1,
                true,
            )?;
            let row = native
                .choose(
                    after,
                    76,
                    Some(&history),
                    3300,
                    "mid",
                    Instant::now() + Duration::from_secs(30),
                )?
                .context("probe timeout")?;
            ensure!(row.ends_with("[inferred]"), "no inference: {row}");
            let (a, points) = action(&row, &board, false)?;
            if let Action::Place(tiles) = a {
                ensure!(
                    crab_core::referee::score(&board, &tiles, |_| true)
                        .map_err(anyhow::Error::msg)?
                        == points,
                    "score mismatch"
                );
            }
            println!("{engine} replayed {} and returned {row}", history.play);
        }
        Ok(())
    }

}
