//! Generate complete games on CPU and pack terminal teacher games by replay.
use super::{Match, game_with_observer, hash};
use anyhow::{Result, anyhow, ensure};
use crab_core::{
    Seat,
    klv::Klv,
    movegen::{Action, Kwg},
    player::{View, static_choice},
    referee::{self, Referee, scalar_board},
    warm::{self, Game, Turn},
};
use serde::Serialize;
use serde_json::json;
use std::{
    fs,
    io::{BufWriter, Write},
    path::Path,
    time::Instant,
};

#[cfg(feature = "training-data")]
pub(super) mod magpie_cgp;

fn actor(seat: usize) -> Seat {
    if seat == 0 { Seat::First } else { Seat::Second }
}
fn play(lex: &Kwg, r: &mut Referee, a: Action) -> Result<i32> {
    r.play(
        referee::Action::try_from(a).map_err(anyhow::Error::msg)?,
        |w| lex.contains_word(w),
    )
    .map_err(anyhow::Error::msg)
}
#[derive(Clone, Copy, PartialEq, Eq)]
enum PolicyRng {
    Legacy,
    Observation,
}

impl PolicyRng {
    fn from_source(config: &serde_json::Value, mixed: bool) -> Result<Self> {
        let policy = config["policy"].as_str();
        let version = config.get("policy_rng");
        let names = if mixed {
            ["mixed-cap-v1", "mixed-cap-v2"]
        } else {
            ["checkpoint-spread-v1", "checkpoint-spread-v2"]
        };
        if policy == Some(names[0]) && version.is_none() {
            Ok(Self::Legacy)
        } else if (policy == Some(names[1]) || (mixed && policy == Some("mixed-cap-match-v1")))
            && version.and_then(|v| v.as_str()) == Some("crab-public-fixed-v2")
        {
            Ok(Self::Observation)
        } else {
            anyhow::bail!("unrecognized policy/RNG combination: {policy:?}, {version:?}")
        }
    }

    fn plan(
        self,
        obs: &crab_core::Observation<'_, referee::Public, Vec<referee::Draw>>,
        seed: u64,
        leg: u8,
        ply: u64,
    ) -> (u16, u64) {
        if self == Self::Observation {
            return crab_core::sampling::public_fixed_v2(obs);
        }
        use sha2::{Digest, Sha256};
        let mut h = Sha256::new();
        h.update(b"crab-mixed-cap-v1");
        h.update(seed.to_le_bytes());
        h.update([leg]);
        h.update(ply.to_le_bytes());
        let rounds = if h.finalize()[0] & 3 == 0 { 128 } else { 16 };
        (
            rounds,
            seed ^ (ply * 2 + u64::from(leg)).wrapping_mul(0x9e3779b97f4a7c15),
        )
    }
}

use crab_core::player::FixedObjective;

struct Checkpoints {
    objective: FixedObjective,
    rng: PolicyRng,
    nets: [crab_inference::net2::Net; 2],
    hashes: [String; 2],
    rounds: u64,
    plies: usize,
}

mod paired;
pub(super) mod fixed_judge;
pub(super) use paired::run as paired_search;

fn checkpoint_choice(
    lex: &Kwg,
    klv: &Klv,
    r: &Referee,
    m: &Checkpoints,
    seed: u64,
    leg: u8,
    ply: u64,
) -> crab_core::player::Choice {
    let turn = r.observation(Seat::First).public.turn;
    let obs = r.observation(actor(turn));
    let value = View::of(&obs);
    let view = &value;
    let slot = turn ^ usize::from(leg);
    let moves = crab_core::movegen::generate(lex, &view.board, &[view.rack], obs.bag_size);
    let (_, rollout_seed) = m.rng.plan(&obs, seed, leg, ply);
    searched(
        lex,
        klv,
        &obs,
        view,
        &moves,
        &m.nets[slot],
        m.rounds,
        m.plies,
        m.objective,
        rollout_seed,
    )
}
fn searched(
    lex: &Kwg,
    klv: &Klv,
    obs: &crab_core::Observation<'_, referee::Public, Vec<referee::Draw>>,
    view: &View,
    moves: &[crab_core::movegen::PackedMove],
    net: &crab_inference::net2::Net,
    rounds: u64,
    plies: usize,
    objective: FixedObjective,
    rollout_seed: u64,
) -> crab_core::player::Choice {
    let shortlist = root_shortlist(klv, obs, view, moves, net);
    crab_core::player::search_fixed_scored(
        lex, klv, view, rounds, plies, rollout_seed, shortlist, objective,
    )
}

fn root_shortlist(
    klv: &Klv,
    obs: &crab_core::Observation<'_, referee::Public, Vec<referee::Draw>>,
    view: &View,
    moves: &[crab_core::movegen::PackedMove],
    net: &crab_inference::net2::Net,
) -> Vec<crab_core::player::Candidate> {
    let (_, private) = crab_inference::net2::observe(obs, actor(obs.public.turn));
    let net = crab_inference::net2::Reference::new(net, &view.board, moves);
    let logits = net
        .logits(moves, &view.rack, &private, 0)
        .into_iter()
        .map(|(_, v)| v)
        .collect::<Vec<_>>();
    super::crab::shortlist(klv, &view.rack, moves, &logits, &logits, 16)
}
fn search_record(
    seed: u64,
    leg: u8,
    ply: u64,
    seat: usize,
    moves: &[crab_core::movegen::PackedMove],
    choice: &crab_core::player::Choice,
    objective: FixedObjective,
) -> Result<serde_json::Value> {
    let mut candidates = Vec::with_capacity(choice.candidates.len());
    let mut selected = None;
    for c in &choice.candidates {
        ensure!(
            c.samples == 128 && c.mean.is_finite(),
            "incomplete full candidate"
        );
        let row = moves
            .iter()
            .position(|m| m.action == c.action && m.score == c.score)
            .ok_or_else(|| anyhow!("candidate missing from legal rows"))?;
        let action = match c.action {
            Action::Place(slots) => json!({"place":slots}),
            Action::Exchange(rack) => json!({"exchange":rack}),
            Action::Pass => json!({"pass":true}),
        };
        if c.action == choice.action {
            selected = Some(row);
        }
        let mut record = json!({"row":row,"action":action,"score":c.score,"samples":c.samples});
        match objective {
            FixedObjective::Spread => record["mean_spread"] = json!(c.mean),
            FixedObjective::MatchExpectation | FixedObjective::StateExpectation | FixedObjective::WinCurve { .. } => {
                ensure!(
                    seed_split(seed) == 1 && (0.0..=1.0).contains(&c.mean),
                    "invalid validation match value"
                );
                record["mean_match_points"] = json!(c.mean);
            }
        }
        candidates.push(record);
    }
    let selected_row =
        selected.ok_or_else(|| anyhow!("played move absent from full candidates"))?;
    Ok(
        json!({"seed":seed,"leg":leg,"ply":ply,"seat":seat,"split":seed_split(seed),"legal_count":moves.len(),"selected_row":selected_row,"candidates":candidates}),
    )
}

fn seed_split(seed: u64) -> u8 {
    match seed % 10 {
        8 => 1,
        9 => 2,
        _ => 0,
    }
}

fn generate(
    lex: &Kwg,
    klv: &Klv,
    seed: u64,
    leg: u8,
    models: Option<&Checkpoints>,
    mixed: bool,
    mut capture: Option<&mut Vec<serde_json::Value>>,
    mut judge: Option<&mut fixed_judge::Players>,
) -> Result<Game> {
    let mut r = warm::opening(seed, leg, models.is_none())?;
    let mut turns = Vec::new();
    loop {
        let p = r.observation(Seat::First).public;
        if p.terminal {
            return Ok(Game {
                seed,
                leg,
                split: seed_split(seed),
                final_scores: p.scores.map(|n| n as i16),
                turns,
            });
        }
        let start = judge.as_ref().map(|_| Instant::now());
        let obs = r.observation(actor(p.turn));
        let view = View::of(&obs);
        let mut budget_worlds = 0;
        let mut endgame_exact = false;
        let (action, score, policy) = if let Some(m) = models {
            let slot = p.turn ^ usize::from(leg);
            let ply = turns.len() as u64;
            let (action, score) = if mixed {
                let moves =
                    crab_core::movegen::generate(lex, &view.board, &[view.rack], obs.bag_size);
                if moves.len() == 1 {
                    (moves[0].action, moves[0].score)
                } else if obs.bag_size <= 1 {
                    let choice = crab_core::player::training_endgame::choose_with_moves(
                        lex, klv, &view, 256, &moves,
                    )
                    .map_err(|err| {
                        anyhow::Error::new(err).context(format!(
                            "seed {seed} leg {leg} ply {ply} bag {} legal {}",
                            obs.bag_size,
                            moves.len()
                        ))
                    })?;
                    endgame_exact = choice.exact;
                    (choice.action, choice.score)
                } else {
                    let (worlds, rollout_seed) = m.rng.plan(&obs, seed, leg, ply);
                    budget_worlds = worlds;
                    if let Some(players) = judge.as_deref_mut() {
                        let shortlist = root_shortlist(klv, &obs, &view, &moves, &m.nets[slot]);
                        players.choose(slot, &view, worlds, rollout_seed, shortlist)?
                    } else {
                        let c = searched(
                            lex,
                            klv,
                            &obs,
                            &view,
                            &moves,
                            &m.nets[slot],
                            budget_worlds.into(),
                            2,
                            m.objective,
                            rollout_seed,
                        );
                        ensure!(
                            c.rounds == u64::from(budget_worlds),
                            "incomplete ordinary search"
                        );
                        if budget_worlds == 128
                            && let Some(records) = capture.as_mut()
                        {
                            records.push(search_record(
                                seed,
                                leg,
                                ply,
                                p.turn,
                                &moves,
                                &c,
                                m.objective,
                            )?);
                        }
                        (c.action, c.score)
                    }
                }
            } else {
                let c = checkpoint_choice(lex, klv, &r, m, seed, leg, ply);
                (c.action, c.score)
            };
            (action, score, warm::CHECKPOINT_A + slot as u8)
        } else {
            let c = static_choice(lex, klv, &view);
            (c.action, c.score, warm::KLV)
        };
        if let (Some(players), Some(start)) = (judge.as_deref_mut(), start) {
            players.charge(p.turn ^ usize::from(leg), start.elapsed(), budget_worlds);
        }
        turns.push(Turn {
            budget_worlds,
            policy_eligible: budget_worlds == 128,
            endgame_exact,
            rack: view.rack,
            bag: obs.bag_size as u8,
            scores: view.scores.map(|n| n as i16),
            scoreless: p.scoreless,
            action,
            score: score.try_into()?,
            policy,
        });
        ensure!(
            play(lex, &mut r, action)? == score,
            "KLV raw score mismatch"
        );
    }
}
pub(super) fn scalar(action: &referee::Action) -> Action {
    match action {
        referee::Action::Pass => Action::Pass,
        referee::Action::Exchange(r) => Action::Exchange(*r),
        referee::Action::Place(ts) => {
            let mut slots = [0; 7];
            for (s, t) in slots.iter_mut().zip(ts) {
                *s = ((u16::from(t.square) + 1) << 6)
                    | (u16::from(t.tile.blank) << 5)
                    | u16::from(t.tile.letter)
            }
            slots[..ts.len()].sort_unstable();
            Action::Place(slots)
        }
    }
}
fn teachers(m: &Match, split: u8, lex: &Kwg) -> Result<Vec<Game>> {
    ensure!(m.games.len() == 2, "missing seat-swapped game");
    let mut games = Vec::new();
    for (leg, game) in m.games.iter().enumerate() {
        ensure!(game.expired_actor.is_none(), "teacher game clock expired");
        let mut turns = Vec::new();
        game_with_observer(m, leg, lex, None, Some(game), |obs, a, score| {
            let (p, rack, bag) = (obs.public, obs.own.rack, obs.bag_size);
            let t = &game.turns[turns.len()];
            let backup = t.row.as_deref().unwrap_or("").ends_with("[endgame-no-pv]");
            let policy = match (&m.players[t.actor][..], backup) {
                ("crab", false) => warm::CRAB_V0_SEARCH,
                ("macondo", false) => warm::MACONDO,
                ("magpie", false) => warm::MAGPIE,
                ("macondo", true) => warm::MACONDO_BACKUP,
                ("magpie", true) => warm::MAGPIE_BACKUP,
                _ => return Err(anyhow!("unknown native teacher")),
            };
            turns.push(Turn {
                budget_worlds: 0,
                policy_eligible: false,
                endgame_exact: false,
                rack,
                bag: bag.try_into()?,
                scores: [
                    p.scores[p.turn].try_into()?,
                    p.scores[1 - p.turn].try_into()?,
                ],
                scoreless: p.scoreless,
                action: scalar(a),
                score: score.try_into()?,
                policy,
            });
            Ok(())
        })?;
        games.push(Game {
            seed: m.seed,
            leg: leg as u8,
            split,
            final_scores: game.score.map(|v| v as i16),
            turns,
        })
    }
    Ok(games)
}

#[derive(Serialize)]
struct Shard {
    file: String,
    sha256: String,
    bytes: usize,
    games: usize,
    rows: [usize; 3],
    policies: [usize; 8],
    eligible: [usize; 3],
    #[serde(skip_serializing_if = "Option::is_none")]
    search_sidecar: Option<serde_json::Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    validation_match_points: Option<serde_json::Value>,
    next_place: usize,
    next_pass: usize,
    next_exchange: usize,
    terminal: usize,
}
fn write_shard(
    root: &Path,
    name: String,
    games: Vec<Game>,
    lex: &Kwg,
    paired_racks: bool,
) -> Result<Shard> {
    let mixed = name.starts_with("mixed-");
    let mut temp = tempfile::NamedTempFile::new_in(root)?;
    {
        let mut w = BufWriter::new(temp.as_file_mut());
        w.write_all(if mixed {
            warm::MIXED_MAGIC
        } else {
            warm::MAGIC
        })?;
        for g in &games {
            if mixed {
                g.write_mixed(&mut w)?
            } else {
                g.write(&mut w)?
            }
        }
        w.flush()?;
    }
    let rows = warm::read(temp.path())?;
    let bytes = fs::read(temp.path())?;
    let mut info = Shard {
        file: name.clone(),
        sha256: hash(&bytes),
        bytes: bytes.len(),
        games: games.len(),
        rows: [0; 3],
        policies: [0; 8],
        eligible: [0; 3],
        search_sidecar: None,
        validation_match_points: None,
        next_place: 0,
        next_pass: 0,
        next_exchange: 0,
        terminal: 0,
    };
    let mut input = rows.iter();
    for g in games {
        let mut r = warm::opening(g.seed, g.leg, paired_racks)?;
        for (ply, t) in g.turns.iter().enumerate() {
            let x = input.next().ok_or_else(|| anyhow!("truncated shard"))?;
            let seat = ply % 2;
            let o = r.observation(actor(seat));
            let p = o.public;
            ensure!(
                !p.terminal
                    && p.turn == seat
                    && x.seed == g.seed
                    && x.leg == g.leg
                    && x.split == g.split
                    && x.ply as usize == ply
                    && x.seat as usize == seat,
                "row provenance"
            );
            ensure!(
                x.rack == o.own.rack
                    && x.board == scalar_board(&p.board)
                    && x.bag as usize == o.bag_size
                    && x.scoreless == p.scoreless
                    && x.scores == [p.scores[seat] as i16, p.scores[1 - seat] as i16],
                "actor observation"
            );
            ensure!(
                x.action == t.action
                    && x.policy == t.policy
                    && x.next == g.turns.get(ply + 1).map(|n| n.action),
                "teacher action or next reply"
            );
            let spread = g.final_scores[seat] - g.final_scores[1 - seat];
            ensure!(
                x.spread == spread && x.wdl == spread.signum() as i8,
                "terminal labels"
            );
            ensure!(
                play(lex, &mut r, x.action)? == i32::from(x.score),
                "replayed score"
            );
            if x.policy_eligible {
                info.eligible[x.split as usize] += 1;
            }
            info.rows[x.split as usize] += 1;
            info.policies[x.policy as usize] += 1;
            match x.next {
                None => info.terminal += 1,
                Some(Action::Pass) => info.next_pass += 1,
                Some(Action::Exchange(_)) => info.next_exchange += 1,
                Some(Action::Place(_)) => info.next_place += 1,
            }
        }
        let p = r.observation(Seat::First).public;
        ensure!(
            p.terminal && p.scores == g.final_scores.map(i32::from),
            "terminal score mismatch"
        );
    }
    ensure!(input.next().is_none(), "extra rows");
    temp.persist_noclobber(root.join(name))?;
    Ok(info)
}

fn publish_json(path: &Path, body: &serde_json::Value) -> Result<()> {
    let mut tmp = tempfile::NamedTempFile::new_in(path.parent().unwrap())?;
    serde_json::to_writer_pretty(&mut tmp, body)?;
    tmp.persist_noclobber(path)?;
    Ok(())
}

pub fn run(args: &[String]) -> Result<()> {
    #[cfg(windows)]
    {
        use windows_sys::Win32::System::Threading::{
            BELOW_NORMAL_PRIORITY_CLASS, GetCurrentProcess, SetPriorityClass,
        };
        if unsafe { SetPriorityClass(GetCurrentProcess(), BELOW_NORMAL_PRIORITY_CLASS) } == 0 {
            return Err(std::io::Error::last_os_error().into());
        }
    }
    let (args, replay) = if args.len() >= 3 && args[args.len() - 2] == "--replay-source" {
        let source: serde_json::Value = serde_json::from_slice(&fs::read(args.last().unwrap())?)?;
        ensure!(
            matches!(args[0].as_str(), "warm-mixed" | "warm-checkpoint"),
            "replay requires a checkpoint actor"
        );
        (&args[..args.len() - 2], Some(source))
    } else {
        (args, None)
    };
    let mixed = args[0] == "warm-mixed";
    let requested = args.last().is_some_and(|s| s == "--match-expectation");
    let args = if requested {
        &args[..args.len() - 1]
    } else {
        args
    };
    let match_teacher = requested
        || replay
            .as_ref()
            .is_some_and(|s| s["config"]["policy"] == "mixed-cap-match-v1");
    ensure!(
        !match_teacher || (mixed && args.len() == 9),
        "match expectation requires warm-mixed"
    );
    let start = Instant::now();
    ensure!(
        mixed && args.len() == 9 || args.len() == 7 || args.len() == 4 || args.len() == 11,
        "warm-checkpoint KWG KLV2 OUT FIRST_SEED PAIRS WORKERS NET_A NET_B WORLDS PLIES | warm-generate KWG KLV2 OUT FIRST_SEED PAIRS WORKERS | warm-teachers KWG ARENA_DIR OUT | warm-searched KWG FOUNDATION_DIR OUT"
    );
    let lexbytes = fs::read(&args[1])?;
    let lex = Kwg::from_bytes(&lexbytes).map_err(anyhow::Error::msg)?;
    let kwg_hash = hash(&lexbytes);
    let root = Path::new(&args[3]);
    fs::create_dir(root)?;
    let mut sources = Vec::new();
    let (mut shards, config) = if (args[0] == "warm-generate" && args.len() == 7)
        || (args[0] == "warm-checkpoint" && args.len() == 11)
        || (mixed && args.len() == 9)
    {
        let klvbytes = fs::read(&args[2])?;
        let klv = Klv::from_bytes(&klvbytes).map_err(anyhow::Error::msg)?;
        let first: u64 = args[4].parse()?;
        let seed_count: usize = args[5].parse()?;
        let workers: usize = args[6].parse()?;
        ensure!(
            first >= 1_000_000
                && seed_count > 0
                && workers > 0
                && first.checked_add(seed_count as u64).is_some(),
            "invalid synthetic seed range or workers"
        );
        let models =
            if mixed || args[0] == "warm-checkpoint" {
                let a = fs::read(&args[7])?;
                let b = fs::read(&args[8])?;
                let rounds = if mixed { 16 } else { args[9].parse()? };
                let plies = if mixed { 2 } else { args[10].parse()? };
                ensure!(
                    first >= 3_000_000 && rounds > 0 && plies > 0,
                    "invalid checkpoint seed range or search budget"
                );
                let rng = match &replay {
                    Some(source) => PolicyRng::from_source(&source["config"], mixed)?,
                    None => PolicyRng::Observation,
                };
                let hashes = [hash(&a), hash(&b)];
                if match_teacher {
                    ensure!(
                        hashes.iter().all(|h| h
                            == "172465f36b0b2cbd644995984268a9c5e4c7c0642d9ed2d896fbbc69e8028c4e"),
                        "match teacher requires frozen q50k on both seats"
                    );
                }
                Some(Checkpoints {
                    objective: if match_teacher {
                        FixedObjective::MatchExpectation
                    } else {
                        FixedObjective::Spread
                    },
                    rng,
                    nets: [
                        crab_inference::net2::Net::from_bytes(&a).map_err(anyhow::Error::msg)?,
                        crab_inference::net2::Net::from_bytes(&b).map_err(anyhow::Error::msg)?,
                    ],
                    hashes,
                    rounds,
                    plies,
                })
            } else {
                None
            };
        let mut config = json!({"policy":"Crab static_choice NWL23 KLV2","klv_sha256":hash(&klvbytes),"workers":workers,"first_seed":first,"pairs":seed_count,"split":"seed mod 10: 0..7 train, 8 validation, 9 test"});
        if let Some(m) = &models {
            config["policy"] = (if m.rng == PolicyRng::Legacy {
                "checkpoint-spread-v1"
            } else {
                "checkpoint-spread-v2"
            })
            .into();
            if m.rng == PolicyRng::Observation {
                config["policy_rng"] = "crab-public-fixed-v2".into();
            }
            config["checkpoint_sha256"] = json!(m.hashes);
            config["policy_ids"] = json!([6, 7]);
            config["search"] = json!({"rounds":m.rounds,"continuation_plies":m.plies,"empty_bag":"one known world, up to 40 plies","shortlist":"full union of top 16 policy and top 16 score + KLV2","continuation":"static","sample":"uniform common worlds","threads_per_turn":1});
        }
        if mixed {
            config["policy"] = (if models.as_ref().unwrap().rng == PolicyRng::Legacy {
                "mixed-cap-v1"
            } else {
                "mixed-cap-v2"
            })
            .into();
            config["search"] = json!({"fast_worlds":16,"full_worlds":128,"full_probability":0.25,"plies":2,"endgame_node_cap":256,"wall_guard_ms":100});
        }
        let legs_per_seed = if match_teacher { 1 } else { 2 };
        if match_teacher {
            config.as_object_mut().unwrap().remove("pairs");
            config["seed_count"] = json!(seed_count);
            config["legs_per_seed"] = json!(legs_per_seed);
            config["policy"] = "mixed-cap-match-v1".into();
            config["search"]["objective"] = "match-expectation-v1".into();
            config["search"]["continuation"] = "static".into();
            config["search"]["shortlist"] = "q50k top16 union score+KLV2 top16".into();
        }
        if let Some(source) = &replay {
            ensure!(
                source["kwg_sha256"] == kwg_hash && source["config"] == config,
                "replay resources, range or config differ from source"
            );
        }
        if models.is_some() {
            publish_json(
                &root.join("source.json"),
                &json!({"kwg_sha256":kwg_hash,"config":config}),
            )?;
        }
        let capture = mixed
            && !match_teacher
            && std::env::var_os("CRAB_CAPTURE_FULL_SEARCH").as_deref()
                == Some(std::ffi::OsStr::new("1"));
        let models = models.as_ref();
        let shards = std::thread::scope(|scope| -> Result<Vec<Shard>> {
            let mut handles = Vec::new();
            let klv = &klv;
            let lex = &lex;
            for worker in 0..workers.min(seed_count.div_ceil(16)) {
                handles.push(scope.spawn(move || -> Result<Vec<Shard>> {
                    let mut done = Vec::new();
                    for i in (worker..seed_count.div_ceil(16)).step_by(workers) {
                        let mut games = Vec::new();
                        let mut records=Vec::new();
                        for j in i * 16..((i + 1) * 16).min(seed_count) {
                            let record_search=capture || (match_teacher && seed_split(first+j as u64)==1);
                            for leg in 0..legs_per_seed {
                                for attempt in 1..=3 {
                                    let mut attempt_records=Vec::new();
                                    match generate(lex,klv,first+j as u64,leg,models,mixed,record_search.then_some(&mut attempt_records),None) {
                                        Err(e) if e.is::<crab_core::player::training_endgame::WallAbort>() => { eprintln!("wall abort attempt {attempt}: {e:#}");
                                            if attempt == 3 {
                                                publish_json(&root.join(format!("failed-{i:04}.json")), &json!({"first_seed":first,"batch_index":i,"failed_seed":first+j as u64,"leg":leg,"attempts":attempt,"error":format!("{e:#}")}))?;
                                                return Err(e);
                                            } }
                                        result => {games.push(result?);records.append(&mut attempt_records);break;}
                                    }
                                }
                            }
                        }
                        let mut part=write_shard(
                            root,
                            format!(
                                "{}-{i:04}.crabwarm",
                                if mixed {"mixed"} else if models.is_some() {
                                    "checkpoint"
                                } else {
                                    "klv"
                                }
                            ),
                            games,
                            lex,
                            models.is_none(),
                        )?;
                        if capture {
                            ensure!(records.len()==part.eligible.iter().sum::<usize>(),"full-search decision count mismatch");
                            let name=format!("mixed-{i:04}.search.json");
                            let path=root.join(&name);
                            publish_json(&path,&json!({"schema":"CRABSEARCH1","source_file":part.file,"source_sha256":part.sha256,"decisions":records}))?;
                            part.search_sidecar=Some(json!({"file":name,"sha256":hash(&fs::read(path)?),"decisions":records.len()}));
                        }
                        if match_teacher {
                            ensure!(records.len()==part.eligible[1],"validation match record count mismatch");
                            if !records.is_empty() {
                                let name=format!("mixed-{i:04}.validation-match-points.json");
                                let path=root.join(&name);
                                publish_json(&path,&json!({"schema":"CRABMATCHPOINTS1","units":"acting-player expected match points (0 loss, 0.5 draw, 1 win)","split":"validation","source_file":part.file,"source_sha256":part.sha256,"decision_count":records.len(),"decisions":records}))?;
                                part.validation_match_points=Some(json!({"file":name,"sha256":hash(&fs::read(path)?),"decisions":records.len()}));
                            }
                        }
                        done.push(part);
                    }
                    Ok(done)
                }));
            }
            let mut result = Vec::new();
            for h in handles {
                result.extend(h.join().expect("generation worker panicked")?)
            }
            Ok(result)
        })?;
        (shards, config)
    } else if args[0] == "warm-searched" && args.len() == 4 {
        let mut shards = Vec::new();
        for (series, dir, players, base, range) in [
            ("external", "arena", ["macondo", "magpie"], 1000, 25..100),
            (
                "crab-macondo",
                "crab-search/macondo",
                ["crab", "macondo"],
                40000,
                0..60,
            ),
            (
                "crab-magpie",
                "crab-search/magpie",
                ["crab", "magpie"],
                40000,
                0..60,
            ),
        ] {
            for i in range {
                let name = format!("{dir}/pair-{i:04}.json");
                let raw = fs::read(Path::new(&args[2]).join(&name))?;
                let m: Match = serde_json::from_slice(&raw)?;
                ensure!(
                    m.players == players
                        && m.seed == base + i
                        && m.kwg_sha256 == kwg_hash
                        && m.args.get(10).map(String::as_str) == Some("phase"),
                    "unexpected source {name}"
                );
                let split = if base == 1000 {
                    0
                } else {
                    match m.seed % 10 {
                        8 => 1,
                        9 => 2,
                        _ => 0,
                    }
                };
                let file = format!("{series}-{i:04}.crabwarm");
                sources.push(json!({"file":name,"shard":file,"series":series,"split":split,"seed":m.seed,"sha256":hash(&raw),"players":m.players,"builds_sha256":m.builds_sha256,"crab_exe_sha256":m.crab_exe_sha256,"args":m.args}));
                shards.push(write_shard(
                    root,
                    file,
                    teachers(&m, split, &lex)?,
                    &lex,
                    false,
                )?);
            }
        }
        (
            shards,
            json!({"policy":"recorded searched games","split":"1025..1099 preserved train; Crab-v0 series share seed%10 8 validation, 9 test, others train","policy_names":["static_klv","macondo_search","magpie_search","macondo_backup","magpie_backup","crab_v0_search"]}),
        )
    } else {
        ensure!(
            args[0] == "warm-teachers" && args.len() == 4,
            "invalid warm command"
        );
        let mut shards = Vec::new();
        for pair in 0..25 {
            let name = format!("pair-{pair:04}.json");
            let raw = fs::read(Path::new(&args[2]).join(&name))?;
            let m: Match = serde_json::from_slice(&raw)?;
            ensure!(
                m.seed == 1000 + pair && m.kwg_sha256 == kwg_hash,
                "wrong foundation pair or graph"
            );
            let split = if pair < 20 {
                0
            } else if pair < 23 {
                1
            } else {
                2
            };
            sources.push(json!({"file":name,"sha256":hash(&raw),"seed":m.seed,"players":m.players,"builds_sha256":m.builds_sha256,"settings":m.args.last()}));
            shards.push(write_shard(
                root,
                format!("native-{pair:04}.crabwarm"),
                teachers(&m, split, &lex)?,
                &lex,
                false,
            )?);
        }
        (
            shards,
            json!({"policy":"foundation-v1 native recorded turns","split":"foundation-v1 pair grouping"}),
        )
    };
    shards.sort_by(|a, b| a.file.cmp(&b.file));
    let mut totals = [0usize; 3];
    for shard in &shards {
        for (i, t) in totals.iter_mut().enumerate() {
            *t += shard.rows[i]
        }
    }
    let seconds = start.elapsed().as_secs_f64();
    let games: usize = shards.iter().map(|s| s.games).sum();
    if args[0] == "warm-checkpoint" {
        let files: Vec<_> = shards.iter().map(|s| (&s.file, &s.sha256)).collect();
        publish_json(
            &root.join("cfc3-plan.json"),
            &json!({"files":files,"exclude":[],"first_seed":config["first_seed"]}),
        )?;
    }
    let summary = json!({"schema":if mixed {"CRABWRM2"} else {"CRABWRM1"},"kwg_sha256":kwg_hash,"executable_sha256":hash(&fs::read(std::env::current_exe()?)?),"config":config,"games":games,"rows":totals,"seconds":seconds,"rows_per_second":totals.iter().sum::<usize>() as f64/seconds,"sources":sources,"shards":shards});
    publish_json(&root.join("manifest.json"), &summary)?;
    println!(
        "{} games; train/validation/test rows {:?}; {:.1}s; {:.1} rows/s including shard readback and replay",
        games,
        totals,
        seconds,
        summary["rows_per_second"].as_f64().unwrap()
    );
    Ok(())
}
/// Verify shards before handing them to training, including split membership
/// across manifests and complete replay for both observer seats.
pub fn audit(paths: &[String]) -> Result<()> {
    use serde::Deserialize;
    use std::collections::{BTreeMap, BTreeSet};
    #[derive(Deserialize)]
    struct Index {
        #[serde(default)]
        config: serde_json::Value,
        schema: String,
        kwg_sha256: String,
        games: Option<usize>,
        rows: Option<[usize; 3]>,
        shards: Vec<Entry>,
    }
    #[derive(Deserialize)]
    struct Entry {
        eligible: Option<[usize; 3]>,
        file: String,
        sha256: String,
        games: usize,
        rows: [usize; 3],
    }
    let mut full = std::collections::HashMap::new();
    let mut full_counts = [0usize; 3];
    let mut eligible = std::collections::HashMap::new();
    let (lex, paths) = match paths {
        [flag, graph, rest @ ..] if flag == "--eligible" => {
            let bytes = fs::read(graph)?;
            (
                Some((
                    hash(&bytes),
                    Kwg::from_bytes(&bytes).map_err(anyhow::Error::msg)?,
                )),
                rest,
            )
        }
        _ => (None, paths),
    };
    let mut seen = BTreeSet::new();
    let mut splits = BTreeMap::new();
    let mut rows = [0; 3];
    const POLICY_COUNT: usize = warm::CHECKPOINT_B as usize + 1;
    let mut policies = [0usize; POLICY_COUNT];
    let mut by_split = [[0usize; POLICY_COUNT]; 3];
    let mut pairs = BTreeSet::new();
    let mut independent = BTreeSet::new();
    let mut masked = 0;
    let mut graph = None;
    ensure!(!paths.is_empty(), "warm-audit MANIFEST...");
    for path in paths {
        let path = Path::new(path);
        let index: Index = serde_json::from_slice(&fs::read(path)?)?;
        ensure!(
            matches!(index.schema.as_str(), "CRABWRM1" | "CRABWRM2")
                && graph.get_or_insert(index.kwg_sha256.clone()) == &index.kwg_sha256,
            "schema or lexicon mismatch"
        );
        if let Some((digest, _)) = &lex {
            ensure!(digest == &index.kwg_sha256, "eligibility lexicon mismatch");
        }
        // A lane manifest describes one physical deal and lists its shard totals.
        let lane_role = index.config["policy"].as_str();
        let lane = matches!(lane_role, Some("mixed-cap-lane-v1" | "lane-challenge-v1"));
        let (expected_games, expected_rows) = if lane {
            ensure!(index.schema == "CRABWRM2" && index.shards.len() == 1);
            let shard = &index.shards[0];
            ensure!(shard.games == if lane_role == Some("mixed-cap-lane-v1") { 1 } else { 2 });
            ensure!(index.games.is_none_or(|n| n == shard.games)
                && index.rows.is_none_or(|rows| rows == shard.rows));
            (shard.games, shard.rows)
        } else {
            (index.games.ok_or_else(|| anyhow!("missing game count"))?,
             index.rows.ok_or_else(|| anyhow!("missing row counts"))?)
        };
        let single = matches!(lane_role, Some("mixed-cap-match-v1" | "mixed-cap-lane-v1"));
        let first = index.config[if lane { "seed" } else { "first_seed" }].as_u64();
        if single && !lane {
            ensure!(
                index.schema == "CRABWRM2"
                    && index.config["legs_per_seed"] == 1
                    && index.config["seed_count"] == expected_games
                    && first.is_some(),
                "invalid single-game source"
            );
        }
        let mut count = [0usize; 3];
        let start = seen.len();
        for e in index.shards {
            let shard = path.with_file_name(&e.file);
            let bytes = fs::read(&shard)?;
            ensure!(
                bytes.starts_with(index.schema.as_bytes()),
                "manifest and shard format disagree"
            );
            ensure!(hash(&bytes) == e.sha256, "shard digest: {}", e.file);
            let mut local = [0; 3];
            let mut games = 0;
            let mut local_full = [0usize; 3];
            for seats in warm::read_observers(&shard)?.chunks_exact(2) {
                let x = &seats[0];
                let y = &seats[1];
                ensure!(
                    x.to_move != y.to_move
                        && x.chosen.is_some() == x.to_move
                        && y.chosen.is_some() == y.to_move
                        && x.heatmap == y.heatmap
                        && x.spread == -y.spread,
                    "observer labels"
                );
                if lane {
                    ensure!(Some(x.seed) == first && x.leg < expected_games as u8, "lane deal identity");
                    let turn = if x.to_move { x } else { y };
                    ensure!(turn.policy == warm::CHECKPOINT_A + (turn.seat ^ turn.leg), "lane checkpoint slot");
                    if single {
                        ensure!(matches!(turn.budget_worlds, 0 | 16 | 128)
                            && turn.policy_eligible == (turn.budget_worlds == 128));
                    } else {
                        ensure!(matches!(turn.budget_worlds, 0 | 4) && !turn.policy_eligible);
                    }
                }
                if x.ply == 0 {
                    let key = (x.series, x.seed);
                    if single {
                        ensure!(
                            x.leg == 0
                                && x.split == seed_split(x.seed)
                                && x.seed
                                    .checked_sub(first.unwrap())
                                    .is_some_and(|i| i < expected_games as u64)
                                && !pairs.contains(&key)
                                && independent.insert(key),
                            "invalid single-game seed"
                        );
                    } else {
                        ensure!(
                            !independent.contains(&key),
                            "overlapping pair and single-game seed"
                        );
                        pairs.insert(key);
                    }
                    ensure!(seen.insert((x.series, x.seed, x.leg)), "duplicate game id");
                    ensure!(
                        splits
                            .insert(x.seed, x.split)
                            .is_none_or(|prev| prev == x.split),
                        "split leakage"
                    );
                    games += 1;
                }
                let actor = if x.to_move { x } else { y };
                if actor.policy_eligible {
                    local_full[usize::from(actor.split)] += 1;
                    *full.entry((actor.board, actor.rack)).or_insert(0u8) |= 1 << actor.split;
                }
                if let Some((_, kwg)) = &lex
                    && (index.schema == "CRABWRM1" || actor.policy_eligible)
                {
                    let key = (actor.board, actor.rack);
                    // Three or more held tiles guarantee three different nonempty
                    // exchange multisets (sizes 1, 2, 3) plus pass when eligible.
                    if (actor.bag >= 7 && actor.rack.iter().sum::<u8>() >= 3)
                        || crab_core::movegen::generate(
                            kwg,
                            &actor.board,
                            &[actor.rack],
                            actor.bag.into(),
                        )
                        .len()
                            >= 4
                    {
                        *eligible.entry(key).or_insert(0u8) |= 1 << actor.split;
                    }
                }
                if x.heatmap.is_none() {
                    masked += 1
                }
                by_split[x.split as usize][x.policy as usize] += 1;
                policies[x.policy as usize] += 1;
                local[x.split as usize] += 1;
            }
            ensure!(
                local == e.rows && games == e.games,
                "shard counts: {}",
                e.file
            );
            if index.schema == "CRABWRM2" {
                ensure!(
                    e.eligible == Some(local_full),
                    "full-policy count mismatch: {}",
                    e.file
                );
            }
            for i in 0..3 {
                full_counts[i] += local_full[i];
                count[i] += local[i]
            }
        }
        ensure!(
            count == expected_rows && seen.len() - start == expected_games,
            "manifest counts: {}",
            path.display()
        );
        for i in 0..3 {
            rows[i] += count[i]
        }
    }
    ensure!(
        seen.len() == 2 * pairs.len() + independent.len(),
        "incomplete pairs"
    );
    let mut report = json!({"pair_seeds":splits.len(),"games":seen.len(),"train_validation_test":rows,"observer_rows":2*rows.iter().sum::<usize>(),"series_pairs":pairs.len(),"policy_counts_by_split":by_split,"policy_counts":policies,"pass_or_exchange_heatmaps_masked_per_seat":masked,"group_leaks":0,"kwg_sha256":graph});
    if !independent.is_empty() {
        report["single_game_seeds"] = json!(independent.len());
        report["pair_seeds"] = json!(pairs.iter().map(|k| k.1).collect::<BTreeSet<_>>().len());
    }
    report["full_policy_counts_by_split"] = json!(full_counts);
    report["distinct_full_exclusive_train_validation_test"] =
        json!(std::array::from_fn::<_, 3, _>(|i| full
            .values()
            .filter(|&&bits| bits == 1 << i)
            .count()));
    if lex.is_some() {
        let exclusive: [usize; 3] =
            std::array::from_fn(|i| eligible.values().filter(|&&bits| bits == 1 << i).count());
        report["distinct_eligible_exclusive_train_validation_test"] = json!(exclusive);
        report["eligible_board_racks_shared_across_splits"] = json!(
            eligible
                .values()
                .filter(|bits| bits.count_ones() > 1)
                .count()
        );
    }
    println!("{}", serde_json::to_string_pretty(&report)?);
    Ok(())
}

#[cfg(test)]
mod policy_rng_tests {
    use super::*;

    #[test]
    #[ignore = "requires local NWL23 graph, leave table and checkpoint"]
    fn hidden_deal_does_not_change_searched_candidates() -> Result<()> {
        let resource = |name| -> Result<Vec<u8>> { Ok(fs::read(std::env::var(name)?)?) };
        let lex = Kwg::from_bytes(&resource("CRAB_KWG")?).map_err(anyhow::Error::msg)?;
        let klv = Klv::from_bytes(&resource("CRAB_KLV")?).map_err(anyhow::Error::msg)?;
        let bytes = resource("CRAB_NET")?;
        let net = || crab_inference::net2::Net::from_bytes(&bytes).map_err(anyhow::Error::msg);
        let mut m = Checkpoints {
            objective: FixedObjective::Spread,
            rng: PolicyRng::Observation,
            nets: [net()?, net()?],
            hashes: [String::new(), String::new()],
            rounds: 16,
            plies: 2,
        };
        let own = Referee::new(101).observation(Seat::First).own.rack;
        let mut opponent_a = [0; 27];
        let mut opponent_b = [0; 27];
        opponent_a[4] = 7;
        opponent_b[0] = 7;
        let a = Referee::with_opening_racks([own, opponent_a], 117).map_err(anyhow::Error::msg)?;
        let b = Referee::with_opening_racks([own, opponent_b], 291).map_err(anyhow::Error::msg)?;
        let plan = m.rng.plan(&a.observation(Seat::First), 117, 0, 0);
        assert_eq!(plan, m.rng.plan(&b.observation(Seat::First), 291, 1, 9));
        for rounds in [16, 128] {
            m.rounds = rounds;
            let run = |r, seed| {
                let c = checkpoint_choice(&lex, &klv, r, &m, seed, 0, 0);
                assert_eq!(c.rounds, rounds);
                (
                    c.action,
                    c.score,
                    c.candidates
                        .into_iter()
                        .map(|t| (t.action, t.score, t.samples, t.mean.to_bits()))
                        .collect::<Vec<_>>(),
                )
            };
            assert_eq!(run(&a, 117), run(&b, 291));
        }
        Ok(())
    }
}
