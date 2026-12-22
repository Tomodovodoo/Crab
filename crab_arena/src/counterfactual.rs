use super::{Match, game_with_observer, hash};
use anyhow::{Context, Result, ensure};
use crab_arena::{
    cf_leaf::{self, Leaf, Record2},
    cf_shard::*,
};
use crab_core::{
    Rack, Seat,
    klv::Klv,
    movegen::{Action, Kwg},
    player::{View, static_choice},
    referee::{self, Public, Referee, scalar_board},
    sampling::select_quartet,
};
use rand::{Rng, SeedableRng, rngs::StdRng, seq::SliceRandom};
use serde::Deserialize;
use std::{
    fs,
    io::{BufReader, BufWriter, Write},
    path::Path,
    time::Instant,
};

#[derive(Deserialize)]
struct Corpus {
    kwg_sha256: String,
    games: Vec<Entry>,
}
#[derive(Deserialize)]
struct Entry {
    split: String,
    game_id: String,
    seed: u64,
    transcript_sha256: String,
}
struct Position {
    private: crab_inference::net2::Private,
    game: String,
    hash: String,
    seed: u64,
    ply: u32,
    public: Public,
    rack: Rack,
    bag: usize,
}
fn seat(i: usize) -> Seat {
    if i == 0 { Seat::First } else { Seat::Second }
}

fn positions(
    manifest: &Corpus,
    arena: &Path,
    lex: &Kwg,
    split: &str,
    count: usize,
    balanced: bool,
) -> Result<Vec<Position>> {
    let mut split_by_seed = std::collections::HashMap::new();
    let mut split_by_transcript = std::collections::HashMap::new();
    for e in &manifest.games {
        for prior in [
            split_by_seed.insert(e.seed, &e.split),
            split_by_transcript.insert(&e.transcript_sha256, &e.split),
        ]
        .into_iter()
        .flatten()
        {
            ensure!(
                prior == &e.split,
                "seed or transcript appears in multiple splits"
            );
        }
    }
    let mut positions = Vec::new();
    let mut entries: Vec<_> = manifest.games.iter().filter(|e| e.split == split).collect();
    if balanced {
        entries.sort_by_key(|e| (e.game_id.rsplit_once("/game-").map(|(_, leg)| leg), e.seed));
    }
    let mut per_game = Vec::new();
    for e in entries {
        let start = positions.len();
        let (name, leg) = e.game_id.rsplit_once("/game-").context("game ID")?;
        let leg: usize = leg.parse()?;
        let bytes = fs::read(arena.join(name))?;
        ensure!(hash(&bytes) == e.transcript_sha256, "wrong transcript");
        let pair: Match = serde_json::from_slice(&bytes)?;
        ensure!(
            pair.seed == e.seed && pair.kwg_sha256 == manifest.kwg_sha256,
            "wrong replay metadata"
        );
        let game = pair.games.get(leg).context("unknown leg")?;
        ensure!(game.expired_actor.is_none(), "expired game");
        let mut ply = 0;
        game_with_observer(&pair, leg, lex, None, Some(game), |obs, _, _| {
            let (p, rack, bag) = (obs.public, obs.own.rack, obs.bag_size);
            if ply % 7 == 3
                && (balanced || positions.len() < count)
                && crab_core::movegen::generate(lex, &scalar_board(&p.board), &[rack], bag).len()
                    >= 4
            {
                positions.push(Position {
                    private: crab_inference::net2::observe(obs, seat(p.turn)).1,
                    game: e.game_id.clone(),
                    hash: e.transcript_sha256.clone(),
                    seed: e.seed,
                    ply,
                    public: p.clone(),
                    rack,
                    bag,
                });
            }
            ply += 1;
            Ok(())
        })?;
        if balanced {
            let mut group = positions.split_off(start);
            let digest = sha2::Sha256::digest(e.game_id.as_bytes());
            group.shuffle(&mut StdRng::seed_from_u64(u64::from_le_bytes(
                digest[..8].try_into()?,
            )));
            per_game.push(group);
        } else if positions.len() == count {
            break;
        }
    }
    if balanced {
        while positions.len() < count {
            let before = positions.len();
            for group in &mut per_game {
                if let Some(p) = group.pop() {
                    positions.push(p);
                }
                if positions.len() == count {
                    break;
                }
            }
            if positions.len() == before {
                break;
            }
        }
    }
    ensure!(
        positions.len() == count,
        "insufficient eligible replay positions"
    );
    Ok(positions)
}

/// Build one immutable CFC3 shard from a disjoint window of published warm games.
fn warm_positions(
    dir: &Path,
    split: &str,
    first: usize,
    files: usize,
    offset: usize,
    count: usize,
    lex: &Kwg,
) -> Result<(Vec<Position>, Vec<u8>)> {
    let split_code = match split {
        "train" => 0,
        "validation" => 1,
        "test" => 2,
        _ => anyhow::bail!("unknown split"),
    };
    let mut games = std::collections::BTreeMap::new();
    let mut source = format!("warm-klv-v1/{first}/{files}/{offset}/{count}/{split}").into_bytes();
    for index in first..first + files {
        let file = dir.join(format!("klv-{index:04}.crabwarm"));
        let digest = hash(&fs::read(&file)?);
        source.extend(digest.as_bytes());
        for row in crab_core::warm::read_observers(&file)?
            .into_iter()
            .filter(|r| r.to_move)
        {
            ensure!(
                (1_000_000 + 16 * index as u64..1_000_016 + 16 * index as u64).contains(&row.seed),
                "unexpected source seed"
            );
            let expected = match row.seed % 10 {
                0..=7 => 0,
                8 => 1,
                _ => 2,
            };
            ensure!(row.split == expected, "warm seed split mismatch");
            if row.split != split_code {
                continue;
            }
            let group = games.entry((row.seed, row.leg)).or_insert_with(Vec::new);
            group.push((row, digest.clone()));
        }
    }
    for (&(seed, leg), group) in &mut games {
        group.shuffle(&mut StdRng::seed_from_u64(
            seed.wrapping_mul(2) + u64::from(leg),
        ));
    }
    let mut positions = Vec::new();
    let mut skip = offset;
    while positions.len() < count {
        let mut advanced = false;
        for group in games.values_mut() {
            let Some((row, digest)) = group.pop() else {
                continue;
            };
            advanced = true;
            if crab_core::movegen::generate(lex, &row.board, &[row.rack], row.bag as usize).len()
                < 4
            {
                continue;
            }
            if skip > 0 {
                skip -= 1;
                continue;
            }
            let game = format!("warm-klv/{}/game-{:02}", row.seed, row.leg);
            positions.push(observer_position(&row, game, digest));
            if positions.len() == count {
                break;
            }
        }
        ensure!(advanced, "insufficient distinct warm roots");
    }
    Ok((positions, source))
}

fn observer_position(row: &crab_core::warm::ObserverRow, game: String, digest: String) -> Position {
    let seat = row.seat as usize;
    let mut scores = [0; 2];
    scores[seat] = row.scores[0] as i32;
    scores[1 - seat] = row.scores[1] as i32;
    let public = Public {
        board: row.board.map(|c| {
            if c == 0 {
                None
            } else {
                Some(referee::Tile {
                    letter: (c & 127) - 1,
                    blank: c & 128 != 0,
                })
            }
        }),
        scores,
        turn: seat,
        scoreless: row.scoreless,
        terminal: false,
        history: vec![],
    };
    let private = crab_inference::net2::private_features(
        &row.rack,
        &row.unseen,
        row.bag as usize,
        row.opponent_rack_size as usize,
        [scores[seat], scores[1 - seat]],
        row.scoreless,
        true,
    );
    Position {
        game,
        hash: digest,
        seed: row.seed,
        ply: row.ply as u32,
        public,
        rack: row.rack,
        bag: row.bag as usize,
        private,
    }
}
fn inspect(file: &Path, split: &str, graph: &[u8], lex: &Kwg) -> Result<()> {
    let mut reader = Reader::open(BufReader::new(fs::File::open(file)?), split)?;
    ensure!(reader.header.kwg_sha256 == hash(graph), "wrong graph");
    let mut roots = 0;
    let mut lines = 0;
    while let Some(r) = reader.next_record(lex)? {
        let sums: [i64; 4] = std::array::from_fn(|i| {
            r.worlds
                .iter()
                .map(|w| i64::from(w.outcomes[i].delta))
                .sum()
        });
        println!(
            "{} ply {} seat {} start spread {} ids {:?} conditional p {:?} mean delta {:?}",
            r.game_id,
            r.ply,
            r.seat,
            r.scores[r.seat as usize] - r.scores[1 - r.seat as usize],
            r.picks.each_ref().map(|p| p.id),
            r.picks.each_ref().map(|p| p.conditional_probability),
            sums.map(|v| v as f64 / r.worlds.len() as f64)
        );
        roots += 1;
        lines += r.worlds.len() * 4;
    }
    println!(
        "verified {roots} roots, {lines} candidate-world outcomes in {}",
        file.display()
    );
    Ok(())
}

fn compare(short: &str, long: &str, split: &str, kwg: &str) -> Result<()> {
    let graph = fs::read(kwg)?;
    let lex = Kwg::from_bytes(&graph).map_err(anyhow::Error::msg)?;
    let open = |file: &str| Reader::open(BufReader::new(fs::File::open(file)?), split);
    let mut a = open(short)?;
    let mut b = open(long)?;
    ensure!(
        a.header.records == b.header.records
            && a.header.worlds < b.header.worlds
            && a.header.horizon == b.header.horizon
            && a.header.kwg_sha256 == hash(&graph)
            && a.header.kwg_sha256 == b.header.kwg_sha256
            && a.header.klv_sha256 == b.header.klv_sha256
            && a.header.checkpoint_sha256 == b.header.checkpoint_sha256
            && a.header.continuation == b.header.continuation,
        "incompatible shards"
    );
    let mut shared = 0;
    let mut total_shift = 0.;
    let mut picks = 0;
    while let Some(x) = a.next_record(&lex)? {
        let y = b.next_record(&lex)?.context("missing paired root")?;
        ensure!(
            x.game_id == y.game_id
                && x.ply == y.ply
                && x.picks == y.picks
                && x.worlds == y.worlds[..x.worlds.len()],
            "coupling mismatch"
        );
        shared += x.worlds.len() * 4;
        for k in 0..4 {
            let mean = |r: &Record| {
                r.worlds
                    .iter()
                    .map(|w| f64::from(w.outcomes[k].delta))
                    .sum::<f64>()
                    / r.worlds.len() as f64
            };
            total_shift += (mean(&x) - mean(&y)).abs();
            picks += 1;
        }
    }
    ensure!(b.next_record(&lex)?.is_none(), "extra roots");
    println!(
        "matched {shared} common-world outcomes exactly; {picks} candidate means shifted by {:.3} points on average (absolute)",
        total_shift / picks as f64
    );
    Ok(())
}

fn rank(
    actor: &super::crab::Crab,
    lex: &Kwg,
    klv: &Klv,
    p: Position,
) -> Result<(Position, [Action; 4], Record)> {
    let board = scalar_board(&p.public.board);
    let d = actor.rank(&lex, &board, &p.rack, p.bag, &p.private);
    ranked_position(klv, p, &d.legal.moves, &d.logits)
}
fn ranked_position(
    klv: &Klv,
    p: Position,
    moves: &[crab_core::movegen::PackedMove],
    logits: &[f32],
) -> Result<(Position, [Action; 4], Record)> {
    let board = scalar_board(&p.public.board);
    let leaves = klv
        .packed_leave_values(&p.rack, 0, moves)
        .map_err(anyhow::Error::msg)?;
    let digest = sha2::Sha256::digest(format!("cf1/{}/{}/{}", p.seed, p.game, p.ply).as_bytes());
    let selection_seed = u64::from_le_bytes(digest[..8].try_into()?);
    let mut rng = StdRng::seed_from_u64(selection_seed);
    let q =
        select_quartet(moves, 0, p.bag, logits, &leaves, &mut rng).map_err(anyhow::Error::msg)?;
    ensure!(q.rows.len() == 4, "need four distinct candidates");
    let actions: [Action; 4] = std::array::from_fn(|i| moves[q.rows[i]].action);
    let picks = std::array::from_fn(|i| {
        let j = q.rows[i];
        Pick {
            id: j as u32,
            key: moves[j].action.into(),
            raw_score: moves[j].score,
            logit: logits[j],
            conditional_probability: q.conditional_probabilities[i],
        }
    });
    let r = Record {
        game_id: p.game.clone(),
        transcript_sha256: p.hash.clone(),
        game_seed: p.seed,
        ply: p.ply,
        board: board.to_vec(),
        rack: p.rack,
        seat: p.public.turn as u8,
        bag: p.bag as u8,
        scores: p.public.scores,
        scoreless: p.public.scoreless,
        selection_seed,
        legal_count: moves.len() as u32,
        requested_route: format!("{:?}", q.requested),
        selected_route: format!("{:?}", q.selected),
        picks,
        worlds: Vec::new(),
    };
    Ok((p, actions, r))
}

fn seeds(selection: u64, count: u16) -> Vec<u64> {
    let mut rng = StdRng::seed_from_u64(selection ^ 0xf51c70a8c481fb36);
    (0..count).map(|_| rng.r#gen()).collect()
}
fn rollout(
    lex: &Kwg,
    klv: &Klv,
    p: &Position,
    actions: &[Action; 4],
    r: &Record,
    seed: u64,
    horizon: u16,
    extended: bool,
) -> Result<(World, Vec<Leaf>, Vec<cf_leaf::Kept>)> {
    let me = p.public.turn;
    let initial = p.public.scores[me] - p.public.scores[1 - me];
    let audit = extended && std::env::var_os("CF_AUDIT_BEST").is_some();
    let world =
        Referee::sample_hidden(&p.public, p.rack, p.bag, seed).map_err(anyhow::Error::msg)?;
    let mut outcomes = Vec::with_capacity(4);
    let mut leaves = Vec::new();
    let mut kept = Vec::new();
    for (i, action) in actions.iter().enumerate() {
        let mut game = world.clone();
        let score = game
            .play(
                referee::Action::try_from(*action).map_err(anyhow::Error::msg)?,
                |w| lex.contains_word(w),
            )
            .map_err(anyhow::Error::msg)?;
        ensure!(score == r.picks[i].raw_score, "root score mismatch");
        let mut plies = 1;
        while plies < horizon {
            let obs = game.observation(seat((me + usize::from(plies)) % 2));
            if obs.public.terminal {
                break;
            }
            let view = View::of(&obs);
            let (action, expected) = if extended {
                let result = crab_core::movegen::best::best(
                    &crab_core::movegen::Prepared::new(lex, &view.board),
                    &view.rack,
                    obs.bag_size,
                    crab_core::player::leave_term(klv, (obs.bag_size == 0).then_some(&view.unseen)),
                );
                if audit {
                    let reference = static_choice(lex, klv, &view);
                    ensure!(
                        reference.action == result.action && reference.score == result.score,
                        "fast continuation differs from static tie order"
                    );
                }
                (result.action, result.score)
            } else {
                let result = static_choice(lex, klv, &view);
                (result.action, result.score)
            };
            let score = game
                .play(
                    referee::Action::try_from(action).map_err(anyhow::Error::msg)?,
                    |w| lex.contains_word(w),
                )
                .map_err(anyhow::Error::msg)?;
            ensure!(score == expected, "continuation score mismatch");
            plies += 1;
        }
        let end = game.observation(seat(me)).public;
        if extended {
            kept.push(std::array::from_fn(|i| {
                let actor = game.observation(seat(i)).own;
                actor
                    .private_history
                    .last()
                    .map(|turn| std::array::from_fn(|t| actor.rack[t] - turn.drawn[t]))
            }));
            leaves.push(Leaf {
                board: scalar_board(&end.board).to_vec(),
                scores: end.scores,
                racks: [
                    game.observation(seat(0)).own.rack,
                    game.observation(seat(1)).own.rack,
                ],
                turn: end.turn as u8,
                bag: game.observation(seat(me)).bag_size as u8,
                scoreless: end.scoreless,
            });
        }
        outcomes.push(Outcome {
            delta: end.scores[me] - end.scores[1 - me] - initial,
            plies,
            terminal: end.terminal,
        });
    }
    Ok((
        World {
            seed,
            outcomes: outcomes.try_into().unwrap(),
        },
        leaves,
        kept,
    ))
}
mod ft1;
pub(super) fn run(args: &[String]) -> Result<()> {
    if let [cmd, plan, base, graph, table, checkpoint, expected_sha, out] = args
        && matches!(
            cmd.as_str(),
            "ft1-production" | "searched-terminal-production"
        )
    {
        return ft1::campaign(
            cmd == "searched-terminal-production",
            plan.as_ref(),
            base.as_ref(),
            graph.as_ref(),
            table.as_ref(),
            checkpoint.as_ref(),
            expected_sha,
            out.as_ref(),
        );
    }

    if let [mode, a, b, split, kwg] = args
        && mode == "compare"
    {
        return compare(a, b, split, kwg);
    }
    if let [mode, file, split, kwg] = args
        && mode == "read"
    {
        let bytes = fs::read(kwg)?;
        let lex = Kwg::from_bytes(&bytes).map_err(anyhow::Error::msg)?;
        return inspect(Path::new(file), split, &bytes, &lex);
    }
    if let [cmd, dir, split, graph, klv] = args
        && cmd == "read2"
    {
        let g = fs::read(graph)?;
        let k = fs::read(klv)?;
        let mut reader = cf_leaf::Reader2::open(Path::new(dir), split)?;
        ensure!(
            reader.manifest.header.kwg_sha256 == hash(&g)
                && reader.manifest.header.klv_sha256 == hash(&k),
            "artifact mismatch"
        );
        let lex = Kwg::from_bytes(&g).map_err(anyhow::Error::msg)?;
        let klv = Klv::from_bytes(&k).map_err(anyhow::Error::msg)?;
        let (mut n, mut terminal, mut shift, mut abs) = (0, 0, 0., 0.);
        while let Some(rec) = reader.next_record(&lex)? {
            for (world, leaves) in rec.root.worlds.iter().zip(&rec.leaves) {
                for (out, l) in world.outcomes.iter().zip(leaves) {
                    let correction =
                        l.klv_target(out, rec.root.seat as usize, &klv) - out.delta as f32;
                    n += 1;
                    terminal += usize::from(out.terminal);
                    shift += correction as f64;
                    abs += correction.abs() as f64;
                }
            }
        }
        println!(
            "{n} paired outcomes, {terminal} terminal, KLV minus raw mean {:.4}, mean absolute {:.4}",
            shift / n as f64,
            abs / n as f64
        );
        return Ok(());
    }
    if let [cmd, dir, split, g, k] = args
        && cmd == "read3"
    {
        let mut reader = cf_leaf::Reader3::open(Path::new(dir), split)?;
        let bytes = fs::read(g)?;
        ensure!(
            hash(&bytes) == reader.manifest.header.kwg_sha256,
            "wrong graph"
        );
        let lex = Kwg::from_bytes(&bytes).map_err(anyhow::Error::msg)?;
        let bytes = fs::read(k)?;
        ensure!(
            hash(&bytes) == reader.manifest.header.klv_sha256,
            "wrong leaves"
        );
        let klv = Klv::from_bytes(&bytes).map_err(anyhow::Error::msg)?;
        let (mut mid, mut changed, mut fullzero, mut full, mut empty, mut terminal, mut abs) =
            (0, 0, 0, 0, 0, 0, 0.);
        while let Some(record) = reader.next_record(&lex)? {
            let r = &record.horizon.root;
            for (w, world) in r.worlds.iter().enumerate() {
                for (j, o) in world.outcomes.iter().enumerate() {
                    let l = &record.horizon.leaves[w][j];
                    let target = record.target(w, j, &klv);
                    if o.terminal {
                        terminal += 1;
                        ensure!(target == o.delta as f32, "terminal bootstrap");
                    } else if l.bag == 0 {
                        empty += 1;
                    } else {
                        mid += 1;
                        let old = l.klv_target(o, r.seat as usize, &klv);
                        changed += usize::from(old != target);
                        abs += f64::from((old - target).abs());
                        for rack in &l.racks {
                            if rack.iter().sum::<u8>() == 7 {
                                full += 1;
                                fullzero += usize::from(klv.leave_value(rack) == 0.);
                            }
                        }
                    }
                }
            }
        }
        println!(
            "midgame {mid}, corrected targets changed {changed}, mean absolute change {:.3}, seven-tile lookups zero {fullzero}/{full}; empty bag {empty}, exact terminal {terminal}",
            abs / (mid as f64).max(1.)
        );
        return Ok(());
    }
    if let [cmd, dir, manifest, arena, g, k, output] = args
        && cmd == "calibrate"
    {
        let mut reader = cf_leaf::Reader3::open(Path::new(dir), "validation")?;
        let header = &reader.manifest.header;
        let graph = fs::read(g)?;
        let leaves = fs::read(k)?;
        ensure!(
            hash(&graph) == header.kwg_sha256 && hash(&leaves) == header.klv_sha256,
            "calibration resource mismatch"
        );
        let lex = Kwg::from_bytes(&graph).map_err(anyhow::Error::msg)?;
        lex.word_map();
        let klv = Klv::from_bytes(&leaves).map_err(anyhow::Error::msg)?;
        let corpus: Corpus = serde_json::from_slice(&fs::read(manifest)?)?;
        let replay = positions(
            &corpus,
            Path::new(arena),
            &lex,
            "validation",
            header.records as usize,
            true,
        )?;
        let output = Path::new(output);
        let mut tmp =
            tempfile::NamedTempFile::new_in(output.parent().context("missing output directory")?)?;
        for p in replay {
            let record = reader
                .next_record(&lex)?
                .context("missing calibration root")?;
            let r = &record.horizon.root;
            ensure!(
                p.game == r.game_id
                    && p.hash == r.transcript_sha256
                    && p.ply == r.ply
                    && p.rack == r.rack
                    && r.board == scalar_board(&p.public.board)
                    && p.public.scores == r.scores
                    && p.bag == usize::from(r.bag)
                    && p.public.turn == usize::from(r.seat),
                "calibration replay mismatch"
            );
            let moves = crab_core::movegen::generate(
                &lex,
                &scalar_board(&p.public.board),
                &[p.rack],
                p.bag,
            );
            let actions = std::array::from_fn(|j| moves[r.picks[j].id as usize].action);
            for (w, world) in r.worlds.iter().enumerate() {
                let (full, _, _) =
                    rollout(&lex, &klv, &p, &actions, r, world.seed, u16::MAX, true)?;
                for (j, end) in full.outcomes.iter().enumerate() {
                    let o = &world.outcomes[j];
                    ensure!(
                        end.terminal && end.plies >= o.plies && (!o.terminal || end == o),
                        "terminal calibration mismatch"
                    );
                    writeln!(
                        tmp,
                        "{}",
                        serde_json::json!({"seed":r.game_seed,"spread":r.scores[r.seat as usize]-r.scores[1-r.seat as usize],"game":r.game_id,"ply":r.ply,"world":w,"world_seed":world.seed,"pick":j,"row":r.picks[j].id,"raw":o.delta,"corrected":record.target(w,j,&klv),"terminal":end.delta,"terminal_ply":end.plies})
                    )?;
                }
            }
        }
        ensure!(
            reader.next_record(&lex)?.is_none(),
            "extra calibration root"
        );
        tmp.persist_noclobber(output)?;
        return Ok(());
    }
    let v3 = args.first().is_some_and(|a| a == "v3");
    let version2 = v3 || args.first().is_some_and(|a| a == "v2");
    let args = if version2 { &args[1..] } else { args };
    let warm = args.first().is_some_and(|a| a == "warm");
    ensure!(!warm || v3, "warm input requires CFC3");
    let window = if warm {
        ensure!(args.len() >= 4, "warm FIRST_FILE FILE_COUNT ROOT_OFFSET");
        Some((
            args[1].parse::<usize>()?,
            args[2].parse::<usize>()?,
            args[3].parse::<usize>()?,
        ))
    } else {
        None
    };
    let args = if warm { &args[4..] } else { args };
    let balanced = args.first().is_some_and(|a| a == "balanced");
    let args = if balanced { &args[1..] } else { args };
    let [
        manifest,
        arena,
        split,
        kwg,
        klv_path,
        checkpoint,
        directory,
        count,
        worlds,
        horizon,
    ] = args
    else {
        anyhow::bail!(
            "counterfactual MANIFEST ARENA SPLIT KWG KLV2 CHECKPOINT OUTDIR ROOTS WORLDS TOTAL_PLIES | counterfactual read FILE SPLIT KWG"
        );
    };
    ensure!(
        matches!(split.as_str(), "train" | "validation" | "test"),
        "unknown split"
    );
    let (count, worlds, horizon): (u32, u16, u16) =
        (count.parse()?, worlds.parse()?, horizon.parse()?);
    ensure!(
        count > 0 && worlds > 0 && horizon > 0,
        "positive dimensions required"
    );
    let graph = fs::read(kwg)?;
    let graph_hash = hash(&graph);
    let lex = Kwg::from_bytes(&graph).map_err(anyhow::Error::msg)?;
    lex.word_map();
    let (positions, manifest_bytes) = if let Some((first, files, offset)) = window {
        // MANIFEST here is the pinned base corpus manifest used to authenticate the graph.
        let corpus: Corpus = serde_json::from_slice(&fs::read(manifest)?)?;
        ensure!(corpus.kwg_sha256 == graph_hash, "wrong graph");
        warm_positions(
            Path::new(arena),
            split,
            first,
            files,
            offset,
            count as usize,
            &lex,
        )?
    } else {
        let bytes = fs::read(manifest)?;
        let corpus: Corpus = serde_json::from_slice(&bytes)?;
        ensure!(corpus.kwg_sha256 == graph_hash, "wrong graph");
        (
            positions(
                &corpus,
                Path::new(arena),
                &lex,
                split,
                count as usize,
                balanced,
            )?,
            bytes,
        )
    };
    let bytes = fs::read(klv_path)?;
    let klv = Klv::from_bytes(&bytes).map_err(anyhow::Error::msg)?;
    let h=Header{split:split.clone(),checkpoint_sha256:hash(&fs::read(checkpoint)?),kwg_sha256:graph_hash,klv_sha256:hash(&bytes),continuation:"native static_choice(score + KLV2; native empty-bag adjustment); uniform unseen without replacement; delta = root mover spread after minus before".into(),worlds,horizon,records:count};
    let dir = Path::new(directory).join(split);
    fs::create_dir_all(&dir)?;
    let prefix = if let Some((first, files, offset)) = window {
        format!("warm-{first:04}-{files}-{offset}")
    } else if balanced {
        "balanced-cf".into()
    } else {
        "cf".into()
    };
    let path = dir.join(format!(
        "{prefix}-{}-{count}r-{worlds}w-{horizon}p.cfc",
        &h.checkpoint_sha256[..16]
    ));
    if !version2 {
        ensure!(!path.exists(), "shard already exists");
    }
    if version2 {
        ensure!(
            !v3 || horizon >= 2,
            "CFC3 requires at least two plies for both kept leaves"
        );
        let directory = path.with_extension(if v3 { "cfc3" } else { "cfc2" });
        fs::create_dir_all(&directory)?;
        let spec = cf_leaf::Manifest {
            header: h,
            corpus_sha256: hash(&manifest_bytes),
            balanced,
        };
        let mp = directory.join("manifest");
        if mp.exists() {
            let prior: cf_leaf::Manifest = if v3 {
                cf_leaf::load3(&mp)?
            } else {
                cf_leaf::load(&mp)?
            };
            ensure!(
                bincode::serialize(&prior)? == bincode::serialize(&spec)?,
                "resume configuration mismatch"
            );
        } else {
            if v3 {
                cf_leaf::publish3(&mp, &spec)?;
            } else {
                cf_leaf::publish(&mp, &spec)?;
            }
        }
        use rayon::prelude::*;
        let workers = std::env::var("CF_WORKERS")
            .unwrap_or_else(|_| "1".into())
            .parse::<usize>()?;
        ensure!(workers > 0, "CF_WORKERS must be positive");
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(workers)
            .build()?;
        let mut oracle = std::env::var_os("CF_REPLAY_CFC1")
            .map(|file| -> Result<_> {
                let reader = Reader::open(BufReader::new(fs::File::open(file)?), split)?;
                ensure!(
                    bincode::serialize(&reader.header)? == bincode::serialize(&spec.header)?,
                    "CFC1 replay header mismatch"
                );
                Ok(reader)
            })
            .transpose()?;
        let from_oracle = oracle.is_some();
        let mut missing = Vec::new();
        for (index, p) in positions.into_iter().enumerate() {
            let path = if v3 {
                cf_leaf::part3(&directory, index as u32)
            } else {
                cf_leaf::part(&directory, index as u32)
            };
            let ranked = if let Some(reader) = &mut oracle {
                let (r, m) = reader
                    .next_with_moves(&lex)?
                    .context("missing oracle record")?;
                ensure!(
                    r.game_id == p.game
                        && r.ply == p.ply
                        && r.transcript_sha256 == p.hash
                        && r.board == scalar_board(&p.public.board)
                        && r.rack == p.rack
                        && r.scores == p.public.scores
                        && r.scoreless == p.public.scoreless
                        && r.seat as usize == p.public.turn
                        && r.bag as usize == p.bag,
                    "CFC1 replay position mismatch"
                );
                Some((m.map(|m| m.action), r))
            } else {
                None
            };
            if path.exists() {
                let prior: Record2 = if v3 {
                    let prior: cf_leaf::Record3 = cf_leaf::load3(&path)?;
                    prior.verify(&spec.header, &lex)?;
                    prior.horizon
                } else {
                    cf_leaf::load(&path)?
                };
                prior.verify(&spec.header, &lex)?;
                if let Some((_, r)) = ranked {
                    ensure!(
                        prior.root.picks == r.picks && prior.root.worlds == r.worlds,
                        "CFC1 resume outcomes mismatch"
                    );
                }
                ensure!(
                    prior.root.game_id == p.game
                        && prior.root.ply == p.ply
                        && prior.root.transcript_sha256 == p.hash,
                    "resume root mismatch"
                );
            } else {
                missing.push((path, p, ranked));
            }
        }
        if let Some(reader) = &mut oracle {
            ensure!(reader.next_record(&lex)?.is_none(), "extra oracle records");
        }
        let total = missing.len();
        let budget = std::env::var("CF_ROOT_BUDGET")
            .ok()
            .map(|v| v.parse::<usize>())
            .transpose()?
            .unwrap_or(total);
        let mut missing = missing.into_iter().take(budget);
        let mut written = 0;
        let mut continuation_time = std::time::Duration::ZERO;
        let active: Vec<_> = (0..workers)
            .map(|_| std::sync::atomic::AtomicBool::new(false))
            .collect();
        loop {
            let batch: Vec<_> = missing.by_ref().take(16).collect();
            if batch.is_empty() {
                break;
            }
            let actor = if from_oracle {
                None
            } else {
                Some(super::crab::Crab::from_checkpoint(
                    Path::new(klv_path),
                    Path::new(checkpoint),
                )?)
            };
            let ranked = batch
                .into_iter()
                .map(|(path, p, prior)| {
                    let data = if let Some((actions, record)) = prior {
                        (p, actions, record)
                    } else {
                        rank(actor.as_ref().unwrap(), &lex, &klv, p)?
                    };
                    Ok((path, data))
                })
                .collect::<Result<Vec<_>>>()?;
            drop(actor);
            let started = Instant::now();
            let outcomes = pool.install(|| {
                ranked
                    .par_iter()
                    .map(|(_, (p, actions, root))| {
                        seeds(root.selection_seed, worlds)
                            .into_par_iter()
                            .map(|seed| {
                                active[rayon::current_thread_index().unwrap()]
                                    .store(true, std::sync::atomic::Ordering::Relaxed);
                                rollout(&lex, &klv, p, actions, root, seed, horizon, true)
                            })
                            .collect::<Result<Vec<_>>>()
                    })
                    .collect::<Result<Vec<_>>>()
            })?;
            continuation_time += started.elapsed();
            for ((path, (p, actions, mut root)), results) in ranked.into_iter().zip(outcomes) {
                // Offline calibration for one sampled world on approximately 1/32 of warm roots.
                if warm && root.selection_seed % 32 == 0 {
                    let seed = seeds(root.selection_seed, 1)[0];
                    let (world, _, _) =
                        rollout(&lex, &klv, &p, &actions, &root, seed, u16::MAX, true)?;
                    ensure!(
                        world.outcomes.iter().all(|o| o.terminal),
                        "terminal rollout did not terminate"
                    );
                    let file = path.with_extension("terminal.cfc3");
                    if file.exists() {
                        ensure!(
                            cf_leaf::load3::<World>(&file)? == world,
                            "terminal replay mismatch"
                        );
                    } else {
                        cf_leaf::publish3(&file, &world)?;
                    }
                }
                let original = std::mem::take(&mut root.worlds);
                let mut leaves = Vec::new();
                let mut kept = Vec::new();
                for (world, l, k) in results {
                    kept.push(k.try_into().unwrap());
                    root.worlds.push(world);
                    leaves.push(l.try_into().unwrap());
                }
                if from_oracle {
                    ensure!(
                        original == root.worlds,
                        "CFC1 per-world raw outcome mismatch"
                    );
                }
                let record = Record2 { root, leaves };
                record.verify(&spec.header, &lex)?;
                if v3 {
                    let r = cf_leaf::Record3 {
                        horizon: record,
                        kept,
                    };
                    r.verify(&spec.header, &lex)?;
                    cf_leaf::publish3(&path, &r)?;
                } else {
                    cf_leaf::publish(&path, &record)?;
                }
                written += 1;
            }
        }
        let used = active
            .into_iter()
            .filter(|v| v.load(std::sync::atomic::Ordering::Relaxed))
            .count();
        println!(
            "continuation workers {used}/{workers}, wall {:.6}s, {} branch outcomes",
            continuation_time.as_secs_f64(),
            written * usize::from(worlds) * 4
        );
        if written == total {
            let marker = directory.join("complete");
            if marker.exists() {
                ensure!(
                    (if v3 {
                        cf_leaf::load3::<u32>(&marker)?
                    } else {
                        cf_leaf::load::<u32>(&marker)?
                    }) == count,
                    "bad completion marker"
                );
            } else {
                if v3 {
                    cf_leaf::publish3(&marker, &count)?;
                } else {
                    cf_leaf::publish(&marker, &count)?;
                }
            }
        }
        println!(
            "{}: reused {}, wrote {}, remaining {}",
            directory.display(),
            count as usize - total,
            written,
            total - written
        );
        return Ok(());
    }
    let actor = super::crab::Crab::from_checkpoint(Path::new(klv_path), Path::new(checkpoint))?;
    let mut roots = Vec::new();
    for p in positions {
        roots.push(rank(&actor, &lex, &klv, p)?);
    }
    drop(actor);
    let mut tmp = tempfile::NamedTempFile::new_in(&dir)?;
    let mut writer = BufWriter::new(tmp.as_file_mut());
    write_header(&mut writer, &h)?;
    let start = Instant::now();
    for (p, actions, mut r) in roots {
        for seed in seeds(r.selection_seed, worlds) {
            r.worlds
                .push(rollout(&lex, &klv, &p, &actions, &r, seed, horizon, false)?.0);
        }
        write_record(&mut writer, &r)?;
    }
    writer.flush()?;
    drop(writer);
    println!(
        "CPU continuation wall {:.3}s",
        start.elapsed().as_secs_f64()
    );
    inspect(tmp.path(), split, &graph, &lex)?;
    tmp.persist_noclobber(&path)?;
    println!("published {}", path.display());
    Ok(())
}
use sha2::Digest;
