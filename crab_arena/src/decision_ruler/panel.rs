//! A fixed panel of recorded positions at bags of eight and above, drawn by
//! seed from search-played games. Two panels come out of one draw: a working
//! panel and a held-back one that shares no game with it.
use super::*;
use rayon::prelude::*;

fn three() -> usize { 3 }

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Config {
    seed: u64,
    /// Positions in each of the two panels.
    size: usize,
    #[serde(default = "three")]
    per_game: usize,
    kwg: Asset,
    /// Directories whose children each hold one game: `turns.json` (a stage-2
    /// tape) or `turns.jsonl` (a searched-value game).
    sources: Vec<PathBuf>,
}

#[derive(Clone, Serialize, Deserialize, Debug)]
pub struct Position {
    /// Deal seed and ply.
    pub id: String,
    /// The deal seed. Positions of one game form one cluster in the report.
    pub game: u64,
    pub source: usize,
    pub ply: usize,
    pub bag: usize,
    pub band: usize,
    /// Public board, the mover's rack, scores and scoreless count.
    pub cgp: String,
    /// The recorded moves before this position, with their scores.
    pub prefix: Vec<(Move, i32)>,
}

#[derive(Clone, Serialize, Deserialize, Debug, PartialEq)]
pub struct Population {
    pub games: usize,
    pub turns: usize,
    pub band_turns: [usize; 3],
    /// Mean turns at bag 8 and above that one player takes in a game.
    pub decisions_per_player_game: f64,
}

#[derive(Serialize, Deserialize)]
pub struct Panel {
    pub schema: String,
    /// `work` or `held-back`.
    pub role: String,
    pub seed: u64,
    pub per_game: usize,
    pub kwg_sha256: String,
    pub sources: Vec<String>,
    pub population: Population,
    pub band_positions: [usize; 3],
    pub games: usize,
    pub positions: Vec<Position>,
}

struct Recorded {
    seed: u64,
    source: usize,
    moves: Vec<(Move, i32)>,
    /// Bag and CGP before each recorded move, while the bag holds eight or more.
    roots: Vec<(usize, String)>,
}

/// One turn's move in either record format, or nothing for a late turn.
pub(super) fn recorded_move(turn: &serde_json::Value) -> Result<Option<(Move, i32)>> {
    let (raw, score) = if let Some(played) = turn.get("played") {
        (played, &turn["score"])
    } else if let Some(action) = turn.get("action").filter(|a| !a.is_null()) {
        // A searched-value exchange names its tile count and lists the tiles beside it.
        if action["action"].get("Exchange").is_some() {
            let tiles: Rack = serde_json::from_value(action["exchanged_tiles"].clone())?;
            ensure!(action["action"]["Exchange"].as_u64() == Some(tiles.iter().map(|&n| u64::from(n)).sum()),
                "exchange count differs from its tiles");
            return Ok(Some((Move::Exchange(tiles), 0)));
        }
        (&action["action"], &action["score"])
    } else {
        return Ok(None);
    };
    let lowered = match raw {
        serde_json::Value::String(name) => json!(name.to_ascii_lowercase()),
        serde_json::Value::Object(fields) => {
            ensure!(fields.len() == 1, "a move names one action");
            let (name, body) = fields.iter().next().unwrap();
            json!({name.to_ascii_lowercase(): body})
        }
        _ => anyhow::bail!("unreadable move"),
    };
    let score = score.as_i64().context("move without a score")? as i32;
    Ok(Some((serde_json::from_value(lowered)?, score)))
}

fn load(dir: &Path, source: usize, lex: &Kwg) -> Result<Recorded> {
    let (seed, turns): (u64, Vec<serde_json::Value>) = if dir.join("turns.json").exists() {
        #[derive(Deserialize)]
        struct Tape { seed: u64, leg: u8, turns: Vec<serde_json::Value> }
        let tape: Tape = serde_json::from_slice(&fs::read(dir.join("turns.json"))?)?;
        ensure!(tape.leg == 0, "a stage-2 tape deals leg 0 from its seed");
        (tape.seed, tape.turns)
    } else {
        let text = fs::read_to_string(dir.join("turns.jsonl"))?;
        let turns = text.lines().filter(|l| !l.trim().is_empty()).map(serde_json::from_str)
            .collect::<Result<Vec<serde_json::Value>, _>>()?;
        let seed = turns.first().and_then(|t| t["seed"].as_u64()).context("searched-value game without a seed")?;
        (seed, turns)
    };
    let mut game = Referee::new(seed);
    let (mut moves, mut roots) = (vec![], vec![]);
    for (ply, turn) in turns.iter().enumerate() {
        let first = game.observation(Seat::First);
        if first.public.terminal || first.bag_size < 8 {
            break;
        }
        let mover = first.public.turn;
        let obs = game.observation(seat(mover));
        ensure!(turn["ply"].as_u64() == Some(ply as u64) && turn["seat"].as_u64() == Some(mover as u64),
            "turn order differs from the record");
        if let Some(bag) = turn.get("bag").and_then(|b| b.as_u64()) {
            ensure!(bag as usize == obs.bag_size, "bag differs from the record");
        }
        let (mv, score) = recorded_move(turn)?.context("a turn at bag eight or above has no recorded move")?;
        roots.push((obs.bag_size, arena_record::cgp(obs.public, &arena_record::rack(obs.own.rack))));
        let action = crab_core::referee::Action::try_from(Action::from(mv)).map_err(anyhow::Error::msg)?;
        ensure!(game.play(action, |w| lex.contains_word(w)).map_err(anyhow::Error::msg)? == score,
            "replayed score differs from the record");
        moves.push((mv, score));
    }
    Ok(Recorded { seed, source, moves, roots })
}

/// The split and the draw, on bag sizes alone. `games` holds each game's seed
/// and the bag before each of its turns at eight and above. Returns the chosen
/// (game, ply) pairs of the working and the held-back panel, and the
/// population they were drawn from.
pub(super) fn select(games: &[(u64, Vec<usize>)], seed: u64, size: usize, per_game: usize)
    -> Result<([Vec<(usize, usize)>; 2], Population)> {
    let mut band_turns = [0usize; 3];
    for (_, bags) in games {
        for &bag in bags {
            band_turns[band(bag)] += 1;
        }
    }
    let turns: usize = band_turns.iter().sum();
    ensure!(turns > 0, "no turns at bag eight or above");
    let population = Population { games: games.len(), turns, band_turns,
        decisions_per_player_game: turns as f64 / games.len() as f64 / 2. };
    // Largest remainders: band quotas in the proportions play visits the bands.
    let exact = band_turns.map(|n| size as f64 * n as f64 / turns as f64);
    let mut quota = exact.map(|x| x.floor() as usize);
    let mut order = [0, 1, 2];
    order.sort_by(|&a, &b| (exact[b] - exact[b].floor()).total_cmp(&(exact[a] - exact[a].floor())));
    for &b in order.iter().cycle().take(size - quota.iter().sum::<usize>()) {
        quota[b] += 1;
    }
    let mut picks = [vec![], vec![]];
    for (role, picked) in picks.iter_mut().enumerate() {
        let mut eligible: Vec<(u64, usize, usize)> = games.iter().enumerate()
            .filter(|(_, (game, _))| (seed_of(&format!("decision-panel-split/{seed}/{game}")) & 1) as usize == role)
            .flat_map(|(g, (game, bags))| (0..bags.len())
                .map(move |ply| (seed_of(&format!("decision-panel-draw/{seed}/{game}/{ply}")), g, ply)))
            .collect();
        eligible.sort_unstable();
        let mut left = quota;
        let mut used = std::collections::HashMap::new();
        for (_, g, ply) in eligible {
            let b = band(games[g].1[ply]);
            let taken = used.entry(g).or_insert(0usize);
            if left[b] > 0 && *taken < per_game {
                left[b] -= 1;
                *taken += 1;
                picked.push((g, ply));
            }
        }
        ensure!(left == [0; 3], "the games on disk cannot fill a panel of {size} at {per_game} a game");
    }
    Ok((picks, population))
}

pub fn build(config: &Path, out: &Path) -> Result<()> {
    let config: Config = serde_json::from_slice(&fs::read(config)?)?;
    ensure!(config.size > 0 && config.per_game > 0 && !config.sources.is_empty());
    let lex = Kwg::from_bytes(&config.kwg.read()?).map_err(anyhow::Error::msg)?;
    lex.word_map();
    let mut dirs = vec![];
    for (source, root) in config.sources.iter().enumerate() {
        let mut found: Vec<PathBuf> = fs::read_dir(root).with_context(|| format!("listing {}", root.display()))?
            .filter_map(|e| e.ok().map(|e| e.path()))
            .filter(|p| p.join("turns.json").exists() || p.join("turns.jsonl").exists()).collect();
        found.sort();
        ensure!(!found.is_empty(), "no games under {}", root.display());
        dirs.extend(found.into_iter().map(|dir| (source, dir)));
    }
    let mut recorded = dirs.par_iter()
        .map(|(source, dir)| load(dir, *source, &lex).with_context(|| format!("replaying {}", dir.display())))
        .collect::<Result<Vec<_>>>()?;
    recorded.sort_by_key(|g| g.seed);
    ensure!(recorded.windows(2).all(|w| w[0].seed != w[1].seed), "two games share a deal seed");
    let bags: Vec<(u64, Vec<usize>)> = recorded.iter()
        .map(|g| (g.seed, g.roots.iter().map(|r| r.0).collect())).collect();
    let (picks, population) = select(&bags, config.seed, config.size, config.per_game)?;
    let sources: Vec<String> = config.sources.iter().map(|p| p.display().to_string()).collect();
    for (role, picked) in ["work", "held-back"].into_iter().zip(picks) {
        let positions: Vec<Position> = picked.into_iter().map(|(g, ply)| {
            let game = &recorded[g];
            let (bag, cgp) = game.roots[ply].clone();
            Position { id: format!("{}:{ply}", game.seed), game: game.seed, source: game.source, ply, bag,
                band: band(bag), cgp, prefix: game.moves[..ply].to_vec() }
        }).collect();
        let mut band_positions = [0; 3];
        positions.iter().for_each(|p| band_positions[p.band] += 1);
        let games = positions.iter().map(|p| p.game).collect::<std::collections::BTreeSet<_>>().len();
        let panel = Panel { schema: "crab-decision-panel-v1".into(), role: role.into(), seed: config.seed,
            per_game: config.per_game, kwg_sha256: config.kwg.sha256.clone(), sources: sources.clone(),
            population: population.clone(), band_positions, games, positions };
        let dest = out.join(format!("{role}.json"));
        publish(&dest, &panel)?;
        println!("{} {} positions={} games={} bands={:?} sha256={}", role, dest.display(), panel.positions.len(),
            games, band_positions, crab_arena::factual::digest(&dest)?);
    }
    println!("population games={} turns={} band_turns={:?} decisions_per_player_game={:.3}",
        population.games, population.turns, population.band_turns, population.decisions_per_player_game);
    Ok(())
}
