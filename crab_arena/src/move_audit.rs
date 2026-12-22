//! Move-choice audit of recorded seat-swapped pairs.
//!
//! `move-audit rank OUT.jsonl PAIR...`: replay every turn of every game and
//! place the recorded move in the full static score-plus-leave field (the
//! same `player::shortlist` order that builds the hybrid's 64 roots and its
//! interior reply lists). One JSON line per turn.
//!
//! `move-audit v2 PAIR LEG PLY BUDGET_MS THREADS [PLAYER SALT]`: crab-deep-v2
//! (or PLAYER, e.g. crab-deep-hybrid in the spatial build) chooses afresh
//! at any recorded position, including the hybrid's, with the turn's search
//! seed and the given grant. One JSON line with v2's row, its static rank and
//! whether it equals the record.
//!
//! `move-audit price PAIR LEG PLY WORLDS MS THREADS ROW_A ROW_B [MOVER MOVER_MS]`:
//! common-world price of two moves at a recorded position. Per world the
//! hidden tiles are redealt from the mover's information, the move is forced,
//! and the game is played to the end with search seeds shared by the two arms.
//! crab-deep-v2 plays the opponent's seat at MS per turn. The mover's seat is
//! played by MOVER (default crab-deep-v2 at MS; crab-deep-hybrid needs the
//! spatial build and its CRAB_SPATIAL_LEAF_* settings) at MOVER_MS per turn.
//! Rows use underscores for spaces. A fixed-round replay is not offered: it turns
//! off v2's racing prune and costs about nine times the recorded work.
use super::*;

type Played = crab_core::referee::Action;

/// The full static field as distinct classes (opening transposes merged),
/// in canonical `player::shortlist` order, each candidate also parsed into
/// the referee's action so a recorded move can be found in it.
struct Ranked {
    field: Vec<crab_core::player::Candidate>,
    /// Class of each field entry; opening transposes share a class.
    class_of: Vec<usize>,
    classes: Vec<(usize, f32, i32)>,
    board: crab_core::referee::Board,
}

/// One key per opening transpose class: a vertical play is written as its
/// reflection across the main diagonal, square (row r, column c) to (c, r).
fn opening_key(row: &str) -> String {
    const LETTERS: &str = "ABCDEFGHIJKLMNO";
    let mut fields = row.splitn(2, ' ');
    let pos = fields.next().unwrap_or("");
    let rest = fields.next().unwrap_or("");
    let Some(col) = pos.chars().next().and_then(|c| LETTERS.find(c)) else {
        return row.to_string();
    };
    let Ok(r) = pos[1..].parse::<usize>() else {
        return row.to_string();
    };
    // Vertical at column col, from row r: reflected, horizontal at row col + 1 from column r.
    match LETTERS.chars().nth(r - 1) {
        Some(c) => format!("{}{c} {rest}", col + 1),
        None => row.to_string(),
    }
}

impl Ranked {
    fn new(kwg: &Kwg, klv: &crab_core::klv::Klv, view: &crab_core::player::View, board: &crab_core::referee::Board) -> Result<Self> {
        let field = crab_core::player::shortlist(kwg, klv, view, usize::MAX);
        let mut class_of = Vec::with_capacity(field.len());
        let mut classes = Vec::new();
        if view.board == [0; 225] {
            let mut index = std::collections::HashMap::new();
            for (j, c) in field.iter().enumerate() {
                let key = opening_key(&crab::render_row(c.action, c.score, ""));
                let i = *index.entry(key).or_insert_with(|| {
                    classes.push((j, c.prior, c.score));
                    classes.len() - 1
                });
                class_of.push(i);
            }
        } else {
            for (j, c) in field.iter().enumerate() {
                class_of.push(j);
                classes.push((j, c.prior, c.score));
            }
        }
        Ok(Ranked { field, class_of, classes, board: board.clone() })
    }

    /// Field index of the recorded move, parsing candidates in order until found.
    fn find(&self, a: &Played) -> Option<usize> {
        self.field.iter().position(|c| {
            action(&crab::render_row(c.action, c.score, ""), &self.board, false).is_ok_and(|(p, _)| p == *a)
        })
    }

    /// (rank among distinct classes, strict rank, equity, score) of `a`.
    /// Rank 0 is the first class in canonical order; strict rank counts
    /// classes whose equity is above `a`'s by more than 1e-4.
    fn place(&self, a: &Played) -> Option<(usize, usize, f32, i32)> {
        let i = self.class_of[self.find(a)?];
        let (_, eq, score) = self.classes[i];
        let strict = self.classes.iter().filter(|c| c.1 > eq + 1e-4).count();
        Some((i, strict, eq, score))
    }

    fn class(&self, a: &Played) -> Option<usize> {
        self.find(a).map(|j| self.class_of[j])
    }

    fn top(&self) -> Option<(String, f32, i32)> {
        self.classes.first().map(|&(j, eq, score)| {
            let row = crab::render_row(self.field[j].action, score, "");
            (row.trim_end_matches(" []").to_string(), eq, score)
        })
    }
}

fn kind(a: &Played) -> (&'static str, usize) {
    match a {
        Played::Pass => ("pass", 0),
        Played::Exchange(t) => ("exchange", t.iter().map(|&n| usize::from(n)).sum()),
        Played::Place(v) => ("place", v.len()),
    }
}

fn load(pair: &str) -> Result<(Match, Kwg, crab_core::klv::Klv, String)> {
    let bytes = fs::read(pair)?;
    let sha = hash(&bytes);
    let m: Match = serde_json::from_slice(&bytes)?;
    let kwg = fs::read(&m.args[2])?;
    ensure!(hash(&kwg) == m.kwg_sha256, "recorded KWG mismatch");
    let kwg = Kwg::from_bytes(&kwg).map_err(anyhow::Error::msg)?;
    kwg.word_map();
    let klv = crab_core::klv::Klv::from_bytes(&fs::read(&m.args[6])?).map_err(anyhow::Error::msg)?;
    Ok((m, kwg, klv, sha))
}

fn rank(out: &str, pairs: &[String]) -> Result<()> {
    use std::io::Write;
    let mut f = std::io::BufWriter::new(fs::OpenOptions::new().create(true).append(true).open(out)?);
    for pair in pairs {
        let (m, kwg, klv, sha) = load(pair)?;
        for (leg, game) in m.games.iter().enumerate() {
            let mut state = Referee::new(m.seed);
            for (ply, t) in game.turns.iter().enumerate() {
                let seat = if ply % 2 == 0 { Seat::First } else { Seat::Second };
                let obs = state.observation(seat);
                ensure!(obs.bag_size == t.bag_count && cgp(obs.public, &rack(obs.own.rack)) == t.cgp,
                    "{pair} leg {leg} ply {ply}: recorded position diverged");
                let view = crab_core::player::View::of(&obs);
                let board = &obs.public.board;
                let ranked = Ranked::new(&kwg, &klv, &view, board)?;
                let Some(row) = t.row.as_deref() else { break };
                let (mv, score) = action(row, board, false)?;
                let (k, tiles) = kind(&mv);
                let placed = ranked.place(&mv);
                let top = ranked.top();
                let line = serde_json::json!({
                    "pair": pair, "sha256": sha, "seed": m.seed, "leg": leg, "ply": ply,
                    "actor": t.actor, "player": m.players[t.actor], "bag": t.bag_count,
                    "cgp": t.cgp, "row": row.split(" [").next().unwrap_or(row), "score": score,
                    "kind": k, "tiles": tiles, "field": ranked.field.len(), "classes": ranked.classes.len(),
                    "rank": placed.map(|p| p.0), "strict_rank": placed.map(|p| p.1),
                    "equity": placed.map(|p| p.2), "top_equity": top.as_ref().map(|c| c.1), "top_score": top.as_ref().map(|c| c.2),
                    "top_row": top.as_ref().map(|c| c.0.clone()),
                    "elapsed_ns": t.elapsed_ns, "budget_ms": t.budget_ms,
                });
                writeln!(f, "{line}")?;
                drop(obs);
                ensure!(state.play(mv, |w| kwg.contains_word(w)) == Ok(score), "recorded move diverged");
            }
        }
        f.flush()?;
        eprintln!("ranked {pair}");
    }
    Ok(())
}

fn v2(args: &[String]) -> Result<()> {
    // SALT changes the search seed: a non-zero salt gives a fresh draw of the
    // player's own search randomness (seed-noise control).
    let (args, name, salt) = match args {
        [rest @ .., who, salt] if rest.len() == 5 => (rest, who.clone(), salt.parse::<u64>()?),
        _ => (args, "crab-deep-v2".to_string(), 0),
    };
    let [pair, leg, ply, budget, threads] = args else {
        anyhow::bail!("move-audit v2 PAIR LEG PLY BUDGET_MS THREADS [PLAYER SALT]")
    };
    let (leg, ply, budget, threads): (usize, usize, u64, usize) =
        (leg.parse()?, ply.parse()?, budget.parse()?, threads.parse()?);
    let (m, kwg, klv, sha) = load(pair)?;
    let game = m.games.get(leg).context("leg absent from pair")?;
    let turn = game.turns.get(ply).context("ply absent from game")?;
    ensure!(turn.bag_count > 0, "v2 re-run is for turns with tiles in the bag");
    let actor = turn.actor;
    let klv_path = std::path::PathBuf::from(&m.args[if actor == 0 { 6 } else { 8 }]);
    let mut cpu = deep_variant(&name, &klv_path, threads)?.context("not a D6-family player")?;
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
    let view = crab_core::player::View::of(&obs);
    let ranked = Ranked::new(&kwg, &klv, &view, &obs.public.board)?;
    let seed = turn_search_seed(&players, m.policy_seed.context("missing policy seed")?, ply, actor)
        ^ salt.wrapping_mul(0x9e37_79b9_7f4a_7c15);
    let mut cleanup = Default::default();
    let tick = Instant::now();
    let row = cpu.choose_with_clock(&kwg, &obs, "mc", tick + Duration::from_millis(budget), seed, None, &mut cleanup);
    let elapsed_ms = tick.elapsed().as_secs_f64() * 1e3;
    drop(cleanup);
    let board = &obs.public.board;
    let (chosen, _) = action(&row, board, false)?;
    let archived = action(turn.row.as_deref().context("archived turn expired")?, board, false)?.0;
    let same = chosen == archived || ranked.class(&chosen).is_some() && ranked.class(&chosen) == ranked.class(&archived);
    let strip = |r: &str| r.split(" [").next().unwrap_or("").to_string();
    let (k, tiles) = kind(&chosen);
    println!("{}", serde_json::json!({
        "pair": pair, "sha256": sha, "seed": m.seed, "leg": leg, "ply": ply, "actor": actor,
        "recorded_player": m.players[actor], "player": name, "salt": salt, "bag": turn.bag_count, "budget_ms": budget, "threads": threads,
        "elapsed_ms": elapsed_ms, "archived": turn.row.as_deref().map(strip), "v2_row": strip(&row),
        "same": same, "v2_kind": k, "v2_tiles": tiles,
        "v2_rank": ranked.place(&chosen).map(|p| p.0), "v2_strict_rank": ranked.place(&chosen).map(|p| p.1),
        "v2_equity": ranked.place(&chosen).map(|p| p.2),
        "archived_rank": ranked.place(&archived).map(|p| p.0), "archived_equity": ranked.place(&archived).map(|p| p.2),
        "trace": row,
    }));
    Ok(())
}

/// Seat-indexed players for one priced position: the mover's seat takes
/// `players[0]` at `ms[0]`. Built once per position and reused by every
/// world and both arms, so a hybrid loads its model once.
fn seat_players(klv: &std::path::Path, mover: usize, players: [&str; 2], ms: [u64; 2], threads: usize) -> Result<(Vec<crab::Crab>, [u64; 2])> {
    let mut seats = Vec::new();
    let mut seat_ms = [0; 2];
    for seat in 0..2 {
        let who = if seat == mover { 0 } else { 1 };
        let mut cpu = deep_variant(players[who], klv, threads)?.context("player")?;
        strict_guard(seat, &mut cpu)?;
        seats.push(cpu);
        seat_ms[seat] = ms[who];
    }
    Ok((seats, seat_ms))
}

fn suffix(kwg: &Kwg, seats: &mut [crab::Crab], seat_ms: [u64; 2], start: &Referee, row: &str, world: u64) -> Result<(f64, i32, usize)> {
    let mut r = start.clone();
    let mover = r.observation(Seat::First).public.turn;
    let board = r.observation(Seat::First).public.board;
    let (mv, score) = action(row, &board, false)?;
    ensure!(r.play(mv, |w| kwg.contains_word(w)) == Ok(score), "forced move illegal or misscored: {row}");
    let mut plies = 0;
    loop {
        let first = r.observation(Seat::First);
        if first.public.terminal {
            break;
        }
        let seat = first.public.turn;
        let obs = r.observation(if seat == 0 { Seat::First } else { Seat::Second });
        let mode = if obs.bag_size == 0 { "end" } else { "mc" };
        let seed = world ^ (plies as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15);
        let mut cleanup = Default::default();
        let row = seats[seat].choose_with_clock(kwg, &obs, mode, Instant::now() + Duration::from_millis(seat_ms[seat]), seed, None, &mut cleanup);
        drop(cleanup);
        let (mv, score) = action(&row, &obs.public.board, false)?;
        drop(obs);
        ensure!(r.play(mv, |w| kwg.contains_word(w)) == Ok(score), "continuation move illegal: {row}");
        plies += 1;
        ensure!(plies < 200, "suffix did not end");
    }
    let s = r.observation(Seat::First).public.scores;
    let spread = s[mover] - s[1 - mover];
    Ok((match spread.cmp(&0) { std::cmp::Ordering::Greater => 1., std::cmp::Ordering::Equal => 0.5, _ => 0. }, spread, plies))
}

fn price(args: &[String]) -> Result<()> {
    let (args, mover, mover_ms) = match args {
        [rest @ .., who, ms] if rest.len() == 8 => (rest, who.as_str(), Some(ms.parse::<u64>()?)),
        _ => (args, "crab-deep-v2", None),
    };
    let [pair, leg, ply, worlds, ms, threads, a, b] = args else {
        anyhow::bail!("move-audit price PAIR LEG PLY WORLDS MS THREADS ROW_A ROW_B [MOVER MOVER_MS]")
    };
    ensure!(matches!(mover, "crab-deep-v2" | "crab-deep-hybrid"), "mover must be crab-deep-v2 or crab-deep-hybrid");
    let (leg, ply, worlds, ms, threads): (usize, usize, u64, u64, usize) =
        (leg.parse()?, ply.parse()?, worlds.parse()?, ms.parse()?, threads.parse()?);
    let (m, kwg, _, sha) = load(pair)?;
    let klv = std::path::PathBuf::from(&m.args[6]);
    let game = m.games.get(leg).context("leg absent from pair")?;
    let turn = game.turns.get(ply).context("ply absent from game")?;
    ensure!(turn.bag_count > 0, "pricing is for turns with tiles in the bag");
    let mut state = Referee::new(m.seed);
    for t in &game.turns[..ply] {
        let board = &state.observation(Seat::First).public.board;
        let (mv, score) = action(t.row.as_deref().context("missing played move")?, board, false)?;
        ensure!(state.play(mv, |w| kwg.contains_word(w)) == Ok(score), "recorded move diverged");
    }
    let seat = if ply % 2 == 0 { Seat::First } else { Seat::Second };
    let (public, own, bag) = {
        let obs = state.observation(seat);
        ensure!(cgp(obs.public, &rack(obs.own.rack)) == turn.cgp, "recorded position diverged");
        (obs.public.clone(), obs.own.rack, obs.bag_size)
    };
    let rows = [a.replace('_', " "), b.replace('_', " ")];
    let ms = [mover_ms.unwrap_or(ms), ms];
    let mover_seat = public.turn;
    let (mut seats, seat_ms) = seat_players(&klv, mover_seat, [mover, "crab-deep-v2"], ms, threads)?;
    let mut out = Vec::new();
    for w in 0..worlds {
        let world = m.seed ^ ((leg as u64) << 60) ^ ((ply as u64) << 48) ^ w.wrapping_mul(0xd1b5_4a32_d192_ed03);
        let start = Referee::sample_hidden(&public, own, bag, world).map_err(anyhow::Error::msg)?;
        let mut arms = Vec::new();
        for row in &rows {
            let (points, spread, plies) = suffix(&kwg, &mut seats, seat_ms, &start, row, world)?;
            arms.push(serde_json::json!({"points": points, "spread": spread, "plies": plies}));
        }
        out.push(serde_json::json!({"world": world, "a": arms[0], "b": arms[1]}));
    }
    println!("{}", serde_json::json!({
        "pair": pair, "sha256": sha, "seed": m.seed, "leg": leg, "ply": ply, "bag": bag,
        "a": rows[0], "b": rows[1], "ms": ms[1], "mover": mover, "mover_ms": ms[0], "threads": threads,
        "continuation": format!("{mover} on the mover's seat at {} ms, crab-deep-v2 on the other at {} ms", ms[0], ms[1]),
        "worlds": out,
    }));
    Ok(())
}

pub(super) fn run(args: &[String]) -> Result<()> {
    match args {
        [mode, out, pairs @ ..] if mode == "rank" && !pairs.is_empty() => rank(out, pairs),
        [mode, rest @ ..] if mode == "v2" => v2(rest),
        [mode, rest @ ..] if mode == "price" => price(rest),
        _ => anyhow::bail!("move-audit rank OUT.jsonl PAIR... | move-audit v2 PAIR LEG PLY BUDGET_MS THREADS [PLAYER SALT] | move-audit price ..."),
    }
}
