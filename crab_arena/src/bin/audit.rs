//! Run alongside the release crab-arena binary. Its deterministic replay checks
//! the private deals. This second path uses the scalar generator on each native
//! row and accumulates scores and rack deductions independently.
use anyhow::{Context, Result, bail, ensure};
use crab_core::{
    Rack, Seat,
    movegen::{self, Action, Kwg},
    referee::Referee,
};
use serde::Deserialize;
use sha2::{Digest, Sha256};
use std::{env, fs, path::PathBuf, process::Command};

#[derive(Deserialize)]
struct Pair {
    args: Vec<String>,
    players: [String; 2],
    seed: u64,
    clock_ns: u64,
    games: Vec<Game>,
}
#[derive(Deserialize)]
struct Game {
    seats: [usize; 2],
    score: [i32; 2],
    turns: Vec<Turn>,
    expired_actor: Option<usize>,
    wall_ns: u64,
}
#[derive(Deserialize)]
struct Turn {
    actor: usize,
    racks: [String; 2],
    elapsed_ns: u64,
    bag_count: usize,
    row: Option<String>,
}

fn rack(s: &str) -> Result<Rack> {
    let mut rack = [0; 27];
    ensure!(s.len() <= 7, "oversized rack");
    for c in s.bytes() {
        let i = match c {
            b'?' => 26,
            b'A'..=b'Z' => (c - b'A') as usize,
            _ => bail!("invalid rack"),
        };
        rack[i] += 1;
    }
    Ok(rack)
}

fn raw_score(mut fields: std::str::SplitWhitespace<'_>) -> Result<i32> {
    let first = fields.next().context("missing native score")?;
    // Ranked engine rows may print the retained rack before the score.
    let points = if first.bytes().all(|c| c.is_ascii_uppercase() || c == b'?') {
        fields.next().context("missing score after leave")?
    } else {
        first
    };
    Ok(points.parse()?)
}

fn decode(row: &str, board: &[u8; 225], magpie_end_spread: Option<i32>) -> Result<(Action, i32)> {
    let mut fields = row.split_whitespace();
    let pos = fields.next().context("empty row")?;
    let keyword = pos.trim_matches(['(', ')']).to_ascii_lowercase();
    if row.trim() == "-" {
        return Ok((Action::Pass, 0));
    }
    // MAGPIE endgame PV table: "Play V S Turn 2 ...". Its bare pass
    // contains no raw score. V is the change from the current spread to S.
    if pos == "pass"
        && !row.ends_with("[endgame-no-pv]")
        && let Some(spread) = magpie_end_spread
    {
        if let Some(values) = row.strip_prefix("pass (6 zeros) ") {
            fields = values.split_whitespace();
        }
        let value: i32 = fields.next().context("missing PV value")?.parse()?;
        let final_spread: i32 = fields.next().context("missing PV spread")?.parse()?;
        ensure!(
            spread.checked_add(value) == Some(final_spread),
            "invalid PV spread"
        );
        return Ok((Action::Pass, 0));
    }
    if keyword == "pass" {
        return Ok((Action::Pass, raw_score(fields)?));
    }
    if let Some(tile_string) = pos.strip_prefix('-').filter(|s| !s.is_empty()) {
        return Ok((Action::Exchange(rack(tile_string)?), raw_score(fields)?));
    }
    let word = fields.next().context("missing word")?;
    if ["ex", "exch", "exchange", "-"].contains(&keyword.as_str()) {
        return Ok((
            Action::Exchange(rack(word.trim_end_matches(')'))?),
            raw_score(fields)?,
        ));
    }
    ensure!(pos.is_ascii() && pos.len() >= 2, "invalid position");
    let horizontal = pos.as_bytes()[0].is_ascii_digit();
    let (column, number) = if horizontal {
        (&pos[pos.len() - 1..], &pos[..pos.len() - 1])
    } else {
        pos.split_at(1)
    };
    let r = number.parse::<usize>()?;
    let c = column.as_bytes()[0];
    ensure!(
        (1..=15).contains(&r) && (b'A'..=b'O').contains(&c),
        "off board"
    );
    let (mut r, mut c) = (r - 1, usize::from(c - b'A'));
    let mut tiles = Vec::new();
    for ch in word.bytes().filter(|&c| c != b'(' && c != b')') {
        ensure!(r < 15 && c < 15, "word crossed edge");
        let q = r * 15 + c;
        if board[q] == 0 {
            ensure!(ch.is_ascii_alphabetic(), "expected placed letter");
            tiles.push(
                ((q as u16 + 1) << 6)
                    | (u16::from(ch.is_ascii_lowercase()) << 5)
                    | u16::from(ch.to_ascii_uppercase() - b'A'),
            );
        } else {
            ensure!(
                ch == b'.' || ch.to_ascii_uppercase() == b'A' + (board[q] & 127) - 1,
                "play-through mismatch"
            )
        }
        if horizontal { c += 1 } else { r += 1 }
    }
    ensure!((1..=7).contains(&tiles.len()), "invalid placement length");
    let mut slots = [0; 7];
    slots[..tiles.len()].copy_from_slice(&tiles);
    Ok((Action::Place(slots), raw_score(fields)?))
}

fn value(rack: &Rack) -> i32 {
    const POINTS: [i32; 27] = [
        1, 3, 3, 2, 1, 4, 2, 4, 1, 8, 5, 1, 3, 1, 1, 3, 10, 1, 1, 1, 1, 4, 4, 8, 4, 10, 0,
    ];
    rack.iter()
        .zip(POINTS)
        .map(|(&n, p)| i32::from(n) * p)
        .sum()
}
// A scoreless finish after a refill has no subsequent rack snapshot. Reuse
// only the deterministic deal for that rack; the settlement below uses no
// scores or terminal flags from the deal witness.
fn final_draw_rack(seed: u64, actions: &[Action], seat: usize, kwg: &Kwg) -> Result<Rack> {
    let mut witness = Referee::new(seed);
    for &action in actions {
        witness
            .play(action.try_into().map_err(anyhow::Error::msg)?, |w| {
                kwg.contains_word(w)
            })
            .map_err(anyhow::Error::msg)?;
    }
    Ok(witness
        .observation(if seat == 0 { Seat::First } else { Seat::Second })
        .own
        .rack)
}
fn audit(game: &Game, leg: usize, pair: &Pair, kwg: &Kwg) -> Result<usize> {
    ensure!(
        game.expired_actor.is_none(),
        "forfeit instead of terminal settlement"
    );
    ensure!(game.seats == [leg, 1 - leg], "seat swap");
    let mut board = [0; 225];
    let mut scores = [0; 2];
    let mut scoreless = 0;
    let mut spent = [0u64; 2];
    let mut terminal = false;
    let mut actions = Vec::with_capacity(game.turns.len());
    for (ply, t) in game.turns.iter().enumerate() {
        let seat = ply % 2;
        ensure!(
            !terminal && t.actor == game.seats[seat],
            "unexpected turn {ply}"
        );
        ensure!(t.elapsed_ns > 0, "missing time on ply {ply}");
        spent[seat] = spent[seat]
            .checked_add(t.elapsed_ns)
            .context("clock overflow")?;
        ensure!(spent[seat] < pair.clock_ns, "expired clock on ply {ply}");
        let held = rack(&t.racks[seat])?;
        let row = t.row.as_deref().context("missing native move")?;
        let (action, raw) = decode(
            row,
            &board,
            (pair.players[t.actor] == "magpie"
                && t.bag_count == 0
                && pair
                    .args
                    .get(10)
                    .is_some_and(|mode| matches!(mode.as_str(), "phase" | "strong" | "strong-simlate" | "strong-peg-guard" | "strong-hybrid")))
            .then_some(scores[seat] - scores[1 - seat]),
        )
        .with_context(|| format!("ply {ply}: {row}"))?;
        let generated = movegen::generate(kwg, &board, &[held], t.bag_count);
        let mv = generated
            .iter()
            .find(|m| m.action == action)
            .with_context(|| format!("scalar rejected ply {ply}: {row}"))?;
        ensure!(
            mv.score == raw,
            "ply {ply}: {row}: scalar score {}",
            mv.score
        );
        actions.push(action);
        if let Action::Place(slots) = action {
            for slot in slots.into_iter().take_while(|&s| s != 0) {
                board[(slot as usize >> 6) - 1] =
                    ((slot as u8 & 31) + 1) | (((slot & 32) as u8) << 2);
            }
        }
        scores[seat] += raw;
        scoreless = if raw == 0 { scoreless + 1 } else { 0 };
        let leave = std::array::from_fn(|i| held[i] - mv.consumed[i]);
        let out = t.bag_count == 0 && leave == [0; 27];
        terminal = out || scoreless == 6;
        if terminal {
            let opp = value(&rack(&t.racks[1 - seat])?);
            scores[1 - seat] -= opp;
            if out {
                scores[seat] += opp
            } else {
                let final_rack = if t.bag_count > 0 && mv.consumed != [0; 27] {
                    final_draw_rack(pair.seed, &actions, seat, kwg)?
                } else {
                    leave
                };
                scores[seat] -= value(&final_rack);
            }
        }
    }
    ensure!(terminal, "truncated before terminal settlement");
    ensure!(
        scores == game.score,
        "settlement {scores:?} differs from {:?}",
        game.score
    );
    ensure!(
        u128::from(game.wall_ns) >= spent.iter().map(|&x| u128::from(x)).sum(),
        "wall clock shorter than player clocks"
    );
    Ok(game.turns.len())
}
fn main() -> Result<()> {
    let args: Vec<_> = env::args_os().skip(1).map(PathBuf::from).collect();
    ensure!(
        (2..=3).contains(&args.len()),
        "usage: audit DIRECTORY_OR_PAIR_JSON KWG [CRAB_ARENA_EXE]"
    );
    let (root, kwg_path) = (&args[0], &args[1]);
    let kwg = Kwg::from_bytes(&fs::read(kwg_path)?).map_err(anyhow::Error::msg)?;
    let default_arena =
        env::current_exe()?.with_file_name(format!("crab-arena{}", env::consts::EXE_SUFFIX));
    let arena = args.get(2).unwrap_or(&default_arena);
    let gate = root.is_dir();
    let files: Vec<_> = if gate {
        (0..100)
            .map(|i| root.join(format!("pair-{i:04}.json")))
            .chain((0..16).map(|i| root.join(format!("self/pair-{i:04}.json"))))
            .collect()
    } else {
        vec![root.clone()]
    };
    let mut digest = Sha256::new();
    let mut turns = 0;
    for (i, path) in files.iter().enumerate() {
        let bytes = fs::read(path).with_context(|| path.display().to_string())?;
        digest.update(Sha256::digest(&bytes));
        let pair: Pair =
            serde_json::from_slice(&bytes).with_context(|| path.display().to_string())?;
        ensure!(pair.games.len() == 2, "incomplete pair {}", path.display());
        if gate {
            let (seed, players) = if i < 100 {
                (1000 + i, ["macondo", "magpie"])
            } else {
                (2000 + i - 100, ["magpie", "magpie"])
            };
            ensure!(
                pair.seed == seed as u64
                    && pair.players == players
                    && pair.clock_ns == 60_000_000_000,
                "wrong seed, matchup, or clock in {}",
                path.display()
            );
        }
        let replay = Command::new(arena)
            .arg("replay")
            .arg(path)
            .arg(kwg_path)
            .output()
            .context("launch release crab-arena replay")?;
        ensure!(
            replay.status.success(),
            "{}: {}",
            path.display(),
            String::from_utf8_lossy(&replay.stderr)
        );
        for (leg, g) in pair.games.iter().enumerate() {
            turns += audit(g, leg, &pair, &kwg)
                .with_context(|| format!("{} leg {leg}", path.display()))?;
        }
    }
    println!(
        "verified {} pairs, {} games, {turns} turns; corpus SHA256 {:x}",
        files.len(),
        2 * files.len(),
        digest.finalize()
    );
    Ok(())
}
