//! Variance-reduced targets for the two auxiliary scalars of the continuous fit.
//!
//! One backward pass per game in seat 0's frame, then flipped to each row's mover.
//! Both scalars start from the settled result Z (the proved value where a proof ended
//! the game) and subtract the refill luck of every draw the row's input cannot see:
//! a fixed circular control, which has mean zero given the state
//! before the draw.
//!
//! - Spread scalar: Z minus the luck of the drawer's KLV rack value. No bootstrap.
//! - Match-point scalar: at a turn searched with 2,048 or more net evaluations the
//!   return is blended toward that turn's root value V of the played move,
//!   `Y_t = (1 - lam) V_{t+1} + lam (Y_{t+1} - l_t)`. Below 2,048, and at bags 0-7
//!   where no root value is recorded, lam is 1.
//!
//! The draw after ply t is weighted by lam because the next mover's search never saw
//! it. A row's input holds the opponent's pre-refill kept leave, so the row also
//! subtracts the luck of the opponent's previous draw. V is the next mover's view and
//! ignores the row mover's kept leave: a small bias, on the auxiliary head only.
use super::*;
use crab_core::{Rack, movegen::Action, player::match_expectation, referee::BagReplay};

/// Turns searched with at least this many net evaluations supply a bootstrap value.
const DEEP_EVALUATIONS: u64 = 2048;

#[derive(Deserialize)]
struct ActionLine {
    #[serde(flatten)]
    event: gen0::Event,
    exchanged_tiles: Option<Rack>,
}

#[derive(Deserialize)]
struct TurnLine {
    seat: usize,
    bag: usize,
    action: Option<ActionLine>,
    #[serde(default)]
    search_mode: Option<String>,
    #[serde(default)]
    finalist_means: Vec<f64>,
    #[serde(default)]
    explore_rank: Option<usize>,
}

/// Refill luck of one draw in seat 0's frame.
#[derive(Clone, Copy, Default)]
struct Luck {
    mp: f64,
    spread: f64,
}

/// A row's two targets in its mover's frame, and the kept leave the replay rebuilt.
pub(super) struct RowAux {
    pub kept: Rack,
    pub mp: f64,
    pub spread: f64,
}

#[derive(Default)]
pub(super) struct GameAux {
    /// Keyed by the turn's ply within this game.
    pub rows: BTreeMap<u16, RowAux>,
    /// Turns whose root value entered the match-point return.
    pub blended: usize,
    pub draws: usize,
}

/// KLV2 ends at six tiles. A full rack is the mean over its seven single-tile discards.
fn rack_value(l: &Klv, rack: &Rack) -> f64 {
    if rack.iter().map(|&n| u32::from(n)).sum::<u32>() < 7 {
        return f64::from(l.leave_value(rack));
    }
    let mut total = 0.;
    for i in 0..27 {
        if rack[i] > 0 {
            let mut six = *rack;
            six[i] -= 1;
            total += f64::from(rack[i]) * f64::from(l.leave_value(&six));
        }
    }
    total / 7.
}

/// The realized draw is the last `k` tiles. Its mean is taken over the cyclic windows
/// of the physical bag, each equally likely given the state before the draw.
#[allow(clippy::too_many_arguments)]
fn draw_luck(l: &Klv, tiles: &[u8], k: usize, kept: &Rack, other: &Rack, seat: usize, margin: i32, next_bag: usize) -> Luck {
    let n = tiles.len();
    if k == 0 || k >= n {
        return Luck::default();
    }
    let sign = if seat == 0 { 1. } else { -1. };
    let opposing = rack_value(l, other);
    let own: Vec<f64> = (0..n)
        .map(|start| {
            let mut rack = *kept;
            for j in 0..k {
                rack[usize::from(tiles[(start + j) % n])] += 1;
            }
            rack_value(l, &rack)
        })
        .collect();
    let mp = |own: f64| match_expectation::value(f64::from(margin) + sign * (own - opposing), next_bag, 1 - seat, false);
    let actual = own[n - k];
    let mean_own = own.iter().sum::<f64>() / n as f64;
    let mean_mp = own.iter().map(|&o| mp(o)).sum::<f64>() / n as f64;
    Luck { mp: mp(actual) - mean_mp, spread: sign * (actual - mean_own) }
}

struct Replay {
    bag: BagReplay,
    racks: [Rack; 2],
    /// Seat 0's score minus seat 1's.
    margin: i32,
}

impl Replay {
    /// Apply one recorded move. Returns the mover's kept leave and the luck of its refill.
    fn step(&mut self, l: &Klv, t: &TurnLine, a: &ActionLine) -> Result<(Rack, Luck)> {
        let s = t.seat;
        ensure!(s < 2 && t.bag == self.bag.tiles().len(), "bag count differs from the record");
        let (used, exchange) = match a.event.action {
            gen0::PublicAction::Place(slots) => (Action::Place(slots).consumed(), false),
            gen0::PublicAction::Exchange(_) => (a.exchanged_tiles.context("missing exchanged tiles")?, true),
            gen0::PublicAction::Pass => ([0; 27], false),
        };
        let mut kept = self.racks[s];
        for (have, &n) in kept.iter_mut().zip(&used) {
            *have = have.checked_sub(n).context("rack lacks a played tile")?;
        }
        let n = self.bag.tiles().len();
        let count = used.iter().map(|&n| usize::from(n)).sum::<usize>();
        let k = if exchange { count } else { count.min(n) };
        self.margin += if s == 0 { a.event.score } else { -a.event.score };
        let next_bag = if exchange { n } else { n - k };
        let luck = draw_luck(l, self.bag.tiles(), k, &kept, &self.racks[1 - s], s, self.margin, next_bag);
        let drawn = self.bag.draw(k);
        if exchange {
            self.bag.put_back(&used);
        }
        self.racks[s] = std::array::from_fn(|i| kept[i] + drawn[i]);
        Ok((kept, luck))
    }
}

fn turns(dir: &Path) -> Result<Vec<TurnLine>> {
    BufReader::new(fs::File::open(dir.join("turns.jsonl"))?)
        .lines()
        .map(|line| Ok(serde_json::from_str(&line?)?))
        .collect()
}

/// Net evaluations of a turn's budget class, from the game's own manifest.
fn budget(manifest: &Value, mode: &str) -> Option<u64> {
    if let Some(classes) = manifest["classes"].as_array() {
        return classes.iter().find(|c| c["name"] == mode).and_then(|c| c["net_evaluations"].as_u64());
    }
    // Before the budget classes a turn was "fast" or "deep".
    manifest.get(mode).and_then(|m| m["net_evaluations"].as_u64())
}

fn match_points(spread: f64) -> f64 {
    if spread > 0. { 1. } else if spread < 0. { 0. } else { 0.5 }
}

/// Targets for every turn of one game. `z0` is the settled spread in seat 0's frame.
pub(super) fn game(dir: &Path, manifest: &Value, z0: i32, l: &Klv, lam_deep: f64) -> Result<GameAux> {
    let seed = manifest["seed"].as_u64().context("missing seed")?;
    // A suffix game continues its source game from the entry turn on a reshuffled bag.
    // The luck of the last draw before the entry still belongs to the first suffix row.
    let (mut replay, before) = match manifest.get("entry") {
        None => {
            let (bag, racks) = BagReplay::new(seed);
            (Replay { bag, racks, margin: 0 }, Luck::default())
        }
        Some(e) => {
            let source = Path::new(e["source_game"].as_str().context("missing source game")?);
            let entry_turn = e["entry_turn"].as_u64().context("missing entry turn")? as usize;
            let (bag, racks) = BagReplay::new(e["source_seed"].as_u64().context("missing source seed")?);
            let mut replay = Replay { bag, racks, margin: 0 };
            let mut before = Luck::default();
            let prefix = turns(source)?;
            ensure!(prefix.len() >= entry_turn, "source game is shorter than the entry turn");
            for t in &prefix[..entry_turn] {
                before = replay.step(l, t, t.action.as_ref().context("entry after the source game ended")?)?.1;
            }
            replay.bag.reshuffle(e["reshuffle_seed"].as_u64().unwrap_or(seed));
            (replay, before)
        }
    };
    let lines = turns(dir)?;
    let played: Vec<_> = lines.iter().take_while(|t| t.action.is_some()).collect();
    let mut kept = Vec::with_capacity(played.len());
    let mut luck = Vec::with_capacity(played.len());
    // Root value of the played move in seat 0's match points, at deep turns only.
    let mut root = Vec::with_capacity(played.len());
    let mut out = GameAux::default();
    for t in &played {
        let (k, d) = replay.step(l, t, t.action.as_ref().unwrap())?;
        out.draws += usize::from(d.mp != 0. || d.spread != 0.);
        kept.push(k);
        luck.push(d);
        let deep = t.search_mode.as_deref().and_then(|m| budget(manifest, m)).is_some_and(|b| b >= DEEP_EVALUATIONS);
        root.push(match t.finalist_means.get(t.explore_rank.unwrap_or(0)) {
            Some(&v) if deep && lam_deep < 1. => {
                ensure!((0. ..=1.).contains(&v), "root value outside [0, 1]");
                Some(if t.seat == 0 { v } else { 1. - v })
            }
            _ => None,
        });
    }
    out.blended = root.iter().flatten().count();
    let z = f64::from(z0);
    let (mut y_mp, mut y_spread) = (match_points(z), z);
    for t in (0..played.len()).rev() {
        y_mp -= luck[t].mp;
        if let Some(Some(v)) = root.get(t + 1) {
            y_mp = (1. - lam_deep) * v + lam_deep * y_mp;
        }
        y_spread -= luck[t].spread;
        let hidden = if t == 0 { before } else { luck[t - 1] };
        let (mp, spread) = (y_mp - hidden.mp, y_spread - hidden.spread);
        let mover = played[t].seat == 0;
        out.rows.insert(t as u16, RowAux {
            kept: kept[t],
            mp: if mover { mp } else { 1. - mp },
            spread: if mover { spread } else { -spread },
        });
    }
    Ok(out)
}
