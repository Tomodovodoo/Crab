//! Shared match transcript format and move decoding for the arena and archive reader.
use anyhow::{Context, Result, ensure};
use crab_core::{
    Rack,
    referee::{Action, Board, Placed, Public, Tile},
};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

#[derive(Debug, Serialize, Deserialize, PartialEq)]
pub struct Turn {
    pub actor: usize,
    pub cgp: String,
    pub racks: [String; 2],
    pub bag_count: usize,
    pub elapsed_ns: u64,
    /// On-turn process CPU (all threads), when Windows accounting was enabled.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cpu_ns: Option<u64>,
    /// Wall-clock anchor for matching on-turn hardware samples to this decision.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dispatch_unix_ms: Option<u64>,
    /// What the turn was offered: Crab's target, or an outside engine's
    /// share. Before 22 December 2026 the share was recorded for Crab too.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub budget_ms: Option<u64>,
    /// What a Crab player's allocator gave the turn.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub grant: Option<Grant>,
    // First ranked native output row, including the raw placement score.
    pub row: Option<String>,
    /// Whether a rack model other than uniform can read the mover's root
    /// (`crab_core::belief::readable`, the engine's own rule): where
    /// racknet and bayesian change the deal. Absent in older records.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub readable: Option<bool>,
    /// For a Crab seat: whether its search read the root with the rack
    /// model (a prepared belief reached the search), by the search's own
    /// account. None for other engines and older records.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub belief_used: Option<bool>,
}
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct Grant {
    /// Microseconds from dispatch to the target.
    pub us: u64,
    /// The same for the hard limit. Absent in older records, as is `clock` as
    /// the source: those name one of the allocators there were.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub hard_us: Option<u64>,
    pub source: String,
    /// `early` when the move came back more than 10 ms before the target,
    /// `grant` when the search ran to it, `extended` when it ran on towards
    /// the hard limit, `expired` when the turn lost on time.
    pub stop: String,
}

impl Grant {
    pub fn of(grant: crab_core::player::clock::Grant, stop: &str) -> Self {
        let us = |time: std::time::Duration| time.as_micros() as u64;
        Self { us: us(grant.target), hard_us: Some(us(grant.hard)), source: "clock".into(), stop: stop.into() }
    }
}

#[derive(Debug, Serialize, Deserialize)]
pub struct Game {
    pub seats: [usize; 2],
    pub turns: Vec<Turn>,
    pub score: [i32; 2],
    pub expired_actor: Option<usize>,
    pub wall_ns: u64,
    /// The player each actor really ran, by actor, with its network's digest.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub actual: Option<[Actual; 2]>,
}
/// What ran for a named player: a CPU fallback names `crab-deep-v2` here.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct Actual {
    pub player: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model_sha256: Option<String>,
    /// The RackNet this seat bound, as the match's `racknet` names it, when
    /// its rack model draws from RackNet: forks and replays record it too.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub racknet: Option<String>,
}
#[derive(Serialize, Deserialize)]
pub struct Match {
    pub args: Vec<String>,
    pub players: [String; 2],
    pub builds_sha256: [String; 2],
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub crab_exe_sha256: Option<String>,
    pub kwg_sha256: String,
    pub seed: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub policy_seed: Option<u64>,
    pub clock_ns: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub second_clock_ns: Option<u64>,
    /// Time added after each move, by player, where there is any.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub increment_ns: Option<[u64; 2]>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cap_ms: Option<u64>,
    /// Allocators that records before 22 December 2026 could select by player.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub crab_clock_v1: Option<[bool; 2]>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub crab_clock_v2: Option<[bool; 2]>,
    /// Each player's rack model. A record made before SNIS tags its seats
    /// `bayesian`, which replays the old blocking path; this tag is the
    /// only way to reach it, as no command-line name selects it. SNIS
    /// seats are tagged `bayesian-snis`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rack_belief: Option<[crab_core::belief::RackBelief; 2]>,
    /// Which RackNet each player ran, in player order, when either used it:
    /// `v2 <file> sha256:<prefix>`, `v1 built-in` or `uniform (racknet
    /// lexicon mismatch)`, and null for a player not on racknet (bayesian
    /// seats draw from RackNet too, so they are bound and recorded alike).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub racknet: Option<[Option<String>; 2]>,
    pub games: Vec<Game>,
}
pub fn hash(bytes: &[u8]) -> String {
    format!("{:x}", Sha256::digest(bytes))
}
pub fn rack(counts: Rack) -> String {
    counts
        .iter()
        .zip(b"ABCDEFGHIJKLMNOPQRSTUVWXYZ?")
        .flat_map(|(&n, &c)| std::iter::repeat_n(char::from(c), n.into()))
        .collect()
}
pub fn cgp(p: &Public, rack: &str) -> String {
    let rows: Vec<_> = p
        .board
        .chunks_exact(15)
        .map(|row| {
            let mut text = String::new();
            let mut empty = 0;
            for cell in row {
                if let Some(t) = cell {
                    if empty > 0 {
                        text.push_str(&empty.to_string());
                        empty = 0;
                    }
                    text.push(char::from(if t.blank { b'a' } else { b'A' } + t.letter));
                } else {
                    empty += 1;
                }
            }
            if empty > 0 {
                text.push_str(&empty.to_string());
            }
            text
        })
        .collect();
    format!(
        "{} {rack}/ {}/{} {}",
        rows.join("/"),
        p.scores[p.turn],
        p.scores[1 - p.turn],
        p.scoreless
    )
}

fn nonplacement_score(mut fields: std::str::SplitWhitespace) -> Result<i32> {
    let first = fields.next().context("missing nonplacement score")?;
    let raw = if first.bytes().all(|c| c.is_ascii_uppercase() || c == b'?') {
        fields.next().context("missing score after leave")?
    } else {
        first
    };
    let score = raw.parse::<i32>().context("invalid nonplacement score")?;
    ensure!(score == 0, "nonplacement scored {score}");
    Ok(score)
}

pub fn action(row: &str, board: &Board, magpie_endgame: bool) -> Result<(Action, i32)> {
    let mut fields = row.split_whitespace();
    let pos = fields.next().context("empty move")?;
    if pos.trim_matches(['(', ')']).eq_ignore_ascii_case("pass")
        || pos == "-" && fields.clone().next().is_none()
    {
        if pos == "-" {
            return Ok((Action::Pass, 0));
        }
        if magpie_endgame && pos == "pass" && !row.ends_with("[endgame-no-pv]") {
            // MAGPIE prints variation value and resulting spread here.
            if let Some(values) = row.strip_prefix("pass (6 zeros) ") {
                fields = values.split_whitespace();
            }
            for _ in 0..2 {
                fields
                    .next()
                    .context("missing endgame value/spread")?
                    .parse::<i32>()?;
            }
            return Ok((Action::Pass, 0));
        }
        return Ok((Action::Pass, nonplacement_score(fields)?));
    }
    if pos.starts_with('-')
        || ["ex", "exch", "exchange"].contains(&pos.trim_start_matches('(').to_lowercase().as_str())
    {
        let mut counts = [0; 27];
        for c in (if pos.starts_with('-') && pos.len() > 1 {
            &pos[1..]
        } else {
            fields
                .next()
                .context("missing exchange tiles")?
                .trim_end_matches(')')
        })
        .bytes()
        {
            let k = b"ABCDEFGHIJKLMNOPQRSTUVWXYZ?"
                .iter()
                .position(|&t| t == c)
                .context("invalid exchange")?;
            counts[k] += 1;
        }
        return Ok((Action::Exchange(counts), nonplacement_score(fields)?));
    }
    let word = fields.next().context("missing placement tiles")?;
    let horizontal = pos.as_bytes()[0].is_ascii_digit();
    ensure!(pos.is_ascii() && pos.len() >= 2, "bad coordinate {pos}");
    let (number, col) = if horizontal {
        pos.split_at(pos.len() - 1)
    } else {
        (&pos[1..], &pos[..1])
    };
    let mut r = number
        .parse::<usize>()?
        .checked_sub(1)
        .context("row zero")?;
    ensure!(("A"..="O").contains(&col), "bad column");
    let mut c = (col.as_bytes()[0] - b'A') as usize;
    let mut placed = Vec::new();
    for ch in word.bytes().filter(|ch| !b"()".contains(ch)) {
        ensure!(r < 15 && c < 15, "off board");
        let square = r * 15 + c;
        if let Some(tile) = board[square] {
            ensure!(
                ch == b'.' || ch.to_ascii_uppercase() == b'A' + tile.letter,
                "play-through mismatch"
            );
        } else {
            ensure!(ch.is_ascii_alphabetic(), "missing tile");
            placed.push(Placed {
                square: square as u8,
                tile: Tile {
                    letter: ch.to_ascii_uppercase() - b'A',
                    blank: ch.is_ascii_lowercase(),
                },
            });
        }
        if horizontal { c += 1 } else { r += 1 }
    }
    let points = fields
        .find_map(|s| s.parse::<i32>().ok())
        .context("missing raw score")?;
    Ok((Action::Place(placed), points))
}

pub fn strong_mode(mode: &str) -> bool {
    matches!(
        mode,
        "strong" | "strong-simlate" | "strong-peg-guard" | "strong-hybrid"
    )
}
