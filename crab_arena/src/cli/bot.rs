//! The arena's external-engine line protocol, for match runners built on
//! `crab_arena/src/search.rs`: one request per line,
//! `MODE MS BAG CGP` or `MODE MS BAG PRIOR_CGP|PLAY|RACK`, answered with the
//! Macondo-shaped text that runner parses and `ARENA_END`. Every mode plays
//! the champion's turn within MS; the mode only picks the reply's shape.
use super::{Engine, Options, Sink, emit, position::{Position, parse_rack}, siu::Lines};
use anyhow::{Context, Result, anyhow, ensure};
use crab_core::{movegen::Action, referee::{Placed, Tile, score}};

/// A match runner wants missing word lists to fail at once, before the
/// first row: `--lexicon`'s are loaded at the start. The bot is an
/// interactive mode: without a GPU or weights the hybrid plays crab-deep-v2.
pub fn run(opts: &Options, out: Sink) -> Result<()> {
    run_on(super::siu::stdin_lines(), opts, out)
}

/// `run` on the given request lines instead of stdin.
pub(super) fn run_on(lines: Lines, opts: &Options, out: Sink) -> Result<()> {
    super::allow_fallback("bot");
    let mut e = Engine::new(opts);
    e.use_lexicon(&opts.lexicon)?;
    // The bot has no handshake and its runner times every row: RackNet V2,
    // when the rack model uses it, resolves before the first request, and
    // the player is built.
    e.resolve_racknet();
    e.warm();
    serve_with(lines, e, out)
}

/// The reply text for one row (`8D WO.D 26`, `-ABC 0`, `(Pass) 0`).
fn reply(mode: &str, row: &str) -> Result<String> {
    let (play, points) = row.rsplit_once(' ').context("missing points")?;
    let _: i32 = points.parse()?;
    let text = match mode {
        "strongend" | "end" => format!("1) {play} ({points})"),
        "peg" | "guardpeg" | "elitepeg" => format!("1: {row}\nWinner: {play}"),
        "static" => format!("1: {row}"),
        _ => format!("ARENA_INFER_COUNT 0\nSim winner: {play}\nIters\n{row}"),
    };
    Ok(format!("{text}\nARENA_END"))
}

/// A prior position, the opponent's placement on it, and our rack.
fn with_history(before: Position, play: &str, rack: &str, kwg: &crab_core::movegen::Kwg) -> Result<Position> {
    // No turn after the game has ended.
    before.live()?;
    let (action, _) = crab_arena::arena_record::action(&format!("{play} 0"), &before.board, false)?;
    let action = super::position::from_referee(action);
    let Action::Place(slots) = action else { return Err(anyhow!("history play must be a placement")) };
    let placed: Vec<Placed> = crab_core::lanes::placed_tiles(&slots)
        .map(|(sq, byte)| Placed { square: sq as u8, tile: Tile { letter: (byte & 127) - 1, blank: byte & 128 != 0 } })
        .collect();
    let points = score(&before.board, &placed, |w| kwg.contains_word(w)).map_err(|e| anyhow!("history score: {e}"))?;
    before.play(action, points).without_opponent_tiles().with_rack(parse_rack(rack)?)
}

pub fn serve(lines: Lines, opts: &Options, out: Sink) -> Result<()> {
    serve_with(lines, Engine::new(opts), out)
}

fn serve_with(lines: Lines, mut e: Engine, out: Sink) -> Result<()> {
    for (i, line) in lines.enumerate() {
        let line = line.trim().to_string();
        if line.is_empty() {
            continue;
        }
        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| -> Result<String> {
            let [mode, ms, bag, query]: [&str; 4] = line
                .splitn(4, ' ')
                .collect::<Vec<_>>()
                .try_into()
                .map_err(|_| anyhow!("expected MODE MS BAG CGP"))?;
            let ms: u64 = ms.parse()?;
            let bag: usize = bag.parse()?;
            // Each request's own lexicon (`-lex`), the session's otherwise.
            let (data, pos) = match query.split('|').collect::<Vec<_>>().as_slice() {
                [cgp] => e.parse_cgp(cgp)?,
                [prior, play, rack] => {
                    let (data, before) = e.parse_cgp(prior)?;
                    let pos = with_history(before, play, rack, &data.kwg)?;
                    (data, pos)
                }
                _ => return Err(anyhow!("expected CGP or PRIOR|PLAY|RACK")),
            };
            e.commit(data, pos.clone());
            ensure!(pos.bag()? == bag, "the CGP has bag {} not {bag}", pos.bag()?);
            // The game path, as the arena plays it.
            let (action, points, _) = e.champion_turn(ms, i as u64 + 1, false)?;
            let row = crate::crab::render_row(action, points, "");
            reply(mode, row.trim_end_matches(" []"))
        }))
        .unwrap_or_else(|p| Err(anyhow!("x-crab-internal {}", super::panic_text(&*p))));
        match result {
            Ok(text) => emit(&out, &text),
            Err(err) => emit(&out, &format!("ERROR: {err:#}\nARENA_END")),
        }
    }
    Ok(())
}
