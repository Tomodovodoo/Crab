//! The arena's external-engine line protocol, for match runners built on
//! `crab_arena/src/search.rs`: one request per line,
//! `MODE TIME BAG CGP` or `MODE TIME BAG PRIOR_CGP|PLAY|RACK`, answered with
//! the Macondo-shaped text that runner parses, `ARENA_CLOCK` with what the
//! turn did with its time, and `ARENA_END`. TIME is the ms for this move, or
//! the player's clock as `time=MS[,inc=MS][,basetime=MS][,movetime=MS]`. It
//! runs from the moment the line arrives. Every mode plays the champion's
//! turn; the mode only picks the reply's shape.
use super::{Engine, Options, Sink, TurnRequest, clock::{Prompt, Spent, Stated}, emit, position::{Position, parse_rack}, siu::Lines};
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
    // the player is built: also a GPU engine that Crab chose by itself, since
    // a reply here cannot say that another engine worked it out.
    e.resolve_racknet();
    e.warm_all();
    if let Some(who) = e.ready() {
        eprintln!("crab: ready: {who}");
    }
    serve_with(lines, e, out)
}

/// A request's TIME.
pub(super) fn time(text: &str) -> Option<Stated> {
    let mut stated = Stated::default();
    if stated.set("movetime", text).is_none() {
        for field in text.split(',') {
            let (name, value) = field.split_once('=')?;
            stated.set(name, value)?;
        }
    }
    stated.orphan().is_none().then_some(stated)
}

/// The reply text for one row (`8D WO.D 26`, `-ABC 0`, `(Pass) 0`).
fn reply(mode: &str, row: &str, clock: &Spent) -> Result<String> {
    let (play, points) = row.rsplit_once(' ').context("missing points")?;
    let _: i32 = points.parse()?;
    let text = match mode {
        "strongend" | "end" => format!("1) {play} ({points})"),
        "peg" | "guardpeg" | "elitepeg" => format!("1: {row}\nWinner: {play}"),
        "static" => format!("1: {row}"),
        _ => format!("ARENA_INFER_COUNT 0\nSim winner: {play}\nIters\n{row}"),
    };
    Ok(format!("{text}\nARENA_CLOCK {}\nARENA_END", clock.keys()))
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
    let _prompt = Prompt::raise();
    let mut told = false;
    for (i, line) in lines.enumerate() {
        let arrived = super::siu::arrived();
        let line = line.trim().to_string();
        if line.is_empty() {
            continue;
        }
        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| -> Result<String> {
            let [mode, clock, bag, query]: [&str; 4] = line
                .splitn(4, ' ')
                .collect::<Vec<_>>()
                .try_into()
                .map_err(|_| anyhow!("expected MODE TIME BAG CGP"))?;
            let time = time(clock).with_context(|| format!("expected TIME as MS or time=MS[,inc=MS][,basetime=MS][,movetime=MS], not {clock}"))?;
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
            // A word list fetched for this row is not on the turn's clock.
            let arrived = crab_arena::lexica::not_before_fetch(arrived);
            let played = e.play(TurnRequest { time, default_ms: 0, arrived, seed: i as u64 + 1, threads: None, rack_model: None, conditional: false })?;
            if let Some(why) = played.error {
                eprintln!("crab: error: x-crab-turn-failed {why:#}");
            }
            if played.trace.contains(super::NO_LAST_MOVE) && !std::mem::replace(&mut told, true) {
                eprintln!("crab: {} (said once a session)", super::no_last_move_notice());
            }
            let row = crate::crab::render_row(played.action, played.score, "");
            reply(mode, row.trim_end_matches(" []"), &played.clock)
        }))
        .unwrap_or_else(|p| Err(anyhow!("x-crab-internal {}", super::panic_text(&*p))));
        match result {
            Ok(text) => emit(&out, &text),
            Err(err) => emit(&out, &format!("ERROR: {err:#}\nARENA_END")),
        }
    }
    e.finish();
    Ok(())
}
