//! Check individual Macondo exports (GRAPH [EXPORT ...]) or a complete corpus (GRAPH --corpus MANIFEST).
use crab_core::{
    Rack,
    movegen::{Action, Kwg, generate},
};
use serde::Deserialize;
use sha2::{Digest, Sha256};
use std::{
    collections::{BTreeMap, BTreeSet},
    env, fs,
    path::{Path, PathBuf},
    time::{Duration, Instant},
};

#[derive(Deserialize)]
struct Export {
    lexicon: String,
    engine: String,
    schema: u32,
    kwg_sha256: String,
    position: Position,
    worlds: Vec<Vec<Scored>>,
}
#[derive(Deserialize)]
struct Position {
    game_id: String,
    ply: usize,
    board: String,
    racks: Vec<String>,
    bag: usize,
}
#[derive(Deserialize)]
struct Scored {
    score: i32,
    #[serde(flatten)]
    action: Reference,
}
#[derive(Deserialize)]
#[serde(tag = "kind", rename_all = "lowercase")]
enum Reference {
    Pass,
    Exchange { exchange: String },
    Place { tiles: Vec<Tile> },
}
#[derive(Deserialize)]
struct Tile {
    square: u8,
    letter: char,
    blank: bool,
}

fn rack(text: &str) -> Rack {
    assert!(text.len() <= 7);
    let mut r = [0; 27];
    for c in text.bytes() {
        r[match c {
            b'A'..=b'Z' => (c - b'A') as usize,
            b'?' => 26,
            _ => panic!("invalid rack {text}"),
        }] += 1;
    }
    r
}

fn board(text: &str) -> [u8; 225] {
    let mut board = [0; 225];
    let rows: Vec<_> = text.split('/').collect();
    assert_eq!(rows.len(), 15);
    for (row, line) in rows.into_iter().enumerate() {
        let mut col = 0;
        let mut chars = line.bytes().peekable();
        while let Some(c) = chars.next() {
            if c.is_ascii_digit() {
                let mut run = usize::from(c - b'0');
                while let Some(d) = chars.next_if(u8::is_ascii_digit) {
                    run = run * 10 + usize::from(d - b'0');
                    assert!(run <= 15);
                }
                assert!(run > 0);
                col += run;
            } else {
                assert!(col < 15 && c.is_ascii_alphabetic());
                board[row * 15 + col] =
                    (c.to_ascii_uppercase() - b'A' + 1) | (u8::from(c.is_ascii_lowercase()) << 7);
                col += 1;
            }
            assert!(col <= 15);
        }
        assert_eq!(col, 15);
    }
    board
}

impl Reference {
    fn key(self) -> Action {
        match self {
            Self::Pass => Action::Pass,
            Self::Exchange { exchange } => Action::Exchange(rack(&exchange)),
            Self::Place { mut tiles } => {
                assert!((1..=7).contains(&tiles.len()));
                tiles.sort_by_key(|t| t.square);
                assert!(tiles.windows(2).all(|t| t[0].square != t[1].square));
                let mut slots = [0; 7];
                for (slot, t) in slots.iter_mut().zip(tiles) {
                    assert!(t.square < 225 && t.letter.is_ascii_uppercase());
                    *slot = ((u16::from(t.square) + 1) << 6)
                        | (u16::from(t.blank) << 5)
                        | (t.letter as u16 - u16::from(b'A'));
                }
                Action::Place(slots)
            }
        }
    }
}
struct Measurement {
    elapsed: Duration,
    actions: usize,
}
fn check(
    path: &Path,
    lex: &Kwg,
    hash: &str,
    expected: Option<(&str, usize)>,
) -> Result<Measurement, Box<dyn std::error::Error>> {
    let export: Export = serde_json::from_slice(&fs::read(path)?)?;
    assert_eq!(export.schema, 1);
    assert_eq!(export.kwg_sha256, hash);
    assert_eq!(export.lexicon, "NWL23");
    assert_eq!(export.engine, "macondo/v0.14.0");
    let pos = export.position;
    if let Some(identity) = expected {
        assert_eq!(
            (pos.game_id.as_str(), pos.ply),
            identity,
            "{}",
            path.display()
        );
    }
    assert!(!pos.racks.is_empty() && pos.racks.len() <= 64);
    let b = board(&pos.board);
    let racks: Vec<_> = pos.racks.iter().map(|s| rack(s)).collect();
    assert_eq!(racks.len(), export.worlds.len());
    let start = Instant::now();
    let rows = generate(lex, &b, &racks, pos.bag);
    let elapsed = start.elapsed();
    let mut actions = 0;
    for (world, reference) in export.worlds.into_iter().enumerate() {
        let mut actual = BTreeMap::new();
        for r in rows.iter().filter(|r| r.worlds & (1 << world) != 0) {
            assert!(
                actual.insert(r.action, r.score).is_none(),
                "duplicate generated action in world {world}"
            );
        }
        let count = actual.len();
        for item in reference {
            let key = item.action.key();
            assert_eq!(
                actual.remove(&key),
                Some(item.score),
                "{} ply {} world {world} {key:?}",
                pos.game_id,
                pos.ply
            );
        }
        assert!(
            actual.is_empty(),
            "world {world} extra action {:?}",
            actual.first_key_value()
        );
        actions += count;
        if expected.is_none() {
            println!(
                "{} ply {} world {world} rack {}: {count} scored actions matched",
                pos.game_id, pos.ply, pos.racks[world]
            );
        }
    }
    if expected.is_none() {
        let start = Instant::now();
        for _ in 0..10 {
            std::hint::black_box(generate(lex, &b, &racks, pos.bag));
        }
        println!(
            "{} packed rows, {:?} mean per query (10 warmed iterations)",
            rows.len(),
            start.elapsed() / 10
        );
    }
    Ok(Measurement { elapsed, actions })
}

#[derive(Deserialize)]
struct Manifest {
    schema: u32,
    games: Vec<Game>,
}
#[derive(Deserialize)]
struct Game {
    game_id: String,
    positions: usize,
    actions: usize,
    files: Vec<PathBuf>,
}

fn corpus(path: &Path, lex: &Kwg, hash: &str) -> Result<(), Box<dyn std::error::Error>> {
    let bytes = fs::read(path)?;
    let manifest: Manifest = serde_json::from_slice(&bytes)?;
    assert_eq!(manifest.schema, 1);
    assert!(
        manifest.games.len() >= 50,
        "need at least 50 complete games"
    );
    let games = manifest.games.len();
    let mut ids = BTreeSet::new();
    let mut files = BTreeSet::new();
    let mut elapsed = Duration::ZERO;
    let mut actions = 0;
    for game in manifest.games {
        assert!(
            ids.insert(game.game_id.clone()),
            "duplicate game {}",
            game.game_id
        );
        assert!(
            game.positions > 0 && game.positions == game.files.len(),
            "incomplete game {}",
            game.game_id
        );
        let mut game_actions = 0;
        for (ply, file) in game.files.iter().enumerate() {
            let file = path.parent().unwrap().join(file);
            let file = file
                .canonicalize()
                .map_err(|e| format!("{} ply {ply}: {}: {e}", game.game_id, file.display()))?;
            assert!(
                files.insert(file.clone()),
                "duplicate fixture {}",
                file.display()
            );
            let result = check(&file, lex, hash, Some((&game.game_id, ply)))?;
            game_actions += result.actions;
            elapsed += result.elapsed;
        }
        assert_eq!(game_actions, game.actions, "{} action count", game.game_id);
        actions += game_actions;
    }
    let seconds = elapsed.as_secs_f64();
    println!(
        "{}",
        serde_json::to_string_pretty(&serde_json::json!({
            "games":games,"positions":files.len(),"scored_actions":actions,"mismatches":0,
            "generation_seconds":seconds,"scored_actions_per_second":actions as f64/seconds,
            "threads":1,"debug_assertions":cfg!(debug_assertions),"kwg_sha256":hash,
            "manifest_sha256":format!("{:x}",Sha256::digest(bytes)),
            "rate_definition":"Legal scored action-world pairs (placements, exchanges and pass) divided by summed wall seconds inside movegen::generate, one call per position. Excludes file I/O, input decoding and parity comparison."
        }))?
    );
    Ok(())
}
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut args = env::args_os().skip(1);
    let bytes = fs::read(args.next().ok_or("usage: scalar GRAPH [EXPORT ...]")?)?;
    let hash = format!("{:x}", Sha256::digest(&bytes));
    let lex = Kwg::from_bytes(&bytes)?;
    let mut paths: Vec<PathBuf> = args.map(Into::into).collect();
    if paths.first().is_some_and(|p| p == Path::new("--corpus")) {
        if paths.len() != 2 {
            return Err("usage: scalar GRAPH --corpus MANIFEST".into());
        }
        return corpus(&paths[1], &lex, &hash);
    }
    if paths.is_empty() {
        let fixtures = Path::new(env!("CARGO_MANIFEST_DIR")).join("../tools/fixtures");
        paths.extend(["parity.json", "endgame-parity.json"].map(|f| fixtures.join(f)));
    }
    for path in paths {
        println!("{}", path.display());
        let result = check(&path, &lex, &hash, None)?;
        println!(
            "{} scored actions generated in {:?}",
            result.actions, result.elapsed
        );
    }
    Ok(())
}
