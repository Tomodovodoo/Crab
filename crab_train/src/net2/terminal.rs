//! Terminal match-point targets of the searched-terminal quartet corpus.
//!
//! Each CFC3 root has four candidate moves, each continued to the end of the
//! game in the same 16 sampled worlds by the static score + KLV2 policy; the
//! part's terminal.jsonl records the settled absolute scores of every world and
//! candidate. These *static terminal returns* are the targets. Separately, the
//! source game itself was played on by the searched checkpoint players; the
//! mover's actual final result there is the *searched source outcome*. It is
//! kept apart, never mixed into the targets, and is known for the source's
//! played move only.
//!
//! Splits come from the CFC3 parts: `train-*` and `validation-*`, whose paired
//! game seeds are disjoint by construction. Results are clustered by game seed.
use crab_arena::cf_leaf::Reader3;
use crab_arena::cf_shard::Key;
use crab_core::movegen::{Kwg, PackedMove};
use crab_core::{Rack, warm};
use crab_inference::fixture;
use crab_inference::net2::{self, Private};
use std::collections::HashMap;
use std::path::Path;

pub const WORLDS: usize = 16;

/// `rows` and `spread` are for the joint trainer; the readout fit does not read them.
#[allow(dead_code)]
pub struct MatchRoot {
    pub seed: u64,
    /// Source game id and ply; seeds repeat across legs.
    pub game: String,
    pub ply: u32,
    pub board: [u8; 225],
    pub rack: Rack,
    pub bag: usize,
    /// Root mover's private features, as quartet.rs builds them.
    pub x: Private,
    /// The four candidates and their legal-row ids at the root.
    pub moves: [PackedMove; 4],
    pub rows: [u32; 4],
    /// The corpus checkpoint's policy logits for the four, recorded when they
    /// were selected.
    pub logits: [f32; 4],
    /// Root mover's terminal match points (1 win, 0.5 tie, 0 loss) per world
    /// and candidate under the static continuation.
    pub points: Vec<[f64; 4]>,
    /// Root mover's terminal spread change per world and candidate.
    pub spread: Vec<[f64; 4]>,
    pub source: Option<Source>,
}

/// The searched source game at this root.
pub struct Source {
    /// The move the source game played, and which candidate it is, if any.
    pub action: crab_core::movegen::Action,
    pub pick: Option<usize>,
    /// The mover's final match points in that game.
    pub points: f64,
}

impl MatchRoot {
    /// Mean static terminal match points of each candidate over all worlds.
    pub fn target(&self) -> [f64; 4] {
        std::array::from_fn(|i| self.points.iter().map(|w| w[i]).sum::<f64>() / self.points.len() as f64)
    }
}

/// Complete `<split>-*.cfc3` parts of each directory (or the part itself), in name order.
pub fn parts(dirs: &[String], split: &str) -> Vec<String> {
    let mut out = Vec::new();
    for dir in dirs {
        if dir.ends_with(".cfc3") {
            out.push(dir.clone());
            continue;
        }
        let mut found: Vec<String> = std::fs::read_dir(dir)
            .unwrap_or_else(|e| panic!("{dir}: {e}"))
            .map(|e| e.unwrap())
            .filter(|e| {
                let name = e.file_name().to_string_lossy().into_owned();
                name.starts_with(&format!("{split}-")) && name.ends_with(".cfc3") && e.path().join("complete").exists()
            })
            .map(|e| e.path().to_string_lossy().into_owned())
            .collect();
        found.sort();
        assert!(!found.is_empty(), "{dir}: no complete {split}-*.cfc3 parts");
        out.extend(found);
    }
    out
}

struct Line {
    game: String,
    ply: u32,
    pick: usize,
    row: u32,
    world: usize,
    world_seed: u64,
    seat: usize,
    scores: [i32; 2],
    terminal: i32,
}

impl Line {
    fn parse(text: &str) -> Option<Self> {
        let v: serde_json::Value = serde_json::from_str(text).ok()?;
        let u = |k: &str| v.get(k)?.as_u64();
        let i = |k: &str| v.get(k)?.as_i64().and_then(|x| i32::try_from(x).ok());
        let scores = v.get("scores")?.as_array()?;
        Some(Self {
            game: v.get("game")?.as_str()?.to_string(),
            ply: u32::try_from(u("ply")?).ok()?,
            pick: usize::try_from(u("pick")?).ok()?,
            row: u32::try_from(u("row")?).ok()?,
            world: usize::try_from(u("world")?).ok()?,
            world_seed: u("world_seed")?,
            seat: usize::try_from(u("seat")?).ok()?,
            scores: [i32::try_from(scores.first()?.as_i64()?).ok()?, i32::try_from(scores.get(1)?.as_i64()?).ok()?],
            terminal: i("terminal")?,
        })
    }
}

/// Reads complete parts of `split`. `hashes` are the KWG, KLV2 and checkpoint
/// SHA-256 the corpus must have been built with. With `source`, the directory
/// of the source warm shards, each root also gets its searched source outcome.
pub fn load(kwg: &Kwg, parts: &[String], split: &str, hashes: [&str; 3], source: Option<&Path>) -> Vec<MatchRoot> {
    let mut roots = Vec::new();
    let mut games: HashMap<String, HashMap<(u64, u8, u16), (crab_core::movegen::Action, i8)>> = HashMap::new();
    for part in parts {
        let mut reader = Reader3::open(Path::new(part), split).unwrap_or_else(|e| panic!("{part}: {e}"));
        let h = &reader.manifest.header;
        assert!(
            h.kwg_sha256 == hashes[0] && h.klv_sha256 == hashes[1] && h.checkpoint_sha256 == hashes[2],
            "{part}: built with another word graph, leave table or checkpoint"
        );
        let mut lines: HashMap<(String, u32), Vec<Line>> = HashMap::new();
        let text = std::fs::read_to_string(Path::new(part).join("terminal.jsonl")).unwrap_or_else(|e| panic!("{part}: {e}"));
        for l in text.lines().filter(|l| !l.trim().is_empty()) {
            let line = Line::parse(l).unwrap_or_else(|| panic!("{part}: malformed terminal line {l}"));
            lines.entry((line.game.clone(), line.ply)).or_default().push(line);
        }
        while let Some((record, moves)) = reader.next_with_moves(kwg).unwrap_or_else(|e| panic!("{part}: {e}")) {
            let r = &record.horizon.root;
            let seat = usize::from(r.seat);
            assert_eq!(r.worlds.len(), WORLDS, "{part}: {} ply {}: world count", r.game_id, r.ply);
            let found = lines.remove(&(r.game_id.clone(), r.ply)).unwrap_or_else(|| panic!("{part}: {} ply {} has no terminal lines", r.game_id, r.ply));
            assert_eq!(found.len(), 4 * WORLDS, "{part}: {} ply {}: terminal line count", r.game_id, r.ply);
            let (mut points, mut spread) = (vec![[f64::NAN; 4]; WORLDS], vec![[f64::NAN; 4]; WORLDS]);
            for l in &found {
                assert!(l.pick < 4 && l.world < WORLDS && l.seat == seat, "{part}: {} ply {}: terminal line fields", r.game_id, r.ply);
                assert!(l.row == r.picks[l.pick].id && l.world_seed == r.worlds[l.world].seed, "{part}: {} ply {}: terminal line does not match its root", r.game_id, r.ply);
                assert!(points[l.world][l.pick].is_nan(), "{part}: duplicate terminal line");
                points[l.world][l.pick] = match l.scores[seat].cmp(&l.scores[1 - seat]) {
                    std::cmp::Ordering::Greater => 1.0,
                    std::cmp::Ordering::Equal => 0.5,
                    std::cmp::Ordering::Less => 0.0,
                };
                spread[l.world][l.pick] = f64::from(l.terminal);
            }
            let board: [u8; 225] = r.board.clone().try_into().expect("225 squares");
            let mut unseen = [0u8; 27];
            for tile in fixture::unseen(&board, &r.rack) {
                unseen[usize::from(tile)] += 1;
            }
            let hidden: usize = unseen.iter().map(|&n| usize::from(n)).sum();
            let x = net2::private_features(&r.rack, &unseen, r.bag.into(), hidden - usize::from(r.bag), [r.scores[seat], r.scores[1 - seat]], r.scoreless, true);
            let source = source.map(|dir| {
                // game ids are "<series>/<shard file>/<seed>/game-<leg>".
                let mut it = r.game_id.rsplit('/');
                let leg: u8 = it.next().and_then(|g| g.strip_prefix("game-")).and_then(|g| g.parse().ok()).expect("game leg");
                let _seed = it.next();
                let file = it.next().expect("source shard file");
                let shard = games.entry(file.to_string()).or_insert_with(|| {
                    warm::read(&dir.join(file))
                        .unwrap_or_else(|e| panic!("{}: {e}", dir.join(file).display()))
                        .into_iter()
                        .map(|row| ((row.seed, row.leg, row.ply), (row.action, row.wdl)))
                        .collect()
                });
                let ply = u16::try_from(r.ply).expect("ply");
                let &(action, wdl) = shard.get(&(r.game_seed, leg, ply)).unwrap_or_else(|| panic!("{}: ply {} is not in its source shard", r.game_id, r.ply));
                Source { action, pick: r.picks.iter().position(|p| p.key == Key::from(action)), points: (f64::from(wdl) + 1.0) / 2.0 }
            });
            roots.push(MatchRoot {
                seed: r.game_seed,
                game: r.game_id.clone(),
                ply: r.ply,
                board,
                rack: r.rack,
                bag: r.bag.into(),
                x,
                moves,
                rows: std::array::from_fn(|i| r.picks[i].id),
                logits: std::array::from_fn(|i| r.picks[i].logit),
                points,
                spread,
                source,
            });
        }
        assert!(lines.is_empty(), "{part}: terminal lines without a root");
    }
    roots
}
