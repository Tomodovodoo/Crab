//! Teacher decisions: the acting player's public board, own rack and bag
//! count, the complete single-rack legal list from the scalar generator, and
//! the row the arena engine actually played.
//!
//! A label line carries seed, leg, ply, split, legal_count and chosen_index.
//! It names a corpus fixture in `file`, or holds the observation inline as
//! board (225 scalar bytes), rack (27 counts) and bag.
use crab_core::Rack;
use crab_core::movegen::{self, Action, Kwg, PackedMove};
use crab_inference::fixture;
use serde_json::Value;
use std::path::Path;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Split {
    Train,
    Validation,
    Test,
}

pub struct Position {
    pub seed: u64,
    pub leg: u64,
    pub ply: u64,
    pub split: Split,
    pub board: [u8; 225],
    pub rack: Rack,
    pub bag: usize,
    pub moves: Vec<PackedMove>,
    pub chosen: usize,
    /// The static policy's leave term of each move (`net2::klv_term`), for a
    /// policy logit with the static-equity base; empty when not computed.
    pub klv: Vec<f32>,
}

impl Position {
    pub fn leave(&self, row: usize) -> Rack {
        std::array::from_fn(|t| self.rack[t] - self.moves[row].consumed[t])
    }
}

fn numbers<const N: usize>(v: &Value, key: &str) -> [u8; N] {
    let list = v[key].as_array().unwrap_or_else(|| panic!("missing {key}"));
    assert_eq!(list.len(), N, "{key} length");
    std::array::from_fn(|i| u8::try_from(list[i].as_u64().expect(key)).expect(key))
}

/// Legacy policy losses cannot mask individual mixed-budget decisions.
pub fn reject_mixed_policy_input(paths: &[String]) {
    use std::io::Read;
    for path in paths {
        let file = std::fs::File::open(path).unwrap_or_else(|e| panic!("{path}: {e}"));
        let mut magic = Vec::with_capacity(8);
        file.take(8).read_to_end(&mut magic).unwrap();
        use crab_core::warm;
        let legacy_checkpoint = magic == warm::MAGIC &&
            warm::read(Path::new(path)).unwrap().iter().any(|row|
                matches!(row.policy, warm::CHECKPOINT_A | warm::CHECKPOINT_B));
        assert!(!legacy_checkpoint && magic != warm::MIXED_MAGIC && magic != warm::FORK_MAGIC,
            "{path}: checkpoint self-play requires net2-distill eligibility masking");
    }
}

/// Reads one label file. Corpus fixture paths resolve against `corpus`.
pub fn load(kwg: &Kwg, labels: &Path, corpus: &Path) -> Vec<Position> {
    if labels.extension().and_then(|s| s.to_str()) == Some("crabwarm") {
        return crab_core::warm::read(labels)
            .unwrap_or_else(|e| panic!("{}: {e}", labels.display()))
            .into_iter()
            .map(|row| {
                let bag = usize::from(row.bag);
                let moves = movegen::generate(kwg, &row.board, &[row.rack], bag);
                let chosen = moves.iter()
                    .position(|m| m.action == row.action && m.score == i32::from(row.score))
                    .unwrap_or_else(|| panic!("seed {} leg {} ply {}: teacher move or score differs", row.seed, row.leg, row.ply));
                let split = match row.split {
                    0 => Split::Train,
                    1 => Split::Validation,
                    2 => Split::Test,
                    _ => unreachable!("shard reader validates split"),
                };
                Position {
                    seed: row.seed,
                    leg: row.leg.into(),
                    ply: row.ply.into(),
                    split,
                    board: row.board,
                    rack: row.rack,
                    bag,
                    moves,
                    chosen,
                    klv: Vec::new(),
                }
            })
            .collect();
    }
    let text = std::fs::read_to_string(labels).unwrap_or_else(|e| panic!("{}: {e}", labels.display()));
    text.lines()
        .map(|line| {
            let v: Value = serde_json::from_str(line).expect("label JSON");
            let int = |k: &str| v[k].as_u64().unwrap_or_else(|| panic!("missing {k}"));
            let (board, rack, bag) = match v["file"].as_str() {
                Some(file) => {
                    let root = fixture::load(corpus.join(file).to_str().unwrap());
                    (root.board, root.racks[0], root.bag)
                }
                None => (numbers(&v, "board"), numbers(&v, "rack"), int("bag") as usize),
            };
            let split = match v["split"].as_str() {
                Some("train") => Split::Train,
                Some("validation") => Split::Validation,
                Some("test") => Split::Test,
                other => panic!("unknown split {other:?}"),
            };
            let moves = movegen::generate(kwg, &board, &[rack], bag);
            let chosen = int("chosen_index") as usize;
            assert_eq!(moves.len() as u64, int("legal_count"), "legal count for {line}");
            assert!(chosen < moves.len());
            Position {
                seed: int("seed"),
                leg: int("leg"),
                ply: int("ply"),
                split,
                board,
                rack,
                bag,
                moves,
                chosen,
                klv: Vec::new(),
            }
        })
        .collect()
}

pub fn transpose(q: usize) -> usize {
    q % 15 * 15 + q / 15
}

/// The same decision reflected across the main diagonal. The standard board is
/// symmetric there, so the legal set and every score carry over.
pub fn mirror(kwg: &Kwg, p: &Position) -> Position {
    let mut board = [0; 225];
    for q in 0..225 {
        board[transpose(q)] = p.board[q];
    }
    let flip = |a: Action| match a {
        Action::Place(slots) => {
            let mut out = slots.map(|s| match s {
                0 => u16::MAX,
                s => ((transpose(usize::from(s >> 6) - 1) + 1) as u16) << 6 | s & 63,
            });
            out.sort_unstable();
            Action::Place(out.map(|s| if s == u16::MAX { 0 } else { s }))
        }
        other => other,
    };
    let moves = movegen::generate(kwg, &board, &[p.rack], p.bag);
    assert_eq!(moves.len(), p.moves.len(), "mirrored legal count");
    let played = &p.moves[p.chosen];
    let target = flip(played.action);
    let chosen = moves.iter().position(|m| m.action == target).expect("mirrored play is legal");
    assert_eq!(moves[chosen].score, played.score, "mirrored score");
    Position {
        seed: p.seed,
        leg: p.leg,
        ply: p.ply,
        split: p.split,
        board,
        rack: p.rack,
        bag: p.bag,
        moves,
        chosen,
        klv: Vec::new(),
    }
}
