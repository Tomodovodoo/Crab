//! Both observers' views of each recorded decision, from warm-start shards.
//! The policy label belongs to the player to move. Outcome and next-move
//! squares label both views and never enter the features.
use crate::data::{self, Position, Split};
use crab_core::Rack;
use crab_core::movegen::{self, Kwg};
use crab_core::warm::{self, ObserverRow};
use crab_inference::net2::{self, Private};
use std::path::Path;

pub struct Observer {
    pub x: Private,
    pub rack: Rack,
    /// Final spread, observer minus opponent.
    pub spread: i32,
    /// Squares the move played from this state covers. None for a pass or exchange.
    pub heat: Option<[bool; 225]>,
}

impl Observer {
    /// Win, draw, loss as 0, 1, 2.
    pub fn wdl(&self) -> usize {
        (1 - self.spread.signum()) as usize
    }
}

/// The two seats' views of one state. `actor` is the seat to move.
pub struct Views {
    pub actor: usize,
    /// warm::KLV for generated static-policy games, otherwise an arena engine.
    pub teacher: u8,
    /// The played move is a policy target. False masks the policy loss only.
    pub policy: bool,
    pub seats: [Observer; 2],
}

fn observer(r: &ObserverRow) -> Observer {
    Observer {
        x: net2::private_features(
            &r.rack,
            &r.unseen,
            r.bag.into(),
            r.opponent_rack_size.into(),
            [r.scores[0].into(), r.scores[1].into()],
            r.scoreless,
            r.to_move,
        ),
        rack: r.rack,
        spread: r.spread.into(),
        heat: r.heatmap,
    }
}

pub enum Format {
    Legacy,
    Fork,
    Mixed,
}

impl Format {
    /// Whether a decision's played move is a policy (and heat) target.
    pub fn policy_target(&self, policy_eligible: bool, engine: u8) -> bool {
        match self {
            // Mixed-cap self-play: completed ordinary full-budget searches only.
            Format::Mixed => policy_eligible,
            // Legacy 16-world fork continuations: terminal value targets only.
            Format::Fork => false,
            // Legacy whole games: teacher moves are policy targets; checkpoint self-play is not.
            Format::Legacy => !matches!(engine, warm::CHECKPOINT_A | warm::CHECKPOINT_B),
        }
    }
}

pub fn shard_format(shard: &str) -> Format {
    use std::io::Read;
    let mut magic = [0u8; 8];
    std::fs::File::open(shard).and_then(|mut f| f.read_exact(&mut magic)).unwrap_or_else(|e| panic!("{shard}: {e}"));
    match &magic {
        m if m == warm::MAGIC => Format::Legacy,
        m if m == warm::FORK_MAGIC => Format::Fork,
        m if m == warm::MIXED_MAGIC => Format::Mixed,
        _ => panic!("{shard}: not a warm shard"),
    }
}

/// One decision and its views per recorded turn, in shard order.
pub fn load(kwg: &Kwg, shards: &[String]) -> (Vec<Position>, Vec<Views>) {
    load_split(kwg, shards, None)
}

/// As `load`, keeping only decisions of `only` (before move generation) when given.
pub fn load_split(kwg: &Kwg, shards: &[String], only: Option<Split>) -> (Vec<Position>, Vec<Views>) {
    let (mut decisions, mut views) = (Vec::new(), Vec::new());
    for shard in shards {
        let rows = warm::read_observers(Path::new(shard)).unwrap_or_else(|e| panic!("{shard}: {e}"));
        let format = shard_format(shard);
        for pair in rows.chunks(2) {
            let key = |r: &ObserverRow| (r.seed, r.leg, r.ply);
            assert!(pair.len() == 2 && key(&pair[0]) == key(&pair[1]) && pair[0].to_move != pair[1].to_move, "{shard}: unpaired view");
            let split = [Split::Train, Split::Validation, Split::Test][usize::from(pair[0].split)];
            if only.is_some_and(|s| s != split) {
                continue;
            }
            let actor = usize::from(pair[1].to_move);
            let a = &pair[actor];
            let (action, score) = a.chosen.expect("the player to move has a recorded action");
            let bag = usize::from(a.bag);
            let moves = movegen::generate(kwg, &a.board, &[a.rack], bag);
            let chosen = moves
                .iter()
                .position(|m| m.action == action && m.score == i32::from(score))
                .unwrap_or_else(|| panic!("seed {} leg {} ply {}: recorded move is not generated", a.seed, a.leg, a.ply));
            decisions.push(Position {
                seed: a.seed,
                leg: a.leg.into(),
                ply: a.ply.into(),
                split,
                board: a.board,
                rack: a.rack,
                bag,
                moves,
                chosen,
                klv: Vec::new(),
            });
            // Fast, forced and timeout turns supervise the outcome heads only:
            // their played move is neither a policy nor a heat target.
            assert!(pair[0].policy_eligible == a.policy_eligible, "{shard}: seed {} ply {}: views disagree on eligibility", a.seed, a.ply);
            let eligible = format.policy_target(a.policy_eligible, a.policy);
            let mut seats = [observer(&pair[0]), observer(&pair[1])];
            if !eligible {
                for seat in &mut seats {
                    seat.heat = None;
                }
            }
            views.push(Views { actor, teacher: a.policy, policy: eligible, seats });
        }
    }
    (decisions, views)
}

/// The transposed decision with its views; only the heat squares move.
pub fn mirror(kwg: &Kwg, p: &Position, v: &Views) -> (Position, Views) {
    let seat = |o: &Observer| Observer {
        x: o.x,
        rack: o.rack,
        spread: o.spread,
        heat: o.heat.map(|h| std::array::from_fn(|q| h[data::transpose(q)])),
    };
    (data::mirror(kwg, p), Views { actor: v.actor, teacher: v.teacher, policy: v.policy, seats: [seat(&v.seats[0]), seat(&v.seats[1])] })
}
