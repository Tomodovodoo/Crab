//! The replies that refuted moves of one position. Most of its other moves
//! leave one of them standing, and it refutes those too, so it is played at
//! once: no other reply is made until it fails.
use super::board::{Plate, Witness};
use super::tiles::{BLANK, Move, Play, Pool, Position, Tiles};

pub(super) struct Reply {
    pub(super) play: Play,
    pub(super) score: i32,
    /// What it leaves the replier.
    pub(super) leave: Tiles,
    stands: Witness,
}

/// The oldest first, so that every move meets the same one while it stands
/// and lines run together in the table.
#[derive(Default)]
pub(super) struct Replies(Vec<Reply>);

/// Replies kept.
const MOST: usize = 4;

impl Replies {
    pub(super) fn clear(&mut self) {
        self.0.clear();
    }

    /// Keeps a placement that refuted `m`, if it is there without `m` too.
    /// One that goes out ends the game and is a [`Witness`] by itself.
    /// `board` is the one before `m`.
    pub(super) fn learn(&mut self, board: &Plate, pool: &Pool, state: &Position, m: &Move, play: Play, score: i32) {
        if play.is_pass() || self.0.len() == MOST || self.0.iter().any(|r| r.play == play) {
            return;
        }
        let theirs = state.racks[1 - state.turn];
        let need = play.placed().fold(0, |need, (_, t)| {
            need | pool.next(need, if t & 128 != 0 { BLANK } else { u32::from(t) })
        });
        let leave = pool.without(theirs, need);
        let stands = Witness::new(&board.tiles, play, score);
        if !leave.is_empty() && stands.survives(m.play) {
            self.0.push(Reply { play, score, leave, stands });
        }
    }

    /// The first that is still there after `play`.
    pub(super) fn after(&self, play: Play) -> Option<&Reply> {
        self.0.iter().find(|r| r.stands.survives(play))
    }
}
