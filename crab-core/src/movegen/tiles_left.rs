//! What a placement is worth for how many tiles it plays and how many it
//! leaves in the bag.
//!
//! Static equity adds this to score plus leave wherever it ranks moves: the
//! shortlist, every simulated reply and the move played without a search. The
//! points are fitted to the moves strong engines played (`tools/tune.py`).
//! They count against passes and exchanges, which get nothing.
//!
//! They are multiples of 1/16, so `score + value` is exact in `f32` and the
//! search's bounds round as equities do.
use crate::tuned::static_equity::PLACED;

/// Points for placing 0 to 7 tiles with `bag` tiles left to draw. All zero at
/// an empty bag.
#[inline]
pub fn by_played(bag: usize) -> [f32; 8] {
    PLACED[if bag < PLACED.len() { bag } else { PLACED.len() - 1 }]
}

/// The smallest bag that values every placement as `bag` does. Moves ranked at
/// one rank the same at the other, but for exchanges, which need seven tiles.
#[inline]
pub fn class(bag: usize) -> usize {
    CLASS[if bag < CLASS.len() { bag } else { CLASS.len() - 1 }] as usize
}

const CLASS: [u8; PLACED.len()] = {
    let mut class = [0; PLACED.len()];
    let mut bag = 1;
    while bag < PLACED.len() {
        let mut same = true;
        let mut t = 0;
        while t < 8 {
            same &= PLACED[bag][t] == PLACED[bag - 1][t];
            t += 1;
        }
        // Exchanges start at seven tiles, so no class spans that step.
        class[bag] = if same && bag != 7 { class[bag - 1] } else { bag as u8 };
        bag += 1;
    }
    class
};
