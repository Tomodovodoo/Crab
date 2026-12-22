//! A number for every multiset of up to seven tiles that a full bag allows.
use crate::{Rack, referee::DISTRIBUTION};

pub(super) struct Ranks {
    /// Multisets of the tiles from `t` on: `[t][how many]`.
    ways: [[u32; 8]; 28],
    /// `[t][still to place][copies of t]`: how many multisets come before.
    skip: [[[u32; 13]; 8]; 27],
}

impl Ranks {
    pub fn new() -> Self {
        let mut ways = [[0; 8]; 28];
        ways[27][0] = 1;
        let mut skip = [[[0; 13]; 8]; 27];
        for t in (0..27).rev() {
            for room in 0..8 {
                let mut before = 0;
                for copies in 0..13 {
                    skip[t][room][copies] = before;
                    if copies <= room && copies <= usize::from(DISTRIBUTION[t]) {
                        before += ways[t + 1][room - copies];
                    }
                }
                ways[t][room] = before;
            }
        }
        Self { ways, skip }
    }

    /// How many multisets of `size` tiles there are.
    pub fn len(&self, size: usize) -> usize {
        self.ways[0][size] as usize
    }

    /// The number of `tiles`, below `len(size)`.
    #[inline]
    pub fn of(&self, tiles: &Rack, size: usize) -> usize {
        let mut room = size;
        let mut rank = 0;
        for (skip, &copies) in self.skip.iter().zip(tiles) {
            rank += skip[room][usize::from(copies)];
            room -= usize::from(copies);
        }
        debug_assert_eq!(room, 0);
        rank as usize
    }

    /// Every multiset of `size` tiles, in the order of their numbers.
    pub fn all(&self, size: usize) -> Vec<Rack> {
        fn visit(t: usize, room: usize, tiles: &mut Rack, all: &mut Vec<Rack>) {
            if room == 0 {
                all.push(*tiles);
                return;
            }
            if t == 27 {
                return;
            }
            for copies in 0..=room.min(usize::from(DISTRIBUTION[t])) {
                tiles[t] = copies as u8;
                visit(t + 1, room - copies, tiles, all);
            }
            tiles[t] = 0;
        }
        let mut all = Vec::with_capacity(self.len(size));
        visit(0, size, &mut [0; 27], &mut all);
        debug_assert_eq!(all.len(), self.len(size));
        all
    }
}
