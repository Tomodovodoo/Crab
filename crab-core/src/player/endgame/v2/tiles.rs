//! A late turn's tiles as bits. Every rack that can occur from the root on is
//! part of the turn's pool, the root's rack plus the unseen tiles, so each
//! tile of the pool gets a bit and a rack is one word. Equal tiles sit next
//! to each other and a rack always holds the lowest bits of a letter's group:
//! "holds these tiles" is one AND, and equal racks are equal words. The
//! blanks are always bits 30 and 31.
use super::board::fmix;
use crate::Rack;
use crate::movegen::Action;
use crate::referee::VALUES;

/// The bits of the blanks.
pub(in crate::player) const BLANKS: u32 = 3 << 30;
/// A blank among machine letters 1 to 26.
pub(super) const BLANK: u32 = 27;

/// A rack, or any set of the pool's tiles, with its face value.
#[derive(Clone, Copy, PartialEq, Eq, Default, Debug)]
pub(in crate::player) struct Tiles {
    pub(in crate::player) bits: u32,
    pub(in crate::player) points: u8,
}

impl Tiles {
    pub(in crate::player) fn is_empty(self) -> bool {
        self.bits == 0
    }
    pub(in crate::player) fn count(self) -> u32 {
        self.bits.count_ones()
    }
}

/// Six bits a chunk.
const CHUNKS: usize = 6;

/// The tiles of one turn. Tables turn a set of them into points and keys.
pub(in crate::player) struct Pool {
    /// The lowest bit and all bits of each machine letter, blank last.
    low: [u32; 32],
    group: [u32; 32],
    /// Bits with another tile of the same letter above them.
    inner: u32,
    /// Letters some tile of the pool can be, as in a cell's mask.
    pub(super) letters: u32,
    points: [[u8; 64]; CHUNKS],
    /// Keys of a set, the same for the same tiles in any pool.
    keys: [[[u64; 2]; 64]; CHUNKS],
    /// Names the pool's bits: a list of moves by bits is good only here.
    pub(super) salt: [u64; 2],
}

impl Pool {
    pub(in crate::player) fn new(tiles: &Rack) -> Self {
        let mut pool = Self {
            low: [0; 32],
            group: [0; 32],
            inner: 0,
            letters: 0,
            points: [[0; 64]; CHUNKS],
            keys: [[[0; 2]; 64]; CHUNKS],
            salt: [0x243f_6a88_85a3_08d3, 0x1319_8a2e_0370_7344],
        };
        let mut next = 0;
        for (tile, &n) in tiles.iter().enumerate().filter(|(_, n)| **n > 0) {
            let letter = tile + 1;
            let first = if tile == 26 { 30 } else { next };
            assert!(first + u32::from(n) <= if tile == 26 { 32 } else { 30 }, "a pool holds at most 30 tiles and two blanks");
            pool.low[letter] = 1 << first;
            for copy in 0..u32::from(n) {
                let bit = first + copy;
                pool.group[letter] |= 1 << bit;
                pool.inner |= u32::from(copy + 1 < u32::from(n)) << bit;
                let (chunk, at) = (bit as usize / 6, 1 << (bit % 6));
                pool.points[chunk][at] = VALUES[tile];
                let name = (tile as u64) << 8 | u64::from(copy) | 1 << 32;
                pool.keys[chunk][at] = [fmix(name.wrapping_mul(0x9e37_79b9_7f4a_7c15)), fmix(name.wrapping_mul(0xd6e8_feb8_6659_fd93) ^ 0xa5a5)];
            }
            if tile != 26 {
                next += u32::from(n);
            }
            let name = (tile as u64) << 8 | u64::from(n);
            pool.salt = [fmix(pool.salt[0] ^ name), fmix(pool.salt[1].rotate_left(17) ^ name)];
        }
        for chunk in 0..CHUNKS {
            for set in 1..64usize {
                let (rest, one) = (set & (set - 1), set & set.wrapping_neg());
                if rest != 0 {
                    pool.points[chunk][set] = pool.points[chunk][rest] + pool.points[chunk][one];
                    let (a, b) = (pool.keys[chunk][rest], pool.keys[chunk][one]);
                    pool.keys[chunk][set] = [a[0] ^ b[0], a[1] ^ b[1]];
                }
            }
        }
        pool.letters = if tiles[26] > 0 { 0x7fffffe } else { (1..27).filter(|&l| tiles[l - 1] > 0).fold(0, |m, l| m | 1 << l) };
        pool
    }

    pub(in crate::player) fn tiles(&self, rack: &Rack) -> Tiles {
        let mut bits = 0;
        for (tile, &n) in rack.iter().enumerate().filter(|(_, n)| **n > 0) {
            let low = u64::from(self.low[tile + 1]);
            bits |= ((low << n) - low) as u32;
            debug_assert!(low != 0 && bits & !self.group.iter().fold(0, |a, b| a | b) == 0, "a rack outside its pool");
        }
        Tiles { bits, points: self.points(bits) }
    }

    #[inline(always)]
    pub(in crate::player) fn points(&self, bits: u32) -> u8 {
        self.points[0][bits as usize & 63]
            + self.points[1][bits as usize >> 6 & 63]
            + self.points[2][bits as usize >> 12 & 63]
            + self.points[3][bits as usize >> 18 & 63]
            + self.points[4][bits as usize >> 24 & 63]
    }

    /// 128 bits naming the set, by XOR over its tiles.
    #[inline(always)]
    pub(super) fn key(&self, bits: u32) -> [u64; 2] {
        let mut k = [0; 2];
        for (chunk, keys) in self.keys.iter().enumerate() {
            let one = keys[(bits >> (6 * chunk)) as usize & 63];
            k[0] ^= one[0];
            k[1] ^= one[1];
        }
        k
    }

    /// `rack` without the tiles `need`, back on the lowest bits.
    #[inline(always)]
    pub(super) fn without(&self, rack: Tiles, need: u32) -> Tiles {
        debug_assert_eq!(need & !rack.bits, 0);
        let mut bits = rack.bits & !need;
        loop {
            let down = bits >> 1 & !bits & self.inner;
            if down == 0 {
                break;
            }
            bits ^= down | down << 1;
        }
        Tiles { bits, points: rack.points - self.points(need) }
    }

    /// The machine letters in `bits`, the blank as 27.
    pub(super) fn letters_of(&self, bits: u32) -> u32 {
        (1..28).filter(|&l| self.group[l] & bits != 0).fold(0, |m, l| m | 1 << l)
    }

    /// The physical tile of one bit, 0 to 25 or 26 for a blank.
    pub(super) fn tile(&self, bit: u32) -> u8 {
        self.letters_of(bit).trailing_zeros() as u8 - 1
    }

    /// The bit the next tile of `letter` takes beside `held`.
    #[inline(always)]
    pub(super) fn next(&self, held: u32, letter: u32) -> u32 {
        (held & self.group[letter as usize & 31]) + self.low[letter as usize & 31]
    }

    /// Each physical tile there is, 0 to 26, with the place of its first bit.
    pub(in crate::player) fn kinds(&self) -> impl Iterator<Item = (u8, u8)> + '_ {
        (0..27).filter(|&t| self.group[t + 1] != 0).map(|t| (t as u8, self.low[t + 1].trailing_zeros() as u8))
    }

    #[inline(always)]
    pub(super) fn group(&self, letter: u32) -> u32 {
        self.group[letter as usize & 31]
    }
}

/// A placement in one word: up to seven tiles of six bits (letter 0 to 25,
/// bit 5 for a blank) in square order, the lane's fifteen squares, the lane.
/// A pass is zero.
#[derive(Clone, Copy, PartialEq, Eq, Default, Debug)]
pub(in crate::player) struct Play(pub(super) u64);

impl Play {
    pub(in crate::player) const PASS: Play = Play(0);
    const SQUARES: u32 = 42;
    const LANE: u32 = 57;

    #[inline(always)]
    pub(super) fn new(lane: u32, squares: u32, tiles: u64) -> Self {
        Self(tiles | u64::from(squares) << Self::SQUARES | u64::from(lane) << Self::LANE)
    }
    #[inline(always)]
    pub(in crate::player) fn is_pass(self) -> bool {
        self.0 == 0
    }
    #[inline(always)]
    pub(in crate::player) fn lane(self) -> usize {
        (self.0 >> Self::LANE) as usize
    }
    /// The squares filled, by position along the lane.
    #[inline(always)]
    pub(in crate::player) fn squares(self) -> u32 {
        (self.0 >> Self::SQUARES) as u32 & 0x7fff
    }
    /// How many tiles it places.
    #[inline(always)]
    pub(in crate::player) fn count(self) -> u32 {
        self.squares().count_ones()
    }
    /// Board square and tile code (letter 0 to 25, bit 5 for a blank).
    #[inline(always)]
    fn codes(self) -> impl Iterator<Item = (usize, u8)> {
        let lane = self.lane();
        let (first, step) = if lane < 15 { (lane * 15, 1) } else { (lane - 15, 15) };
        let (mut squares, mut tiles) = (self.squares(), self.0);
        std::iter::from_fn(move || {
            (squares != 0).then(|| {
                let position = squares.trailing_zeros() as usize;
                squares &= squares - 1;
                let code = tiles as u8 & 63;
                tiles >>= 6;
                (first + step * position, code)
            })
        })
    }
    /// Squares and board bytes of the new tiles, in ascending order.
    #[inline(always)]
    pub(in crate::player) fn placed(self) -> impl Iterator<Item = (usize, u8)> {
        self.codes().map(|(q, code)| (q, (code & 31) + 1 | (code & 32) << 2))
    }
    pub(in crate::player) fn slots(self) -> [u16; 7] {
        let mut slots = [0; 7];
        for (slot, (q, code)) in slots.iter_mut().zip(self.codes()) {
            *slot = (q as u16 + 1) << 6 | u16::from(code);
        }
        slots
    }
    pub(in crate::player) fn action(self) -> Action {
        if self.is_pass() { Action::Pass } else { Action::Place(self.slots()) }
    }
    /// A generator's slots; one tile goes on its row's lane.
    pub(in crate::player) fn of(slots: &[u16; 7]) -> Self {
        let square = |slot: u16| usize::from(slot >> 6) - 1;
        let first = square(slots[0]);
        let down = slots[1] != 0 && square(slots[1]) - first >= 15;
        let (lane, position) = if down { (15 + first % 15, 15) } else { (first / 15, 1) };
        let (mut squares, mut tiles) = (0, 0);
        for (i, &slot) in slots.iter().take_while(|&&s| s != 0).enumerate() {
            squares |= 1 << (square(slot) / position % 15);
            tiles |= u64::from(slot & 63) << (6 * i);
        }
        Self::new(lane as u32, squares, tiles)
    }
}

/// A play and its score.
pub(super) type Row = (Play, i32);

pub(super) fn actions(line: &[Row]) -> Vec<(Action, i32)> {
    line.iter().map(|&(play, score)| (play.action(), score)).collect()
}

/// An empty-bag position beside its board: racks by seat, the spread from the
/// mover's side.
#[derive(Clone, Copy)]
pub(in crate::player) struct Position {
    pub(in crate::player) racks: [Tiles; 2],
    pub(in crate::player) turn: usize,
    pub(in crate::player) spread: i32,
    pub(in crate::player) scoreless: u8,
}

impl Position {
    // Without a rack blank, each placement scores and resets the pass count.
    // Let A and B be the mover's best placement value and the opponent's best
    // placement value (both in the mover's coordinates), and S the pass-out
    // settlement. With two scoreless turns left, f(S) = max(A, min(B, S)).
    // Another pair gives f(f(S)) = f(S). One extra turn gives f(max(A,S)) = f(S).
    // A player preferring to place after two passes could place immediately.
    pub(super) fn after_pass(self) -> u8 {
        if self.scoreless < 4 && (self.racks[0].bits | self.racks[1].bits) & BLANKS == 0 { 5 } else { self.scoreless + 1 }
    }

    /// More plies than the game can last: each scoring turn takes a tile, and
    /// six scoreless turns settle.
    pub(super) fn last_depth(&self) -> usize {
        6 * (1 + self.racks[0].count() + self.racks[1].count()) as usize
    }

    /// The position after `m`, for the other side to move.
    #[inline(always)]
    pub(super) fn after(&self, m: Move) -> Self {
        let mut racks = self.racks;
        racks[self.turn] = m.leave;
        Self {
            racks,
            turn: 1 - self.turn,
            spread: -self.spread - m.score,
            scoreless: if m.play.is_pass() {
                self.after_pass()
            } else if m.score == 0 {
                self.scoreless + 1
            } else {
                0
            },
        }
    }
}

#[derive(Clone, Copy)]
pub(super) struct Move {
    pub(super) play: Play,
    pub(super) score: i32,
    // From the mover's perspective: score plus the settled rack difference
    // (the same rack difference the horizon evaluation uses).
    pub(super) swing: i32,
    pub(super) leave: Tiles,
}

impl Move {
    pub(super) fn row(&self) -> Row {
        (self.play, self.score)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn racks_and_leaves_keep_the_lowest_bits() {
        let mut rack = [0u8; 27];
        for (t, n) in [(0, 3), (4, 4), (8, 1), (18, 2), (26, 2)] {
            rack[t] = n;
        }
        let pool = Pool::new(&rack);
        let all = pool.tiles(&rack);
        assert_eq!((all.count(), all.points), (12, 10));
        // Every sub-rack of the pool less every sub-rack of that.
        let subsets = |of: &Rack| {
            let mut out = vec![[0u8; 27]];
            for t in 0..27 {
                out = out.iter().flat_map(|r| (0..=of[t]).map(move |n| { let mut r = *r; r[t] = n; r })).collect();
            }
            out
        };
        for held in subsets(&rack).iter().step_by(3) {
            let a = pool.tiles(held);
            for used in subsets(held) {
                let need = pool.tiles(&used);
                let left: Rack = std::array::from_fn(|t| held[t] - used[t]);
                assert_eq!(pool.without(a, need.bits), pool.tiles(&left));
                let keys = [pool.key(a.bits), pool.key(need.bits)];
                assert_eq!(keys[0] == keys[1], *held == used);
            }
        }
    }

    #[test]
    fn plays_round_trip() {
        let play = Play::new(17, 0b101_0000_0010, 3 | 37 << 6 | 25 << 12);
        assert_eq!(play.count(), 3);
        let squares: Vec<_> = play.placed().collect();
        assert_eq!(squares, [(17, 4), (8 * 15 + 2, 6 | 128), (10 * 15 + 2, 26)]);
        assert_eq!(play.slots()[..3], [18 << 6 | 3, 123 << 6 | 37, 153 << 6 | 25]);
        assert_eq!(Play::of(&[18 << 6 | 33, 0, 0, 0, 0, 0, 0]).placed().collect::<Vec<_>>(), [(17, 2 | 128)]);
    }
}
