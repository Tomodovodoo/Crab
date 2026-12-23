//! Worlds in blocks, so that a search can hold any number of them.
//!
//! Worlds are numbered, and the blocks' bounds are the same for every move:
//! one world each at first, then so many blocks to every doubling. So two
//! moves are still compared world by world, or block by block, on what both
//! hold, a billion worlds take a bounded space, and summing them up takes no
//! longer after an hour than after a minute.

/// How many blocks go to a doubling, a power of two. Twice as many worlds have
/// a block of their own.
#[derive(Clone, Copy)]
pub(super) struct Blocks(pub u64);

impl Blocks {
    /// The block that holds world `w`.
    pub fn of(self, w: u64) -> usize {
        if w < 2 * self.0 {
            return w as usize;
        }
        let size = w.ilog2() - self.0.ilog2();
        (u64::from(size) * self.0 + (w >> size)) as usize
    }

    /// The first world after block `b`.
    pub fn end(self, b: usize) -> u64 {
        let b = b as u64;
        if b < 2 * self.0 {
            return b + 1;
        }
        let size = b / self.0 - 1;
        (b - size * self.0 + 1) << size
    }

    /// The worlds of block `b`.
    pub fn size(self, b: usize) -> u64 {
        1 << (b as u64 / self.0).saturating_sub(1)
    }

    /// The least number of worlds from `n` up that fills its last block.
    pub fn whole(self, n: u64) -> u64 {
        if n == 0 { 0 } else { self.end(self.of(n - 1)) }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn blocks_follow_each_other_and_stay_few() {
        for blocks in [Blocks(32), Blocks(512)] {
            let mut from = 0;
            for b in 0..12_000 {
                assert_eq!((blocks.of(from), blocks.of(blocks.end(b) - 1)), (b, b));
                assert_eq!(blocks.end(b) - from, blocks.size(b));
                from = blocks.end(b);
                if from > 1 << 40 {
                    break;
                }
            }
            assert!((0..2 * blocks.0 as usize).all(|b| blocks.size(b) == 1));
            assert!(blocks.of(1 << 30) as u64 <= 31 * blocks.0);
            for n in 0..5_000 {
                let whole = blocks.whole(n);
                assert!(whole >= n && whole <= n + n / blocks.0 + 1 && blocks.whole(whole) == whole, "{n}");
            }
        }
    }
}
