//! What a move has shown under one way of judging, in a bounded space.
//!
//! Worlds are numbered, a move holds worlds `0..n`, and their values are kept
//! as sums over [`Blocks`].
use crate::player::blocks::Blocks;

/// 64 worlds one by one, then 32 blocks to a doubling: a billion worlds take
/// under a thousand.
const BLOCKS: Blocks = Blocks(32);

/// The least number of worlds from `n` up that fills its last block. A move
/// left inside a block has that block to itself until it goes on.
pub(super) fn whole(n: u64) -> u64 {
    BLOCKS.whole(n)
}

/// Sums over a block: the weights, their squares, and weight times value.
#[derive(Clone, Copy, Default)]
struct Block {
    w: f64,
    squares: f64,
    /// Match points and spread.
    x: [f64; 2],
}

/// Which of the two values.
pub(super) const MP: usize = 0;
pub(super) const SPREAD: usize = 1;

/// A mean's inputs: effective count, mean and per-world variance, so that
/// `var / k` is its squared standard error.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(super) struct Moments {
    pub k: f64,
    pub mean: f64,
    pub var: f64,
}

#[derive(Clone, Default)]
pub(super) struct Sums {
    n: u64,
    blocks: Vec<Block>,
}

impl Sums {
    pub fn n(&self) -> u64 {
        self.n
    }

    /// World number `n()` and its weight.
    pub fn add(&mut self, w: f64, x: [f64; 2]) {
        let b = BLOCKS.of(self.n);
        if b == self.blocks.len() {
            self.blocks.push(Block::default());
        }
        let sum = &mut self.blocks[b];
        sum.w += w;
        sum.squares += w * w;
        for (sum, x) in sum.x.iter_mut().zip(x) {
            *sum += w * x;
        }
        self.n += 1;
    }

    /// The moments of one value, or of its difference from `other`'s on the
    /// worlds both hold. The error is taken between blocks, so it covers the
    /// weights too.
    pub fn moments(&self, other: Option<&Sums>, which: usize) -> Moments {
        let both = other.map_or(self.n, |o| self.n.min(o.n));
        let same = other.is_none_or(|o| o.n == self.n);
        let blocks = || (0..self.blocks.len())
            .take_while(move |&b| if same { true } else { BLOCKS.end(b) <= both })
            .map(|b| {
                let mine = &self.blocks[b];
                (mine.w, mine.squares, mine.x[which] - other.map_or(0., |o| o.blocks[b].x[which]))
            });
        let (w, squares, x, parts) = blocks().fold((0., 0., 0., 0.), |s, b| (s.0 + b.0, s.1 + b.1, s.2 + b.2, s.3 + b.0 * b.0));
        if w <= 0. {
            return Moments::default();
        }
        let mean = x / w;
        let k = w * w / squares;
        let around: f64 = blocks().map(|b| (b.2 - b.0 * mean).powi(2)).sum();
        // As many blocks of one size would tell as much.
        let m = w * w / parts;
        let var = around / (w * w) * k * if m > 1. + 1e-9 { m / (m - 1.) } else { 1. };
        Moments { k, mean, var }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::player::Rng;

    fn uniform(rng: &mut Rng) -> f64 {
        (rng.next() >> 11) as f64 / (1u64 << 53) as f64
    }

    #[test]
    fn sums_say_what_the_worlds_say() {
        let mut rng = Rng::new(3);
        for weighted in [false, true] {
            let rows: Vec<(f64, f64, f64)> = (0..5_000).map(|_| {
                let shared = uniform(&mut rng);
                (if weighted { 0.2 + uniform(&mut rng) } else { 1. }, shared + uniform(&mut rng), shared + uniform(&mut rng))
            }).collect();
            for n in [1usize, 2, 40, 64, 300, 5_000] {
                let (mut a, mut b) = (Sums::default(), Sums::default());
                rows[..n].iter().for_each(|r| a.add(r.0, [r.1, 0.]));
                rows.iter().for_each(|r| b.add(r.0, [r.2, 0.]));
                let whole = |f: &dyn Fn(&(f64, f64, f64)) -> f64, rows: &[(f64, f64, f64)]| {
                    let (s, s2) = rows.iter().fold((0., 0.), |s, r| (s.0 + r.0, s.1 + r.0 * r.0));
                    let mean = rows.iter().map(|r| r.0 * f(r)).sum::<f64>() / s;
                    let k = s * s / s2;
                    let se2 = rows.iter().map(|r| (r.0 * (f(r) - mean)).powi(2)).sum::<f64>() / (s * s);
                    Moments { k, mean, var: se2 * k * if k > 1. { k / (k - 1.) } else { 1. } }
                };
                let near = |got: Moments, want: Moments| {
                    assert!((got.mean - want.mean).abs() < 1e-9 && (got.k / want.k - 1.).abs() < 1e-9, "{n}: {got:?} for {want:?}");
                    // Up to 64 worlds they are kept one by one.
                    let slack = if n <= 64 { 1e-9 } else { 0.5 };
                    assert!((got.var - want.var).abs() <= slack * want.var + 1e-12, "{n}: {got:?} for {want:?}");
                };
                near(a.moments(None, MP), whole(&|r| r.1, &rows[..n]));
                // Pairs stop at the last block both have filled.
                let both = if whole_block(n) || n == rows.len() { n } else { (0..n).rev().find(|&m| whole_block(m)).unwrap_or(0) };
                near(a.moments(Some(&b), MP), whole(&|r| r.1 - r.2, &rows[..both]));
            }
        }
    }

    fn whole_block(n: usize) -> bool {
        whole(n as u64) == n as u64
    }

    #[test]
    fn a_move_with_nothing_says_nothing() {
        let (mut a, b) = (Sums::default(), Sums::default());
        a.add(1., [0.5, 3.]);
        assert_eq!(a.moments(Some(&b), MP), Moments::default());
        assert_eq!(a.moments(None, SPREAD).mean, 3.);
    }
}
