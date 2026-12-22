//! Exact multiset arithmetic for inferring the tiles an opponent kept from a
//! single public move. Every function here reads only the observer's public
//! pool and the move; nothing touches a hidden rack.
//!
//! Notation: `unseen` is the pool the observer could not see before the move
//! (opponent rack plus bag), `placed` the tiles the move put on the board and
//! `leave` the `k` tiles the opponent kept. A rack's prior is its count of
//! physical subsets, `ways(unseen, rack)`, so a move-free posterior over the
//! leave is proportional to `ways(unseen, placed + leave)`. That is not the
//! physical draw of `k` tiles from `unseen - placed`: holding a second copy of
//! a placed letter does not make the observed move any more likely.
use super::{count, ways};
use crate::Rack;

/// C(n, k) as a float, zero when k exceeds n.
pub fn binomial(n: usize, k: usize) -> f64 {
    if k > n {
        return 0.;
    }
    let k = k.min(n - k);
    (0..k).fold(1.0, |c, i| c * (n - i) as f64 / (i + 1) as f64)
}

/// Number of distinct multisets of `size` tiles the pool can supply,
/// saturating at `u64::MAX`.
pub fn distinct(pool: &Rack, size: usize) -> u64 {
    let mut ways = vec![0u64; size + 1];
    ways[0] = 1;
    for &n in pool {
        for have in (1..=size).rev() {
            ways[have] = (1..=have.min(n.into())).fold(ways[have], |sum, k| sum.saturating_add(ways[have - k]));
        }
    }
    ways[size]
}

/// Every distinct multiset of `size` tiles the pool can supply, in
/// lexicographic tile order.
pub fn leaves(pool: &Rack, size: usize) -> Vec<Rack> {
    fn visit(pool: &Rack, from: usize, need: usize, held: &mut Rack, out: &mut Vec<Rack>) {
        if need == 0 {
            return out.push(*held);
        }
        for tile in from..27 {
            if held[tile] < pool[tile] {
                held[tile] += 1;
                visit(pool, tile, need - 1, held, out);
                held[tile] -= 1;
            }
        }
    }
    let mut out = Vec::new();
    if count(pool) >= size {
        visit(pool, 0, size, &mut [0; 27], &mut out);
    }
    out
}

/// Entropy in nats of the multiset of `draws` tiles drawn without
/// replacement: ln C(N, d) minus, for each tile type, the expected ln C(u, m)
/// of its hypergeometric count m.
pub fn draw_entropy(pool: &Rack, draws: usize) -> f64 {
    let n = count(pool);
    if draws == 0 || draws >= n {
        return 0.;
    }
    let all = binomial(n, draws);
    let mut h = all.ln();
    for &u in pool {
        let u = usize::from(u);
        for m in 1..=u.min(draws) {
            let p = binomial(u, m) * binomial(n - u, draws - m) / all;
            if p > 0. {
                h -= p * binomial(u, m).ln();
            }
        }
    }
    h
}

/// The sum over every feasible leave of `ways(unseen, placed + leave)`: the
/// normalizer of the move-free posterior. A product of per-tile polynomials,
/// read at degree `k`.
pub fn containing_mass(unseen: &Rack, placed: &Rack, k: usize) -> f64 {
    let mut poly = vec![0.; k + 1];
    poly[0] = 1.;
    for t in 0..27 {
        let (u, p) = (usize::from(unseen[t]), usize::from(placed[t]));
        if p > u {
            return 0.;
        }
        let mut next = vec![0.; k + 1];
        for (have, &c) in poly.iter().enumerate() {
            if c == 0. {
                continue;
            }
            for l in 0..=(k - have).min(u - p) {
                next[have + l] += c * binomial(u, p + l);
            }
        }
        poly = next;
    }
    poly[k]
}

/// Probability that `draws` tiles drawn without replacement from the pool
/// include none of tile `t`.
pub fn misses(pool: &Rack, t: usize, draws: usize) -> f64 {
    let n = count(pool);
    binomial(n - usize::from(pool[t]), draws) / binomial(n, draws)
}

/// Draws `size` tiles uniformly without replacement.
pub fn draw(pool: &Rack, size: usize, rng: &mut crate::player::Rng) -> Rack {
    let mut tiles = Vec::with_capacity(count(pool));
    for (tile, &n) in pool.iter().enumerate() {
        tiles.extend(std::iter::repeat_n(tile, n.into()));
    }
    let mut out = [0; 27];
    for i in 0..size {
        let j = i + rng.below(tiles.len() - i);
        tiles.swap(i, j);
        out[tiles[i]] += 1;
    }
    out
}

/// `a - b` when `b` fits inside `a`.
pub fn minus(a: &Rack, b: &Rack) -> Option<Rack> {
    let mut out = *a;
    for (n, &k) in out.iter_mut().zip(b) {
        *n = n.checked_sub(k)?;
    }
    Some(out)
}

pub fn plus(a: &Rack, b: &Rack) -> Rack {
    std::array::from_fn(|t| a[t] + b[t])
}

/// Prior weight of a leave given the placed tiles: the physical count of the
/// whole rack in the unseen pool.
pub fn prior(unseen: &Rack, placed: &Rack, leave: &Rack) -> f64 {
    ways(unseen, &plus(placed, leave))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::belief::physical_probability;

    fn rack(text: &str) -> Rack {
        let mut r = [0; 27];
        for c in text.bytes() {
            r[if c == b'?' { 26 } else { usize::from(c - b'A') }] += 1;
        }
        r
    }

    #[test]
    fn move_free_predictive_is_a_distribution() {
        // Leave by prior, then a physical refill from what the rack left behind.
        let unseen = rack("AAABBCEEE?RS");
        let placed = rack("AB");
        let k = 2;
        let refill = 3;
        let pool = minus(&unseen, &placed).unwrap();
        let z = containing_mass(&unseen, &placed, k);
        let mut total = 0.;
        for x in leaves(&pool, k + refill) {
            for l in leaves(&x, k) {
                let bag = minus(&minus(&unseen, &placed).unwrap(), &l).unwrap();
                total += prior(&unseen, &placed, &l) / z
                    * physical_probability(&bag, &minus(&x, &l).unwrap());
            }
        }
        assert!((total - 1.).abs() < 1e-12, "{total}");

        // Merged case: draw_entropy_matches_brute_force
        {
                let pool = rack("AAABBCEEE?");
                for draws in 1..=5 {
                    let all = binomial(count(&pool), draws);
                    let brute: f64 = leaves(&pool, draws)
                        .iter()
                        .map(|m| ways(&pool, m) / all)
                        .map(|p| -p * p.ln())
                        .sum();
                    assert!((brute - draw_entropy(&pool, draws)).abs() < 1e-12, "{draws}");
                }
        }

        // Merged case: containing_mass_sums_the_feasible_leaves
        {
                let unseen = rack("AAABBCDEEEE??QZRST");
                let placed = rack("AEE");
                let pool = minus(&unseen, &placed).unwrap();
                for k in 0..=4 {
                    let brute: f64 = leaves(&pool, k).iter().map(|l| prior(&unseen, &placed, l)).sum();
                    assert!((brute / containing_mass(&unseen, &placed, k) - 1.).abs() < 1e-12);
                }
        }

    }

}
