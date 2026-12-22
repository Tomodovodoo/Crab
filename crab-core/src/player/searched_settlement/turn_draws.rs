use super::Rng;
use crate::referee::DISTRIBUTION;

/// Couple alternative continuations by a fresh physical tile order per reply.
/// Restricting a uniform permutation to any branch's surviving copies gives
/// a uniform permutation of that bag. The selector only sees its usual view.
pub struct TurnDraws {
    rng: Rng,
    orders: Vec<[u8; 100]>,
}

const COPIES: [(usize, u8); 100] = {
    let mut copies = [(0, 0); 100];
    let (mut tile, mut index) = (0, 0);
    while tile < DISTRIBUTION.len() {
        let mut copy = 0;
        while copy < DISTRIBUTION[tile] {
            copies[index] = (tile, copy);
            index += 1;
            copy += 1;
        }
        tile += 1;
    }
    assert!(index == copies.len());
    copies
};

impl TurnDraws {
    pub fn new(seed: u64) -> Self {
        Self {
            rng: Rng::new(seed),
            orders: vec![],
        }
    }

    pub(super) fn arrange(&mut self, ply: usize, bag: &mut [u8]) {
        if bag.len() < 2 {
            return;
        }
        while self.orders.len() <= ply {
            let mut order = std::array::from_fn(|i| i as u8);
            self.rng.shuffle(&mut order);
            self.orders.push(order);
        }
        let mut counts = [0; 27];
        for &tile in bag.iter() {
            counts[tile as usize] += 1;
        }
        let mut slots = bag.iter_mut();
        for &id in &self.orders[ply] {
            let (tile, copy) = COPIES[id as usize];
            if copy < counts[tile] {
                *slots.next().expect("invalid physical tile inventory") = tile as u8;
            }
        }
        assert!(slots.next().is_none(), "invalid physical tile inventory");
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn each_restricted_permutation_has_its_exact_multiplicity() {
        // Exhaust every ordering of four distinct physical copies (two A,
        // one B, one blank). A sibling contains only the first A and the blank.
        let ids = [0, 1, DISTRIBUTION[0], 100 - DISTRIBUTION[26]];
        let mut counts = std::collections::BTreeMap::new();
        let mut sibling = [0; 2];
        for &a in &ids {
            for &b in &ids {
                for &c in &ids {
                    if a == b || b == c || a == c {
                        continue;
                    }
                    let d = *ids.iter().find(|&&d| d != a && d != b && d != c).unwrap();
                    let mut order: Vec<_> = (0..100u8).filter(|i| !ids.contains(i)).collect();
                    order.extend([a, b, c, d]);
                    let mut tape = TurnDraws::new(0);
                    tape.orders.push(order.try_into().unwrap());
                    let mut bag = [0, 1, 26, 0];
                    tape.arrange(0, &mut bag);
                    *counts.entry(bag).or_insert(0) += 1;
                    let mut other = [26, 0];
                    tape.arrange(0, &mut other);
                    sibling[usize::from(other[1] == 26)] += 1;
                }
            }
        }
        assert_eq!(counts.len(), 12);
        assert!(counts.values().all(|&n| n == 2));
        assert_eq!(sibling, [12, 12]);
    }
}
