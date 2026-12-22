//! Deterministic native continuations with two to four tiles left.
//!
//! At a fixed root, the ordered bag determines the opponent rack. The root
//! player draws from the back. Permuting just that refill changes neither
//! rack nor the remaining bag, and exchanges are illegal at every later ply.
//! Credit each sampled world normally, sharing only the cost of its rollout.
use super::Candidate;
use std::collections::HashMap;

const MAX_BAG: usize = 4;

/// For each number drawn, encode the remaining ordered bag followed by
/// the sorted refill. All bags at a root have the same length.
fn keys(bag: &[u8]) -> [u32; MAX_BAG + 1] {
    let mut tiles = [0; MAX_BAG];
    let n = bag.len();
    tiles[..n].copy_from_slice(bag);
    let mut result = [0; MAX_BAG + 1];
    for (drawn, key) in result.iter_mut().enumerate().take(n + 1) {
        tiles[n - drawn..n].sort_unstable();
        *key = tiles[..n]
            .iter()
            .fold(0, |code, &t| (code << 5) | u32::from(t));
    }
    result
}

#[derive(Clone, Copy)]
enum Return {
    Missing,
    InFlight(usize),
    Complete(f64),
}

struct Arm {
    drawn: usize,
    returns: Vec<Return>,
}

pub(super) struct Refills {
    classes: [HashMap<u32, usize>; MAX_BAG + 1],
    arms: Vec<Arm>,
}

pub(super) enum Job {
    Evaluate(usize),
    CopyWorld(usize),
    Cached(f64),
    Inactive,
}

impl Refills {
    pub(super) fn new(bag: usize, candidates: &[Candidate]) -> Self {
        assert!((2..=MAX_BAG).contains(&bag));
        let arms = candidates
            .iter()
            .map(|c| Arm {
                drawn: super::super::count(&c.action.consumed()).min(bag),
                returns: Vec::new(),
            })
            .collect();
        Self {
            classes: Default::default(),
            arms,
        }
    }

    pub(super) fn schedule(&mut self, world: usize, bag: &[u8], active: &[bool]) -> Vec<Job> {
        let keys = keys(bag);
        let mut ids = [0; MAX_BAG + 1];
        for (drawn, id) in ids.iter_mut().enumerate().take(bag.len() + 1) {
            let table = &mut self.classes[drawn];
            let next = table.len();
            *id = *table.entry(keys[drawn]).or_insert(next);
        }
        self.arms
            .iter_mut()
            .zip(active)
            .map(|(arm, &on)| {
                if !on {
                    return Job::Inactive;
                }
                let id = ids[arm.drawn];
                if id >= arm.returns.len() {
                    arm.returns.resize(id + 1, Return::Missing);
                }
                match arm.returns[id] {
                    Return::Complete(value) => Job::Cached(value),
                    Return::InFlight(first) => Job::CopyWorld(first),
                    Return::Missing => {
                        arm.returns[id] = Return::InFlight(world);
                        Job::Evaluate(id)
                    }
                }
            })
            .collect()
    }

    /// Called only for a complete wave. A repeated class always refers to
    /// an earlier world, so its sampled value is ready when we reach it.
    pub(super) fn finish(&mut self, jobs: &[Vec<Job>], values: &mut [Vec<Option<f64>>]) {
        for (w, row) in jobs.iter().enumerate() {
            for (i, job) in row.iter().enumerate() {
                match *job {
                    Job::Evaluate(id) => {
                        self.arms[i].returns[id] = Return::Complete(values[w][i].unwrap());
                    }
                    Job::CopyWorld(first) => values[w][i] = values[first][i],
                    Job::Cached(value) => values[w][i] = Some(value),
                    Job::Inactive => {}
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{Arm, Job, Refills, keys};
    use std::collections::BTreeMap;

    #[test]
    fn simultaneous_refills_share_a_value_only_within_the_same_arm() {
        let mut cache = Refills {
            classes: Default::default(),
            arms: [3, 1]
                .map(|drawn| Arm {
                    drawn,
                    returns: Vec::new(),
                })
                .into(),
        };
        let first = cache.schedule(0, &[26, 2, 1], &[true, true]);
        let second = cache.schedule(1, &[26, 1, 2], &[true, true]);
        assert!(matches!(second[..], [Job::CopyWorld(0), Job::Evaluate(_)]));
        let mut values = vec![vec![Some(0.25), Some(0.5)], vec![None, Some(0.75)]];
        cache.finish(&[first, second], &mut values);
        assert_eq!(values[1], [Some(0.25), Some(0.75)]);
        assert!(matches!(
            cache.schedule(0, &[26, 2, 1], &[false, true])[..],
            [Job::Inactive, Job::Cached(0.5)]
        ));

        // Merged case: equivalent_keys_give_identical_refill_and_remaining_order
        {
                for n in 2usize..=4 {
                    let mut seen = BTreeMap::new();
                    for mut serial in 0..4usize.pow(n as u32) {
                        let bag: Vec<_> = (0..n)
                            .map(|_| {
                                let tile = [0, 4, 18, 26][serial % 4];
                                serial /= 4;
                                tile
                            })
                            .collect();
                        for (drawn, key) in keys(&bag).into_iter().enumerate().take(n + 1) {
                            let split = n - drawn;
                            let mut refill = bag[split..].to_vec();
                            refill.sort_unstable();
                            let state = (bag[..split].to_vec(), refill);
                            assert_eq!(
                                seen.entry((drawn, key)).or_insert_with(|| state.clone()),
                                &state
                            );
                        }
                    }
                }
        }

    }

}
