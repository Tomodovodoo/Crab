//! Pack sparse network rows without changing the physical shape of a single
//! prediction. Rows from other deals can arrive first. Only the longest
//! completed prefix, in the producer's original order, reaches the ledger.
use super::{Branch, Outcome};
use std::collections::VecDeque;

pub(super) struct Packet<T> {
    pub rows: Vec<T>,
    pub branches: Vec<(usize, Outcome)>,
}

impl<T> Packet<T> {
    fn new() -> Self {
        Self {
            rows: Vec::new(),
            branches: Vec::new(),
        }
    }

    fn take_prefix(&mut self, n: usize) -> Self {
        // Cut immediately before neural row n, leaving all earlier fixed
        // returns in the prefix. The tail may need a second split.
        let end = self
            .branches
            .iter()
            .enumerate()
            .filter(|(_, (_, v))| matches!(v, Outcome::Neural(_) | Outcome::Judged(..)))
            .nth(n)
            .unwrap()
            .0;
        let rest = Self {
            rows: self.rows.split_off(n),
            branches: self.branches.split_off(end),
        };
        let b = n.next_power_of_two();
        debug_assert!(rest.rows.len() > b / 2 && rest.rows.len() <= b + b / 2);
        debug_assert_ne!(rest.rows.len(), b + 1);
        std::mem::replace(self, rest)
    }
}

pub(super) struct Packets<T> {
    next: usize,
    warmup: usize,
    max_wait: usize,
    by_shape: Vec<Packet<T>>,
    pub ready: VecDeque<Packet<T>>,
}

impl<T> Packets<T> {
    pub fn new(pack: bool, batch: usize) -> Self {
        let shapes = if pack && batch.is_power_of_two() {
            batch.ilog2() + 1
        } else {
            0
        };
        Self {
            next: 0,
            // Start the two-slot stream without waiting for matching shapes.
            // A sparse shape must not hold up an unbounded prefix on timeout.
            warmup: 4,
            max_wait: batch.saturating_mul(12),
            by_shape: (0..shapes).map(|_| Packet::new()).collect(),
            ready: VecDeque::new(),
        }
    }

    pub fn add(&mut self, block: Vec<Option<Branch<T>>>) {
        let shape = if self.by_shape.is_empty() || self.warmup > 0 {
            self.warmup = self.warmup.saturating_sub(1);
            None
        } else {
            let n = block
                .iter()
                .filter(|b| matches!(b, Some(Branch::Cutoff(..) | Branch::Judged(..))))
                .count();
            (n > 0 && !n.is_power_of_two()).then(|| n.next_power_of_two())
        };
        let mut direct = Packet::new();
        let packet = match shape {
            Some(b) => &mut self.by_shape[b.ilog2() as usize],
            None => &mut direct,
        };
        packet.rows.reserve(shape.unwrap_or(block.len()));
        packet.branches.reserve(block.len());
        for b in block {
            let outcome = match b.expect("producer sends only complete blocks") {
                Branch::Cutoff(row, base) => {
                    packet.rows.push(row);
                    Outcome::Neural(base)
                }
                Branch::Judged(row, seen) => {
                    packet.rows.push(row);
                    Outcome::Judged(seen)
                }
                Branch::Settled(p, terminal) => Outcome::Settled(p, terminal),
                Branch::Empty(p, proof) => Outcome::Empty(p, proof),
            };
            packet.branches.push((self.next, outcome));
            self.next += 1;
        }
        if let Some(b) = shape {
            // Every input contains strictly more than b/2 real rows. Keep
            // that invariant for the suffix so rounding never changes b.
            let n = packet.rows.len();
            if n > b + b / 2 {
                // A tail of b + 1 cannot split into two packets both above
                // b/2. Leave one extra row in that case (b is at least 4).
                let take = if n == 2 * b + 1 { b - 1 } else { b };
                self.ready.push_back(packet.take_prefix(take));
            }
        } else {
            self.ready.push_back(direct);
        }
        self.release(self.max_wait);
    }

    pub fn flush(&mut self) {
        self.release(0);
    }

    // Age each shape independently. A rare small packet should neither block
    // earlier deals indefinitely nor force a partial flush of a busy shape.
    fn release(&mut self, wait: usize) {
        while let Some((i, packet)) = self
            .by_shape
            .iter_mut()
            .enumerate()
            .filter(|(_, p)| {
                p.branches
                    .first()
                    .is_some_and(|&(j, _)| self.next - j >= wait)
            })
            .min_by_key(|(_, p)| p.branches[0].0)
        {
            let n = packet.rows.len();
            if n > 1 << i {
                // add() excludes the one impossible tail, b + 1. Both
                // balanced packets therefore round to the original shape.
                self.ready.push_back(packet.take_prefix(n.div_ceil(2)));
            }
            self.ready
                .push_back(std::mem::replace(packet, Packet::new()));
        }
    }
}

#[derive(Default)]
pub(super) struct Ordered {
    first: usize,
    waiting: VecDeque<Option<Outcome>>,
}

impl Ordered {
    pub fn record(&mut self, i: usize, value: Outcome, mut accept: impl FnMut(Outcome)) {
        let offset = i - self.first;
        if offset == 0 && self.waiting.is_empty() {
            self.first += 1;
            accept(value);
            return;
        }
        if self.waiting.len() <= offset {
            self.waiting.resize(offset + 1, None);
        }
        debug_assert!(self.waiting[offset].is_none());
        self.waiting[offset] = Some(value);
        while let Some(Some(_)) = self.waiting.front() {
            self.first += 1;
            accept(self.waiting.pop_front().unwrap().unwrap());
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_row_keeps_its_physical_shape() {
        let mut packets = Packets::new(true, 128);
        let mut sizes = vec![1usize, 0, 2, 3, 3, 3, 3, 4, 65, 65, 65, 126, 67, 64, 128];
        sizes.extend((0..1024).map(|i| (i * 59 + 13) % 129));
        for n in &sizes {
            let block = (0..128)
                .map(|j| {
                    Some(if j < *n {
                        Branch::Cutoff(n.next_power_of_two(), 0.)
                    } else {
                        Branch::Settled(0., true)
                    })
                })
                .collect();
            packets.add(block);
        }
        packets.flush();
        assert_eq!(packets.ready[0].rows, vec![1]);
        let mut indices = Vec::new();
        let mut neural = 0;
        for packet in packets.ready {
            let n = packet.rows.len();
            assert!(packet.rows.into_iter().all(|b| b == n.next_power_of_two()));
            indices.extend(packet.branches.iter().map(|(i, _)| *i));
            neural += n;
        }
        indices.sort_unstable();
        assert_eq!(indices, (0..128 * sizes.len()).collect::<Vec<_>>());
        assert_eq!(neural, sizes.iter().sum::<usize>());
    }
}
