//! Admission to a single GPU worker. Call next_batch whenever a staging slot is free.
use crossbeam_channel::{Receiver, Sender, bounded};
use std::ops::Range;
use std::time::{Duration, Instant};

#[derive(Clone, Copy)]
pub struct Limits {
    pub boards: usize,
    pub rows: usize,
    pub action_world_pairs: usize,
}

#[derive(Clone, Copy)]
pub enum Mode {
    SelfPlay,
    Live {
        target_boards: usize,
        max_wait: Duration,
    },
}

/// Split one afterboard into ordered pieces that each fit a staging slot.
pub fn shard_ranges(masks: &[u64], limits: Limits) -> Vec<(Range<usize>, usize)> {
    assert!(limits.rows > 0 && limits.action_world_pairs >= 64);
    let mut result = Vec::new();
    let mut start = 0;
    let mut pairs = 0;
    for (index, mask) in masks.iter().enumerate() {
        let count = mask.count_ones() as usize;
        assert!(count > 0, "packed action is ineligible in all worlds");
        if index - start == limits.rows || count > limits.action_world_pairs - pairs {
            result.push((start..index, pairs));
            start = index;
            pairs = 0;
        }
        pairs += count;
    }
    if start < masks.len() {
        result.push((start..masks.len(), pairs));
    }
    result
}

pub struct Work<T> {
    pub payload: T,
    pub rows: usize,
    pub pairs: usize,
    /// Flush the last available work for a live root, including a partial batch.
    pub flush: bool,
    /// Latest dispatch time, allowing time for GPU work and readback.
    pub dispatch_by: Option<Instant>,
}

pub struct Producer<T> {
    tx: Sender<(Instant, Work<T>)>,
    limits: Limits,
}

impl<T> Clone for Producer<T> {
    fn clone(&self) -> Self {
        Self {
            tx: self.tx.clone(),
            limits: self.limits,
        }
    }
}

impl<T> Producer<T> {
    /// Applies backpressure on a full ring and returns unsent work on shutdown.
    pub fn submit(&self, work: Work<T>) -> Result<(), Work<T>> {
        assert!((1..=self.limits.rows).contains(&work.rows));
        assert!((work.rows..=self.limits.action_world_pairs).contains(&work.pairs));
        self.tx.send((Instant::now(), work)).map_err(|e| e.0.1)
    }
}

pub struct BatchQueue<T> {
    rx: Receiver<(Instant, Work<T>)>,
    pending: Option<(Instant, Work<T>)>,
    limits: Limits,
    mode: Mode,
}

pub fn queue<T>(capacity: usize, limits: Limits, mode: Mode) -> (Producer<T>, BatchQueue<T>) {
    assert!(
        capacity > 0 && limits.boards > 0 && limits.rows > 0 && limits.action_world_pairs >= 64
    );
    if let Mode::Live { target_boards, .. } = mode {
        assert!((1..=limits.boards).contains(&target_boards));
    }
    let (tx, rx) = bounded(capacity);
    (
        Producer { tx, limits },
        BatchQueue {
            rx,
            pending: None,
            limits,
            mode,
        },
    )
}

impl<T> BatchQueue<T> {
    /// Blocks only while idle in self-play. Live coalescing uses the original
    /// submission time even for a shard deferred across a capacity boundary.
    pub fn next_batch(&mut self) -> Option<Vec<Work<T>>> {
        let (start, mut work) = self.pending.take().or_else(|| self.rx.recv().ok())?;
        let mut deadline = match self.mode {
            Mode::Live { max_wait, .. } => Some(start + max_wait),
            Mode::SelfPlay => None,
        };
        let mut batch = Vec::new();
        let (mut rows, mut pairs) = (0, 0);
        loop {
            rows += work.rows;
            pairs += work.pairs;
            if let (Some(max_wait), Some(dispatch)) = (deadline, work.dispatch_by) {
                deadline = Some(max_wait.min(dispatch));
            }
            let flush = work.flush;
            batch.push(work);
            if batch.len() == self.limits.boards
                || rows == self.limits.rows
                || pairs == self.limits.action_world_pairs
            {
                break;
            }
            let next = match self.mode {
                Mode::SelfPlay => self.rx.try_recv().ok(),
                Mode::Live { target_boards, .. } => {
                    let end = deadline.unwrap();
                    if flush || batch.len() >= target_boards {
                        break;
                    }
                    if Instant::now() >= end {
                        self.rx.try_recv().ok()
                    } else {
                        self.rx.recv_deadline(end).ok()
                    }
                }
            };
            let Some((submitted, next)) = next else { break };
            if next.rows > self.limits.rows - rows
                || next.pairs > self.limits.action_world_pairs - pairs
            {
                self.pending = Some((submitted, next));
                break;
            }
            if let (Mode::Live { max_wait, .. }, Some(end)) = (self.mode, deadline) {
                deadline = Some(end.min(submitted + max_wait));
            }
            work = next;
        }
        Some(batch)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn limits() -> Limits {
        Limits {
            boards: 64,
            rows: 32_000,
            action_world_pairs: 128,
        }
    }

    fn work(id: usize, pairs: usize) -> Work<usize> {
        Work {
            payload: id,
            rows: 2,
            pairs,
            flush: false,
            dispatch_by: None,
        }
    }

    #[test]
    fn self_play_drains_available_work_and_preserves_overflow() {
        let (tx, mut q) = queue(8, limits(), Mode::SelfPlay);
        for (id, pairs) in [40, 80, 20].into_iter().enumerate() {
            assert!(tx.submit(work(id, pairs)).is_ok());
        }
        let first: Vec<_> = q
            .next_batch()
            .unwrap()
            .into_iter()
            .map(|w| w.payload)
            .collect();
        assert_eq!(first, [0, 1]);
        assert_eq!(q.next_batch().unwrap()[0].payload, 2);
        drop(tx);
        assert!(q.next_batch().is_none());

        // Merged case: live_returns_a_chunk_and_flushes_its_tail_with_producer_still_online
        {
                let (tx, mut q) = queue(
                    8,
                    limits(),
                    Mode::Live {
                        target_boards: 4,
                        max_wait: Duration::ZERO,
                    },
                );
                for id in 0..5 {
                    assert!(tx.submit(work(id, 2)).is_ok());
                }
                assert_eq!(q.next_batch().unwrap().len(), 4);
                assert_eq!(q.next_batch().unwrap()[0].payload, 4);
        }

        // Merged case: shards_respect_both_caps_without_losing_rows
        {
                let limits = Limits {
                    rows: 2,
                    ..limits()
                };
                assert_eq!(shard_ranges(&[1, 2, 4], limits), [(0..2, 2), (2..3, 1)]);
                assert_eq!(
                    shard_ranges(&[u64::MAX; 3], self::limits()),
                    [(0..2, 128), (2..3, 64)]
                );
        }

    }

}
