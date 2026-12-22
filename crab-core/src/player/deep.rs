//! Keep a bounded window of paired worlds in flight. An ordinal fixes its
//! shuffle and private draw stream, so a fast pair cannot enter the stopping
//! test ahead of a slow one.
use super::Rng;
use std::{
    collections::BTreeMap,
    sync::atomic::{AtomicBool, Ordering},
    time::Instant,
};

pub(super) fn ordered(
    pool: &[u8],
    seed: u64,
    workers: usize,
    stop: Instant,
    pair: impl Fn(&mut (Vec<u8>, Rng)) -> Option<f64> + Sync,
    mut observe: impl FnMut(f64) -> bool,
) {
    let halt = AtomicBool::new(false);
    std::thread::scope(|scope| {
        let (send, jobs) = crossbeam_channel::unbounded::<u64>();
        let (out, results) = crossbeam_channel::unbounded();
        for _ in 0..workers {
            let (jobs, out, halt, pair) = (jobs.clone(), out.clone(), &halt, &pair);
            scope.spawn(move || {
                let mut stream = (pool.to_vec(), Rng::new(seed));
                for i in jobs {
                    if halt.load(Ordering::Relaxed) || Instant::now() >= stop {
                        break;
                    }
                    stream.0.copy_from_slice(pool);
                    stream.1 = Rng::new(seed ^ i.wrapping_mul(0xd1342543de82ef95));
                    if out.send((i, pair(&mut stream))).is_err() {
                        break;
                    }
                }
            });
        }
        drop(out);
        drop(jobs);
        let mut issued = 0;
        let mut next = 0;
        let mut waiting = BTreeMap::new();
        'running: loop {
            let left = stop.saturating_duration_since(Instant::now());
            if left.is_zero() {
                break;
            }
            while issued - next < (2 * workers) as u64 {
                if send.send(issued).is_err() {
                    break 'running;
                }
                issued += 1;
            }
            let Ok((i, value)) = results.recv_timeout(left) else {
                break;
            };
            waiting.insert(i, value);
            while let Some(value) = waiting.remove(&next) {
                let Some(v) = value else {
                    break 'running;
                };
                next += 1;
                if observe(v) {
                    break 'running;
                }
            }
        }
        halt.store(true, Ordering::Relaxed);
        drop(send);
    });
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn worlds_are_revealed_in_ordinal_order_with_any_worker_count() {
        let collect = |n| {
            let mut rows = Vec::new();
            ordered(
                &[0, 1, 2],
                43,
                n,
                Instant::now() + std::time::Duration::from_secs(60),
                |(_, r)| Some(r.below(99999) as f64),
                |v| {
                    rows.push(v);
                    rows.len() == 40
                },
            );
            rows
        };
        let expected: Vec<_> = (0..40u64)
            .map(|i| Rng::new(43 ^ i.wrapping_mul(0xd1342543de82ef95)).below(99999) as f64)
            .collect();
        assert_eq!(collect(2), expected);
        assert_eq!(collect(12), expected);
    }
}
