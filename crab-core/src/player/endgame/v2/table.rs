//! Bounds of searched positions, shared by the search threads.
use super::shelf::zeroed;
use super::tiles::{Play, Row};
use std::{cmp::Ordering, sync::atomic::Ordering as AtomicOrdering, time::Instant};

#[derive(Clone, Copy, PartialEq, Debug)]
pub(super) struct Hit {
    pub(super) depth: usize,
    pub(super) swing: i32,
    pub(super) bound: Ordering, // Less = upper, Equal = exact, Greater = lower
    pub(super) first: Row,
    pub(super) horizon: bool,
}

impl Hit {
    // Four words: key0 ^ d0 ^ d1, key1, d0, d1. A reader checks both key
    // words against the data it read, so a slot torn by a concurrent writer
    // reads as a miss. d0 holds swing (i16), score (u16), depth (u8) and
    // flags; d1 is the play. Bits 0-1 of the flags: 0 empty, 1 upper, 2
    // exact, 3 lower. Bit 2: horizon. The top 16 bits are the table's round.
    fn encode(&self, key: [u64; 2], round: u64) -> Option<[u64; 4]> {
        let swing = i16::try_from(self.swing).ok()?;
        let score = u16::try_from(self.first.1).ok()?;
        let flags = (self.bound as i8 + 2) as u64 | u64::from(self.horizon) << 2;
        let d0 = u64::from(swing as u16) | u64::from(score) << 16 | (self.depth.min(255) as u64) << 32 | flags << 40 | round << 48;
        let d1 = self.first.0.0;
        Some([key[0] ^ d0 ^ d1, key[1], d0, d1])
    }
    fn decode(w: [u64; 4]) -> Self {
        Self {
            depth: usize::from((w[2] >> 32) as u8),
            swing: i32::from(w[2] as u16 as i16),
            bound: [Ordering::Less, Ordering::Less, Ordering::Equal, Ordering::Greater][(w[2] >> 40 & 3) as usize],
            first: (Play(w[3]), i32::from((w[2] >> 16) as u16)),
            horizon: w[2] >> 42 & 1 != 0,
        }
    }
}

/// Terminal entries outrank any horizon entry, then depth counts.
fn priority(d0: u64) -> u64 {
    if d0 >> 42 & 1 == 0 { u64::MAX } else { d0 >> 32 & 255 }
}

/// Lock-free two-way buckets shared by the search threads. The first way
/// keeps the deeper or terminal entry, the second takes the newcomer. A hit
/// compares the full 128-bit key, so a torn or foreign slot is a miss.
/// Two 32-byte ways in one cache line.
#[repr(align(64))]
struct Bucket([std::sync::atomic::AtomicU64; 8]);

pub(crate) struct SharedTable {
    buckets: Box<[Bucket]>,
    mask: usize,
    /// Entries of another round count as empty, so that a table is emptied
    /// by counting on. 16 bits.
    round: u64,
}

impl SharedTable {
    /// Sized to the expected number of searched positions; zeroed pages are
    /// mapped lazily, so an unused table costs nothing.
    pub(super) fn for_budget(deadline: Instant, node_cap: u64, threads: usize) -> Self {
        let ms = deadline
            .saturating_duration_since(Instant::now())
            .as_millis() as u64;
        let expected = node_cap
            .min(ms.saturating_mul(400))
            .saturating_mul(threads as u64);
        Self::new((expected / 2).next_power_of_two().clamp(1 << 12, 1 << 20) as usize)
    }
    pub(super) fn new(buckets: usize) -> Self {
        // SAFETY: a bucket is an array of atomics, for which zero is a value.
        let buckets_box = unsafe { zeroed(buckets) };
        Self {
            buckets: buckets_box,
            mask: buckets - 1,
            round: 0,
        }
    }
    /// The words of one way: all zero when it holds nothing of this round.
    #[inline(always)]
    fn load(&self, bucket: &Bucket, way: usize) -> [u64; 4] {
        let words: [u64; 4] = std::array::from_fn(|i| bucket.0[4 * way + i].load(AtomicOrdering::Relaxed));
        if words[2] >> 48 == self.round { words } else { [0; 4] }
    }
    #[inline(always)]
    fn names(w: &[u64; 4], key: [u64; 2]) -> bool {
        w[1] == key[1] && w[0] ^ w[2] ^ w[3] == key[0] && w[2] >> 40 & 3 != 0
    }
    #[inline(always)]
    pub(super) fn get(&self, key: [u64; 2]) -> Option<Hit> {
        let bucket = &self.buckets[key[0] as usize & self.mask];
        (0..2).map(|way| self.load(bucket, way)).find(|w| Self::names(w, key)).map(Hit::decode)
    }
    pub(super) fn insert(&self, key: [u64; 2], hit: Hit) {
        // Values outside 16 bits cannot occur in an endgame; such an entry
        // would simply not be stored.
        let Some(new) = hit.encode(key, self.round) else { return };
        debug_assert_eq!(Hit::decode(new), Hit { depth: hit.depth.min(255), ..hit });
        let bucket = &self.buckets[key[0] as usize & self.mask];
        let ways = [self.load(bucket, 0), self.load(bucket, 1)];
        let store = |way: usize, words: [u64; 4]| {
            for (i, w) in words.into_iter().enumerate() {
                bucket.0[4 * way + i].store(w, AtomicOrdering::Relaxed);
            }
        };
        if let Some(way) = (0..2).find(|&way| Self::names(&ways[way], key)) {
            // Keep a terminal entry over a horizon one, and an exact terminal value always.
            let old = ways[way][2] >> 40 & 7;
            if old & 4 == 0 && (hit.horizon || old & 3 == 2) {
                return;
            }
            store(way, new);
        } else if ways[0][2] >> 40 & 3 == 0 {
            store(0, new);
        } else if priority(new[2]) >= priority(ways[0][2]) {
            store(1, ways[0]);
            store(0, new);
        } else {
            store(1, new);
        }
    }
}

impl SharedTable {
    /// Empties the table and uses only its first `buckets`, a power of two.
    pub(super) fn restart(&mut self, buckets: usize) {
        self.mask = buckets - 1;
        self.round += 1;
        if self.round >> 16 != 0 {
            self.round = 0;
            for w in self.buckets.iter_mut().flat_map(|b| b.0.iter_mut()) {
                *w.get_mut() = 0;
            }
        }
    }
}

/// A table that outlives single solves: callers solving many related
/// positions (each draw and move of a last-draw search) share one, from any
/// number of threads. Entries are keyed by full positions, so they are
/// valid for every root.
///
/// Searchers hold it as well: one that got no processor may still be at its
/// last position when the call it helped has long answered. What it writes
/// then is as true as before.
pub struct Table(pub(super) std::sync::Arc<SharedTable>);

impl Table {
    /// `buckets` is rounded up to a power of two; two entries per bucket.
    pub fn new(buckets: usize) -> Self {
        Self(std::sync::Arc::new(SharedTable::new(buckets.next_power_of_two().max(1 << 12))))
    }

    /// Forget every entry. Entries stay valid across roots, but a table kept
    /// for many games would fill its first ways with old terminal entries.
    pub fn clear(&self) {
        for w in self.0.buckets.iter().flat_map(|b| b.0.iter()) {
            w.store(0, AtomicOrdering::Relaxed);
        }
    }
}
