//! Lane lists kept for the whole process: every placement of a set of tiles
//! on a lane, under the lane's content. The same lanes come back in sibling
//! draws, under other racks, after other root moves and on other threads, so
//! all solvers read and fill one shelf without locks.
//!
//! A solver writes rows only into its own tray, a ring that overwrites its
//! oldest lists. A reader copies what it wants out of a list and then asks
//! whether the ring has come round to it meanwhile; if so, the copy is void.
//! What is on the shelf decides how fast a list is had, never what is in it.
use super::tiles::Play;
use super::rows::{Columns, Rows};
use std::cell::UnsafeCell;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering::*, fence};

/// Lanes: one cache line each, 16 MB, mapped when touched.
const LANES: usize = 1 << 18;
/// Solvers that can hold a tray at once. One without a tray keeps nothing.
const TRAYS: usize = 128;
/// Rows of a tray: 16 bytes each, 4 MB, mapped when touched.
const ROOM: usize = 1 << 18;

pub(super) struct Shelf {
    lanes: Box<[Lane]>,
    /// Each made when it is first claimed.
    trays: Box<[OnceLock<Tray>]>,
    taken: [AtomicU64; TRAYS / 64],
}

/// Two lists of one lane under its 128-bit name: name0 ^ lists, name1, two
/// words for each list. A reader checks both names against the words it
/// read, so a slot torn by another writer reads as a miss.
#[repr(align(64))]
struct Lane([AtomicU64; 8]);

struct Tray {
    /// Rows ever reserved. The rows from `ROOM` before it are intact.
    end: AtomicU64,
    need: Box<[UnsafeCell<u32>]>,
    score: Box<[UnsafeCell<i16>]>,
    gain: Box<[UnsafeCell<i16>]>,
    play: Box<[UnsafeCell<Play>]>,
}
// SAFETY: only the holder of a tray writes its rows. Readers may race with
// that write; they copy plain integers and use the copy only after `intact`.
unsafe impl Sync for Tray {}
unsafe impl Send for Tray {}

impl Tray {
    /// The rows from `at` on.
    #[inline(always)]
    fn columns(&self, at: usize) -> Columns {
        debug_assert!(at < ROOM);
        // SAFETY: `at` is inside.
        unsafe {
            Columns {
                need: self.need.as_ptr().cast::<u32>().add(at),
                score: self.score.as_ptr().cast::<i16>().add(at),
                gain: self.gain.as_ptr().cast::<i16>().add(at),
                play: self.play.as_ptr().cast::<Play>().add(at),
            }
        }
    }
    fn new() -> Self {
        // SAFETY: zero is a value of an integer in a cell.
        unsafe { Self { end: AtomicU64::new(0), need: zeroed(ROOM + 8), score: zeroed(ROOM + 8), gain: zeroed(ROOM + 8), play: zeroed(ROOM + 8) } }
    }
}

/// Where a list lies: the tiles it was walked for, its tray and rows.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) struct List {
    pub(super) tiles: u32,
    pub(super) len: u32,
    tray: u8,
    start: u64,
}

impl List {
    fn encode(self) -> [u64; 2] {
        [1 << 63 | u64::from(self.tray) << 48 | self.start, u64::from(self.tiles) | u64::from(self.len) << 32]
    }
    fn decode(w: [u64; 2]) -> Option<Self> {
        (w[0] >> 63 != 0).then_some(Self {
            tiles: w[1] as u32,
            len: (w[1] >> 32) as u32,
            tray: (w[0] >> 48) as u8 & 127,
            start: w[0] & ((1 << 48) - 1),
        })
    }
}

/// `n` zeroed values whose pages are mapped when touched.
///
/// # Safety
/// All zero bits must be a value of `T`.
pub(super) unsafe fn zeroed<T>(n: usize) -> Box<[T]> {
    let layout = std::alloc::Layout::array::<T>(n).expect("size");
    assert!(layout.size() > 0);
    // SAFETY: the layout is not empty and the slice owns the whole allocation.
    unsafe {
        let ptr = std::alloc::alloc_zeroed(layout) as *mut T;
        if ptr.is_null() {
            std::alloc::handle_alloc_error(layout);
        }
        Box::from_raw(std::ptr::slice_from_raw_parts_mut(ptr, n))
    }
}

impl Shelf {
    pub(super) fn shared() -> &'static Self {
        static SHELF: OnceLock<Shelf> = OnceLock::new();
        SHELF.get_or_init(|| Self {
            // SAFETY: zero is a value of an atomic.
            lanes: unsafe { zeroed(LANES) },
            trays: (0..TRAYS).map(|_| OnceLock::new()).collect(),
            taken: Default::default(),
        })
    }

    #[inline(always)]
    fn slot(&self, name: [u64; 2]) -> &Lane {
        &self.lanes[name[0] as usize & (LANES - 1)]
    }

    #[inline(always)]
    pub(super) fn prefetch(&self, name: [u64; 2]) {
        #[cfg(target_arch = "x86_64")]
        // SAFETY: a prefetch reads nothing, and the address is in bounds.
        unsafe {
            use std::arch::x86_64::{_MM_HINT_T0, _mm_prefetch};
            _mm_prefetch::<_MM_HINT_T0>(std::ptr::from_ref(self.slot(name)).cast());
        }
    }

    pub(super) fn clear(&self) {
        for word in self.lanes.iter().flat_map(|lane| &lane.0) {
            word.store(0, Relaxed);
        }
    }

    /// The lists of a lane.
    #[inline(always)]
    pub(super) fn lists(&self, name: [u64; 2]) -> [Option<List>; 2] {
        let slot = &self.slot(name).0;
        if slot[1].load(Relaxed) != name[1] {
            return [None; 2];
        }
        let w: [u64; 4] = std::array::from_fn(|i| slot[2 + i].load(Relaxed));
        if slot[0].load(Acquire) != name[0] ^ w[0] ^ w[1].rotate_left(1) ^ w[2].rotate_left(2) ^ w[3].rotate_left(3) {
            return [None; 2];
        }
        [List::decode([w[0], w[1]]), List::decode([w[2], w[3]])]
    }

    fn put(&self, name: [u64; 2], lists: [Option<List>; 2]) {
        let slot = &self.slot(name).0;
        let [a, b] = lists.map(|l| l.map_or([0; 2], List::encode));
        let w = [a[0], a[1], b[0], b[1]];
        slot[1].store(name[1], Relaxed);
        for (i, w) in w.into_iter().enumerate() {
            slot[2 + i].store(w, Relaxed);
        }
        // Release: whoever reads this name reads the rows as written.
        slot[0].store(name[0] ^ w[0] ^ w[1].rotate_left(1) ^ w[2].rotate_left(2) ^ w[3].rotate_left(3), Release);
    }

    /// Whether the list's rows are still its own.
    #[inline(always)]
    pub(super) fn intact(&self, list: List) -> bool {
        fence(Acquire);
        self.trays[usize::from(list.tray)].get().is_some_and(|t| t.end.load(Relaxed) <= list.start + ROOM as u64)
    }

    /// Appends to `out` the rows that `tiles` can play. False when they were
    /// overwritten meanwhile: `out` is then as before.
    ///
    /// # Safety
    /// With `FAST` the processor has AVX2.
    #[inline(always)]
    pub(super) unsafe fn take<const FAST: bool>(&self, list: List, tiles: u32, out: &mut Rows) -> bool {
        let Some(tray) = self.trays[usize::from(list.tray)].get() else { return false };
        let (start, len) = (list.start as usize & (ROOM - 1), list.len as usize);
        assert!(start + len <= ROOM);
        let before = out.len();
        // SAFETY: the rows lie inside the tray, which goes on for eight more.
        // Its writer may be overwriting them: what is copied is then
        // arbitrary, and dropped below.
        unsafe { out.take::<FAST>(tray.columns(start), len, tiles) };
        let whole = self.intact(list);
        if !whole {
            out.truncate(before);
        }
        whole
    }

    pub(super) fn claim(&'static self) -> Option<Hold> {
        for (i, word) in self.taken.iter().enumerate() {
            let mut now = word.load(Relaxed);
            while now != u64::MAX {
                let bit = now.trailing_ones();
                match word.compare_exchange_weak(now, now | 1 << bit, Acquire, Relaxed) {
                    Ok(_) => {
                        let tray = (64 * i) as u8 + bit as u8;
                        self.trays[usize::from(tray)].get_or_init(Tray::new);
                        return Some(Hold { shelf: self, tray });
                    }
                    Err(new) => now = new,
                }
            }
        }
        None
    }
}

/// The right to write one tray, until dropped.
pub(super) struct Hold {
    shelf: &'static Shelf,
    tray: u8,
}

impl Drop for Hold {
    fn drop(&mut self) {
        self.shelf.taken[usize::from(self.tray) / 64].fetch_and(!(1 << (self.tray % 64)), Release);
    }
}

impl Hold {
    /// Keeps `rows`, all that `tiles` can play on the lane `name`, beside or
    /// in place of what is there.
    pub(super) fn keep(&mut self, name: [u64; 2], tiles: u32, rows: &Rows) {
        let len = rows.len();
        if len > ROOM / 8 {
            return;
        }
        let tray = self.shelf.trays[usize::from(self.tray)].get().expect("made when claimed");
        let end = tray.end.load(Relaxed);
        let mut start = end;
        if (start as usize & (ROOM - 1)) + len > ROOM {
            start = start.next_multiple_of(ROOM as u64);
        }
        tray.end.store(start + len as u64, Relaxed);
        // The new end is seen before any row written after it.
        fence(Release);
        let at = start as usize & (ROOM - 1);
        let (from, to) = (rows.columns(0), tray.columns(at));
        // SAFETY: only this holder writes the tray, and the rows fit.
        unsafe {
            std::ptr::copy_nonoverlapping(from.need, to.need.cast_mut(), len);
            std::ptr::copy_nonoverlapping(from.score, to.score.cast_mut(), len);
            std::ptr::copy_nonoverlapping(from.gain, to.gain.cast_mut(), len);
            std::ptr::copy_nonoverlapping(from.play, to.play.cast_mut(), len);
        }
        let new = List { tiles, len: len as u32, tray: self.tray, start };
        let mut lists = self.shelf.lists(name).map(|l| l.filter(|&l| self.shelf.intact(l)));
        // A list for fewer tiles is of no more use; else the smaller goes.
        let way = if lists[0].is_none_or(|l| l.tiles & !tiles == 0) {
            0
        } else if lists[1].is_none_or(|l| l.tiles & !tiles == 0) {
            1
        } else {
            usize::from(lists[0].unwrap().tiles.count_ones() > lists[1].unwrap().tiles.count_ones())
        };
        lists[way] = Some(new);
        self.shelf.put(name, lists);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Four writers with their own trays and readers of everything: a list
    /// read as intact is always the one its name and tiles call for.
    #[test]
    fn a_list_read_whole_is_the_one_written() {
        let shelf = Shelf::shared();
        let name = |n: u64| [n.wrapping_mul(0x9e37_79b9_7f4a_7c15), n.wrapping_mul(0xd6e8_feb8_6659_fd93) | 1];
        // Row i of list n needs bit i % 9 and says so in play and score.
        let row = |n: u64, i: u32| {
            let score = ((n * 31 + u64::from(i)) % 1000) as i16;
            (1u32 << (i % 9), score, score + (i % 7) as i16, Play(n << 20 | u64::from(i)))
        };
        let read = std::sync::atomic::AtomicU64::new(0);
        std::thread::scope(|scope| {
            for t in 0..4u64 {
                let read = &read;
                scope.spawn(move || {
                    let mut hold = shelf.claim().unwrap();
                    let (mut rows, mut picked) = (Rows::default(), Rows::default());
                    let mut x = 0x1234_5678u64 + t;
                    for _ in 0..60_000 {
                        x = x.wrapping_mul(0x5851_f42d_4c95_7f2d).wrapping_add(0x1405_7b7e_f767_814f);
                        let n = (x >> 40) % 5000 + (1 << 40);
                        let tiles = [0x1ff, 0x0f3][(x >> 33) as usize & 1];
                        let len = (n % 97) as u32;
                        let list = shelf.lists(name(n)).into_iter().flatten().find(|l| tiles & !l.tiles == 0);
                        if let Some(list) = list {
                            picked.truncate(0);
                            // SAFETY: `FAST` only where `fast` saw AVX2.
                            let whole = unsafe {
                                if super::super::lists::fast() { shelf.take::<true>(list, tiles, &mut picked) } else { shelf.take::<false>(list, tiles, &mut picked) }
                            };
                            if whole {
                                let want: Vec<_> = (0..len).map(|i| row(n, i)).filter(|r| r.0 & list.tiles != 0 && r.0 & !tiles == 0).collect();
                                assert_eq!(picked.all(), want);
                                read.fetch_add(1, Relaxed);
                                continue;
                            }
                        }
                        rows.truncate(0);
                        for r in (0..len).map(|i| row(n, i)).filter(|r| r.0 & !tiles == 0) {
                            rows.push(r.0, r.1.into(), (r.2 - r.1) as u8, r.3);
                        }
                        hold.keep(name(n), tiles, &rows);
                    }
                });
            }
        });
        assert!(read.load(Relaxed) > 0);
    }
}
