//! Every play of a lane, for any rack of the turn.
//!
//! From the root of a late turn to its last tile only the mover's rack and
//! the unseen pool can appear: 28 tiles at most. A lane that keeps coming
//! back is listed once with all of them, and every play is kept, best first.
//! The best play for one rack is then the first row whose tiles the rack
//! holds. (MAGPIE tabulates its root board by tile set for a similar end; the
//! idea is theirs, the code is not.)
//!
//! A move changes about a third of the lanes, and in most of them one or two
//! squares. The plays of a changed lane are those it had that stay clear of
//! these squares, and those that cover one: only the second kind is looked up.
//!
//! Most racks do not hold a blank, and with one a lane has about ten
//! times as many plays. So those racks have lists of their own, without it.
use super::*;
use crate::movegen::{Cell, best::Best};
use std::sync::atomic::{AtomicU32, AtomicUsize, Ordering::{AcqRel, Acquire, Release}};

/// The turn's tiles as the bits of the empty-bag solver's `Pool`.
pub(super) struct Numbers {
    pub pool: Pool,
    /// Each kind of tile there is, with its first bit.
    kinds: Vec<(u8, u8)>,
    tiles: Tiles,
    /// The root's rack, its unseen pool, and the size of its bag.
    own: u32,
    unseen: u32,
    draws: u32,
}

impl Numbers {
    fn new(view: &View) -> Self {
        let pool = Pool::new(&every(view));
        let mut numbers = Self {
            kinds: pool.kinds().collect(),
            tiles: Tiles::of(&every(view)),
            own: 0,
            unseen: 0,
            draws: (count(&view.unseen) - view.opponent_rack_size) as u32,
            pool,
        };
        (numbers.own, numbers.unseen) = (numbers.set(Tiles::of(&view.rack)), numbers.set(Tiles::of(&view.unseen)));
        numbers
    }

    pub fn set(&self, tiles: Tiles) -> u32 {
        let mut set = 0;
        for &(kind, at) in &self.kinds {
            set |= ((1u32 << tiles.of_kind(kind)) - 1) << at;
        }
        set
    }

    /// Whether a play of these tiles is in a part: in the first if they all
    /// come from the unseen pool, in the second if at most a bag of them
    /// changed sides. The search also asks what the other side would do with
    /// tiles that we hold, and they would draw those from the bag as well.
    #[inline(always)]
    fn within(&self, part: usize, need: u32) -> bool {
        let (new, old) = (need & !self.unseen, need & !self.own);
        if part == 0 { new == 0 } else { new.count_ones().min(old.count_ones()) <= self.draws }
    }

    /// The part of a lane's plays that holds all plays of the rack `set`.
    /// A world imagined inside an imagined world can have a rack that
    /// neither covers.
    pub fn part(&self, set: u32) -> Option<usize> {
        (0..2).find(|&part| self.within(part, set))
    }
}

/// All tiles that can still appear.
pub(super) fn every(view: &View) -> Rack {
    std::array::from_fn(|t| view.rack[t] + view.unseen[t])
}

/// The plays of one lane by gain, the score plus twice the points of the
/// tiles played: with an empty bag that is the static order of all plays that
/// do not go out.
///
/// They come in two parts, see `Numbers::within`: the plays from the unseen
/// pool alone, which are few, and all those any rack is likely to ask for.
///
/// One piece of memory holds this header and then, for each part, the gains
/// and the tile sets in blocks of eight, filled up with sets no rack holds,
/// and the plays.
#[repr(C)]
pub(super) struct Lane {
    name: [u64; 2],
    parts: [Part; 2],
    /// The highest gain of each.
    tops: [i16; 2],
}

/// The plays of a lane, and the highest gain of each part: enough to pass
/// over the lane without a look at its memory.
#[derive(Clone, Copy)]
pub(super) struct List<'l> {
    lane: &'l Lane,
    tops: [i16; 2],
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct Part {
    /// In words from the start of the header.
    start: u32,
    rows: u32,
    blocks: u32,
}

/// One part, ready to be read.
struct Plays<'l> {
    gains: &'l [[i16; 8]],
    needs: &'l [[u32; 8]],
    scores: &'l [[i16; 8]],
    plays: &'l [[Play; 8]],
}

impl Lane {
    const HEAD: usize = std::mem::size_of::<Lane>() / 8;
    const NONE: u32 = u32::MAX;

    /// Words of memory for the plays of a part.
    fn room(rows: usize) -> usize {
        16 * rows.div_ceil(8)
    }
    #[inline(always)]
    fn plays(&self, part: usize) -> Plays<'_> {
        let Part { start, blocks, .. } = self.parts[part];
        let blocks = blocks as usize;
        // SAFETY: `Builder::build` wrote the parts behind the header in one
        // piece: two, four, two and eight words a block.
        unsafe {
            let at = (&raw const *self).cast::<u64>().add(start as usize);
            Plays {
                gains: std::slice::from_raw_parts(at.cast(), blocks),
                needs: std::slice::from_raw_parts(at.add(2 * blocks).cast(), blocks),
                scores: std::slice::from_raw_parts(at.add(6 * blocks).cast(), blocks),
                plays: std::slice::from_raw_parts(at.add(8 * blocks).cast(), blocks),
            }
        }
    }
}

/// What a lane had before some of its squares changed.
#[derive(Clone, Copy)]
pub(super) struct Before<'l> {
    pub list: List<'l>,
    /// The squares that no play of then may cover now, and those of them that
    /// every new play covers one of.
    pub clear: u32,
    pub only: u32,
}

/// Scratch of a worker that builds lanes.
#[derive(Default)]
pub(super) struct Builder {
    speller: Speller,
    rows: Rows,
    order: Vec<u64>,
    /// Free words of the chunk of memory in use. `Lanes::chunk` gave it.
    free: Option<(std::ptr::NonNull<u64>, usize)>,
}

impl Builder {
    /// None if it has too many plays or the memory is used up.
    #[allow(clippy::too_many_arguments)]
    fn build<'l>(
        &mut self, kwg: &Kwg, cells: &[Cell; 225], lane: usize, name: [u64; 2], wild: bool, before: Option<Before<'_>>, lanes: &'l Lanes,
    ) -> Option<&'l Lane> {
        let numbers = &lanes.numbers;
        let Self { speller, rows, order, free } = self;
        // Tiles that came onto this lane since the root are on no rack.
        let mut gone = Tiles::default();
        for at in 0..15 {
            let q = crate::lanes::lane_square(lane, at);
            let tile = cells[q].tile;
            if tile != 0 && lanes.board[q] == 0 {
                gone = gone + Tiles::one(if tile & 128 != 0 { 26 } else { tile - 1 });
            }
        }
        let all = numbers.set(numbers.tiles - gone) & if wild { u32::MAX } else { !BLANKS };
        rows.truncate(0);
        let only = before.map_or(u32::MAX, |b| b.only);
        if !speller.list(kwg.book(), &numbers.pool, cells, lane, all, only, |need| numbers.within(1, need), rows) {
            return None;
        }
        if let Some(Before { list, clear, .. }) = before {
            let plays = list.lane.plays(1);
            for i in 0..list.lane.parts[1].rows as usize {
                let (need, play) = (plays.needs[i / 8][i % 8], plays.plays[i / 8][i % 8]);
                if need & !all == 0 && play.squares() & clear == 0 {
                    rows.push(need, plays.scores[i / 8][i % 8].into(), numbers.pool.points(need), play);
                }
            }
        }
        // `Rows` counts the points of the tiles once.
        let gain = |i: usize| 2 * rows.gain()[i] - rows.score()[i];
        order.clear();
        order.extend((0..rows.len()).map(|i| ((i32::from(gain(i)) + (1 << 16)) as u64) << 32 | i as u64));
        order.sort_unstable_by(|a, b| b.cmp(a));
        let needs = rows.need();
        let counts = [needs.iter().filter(|&&n| numbers.within(0, n)).count(), rows.len()];
        let room = Lane::HEAD + Lane::room(counts[0]) + Lane::room(counts[1]);
        let (at, left) = free.take().filter(|f| f.1 >= room).or_else(|| lanes.chunk(room))?;
        let (mut parts, mut tops) = ([Part::default(); 2], [i16::MIN; 2]);
        let mut start = Lane::HEAD;
        // SAFETY: `at` starts `left >= room` words that nobody else uses, and
        // the header and the parts add up to `room`.
        unsafe {
            for (part, count) in counts.into_iter().enumerate() {
                let blocks = count.div_ceil(8);
                let data = at.add(start);
                let (gains, need) = (data.cast::<i16>(), data.add(2 * blocks).cast::<u32>());
                let (score, play) = (data.add(6 * blocks).cast::<i16>(), data.add(8 * blocks).cast::<Play>());
                let mut held = order.iter().map(|&o| o as u32 as usize).filter(|&r| part == 1 || numbers.within(0, needs[r]));
                for i in 0..8 * blocks {
                    let (g, n, s, p) = held.next().map_or((i16::MIN, Lane::NONE, 0, Play::PASS), |r| (gain(r), needs[r], rows.score()[r], rows.play()[r]));
                    gains.add(i).write(g);
                    need.add(i).write(n);
                    score.add(i).write(s);
                    play.add(i).write(p);
                }
                parts[part] = Part { start: start as u32, rows: count as u32, blocks: blocks as u32 };
                if count > 0 {
                    tops[part] = gains.read();
                }
                start += Lane::room(count);
            }
            debug_assert_eq!(start, room);
            let head = at.cast::<Lane>();
            head.write(Lane { name, parts, tops });
            *free = Some((at.add(room), left - room));
            Some(head.as_ref())
        }
    }
}

/// The lanes of a turn by name: how often each was asked for, and its plays
/// once that is often enough.
pub(super) struct Lanes {
    pub numbers: Numbers,
    memory: Memory,
    /// The root's.
    board: [u8; 225],
    /// A lane is listed when it was asked for two to this many times: for
    /// racks without a blank, and for those with one, where a list is about
    /// ten times as long.
    pub first: [u32; 2],
}

/// What a turn's lanes live in, kept for the next turn.
#[derive(Default)]
struct Memory {
    /// (name, times asked for or the address of the plays).
    slots: Box<[(AtomicU64, AtomicUsize)]>,
    /// Chunks in use and free ones.
    chunks: std::sync::Mutex<[Vec<Chunk>; 2]>,
    /// What to add to `Lanes::first`: more the less memory is left, and the
    /// most without any.
    later: AtomicU32,
}

/// Memory that is handed on from turn to turn: its start and its length in
/// words.
struct Chunk(std::ptr::NonNull<u64>, usize);
// SAFETY: a plain allocation; `Lanes` decides who uses it.
unsafe impl Send for Chunk {}
impl Drop for Chunk {
    fn drop(&mut self) {
        // SAFETY: a boxed slice of this length from `Lanes::chunk`. It goes
        // with its `Memory`, after the lanes that lie in it.
        drop(unsafe { Box::from_raw(std::ptr::slice_from_raw_parts_mut(self.0.as_ptr(), self.1)) });
    }
}
static IDLE: std::sync::Mutex<Vec<Memory>> = std::sync::Mutex::new(Vec::new());

impl Drop for Lanes {
    fn drop(&mut self) {
        let mut memory = std::mem::take(&mut self.memory);
        let [used, free] = memory.chunks.get_mut().unwrap_or_else(|p| p.into_inner());
        free.append(used);
        // One long list needs more than a chunk, seldom twice. Of the others a
        // turn makes no more than it can use.
        free.retain(|c| c.1 == Self::CHUNK);
        super::state::keep(&IDLE, memory);
    }
}

/// The name of a lane's list for racks with a blank, or without.
#[inline(always)]
pub(super) fn named(name: [u64; 2], wild: bool) -> [u64; 2] {
    if wild { [name[0] ^ 0x4528_21e6_38d0_1376, name[1] ^ 0xbe54_66cf_34e9_0c6c] } else { name }
}

impl Lanes {
    const SLOTS: usize = 1 << 18;
    /// Words of a chunk: 256 KB.
    const CHUNK: usize = 1 << 15;
    /// The most chunks of a turn: 96 MB.
    const CHUNKS: usize = 384;
    /// `first`, but for whole games from bag 5 up: earlier lists cost the
    /// race and the pre-endgame more than they save.
    const FIRST: [u32; 2] = [5, 6];
    /// `first` for those.
    pub const SOON: [u32; 2] = [1, 4];

    pub fn new(view: &View) -> Self {
        let mut memory = IDLE.lock().unwrap_or_else(|p| p.into_inner()).pop().unwrap_or_default();
        if memory.slots.is_empty() {
            memory.slots = (0..Self::SLOTS).map(|_| Default::default()).collect();
        } else {
            for slot in memory.slots.iter_mut() {
                *slot = Default::default();
            }
        }
        *memory.later.get_mut() = 0;
        Self {
            numbers: Numbers::new(view),
            memory,
            board: view.board,
            first: Self::FIRST,
        }
    }

    /// How many lanes have their plays.
    #[cfg(test)]
    pub fn built(&self) -> usize {
        self.memory.slots.iter().filter(|s| s.1.load(Acquire) >= 1 << 15).count()
    }

    /// At least `room` words that live as long as the turn's lanes, while
    /// there are any.
    fn chunk(&self, room: usize) -> Option<(std::ptr::NonNull<u64>, usize)> {
        let mut chunks = self.memory.chunks.lock().unwrap_or_else(|p| p.into_inner());
        let used = chunks[0].len();
        // Lanes that come up more often have a claim to what is left.
        self.memory.later.store(if used == Self::CHUNKS { u32::MAX / 2 } else { 2 * (4 * used / Self::CHUNKS) as u32 }, Relaxed);
        if used == Self::CHUNKS {
            return None;
        }
        let chunk = match chunks[1].iter().rposition(|c| c.1 >= room) {
            Some(i) => chunks[1].swap_remove(i),
            None => {
                let new = Box::leak(vec![0u64; room.max(Self::CHUNK)].into_boxed_slice());
                Chunk(std::ptr::NonNull::from(&mut *new).cast(), new.len())
            }
        };
        let whole = (chunk.0, chunk.1);
        chunks[0].push(chunk);
        Some(whole)
    }

    /// Asks for the memory that `get` reads for a lane.
    #[inline(always)]
    pub fn fetch(&self, name: [u64; 2]) {
        #[cfg(target_arch = "x86_64")]
        // SAFETY: a prefetch reads nothing, whatever its address.
        unsafe {
            use std::arch::x86_64::{_MM_HINT_T0, _mm_prefetch};
            let first = self.memory.slots.as_ptr().wrapping_add(name[1] as usize & (Self::SLOTS - 8));
            _mm_prefetch::<_MM_HINT_T0>(first.cast());
            _mm_prefetch::<_MM_HINT_T0>(first.wrapping_add(4).cast());
        }
        #[cfg(not(target_arch = "x86_64"))]
        let _ = name;
    }

    /// The plays of `lane`, once it has come up often enough. Racks with a
    /// blank (`wild`) have lists of their own: the others hold no blank.
    #[allow(clippy::too_many_arguments)]
    pub fn get(
        &self, kwg: &Kwg, builder: &mut Builder, cells: &[Cell; 225], lane: usize, name: [u64; 2], wild: bool, before: Option<Before<'_>>,
    ) -> Option<List<'_>> {
        let key = name[0] | 1;
        let first = name[1] as usize & (Self::SLOTS - 8);
        let slots = &self.memory.slots[first..first + 8];
        let mut least = (Self::COUNTS, 0);
        for (i, slot) in slots.iter().enumerate() {
            let mut held = slot.0.load(Relaxed);
            if held == 0 {
                held = slot.0.compare_exchange(0, key, Relaxed, Relaxed).map_or_else(|k| k, |_| key);
            }
            if held == key {
                return self.ask(slot, wild, || builder.build(kwg, cells, lane, name, wild, before, self))
                    .filter(|l| l.name == name)
                    .map(|lane| List { lane, tops: lane.tops });
            }
            least = least.min((slot.1.load(Relaxed), i));
        }
        // The lane asked for least makes room for this one. A thread that
        // still counts the old one here does no harm: a list has its name.
        if least.0 < Self::COUNTS {
            slots[least.1].1.store(1, Relaxed);
            slots[least.1].0.store(key, Relaxed);
        }
        None
    }

    /// Counts stay below every address.
    const COUNTS: usize = 1 << 15;

    fn ask<'l>(&'l self, slot: &(AtomicU64, AtomicUsize), wild: bool, build: impl FnOnce() -> Option<&'l Lane>) -> Option<&'l Lane> {
        let mut state = slot.1.load(Acquire);
        while state < Self::COUNTS {
            if let Err(now) = slot.1.compare_exchange_weak(state, state + 1, AcqRel, Acquire) {
                state = now;
                continue;
            }
            let count = state + 1;
            if !count.is_power_of_two() || count.trailing_zeros() < self.first[usize::from(wild)] + self.memory.later.load(Relaxed) {
                return None;
            }
            let made = build()?;
            slot.1.store(&raw const *made as usize, Release);
            return Some(made);
        }
        // SAFETY: a number above this one is the address of a lane in a chunk
        // that `self` owns, stored once the lane was complete.
        (state > Self::COUNTS).then(|| unsafe { &*(state as *const Lane) })
    }
}

/// What a scan needs of the processor.
trait Chip {
    /// Which of eight sets lie within `set`, and which are `set`.
    unsafe fn compare(needs: &[u32; 8], set: u32) -> (u32, u32);
    /// The bits of `need`, moved together at the places of `set`'s bits.
    unsafe fn squeeze(need: u32, set: u32) -> u32;
}

struct Plain;
impl Chip for Plain {
    #[inline(always)]
    unsafe fn compare(needs: &[u32; 8], set: u32) -> (u32, u32) {
        let (mut within, mut same) = (0, 0);
        for (i, &need) in needs.iter().enumerate() {
            within |= u32::from(need & !set == 0) << i;
            same |= u32::from(need == set) << i;
        }
        (within, same)
    }
    #[inline(always)]
    unsafe fn squeeze(need: u32, mut set: u32) -> u32 {
        let (mut out, mut bit) = (0, 1);
        while set != 0 {
            let low = set & set.wrapping_neg();
            out |= if need & low != 0 { bit } else { 0 };
            bit <<= 1;
            set ^= low;
        }
        out
    }
}

#[cfg(target_arch = "x86_64")]
struct Avx2;
#[cfg(target_arch = "x86_64")]
impl Chip for Avx2 {
    #[inline(always)]
    unsafe fn compare(needs: &[u32; 8], set: u32) -> (u32, u32) {
        use std::arch::x86_64::*;
        // SAFETY: the caller checked for AVX2; the load is of eight numbers.
        unsafe {
            let needs = _mm256_loadu_si256(needs.as_ptr().cast());
            let set = _mm256_set1_epi32(set as i32);
            let within = _mm256_cmpeq_epi32(_mm256_andnot_si256(set, needs), _mm256_setzero_si256());
            let same = _mm256_cmpeq_epi32(needs, set);
            (_mm256_movemask_ps(_mm256_castsi256_ps(within)) as u32, _mm256_movemask_ps(_mm256_castsi256_ps(same)) as u32)
        }
    }
    #[inline(always)]
    unsafe fn squeeze(need: u32, set: u32) -> u32 {
        // SAFETY: the caller checked for BMI2.
        unsafe { std::arch::x86_64::_pext_u32(need, set) }
    }
}

/// The question a scan answers for one rack.
#[derive(Clone, Copy)]
pub(super) enum Ask<'c> {
    /// With an empty bag: the rack's points and the other rack's.
    Empty { held: i32, theirs: i32 },
    /// With tiles in the bag: the worth of what stays by the rack's bits
    /// moved together, all of those bits, the worth of a play for how many
    /// tiles it takes, and the most any play adds to its gain.
    Leaves { kept: &'c [f32; 128], full: u8, placed: &'c [f32; 8], most: f32 },
}

/// A lane's list, with the squares that its plays may not cover.
pub(super) type Listed<'l> = Option<(List<'l>, u32)>;

/// Improves `best` with the plays of every lane that has a list.
pub(super) fn scan(lanes: &[Listed<'_>; 30], part: usize, set: u32, ask: Ask<'_>, best: &mut Best) {
    #[cfg(target_arch = "x86_64")]
    {
        #[target_feature(enable = "avx2,bmi1,bmi2,popcnt")]
        unsafe fn wide(lanes: &[Listed<'_>; 30], part: usize, set: u32, ask: Ask<'_>, best: &mut Best) {
            // SAFETY: the features of `Avx2` are those of this function.
            unsafe { scan_on::<Avx2>(lanes, part, set, ask, best) }
        }
        if fast() {
            #[cfg(debug_assertions)]
            let before = *best;
            // SAFETY: just detected.
            unsafe { wide(lanes, part, set, ask, best) };
            #[cfg(debug_assertions)]
            {
                let mut plain = before;
                // SAFETY: `Plain` needs nothing.
                unsafe { scan_on::<Plain>(lanes, part, set, ask, &mut plain) };
                assert_eq!(plain, *best);
            }
            return;
        }
    }
    // SAFETY: `Plain` needs nothing.
    unsafe { scan_on::<Plain>(lanes, part, set, ask, best) }
}

/// SAFETY: the processor has what `C` uses.
#[inline(always)]
unsafe fn scan_on<C: Chip>(lanes: &[Listed<'_>; 30], part: usize, set: u32, ask: Ask<'_>, best: &mut Best) {
    // The lane with the highest gain comes next: that raises the bar soonest,
    // and the first lane below it ends the scan.
    let mut keys = [i32::MIN; 32];
    for (lane, (key, list)) in keys.iter_mut().zip(lanes).enumerate() {
        *key = list.map_or(i32::MIN, |(list, _)| 32 * i32::from(list.tops[part]) + lane as i32);
    }
    let mut next = || {
        let key = keys.iter().fold(i32::MIN, |most, &key| most.max(key));
        let lane = (key & 31) as usize;
        keys[lane] = i32::MIN;
        lanes.get(lane).copied().flatten().filter(|_| key != i32::MIN).map(|(list, clear)| (key >> 5, list.lane.plays(part), clear))
    };
    match ask {
        Ask::Empty { held, theirs } => {
            // In gains: a play that stays is worth gain - 2 held - 10, one
            // that goes out 10 + 2 theirs more.
            let bonus = 10 + 2 * theirs;
            let mut floor = best.equity as i32 + 2 * held + 10;
            while let Some((top, lane, clear)) = next() {
                if top + bonus < floor {
                    return;
                }
                let mut stays = true;
                for ((block, needs), gains) in lane.needs.iter().enumerate().zip(lane.gains) {
                    let top = i32::from(gains[0]);
                    if top + bonus < floor {
                        break;
                    }
                    stays &= top >= floor;
                    // SAFETY: the caller's.
                    let (within, same) = unsafe { C::compare(needs, set) };
                    let mut hits = if stays { within } else { same };
                    while hits != 0 {
                        let i = hits.trailing_zeros() as usize;
                        hits &= hits - 1;
                        let gain = i32::from(gains[i]) + if needs[i] == set { bonus } else { 0 };
                        if gain >= floor && lane.plays[block][i].squares() & clear == 0 {
                            let score = lane.scores[block][i];
                            let action = lane.plays[block][i].action();
                            if gain > floor || action < best.action {
                                floor = gain;
                                *best = Best { action, score: score.into(), equity: (gain - 2 * held - 10) as f32 };
                            }
                        }
                    }
                }
            }
        }
        Ask::Leaves { kept, full, placed, most } => {
            while let Some((top, lane, clear)) = next() {
                if top as f32 + most < best.equity {
                    return;
                }
                for ((block, needs), gains) in lane.needs.iter().enumerate().zip(lane.gains) {
                    if f32::from(gains[0]) + most < best.equity {
                        break;
                    }
                    // SAFETY: the caller's.
                    let mut hits = unsafe { C::compare(needs, set) }.0;
                    while hits != 0 {
                        let i = hits.trailing_zeros() as usize;
                        hits &= hits - 1;
                        let score = lane.scores[block][i];
                        // SAFETY: the caller's.
                        let stays = full ^ unsafe { C::squeeze(needs[i], set) } as u8;
                        let equity = f32::from(score) + placed[needs[i].count_ones() as usize & 7] + kept[usize::from(stays & 127)];
                        if equity >= best.equity && lane.plays[block][i].squares() & clear == 0 {
                            let action = lane.plays[block][i].action();
                            if equity > best.equity || action < best.action {
                                *best = Best { action, score: score.into(), equity };
                            }
                        }
                    }
                }
            }
        }
    }
}
