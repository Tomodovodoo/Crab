//! Best-first search over windows: bound every window, visit the highest
//! bounds first, and stop where no bound reaches the threshold.
use super::{
    Winners, WordMap,
    hands::{self, CAP, ROWS, RackHands, START, bar, eighths},
    lane::{Lane, Lanes, MANY, part, worth},
    vector::{Row, Vector, WIDE},
};
use crate::movegen::{Action, Cell, VALUE};

#[derive(Clone, Copy)]
struct Item {
    bound: i16,
    next: u16,
    lane: u8,
    tiles: u8,
    at: u8,
}

const NONE: u16 = u16::MAX;
const BUCKETS: usize = 256;
/// The bucket of windows bounded by at least zero and less than one point.
const ZERO: i16 = 32;

/// Windows by whole points of their bound. Order within a point is free: the
/// winner does not depend on it.
pub(super) struct Queue {
    head: [u16; BUCKETS],
    used: [u64; BUCKETS / 64],
    items: Vec<Item>,
}

impl Default for Queue {
    fn default() -> Self {
        Self { head: [NONE; BUCKETS], used: [0; BUCKETS / 64], items: Vec::new() }
    }
}

impl Queue {
    #[inline(always)]
    fn clear(&mut self) {
        self.used = [0; BUCKETS / 64];
        self.items.clear();
    }

    #[inline(always)]
    fn push(&mut self, bound: i16, lane: usize, tiles: usize, at: usize) {
        let b = ((bound >> 3) + ZERO).clamp(0, BUCKETS as i16 - 1) as usize;
        let bit = 1u64 << (b & 63);
        let used = &mut self.used[b >> 6];
        let next = if *used & bit == 0 { NONE } else { self.head[b] };
        *used |= bit;
        self.head[b] = self.items.len() as u16;
        self.items.push(Item { bound, next, lane: lane as u8, tiles: tiles as u8, at: at as u8 });
    }
}

/// A word class to look up for one hand in one window.
#[derive(Clone, Copy)]
struct Lookup {
    key: u64,
    /// What the hand can reach here at most, in eighths.
    bound: i16,
    lane: u8,
    tiles: u8,
    at: u8,
    hand: u8,
    /// The letters its blanks stand for.
    wild: [u8; 2],
}

/// Lookups wait for memory, so they run in batches that wait together. The
/// first batch is small: it has to raise the threshold.
const FIRST: usize = 6;
const BATCH: usize = 24;

/// Lookups on their way through a batch.
#[derive(Default)]
pub(super) struct Pending {
    /// The key belongs to a word.
    sure: Vec<Lookup>,
    /// The key may not belong to any word.
    open: Vec<Lookup>,
    found: Vec<(Lookup, u32, u32)>,
}

struct Search<'a, W> {
    map: &'a WordMap,
    rack: &'a RackHands,
    /// Points for placing t tiles, on top of score plus leave.
    placed: &'a [f32; 8],
    best: W,
    /// `best.threshold()` in eighths, rounded down.
    bar: i16,
    pending: &'a mut Pending,
    batch: usize,
}

#[allow(clippy::too_many_arguments)]
#[inline(always)]
pub(super) fn scan<V: Vector, W: Winners>(
    cells: &[[Cell; 225]; 2],
    map: &WordMap,
    rack: &RackHands,
    placed: &[f32; 8],
    lanes: &mut Lanes,
    queue: &mut Queue,
    pending: &mut Pending,
    best: W,
    lane_mask: u32,
    roofs: &[i16; 30],
    only: Option<&[u32; 30]>,
) -> W {
    let mut search = Search { map, rack, placed, bar: bar(best.threshold()), best, pending, batch: FIRST };
    let floor = V::all(search.bar);
    queue.clear();
    let mut left = lane_mask;
    while left != 0 {
        let index = left.trailing_zeros() as usize;
        left &= left - 1;
        let roof = roofs[index];
        if roof < search.bar {
            continue;
        }
        let lane = lanes.select::<V>(cells, index, map);
        if lane.valid == [0; 8] {
            continue;
        }
        // Windows that fill one of the squares asked for.
        let cover = only.map_or([u16::MAX; 8], |only| lane.covering(only[index]));
        // Each cross word that no letter of the rack fits must consume a
        // distinct blank: windows with more than 0, 1 and 2 of them.
        let lacking = V::touching(&lane.masks, rack.letters) ^ 0xffff;
        let ceilings = (lane.crossed != 0).then(|| lane.ceilings(rack.letters));
        let mut short = [0u32; 4];
        macro_rules! size {
            ($($t:literal)*) => {$(
                if $t <= rack.n {
                    let lacks = lacking >> ($t - 1);
                    short[2] |= short[1] & lacks;
                    short[1] |= short[0] & lacks;
                    short[0] |= lacks;
                    let valid = u32::from(lane.valid[$t] & cover[$t]) & !short[rack.blanks.min(3)];
                    if valid != 0 && rack.full[$t] != 0 {
                        let mut points = V::load(&lane.base[$t]);
                        let weights = lane.weights::<$t>();
                        for j in 0..$t {
                            points = points.add(V::widen(&weights[j]).mul(V::all(rack.values[j])));
                        }
                        if let Some([plain, across]) = &ceilings {
                            // The squares' own limits: here the highest tile
                            // may count twice, but only where it can stand.
                            let plain = V::load(part(plain, $t)).sub(V::load(part(plain, 0)));
                            let across = V::load(part(across, $t)).sub(V::load(part(across, 0)));
                            let most = plain.mul(V::load(&lane.mult[$t])).add(across);
                            points = points.min(most.add(V::load(&lane.base[$t])));
                        }
                        let points = points.min(V::all(CAP)).times_eight().adds(V::all(eighths(placed[$t])));
                        let mut windows = points.adds(V::all(rack.kept[$t])).at_least(floor) & valid;
                        if windows != 0 {
                            let mut each: Row = [0; WIDE];
                            points.store(&mut each);
                            while windows != 0 {
                                let k = windows.trailing_zeros() as usize & 15;
                                windows &= windows - 1;
                                // The dictionary knows which hands spell a
                                // word with at most one board letter.
                                let through = usize::from(lane.through[$t][k]);
                                let leave = if through < usize::from(MANY) {
                                    rack.reach[$t][through / WIDE][through % WIDE]
                                } else {
                                    rack.kept_among($t, lane.hands_seen($t, k))
                                };
                                let bound = each[k].saturating_add(leave).min(roof);
                                if bound >= search.bar {
                                    queue.push(bound, index, $t, k);
                                }
                            }
                        }
                    }
                }
            )*};
        }
        size!(1 2 3 4 5 6 7);
    }
    for word in (0..BUCKETS / 64).rev() {
        while queue.used[word] != 0 {
            let bit = 63 - queue.used[word].leading_zeros() as usize;
            queue.used[word] &= !(1 << bit);
            let bucket = 64 * word + bit;
            if bucket + 1 < BUCKETS && (bucket as i16 + 1 - ZERO) * 8 <= search.bar {
                search.flush(lanes);
                return search.best;
            }
            let mut at = queue.head[bucket];
            while at != NONE {
                let item = queue.items[usize::from(at)];
                at = item.next;
                if item.bound < search.bar {
                    continue;
                }
                let lane = lanes.current(usize::from(item.lane));
                let k = usize::from(item.at) & 15;
                match item.tiles {
                    1 => search.visit::<V, 1>(lane, item.lane, k),
                    2 => search.visit::<V, 2>(lane, item.lane, k),
                    3 => search.visit::<V, 3>(lane, item.lane, k),
                    4 => search.visit::<V, 4>(lane, item.lane, k),
                    5 => search.visit::<V, 5>(lane, item.lane, k),
                    6 => search.visit::<V, 6>(lane, item.lane, k),
                    _ => search.visit::<V, 7>(lane, item.lane, k),
                }
                if search.pending.sure.len() + search.pending.open.len() >= search.batch {
                    search.flush(lanes);
                    search.batch = BATCH;
                }
            }
        }
    }
    search.flush(lanes);
    search.best
}

impl<W: Winners> Search<'_, W> {
    /// Collects the hands that can still reach the threshold from this window.
    #[inline(always)]
    fn visit<V: Vector, const T: usize>(&mut self, lane: &mut Lane, index: u8, k: usize) {
        let rack = self.rack;
        let through = lane.through[T][k];
        let fingers = if through == MANY { lane.hands(T, k, self.map) } else { u64::MAX };
        if fingers == 0 {
            return;
        }
        let base = V::all(lane.base[T][k]);
        let mut weights = [base; T];
        for j in 0..T {
            weights[j] = V::all(i16::from(lane.weights::<T>()[j][k]));
        }
        let extra = eighths(self.placed[T]);
        let floor = V::all(self.bar);
        let mut each = [[0i16; WIDE]; 3];
        let mut hits = 0u64;
        for row in 0..ROWS[T] {
            let mut points = base;
            for j in 0..T {
                points = points.add(V::widen(&rack.top[T][j][row]).mul(weights[j]));
            }
            let from = START[T] + WIDE * row;
            let leaves: &Row = rack.leaves[from..from + WIDE].try_into().unwrap();
            let bounds = points.min(V::all(CAP)).times_eight().adds(V::all(extra)).adds(V::load(leaves));
            let mut fit = bounds.at_least(floor);
            if fit != 0 {
                if through < MANY {
                    let allowed = rack.allowed[from..from + WIDE].try_into().unwrap();
                    fit &= V::touching(allowed, 1 << through);
                } else {
                    let finger = rack.finger[from..from + WIDE].try_into().unwrap();
                    fit &= V::members(fingers, finger) | (rack.wild[T] >> (WIDE * row)) as u32 & 0xffff;
                }
                bounds.store(&mut each[row]);
            }
            hits |= u64::from(fit) << (WIDE * row);
        }
        hits &= rack.full[T];
        if hits == 0 {
            return;
        }
        let crossed = u32::from(lane.crossed >> k) & ((1 << T) - 1) != 0;
        let mut own = [0i16; T];
        if crossed {
            for j in 0..T {
                own[j] = lane.weight(T, k, j);
            }
        }
        while hits != 0 {
            let i = hits.trailing_zeros() as usize;
            hits &= hits - 1;
            let m = hands::mask(START[T] + i);
            let blanks = rack.blanks_in(m);
            let mut bound = each[i / WIDE][i % WIDE];
            if crossed {
                // Every square takes the best tile of the hand that may stand
                // there, or else a blank.
                let (mut points, mut short) = (lane.base[T][k], 0);
                for j in 0..T {
                    let fit = lane.masks[(k + j) & 15] & rack.natural[m];
                    points += own[j] * worth(fit);
                    short += u8::from(fit == 0);
                }
                let most = (points.min(CAP) << 3).saturating_add(extra).saturating_add(rack.leaves[START[T] + i]);
                bound = bound.min(most);
                if short > blanks || bound < self.bar {
                    continue;
                }
            }
            let key = lane.key(T, k).wrapping_add(rack.key[m]);
            let lookup =
                Lookup { key, bound, lane: index, tiles: T as u8, at: k as u8, hand: m as u8, wild: [0; 2] };
            if blanks == 0 {
                self.push(lookup, through);
            } else {
                self.spread(lookup, through, blanks);
            }
        }
    }

    #[inline(always)]
    fn push(&mut self, lookup: Lookup, through: u8) {
        if through < MANY {
            self.map.fetch_slot(lookup.key);
            self.pending.sure.push(lookup);
        } else {
            self.map.fetch_bit(lookup.key);
            self.pending.open.push(lookup);
        }
    }

    /// One lookup for each choice of letters for the blanks.
    #[inline(never)]
    fn spread(&mut self, lookup: Lookup, through: u8, blanks: u8) {
        const ALL: u32 = 0x7fffffe;
        let (map, rack) = (self.map, self.rack);
        let m = usize::from(lookup.hand);
        let single = [through];
        let extra = &single[..usize::from(through != 0)];
        // English racks hold two blanks at most.
        if blanks == 1 {
            let mut letters = ALL & match through {
                0 => rack.wildcards(map, m),
                MANY => map.completions(lookup.key),
                _ => rack.completions(map, m, extra),
            };
            while letters != 0 {
                let a = letters.trailing_zeros() as u8;
                letters &= letters - 1;
                let key = lookup.key.wrapping_add(map.code(a));
                self.push(Lookup { key, wild: [a, 0], ..lookup }, through);
            }
        } else if blanks == 2 {
            let mut firsts = ALL & if through == 0 { rack.wildcards(map, m) } else { ALL };
            while firsts != 0 {
                let a = firsts.trailing_zeros() as u8;
                firsts &= firsts - 1;
                let key = lookup.key.wrapping_add(map.code(a));
                let seconds = match through {
                    0 => rack.completions(map, m, &[a]),
                    MANY => map.completions(key),
                    _ => rack.completions(map, m, &[through, a]),
                };
                // Unordered pairs: the second letter is not below the first.
                let mut letters = ALL & seconds >> a << a;
                while letters != 0 {
                    let b = letters.trailing_zeros() as u8;
                    letters &= letters - 1;
                    let key = key.wrapping_add(map.code(b));
                    self.push(Lookup { key, wild: [a, b], ..lookup }, through);
                }
            }
        }
    }

    /// Runs the pending lookups, one memory access of all of them at a time.
    #[inline(never)]
    fn flush(&mut self, lanes: &mut Lanes) {
        let map = self.map;
        let Pending { sure, open, found } = &mut *self.pending;
        for lookup in open.drain(..) {
            if lookup.bound >= self.bar && map.may_hold(lookup.key) {
                map.fetch_slot(lookup.key);
                sure.push(lookup);
            }
        }
        for lookup in sure.drain(..) {
            if lookup.bound >= self.bar
                && let Some((start, count)) = map.find(lookup.key)
            {
                map.fetch_words(start);
                found.push((lookup, start, count));
            }
        }
        let mut found = std::mem::take(&mut self.pending.found);
        for &(lookup, start, count) in &found {
            if lookup.bound < self.bar {
                continue;
            }
            let lane = lanes.current(usize::from(lookup.lane));
            let (t, k) = (usize::from(lookup.tiles) & 7, usize::from(lookup.at) & 15);
            let (from, to) = lane.span(t, k);
            for word in map.words_at(start, count, to - from).chunks_exact(to - from) {
                if lane.admits(from, word) {
                    self.score(lane, t, k, usize::from(lookup.hand) & 127, from, word, lookup.wild);
                }
            }
        }
        found.clear();
        self.pending.found = found;
    }

    /// Scores a word that fits the board, with its blanks standing for the
    /// letters in `wild`.
    #[allow(clippy::too_many_arguments)]
    #[inline(never)]
    fn score(&mut self, lane: &Lane, t: usize, k: usize, m: usize, from: usize, word: &[u8], wild: [u8; 2]) {
        const ELSE: u32 = 1 << 24;
        let rack = self.rack;
        let mut codes = &rack.codes;
        let mut marked;
        let mut want = rack.code[m];
        if wild[0] != 0 {
            // Give letters that only a blank can supply counts of their own.
            marked = rack.codes;
            for (letter, own) in wild.into_iter().zip([1 << 21, 1 << 27]) {
                if letter != 0 {
                    let code = &mut marked[usize::from(letter & 31)];
                    if *code == ELSE {
                        *code = own;
                    }
                    want += *code;
                }
            }
            codes = &marked;
        }
        let mut placed = [(0u8, 0i32); 7];
        let mut slots = [0u16; 7];
        let (mut have, mut mult) = (0, 1);
        for (j, (slot, tile)) in slots.iter_mut().zip(&mut placed).enumerate().take(t) {
            let (i, q, lm, wm, cross) = lane.target(k + j);
            let letter = word[i - from];
            have += codes[usize::from(letter & 31)];
            mult *= wm;
            *slot = (q as u16 + 1) << 6 | u16::from(letter - 1);
            *tile = (letter, lm << 8 | cross);
        }
        // A key is a sum of random numbers, one per letter. Only this count
        // proves that the hand holds the letters.
        if have != want {
            return;
        }
        let mut score = i32::from(lane.base[t][k]);
        for tile in &mut placed[..t] {
            let (lm, cross) = (tile.1 >> 8, tile.1 & 255);
            tile.1 = VALUE[usize::from(tile.0)] * lm * (mult + cross);
            score += tile.1;
        }
        let (extra, leave) = (self.placed[t], rack.leave(m));
        let mut offer = |blanks: [usize; 2], n: usize| {
            let (mut slots, mut score) = (slots, score);
            for &j in &blanks[..n] {
                slots[j] |= 32;
                score -= placed[j].1;
            }
            self.best.offer(Action::Place(slots), score, score as f32 + extra + leave);
        };
        let holds = |letter: u8| {
            let placed = &placed;
            (0..t).filter(move |&j| placed[j].0 == letter)
        };
        match wild {
            [0, _] => offer([0; 2], 0),
            [a, 0] => holds(a).for_each(|i| offer([i, 0], 1)),
            [a, b] => {
                for i in holds(a) {
                    for j in holds(b).filter(|&j| a != b || j > i) {
                        offer([i, j], 2);
                    }
                }
            }
        }
        self.bar = bar(self.best.threshold());
    }
}
