//! Every move of a searched position: rows by lane, taken from the mover's
//! last position where the lane has not changed since, else from the shelf,
//! else walked. Moves then come out best first, one at a time: most
//! positions are done after one or two.
use super::board::{Plate, Witness};
use super::rows::Rows;
use super::shelf::{Hold, List, Shelf};
use super::tiles::{BLANKS, Move, Play, Pool, Position, Row, Tiles};
use super::{Clock, walk::walk};
use crate::movegen::Kwg;

/// How many tiles beyond the rack a lane is walked for when a list for some
/// other rack exists: one longer walk then serves both and those between.
const SPARE: u32 = 2;

/// How many known moves are looked at again before generating.
const KNOWN_TRIES: usize = 4;

/// Whether this processor has the instructions the quick paths use (and
/// `CRAB_PORTABLE=1` does not turn them off).
#[inline(always)]
pub(in crate::player) fn fast() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        crate::movegen::words::wide()
    }
    #[cfg(not(target_arch = "x86_64"))]
    false
}

/// Runs a function's body compiled for the quick instructions where the
/// processor has them, and the same body without them elsewhere.
macro_rules! quickly {
    ($(#[$m:meta])* fn $name:ident($($arg:ident: $ty:ty),* $(,)?) $(-> $ret:ty)? = $body:ident) => {
        $(#[$m])*
        #[allow(clippy::too_many_arguments)]
        fn $name($($arg: $ty),*) $(-> $ret)? {
            #[cfg(target_arch = "x86_64")]
            if fast() {
                #[target_feature(enable = "avx2,popcnt,bmi1,bmi2")]
                #[allow(clippy::too_many_arguments)]
                fn quick($($arg: $ty),*) $(-> $ret)? {
                    $body::<true>($($arg),*)
                }
                // SAFETY: `fast` saw these features on this processor.
                return unsafe { quick($($arg),*) };
            }
            $body::<false>($($arg),*)
        }
    };
}

pub(super) enum Generated {
    /// To be had from `begin` and `next`.
    Moves,
    /// One that already reaches beta.
    Cutoff(Move),
}

/// The moves of one position on the line being searched.
#[derive(Default)]
struct Ply {
    rack: Tiles,
    opponent: i32,
    /// What the mover's tiles can do, by lane: lane i from `first[i]` to
    /// `first[i + 1]`, for lanes with these names.
    rows: Rows,
    first: [u32; 31],
    names: [[u64; 2]; 30],
    /// The rows are complete.
    whole: bool,
    /// Placements on the board then.
    played: usize,
    /// One word for each row and the pass after them: how good it looks
    /// above, how early it was found below, so the largest is next. 0 when
    /// gone. A multiple of eight long, zeros at the end.
    keys: Vec<u32>,
    /// The best way to go out. The others are not moves worth a look.
    out: Option<usize>,
    /// How many `next` has given, and whether the rest is sorted.
    given: usize,
    sorted: Option<usize>,
}

/// The order of a move is its score less what stays on the rack, or for an
/// out what it settles for. `SHIFT` bits below it hold the rank among equals:
/// the pass, then the rows as found, then the out.
const SHIFT: u32 = 20;
const LOW: u32 = (1 << SHIFT) - 1;
/// After this many moves a sort is cheaper than another search.
const SORT_AFTER: usize = 10;

#[inline(always)]
fn key(order: i32, low: u32) -> u32 {
    ((order + 1).clamp(1, 4095) as u32) << SHIFT | low
}

impl Ply {
    #[inline(always)]
    fn mine(&self) -> i32 {
        i32::from(self.rack.points)
    }

    #[inline(always)]
    fn make(&self, pool: &Pool, i: usize) -> Move {
        if i == self.rows.len() {
            return Move { play: Play::PASS, score: 0, swing: self.opponent - self.mine(), leave: self.rack };
        }
        let (need, score) = (self.rows.need()[i], i32::from(self.rows.score()[i]));
        let leave = pool.without(self.rack, need);
        let swing = if leave.is_empty() { score + 2 * self.opponent } else { i32::from(self.rows.gain()[i]) - self.mine() + self.opponent };
        Move { play: self.rows.play()[i], score, swing, leave }
    }

    /// The row, or the pass at `rows.len()`, behind a key.
    #[inline(always)]
    fn index(&self, key: u32) -> usize {
        match key & LOW {
            0 => self.out.expect("an out has the key of one"),
            LOW => self.rows.len(),
            low => (LOW - 1 - low) as usize,
        }
    }
}

/// One solver's move generation.
pub(super) struct Lists {
    shelf: &'static Shelf,
    hold: Option<Hold>,
    /// Sets this pool's and lexicon's lanes apart from others on the shelf.
    salt: [u64; 2],
    /// By depth on the line; the first is for callers above the search.
    plies: Vec<Ply>,
    /// Generations cut short, whole generations, their rows, lane walks,
    /// lanes from the shelf, lanes from the mover's last position.
    pub(super) stats: [u64; 6],
    fresh: Rows,
}

impl Lists {
    pub(super) fn new(kwg: &Kwg, pool: &Pool) -> Self {
        let shelf = Shelf::shared();
        let lexicon = kwg.sha256();
        let word = |i: usize| u64::from_le_bytes(lexicon[i..i + 8].try_into().unwrap());
        Self {
            shelf,
            hold: shelf.claim(),
            salt: [pool.salt[0] ^ word(0), pool.salt[1] ^ word(8)],
            plies: Vec::new(),
            stats: [0; 6],
            fresh: Rows::default(),
        }
    }

    /// Readies the mover's moves at `ply`, or gives one that already reaches
    /// `beta`. `leaf` values every move by its score and the racks.
    /// `timed: false` generates regardless of the deadline (root fallback).
    /// Ply 0 is the caller's own; from 3 on, ply - 2 must hold the mover's
    /// last position on this line.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn moves_for(
        &mut self,
        pool: &Pool,
        board: &mut Plate,
        state: &Position,
        ply: usize,
        beta: i32,
        leaf: bool,
        clock: &mut Clock,
        timed: bool,
    ) -> Option<Generated> {
        let (rack, theirs) = (state.racks[state.turn], state.racks[1 - state.turn]);
        let opponent = i32::from(theirs.points);
        let pass = Move { play: Play::PASS, score: 0, swing: opponent - i32::from(rack.points), leave: rack };
        let reach = beta.saturating_sub(state.spread);
        if (leaf || state.scoreless == 5) && pass.swing >= reach {
            self.stats[0] += 1;
            return Some(Generated::Cutoff(pass));
        }
        if timed && clock.expired() {
            return None;
        }
        if self.plies.len() <= ply {
            self.plies.resize_with(ply + 1, Ply::default);
        }
        // A move the mover already had at the last turn, if it still stands
        // and reaches beta, needs no new cells.
        if ply >= 3 && self.plies[ply - 2].whole {
            let old = &self.plies[ply - 2];
            let since = board.played() - old.played;
            let mine = i32::from(rack.points);
            let mut from = 0;
            for _ in 0..KNOWN_TRIES {
                let least = [reach.saturating_sub(2 * opponent), if leaf { reach.saturating_sub(opponent - mine) } else { i32::MAX }];
                let Some(i) = known(&old.rows, from, rack.bits, least) else { break };
                let (need, play) = (old.rows.need()[i], old.rows.play()[i]);
                if board.stands(play, since) {
                    let (score, gain) = (i32::from(old.rows.score()[i]), i32::from(old.rows.gain()[i]));
                    let swing = if need == rack.bits { score + 2 * opponent } else { gain - mine + opponent };
                    self.stats[0] += 1;
                    return Some(Generated::Cutoff(Move { play, score, swing, leave: pool.without(rack, need) }));
                }
                from = i + 1;
            }
        }
        board.settle();
        let here = &mut self.plies[ply];
        here.played = board.played();
        (here.rack, here.opponent, here.whole, here.out, here.given, here.sorted) = (rack, opponent, false, None, 0, None);
        let cut = if rack.count() == 1 {
            self.last_tile(pool, board, ply)
        } else {
            let walks = self.stats[3];
            let cut = gather(self, pool, board, ply, reach, leaf, state.scoreless == 5);
            // Many cold lanes take long enough to look at the clock again.
            if self.stats[3] - walks > 4 {
                clock.check_next();
            }
            cut
        };
        let here = &self.plies[ply];
        let cut = cut.or(here.out.filter(|&i| i32::from(here.rows.score()[i]) + 2 * opponent >= reach));
        if let Some(i) = cut {
            self.stats[0] += 1;
            return Some(Generated::Cutoff(here.make(pool, i)));
        }
        self.stats[1] += 1;
        self.stats[2] += here.rows.len() as u64;
        Some(Generated::Moves)
    }

    /// One tile left: every placement goes out, and only the best settled
    /// spread can improve on passing.
    fn last_tile(&mut self, pool: &Pool, board: &Plate, ply: usize) -> Option<usize> {
        let here = &mut self.plies[ply];
        here.rows.truncate(0);
        here.keys.clear();
        here.keys.resize(8, 0);
        if let Some((slot, score)) = board.best_single(pool.tile(here.rack.bits)) {
            here.rows.push(here.rack.bits, score, here.rack.points, Play::of(&[slot, 0, 0, 0, 0, 0, 0]));
            here.out = Some(0);
            here.keys[0] = key(score + 2 * here.opponent + here.mine(), 0);
        }
        here.keys[here.rows.len()] = key(here.mine(), LOW);
        None
    }

    /// Appends to the ply's rows what `rack` can play on a lane, in walk order.
    #[inline(always)]
    fn lane<const FAST: bool>(&mut self, pool: &Pool, board: &Plate, ply: usize, lane: usize, name: [u64; 2], rack: u32) {
        if let Err(lists) = self.shelved::<FAST>(ply, name, rack) {
            self.miss(pool, board, ply, lane, name, rack, lists);
        }
    }

    /// The same if the shelf has the lane for these tiles, else the lists it
    /// has.
    #[inline(always)]
    fn shelved<const FAST: bool>(&mut self, ply: usize, name: [u64; 2], rack: u32) -> Result<(), [Option<List>; 2]> {
        let lists = self.shelf.lists(name);
        let known = lists.iter().flatten().filter(|l| rack & !l.tiles == 0).min_by_key(|l| l.len);
        // SAFETY: `FAST` comes from `quickly`.
        if let Some(&list) = known
            && unsafe { self.shelf.take::<FAST>(list, rack, &mut self.plies[ply].rows) }
        {
            self.stats[4] += 1;
            return Ok(());
        }
        Err(lists)
    }

    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    fn miss(&mut self, pool: &Pool, board: &Plate, ply: usize, lane: usize, name: [u64; 2], rack: u32, lists: [Option<List>; 2]) {
        self.stats[3] += 1;
        let wide = lists
            .iter()
            .flatten()
            .map(|l| l.tiles | rack)
            .filter(|w| w.count_ones() <= rack.count_ones() + SPARE && (w ^ rack) & BLANKS == 0)
            .min_by_key(|w| w.count_ones())
            .unwrap_or(rack);
        self.fresh.truncate(0);
        walk(board.kwg.fan(), pool, board.cells(lane / 15), lane, wide, &mut self.fresh);
        if let Some(hold) = &mut self.hold {
            hold.keep(name, wide, &self.fresh);
        }
        // SAFETY: the rows are ours and still.
        unsafe { self.plies[ply].rows.take::<false>(self.fresh.columns(0), self.fresh.len(), rack) };
    }

    /// Starts giving out the moves at `ply`: `preferred` first if it is one
    /// of them, else, of those that score `least`, the one that places the
    /// most tiles.
    pub(super) fn begin(&mut self, pool: &Pool, ply: usize, preferred: Option<Row>, least: Option<i32>) -> Option<Move> {
        let here = &mut self.plies[ply];
        let pass = here.rows.len();
        // An out places every tile. Of two plays with as many, the higher key
        // swings more or came first.
        let most = |here: &Ply, least: i32| {
            here.out.filter(|_| least == 0).unwrap_or_else(|| most_tiles(here.rows.need(), here.rows.score(), &here.keys, least))
        };
        let known = preferred.and_then(|(play, score)| {
            if play.is_pass() {
                return Some(pass);
            }
            let i = here.rows.play().iter().position(|&p| p == play)?;
            (i32::from(here.rows.score()[i]) == score).then_some(i)
        });
        let first = known.filter(|&i| here.keys[i] != 0).or_else(|| match least? {
            ..=0 => Some(most(here, 0)),
            least => Some(most(here, least)).filter(|&i| i < pass),
        })?;
        here.keys[first] = 0;
        Some(here.make(pool, first))
    }

    /// The best move not given yet.
    #[inline(always)]
    pub(super) fn next(&mut self, pool: &Pool, ply: usize) -> Option<Move> {
        let here = &mut self.plies[ply];
        let best = if let Some(at) = here.sorted {
            here.sorted = Some(at + 1);
            here.keys.get(at).copied().unwrap_or(0)
        } else if here.given == SORT_AFTER {
            here.keys.retain(|&k| k != 0);
            here.keys.sort_unstable_by(|a, b| b.cmp(a));
            here.sorted = Some(1);
            here.keys.first().copied().unwrap_or(0)
        } else {
            here.given += 1;
            let best = largest(&here.keys);
            if best != 0 {
                let i = here.index(best);
                here.keys[i] = 0;
            }
            best
        };
        (best != 0).then(|| here.make(pool, here.index(best)))
    }

    /// Takes away the moves not given yet that `out` answers well enough: they
    /// leave it standing, and what they end with then is no more than `alpha`.
    /// Gives the best of them by score less twice what it keeps, and that.
    pub(super) fn refute(&mut self, ply: usize, out: &Witness, alpha: i32, spread: i32) -> Option<(i32, Row)> {
        let here = &mut self.plies[ply];
        if here.sorted.is_some() {
            return None;
        }
        let most = alpha.saturating_sub(spread).saturating_add(out.score);
        let mine = here.mine();
        let (scores, gains, plays) = (here.rows.score(), here.rows.gain(), here.rows.play());
        let mut best: Option<(i32, usize)> = None;
        for (i, k) in here.keys[..plays.len()].iter_mut().enumerate() {
            // A gain is the score and what is played.
            let net = 2 * i32::from(gains[i]) - i32::from(scores[i]) - 2 * mine;
            if *k != 0 && net <= most && here.out != Some(i) && out.survives(plays[i]) {
                *k = 0;
                if best.is_none_or(|(b, _)| net > b) {
                    best = Some((net, i));
                }
            }
        }
        best.map(|(net, i)| (net, (plays[i], i32::from(scores[i]))))
    }

    /// Of the moves not given yet, when each settles for its swing: how many
    /// there are, whether one of them does not end the game, and the first
    /// with the best swing.
    pub(super) fn settled(&self, pool: &Pool, ply: usize, last_pass: bool) -> (u64, bool, Option<Move>) {
        let here = &self.plies[ply];
        // The pass, the best of the rows that keep a tile, the out.
        let mut top = [here.keys[here.rows.len()], 0, 0];
        let mut count = u64::from(top[0] != 0);
        let mut open = top[0] != 0 && !last_pass;
        for (i, &k) in here.keys[..here.rows.len()].iter().enumerate().filter(|(_, k)| **k != 0) {
            count += 1;
            if here.out == Some(i) {
                top[2] = k;
            } else {
                top[1] = top[1].max(k);
                open |= !last_pass || here.rows.score()[i] != 0;
            }
        }
        top.sort_unstable_by(|a, b| b.cmp(a));
        let mut best: Option<Move> = None;
        for m in top.into_iter().filter(|&k| k != 0).map(|k| here.make(pool, here.index(k))) {
            if best.is_none_or(|b| m.swing > b.swing) {
                best = Some(m);
            }
        }
        (count, open, best)
    }

    /// The position at `ply` was passed over: nothing there is of this line.
    pub(super) fn skip(&mut self, ply: usize) {
        if let Some(here) = self.plies.get_mut(ply) {
            here.whole = false;
        }
    }

    /// Everything the mover can play at `ply`, once made.
    pub(super) fn rows(&self, ply: usize) -> &Rows {
        &self.plies[ply].rows
    }

    /// Puts at `ply` what the shelf knows of what the tiles in `rack` can
    /// play on some lanes of a settled board. Gives the other lanes. `ply` is
    /// nobody's position then.
    pub(super) fn known_lanes(&mut self, board: &Plate, ply: usize, lanes: u32, rack: u32) -> u32 {
        if self.plies.len() <= ply {
            self.plies.resize_with(ply + 1, Ply::default);
        }
        self.plies[ply].whole = false;
        self.plies[ply].rows.truncate(0);
        some_lanes(self, board, ply, lanes, rack)
    }

    /// Adds the plays on one of the other lanes.
    pub(super) fn walk_lane(&mut self, pool: &Pool, board: &Plate, ply: usize, lane: usize, rack: u32) {
        let name = self.name(board, lane);
        self.miss(pool, board, ply, lane, name, rack, self.shelf.lists(name));
    }

    #[inline(always)]
    fn name(&self, board: &Plate, lane: usize) -> [u64; 2] {
        [board.lanes()[lane][0] ^ self.salt[0], board.lanes()[lane][1] ^ self.salt[1]]
    }

    /// How many moves of `ply` were not given yet.
    pub(super) fn count(&self, ply: usize) -> usize {
        let here = &self.plies[ply];
        here.keys.iter().skip(here.sorted.unwrap_or(0)).filter(|&&k| k != 0).count()
    }
}

quickly! {
    /// The first row from `from` on that needs all of `rack` and scores at
    /// least `least[0]`, or that `rack` can play for a gain of `least[1]`.
    fn known(rows: &Rows, from: usize, rack: u32, least: [i32; 2]) -> Option<usize> = known_body
}

#[inline(always)]
fn known_body<const FAST: bool>(rows: &Rows, from: usize, rack: u32, least: [i32; 2]) -> Option<usize> {
    let (need, score, gain) = (rows.need(), rows.score(), rows.gain());
    if least[1] == i32::MAX {
        return (from..need.len()).find(|&i| need[i] == rack && i32::from(score[i]) >= least[0]);
    }
    (from..need.len()).find(|&i| {
        need[i] & !rack == 0 && if need[i] == rack { i32::from(score[i]) >= least[0] } else { i32::from(gain[i]) >= least[1] }
    })
}

quickly! {
    /// Of the rows left that score `least`, the one that places the most
    /// tiles, the best of them by key; the pass, after the rows, when there
    /// is none.
    fn most_tiles(need: &[u32], score: &[i16], keys: &[u32], least: i32) -> usize = most_tiles_body
}

#[inline(always)]
fn most_tiles_body<const FAST: bool>(need: &[u32], score: &[i16], keys: &[u32], least: i32) -> usize {
    let mut best = (0, need.len());
    for (i, ((&need, &key), &score)) in need.iter().zip(keys).zip(score).enumerate() {
        let rank = if key == 0 || i32::from(score) < least { 0 } else { u64::from(need.count_ones()) << 32 | u64::from(key) };
        if rank > best.0 {
            best = (rank, i);
        }
    }
    best.1
}

quickly! {
    fn some_lanes(lists: &mut Lists, board: &Plate, ply: usize, lanes: u32, rack: u32) -> u32 = some_lanes_body
}

#[inline(always)]
fn some_lanes_body<const FAST: bool>(lists: &mut Lists, board: &Plate, ply: usize, lanes: u32, rack: u32) -> u32 {
    let mut left = lanes;
    while left != 0 {
        lists.shelf.prefetch(lists.name(board, left.trailing_zeros() as usize));
        left &= left - 1;
    }
    let (mut left, mut missing) = (lanes, 0);
    while left != 0 {
        let lane = left.trailing_zeros() as usize;
        let name = lists.name(board, lane);
        missing |= u32::from(lists.shelved::<FAST>(ply, name, rack).is_err()) << lane;
        left &= left - 1;
    }
    missing
}

quickly! {
    fn largest(keys: &[u32]) -> u32 = largest_body
}

#[inline(always)]
fn largest_body<const FAST: bool>(keys: &[u32]) -> u32 {
    debug_assert!(keys.len().is_multiple_of(8));
    let mut best = [0u32; 8];
    for chunk in keys.chunks_exact(8) {
        for (b, &k) in best.iter_mut().zip(chunk) {
            *b = (*b).max(k);
        }
    }
    best.into_iter().fold(0, u32::max)
}

quickly! {
    /// Fills a ply with the mover's rows and their keys. Stops at the first
    /// one worth `reach` that ends the game, or any one when `leaf`.
    fn gather(lists: &mut Lists, pool: &Pool, board: &Plate, ply: usize, reach: i32, leaf: bool, last_pass: bool) -> Option<usize> = gather_body
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn gather_body<const FAST: bool>(
    lists: &mut Lists,
    pool: &Pool,
    board: &Plate,
    ply: usize,
    reach: i32,
    leaf: bool,
    last_pass: bool,
) -> Option<usize> {
    let salt = lists.salt;
    let names: [[u64; 2]; 30] = {
        let lanes = board.lanes();
        std::array::from_fn(|lane| [lanes[lane][0] ^ salt[0], lanes[lane][1] ^ salt[1]])
    };
    // Lanes as they were when the mover last had the move.
    let (before, here) = lists.plies.split_at_mut(ply);
    let here = &mut here[0];
    let rack = here.rack.bits;
    let mut same = 0u32;
    if ply >= 3 && before[ply - 2].whole && rack & !before[ply - 2].rack.bits == 0 {
        let old = &before[ply - 2].names;
        for lane in 0..30 {
            same |= u32::from((names[lane][0] ^ old[lane][0]) | (names[lane][1] ^ old[lane][1]) == 0) << lane;
        }
    }
    for (lane, &name) in names.iter().enumerate() {
        if same >> lane & 1 == 0 {
            lists.shelf.prefetch(name);
        }
    }
    here.names = names;
    here.rows.truncate(0);
    let opponent = here.opponent;
    let mine = here.mine();
    let mut out: Option<usize> = None;
    for (lane, &name) in names.iter().enumerate() {
        let from = lists.plies[ply].rows.len();
        lists.plies[ply].first[lane] = from as u32;
        if same >> lane & 1 != 0 {
            let (before, here) = lists.plies.split_at_mut(ply);
            let old = &before[ply - 2];
            let (a, b) = (old.first[lane] as usize, old.first[lane + 1] as usize);
            if a != b {
                // SAFETY: the columns go on for eight rows past the last, and
                // `FAST` comes from `quickly`.
                unsafe { here[0].rows.take::<FAST>(old.rows.columns(a), b - a, rack) };
            }
            lists.stats[5] += 1;
        } else {
            lists.lane::<FAST>(pool, board, ply, lane, name, rack);
        }
        #[cfg(debug_assertions)]
        {
            let mut fresh = Rows::default();
            walk(board.kwg.fan(), pool, board.cells(lane / 15), lane, rack, &mut fresh);
            assert_eq!(lists.plies[ply].rows.all()[from..], fresh.all(), "a kept list differs from a fresh walk");
        }
        let rows = &lists.plies[ply].rows;
        let (need, score, gain) = (&rows.need()[from..], &rows.score()[from..], &rows.gain()[from..]);
        for i in 0..need.len() {
            let score = i32::from(score[i]);
            if need[i] == rack {
                if score + 2 * opponent >= reach {
                    return Some(from + i);
                }
                let i = from + i;
                let better = out.is_none_or(|old| {
                    let most = i32::from(rows.score()[old]);
                    score > most || score == most && rows.play()[i].slots() < rows.play()[old].slots()
                });
                if better {
                    out = Some(i);
                }
            } else if (leaf || last_pass && score == 0) && i32::from(gain[i]) - mine + opponent >= reach {
                return Some(from + i);
            }
        }
    }
    let here = &mut lists.plies[ply];
    let n = here.rows.len();
    here.first[30] = n as u32;
    here.whole = true;
    assert!(n < LOW as usize - 2, "more moves than keys");
    here.keys.clear();
    here.keys.resize((n + 1).next_multiple_of(8), 0);
    for (i, (k, (&gain, &need))) in here.keys.iter_mut().zip(here.rows.gain().iter().zip(here.rows.need())).enumerate() {
        *k = if need == rack { 0 } else { key(i32::from(gain), LOW - 1 - i as u32) };
    }
    here.keys[n] = key(mine, LOW);
    if let Some(i) = out {
        here.keys[i] = key(i32::from(here.rows.score()[i]) + 2 * opponent + mine, 0);
        here.out = Some(i);
    }
    None
}
