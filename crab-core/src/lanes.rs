//! Dirty-lane reuse of lane outputs across sibling candidate boards of one root.
//!
//! A lane is one of the 30 oriented lanes `walk_lane` traverses: rows 0..15, then columns.
//! A lane walk reads only the scalar [`Cell`]s along its lane, from `cells[0]` for rows
//! and `cells[1]` for columns, plus the fixed premium layout. A cell carries the tile byte
//! (bit 7 marks a physical blank), the anchor flag that decides which anchor owns a play,
//! perpendicular word presence (which also decides one-tile orientation ownership), the
//! allowed-letter mask and the perpendicular word's existing score. Two boards whose cells
//! agree along a lane therefore produce the same lane output for the same rack batch.
//!
//! [`RootLanes`] walks all 30 root lanes once for a rack batch. Each candidate placement
//! starts from that immutable cache. Under [`Regeneration::Dirty`] only cells whose inputs
//! can change are recomputed, only lanes with a changed cell are walked again, and the rest
//! are reused. [`Regeneration::Full`] rebuilds and walks every lane and stays the default.

use crate::Rack;
use crate::movegen::{Action, Cell, Kwg, PackedMove, Packer, Prepared, nonplacements};
use std::collections::BTreeMap;
use std::fmt;

pub const LANES: usize = 30;

/// Board square at `position` along `lane`.
pub fn lane_square(lane: usize, position: usize) -> usize {
    assert!(lane < LANES && position < 15);
    if lane < 15 {
        lane * 15 + position
    } else {
        position * 15 + lane - 15
    }
}

/// The lane reading `cells[axis][square]`.
pub fn lane_of(axis: usize, square: usize) -> usize {
    if axis == 0 {
        square / 15
    } else {
        15 + square % 15
    }
}

/// A set of lanes as a bitmask over lane indices.
#[derive(Clone, Copy, PartialEq, Eq, Default, Debug)]
pub struct LaneSet(pub u32);

impl LaneSet {
    pub const ALL: LaneSet = LaneSet((1 << LANES) - 1);

    pub fn insert(&mut self, lane: usize) {
        self.0 |= 1 << lane;
    }

    pub fn contains(self, lane: usize) -> bool {
        self.0 >> lane & 1 == 1
    }

    pub fn len(self) -> usize {
        self.0.count_ones() as usize
    }

    pub fn is_empty(self) -> bool {
        self.0 == 0
    }

    pub fn iter(self) -> impl Iterator<Item = usize> {
        (0..LANES).filter(move |&lane| self.contains(lane))
    }
}

/// Squares and board bytes of a placement's new tiles.
pub fn placed_tiles(slots: &[u16; 7]) -> impl Iterator<Item = (usize, u8)> + '_ {
    slots.iter().take_while(|&&slot| slot != 0).map(|&slot| {
        let square = usize::from(slot >> 6) - 1;
        let byte = (slot & 31) as u8 + 1 | if slot & 32 != 0 { 128 } else { 0 };
        (square, byte)
    })
}

/// Places a candidate on a copy of `board`. Every target must be on the board and empty.
pub fn apply_place(board: &[u8; 225], slots: &[u16; 7]) -> [u8; 225] {
    assert!(slots[0] != 0, "placement has no tiles");
    let mut child = *board;
    for (square, byte) in placed_tiles(slots) {
        assert!(
            square < 225 && child[square] == 0,
            "placement covers square {square}"
        );
        child[square] = byte;
    }
    child
}

/// A child board's cells and the lanes whose cells differ from the root.
pub struct ChildCells {
    pub board: [u8; 225],
    pub cells: [[Cell; 225]; 2],
    pub dirty: LaneSet,
}

/// Updates root cells for one candidate placement.
///
/// A cell depends on its own tile, its four neighbours and the two perpendicular runs that
/// end beside it. New tiles therefore change only their own squares and the empty squares
/// just beyond both ends of the row run and the column run through each new tile on the
/// child board. That covers the far end of an extended perpendicular word, in a lane the
/// placement never touched, and a square that gains a row neighbour and so passes one-tile
/// ownership from its column to its row. Placing on an empty board also clears the center
/// anchor. Those squares are recomputed on both axes and a lane is dirty only when one of
/// its cells actually changed, so a blank that leaves a cross word's mask and score equal
/// keeps the far-end lane clean, while a natural tile with an equal mask still dirties it
/// through the cross score.
pub fn child_cells(
    kwg: &Kwg,
    root_board: &[u8; 225],
    root_cells: &[[Cell; 225]; 2],
    slots: &[u16; 7],
) -> ChildCells {
    let board = apply_place(root_board, slots);
    let mut cells = *root_cells;
    let dirty = update_cells(kwg, &board, &mut cells, slots);
    ChildCells {
        board,
        cells,
        dirty,
    }
}

/// Brings `cells`, equal to `Prepared::new` on the board before `slots` was
/// placed, up to date with `board`, the board after it. Returns the lanes
/// whose cells changed. See [`child_cells`] for which squares are recomputed.
pub fn update_cells(
    kwg: &Kwg,
    board: &[u8; 225],
    cells: &mut [[Cell; 225]; 2],
    slots: &[u16; 7],
) -> LaneSet {
    update_cells_record(kwg, board, cells, slots, |_, _, _| {})
}

pub(crate) fn update_cells_record(
    kwg: &Kwg,
    board: &[u8; 225],
    cells: &mut [[Cell; 225]; 2],
    slots: &[u16; 7],
    record: impl FnMut(usize, usize, Cell),
) -> LaneSet {
    update_cells_with(kwg, board, cells, placed_tiles(slots), |left, right| kwg.cross_letters(left, right), record)
}

/// [`update_cells`] for one or several placements at once, with the letters
/// that fit between two runs of a cross word from `check` (what
/// `Kwg::cross_letters` gives), and one call of `record` with the axis,
/// square and old value of each cell that changed.
///
/// The empty squares at both ends of a run through a new tile see another
/// cross word on the axis across the run, and at most a new anchor on the
/// axis along it. No other empty square changes.
pub(crate) fn update_cells_with(
    kwg: &Kwg,
    board: &[u8; 225],
    cells: &mut [[Cell; 225]; 2],
    placed: impl Iterator<Item = (usize, u8)>,
    mut check: impl FnMut(&[u8], &[u8]) -> u32,
    mut record: impl FnMut(usize, usize, Cell),
) -> LaneSet {
    crate::profile_scope!(CrossChecks);
    let mut dirty = LaneSet::default();
    let mut set = |cells: &mut [[Cell; 225]; 2], axis: usize, square: usize, fresh: Cell| {
        let cell = &mut cells[axis][square];
        if *cell != fresh {
            record(axis, square, *cell);
            *cell = fresh;
            dirty.insert(lane_of(axis, square));
        }
    };
    // By the axis of the lane that reads the square: an axis-0 lane is a row,
    // and its cross words run down.
    let mut words = [[0u64; 4]; 2];
    let mut ends = [[0u64; 4]; 2];
    for (square, byte) in placed {
        assert_eq!(board[square], byte, "board lacks placed tile at {square}");
        for axis in 0..2 {
            set(cells, axis, square, Cell { tile: byte, ..Cell::default() });
            for forward in [false, true] {
                let mut at = square;
                let end = loop {
                    match crate::movegen::step(at, axis == 0, forward) {
                        Some(next) if board[next] != 0 => at = next,
                        end => break end,
                    }
                };
                if let Some(end) = end {
                    words[axis][end / 64] |= 1 << (end % 64);
                    ends[1 - axis][end / 64] |= 1 << (end % 64);
                }
            }
        }
    }
    for axis in 0..2 {
        for block in 0..4 {
            let mut left = words[axis][block] | ends[axis][block];
            while left != 0 {
                let bit = left & left.wrapping_neg();
                left ^= bit;
                let square = 64 * block + bit.trailing_zeros() as usize;
                let mut fresh = Cell { anchor: true, ..cells[axis][square] };
                if words[axis][block] & bit != 0 {
                    let mut runs = [[0u8; 14]; 2];
                    let mut counts = [0; 2];
                    fresh.cross = true;
                    fresh.cross_score = 0;
                    for (side, run) in runs.iter_mut().enumerate() {
                        let mut at = square;
                        while let Some(next) = crate::movegen::step(at, axis == 0, side == 1).filter(|&q| board[q] != 0) {
                            run[counts[side]] = board[next] & 127;
                            counts[side] += 1;
                            fresh.cross_score += crate::movegen::value(board[next]) as u8;
                            at = next;
                        }
                    }
                    fresh.mask = check(&runs[0][..counts[0]], &runs[1][..counts[1]]);
                }
                set(cells, axis, square, fresh);
            }
        }
    }
    // The first placement also clears the empty-board center anchor.
    if board[112] == 0 && cells[0][112].anchor {
        for axis in 0..2 {
            set(cells, axis, 112, Cell::compute(kwg, board, axis, 112));
        }
    }
    dirty
}

/// Walks one lane for every world of the root's rack batch, emitting world masks.
/// A packet traversal implements this with its own `walk_lane`.
pub trait LaneWalker {
    fn walk(&self, prepared: &Prepared, lane: usize, emit: &mut dyn FnMut(Action, i32, u64));
}

/// Scalar traversal once per distinct rack, as in `movegen::generate`.
pub struct ScalarWalker {
    groups: Vec<(Rack, u64)>,
}

impl ScalarWalker {
    pub fn new(racks: &[Rack]) -> Self {
        ScalarWalker {
            groups: rack_groups(racks),
        }
    }
}

impl LaneWalker for ScalarWalker {
    fn walk(&self, prepared: &Prepared, lane: usize, emit: &mut dyn FnMut(Action, i32, u64)) {
        for &(rack, worlds) in &self.groups {
            prepared.walk_lane(lane, rack, |action, score, _| emit(action, score, worlds));
        }
    }
}

/// Shared packet traversal over all worlds, as in `packet::generate`.
pub struct PacketWalker<'a> {
    packet: crate::packet::Packet<'a>,
    scalar_on_singleton: bool,
}

impl<'a> PacketWalker<'a> {
    pub fn new(racks: &'a [Rack], scalar_on_singleton: bool) -> Self {
        PacketWalker {
            packet: crate::packet::Packet::new(racks),
            scalar_on_singleton,
        }
    }
}

impl LaneWalker for PacketWalker<'_> {
    fn walk(&self, prepared: &Prepared, lane: usize, emit: &mut dyn FnMut(Action, i32, u64)) {
        self.packet.walk_lane(
            prepared,
            lane,
            self.scalar_on_singleton,
            |action, score, worlds| emit(action, score, worlds),
        );
    }
}

fn rack_groups(racks: &[Rack]) -> Vec<(Rack, u64)> {
    assert!(
        (1..=64).contains(&racks.len()),
        "rack batch has {} worlds",
        racks.len()
    );
    let mut groups = BTreeMap::new();
    for (i, &rack) in racks.iter().enumerate() {
        assert!(rack.iter().map(|&n| usize::from(n)).sum::<usize>() <= 7);
        *groups.entry(rack).or_insert(0u64) |= 1 << i;
    }
    groups.into_iter().collect()
}

/// One lane's emitted placements with world masks, in walk order.
pub type LaneOutput = Vec<(Action, i32, u64)>;

fn walk_lane(walker: &impl LaneWalker, prepared: &Prepared, lane: usize) -> LaneOutput {
    let mut out = Vec::new();
    walker.walk(prepared, lane, &mut |action, score, worlds| {
        out.push((action, score, worlds))
    });
    out
}

/// How a candidate board obtains its lane outputs.
#[derive(Clone, Copy, PartialEq, Eq, Default, Debug)]
pub enum Regeneration {
    /// Rebuild all cells on the child and walk all 30 lanes.
    #[default]
    Full,
    /// Recompute affected cells, walk dirty lanes, reuse clean root lanes.
    Dirty,
}

/// Immutable root lane cache for one rack batch. Cached world masks are only meaningful
/// for this batch; the walker must be built for the same racks. Children borrow the root,
/// so workers may process sibling candidates concurrently.
pub struct RootLanes<'k, W> {
    kwg: &'k Kwg,
    walker: W,
    racks: Vec<Rack>,
    groups: Vec<(Rack, u64)>,
    board: [u8; 225],
    prepared: Prepared<'k>,
    outputs: Vec<LaneOutput>,
}

impl<'k, W: LaneWalker + Sync> RootLanes<'k, W> {
    /// Walks the 30 root lanes on the shared Rayon pool.
    pub fn new(kwg: &'k Kwg, board: [u8; 225], racks: Vec<Rack>, walker: W) -> Self {
        let groups = rack_groups(&racks);
        let prepared = Prepared::new(kwg, &board);
        use rayon::prelude::*;
        let outputs = (0..LANES)
            .into_par_iter()
            .map(|lane| walk_lane(&walker, &prepared, lane))
            .collect();
        RootLanes {
            kwg,
            walker,
            racks,
            groups,
            board,
            prepared,
            outputs,
        }
    }

    pub fn board(&self) -> &[u8; 225] {
        &self.board
    }

    pub fn racks(&self) -> &[Rack] {
        &self.racks
    }

    pub fn prepared(&self) -> &Prepared<'k> {
        &self.prepared
    }

    pub fn output(&self, lane: usize) -> &LaneOutput {
        &self.outputs[lane]
    }

    /// Applies a candidate placement and obtains the child's lane outputs.
    pub fn child(&self, slots: &[u16; 7], mode: Regeneration) -> ChildLanes<'_, 'k, W> {
        let (prepared, regenerated) = match mode {
            Regeneration::Full => {
                let board = apply_place(&self.board, slots);
                (Prepared::new(self.kwg, &board), LaneSet::ALL)
            }
            Regeneration::Dirty => {
                let child = child_cells(self.kwg, &self.board, &self.prepared.cells, slots);
                (Prepared::from_cells(self.kwg, child.cells), child.dirty)
            }
        };
        let outputs = regenerated
            .iter()
            .map(|lane| (lane, walk_lane(&self.walker, &prepared, lane)))
            .collect();
        ChildLanes {
            root: self,
            prepared,
            regenerated,
            outputs,
        }
    }

    /// Differential check of the dirty path against fresh full recomputation on the child:
    /// all cells on both axes, all 30 lane outputs, and the packed actions against
    /// `movegen::generate`. Returns the dirty lanes.
    pub fn verify_child(&self, slots: &[u16; 7], bag: usize) -> Result<LaneSet, LaneMismatch> {
        let child = self.child(slots, Regeneration::Dirty);
        let board = apply_place(&self.board, slots);
        let fresh = Prepared::new(self.kwg, &board);
        for lane in 0..LANES {
            let axis = usize::from(lane >= 15);
            for position in 0..15 {
                let square = lane_square(lane, position);
                let (cached, fresh) = (
                    child.prepared.cells[axis][square],
                    fresh.cells[axis][square],
                );
                if cached != fresh {
                    return Err(LaneMismatch::Cell {
                        lane,
                        square,
                        cached,
                        fresh,
                    });
                }
            }
            let output = walk_lane(&self.walker, &fresh, lane);
            if *child.output(lane) != output {
                return Err(LaneMismatch::Output {
                    lane,
                    cached: child.output(lane).len(),
                    fresh: output.len(),
                });
            }
        }
        let packed = child.packed(bag);
        let expected = crate::movegen::generate(self.kwg, &board, &self.racks, bag);
        if packed != expected {
            let index = packed
                .iter()
                .zip(&expected)
                .position(|(a, b)| a != b)
                .unwrap_or(packed.len().min(expected.len()));
            return Err(LaneMismatch::Packed {
                index,
                cached: packed.get(index).cloned(),
                fresh: expected.get(index).cloned(),
            });
        }
        Ok(child.regenerated)
    }
}

/// Lane outputs for one candidate board.
pub struct ChildLanes<'r, 'k, W> {
    root: &'r RootLanes<'k, W>,
    prepared: Prepared<'k>,
    regenerated: LaneSet,
    outputs: Vec<(usize, LaneOutput)>,
}

impl<'k, W> ChildLanes<'_, 'k, W> {
    /// The child's cells, equal to `Prepared::new` on the child board.
    pub fn prepared(&self) -> &Prepared<'k> {
        &self.prepared
    }

    /// Lanes walked for this child: all 30 under `Full`, the dirty lanes under `Dirty`.
    pub fn regenerated(&self) -> LaneSet {
        self.regenerated
    }

    pub fn output(&self, lane: usize) -> &LaneOutput {
        match self.outputs.iter().find(|(l, _)| *l == lane) {
            Some((_, out)) => out,
            None => &self.root.outputs[lane],
        }
    }

    /// Canonical packed actions for the child, with exchanges and pass refreshed for `bag`,
    /// the bag size after the mover refills. Equals `movegen::generate` on the child.
    pub fn packed(&self, bag: usize) -> Vec<PackedMove> {
        let mut packer = Packer::default();
        for lane in 0..LANES {
            for &(action, score, worlds) in self.output(lane) {
                packer.add(action, score, worlds);
            }
        }
        for &(rack, worlds) in &self.root.groups {
            nonplacements(rack, bag, |action| packer.add(action, 0, worlds));
        }
        packer.finish()
    }
}

#[derive(Debug)]
pub enum LaneMismatch {
    Cell {
        lane: usize,
        square: usize,
        cached: Cell,
        fresh: Cell,
    },
    Output {
        lane: usize,
        cached: usize,
        fresh: usize,
    },
    Packed {
        index: usize,
        cached: Option<PackedMove>,
        fresh: Option<PackedMove>,
    },
}

impl fmt::Display for LaneMismatch {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            LaneMismatch::Cell {
                lane,
                square,
                cached,
                fresh,
            } => {
                write!(
                    f,
                    "lane {lane} square {square}: cached {cached:?}, fresh {fresh:?}"
                )
            }
            LaneMismatch::Output {
                lane,
                cached,
                fresh,
            } => {
                write!(
                    f,
                    "lane {lane}: cached output ({cached} rows) differs from fresh ({fresh} rows)"
                )
            }
            LaneMismatch::Packed {
                index,
                cached,
                fresh,
            } => {
                write!(f, "packed row {index}: cached {cached:?}, fresh {fresh:?}")
            }
        }
    }
}
