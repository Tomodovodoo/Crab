//! Many separate short solves by one worker.
use super::{Solution, Solver, board::Plate, lists::Lists, table::SharedTable, tiles::{Pool, Position}};
use crate::Rack;
use crate::movegen::{Kwg, Prepared};
use crate::player::View;
use std::{sync::atomic::AtomicBool, time::Instant};

/// One worker's solver for many separate short solves. Each result depends
/// only on the position and the node cap, never on what this worker solved
/// before, so a search that spreads its solves over any number of workers
/// gets the same answers. What the workers share is the shelf of lane lists,
/// which no result depends on.
pub(in crate::player) struct Leaves<'k> {
    kwg: &'k Kwg,
    pool: Pool,
    // Always there until drop, which returns it to `IDLE`.
    table: Option<SharedTable>,
    /// The most buckets a solve of this worker used.
    used: usize,
    /// Between solves, the buffers of the last.
    lists: Option<Lists>,
}

/// Tables of finished workers, for the next search. One that has grown is
/// freed instead, by a thread of its own: nothing is freed on a turn's clock,
/// and a long session keeps at most 4 MB a table.
static IDLE: std::sync::Mutex<Vec<SharedTable>> = std::sync::Mutex::new(Vec::new());
/// Tables beyond this are freed.
const MAX_IDLE: usize = 32;

/// Frees them and forgets every lane list: a benchmark's cold start.
pub(in crate::player) fn cool() {
    IDLE.lock().unwrap_or_else(|p| p.into_inner()).clear();
    super::shelf::Shelf::shared().clear();
}

impl Drop for Leaves<'_> {
    fn drop(&mut self) {
        let Some(table) = self.table.take() else { return };
        if self.used <= Self::KEPT {
            let mut idle = IDLE.lock().unwrap_or_else(|p| p.into_inner());
            if idle.len() < MAX_IDLE {
                idle.push(table);
                return;
            }
        }
        // Without a thread to spare the closure, and the table, end here.
        let _ = std::thread::Builder::new().spawn(move || drop(table));
    }
}

impl<'k> Leaves<'k> {
    /// The most buckets a solve uses (16 MB; pages are mapped when touched).
    const BUCKETS: usize = 1 << 18;
    /// The most buckets of a table that is kept: 4 MB.
    const KEPT: usize = 1 << 16;

    /// `pool` holds every tile that can be on a rack in any of the solves:
    /// at a late turn, the mover's rack and the unseen tiles.
    pub(in crate::player) fn new(kwg: &'k Kwg, pool: &Rack) -> Self {
        let table = IDLE.lock().unwrap_or_else(|p| p.into_inner()).pop();
        Self { kwg, pool: Pool::new(pool), table: Some(table.unwrap_or_else(|| SharedTable::new(Self::BUCKETS))), used: 0, lists: None }
    }

    /// The match result under `cap` nodes, without a principal variation.
    /// `prepared` holds the view's cells. None when `deadline` or a stop cut
    /// the solve: only a finished one is a function of its inputs.
    pub(in crate::player) fn solve(
        &mut self, view: &View, prepared: &Prepared<'k>, cap: u64, deadline: Instant, stops: [Option<&'k AtomicBool>; 3],
    ) -> Option<Solution> {
        let mut board = Plate::new(self.kwg, &self.pool, view.board, Some(prepared));
        let root = Position {
            racks: [self.pool.tiles(&view.rack), self.pool.tiles(&view.unseen)],
            turn: 0,
            spread: view.scores[0] - view.scores[1],
            scoreless: view.scoreless,
        };
        self.solve_on(&mut board, root, cap, deadline, stops)
    }

    /// The tiles by which `Plate::new` and `Position` name things here.
    pub(in crate::player) fn pool(&self) -> &Pool {
        &self.pool
    }

    /// `solve` from `root` on a board of this pool, which is left as it was.
    pub(in crate::player) fn solve_on(
        &mut self, board: &mut Plate, root: Position, cap: u64, deadline: Instant, stops: [Option<&AtomicBool>; 3],
    ) -> Option<Solution> {
        let table = self.table.as_mut().expect("a table until drop");
        // Two entries a bucket and at most one a node.
        let buckets = (cap.min(Self::BUCKETS as u64) as usize).next_power_of_two().clamp(1 << 8, Self::BUCKETS);
        self.used = self.used.max(buckets);
        table.restart(buckets);
        let mut lists = self.lists.take().unwrap_or_else(|| Lists::new(self.kwg, &self.pool));
        lists.stats = [0; 6];
        let mut solver = Solver::with(lists, self.kwg, &self.pool, deadline, table, stops, None);
        solver.pv_within_deadline = true;
        solver.pv_node_limit = Some(0);
        solver.guesses = true;
        let solution = solver.wdl_on(board, root, None, cap);
        let whole = !solver.clock.out_of_time;
        self.lists = Some(solver.lists);
        whole.then_some(solution)
    }
}
