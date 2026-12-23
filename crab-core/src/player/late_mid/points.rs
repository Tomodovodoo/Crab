//! Points in a decided game: see [`even`].
use super::{DEPTH, Search, Task, field};
use crate::player::even;

/// Racks read for points. More say nothing new, and the first of a level are
/// kept one by one.
const RACKS: usize = 1024;

/// Whether a move so far `behind` the answer is as good, so that it may take its
/// place for points. While the answer is not the leader (`leads`), a move that
/// looks better is not as good, and one that has not caught up is not known to
/// be.
pub(super) fn as_good(behind: f64, leads: bool, caught_up: bool) -> bool {
    behind <= even::GIVE && (leads || behind >= -even::GIVE && caught_up)
}

impl Search<'_> {
    /// The final spreads of a move's static play-outs, by rack. So many racks
    /// have blocks of their own.
    fn racks(&self, arm: usize) -> impl Iterator<Item = Option<f64>> {
        self.arms[arm].steps[0].iter().take(RACKS).map(|s| (s.n == 1).then_some(s.x[1]))
    }

    /// The move to play now: the answer, or one that wins as often with more
    /// points. Safety and points are read off the static play-outs, on the
    /// racks both moves were tried on.
    pub(super) fn play(&self) -> usize {
        let least = self.levels[0].first;
        let first = self.answer;
        let win = self.value().0;
        if self.arms[first].cells()[0] < least {
            return first;
        }
        let cells: Vec<[usize; DEPTH]> = self.arms.iter().map(|a| a.cells()).collect();
        let most = field::most(cells.iter().copied());
        let as_good = |i: usize| i == first || as_good(self.arms[i].gap - self.arms[first].gap, first == self.lead, field::caught_up(&cells[i], &most));
        let stakes: Vec<even::Stake> = (0..self.arms.len()).map(|i| {
            let [mut mine, mut theirs, mut more] = [even::Worlds::default(); 3];
            // Few moves come this close.
            if as_good(i) {
                for (x, y) in self.racks(i).zip(self.racks(first)).filter_map(|(x, y)| x.zip(y)) {
                    mine.add(1., x);
                    theirs.add(1., y);
                    more.add(1., x - y);
                }
            }
            // Safety and points against the answer's, whose own are 0.
            even::Stake {
                win: if more.weight() >= least as f64 { win - self.arms[i].gap } else { f64::NEG_INFINITY },
                bounds: [0., 1.],
                safe: mine.safe() - theirs.safe(),
                spread: more.mean() - more.scatter() / more.weight().sqrt(),
                answered: false,
                level: cells[i].iter().rposition(|&c| c > 0).unwrap_or(0),
                racks: more.weight() as usize,
            }
        }).collect();
        even::instead(&stakes, first)
    }

    /// Eight racks a move settle a game that looks decided. They say little
    /// about points, and little about the rack that loses. So a turn plays the
    /// first moves by static equity out on more, in three steps that each go on
    /// with the best by points: 7,000 play-outs. Empty in an open game, and
    /// when all is done.
    pub(super) fn wider(&mut self) -> Vec<Task> {
        const STEPS: [(usize, usize); 3] = [(24, 64), (8, 256), (3, RACKS)];
        const SURE: f64 = 0.005;
        const CHUNK: usize = 16;
        let cells: Vec<usize> = self.arms.iter().map(|a| a.cells()[0]).collect();
        let Some(step) = STEPS.iter().position(|s| cells[self.lead] < s.1) else { return Vec::new() };
        if (SURE..1. - SURE).contains(&self.value().0) {
            return Vec::new();
        }
        // There is an answer: no other search has to give one.
        self.look = None;
        let (width, racks) = STEPS[step];
        let mut field: Vec<usize> = (0..self.arms.len()).filter(|&i| i != self.lead).collect();
        if step > 0 {
            let points = |i: usize| self.racks(i).flatten().sum::<f64>() / cells[i] as f64;
            field.retain(|&i| cells[i] >= STEPS[step - 1].1);
            field.sort_by(|&i, &j| points(j).total_cmp(&points(i)).then(i.cmp(&j)));
        }
        field.truncate(width);
        field.push(self.lead);
        let mut tasks = Vec::new();
        for arm in field {
            let mut from = cells[arm];
            while from < racks {
                let to = (from / CHUNK + 1) * CHUNK;
                tasks.push(Task { arm, level: 0, from, to });
                from = to;
            }
        }
        // The same racks for every move before the next ones.
        tasks.sort_by_key(|t| t.from);
        tasks
    }
}
