//! Advance common physical worlds one reply ply at a time. Scored plies share
//! a device batch across worlds and root moves, then resume each winning branch.
pub(super) mod lines;
mod tree;

use super::{BranchHistory, Leaf, Valuation, encode_state};
use crate::player::cutoff::PipelineTiming;
use crate::{
    Rack,
    klv::Klv,
    movegen::{Action, Kwg, Prepared, words},
    player::{Candidate, DrawBag, Rng, State, View, best, endgame, leave_term, match_expectation},
};
use rayon::prelude::*;
use std::{sync::atomic::Ordering::Relaxed, time::Instant};

pub const LATE_EMPTY_NODES: u64 = 512;

pub const LATE_FINALISTS: usize = 4;
pub const LATE_STAGE_WORLDS: u64 = 32;
pub const LATE_SCREEN_WORLDS: u64 = 256;

/// Rank the public root field with the native late policy.
/// No samples from this screen enter the searched match-point means.
pub fn late_finalists(
    kwg: &Kwg,
    klv: &Klv,
    view: &View,
    field: Vec<Candidate>,
    seed: u64,
    until: Instant,
    worlds: u64,
    workers: &rayon::ThreadPool,
) -> (Vec<Candidate>, u64) {
    let mut choice = crate::player::cutoff::search_deep_field(
        kwg,
        klv,
        view,
        field,
        seed,
        until,
        worlds,
        workers,
    );
    choice.candidates.truncate(LATE_FINALISTS);
    (choice.candidates, choice.rounds)
}

pub const REPLY_VIEW: &str = "public-mover";
pub const CUTOFF_VIEW: &str = "joint-physical-world";

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum ReplyPlies {
    First,
    Every,
    OwnThirdLowBag,
    EveryLate,
    EveryLateTaper,
    TreeLowBag,
}

/// Selective deepening of a fixed-depth net-scored rollout. Every branch of
/// a turn plays its base plies. At the base cutoff a branch that is still
/// sharp plays `EXTENSION_PLIES` more net-scored plies, so the same seat is
/// on move at every leaf. The rule reads only the sampled physical world and
/// the rollout's own decisions, never a chooser row, so each chooser still
/// sees only its public view. `Never` and `Always` exist to check the
/// machinery against the fixed-depth paths.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Extension {
    Never,
    Hotspot,
    Always,
    /// Best-first deepening under a per-world allowance of this many scored
    /// rows per branch on average. See `best_first_round`.
    BestFirst(u8),
}

/// Best-first rounds per world after the base plies.
pub const BEST_FIRST_ROUNDS: usize = 4;
/// No line is deepened past this many plies from the root move.
pub const BEST_FIRST_MAX_PLIES: usize = 16;
/// Arms whose running means lie this far apart in match points are about
/// e^-1 as relevant to the decision as arms level with their closest rival.
pub const RELEVANCE_MP: f64 = 0.03;

pub const EXTENSION_PLIES: usize = 2;
/// A scored decision whose best child leads the second by at least this many
/// match points is a swing: a bingo, a triple-word reply or a block that the
/// line depends on.
pub const SWING_MP: f64 = 0.05;

impl Extension {
    pub fn name(self) -> String {
        match self {
            Self::Never => "never".into(),
            Self::Hotspot => "hotspot".into(),
            Self::Always => "always".into(),
            Self::BestFirst(rows) => format!("best-first-{rows}"),
        }
    }

    pub fn parse(name: &str) -> Result<Self, String> {
        match name {
            "never" => Ok(Self::Never),
            "hotspot" => Ok(Self::Hotspot),
            "always" => Ok(Self::Always),
            "best-first-4" => Ok(Self::BestFirst(4)),
            "best-first-8" => Ok(Self::BestFirst(8)),
            "best-first-16" => Ok(Self::BestFirst(16)),
            _ => Err(format!("unknown reply extension {name}")),
        }
    }
}

/// An empty triple-word square that a play can reach this turn: a tile sits
/// beside it, or two squares away in line with an empty square between.
fn open_triple(board: &[u8; 225]) -> bool {
    (0..225).any(|q| {
        if board[q] != 0 || crate::referee::premium(q as u8).1 != 3 {
            return false;
        }
        let (r, c) = ((q / 15) as i32, (q % 15) as i32);
        [(0, 1), (0, -1), (1, 0), (-1, 0)].into_iter().any(|(dr, dc)| {
            (1..=2).any(|step| {
                let (r, c) = (r + dr * step, c + dc * step);
                (0..15).contains(&r) && (0..15).contains(&c) && board[(r * 15 + c) as usize] != 0
            })
        })
    })
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ReplyField {
    Static,
    MixedBlocking,
}

impl ReplyField {
    pub fn name(self) -> &'static str {
        match self {
            Self::Static => "static",
            Self::MixedBlocking => "mixed-blocking",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct DepthSchedule {
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub greedy_scout: bool,
    pub shallow_depth: usize,
    pub finalists: usize,
    pub deep_percent: u8,
    pub min_bag: usize,
}

impl Default for DepthSchedule {
    fn default() -> Self {
        Self { greedy_scout: false, shallow_depth: 2, finalists: 8, deep_percent: 50, min_bag: 31 }
    }
}

impl DepthSchedule {
    pub fn scout_depth(self, bag: usize) -> usize {
        if self.greedy_scout && bag <= 14 { 4 } else { self.shallow_depth }
    }

    pub fn changes_search(self, bag: usize, depth: usize, deep: ReplySearch) -> bool {
        self.scout_depth(bag) != depth || (self.greedy_scout && deep.k > 1)
    }

    pub fn scout_settings(self, deep: ReplySearch) -> ReplySearch {
        if self.greedy_scout { ReplySearch::default() } else { deep }
    }

    pub fn validate(self) -> Result<Self, String> {
        if (self.greedy_scout && self.shallow_depth != 2) || !matches!(self.shallow_depth, 2 | 4) || !(2..=64).contains(&self.finalists) || !(1..100).contains(&self.deep_percent) || self.min_bag < 8 {
            return Err("invalid staged-depth finalists, deep percentage or minimum bag".into());
        }
        Ok(self)
    }
}

#[derive(Clone, Copy, Debug, serde::Serialize)]
pub struct DepthRound {
    pub reply_k: usize,
    pub later_k: usize,
    pub candidates: usize,
    pub plies: usize,
    pub rollouts: u64,
    pub evaluations: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ReplySearch {
    pub k: usize,
    pub field: ReplyField,
    pub later_k: usize,
    pub plies: ReplyPlies,
    pub empty_nodes: u64,
    pub late_stage_worlds: Option<u64>,
    pub response_k: usize,
    pub schedule: Option<DepthSchedule>,
    /// The extension rule by root bag band: 8-14 (and below), 15-30, 31+.
    pub extend: [Option<Extension>; 3],
    /// Opposite-ended refills: the root mover draws from the back of the dealt bag
    /// and its opponent from the front, so arms that use different tile counts keep
    /// the opponent's refills in step. Same joint law as one-ended draws.
    pub two_ended: bool,
}

impl Default for ReplySearch {
    fn default() -> Self {
        Self {
            k: 1,
            field: ReplyField::Static,
            later_k: 1,
            plies: ReplyPlies::First,
            empty_nodes: LATE_EMPTY_NODES,
            late_stage_worlds: None,
            schedule: None,
            response_k: 1,
            extend: [None; 3],
            two_ended: false,
        }
    }
}

impl ReplySearch {
    pub fn with_two_ended(self, two_ended: bool) -> Self {
        Self { two_ended, ..self }
    }

    pub fn new(k: usize, plies: &str) -> Result<Self, String> {
        if !matches!(k, 1 | 2 | 4 | 8 | 12) {
            return Err("reply K must be 1, 2, 4, 8 or 12".into());
        }
        let plies = match plies {
            "tree-low-bag" => ReplyPlies::TreeLowBag,
            "first" => ReplyPlies::First,
            "every-late" if k > 1 => ReplyPlies::EveryLate,
            "every-late-taper" if k > 1 => ReplyPlies::EveryLateTaper,
            "every" => ReplyPlies::Every,
            "own-third-low-bag" => ReplyPlies::OwnThirdLowBag,
            _ => return Err(format!("unknown reply plies {plies}")),
        };
        Ok(Self {
            k,
            field: ReplyField::Static,
            later_k: k,
            empty_nodes: LATE_EMPTY_NODES,
            late_stage_worlds: None,
            plies,
            schedule: None,
            extend: [None; 3],
            two_ended: false,
            response_k: if plies == ReplyPlies::TreeLowBag {
                2
            } else {
                1
            },
        })
    }

    pub fn with_field(mut self, field: &str) -> Result<Self, String> {
        self.field = match field {
            "static" => ReplyField::Static,
            "mixed-blocking" if self.k > 1 => ReplyField::MixedBlocking,
            _ => return Err(format!("invalid reply field {field} for width {}", self.k)),
        };
        Ok(self)
    }

    pub fn late(self, bag: usize) -> bool {
        (2..=7).contains(&bag)
            && matches!(
                self.plies,
                ReplyPlies::EveryLate | ReplyPlies::EveryLateTaper
            )
    }

    fn width(self, ply: usize, bag: usize) -> usize {
        if self.late(bag) && self.plies == ReplyPlies::EveryLateTaper && ply > 2 {
            2
        } else if ply > 2 {
            self.later_k
        } else {
            self.k
        }
    }

    /// Selective extension needs net-scored replies on every ply.
    pub fn with_extension(self, name: Option<&str>) -> Result<Self, String> {
        self.with_extension_by_band([name; 3])
    }

    /// One rule, or none, for each root bag band: 14 and below, 15-30, 31+.
    pub fn with_extension_by_band(mut self, names: [Option<&str>; 3]) -> Result<Self, String> {
        for (rule, name) in self.extend.iter_mut().zip(names) {
            *rule = name.map(Extension::parse).transpose()?;
        }
        let every = matches!(
            self.plies,
            ReplyPlies::Every | ReplyPlies::EveryLate | ReplyPlies::EveryLateTaper
        );
        if self.extend.iter().any(Option::is_some)
            && (!every || self.k <= 1 || self.later_k <= 1 || self.schedule.is_some())
        {
            return Err("reply extension requires every-ply searched replies".into());
        }
        Ok(self)
    }

    /// The extension rule for a decision at this root bag.
    pub fn extension_at(self, root_bag: usize) -> Option<Extension> {
        self.extend[usize::from(root_bag > 14) + usize::from(root_bag > 30)]
    }

    /// Plies a sharp branch may add past a base depth of at least four.
    /// `Never` adds none, so the budget and waves match the fixed depth.
    pub fn extension_plies(self, depth: usize, root_bag: usize) -> usize {
        if self
            .extension_at(root_bag)
            .is_some_and(|r| matches!(r, Extension::Hotspot | Extension::Always))
            && depth >= 4 && !self.late(root_bag) && !self.tree(depth, root_bag) {
            EXTENSION_PLIES
        } else {
            0
        }
    }

    /// Scored rows per branch, on average over a world, that best-first
    /// deepening may add past a base depth of at least four.
    pub fn extension_rows(self, depth: usize, root_bag: usize) -> usize {
        match self.extension_at(root_bag) {
            Some(Extension::BestFirst(rows)) if depth >= 4 && !self.tree(depth, root_bag) => {
                usize::from(rows)
            }
            _ => 0,
        }
    }

    pub fn with_response_k(mut self, width: usize) -> Result<Self, String> {
        if !matches!(width, 1 | 2 | 4 | 8 | 12)
            || (self.plies != ReplyPlies::TreeLowBag && width != 1)
        {
            return Err(
                "response K must be 1, 2, 4, 8 or 12 for tree-low-bag and 1 otherwise".into(),
            );
        }
        self.response_k = width;
        Ok(self)
    }

    fn tree(self, depth: usize, root_bag: usize) -> bool {
        self.k > 1
            && self.plies == ReplyPlies::TreeLowBag
            && depth >= 4
            && (8..=14).contains(&root_bag)
    }

    pub fn with_later_k(mut self, width: Option<usize>) -> Result<Self, String> {
        if let Some(width) = width {
            if !(self.plies == ReplyPlies::Every || self.late(2))
                || self.k <= 1
                || !matches!(width, 2 | 4 | 8 | 12)
            {
                return Err(
                    "a later reply width requires every-ply search with widths 2, 4, 8 or 12"
                        .into(),
                );
            }
            self.later_k = width;
        }
        Ok(self)
    }

    /// The root move is ply one. The bag band is set at the recorded decision.
    pub fn width_at(self, ply: usize, root_bag: usize) -> usize {
        match self.plies {
            ReplyPlies::First | ReplyPlies::Every if ply == 2 => self.k,
            ReplyPlies::Every if ply > 2 => self.later_k,
            ReplyPlies::EveryLate | ReplyPlies::EveryLateTaper if ply >= 2 => {
                self.width(ply, root_bag)
            }
            ReplyPlies::OwnThirdLowBag if ply == 3 && (8..=14).contains(&root_bag) => self.k,
            _ => 1,
        }
    }

    pub fn max_evaluations(self, depth: usize, root_bag: usize) -> usize {
        if self.tree(depth, root_bag) {
            let scored_responses = if self.response_k > 1 {
                self.response_k
            } else {
                0
            };
            return self.k * (scored_responses + 1) + scored_responses + 1;
        }
        1 + (2..=depth + self.extension_plies(depth, root_bag))
            .map(|p| self.width_at(p, root_bag))
            .filter(|&k| k > 1)
            .sum::<usize>()
            + self.extension_rows(depth, root_bag)
    }
}

pub(in crate::player::cutoff) enum Outcome<P> {
    Settled(i32),
    Empty { root_mp: f64, proved: bool },
    Leaf { prediction: P, last_is_root: bool },
}

impl<P> Outcome<P> {
    pub(in crate::player::cutoff) fn root_mp(&self, mover_mp: &impl Fn(&P) -> f64) -> f64 {
        match self {
            Self::Settled(s) => {
                if *s > 0 {
                    1.
                } else if *s < 0 {
                    0.
                } else {
                    0.5
                }
            }
            Self::Empty { root_mp, .. } => *root_mp,
            Self::Leaf {
                prediction,
                last_is_root,
            } => {
                let p = mover_mp(prediction);
                if *last_is_root { p } else { 1. - p }
            }
        }
    }
}

#[derive(Clone)]
struct Branch<'k> {
    state: State<'k>,
    draws: Rng,
    kept: [Rack; 2],
    history: BranchHistory,
    /// Reverse the bag at every handoff, including a pass or an exchange.
    two_ended: bool,
}

type Move = (Action, i32);

/// Value of the premiums still vacant directly beside a tile after this play.
fn exposed_premiums(board: &[u8; 225], action: Action) -> usize {
    let mut after = *board;
    if let Action::Place(slots) = action {
        for slot in slots.into_iter().take_while(|&s| s != 0) {
            after[usize::from((slot >> 6) - 1)] = 1;
        }
    }
    (0..225)
        .filter(|&q| {
            after[q] == 0
                && (q % 15 > 0 && after[q - 1] != 0
                    || q % 15 < 14 && after[q + 1] != 0
                    || q >= 15 && after[q - 15] != 0
                    || q < 210 && after[q + 15] != 0)
        })
        .map(|q| {
            let (letter, word) = crate::referee::premium(q as u8);
            usize::from(letter - 1 + word - 1)
        })
        .sum()
}

fn shortlist(mut ranked: Vec<Move>, board: &[u8; 225], k: usize, field: ReplyField) -> Vec<Move> {
    if field == ReplyField::MixedBlocking && ranked.len() > k {
        // Stable ties retain the exact static generator's ordering.
        ranked[k.div_ceil(2)..].sort_by_cached_key(|m| exposed_premiums(board, m.0));
    }
    ranked.truncate(k);
    ranked
}

impl Branch<'_> {
    fn play(&mut self, mv: Move) {
        let mover = self.state.turn;
        self.history.push(mover, mv.0, mv.1);
        self.kept[mover] = self.state.play(mv.0, mv.1, &mut self.draws);
        if self.two_ended {
            self.state.bag.reverse();
        }
    }

    /// Whether this branch plays past the base cutoff. Approaching the empty
    /// bag alone is sharp. Otherwise two of: a blank on the next mover's rack,
    /// an open triple-word square, an exchange on this line, and a swing
    /// among the line's scored decisions.
    fn extends(&self, rule: Extension, swing: f64) -> bool {
        let s = &self.state;
        match rule {
            Extension::Never | Extension::BestFirst(_) => false,
            // Matches a fixed horizon of base plus extension plies.
            Extension::Always => true,
            // An empty-bag cutoff is already proved or scored with both racks known.
            Extension::Hotspot if s.terminal || s.bag.is_empty() => false,
            Extension::Hotspot => {
                s.bag.len() <= 7
                    || u8::from(s.racks[s.turn][26] > 0)
                        + u8::from(open_triple(&s.board))
                        + u8::from(self.history.exchanges != [0; 2])
                        + u8::from(swing >= SWING_MP)
                        >= 2
            }
        }
    }

    /// Best-first sharpness of this frontier leaf, or None when it is not
    /// worth deepening: settled, at an empty-bag cutoff, quiet, or at the ply
    /// cap. Low-bag searches continue every open line toward the empty bag.
    fn sharpness(&self, swing: f64, plies: usize, late: bool) -> Option<u32> {
        let s = &self.state;
        if s.terminal || s.bag.is_empty() || plies + 2 > BEST_FIRST_MAX_PLIES {
            return None;
        }
        let score = 2 * u32::from(s.bag.len() <= 7)
            + u32::from(s.racks[s.turn][26] > 0)
            + u32::from(open_triple(&s.board))
            + u32::from(self.history.exchanges != [0; 2])
            + u32::from(swing >= SWING_MP)
            + if late { 4 } else { 0 };
        (score > 0).then_some(score)
    }

    fn at_cutoff(&self, stop_at_empty: bool) -> bool {
        self.state.terminal || (stop_at_empty && self.state.bag.is_empty())
    }

    fn moves(&self, klv: &Klv, k: usize, field: ReplyField) -> Vec<Move> {
        crate::profile_scope!(Replies);
        let s = &self.state;
        if k == 1 {
            return vec![best(s.kwg, klv, s)];
        }
        let rack = &s.racks[s.turn];
        let width = if field == ReplyField::Static { k } else { 4 * k };
        let ranked = if s.bag.is_empty() {
            // The opponent rack is inferable from the public inventory.
            let opponent = s.reply_view().unseen;
            words::top_k(&s.prepared, s.kwg.word_map(), rack, 0, leave_term(klv, Some(&opponent)), width)
        } else {
            words::top_k_klv(&s.prepared, rack, s.bag.len(), klv, width)
        }
        .into_iter()
        .map(|m| (m.action, m.score))
        .collect();
        shortlist(ranked, &s.board, k, field)
    }

    /// Before an empty-bag action the mover can deduce the entire opposing
    /// rack. A known settlement is exact and costs no model evaluation.
    fn public_settlement(&self, mv: Move) -> Option<i32> {
        let s = &self.state;
        if !s.bag.is_empty() {
            return None;
        }
        let me = s.turn;
        let used = mv.0.consumed();
        let kept = std::array::from_fn(|i| s.racks[me][i] - used[i]);
        let out = crate::player::count(&kept) == 0;
        if !out && !(s.scoreless == 5 && mv.1 == 0) {
            return None;
        }
        let other_points = crate::player::points(&s.reply_view().unseen);
        let margin = s.scores[me] + mv.1 - s.scores[1 - me] - crate::player::points(&kept)
            + if out { 2 * other_points } else { other_points };
        Some(if me == 0 { margin } else { -margin })
    }

    /// The choosing actor knows its own rack before refill. Its opponent's
    /// tiles and all replacements belong to one public pool, even when this
    /// move takes the last tile. Never advance the sampled world to make this row.
    fn chooser_row<T>(
        &self,
        mv: Move,
        klv: &Klv,
        exchanges: [u16; 2],
        encode: &impl Fn(Leaf<'_, '_>) -> T,
    ) -> T {
        let s = &self.state;
        let me = s.turn;
        let other = 1 - me;
        let (action, score) = mv;
        let mut board = s.board;
        let mut prepared = s.prepared.clone();
        let used = action.consumed();
        let kept = std::array::from_fn(|i| s.racks[me][i] - used[i]);
        let drawn = crate::player::count(&used).min(s.bag.len());
        let mut bag = s.bag.len();
        if let Action::Place(slots) = action {
            State::place(s.kwg, &mut board, &mut prepared, &slots);
            bag -= drawn;
        }
        let mut history = self.history;
        history.push(me, action, score);
        let mut scores = s.scores;
        scores[me] += score;
        let scoreless = if score == 0 { s.scoreless + 1 } else { 0 };
        let margin = scores[me] - scores[other];
        let packed = crate::player::cutoff::joint::JointLeaf::pack(
            board,
            [Some(kept), None],
            1,
            [scores[me], scores[other]],
            scoreless,
            bag,
            0.,
        );
        let out = crate::player::count(&kept) + drawn == 0;
        let spread = f64::from(margin)
            + if bag == 0 || scoreless >= 6 {
                // Expected face values under the public pool before any replacement.
                // Exchanged tiles cannot come back on this draw.
                let mut unseen = packed.unseen;
                if matches!(action, Action::Exchange(_)) {
                    for (n, used) in unseen.iter_mut().zip(used) {
                        *n -= used;
                    }
                }
                let n = crate::player::count(&unseen);
                let mean = f64::from(crate::player::points(&unseen)) / n.max(1) as f64;
                let other_points = (n - s.bag.len()) as f64 * mean;
                if out {
                    2. * other_points
                } else {
                    other_points - f64::from(crate::player::points(&kept)) - drawn as f64 * mean
                }
            } else {
                f64::from(klv.leave_value(&kept))
            };
        encode(Leaf {
            scores: [scores[me], scores[other]],
            history: history.moves,
            exchanges: [
                exchanges[me] + history.exchanges[me],
                exchanges[other] + history.exchanges[other],
            ],
            board: &board,
            prepared: &prepared,
            kept: [kept, [0; 27]],
            unassigned: packed.unseen,
            margin: margin.try_into().unwrap(),
            bag: bag.try_into().unwrap(),
            scoreless,
            native_spread: spread as f32,
            native_mp: match_expectation::value(spread, bag, 1, out || scoreless >= 6) as f32,
            public_choice: true,
        })
    }

    fn chooser_outcome<T>(
        &self,
        mv: Move,
        klv: &Klv,
        exchanges: [u16; 2],
        encode: &impl Fn(Leaf<'_, '_>) -> T,
    ) -> Outcome<T> {
        match self.public_settlement(mv) {
            Some(spread) => Outcome::Settled(spread),
            None => Outcome::Leaf {
                prediction: self.chooser_row(mv, klv, exchanges, encode),
                last_is_root: self.state.turn == 0,
            },
        }
    }

    fn prove_empty(
        &self,
        empty_nodes: u64,
        timing: Option<&PipelineTiming>,
        until: Instant,
    ) -> Option<i32> {
        let s = &self.state;
        if !s.terminal && s.bag.is_empty() && empty_nodes > 0 && Instant::now() < until {
            let table = endgame::v2::Table::new(4096);
            let proof =
                endgame::v2::fixed_in(&table, s.kwg, &s.reply_view(), until, empty_nodes, true);
            if let Some(t) = timing {
                t.late_attempts.fetch_add(1, Relaxed);
                t.late_nodes.fetch_add(proof.nodes, Relaxed);
                t.late_proofs.fetch_add(
                    u64::from(proof.pv_complete && proof.spread.is_some()),
                    Relaxed,
                );
            }
            if let Some(spread) = proof.spread.filter(|_| proof.pv_complete) {
                return Some(if s.turn == 0 { spread } else { -spread });
            }
        }
        None
    }

    fn price<T>(
        &self,
        klv: &Klv,
        exchanges: [u16; 2],
        valuation: Valuation,
        late: bool,
        until: Instant,
        encode: &impl Fn(Leaf<'_, '_>) -> T,
    ) -> Outcome<T> {
        let s = &self.state;
        if s.terminal {
            return Outcome::Settled(s.scores[0] - s.scores[1]);
        }
        let spread = s.value(klv, 0, &self.kept);
        let root_mp = match_expectation::value(spread, s.bag.len(), s.turn, false);
        if !late
            && s.bag.is_empty()
            && let Valuation::Model { empty_nodes } = valuation
        {
            let proof = (empty_nodes > 0)
                .then(|| {
                    endgame::solve_match_capped(s.kwg, &s.reply_view(), until, empty_nodes).outcome
                })
                .flatten();
            let root_mp = proof.map_or(root_mp, |w| {
                if w.is_eq() {
                    0.5
                } else {
                    f64::from(u8::from(w.is_gt() == (s.turn == 0)))
                }
            });
            return Outcome::Empty {
                root_mp,
                proved: proof.is_some(),
            };
        }
        Outcome::Leaf {
            prediction: encode_state(
                s,
                self.kept,
                spread,
                root_mp,
                self.history,
                exchanges,
                encode,
            ),
            last_is_root: s.turn == 1,
        }
    }
}

// Input rows and predictions can be large. Keep just the move and a result tag
// for each candidate while the scorer owns its rows.
enum Price {
    Settled(i32),
    Empty(f64, bool),
    Neural(bool),
}

/// Scoring a full ply needs one All call. For a split ply, First prices the
/// complete input but returns only a leading set of branches. Rest collects
/// the remainder. Start can submit complete leading packets of the next ply
/// while the remaining choices are generated. The input to First or All must
/// begin with the exact same rows passed to Start.
#[derive(Clone, Copy)]
pub(super) enum Part {
    All,
    Start,
    First(usize),
    Rest,
}

impl Price {
    fn pack<T>(outcome: Outcome<T>, rows: &mut Vec<T>) -> Self {
        match outcome {
            Outcome::Leaf { prediction, last_is_root } => {
                rows.push(prediction);
                Self::Neural(last_is_root)
            }
            Outcome::Settled(s) => Self::Settled(s),
            Outcome::Empty { root_mp, proved } => Self::Empty(root_mp, proved),
        }
    }

    fn unpack<P>(self, values: &mut impl Iterator<Item = P>) -> Outcome<P> {
        match self {
            Self::Settled(s) => Outcome::Settled(s),
            Self::Empty(root_mp, proved) => Outcome::Empty { root_mp, proved },
            Self::Neural(last_is_root) => Outcome::Leaf {
                prediction: values.next().expect("checked neural row count"),
                last_is_root,
            },
        }
    }
}

/// Keep compact result tags next to their moves. The scorer sees only the
/// neural rows, in the same order as in the original groups.
struct Menus<T> {
    rows: Vec<T>,
    moves: Vec<Vec<(Move, Price)>>,
}

impl<T> Menus<T> {
    fn new() -> Self {
        Self { rows: Vec::new(), moves: Vec::new() }
    }

    fn append(&mut self, groups: Vec<Vec<(Move, Outcome<T>)>>) {
        self.rows.reserve(groups.iter().map(Vec::len).sum());
        for group in groups {
            self.moves.push(group.into_iter().map(|(mv, row)| {
                (mv, Price::pack(row, &mut self.rows))
            }).collect());
        }
    }

    fn prefix_rows(&self, n: usize) -> usize {
        self.moves[..n].iter().flatten()
            .filter(|(_, price)| matches!(price, Price::Neural(_))).count()
    }
}

pub(in crate::player::cutoff) fn batch<T: Send, P>(
    kwg: &Kwg,
    klv: &Klv,
    view: &View,
    arms: &[Candidate],
    deals: &[(Rack, DrawBag, u64)],
    opponent_keep: Rack,
    depth: usize,
    settings: ReplySearch,
    timing: Option<&PipelineTiming>,
    exchanges: [u16; 2],
    valuation: Valuation,
    workers: &rayon::ThreadPool,
    until: Instant,
    observer: Option<&super::Observe<'_>>,
    encode: &(impl Fn(Leaf<'_, '_>) -> T + Sync),
    score: &mut impl FnMut(&[T]) -> Result<Vec<P>, String>,
    mover_mp: &impl Fn(&P) -> f64,
) -> Result<Option<Vec<Outcome<P>>>, String> {
    schedule(
        kwg, klv, view, arms, deals, opponent_keep, depth, settings, timing, exchanges, valuation,
        workers, until, observer, encode, false, &mut |_, rows| score(rows).map(Some), mover_mp,
    )
}

pub(super) fn schedule<T: Send, P>(
    kwg: &Kwg,
    klv: &Klv,
    view: &View,
    arms: &[Candidate],
    deals: &[(Rack, DrawBag, u64)],
    opponent_keep: Rack,
    depth: usize,
    settings: ReplySearch,
    timing: Option<&PipelineTiming>,
    exchanges: [u16; 2],
    valuation: Valuation,
    workers: &rayon::ThreadPool,
    until: Instant,
    observer: Option<&super::Observe<'_>>,
    encode: &(impl Fn(Leaf<'_, '_>) -> T + Sync),
    overlap: bool,
    score: &mut impl FnMut(Part, &[T]) -> Result<Option<Vec<P>>, String>,
    mover_mp: &impl Fn(&P) -> f64,
) -> Result<Option<Vec<Outcome<P>>>, String> {
    crate::profile_scope!(K4, Tree);
    if depth < 2
        || !matches!(settings.k, 1 | 2 | 4 | 8 | 12)
        || matches!(valuation, Valuation::NativeReference { .. })
    {
        return Err("invalid value reply search configuration".into());
    }
    let root_bag = crate::player::count(&view.unseen) - view.opponent_rack_size;
    let prepared = Prepared::new(kwg, &view.board);
    let afterboards: Vec<_> = arms
        .iter()
        .map(|root| {
            let mut board = view.board;
            let mut child = prepared.clone();
            if let Action::Place(slots) = root.action {
                State::place(kwg, &mut board, &mut child, &slots);
            }
            (board, child, root.action.consumed())
        })
        .collect();
    let mut branches = Vec::with_capacity(deals.len() * arms.len());
    for &(rack, bag, seed) in deals {
        for (root, (board, child, used)) in arms.iter().zip(&afterboards) {
            let mut state = State {
                kwg,
                board: *board,
                prepared: child.clone(),
                racks: [view.rack, rack],
                bag,
                scores: view.scores,
                turn: 0,
                scoreless: view.scoreless,
                terminal: false,
            };
            let mut draws = Rng::new(seed);
            let kept = [
                state.advance(root.action, root.score, *used, &mut draws),
                opponent_keep,
            ];
            if settings.two_ended {
                state.bag.reverse();
            }
            let mut history = BranchHistory::default();
            history.push(0, root.action, root.score);
            branches.push(Branch {
                state,
                draws,
                kept,
                history,
                two_ended: settings.two_ended,
            });
        }
    }
    let stop_at_empty = settings.late(root_bag);
    let extension = settings.extension_plies(depth, root_bag);
    // Branches stopped at the base cutoff take no further plies.
    let mut live = vec![true; branches.len()];
    // The widest top-two margin among each branch's scored decisions.
    let mut swing = vec![0.; branches.len()];
    // Best-first deepening: each world holds a fixed allowance of scored rows.
    let rows_per_branch = settings.extension_rows(depth, root_bag) as u64;
    let mut world_left = vec![rows_per_branch * arms.len() as u64; deals.len()];
    let relevance = relevance(arms);
    // Plies played on each line, counting the root move.
    let mut plies = vec![1usize; branches.len()];
    let mut rounds = 0;
    let mut planned = depth + extension;
    let mut ply = 1;
    // Prefetch only independent fixed-width replies. Adaptive searches
    // must finish the whole ply before deciding which branches continue.
    let overlap = overlap && branches.len() >= 2 && depth == 4 && !stop_at_empty
        && settings == (ReplySearch {
            k: 4, later_k: 2, plies: ReplyPlies::Every, ..ReplySearch::default()
        });
    let mut menus = Menus::new();
    let generate = |branches: &[Branch<'_>], live: &[bool], width: usize| -> Vec<Vec<_>> {
        crate::profiled!(WaitPool, workers.install(|| {
            branches
                .par_iter()
                .zip(live)
                .map(|(b, live)| {
                    crate::profile_scope!(K4, Tree);
                    if !live || b.at_cutoff(stop_at_empty) || Instant::now() >= until {
                        return Vec::new();
                    }
                    b.moves(klv, width, settings.field)
                        .into_iter()
                        .map(|mv| (mv, b.chooser_outcome(mv, klv, exchanges, encode)))
                        .collect()
                })
                .collect()
        }))
    };
    loop {
        if ply == planned {
            if rows_per_branch == 0 || rounds == BEST_FIRST_ROUNDS {
                break;
            }
            let cost = settings.width_at(ply + 1, root_bag) as u64;
            let chosen = best_first_round(
                &branches,
                &swing,
                &plies,
                &relevance,
                &mut world_left,
                arms.len(),
                2 * cost,
                BEST_FIRST_ROUNDS - rounds,
                stop_at_empty,
            );
            let taken = chosen.iter().filter(|&&c| c).count() as u64;
            if let Some(t) = timing {
                if rounds == 0 {
                    t.extension_eligible.fetch_add(branches.len() as u64, Relaxed);
                }
                t.extension_taken.fetch_add(taken, Relaxed);
            }
            rounds += 1;
            if taken == 0 {
                break;
            }
            live = chosen;
            planned += 2;
        }
        ply += 1;
        if ply == depth + 1 && extension > 0 {
            let rule = settings.extension_at(root_bag).unwrap_or(Extension::Never);
            let mut taken = 0;
            for ((b, live), gap) in branches.iter().zip(&mut live).zip(&swing) {
                *live = b.extends(rule, *gap);
                taken += u64::from(*live);
            }
            if let Some(t) = timing {
                t.extension_eligible.fetch_add(branches.len() as u64, Relaxed);
                t.extension_taken.fetch_add(taken, Relaxed);
            }
            if taken == 0 {
                break;
            }
        }
        if stop_at_empty && branches.iter().all(|b| b.at_cutoff(true)) {
            break;
        }
        if Instant::now() >= until {
            return Ok(None);
        }
        let tree = settings.tree(depth, root_bag);
        if tree && ply == 2 {
            if !tree::choose(
                &mut branches,
                klv,
                settings,
                exchanges,
                valuation,
                workers,
                until,
                encode,
                &mut |rows| score(Part::All, rows),
                mover_mp,
            )? {
                return Ok(None);
            }
            continue;
        }
        let width = if tree && ply == 3 {
            settings.response_k
        } else {
            settings.width_at(ply, root_bag)
        };
        if width == 1 {
            workers.install(|| {
                branches.par_iter_mut().zip(&live).zip(&mut plies).for_each(|((b, live), n)| {
                    if *live && !b.state.terminal && Instant::now() < until {
                        b.play(best(kwg, klv, &b.state));
                        *n += 1;
                    }
                })
            });
            continue;
        }
        // The first ply generates all its choices before submitting. That
        // preserves the handoff that launches CPU controls on the first submit.
        // On later plies, put the ready prefix on the device before generating
        // the suffix. The suffix completes any partial packet in that prefix.
        let generated = Instant::now();
        let start = menus.moves.len();
        if start > 0 && (score(Part::Start, &menus.rows)?.is_none() || Instant::now() >= until) {
            return Ok(None);
        }
        let groups = generate(&branches[start..], &live[start..], width);
        if Instant::now() >= until {
            return Ok(None);
        }
        if stop_at_empty && let Some(t) = timing {
            t.late_ply_us[(ply - 2).min(4)].fetch_add(generated.elapsed().as_micros() as u64, Relaxed);
        }
        if ply > depth + extension {
            // Return the reserved rows that this best-first ply did not score.
            for (b, (g, live)) in groups.iter().zip(&live).enumerate() {
                if *live {
                    let used = g.iter().filter(|(_, o)| matches!(o, Outcome::Leaf { .. })).count();
                    world_left[b / arms.len()] += (width - used.min(width)) as u64;
                }
            }
        }
        menus.append(groups);
        if Instant::now() >= until {
            return Ok(None);
        }
        let len = branches.len();
        let split = if overlap && ply < depth { len / 2 } else { len };
        let total = menus.rows.len();
        let first = if split < len { menus.prefix_rows(split) } else { total };
        let mut groups = std::mem::take(&mut menus.moves).into_iter();
        for (lo, hi, count) in [(0, split, first), (split, len, total - first)] {
            if lo == hi {
                continue;
            }
            let values = if lo != 0 {
                score(Part::Rest, &[])?
            } else if split < len {
                score(Part::First(first), &menus.rows)?
            } else if total > 0 {
                score(Part::All, &menus.rows)?
            } else {
                Some(Vec::new())
            };
            let Some(values) = values else { return Ok(None) };
            if Instant::now() >= until {
                return Ok(None);
            }
            if values.len() != count {
                return Err("reply scorer row count mismatch".into());
            }
            let mut predictions = values.into_iter();
            for i in lo..hi {
                let branch = &mut branches[i];
                let group = groups.next().expect("one menu per branch");
                if !live[i] || branch.at_cutoff(stop_at_empty) {
                    continue;
                }
                plies[i] += 1;
                let mut best_value = f64::NEG_INFINITY;
                let mut second = f64::NEG_INFINITY;
                let mut winner = None;
                for (mv, tag) in group {
                    let outcome = tag.unpack(&mut predictions);
                    let p = match &outcome {
                        Outcome::Leaf { prediction, .. } => mover_mp(prediction),
                        _ if branch.state.turn == 0 => outcome.root_mp(mover_mp),
                        _ => 1. - outcome.root_mp(mover_mp),
                    };
                    if !(0. ..=1.).contains(&p) {
                        return Err("invalid reply match points".into());
                    }
                    if p > best_value {
                        second = best_value;
                        best_value = p;
                        winner = Some(mv);
                    } else if p > second {
                        second = p;
                    }
                }
                if second.is_finite() {
                    swing[i] = swing[i].max(best_value - second);
                }
                branch.play(winner.ok_or("empty reply shortlist")?);
            }
            debug_assert!(predictions.next().is_none());
            if lo == 0 {
                menus.rows.clear();
            }
            if hi < len {
                // All remaining packets of this ply are already submitted.
                // Only complete branches are advanced and the next ply's rows
                // stay private until Rest completes, including on timeout.
                let next_width = settings.width_at(ply + 1, root_bag);
                menus.append(generate(&branches[..hi], &live[..hi], next_width));
                if Instant::now() >= until {
                    return Ok(None);
                }
            }
        }
    }
    if Instant::now() >= until {
        return Ok(None);
    }
    if let Some(t) = timing {
        for n in &plies {
            t.line_plies[(n / 2).min(8)].fetch_add(1, Relaxed);
        }
    }
    let cutoff_start = Instant::now();
    let cutoffs: Option<Vec<_>> = crate::profiled!(WaitPool, workers.install(|| {
        branches
            .par_iter()
            .enumerate()
            .map(|(i, b)| {
                crate::profile_scope!(K4, Tree);
                if Instant::now() >= until {
                    return None;
                }
                Some(if let Some(observe) = observer {
                    b.price(klv, exchanges, valuation, stop_at_empty, until, &|leaf| {
                        observe(leaf, &arms[i % arms.len()], plies[i], deals[i / arms.len()].2);
                        encode(leaf)
                    })
                } else {
                    b.price(klv, exchanges, valuation, stop_at_empty, until, encode)
                })
            })
            .collect()
    }));
    if stop_at_empty && let Some(t) = timing {
        t.late_cutoff_us
            .fetch_add(cutoff_start.elapsed().as_micros() as u64, Relaxed);
    }
    let Some(cutoffs) = cutoffs else {
        return Ok(None);
    };
    let result = if stop_at_empty && settings.empty_nodes > 0 {
        // Keep the scorer on its owning thread while the CPU pool searches.
        // Each proved spread replaces the prediction for the same physical branch.
        std::thread::scope(|scope| {
            let proof = scope.spawn(|| {
                workers.install(|| {
                    branches
                        .par_iter()
                        .map(|b| b.prove_empty(settings.empty_nodes, timing, until))
                        .collect::<Vec<_>>()
                })
            });
            let mut rows = score_outcomes(cutoffs, until, &mut |rows| score(Part::All, rows))?;
            let proofs = proof.join().map_err(|_| "empty proof workers panicked")?;
            if let Some(rows) = &mut rows {
                for (row, spread) in rows.iter_mut().zip(proofs) {
                    if let Some(value) = spread {
                        *row = Outcome::Settled(value);
                    }
                }
            }
            Ok::<_, String>(rows)
        })?
    } else {
        score_outcomes(cutoffs, until, &mut |rows| score(Part::All, rows))?
    };
    if let Some(rows) = &result
        && rows
            .iter()
            .any(|r| !(0. ..=1.).contains(&r.root_mp(mover_mp)))
    {
        return Err("invalid cutoff match points".into());
    }
    Ok(result)
}

/// How much each root arm's leaves matter to the decision: arms level with
/// their closest rival by running mean count fully, distant ones less.
/// Before any common world every arm counts fully.
fn relevance(arms: &[Candidate]) -> Vec<f64> {
    arms.iter()
        .enumerate()
        .map(|(i, a)| {
            let rival = arms
                .iter()
                .enumerate()
                .filter(|&(j, b)| j != i && b.samples > 0)
                .map(|(_, b)| b.mean)
                .fold(f64::NEG_INFINITY, f64::max);
            if a.samples == 0 || !rival.is_finite() {
                1.
            } else {
                (-(a.mean - rival).abs() / RELEVANCE_MP).exp()
            }
        })
        .collect()
}

/// Choose the frontier leaves to deepen by two plies in each world. A leaf's
/// priority is its sharpness times its arm's decision relevance. Each round
/// spends at most an equal share of the world's remaining rows, charged at
/// the worst case and refunded after the plies are scored.
#[allow(clippy::too_many_arguments)]
fn best_first_round(
    branches: &[Branch<'_>],
    swing: &[f64],
    plies: &[usize],
    relevance: &[f64],
    world_left: &mut [u64],
    arms: usize,
    cost: u64,
    rounds_left: usize,
    late: bool,
) -> Vec<bool> {
    let mut chosen = vec![false; branches.len()];
    for (w, left) in world_left.iter_mut().enumerate() {
        let mut ranked: Vec<(f64, usize)> = (w * arms..(w + 1) * arms)
            .filter_map(|b| {
                branches[b]
                    .sharpness(swing[b], plies[b], late)
                    .map(|s| (f64::from(1 + s) * relevance[b % arms], b))
            })
            .collect();
        ranked.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
        let mut allowance = (*left / rounds_left as u64).max(cost.min(*left));
        for (_, b) in ranked {
            if allowance < cost || *left < cost {
                break;
            }
            chosen[b] = true;
            allowance -= cost;
            *left -= cost;
        }
    }
    chosen
}

fn score_outcomes<T, P>(
    outcomes: Vec<Outcome<T>>,
    until: Instant,
    score: &mut impl FnMut(&[T]) -> Result<Option<Vec<P>>, String>,
) -> Result<Option<Vec<Outcome<P>>>, String> {
    if Instant::now() >= until {
        return Ok(None);
    }
    let mut rows = Vec::with_capacity(outcomes.len());
    let tags: Vec<_> = outcomes.into_iter().map(|o| Price::pack(o, &mut rows)).collect();
    let predictions = if rows.is_empty() {
        Vec::new()
    } else {
        let Some(values) = score(&rows)? else { return Ok(None) };
        values
    };
    if Instant::now() >= until {
        return Ok(None);
    }
    if predictions.len() != rows.len() {
        return Err("cutoff scorer row count mismatch".into());
    }
    let mut predictions = predictions.into_iter();
    Ok(Some(tags.into_iter().map(|tag| tag.unpack(&mut predictions)).collect()))
}

/// Inspect the exact tensors the chooser would score on a specified physical
/// deal after a legal move prefix. Used by the hidden-permutation diagnostic.
pub fn inspect_world<T>(
    kwg: &Kwg,
    klv: &Klv,
    root: &View,
    opponent: Rack,
    bag: &[u8],
    seed: u64,
    opponent_keep: Rack,
    prefix: &[(Action, i32)],
    k: usize,
    root_exchanges: [u16; 2],
    encode: impl Fn(Leaf<'_, '_>) -> T,
) -> Result<Vec<((Action, i32), T)>, String> {
    inspect_world_field(
        kwg,
        klv,
        root,
        opponent,
        bag,
        seed,
        opponent_keep,
        prefix,
        k,
        ReplyField::Static,
        root_exchanges,
        encode,
    )
}

fn inspect_world_field<T>(
    kwg: &Kwg,
    klv: &Klv,
    root: &View,
    opponent: Rack,
    bag: &[u8],
    seed: u64,
    opponent_keep: Rack,
    prefix: &[(Action, i32)],
    k: usize,
    field: ReplyField,
    root_exchanges: [u16; 2],
    encode: impl Fn(Leaf<'_, '_>) -> T,
) -> Result<Vec<((Action, i32), T)>, String> {
    if !matches!(k, 1 | 2 | 4 | 8 | 12)
        || bag.len() > 100
        || crate::player::count(&opponent) != root.opponent_rack_size
        || opponent_keep
            .iter()
            .zip(opponent)
            .any(|(kept, n)| *kept > n)
    {
        return Err("invalid diagnostic deal".into());
    }
    let mut unseen = opponent;
    for &tile in bag {
        *unseen
            .get_mut(usize::from(tile))
            .ok_or("invalid physical tile")? += 1;
    }
    if unseen != root.unseen {
        return Err("deal does not match root unseen tiles".into());
    }
    let mut b = Branch {
        state: State {
            kwg,
            board: root.board,
            prepared: Prepared::new(kwg, &root.board),
            racks: [root.rack, opponent],
            bag: DrawBag::new(bag),
            scores: root.scores,
            turn: 0,
            scoreless: root.scoreless,
            terminal: false,
        },
        draws: Rng::new(seed),
        kept: [[0; 27], opponent_keep],
        history: BranchHistory::default(),
        two_ended: false,
    };
    for &mv in prefix {
        if b.state.terminal {
            return Err("prefix continued after settlement".into());
        }
        b.play(mv);
    }
    if b.state.terminal {
        return Err("settled prefix has no reply".into());
    }
    Ok(b.moves(klv, k, field)
        .into_iter()
        .map(|mv| (mv, b.chooser_row(mv, klv, root_exchanges, &encode)))
        .collect())
}

#[cfg(test)]
mod tests {
    use super::super::{
        Horizon,
        teacher::{self, Return},
    };
    use super::*;
    use crate::{Seat, player::shortlist, referee::Referee};
    use std::time::Duration;

    #[test]
    fn costs_include_each_scored_afterstate_once() {
        for k in [1, 2, 4, 8, 12] {
            for depth in [2, 4, 6] {
                let first = ReplySearch::new(k, "first").unwrap();
                let every = ReplySearch::new(k, "every").unwrap();
                let own = ReplySearch::new(k, "own-third-low-bag").unwrap();
                assert_eq!(
                    first.max_evaluations(depth, 40),
                    if k == 1 { 1 } else { k + 1 }
                );
                assert_eq!(
                    every.max_evaluations(depth, 40),
                    if k == 1 { 1 } else { (depth - 1) * k + 1 }
                );
                for bag in [7, 8, 14, 15] {
                    let extra = if k > 1 && depth > 2 && (8..=14).contains(&bag) {
                        k
                    } else {
                        0
                    };
                    assert_eq!(own.max_evaluations(depth, bag), 1 + extra);
                }
            }
        }
        let tapered = ReplySearch::new(4, "every")
            .unwrap()
            .with_later_k(Some(2))
            .unwrap();
        for bag in [2, 8, 14, 15, 30, 31, 86] {
            assert_eq!([2, 3, 4].map(|p| tapered.width_at(p, bag)), [4, 2, 2]);
            assert_eq!(tapered.max_evaluations(4, bag), 9);
        }
        assert!(
            ReplySearch::new(1, "every")
                .unwrap()
                .with_later_k(Some(2))
                .is_err()
        );
        assert!(
            ReplySearch::new(4, "first")
                .unwrap()
                .with_later_k(Some(2))
                .is_err()
        );
        assert!(
            ReplySearch::new(4, "every")
                .unwrap()
                .with_later_k(Some(1))
                .is_err()
        );
        let late = ReplySearch::new(4, "every-late-taper").unwrap();
        for bag in 0..=86 {
            assert_eq!(late.late(bag), (2..=7).contains(&bag));
            assert_eq!(
                late.max_evaluations(4, bag),
                if late.late(bag) { 9 } else { 13 }
            );
        }
        assert!(ReplySearch::new(1, "every-late").is_err());
        assert!(ReplySearch::new(0, "first").is_err());
        assert!(ReplySearch::new(3, "every").is_err());
        assert!(ReplySearch::new(4, "typo").is_err());

        // Merged case: mixed_field_preserves_static_leader_and_denies_an_exposed_triple_word
        {
                let mut board = [0; 225];
                board[1] = 1;
                let place = |q: u16| (Action::Place([(q + 1) << 6, 0, 0, 0, 0, 0, 0]), 3);
                let ranked = vec![place(2), (Action::Pass, 0), place(0)];
                assert_eq!(
                    super::shortlist(ranked.clone(), &board, 2, ReplyField::Static),
                    ranked[..2]
                );
                assert_eq!(
                    super::shortlist(ranked.clone(), &board, 2, ReplyField::MixedBlocking),
                    vec![ranked[0], ranked[2]]
                );
                assert!(
                    ReplySearch::new(1, "first")
                        .unwrap()
                        .with_field("mixed-blocking")
                        .is_err()
                );
        }

        // Merged case: extension_needs_every_ply_search_and_charges_two_more_plies
        {
                let base = ReplySearch::new(4, "every").unwrap().with_later_k(Some(2)).unwrap();
                assert!(ReplySearch::new(4, "first").unwrap().with_extension(Some("hotspot")).is_err());
                assert!(ReplySearch::new(1, "every").unwrap().with_extension(Some("hotspot")).is_err());
                assert!(base.with_extension(Some("deep")).is_err());
                assert_eq!(base.with_extension(None).unwrap(), base);
                let hot = base.with_extension(Some("hotspot")).unwrap();
                for bag in [8, 14, 15, 30, 31, 86] {
                    assert_eq!(hot.extension_plies(4, bag), 2);
                    assert_eq!(hot.extension_plies(2, bag), 0);
                    assert_eq!(hot.max_evaluations(4, bag), base.max_evaluations(6, bag));
                    assert_eq!(hot.max_evaluations(2, bag), base.max_evaluations(2, bag));
                }
                for (name, rows) in [("best-first-4", 4), ("best-first-8", 8), ("best-first-16", 16)] {
                    let deep = base.with_extension(Some(name)).unwrap();
                    assert_eq!(Extension::parse(name).unwrap().name(), name);
                    for bag in [8, 20, 45] {
                        assert_eq!(deep.extension_plies(4, bag), 0);
                        assert_eq!(deep.max_evaluations(4, bag), base.max_evaluations(4, bag) + rows);
                        assert_eq!(deep.max_evaluations(2, bag), base.max_evaluations(2, bag));
                    }
                }
                let late = ReplySearch::new(4, "every-late").unwrap().with_later_k(Some(2)).unwrap();
                assert_eq!(late.with_extension(Some("best-first-8")).unwrap().extension_rows(4, 5), 8);
                assert!(Extension::parse("best-first-5").is_err());
                let mid = base.with_extension_by_band([None, Some("hotspot"), None]).unwrap();
                assert_eq!([8, 14, 15, 30, 31].map(|b| mid.extension_plies(4, b)), [0, 0, 2, 2, 0]);
                assert_eq!(mid.extension_at(20), Some(Extension::Hotspot));
                let mut board = [0; 225];
                assert!(!open_triple(&board));
                board[7 * 15 + 7] = 1;
                assert!(!open_triple(&board));
                board[7 * 15 + 2] = 1;
                assert!(open_triple(&board));
                board[7 * 15] = 1;
                assert!(!open_triple(&board));
        }

    }

    #[test]
    #[ignore = "requires CRAB_KWG and CRAB_KLV English NWL23"]
    fn hidden_permutations_preserve_both_choosers_through_bag_depletion() {
        use crate::referee::DISTRIBUTION;
        let load = |name| std::fs::read(std::env::var(name).unwrap()).unwrap();
        let lex = Kwg::from_bytes(&load("CRAB_KWG")).unwrap();
        let klv = Klv::from_bytes(&load("CRAB_KLV")).unwrap();
        let tiles = b"OUTWeAR0000000J00000HEADFUL00O00COXA0REE0000L000PI00CERIA00T0000000U00FEODs00000ZEALS000000000000TI0000000000000EN00000000Q0GRADED000000VOGIE00NO0000000P0GIES0T0000000HM000KAY0000000SI000EW000000000R000A0000000VOMIT00N0000000";
        let board = tiles.map(|t| {
            if t == b'0' {
                0
            } else {
                t.to_ascii_uppercase() - b'A' + 1 | (u8::from(t.is_ascii_lowercase()) << 7)
            }
        });
        let mut view = View {
            board,
            rack: [0; 27],
            unseen: DISTRIBUTION,
            opponent_rack_size: 7,
            scores: [409, 302],
            scoreless: 0,
            last: None,
        };
        for t in board.into_iter().filter(|t| *t != 0) {
            view.unseen[if t & 128 != 0 { 26 } else { usize::from(t - 1) }] -= 1;
        }
        for &t in b"BBILNRU" {
            let i = usize::from(t - b'A');
            view.rack[i] += 1;
            view.unseen[i] -= 1;
        }
        let (_, mut stream) = teacher::deal_stream(&view, [0; 27], 21).unwrap();
        let (opponent, bag, seed) = stream.next().unwrap();
        let bag = bag.iter().copied().collect::<Vec<_>>();
        let row = |r: Leaf<'_, '_>| {
            assert!(r.public_choice);
            assert_eq!(r.kept[1], [0; 27]);
            (
                r.bag,
                *r.board,
                r.kept,
                r.unassigned,
                r.scores,
                r.scoreless,
                r.exchanges,
                r.history,
                r.native_spread.to_bits(),
                r.native_mp.to_bits(),
            )
        };
        for mover in [0, 1] {
            let mut other_view = view.clone();
            let mut changed_bag = bag.clone();
            let mut changed_opponent = opponent;
            let (changed, hidden) = if mover == 0 {
                (&mut changed_opponent, opponent)
            } else {
                (&mut other_view.rack, view.rack)
            };
            let old = usize::from(bag[1]);
            let hidden_tile = hidden
                .iter()
                .enumerate()
                .find(|&(i, n)| i != old && *n > 0)
                .unwrap()
                .0;
            changed[old] += 1;
            changed[hidden_tile] -= 1;
            changed_bag[1] = hidden_tile as u8;
            if mover == 1 {
                other_view.unseen[old] -= 1;
                other_view.unseen[hidden_tile] += 1;
            }
            // Passing preserves the mover's observed rack and public tape.
            for prefix_len in (1..=5).filter(|n| n % 2 == mover) {
                let prefix = vec![(Action::Pass, 0); prefix_len];
                let inspect = |k, field| {
                    let a = inspect_world_field(
                        &lex, &klv, &view, opponent, &bag, seed, opponent, &prefix, k, field,
                        [0; 2], row,
                    )
                    .unwrap();
                    let b = inspect_world_field(
                        &lex,
                        &klv,
                        &other_view,
                        changed_opponent,
                        &changed_bag,
                        seed ^ 12345,
                        changed_opponent,
                        &prefix,
                        k,
                        field,
                        [0; 2],
                        row,
                    )
                    .unwrap();
                    assert_eq!(a, b);
                    assert_eq!(
                        a.iter().max_by_key(|(_, r)| r.9).unwrap().0,
                        b.iter().max_by_key(|(_, r)| r.9).unwrap().0
                    );
                    a
                };
                inspect(1, ReplyField::Static);
                if prefix_len > 3 {
                    // Plies five and six exist only on selectively extended branches.
                    let extended = ReplySearch::new(4, "every")
                        .unwrap()
                        .with_later_k(Some(2))
                        .unwrap()
                        .with_extension(Some("hotspot"))
                        .unwrap();
                    assert_eq!(extended.extension_plies(4, bag.len()), EXTENSION_PLIES);
                    inspect(extended.width_at(prefix_len + 1, bag.len()), ReplyField::Static);
                    continue;
                }
                for width in [2, 4] {
                    let settings = ReplySearch::new(4, "every")
                        .unwrap()
                        .with_later_k(Some(width))
                        .unwrap();
                    for field in [ReplyField::Static, ReplyField::MixedBlocking] {
                        inspect(settings.width_at(prefix_len + 1, bag.len()), field);
                    }
                }
                let a = inspect(8, ReplyField::Static);
                assert!(
                    a.iter()
                        .any(|(_, r)| r.0 == 0 && crate::player::count(&r.3) > 7)
                );
                let mut physical = Branch {
                    state: State {
                        kwg: &lex,
                        board: view.board,
                        prepared: Prepared::new(&lex, &view.board),
                        racks: [view.rack, opponent],
                        bag: DrawBag::new(&bag),
                        scores: view.scores,
                        turn: 0,
                        scoreless: view.scoreless,
                        terminal: false,
                    },
                    draws: Rng::new(seed),
                    kept: [[0; 27], opponent],
                    history: BranchHistory::default(),
                    two_ended: false,
                };
                for &mv in &prefix {
                    physical.play(mv);
                }
                let depletes = a.iter().find(|(_, r)| r.0 == 0).unwrap().0;
                assert_eq!(physical.public_settlement(depletes), None);
                physical.play(depletes);
                assert!(physical.state.bag.is_empty());
                let cutoff = |branch: &Branch<'_>, nodes| {
                    if let Some(value) =
                        branch.prove_empty(nodes, None, Instant::now() + Duration::from_secs(30))
                    {
                        return Outcome::Settled(value);
                    }
                    branch.price(
                        &klv,
                        [0; 2],
                        Valuation::ModelWithEmptyLeaves,
                        true,
                        Instant::now() + Duration::from_secs(30),
                        &|leaf| {
                            assert!(!leaf.public_choice && leaf.bag == 0);
                            0.25
                        },
                    )
                };
                let fallback = cutoff(&physical, 0);
                assert!(matches!(fallback, Outcome::Leaf { .. }));
                assert_eq!(
                    fallback.root_mp(&|p| *p),
                    if physical.state.turn == 0 { 0.75 } else { 0.25 }
                );
                let exact = endgame::v2::solve_spread(
                    &lex,
                    &physical.state.reply_view(),
                    Instant::now() + Duration::from_secs(30),
                    524288,
                )
                .spread
                .unwrap();
                let Outcome::Settled(root_spread) = cutoff(&physical, 524288) else {
                    panic!("expected a replayable empty-bag proof");
                };
                assert_eq!(
                    root_spread,
                    if physical.state.turn == 0 {
                        exact
                    } else {
                        -exact
                    }
                );
                physical.state.scoreless = 5;
                let known = physical.public_settlement((Action::Pass, 0));
                physical.play((Action::Pass, 0));
                assert!(physical.state.terminal);
                assert_eq!(
                    known,
                    Some(physical.state.scores[0] - physical.state.scores[1])
                );
            }
        }
    }

    #[test]
    #[ignore = "requires CRAB_KWG and CRAB_KLV English NWL23"]
    fn replying_seat_maximizes_its_own_value_on_common_worlds() {
        let load = |name| std::fs::read(std::env::var(name).unwrap()).unwrap();
        let lex = Kwg::from_bytes(&load("CRAB_KWG")).unwrap();
        let klv = Klv::from_bytes(&load("CRAB_KLV")).unwrap();
        let game = Referee::new(551);
        let view = View::of(&game.observation(Seat::First));
        let arms = shortlist(&lex, &klv, &view, 3);
        let workers = rayon::ThreadPoolBuilder::new()
            .num_threads(2)
            .build()
            .unwrap();
        let until = Instant::now() + Duration::from_secs(90);
        let seed = 1551;
        let n = 3;
        let encode =
            |leaf: Leaf<'_, '_>| (leaf.public_choice, leaf.history, leaf.kept, leaf.native_mp);
        let greedy = teacher::worlds(
            &lex,
            &klv,
            &view,
            &arms,
            [0; 27],
            seed,
            n,
            Horizon::Two,
            [0; 2],
            &workers,
            encode,
        )
        .unwrap();
        for (k, later) in [
            (1, None),
            (2, None),
            (4, None),
            (8, None),
            (12, None),
            (4, Some(2)),
        ] {
            for depth in [2, 4] {
                let horizon = if depth == 2 {
                    Horizon::Two
                } else {
                    Horizon::FourFromBag(0)
                };
                let config = ReplySearch::new(k, "every")
                    .unwrap()
                    .with_later_k(later)
                    .unwrap();
                let mut evaluations = 0;
                let mut ply = 2;
                let mut previous_moves = Vec::new();
                let replies = teacher::reply_worlds(
                    &lex,
                    &klv,
                    &view,
                    &arms,
                    [0; 27],
                    seed,
                    n,
                    horizon,
                    [0; 2],
                    config,
                    &workers,
                    until,
                    encode,
                    |inputs| {
                        evaluations += inputs.len();
                        let is_choice = inputs[0].0;
                        assert!(inputs.iter().all(|r| r.0 == is_choice));
                        let width = config.width_at(ply, 86);
                        if is_choice {
                            assert_eq!(inputs.len(), n * arms.len() * width);
                            ply += 1;
                            for (i, group) in inputs.chunks_exact(width).enumerate() {
                                assert!(group.iter().all(|r| r.2[1] == [0; 27]));
                                if !previous_moves.is_empty() {
                                    assert_eq!(group[0].1[0], previous_moves[i]);
                                } else {
                                    let Return::Leaf { input, .. } = &greedy[i] else {
                                        panic!()
                                    };
                                    assert_eq!(group[0].1, input.1);
                                }
                            }
                            previous_moves = inputs
                                .chunks_exact(width)
                                .map(|g| g[width - 1].1[1])
                                .collect();
                        } else if k > 1 {
                            assert_eq!(inputs.len(), previous_moves.len());
                            for (input, chosen) in inputs.iter().zip(&previous_moves) {
                                assert_eq!(input.1[1], *chosen);
                            }
                        }
                        Ok(inputs
                            .iter()
                            .enumerate()
                            .map(|(i, r)| {
                                (
                                    *r,
                                    if is_choice {
                                        (i % width + 1) as f64 / (width + 1) as f64
                                    } else {
                                        0.375
                                    },
                                )
                            })
                            .collect())
                    },
                    |p| p.1,
                )
                .unwrap();
                assert_eq!(
                    evaluations,
                    n * arms.len() * config.max_evaluations(depth, 86)
                );
                for (i, result) in replies.iter().enumerate() {
                    let Return::Leaf {
                        input: (r, p),
                        last_is_root,
                    } = result
                    else {
                        panic!()
                    };
                    assert!(!last_is_root);
                    assert!(!r.0);
                    assert_eq!(*p, 0.375);
                    if k == 1 && depth == 2 {
                        let Return::Leaf { input, .. } = &greedy[i] else {
                            panic!()
                        };
                        assert_eq!(r, input);
                    }
                }
            }
        }
        let mut stalled = view;
        stalled.scoreless = 5;
        let mut pass = arms[0].clone();
        pass.action = Action::Pass;
        pass.score = 0;
        let expected = teacher::settlements(
            &lex,
            &klv,
            &stalled,
            &[pass.clone()],
            [0; 27],
            seed,
            n,
            &workers,
        )
        .unwrap();
        let settled = teacher::reply_worlds(
            &lex,
            &klv,
            &stalled,
            &[pass],
            [0; 27],
            seed,
            n,
            Horizon::Six,
            [0; 2],
            ReplySearch::new(8, "every").unwrap(),
            &workers,
            until,
            |_| -> () { panic!("terminal branch reached encoder") },
            |_| -> Result<Vec<f64>, String> { panic!("terminal branch reached scorer") },
            |p| *p,
        )
        .unwrap();
        for (row, spread) in settled.into_iter().zip(expected) {
            assert!(matches!(row, Return::Settled(s) if s == spread));
        }
    }
}
