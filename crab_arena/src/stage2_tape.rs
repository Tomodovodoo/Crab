//! Row construction and late play shared by the producer and offline replay.
use crate::{
    gen0::{Deal, Event, PublicAction, Row, Stage2TargetsV1},
    stage2_raw::RawGameManifest,
};
use anyhow::{Context, Result, ensure};
use crab_core::{
    Rack, Seat,
    klv::Klv,
    movegen::{Action, Kwg},
    player::{
        Candidate, View,
        cutoff::{
            self,
            greedy::{self, Horizon, Scorer, Slots},
            joint::JointLeaf,
        },
        endgame::v2,
        last_draw,
    },
    referee::{self, Referee},
};
use std::{
    fs,
    path::Path,
    time::{Duration, Instant},
};

/// Registered search ladder. Depths are ordered by bag 8?14, 15?30, and 31+.
#[derive(Clone, Copy, serde::Serialize, Debug, PartialEq, Eq)]
pub struct Rung {
    pub rung: u8,
    pub reply_plies: &'static str,
    pub reply_k: usize,
    pub reply_later_k: usize,
    pub depths: [u8; 3],
    pub held_out_depths: [u8; 3],
    #[serde(skip_serializing_if = "Option::is_none")]
    pub low_greedy_six: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub depth_schedule: Option<greedy::reply::DepthSchedule>,
}
impl Rung {
    pub fn new(index: u8, plies: &str) -> Result<Self> {
        let (reply_plies, depths) = match index {
            1 => ("first", [4, 2, 2]),
            2 => ("every", [4, 2, 2]),
            3 | 4 => ("every", [4, 4, 4]),
            _ => anyhow::bail!("unsupported searching-teacher rung {index}"),
        };
        ensure!(
            plies == reply_plies,
            "reply plies disagree with rung {index}"
        );
        Ok(Self {
            rung: index,
            reply_plies,
            reply_k: 4,
            reply_later_k: 4,
            depths,
            held_out_depths: depths,
            low_greedy_six: None,
            depth_schedule: None,
        })
    }
    pub fn with_depths(mut self, selection: Option<[u8; 3]>, pricing: Option<[u8; 3]>) -> Result<Self> {
        let selection = selection.unwrap_or(self.depths);
        let pricing = pricing.unwrap_or(selection);
        ensure!(selection.iter().chain(&pricing).all(|d| matches!(d, 2 | 4 | 6)), "unsupported search depth");
        ensure!(self.rung >= 3 || (selection == self.depths && pricing == selection), "depth overrides require rung 3 or later");
        self.depths = selection;
        self.held_out_depths = pricing;
        Ok(self)
    }
    pub fn minimum_bag(self) -> u8 { if self.rung == 4 { 2 } else { 8 } }

    pub fn with_widths(mut self, first: usize, later: usize) -> Result<Self> {
        ensure!(first == 4, "search ladder requires four first replies");
        ensure!(self.rung >= 3 || later == first, "tapered widths require rung 3");
        ensure!(matches!(later, 2 | 4 | 8), "invalid later reply width {later}");
        self.reply_k = first;
        self.reply_later_k = later;
        Ok(self)
    }
    pub fn horizon(self, bag: usize) -> Horizon {
        let band = if bag <= 14 {
            0
        } else if bag <= 30 {
            1
        } else {
            2
        };
        if self.depths[band] == 6 { Horizon::Six } else if self.depths[band] == 4 {
            Horizon::FourFromBag(0)
        } else {
            Horizon::Two
        }
    }
}

pub fn seat(s: usize) -> Seat {
    if s == 0 { Seat::First } else { Seat::Second }
}

#[derive(Clone, Copy, Default)]
pub struct Tape {
    pub last: [Option<Event>; 2],
    pub exchanges: [u16; 2],
}

impl Tape {
    pub fn push(&mut self, mover: usize, a: Action, score: i32) {
        self.last = [self.last[1], Some(Event::new(a, score))];
        self.exchanges[mover] += u16::from(matches!(a, Action::Exchange(_)));
    }

    pub fn row(&self, game: &Referee, keeps: [Rack; 2], ply: u16, depth: u8) -> Row {
        let obs = game.observation(Seat::First);
        let p = obs.public;
        let order = [1 - p.turn, p.turn];
        let kept = order.map(|s| keeps[s]);
        let scores = order.map(|s| p.scores[s]);
        let joint = JointLeaf::pack(
            referee::scalar_board(&p.board),
            kept.map(Some),
            1,
            scores,
            p.scoreless,
            obs.bag_size,
            0.,
        );
        Row {
            ply,
            depth,
            board: joint.board,
            kept,
            unassigned: joint.unseen,
            scores,
            bag: joint.bag,
            scoreless: p.scoreless,
            history: self.last,
            exchanges: order.map(|s| self.exchanges[s]),
            reply: None,
            reply2: None,
            spread: 0,
            proof_ply: None,
        }
    }

    /// A nonterminal empty-bag state with both actual racks, last mover first.
    pub fn empty_row(&self, game: &Referee, ply: u16) -> Row {
        let racks = [Seat::First, Seat::Second].map(|s| game.observation(s).own.rack);
        self.row(game, racks, ply, 0)
    }
}

pub fn play(k: &Kwg, game: &mut Referee, a: Action, score: i32) -> Result<()> {
    let a = referee::Action::try_from(a).map_err(anyhow::Error::msg)?;
    ensure!(
        game.play(a, |w| k.contains_word(w))
            .map_err(anyhow::Error::msg)?
            == score,
        "referee score disagrees with generator"
    );
    Ok(())
}

/// Return an absolute seat-zero spread only after the referee settles the PV.
pub fn proof(k: &Kwg, table: &v2::Table, game: &Referee, counts: &mut [u32; 3]) -> Result<Option<i32>> {
    let mover = game.observation(Seat::First).public.turn;
    let obs = game.observation(seat(mover));
    if obs.bag_size != 0 || obs.public.terminal {
        return Ok(None);
    }
    let deadline = Instant::now() + Duration::from_secs(86400);
    let sol = v2::fixed_in(table, k, &View::of(&obs), deadline, 4096, true);
    if let Some(value) = sol
        .spread
        .filter(|_| sol.pv_complete && Instant::now() < deadline)
    {
        let mut replay = game.clone();
        for (a, score) in sol.pv {
            play(k, &mut replay, a, score)?;
        }
        let p = replay.observation(Seat::First).public;
        ensure!(
            p.terminal && p.scores[mover] - p.scores[1 - mover] == value,
            "invalid v2 PV"
        );
        if Instant::now() < deadline {
            counts[0] += 1;
            return Ok(Some(p.scores[0] - p.scores[1]));
        }
    }
    counts[if sol.wdl.is_some() { 1 } else { 2 }] += 1;
    Ok(None)
}

/// Root-mover match points of each arm on `worlds` common worlds, every arm
/// on every world. With `keep`, each world deals those tiles to the opponent
/// and samples only the rest of its rack: the label then conditions on the
/// same opponent leave a depth-one sibling row shows the net. Move choice
/// never calls this; it prices a frozen pair after the search has answered.
pub fn price_arms<T: Send, S: Scorer<T>>(
    k: &Kwg,
    l: &Klv,
    view: &View,
    arms: &[Candidate],
    keep: Option<Rack>,
    seed: u64,
    worlds: u64,
    pool: &rayon::ThreadPool,
    horizon: Horizon,
    batch: usize,
    slots: &mut Slots<S>,
    timing: &cutoff::PipelineTiming,
    encode: impl Fn(greedy::Leaf<'_, '_>) -> T + Sync,
) -> Result<Vec<f64>> {
    let until = Instant::now() + Duration::from_secs(86400);
    slots.known_opponent = keep;
    let priced = greedy::search(
        k,
        l,
        view,
        arms.to_vec(),
        seed,
        until,
        worlds,
        pool,
        horizon,
        batch,
        greedy::Valuation::ModelWithEmptyLeaves,
        slots,
        timing,
        encode,
    );
    slots.known_opponent = None;
    let priced = priced.map_err(anyhow::Error::msg)?;
    arms.iter()
        .map(|arm| {
            let c = priced
                .candidates
                .iter()
                .find(|c| c.action == arm.action)
                .context("missing priced arm")?;
            ensure!(c.samples == worlds && (0.0..=1.0).contains(&c.mean), "incomplete arm price");
            Ok(c.mean)
        })
        .collect()
}

pub fn oriented(spread: i32, last: usize) -> i32 {
    if last == 0 { spread } else { -spread }
}

/// The producer's fixed-node choice at bags zero and one. Both share the
/// game's table, so a replay must repeat every call in the original order.
pub fn late_choice(k: &Kwg, l: &Klv, table: &v2::Table, view: &View, bag: usize) -> Option<(Action, i32)> {
    let until = Instant::now() + Duration::from_secs(86400);
    match bag {
        0 => Some(v2::fixed_in(table, k, view, until, 4096, false).best),
        1 => Some(last_draw::choose_fixed_v2(table, k, l, view, until, 4096).row),
        _ => None,
    }
}

pub struct Step {
    /// The position the mover faced, before any proof or search.
    pub before: Referee,
    pub tape: Tape,
    /// Each seat's pre-refill leave from its latest move.
    pub keeps: [Option<Rack>; 2],
    pub action: Action,
    pub score: i32,
    /// An empty-bag proof was attempted here and did not complete.
    pub unproved_empty: bool,
}

pub struct Replay {
    pub manifest: RawGameManifest,
    pub deal: Deal,
    pub side: Stage2TargetsV1,
    pub turns: serde_json::Value,
    pub steps: Vec<Step>,
    /// Final position: terminal, or the certified empty-bag state.
    pub end: Referee,
    pub end_tape: Tape,
    pub certificate: Option<u16>,
    /// Absolute seat-zero settlement, played or proved.
    pub spread: i32,
}

/// An action as the producer's turn log writes it; null when not logged.
pub fn recorded(v: &serde_json::Value) -> Result<Option<Action>> {
    Ok(match v {
        serde_json::Value::Null => None,
        v if v == "pass" => Some(Action::Pass),
        v => Some(if let Some(p) = v.get("place") {
            Action::Place(serde_json::from_value(p.clone())?)
        } else {
            Action::Exchange(serde_json::from_value(
                v.get("exchange").context("unknown action")?.clone(),
            )?)
        }),
    })
}

/// Re-execute a published game. Upper-bag actions come from the turn log.
/// Late actions come from witnessed rows, and from the fixed-node solver once
/// the rows stop at the empty bag. Every recorded quantity is checked.
pub fn replay(dir: &Path, k: &Kwg, l: &Klv) -> Result<Replay> {
    let manifest: RawGameManifest = serde_json::from_slice(&fs::read(dir.join("manifest.json"))?)?;
    let (deal, side) = manifest
        .shard
        .read_with_targets(dir)?
        .pop()
        .context("missing game")?;
    let side = side.context("missing targets")?;
    let turns: serde_json::Value = serde_json::from_slice(&fs::read(dir.join("turns.json"))?)?;
    let log = turns["turns"].as_array().context("turn log")?;
    ensure!(log.len() == deal.factual_turns as usize, "turn log length");
    let mut witnessed: Vec<Option<Event>> = vec![None; log.len()];
    for r in deal.rows.iter().filter(|r| r.depth == 0) {
        let p = usize::from(r.ply);
        for (at, e) in [(p.checked_sub(2), r.history[0]), (p.checked_sub(1), r.history[1]), (Some(p), r.reply), (Some(p + 1), r.reply2)] {
            if let (Some(at), Some(e)) = (at, e)
                && at < witnessed.len()
            {
                witnessed[at] = Some(e);
            }
        }
    }
    let mut game = Referee::with_opening_scores(deal.seed, [0, 0]);
    let table = v2::Table::new(1 << 15);
    let mut tape = Tape::default();
    let mut keeps = [None; 2];
    let mut proofs = [0; 3];
    let mut steps = Vec::new();
    let (spread, certificate) = loop {
        let obs = game.observation(Seat::First);
        let turn = obs.public.turn;
        let ply = steps.len();
        if obs.public.terminal {
            break (obs.public.scores[0] - obs.public.scores[1], None);
        }
        let attempts = proofs[1] + proofs[2];
        if let Some(value) = proof(k, &table, &game, &mut proofs)? {
            break (value, Some(ply as u16));
        }
        ensure!(ply < log.len(), "replay ran past the recorded game");
        let view = View::of(&game.observation(seat(turn)));
        let solved = late_choice(k, l, &table, &view, obs.bag_size);
        let (action, score) = match (recorded(&log[ply]["played"])?, witnessed[ply], solved) {
            (Some(a), _, _) => (a, log[ply]["score"].as_i64().context("score")? as i32),
            (None, Some(e), solved) => {
                let a = match e.action {
                    PublicAction::Place(p) => Action::Place(p),
                    PublicAction::Pass => Action::Pass,
                    PublicAction::Exchange(_) => anyhow::bail!("late exchange is not replayable"),
                };
                ensure!(solved.is_none_or(|s| s == (a, e.score)), "late solver diverged at ply {ply}");
                (a, e.score)
            }
            (None, None, Some(s)) => s,
            (None, None, None) => anyhow::bail!("unrecorded action at ply {ply}"),
        };
        steps.push(Step {
            before: game.clone(),
            tape,
            keeps,
            action,
            score,
            unproved_empty: proofs[1] + proofs[2] > attempts,
        });
        let used = action.consumed();
        keeps[turn] = Some(std::array::from_fn(|i| view.rack[i] - used[i]));
        play(k, &mut game, action, score)?;
        tape.push(turn, action, score);
        let mover = game.observation(seat(turn));
        let drawn: u8 = mover.own.private_history.last().context("draw")?.drawn.iter().sum();
        ensure!(side.refill_counts.get(ply) == Some(&drawn), "refill trace differs at ply {ply}");
    };
    ensure!(steps.len() == log.len() && proofs == deal.proofs, "replay length or proof counts differ");
    let last = deal.rows.iter().rev().find(|r| r.depth == 0).context("no factual row")?;
    ensure!(
        last.proof_ply == certificate && oriented(spread, usize::from(last.ply + 1) % 2) == last.spread,
        "replayed settlement differs"
    );
    Ok(Replay {
        manifest,
        deal,
        side,
        turns,
        steps,
        end: game,
        end_tape: tape,
        certificate,
        spread,
    })
}
