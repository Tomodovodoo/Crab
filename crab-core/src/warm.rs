//! Whole-game warm-start shards. Each turn stores only its acting rack, public
//! counters and canonical action. Reconstruct the board once in game order.
use crate::{Rack, movegen::Action, referee};
use std::{
    fs::File,
    io::{self, BufReader, Read, Write},
    path::Path,
};

pub const MAGIC: &[u8; 8] = b"CRABWRM1";
pub const MIXED_MAGIC: &[u8; 8] = b"CRABWRM2";
pub const FORK_MAGIC: &[u8; 8] = b"CRABFRK1";
pub const KLV: u8 = 0;
pub const MACONDO: u8 = 1;
pub const MAGPIE: u8 = 2;
pub const MACONDO_BACKUP: u8 = 3;
pub const MAGPIE_BACKUP: u8 = 4;
pub const CRAB_V0_SEARCH: u8 = 5;
pub const CHECKPOINT_A: u8 = 6;
pub const CHECKPOINT_B: u8 = 7;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Turn {
    pub budget_worlds: u16,
    pub policy_eligible: bool,
    pub endgame_exact: bool,
    pub rack: Rack,
    pub bag: u8,
    pub scores: [i16; 2],
    pub scoreless: u8,
    pub action: Action,
    pub score: i16,
    pub policy: u8,
}
pub struct Game {
    pub seed: u64,
    pub leg: u8,
    pub split: u8,
    pub final_scores: [i16; 2],
    pub turns: Vec<Turn>,
}
pub struct Row {
    /// Sorted engine policy IDs (backup moves share their engine identity).
    pub budget_worlds: u16,
    pub policy_eligible: bool,
    pub endgame_exact: bool,
    pub fork_ply: Option<u16>,
    pub series: [u8; 2],
    pub seed: u64,
    pub leg: u8,
    pub ply: u16,
    pub split: u8,
    pub board: [u8; 225],
    pub rack: Rack,
    pub bag: u8,
    pub seat: u8,
    pub scores: [i16; 2],
    pub scoreless: u8,
    pub action: Action,
    pub score: i16,
    pub policy: u8,
    pub spread: i16,
    pub wdl: i8,
    pub next: Option<Action>,
}
impl Row {
    /// Spatial supervision for the following turn. None masks the loss for
    /// pass, exchange, and game end. The action kind remains available in next.
    pub fn next_squares(&self) -> Option<[bool; 225]> {
        placement_squares(self.next?)
    }
}
fn placement_squares(action: Action) -> Option<[bool; 225]> {
    let Action::Place(slots) = action else {
        return None;
    };
    let mut squares = [false; 225];
    for slot in slots.into_iter().take_while(|s| *s != 0) {
        squares[usize::from(slot >> 6) - 1] = true;
    }
    Some(squares)
}

fn invalid(s: &str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, s)
}
fn bytes<const N: usize>(r: &mut impl Read) -> io::Result<[u8; N]> {
    let mut b = [0; N];
    r.read_exact(&mut b)?;
    Ok(b)
}
fn number(r: &mut impl Read) -> io::Result<i16> {
    Ok(i16::from_le_bytes(bytes(r)?))
}
impl Game {
    pub fn write(&self, w: &mut impl Write) -> io::Result<()> {
        self.write_replay(w, None)
    }
    pub fn write_replay(&self, w: &mut impl Write, fork_ply: Option<u16>) -> io::Result<()> {
        self.write_version(w, fork_ply, false)
    }
    pub fn write_mixed(&self, w: &mut impl Write) -> io::Result<()> {
        self.write_version(w, None, true)
    }
    fn write_version(
        &self,
        w: &mut impl Write,
        fork_ply: Option<u16>,
        mixed: bool,
    ) -> io::Result<()> {
        w.write_all(&self.seed.to_le_bytes())?;
        w.write_all(&[self.leg, self.split])?;
        for n in self.final_scores {
            w.write_all(&n.to_le_bytes())?;
        }
        w.write_all(
            &u16::try_from(self.turns.len())
                .map_err(|_| invalid("too many plies"))?
                .to_le_bytes(),
        )?;
        if let Some(f) = fork_ply {
            w.write_all(&f.to_le_bytes())?;
        }
        for t in &self.turns {
            if mixed {
                w.write_all(&[3])?;
                w.write_all(&t.budget_worlds.to_le_bytes())?;
                w.write_all(&[u8::from(t.policy_eligible) | (u8::from(t.endgame_exact) << 1)])?;
            }
            w.write_all(&t.rack)?;
            w.write_all(&[t.bag, t.scoreless, t.policy])?;
            for n in [t.scores[0], t.scores[1], t.score] {
                w.write_all(&n.to_le_bytes())?;
            }
            match t.action {
                Action::Pass => w.write_all(&[0])?,
                Action::Exchange(tiles) => {
                    w.write_all(&[8])?;
                    w.write_all(&tiles)?;
                }
                Action::Place(slots) => {
                    let count = slots.iter().take_while(|&&s| s != 0).count();
                    w.write_all(&[count as u8])?;
                    for s in &slots[..count] {
                        w.write_all(&s.to_le_bytes())?;
                    }
                }
            }
        }
        Ok(())
    }
}
/// Read a shard of complete games. Next is absent on terminal turns. A pass
/// or exchange has no target squares; only Place contributes a spatial label.
pub fn read(path: &Path) -> io::Result<Vec<Row>> {
    Ok(read_replay(path)?
        .into_iter()
        .filter(|x| x.fork_ply.is_none_or(|f| x.ply > f))
        .collect())
}
fn read_replay(path: &Path) -> io::Result<Vec<Row>> {
    let mut r = BufReader::new(File::open(path)?);
    let magic = bytes::<8>(&mut r)?;
    if &magic != MAGIC && &magic != FORK_MAGIC && &magic != MIXED_MAGIC {
        return Err(invalid("invalid warm shard magic"));
    }
    let mut rows = Vec::<Row>::new();
    loop {
        let mut seed = [0; 8];
        if r.read(&mut seed[..1])? == 0 {
            break;
        }
        r.read_exact(&mut seed[1..])?;
        let seed = u64::from_le_bytes(seed);
        let [leg, split] = bytes(&mut r)?;
        let final_scores = [number(&mut r)?, number(&mut r)?];
        let plies = u16::from_le_bytes(bytes(&mut r)?);
        if leg > 1 || split > 2 || plies == 0 {
            return Err(invalid("invalid game header"));
        }
        let fork_ply = if &magic == FORK_MAGIC {
            let f = u16::from_le_bytes(bytes(&mut r)?);
            if f >= plies {
                return Err(invalid("invalid fork ply"));
            }
            Some(f)
        } else {
            None
        };
        let mut board = [0; 225];
        let start = rows.len();
        let mut players = [None; 2];
        for ply in 0..plies {
            let seat = (ply % 2) as u8;
            let (budget_worlds, flags) = if &magic == MIXED_MAGIC {
                let len = bytes::<1>(&mut r)?[0];
                if len < 3 {
                    return Err(invalid("short budget metadata"));
                }
                let budget = u16::from_le_bytes(bytes(&mut r)?);
                let flags = bytes::<1>(&mut r)?[0];
                let mut extension = [0; 252];
                r.read_exact(&mut extension[..usize::from(len - 3)])?;
                if flags & 1 != 0 && budget != 128 {
                    return Err(invalid("invalid policy budget"));
                }
                (budget, flags)
            } else {
                (0, 0)
            };
            let rack = bytes(&mut r)?;
            let [bag, scoreless, policy] = bytes(&mut r)?;
            let engine = match policy {
                MACONDO_BACKUP => MACONDO,
                MAGPIE_BACKUP => MAGPIE,
                KLV | MACONDO | MAGPIE | CRAB_V0_SEARCH | CHECKPOINT_A | CHECKPOINT_B => policy,
                _ => return Err(invalid("unknown behavior policy")),
            };
            if players[seat as usize]
                .replace(engine)
                .is_some_and(|prev| prev != engine)
            {
                return Err(invalid("engine changed midgame"));
            }
            let scores = [number(&mut r)?, number(&mut r)?];
            let score = number(&mut r)?;
            let action = match bytes::<1>(&mut r)?[0] {
                0 => Action::Pass,
                8 => Action::Exchange(bytes(&mut r)?),
                n @ 1..=7 => {
                    let mut slots = [0; 7];
                    for slot in &mut slots[..usize::from(n)] {
                        *slot = u16::from_le_bytes(bytes(&mut r)?);
                    }
                    Action::Place(slots)
                }
                _ => return Err(invalid("invalid action tag")),
            };
            if ply > 0 {
                rows.last_mut().unwrap().next = Some(action)
            }
            let spread = final_scores[seat as usize] - final_scores[1 - seat as usize];
            rows.push(Row {
                budget_worlds,
                policy_eligible: flags & 1 != 0,
                endgame_exact: flags & 2 != 0,
                fork_ply,
                series: [0; 2],
                seed,
                leg,
                ply,
                split,
                board,
                rack,
                bag,
                seat,
                scores,
                scoreless,
                action,
                score,
                policy,
                spread,
                wdl: spread.signum() as i8,
                next: None,
            });
            if let referee::Action::Place(ts) =
                referee::Action::try_from(action).map_err(invalid)?
            {
                for t in ts {
                    let cell = &mut board[usize::from(t.square)];
                    if *cell != 0 {
                        return Err(invalid("placement overlaps prior turn"));
                    }
                    *cell = (t.tile.letter + 1) | (u8::from(t.tile.blank) << 7);
                }
            }
        }
        let mut series = [
            players[0].ok_or_else(|| invalid("missing first seat"))?,
            players[1].ok_or_else(|| invalid("missing second seat"))?,
        ];
        series.sort_unstable();
        for row in &mut rows[start..] {
            row.series = series;
        }
    }
    Ok(rows)
}
/// The two self-play legs swap opening racks and use independent bag shuffles.
/// Native arena logs instead use the same referee seed and swap engine seats.
pub fn opening(seed: u64, leg: u8, paired_racks: bool) -> io::Result<referee::Referee> {
    let game = referee::Referee::new(seed);
    if !paired_racks || leg == 0 {
        return Ok(game);
    }
    let racks = [
        game.observation(crate::Seat::Second).own.rack,
        game.observation(crate::Seat::First).own.rack,
    ];
    referee::Referee::with_opening_racks(racks, seed ^ 0x91bb_c7e2_bf61_210f).map_err(invalid)
}

/// One observer's features and labels at the instant before a recorded move.
/// Never pass outcome, heatmap, policy ID or chosen action to the encoder.
pub struct ObserverRow {
    /// Sorted engine policy IDs (backup moves share their engine identity).
    pub budget_worlds: u16,
    pub policy_eligible: bool,
    pub endgame_exact: bool,
    pub fork_ply: Option<u16>,
    pub series: [u8; 2],
    pub seed: u64,
    pub leg: u8,
    pub ply: u16,
    pub split: u8,
    pub seat: u8,
    pub to_move: bool,
    pub board: [u8; 225],
    pub rack: Rack,
    pub unseen: Rack,
    pub bag: u8,
    pub opponent_rack_size: u8,
    pub scores: [i16; 2],
    pub scoreless: u8,
    pub spread: i16,
    pub wdl: i8,
    pub chosen: Option<(Action, i16)>,
    pub heatmap: Option<[bool; 225]>,
    pub policy: u8,
}
pub fn read_observers(path: &Path) -> io::Result<Vec<ObserverRow>> {
    let rows = read_replay(path)?;
    let mut observers = Vec::with_capacity(rows.len() * 2);
    for game in rows.chunk_by(|a, b| {
        (a.series, a.seed, a.leg, a.fork_ply) == (b.series, b.seed, b.leg, b.fork_ply)
    }) {
        let first = &game[0];
        let mut r = opening(first.seed, first.leg, first.policy == KLV)?;
        for x in game {
            let who = r.observation(crate::Seat::First).public.turn;
            let heatmap = placement_squares(x.action);
            for seat in 0..2 {
                let obs = r.observation(if seat == 0 {
                    crate::Seat::First
                } else {
                    crate::Seat::Second
                });
                let p = obs.public;
                let to_move = seat == who;
                let board = referee::scalar_board(&p.board);
                let scores = [p.scores[seat] as i16, p.scores[1 - seat] as i16];
                if p.terminal
                    || x.seat as usize != who
                    || x.board != board
                    || x.scoreless != p.scoreless
                    || x.bag as usize != obs.bag_size
                    || (to_move && (obs.own.rack != x.rack || scores != x.scores))
                {
                    return Err(invalid("shard disagrees with referee observation"));
                }
                let spread = if to_move { x.spread } else { -x.spread };
                if x.fork_ply.is_some_and(|f| x.ply <= f) {
                    continue;
                }
                observers.push(ObserverRow {
                    budget_worlds: x.budget_worlds,
                    policy_eligible: x.policy_eligible,
                    endgame_exact: x.endgame_exact,
                    fork_ply: x.fork_ply,
                    series: x.series,
                    seed: x.seed,
                    leg: x.leg,
                    ply: x.ply,
                    split: x.split,
                    seat: seat as u8,
                    to_move,
                    board,
                    rack: obs.own.rack,
                    unseen: obs.unseen,
                    bag: x.bag,
                    opponent_rack_size: obs.opponent_rack_size as u8,
                    scores,
                    scoreless: x.scoreless,
                    spread,
                    wdl: spread.signum() as i8,
                    chosen: to_move.then_some((x.action, x.score)),
                    heatmap,
                    policy: x.policy,
                });
            }
            let action = referee::Action::try_from(x.action).map_err(invalid)?;
            if r.play(action, |_| true).map_err(invalid)? != i32::from(x.score) {
                return Err(invalid("shard score disagrees with referee"));
            }
        }
        let p = r.observation(crate::Seat::First).public;
        if !p.terminal || p.scores[0] - p.scores[1] != i32::from(first.spread) {
            return Err(invalid("invalid terminal outcome"));
        }
    }
    Ok(observers)
}
