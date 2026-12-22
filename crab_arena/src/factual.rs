use anyhow::{Context, Result, ensure};
use crab_core::{Rack, movegen::Action, referee, warm::ObserverRow};
use serde_json::Value;
use sha2::{Digest, Sha256};
use std::{
    fs,
    io::{BufReader, Read},
    path::Path,
};

pub const WIDTH: usize = 337;
pub const SCHEMA: &str = "dual-root-factual-v1";
pub const GRAPH: &str = "950492fe8d4c75ad5e595c756d10c5ec671a711fe5b21a5dd05eef63b21d688f";

pub fn digest(path: &Path) -> Result<String> {
    let mut h = Sha256::new();
    std::io::copy(&mut fs::File::open(path)?, &mut h)?;
    Ok(format!("{:x}", h.finalize()))
}

/// Hash the complete pre-action observation, folded across transposition.
pub fn identity(
    board: &[u8; 225],
    rack: &Rack,
    scores: [i16; 2],
    bag: u8,
    scoreless: u8,
) -> [u8; 32] {
    let transpose = std::array::from_fn(|i| board[(i % 15) * 15 + i / 15]);
    let mut h = Sha256::new();
    h.update(board.min(&transpose));
    h.update(rack);
    for s in scores {
        h.update(s.to_le_bytes());
    }
    h.update([bag, scoreless]);
    h.finalize().into()
}

pub struct Input {
    pub board: [u8; 225],
    pub rack: Rack,
    pub unseen: Rack,
    pub bag: u8,
    pub opponent_count: u8,
    pub scoreless: u8,
    pub scores: [i16; 2],
}
pub struct Record {
    pub input: Input,
    pub played: Action,
    pub score: i16,
    pub spread: i16,
    pub wdl: i8,
    pub eligible: bool,
    pub seed: u64,
    pub ply: u16,
    pub leg: u8,
    pub seat: u8,
    pub policy: u8,
    pub source: u32,
}
impl Input {
    pub fn identity(&self) -> [u8; 32] {
        identity(
            &self.board,
            &self.rack,
            self.scores,
            self.bag,
            self.scoreless,
        )
    }

    pub fn view(&self) -> crab_core::player::View {
        crab_core::player::View {
            board: self.board,
            rack: self.rack,
            unseen: self.unseen,
            opponent_rack_size: self.opponent_count.into(),
            scores: self.scores.map(i32::from),
            scoreless: self.scoreless,
            last: None,
        }
    }

    /// Only the post-action information the mover knows before drawing.
    pub fn after(&self, played: Action) -> Result<([u8; 225], Rack)> {
        let mut board = self.board;
        let mut kept = self.rack;
        match referee::Action::try_from(played).map_err(anyhow::Error::msg)? {
            referee::Action::Place(ts) => {
                for t in ts {
                    let sq = usize::from(t.square);
                    ensure!(board[sq] == 0);
                    board[sq] = (t.tile.letter + 1) | (u8::from(t.tile.blank) << 7);
                    let c = &mut kept[if t.tile.blank {
                        26
                    } else {
                        usize::from(t.tile.letter)
                    }];
                    *c = c.checked_sub(1).context("tile absent")?;
                }
            }
            referee::Action::Exchange(x) => {
                for (n, c) in kept.iter_mut().zip(x) {
                    *n = n.checked_sub(c).context("exchange absent")?;
                }
            }
            referee::Action::Pass => {}
        }
        Ok((board, kept))
    }
}
pub fn encode(r: &ObserverRow, source: u32) -> Result<[u8; WIDTH]> {
    ensure!(r.to_move && r.fork_ply.is_none());
    let (played, score) = r.chosen.context("missing played move")?;
    let mut b = [0; WIDTH];
    b[..225].copy_from_slice(&r.board);
    b[225..252].copy_from_slice(&r.rack);
    b[252..279].copy_from_slice(&r.unseen);
    b[279..282].copy_from_slice(&[r.bag, r.opponent_rack_size, r.scoreless]);
    for (dst, n) in b[282..290]
        .chunks_exact_mut(2)
        .zip([r.scores[0], r.scores[1], score, r.spread])
    {
        dst.copy_from_slice(&n.to_le_bytes());
    }
    b[290] = r.wdl as u8;
    b[291] = u8::from(r.policy_eligible);
    match played {
        Action::Pass => {}
        Action::Exchange(x) => {
            b[292] = 2;
            b[293..320].copy_from_slice(&x);
        }
        Action::Place(x) => {
            b[292] = 1;
            for (dst, s) in b[293..307].chunks_exact_mut(2).zip(x) {
                dst.copy_from_slice(&s.to_le_bytes());
            }
        }
    }
    b[320..328].copy_from_slice(&r.seed.to_le_bytes());
    b[328..330].copy_from_slice(&r.ply.to_le_bytes());
    b[330..333].copy_from_slice(&[r.leg, r.seat, r.policy]);
    b[333..].copy_from_slice(&source.to_le_bytes());
    Ok(b)
}
pub fn decode(b: &[u8; WIDTH]) -> Result<Record> {
    let i16at = |i: usize| i16::from_le_bytes([b[i], b[i + 1]]);
    let played = match b[292] {
        0 => Action::Pass,
        1 => Action::Place(std::array::from_fn(|i| {
            u16::from_le_bytes([b[293 + 2 * i], b[294 + 2 * i]])
        })),
        2 => Action::Exchange(b[293..320].try_into()?),
        _ => anyhow::bail!("bad action tag"),
    };
    let spread = i16at(288);
    ensure!(b[291] <= 1 && b[290] as i8 == spread.signum() as i8);
    Ok(Record {
        input: Input {
            board: b[..225].try_into()?,
            rack: b[225..252].try_into()?,
            unseen: b[252..279].try_into()?,
            bag: b[279],
            opponent_count: b[280],
            scoreless: b[281],
            scores: [i16at(282), i16at(284)],
        },
        played,
        score: i16at(286),
        spread,
        wdl: b[290] as i8,
        eligible: b[291] == 1,
        seed: u64::from_le_bytes(b[320..328].try_into()?),
        ply: u16::from_le_bytes(b[328..330].try_into()?),
        leg: b[330],
        seat: b[331],
        policy: b[332],
        source: u32::from_le_bytes(b[333..].try_into()?),
    })
}
/// Verify the complete partition before exposing any record.
pub fn read(dir: &Path, split: &str, mut f: impl FnMut(Record) -> Result<()>) -> Result<()> {
    ensure!(matches!(split, "train" | "dev"));
    let manifest: Value = serde_json::from_slice(&fs::read(dir.join("manifest.json"))?)?;
    ensure!(manifest["schema"] == SCHEMA && manifest["width"] == WIDTH && manifest["kwg"] == GRAPH);
    let p = &manifest[split];
    let path = dir.join(format!("{split}.rows"));
    let n = p["rows"].as_u64().context("rows")?;
    ensure!(
        digest(&path)? == p["sha256"]
            && fs::metadata(&path)?.len() == n.checked_mul(WIDTH as u64).context("length")?
    );
    let mut reader = BufReader::new(fs::File::open(path)?);
    let mut b = [0; WIDTH];
    for _ in 0..n {
        reader.read_exact(&mut b)?;
        let r = decode(&b)?;
        ensure!(if split == "train" {
            r.seed % 10 < 8
        } else {
            r.seed % 10 == 8
        });
        f(r)?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn assigned_blank_and_exchange_keep_only_known_tiles() {
        let mut v = Input {
            board: [0; 225],
            rack: [0; 27],
            unseen: [0; 27],
            bag: 20,
            opponent_count: 7,
            scoreless: 0,
            scores: [102, 95],
        };
        v.rack[0] = 1;
        v.rack[26] = 1;
        let a = Action::Place([((112 + 1) << 6) | 32 | 25, 0, 0, 0, 0, 0, 0]);
        let (board, kept) = v.after(a).unwrap();
        assert_eq!(board[112], 128 | 26);
        assert_eq!(kept[26], 0);
        assert_eq!(kept[0], 1);
        let mut x = [0; 27];
        x[0] = 1;
        let (b, k) = v.after(Action::Exchange(x)).unwrap();
        assert_eq!(b, v.board);
        assert_eq!(k[0], 0);
        assert_eq!(k[26], 1);
        assert_eq!(v.rack[26], 1);
        let mut board2 = board;
        board2[14] = 3;
        let trans = std::array::from_fn(|i| board2[(i % 15) * 15 + i / 15]);
        assert_eq!(
            identity(&board2, &kept, v.scores, 20, 0),
            identity(&trans, &kept, v.scores, 20, 0)
        );
        board2[112] = 26;
        assert_ne!(
            identity(&board2, &kept, v.scores, 20, 0),
            identity(&trans, &kept, v.scores, 20, 0)
        );
    }
    #[test]
    fn replay_six_scoreless_turns_masks_legacy_and_checks_settlement() -> Result<()> {
        use crab_core::{Seat, warm};
        let seed = 1234;
        let mut g = warm::opening(seed, 0, false)?;
        let mut turns = vec![];
        for i in 0..6 {
            let seat = if i % 2 == 0 {
                Seat::First
            } else {
                Seat::Second
            };
            let o = g.observation(seat);
            let s = o.public.turn;
            turns.push(warm::Turn {
                budget_worlds: 0,
                policy_eligible: false,
                endgame_exact: false,
                rack: o.own.rack,
                bag: o.bag_size.try_into()?,
                scores: [o.public.scores[s] as i16, o.public.scores[s ^ 1] as i16],
                scoreless: i,
                action: Action::Pass,
                score: 0,
                policy: warm::CHECKPOINT_A,
            });
            g.play(referee::Action::Pass, |_| true).unwrap();
        }
        let p = g.observation(Seat::First).public;
        assert!(p.terminal);
        assert!(p.scores.iter().all(|s| *s < 0));
        let mut game = warm::Game {
            seed,
            leg: 0,
            split: 0,
            final_scores: p.scores.map(|s| s as i16),
            turns,
        };
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("game");
        let write = |g: &warm::Game| -> Result<()> {
            use std::io::Write;
            let mut file = fs::File::create(&path)?;
            file.write_all(warm::MAGIC)?;
            g.write(&mut file)?;
            Ok(())
        };
        write(&game)?;
        let rows = warm::read_observers(&path)?;
        let r = rows.iter().filter(|r| r.to_move).last().unwrap();
        let rec = decode(&encode(r, 0)?)?;
        assert_eq!(rec.spread, game.final_scores[1] - game.final_scores[0]);
        assert!(!rec.eligible);
        assert_eq!(rec.input.scoreless, 5);
        game.final_scores[0] += 3;
        write(&game)?;
        assert!(warm::read_observers(&path).is_err());
        Ok(())
    }
}
