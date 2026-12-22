//! Recover the public board and the current rack from the old arena's
//! external-engine requests. Never sample a deal or read a hidden rack.
use super::*;
use crab_core::{
    Observation, Player, Rack,
    referee::{Action, Board, DISTRIBUTION, Draw, Placed, Public, PublicMove, Tile, score},
};

fn parse_board(s: &str) -> Result<Board> {
    let mut board = [None; 225];
    ensure!(s.split('/').count() == 15, "expected fifteen ranks");
    for (r, row) in s.split('/').enumerate() {
        let (mut c, mut space) = (0usize, 0usize);
        for b in row.bytes() {
            if b.is_ascii_digit() {
                space = space * 10 + usize::from(b - b'0');
                ensure!(space <= 15, "invalid CGP run");
            } else {
                c += space;
                space = 0;
                ensure!(c < 15 && b.is_ascii_alphabetic(), "invalid CGP tile");
                board[15 * r + c] = Some(Tile {
                    letter: b.to_ascii_uppercase() - b'A',
                    blank: b.is_ascii_lowercase(),
                });
                c += 1;
            }
        }
        ensure!(c + space == 15, "short or long rank");
    }
    Ok(board)
}

pub(super) struct Position {
    pub public: Public,
    own: Player<Vec<Draw>>,
    unseen: Rack,
    bag: usize,
}

impl Position {
    pub fn observation(&self) -> Observation<'_, Public, Vec<Draw>> {
        Observation {
            public: &self.public,
            own: &self.own,
            unseen: self.unseen,
            opponent_rack_size: self.unseen.iter().map(|&n| usize::from(n)).sum::<usize>()
                - self.bag,
            bag_size: self.bag,
        }
    }

    pub fn cgp(&self) -> String {
        cgp(&self.public, &rack(self.own.rack))
    }

    pub fn play(mut self, row: &str, lex: &Kwg) -> Result<Public> {
        let (action, points) = action(row, &self.public.board, false)?;
        let mv = match action {
            Action::Place(v) => {
                ensure!(
                    score(&self.public.board, &v, |w| lex.contains_word(w))
                        .map_err(anyhow::Error::msg)?
                        == points,
                    "wrong actor score"
                );
                for p in &v {
                    self.public.board[usize::from(p.square)] = Some(p.tile);
                }
                PublicMove::Place(v)
            }
            Action::Pass => PublicMove::Pass,
            Action::Exchange(r) => PublicMove::Exchange(r.iter().sum()),
        };
        self.public.scores[self.public.turn] += points;
        self.public.history.push((mv, points));
        self.public.turn ^= 1;
        self.public.scoreless = if points == 0 {
            self.public.scoreless + 1
        } else {
            0
        };
        Ok(self.public)
    }
}

/// For a previous 5- or 6-tile placement the wire can carry the prior
/// board and a public commit instead of the resulting position.
pub(super) fn decode(
    query: &str,
    bag: usize,
    leg: usize,
    previous: Option<Public>,
    lex: &Kwg,
) -> Result<Position> {
    let mut parts = query.split('|');
    let base = parts.next().context("missing CGP")?;
    let [board, racks, scores, zeros]: [&str; 4] = base
        .split_whitespace()
        .collect::<Vec<_>>()
        .try_into()
        .map_err(|_| anyhow!("invalid CGP"))?;
    let mut board = parse_board(board)?;
    let (a, b) = scores.split_once('/').context("scores")?;
    let mut points = [a.parse::<i32>()?, b.parse::<i32>()?];
    let mut scoreless = zeros.parse::<u8>()?;
    let (first, second) = racks.split_once('/').context("racks")?;
    let own = if let Some(play) = parts.next() {
        let own = parts.next().context("missing current rack")?;
        ensure!(
            parts.next().is_none() && second == own,
            "bad history request"
        );
        let (Action::Place(v), _) = action(&format!("{play} 0"), &board, false)? else {
            anyhow::bail!("expected a placement")
        };
        ensure!((5..=6).contains(&v.len()), "unexpected history length");
        let n = score(&board, &v, |w| lex.contains_word(w)).map_err(anyhow::Error::msg)?;
        for p in v {
            board[usize::from(p.square)] = Some(p.tile);
        }
        points = [points[1], points[0] + n];
        scoreless = if n == 0 { scoreless + 1 } else { 0 };
        own
    } else {
        ensure!(bag == 0 || second.is_empty(), "unexpected second rack");
        first
    };
    let own = crate::belief::parse_rack(own)?;
    ensure!(
        (1..=7).contains(&own.iter().sum::<u8>()),
        "bad current rack size"
    );
    let mut unseen = DISTRIBUTION;
    for tile in board.iter().flatten() {
        let i = if tile.blank {
            26
        } else {
            usize::from(tile.letter)
        };
        unseen[i] = unseen[i]
            .checked_sub(1)
            .context("invalid board inventory")?;
    }
    for (n, held) in unseen.iter_mut().zip(own) {
        *n = n.checked_sub(held).context("invalid rack")?;
    }
    let count = usize::from(unseen.iter().sum::<u8>());
    ensure!(
        if bag == 0 {
            (1..=7).contains(&count)
        } else {
            count == bag + 7
        },
        "wrong unseen inventory"
    );
    let mut public = Public {
        board,
        scores: if leg == 0 {
            points
        } else {
            [points[1], points[0]]
        },
        turn: leg,
        scoreless,
        terminal: false,
        history: vec![],
    };
    if previous.is_some() || leg == 1 {
        let prev = previous.unwrap_or_else(|| Public {
            board: [None; 225],
            scores: [0; 2],
            turn: 0,
            scoreless: 0,
            terminal: false,
            history: Vec::new(),
        });
        ensure!(
            prev.turn == 1 - leg && prev.scores[leg] == public.scores[leg],
            "seat or score changed"
        );
        let mut placed = Vec::new();
        for (i, (&old, &new)) in prev.board.iter().zip(&board).enumerate() {
            if old != new {
                ensure!(old.is_none(), "board lost a tile");
                placed.push(Placed {
                    square: i as u8,
                    tile: new.context("tile")?,
                });
            }
        }
        let delta = public.scores[1 - leg] - prev.scores[1 - leg];
        let last = if placed.is_empty() {
            ensure!(delta == 0, "points without a play");
            // A plain CGP omits exchanges and their size. Crab exchanges four
            // tiles in the median, which the rack model reads. The other
            // policies only consume the number of exchanges, which the pinned
            // record checks against the real public history.
            if bag >= 7 {
                PublicMove::Exchange(4)
            } else {
                PublicMove::Pass
            }
        } else {
            ensure!(
                score(&prev.board, &placed, |w| lex.contains_word(w))
                    .map_err(anyhow::Error::msg)?
                    == delta,
                "previous score mismatch"
            );
            PublicMove::Place(placed)
        };
        ensure!(
            scoreless == if delta == 0 { prev.scoreless + 1 } else { 0 },
            "scoreless count"
        );
        public.history = prev.history;
        public.history.push((last, delta));
    } else {
        ensure!(
            bag == 86 && board == [None; 225] && points == [0, 0] && scoreless == 0,
            "opening CGP"
        );
    }
    Ok(Position {
        public,
        own: Player {
            rack: own,
            private_history: vec![],
        },
        unseen,
        bag,
    })
}
