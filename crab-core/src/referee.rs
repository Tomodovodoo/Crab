use crate::{Observation, Player, Rack, Seat, World};

pub const VALUES: [u8; 27] = [
    1, 3, 3, 2, 1, 4, 2, 4, 1, 8, 5, 1, 3, 1, 1, 3, 10, 1, 1, 1, 1, 4, 4, 8, 4, 10, 0,
];
pub const DISTRIBUTION: Rack = [
    9, 2, 2, 4, 12, 2, 3, 2, 9, 1, 1, 4, 2, 6, 8, 2, 1, 6, 4, 6, 4, 2, 2, 1, 2, 1, 2,
];
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Tile {
    pub letter: u8,
    pub blank: bool,
}
impl Tile {
    fn physical(self) -> usize {
        if self.blank { 26 } else { self.letter as usize }
    }
}
pub type Board = [Option<Tile>; 225];
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Placed {
    pub square: u8,
    pub tile: Tile,
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Action {
    Place(Vec<Placed>),
    Exchange(Rack),
    Pass,
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum PublicMove {
    Place(Vec<Placed>),
    Exchange(u8),
    Pass,
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Public {
    pub board: Board,
    pub scores: [i32; 2],
    pub turn: usize,
    pub scoreless: u8,
    pub terminal: bool,
    pub history: Vec<(PublicMove, i32)>,
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Draw {
    pub drawn: Rack,
    pub exchanged: Rack,
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Referee {
    world: World<Public, Vec<Draw>>,
    rng: u64,
    undo: Vec<Undo>,
}
#[derive(Clone, Debug, PartialEq, Eq)]
struct Undo {
    bag: Vec<u8>,
    rack: Rack,
    scores: [i32; 2],
    scoreless: u8,
    rng: u64,
}

pub fn premium(square: u8) -> (u8, u8) {
    const PREMIUMS: [(u8, u8); 225] = {
        let mut table = [(1, 1); 225];
        let mut i = 0;
        while i < 225 {
            table[i] = premium_at(i as u8);
            i += 1;
        }
        table
    };
    PREMIUMS[usize::from(square)]
}

pub(crate) const fn premium_at(square: u8) -> (u8, u8) {
    let (r, c) = (square / 15, square % 15);
    let r = if r <= 7 { r } else { 14 - r };
    let c = if c <= 7 { c } else { 14 - c };
    match if r < c { (r, c) } else { (c, r) } {
        (0, 0) | (0, 7) => (1, 3),
        (1, 1) | (2, 2) | (3, 3) | (4, 4) | (7, 7) => (1, 2),
        (1, 5) | (5, 5) => (3, 1),
        (0, 3) | (2, 6) | (3, 7) | (6, 6) => (2, 1),
        _ => (1, 1),
    }
}
fn step(s: usize, vertical: bool, forward: bool) -> Option<usize> {
    let n = if vertical { s / 15 } else { s % 15 };
    let d = if vertical { 15 } else { 1 };
    if forward {
        (n < 14).then(|| s + d)
    } else {
        (n > 0).then(|| s - d)
    }
}
/// Returns raw points. The lexicon receives uppercase ASCII words.
pub fn score(
    board: &Board,
    tiles: &[Placed],
    valid: impl Fn(&[u8]) -> bool,
) -> Result<i32, &'static str> {
    if !(1..=7).contains(&tiles.len()) {
        return Err("placement size");
    }
    let mut after = *board;
    for p in tiles {
        let s = p.square as usize;
        if s >= 225 || p.tile.letter >= 26 || after[s].is_some() {
            return Err("invalid tile or occupied square");
        }
        after[s] = Some(p.tile);
    }
    let first = tiles[0].square as usize;
    let vertical = tiles.iter().all(|p| p.square as usize % 15 == first % 15);
    if !vertical && !tiles.iter().all(|p| p.square as usize / 15 == first / 15) {
        return Err("not collinear");
    }
    let empty = board.iter().all(Option::is_none);
    if empty && after[112].is_none() {
        return Err("missed center");
    }
    let mut connected = empty;
    let mut points = 0;
    let mut words = 0;
    for (s, v) in std::iter::once((first, vertical))
        .chain(tiles.iter().map(|p| (p.square as usize, !vertical)))
    {
        let mut start = s;
        while let Some(prev) = step(start, v, false).filter(|&i| after[i].is_some()) {
            start = prev;
        }
        let mut pos = Some(start);
        let mut word = Vec::new();
        let (mut sum, mut mult, mut fresh) = (0, 1, 0);
        while let Some(i) = pos {
            let Some(t) = after[i] else { break };
            word.push(b'A' + t.letter);
            let (l, w) = if board[i].is_none() {
                fresh += 1;
                premium(i as u8)
            } else {
                connected = true;
                (1, 1)
            };
            sum += i32::from(VALUES[t.physical()] * l);
            mult *= i32::from(w);
            pos = step(i, v, true);
        }
        if v == vertical && fresh != tiles.len() {
            return Err("gap");
        }
        if word.len() > 1 {
            if !valid(&word) {
                return Err("unknown word");
            }
            words += 1;
            points += sum * mult;
        }
    }
    if !connected || words == 0 {
        return Err("disconnected or no word");
    }
    Ok(points + if tiles.len() == 7 { 50 } else { 0 })
}
fn shuffle(bag: &mut [u8], rng: &mut u64) {
    for i in (1..bag.len()).rev() {
        let n = i as u64 + 1;
        let j = loop {
            *rng = rng.wrapping_add(0x9e3779b97f4a7c15);
            let mut z = *rng;
            z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
            z ^= z >> 31;
            if z >= n.wrapping_neg() % n {
                break (z % n) as usize;
            }
        };
        bag.swap(i, j);
    }
}
fn shuffled_bag(counts: Rack, seed: &mut u64) -> Vec<u8> {
    let mut bag = counts
        .into_iter()
        .enumerate()
        .flat_map(|(i, n)| std::iter::repeat_n(i as u8, n as usize))
        .collect::<Vec<_>>();
    shuffle(&mut bag, seed);
    bag
}

/// The referee's physical bag on its own: the deal, the draws and the exchange
/// returns of a game from `seed`, in the same order. For offline replay of
/// recorded games, and the bag of a game in the console. No player receives it.
#[derive(Clone, Debug)]
pub struct BagReplay {
    bag: Vec<u8>,
    rng: u64,
}

impl BagReplay {
    /// Replay a sampled hidden deal offline. Draw the opponent rack first,
    /// as in `Referee::sample_hidden`. No state from a live game is exposed.
    pub fn from_unseen(unseen: Rack, mut seed: u64) -> Self {
        let bag = shuffled_bag(unseen, &mut seed);
        Self { bag, rng: seed }
    }

    /// The shuffled bag after both opening racks, First then Second.
    pub fn new(mut seed: u64) -> (Self, [Rack; 2]) {
        let mut bag = shuffled_bag(DISTRIBUTION, &mut seed);
        let racks = std::array::from_fn(|_| {
            let mut rack = [0; 27];
            for _ in 0..7 {
                rack[bag.pop().unwrap() as usize] += 1;
            }
            rack
        });
        (Self { bag, rng: seed }, racks)
    }

    /// Undrawn tiles. The next draw takes the last one.
    pub fn tiles(&self) -> &[u8] {
        &self.bag
    }

    pub fn draw(&mut self, n: usize) -> Rack {
        let mut drawn = [0; 27];
        for _ in 0..n {
            if let Some(k) = self.bag.pop() {
                drawn[k as usize] += 1;
            }
        }
        drawn
    }

    /// Return exchanged tiles after the replacement draw, then shuffle.
    pub fn put_back(&mut self, exchanged: &Rack) {
        for (k, &n) in exchanged.iter().enumerate() {
            self.bag.extend(std::iter::repeat_n(k as u8, n as usize));
        }
        shuffle(&mut self.bag, &mut self.rng);
    }

    /// The same fork as `Referee::reshuffle_remaining_bag`.
    pub fn reshuffle(&mut self, seed: u64) {
        self.rng = seed;
        shuffle(&mut self.bag, &mut self.rng);
    }
}

impl Referee {
    /// Fork the remaining draw stream without changing either rack or the public position.
    pub fn reshuffle_remaining_bag(&mut self, seed: u64) {
        self.rng = seed;
        shuffle(&mut self.world.bag, &mut self.rng);
        self.undo.clear();
    }

    /// Opening score offsets are public for the entire handicap game.
    pub fn with_opening_scores(seed: u64, scores: [i32; 2]) -> Self {
        let mut game = Self::new(seed);
        game.world.public.scores = scores;
        game
    }

    /// Resume a physical rollout at its cutoff, retaining both refilled racks
    /// and the exact bag order. Only the referee owns this private state.
    #[cfg(feature = "joint-leaf")]
    pub(crate) fn from_rollout(public: Public, racks: [Rack; 2], bag: Vec<u8>, rng: u64) -> Self {
        Self {
            world: World {
                public,
                players: racks.map(|rack| Player {
                    rack,
                    private_history: Vec::new(),
                }),
                bag,
            },
            rng,
            undo: Vec::new(),
        }
    }

    pub fn new(mut seed: u64) -> Self {
        let mut bag = shuffled_bag(DISTRIBUTION, &mut seed);
        let racks = std::array::from_fn(|_| {
            let mut rack = [0; 27];
            for _ in 0..7 {
                rack[bag.pop().unwrap() as usize] += 1;
            }
            rack
        });
        Self::opening(racks, bag, seed)
    }

    /// Deals the supplied seven-tile racks to First and Second, then shuffles
    /// the remaining 86 physical tiles with the supplied seed.
    pub fn with_opening_racks(racks: [Rack; 2], mut seed: u64) -> Result<Self, &'static str> {
        let mut remaining = DISTRIBUTION;
        for rack in &racks {
            if rack.iter().map(|&n| usize::from(n)).sum::<usize>() != 7 {
                return Err("opening rack must contain seven tiles");
            }
            for (count, &used) in remaining.iter_mut().zip(rack) {
                *count = count
                    .checked_sub(used)
                    .ok_or("opening racks exceed tile distribution")?;
            }
        }
        let bag = shuffled_bag(remaining, &mut seed);
        Ok(Self::opening(racks, bag, seed))
    }

    /// Sample a joint opponent rack and ordered bag from the acting seat's
    /// information. Clones share the same bag order and exchange RNG state.
    pub fn sample_hidden(
        public: &Public,
        own: Rack,
        bag_size: usize,
        mut seed: u64,
    ) -> Result<Self, &'static str> {
        if public.turn > 1
            || public.terminal
            || own.iter().map(|&n| usize::from(n)).sum::<usize>() > 7
        {
            return Err("invalid acting position");
        }
        let mut unseen = DISTRIBUTION;
        for tile in public.board.iter().flatten() {
            if tile.letter >= 26 {
                return Err("invalid board letter");
            }
            let n = &mut unseen[tile.physical()];
            *n = n.checked_sub(1).ok_or("invalid board inventory")?;
        }
        for (n, held) in unseen.iter_mut().zip(own) {
            *n = n.checked_sub(held).ok_or("invalid rack inventory")?;
        }
        let mut bag = shuffled_bag(unseen, &mut seed);
        let size = bag
            .len()
            .checked_sub(bag_size)
            .ok_or("impossible bag size")?;
        if size > 7 {
            return Err("impossible opponent rack size");
        }
        let mut racks = [[0; 27]; 2];
        racks[public.turn] = own;
        for tile in bag.drain(bag_size..) {
            racks[1 - public.turn][tile as usize] += 1;
        }
        Ok(Self {
            world: World {
                public: public.clone(),
                players: racks.map(|rack| Player {
                    rack,
                    private_history: Vec::new(),
                }),
                bag,
            },
            rng: seed,
            undo: Vec::new(),
        })
    }

    fn opening(racks: [Rack; 2], bag: Vec<u8>, seed: u64) -> Self {
        let players = racks.map(|rack| Player {
            rack,
            private_history: vec![Draw {
                drawn: rack,
                exchanged: [0; 27],
            }],
        });
        Self {
            world: World {
                bag,
                players,
                public: Public {
                    board: [None; 225],
                    scores: [0; 2],
                    turn: 0,
                    scoreless: 0,
                    terminal: false,
                    history: vec![],
                },
            },
            rng: seed,
            undo: vec![],
        }
    }
    pub fn observation(&self, seat: Seat) -> Observation<'_, Public, Vec<Draw>> {
        self.world.observation(seat)
    }
    pub fn play(
        &mut self,
        action: Action,
        valid: impl Fn(&[u8]) -> bool,
    ) -> Result<i32, &'static str> {
        let p = &mut self.world.public;
        if p.terminal {
            return Err("game over");
        }
        let i = p.turn;
        let rack = &mut self.world.players[i].rack;
        let mut used = [0; 27];
        let mut exchanged = [0; 27];
        let (event, points) = match action {
            Action::Pass => (PublicMove::Pass, 0),
            Action::Exchange(x) => {
                let n = x.iter().map(|&k| usize::from(k)).sum::<usize>();
                if self.world.bag.len() < 7 || !(1..=7).contains(&n) {
                    return Err("illegal exchange");
                }
                used = x;
                exchanged = x;
                (PublicMove::Exchange(n as u8), 0)
            }
            Action::Place(ts) => {
                let points = score(&p.board, &ts, valid)?;
                for t in &ts {
                    used[t.tile.physical()] += 1
                }
                (PublicMove::Place(ts), points)
            }
        };
        if (0..27).any(|k| used[k] > rack[k]) {
            return Err("rack lacks tile");
        }
        self.undo.push(Undo {
            bag: self.world.bag.clone(),
            rack: *rack,
            scores: p.scores,
            scoreless: p.scoreless,
            rng: self.rng,
        });
        if let PublicMove::Place(ts) = &event {
            for t in ts {
                p.board[t.square as usize] = Some(t.tile)
            }
        }
        let mut drawn = [0; 27];
        for (k, &n) in used.iter().enumerate() {
            rack[k] -= n;
        }
        for _ in 0..used.iter().sum::<u8>() {
            if let Some(k) = self.world.bag.pop() {
                rack[k as usize] += 1;
                drawn[k as usize] += 1;
            }
        }
        if matches!(event, PublicMove::Exchange(_)) {
            for (k, &n) in exchanged.iter().enumerate() {
                self.world
                    .bag
                    .extend(std::iter::repeat_n(k as u8, n as usize));
            }
            shuffle(&mut self.world.bag, &mut self.rng);
        }
        self.world.players[i]
            .private_history
            .push(Draw { drawn, exchanged });
        p.scores[i] += points;
        p.scoreless = if points == 0 { p.scoreless + 1 } else { 0 };
        let out = self.world.players[i].rack == [0; 27];
        p.terminal = out || p.scoreless == 6;
        if p.terminal {
            for (j, player) in self.world.players.iter().enumerate() {
                let leave: i32 = player
                    .rack
                    .iter()
                    .zip(VALUES)
                    .map(|(&n, v)| i32::from(n) * i32::from(v))
                    .sum();
                p.scores[j] -= leave;
                if out {
                    p.scores[i] += leave;
                }
            }
        }
        p.history.push((event, points));
        p.turn = 1 - i;
        Ok(points)
    }
    pub fn unplay(&mut self) -> bool {
        let Some(u) = self.undo.pop() else {
            return false;
        };
        let p = &mut self.world.public;
        if let PublicMove::Place(ts) = p.history.pop().unwrap().0 {
            for t in ts {
                p.board[t.square as usize] = None;
            }
        }
        p.turn = 1 - p.turn;
        p.terminal = false;
        p.scores = u.scores;
        p.scoreless = u.scoreless;
        self.rng = u.rng;
        self.world.bag = u.bag;
        let player = &mut self.world.players[p.turn];
        player.rack = u.rack;
        player.private_history.pop();
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn put(square: u8, letter: u8) -> Placed {
        Placed {
            square,
            tile: Tile {
                letter: letter.to_ascii_uppercase() - b'A',
                blank: letter.is_ascii_lowercase(),
            },
        }
    }
    #[test]
    fn scoring() {
        let mut b = [None; 225];
        let bingo: Vec<_> = b"READING"
            .iter()
            .enumerate()
            .map(|(i, &c)| put(109 + i as u8, c))
            .collect();
        assert_eq!(score(&b, &bingo, |w| w == b"READING"), Ok(68));
        // At (6,6) the T earns double letter in both AT and IT.
        b[95] = Some(put(95, b'a').tile);
        b[81] = Some(put(81, b'I').tile);
        assert_eq!(
            score(&b, &[put(96, b'T')], |w| w == b"AT" || w == b"IT"),
            Ok(5)
        );
        assert!(score(&b, &[put(96, b'T')], |w| w == b"AT").is_err());
        assert_eq!(
            score(&[None; 225], &[put(112, b'a'), put(113, b't')], |w| w
                == b"AT"),
            Ok(0)
        );

        // Merged case: terminal_adjustments
        {
                let mut game = Referee::new(1);
                game.world.bag.clear();
                game.world.players[0].rack = [0; 27];
                game.world.players[0].rack[26] = 2;
                game.world.players[1].rack = [0; 27];
                game.world.players[1].rack[16] = 1;
                let mut stalled = game.clone();
                stalled.world.players[0].rack[25] = 1;
                for _ in 0..5 {
                    stalled.play(Action::Pass, |_| false).unwrap();
                }
                // Seat two spends both blanks on turn six and retains Z.
                stalled.world.players.swap(0, 1);
                let zero = Action::Place(vec![put(112, b'a'), put(113, b't')]);
                assert_eq!(stalled.play(zero.clone(), |w| w == b"AT"), Ok(0));
                assert!(stalled.world.public.terminal);
                assert_eq!(stalled.world.public.scores, [-10, -10]);
                let before = game.clone();
                assert_eq!(game.play(zero, |w| w == b"AT"), Ok(0));
                assert_eq!(game.world.public.scores, [10, -10]);
                assert!(game.unplay());
                assert_eq!(game, before);
        }

        // Merged case: exchange_boundary_and_draw_order
        {
                let mut g = Referee::new(3);
                g.world.bag = vec![4; 6];
                let mut discarded = [0; 27];
                discarded[0] = 7;
                g.world.players[0].rack = discarded;
                let before = g.clone();
                assert!(g.play(Action::Exchange(discarded), |_| false).is_err());
                assert_eq!(g, before);
                g.world.bag.push(4);
                assert_eq!(g.play(Action::Exchange(discarded), |_| false), Ok(0));
                assert_eq!(g.world.players[0].rack[4], 7);
                assert_eq!(g.world.bag, vec![0; 7]);
                assert_eq!(g.world.public.history, vec![(PublicMove::Exchange(7), 0)]);
        }

    }
    #[test]
    fn transcript_replay() {
        let seed = (0..10000)
            .find(|&s| {
                let g = Referee::new(s);
                let r = g.world.players[0].rack;
                r[0] > 0 && r[19] > 0 && g.world.players[1].rack[2] > 0
            })
            .unwrap();
        let start = Referee::new(seed);
        let mut exchange = [0; 27];
        exchange[2] = 1;
        let moves = [
            Action::Place(vec![put(112, b'A'), put(113, b'T')]),
            Action::Exchange(exchange),
            Action::Pass,
            Action::Pass,
            Action::Pass,
            Action::Pass,
            Action::Pass,
        ];
        let run = |g: &mut Referee| {
            for (a, s) in moves.iter().zip([4, 0, 0, 0, 0, 0, 0]) {
                assert_eq!(g.play(a.clone(), |w| w == b"AT"), Ok(s));
            }
        };
        let mut game = start.clone();
        run(&mut game);
        assert!(game.world.public.terminal);
        let end = game.clone();
        for _ in &moves {
            assert!(game.unplay())
        }
        assert_eq!(game, start);
        run(&mut game);
        assert_eq!(game, end);

        // Merged case: checked_opening
        {
                let mut rack = [0; 27];
                rack[4] = 6;
                rack[26] = 1;
                let racks = [rack; 2];
                let game = Referee::with_opening_racks(racks, 42).unwrap();
                assert_eq!(game, Referee::with_opening_racks(racks, 42).unwrap());
                let obs = game.observation(Seat::Second);
                assert_eq!(obs.bag_size, 86);
                assert_eq!(obs.own.private_history[0].drawn, rack);
                for i in 0..27 {
                    assert_eq!(obs.unseen[i] + rack[i], DISTRIBUTION[i]);
                }
                rack[4] = 5;
                assert!(Referee::with_opening_racks([rack; 2], 42).is_err());
                rack[26] = 2;
                assert!(Referee::with_opening_racks([rack; 2], 42).is_err());
        }

    }
}

/// Converts a public referee board into the scalar generator's row-major bytes.
pub fn scalar_board(board: &Board) -> [u8; 225] {
    board.map(|cell| cell.map_or(0, |t| (t.letter + 1) | ((t.blank as u8) << 7)))
}

impl TryFrom<crate::movegen::Action> for Action {
    type Error = &'static str;
    fn try_from(action: crate::movegen::Action) -> Result<Self, Self::Error> {
        use crate::movegen::Action as Scalar;
        Ok(match action {
            Scalar::Exchange(rack) => Action::Exchange(rack),
            Scalar::Pass => Action::Pass,
            Scalar::Place(slots) => {
                let mut placed = Vec::new();
                let mut previous = 0;
                for slot in slots {
                    if slot == 0 {
                        previous = u16::MAX;
                        continue;
                    }
                    let index = slot >> 6;
                    let letter = (slot & 31) as u8;
                    if index <= previous || index > 225 || letter >= 26 {
                        return Err("invalid packed placement");
                    }
                    previous = index;
                    placed.push(Placed {
                        square: (index - 1) as u8,
                        tile: Tile {
                            letter,
                            blank: slot & 32 != 0,
                        },
                    });
                }
                if placed.is_empty() {
                    return Err("empty packed placement");
                }
                Action::Place(placed)
            }
        })
    }
}

#[cfg(test)]
mod scalar_replay {
    use super::*;
    use crate::movegen::{Kwg, generate};
    #[test]
    #[ignore = "requires CRAB_KWG pointing to NWL23.kwg"]
    fn recorded_gaby_fugue() {
        let kwg = Kwg::from_bytes(&std::fs::read(std::env::var_os("CRAB_KWG").unwrap()).unwrap())
            .unwrap();
        // cross-tables:55256. Recorded opening racks and plays. The refill order is seeded.
        let racks = [b"ABGNNSY", b"AEFHUUY"].map(|letters| {
            let mut rack = [0; 27];
            for &letter in letters {
                rack[(letter - b'A') as usize] += 1;
            }
            rack
        });
        let mut game = Referee::with_opening_racks(racks, 1).unwrap();
        for (squares, letters, expected) in [
            ([97, 112, 127, 142], b"GABY", 20),
            ([95, 96, 98, 99], b"FUUE", 11),
        ] {
            let obs = game.observation(if game.world.public.turn == 0 {
                Seat::First
            } else {
                Seat::Second
            });
            let target = Action::Place(
                squares
                    .into_iter()
                    .zip(letters)
                    .map(|(square, &letter)| Placed {
                        square,
                        tile: Tile {
                            letter: letter - b'A',
                            blank: false,
                        },
                    })
                    .collect(),
            );
            let mut found = false;
            for row in generate(
                &kwg,
                &scalar_board(&obs.public.board),
                &[obs.own.rack],
                obs.bag_size,
            ) {
                let action = Action::try_from(row.action).unwrap();
                if let Action::Place(ts) = &action {
                    assert_eq!(
                        score(&obs.public.board, ts, |w| kwg.contains_word(w)),
                        Ok(row.score)
                    );
                }
                if action == target {
                    assert_eq!(row.score, expected);
                    found = true;
                }
            }
            assert!(found);
            assert_eq!(game.play(target, |w| kwg.contains_word(w)), Ok(expected));
        }
        assert_eq!(game.world.public.scores, [20, 11]);
    }
}
