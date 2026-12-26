//! One world of an analysis: a root move played on, and what better play
//! would change in it.
use super::{Care, FEW, MIDGAME_PLIES, Rule, SEVEN, Searched, cap, ending, mix};
use crate::{
    Rack,
    belief::{self, LastMove, LeaveModel, Seen, multiset, racknet},
    klv::Klv,
    lanes::LaneSet,
    movegen::{Action, Kwg, Prepared, words},
    player::{
        DrawBag, Rng, State, View, count,
        match_expectation,
        plystats::Trace,
        pre_endgame::state::{Finder, Ground, Statics, Tiles},
    },
};
use std::{
    sync::atomic::{AtomicBool, AtomicU64, Ordering},
    time::Instant,
};

/// When a playout must end: its world is then dropped.
#[derive(Clone, Copy)]
pub(super) struct Until<'a> {
    pub stop: &'a AtomicBool,
    /// The search itself has ended.
    pub home: &'a AtomicBool,
    pub deadline: Instant,
}

impl Until<'_> {
    pub fn over(&self) -> bool {
        self.stop.load(Ordering::Relaxed) || self.home.load(Ordering::Relaxed) || Instant::now() >= self.deadline
    }
}

/// What a level says of one move in one world, for the root mover: its value
/// at the first level, and at every other what the level adds.
#[derive(Default)]
pub(super) struct Outcome {
    pub mp: f64,
    pub spread: f64,
    /// It reached an empty bag to be solved, and the result was proved.
    pub endgame: bool,
    pub proved: bool,
    /// The first level's plies.
    pub trace: Trace,
}

/// Static moves (20 to 45 us each) that take as long as one endgame node.
const NODE: f64 = 0.4;
/// A line's first replies are searched, as many as [`Searched`] says for the
/// root, and those from this many tiles down, by [`Rule::Late`]. In between a
/// light search gains 0.3 to 0.5 points of 100 on the static reply, as it does
/// with 15 to 29 tiles left (57 recorded positions, 24 December 2026).
pub(super) const LATE: usize = 7;

/// Match points static equity promises each move: `margin` is the mover's
/// lead, `equity` each move's score plus leave. Over 192 recorded roots the
/// searched gaps between moves were about 0.9 times the curve's at bags 15
/// and up, and 1.1 times at 8 to 14.
pub(super) fn static_values(margin: i32, bag: usize, equity: impl Iterator<Item = f32>) -> Vec<f64> {
    equity
        .map(|e| match_expectation::win(f64::from(margin) + f64::from(e), bag.max(1), 1, false))
        .collect()
}

/// How far six-ply rollouts stray from static equity's ranking, in match
/// points in an even game: the review's residuals (0.020 at bags 31 and up,
/// 0.031 at 15 to 30) widened by half, and guesses in line with them below.
pub(super) fn static_spread(bag: usize) -> f64 {
    match bag {
        31.. => 0.03,
        15..=30 => 0.045,
        8..=14 => 0.055,
        _ => 0.08,
    }
}

/// How much of an even game's uncertainty is left at a winning chance `p`:
/// match-point errors shrink toward a decided game.
pub(super) fn scale(p: f64) -> f64 {
    (4. * p * (1. - p)).clamp(0.05, 1.)
}

/// What the opponent makes of a root move: draws of the tiles the mover kept,
/// by the rack model that reads opponents' moves for us. Its first reply is
/// chosen against racks that hold them.
pub(super) struct Guess(Vec<Rack>);

impl Guess {
    const DRAWS: usize = 256;

    pub fn of(kwg: &Kwg, klv: &Klv, view: &View, action: Action) -> Self {
        let none = Self(Vec::new());
        let bag = count(&view.unseen) - view.opponent_rack_size;
        let seen = match action {
            Action::Place(_) => Seen::Place(action, action.consumed()),
            Action::Exchange(tiles) => Seen::Exchange(count(&tiles) as u8),
            Action::Pass => return none,
        };
        // Everything off the board: the opponent's own rack is not told apart.
        let unseen = std::array::from_fn(|t| view.unseen[t] + view.rack[t]);
        let Ok(last) = LastMove::hiding(view.board, unseen, bag, seen, view.opponent_rack_size) else { return none };
        if last.draws() == 7 || bag < 7 {
            return none;
        }
        let ahead = view.scores[0] - view.scores[1];
        let law: Box<dyn LeaveModel> = match belief::racknet_choice(kwg, klv) {
            multiset::Choice::V2 => match multiset::Law::predict(kwg, klv, &last, ahead, None) {
                Some(law) => Box::new(law),
                None => return none,
            },
            multiset::Choice::V1 => Box::new(racknet::Law::predict(kwg, klv, &last, ahead)),
            multiset::Choice::Uniform => return none,
        };
        let mut rng = Rng::new(0x6b65_7074);
        Self((0..Self::DRAWS).map(|_| law.sample_rest(&[0; 27], &[0; 27], &mut rng).0).collect())
    }

    /// Kept tiles the holder of the rest of `pool` cannot rule out.
    fn draw(&self, pool: &Rack, rng: &mut Rng) -> Option<Rack> {
        if self.0.is_empty() || (rng.next() >> 11) as f64 / ((1u64 << 53) as f64) < belief::UNIFORM_SHARE {
            return None;
        }
        (0..8).map(|_| self.0[rng.below(self.0.len())]).find(|kept| kept.iter().zip(pool).all(|(k, p)| k <= p))
    }
}

/// A thread's board, and the static moves on it from what all threads know of
/// its lanes ([`Statics`]). The lines a thread plays are all played here. Two
/// lines may have their first moves in common; where they part, one is done
/// before the other goes on.
pub(super) struct Table<'t> {
    ground: Ground<'t>,
    finder: Finder<'t>,
}

impl<'t> Table<'t> {
    pub fn new(kwg: &'t Kwg, klv: &'t Klv, view: &View, prepared: &Prepared<'t>, statics: &'t Statics) -> Self {
        Self { ground: Ground::new(kwg, klv, &view.board, prepared, statics), finder: Finder::new(klv, statics) }
    }

    /// `action` played after the first `at` moves that are here.
    fn play(&mut self, at: usize, action: Action) {
        self.ground.back_to(at);
        self.ground.push(action);
    }

    fn best(&mut self, line: &Line<'_>) -> (Action, i32) {
        self.ground.back_to(line.at);
        let [rack, theirs] = [line.s.turn, 1 - line.s.turn].map(|seat| Tiles::of(&line.s.racks[seat]));
        self.finder.reply(&mut self.ground, rack, theirs, line.s.bag.len())
    }

    /// The board of `line`.
    fn board(&mut self, line: &Line<'_>) -> ([u8; 225], &Prepared<'t>) {
        self.ground.back_to(line.at);
        (self.ground.tiles(), self.ground.settle())
    }
}

/// A game under way, with what each seat kept at its last move. On a
/// [`Table`] the state has the racks, the bag and the scores, and the board it
/// began with.
#[derive(Clone)]
struct Line<'k> {
    s: State<'k>,
    leaves: [Rack; 2],
    /// Its moves on the table.
    at: usize,
    /// Its board, on a table too.
    #[cfg(test)]
    real: ([u8; 225], Prepared<'k>),
}

impl<'k> Line<'k> {
    fn new(s: State<'k>, leaves: [Rack; 2], at: usize) -> Self {
        #[cfg(test)]
        let real = (s.board, s.prepared.clone());
        Self {
            s,
            leaves,
            at,
            #[cfg(test)]
            real,
        }
    }

    /// Its next move, which lies on the table already.
    fn follow(&mut self, (action, score): (Action, i32), rng: &mut Rng) {
        #[cfg(test)]
        if let Action::Place(slots) = action {
            State::place(self.s.kwg, &mut self.real.0, &mut self.real.1, &slots);
        }
        self.at += 1;
        let actor = self.s.turn;
        self.leaves[actor] = self.s.advance(action, score, action.consumed(), rng);
    }

    fn play(&mut self, (action, score): (Action, i32), rng: &mut Rng) {
        let actor = self.s.turn;
        self.leaves[actor] = self.s.play(action, score, rng);
    }

    /// The same for the last ply, without a board that nothing reads.
    fn last(&mut self, (action, score): (Action, i32), rng: &mut Rng) {
        let actor = self.s.turn;
        self.leaves[actor] = self.s.play_last(action, score, rng);
    }
}

/// Match points and spread for the root mover.
type Value = (f64, f64);

fn less(a: Value, b: Value) -> Value {
    (a.0 - b.0, a.1 - b.1)
}

#[cfg(test)]
thread_local! {
    /// Replies this thread has searched.
    static SEARCHES: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    /// And how often it left one to [`Rule::Late`].
    static CUT: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// One worker at one world.
pub(super) struct Player<'a, 't> {
    pub kwg: &'a Kwg,
    pub klv: &'a Klv,
    pub until: Until<'a>,
    /// Plies the first level plays, the root move counted: the others
    /// measure what better play changes by there.
    pub plies: usize,
    /// Tiles in the bag at the root.
    pub bag: usize,
    pub replies: Searched,
    /// The root mover's kept tiles as its opponent may read them.
    pub guess: Option<&'a Guess>,
    /// Every rollout played is counted here at once, so that a long world
    /// shows while it is under way.
    pub rolls: &'a AtomicU64,
    /// Work in static moves, counted and not timed, so what an analysis does
    /// next never depends on the machine.
    pub cost: f64,
    /// The thread's board, where the tiles are few enough for one. It has the
    /// root move and changes no result.
    pub table: Option<&'a mut Table<'t>>,
}

impl Player<'_, '_> {
    fn best(&mut self, line: &Line<'_>) -> (Action, i32) {
        self.cost += 1.;
        self.found(line)
    }

    /// The static move of `line`.
    fn found(&mut self, line: &Line<'_>) -> (Action, i32) {
        let Some(table) = &mut self.table else { return crate::player::best(self.kwg, self.klv, &line.s) };
        let row = table.best(line);
        #[cfg(test)]
        assert_eq!(row, crate::player::best(self.kwg, self.klv, &State { board: line.real.0, prepared: line.real.1.clone(), ..line.s.clone() }));
        row
    }

    fn play(&mut self, line: &mut Line<'_>, row: (Action, i32), rng: &mut Rng) {
        match &mut self.table {
            None => line.play(row, rng),
            Some(table) => {
                table.play(line.at, row.0);
                line.follow(row, rng);
            }
        }
    }

    /// The same for the last ply of a line.
    fn last(&mut self, line: &mut Line<'_>, row: (Action, i32), rng: &mut Rng) {
        if self.table.is_none() { line.last(row, rng) } else { self.play(line, row, rng) }
    }

    /// The root move on the table: before each move's worlds.
    pub fn start(&mut self, action: Action) {
        if let Some(table) = &mut self.table {
            table.play(0, action);
        }
    }

    /// One world under `rule`, from the state after the root move. `leaves`
    /// holds what each seat kept, `first` a static reply already found and
    /// `seed` the world's own number. `None` when it was cut short.
    pub fn world(&mut self, s: State<'_>, leaves: [Rack; 2], rng: Rng, first: Option<(Action, i32)>, rule: Rule, seed: u64) -> Option<Outcome> {
        let line = Line::new(s, leaves, usize::from(self.table.is_some()));
        self.rolls.fetch_add(1, Ordering::Relaxed);
        let added = |v: Option<Value>| v.map(|(mp, spread)| Outcome { mp, spread, ..Outcome::default() });
        match rule {
            Rule::Plies(plies) => self.rollout(line, plies, rng, first),
            Rule::On { from, to } => added(self.further(line, from, to, rng)),
            Rule::Reply { ply, care } => added(self.one_reply(line, ply, &care, rng, seed)),
            Rule::Late { few, seven, cap } => self.late(line, [few, seven], cap, None, rng),
            Rule::Replies(n) => added(self.replies(line, n, rng, seed)),
            Rule::Ending(n) => {
                let of = |n: usize| ([FEW.doubled(n), SEVEN.doubled(n)], cap(n));
                let (cares, cap) = of(n);
                self.late(line, cares, cap, Some(of(n - 1)), rng)
            }
        }
    }

    /// Static lines stop as the bag runs out, and
    /// `match_expectation::first_empty` values them: at eight tiles and up.
    fn ends_empty(&self) -> bool {
        self.bag >= 8
    }

    /// Static moves for `plies` plies, the root move counted. `usize::MAX`
    /// plays to the end, valued as [`Player::late`] values that same line, so
    /// that what it adds corrects this.
    fn rollout(&mut self, mut line: Line<'_>, plies: usize, mut rng: Rng, mut first: Option<(Action, i32)>) -> Option<Outcome> {
        let (mut trace, whole) = (Trace::default(), plies == usize::MAX);
        for ply in 0..plies.saturating_sub(1) {
            if self.over(&line) || whole && line.s.bag.is_empty() {
                break;
            }
            let row = first.take().unwrap_or_else(|| self.best(&line));
            // The plies reported end at the move that empties the bag.
            if !line.s.bag.is_empty() {
                trace.record(ply, row.0, row.1, &self.table.as_mut().map_or(line.s.board, |table| table.board(&line).0));
            }
            if ply + 2 == plies { self.last(&mut line, row, &mut rng) } else { self.play(&mut line, row, &mut rng) }
        }
        let (mp, spread) = if whole { self.judged_end(&line) } else { self.stop(&line) };
        Some(Outcome { mp, spread, trace, ..Outcome::default() })
    }

    /// Whether a line of static moves goes no further.
    fn over(&self, line: &Line<'_>) -> bool {
        line.s.terminal || self.ends_empty() && line.s.bag.is_empty()
    }

    /// The value where a line stops.
    fn stop(&mut self, line: &Line<'_>) -> Value {
        let s = &line.s;
        let p = if self.ends_empty() && !s.terminal && s.bag.is_empty() {
            let row = self.best(line);
            s.first_empty_by(row, None)
        } else {
            s.match_points(self.klv, &line.leaves)
        };
        (p, s.value(self.klv, 0, &line.leaves))
    }

    /// Static replies from reply number `ply` to ply `to`, and the value
    /// there.
    fn settle(&mut self, mut line: Line<'_>, ply: usize, to: usize, rng: &mut Rng) -> Value {
        self.rolls.fetch_add(1, Ordering::Relaxed);
        for ply in ply..to {
            if self.over(&line) {
                break;
            }
            let row = self.best(&line);
            if ply + 1 == to { self.last(&mut line, row, rng) } else { self.play(&mut line, row, rng) }
        }
        self.stop(&line)
    }

    /// Static moves until the bag is empty, or holds `left` tiles or fewer.
    fn play_on(&mut self, line: &mut Line<'_>, left: usize, rng: &mut Rng) {
        while !line.s.terminal && !line.s.bag.is_empty() && line.s.bag.len() > left {
            let row = self.best(line);
            self.play(line, row, rng);
        }
    }

    /// What the plies after `from` change, both sides playing on with static
    /// moves to ply `to`. A line that stops at an empty bag is played out
    /// from there. One line gives both values.
    fn further(&mut self, mut line: Line<'_>, from: usize, to: usize, mut rng: Rng) -> Option<Value> {
        let (mut ply, mut stopped) = (1, None);
        loop {
            let over = self.over(&line);
            if stopped.is_none() && (over || ply == from) {
                stopped = Some(self.stop(&line));
            }
            if over || ply >= to {
                break;
            }
            let row = self.best(&line);
            self.play(&mut line, row, &mut rng);
            ply += 1;
        }
        let on = if line.s.bag.is_empty() { self.judged_end(&line) } else { self.stop(&line) };
        Some(less(on, stopped?))
    }

    /// Whether no level of searched replies has a say here: the game is over,
    /// or too few tiles are left. In an analysis [`Rule::Late`] searches this
    /// reply then, but with other care and more noise, so [`Searched`] keeps
    /// such lines rare.
    fn others(&self, line: &Line<'_>) -> bool {
        let few = line.s.bag.len() <= self.replies.left;
        #[cfg(test)]
        CUT.set(CUT.get() + usize::from(!line.s.terminal && few));
        line.s.terminal || few
    }

    /// What it changes that reply number `ply` is searched and the others are
    /// static. Nothing in the worlds where the search picks the static move.
    fn one_reply(&mut self, mut line: Line<'_>, ply: usize, care: &Care, mut rng: Rng, seed: u64) -> Option<Value> {
        for _ in 1..ply {
            if line.s.terminal {
                return Some((0., 0.));
            }
            let row = self.best(&line);
            self.play(&mut line, row, &mut rng);
        }
        if self.others(&line) {
            return Some((0., 0.));
        }
        let rows = self.search(&line, care, self.guess.filter(|_| ply == 1))?;
        Some(self.gain(&line, rows, ply, self.plies, seed))
    }

    /// What the first of two moves for reply number `ply` is worth above the
    /// second, both played on with static moves to ply `to` through the same
    /// few orders of the bag.
    fn gain(&mut self, line: &Line<'_>, rows: [(Action, i32); 2], ply: usize, to: usize, seed: u64) -> Value {
        const ORDERS: usize = 6;
        if rows[0].0 == rows[1].0 {
            return (0., 0.);
        }
        let mut line = line.clone();
        let mut orders = Rng::new(mix(seed ^ ply as u64));
        let mut sum = (0., 0.);
        for order in 0..ORDERS {
            if order > 0 {
                orders.shuffle(&mut line.s.bag);
            }
            let stream = orders.next();
            let [better, plain] = rows.map(|row| {
                let (mut line, mut rng) = (line.clone(), Rng(stream));
                self.play(&mut line, row, &mut rng);
                self.settle(line, ply + 1, to, &mut rng)
            });
            let d = less(better, plain);
            sum = (sum.0 + d.0 / ORDERS as f64, sum.1 + d.1 / ORDERS as f64);
        }
        sum
    }

    /// What it changes that every reply is searched with care number `n`,
    /// against care number `n - 1`, and at number one against the replies
    /// that the [`Rule::Reply`] levels search one at a time.
    fn replies(&mut self, line: Line<'_>, n: usize, rng: Rng, seed: u64) -> Option<Value> {
        let before = if n > 1 {
            self.searched(line.clone(), n - 1, rng.clone(), seed)?
        } else {
            let Searched { care, first, .. } = self.replies;
            let mut sum = (0., 0.);
            for ply in 1..=first {
                let one = self.one_reply(line.clone(), ply, &care, rng.clone(), seed)?;
                sum = (sum.0 + one.0, sum.1 + one.1);
            }
            sum
        };
        Some(less(self.searched(line, n, rng, seed)?, before))
    }

    /// What a player that searches its replies with care number `n` gains on
    /// static moves: what each searched reply gains with static moves after
    /// it, added up along the line that the searched replies make. The sum is
    /// the whole gain, and hardly noisier than one reply: a line in which
    /// both players part from the static moves never stands against another.
    fn searched(&mut self, mut line: Line<'_>, n: usize, mut rng: Rng, seed: u64) -> Option<Value> {
        let care = self.replies.care.doubled(n);
        let mut sum = (0., 0.);
        for ply in 1..=self.replies.count(n) {
            if self.others(&line) {
                break;
            }
            let rows = self.search(&line, &care, self.guess.filter(|_| ply == 1))?;
            // The first replies are judged where the first level stops.
            let one = self.gain(&line, rows, ply, MIDGAME_PLIES.max(ply + 2), seed);
            sum = (sum.0 + one.0, sum.1 + one.1);
            self.play(&mut line, rows[0], &mut rng);
        }
        Some(sum)
    }

    /// What better play with the last tiles changes: replies searched from
    /// [`LATE`] tiles down with these cares and the empty bag solved under
    /// `cap` nodes, against the cares and the cap `before`, or without any
    /// against static moves to the end, from the same draws.
    fn late(&mut self, mut line: Line<'_>, cares: [Care; 2], cap: u64, before: Option<([Care; 2], u64)>, mut rng: Rng) -> Option<Outcome> {
        self.play_on(&mut line, LATE, &mut rng);
        if line.s.terminal {
            return Some(Outcome::default());
        }
        let plain = match before {
            Some((cares, cap)) => self.finish(line.clone(), cares, cap, &mut rng.clone())?.0,
            None => {
                let mut plain = line.clone();
                self.play_on(&mut plain, 0, &mut rng.clone());
                self.judged_end(&plain)
            }
        };
        let (better, endgame, proved) = self.finish(line, cares, cap, &mut rng)?;
        let (mp, spread) = less(better, plain);
        Some(Outcome { mp, spread, endgame, proved, trace: Trace::default() })
    }

    /// The value of the last tiles played that way, whether an empty bag was
    /// reached and whether its result is proved.
    fn finish(&mut self, mut line: Line<'_>, cares: [Care; 2], cap: u64, rng: &mut Rng) -> Option<(Value, bool, bool)> {
        while !line.s.terminal && !line.s.bag.is_empty() {
            let [row, _] = self.search(&line, &cares[usize::from(line.s.bag.len() > 4)], None)?;
            self.play(&mut line, row, rng);
        }
        if line.s.terminal {
            return Some((self.stop(&line), false, false));
        }
        let known = self.played(&line);
        let whole;
        let s = match &mut self.table {
            None => &line.s,
            Some(table) => {
                let (board, prepared) = table.board(&line);
                whole = State { board, prepared: prepared.clone(), ..line.s.clone() };
                &whole
            }
        };
        let r = ending::solved(self.kwg, s, (known.p, known.spread), cap, [Some(self.until.stop), Some(self.until.home), None], self.until.deadline)?;
        self.cost += 1. + known.moves as f64 + NODE * r.nodes as f64;
        Some(((r.p, r.spread.into()), true, r.proved))
    }

    /// The value of a line at its first empty bag, from static play to the
    /// end and, with eight tiles or more at the root, what both sides hold.
    /// With fewer the curve chose worse moves than static play's chance alone.
    fn judged_end(&mut self, line: &Line<'_>) -> Value {
        if line.s.terminal || !self.ends_empty() {
            return self.played_out(line);
        }
        let known = self.played(line);
        self.cost += known.moves as f64 + 1.;
        (line.s.first_empty_by(known.first, Some(known.p)), known.spread.into())
    }

    /// The value of a line at its first empty bag, both sides playing out
    /// with static moves, or settled before it.
    fn played_out(&mut self, line: &Line<'_>) -> Value {
        if line.s.terminal {
            return self.stop(line);
        }
        let known = self.played(line);
        self.cost += known.moves as f64;
        (known.p, known.spread.into())
    }

    /// An empty bag played out, its moves not counted yet.
    fn played(&mut self, line: &Line<'_>) -> ending::Played {
        if self.table.is_none() {
            return ending::played(self.kwg, self.klv, &line.s);
        }
        ending::played_by(line.clone(), |line| &line.s, |line, rng| {
            let row = self.found(line);
            self.play(line, row, rng);
            row
        })
    }

    /// The mover's searched reply and its static one. A function of what the
    /// mover can see, so in every world that looks the same to it, it moves
    /// the same. The best static moves are played on over common deals of the
    /// tiles it cannot see. After each round the better ones stay in, by
    /// their results shrunk towards static equity as far as so few deals can
    /// be trusted.
    fn search(&mut self, from: &Line<'_>, care: &Care, guess: Option<&Guess>) -> Option<[(Action, i32); 2]> {
        #[cfg(test)]
        SEARCHES.set(SEARCHES.get() + 1);
        let s = &from.s;
        let (mut view, bag, whole) = (s.reply_view(), s.bag.len(), care.ahead == usize::MAX);
        self.cost += 3.;
        let tried = care.rounds[0].0;
        let wanted = if care.exchanges() { 4 * tried } else { tried };
        let mut field = match &mut self.table {
            None => words::top_k_klv(&s.prepared, &view.rack, bag, self.klv, wanted),
            Some(table) => {
                let (board, prepared) = table.board(from);
                view.board = board;
                words::top_k_klv(prepared, &view.rack, bag, self.klv, wanted)
            }
        };
        let exchange = field.iter().skip(tried).find(|c| matches!(c.action, Action::Exchange(_))).copied();
        field.truncate(tried);
        field.extend(exchange);
        let mut prior = static_values(view.scores[0] - view.scores[1], bag, field.iter().map(|c| c.equity));
        let scale = scale(prior[0]);
        let apart = static_spread(bag) * scale;
        // Moves the static gap already rules out are not played.
        let in_reach = prior.iter().take_while(|&p| prior[0] - p < f64::from(care.behind) * apart).count();
        let exchange = field.iter().position(|c| matches!(c.action, Action::Exchange(_))).filter(|&i| care.exchanges() && i >= in_reach);
        if let Some(i) = exchange {
            field.swap(in_reach, i);
            prior.swap(in_reach, i);
        }
        field.truncate(in_reach + usize::from(exchange.is_some()));
        let row = |i: usize| (field[i].action, field[i].score);
        let mut live: Vec<usize> = (0..field.len()).collect();
        let after: Vec<_> = if self.table.is_some() { Vec::new() } else { field.iter().map(|c| afterboard(self.kwg, &s.board, &s.prepared, c.action)).collect() };
        let mut seen: Vec<Vec<f64>> = vec![Vec::new(); field.len()];
        let pool = tiles(&view.unseen);
        let name = name(&view);
        for (keep, deals) in care.rounds {
            live.truncate(keep);
            if live.len() < 2 {
                break;
            }
            for deal in seen[live[0]].len()..deals {
                let mut rng = Rng::new(mix(name ^ (deal as u64 + 1).wrapping_mul(0xd1342543de82ef95)));
                let (theirs, bag) = match guess.and_then(|g| g.draw(&view.unseen, &mut rng)) {
                    Some(kept) => deal_with(&view.unseen, kept, view.opponent_rack_size, &mut rng),
                    None => deal_uniform(&pool, view.opponent_rack_size, &mut rng),
                };
                let stream = rng.next();
                let mut replies = words::CommonReplies::new(&theirs, self.klv);
                for &i in &live {
                    // A deal of a careful search has a thousand moves.
                    if self.until.over() {
                        return None;
                    }
                    self.rolls.fetch_add(1, Ordering::Relaxed);
                    let mut rng = Rng(stream);
                    let mut line = match after.get(i) {
                        Some((board, prepared, _)) => {
                            let mut line = Line::new(root(self.kwg, &view, *board, prepared.clone(), theirs, bag.own_ends()), [[0; 27]; 2], 0);
                            // Its tiles lie on that board already.
                            let (action, score) = row(i);
                            line.leaves[0] = line.s.advance(action, score, action.consumed(), &mut rng);
                            line
                        }
                        None => {
                            let mut line = Line::new(root(self.kwg, &view, s.board, s.prepared.clone(), theirs, bag.own_ends()), [[0; 27]; 2], from.at);
                            #[cfg(test)]
                            line.real.clone_from(&from.real);
                            self.play(&mut line, row(i), &mut rng);
                            line
                        }
                    };
                    for ply in 0..care.ahead {
                        if line.s.terminal || whole && line.s.bag.is_empty() {
                            break;
                        }
                        let next = if let Some((_, _, dirty)) = after.get(i) && ply == 0 && !line.s.bag.is_empty() {
                            self.cost += 1.;
                            let r = replies.best(&line.s.prepared, line.s.bag.len(), dirty.0);
                            (r.action, r.score)
                        } else {
                            self.best(&line)
                        };
                        if ply + 1 == care.ahead { self.last(&mut line, next, &mut rng) } else { self.play(&mut line, next, &mut rng) }
                    }
                    seen[i].push(if whole { self.played_out(&line).0 } else { self.stop(&line).0 });
                }
            }
            let trust = {
                let noise = noise(&live, &seen, 0.12 * scale);
                apart * apart / (apart * apart + 2. * noise / deals as f64)
            };
            let mean = |i: usize| seen[i].iter().sum::<f64>() / seen[i].len() as f64;
            let n = live.len() as f64;
            let level = live.iter().map(|&i| mean(i) - prior[i]).sum::<f64>() / n;
            let worth: Vec<f64> = (0..seen.len()).map(|i| if seen[i].is_empty() { 0. } else { prior[i] + level + trust * (mean(i) - prior[i] - level) }).collect();
            live.sort_by(|&i, &j| worth[j].total_cmp(&worth[i]).then(i.cmp(&j)));
        }
        Some([row(live[0]), row(0)])
    }
}

/// The variance of one deal's value for one move once the deal's own level
/// is taken off, leaning on the usual one while deals are few.
fn noise(live: &[usize], seen: &[Vec<f64>], usual: f64) -> f64 {
    let (moves, deals) = (live.len(), seen[live[0]].len());
    let mean = |i: usize| seen[i].iter().sum::<f64>() / deals as f64;
    let means: Vec<f64> = live.iter().map(|&i| mean(i)).collect();
    let all = means.iter().sum::<f64>() / moves as f64;
    let mut squares = 0.;
    for deal in 0..deals {
        let level = live.iter().map(|&i| seen[i][deal]).sum::<f64>() / moves as f64;
        squares += live.iter().zip(&means).map(|(&i, m)| (seen[i][deal] - level - m + all).powi(2)).sum::<f64>();
    }
    let free = ((moves - 1) * (deals - 1)) as f64;
    (8. * usual * usual + squares) / (8. + free)
}

/// A number for what a player to move sees.
fn name(view: &View) -> u64 {
    let mut h = mix((view.scores[0] as u64) << 32 ^ (view.scores[1] as u32 as u64) ^ u64::from(view.scoreless) << 28);
    for bytes in [&view.board[..], &view.rack[..], &view.unseen[..]] {
        for chunk in bytes.chunks(8) {
            let mut word = [0; 8];
            word[..chunk.len()].copy_from_slice(chunk);
            h = mix(h ^ u64::from_le_bytes(word)).wrapping_add(0x9e37_79b9_7f4a_7c15);
        }
    }
    h
}

/// The board after a root move, its cross-checks, and the lanes it changed.
pub(super) type Afterboard<'k> = ([u8; 225], Prepared<'k>, LaneSet);

pub(super) fn afterboard<'k>(kwg: &'k Kwg, board: &[u8; 225], prepared: &Prepared<'k>, action: Action) -> Afterboard<'k> {
    let (mut board, mut prepared) = (*board, prepared.clone());
    let dirty = match action {
        Action::Place(slots) => State::place(kwg, &mut board, &mut prepared, &slots),
        _ => LaneSet::default(),
    };
    (board, prepared, dirty)
}

/// The mover of `view` to play in one world, on a board already prepared.
pub(super) fn root<'k>(kwg: &'k Kwg, view: &View, board: [u8; 225], prepared: Prepared<'k>, theirs: Rack, bag: DrawBag) -> State<'k> {
    State {
        kwg,
        board,
        prepared,
        racks: [view.rack, theirs],
        bag,
        scores: view.scores,
        turn: 0,
        scoreless: view.scoreless,
        terminal: false,
    }
}

/// A multiset as a list of tiles.
pub(super) fn tiles(rack: &Rack) -> Vec<u8> {
    let mut out = Vec::with_capacity(count(rack));
    for (tile, &n) in rack.iter().enumerate() {
        out.extend(std::iter::repeat_n(tile as u8, usize::from(n)));
    }
    out
}

/// A uniform deal of the unseen tiles: the other rack and the ordered bag.
pub(super) fn deal_uniform(pool: &[u8], held: usize, rng: &mut Rng) -> (Rack, DrawBag) {
    let mut tiles = [0u8; 100];
    let tiles = &mut tiles[..pool.len()];
    tiles.copy_from_slice(pool);
    rng.shuffle(tiles);
    let (held, rest) = tiles.split_at(held);
    let mut rack = [0u8; 27];
    for &t in held {
        rack[usize::from(t)] += 1;
    }
    (rack, DrawBag::new(rest))
}

/// The same with `kept` on the other rack.
fn deal_with(unseen: &Rack, kept: Rack, held: usize, rng: &mut Rng) -> (Rack, DrawBag) {
    let rest = tiles(&std::array::from_fn(|t| unseen[t] - kept[t]));
    let (mut theirs, bag) = deal_uniform(&rest, held - count(&kept), rng);
    for (n, k) in theirs.iter_mut().zip(kept) {
        *n += k;
    }
    (theirs, bag)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::player::analysis::{cap, schedule, tests::{b15, data, midgame, view_of}};

    /// In one world the levels add up to the value of the last one's line, at
    /// every number of tiles from fourteen down: none leaves a part of the
    /// one before it uncorrected. So does the first doubling of their care.
    #[test]
    #[ignore = "requires CRAB_KWG and CRAB_KLV"]
    fn the_levels_of_the_last_tiles_add_up() {
        let (kwg, klv) = data();
        let (view, stop, mut seen) = (b15(), AtomicBool::new(false), [0; 15]);
        let until = Until { stop: &stop, home: &stop, deadline: Instant::now() + std::time::Duration::from_secs(600) };
        for seed in 0..12 {
            let mut rng = Rng::new(seed);
            let (theirs, bag) = deal_uniform(&tiles(&view.unseen), view.opponent_rack_size, &mut rng);
            let mut line = Line::new(root(&kwg, &view, view.board, Prepared::new(&kwg, &view.board), theirs, bag.own_ends()), [[0; 27]; 2], 0);
            loop {
                let bag = line.s.bag.len();
                if line.s.terminal || bag == 0 {
                    break;
                }
                let mut rules = schedule(bag, false);
                rules.truncate(rules.iter().position(|&r| r == Rule::Ending(1)).unwrap() + 1);
                if let Rule::Plies(plies) = rules[0] && bag <= 14 {
                    let mut p = Player { kwg: &kwg, klv: &klv, until, plies, bag, replies: Searched::of(bag, false), guess: None, rolls: &AtomicU64::new(0), cost: 0., table: None };
                    let stream = Rng::new(seed ^ 77);
                    let sum = rules.iter().map(|&rule| p.world(line.s.clone(), line.leaves, stream.clone(), None, rule, seed).unwrap()).fold((0., 0.), |a, o| (a.0 + o.mp, a.1 + o.spread));
                    let (mut last, mut rng) = (line.clone(), stream);
                    p.play_on(&mut last, LATE, &mut rng);
                    let last = if last.s.terminal { p.stop(&last) } else { p.finish(last, [FEW.doubled(1), SEVEN.doubled(1)], cap(1), &mut rng).unwrap().0 };
                    assert!((sum.0 - last.0).abs() < 1e-9 && (sum.1 - last.1).abs() < 1e-6, "seed {seed}, bag {bag}: {sum:?} against {last:?}");
                    seen[bag] += 1;
                }
                let row = crate::player::best(&kwg, &klv, &line.s);
                line.play(row, &mut rng);
            }
        }
        assert!(seen[1..=7].iter().sum::<i32>() >= 12 && seen[8..].iter().sum::<i32>() >= 6, "{seen:?}");
    }

    /// On a table every level says the same, for the same work. In a test
    /// [`Player::found`] looks at the board of each line as well.
    #[test]
    #[ignore = "requires CRAB_KWG and CRAB_KLV"]
    fn a_table_changes_no_level() {
        let (kwg, klv) = data();
        let (mut view, stop, mut seen) = (b15(), AtomicBool::new(false), Vec::new());
        let until = Until { stop: &stop, home: &stop, deadline: Instant::now() + std::time::Duration::from_secs(600) };
        loop {
            let bag = count(&view.unseen) - view.opponent_rack_size;
            if bag < 5 {
                break;
            }
            assert!(Statics::fits(&view));
            let (prepared, statics) = (Prepared::new(&kwg, &view.board), Statics::new(&view));
            let mut table = Table::new(&kwg, &klv, &view, &prepared, &statics);
            let mut rules = schedule(bag, false);
            rules.truncate(rules.iter().position(|&r| r == Rule::Ending(1)).unwrap() + 1);
            for seed in 0..3 {
                let mut rng = Rng::new(seed);
                let (theirs, drawn) = deal_uniform(&tiles(&view.unseen), view.opponent_rack_size, &mut rng);
                let mut line = Line::new(root(&kwg, &view, view.board, prepared.clone(), theirs, drawn.own_ends()), [[0; 27]; 2], 0);
                // Another first move in each world.
                let c = crate::player::shortlist(&kwg, &klv, &view, 3).remove(seed as usize);
                line.play((c.action, c.score), &mut rng);
                for &rule in &rules {
                    let [plain, tabled] = [None, Some(&mut table)].map(|table| {
                        let mut p = Player {
                            kwg: &kwg, klv: &klv, until, plies: MIDGAME_PLIES, bag, replies: Searched::of(bag, false), guess: None, rolls: &AtomicU64::new(0), cost: 0., table,
                        };
                        p.start(c.action);
                        let o = p.world(line.s.clone(), line.leaves, rng.clone(), None, rule, seed).unwrap();
                        (o.mp.to_bits(), o.spread.to_bits(), o.endgame, o.proved, p.cost.to_bits())
                    });
                    assert_eq!(plain, tabled, "bag {bag}, seed {seed}, {rule:?}");
                }
            }
            seen.push(bag);
            let (theirs, drawn) = deal_uniform(&tiles(&view.unseen), view.opponent_rack_size, &mut Rng::new(9));
            let mut s = root(&kwg, &view, view.board, prepared.clone(), theirs, drawn.own_ends());
            let row = crate::player::best(&kwg, &klv, &s);
            s.play(row.0, row.1, &mut Rng::new(9));
            view = s.reply_view();
        }
        assert!(seen.len() >= 3 && seen.iter().any(|&b| (8..15).contains(&b)), "{seen:?}");
    }

    /// In an analysis all moves of a root are judged against as many searched
    /// replies, even in number: from 18 tiles one of three tiles leaves fifteen
    /// in the bag and one of four leaves fourteen, and that decides nothing. In
    /// every level that searches them, one at a time or in a row.
    #[test]
    #[ignore = "requires CRAB_KWG and CRAB_KLV"]
    fn every_root_move_meets_as_many_searched_replies() {
        for bag in 1..=86 {
            let r = Searched::of(bag, false);
            let counts: Vec<usize> = (0..=6).map(|n| r.count(n)).collect();
            assert!(counts[0] == r.first && counts[1] == r.first && counts.is_sorted() && counts.iter().all(|n| n % 2 == 0), "bag {bag}: {counts:?}");
            assert_eq!(r.first, match bag { ..18 => 0, ..30 => 2, _ => 4 }, "bag {bag}");
            // Four tiles a move leave more than seven for the last one.
            assert!(r.most == 0 || bag - 4 * r.most > LATE || bag < 22, "bag {bag}: {r:?}");
        }
        let (kwg, klv) = data();
        let bag_of = |v: &View| count(&v.unseen) - v.opponent_rack_size;
        // 18 tiles in the bag, from a recorded game; 56; and 22 to 29 of the same game.
        let late = view_of("15/2R12/2I3BEET5/2G1OVERWISE3/2AUK5C4/2T4GACH4/2O3JOW1NAY2/PANTY2DETOX3/2I7Z4/9OE4/3VITRAINS4/QUAI5O5/O2DEFUSES5/P14/H14", "AFILNR?", [336, 373]);
        let mut between = midgame();
        while bag_of(&between) > 29 {
            let mut rng = Rng::new(3);
            let (theirs, drawn) = deal_uniform(&tiles(&between.unseen), between.opponent_rack_size, &mut rng);
            let mut s = root(&kwg, &between, between.board, Prepared::new(&kwg, &between.board), theirs, drawn.own_ends());
            let row = crate::player::best(&kwg, &klv, &s);
            s.play(row.0, row.1, &mut rng);
            between = s.reply_view();
        }
        assert!((22..=29).contains(&bag_of(&between)), "{} tiles", bag_of(&between));
        let stop = AtomicBool::new(false);
        let until = Until { stop: &stop, home: &stop, deadline: Instant::now() + std::time::Duration::from_secs(600) };
        for view in [late, between, midgame()] {
            let (bag, prepared) = (bag_of(&view), Prepared::new(&kwg, &view.board));
            let all = crate::player::shortlist(&kwg, &klv, &view, usize::MAX >> 1);
            // The best placement of each number of tiles.
            let moves: Vec<_> = (2..=7).filter_map(|n| all.iter().find(|c| matches!(c.action, Action::Place(_)) && count(&c.action.consumed()) == n)).collect();
            assert!(moves.len() >= 3, "bag {bag}, {} moves", moves.len());
            for rule in schedule(bag, false) {
                let replies = Searched::of(bag, false);
                let due = match rule {
                    Rule::Reply { .. } => 1,
                    // Its own care and the one before it.
                    Rule::Replies(n @ 1..=2) => replies.count(n) + replies.count(n - 1),
                    _ => continue,
                };
                for seed in 0..3 {
                    let (theirs, drawn) = deal_uniform(&tiles(&view.unseen), view.opponent_rack_size, &mut Rng::new(seed));
                    for c in &moves {
                        let mut line = Line::new(root(&kwg, &view, view.board, prepared.clone(), theirs, drawn.own_ends()), [[0; 27]; 2], 0);
                        line.play((c.action, c.score), &mut Rng::new(seed));
                        let mut p = Player { kwg: &kwg, klv: &klv, until, plies: MIDGAME_PLIES, bag, replies, guess: None, rolls: &AtomicU64::new(0), cost: 0., table: None };
                        SEARCHES.set(0);
                        CUT.set(0);
                        p.world(line.s, line.leaves, Rng::new(seed ^ 5), None, rule, seed).unwrap();
                        let (searched, cut) = (SEARCHES.get(), CUT.get());
                        let what = format!("bag {bag}, {rule:?}, seed {seed}, {} tiles played: {searched} of {due} searched, {cut} left to the last tiles", count(&c.action.consumed()));
                        // Only from 18 to 21 tiles does a line come to them.
                        assert!(if cut == 0 { searched == due } else { searched < due && bag < 22 }, "{what}");
                    }
                }
            }
        }
    }

    /// The levels that search one reply each and those that search them all
    /// with doubled care add up to what the last player gains, and a player
    /// whose searches all end on static moves gains nothing.
    #[test]
    #[ignore = "requires CRAB_KWG and CRAB_KLV"]
    fn the_levels_of_the_replies_add_up() {
        let (kwg, klv) = data();
        let (view, stop) = (midgame(), AtomicBool::new(false));
        let until = Until { stop: &stop, home: &stop, deadline: Instant::now() + std::time::Duration::from_secs(600) };
        let mut gains = 0;
        for seed in 0..6 {
            let mut rng = Rng::new(seed);
            let (theirs, bag) = deal_uniform(&tiles(&view.unseen), view.opponent_rack_size, &mut rng);
            let mut line = Line::new(root(&kwg, &view, view.board, Prepared::new(&kwg, &view.board), theirs, bag.own_ends()), [[0; 27]; 2], 0);
            while line.s.bag.len() > 28 {
                let row = crate::player::best(&kwg, &klv, &line.s);
                line.play(row, &mut rng);
            }
            let bag = line.s.bag.len();
            let mut p = Player { kwg: &kwg, klv: &klv, until, plies: MIDGAME_PLIES, bag, replies: Searched::of(bag, false), guess: None, rolls: &AtomicU64::new(0), cost: 0., table: None };
            let mut sum = 0.;
            for rule in schedule(bag, false).into_iter().filter(|r| matches!(r, Rule::Reply { .. } | Rule::Replies(1 | 2))) {
                sum += p.world(line.s.clone(), line.leaves, rng.clone(), None, rule, seed).unwrap().mp;
            }
            let whole = p.searched(line, 2, rng.clone(), seed).unwrap().0;
            assert!((sum - whole).abs() < 1e-9, "seed {seed}, bag {bag}: {sum} against {whole}");
            gains += usize::from(whole != 0.);
        }
        assert!(gains > 0, "no search found another reply");
    }
}
