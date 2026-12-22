//! A neutral CPU referee for move switches. Two players chose different moves
//! at a recorded position. Both moves are played on the same sampled worlds,
//! dealt from the mover's information alone, and both seats then play the
//! game out with the pinned fixed-work native D6 player (`native_d6`). The
//! price is the mean match-point difference between the two moves.
//!
//! The referee is blind: a job lists positions and unordered move pairs, never
//! which player chose which move. It plays the two moves in an order drawn from
//! the cache key. Results are cached by position, move pair, judge and seeds.
//!
//! D6 prefers classical continuations, so a price here is a triage and
//! diagnostic reading. It never promotes, trains or rejects a reply policy.
use crate::{arena_record, native_d6, process_time};
use anyhow::{Context, Result, ensure};
use crab_core::{
    Seat,
    klv::Klv,
    movegen::{Action, Kwg},
    player::{Candidate, View, endgame::v2, searched_settlement::{Deals, Fork}},
    referee::{self, Referee},
};
use serde::{Deserialize, Serialize};
use serde_json::json;
use std::{
    fs,
    path::{Path, PathBuf},
    sync::{Mutex, atomic::{AtomicUsize, Ordering}},
    time::{Duration, Instant},
};

pub const SCHEMA: &str = "crab-neutral-referee-v1";
/// Entries of each seat's v2 table, as in `fixed-pair`.
const TABLE: usize = 1 << 18;
/// A single turn longer than this is a stuck search, not a slow one.
const WATCHDOG: Duration = Duration::from_secs(900);

#[derive(Clone, Serialize, Deserialize, Debug)]
#[serde(deny_unknown_fields)]
pub struct Asset {
    pub path: PathBuf,
    pub sha256: String,
}

impl Asset {
    fn read(&self) -> Result<Vec<u8>> {
        let data = fs::read(&self.path).with_context(|| format!("reading {}", self.path.display()))?;
        ensure!(arena_record::hash(&data) == self.sha256, "asset digest mismatch: {}", self.path.display());
        Ok(data)
    }
}

/// Who plays out both seats. `native-d6` is the only engine.
#[derive(Clone, Serialize, Deserialize, Debug, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct Judge {
    pub engine: String,
    /// Worlds per root at bags two and above. 1,024 is the pinned gate value.
    pub worlds_per_turn: u64,
    /// Node cap of the v2 searches at bags zero and one.
    pub late_nodes: u64,
    /// Thread CPU seconds one played-out game may use. A game over the cap
    /// stops and is recorded as incomplete. It never changes a finished game.
    pub cpu_cap_seconds: f64,
}

impl Judge {
    fn validate(&self) -> Result<()> {
        ensure!(self.engine == "native-d6", "unknown judge engine {}", self.engine);
        ensure!((1..=native_d6::PINNED_WORLDS).contains(&self.worlds_per_turn), "worlds per turn out of range");
        ensure!(self.late_nodes > 0 && self.cpu_cap_seconds > 0., "judge needs a node cap and a CPU cap");
        Ok(())
    }
}

/// A recorded position: the deal and the moves that reach it.
#[derive(Clone, Serialize, Deserialize, Debug)]
#[serde(deny_unknown_fields)]
pub struct Position {
    pub id: String,
    pub deal: u64,
    pub prefix: Vec<String>,
    pub bag: usize,
    pub cgp: String,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Switch {
    position: Position,
    moves: [String; 2],
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct PriceJob {
    schema: String,
    kwg: Asset,
    klv: Asset,
    judge: Judge,
    worlds: u64,
    /// A label. Every deal and search seed derives from it.
    seed: String,
    threads: usize,
    switches: Vec<Switch>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct ChooseJob {
    schema: String,
    kwg: Asset,
    klv: Asset,
    /// `static` (best score plus leave) or `native-d6`.
    arm: String,
    #[serde(default)]
    judge: Option<Judge>,
    #[serde(default)]
    seed: String,
    threads: usize,
    positions: Vec<Position>,
}

/// A 64-bit seed from a label.
pub fn seed_of(label: &str) -> u64 {
    u64::from_str_radix(&arena_record::hash(label.as_bytes())[..16], 16).expect("sha-256 hex")
}

fn seat(index: usize) -> Seat {
    if index == 0 { Seat::First } else { Seat::Second }
}

fn tiles(rack: &crab_core::Rack) -> usize {
    rack.iter().map(|&n| usize::from(n)).sum()
}

const LETTERS: &[u8; 27] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZ?";

/// The row the arena writes for a move, without a trace. Used as a move's
/// canonical name.
pub fn render(action: Action, score: i32) -> String {
    match action {
        Action::Pass => "(Pass) 0".into(),
        Action::Exchange(tiles) => {
            let text: String = tiles.iter().zip(LETTERS)
                .flat_map(|(&n, &c)| std::iter::repeat_n(char::from(c), n.into())).collect();
            format!("-{text} 0")
        }
        Action::Place(slots) => {
            let placed: Vec<(usize, u8)> = slots.into_iter().take_while(|&slot| slot != 0).map(|slot| {
                let letter = (slot & 31) as u8;
                (usize::from(slot >> 6) - 1, if slot & 32 != 0 { b'a' } else { b'A' } + letter)
            }).collect();
            let (first, last) = (placed[0].0, placed[placed.len() - 1].0);
            let vertical = first % 15 == last % 15 && first != last;
            let word: String = (first..=last).step_by(if vertical { 15 } else { 1 })
                .map(|square| placed.iter().find(|p| p.0 == square).map_or('.', |p| char::from(p.1))).collect();
            let (row, column) = (first / 15 + 1, char::from(b'A' + (first % 15) as u8));
            if vertical { format!("{column}{row} {word} {score}") } else { format!("{row}{column} {word} {score}") }
        }
    }
}

/// The scalar generator's form of a referee move.
fn scalar(action: &referee::Action) -> Result<Action> {
    Ok(match action {
        referee::Action::Pass => Action::Pass,
        referee::Action::Exchange(rack) => Action::Exchange(*rack),
        referee::Action::Place(placed) => {
            ensure!((1..=7).contains(&placed.len()), "a placement holds one to seven tiles");
            let mut squares: Vec<_> = placed.iter().collect();
            squares.sort_by_key(|p| p.square);
            let mut slots = [0u16; 7];
            for (slot, p) in slots.iter_mut().zip(squares) {
                *slot = ((u16::from(p.square) + 1) << 6) | (u16::from(p.tile.blank) << 5) | u16::from(p.tile.letter);
            }
            Action::Place(slots)
        }
    })
}

/// A position rebuilt from its deal, holding the mover's information only.
pub struct Root {
    game: Referee,
    pub view: View,
}

impl Root {
    pub fn restore(position: &Position, lex: &Kwg) -> Result<Self> {
        let mut game = Referee::new(position.deal);
        for (ply, row) in position.prefix.iter().enumerate() {
            let mover = game.observation(Seat::First).public.turn;
            let (action, score) = arena_record::action(row, &game.observation(seat(mover)).public.board, false)?;
            let played = game.play(action, |w| lex.contains_word(w)).map_err(anyhow::Error::msg)?;
            ensure!(played == score, "position {} replays a different score at ply {ply}", position.id);
        }
        let mover = game.observation(Seat::First).public.turn;
        let obs = game.observation(seat(mover));
        ensure!(!obs.public.terminal && obs.bag_size == position.bag, "position {} does not match its bag", position.id);
        ensure!(arena_record::cgp(obs.public, &arena_record::rack(obs.own.rack)) == position.cgp,
            "position {} replays a different board or rack", position.id);
        let view = View::of(&obs);
        // A fresh hidden deal from the same information must give the same view.
        let redealt = Referee::sample_hidden(obs.public, obs.own.rack, obs.bag_size, seed_of(&position.id))
            .map_err(anyhow::Error::msg)?;
        let other = View::of(&redealt.observation(seat(mover)));
        ensure!(format!("{view:?}") == format!("{other:?}"), "position {} leaks hidden state into its root", position.id);
        drop(obs);
        Ok(Self { game, view })
    }

    /// Parse a row, check it is legal here and scores what it says, and
    /// return the scalar move with its canonical row.
    pub fn legal(&self, row: &str, lex: &Kwg) -> Result<(Action, i32, String)> {
        let mover = self.game.observation(Seat::First).public.turn;
        let board = self.game.observation(seat(mover)).public.board;
        let (action, score) = arena_record::action(row, &board, false)?;
        let played = self.game.clone().play(action.clone(), |w| lex.contains_word(w)).map_err(anyhow::Error::msg)
            .with_context(|| format!("illegal move {row}"))?;
        ensure!(played == score, "move {row} scores {played}");
        let packed = scalar(&action)?;
        ensure!(referee::Action::try_from(packed).map_err(anyhow::Error::msg)? == action, "move {row} does not pack");
        Ok((packed, score, render(packed, score)))
    }
}

/// One played-out game from the root mover's side.
#[derive(Clone, Copy, Serialize, Deserialize, Debug, PartialEq)]
pub struct Game {
    /// Settled spread, absent when the game did not finish.
    pub spread: Option<i32>,
    pub plies: u32,
    pub cpu_seconds: f64,
    /// `complete`, `cpu-cap` (the game used its CPU allowance) or `watchdog`
    /// (one turn ran past the wall-clock guard).
    pub status: Status,
    /// Bag size at the turn where an incomplete game stopped.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stopped_bag: Option<usize>,
}

#[derive(Clone, Copy, Serialize, Deserialize, Debug, PartialEq)]
#[serde(rename_all = "kebab-case")]
pub enum Status {
    Complete,
    CpuCap,
    Watchdog,
}

/// Search seed of ply `ply` after the root on world `world`. It names neither
/// move, so both continuations of a world search the same samples at the same
/// ply. The world index carries no hidden tile.
fn search_seed(key: &str, world: u64, ply: u64) -> u64 {
    seed_of(&format!("neutral-referee/search/{key}/{world}/{ply}"))
}

fn deal_seed(position: &Position, seed: &str, world: u64) -> u64 {
    // Names the position and the job seed, never the moves or the judge.
    seed_of(&format!("neutral-referee/deal/{}/{}/{seed}/{world}", position.deal, position.prefix.len()))
}

/// Play `fork` to the end with the D6 judge on both seats. The opponent of
/// the root mover moves first.
pub fn play_out(mut fork: Fork<'_>, lex: &Kwg, klv: &Klv, judge: &Judge, seed: impl Fn(u64) -> u64,
    workers: &rayon::ThreadPool) -> Result<Game> {
    let tables = [v2::Table::new(TABLE), v2::Table::new(TABLE)];
    let start = process_time::thread_cpu_ns()?;
    let cpu = || -> Result<f64> { Ok((process_time::thread_cpu_ns()? - start) as f64 * 1e-9) };
    let mut turn = 1;
    let mut plies = 0u32;
    loop {
        let Some(view) = fork.reply_view() else {
            let spread = fork.terminal_spread().context("a finished game has a spread")?;
            return Ok(Game { spread: Some(spread), plies, cpu_seconds: cpu()?, status: Status::Complete,
                stopped_bag: None });
        };
        let bag = tiles(&view.unseen) - view.opponent_rack_size;
        let stop = |status| -> Result<Game> {
            Ok(Game { spread: None, plies, cpu_seconds: cpu()?, status, stopped_bag: Some(bag) })
        };
        if cpu()? > judge.cpu_cap_seconds {
            return stop(Status::CpuCap);
        }
        let until = Instant::now() + WATCHDOG;
        let chosen = native_d6::choose(&tables[turn], lex, klv, &view, bag, seed(u64::from(plies) + 1),
            until, judge.worlds_per_turn, judge.late_nodes, workers);
        // A search cut by the guard is incomplete work, so the game is recorded
        // as unfinished whatever the search returned.
        if Instant::now() >= until {
            return stop(Status::Watchdog);
        }
        let (action, score, _) = chosen?;
        fork = fork.play(&Candidate { action, score, prior: 0., samples: 0, mean: 0. });
        turn = 1 - turn;
        plies += 1;
    }
}

/// The cache record of one priced switch.
#[derive(Clone, Serialize, Deserialize, Debug)]
pub struct Priced {
    pub schema: String,
    pub key: String,
    pub position: String,
    pub deal: u64,
    pub bag: usize,
    /// The two moves in the order they were played, canonical rows.
    pub moves: [String; 2],
    pub judge: Judge,
    pub seed: String,
    pub worlds: u64,
    /// Per world: the two games in `moves` order.
    pub games: Vec<[Game; 2]>,
    /// Worlds where both games finished.
    pub complete: u64,
    pub incomplete: u64,
    /// First move minus second, match points, on complete worlds.
    pub mp: f64,
    pub mp_se: f64,
    pub spread: f64,
    pub spread_se: f64,
    pub cpu_seconds: f64,
    pub executable_sha256: String,
}

fn moments(xs: &[f64]) -> (f64, f64) {
    let n = xs.len() as f64;
    if xs.is_empty() {
        return (f64::NAN, f64::NAN);
    }
    let mean = xs.iter().sum::<f64>() / n;
    let var = if xs.len() > 1 { xs.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / (n - 1.) } else { f64::INFINITY };
    (mean, (var / n).sqrt())
}

/// Match points from the mover's side of a settled spread.
fn mp(spread: i32) -> f64 {
    0.5 * f64::from(1 + spread.signum())
}

impl Priced {
    fn summarise(mut self) -> Self {
        let pairs: Vec<(i32, i32)> = self.games.iter().filter_map(|[a, b]| Some((a.spread?, b.spread?))).collect();
        self.complete = pairs.len() as u64;
        self.incomplete = self.games.len() as u64 - self.complete;
        (self.mp, self.mp_se) = moments(&pairs.iter().map(|&(a, b)| mp(a) - mp(b)).collect::<Vec<_>>());
        (self.spread, self.spread_se) = moments(&pairs.iter().map(|&(a, b)| f64::from(a - b)).collect::<Vec<_>>());
        self.cpu_seconds = self.games.iter().flatten().map(|g| g.cpu_seconds).sum();
        self
    }
}

/// The cache key of a switch: position, unordered move pair, judge, seed and
/// world count, and the lexicon and leaves.
pub fn key(position: &Position, moves: &[String; 2], judge: &Judge, seed: &str, worlds: u64, kwg: &str, klv: &str)
    -> String {
    let mut pair = moves.clone();
    pair.sort();
    let canonical = json!({"schema": SCHEMA, "deal": position.deal, "prefix": position.prefix, "moves": pair,
        "judge": judge, "seed": seed, "worlds": worlds, "kwg": kwg, "klv": klv});
    arena_record::hash(canonical.to_string().as_bytes())
}

/// The play order of a switch, drawn from its key.
fn ordered(moves: [String; 2], key: &str) -> [String; 2] {
    let mut pair = moves;
    pair.sort();
    if seed_of(&format!("neutral-referee/order/{key}")) & 1 == 1 {
        pair.swap(0, 1);
    }
    pair
}

fn publish(dest: &Path, value: &impl Serialize) -> Result<()> {
    let dir = dest.parent().filter(|p| !p.as_os_str().is_empty()).unwrap_or(Path::new("."));
    fs::create_dir_all(dir)?;
    let mut tmp = tempfile::NamedTempFile::new_in(dir)?;
    serde_json::to_writer(&mut tmp, value)?;
    tmp.as_file().sync_all()?;
    tmp.persist(dest).with_context(|| format!("writing {}", dest.display()))?;
    Ok(())
}

fn load(kwg: &Asset, klv: &Asset) -> Result<(Kwg, Klv)> {
    let lex = Kwg::from_bytes(&kwg.read()?).map_err(anyhow::Error::msg)?;
    lex.word_map();
    let klv = Klv::from_bytes(&klv.read()?).map_err(anyhow::Error::msg)?;
    Ok((lex, klv))
}

/// Run `task(i)` for `i` in `0..n` on `threads` threads, each with its own
/// one-thread rayon pool so a search stays on the thread whose CPU is counted.
fn on_threads(threads: usize, n: usize, task: impl Fn(usize, &rayon::ThreadPool) -> Result<()> + Sync) -> Result<()> {
    let next = AtomicUsize::new(0);
    let failed = Mutex::new(None);
    std::thread::scope(|s| {
        for _ in 0..threads.max(1) {
            s.spawn(|| {
                let pool = match rayon::ThreadPoolBuilder::new().num_threads(1).build() {
                    Ok(pool) => pool,
                    Err(e) => { *failed.lock().unwrap() = Some(anyhow::Error::from(e)); return; }
                };
                loop {
                    if failed.lock().unwrap().is_some() { return; }
                    let i = next.fetch_add(1, Ordering::Relaxed);
                    if i >= n { return; }
                    if let Err(e) = pool.install(|| task(i, &pool)) {
                        failed.lock().unwrap().get_or_insert(e);
                        return;
                    }
                }
            });
        }
    });
    failed.into_inner().unwrap().map_or(Ok(()), Err)
}

/// Price every switch of a job that the cache does not already hold.
pub fn price(job: &Path, cache: &Path) -> Result<()> {
    let job: PriceJob = serde_json::from_slice(&fs::read(job)?)?;
    ensure!(job.schema == SCHEMA && job.worlds > 0 && !job.seed.is_empty(), "bad price job");
    job.judge.validate()?;
    let (lex, klv) = load(&job.kwg, &job.klv)?;
    let exe = arena_record::hash(&fs::read(std::env::current_exe()?)?);
    struct Work<'a> { position: &'a Position, root: Root, moves: [(Action, i32, String); 2], key: String,
        games: Mutex<Vec<Option<[Game; 2]>>>, left: AtomicUsize }
    let mut work = vec![];
    let mut cached = 0;
    for switch in &job.switches {
        let root = Root::restore(&switch.position, &lex)?;
        let rows = [root.legal(&switch.moves[0], &lex)?.2, root.legal(&switch.moves[1], &lex)?.2];
        ensure!(rows[0] != rows[1], "position {} lists one move twice", switch.position.id);
        let key = key(&switch.position, &rows, &job.judge, &job.seed, job.worlds, &job.kwg.sha256, &job.klv.sha256);
        if cache.join(format!("{key}.json")).exists() {
            cached += 1;
            continue;
        }
        let order = ordered(rows, &key);
        let moves = [root.legal(&order[0], &lex)?, root.legal(&order[1], &lex)?];
        work.push(Work { position: &switch.position, root, moves, key,
            games: Mutex::new(vec![None; job.worlds as usize]), left: AtomicUsize::new(job.worlds as usize) });
    }
    eprintln!("neutral-referee: {} switches, {cached} cached, {} to price at {} worlds", job.switches.len(), work.len(), job.worlds);
    let started = Instant::now();
    let done = AtomicUsize::new(0);
    let tasks: Vec<(usize, u64)> = (0..work.len()).flat_map(|i| (0..job.worlds).map(move |w| (i, w))).collect();
    on_threads(job.threads, tasks.len(), |t, pool| {
        let (i, world) = tasks[t];
        let item = &work[i];
        let deals = Deals::new(&lex, &item.root.view);
        let deal = deals.sample(deal_seed(item.position, &job.seed, world));
        let fork = deals.fork(&deal);
        let mut pair = [None, None];
        for (slot, (action, score, _)) in pair.iter_mut().zip(&item.moves) {
            let after = fork.play(&Candidate { action: *action, score: *score, prior: 0., samples: 0, mean: 0. });
            *slot = Some(play_out(after, &lex, &klv, &job.judge, |ply| search_seed(&item.key, world, ply), pool)?);
        }
        item.games.lock().unwrap()[world as usize] = Some([pair[0].unwrap(), pair[1].unwrap()]);
        if item.left.fetch_sub(1, Ordering::AcqRel) == 1 {
            let games = item.games.lock().unwrap().iter().map(|g| g.expect("every world played")).collect();
            let priced = Priced { schema: SCHEMA.into(), key: item.key.clone(), position: item.position.id.clone(),
                deal: item.position.deal, bag: item.position.bag,
                moves: [item.moves[0].2.clone(), item.moves[1].2.clone()], judge: job.judge.clone(),
                seed: job.seed.clone(), worlds: job.worlds, games, complete: 0, incomplete: 0, mp: 0., mp_se: 0.,
                spread: 0., spread_se: 0., cpu_seconds: 0., executable_sha256: exe.clone() }.summarise();
            publish(&cache.join(format!("{}.json", item.key)), &priced)?;
            let n = done.fetch_add(1, Ordering::Relaxed) + 1;
            eprintln!("neutral-referee: {n}/{} {} bag {} mp {:+.4} se {:.4} incomplete {} cpu {:.0}s wall {:.0}s",
                work.len(), priced.position, priced.bag, priced.mp, priced.mp_se, priced.incomplete,
                priced.cpu_seconds, started.elapsed().as_secs_f64());
        }
        Ok(())
    })
}

/// One player's choice at a panel position.
#[derive(Clone, Serialize, Deserialize, Debug)]
pub struct Choice {
    pub position: String,
    pub row: String,
    pub cpu_seconds: f64,
    pub trace: String,
}

/// Choose at every position with a native arm: `static` (the best
/// score-plus-leave move) or `native-d6` at the judge's work and `seed`.
pub fn choose(job: &Path, out: &Path) -> Result<()> {
    ensure!(!out.exists(), "{} already exists", out.display());
    let job: ChooseJob = serde_json::from_slice(&fs::read(job)?)?;
    ensure!(job.schema == SCHEMA, "bad choose job");
    match job.arm.as_str() {
        "static" => ensure!(job.judge.is_none(), "the static arm takes no judge"),
        "native-d6" => job.judge.as_ref().context("the native-d6 arm needs a judge")?.validate()?,
        other => anyhow::bail!("unknown arm {other}"),
    }
    let (lex, klv) = load(&job.kwg, &job.klv)?;
    let roots = job.positions.iter().map(|p| Root::restore(p, &lex)).collect::<Result<Vec<_>>>()?;
    let choices: Vec<Mutex<Option<Choice>>> = roots.iter().map(|_| Mutex::new(None)).collect();
    on_threads(job.threads, roots.len(), |i, pool| {
        let (position, view) = (&job.positions[i], &roots[i].view);
        let start = process_time::thread_cpu_ns()?;
        let (action, score, trace) = match &job.judge {
            None => {
                let best = crab_core::player::shortlist(&lex, &klv, view, 1).into_iter().next()
                    .context("no legal move")?;
                (best.action, best.score, "static score plus leave".into())
            }
            Some(judge) => {
                let table = v2::Table::new(TABLE);
                native_d6::choose(&table, &lex, &klv, view, position.bag,
                    seed_of(&format!("neutral-referee/choose/{}/{}/{}", job.seed, position.deal, position.prefix.len())),
                    Instant::now() + WATCHDOG, judge.worlds_per_turn, judge.late_nodes, pool)?
            }
        };
        let row = render(action, score);
        roots[i].legal(&row, &lex)?;
        *choices[i].lock().unwrap() = Some(Choice { position: position.id.clone(), row,
            cpu_seconds: (process_time::thread_cpu_ns()? - start) as f64 * 1e-9, trace });
        Ok(())
    })?;
    let choices: Vec<Choice> = choices.into_iter().map(|c| c.into_inner().unwrap().expect("chosen")).collect();
    publish(out, &json!({"schema": SCHEMA, "arm": job.arm, "judge": job.judge, "seed": job.seed,
        "kwg": job.kwg.sha256, "klv": job.klv.sha256, "choices": choices}))
}

pub fn run(args: &[String]) -> Result<()> {
    match args {
        [cmd, job, cache] if cmd == "price" => price(Path::new(job), Path::new(cache)),
        [cmd, job, out] if cmd == "choose" => choose(Path::new(job), Path::new(out)),
        _ => anyhow::bail!("neutral-referee price JOB.json CACHE_DIR | choose JOB.json OUT.json"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn position() -> Position {
        Position { id: "p".into(), deal: 7, prefix: vec!["8H AB 4".into()], bag: 80, cgp: String::new() }
    }

    fn judge() -> Judge {
        Judge { engine: "native-d6".into(), worlds_per_turn: 32, late_nodes: 4096, cpu_cap_seconds: 60. }
    }

    #[test]
    fn a_key_ignores_move_order_and_names_everything_else() {
        let (p, j) = (position(), judge());
        let ab = ["A".to_string(), "B".to_string()];
        let ba = ["B".to_string(), "A".to_string()];
        let k = key(&p, &ab, &j, "s", 32, "k", "l");
        assert_eq!(k, key(&p, &ba, &j, "s", 32, "k", "l"));
        assert_ne!(k, key(&p, &ab, &j, "t", 32, "k", "l"));
        assert_ne!(k, key(&p, &ab, &j, "s", 64, "k", "l"));
        assert_ne!(k, key(&p, &ab, &Judge { worlds_per_turn: 64, ..j.clone() }, "s", 32, "k", "l"));
        let mut q = p.clone();
        q.deal = 8;
        assert_ne!(k, key(&q, &ab, &j, "s", 32, "k", "l"));
        // The order depends on the key alone, not on how the job listed the moves.
        assert_eq!(ordered(ab.clone(), &k), ordered(ba, &k));
    }

    #[test]
    fn scalar_moves_round_trip_through_the_referee_and_the_row() {
        let board = [None; 225];
        for row in ["8D HAVEN 24", "H4 qUIT 12", "-AEE? 0", "(Pass) 0"] {
            let (action, score) = arena_record::action(row, &board, false).unwrap();
            let packed = scalar(&action).unwrap();
            assert_eq!(referee::Action::try_from(packed).unwrap(), action);
            assert_eq!(render(packed, score), row);
        }
    }
    #[test]
    fn summary_counts_incomplete_worlds_and_pairs_the_rest() {
        let g = |spread: Option<i32>| Game { spread, plies: 3, cpu_seconds: 1.,
            status: if spread.is_some() { Status::Complete } else { Status::CpuCap }, stopped_bag: None };
        let priced = Priced { schema: SCHEMA.into(), key: "k".into(), position: "p".into(), deal: 1, bag: 9,
            moves: ["a".into(), "b".into()], judge: judge(), seed: "s".into(), worlds: 4,
            games: vec![[g(Some(5)), g(Some(-5))], [g(Some(0)), g(Some(3))], [g(None), g(Some(1))], [g(Some(2)), g(Some(9))]],
            complete: 0, incomplete: 0, mp: 0., mp_se: 0., spread: 0., spread_se: 0., cpu_seconds: 0.,
            executable_sha256: String::new() }.summarise();
        assert_eq!((priced.complete, priced.incomplete), (3, 1));
        // Win against loss, draw against win, win against win.
        assert!((priced.mp - (1. - 0.5 + 0.) / 3.).abs() < 1e-12);
        assert!((priced.spread - (10. - 3. - 7.) / 3.).abs() < 1e-12);
        assert_eq!(priced.cpu_seconds, 8.);
    }
}
