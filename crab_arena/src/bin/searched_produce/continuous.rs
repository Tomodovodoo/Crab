//! Continuous self-play actor. Every turn at bag 8 or more searches four plies with
//! net-scored replies, at a budget class drawn per turn from the bag band's mix.
//! Bags 2-7 use the native CPU late policy, bags 0-1 the exact
//! solvers. Rows are the played line only, labelled with the settled outcome.
use super::*;
use crab_core::player::cutoff::inject;
use std::sync::atomic::AtomicBool;
#[path = "fork.rs"]
mod fork;
use fork::{Branch, Line, Rate, Rival, Sidecar};
pub(super) use fork::Attempt;

pub(super) const SCHEMA: &str = "continuous-outcome-v1";

#[derive(Clone, Copy)]
struct Shape {
    budget: u64,
    candidates: usize,
    reply: ReplySearch,
    /// Classes of 2,048 evaluations and up: bucketed injection, and racing when the
    /// race allocator is selected for an A/B test.
    deep: bool,
}

/// Budget classes: name, net evaluations, root candidates, first-reply width, deep.
/// Later plies are always scored at width 2. Every class allocates by successive
/// halving. Deep classes (2,048 evaluations and up) take bucketed injection. Paired-SE
/// racing is opt-in for A/B only: on 200 banked positions it was worse than
/// halving by 1.45 SE at deep-4096, saved 5% of evaluations and took 23% more wall time.
const CLASSES: [(&str, u64, usize, usize, bool); 5] = [
    ("ultrafast-256", 256, 8, 2, false),
    ("fast-512", 512, 12, 2, false),
    ("semideep-2048", 2048, 24, 4, true),
    ("deep-4096", 4096, 32, 4, true),
    ("deep-8192", 8192, 64, 4, true),
];

/// Percent of turns in each class, by the bag before the move: 31+, 15-30, 8-14.
const MIX: [(usize, [u64; 5]); 3] = [
    (31, [50, 45, 5, 0, 0]),
    (15, [25, 65, 5, 5, 0]),
    (8, [0, 44, 56, 0, 0]),
];

struct Settings {
    classes: Vec<Shape>,
    /// A/B opt-outs only. Both default on.
    race: bool,
    inject: bool,
    explore_turns: usize,
    explore_margin: f64,
    /// Static-leader protection at bag 15 or more. On by default since v22.
    protect_leader: bool,
    fork_rate: Rate,
}

/// Root bag from which the leader guard runs.
const GUARD_MIN_BAG: usize = 15;

/// The leader guard for one search. Halving turns at bag 15 or more always
/// carry it, so threats are logged either way: Some(true) protects field
/// index 0 through every cut before the final two, Some(false) only records
/// threats and is trace-identical to v19. None elsewhere.
///
/// v21 assigned protect or control 50:50 per turn. The pre-registered read over
/// b301-b305 found +0.00628 terminal MP per eligible turn (SE 0.00152) and
/// +2.6% games/h, so v22 protects every eligible turn.
fn leader_guard(protect: bool, raced: bool, bag: usize) -> Option<bool> {
    (!raced && bag >= GUARD_MIN_BAG).then_some(protect)
}

/// Played probability of each sorted finalist rank under the v19 rule: uniform
/// over the qualifying prefix when the turn explored, else the leader.
fn play_probs(ranks: usize, explore: Option<usize>) -> Vec<f64> {
    (0..ranks)
        .map(|r| match explore {
            Some(n) if r < n => 1. / n as f64,
            Some(_) => 0.,
            None => f64::from(u8::from(r == 0)),
        })
        .collect()
}

/// One receipt line for a probe turn. Reads finished search output only.
#[allow(clippy::too_many_arguments)]
fn decision_receipt(
    turn: &Turn,
    arms: &[crab_core::player::Candidate],
    static_leader: Action,
    cap: u64,
    protect: bool,
    cuts: greedy::LeaderCuts,
    pick: usize,
) -> Value {
    let id = |c: &crab_core::player::Candidate| ActionRecord::new(c.action, c.score);
    let probs = play_probs(arms.len().min(4), turn.explore);
    let finalists: Vec<_> = arms
        .iter()
        .take(4)
        .zip(&probs)
        .map(|(c, p)| json!({"move":id(c),"samples":c.samples,"mean":c.mean,"play_prob":p,"static":c.action == static_leader}))
        .collect();
    let leader = arms.iter().find(|c| c.action == static_leader);
    json!({"seed":turn.seed,"ply":turn.ply,"seat":turn.seat,"bag":turn.bag,"cap":cap,
        "arm":if protect {"protect"} else {"off"},
        "opportunity":cuts.threatened > 0,"triggered":protect && cuts.threatened > 0,
        "threatened_cuts":cuts.threatened,"protected_cuts":cuts.protected,
        "field_size":arms.len(),"static":leader.map(|c| json!({"move":id(c),"samples":c.samples,"mean":c.mean})),
        "finalists":finalists,"explore":turn.explore,"played":id(&arms[pick]),"played_rank":pick})
}

/// Suffix seeds that start from the same roster entry, with the entry index.
struct Siblings {
    group: u64,
    seeds: Vec<u64>,
}

/// The class of a turn at `bag` (8 or more), fixed by the seed and ply.
fn turn_class(seed: u64, ply: u16, bag: usize) -> usize {
    use sha2::{Digest, Sha256};
    let mut h = Sha256::new();
    h.update(b"continuous-class");
    h.update(seed.to_le_bytes());
    h.update(ply.to_le_bytes());
    let d = h.finalize();
    let draw = u64::from_le_bytes(d[..8].try_into().unwrap()) % 100;
    let mix = MIX.iter().find(|(low, _)| bag >= *low).map_or(MIX[2].1, |m| m.1);
    let mut upto = 0;
    for (class, percent) in mix.iter().enumerate() {
        upto += percent;
        if draw < upto {
            return class;
        }
    }
    unreachable!("class mix sums to 100")
}

struct Actor<'a> {
    k: &'a Kwg,
    l: &'a Klv,
    pool: &'a rayon::ThreadPool,
    batch: usize,
    s: Settings,
}

fn settled_label(spread: i32) -> (f64, Vec<f32>) {
    let mut e = Estimate::new();
    e.settled(spread);
    (e.mp, e.mean_pmf())
}

impl Actor<'_> {
    /// Keep main-line failures fatal. Once the main game is complete, a failed
    /// or interrupted rival is logged beside that game without a partial pair.
    fn game(
        &self,
        seed: u64,
        entry: Option<&Entry>,
        siblings: Option<&Siblings>,
        slots: &mut Slots<Client<LeafCriticInput>>,
        stop: &dyn Fn() -> bool,
        timing: &cutoff::PipelineTiming,
        cfg: &Value,
    ) -> Result<Option<(Line, Option<Attempt>)>> {
        let Some(mut main) = self.line(seed, entry, siblings, slots, stop, timing, None)? else {
            return Ok(None);
        };
        let Some(branch) = main.branch.take() else {
            return Ok(Some((main, None)));
        };
        let start = Instant::now();
        let before = slots.scorer().submitted_rows();
        let root = branch.root();
        let result = self.line(seed, None, None, slots, stop, timing, Some(branch))
            .and_then(|line| line.context("actor fork interrupted by stop file"))
            .and_then(|rival| Sidecar::new(&main, rival, root, cfg));
        let attempt = Attempt {
            result,
            elapsed_us: start.elapsed().as_micros() as u64,
            net_evaluations: slots.scorer().submitted_rows() - before,
        };
        Ok(Some((main, Some(attempt))))
    }

    #[allow(clippy::too_many_lines)]
    fn line(
        &self,
        seed: u64,
        entry: Option<&Entry>,
        siblings: Option<&Siblings>,
        slots: &mut Slots<Client<LeafCriticInput>>,
        stop: &dyn Fn() -> bool,
        timing: &cutoff::PipelineTiming,
        resume: Option<Branch>,
    ) -> Result<Option<Line>> {
        let mut game = Referee::with_opening_scores(seed, [0, 0]);
        let mut rng = StdRng::seed_from_u64(seed ^ 0x51c0_7e11_0c0a_7a11);
        let mut tape = Tape::default();
        let mut keeps = [[0u8; 27]; 2];
        let explore = entry.is_none();
        if let Some(e) = entry {
            game = e.game.clone();
            game.reshuffle_remaining_bag(seed);
            tape = e.tape;
            keeps = e.keeps;
        }
        let mut records = Vec::new();
        let mut turns = Vec::new();
        let mut proofs = [0; 3];
        let mut leaves = 0;
        let mut seat_turns = [0usize; 2];
        // Each seat's root MP from its previous searched turn, for the injection trigger.
        let mut last_mp: [Option<f64>; 2] = [None, None];
        // The searched MP of the move played on the previous ply, for the probe prior.
        let mut played_mp: Option<f64> = None;
        let mut ply = 0u16;
        let mut branch = None;
        let mut forced = None;
        let threshold = if let Some(b) = resume {
            game = b.game;
            rng = b.rng;
            tape = b.tape;
            keeps = b.keeps;
            ply = b.ply;
            seat_turns = b.seat_turns;
            last_mp = b.last_mp;
            forced = Some(b.rival);
            None
        } else if entry.is_none() {
            self.s.fork_rate.threshold(seed)
        } else {
            None
        };
        let table = v2::Table::new(1 << 15);
        let (spread, certificate) = loop {
            let turn_start = Instant::now();
            if stop() {
                return Ok(None);
            }
            let obs = game.observation(Seat::First);
            let mover = obs.public.turn;
            let view = View::of(&game.observation(seat(mover)));
            let mut turn = turn_record(seed, ply, mover, obs.bag_size, &view);
            if obs.public.terminal {
                turn.terminal_spread = Some(view.scores[0] - view.scores[1]);
                turns.push(turn);
                break (obs.public.scores[0] - obs.public.scores[1], None);
            }
            if obs.bag_size == 0 {
                let solved = proof(self.k, &table, &game, &mut proofs)?;
                let last = 1 - mover;
                records.push(Record {
                    entry_tag: entry.map(|_| "late-entry"),
                    teacher: None,
                    row: tape.empty_row(&game, ply),
                    seed,
                    root_ply: ply,
                    root_seat: last,
                    root_bag: 0,
                    rank: 0,
                    static_rank: None,
                    static_best: false,
                    action: None,
                    static_action: None,
                    contrast: Contrast::default(),
                    played: true,
                    selection_mp: 0.,
                    selection_worlds: 0,
                    public_held_out_mp: None,
                    searched_mp: 0.,
                    searched_pmf: Vec::new(),
                    worlds: 0,
                    se: 0.,
                    final_spread: 0,
                    exact_spread: solved.map(|v| oriented(v, last)),
                });
                turn.search_mode = Some("proof");
                if let Some(v) = solved {
                    let exact = oriented(v, mover);
                    turn.proof_seat = Some(mover);
                    turn.proof_ply = Some(ply);
                    turn.exact_spread = Some(exact);
                    turn.exact_mp = Some(mp(exact));
                    turn.turn_wall_us = turn_start.elapsed().as_micros() as u64;
                    turns.push(turn);
                    break (v, Some(ply));
                }
            }
            let until = Instant::now() + Duration::from_secs(86400);
            let prior = match (ply, entry, played_mp) {
                (0, None, _) => (0.5, "opener"),
                (_, _, Some(m)) => (1. - m, "previous-played"),
                _ => (0.5, "no-previous"),
            };
            played_mp = None;
            // Retry on the next eligible turn if this one has no distinct rival.
            let nominate = branch.is_none() && ply > 0
                && threshold.is_some_and(|t| (2..=usize::from(t)).contains(&obs.bag_size));
            let mut rival = None;
            let (action, score) = if let Some(r) = forced.take() {
                turn.search_mode = Some("actor-rival");
                played_mp = r.mp;
                (r.action, r.score)
            } else if obs.bag_size < 8 {
                last_mp[mover] = None;
                turn.search_mode.get_or_insert("native-late");
                match late_choice(self.k, self.l, &table, &view, obs.bag_size) {
                    Some(action) => action,
                    None => {
                        let c = cutoff::search_batched(
                            self.k,
                            self.l,
                            &view,
                            cutoff::deep_candidates(self.k, self.l, &view),
                            rng.r#gen(),
                            until,
                            1024,
                            self.pool,
                            cutoff::DEEP,
                            cutoff::Evaluation::FixedPrunedNative,
                            |_, _| (),
                            |_, _, _| unreachable!(),
                        );
                        (c.action, c.score)
                    }
                }
            } else {
                let class = turn_class(seed, ply, obs.bag_size);
                let shape = self.s.classes[class];
                turn.search_mode = Some(CLASSES[class].0);
                slots.root_exchanges = [tape.exchanges[mover], tape.exchanges[1 - mover]];
                let mut field = cutoff::deep_candidates(self.k, self.l, &view);
                field.truncate(shape.candidates);
                // The probe protects this identity: field index 0, the first score-plus-leave move.
                let static_leader = field[0].action;
                let mut injected = Vec::new();
                if self.s.inject && shape.deep && obs.bag_size <= inject::MAX_BAG {
                    let (win_prob, source) = match last_mp[mover] {
                        Some(m) => (m, "previous-root"),
                        None => (inject::static_win_prob(view.scores[0] - view.scores[1], obs.bag_size), "static-spread"),
                    };
                    if let Some(stance) = inject::Stance::of(win_prob) {
                        // One generation pass: the field is this list's prefix.
                        let wide = crab_core::player::shortlist(self.k, self.l, &view, inject::WIDE);
                        ensure!(wide.iter().zip(&field).all(|(a, b)| a.action == b.action), "wide shortlist prefix differs");
                        injected = inject::inject(&view, &wide, &mut field, stance);
                        turn.injection = Some(Injection {
                            stance: stance.name(),
                            win_prob,
                            win_prob_source: source,
                            injected: injected.len(),
                            injected_won: false,
                        });
                    }
                }
                ensure!(field[0].action == static_leader, "injection moved field index 0");
                let raced = self.s.race && shape.deep;
                let budget = if raced {
                    greedy::ReplyBudget::Race(greedy::RaceRule::self_play(shape.budget))
                } else {
                    greedy::ReplyBudget::Evaluations(shape.budget)
                };
                // Successive halving at bag 15 or more only.
                slots.leader_guard = leader_guard(self.s.protect_leader, raced, obs.bag_size);
                let start_rows = slots.scorer().submitted_rows();
                let selection_seed = rng.r#gen();
                turn.selection_world_seed = Some(selection_seed);
                let selected = greedy::search_reply_halving(
                    self.k,
                    self.l,
                    &view,
                    field,
                    selection_seed,
                    until,
                    budget,
                    self.pool,
                    Horizon::FourFromBag(0),
                    self.batch,
                    greedy::Valuation::ModelWithEmptyLeaves,
                    slots,
                    timing,
                    LeafCriticInput::from_leaf,
                    shape.reply,
                )
                .map_err(anyhow::Error::msg)?;
                let guard = slots.leader_guard.take();
                let cuts = slots.leader_cuts;
                turn.depth_rounds.clone_from(&slots.depth_rounds);
                turn.race = slots.race;
                if let Some(i) = &mut turn.injection {
                    i.injected_won = injected.contains(&selected.action);
                }
                turn.selection_evaluations = slots.scorer().submitted_rows() - start_rows;
                ensure!(
                    turn.selection_evaluations <= shape.budget,
                    "selection exceeded net-evaluation budget"
                );
                turn.selection_rollouts = selected.candidates.iter().map(|c| c.samples).sum();
                leaves += turn.selection_rollouts;
                // Halving ranks the surviving pair first.
                let leader_final = selected.candidates.iter().take(2).any(|c| c.action == static_leader);
                let mut arms = selected.candidates;
                arms.sort_by(|a, b| b.samples.cmp(&a.samples).then_with(|| b.mean.total_cmp(&a.mean)));
                ensure!(arms[0].action == selected.action);
                turn.finalist_means = arms.iter().take(4).map(|a| a.mean).collect();
                last_mp[mover] = Some(arms[0].mean);
                let mut pick = 0;
                if explore && seat_turns[mover] < self.s.explore_turns {
                    let best = arms[0].mean;
                    let near = arms
                        .iter()
                        .take(4)
                        .take_while(|a| a.samples > 0 && a.mean >= best - self.s.explore_margin)
                        .count()
                        .max(1);
                    pick = rng.gen_range(0..near);
                    turn.explore = Some(near);
                    turn.explore_rank = Some(pick);
                }
                played_mp = Some(arms[pick].mean);
                if nominate {
                    rival = Rival::searched(&arms, pick);
                }
                if let Some(protect) = guard {
                    ensure!(protect || cuts.protected == 0, "leader guard protected while off");
                    if protect && cuts.threatened > 0 {
                        ensure!(leader_final, "protected leader lost before the final two");
                    }
                    let suffix_start = siblings.filter(|_| ply == 0).map(|s| {
                        let cap_of = |sib: u64| CLASSES[turn_class(sib, 0, obs.bag_size)].1;
                        let cap = cap_of(seed);
                        SuffixStart {
                            group: s.group,
                            cap,
                            repeated: s.seeds.iter().any(|&o| o != seed && cap_of(o) == cap),
                        }
                    });
                    turn.leader_probe = Some(LeaderProbe {
                        assignment: if protect { "protect" } else { "off" },
                        opportunity: cuts.threatened > 0,
                        triggered: protect && cuts.threatened > 0,
                        threatened_cuts: cuts.threatened,
                        protected_cuts: cuts.protected,
                        prior: prior.0,
                        prior_source: prior.1,
                        played_static: arms[pick].action == static_leader,
                        terminal_mover_mp: None,
                        suffix_start,
                    });
                    turn.decision = Some(decision_receipt(&turn, &arms, static_leader, shape.budget, protect, cuts, pick));
                }
                (arms[pick].action, arms[pick].score)
            };
            if stop() {
                return Ok(None);
            }
            if nominate {
                if obs.bag_size < 8 {
                    rival = Rival::late(self.k, self.l, &view, action);
                }
                if let Some(rival) = rival {
                    branch = Some(Branch {
                        game: game.clone(), rng: rng.clone(), tape, keeps, ply, seat_turns, last_mp, rival,
                    });
                }
            }
            // The played afterstate, encoded exactly as search leaves see it.
            if obs.bag_size >= 2 {
                let mut fork = game.clone();
                play(self.k, &mut fork, action, score)?;
                let mut after_tape = tape;
                after_tape.push(mover, action, score);
                let mut kept = keeps;
                let used = action.consumed();
                kept[mover] = std::array::from_fn(|i| view.rack[i] - used[i]);
                let mut row = after_tape.row(&fork, kept, ply + 1, 1);
                // A sixth scoreless move settles private rack points. Keep them out of the input.
                row.scores = [view.scores[0] + score, view.scores[1]];
                records.push(Record {
                    entry_tag: entry.map(|_| "late-entry"),
                    teacher: None,
                    seed,
                    root_ply: ply,
                    root_seat: mover,
                    root_bag: obs.bag_size,
                    rank: 0,
                    static_rank: None,
                    static_best: false,
                    action: Some(ActionRecord::new(action, score)),
                    static_action: None,
                    contrast: Contrast::default(),
                    played: true,
                    selection_mp: 0.,
                    selection_worlds: 0,
                    public_held_out_mp: None,
                    searched_mp: 0.,
                    searched_pmf: Vec::new(),
                    worlds: 0,
                    se: 0.,
                    final_spread: 0,
                    exact_spread: None,
                    row,
                });
            }
            turn.action = Some(ActionRecord::new(action, score));
            turn.turn_wall_us = turn_start.elapsed().as_micros() as u64;
            turns.push(turn);
            seat_turns[mover] += 1;
            let used = action.consumed();
            keeps[mover] = std::array::from_fn(|i| view.rack[i] - used[i]);
            play(self.k, &mut game, action, score)?;
            tape.push(mover, action, score);
            ply = ply.checked_add(1).context("ply overflow")?;
        };
        for t in &mut turns {
            if let Some(p) = &mut t.leader_probe {
                p.terminal_mover_mp = Some(mp(oriented(spread, t.seat)));
            }
        }
        for r in &mut records {
            r.final_spread = oriented(spread, r.root_seat);
            r.row.spread = r.final_spread;
            r.row.proof_ply = certificate;
            let (m, pmf) = settled_label(r.exact_spread.unwrap_or(r.final_spread));
            r.searched_mp = m;
            r.searched_pmf = pmf;
        }
        Ok(Some(Line { records, turns, leaves, branch }))
    }
}

fn flag<'a>(rest: &'a [String], name: &str) -> Option<&'a str> {
    rest.chunks(2).find(|p| p[0] == name).and_then(|p| p.get(1)).map(String::as_str)
}

/// searched-produce --continuous KWG KLV MODEL OUT GENERATION FIRST_SEED GAMES WORKERS BATCH [flags]
pub(super) fn run(args: &[String]) -> Result<()> {
    let [graph, klv, checkpoint, out, generation, first, games, workers, batch, rest @ ..] = args
    else {
        anyhow::bail!(
            "searched-produce --continuous KWG KLV MODEL OUT GENERATION FIRST_SEED GAMES WORKERS BATCH [--allocator halving|race] [--inject true|false] [--two-ended true|false] [--explore-turns N] [--explore-margin MP] [--protect-leader true|false] [--actor-forks full|half|off] [--whole N] [--entry-roster F --entry-bag B --suffixes N] [--drain-file PATH] [--status-file PATH] [--seconds S] [--pin true|false]"
        )
    };
    ensure!(rest.len() % 2 == 0, "expected flag and value pairs");
    for p in rest.chunks(2) {
        ensure!(
            matches!(
                p[0].as_str(),
                "--allocator" | "--inject" | "--two-ended" | "--explore-turns" | "--whole" | "--status-file" | "--threads" | "--natural-shape"
                    | "--explore-margin" | "--protect-leader" | "--entry-roster" | "--entry-bag" | "--suffixes"
                    | "--drain-file" | "--seconds" | "--pin" | "--actor-forks"
            ),
            "unknown flag {}",
            p[0]
        );
    }
    if flag(rest, "--pin").unwrap_or("true") == "true" {
        gen0::pin_workstation()?;
    }
    let generation: u32 = generation.parse()?;
    let first: u64 = first.parse()?;
    let games: usize = games.parse()?;
    let workers: usize = workers.parse()?;
    let batch: usize = batch.parse()?;
    let explore_turns: usize = flag(rest, "--explore-turns").unwrap_or("4").parse()?;
    let explore_margin: f64 = flag(rest, "--explore-margin").unwrap_or("0.02").parse()?;
    let entry_bag: usize = flag(rest, "--entry-bag").unwrap_or("20").parse()?;
    let suffixes: usize = flag(rest, "--suffixes").unwrap_or("4").parse()?;
    let seconds: u64 = flag(rest, "--seconds").unwrap_or("604800").parse()?;
    let threads: usize = flag(rest, "--threads").unwrap_or("12").parse()?;
    ensure!((1..=24).contains(&threads));
    let drain = flag(rest, "--drain-file").map(std::path::PathBuf::from);
    let status = flag(rest, "--status-file").map(std::path::PathBuf::from);
    // Seeds first..first+whole are whole games; the rest enter from the roster.
    let whole: usize = flag(rest, "--whole").map_or(Ok(games), str::parse)?;
    ensure!(whole <= games);
    ensure!(
        games > 0
            && (1..=64).contains(&workers)
            && matches!(batch, 128 | 256)
            && explore_turns <= 8
            && (0.0..=0.1).contains(&explore_margin)
    );
    first.checked_add(games as u64).context("seed range")?;
    ensure!(
        factual::digest(Path::new(graph))? == factual::GRAPH
            && factual::digest(Path::new(klv))? == gen0::KLV_SHA256
    );
    // A/B opt-out: --two-ended false deals both seats' refills from the back.
    let two_ended = match flag(rest, "--two-ended").unwrap_or("true") {
        "true" => true,
        "false" => false,
        other => anyhow::bail!("--two-ended takes true or false, not {other}"),
    };
    let shape = |k: usize, budget: u64, candidates: usize, deep: bool| -> Result<Shape> {
        let reply = ReplySearch::new(k, "every")
            .and_then(|r| r.with_later_k(Some(2)))
            .map_err(anyhow::Error::msg)?
            .with_two_ended(two_ended);
        Ok(Shape { budget, candidates, reply, deep })
    };
    let classes = CLASSES.iter().map(|&(_, budget, candidates, k, deep)| shape(k, budget, candidates, deep)).collect::<Result<Vec<_>>>()?;
    // A/B switches: --allocator race races deep classes, --inject false disables injection.
    let race = match flag(rest, "--allocator").unwrap_or("halving") {
        "race" => true,
        "halving" => false,
        other => anyhow::bail!("unknown allocator {other}"),
    };
    let inject = match flag(rest, "--inject").unwrap_or("true") {
        "true" => true,
        "false" => false,
        other => anyhow::bail!("--inject takes true or false, not {other}"),
    };
    // Static-leader protection is the default. --protect-leader false exists only as
    // the off arm of a future A/B test: it plays exactly as v19 and still logs threats.
    let protect_leader = match flag(rest, "--protect-leader").unwrap_or("true") {
        "true" => true,
        "false" => false,
        other => anyhow::bail!("--protect-leader takes true or false, not {other}"),
    };
    // Half and off price throughput at the same actor and source seeds.
    let fork_rate = match flag(rest, "--actor-forks").unwrap_or("off") {
        "full" => Rate::Full,
        "half" => Rate::Half,
        "off" => Rate::Off,
        other => anyhow::bail!("unknown actor fork rate {other}"),
    };
    let settings = Settings { classes, race, inject, explore_turns, explore_margin, protect_leader, fork_rate };
    let class_json: Vec<_> = CLASSES.iter().map(|&(name, budget, candidates, k, deep)| json!({"name":name,"net_evaluations":budget,
        "candidates":candidates,"reply_k":k,"reply_later_k":2,
        "two_ended":two_ended,"allocator":if deep && race {"paired-se-race"} else {"successive-halving"},"injection":deep && inject})).collect();
    let rule = greedy::RaceRule::self_play(0);
    let race_json = json!({"warmup_share":rule.warmup_share,"z":rule.z,"stop_se":rule.stop_se,"min_prune_worlds":rule.min_prune_worlds,
        "pair_se_worlds":rule.pair_se_worlds,"early_stop_worlds":rule.early_stop_worlds,"sd_floor":rule.sd_floor,
        "rule":"warmup block on the whole field, then equal blocks of unseen common worlds on survivors; prune at z SE of the paired lead; never keep more than halving; stop at stop_se over the runner-up or when the next block does not fit"});
    let inject_json = json!({"max_bag":inject::MAX_BAG,"ahead_at":0.75,"behind_at":0.25,"ahead_closing_or_stuck":inject::AHEAD_CLOSING,
        "ahead_high_tiles":inject::AHEAD_TILES,"high_tiles":inject::HIGH_TILES,"behind_exchanges":inject::BEHIND_EXCHANGES,
        "behind_opening_or_leave":inject::BEHIND_OPENING,"high_leave":inject::HIGH_LEAVE,"width":inject::WIDE,
        "win_prob":"previous own searched root MP, else static spread-by-bag logistic"});
    let mix_json: Vec<_> = MIX.iter().map(|(low, p)| json!({"min_bag":low,"percent":p})).collect();
    let mut cfg = json!({"schema":SCHEMA,"generation":generation,"binary":factual::digest(&std::env::current_exe()?)?,
        "actor_forks":fork_rate,
        "checkpoint":factual::digest(Path::new(checkpoint))?,"graph":factual::GRAPH,"klv":gen0::KLV_SHA256,
        "budget_unit":"net-evaluations","reply_view":greedy::reply::REPLY_VIEW,"cutoff_view":greedy::reply::CUTOFF_VIEW,
        "plies":4,"classes":class_json,"class_mix":mix_json,"class_rule":"sha256(continuous-class, seed, ply) mod 100 into the bag band's mix",
        "explore":{"turns_per_seat":explore_turns,"margin_mp":explore_margin,"rule":"uniform among top-4 finalists within margin of the best"},
        "leader_guard":{"min_bag":GUARD_MIN_BAG,"protect":protect_leader,
            "rule":"protect field index 0 through every halving cut before the final two by swapping it for the last survivor; never forced to win the final two"},
        "late_policy":"native-fixed-pruned-1024","empty_policy":"v2-proof","race":if race {race_json} else {Value::Null},"injection":inject_json,
        "target":"settled-outcome","threads":threads,"td_lambda":null,"batch":batch,"common_worlds":0});
    let out = Path::new(out);
    fs::create_dir_all(out)?;
    let k = Kwg::from_bytes(&fs::read(graph)?).map_err(anyhow::Error::msg)?;
    let suffix_games = games - whole;
    let entries = if suffix_games == 0 {
        Vec::new()
    } else {
        ensure!(suffixes > 0, "missing suffix count");
        let roster = flag(rest, "--entry-roster").context("missing entry roster")?;
        let selected = late_entry::continuous_entries(&k, Path::new(roster), entry_bag, suffix_games.div_ceil(suffixes))?;
        cfg["entry_roster"] = json!({"first":first + whole as u64,"games":suffix_games,"suffixes":suffixes,"entry_bag":entry_bag});
        if !selected.skipped.is_empty() {
            cfg["entry_roster"]["skipped_sources"] = json!(selected.skipped);
            cfg["entry_roster"]["replacement_sources"] = json!(selected.replacements);
        }
        selected.entries
    };
    k.word_map();
    let l = Klv::from_bytes(&fs::read(klv)?).map_err(anyhow::Error::msg)?;
    let pool = rayon::ThreadPoolBuilder::new().num_threads(threads).build()?;
    let actor = Actor { k: &k, l: &l, pool: &pool, batch, s: settings };
    let (broker, clients) = Broker::new(workers, batch).map_err(anyhow::Error::msg)?;
    let net = LeafCritic::load(Path::new(checkpoint), Precision::F16).map_err(anyhow::Error::msg)?;
    ensure!(net.is_v2());
    let mut device = LeafSlots::new(net, batch).map_err(anyhow::Error::msg)?;
    // Fixed shape pads every batch to the full physical size. Natural shape rounds a
    // partial batch up to the next power of two, so thin batches cost less device time.
    let natural = flag(rest, "--natural-shape").unwrap_or("false") == "true";
    if !natural {
        device.use_fixed_shape();
    }
    cfg["natural_shape"] = natural.into();
    // A receipt shows which kernels produced it. "0" in the environment is the A/B opt-out.
    for kernel in crab_inference::spatial::LIVE_KERNELS {
        cfg["kernels"][kernel] = crab_inference::spatial::live_kernel(kernel).into();
    }
    // The product groups whose sums the scorer carries in FP16. None under CRAB_LEAF_ACC16=0.
    cfg["fp16_sum_groups"] = crab_inference::spatial::acc16_groups().into();
    // Whether the scorer's 3x3 convolutions run through cuDNN with FP16 sums.
    cfg["cudnn_conv"] = device.cudnn_conv().into();
    device.prime_workspace().map_err(anyhow::Error::msg)?;
    // Interleave the suffix stream evenly through the whole-game stream.
    let mut order: Vec<(f64, u64)> = (0..whole as u64)
        .map(|i| ((i as f64 + 0.5) / whole as f64, first + i))
        .chain((0..suffix_games as u64).map(|i| ((i as f64 + 0.5) / suffix_games as f64, first + whole as u64 + i)))
        .collect();
    order.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
    let todo: Vec<u64> = order
        .into_iter()
        .map(|(_, s)| s)
        .filter(|s| !out.join(format!("game-{s}")).exists())
        .collect();
    let start_status = Instant::now();
    let active = AtomicUsize::new(workers);
    let published = AtomicUsize::new(0);
    let write_status = |draining: bool| {
        if let Some(p) = &status {
            let body = json!({"pid":std::process::id(),"active_workers":active.load(Ordering::Relaxed),"workers":workers,
                "published":published.load(Ordering::Relaxed),"draining":draining,"elapsed_seconds":start_status.elapsed().as_secs_f64()});
            let tmp = p.with_extension("tmp");
            if fs::write(&tmp, body.to_string()).is_ok() {
                let _ = fs::rename(&tmp, p);
            }
        }
    };

    // Decision receipts: one JSON line per guarded turn, one file per producer process.
    let decisions = {
        let path = out.join(format!("leader-decisions-{generation}-{first}-{}.jsonl", std::process::id()));
        Some(std::sync::Mutex::new(fs::OpenOptions::new().create(true).append(true).open(path)?))
    };
    let next = AtomicUsize::new(0);
    let start = Instant::now();
    let end = start + Duration::from_secs(seconds);
    let draining = AtomicBool::new(false);
    let drain_check = || {
        if draining.load(Ordering::Relaxed) {
            return true;
        }
        let d = Instant::now() >= end || drain.as_ref().is_some_and(|p| p.exists());
        if d {
            draining.store(true, Ordering::Relaxed);
        }
        d
    };
    // A hard stop aborts unfinished lines. A drain only stops new games.
    let hard_stop = std::env::var_os("CRAB_SCORER_STOP_FILE").map(std::path::PathBuf::from);
    let stopped = || hard_stop.as_ref().is_some_and(|p| p.exists());
    let (parts, serving) = std::thread::scope(|scope| -> Result<_> {
        let mut threads = Vec::new();
        for client in clients {
            let (actor, next, todo, cfg, entries, decisions) = (&actor, &next, &todo, &cfg, &entries, &decisions);
            let (drain_check, stopped) = (&drain_check, &stopped);
            let (active, published, write_status) = (&active, &published, &write_status);
            let draining_flag = &draining;
            threads.push(scope.spawn(move || -> Result<_> {
                let mut slots = Slots::with_slots(client, 2, true).map_err(anyhow::Error::msg)?;
                let timing = cutoff::PipelineTiming::default();
                let mut parts = Vec::new();
                while !drain_check() && !stopped() {
                    let Some(&seed) = todo.get(next.fetch_add(1, Ordering::Relaxed)) else { break };
                    let entry = if seed < first + whole as u64 { None } else {
                        Some(entries.get((seed - first - whole as u64) as usize / suffixes).context("missing entry")?)
                    };
                    let siblings = entry.map(|_| {
                        let group = (seed - first - whole as u64) / suffixes as u64;
                        let lo = group * suffixes as u64;
                        let hi = (lo + suffixes as u64).min(suffix_games as u64);
                        Siblings { group, seeds: (lo..hi).map(|j| first + whole as u64 + j).collect() }
                    });
                    let result = match actor.game(seed, entry, siblings.as_ref(), &mut slots, stopped, &timing, cfg) {
                        Ok(r) => r,
                        Err(e) => {
                            // Stop handing out seeds so the fault surfaces at once.
                            draining_flag.store(true, Ordering::Relaxed);
                            return Err(e.context(format!("game {seed}")));
                        }
                    };
                    let Some((Line { records: rows, turns, leaves, .. }, side)) = result else { break };
                    let mut config = cfg.clone();
                    if let Some(e) = entry {
                        config["entry"] = e.provenance.clone();
                        config["entry"]["reshuffle_seed"] = seed.into();
                    }
                    let explored = turns.iter().filter(|t| t.explore.is_some()).count();
                    config["explored_turns"] = explored.into();
                    for (name, ..) in CLASSES {
                        config["class_turns"][name] = turns.iter().filter(|t| t.search_mode == Some(name)).count().into();
                    }
                    parts.push(publish(out, &config, seed, &rows, &turns, leaves, &mut Default::default(), side.as_ref())?);
                    if let Some(file) = decisions {
                        use std::io::Write;
                        let mut lines = String::new();
                        for d in turns.iter().filter_map(|t| t.decision.as_ref()) {
                            lines.push_str(&d.to_string());
                            lines.push('\n');
                        }
                        let mut f = file.lock().map_err(|_| anyhow::anyhow!("decision receipt lock poisoned"))?;
                        f.write_all(lines.as_bytes())?;
                    }
                    published.fetch_add(1, Ordering::Relaxed);
                    write_status(drain_check());
                }
                active.fetch_sub(1, Ordering::Relaxed);
                write_status(true);
                Ok(parts)
            }));
        }
        let serving = broker.serve_leaf(&mut device).map_err(anyhow::Error::msg)?;
        let mut parts = Vec::new();
        for t in threads {
            parts.extend(t.join().map_err(|_| anyhow::anyhow!("producer worker panicked"))??);
        }
        Ok((parts, serving))
    })?;
    let elapsed = start.elapsed().as_secs_f64();
    let total = |key: &str| parts.iter().map(|p| p[key].as_u64().unwrap_or(0)).sum::<u64>();
    let runs = parts.len();
    let report = json!({"schema":"continuous-production-v1","settings":cfg,"new_games":runs,"elapsed_seconds":elapsed,
        "actor_forks":fork_rate,"fork_pairs":parts.iter().filter(|p| p.get("actor_pair_sha256").is_some()).count(),
        "fork_failures":parts.iter().filter(|p| p.get("fork_error").is_some()).count(),
        "fork_net_evaluations":total("fork_net_evaluations"),"fork_leaf_search_rollouts":total("fork_leaf_search_rollouts"),
        "fork_worker_seconds":total("fork_wall_us") as f64/1e6,
        "rows":total("rows"),"turns":total("turns"),
        "class_turns":CLASSES.iter().map(|(name, ..)| (name.to_string(), parts.iter().map(|p| p["class_turns"][name].as_u64().unwrap_or(0)).sum::<u64>().into())).collect::<serde_json::Map<_, _>>(),
        "explored_turns":total("explored_turns"),"net_evaluations":total("net_evaluations"),
        "turn_worker_seconds":total("turn_wall_us") as f64/1e6,"bag2_7_worker_seconds":total("bag2_7_wall_us") as f64/1e6,
        "games_per_hour":3600.*runs as f64/elapsed,"rows_per_hour":3600.*total("rows") as f64/elapsed,
        "drained":draining.load(Ordering::Relaxed),"hard_stopped":stopped(),"broker":serving,"workers":workers});
    let receipt = out.join(format!("receipt-continuous-{generation}-{first}-{}.json", std::process::id()));
    write_json(&receipt, &report)?;
    println!("{}", serde_json::to_string(&report)?);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_receipt_reads_without_changing_choice_or_rng() {
        assert_eq!(play_probs(4, None), vec![1., 0., 0., 0.]);
        assert_eq!(play_probs(4, Some(2)), vec![0.5, 0.5, 0., 0.]);
        assert_eq!(play_probs(3, Some(1)), vec![1., 0., 0.]);
        let p = play_probs(4, Some(3));
        assert!((p.iter().sum::<f64>() - 1.).abs() < 1e-12);
        // The receipt is built after the exploration draw from shared
        // references, so the played move and the game RNG are unchanged.
        let arms: Vec<_> = [(12, 0.52), (12, 0.51), (6, 0.40), (6, 0.30)]
            .iter()
            .map(|&(samples, mean)| crab_core::player::Candidate {
                action: Action::Pass,
                score: 0,
                prior: 0.,
                samples,
                mean,
            })
            .collect();
        let mut with = StdRng::seed_from_u64(11);
        let mut without = with.clone();
        let pick_with = with.gen_range(0..2usize);
        let pick_without = without.gen_range(0..2usize);
        let view = View::of(&Referee::new(1).observation(Seat::First));
        let mut turn = turn_record(1, 2, 0, 86, &view);
        turn.explore = Some(2);
        let before = format!("{arms:?}");
        let cuts = greedy::LeaderCuts { threatened: 1, protected: 1 };
        let r = decision_receipt(&turn, &arms, Action::Pass, 512, true, cuts, pick_with);
        assert_eq!(format!("{arms:?}"), before);
        assert_eq!(pick_with, pick_without);
        assert_eq!(with.r#gen::<u64>(), without.r#gen::<u64>());
        assert_eq!(r["triggered"], true);
        assert_eq!(r["finalists"].as_array().unwrap().len(), 4);
        assert_eq!(r["finalists"][1]["play_prob"], 0.5);
        assert_eq!(r["arm"], "protect");
    }

}
