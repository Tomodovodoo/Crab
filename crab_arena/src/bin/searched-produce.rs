use anyhow::{Context, Result, ensure};
use crab_arena::{
    factual,
    gen0::{self, Row},
    stage2_broker::{Broker, Client, Purpose},
    stage2_tape::{Rung, Tape, late_choice, oriented, play, price_arms, proof, seat},
};
use crab_core::{
    Rack, Seat,
    klv::Klv,
    movegen::{Action, Kwg},
    player::{
        Candidate, View,
        cutoff::{
            self,
            greedy::{self, Horizon, Slots, reply::ReplySearch, teacher},
        },
        endgame::v2,
    },
    referee::Referee,
};
use crab_inference::spatial::{
    Precision,
    leaf::{BINS, LeafCritic, LeafCriticInput, LeafPrediction, LeafSlots},
};
use rand::{Rng, SeedableRng, rngs::StdRng};
use serde::Serialize;
use serde_json::{Value, json};
use std::{
    fs,
    io::{BufWriter, Write},
    path::Path,
    sync::atomic::{AtomicUsize, Ordering},
    time::{Duration, Instant},
};

#[derive(Clone, Copy, Serialize, serde::Deserialize)]
struct ActionRecord {
    #[serde(flatten)]
    event: gen0::Event,
    exchanged_tiles: Option<Rack>,
}

impl ActionRecord {
    fn action(&self) -> Result<Action> {
        Ok(match self.event.action {
            gen0::PublicAction::Place(p) => Action::Place(p),
            gen0::PublicAction::Pass => Action::Pass,
            gen0::PublicAction::Exchange(_) => Action::Exchange(self.exchanged_tiles.context("missing exchanged tiles")?),
        })
    }
    fn new(a: Action, score: i32) -> Self {
        Self {
            event: gen0::Event::new(a, score),
            exchanged_tiles: match a {
                Action::Exchange(r) => Some(r),
                _ => None,
            },
        }
    }
}

#[derive(Default, Debug, Clone, Copy, Serialize)]
#[serde(rename_all = "kebab-case")]
enum ContrastMethod {
    #[default]
    Unavailable,
    LeafCommonWorlds,
    GreedyCommonWorlds,
    KnownGreedySettlement,
    IdenticalAction,
}

#[derive(Default, Debug, Clone, Copy, Serialize)]
struct Contrast {
    chosen_minus_static: Option<f64>,
    chosen_minus_static_se: Option<f64>,
    /// Unbiased sample covariance of paired world values, not of their means.
    chosen_static_covariance: Option<f64>,
    contrast_worlds: usize,
    contrast_method: ContrastMethod,
}

impl Contrast {
    fn paired(chosen: &[f64], baseline: &[f64], deterministic: bool) -> Result<Self> {
        ensure!(chosen.len() == baseline.len() && !chosen.is_empty());
        ensure!(
            chosen.len() > 1 || deterministic,
            "one random world cannot give an SE"
        );
        let (mut a, mut b, mut delta, mut m2, mut covariance) = (0., 0., 0., 0., 0.);
        for (i, (&x, &y)) in chosen.iter().zip(baseline).enumerate() {
            ensure!((0.0..=1.0).contains(&x) && (0.0..=1.0).contains(&y));
            let n = (i + 1) as f64;
            let (dx, dy, dd) = (x - a, y - b, x - y - delta);
            a += dx / n;
            b += dy / n;
            delta += dd / n;
            m2 += dd * (x - y - delta);
            covariance += dx * (y - b);
        }
        let n = chosen.len();
        let denominator = (n - 1).max(1) as f64;
        Ok(Self {
            chosen_minus_static: Some(delta),
            chosen_minus_static_se: Some((m2.max(0.) / denominator / n as f64).sqrt()),
            chosen_static_covariance: Some(covariance / denominator),
            contrast_worlds: n,
            contrast_method: if deterministic {
                ContrastMethod::KnownGreedySettlement
            } else {
                ContrastMethod::LeafCommonWorlds
            },
        })
    }
}

#[derive(Serialize)]
struct Turn {
    seed: u64,
    ply: u16,
    seat: usize,
    bag: usize,
    root_identity: String,
    action: Option<ActionRecord>,
    static_action: Option<ActionRecord>,
    #[serde(flatten)]
    contrast: Contrast,
    pricing_world_seed: Option<u64>,
    selection_world_seed: Option<u64>,
    public_pricing_world_seed: Option<u64>,
    selection_evaluations: u64,
    selection_rollouts: u64,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    depth_rounds: Vec<greedy::reply::DepthRound>,
    pricing_evaluations: u64,
    pricing_rollouts: u64,
    #[serde(skip)]
    turn_wall_us: u64,
    late_price_us: u64,
    proof_seat: Option<usize>,
    proof_ply: Option<u16>,
    exact_spread: Option<i32>,
    exact_mp: Option<f64>,
    greedy_spread: Option<i32>,
    greedy_mp: Option<f64>,
    terminal_spread: Option<i32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    search_mode: Option<&'static str>,
    /// Number of finalists the exploratory draw chose among.
    #[serde(skip_serializing_if = "Option::is_none")]
    explore: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    explore_rank: Option<usize>,
    /// Searched mean match points of the leading finalists, for value audits.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    finalist_means: Vec<f64>,
    /// Paired-SE race allocation, on raced turns only.
    #[serde(skip_serializing_if = "Option::is_none")]
    race: Option<greedy::RaceReport>,
    /// Bucketed candidate injection, on turns that met its trigger.
    #[serde(skip_serializing_if = "Option::is_none")]
    injection: Option<Injection>,
    /// Static-leader guard, on halving turns at bag 15 or more.
    #[serde(skip_serializing_if = "Option::is_none")]
    leader_probe: Option<LeaderProbe>,
    /// One line of the producer's leader-decisions receipt, on guarded turns.
    #[serde(skip)]
    decision: Option<Value>,
}

#[derive(Clone, Debug, Serialize)]
struct LeaderProbe {
    /// "protect" by default, "off" under --protect-leader false. The field keeps
    /// its v21 name so v21 and later logs read alike.
    assignment: &'static str,
    /// Field index 0 ranked outside the survivors at some cut before the final two.
    opportunity: bool,
    /// Protection acted: assignment is protect and opportunity is true.
    triggered: bool,
    threatened_cuts: u32,
    protected_cuts: u32,
    /// 0.5 at the opener, else one minus the previous ply's played searched MP.
    prior: f64,
    prior_source: &'static str,
    /// The played move is field index 0, the first score-plus-leave candidate.
    played_static: bool,
    /// Settled match points of the game for this turn's mover.
    terminal_mover_mp: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    suffix_start: Option<SuffixStart>,
}

/// The first turn of a suffix game. Siblings share the start position.
#[derive(Clone, Debug, Serialize)]
struct SuffixStart {
    /// Entry index in this producer run's roster.
    group: u64,
    /// Net-evaluation cap of this start turn.
    cap: u64,
    /// Another suffix from the same entry starts with the same cap.
    repeated: bool,
}

#[derive(Clone, Debug, Serialize)]
struct Injection {
    stance: &'static str,
    win_prob: f64,
    /// "previous-root" or "static-spread".
    win_prob_source: &'static str,
    injected: usize,
    injected_won: bool,
}

fn turn_record(seed: u64, ply: u16, seat: usize, bag: usize, v: &View) -> Turn {
    Turn {
        seed,
        ply,
        seat,
        bag,
        root_identity: crab_arena::siblings::root_identity(v, seat, bag),
        action: None,
        static_action: None,
        contrast: Contrast::default(),
        pricing_world_seed: None,
        selection_world_seed: None,
        public_pricing_world_seed: None,
        selection_evaluations: 0,
        selection_rollouts: 0,
        depth_rounds: Vec::new(),
        pricing_evaluations: 0,
        pricing_rollouts: 0,
        late_price_us: 0,
        turn_wall_us: 0,
        proof_seat: None,
        proof_ply: None,
        exact_spread: None,
        exact_mp: None,
        greedy_spread: None,
        greedy_mp: None,
        terminal_spread: None,
        search_mode: None,
        explore: None,
        explore_rank: None,
        finalist_means: Vec::new(),
        race: None,
        injection: None,
        leader_probe: None,
        decision: None,
    }
}

fn mp(spread: i32) -> f64 {
    match spread.cmp(&0) {
        std::cmp::Ordering::Less => 0.,
        std::cmp::Ordering::Equal => 0.5,
        std::cmp::Ordering::Greater => 1.,
    }
}

#[derive(Serialize)]
struct Record {
    #[serde(skip_serializing_if="Option::is_none")]
    entry_tag: Option<&'static str>,
    #[serde(flatten)]
    teacher: Option<Rung>,
    seed: u64,
    root_ply: u16,
    root_seat: usize,
    root_bag: usize,
    rank: usize,
    static_rank: Option<usize>,
    static_best: bool,
    action: Option<ActionRecord>,
    static_action: Option<ActionRecord>,
    #[serde(flatten)]
    contrast: Contrast,
    played: bool,
    selection_mp: f64,
    selection_worlds: u64,
    public_held_out_mp: Option<f64>,
    searched_mp: f64,
    searched_pmf: Vec<f32>,
    worlds: usize,
    se: f64,
    final_spread: i32,
    exact_spread: Option<i32>,
    row: Row,
}

struct Estimate {
    n: usize,
    mp: f64,
    m2: f64,
    pmf: [f64; BINS],
}

impl Estimate {
    fn new() -> Self {
        Self {
            n: 0,
            mp: 0.,
            m2: 0.,
            pmf: [0.; BINS],
        }
    }

    fn observe(&mut self, mp: f64) {
        self.n += 1;
        let delta = mp - self.mp;
        self.mp += delta / self.n as f64;
        self.m2 += delta * (mp - self.mp);
    }

    fn settled(&mut self, spread: i32) {
        self.observe(mp(spread));
        self.pmf[(129 + spread.clamp(-129, 129)) as usize] += 1.;
    }

    fn prediction(&mut self, p: LeafPrediction, last_is_root: bool) -> Result<()> {
        ensure!((0.0..=1.0).contains(&p.mp) && p.pmf.iter().all(|v| v.is_finite() && *v >= 0.));
        ensure!((p.pmf.iter().sum::<f32>() - 1.).abs() < 1e-4);
        self.observe(if last_is_root {
            f64::from(p.mp)
        } else {
            1. - f64::from(p.mp)
        });
        // The CUDA export already applies the cutoff score and native spread location.
        // Its indices are absolute final spreads, including both overflow bins.
        for (i, p) in p.pmf.into_iter().enumerate() {
            self.pmf[if last_is_root { i } else { BINS - 1 - i }] += f64::from(p);
        }
        Ok(())
    }

    fn mean_pmf(&self) -> Vec<f32> {
        self.pmf
            .iter()
            .map(|v| (v / self.n as f64) as f32)
            .collect()
    }

    fn se(&self) -> f64 {
        (self.m2.max(0.) / ((self.n - 1) * self.n) as f64).sqrt()
    }
}

#[derive(Clone, Copy)]
struct TeacherSettings<'a> {
    replies: Option<ReplySearch>,
    reply_plies: &'a str,
    depths: [u8; 3],
    rung: Option<Rung>,
}

impl<'a> TeacherSettings<'a> {
    fn parse(args: &'a [String]) -> Result<Self> {
        let mut field = None;
        let (mut width, mut plies, mut later_width, mut response_width, mut depths) =
            (None, None, None, None, None);
        let mut rung_arg = None;
        let mut held_out = None;
        let mut greedy_scout = None;
        let mut low_greedy_six = None;
        let (mut finalists, mut percent, mut minimum_bag, mut shallow) = (None, None, None, None);
        ensure!(args.len() % 2 == 0, "missing teacher setting value");
        for pair in args.chunks_exact(2) {
            let key = pair[0].as_str();
            let slot = match key {
                "--reply-field" => &mut field,
                "--reply-k" => &mut width,
                "--reply-plies" => &mut plies,
                "--reply-later-k" => &mut later_width,
                "--staged-finalists" => &mut finalists,
                "--deep-percent" => &mut percent,
                "--staged-min-bag" => &mut minimum_bag,
                "--greedy-scout" => &mut greedy_scout,
                "--low-greedy-six" => &mut low_greedy_six,
                "--shallow-depth" => &mut shallow,
                "--held-out-depth" => &mut held_out,
                "--depths" => &mut depths,
                "--rung" => &mut rung_arg,
                "--response-k" => &mut response_width,
                _ => anyhow::bail!("unknown teacher setting {key}"),
            };
            ensure!(slot.replace(pair[1].as_str()).is_none(), "duplicate {key}");
        }
        let explicit_depths = depths.is_some();
        let depths = depths
            .unwrap_or("4,2,2")
            .split(',')
            .map(str::parse::<u8>)
            .collect::<Result<Vec<_>, _>>()?;
        let depths: [u8; 3] = depths.try_into().map_err(|_| {
            anyhow::anyhow!("--depths needs three depths for bags 8-14, 15-30 and 31 or more")
        })?;
        ensure!(
            depths.iter().all(|n| matches!(n, 2 | 4 | 6)),
            "supported depths are 2, 4 and 6"
        );
        let mut replies = match (width, plies, later_width, response_width) {
            (None, None, None, None) if field.is_none() => None,
            (Some(k), Some(name), later, response) => {
                let setting = ReplySearch::new(k.parse()?, name).and_then(|r| r.with_field(field.unwrap_or("static"))).map_err(anyhow::Error::msg)?;
                let setting = setting
                    .with_response_k(
                        response
                            .map(str::parse)
                            .transpose()?
                            .unwrap_or(setting.response_k),
                    )
                    .map_err(anyhow::Error::msg)?;
                Some(
                    setting
                        .with_later_k(later.map(str::parse).transpose()?)
                        .map_err(anyhow::Error::msg)?,
                )
            }
            _ => anyhow::bail!("--reply-k and --reply-plies must be supplied together"),
        };
        let reply = replies.unwrap_or_default();
        let reply_plies = plies.unwrap_or("first");
        let index = match rung_arg {
            Some(value) => Some(value.parse()?),
            None => match (reply.k, reply_plies, depths) {
                (4, "first", [4, 2, 2]) => Some(1),
                (4, "every", [4, 2, 2]) if reply.later_k == 4 => Some(2),
                (4, "every", [4, 4, 4]) => Some(3),
                _ => None,
            },
        };
        let rung = index
            .map(|i| Rung::new(i, reply_plies)?.with_widths(reply.k, reply.later_k))
            .transpose()?;
        ensure!(!reply.late(2), "use --rung 4 for low-bag production");
        if rung.is_some_and(|r| r.rung == 4) {
            let rule = replies.as_mut().context("rung 4 requires searched replies")?;
            rule.plies = greedy::reply::ReplyPlies::EveryLate;
        }
        let pricing = held_out.map(|value| -> Result<[u8; 3]> {
            let values = value.split(',').map(str::parse::<u8>).collect::<Result<Vec<_>, _>>()?;
            match values.as_slice() {
                &[one] => Ok([one; 3]),
                &[low, middle, high] => Ok([low, middle, high]),
                _ => anyhow::bail!("--held-out-depth needs one depth or three band depths"),
            }
        }).transpose()?;
        ensure!(pricing.is_none() || rung.is_some(), "--held-out-depth needs a registered rung");
        let mut rung = rung.map(|r| r.with_depths(explicit_depths.then_some(depths), pricing)).transpose()?;
        if low_greedy_six.unwrap_or("false").parse::<bool>()? {
            let rule = rung.as_mut().context("low greedy selection requires a registered rung")?;
            ensure!(rule.rung >= 3, "low greedy selection requires rung 3 or 4");
            rule.low_greedy_six = Some(true);
            rule.depths[0] = 6;
        }
        if [finalists, percent, minimum_bag, shallow, greedy_scout].iter().any(Option::is_some) {
            let rule = rung.as_mut().context("staged depth needs a registered rung")?;
            ensure!(rule.rung >= 3, "staged depth needs rung 3 or 4");
            let schedule = greedy::reply::DepthSchedule {
                greedy_scout: greedy_scout.unwrap_or("false").parse()?,
                finalists: finalists.unwrap_or("8").parse()?,
                shallow_depth: shallow.unwrap_or("2").parse()?,
                deep_percent: percent.unwrap_or("50").parse()?,
                min_bag: minimum_bag.unwrap_or("31").parse()?,
            }.validate().map_err(anyhow::Error::msg)?;
            rule.depth_schedule = Some(schedule);
            replies.as_mut().context("staged depth needs searched replies")?.schedule = Some(schedule);
        }
        let depths = rung.map_or(depths, |r| r.depths);
        Ok(Self {
            replies,
            reply_plies,
            depths,
            rung,
        })
    }

    fn horizon(self, bag: usize) -> Horizon {
        let band = usize::from(bag > 14) + usize::from(bag > 30);
        if bag < 8 && self.rung.is_some_and(|r| r.rung == 4) { return Horizon::FourFromBag(0); }
        match self.depths[band] {
            2 => Horizon::Two,
            4 => Horizon::FourFromBag(0),
            6 => Horizon::Six,
            _ => unreachable!("validated teacher depth"),
        }
    }

    fn selection_replies(self, bag: usize) -> Option<ReplySearch> {
        if (8..=14).contains(&bag) && self.rung.and_then(|r| r.low_greedy_six) == Some(true) {
            Some(ReplySearch::default())
        } else {
            self.replies
        }
    }
}

#[path = "searched_produce/entry.rs"]
mod late_entry;
use late_entry::{Entry, entry};

struct Engine<'a> {
    cutoff_labels: bool,
    k: &'a Kwg,
    l: &'a Klv,
    pool: &'a rayon::ThreadPool,
    budget: u64,
    teacher: TeacherSettings<'a>,
    worlds: usize,
    batch: usize,
}

impl Engine<'_> {
    fn searching_teacher(&self) -> bool {
        self.teacher.rung.is_some()
    }

    fn price(
        &self,
        view: &View,
        arms: &[Candidate],
        static_arm: Option<usize>,
        keep: Rack,
        seed: u64,
        horizon: Horizon,
        slots: &mut Slots<Client<LeafCriticInput>>,
    ) -> Result<(Vec<Estimate>, Contrast)> {
        let branches = teacher::reply_worlds(
            self.k,
            self.l,
            view,
            arms,
            keep,
            seed,
            self.worlds,
            horizon,
            slots.root_exchanges,
            self.teacher.replies.unwrap_or_default(),
            self.pool,
            Instant::now() + Duration::from_secs(86400),
            LeafCriticInput::from_leaf,
            |rows| slots.scorer_mut().predict_distributions(rows),
            |p| f64::from(p.mp),
        )
        .map_err(anyhow::Error::msg)?;
        let mut estimates: Vec<_> = (0..arms.len()).map(|_| Estimate::new()).collect();
        let mut world_mps = static_arm.map(|_| vec![vec![f64::NAN; self.worlds]; arms.len()]);
        for (i, result) in branches.into_iter().enumerate() {
            let arm = i % arms.len();
            let value = match result {
                teacher::Return::Settled(s) => {
                    estimates[arm].settled(s);
                    mp(s)
                }
                teacher::Return::Leaf {
                    input,
                    last_is_root,
                } => {
                    let mover_mp = f64::from(input.mp);
                    estimates[arm].prediction(input, last_is_root)?;
                    if last_is_root {
                        mover_mp
                    } else {
                        1. - mover_mp
                    }
                }
            };
            if let Some(mps) = &mut world_mps {
                mps[arm][i / arms.len()] = value;
            }
        }
        ensure!(estimates.iter().all(|e| e.n == self.worlds));
        Ok((
            estimates,
            match (world_mps, static_arm) {
                (Some(mps), Some(s)) => Contrast::paired(&mps[0], &mps[s], false)?,
                _ => Contrast::default(),
            },
        ))
    }

    fn game(
        &self,
        seed: u64,
        entry: Option<&Entry>,
        slots: &mut Slots<Client<LeafCriticInput>>,
        end: Instant,
        timing: &cutoff::PipelineTiming,
    ) -> Result<Option<(Vec<Record>, Vec<Turn>, u64, cutoff_pilot::GameLabels)>> {
        let capture = self.cutoff_labels.then(cutoff_pilot::Capture::default);
        let mut game = Referee::with_opening_scores(seed, [0, 0]);
        let mut rng = StdRng::seed_from_u64(seed);
        let mut tape = Tape::default();
        // At opening neither player has played or kept any tile.
        let mut keeps = [[0u8; 27]; 2];
        if let Some(e) = entry {
            game = e.game.clone();
            game.reshuffle_remaining_bag(seed);
            tape = e.tape;
            keeps = e.keeps;
        }
        let mut records = Vec::new();
        let mut turns = Vec::new();
        // Tail measurements must not consume any draw from the playing search.
        let mut late_rng = StdRng::seed_from_u64(seed ^ 0xf4dd_8ea9_d3c6_1457);
        let mut proofs = [0; 3];
        let mut leaves = 0;
        let mut ply = 0u16;
        let table = v2::Table::new(1 << 15);
        let (spread, certificate) = loop {
            let turn_start = Instant::now();
            if Instant::now() >= end {
                return Ok(None);
            }
            let obs = game.observation(Seat::First);
            let mover = obs.public.turn;
            let view = View::of(&game.observation(seat(mover)));
            let mut turn = turn_record(seed, ply, mover, obs.bag_size, &view);
            if obs.public.terminal {
                turn.terminal_spread = Some(view.scores[0] - view.scores[1]);
                turn.turn_wall_us = turn_start.elapsed().as_micros() as u64;
                turns.push(turn);
                break (obs.public.scores[0] - obs.public.scores[1], None);
            }
            if obs.bag_size == 0 {
                let solved = proof(self.k, &table, &game, &mut proofs)?;
                let last = 1 - mover;
                let row = tape.empty_row(&game, ply);
                records.push(Record {
                    entry_tag: entry.map(|_| "late-entry"),
                    teacher: self.teacher.rung,
                    row,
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
                if let Some(v) = solved {
                    let exact = oriented(v, mover);
                    turn.proof_seat = Some(mover);
                    turn.proof_ply = Some(ply);
                    turn.exact_spread = Some(exact);
                    turn.exact_mp = Some(mp(exact));
                    if !self.searching_teacher() {
                        let start = Instant::now();
                        let baseline = static_best(self.k, self.l, &view)?;
                        let greedy = teacher::settlements(
                            self.k,
                            self.l,
                            &view,
                            std::slice::from_ref(&baseline),
                            view.unseen,
                            0,
                            1,
                            self.pool,
                        )
                        .map_err(anyhow::Error::msg)?[0];
                        turn.greedy_spread = Some(greedy);
                        turn.greedy_mp = Some(mp(greedy));
                        turn.static_action =
                            Some(ActionRecord::new(baseline.action, baseline.score));
                        turn.late_price_us = start.elapsed().as_micros() as u64;
                    }
                    turn.turn_wall_us = turn_start.elapsed().as_micros() as u64;
                    turns.push(turn);
                    break (v, Some(ply));
                }
            }
            let until = Instant::now() + Duration::from_secs(86400);
            let (action, score) = if obs.bag_size
                < usize::from(self.teacher.rung.map_or(8, Rung::minimum_bag))
            {
                let chosen = match late_choice(self.k, self.l, &table, &view, obs.bag_size) {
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
                };
                if !self.searching_teacher() {
                    let start = Instant::now();
                    let baseline = static_best(self.k, self.l, &view)?;
                    turn.static_action = Some(ActionRecord::new(baseline.action, baseline.score));
                    if chosen.0 == baseline.action {
                        turn.contrast = Contrast {
                            chosen_minus_static: Some(0.),
                            chosen_minus_static_se: Some(0.),
                            contrast_method: ContrastMethod::IdenticalAction,
                            ..Default::default()
                        };
                    } else {
                        let arms = [
                            Candidate {
                                action: chosen.0,
                                score: chosen.1,
                                prior: 0.,
                                samples: 0,
                                mean: 0.,
                            },
                            baseline,
                        ];
                        let bag_empty = obs.bag_size == 0;
                        let n = if bag_empty { 1 } else { self.worlds };
                        let keep = if bag_empty {
                            view.unseen
                        } else {
                            keeps[1 - mover]
                        };
                        let pricing_seed = late_rng.r#gen();
                        let settled = teacher::settlements(
                            self.k,
                            self.l,
                            &view,
                            &arms,
                            keep,
                            pricing_seed,
                            n,
                            self.pool,
                        )
                        .map_err(anyhow::Error::msg)?;
                        let first: Vec<_> = settled.chunks_exact(2).map(|p| mp(p[0])).collect();
                        let static_mps: Vec<_> =
                            settled.chunks_exact(2).map(|p| mp(p[1])).collect();
                        turn.contrast = Contrast::paired(&first, &static_mps, bag_empty)?;
                        if !bag_empty {
                            turn.contrast.contrast_method = ContrastMethod::GreedyCommonWorlds;
                        }
                        turn.pricing_world_seed = Some(pricing_seed);
                        leaves += (2 * n) as u64;
                    }
                    turn.late_price_us = start.elapsed().as_micros() as u64;
                }
                chosen
            } else {
                let horizon = self.teacher.horizon(obs.bag_size);
                slots.root_exchanges = [tape.exchanges[mover], tape.exchanges[1 - mover]];
                let field = cutoff::deep_candidates(self.k, self.l, &view);
                let static_order: Vec<_> = field.iter().map(|c| c.action).collect();
                let baseline = field[0].clone();
                let start_rows = slots.scorer().submitted_rows();
                let selection_seed = rng.r#gen();
                turn.selection_world_seed = Some(selection_seed);
                let field = if self.teacher.replies.is_some_and(|r| r.late(obs.bag_size)) {
                    greedy::reply::late_finalists(self.k, self.l, &view, field, selection_seed, until, greedy::reply::LATE_SCREEN_WORLDS, self.pool).0
                } else { field };
                let selection_replies = self.teacher.selection_replies(obs.bag_size);
                slots.cutoff_observer = capture.as_ref().map(|c| c.observer(seed, ply, obs.bag_size));
                let selected = match selection_replies {
                    Some(replies) => greedy::search_reply_halving(
                        self.k,
                        self.l,
                        &view,
                        field,
                        selection_seed,
                        until,
                        if replies.late(obs.bag_size) {
                            greedy::ReplyBudget::LateStages(greedy::reply::LATE_STAGE_WORLDS)
                        } else { greedy::ReplyBudget::Evaluations(self.budget) },
                        self.pool,
                        horizon,
                        self.batch,
                        greedy::Valuation::ModelWithEmptyLeaves,
                        slots,
                        timing,
                        LeafCriticInput::from_leaf,
                        replies,
                    ),
                    None => greedy::search_fixed_halving(
                        self.k,
                        self.l,
                        &view,
                        field,
                        selection_seed,
                        until,
                        self.budget,
                        self.pool,
                        horizon,
                        self.batch,
                        greedy::Valuation::ModelWithEmptyLeaves,
                        slots,
                        timing,
                        LeafCriticInput::from_leaf,
                    ),
                }
                .map_err(anyhow::Error::msg)?;
                slots.cutoff_observer = None;
                turn.depth_rounds.clone_from(&slots.depth_rounds);
                turn.selection_evaluations = slots.scorer().submitted_rows() - start_rows;
                ensure!(
                    self.teacher.replies.is_none() || turn.selection_evaluations <= self.budget,
                    "selection exceeded net-evaluation budget"
                );
                if Instant::now() >= end {
                    return Ok(None);
                }
                turn.selection_rollouts = selected.candidates.iter().map(|c| c.samples).sum();
                leaves += turn.selection_rollouts;
                let shallow_worlds: u64 = selection_replies.and_then(|r| r.schedule).map_or(0, |s| {
                    turn.depth_rounds.iter().filter(|r| r.candidates > s.finalists && (s.greedy_scout || r.plies != horizon.plies(obs.bag_size)))
                        .map(|r| r.rollouts / r.candidates as u64).sum()
                });
                let mut arms = selected.candidates;
                // With a fixed leaf cap the choice preserves the last two survivors;
                // earlier eliminations need ordering by the tranche they reached.
                arms.sort_by(|a, b| {
                    b.samples
                        .cmp(&a.samples)
                        .then_with(|| b.mean.total_cmp(&a.mean))
                });
                let static_arm = if self.searching_teacher() {
                    arms.truncate(4);
                    None
                } else {
                    Some(include_static(&mut arms, baseline.action)?)
                };
                ensure!(arms[0].action == selected.action && arms.iter().all(|a| a.samples > 0));
                let known = keeps[1 - mover];
                slots.scorer_mut().purpose = Purpose::KeepPrice;
                let pricing_seed = rng.r#gen();
                let price_start = slots.scorer().submitted_rows();
                let horizon = self.teacher.rung.map_or(horizon, |rule| {
                    let pricing = TeacherSettings { depths: rule.held_out_depths, ..self.teacher };
                    pricing.horizon(obs.bag_size)
                });
                let (estimates, contrast) = self.price(
                    &view,
                    &arms,
                    static_arm,
                    known,
                    pricing_seed,
                    horizon,
                    slots,
                )?;
                turn.contrast = contrast;
                turn.pricing_world_seed = Some(pricing_seed);
                turn.static_action = Some(ActionRecord::new(baseline.action, baseline.score));
                turn.pricing_rollouts = (arms.len() * self.worlds) as u64;
                slots.scorer_mut().purpose = Purpose::PublicPrice;
                let public_seed = if known == [0; 27] {
                    pricing_seed
                } else {
                    rng.r#gen()
                };
                ensure!(selection_seed != pricing_seed && selection_seed != public_seed);
                turn.public_pricing_world_seed = Some(public_seed);
                let public = if known == [0; 27] {
                    estimates[0].mp
                } else {
                    turn.pricing_rollouts += self.worlds as u64;
                    if self.teacher.replies.is_some() {
                        self.price(
                            &view,
                            &arms[..1],
                            None,
                            [0; 27],
                            public_seed,
                            horizon,
                            slots,
                        )?
                        .0[0]
                            .mp
                    } else {
                        price_arms(
                            self.k,
                            self.l,
                            &view,
                            &arms[..1],
                            None,
                            public_seed,
                            self.worlds as u64,
                            self.pool,
                            horizon,
                            self.batch,
                            slots,
                            timing,
                            LeafCriticInput::from_leaf,
                        )?[0]
                    }
                };
                turn.pricing_evaluations = slots.scorer().submitted_rows() - price_start;
                leaves += turn.pricing_rollouts;
                slots.scorer_mut().purpose = Purpose::Selection;
                for (rank, (arm, est)) in arms.iter().zip(estimates).enumerate() {
                    let mut fork = game.clone();
                    play(self.k, &mut fork, arm.action, arm.score)?;
                    let mut after_tape = tape;
                    after_tape.push(mover, arm.action, arm.score);
                    let mut kept = keeps;
                    let used = arm.action.consumed();
                    kept[mover] = std::array::from_fn(|i| view.rack[i] - used[i]);
                    let mut row = after_tape.row(&fork, kept, ply + 1, 1);
                    // A sixth scoreless move settles private rack points. Keep them out of the input.
                    row.scores = [view.scores[0] + arm.score, view.scores[1]];
                    records.push(Record {
                    entry_tag: entry.map(|_| "late-entry"),
                        teacher: self.teacher.rung,
                        seed,
                        root_ply: ply,
                        root_seat: mover,
                        root_bag: obs.bag_size,
                        rank,
                        static_rank: Some(
                            static_order
                                .iter()
                                .position(|a| *a == arm.action)
                                .context("arm absent from static field")?,
                        ),
                        static_best: arm.action == baseline.action,
                        action: Some(ActionRecord::new(arm.action, arm.score)),
                        static_action: turn.static_action,
                        contrast,
                        played: rank == 0,
                        selection_mp: arm.mean,
                        selection_worlds: if arm.samples > shallow_worlds { arm.samples - shallow_worlds } else { arm.samples },
                        public_held_out_mp: (rank == 0).then_some(public),
                        searched_mp: est.mp,
                        searched_pmf: est.mean_pmf(),
                        worlds: est.n,
                        se: est.se(),
                        final_spread: 0,
                        exact_spread: None,
                        row,
                    });
                }
                (selected.action, selected.score)
            };
            turn.action = Some(ActionRecord::new(action, score));
            turn.turn_wall_us = turn_start.elapsed().as_micros() as u64;
            turns.push(turn);
            let used = action.consumed();
            keeps[mover] = std::array::from_fn(|i| view.rack[i] - used[i]);
            play(self.k, &mut game, action, score)?;
            tape.push(mover, action, score);
            ply = ply.checked_add(1).context("ply overflow")?;
        };
        for r in &mut records {
            r.final_spread = oriented(spread, r.root_seat);
            r.row.spread = r.final_spread;
            r.row.proof_ply = certificate;
            if r.worlds == 0 {
                let mut e = Estimate::new();
                e.settled(r.exact_spread.unwrap_or(r.final_spread));
                r.searched_mp = e.mp;
                r.searched_pmf = e.mean_pmf();
            }
        }
        let cutoff_rows = if let Some(c) = capture {
            let source = match entry {
                Some(e) => e.provenance["source_seed"].as_u64().context("missing parent seed")?,
                None => seed,
            };
            c.finish(self, slots, &turns, seed, source)?
        } else { cutoff_pilot::GameLabels::default() };
        Ok(Some((records, turns, leaves, cutoff_rows)))
    }
}

fn static_best(k: &Kwg, l: &Klv, view: &View) -> Result<Candidate> {
    crab_core::player::shortlist(k, l, view, 1)
        .pop()
        .context("missing static best")
}

fn include_static(arms: &mut Vec<Candidate>, action: Action) -> Result<usize> {
    let index = arms
        .iter()
        .position(|c| c.action == action)
        .context("static best missing from search standings")?;
    if index < 4 {
        arms.truncate(4);
        return Ok(index);
    }
    let baseline = arms[index].clone();
    arms.truncate(4);
    arms.push(baseline);
    Ok(4)
}

fn write_json(path: &Path, value: &Value) -> Result<()> {
    let mut f = fs::OpenOptions::new()
        .create_new(true)
        .write(true)
        .open(path)?;
    serde_json::to_writer(&mut f, value)?;
    f.sync_all()?;
    Ok(())
}

fn write_lines<T: Serialize>(path: &Path, rows: &[T]) -> Result<()> {
    let mut f = BufWriter::new(fs::File::create(path)?);
    for row in rows {
        serde_json::to_writer(&mut f, row)?;
        f.write_all(b"\n")?;
    }
    f.flush()?;
    f.get_ref().sync_all()?;
    Ok(())
}

fn publish(
    out: &Path,
    cfg: &Value,
    seed: u64,
    records: &[Record],
    turns: &[Turn],
    leaves: u64,
    cutoffs: &mut cutoff_pilot::GameLabels,
    sibling: Option<&continuous::Attempt>,
) -> Result<Value> {
    let temp = tempfile::Builder::new().prefix(".game-").tempdir_in(out)?;
    let path = temp.path().join("searched.jsonl");
    write_lines(&path, records)?;
    let turn_path = temp.path().join("turns.jsonl");
    write_lines(&turn_path, turns)?;
    let mut manifest = cfg.clone();
    if let Some(side) = sibling {
        side.write(temp.path(), &mut manifest)?;
    }
    if cfg["cutoff_labels"] == 4 {
        cutoffs.write(temp.path(), &mut manifest)?;
    }
    manifest["turns_sha256"] = json!(factual::digest(&turn_path)?);
    manifest["turns"] = json!(turns.len());
    manifest["turn_wall_us"] = json!(turns.iter().map(|t| t.turn_wall_us).sum::<u64>());
    manifest["bag2_7_wall_us"] = json!(
        turns
            .iter()
            .filter(|t| (2..=7).contains(&t.bag))
            .map(|t| t.turn_wall_us)
            .sum::<u64>()
    );
    manifest["late_price_us"] = json!(turns.iter().map(|t| t.late_price_us).sum::<u64>());
    manifest["extra_static_rows"] = json!(records.iter().filter(|r| r.rank == 4).count());
    manifest["extra_static_branches"] = json!(
        records
            .iter()
            .filter(|r| r.rank == 4)
            .map(|r| r.worlds)
            .sum::<usize>()
    );
    let late_branches = turns
        .iter()
        .filter(|t| t.bag < 8 && t.selection_rollouts == 0)
        .map(|t| 2 * t.contrast.contrast_worlds + usize::from(t.greedy_spread.is_some()))
        .sum::<usize>();
    manifest["late_greedy_branches"] = json!(late_branches);
    manifest["seed"] = json!(seed);
    manifest["rows_sha256"] = json!(factual::digest(&path)?);
    manifest["rows"] = json!(records.len());
    manifest["leaves"] = json!(leaves);
    manifest["net_evaluations"] = json!(
        turns
            .iter()
            .map(|t| t.selection_evaluations + t.pricing_evaluations)
            .sum::<u64>()
    );
    manifest["leaf_search_rollouts"] = json!(
        turns
            .iter()
            .map(|t| t.selection_rollouts + t.pricing_rollouts)
            .sum::<u64>()
    );
    let mut bias = 0.;
    let mut roots = 0usize;
    for r in records {
        if let Some(mp) = r.public_held_out_mp {
            roots += 1;
            bias += r.selection_mp - mp;
        }
    }
    manifest["roots"] = json!(roots);
    manifest["bias_sum"] = json!(bias);
    manifest["se_sum"] = json!(
        records
            .iter()
            .filter(|r| r.worlds > 0)
            .map(|r| r.se)
            .sum::<f64>()
    );
    manifest["searched_rows"] = json!(records.iter().filter(|r| r.worlds > 0).count());
    write_json(&temp.path().join("manifest.json"), &manifest)?;
    fs::rename(temp.path(), out.join(format!("game-{seed}")))?;
    Ok(manifest)
}

#[path = "searched_produce/continuous.rs"]
mod continuous;

#[path = "searched_produce/reprice.rs"]
mod reprice;

#[path = "searched_produce/race_check.rs"]
mod race_check;

#[path = "searched_produce/cutoff_pilot.rs"]
mod cutoff_pilot;

fn main() -> Result<()> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    if args.first().is_some_and(|s| s=="--cutoff-label-pilot") { return cutoff_pilot::run(&args[1..], false); }
    if args.first().is_some_and(|s| s=="--cutoff-label-archive") { return cutoff_pilot::run(&args[1..], true); }
    if args.first().is_some_and(|s| s=="--reprice-g6") {return reprice::run(&args[1..]);}
    if args.first().is_some_and(|s| s=="--continuous") {return continuous::run(&args[1..]);}
    if args.first().is_some_and(|s| s=="--race-check") {return race_check::run(&args[1..]);}
    if args.as_slice() == ["--teacher-views"] {
        println!(
            "{}",
            json!({"reply_view":greedy::reply::REPLY_VIEW,"cutoff_view":greedy::reply::CUTOFF_VIEW})
        );
        return Ok(());
    }
    if args.first().is_some_and(|flag| flag == "--teacher-shape") {
        let settings = TeacherSettings::parse(&args[1..])?;
        let rung = settings.rung.context("expected a registered teacher")?;
        println!("{}", serde_json::to_string(&rung)?);
        return Ok(());
    }
    gen0::pin_workstation()?;
    let [
        graph,
        klv,
        checkpoint,
        out,
        generation,
        first,
        games,
        workers,
        batch,
        budget,
        worlds,
        flag,
        seconds,
        reply_args @ ..,
    ] = args.as_slice()
    else {
        anyhow::bail!(
            "searched-produce KWG KLV MODEL OUT GENERATION FIRST_SEED GAMES WORKERS BATCH BUDGET WORLDS --meter-seconds SECONDS [--cutoff-labels 4] [--reply-k K --reply-plies first|every|own-third-low-bag|tree-low-bag] [--reply-field static|mixed-blocking] [--rung 1|2|3|4] [--depths LOW,MIDDLE,HIGH] [--held-out-depth N|LOW,MIDDLE,HIGH] [--low-greedy-six true] [--staged-finalists F] [--deep-percent P] [--staged-min-bag B] [--shallow-depth N] [--reply-later-k K] [--response-k K2]"
        )
    };
    let mut args = Vec::new();
    let mut cutoff_labels = false;
    let mut sources = Vec::<std::path::PathBuf>::new();
    let mut entry_bag = 20;
    let mut suffixes: usize = 4;
    for pair in reply_args.chunks(2) {
        ensure!(pair.len()==2, "expected flag and value");
        match pair[0].as_str() {
            "--cutoff-labels" => { ensure!(pair[1]=="4"); cutoff_labels=true; },
            "--entry-source" => sources.push(pair[1].clone().into()),
            "--entry-roster" => sources.extend(serde_json::from_slice::<Vec<std::path::PathBuf>>(&fs::read(&pair[1])?)?),
            "--entry-bag" => entry_bag = pair[1].parse()?,
            "--suffixes" => suffixes = pair[1].parse()?,
            _ => args.extend_from_slice(pair),
        }
    }
    let teacher = TeacherSettings::parse(&args)?;
    let reply = teacher.replies.unwrap_or_default();
    let (generation, first, games, workers, batch, budget, worlds, seconds): (
        u32,
        u64,
        usize,
        usize,
        usize,
        u64,
        usize,
        u64,
    ) = (
        generation.parse()?,
        first.parse()?,
        games.parse()?,
        workers.parse()?,
        batch.parse()?,
        budget.parse()?,
        worlds.parse()?,
        seconds.parse()?,
    );
    ensure!(
        flag == "--meter-seconds"
            && games > 0
            && generation > 0
            && (1..=64).contains(&workers)
            && matches!(batch, 128 | 256)
            && matches!(budget, 2048 | 4096 | 8192 | 21_500)
            && worlds >= 2
            && seconds > 0
    );
    first.checked_add(games as u64).context("seed range")?;
    ensure!(
        factual::digest(Path::new(graph))? == factual::GRAPH
            && factual::digest(Path::new(klv))? == gen0::KLV_SHA256
    );
    let late = teacher.rung.is_some_and(|r| r.rung == 4);
    let searching_teacher = teacher.rung.is_some();
    let mut cfg = json!({"schema":if searching_teacher {"searched-reply-value-v1"} else {"searched-value-v2"},"generation":generation,"binary":factual::digest(&std::env::current_exe()?)?,
        "checkpoint":factual::digest(Path::new(checkpoint))?,"graph":factual::GRAPH,"klv":gen0::KLV_SHA256,
        "teacher_leaves":budget,"budget_unit":if teacher.replies.is_some() {"net-evaluations"} else {"rollouts"},
        "reply_field":reply.field.name(),"selection_reply_field":reply.field.name(),"held_out_reply_field":reply.field.name(),
        "reply_view":if reply.k > 1 {greedy::reply::REPLY_VIEW} else {"static"},"cutoff_view":greedy::reply::CUTOFF_VIEW,
        "net_evaluation_budget":teacher.replies.map(|_|budget),"reply_k":reply.k,"reply_later_k":reply.later_k,"response_k":reply.response_k,
        "selection_reply_k":reply.k,"selection_reply_later_k":reply.later_k,"held_out_reply_k":reply.k,"held_out_reply_later_k":reply.later_k,
        "reply_plies":teacher.reply_plies,"selection_reply_plies":teacher.reply_plies,"held_out_reply_plies":teacher.reply_plies,
        "common_worlds":worlds,"rung":teacher.rung.map(|r|r.rung),"depths":teacher.depths,"held_out_depths":teacher.rung.map_or(teacher.depths, |r| r.held_out_depths),"candidates":64,"finalists":4,"include_static_best":!searching_teacher,"late_contrast":if searching_teacher {"none"} else {"terminal-greedy-common-worlds"},
        "allocator":"successive-halving","empty_leaf":true,"late_policy":if late {"searched-to-empty"} else {"fixed-pruned-1024"},"late_empty_node_cap":if late {Some(greedy::reply::LATE_EMPTY_NODES)} else {None},"batch":batch});
    if cutoff_labels {
        ensure!(
            batch == 128 && worlds == 64 && budget == 8192 && cfg["rung"] == 4
                && cfg["depths"] == json!([4,4,4]) && cfg["held_out_depths"] == json!([4,4,4])
                && !teacher.rung.and_then(|r| r.low_greedy_six).unwrap_or(false)
                && reply.k == 4 && reply.later_k == 2 && reply.response_k == 1
                && reply.schedule.is_none() && cfg["reply_plies"] == "every" && cfg["reply_field"] == "static",
            "cutoff labels require the all-four production search"
        );
        cfg["cutoff_labels"]=4.into();
    }
    if let Some(schedule) = reply.schedule { cfg["depth_schedule"] = json!(schedule); }
    if let Some(flag) = teacher.rung.and_then(|r| r.low_greedy_six) { cfg["low_greedy_six"] = flag.into(); }
    if late {
        cfg["late_screen_worlds"] = greedy::reply::LATE_SCREEN_WORLDS.into();
        cfg["late_screen_finalists"] = greedy::reply::LATE_FINALISTS.into();
        cfg["late_stage_worlds"] = greedy::reply::LATE_STAGE_WORLDS.into();
        cfg["late_early_node_cap"] = 64.into();
    }
    let out = Path::new(out);
    fs::create_dir_all(out)?;
    let receipt = out.join(format!("receipt-{generation}-{first}-{games}.json"));
    let k = Kwg::from_bytes(&fs::read(graph)?).map_err(anyhow::Error::msg)?;
    let entries = sources.iter().map(|p| entry(&k,p,entry_bag)).collect::<Result<Vec<_>>>()?;
    if !entries.is_empty() {
        ensure!(suffixes > 0 && games.div_ceil(suffixes)==entries.len() && searching_teacher);
        use sha2::{Digest, Sha256};
        let identities = entries.iter().map(|e| &e.provenance).collect::<Vec<_>>();
        let digest = format!("{:x}", Sha256::digest(serde_json::to_vec(&identities)?));
        cfg["entry_roster"] = json!({"sha256":digest,
            "first":first,"games":games,"suffixes":suffixes,"entry_bag":entry_bag});
    }
    k.word_map();
    let l = Klv::from_bytes(&fs::read(klv)?).map_err(anyhow::Error::msg)?;
    let pool = rayon::ThreadPoolBuilder::new().num_threads(12).build()?;
    let engine = Engine {
        cutoff_labels,
        k: &k,
        l: &l,
        pool: &pool,
        budget,
        teacher,
        worlds,
        batch,
    };
    let (broker, clients) = Broker::new(workers, batch).map_err(anyhow::Error::msg)?;
    let net =
        LeafCritic::load(Path::new(checkpoint), Precision::F16).map_err(anyhow::Error::msg)?;
    ensure!(net.is_v2());
    let mut device = LeafSlots::new(net, batch).map_err(anyhow::Error::msg)?;
    device.use_fixed_shape();
    device.prime_workspace().map_err(anyhow::Error::msg)?;
    let mut todo = Vec::new();
    for seed in first..first + games as u64 {
        let dir = out.join(format!("game-{seed}"));
        if !dir.exists() {
            todo.push(seed);
            continue;
        }
        let manifest: Value = serde_json::from_slice(&fs::read(dir.join("manifest.json"))?)?;
        ensure!(
            manifest["seed"] == seed
                && cfg
                    .as_object()
                    .unwrap()
                    .iter()
                    .all(|(k, v)| manifest.get(k) == Some(v))
                && (!cutoff_labels || cutoff_pilot::GameLabels::verify(&dir, &manifest)?)
                && manifest["rows_sha256"] == factual::digest(&dir.join("searched.jsonl"))?
                && manifest["turns_sha256"] == factual::digest(&dir.join("turns.jsonl"))?,
            "invalid existing game {seed}"
        );
    }
    if receipt.exists() {
        let old: Value = serde_json::from_slice(&fs::read(&receipt)?)?;
        ensure!(
            old["settings"] == cfg
                && old["completed_games"].as_u64() == Some((games - todo.len()) as u64),
            "receipt does not match published games"
        );
        return Ok(());
    }
    let resumed = games - todo.len();
    let next = AtomicUsize::new(0);
    let start = Instant::now();
    let end = start
        .checked_add(Duration::from_secs(seconds))
        .context("end time")?;
    let (parts, serving) = std::thread::scope(|scope| -> Result<_> {
        let mut threads = Vec::new();
        for client in clients {
            let (engine, next, todo, cfg) = (&engine, &next, &todo, &cfg);
            let entries = &entries;
            threads.push(scope.spawn(move || -> Result<_> {
                let mut slots = Slots::with_slots(client, 2, true).map_err(anyhow::Error::msg)?;
                let timing = cutoff::PipelineTiming::default();
                let mut parts = Vec::new();
                while Instant::now() < end {
                    let Some(&seed) = todo.get(next.fetch_add(1, Ordering::Relaxed)) else {
                        break;
                    };
                    let entry = if entries.is_empty() {None} else {entries.get((seed-first) as usize / suffixes)};
                    let result = engine
                        .game(seed, entry, &mut slots, end, &timing)
                        .with_context(|| format!("game {seed}"))?;
                    let Some((rows, turns, leaves, mut cutoffs)) = result else {
                        break;
                    };
                    let mut config = cfg.clone();
                    if let Some(e) = entry {
                        config["entry"] = e.provenance.clone();
                        config["entry"]["reshuffle_seed"] = seed.into();
                    }
                    parts.push(publish(out, &config, seed, &rows, &turns, leaves, &mut cutoffs, None)?);
                }
                Ok(parts)
            }));
        }
        let serving = broker.serve_leaf(&mut device).map_err(anyhow::Error::msg)?;
        let mut parts = Vec::new();
        for t in threads {
            parts.extend(
                t.join()
                    .map_err(|_| anyhow::anyhow!("producer worker panicked"))??,
            );
        }
        Ok((parts, serving))
    })?;
    let elapsed = start.elapsed().as_secs_f64();
    let total = |k: &str| parts.iter().map(|p| p[k].as_u64().unwrap()).sum::<u64>();
    let sum = |k: &str| parts.iter().map(|p| p[k].as_f64().unwrap()).sum::<f64>();
    let rows = total("rows");
    let leaves: u64 = serving
        .batches_by_rows
        .iter()
        .enumerate()
        .map(|(n, batches)| n as u64 * batches)
        .sum();
    let runs = parts.len();
    let report = json!({"schema":"searched-production-v1","settings":cfg,"resumed_games":resumed,
        "turn_worker_seconds":total("turn_wall_us") as f64/1e6,"bag2_7_worker_seconds":total("bag2_7_wall_us") as f64/1e6,
        "completed_games":runs+resumed,"late_price_worker_seconds":total("late_price_us") as f64/1e6,"late_greedy_branches":total("late_greedy_branches"),
        "extra_static_rows":total("extra_static_rows"),"extra_static_branches":total("extra_static_branches"),"new_games":runs,"elapsed_seconds":elapsed,"leaves":leaves,
        "net_evaluations":leaves,"completed_game_net_evaluations":total("net_evaluations"),
        "completed_game_leaf_search_rollouts":total("leaf_search_rollouts"),"completed_game_branch_leaves":total("leaves"),"rows":rows,"games_per_hour":3600.*runs as f64/elapsed,"rows_per_hour":3600.*rows as f64/elapsed,
        "leaves_per_second":leaves as f64/elapsed,"chosen_selection_bias":sum("bias_sum")/total("roots").max(1) as f64,
        "mean_se":sum("se_sum")/total("searched_rows").max(1) as f64,"broker":serving,"workers":workers});
    write_json(&receipt, &report)?;
    println!("{}", serde_json::to_string(&report)?);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crab_core::movegen::{Action, Prepared, words};

    #[test]
    fn teacher_depths_and_taper_apply_across_bag_boundaries() -> Result<()> {
        let args = |s: &str| s.split_whitespace().map(str::to_owned).collect::<Vec<_>>();
        let legacy = TeacherSettings::parse(&[])?;
        assert!(legacy.replies.is_none());
        for (bag, depth) in [(8, 4), (14, 4), (15, 2), (30, 2), (31, 2), (86, 2)] {
            assert_eq!(legacy.horizon(bag).plies(bag), depth);
        }
        for (suffix, expected) in [("", [4, 4, 4]), (" --reply-later-k 2", [4, 2, 2])] {
            let flags = args(&format!(
                "--reply-k 4 --reply-plies every --depths 4,4,4{suffix}"
            ));
            let settings = TeacherSettings::parse(&flags)?;
            let reply = settings.replies.unwrap();
            assert_eq!(settings.depths, [4; 3]);
            for bag in [8, 14, 15, 30, 31, 86] {
                assert_eq!(settings.horizon(bag).plies(bag), 4);
                assert_eq!([2, 3, 4].map(|ply| reply.width_at(ply, bag)), expected);
            }
        }
        for (later, widths) in [(2, [4,2,2]), (4, [4,4,4])] {
            let flags = args(&format!("--rung 4 --reply-k 4 --reply-plies every --reply-later-k {later}"));
            let settings = TeacherSettings::parse(&flags)?;
            assert_eq!(settings.rung.unwrap().minimum_bag(), 2);
            let reply = settings.replies.unwrap();
            for bag in [2, 7, 8, 86] {
                assert_eq!(reply.late(bag), bag < 8);
                assert_eq!([2,3,4].map(|ply| reply.width_at(ply, bag)), widths);
            }
        }
        let flags = args("--reply-k 12 --reply-field mixed-blocking --reply-plies every --reply-later-k 2");
        let reply = TeacherSettings::parse(&flags)?.replies.unwrap();
        assert_eq!((reply.k, reply.later_k, reply.field.name()), (12, 2, "mixed-blocking"));
        assert!(TeacherSettings::parse(&args("--reply-field mixed-blocking")).is_err());
        assert!(TeacherSettings::parse(&args("--depths 2,4")).is_err());
        assert!(TeacherSettings::parse(&args("--depths 4,3,4")).is_err());
        assert!(TeacherSettings::parse(&args("--reply-later-k 2")).is_err());
        Ok(())
    }

    #[test]
    #[ignore = "requires CRAB_KWG and CRAB_KLV"]
    fn empty_greedy_proof_baseline_matches_referee_settlement() -> Result<()> {
        let (k, l) = assets()?;
        k.word_map();
        let pool = rayon::ThreadPoolBuilder::new().num_threads(2).build()?;
        let mut game = Referee::new(3794);
        let mut seats = [false; 2];
        loop {
            let obs = game.observation(Seat::First);
            if obs.public.terminal {
                break;
            }
            let mover = obs.public.turn;
            let v = View::of(&game.observation(seat(mover)));
            let baseline = static_best(&k, &l, &v)?;
            if obs.bag_size == 0 && !seats[mover] {
                let actual = teacher::settlements(
                    &k,
                    &l,
                    &v,
                    std::slice::from_ref(&baseline),
                    v.unseen,
                    12,
                    1,
                    &pool,
                )
                .map_err(anyhow::Error::msg)?[0];
                let mut replay = game.clone();
                while !replay.observation(Seat::First).public.terminal {
                    let who = replay.observation(Seat::First).public.turn;
                    let turn = View::of(&replay.observation(seat(who)));
                    let mv = static_best(&k, &l, &turn)?;
                    play(&k, &mut replay, mv.action, mv.score)?;
                }
                let s = replay.observation(Seat::First).public.scores;
                assert_eq!(actual, s[mover] - s[1 - mover]);
                seats[mover] = true;
            }
            play(&k, &mut game, baseline.action, baseline.score)?;
        }
        assert_eq!(seats, [true, true]);
        Ok(())
    }

    #[test]
    fn learned_final_spread_is_reversed_once_at_both_tails_and_tie() -> Result<()> {
        for last_is_root in [true, false] {
            let mut pmf = [0.; BINS];
            pmf[0] = 0.1;
            pmf[129] = 0.2;
            pmf[170] = 0.3;
            pmf[258] = 0.4;
            let mut est = Estimate::new();
            est.prediction(
                LeafPrediction {
                    pmf,
                    mp: 0.8,
                    spread: 30.,
                },
                last_is_root,
            )?;
            assert!((est.mp - if last_is_root { 0.8 } else { 0.2 }).abs() < 1e-6);
            let bins = est.mean_pmf();
            for (i, p) in pmf.iter().enumerate() {
                assert_eq!(*p, bins[if last_is_root { i } else { 258 - i }]);
            }
        }
        Ok(())
    }

    fn assets() -> Result<(Kwg, Klv)> {
        let read = |name| -> Result<Vec<u8>> { Ok(fs::read(std::env::var(name)?)?) };
        Ok((
            Kwg::from_bytes(&read("CRAB_KWG")?).map_err(anyhow::Error::msg)?,
            Klv::from_bytes(&read("CRAB_KLV")?).map_err(anyhow::Error::msg)?,
        ))
    }

    #[test]
    #[ignore = "requires CRAB_KWG and CRAB_KLV"]
    fn k4_selection_and_held_out_pricing_match_on_identical_worlds() -> Result<()> {
        #[derive(Default)]
        struct Native([Vec<f32>; 2]);
        impl greedy::Scorer<f32> for Native {
            fn submit(&mut self, slot: usize, rows: &[f32]) -> Result<(), String> {
                self.0[slot] = rows.to_vec();
                Ok(())
            }
            fn ready(&mut self, _: usize) -> Result<bool, String> {
                Ok(true)
            }
            fn collect(&mut self, slot: usize, out: &mut Vec<f32>) -> Result<(), String> {
                out.append(&mut self.0[slot]);
                Ok(())
            }
        }
        let (k, l) = assets()?;
        k.word_map();
        let pool = rayon::ThreadPoolBuilder::new().num_threads(2).build()?;
        let game = Referee::new(3952);
        let view = View::of(&game.observation(Seat::First));
        let mut arms = cutoff::deep_candidates(&k, &l, &view);
        arms.truncate(3);
        let mut one = [0; 27];
        one[game
            .observation(Seat::Second)
            .own
            .rack
            .iter()
            .position(|&n| n > 0)
            .unwrap()] = 1;
        let settings = ReplySearch::new(4, "first").map_err(anyhow::Error::msg)?;
        let until = Instant::now() + Duration::from_secs(60);
        let n = 8;
        for keep in [[0; 27], one] {
            let mut slots = Slots::new(Native::default());
            slots.known_opponent = Some(keep);
            slots.root_exchanges = [1, 0];
            let timing = cutoff::PipelineTiming::default();
            let selection = greedy::search_reply_halving(
                &k,
                &l,
                &view,
                arms.clone(),
                79,
                until,
                greedy::ReplyBudget::Worlds(n),
                &pool,
                Horizon::Two,
                128,
                greedy::Valuation::ModelWithEmptyLeaves,
                &mut slots,
                &timing,
                |leaf| leaf.native_mp,
                settings,
            )
            .map_err(anyhow::Error::msg)?;
            let mut submitted = 0;
            let priced = teacher::reply_worlds(
                &k,
                &l,
                &view,
                &arms,
                keep,
                79,
                n as usize,
                Horizon::Two,
                [1, 0],
                settings,
                &pool,
                until,
                |leaf| leaf.native_mp,
                |rows| {
                    submitted += rows.len();
                    Ok(rows.to_vec())
                },
                |p| f64::from(*p),
            )
            .map_err(anyhow::Error::msg)?;
            assert_eq!(submitted as u64, timing.submitted_neural.into_inner());
            assert_eq!(submitted, n as usize * arms.len() * 5);
            for (i, c) in arms.iter().enumerate() {
                let a = selection
                    .candidates
                    .iter()
                    .find(|x| x.action == c.action)
                    .unwrap();
                let sum: f64 = priced
                    .iter()
                    .skip(i)
                    .step_by(arms.len())
                    .map(|r| match r {
                        teacher::Return::Settled(s) => mp(*s),
                        teacher::Return::Leaf {
                            input,
                            last_is_root,
                        } => {
                            if *last_is_root {
                                f64::from(*input)
                            } else {
                                1. - f64::from(*input)
                            }
                        }
                    })
                    .sum();
                assert_eq!(a.samples, n);
                assert!((a.mean - sum / n as f64).abs() < 1e-10);
            }
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires CRAB_KWG and CRAB_KLV"]
    fn depth_four_teacher_prices_each_reply_and_one_physical_cutoff() -> Result<()> {
        let (k, l) = assets()?;
        let pool = rayon::ThreadPoolBuilder::new().num_threads(2).build()?;
        let game = Referee::new(3952);
        let view = View::of(&game.observation(Seat::First));
        let arms = [static_best(&k, &l, &view)?];
        for later in [2, 4] {
            let args =
                format!("--depths 4,4,4 --reply-k 4 --reply-plies every --reply-later-k {later}")
                    .split_whitespace()
                    .map(str::to_owned)
                    .collect::<Vec<_>>();
            let teacher = TeacherSettings::parse(&args)?;
            let known = game.observation(Seat::Second).own.rack;
            for keep in [[0; 27], known] {
                let mut batches = Vec::new();
                let results = teacher::reply_worlds(
                    &k,
                    &l,
                    &view,
                    &arms,
                    keep,
                    73,
                    1,
                    teacher.horizon(86),
                    [0; 2],
                    teacher.replies.unwrap(),
                    &pool,
                    Instant::now() + Duration::from_secs(60),
                    |leaf| (leaf.public_choice, leaf.native_mp),
                    |rows| {
                        let public = rows[0].0;
                        assert!(rows.iter().all(|(p, _)| *p == public));
                        batches.push((public, rows.len()));
                        Ok(rows.iter().map(|(_, mp)| *mp).collect())
                    },
                    |p| f64::from(*p),
                )
                .map_err(anyhow::Error::msg)?;
                assert_eq!(
                    batches,
                    [(true, 4), (true, later), (true, later), (false, 1)]
                );
                assert!(matches!(
                    results.as_slice(),
                    [teacher::Return::Leaf {
                        last_is_root: false,
                        ..
                    }]
                ));
            }
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires CRAB_KWG and CRAB_KLV"]
    fn held_out_prices_use_the_selected_move_on_the_original_world() -> Result<()> {
        let (k, l) = assets()?;
        let pool = rayon::ThreadPoolBuilder::new().num_threads(2).build()?;
        let game = Referee::new(3952);
        let view = View::of(&game.observation(Seat::First));
        let arms = crab_core::player::shortlist(&k, &l, &view, 3);
        let opponent = game.observation(Seat::Second).own.rack;
        let mut keep = [0; 27];
        let held = opponent.iter().position(|&n| n > 0).unwrap();
        keep[held] = 1;
        let n = 8;
        let encode =
            |leaf: greedy::Leaf<'_, '_>| (leaf.native_mp, leaf.kept, *leaf.board, leaf.history);
        let old = teacher::worlds(
            &k,
            &l,
            &view,
            &arms,
            keep,
            83,
            n,
            Horizon::Two,
            [1, 0],
            &pool,
            encode,
        )
        .map_err(anyhow::Error::msg)?;
        for width in [1, 2, 4, 8, 12] {
            let mut batches = Vec::new();
            let got = teacher::reply_worlds(
                &k,
                &l,
                &view,
                &arms,
                keep,
                83,
                n,
                Horizon::Two,
                [1, 0],
                ReplySearch::new(width, "first").map_err(anyhow::Error::msg)?,
                &pool,
                Instant::now() + Duration::from_secs(60),
                encode,
                |batch| {
                    let choosing = width > 1 && batches.is_empty();
                    batches.push(batch.to_vec());
                    Ok(batch
                        .iter()
                        .enumerate()
                        .map(|(i, row)| {
                            (
                                *row,
                                if choosing {
                                    ((i % width) + 1) as f64 / (width + 1) as f64
                                } else {
                                    0.125
                                },
                            )
                        })
                        .collect())
                },
                |p| p.1,
            )
            .map_err(anyhow::Error::msg)?;
            assert_eq!(got.len(), n * arms.len());
            let expected = if width > 1 {
                vec![width * got.len(), got.len()]
            } else {
                vec![got.len()]
            };
            assert_eq!(batches.iter().map(Vec::len).collect::<Vec<_>>(), expected);
            for (idx, (legacy, searched)) in old.iter().zip(got).enumerate() {
                let (
                    teacher::Return::Leaf {
                        input: prior,
                        last_is_root: false,
                    },
                    teacher::Return::Leaf {
                        input: chosen,
                        last_is_root: false,
                    },
                ) = (legacy, searched)
                else {
                    panic!("expected opponent leaf")
                };
                assert_eq!(
                    chosen.1, 0.125,
                    "target must use the physical leaf prediction"
                );
                assert_eq!(chosen.0, batches.last().unwrap()[idx]);
                if width == 1 {
                    assert_eq!(*prior, chosen.0);
                } else {
                    let picked = batches[0][(idx + 1) * width - 1];
                    assert_eq!(chosen.0.3[1], picked.3[1], "the opponent must maximize");
                }
            }
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires a finished NWL23 game and CRAB_KWG"]
    fn entry_replays_recorded_continuation() -> Result<()> {
        let path = std::path::PathBuf::from(std::env::var("CRAB_ENTRY_TEST_GAME")?);
        let k = Kwg::from_bytes(&fs::read(std::env::var("CRAB_KWG")?)?).map_err(anyhow::Error::msg)?;
        let e = entry(&k,&path,20)?;
        let mut original = Referee::with_opening_scores(e.provenance["source_seed"].as_u64().unwrap(),[0,0]);
        let mut suffix = e.game.clone();
        let start = e.provenance["entry_turn"].as_u64().unwrap() as usize;
        let mut shuffled = suffix.clone();
        shuffled.reshuffle_remaining_bag(105);
        let row = |game: &Referee| serde_json::to_value(e.tape.row(game, e.keeps, start as u16, 1)).unwrap();
        assert_eq!(row(&suffix), row(&shuffled));
        for who in 0..2 {
            let a = suffix.observation(seat(who));
            let b = shuffled.observation(seat(who));
            assert_eq!(a.public,b.public);
            assert_eq!(View::of(&a).rack,View::of(&b).rack);
        }
        for (i,line) in fs::read_to_string(path.join("turns.jsonl"))?.lines().enumerate() {
            if i>=start {assert_eq!(original,suffix);}
            let t:Value=serde_json::from_str(line)?;
            if t["action"].is_null() {break;}
            let a:ActionRecord=serde_json::from_value(t["action"].clone())?;
            play(&k,&mut original,a.action()?,a.event.score)?;
            if i>=start {play(&k,&mut suffix,a.action()?,a.event.score)?;}
        }
        Ok(())
    }
    #[test]
    #[ignore = "requires CRAB_KWG and CRAB_KLV"]
    fn staged_reply_tensors_and_choices_ignore_hidden_partitions_at_each_ply() -> Result<()> {
        let (lex, klv) = assets()?;
        let mut game = Referee::new(3952);
        for actor in 0..2 {
            let obs = game.observation(seat(actor));
            assert_eq!(obs.public.turn, actor);
            let root = View::of(&obs);
            let opponent = game.observation(seat(1 - actor)).own.rack;
            let bag: Vec<_> = (0..27).flat_map(|i| {
                std::iter::repeat_n(i as u8, usize::from(root.unseen[i] - opponent[i]))
            }).collect();
            for depth in [2, 4] {
                for prefix_len in 1..depth {
                    let prefix = vec![(Action::Pass, 0); prefix_len];
                    let field = |v, rack, bag: &[u8]| greedy::reply::inspect_world(
                        &lex, &klv, v, rack, bag, 4571, [0; 27], &prefix,
                        if prefix_len == 1 { 4 } else { 2 }, [0; 2], |leaf| {
                            assert!(leaf.public_choice);
                            let score = leaf.native_mp;
                            (LeafCriticInput::from_leaf(leaf), score)
                        },
                    ).map_err(anyhow::Error::msg);
                    let baseline = field(&root, opponent, &bag)?;
                    let mut alt = root.clone();
                    let mut other = opponent;
                    let mut draws = bag.clone();
                    let hidden = if prefix_len % 2 == 0 { &mut other } else { &mut alt.rack };
                    let face = hidden.iter().position(|&n| n > 0).unwrap();
                    let index = draws.iter().position(|&t| usize::from(t) != face).unwrap();
                    hidden[face] -= 1;
                    hidden[usize::from(draws[index])] += 1;
                    draws[index] = face as u8;
                    alt.unseen = other;
                    for &tile in &draws { alt.unseen[usize::from(tile)] += 1; }
                    let changed = field(&alt, other, &draws)?;
                    assert_eq!(baseline, changed);
                    let best = |rows: &[((Action, i32), (LeafCriticInput, f32))]| {
                        rows.iter().max_by(|a,b| a.1.1.total_cmp(&b.1.1)).unwrap().0
                    };
                    assert_eq!(best(&baseline), best(&changed));
                }
            }
            let mv = static_best(&lex, &klv, &root)?;
            play(&lex, &mut game, mv.action, mv.score)?;
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires CRAB_KWG and CRAB_KLV"]
    fn teacher_choices_ignore_hidden_partitions_for_either_replying_seat() -> Result<()> {
        let (k, l) = assets()?;
        let pool = rayon::ThreadPoolBuilder::new().num_threads(2).build()?;
        let pass = Candidate {
            action: Action::Pass,
            score: 0,
            prior: 0.,
            samples: 0,
            mean: 0.,
        };
        // One physical world and one forced root move. Record the full CUDA inputs
        // used by the chooser before the winning branch gets its joint target.
        let chooser = |view: &View, opponent: Rack, horizon, plies| -> Result<_> {
            let mut first = None;
            let _ = teacher::reply_worlds(
                &k,
                &l,
                view,
                std::slice::from_ref(&pass),
                opponent,
                137,
                1,
                horizon,
                [0; 2],
                ReplySearch::new(4, plies).map_err(anyhow::Error::msg)?,
                &pool,
                Instant::now() + Duration::from_secs(60),
                LeafCriticInput::from_leaf,
                |rows| {
                    first.get_or_insert_with(|| rows.to_vec());
                    Ok((0..rows.len())
                        .map(|i| (i + 1) as f64 / (rows.len() + 1) as f64)
                        .collect())
                },
                |v| *v,
            )
            .map_err(anyhow::Error::msg)?;
            let inputs = first.context("chooser produced no network inputs")?;
            ensure!(inputs.len() == 4, "expected four candidate inputs");
            Ok(inputs)
        };

        // At ply two, exchange a tile in the root passer's rack with one in the
        // bag. The replying seat still has the same rack and public history.
        let game = Referee::new(3952);
        let view = View::of(&game.observation(Seat::First));
        let opponent = game.observation(Seat::Second).own.rack;
        let old = view.rack.iter().position(|&n| n > 0).unwrap();
        let new = (0..27)
            .find(|&t| t != old && view.unseen[t] > opponent[t])
            .unwrap();
        let mut permuted = view.clone();
        permuted.rack[old] -= 1;
        permuted.rack[new] += 1;
        permuted.unseen[old] += 1;
        permuted.unseen[new] -= 1;
        assert_eq!(
            chooser(&view, opponent, Horizon::Two, "first")?,
            chooser(&permuted, opponent, Horizon::Two, "first")?
        );

        // At ply three, keep the public placement unchanged and swap one of
        // the static replier's kept tiles with a tile in the bag.
        let mut game = Referee::new(3952);
        for _ in 0..16 {
            let mover = game.observation(Seat::First).public.turn;
            let turn = View::of(&game.observation(seat(mover)));
            let played = static_best(&k, &l, &turn)?;
            play(&k, &mut game, played.action, played.score)?;
        }
        let obs = game.observation(Seat::First);
        assert_eq!(obs.bag_size, 13);
        let mover = obs.public.turn;
        let view = View::of(&game.observation(seat(mover)));
        let opponent = game.observation(seat(1 - mover)).own.rack;
        let mut permuted = opponent;
        permuted[2] -= 1;
        permuted[0] += 1;
        let board = Prepared::new(&k, &view.board);
        let best = |rack| words::best_klv(&board, rack, obs.bag_size, &l).action;
        assert_eq!(best(&opponent), best(&permuted));
        let horizon = Horizon::FourFromBag(0);
        assert_eq!(
            chooser(&view, opponent, horizon, "own-third-low-bag")?,
            chooser(&view, permuted, horizon, "own-third-low-bag")?
        );
        Ok(())
    }

    #[test]
    #[ignore = "requires CRAB_KWG and CRAB_KLV"]
    fn searched_rows_match_rollout_features_and_settlement_in_both_orientations() -> Result<()> {
        let (k, l) = assets()?;
        let pool = rayon::ThreadPoolBuilder::new().num_threads(2).build()?;
        let pass = Candidate {
            action: Action::Pass,
            score: 0,
            prior: 0.,
            samples: 0,
            mean: 0.,
        };
        for root_seat in 0..2 {
            let mut game = Referee::with_opening_scores(3952, [74, 31]);
            let mut tape = Tape::default();
            if root_seat == 1 {
                play(&k, &mut game, Action::Pass, 0)?;
                tape.push(0, Action::Pass, 0);
            }
            let mut v = View::of(&game.observation(seat(root_seat)));
            let other = game.observation(seat(1 - root_seat)).own.rack;
            let got = teacher::worlds(
                &k,
                &l,
                &v,
                std::slice::from_ref(&pass),
                other,
                83,
                1,
                Horizon::Two,
                [0; 2],
                &pool,
                LeafCriticInput::from_leaf,
            )
            .map_err(anyhow::Error::msg)?;
            let teacher::Return::Leaf {
                input,
                last_is_root,
            } = got.into_iter().next().unwrap()
            else {
                panic!("expected cutoff")
            };
            assert!(!last_is_root);
            let mut fork = game.clone();
            play(&k, &mut fork, Action::Pass, 0)?;
            tape.push(root_seat, Action::Pass, 0);
            let best = words::best_klv(&Prepared::new(&k, &v.board), &other, 86, &l);
            play(&k, &mut fork, best.action, best.score)?;
            tape.push(1 - root_seat, best.action, best.score);
            let used = best.action.consumed();
            let mut keeps = [v.rack; 2];
            keeps[1 - root_seat] = std::array::from_fn(|i| other[i] - used[i]);
            let row = tape.row(&fork, keeps, 2, 1);
            let (packed, _) = crab_arena::draw_returns::pack(&row, false, &k, &l)?;
            assert_eq!(packed, input);

            // A sixth pass settles immediately. Freeze both racks so the value is exact.
            v.scoreless = 5;
            let got = teacher::worlds(
                &k,
                &l,
                &v,
                std::slice::from_ref(&pass),
                other,
                4,
                8,
                Horizon::Two,
                [0; 2],
                &pool,
                LeafCriticInput::from_leaf,
            )
            .map_err(anyhow::Error::msg)?;
            let expected = v.scores[0] - v.scores[1] - crab_core::player::points(&v.rack)
                + crab_core::player::points(&other);
            for result in got {
                let teacher::Return::Settled(s) = result else {
                    panic!("sixth pass must settle")
                };
                assert_eq!(s, expected);
                let mut e = Estimate::new();
                e.settled(s);
                assert_eq!(
                    e.mp,
                    if expected == 0 {
                        0.5
                    } else {
                        f64::from(expected > 0)
                    }
                );
                assert_eq!(e.mean_pmf()[(expected.clamp(-129, 129) + 129) as usize], 1.);
            }
        }
        Ok(())
    }
}
