//! The afterboard policy proposes the first reply on common deals. Five-ply
//! continuations price that reply against greedy on the same physical draw.
use super::scorer::{candidate_observation, public_input};
use crate::root_field::{root_equity, shortlist_by_equity};
use anyhow::{Result, ensure};
use crab_core::{
    klv::Klv,
    movegen::{Kwg, Prepared, generate},
    player::{
        Candidate, Choice, View, cutoff,
        searched_settlement::{Deals, Fork},
        shortlist,
    },
};
use crab_inference::lane::{OUTPUT, Observation, SearchedScorer};
use rayon::prelude::*;
mod nested;
mod physical_search;
mod greedy_search;
pub mod refills;
pub mod backup;
mod terminal;
#[path = "afterfield/cutoff.rs"]
mod valued;
#[path = "afterfield/duel.rs"]
mod duel;
pub use duel::NomineeWork;
pub(crate) use valued::condition_on_responder;
use std::{
    path::Path,
    time::{Duration, Instant},
};

pub struct Scorer {
    model: SearchedScorer,
    greedy: Option<greedy_search::DeviceSearch>,
    physical: Option<crab_inference::lane::PhysicalLines>,
    low_bag_refills: bool,
    admission: Option<SearchedScorer>,
    raw: Vec<f32>,
    continuation: Continuation,
    cutoff_batch: usize,
    cutoff_plies: usize,
    native_guard_limit: u64,
    sampled_responder: bool,
}
#[derive(Clone, Copy, PartialEq, Eq)]
enum Continuation {
    FirstReply,
    WideCutoff,
    Nested,
    Terminal,
}
#[derive(Default)]
pub struct Work {
    pub legal: usize,
    pub root_rows: usize,
    pub corrected: u64,
    pub switches: usize,
    pub reply_rows: usize,
    pub inner_rows: usize,
    pub empty_entries: usize,
    pub unresolved_entries: usize,
    pub margin: f64,
    pub committed_neural: u64,
    pub committed_settlements: u64,
    pub cutoff_samples: Vec<u64>,
    pub native_bypasses: u64,
    pub generation_us: u64,
    pub producer_wait_us: u64,
    pub consumer_wait_us: u64,
    pub scoring_us: u64,
    pub leaf_search_us: u64,
    pub leaf_batches: u64,
    pub greedy_depth: usize,
    pub greedy_error: Option<String>,
    pub rollout_input_wait_us: u64,
    pub native_guard_worlds: u64,
    pub native_guard_us: u64,
    pub native_guard_additions: usize,
    pub native_guard_fallback: bool,
}
struct Branch<'a> {
    state: Fork<'a>,
    menu: Vec<Candidate>,
    obs: Vec<Observation>,
}

impl Scorer {
    pub fn load(path: &Path) -> Result<Self> {
        Ok(Self {
            model: SearchedScorer::load_afterfield(path).map_err(anyhow::Error::msg)?,
            greedy: None,
            physical: None,
            low_bag_refills: false,
            admission: None,
            raw: vec![],
            continuation: Continuation::FirstReply,
            cutoff_batch: 128,
            cutoff_plies: 4,
            native_guard_limit: 64,
            sampled_responder: false,
        })
    }
    /// A one-ply playing bundle scores the neural/classical top-16 union once.
    /// Set `one_ply_native_guard` to true to reproduce the guarded one-ply actor.
    /// The two- and four-ply cutoffs admit the native finalists before simulation.
    pub fn load_cutoff(path: &Path) -> Result<Self> {
        Self::load_cutoff_wave(path, 64, 128)
    }
    /// On a sampled policy-training turn, admit native finalists after the
    /// full 128-world screen. The one-ply value still scores each move once.
    pub fn load_generation_cutoff(path: &Path) -> Result<Self> {
        let mut net = Self::load_cutoff(path)?;
        if net.root_value_only() {
            net.native_guard_limit = 128;
        }
        Ok(net)
    }
    pub fn load_cutoff_wave(path: &Path, wave: usize, batch: usize) -> Result<Self> {
        ensure!((1..=1024).contains(&batch));
        use std::io::Read;
        let mut proposal = None;
        let mut cutoff_plies = 4;
        let mut native_guard_limit = 64;
        let mut sampled_responder = false;
        let mut value = path.to_owned();
        if path.extension().is_some_and(|s| s == "json") {
            #[derive(serde::Deserialize)]
            struct Weight {
                file: std::path::PathBuf,
                sha256: String,
            }
            #[derive(serde::Deserialize)]
            struct Bundle {
                schema: String,
                admission: Weight,
                value: Weight,
                cutoff_plies: Option<usize>,
                empty_nodes: Option<u64>,
                d4_min_bag: Option<usize>,
                half_trunk: Option<bool>,
                in_flight_slots: Option<usize>,
                event_wait: Option<bool>,
                one_ply_native_guard: Option<bool>,
                diagnostic_unguarded_one_ply: Option<bool>,
            }
            let bundle: Bundle = serde_json::from_slice(&std::fs::read(path)?)?;
            ensure!(
                matches!(
                    bundle.schema.as_str(),
                    "greedy-leaf-cutoff-v1" | "afterfield-cutoff-v1" | "afterfield-sampled-cutoff-v1" | "physical-lines-cutoff-v1" | "physical-lines-lowbag-refill-v1"
                ),
                "unknown bundle schema"
            );
            ensure!(bundle.half_trunk.is_none() || bundle.schema == "greedy-leaf-cutoff-v1", "FP16 trunk requires a greedy leaf bundle");
            ensure!(bundle.schema == "greedy-leaf-cutoff-v1" || (bundle.in_flight_slots.is_none() && bundle.event_wait.is_none()), "queue settings require a greedy leaf bundle");
            sampled_responder = bundle.schema == "afterfield-sampled-cutoff-v1";
            let resolve = |item: Weight| -> Result<std::path::PathBuf> {
                let file = path.parent().unwrap_or(Path::new(".")).join(item.file);
                ensure!(
                    crate::factual::digest(&file)? == item.sha256,
                    "checkpoint hash mismatch"
                );
                Ok(file)
            };
            let admission = resolve(bundle.admission)?;
            if bundle.schema == "greedy-leaf-cutoff-v1" {
                let depth = bundle.cutoff_plies.unwrap_or(4);
                ensure!(matches!(depth, 2 | 4) && bundle.one_ply_native_guard.is_none()
                    && bundle.diagnostic_unguarded_one_ply.is_none(),
                    "greedy leaves require a guarded D2 or D4 search");
                use crab_core::player::cutoff::greedy::Horizon;
                let horizon = if depth == 4 {
                    let minimum = bundle.d4_min_bag.unwrap_or(Horizon::DEFAULT_D4_MIN_BAG);
                    ensure!((8..=86).contains(&minimum), "D4 minimum bag outside the upper bag");
                    Horizon::FourFromBag(minimum)
                } else {
                    ensure!(bundle.d4_min_bag.is_none(), "a two-ply bundle has no D4 band");
                    Horizon::Two
                };
                return Ok(Self {
                    model: SearchedScorer::load_afterfield_wave(&admission, wave).map_err(anyhow::Error::msg)?,
                    greedy: Some(greedy_search::DeviceSearch::load(&resolve(bundle.value)?, batch,
                        bundle.empty_nodes.unwrap_or(8192), horizon, bundle.half_trunk, bundle.in_flight_slots.unwrap_or(2), bundle.event_wait.unwrap_or(false))?),
                    physical: None, low_bag_refills: false, admission: None, raw: vec![],
                    continuation: Continuation::WideCutoff, cutoff_batch: batch, cutoff_plies: depth,
                    native_guard_limit, sampled_responder: false,
                });
            }
            if matches!(bundle.schema.as_str(),"physical-lines-cutoff-v1" | "physical-lines-lowbag-refill-v1") {
                ensure!(
                    bundle.cutoff_plies == Some(2)
                        && bundle.one_ply_native_guard.is_none()
                        && bundle.diagnostic_unguarded_one_ply.is_none(),
                    "physical line critic requires its trained two-ply cutoff"
                );
                return Ok(Self {
                    model: SearchedScorer::load_afterfield_wave(&admission, wave)
                        .map_err(anyhow::Error::msg)?,
                    low_bag_refills: bundle.schema=="physical-lines-lowbag-refill-v1",
                    greedy: None,
                    physical: Some(crab_inference::lane::PhysicalLines::load(&resolve(bundle.value)?)
                        .map_err(anyhow::Error::msg)?),
                    admission: None,
                    raw: vec![],
                    continuation: Continuation::WideCutoff,
                    cutoff_batch: batch,
                    cutoff_plies: 2,
                    native_guard_limit,
                    sampled_responder: true,
                });
            }
            cutoff_plies = bundle.cutoff_plies.unwrap_or(4);
            ensure!(
                matches!(cutoff_plies, 1 | 2 | 4) && !(cutoff_plies == 1 && sampled_responder),
                "expected public root value or a two- or four-ply square cutoff"
            );
            if cutoff_plies == 1 {
                let historical = bundle.diagnostic_unguarded_one_ply.map(|off| !off);
                ensure!(
                    bundle.one_ply_native_guard.zip(historical).is_none_or(|(a,b)| a == b),
                    "conflicting one-ply guard settings"
                );
                if !bundle.one_ply_native_guard.or(historical).unwrap_or(false) {
                    native_guard_limit = 0;
                }
            } else {
                ensure!(
                    bundle.one_ply_native_guard.is_none() && bundle.diagnostic_unguarded_one_ply != Some(true),
                    "one-ply guard setting requires public one-ply scoring"
                );
            }
            proposal =
                Some(SearchedScorer::load_afterfield(&admission).map_err(anyhow::Error::msg)?);
            value = resolve(bundle.value)?;
        }
        let mut magic = [0; 8];
        std::fs::File::open(&value)?.read_exact(&mut magic)?;
        ensure!(
            &magic == b"CRABAF02",
            "four-ply value search requires a trained swing distribution"
        );
        Ok(Self {
            model: SearchedScorer::load_afterfield_wave(&value, wave)
                .map_err(anyhow::Error::msg)?,
            greedy: None,
            physical: None,
            low_bag_refills: false,
            admission: proposal,
            continuation: Continuation::WideCutoff,
            raw: vec![],
            cutoff_batch: batch,
            cutoff_plies,
            native_guard_limit,
            sampled_responder,
        })
    }
    pub fn load_nested(path: &Path) -> Result<Self> {
        let mut model = Self::load(path)?;
        model.continuation = Continuation::Nested;
        Ok(model)
    }
    pub fn load_terminal(path: &Path) -> Result<Self> {
        let mut model = Self::load(path)?;
        model.continuation = Continuation::Terminal;
        Ok(model)
    }

    fn scores(&mut self, x: &[Observation]) -> Result<&[f32]> {
        self.raw.clear();
        self.model
            .predict(x, &mut self.raw)
            .map_err(anyhow::Error::msg)?;
        ensure!(self.raw.len() == x.len() * OUTPUT && self.raw.iter().all(|v| v.is_finite()));
        Ok(&self.raw)
    }
    /// A public one-ply cutoff evaluates each candidate exactly once.
    pub fn root_value_only(&self) -> bool {
        self.cutoff_plies == 1
    }

    /// Score the actual pre-refill afterboard for each public action.
    pub fn square_values(
        &mut self,
        lex: &Kwg,
        view: &View,
        menu: &[Candidate],
    ) -> Result<Vec<f32>> {
        ensure!(
            self.continuation == Continuation::WideCutoff,
            "square values require a full-resolution value checkpoint"
        );
        let input = public_input(view)?;
        let parent = Prepared::new(lex, &view.board);
        let obs = menu
            .iter()
            .map(|c| candidate_observation(lex, &input, c.action, c.score, &parent))
            .collect::<Result<Vec<_>>>()?;
        Ok(self
            .scores(&obs)?
            .chunks_exact(OUTPUT)
            .zip(menu)
            .map(|(y, c)| {
                crab_inference::lane::square_match_points(
                    y,
                    anchor(view, input.bag, c),
                    view.scores[0] + c.score - view.scores[1],
                )
            })
            .collect())
    }
    /// Predictions for the actual responder menu, in responder perspective.
    pub fn menu_predictions(
        &mut self,
        lex: &Kwg,
        view: &View,
        menu: &[Candidate],
    ) -> Result<(Vec<[f32; 4]>, Vec<Observation>)> {
        let input = public_input(view)?;
        let parent = Prepared::new(lex, &view.board);
        let observations = menu
            .iter()
            .map(|c| candidate_observation(lex, &input, c.action, c.score, &parent))
            .collect::<Result<Vec<_>>>()?;
        let values = self
            .scores(&observations)?
            .chunks_exact(OUTPUT)
            .zip(menu)
            .map(|(y, c)| {
                let anchor = anchor(view, input.bag, c);
                [
                    c.prior / 5. + y[0],
                    1. / (1. + (-anchor - y[1]).exp()),
                    1. / (1. + (-anchor - y[3]).exp()),
                    1. / (1. + (-anchor - y[4]).exp()),
                ]
            })
            .collect();
        Ok((values, observations))
    }

    pub fn rank(
        &mut self,
        lex: &Kwg,
        klv: &Klv,
        v: &View,
        workers: &rayon::ThreadPool,
        until: Instant,
        work: &mut Work,
    ) -> Result<Option<(Vec<crab_core::movegen::PackedMove>, Vec<f32>, Vec<f32>)>> {
        let input = super::scorer::afterboard_input(v)?;
        let moves = generate(lex, &v.board, &[v.rack], usize::from(input.bag));
        let parent = Prepared::new(lex, &v.board);
        let eq = root_equity(klv, &v.rack, &moves);
        let mut ranks = Vec::with_capacity(moves.len());
        work.legal = moves.len();
        let mut last = Duration::ZERO;
        for chunk in moves.chunks(128) {
            if until.saturating_duration_since(Instant::now()) <= last {
                return Ok(None);
            }
            let start = Instant::now();
            let obs = workers.install(|| {
                chunk
                    .par_iter()
                    .map(|m| candidate_observation(lex, &input, m.action, m.score, &parent))
                    .collect::<Result<Vec<_>>>()
            })?;
            let offset = ranks.len();
            self.raw.clear();
            let admission = self.admission.as_mut().unwrap_or(&mut self.model);
            admission
                .predict(&obs, &mut self.raw)
                .map_err(anyhow::Error::msg)?;
            ensure!(self.raw.len() == obs.len() * OUTPUT && self.raw.iter().all(|v| v.is_finite()));
            ranks.extend(
                self.raw
                    .chunks_exact(OUTPUT)
                    .zip(&eq[offset..])
                    .map(|(y, e)| y[0] + e / 5.),
            );
            work.root_rows += chunk.len();
            last = start.elapsed();
        }
        Ok(Some((moves, eq, ranks)))
    }

    pub fn search(
        &mut self,
        lex: &Kwg,
        klv: &Klv,
        v: &View,
        seed: u64,
        until: Instant,
        rounds: u64,
        workers: &rayon::ThreadPool,
    ) -> Result<(Choice, Work)> {
        self.search_with_replies(lex, klv, v, seed, until, rounds, workers, None)
    }

    pub fn search_with_replies(
        &mut self,
        lex: &Kwg,
        klv: &Klv,
        v: &View,
        seed: u64,
        until: Instant,
        rounds: u64,
        workers: &rayon::ThreadPool,
        replies: Option<cutoff::PublicReplies<'_>>,
    ) -> Result<(Choice, Work)> {
        ensure!(replies.is_none() || self.continuation == Continuation::WideCutoff,
                "searched leaves require an afterboard value checkpoint");
        let mut work = Work::default();
        if self.low_bag_refills {
            let bag=v.unseen.iter().map(|&n|usize::from(n)).sum::<usize>()-v.opponent_rack_size;
            if !(8..=14).contains(&bag) {
                work.native_guard_fallback = true;
                return Ok((cutoff::search_deep(lex,klv,v,seed,until,rounds,workers),work));
            }
        }
        let start = Instant::now();
        let budget = until.saturating_duration_since(start);
        let timed = rounds == u64::MAX;
        let guard = if self.continuation == Continuation::WideCutoff && self.native_guard_limit > 0 {
            // Give the native top 64 a common prefix before neural admission.
            let deadline = if timed { start + budget / 4 } else { until };
            let guard_start = Instant::now();
            let screen = cutoff::search_deep(
                lex, klv, v, seed, deadline, rounds.min(self.native_guard_limit), workers,
            );
            work.native_guard_us = guard_start.elapsed().as_micros() as u64;
            work.native_guard_worlds = screen.rounds;
            Some(screen)
        } else {
            None
        };
        let can_recover = timed && self.greedy.is_some();
        let recover = |error: anyhow::Error, guard: Option<Choice>, mut work: Work| {
            if can_recover && let Some(saved) = guard {
                work.native_guard_fallback = true;
                work.greedy_error = Some(error.to_string());
                Ok((saved, work))
            } else {
                Err(error)
            }
        };
        let rank_start = Instant::now();
        let ranked = match self.rank(
            lex,
            klv,
            v,
            workers,
            if timed {
                (rank_start + budget / 4).min(until)
            } else {
                until
            },
            &mut work,
        ) {
            Ok(ranked) => ranked,
            Err(error) => return recover(error, guard, work),
        };
        let Some((moves, eq, ranks)) = ranked else {
            ensure!(timed, "incomplete fixed-work root ranking");
            let native = cutoff::search_deep(lex, klv, v, seed, until, rounds, workers);
            work.native_guard_fallback = self.continuation == Continuation::WideCutoff;
            if let Some(saved) = guard {
                work.native_guard_fallback = true;
                if native.rounds < saved.rounds {
                    return Ok((saved, work));
                }
            }
            return Ok((native, work));
        };
        let mut field = shortlist_by_equity(&moves, &eq, &eq, &ranks, 16);
        if let Some(screen) = &guard {
            work.native_guard_additions =
                crate::root_field::include_native_finalists(&mut field, &screen.candidates);
        }
        if self.continuation == Continuation::WideCutoff {
            let choice = match self.counterplay_field(lex, klv, v, field, seed, until, rounds, workers, &mut work, replies) {
                Ok(choice) => choice,
                Err(error) => return recover(error, guard, work),
            };
            if let Some(screen) = guard {
                if work.committed_neural == 0 && (self.greedy.is_none() || work.committed_settlements == 0) {
                    work.native_guard_fallback = true;
                    return Ok((screen, work));
                }
            }
            return Ok((choice, work));
        }
        let mut screen = cutoff::search_deep_field(
            lex,
            klv,
            v,
            field,
            seed,
            if timed { start + budget * 2 / 3 } else { until },
            rounds,
            workers,
        );
        self.refine(
            lex,
            klv,
            v,
            &mut screen,
            seed,
            until,
            rounds,
            workers,
            &mut work,
        )?;
        Ok((screen, work))
    }

    /// Estimate the change in the finalist gap when replacing the greedy first reply.
    pub fn refine(
        &mut self,
        lex: &Kwg,
        klv: &Klv,
        v: &View,
        screen: &mut Choice,
        seed: u64,
        until: Instant,
        rounds: u64,
        workers: &rayon::ThreadPool,
        work: &mut Work,
    ) -> Result<()> {
        if screen.candidates.len() < 2 || screen.rounds == 0 {
            return Ok(());
        }
        if self.continuation == Continuation::Terminal {
            return self.terminal(lex, klv, v, screen, seed, until, rounds, workers, work);
        }
        let finalists = &screen.candidates[..2];
        let gap = finalists[0].mean - finalists[1].mean;
        let deals = Deals::new(lex, v);
        let mut sum = 0.;
        let mut sum_sq = 0.;
        // One bounded queue precomputes the next physical wave while CUDA scores this one.
        // The same two actions, eight racks, and all menus commit together.
        std::thread::scope(|scope| -> Result<()> {
            let (tx, rx) = std::sync::mpsc::sync_channel(1);
            scope.spawn(move || {
                for wave in 0..rounds.div_ceil(8) {
                    if Instant::now() >= until {
                        break;
                    }
                    let n = (rounds - wave * 8).min(8);
                    let result: Result<Vec<_>> = workers.install(|| {
                        (0..n as usize * 2)
                            .into_par_iter()
                            .map(|j| {
                                let world = deals.sample(
                                    seed ^ 0xa6a7b492dc178035
                                        ^ (wave * 8 + j as u64 / 2)
                                            .wrapping_mul(0x9e3779b97f4a7c15),
                                );
                                let state = deals.fork(&world).play(&finalists[j % 2]);
                                let mut menu = vec![];
                                let mut obs = vec![];
                                if let Some(view) = state.reply_view() {
                                    let bag =
                                        view.unseen.iter().map(|&t| usize::from(t)).sum::<usize>()
                                            - view.opponent_rack_size;
                                    if bag >= 8 && view.scoreless < 5 {
                                        menu = shortlist(lex, klv, &view, 8);
                                        let input = public_input(&view)?;
                                        let parent = Prepared::new(lex, &view.board);
                                        for c in &menu {
                                            obs.push(candidate_observation(
                                                lex, &input, c.action, c.score, &parent,
                                            )?);
                                        }
                                    }
                                }
                                Ok(Branch { state, menu, obs })
                            })
                            .collect()
                    });
                    if tx.send(result).is_err() {
                        break;
                    }
                }
            });
            let mut latency = Duration::ZERO;
            for batch in rx {
                let mut batch = batch?;
                if until.saturating_duration_since(Instant::now()) <= latency {
                    break;
                }
                let t = Instant::now();
                let obs = batch
                    .iter_mut()
                    .flat_map(|b| std::mem::take(&mut b.obs))
                    .collect::<Vec<_>>();
                if obs.is_empty() {
                    break;
                }
                let raw = self.scores(&obs)?;
                let mut pred = raw.chunks_exact(OUTPUT);
                let mut rankings = Vec::with_capacity(batch.len());
                for b in &batch {
                    rankings.push(
                        b.menu
                            .iter()
                            .map(|c| c.prior / 5. + pred.next().unwrap()[0])
                            .collect::<Vec<_>>(),
                    );
                }
                let selected = if self.continuation == Continuation::Nested {
                    let Some((indices, rows)) =
                        self.nested_replies(lex, klv, &batch, &rankings, workers, until)?
                    else {
                        break;
                    };
                    work.inner_rows += rows;
                    indices
                } else {
                    rankings
                        .iter()
                        .map(|r| {
                            (0..r.len())
                                .max_by(|&a, &b| r[a].total_cmp(&r[b]).then(b.cmp(&a)))
                                .unwrap_or(0)
                        })
                        .collect()
                };
                let changes = selected
                    .into_iter()
                    .zip(&batch)
                    .map(|(i, b)| (i != 0).then(|| (b.menu[i].action, b.menu[i].score)))
                    .collect::<Vec<_>>();
                let delta: Vec<_> = workers.install(|| {
                    batch
                        .par_iter()
                        .zip(&changes)
                        .map(|(b, c)| {
                            c.map_or(0., |reply| {
                                b.state.cutoff_with_reply(klv, 5, Some(reply))
                                    - b.state.cutoff_with_reply(
                                        klv,
                                        5,
                                        Some((b.menu[0].action, b.menu[0].score)),
                                    )
                            })
                        })
                        .collect()
                });
                latency = t.elapsed();
                if Instant::now() >= until {
                    break;
                }
                work.reply_rows += obs.len();
                work.switches += changes.iter().flatten().count();
                for pair in delta.chunks_exact(2) {
                    let d = pair[1] - pair[0];
                    sum += d;
                    sum_sq += d * d;
                    work.corrected += 1;
                }
            }
            Ok(())
        })?;
        if work.corrected >= 8 {
            let n = work.corrected as f64;
            let mean = sum / n;
            let se = ((sum_sq / n - mean * mean).max(0.) / (n - 1.)).sqrt();
            work.margin = mean - gap;
            if work.margin > se {
                screen.candidates.swap(0, 1);
                screen.action = screen.candidates[0].action;
                screen.score = screen.candidates[0].score;
            }
        }
        Ok(())
    }
}

/// Encode a simulated play from the mover's public pre-refill view. The
/// supplied generator cache must describe the child after applying the move.
pub fn square_leaf(
    klv: &Klv,
    view: &View,
    action: crab_core::movegen::Action,
    score: i32,
    child: &Prepared<'_>,
) -> Result<(Observation, f32, i32)> {
    let observation = super::scorer::rollout_observation(view, action, score, child)?;
    let used = action.consumed();
    let kept = std::array::from_fn(|i| view.rack[i] - used[i]);
    let prior = score as f32 + klv.leave_value(&kept);
    let candidate = Candidate {
        action,
        score,
        prior,
        mean: 0.,
        samples: 0,
    };
    let bag = view.unseen.iter().map(|&n| usize::from(n)).sum::<usize>() - view.opponent_rack_size;
    Ok((
        observation,
        anchor(view, bag.try_into()?, &candidate),
        view.scores[0] + score - view.scores[1],
    ))
}

/// Sampled physical afterboard for studying searched prefixes, including low bags.
pub fn sampled_prefix_observation(
    view: &View, action: crab_core::movegen::Action, score: i32, child: &Prepared<'_>,
    klv: &Klv, responder: &crab_core::Rack,
) -> Result<Observation> {
    let input = super::scorer::afterboard_input(view)?;
    let (_, context, _) = super::root_input(&input, action, score)?;
    let public = Observation::public_afterboard(
        crab_inference::afterboard::prepared_cells(child, &view.board), context,
    ).map_err(anyhow::Error::msg)?;
    condition_on_responder(&public, klv, view, action, child, responder)
}

fn anchor(view: &View, bag: u8, c: &Candidate) -> f32 {
    let placed = if matches!(c.action, crab_core::movegen::Action::Place(_)) {
        c.action.consumed().iter().sum()
    } else {
        0
    };
    let [bias, slope] = crab_core::player::match_expectation::coefficients(
        usize::from(bag.saturating_sub(placed)),
        1,
    );
    (bias + slope * (f64::from(view.scores[0] - view.scores[1]) + f64::from(c.prior)) / 50.) as f32
}
