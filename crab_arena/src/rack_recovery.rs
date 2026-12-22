//! How much of the opponent's rack one public move reveals, measured on
//! archived games against external engines.
//!
//! Each external move with tiles left in the bag afterwards becomes one job,
//! seen as the other seat saw it: the board before the move, the move and the
//! pool that seat could not see. The target is the opponent's rack at the
//! observer's next turn, after the refill, which is what Crab's search draws.
//!
//! The choice model is a softmax over every legal action of a hypothetical
//! rack by static score plus KLV2 leave, mixed with a uniform floor:
//! q(a | R) = (1 - f) softmax_T(a) + f / |actions(R)|. For a placement that
//! kept k tiles, the posterior over the leave L is proportional to
//! ways(unseen, placed + L) q(a | placed + L) and the rack is L plus a
//! physical refill from the bag that rack left behind. Leaves are enumerated
//! exactly when at most `cap` exist, otherwise drawn physically and importance
//! weighted. An exchange of n tiles hides the discards. Its evidence averages
//! the summed exchange probabilities over physical racks, and the true rack's
//! mass sums over its possible leaves and discards.
//!
//! Every job writes one JSON row: the class, the information the kept tiles
//! carry about the rack, the uniform log loss Crab pays today, the move-free
//! posterior's loss and the model's loss under each policy in the grid. The
//! report fits the policy on training deals and grades held-out deals.
use super::{Action, Kwg, Match, Rack, game_with_observer};
use anyhow::{Context, Result, anyhow, ensure};
use crab_core::{
    belief::{
        LastMove, Predictor, Scored, Seen, physical_probability,
        single::{containing_mass, distinct, draw, draw_entropy, leaves, minus, misses, plus, prior},
        valued::PublicTurn,
    },
    klv::Klv,
    player::{Rng, cutoff::greedy::LeafMove},
    referee::{DISTRIBUTION, PublicMove, scalar_board},
};
use std::{
    collections::{HashMap, HashSet},
    fs,
    hash::{Hash, Hasher},
    io::Write,
    sync::{
        Mutex,
        atomic::{AtomicUsize, Ordering},
    },
    time::Instant,
};

pub(super) const TEMPERATURES: [f64; 9] = [1., 1.5, 2., 3., 4., 6., 8., 12., 20.];
pub(super) const FLOORS: [f64; 5] = [0.005, 0.02, 0.05, 0.15, 0.4];
const POLICIES: usize = TEMPERATURES.len() * FLOORS.len();
const EXTERNAL: [&str; 3] = ["macondo", "macondo-ml", "magpie"];
/// Physical racks averaged for an exchange's evidence.
const EXCHANGE_RACKS: usize = 1024;
/// Discard multisets per leave of the true rack when they cannot all be listed.
const DISCARDS: usize = 128;

pub(super) struct Job {
    pub(super) opponent: String,
    pub(super) held_out: bool,
    pub(super) deal: u64,
    /// What the observer knew. An inference reads this field and no other.
    pub(super) turn: PublicTurn,
    /// The mover's rack at its next turn.
    pub(super) truth: Rack,
    /// What the mover kept.
    pub(super) kept: Rack,
}

fn count(rack: &Rack) -> usize {
    rack.iter().map(|&n| usize::from(n)).sum()
}

fn parse(text: &str) -> Result<Rack> {
    super::belief::parse_rack(text)
}

/// Grade a placement's or exchange's probability under every policy from
/// one generation of a rack's legal actions.
struct Choice {
    actions: f64,
    peak: f64,
    /// Sum of exp((e - peak) / T) for each temperature.
    totals: [f64; TEMPERATURES.len()],
    /// Matching actions: tiles parted with and equity.
    seen: Vec<(Rack, f64)>,
}

impl Choice {
    fn of(predictor: &Predictor<'_>, rack: &Rack, scored: &mut Scored) -> Self {
        predictor.score(rack, scored);
        let peak = scored.equities.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64;
        let mut totals = [0.; TEMPERATURES.len()];
        for &e in &scored.equities {
            for (total, t) in totals.iter_mut().zip(TEMPERATURES) {
                *total += ((e as f64 - peak) / t).exp();
            }
        }
        Self {
            actions: scored.equities.len() as f64,
            peak,
            totals,
            seen: scored.seen.iter().map(|&(gone, e)| (gone, e as f64)).collect(),
        }
    }

    fn q(&self, policy: usize, equity: f64) -> f64 {
        let (t, f) = (policy / FLOORS.len(), FLOORS[policy % FLOORS.len()]);
        (1. - f) * ((equity - self.peak) / TEMPERATURES[t]).exp() / self.totals[t] + f / self.actions
    }

    /// q of the one matching placement, or of the given discard.
    fn of_gone(&self, policy: usize, gone: &Rack) -> f64 {
        self.seen
            .iter()
            .find(|(tiles, _)| tiles == gone)
            .map_or(0., |&(_, e)| self.q(policy, e))
    }
}

struct Cache<'a> {
    predictor: Predictor<'a>,
    scored: Scored,
    racks: HashMap<Rack, Choice>,
}

impl<'a> Cache<'a> {
    fn get(&mut self, rack: &Rack) -> &Choice {
        if !self.racks.contains_key(rack) {
            let choice = Choice::of(&self.predictor, rack, &mut self.scored);
            self.racks.insert(*rack, choice);
        }
        &self.racks[rack]
    }
}

/// Probability that tile t appears in the rack, for each tile type.
type Presence = [f64; 27];

fn refill_presence(leave: &Rack, bag: &Rack, draws: usize) -> Presence {
    std::array::from_fn(|t| if leave[t] > 0 { 1. } else { 1. - misses(bag, t, draws) })
}

pub(super) struct Row {
    json: serde_json::Value,
    /// Tile presence under the uniform rack and under each policy, and the truth.
    presence: (Presence, Vec<Presence>, Rack),
    key: String,
}

pub(super) fn band(bag: usize) -> &'static str {
    match bag {
        1 => "1",
        2..=7 => "2-7",
        8..=14 => "8-14",
        15..=20 => "15-20",
        _ => "21+",
    }
}

fn evaluate(lex: &Kwg, klv: &Klv, job: &Job, cap: usize, seed: u64) -> Result<Option<Row>> {
    let start = Instant::now();
    let last = &job.turn.last;
    let unseen = last.unseen;
    let placed = last.placed();
    let after = minus(&unseen, &placed).context("placed tiles outside the pool")?;
    let bag_after = count(&after) - 7;
    let mut rng = Rng::new(seed);
    let mut cache = Cache { predictor: Predictor::new(lex, klv, last), scored: Scored::default(), racks: HashMap::new() };
    let uniform_presence: Presence = std::array::from_fn(|t| 1. - misses(&after, t, 7));
    let uniform = -physical_probability(&after, &job.truth).ln();
    ensure!(uniform.is_finite(), "true rack outside the unseen pool");
    let h_rack = draw_entropy(&after, 7);
    let (class, k, info, qfree, model, leave_rows, support, enumerated, presence);
    match &last.seen {
        Seen::Place(..) => {
            k = 7 - count(&placed);
            if k == 0 {
                return Ok(None);
            }
            class = format!("place-k{k}");
            let refill = 7 - k;
            info = h_rack - draw_entropy(&minus(&after, &job.kept).context("kept outside pool")?, refill);
            // Evidence over leaves.
            let feasible = distinct(&after, k);
            enumerated = feasible <= cap as u64;
            let proposals: Vec<(Rack, f64)> = if enumerated {
                leaves(&after, k).into_iter().map(|l| (l, 1.)).collect()
            } else {
                (0..cap)
                    .map(|_| {
                        let l = draw(&after, k, &mut rng);
                        let p = physical_probability(&after, &l);
                        (l, 1. / (p * cap as f64))
                    })
                    .collect()
            };
            support = proposals.len();
            let mut z = [0.; POLICIES];
            let mut post = vec![[0.; 27]; POLICIES];
            for (l, scale) in &proposals {
                let rack = plus(&placed, l);
                let w = prior(&unseen, &placed, l) * scale;
                let bag = minus(&after, l).unwrap();
                let shown = refill_presence(l, &bag, refill.min(count(&bag)));
                let choice = cache.get(&rack);
                ensure!(choice.seen.len() == 1, "recorded placement missing from its rack's legal moves");
                for p in 0..POLICIES {
                    let g = w * choice.of_gone(p, &placed);
                    z[p] += g;
                    for t in 0..27 {
                        post[p][t] += g * shown[t];
                    }
                }
            }
            presence = post.iter().zip(z).map(|(s, m)| std::array::from_fn(|t| s[t] / m)).collect::<Vec<Presence>>();
            let z0 = containing_mass(&unseen, &placed, k);
            // The true rack's mass sums over its possible leaves.
            let mut num = [0.; POLICIES];
            let mut num0 = 0.;
            for l in leaves(&job.truth, k) {
                let bag = minus(&after, &l).unwrap();
                let refilled = physical_probability(&bag, &minus(&job.truth, &l).unwrap());
                let w = prior(&unseen, &placed, &l) * refilled;
                num0 += w;
                let choice = cache.get(&plus(&placed, &l));
                for p in 0..POLICIES {
                    num[p] += w * choice.of_gone(p, &placed);
                }
            }
            qfree = -(num0 / z0).ln();
            model = (0..POLICIES).map(|p| -(num[p] / z[p]).ln()).collect::<Vec<_>>();
            // Leave log loss against the physical draw Crab uses today.
            let w_true = prior(&unseen, &placed, &job.kept);
            let choice = cache.get(&plus(&placed, &job.kept));
            let leave_uniform = -physical_probability(&after, &job.kept).ln();
            let leave_qfree = -(w_true / z0).ln();
            let leave_model: Vec<f64> =
                (0..POLICIES).map(|p| -(w_true * choice.of_gone(p, &placed) / z[p]).ln()).collect();
            leave_rows = Some((leave_uniform, leave_qfree, leave_model));
        }
        Seen::Exchange(n) => {
            let n = usize::from(*n);
            k = 7 - n;
            class = format!("exchange-{n}");
            info = h_rack - draw_entropy(&minus(&unseen, &job.kept).context("kept outside pool")?, n);
            enumerated = false;
            // Evidence: mean summed exchange probability over physical racks.
            let mut z = [0.; POLICIES];
            let mut post = vec![[0.; 27]; POLICIES];
            for _ in 0..EXCHANGE_RACKS {
                let rack = draw(&unseen, 7, &mut rng);
                let bag = minus(&unseen, &rack).unwrap();
                let choice = cache.get(&rack);
                let shown: Vec<(f64, Presence)> = choice
                    .seen
                    .iter()
                    .map(|(gone, e)| (*e, refill_presence(&minus(&rack, gone).unwrap(), &bag, n)))
                    .collect();
                for p in 0..POLICIES {
                    for (e, s) in &shown {
                        let g = choice.q(p, *e) / EXCHANGE_RACKS as f64;
                        z[p] += g;
                        for t in 0..27 {
                            post[p][t] += g * s[t];
                        }
                    }
                }
            }
            presence = post.iter().zip(z).map(|(s, m)| std::array::from_fn(|t| s[t] / m)).collect();
            support = EXCHANGE_RACKS;
            let mut num = [0.; POLICIES];
            // A discard returns after the draw, so it never shares tiles
            // with the draw: propose discards from the unseen pool less the
            // true rack. Any other discard has refill probability zero.
            let rest = minus(&unseen, &job.truth).context("true rack outside the pool")?;
            for l in leaves(&job.truth, k) {
                let drawn = minus(&job.truth, &l).unwrap();
                let all = distinct(&rest, n) <= DISCARDS as u64;
                let discards: Vec<(Rack, f64)> = if all {
                    leaves(&rest, n).into_iter().map(|d| (d, 1.)).collect()
                } else {
                    (0..DISCARDS)
                        .map(|_| {
                            let d = draw(&rest, n, &mut rng);
                            (d, 1. / (physical_probability(&rest, &d) * DISCARDS as f64))
                        })
                        .collect()
                };
                for (d, scale) in discards {
                    let rack = plus(&l, &d);
                    let Some(bag) = minus(&unseen, &rack) else { continue };
                    let refilled = physical_probability(&bag, &drawn);
                    if refilled == 0. {
                        continue;
                    }
                    let w = physical_probability(&unseen, &rack) * refilled * scale;
                    let choice = cache.get(&rack);
                    for p in 0..POLICIES {
                        num[p] += w * choice.of_gone(p, &d);
                    }
                }
            }
            // No move-free posterior: every rack can exchange.
            qfree = uniform;
            model = (0..POLICIES).map(|p| -(num[p] / z[p]).ln()).collect();
            leave_rows = None;
        }
        Seen::Pass => return Ok(None),
    }
    let mut json = serde_json::json!({
        "opponent": job.opponent, "held_out": job.held_out, "deal": job.deal.to_string(),
        "class": class, "kept": k, "bag_before": last.bag, "bag_after": bag_after,
        "h_rack": h_rack, "info": info, "uniform": uniform, "qfree": qfree, "model": model,
        "support": support, "enumerated": enumerated, "racks_scored": cache.racks.len(),
        "micros": start.elapsed().as_micros() as u64,
    });
    if let Some((u, q, m)) = leave_rows {
        json["leave_uniform"] = u.into();
        json["leave_qfree"] = q.into();
        json["leave_model"] = m.into();
    }
    let key = format!("{}|{}|{}|{}", job.opponent, if job.held_out { "held-out" } else { "train" }, class, band(bag_after));
    Ok(Some(Row { json, presence: (uniform_presence, presence, job.truth), key }))
}

pub(super) fn jobs(lex: &Kwg, manifest: &str) -> Result<Vec<Job>> {
    let mut jobs = Vec::new();
    let mut skipped = 0;
    let mut unique = HashSet::new();
    for line in fs::read_to_string(manifest)?.lines() {
        let row: serde_json::Value = serde_json::from_str(line)?;
        let path = row["path"].as_str().context("manifest path")?;
        let held_out = row["split"].as_str() == Some("held-out");
        let opponent = row["opponent"].as_str().context("manifest opponent")?.to_string();
        let pair: Match = serde_json::from_slice(&fs::read(path)?).with_context(|| path.to_string())?;
        for (leg, game) in pair.games.iter().enumerate() {
            if game.expired_actor.is_some() {
                continue;
            }
            let mut ply = 0;
            let mut found = Vec::new();
            let replay = game_with_observer(&pair, leg, lex, None, Some(game), |observation, played, _| {
                let public = observation.public;
                let here = ply;
                ply += 1;
                let mover = pair.players[game.seats[public.turn]].as_str();
                if observation.bag_size == 0 || !EXTERNAL.contains(&mover) {
                    return Ok(());
                }
                let Some(next) = game.turns.get(here + 1) else { return Ok(()) };
                let truth = parse(&next.racks[public.turn])?;
                if count(&truth) != 7 || next.bag_count == 0 {
                    return Ok(());
                }
                ensure!(next.bag_count + count(&truth) + count(&parse(&next.racks[1 - public.turn])?) <= 100);
                let turn = &game.turns[here];
                let board = scalar_board(&public.board);
                let observer = parse(&turn.racks[1 - public.turn])?;
                let mut unseen = DISTRIBUTION;
                for &cell in board.iter().filter(|&&c| c != 0) {
                    unseen[if cell & 128 != 0 { 26 } else { usize::from(cell & 127) - 1 }] -= 1;
                }
                for (n, held) in unseen.iter_mut().zip(observer) {
                    *n -= held;
                }
                let (seen, gone) = match played {
                    Action::Place(tiles) => {
                        let seen = Seen::placed(tiles);
                        let Seen::Place(_, used) = seen else { unreachable!() };
                        (seen, used)
                    }
                    Action::Exchange(tiles) => (Seen::Exchange(count(tiles) as u8), *tiles),
                    Action::Pass => (Seen::Pass, [0; 27]),
                };
                let kept = minus(&observation.own.rack, &gone).context("move outside the mover's rack")?;
                ensure!(minus(&truth, &kept).is_some(), "next rack lacks the kept tiles");
                let last = LastMove::new(board, unseen, observation.bag_size, seen).map_err(|e| anyhow!(e))?;
                let mut h = std::collections::hash_map::DefaultHasher::new();
                format!("{last:?}{truth:?}").hash(&mut h);
                // Seats alternate, so the mover made every second move before this one.
                let mover = public.history.len() % 2;
                ensure!(mover == public.turn, "seats did not alternate");
                let mut exchanges = [0u16; 2];
                for (i, (mv, _)) in public.history.iter().enumerate() {
                    exchanges[usize::from(i % 2 != mover)] += u16::from(matches!(mv, PublicMove::Exchange(_)));
                }
                let previous = match public.history.last() {
                    None => LeafMove::Missing,
                    Some((PublicMove::Pass, _)) => LeafMove::Pass,
                    Some((PublicMove::Exchange(n), _)) => LeafMove::Exchange(*n),
                    Some((PublicMove::Place(tiles), score)) => match Seen::placed(tiles) {
                        Seen::Place(action, _) => LeafMove::from_action(action, *score),
                        _ => unreachable!(),
                    },
                };
                let turn = PublicTurn {
                    last,
                    scores: [public.scores[public.turn], public.scores[1 - public.turn]],
                    scoreless: public.scoreless,
                    exchanges,
                    previous,
                };
                found.push((h.finish(), Job { opponent: opponent.clone(), held_out, deal: pair.seed, turn, truth, kept }));
                Ok(())
            })
            .with_context(|| format!("{path} leg {leg}"));
            // A leg that does not replay exactly under today's referee
            // contributes nothing.
            if let Err(e) = replay {
                eprintln!("skipped: {e:#}");
                skipped += 1;
                continue;
            }
            for (key, job) in found {
                if unique.insert(key) {
                    jobs.push(job);
                }
            }
        }
    }
    eprintln!("{skipped} legs skipped for failing replay");
    Ok(jobs)
}

/// Share the replay checks, physical-deal split and duplicate filter with
/// rack-recovery. The opponent's refill never enters this file.
pub(super) fn export_keeps(args: &[String]) -> Result<()> {
    let [kwg, manifest, out] = args else {
        anyhow::bail!("racknet-export KWG MANIFEST OUT")
    };
    let lex = Kwg::from_bytes(&fs::read(kwg)?).map_err(anyhow::Error::msg)?;
    let mut file = std::io::BufWriter::new(fs::File::create(out)?);
    for job in jobs(&lex, manifest)? {
        let last = &job.turn.last;
        let (slots, exchange) = match last.seen {
            Seen::Place(crab_core::movegen::Action::Place(slots), _) => (slots, 0),
            Seen::Pass => ([0; 7], 0),
            Seen::Exchange(n) => ([0; 7], n),
            _ => unreachable!(),
        };
        writeln!(file, "{}", serde_json::json!({
            "seed": job.deal, "engine": job.opponent.split(':').next(),
            "test": job.held_out, "board": &last.board[..], "pool": last.unseen,
            "slots": slots, "exchange": exchange, "kept": job.kept,
            "scores": job.turn.scores, "scoreless": job.turn.scoreless,
        }))?;
    }
    file.flush()?;
    Ok(())
}

/// `rack-recovery KWG KLV THREADS CAP MANIFEST OUT`: one JSON row per job in
/// OUT, and tile-presence reliability bins in OUT.calibration.json.
pub(super) fn run(args: &[String]) -> Result<()> {
    let [kwg, klv, threads, cap, manifest, out] = args else {
        anyhow::bail!("rack-recovery KWG KLV THREADS CAP MANIFEST OUT")
    };
    let lex = Kwg::from_bytes(&fs::read(kwg)?).map_err(anyhow::Error::msg)?;
    let klv = Klv::from_bytes(&fs::read(klv)?).map_err(anyhow::Error::msg)?;
    let (threads, cap): (usize, usize) = (threads.parse()?, cap.parse()?);
    ensure!(threads > 0 && cap > 0);
    let start = Instant::now();
    let jobs = jobs(&lex, manifest)?;
    eprintln!("{} jobs in {:.1} s", jobs.len(), start.elapsed().as_secs_f64());
    let next = AtomicUsize::new(0);
    // Reliability bins: key -> (uniform bins, per-policy bins), each bin
    // holding count, summed prediction and summed outcome.
    type Bins = [[f64; 3]; 10];
    let bins: Mutex<HashMap<String, (Bins, Vec<Bins>)>> = Mutex::new(HashMap::new());
    let rows = Mutex::new(Vec::new());
    std::thread::scope(|scope| -> Result<()> {
        let workers: Vec<_> = (0..threads)
            .map(|_| {
                scope.spawn(|| -> Result<()> {
                    loop {
                        let i = next.fetch_add(1, Ordering::Relaxed);
                        let Some(job) = jobs.get(i) else { return Ok(()) };
                        let Some(row) = evaluate(&lex, &klv, job, cap, 0x5eed ^ i as u64)
                            .with_context(|| format!("job {i}: {:?}", job.turn.last.seen))?
                        else {
                            continue;
                        };
                        let (uniform, policies, truth) = &row.presence;
                        {
                            let mut bins = bins.lock().unwrap();
                            let entry = bins.entry(row.key.clone()).or_insert_with(|| ([[0.; 3]; 10], vec![[[0.; 3]; 10]; POLICIES]));
                            let add = |b: &mut Bins, p: f64, hit: bool| {
                                let bin = &mut b[((p * 10.) as usize).min(9)];
                                bin[0] += 1.;
                                bin[1] += p;
                                bin[2] += f64::from(u8::from(hit));
                            };
                            for t in 0..27 {
                                let hit = truth[t] > 0;
                                add(&mut entry.0, uniform[t], hit);
                                for (b, p) in entry.1.iter_mut().zip(policies) {
                                    add(b, p[t], hit);
                                }
                            }
                        }
                        rows.lock().unwrap().push((i, row.json));
                        if i % 500 == 0 {
                            eprintln!("job {i} at {:.0} s", start.elapsed().as_secs_f64());
                        }
                    }
                })
            })
            .collect();
        for w in workers {
            w.join().expect("worker panicked")?;
        }
        Ok(())
    })?;
    let mut rows = rows.into_inner().unwrap();
    rows.sort_by_key(|r| r.0);
    let mut file = std::io::BufWriter::new(fs::File::create(out)?);
    for (_, row) in &rows {
        writeln!(file, "{row}")?;
    }
    let bins = bins.into_inner().unwrap();
    let calibration: serde_json::Map<String, serde_json::Value> = bins
        .into_iter()
        .map(|(k, (u, p))| (k, serde_json::json!({"uniform": u, "policies": p})))
        .collect();
    fs::write(format!("{out}.calibration.json"), serde_json::to_vec(&calibration)?)?;
    eprintln!("{} rows in {:.1} s", rows.len(), start.elapsed().as_secs_f64());
    Ok(())
}
