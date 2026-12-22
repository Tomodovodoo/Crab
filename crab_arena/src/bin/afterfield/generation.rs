use super::*;
use crab_arena::stream_siblings::prefix_tape::{self, FieldTape, PrefixCell, PrefixReceipt};
use crab_arena::stream_siblings::{rng, terminal_draws};
use crab_arena::{cf_shard::Key, searched_root::afterfield::Scorer};
use crab_core::{
    Seat,
    player::{Choice, View, cutoff, endgame, shortlist, training_endgame},
    referee::Referee,
    warm::{self, Game, Turn},
};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use sha2::{Digest, Sha256};
use std::{collections::HashMap, time::Duration};
#[path = "generation_catalog.rs"]
mod catalog;

#[derive(Deserialize, Serialize)]
#[serde(tag = "kind", rename_all = "lowercase", deny_unknown_fields)]
enum Mover {
    Static,
    D6,
    Neural {
        bundle: std::path::PathBuf,
        sha256: String,
    },
}
fn one() -> usize {
    1
}

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct Plan {
    generation: u32,
    #[serde(default = "one")]
    workers: usize,
    first_seed: u64,
    games: usize,
    batch_games: usize,
    #[serde(default)]
    record_prefix: bool,
    #[serde(default)]
    first_low_bag_field: bool,
    cheap_worlds: u16,
    half_worlds: usize,
    expensive_every_games: u32,
    #[serde(default)]
    sibling_ply_stride: Option<usize>,
    #[serde(default = "one")]
    late_sibling_stride: usize,
    endgame_nodes: u64,
    window_train_rows: usize,
    mover: Mover,
}

struct Actor<'a> {
    lex: &'a Kwg,
    klv: &'a Klv,
    workers: &'a rayon::ThreadPool,
    net: Option<Scorer>,
}

impl Actor<'_> {
    fn choose(
        &mut self,
        v: &View,
        seed: u64,
        worlds: u16,
        timing: &mut Timing,
    ) -> Result<(Choice, bool, u64)> {
        let until = Instant::now() + Duration::from_secs(600);
        if let Some(net) = &mut self.net {
            let (choice, work) = net.search(
                self.lex,
                self.klv,
                v,
                seed,
                until,
                worlds.into(),
                self.workers,
            )?;
            timing.native_guard_us += work.native_guard_us;
            let consulted = work.committed_neural > 0 && !work.native_guard_fallback;
            let completed = if net.root_value_only() {
                if consulted {
                    ensure!(
                        choice.rounds == 1
                            && work.committed_neural == choice.candidates.len() as u64
                            && choice.candidates.iter().all(|c| c.samples == 1),
                        "incomplete deterministic root evaluation"
                    );
                }
                work.native_guard_worlds
            } else {
                choice.rounds
            };
            let expected = if work.native_guard_fallback && !net.root_value_only() {
                worlds.min(64)
            } else {
                worlds
            };
            ensure!(
                completed == u64::from(expected) || choice.candidates.len() == 1 && completed > 0,
                "incomplete fixed-work neural generation move"
            );
            Ok((choice, consulted, completed))
        } else {
            let c = cutoff::search_deep(
                self.lex,
                self.klv,
                v,
                seed,
                until,
                worlds.into(),
                self.workers,
            );
            ensure!(
                c.rounds == u64::from(worlds) || c.candidates.len() == 1 && c.rounds > 0,
                "incomplete D6 move"
            );
            let completed = c.rounds;
            Ok((c, false, completed))
        }
    }
}

struct Siblings {
    ply: usize,
    actions: Vec<Candidate>,
    draws: Vec<u64>,
    spreads: Vec<Vec<i32>>,
    late_ranks: Option<Vec<Option<usize>>>,
    screened: Option<Action>,
    prefix: Option<Vec<Vec<PrefixCell>>>,
}
fn siblings(
    actor: &Actor<'_>,
    v: &View,
    c: &Choice,
    seed: u64,
    ply: usize,
    half: usize,
    late_menu: bool,
    record_prefix: bool,
) -> Result<Option<Siblings>> {
    let width = if late_menu { 32 } else { 16 };
    let static_field = shortlist(actor.lex, actor.klv, v, width);
    let mut field = Vec::<Candidate>::new();
    fn add(field: &mut Vec<Candidate>, candidate: &Candidate) {
        if field.len() < 4 && !field.iter().any(|m| m.action == candidate.action) {
            field.push(candidate.clone());
        }
    }
    add(
        &mut field,
        c.candidates
            .iter()
            .find(|m| m.action == c.action)
            .context("missing mover nominee")?,
    );
    if let Some(r) = c.candidates.iter().find(|m| m.action != c.action) {
        add(&mut field, r);
    }
    let mut screened = None;
    if late_menu {
        if let Some(exchange) = static_field
            .iter()
            .find(|m| matches!(m.action, Action::Exchange(_)))
        {
            add(&mut field, exchange);
        }
        // Rank alternative placements on common public deals, independent of both label tapes.
        let deals = Deals::new(actor.lex, v);
        let mut stream = rng(seed, b"late-admission-replies", ply);
        let worlds = (0..4)
            .map(|_| deals.sample(stream.next_u64()))
            .collect::<Vec<_>>();
        let mut best = None;
        for candidate in static_field
            .iter()
            .skip(4)
            .filter(|m| matches!(m.action, Action::Place(_)))
        {
            if field.iter().any(|m| m.action == candidate.action) {
                continue;
            }
            let value: f64 = worlds
                .iter()
                .map(|world| {
                    let child = deals.fork(world).play(candidate);
                    child.cutoff_with_reply(actor.klv, 2, child.static_reply(actor.klv))
                })
                .sum();
            if best.is_none_or(|(prior, _)| value > prior) {
                best = Some((value, candidate));
            }
        }
        if let Some((_, candidate)) = best {
            add(&mut field, candidate);
            screened = Some(candidate.action);
        }
    }
    add(&mut field, &static_field[0]);
    let mut other = static_field.clone();
    other.shuffle(&mut rng(seed, b"alternatives", ply));
    // Include one alternative outside the mover's four strongest finalists when available.
    if let Some(r) = other
        .iter()
        .find(|r| !c.candidates.iter().take(4).any(|n| n.action == r.action))
    {
        add(&mut field, r);
    }
    for r in &other {
        if field.len() >= 4 {
            break;
        }
        if !field.iter().any(|m| m.action == r.action) {
            field.push(r.clone());
        }
    }
    if field.len() < 2 {
        return Ok(None);
    }
    let draws = terminal_draws(seed, ply, half);
    ensure!(draws.iter().collect::<HashSet<_>>().len() == draws.len());
    // The terminal grader reuses repeated action indices within a deal. Pad
    // smaller fields with the nominee and retain only the real action columns.
    let indices = std::array::from_fn::<_, 4, _>(|i| if i < field.len() { i } else { 0 });
    let (spreads, prefix) = if record_prefix {
        let deals = Deals::new(actor.lex, v);
        let rows = actor.workers.install(|| {
            draws
                .par_iter()
                .enumerate()
                .map(|(ordinal, &draw)| {
                    let root = deals.fork(&deals.sample(draw));
                    let mut spreads = Vec::with_capacity(field.len());
                    let mut cells = Vec::with_capacity(field.len());
                    for candidate in &field {
                        let (settled, tape) = root
                            .play(candidate)
                            .settle_recorded(
                                actor.klv,
                                prefix_tape::INNER,
                                prefix_tape::NODES,
                                ordinal == 0,
                            )
                            .map_err(anyhow::Error::msg)?;
                        spreads.push(settled.spread);
                        cells.push(PrefixCell::try_from(tape)?);
                    }
                    Ok((spreads, cells))
                })
                .collect::<Result<Vec<_>>>()
        })?;
        let (spreads, cells) = rows.into_iter().unzip();
        (spreads, Some(cells))
    } else {
        let spans = grades::spreads(
            actor.lex,
            actor.klv,
            v,
            &field,
            indices,
            &draws,
            actor.workers,
        )?
        .into_iter()
        .map(|row| row[..field.len()].to_vec())
        .collect();
        (spans, None)
    };
    let late_ranks = late_menu.then(|| {
        field
            .iter()
            .map(|a| {
                static_field
                    .iter()
                    .position(|m| m.action == a.action)
                    .map(|i| i + 1)
            })
            .collect()
    });
    Ok(Some(Siblings {
        late_ranks,
        prefix,
        screened,
        ply,
        actions: field,
        draws,
        spreads,
    }))
}

#[derive(Serialize)]
struct Proof {
    ply: usize,
    nodes: u64,
    complete: bool,
    seat0_spread: Option<i32>,
    pv: Vec<(Key, i32)>,
}
fn rescore(lex: &Kwg, g: &Referee, v: &View, ply: usize, nodes: u64) -> Result<Proof> {
    let until = Instant::now() + Duration::from_secs(60);
    let result = endgame::solve_capped(lex, v, until, nodes);
    ensure!(
        Instant::now() < until,
        "wall cutoff; retry game rather than publishing wall-dependent targets"
    );
    let mut proof = Proof {
        ply,
        nodes: result.nodes,
        complete: result.solved,
        seat0_spread: None,
        pv: vec![],
    };
    if result.solved {
        let mut replay = g.clone();
        for (a, s) in result.pv {
            ensure!(
                replay
                    .play(a.try_into().map_err(anyhow::Error::msg)?, |w| lex
                        .contains_word(w))
                    .map_err(anyhow::Error::msg)?
                    == s
            );
            proof.pv.push((Key::from(a), s));
        }
        let public = replay.observation(Seat::First).public;
        let spread = public.scores[0] - public.scores[1];
        ensure!(
            public.terminal
                && spread
                    == if ply % 2 == 0 {
                        result.spread
                    } else {
                        -result.spread
                    },
            "endgame certificate mismatch"
        );
        proof.seat0_spread = Some(spread);
    }
    Ok(proof)
}

#[derive(Default, Serialize)]
struct Timing {
    /// Nonempty-bag decisions, from policy-seed derivation through move selection.
    /// Sibling settlements and proof collection are charged separately.
    decision_us: u64,
    native_guard_us: u64,
    cheap_turns: usize,
    cheap_seconds: f64,
    expensive_turns: usize,
    expensive_seconds: f64,
    empty_turns: usize,
    solved_turns: usize,
    adjudication_seconds: f64,
}
impl Timing {
    fn accumulate(&mut self, t: &Self) {
        self.decision_us += t.decision_us;
        self.native_guard_us += t.native_guard_us;
        self.cheap_turns += t.cheap_turns;
        self.cheap_seconds += t.cheap_seconds;
        self.expensive_turns += t.expensive_turns;
        self.expensive_seconds += t.expensive_seconds;
        self.empty_turns += t.empty_turns;
        self.solved_turns += t.solved_turns;
        self.adjudication_seconds += t.adjudication_seconds;
    }
}
struct Played {
    game: Game,
    fields: HashMap<usize, Siblings>,
    proofs: Vec<Proof>,
    neural_plies: Vec<usize>,
}
fn play(actor: &mut Actor<'_>, plan: &Plan, seed: u64, t: &mut Timing) -> Result<Played> {
    let mut game = Referee::new(seed);
    let mut turns = Vec::new();
    let mut proofs = Vec::new();
    let mut neural_plies = Vec::new();
    let mut fields = HashMap::new();
    let mut late_turns = 0;
    let sampled = !matches!(plan.mover, Mover::Static)
        && rng(seed, b"expensive-game", 0).next_u32() % plan.expensive_every_games == 0;
    let target = 4 + (rng(seed, b"target-ply", 0).next_u32() % 13) as usize;
    loop {
        let public = game.observation(Seat::First).public;
        let ply = turns.len();
        if public.terminal {
            let split = match seed % 10 {
                8 => 1,
                9 => 2,
                _ => 0,
            };
            return Ok(Played {
                game: Game {
                    seed,
                    leg: 0,
                    split,
                    final_scores: [public.scores[0].try_into()?, public.scores[1].try_into()?],
                    turns,
                },
                fields,
                proofs,
                neural_plies,
            });
        }
        let seat = if public.turn == 0 {
            Seat::First
        } else {
            Seat::Second
        };
        let obs = game.observation(seat);
        let view = View::of(&obs);
        let bag = obs.bag_size;
        let expensive = sampled
            && match plan.sibling_ply_stride {
                Some(_) if (8..=14).contains(&bag) && view.scoreless < 5 => {
                    let selected = late_turns % plan.late_sibling_stride == 0;
                    late_turns += 1;
                    selected
                }
                Some(stride) => {
                    let phase =
                        rng(seed, b"sibling-ply-phase", ply / stride).next_u32() as usize % stride;
                    bag >= 15 && view.scoreless < 5 && ply % stride == phase
                }
                None => ply == target && bag >= 15 && view.scoreless < 4,
            };
        let budget = if bag == 0 || matches!(plan.mover, Mover::Static) {
            0
        } else if expensive {
            128
        } else {
            plan.cheap_worlds
        };
        let start = Instant::now();
        let (a, score, exact, completed_worlds) = if bag == 0 {
            // Independent rescore of the observed empty state. Only a replayed terminal
            // PV yields an override. Keep the original trajectory for factual supervision.
            let p = rescore(actor.lex, &game, &view, ply, plan.endgame_nodes)?;
            t.empty_turns += 1;
            t.solved_turns += usize::from(p.complete);
            proofs.push(p);
            let d = training_endgame::choose(actor.lex, actor.klv, &view, 256)?;
            t.adjudication_seconds += start.elapsed().as_secs_f64();
            (d.action, d.score, d.exact, 0)
        } else {
            let (_, s) = crab_core::sampling::public_fixed_v2(&obs);
            let (c, consulted, completed) = if matches!(plan.mover, Mover::Static) {
                (
                    crab_core::player::static_choice(actor.lex, actor.klv, &view),
                    false,
                    0,
                )
            } else {
                actor.choose(&view, s, budget, t)?
            };
            t.decision_us += start.elapsed().as_micros() as u64;
            if consulted {
                neural_plies.push(ply);
            }
            if expensive {
                let collect =
                    !plan.first_low_bag_field || (fields.is_empty() && (8..=14).contains(&bag));
                if collect && completed == u64::from(budget) {
                    if let Some(field) = siblings(
                        actor,
                        &view,
                        &c,
                        seed,
                        ply,
                        plan.half_worlds,
                        plan.sibling_ply_stride.is_some() && bag <= 14,
                        plan.record_prefix,
                    )? && (!plan.first_low_bag_field || field.actions.len() == 4)
                    {
                        fields.insert(ply, field);
                    }
                }
                t.expensive_turns += 1;
                t.expensive_seconds += start.elapsed().as_secs_f64();
            } else {
                t.cheap_turns += 1;
                t.cheap_seconds += start.elapsed().as_secs_f64();
            }
            (c.action, c.score, false, completed.try_into()?)
        };
        turns.push(Turn {
            rack: view.rack,
            bag: bag.try_into()?,
            scores: [view.scores[0].try_into()?, view.scores[1].try_into()?],
            scoreless: view.scoreless,
            action: a,
            score: score.try_into()?,
            policy: if matches!(plan.mover, Mover::Static) {
                warm::KLV
            } else if actor.net.is_none() {
                warm::CRAB_V0_SEARCH
            } else {
                warm::CHECKPOINT_A
            },
            budget_worlds: completed_worlds,
            policy_eligible: fields.contains_key(&ply),
            endgame_exact: exact,
        });
        ensure!(
            game.play(a.try_into().map_err(anyhow::Error::msg)?, |w| actor
                .lex
                .contains_word(w))
                .map_err(anyhow::Error::msg)?
                == score
        );
    }
}

fn write_field(
    actor: &Actor<'_>,
    r: &factual::Record,
    f: &Siblings,
    packed: &mut Vec<u8>,
    meta: &mut Vec<u8>,
) -> Result<()> {
    ensure!(r.eligible && usize::from(r.ply) == f.ply && f.actions[0].action == r.played);
    let start = packed.len();
    let mut halves = vec![[0i32; 2]; f.actions.len()];
    for (n, world) in f.spreads.iter().enumerate() {
        for (a, &spread) in world.iter().enumerate() {
            halves[a][n % 2] += spread.signum() + 1;
        }
    }
    let mut actions = vec![];
    for (i, c) in f.actions.iter().enumerate() {
        let (obs, anchor, margin) = settled::observation(
            actor.lex,
            actor.klv,
            &r.input,
            c.action,
            c.score.try_into()?,
        )?;
        obs.pack(packed);
        packed.extend(anchor.to_le_bytes());
        packed.extend((margin as f32).to_le_bytes());
        let beats: Vec<_> = (0..f.actions.len())
            .filter(|&j| halves[i][0] > halves[j][0] && halves[i][1] > halves[j][1])
            .collect();
        let mut meta = json!({"key":Key::from(c.action),"score":c.score,"twice_half_points":halves[i],"confirmed_beats":beats});
        if let Some(ranks) = &f.late_ranks {
            meta["static_top32_rank"] = json!(ranks[i]);
            meta["reply_screened"] = json!(f.screened == Some(c.action));
        }
        actions.push(meta);
    }
    writeln!(
        meta,
        "{}",
        json!({"schema":"square-stream-siblings-v1","seed":r.seed,"ply":r.ply,"identity":r.input.identity(),"policy_eligible":true,
        "bag":r.input.bag,"scoreless":r.input.scoreless,"scores":r.input.scores,"rack":r.input.rack,"board":r.input.board.as_slice(),
        "unseen":r.input.unseen,"opponent_count":r.input.opponent_count,
        "obs_offset":start,"obs_stride":Observation::PACKED+8,"actions":actions,"draws":f.draws,"spreads":f.spreads})
    )?;
    Ok(())
}

/// Keep each game's internal order while separating repeated physical games.
fn interleave(rows: Vec<&warm::ObserverRow>) -> Vec<&warm::ObserverRow> {
    use std::collections::{BTreeMap, VecDeque};
    let mut order = Vec::with_capacity(rows.len());
    let mut by_game = BTreeMap::<u64, VecDeque<_>>::new();
    for row in rows {
        by_game.entry(row.seed).or_default().push_back(row);
    }
    let mut previous = None;
    while let Some((&seed, queue)) = by_game
        .iter_mut()
        .max_by_key(|(seed, queue)| (Some(**seed) != previous, queue.len()))
    {
        order.push(queue.pop_front().unwrap());
        if queue.is_empty() {
            by_game.remove(&seed);
        }
        previous = Some(seed);
    }
    order
}

fn field_coverage(rows: &[&warm::ObserverRow]) -> Value {
    let mut report = serde_json::Map::new();
    for (name, lo, hi) in [
        ("all", 8, u8::MAX),
        ("8_14", 8, 14),
        ("15_30", 15, 30),
        ("31_plus", 31, u8::MAX),
    ] {
        let mut seeds = HashSet::new();
        let mut roots = 0;
        for row in rows.iter().filter(|r| (lo..=hi).contains(&r.bag)) {
            seeds.insert(row.seed);
            roots += 1;
        }
        report.insert(name.into(), json!({"roots":roots, "games":seeds.len()}));
    }
    Value::Object(report)
}

fn batch(
    actor: &mut Actor<'_>,
    plan: &Plan,
    first: u64,
    n: usize,
    dir: &Path,
    config: &str,
    seen: &mut HashSet<[u8; 32]>,
) -> Result<Value> {
    let start = Instant::now();
    let mut timing = Timing::default();
    let mut games = HashMap::new();
    let mut warm = BufWriter::new(fs::File::create(dir.join("games.crabwarm"))?);
    warm.write_all(warm::MIXED_MAGIC)?;
    let seeds = first..first + n as u64;
    if actor.net.is_none() && plan.workers > 1 {
        let (lex, klv, pool) = (actor.lex, actor.klv, actor.workers);
        let played = pool.install(|| {
            (0..n)
                .into_par_iter()
                .map(|i| {
                    let mut cpu = Actor {
                        lex,
                        klv,
                        workers: pool,
                        net: None,
                    };
                    let mut t = Timing::default();
                    Ok((play(&mut cpu, plan, first + i as u64, &mut t)?, t))
                })
                .collect::<Result<Vec<_>>>()
        })?;
        for (g, t) in played {
            timing.accumulate(&t);
            g.game.write_mixed(&mut warm)?;
            games.insert(g.game.seed, g);
        }
    } else {
        for seed in seeds {
            let g = play(actor, plan, seed, &mut timing)?;
            g.game.write_mixed(&mut warm)?;
            games.insert(seed, g);
        }
    }
    warm.flush()?;
    drop(warm);
    let game_hash = factual::digest(&dir.join("games.crabwarm"))?;
    let rows = warm::read_observers(&dir.join("games.crabwarm"))?;
    let mut proofs = BufWriter::new(fs::File::create(dir.join("proofs.jsonl"))?);
    let mut corrections = BufWriter::new(fs::File::create(dir.join("targets.jsonl"))?);
    let mut ids = BufWriter::new(fs::File::create(dir.join("ids.bin"))?);
    for seed in first..first + n as u64 {
        let g = &games[&seed];
        writeln!(
            proofs,
            "{}",
            json!({"seed":seed,"final_scores":g.game.final_scores,"attempts":g.proofs,"net_consulted_plies":g.neural_plies})
        )?;
    }
    proofs.flush()?;
    let mut total = 0;
    let mut covered = 0;
    let mut proved = 0;
    let mut changed = 0;
    let mut duplicates = 0;
    let mut groups = 0;
    let mut pairs = 0;
    let mut manifests = vec![];
    for (split, index) in [("dev", 1), ("test", 2), ("train", 0)] {
        let path = dir.join(split);
        let mut writer = settled::Shards::new(&path)?;
        let mut packed = Vec::new();
        let mut fields = Vec::new();
        let mut count = 0;
        let mut eligible = Vec::new();
        let mut split_rows = rows
            .iter()
            .filter(|r| r.to_move && r.split == index)
            .collect();
        if plan.sibling_ply_stride.is_some() {
            split_rows = interleave(split_rows);
        }
        for row in split_rows {
            let r = factual::decode(&factual::encode(row, 0)?)?;
            let id = r.input.identity();
            let ply = usize::from(r.ply);
            let game = &games[&r.seed];
            // An afterboard fixes this action. A proof at the same ply may recommend a
            // different action and cannot label it. Use the next proved state on the tape.
            let proof = game.proofs.iter().find(|p| p.ply > ply && p.complete);
            let tail = proof
                .and_then(|p| p.seat0_spread)
                .map(|v| if r.seat == 0 { v } else { -v });
            let terminal = ply + 1 == game.game.turns.len();
            let exact = if terminal {
                Some(i32::from(r.spread))
            } else {
                tail
            };
            let supported = r.input.bag >= 8 && r.input.scoreless < 5;
            let accepted = supported && seen.insert(id);
            if supported && !accepted {
                duplicates += 1;
            }
            writeln!(
                corrections,
                "{}",
                json!({"seed":r.seed,"ply":ply,"identity":id,"split":split,"policy_eligible":r.eligible,"packed":accepted,
                "factual_spread":r.spread,"conditional_exact_spread":exact,"proof_ply":proof.map(|p|p.ply),"terminal":terminal})
            )?;
            if !accepted {
                continue;
            }
            ids.write_all(&id)?;
            if r.eligible {
                eligible.push(row);
            }
            covered += usize::from(exact.is_some());
            proved += usize::from(tail.is_some());
            changed += usize::from(tail.is_some_and(|v| v != i32::from(r.spread)));
            count += 1;
            writer.push(r, [0; settled::TRAIL], id, actor.lex, actor.klv)?;
        }
        if plan.sibling_ply_stride.is_some() {
            eligible = interleave(eligible);
        }
        let mut tape_writer = if plan.record_prefix {
            Some(BufWriter::new(fs::File::create(
                path.join(prefix_tape::FILE),
            )?))
        } else {
            None
        };
        for row in &eligible {
            let r = factual::decode(&factual::encode(row, 0)?)?;
            let field = games
                .get_mut(&r.seed)
                .context("missing played game")?
                .fields
                .get_mut(&usize::from(r.ply))
                .context("missing eligible tape")?;
            write_field(actor, &r, field, &mut packed, &mut fields)?;
            if let Some(out) = &mut tape_writer {
                let tape = FieldTape {
                    identity: r.input.identity(),
                    draws: field.draws.clone(),
                    actions: field
                        .actions
                        .iter()
                        .map(|c| (Key::from(c.action), c.score))
                        .collect(),
                    worlds: field.prefix.take().context("missing searched prefix")?,
                };
                bincode::serialize_into(out, &tape)?;
            }
            pairs += field.spreads.len() * field.actions.len();
        }
        let local_groups = eligible.len();
        writer.finish(
            actor.lex,
            actor.klv,
            split,
            config,
            &game_hash,
            if matches!(plan.mover, Mover::Static) {
                [0, count, 0]
            } else {
                [0, 0, count]
            },
        )?;
        fs::write(path.join("siblings.jsonl"), fields)?;
        fs::write(path.join("siblings.bin"), packed)?;
        let mut part = json!({"split":split,"rows":count,"groups":local_groups,"sibling_coverage":field_coverage(&eligible),
            "interleaved":plan.sibling_ply_stride.is_some(),
            "manifest_sha256":factual::digest(&path.join("manifest.json"))?,
            "sibling_meta":factual::digest(&path.join("siblings.jsonl"))?,"sibling_obs":factual::digest(&path.join("siblings.bin"))?});
        if let Some(mut out) = tape_writer {
            out.flush()?;
            part["prefix_tape"] = serde_json::to_value(PrefixReceipt::new(factual::digest(
                &path.join(prefix_tape::FILE),
            )?))?;
        }
        manifests.push(part);
        groups += local_groups;
        total += count;
    }
    corrections.flush()?;
    ids.flush()?;
    Ok(
        json!({"config":config,"first_seed":first,"games":n,"workers":plan.workers,"generation":plan.generation,"source":match plan.mover{Mover::Static=>"static",Mover::D6=>"d6",Mover::Neural{..}=>"neural"},
        "parts":manifests,"game_sha256":game_hash,"proof_node_limit":plan.endgame_nodes,"proof_sha256":factual::digest(&dir.join("proofs.jsonl"))?,
        "target_sha256":factual::digest(&dir.join("targets.jsonl"))?,"ids_sha256":factual::digest(&dir.join("ids.bin"))?,"rows":total,
        "conditional_exact_rows":covered,"proved_rows":proved,"proved_fraction":(total > 0).then(|| proved as f64 / total as f64),
        "changed_outcome_rows":changed,"duplicate_rows_skipped":duplicates,"groups":groups,
        "sibling_action_settlements":pairs,"timing":timing,"elapsed_seconds":start.elapsed().as_secs_f64()}),
    )
}

pub(super) fn run(kwg: &Path, leaves: &Path, config: &Path, out: &Path) -> Result<()> {
    let bytes = fs::read(config)?;
    let plan: Plan = serde_json::from_slice(&bytes)?;
    ensure!(
        (1..=128).contains(&plan.workers)
            && plan.expensive_every_games > 0
            && plan.sibling_ply_stride != Some(0)
            && plan.late_sibling_stride > 0
            && (plan.sibling_ply_stride.is_some() || plan.late_sibling_stride == 1)
            && (!plan.first_low_bag_field
                || (matches!(plan.mover, Mover::D6)
                    && plan.sibling_ply_stride == Some(2)
                    && plan.late_sibling_stride == 2
                    && plan.expensive_every_games == 1
                    && plan.cheap_worlds == 16
                    && plan.half_worlds == 16
                    && plan.record_prefix))
            && plan.generation > 0
            && plan.games > 0
            && plan.batch_games > 0
            && plan.batch_games <= 128
            && plan.cheap_worlds > 0
            && plan.cheap_worlds < 128
            && (2..=128).contains(&plan.half_worlds)
            && plan.endgame_nodes > 0
            && plan.window_train_rows > 0
    );
    let end = plan
        .first_seed
        .checked_add(plan.games.try_into()?)
        .context("seed overflow")?;
    ensure!(
        factual::digest(kwg)? == factual::GRAPH
            && factual::digest(leaves)?
                == "8ff8db0d2eacf3482041e6dd51957bdc0ccc777184f91ea29d868c253c45fa03"
    );
    let cfg = format!(
        "{:x}",
        Sha256::digest(
            [
                bytes.as_slice(),
                factual::digest(&std::env::current_exe()?)?.as_bytes()
            ]
            .concat()
        )
    );
    let lex = Kwg::from_bytes(&fs::read(kwg)?).map_err(anyhow::Error::msg)?;
    let klv = Klv::from_bytes(&fs::read(leaves)?).map_err(anyhow::Error::msg)?;
    lex.word_map();
    let net = match &plan.mover {
        Mover::Static | Mover::D6 => None,
        Mover::Neural { bundle, sha256 } => {
            ensure!(
                &factual::digest(bundle)? == sha256
                    && bundle.extension().is_some_and(|e| e == "json")
            );
            Some(Scorer::load_generation_cutoff(bundle)?)
        }
    };
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(plan.workers)
        .build()?;
    let mut actor = Actor {
        lex: &lex,
        klv: &klv,
        workers: &pool,
        net,
    };
    fs::create_dir_all(out)?;
    let _lock = catalog::lock(out)?;
    let mut catalog = catalog::Catalog::load(out)?;
    let mut seen = catalog.ids(out)?;
    for first in (plan.first_seed..end).step_by(plan.batch_games) {
        if out.join("PAUSE").exists() {
            break;
        }
        let n = plan.batch_games.min((end - first) as usize);
        let name = format!("g{}-{first}-{n}", plan.generation);
        let dest = out.join(&name);
        if catalog.has(&name, &cfg)? {
            continue;
        }
        catalog.check_seeds(first, n)?;
        let info = if dest.exists() {
            let info: Value = serde_json::from_slice(&fs::read(dest.join("receipt.json"))?)?;
            ensure!(info["config"] == cfg && info["first_seed"] == first && info["games"] == n);
            catalog::read_ids(&dest, &info, &mut seen)?;
            info
        } else {
            let tmp = tempfile::tempdir_in(out)?;
            fs::write(tmp.path().join("plan.json"), &bytes)?;
            let info = batch(&mut actor, &plan, first, n, tmp.path(), &cfg, &mut seen)?;
            fs::write(
                tmp.path().join("receipt.json"),
                serde_json::to_vec_pretty(&info)?,
            )?;
            fs::rename(tmp.path(), &dest)?;
            info
        };
        catalog.publish(out, &name, &info, plan.window_train_rows)?;
        println!("{}", info);
    }
    Ok(())
}
