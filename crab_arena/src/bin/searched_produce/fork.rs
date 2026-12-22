//! One side game, invisible to the played line and to the ordinary fitter.
//! A branch starts immediately after the shared search, before the move.
use super::*;
use crab_arena::siblings::{self, ActorPair, Finish};

#[derive(Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "lowercase")]
pub(super) enum Rate {
    Full,
    Half,
    Off,
}

impl Rate {
    pub(super) fn threshold(self, seed: u64) -> Option<u8> {
        if self == Self::Off || !siblings::is_train(seed) {
            return None;
        }
        let (threshold, half) = siblings::assignment(seed);
        (self == Self::Full || half).then_some(threshold)
    }
}

/// All state that can affect subsequent decisions. The empty-bag table is
/// still untouched at every admissible root (bag >= 2).
pub(super) struct Branch {
    pub game: Referee,
    pub rng: StdRng,
    pub tape: Tape,
    pub keeps: [Rack; 2],
    pub ply: u16,
    pub seat_turns: [usize; 2],
    pub last_mp: [Option<f64>; 2],
    pub rival: Rival,
}

#[derive(Clone, Copy)]
pub(super) struct Rival {
    pub action: Action,
    pub score: i32,
    pub mp: Option<f64>,
    pub ranks: Option<[usize; 2]>,
}

impl Rival {
    pub(super) fn searched(arms: &[Candidate], pick: usize) -> Option<Self> {
        let (rank, a) = arms
            .iter()
            .take(4)
            .enumerate()
            .find(|(_, a)| a.samples > 0 && a.action != arms[pick].action)?;
        Some(Self {
            action: a.action,
            score: a.score,
            mp: Some(a.mean),
            ranks: Some([pick, rank]),
        })
    }

    pub(super) fn late(k: &Kwg, l: &Klv, view: &View, played: Action) -> Option<Self> {
        let a = crab_core::player::shortlist(k, l, view, 2)
            .into_iter()
            .find(|c| c.action != played)?;
        Some(Self {
            action: a.action,
            score: a.score,
            mp: None,
            ranks: None,
        })
    }
}

pub(super) struct Line {
    pub records: Vec<Record>,
    pub turns: Vec<Turn>,
    pub leaves: u64,
    pub branch: Option<Branch>,
}

pub(super) struct Sidecar {
    pub(super) pair: ActorPair,
    pub(super) turns: Vec<Turn>,
}

/// Keep work already submitted by a failed fork out of the main game's totals.
pub(crate) struct Attempt {
    pub(super) result: Result<Sidecar>,
    pub(super) elapsed_us: u64,
    pub(super) net_evaluations: u64,
}

fn finish(turns: &[Turn]) -> Result<Finish> {
    let end = turns.last().context("missing end of branch")?;
    Ok(Finish {
        ply: end.ply,
        exact_spread: end.exact_spread,
        terminal_spread: end.terminal_spread,
        net_evaluations: turns.iter().map(|t| t.selection_evaluations).sum(),
        rollouts: turns.iter().map(|t| t.selection_rollouts).sum(),
        first_reply_seed: turns.first().and_then(|t| t.selection_world_seed),
    })
}

impl Sidecar {
    pub(super) fn new(main: &Line, rival: Line, root: Root, cfg: &Value) -> Result<Self> {
        let ply = usize::from(root.ply);
        let turn = main.turns.get(ply).context("missing played turn")?;
        let alt = rival.turns.first().context("missing forced turn")?;
        ensure!(
            alt.seed == turn.seed
                && alt.ply == turn.ply
                && alt.root_identity == turn.root_identity
                && alt.search_mode == Some("actor-rival")
                && alt.selection_evaluations == 0
                && rival.branch.is_none(),
            "rival not played at shared root"
        );
        let played = main
            .records
            .iter()
            .find(|r| r.root_ply == turn.ply)
            .context("missing played row")?;
        let forced = rival.records.first().context("missing sibling row")?;
        let finishes = [finish(&main.turns[ply + 1..])?, finish(&rival.turns[1..])?];
        if let [Some(a), Some(b)] = finishes.each_ref().map(|f| f.first_reply_seed) {
            ensure!(a == b, "reply draws differ");
        }
        let pair = ActorPair {
            schema: siblings::SCHEMA.into(),
            split: "train".into(),
            block: cfg["generation"]
                .as_u64()
                .context("generation")?
                .try_into()?,
            checkpoint: cfg["checkpoint"].as_str().context("actor digest")?.into(),
            source: turn.seed,
            seed: turn.seed,
            threshold: siblings::assignment(turn.seed).0,
            root_ply: turn.ply,
            root_seat: turn.seat,
            root_bag: turn.bag.try_into()?,
            root_identity: turn.root_identity.clone(),
            rack: root.rack,
            scoreless: root.scoreless,
            cap: if turn.bag >= 8 {
                CLASSES[turn_class(turn.seed, turn.ply, turn.bag)].1
            } else {
                0
            },
            selection_world_seed: turn.selection_world_seed,
            ranks: root.ranks,
            rows: [played.row.clone(), forced.row.clone()],
            finishes,
            worlds: 1,
            spreads: [[played.final_spread, forced.final_spread]],
        };
        pair.validate()?;
        Ok(Self {
            pair,
            turns: rival.turns,
        })
    }
}

impl Attempt {
    pub(crate) fn write(&self, dir: &Path, m: &mut Value) -> Result<()> {
        m["fork_wall_us"] = self.elapsed_us.into();
        m["fork_net_evaluations"] = self.net_evaluations.into();
        let side = match &self.result {
            Ok(side) => side,
            Err(error) => {
                m["fork_error"] = format!("{error:#}").into();
                return Ok(());
            }
        };
        let pair = dir.join(siblings::PAIR_FILE);
        let rival = dir.join(siblings::RIVAL_FILE);
        write_lines(&pair, std::slice::from_ref(&side.pair))?;
        write_lines(&rival, &side.turns)?;
        m["actor_pair_sha256"] = factual::digest(&pair)?.into();
        m["rival_turns_sha256"] = factual::digest(&rival)?.into();
        m["fork_leaf_search_rollouts"] = side.pair.finishes[1].rollouts.into();
        Ok(())
    }
}

pub(super) struct Root {
    ply: u16,
    rack: Rack,
    scoreless: u8,
    ranks: Option<[usize; 2]>,
}

impl Branch {
    pub(super) fn root(&self) -> Root {
        let obs = self.game.observation(seat(usize::from(self.ply % 2)));
        Root {
            ply: self.ply,
            rack: obs.own.rack,
            scoreless: obs.public.scoreless,
            ranks: self.rival.ranks,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Keep the real broker and move search. A deterministic CPU scorer reads
    /// the pre-refill anchor so this parity check never opens a CUDA context.
    #[derive(Default)]
    struct Cpu([Vec<f32>; 2]);
    impl greedy::Scorer<LeafCriticInput> for Cpu {
        fn submit(&mut self, slot: usize, rows: &[LeafCriticInput]) -> Result<(), String> {
            assert!(self.0[slot].is_empty());
            self.0[slot].extend(rows.iter().map(|row| {
                let (m, w) = row.v2_prior_location_width();
                (1. / (1. + (-m / w).exp())) as f32
            }));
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

    #[test]
    #[ignore = "requires CRAB_KWG and CRAB_KLV"]
    fn actor_fork_replays_both_seats_and_preserves_played_games() -> Result<()> {
        let read = |key| -> Result<_> { Ok(fs::read(std::env::var(key)?)?) };
        let k = Kwg::from_bytes(&read("CRAB_KWG")?).map_err(anyhow::Error::msg)?;
        k.word_map();
        let l = Klv::from_bytes(&read("CRAB_KLV")?).map_err(anyhow::Error::msg)?;
        let pool = rayon::ThreadPoolBuilder::new().num_threads(2).build()?;
        let (broker, mut clients) = Broker::new(1, 128).map_err(anyhow::Error::msg)?;
        let cfg = json!({"schema":SCHEMA,"target":"settled-outcome","generation":1,"actor_forks":Rate::Full,
            "graph":factual::GRAPH,"klv":gen0::KLV_SHA256,"checkpoint":"a".repeat(64)});
        let tmp = tempfile::tempdir()?;
        std::thread::scope(|scope| -> Result<()> {
            let h = scope.spawn(move || -> Result<u64> {
                let classes = CLASSES
                    .iter()
                    .map(|&(_, budget, candidates, k, deep)| -> Result<_> {
                        let reply = ReplySearch::new(k, "every")
                            .and_then(|r| r.with_later_k(Some(2)))
                            .map_err(anyhow::Error::msg)?
                            .with_two_ended(true);
                        Ok(Shape {
                            budget,
                            candidates,
                            reply,
                            deep,
                        })
                    })
                    .collect::<Result<_>>()?;
                let mut actor = Actor {
                    k: &k,
                    l: &l,
                    pool: &pool,
                    batch: 128,
                    s: Settings {
                        classes,
                        race: false,
                        inject: true,
                        explore_turns: 4,
                        explore_margin: 0.02,
                        protect_leader: true,
                        fork_rate: Rate::Full,
                    },
                };
                let mut slots = Slots::with_slots(clients.pop().unwrap(), 2, true)
                    .map_err(anyhow::Error::msg)?;
                let timing = cutoff::PipelineTiming::default();
                let mut work = 0;
                let mut seats = [false; 2];
                for seed in [201_219, 201_205, 201_356, 201_202, 201_211, 201_208] {
                    let mut run = |rate, stop: &dyn Fn() -> bool, config: &Value| {
                        actor.s.fork_rate = rate;
                        actor.game(seed, None, None, &mut slots, stop, &timing, config)
                    };
                    let calls = std::cell::Cell::new(0);
                    let count = || {
                        calls.set(calls.get() + 1);
                        false
                    };
                    let (plain, none) =
                        run(Rate::Off, &count, &cfg)?.context("interrupted main")?;
                    let (main, side) =
                        run(Rate::Full, &|| false, &cfg)?.context("interrupted main")?;
                    assert!(none.is_none());
                    assert_eq!(
                        serde_json::to_vec(&plain.records)?,
                        serde_json::to_vec(&main.records)?
                    );
                    assert_eq!(
                        serde_json::to_vec(&plain.turns)?,
                        serde_json::to_vec(&main.turns)?
                    );
                    assert_eq!(plain.leaves, main.leaves);
                    let m = publish(
                        tmp.path(),
                        &cfg,
                        seed,
                        &main.records,
                        &main.turns,
                        main.leaves,
                        &mut Default::default(),
                        side.as_ref(),
                    )?;
                    assert_eq!(m["actor_forks"], "full");
                    assert!(m.get("fork_error").is_none());
                    work += 2 * m["net_evaluations"].as_u64().unwrap();
                    let dir = tmp.path().join(format!("game-{seed}"));
                    let data = ActorPair::read(&dir)?;
                    assert_eq!(data.is_some(), siblings::is_train(seed));
                    let Some(mut p) = data else { continue };
                    seats[p.root_seat] = true;
                    assert_eq!(m["fork_net_evaluations"], p.finishes[1].net_evaluations);
                    work += p.finishes[1].net_evaluations;
                    if seed == 201_219 {
                        // A stop before the main game finishes still discards it.
                        assert!(run(Rate::Full, &|| true, &cfg)?.is_none());
                        let main_calls = calls.get();
                        // Fail once in the rival line and once during Sidecar::new.
                        for interrupt in [true, false] {
                            let mut config = cfg.clone();
                            if !interrupt {
                                config["generation"] = Value::Null;
                            }
                            calls.set(0);
                            let stop = || {
                                calls.set(calls.get() + 1);
                                interrupt && calls.get() > main_calls + 2
                            };
                            let (completed, attempt) = run(Rate::Full, &stop, &config)?
                                .context("lost completed main game")?;
                            let dest = tempfile::tempdir()?;
                            let failed = publish(
                                dest.path(),
                                &config,
                                seed,
                                &completed.records,
                                &completed.turns,
                                completed.leaves,
                                &mut Default::default(),
                                attempt.as_ref(),
                            )?;
                            assert_eq!(
                                failed["fork_error"],
                                if interrupt {
                                    "actor fork interrupted by stop file"
                                } else {
                                    "generation"
                                }
                            );
                            assert_eq!(failed["rows_sha256"], m["rows_sha256"]);
                            assert_eq!(failed["turns_sha256"], m["turns_sha256"]);
                            assert_eq!(failed["net_evaluations"], m["net_evaluations"]);
                            assert!(
                                ActorPair::read(&dest.path().join(format!("game-{seed}")))?
                                    .is_none()
                            );
                            work += failed["net_evaluations"].as_u64().unwrap()
                                + failed["fork_net_evaluations"].as_u64().unwrap();
                        }
                    }
                    let prefix = &main.turns[..usize::from(p.root_ply)];
                    assert!(
                        prefix
                            .iter()
                            .skip(1)
                            .all(|t| t.bag > usize::from(p.threshold))
                    );
                    let rival = side.context("missing actor fork")?.result?;
                    for (i, line) in [&main.turns[prefix.len()..], rival.turns.as_slice()]
                        .into_iter()
                        .enumerate()
                    {
                        let mut game = Referee::new(seed);
                        let table = v2::Table::new(1 << 15);
                        for t in prefix.iter().chain(line) {
                            let obs = game.observation(Seat::First);
                            assert_eq!((obs.public.turn, obs.bag_size), (t.seat, t.bag));
                            let view = View::of(&game.observation(seat(t.seat)));
                            assert_eq!(
                                t.root_identity,
                                siblings::root_identity(&view, t.seat, t.bag)
                            );
                            if t.bag == 0 && !obs.public.terminal {
                                if let Some(v) = proof(&k, &table, &game, &mut [0; 3])? {
                                    assert_eq!(oriented(v, p.root_seat), p.spreads[0][i]);
                                    assert_eq!(t.exact_spread, Some(oriented(v, t.seat)));
                                    break;
                                }
                            }
                            if let Some(a) = t.action {
                                // The actor reuses the table warmed by bag-one search
                                // and any incomplete empty-bag attempts.
                                if let Some(choice) = late_choice(&k, &l, &table, &view, t.bag) {
                                    assert_eq!(choice, (a.action()?, a.event.score));
                                }
                                play(&k, &mut game, a.action()?, a.event.score)?;
                            } else {
                                assert!(obs.public.terminal);
                                assert_eq!(
                                    oriented(
                                        obs.public.scores[0] - obs.public.scores[1],
                                        p.root_seat
                                    ),
                                    p.spreads[0][i]
                                );
                            }
                        }
                    }
                    println!(
                        "seed {seed} bag {} seat {} pair {:?} fork_work {}",
                        p.root_bag, p.root_seat, p.spreads, p.finishes[1].net_evaluations
                    );
                    p.rows[1].scores[0] += 1;
                    assert!(p.validate().is_err());
                    fs::write(dir.join(siblings::RIVAL_FILE), b"")?;
                    assert!(ActorPair::read(&dir).is_err());
                }
                assert_eq!(seats, [true, true]);
                Ok(work)
            });
            let receipt = broker
                .serve(&mut Cpu::default())
                .map_err(anyhow::Error::msg)?;
            let n = h.join().unwrap()?;
            assert_eq!(
                receipt
                    .batches_by_rows
                    .iter()
                    .enumerate()
                    .map(|(i, b)| i as u64 * b)
                    .sum::<u64>(),
                n
            );
            Ok(())
        })
    }
}
