use super::*;
use crab_inference::lane::{Frozen, RootAfterboard};
#[derive(Debug, Default, Clone, Copy, serde::Deserialize, PartialEq, Eq)]
#[serde(rename_all = "kebab-case")]
pub(crate) enum Placement {
    #[default]
    Cutoff,
    RootPrior,
    SampledResidual,
    Native,
}

pub(super) fn choose(
    client: Option<&gpu::Client>,
    model: &Frozen,
    placement: Placement,
    workers: &rayon::ThreadPool,
    lex: &Kwg,
    klv: &Klv,
    view: &View,
    bag: usize,
    seed: u64,
    deadline: Instant,
    max_rounds: u64,
) -> (Choice, String) {
    let started = Instant::now();
    let moves = crab_core::movegen::generate(lex, &view.board, &[view.rack], bag);
    let generated = Instant::now();
    let (candidates, complete, legal) = if let Some(client) = client {
        let private = net2::private_features(
            &view.rack,
            &view.unseen,
            bag,
            view.opponent_rack_size,
            view.scores,
            view.scoreless,
            true,
        );
        let decision = policy::score_observed(
            client,
            Arc::new(gpu::Afterboard {
                board: view.board,
                moves,
            }),
            &view.rack,
            private,
        );
        (
            shortlist(
                klv,
                &view.rack,
                &decision.legal.moves,
                &decision.logits,
                &decision.logits,
                16,
            ),
            true,
            decision.legal.moves.len(),
        )
    } else {
        let mut mp = vec![f32::NEG_INFINITY; moves.len()];
        let mut complete = true;
        for (k, wave) in moves.chunks(64).enumerate() {
            if Instant::now() >= deadline {
                complete = false;
                break;
            }
            let mut obs = Vec::new();
            let mut slots = Vec::new();
            for (j, m) in wave.iter().enumerate() {
                if view.scoreless >= 5 && m.score == 0 {
                    continue;
                }
                obs.push(
                    RootAfterboard::encode(lex, klv, view, m)
                        .expect("valid root")
                        .0,
                );
                slots.push(64 * k + j);
            }
            if !obs.is_empty() {
                let mut out = Vec::with_capacity(obs.len());
                model.mp(&obs, &mut out).expect("root CUDA prediction");
                for (i, p) in slots.into_iter().zip(out) {
                    mp[i] = p;
                }
            }
        }
        if !complete {
            mp.fill(0.);
        }
        (
            shortlist(klv, &view.rack, &moves, &mp, &mp, 16),
            complete,
            moves.len(),
        )
    };
    let root = Instant::now();
    let (choice, rows) = cutoff_choice(
        model, placement, workers, lex, klv, view, candidates, seed, deadline, max_rounds,
    );
    let trace = format!(
        "integrated-d3 placement={placement:?} rounds={} legal={} shortlist={} cutoff_rows={} prior_rows={} root_complete={complete} generation_us={} generate_plus_root_us={} inclusive_us={}",
        choice.rounds,
        legal,
        choice.candidates.len(),
        if matches!(placement, Placement::Cutoff | Placement::SampledResidual) {
            rows
        } else {
            0
        },
        if placement == Placement::RootPrior {
            rows
        } else {
            0
        },
        (generated - started).as_micros(),
        (root - started).as_micros(),
        started.elapsed().as_micros()
    );
    (choice, trace)
}

pub(crate) fn cutoff_choice(
    model: &Frozen,
    placement: Placement,
    workers: &rayon::ThreadPool,
    lex: &Kwg,
    klv: &Klv,
    view: &View,
    candidates: Vec<crab_core::player::Candidate>,
    seed: u64,
    deadline: Instant,
    max_rounds: u64,
) -> (Choice, usize) {
    use crab_core::player::cutoff::{Evaluation, search_d3_encoded};
    if matches!(placement, Placement::Native | Placement::RootPrior) {
        let mut root_mp = vec![None; candidates.len()];
        let mut count = 0;
        if placement == Placement::RootPrior {
            let mut obs = Vec::new();
            let mut slots = Vec::new();
            for (i, c) in candidates.iter().enumerate() {
                if view.scoreless >= 5 && c.score == 0 {
                    continue;
                }
                if Instant::now() >= deadline {
                    break;
                }
                let consumed = c.action.consumed();
                let m = crab_core::movegen::PackedMove {
                    action: c.action,
                    score: c.score,
                    consumed,
                    worlds: 1,
                };
                obs.push(
                    RootAfterboard::encode(lex, klv, view, &m)
                        .expect("eligible public afterboard")
                        .0,
                );
                slots.push(i);
            }
            let mut mp = Vec::with_capacity(obs.len());
            for batch in obs.chunks(model.limit()) {
                if Instant::now() >= deadline {
                    break;
                }
                model.mp(batch, &mut mp).expect("root-prior prediction");
            }
            count = mp.len();
            if count == obs.len() && Instant::now() < deadline {
                for (i, p) in slots.into_iter().zip(mp) {
                    root_mp[i] = Some(p);
                }
            }
        }
        let choice = search_d3_encoded(
            lex,
            klv,
            view,
            candidates,
            seed,
            deadline,
            max_rounds,
            workers,
            64,
            Evaluation::Native { root_mp: &root_mp },
            |_, _| (),
            |_, _, _| unreachable!("native cutoffs"),
        );
        return (choice, count);
    }
    let mut rows = 0;
    let choice = crab_core::player::cutoff::search_d3_encoded(
        lex,
        klv,
        view,
        candidates,
        seed,
        deadline,
        max_rounds,
        workers,
        model.limit().min(64),
        if placement == Placement::SampledResidual {
            Evaluation::SampledResidual
        } else {
            Evaluation::Learned
        },
        |leaf, prepared| {
            crab_inference::lane::SampledLeaf::from_prepared(&leaf, prepared)
                .expect("valid D3 leaf")
                .0
        },
        |batch, until, out| {
            if Instant::now() >= until {
                return false;
            }
            model.mp(batch, out).expect("cutoff CUDA prediction");
            rows += out.len();
            true
        },
    );
    (choice, rows)
}

impl Crab {
    /// Compare the standard adaptive search and its top-eight learned first
    /// reply using the exact same public shortlist as the D3 placements.
    pub(crate) fn searched_placement(
        &self,
        lex: &Kwg,
        view: &View,
        bag: usize,
        seed: u64,
        deadline: Instant,
        use_reply: bool,
    ) -> Result<Choice> {
        let private = net2::private_features(
            &view.rack,
            &view.unseen,
            bag,
            view.opponent_rack_size,
            view.scores,
            view.scoreless,
            true,
        );
        let decision = self.rank(lex, &view.board, &view.rack, bag, &private);
        let cfg = Config {
            threads: 1,
            ..Config::default()
        };
        let candidates = shortlist(
            &self.klv,
            &view.rack,
            &decision.legal.moves,
            &decision.logits,
            &decision.logits,
            16,
        );
        if use_reply {
            let (client, _) = self
                .reply
                .as_ref()
                .ok_or_else(|| anyhow!("missing learned reply"))?;
            let stages = std::sync::Mutex::new([Duration::ZERO; 3]);
            let (klv, top8, measure) = (&self.klv, self.top8, self.replay_worlds.is_some());
            let reply = |views: &[View], bag, until| {
                Self::first_replies(klv, top8, measure, client, lex, views, bag, until, &stages)
            };
            Ok(crab_core::player::search_expected_match_with_reply(
                lex, &self.klv, view, &cfg, deadline, seed, candidates, &reply,
            ))
        } else {
            Ok(crab_core::player::search_expected_match(
                lex, &self.klv, view, &cfg, deadline, seed, candidates,
            ))
        }
    }
    pub(crate) fn placement_choice(
        &self,
        placement: Placement,
        lex: &Kwg,
        view: &View,
        bag: usize,
        seed: u64,
        until: Instant,
    ) -> Result<(Choice, String)> {
        let (model, _, workers) = self
            .integrated
            .as_ref()
            .ok_or_else(|| anyhow!("missing integrated critic"))?;
        let (client, _) = self
            .gpu
            .as_ref()
            .ok_or_else(|| anyhow!("placement study requires Q50K union"))?;
        Ok(choose(
            Some(client),
            model,
            placement,
            workers,
            lex,
            &self.klv,
            view,
            bag,
            seed,
            until,
            u64::MAX,
        ))
    }
}
