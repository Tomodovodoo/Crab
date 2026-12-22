//! Timed near-root public counterplay, with optional carried rack inference.
use crab_core::{
    Observation,
    belief::{Settings, history::History},
    klv::Klv,
    movegen::{Action, Kwg},
    player::{
        View, cutoff,
        midgame::{ReplySearch, prefix},
    },
    referee::{Draw, Public},
};
use std::{sync::Mutex, time::Instant};

pub(super) struct Counterplay {
    history: Option<Mutex<History>>,
}

impl Counterplay {
    pub fn new(carried: bool) -> Self {
        Self {
            history: carried
                .then(|| Mutex::new(History::new(Settings::default(), 0x4c40555d19f104dd))),
        }
    }

    pub fn choose(
        &self,
        lex: &Kwg,
        klv: &Klv,
        obs: &Observation<'_, Public, Vec<Draw>>,
        seed: u64,
        rounds: u64,
        until: Instant,
        pool: &rayon::ThreadPool,
    ) -> (Action, i32, String) {
        let start = Instant::now();
        let budget = until.saturating_duration_since(start);
        let fixed = rounds != u64::MAX;
        let v = View::of(obs);
        let posterior = self.history.as_ref().and_then(|filter| {
            filter
                .lock()
                .unwrap()
                .posterior(
                    lex,
                    klv,
                    obs,
                    if fixed { until } else { start + budget / 8 },
                )
                .expect("recorded public history and own refills agree")
        });
        let belief = posterior.as_deref();
        let after_belief = Instant::now();
        let screen = cutoff::search_deep(
            lex,
            klv,
            &v,
            seed,
            if fixed { until } else { start + budget / 3 },
            rounds.saturating_mul(2),
            pool,
        );
        let after_screen = Instant::now();
        let selected = prefix::admit(
            lex,
            klv,
            &v,
            &screen.candidates,
            belief,
            seed,
            if fixed { until } else { start + budget / 2 },
            pool,
        );
        let field: Vec<_> = selected
            .iter()
            .map(|&i| screen.candidates[i].clone())
            .collect();
        if field.len() == 1 {
            return (
                field[0].action,
                field[0].score,
                "search=counterplay forced".into(),
            );
        }
        let after_admission = Instant::now();
        let cheap_until = if fixed {
            until
        } else {
            after_admission + until.saturating_duration_since(after_admission) / 4
        };
        let cheap = prefix::compare(
            lex,
            klv,
            &v,
            &field,
            belief,
            seed ^ 0xf8c2a1518c615961,
            rounds.saturating_mul(4),
            cheap_until,
            pool,
            ReplySearch::Narrow,
            ReplySearch::Static,
            None,
        );
        let after_cheap = Instant::now();
        let delta = prefix::compare(
            lex,
            klv,
            &v,
            &field,
            belief,
            seed ^ 0x8328149d735d60b3,
            rounds,
            until,
            pool,
            ReplySearch::Counterplay,
            ReplySearch::Static,
            Some(ReplySearch::Narrow),
        );
        if fixed {
            assert_eq!(
                (screen.rounds, cheap.worlds, delta.worlds),
                (rounds.saturating_mul(2), rounds.saturating_mul(4), rounds)
            );
        }
        let (winners, gaps, errors) = prefix::corrected(&cheap, &delta);
        let chosen = &field[winners[2]];
        let rows: Vec<_> = field
            .iter()
            .map(|c| super::crab::render_row(c.action, c.score, ""))
            .collect();
        let trace = serde_json::json!({
            "rows":rows,"d6_ranks":selected.iter().map(|i|i+1).collect::<Vec<_>>(),
            "d6_worlds":screen.rounds,"cheap_worlds":cheap.worlds,"correction_worlds":delta.worlds,
            "cheap_ranks":cheap.ranks,"ranks":winners,"gaps":gaps,"se":errors,
            "belief_racks":belief.map(|b|b.racks),"belief_ess":belief.map(|b|b.effective),
            "wall_us":[(after_belief-start).as_micros(),(after_screen-after_belief).as_micros(),
                       (after_admission-after_screen).as_micros(),(after_cheap-after_admission).as_micros(),
                       after_cheap.elapsed().as_micros()],
            "cheap_prefix_suffix_us":cheap.work.map(|t|t.as_micros()),
            "correction_prefix_suffix_us":delta.work.map(|t|t.as_micros()),
            "empty":[delta.unresolved,delta.empty],
        });
        (
            chosen.action,
            chosen.score,
            format!("search=counterplay {trace}"),
        )
    }
}
