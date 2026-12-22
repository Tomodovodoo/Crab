//! Price the full-field neural winner against the native winner on a bounded
//! common tape. Agreements need no second search.
use super::*;
use crate::cf_shard::Key;
use anyhow::Context;

#[derive(serde::Serialize)]
pub struct NomineeWork {
    pub outcome: &'static str,
    pub native: (Key, i32),
    pub challenger: Option<(Key, i32)>,
    pub guard_candidate_worlds: u64,
    pub guard_us: u64,
    pub root_rows: usize,
    pub root_us: u64,
    pub pair_us: u64,
    pub means: Option<[f64; 2]>,
}

impl Scorer {
    pub fn search_nominees(
        &mut self,
        lex: &Kwg,
        klv: &Klv,
        view: &View,
        seed: u64,
        until: Instant,
        workers: &rayon::ThreadPool,
    ) -> Result<(Choice, Work, NomineeWork)> {
        const ROUNDS: u64 = 64;
        ensure!(
            self.continuation == Continuation::WideCutoff
                && self.cutoff_plies == 4
                && !self.sampled_responder
                && self.admission.is_some(),
            "expected public D4 bundle with admission"
        );
        let bag =
            view.unseen.iter().map(|&x| usize::from(x)).sum::<usize>() - view.opponent_rack_size;
        ensure!(bag >= 8 && view.scoreless < 5);
        let start = Instant::now();
        let native = cutoff::search_deep(lex, klv, view, seed, until, ROUNDS, workers);
        let mut trace = NomineeWork {
            outcome: "incomplete-native",
            native: (Key::from(native.action), native.score),
            challenger: None,
            guard_candidate_worlds: native.candidates.iter().map(|c| c.samples).sum(),
            guard_us: start.elapsed().as_micros() as u64,
            root_rows: 0,
            root_us: 0,
            pair_us: 0,
            means: None,
        };
        let mut work = Work {
            native_guard_worlds: native.rounds,
            native_guard_fallback: true,
            ..Work::default()
        };
        if native.rounds != ROUNDS {
            return Ok((native, work, trace));
        }
        let Some((legal, equity, ranks)) = self.rank(lex, klv, view, workers, until, &mut work)?
        else {
            trace.outcome = "incomplete-admission";
            return Ok((native, work, trace));
        };
        let mut field = shortlist_by_equity(&legal, &equity, &equity, &ranks, 16);
        work.native_guard_additions =
            crate::root_field::include_native_finalists(&mut field, &native.candidates);
        trace.outcome = "incomplete-root-value";
        if Instant::now() >= until {
            return Ok((native, work, trace));
        }
        let start = Instant::now();
        let values = self.square_values(lex, view, &field)?;
        trace.root_us = start.elapsed().as_micros() as u64;
        trace.root_rows = values.len();
        ensure!(values.len() == field.len());
        if Instant::now() >= until {
            return Ok((native, work, trace));
        }
        // The full D1 field uses a stable sort, retaining its earlier entry on a tie.
        let mut best = 0;
        for (i, value) in values.iter().enumerate().skip(1) {
            if *value > values[best] {
                best = i;
            }
        }
        let challenger = &field[best];
        trace.challenger = Some((Key::from(challenger.action), challenger.score));
        if challenger.action == native.action {
            trace.outcome = "agreement";
            work.native_guard_fallback = false;
            return Ok((native, work, trace));
        }
        let incumbent = field
            .iter()
            .find(|c| c.action == native.action)
            .context("missing protected nominee")?;
        let start = Instant::now();
        let mut deep = self.cutoff_field(
            lex,
            klv,
            view,
            vec![incumbent.clone(), challenger.clone()],
            seed,
            until,
            ROUNDS,
            workers,
            &mut work,
        )?;
        trace.pair_us = start.elapsed().as_micros() as u64;
        if deep.rounds != ROUNDS {
            trace.outcome = "incomplete-pair";
            return Ok((native, work, trace));
        }
        ensure!(deep.candidates.len() == 2 && deep.candidates.iter().all(|c| c.samples == ROUNDS));
        let anchor = usize::from(deep.candidates[0].action != native.action);
        let means = [
            deep.candidates[anchor].mean,
            deep.candidates[1 - anchor].mean,
        ];
        trace.means = Some(means);
        let winner = if means[1] > means[0] {
            1 - anchor
        } else {
            anchor
        };
        deep.candidates.swap(0, winner);
        deep.action = deep.candidates[0].action;
        deep.score = deep.candidates[0].score;
        work.native_guard_fallback = false;
        trace.outcome = "confirmed";
        Ok((deep, work, trace))
    }
}
