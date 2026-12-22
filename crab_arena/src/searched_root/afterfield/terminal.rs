//! Play both simulated seats with the same public policy. The caller owns
//! hidden tiles, draw order, terminal settlement and bounded empty-bag proofs.
use super::*;
use crab_core::player::midgame::{self, ReplyMenu, ReplySearch};

struct Options {
    indices: Vec<usize>,
    observations: Vec<Observation>,
    priors: Vec<f32>,
}

impl Scorer {
    fn terminal_moves(
        &mut self,
        lex: &Kwg,
        klv: &Klv,
        menus: &[ReplyMenu<'_>],
        until: Instant,
        workers: &rayon::ThreadPool,
        work: &mut Work,
    ) -> Result<Option<Vec<usize>>> {
        let fields = workers.install(|| {
            menus
                .par_iter()
                .map(|menu| -> Result<Option<Options>> {
                    if Instant::now() >= until {
                        return Ok(None);
                    }
                    let v = menu.view;
                    let input = super::super::scorer::afterboard_input(v)?;
                    if input.bag < 8 || v.scoreless >= 5 {
                        let Some((a, _)) =
                            midgame::decision(lex, klv, v, menu.seed, until, ReplySearch::Narrow)
                        else {
                            return Ok(None);
                        };
                        let index =
                            menu.moves
                                .iter()
                                .position(|m| m.action == a)
                                .ok_or_else(|| {
                                    anyhow::anyhow!("depletion reply missing from legal menu")
                                })?;
                        return Ok(Some(Options {
                            indices: vec![index],
                            observations: vec![],
                            priors: vec![],
                        }));
                    }
                    let eq = root_equity(klv, &v.rack, &menu.moves);
                    let mut indices = (0..eq.len()).collect::<Vec<_>>();
                    let by_prior = |a: &usize, b: &usize| {
                        eq[*b]
                            .total_cmp(&eq[*a])
                            .then_with(|| menu.moves[*a].action.cmp(&menu.moves[*b].action))
                    };
                    if indices.len() > 8 {
                        indices.select_nth_unstable_by(8, by_prior);
                        indices.truncate(8);
                    }
                    indices.sort_unstable_by(by_prior);
                    let parent = Prepared::new(lex, &v.board);
                    let mut observations = Vec::with_capacity(indices.len());
                    let mut priors = Vec::with_capacity(indices.len());
                    for &i in &indices {
                        let m = &menu.moves[i];
                        observations.push(candidate_observation(
                            lex, &input, m.action, m.score, &parent,
                        )?);
                        priors.push(eq[i] / 5.);
                    }
                    Ok(Some(Options {
                        indices,
                        observations,
                        priors,
                    }))
                })
                .collect::<Result<Vec<_>>>()
        })?;
        let Some(mut fields) = fields.into_iter().collect::<Option<Vec<_>>>() else {
            return Ok(None);
        };
        let observations = fields
            .iter_mut()
            .flat_map(|f| std::mem::take(&mut f.observations))
            .collect::<Vec<_>>();
        let mut logits = Vec::with_capacity(observations.len());
        for part in observations.chunks(128) {
            if Instant::now() >= until {
                return Ok(None);
            }
            logits.extend(self.scores(part)?.chunks_exact(OUTPUT).map(|y| y[0]));
        }
        work.reply_rows += logits.len();
        let mut logits = logits.into_iter();
        let mut picks = Vec::with_capacity(fields.len());
        for f in fields {
            let mut best = (0, f32::NEG_INFINITY);
            for (j, prior) in f.priors.into_iter().enumerate() {
                let score = prior + logits.next().unwrap();
                if score > best.1 {
                    best = (j, score);
                }
            }
            picks.push(f.indices[best.0]);
            work.switches += usize::from(best.0 != 0);
        }
        ensure!(logits.next().is_none());
        Ok(Some(picks))
    }

    pub(super) fn terminal(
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
        let mut failure = None;
        let contest = midgame::refine_batched(
            lex,
            klv,
            v,
            &screen.candidates[..2],
            seed,
            rounds,
            until,
            workers,
            16,
            |menus, end| match self.terminal_moves(lex, klv, menus, end, workers, work) {
                Ok(picks) => picks,
                Err(err) => {
                    failure = Some(err);
                    None
                }
            },
        );
        if let Some(err) = failure {
            return Err(err);
        }
        work.corrected = contest.worlds;
        work.empty_entries = contest.empty;
        work.unresolved_entries = contest.unresolved;
        work.margin = contest.gaps[1];
        screen.candidates.swap(0, contest.rank);
        screen.action = screen.candidates[0].action;
        screen.score = screen.candidates[0].score;
        Ok(())
    }
}
