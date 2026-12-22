//! Two-ply public-information search. Each hidden rack has its own reply
//! menu. Compare root moves only after averaging over common physical deals.
use super::*;

pub struct Backup {
    pub field: Vec<Candidate>,
    /// D6, policy-selected terminal leaf, maximizing terminal leaf, teacher leaf.
    pub values: Vec<[f64; 4]>,
    pub root_rows: usize,
    pub leaf_rows: usize,
    pub batches: usize,
}

impl Scorer {
    pub fn public_backup(
        &mut self,
        lex: &Kwg,
        klv: &Klv,
        view: &View,
        seeds: &[u64],
        reply_width: usize,
        workers: &rayon::ThreadPool,
        canonical: bool,
    ) -> Result<Backup> {
        let input = public_input(view)?;
        // All leaf menus must be inside the checkpoint's training support,
        // including after a seven-tile root play or a scoreless action.
        ensure!(input.bag >= 15 && view.scoreless < 4);
        ensure!(!seeds.is_empty() && reply_width > 0);
        let moves = generate(lex, &view.board, &[view.rack], usize::from(input.bag));
        let equity = root_equity(klv, &view.rack, &moves);
        let parent = Prepared::new(lex, &view.board);
        let mut ranks = Vec::with_capacity(moves.len());
        for (chunk, priors) in moves.chunks(128).zip(equity.chunks(128)) {
            let mut obs = workers.install(|| {
                chunk
                    .par_iter()
                    .map(|m| candidate_observation(lex, &input, m.action, m.score, &parent))
                    .collect::<Result<Vec<_>>>()
            })?;
            if canonical {
                for x in &mut obs {
                    x.canonicalize();
                }
            }
            ranks.extend(
                self.scores(&obs)?
                    .chunks_exact(OUTPUT)
                    .zip(priors)
                    .map(|(y, e)| y[0] + e / 5.),
            );
        }
        let field = shortlist_by_equity(&moves, &equity, &equity, &ranks, 16);
        self.backup_field(
            lex,
            klv,
            view,
            seeds,
            reply_width,
            workers,
            canonical,
            field,
            moves.len(),
        )
    }

    /// The live bundled policy admits the full-field top 16. AF02 first runs on replies.
    pub fn guarded_public_backup(
        &mut self,
        lex: &Kwg,
        klv: &Klv,
        view: &View,
        seeds: &[u64],
        reply_width: usize,
        workers: &rayon::ThreadPool,
        native: &Choice,
    ) -> Result<(Backup, usize)> {
        ensure!(
            self.admission.is_some(),
            "guarded selection requires a separate admission model"
        );
        ensure!(
            public_input(view)?.bag >= 15
                && view.scoreless < 4
                && !seeds.is_empty()
                && reply_width > 0
        );
        let mut work = Work::default();
        let (moves, equity, ranks) = self
            .rank(
                lex,
                klv,
                view,
                workers,
                Instant::now() + Duration::from_secs(600),
                &mut work,
            )?
            .ok_or_else(|| anyhow::anyhow!("incomplete fixed-work proposal"))?;
        let mut field = shortlist_by_equity(&moves, &equity, &equity, &ranks, 16);
        let added = crate::root_field::include_native_finalists(&mut field, &native.candidates);
        let backup = self.backup_field(
            lex,
            klv,
            view,
            seeds,
            reply_width,
            workers,
            false,
            field,
            work.root_rows,
        )?;
        Ok((backup, added))
    }

    fn backup_field(
        &mut self,
        lex: &Kwg,
        klv: &Klv,
        view: &View,
        seeds: &[u64],
        reply_width: usize,
        workers: &rayon::ThreadPool,
        canonical: bool,
        field: Vec<Candidate>,
        root_rows: usize,
    ) -> Result<Backup> {
        let mut values = vec![[0.; 4]; field.len()];
        let deals = Deals::new(lex, view);
        let mut leaf_rows = 0;
        let mut batches = 0;
        for &seed in seeds {
            let fork = deals.fork(&deals.sample(seed));
            let branches = workers.install(|| {
                field
                    .par_iter()
                    .map(|c| -> Result<_> {
                        let child = fork.play(c);
                        let response = child.reply_view().expect("bag >= 8 and scoreless <= 4");
                        let input = public_input(&response)?;
                        let parent = Prepared::new(lex, &response.board);
                        let menu = shortlist(lex, klv, &response, reply_width);
                        let mut obs = Vec::with_capacity(menu.len());
                        let mut anchors = Vec::with_capacity(menu.len());
                        for r in menu {
                            obs.push(candidate_observation(
                                lex, &input, r.action, r.score, &parent,
                            )?);
                            anchors.push((r.prior / 5., anchor(&response, input.bag, &r)));
                        }
                        Ok((obs, anchors, child.cutoff(klv, 5)))
                    })
                    .collect::<Result<Vec<_>>>()
            })?;
            let mut obs = Vec::new();
            let mut menus = Vec::with_capacity(field.len());
            for (mut inputs, anchors, d6) in branches {
                obs.append(&mut inputs);
                menus.push((anchors, d6));
            }
            leaf_rows += obs.len();
            batches += obs.len().div_ceil(128);
            if canonical {
                for x in &mut obs {
                    x.canonicalize();
                }
            }
            let mut scores = self.scores(&obs)?.chunks_exact(OUTPUT);
            for ((anchors, d6), total) in menus.into_iter().zip(&mut values) {
                let mut policy = f32::NEG_INFINITY;
                let mut policy_value = 0.;
                let mut terminal = f32::NEG_INFINITY;
                let mut teacher = f32::NEG_INFINITY;
                for (prior, anchor) in anchors {
                    let row = scores.next().expect("one prediction per reply");
                    if prior + row[0] > policy {
                        policy = prior + row[0];
                        policy_value = anchor + row[3];
                    }
                    terminal = terminal.max(anchor + row[3]);
                    teacher = teacher.max(anchor + row[4]);
                }
                // Each network output was in the opponent's perspective.
                let root_mp = |logit: f32| 1. / (1. + f64::from(logit).exp());
                for (sum, v) in total.iter_mut().zip([
                    d6,
                    root_mp(policy_value),
                    root_mp(terminal),
                    root_mp(teacher),
                ]) {
                    *sum += v;
                }
            }
            ensure!(scores.next().is_none());
        }
        for sum in values.iter_mut().flatten() {
            *sum /= seeds.len() as f64;
        }
        Ok(Backup {
            field,
            values,
            root_rows,
            leaf_rows,
            batches,
        })
    }
}
