//! Re-deal from the responder's public view before choosing its reply. The
//! original hidden mover rack is used only to price the chosen reply later.
use super::*;

const INNER_DEALS: usize = 8;
const NEXT_FIELD: usize = 4;
type Readout = (f32, f32); // static policy and terminal logit anchors
struct Leaf {
    observations: Vec<Observation>,
    anchors: Vec<Readout>,
    native: f64,
}
struct Reply {
    index: usize,
    leaves: Vec<Leaf>,
}

impl Scorer {
    pub(super) fn nested_replies(
        &mut self,
        lex: &Kwg,
        klv: &Klv,
        branches: &[Branch],
        ranks: &[Vec<f32>],
        workers: &rayon::ThreadPool,
        deadline: Instant,
    ) -> Result<Option<(Vec<usize>, usize)>> {
        let packed = workers.install(|| {
            branches
                .par_iter()
                .zip(ranks)
                .map(|(branch, scores)| -> Result<Vec<Reply>> {
                    if scores.is_empty() {
                        return Ok(vec![]);
                    }
                    let view = branch.state.reply_view().expect("nonterminal reply menu");
                    let fresh = Deals::new(lex, &view);
                    // Private tiles and even the outer deal ID cannot alter this selector.
                    let worlds = (0..INNER_DEALS)
                        .map(|i| {
                            fresh.sample(
                                0xe3780c4ea2359351u64
                                    .wrapping_add((i as u64).wrapping_mul(0x9e3779b97f4a7c15)),
                            )
                        })
                        .collect::<Vec<_>>();
                    let mut order = (0..scores.len()).collect::<Vec<_>>();
                    order
                        .sort_unstable_by(|&a, &b| scores[b].total_cmp(&scores[a]).then(a.cmp(&b)));
                    order.truncate(3);
                    if !order.contains(&0) {
                        order.push(0);
                    }
                    let mut replies = vec![];
                    for index in order {
                        let mut leaves = vec![];
                        for deal in &worlds {
                            let state = fresh.fork(deal).play(&branch.menu[index]);
                            let mut leaf = Leaf {
                                observations: vec![],
                                anchors: vec![],
                                native: 0.,
                            };
                            match state.reply_view() {
                                Some(view)
                                    if view.scoreless < 5
                                        && usize::from(view.unseen.iter().sum::<u8>())
                                            >= 8 + view.opponent_rack_size =>
                                {
                                    let menu = shortlist(lex, klv, &view, NEXT_FIELD);
                                    let input = public_input(&view)?;
                                    let parent = Prepared::new(lex, &view.board);
                                    for c in menu {
                                        leaf.anchors
                                            .push((c.prior / 5., anchor(&view, input.bag, &c)));
                                        leaf.observations.push(candidate_observation(
                                            lex, &input, c.action, c.score, &parent,
                                        )?);
                                    }
                                }
                                _ => {
                                    leaf.native = state.cutoff(klv, 5);
                                }
                            }
                            leaves.push(leaf);
                        }
                        replies.push(Reply { index, leaves });
                    }
                    Ok(replies)
                })
                .collect::<Result<Vec<_>>>()
        })?;
        let mut packed = packed;
        let mut obs = vec![];
        for replies in &mut packed {
            for r in replies {
                for leaf in &mut r.leaves {
                    obs.append(&mut leaf.observations);
                }
            }
        }
        let mut scores = Vec::with_capacity(obs.len());
        let mut previous = Duration::ZERO;
        for part in obs.chunks(128) {
            if deadline.saturating_duration_since(Instant::now()) <= previous {
                return Ok(None);
            }
            let start = Instant::now();
            scores.extend(
                self.scores(part)?
                    .chunks_exact(OUTPUT)
                    .map(|y| (y[0], y[3])),
            );
            previous = start.elapsed();
        }
        let mut scores = scores.into_iter();
        let mut chosen = Vec::with_capacity(packed.len());
        for replies in packed {
            let mut best = (0, f64::NEG_INFINITY);
            for r in replies {
                let mut value = 0.;
                for leaf in r.leaves {
                    let mut choice = None;
                    for (prior, anchor) in leaf.anchors {
                        let (policy, terminal) = scores.next().unwrap();
                        let rank = prior + policy;
                        if choice.is_none_or(|(s, _)| rank > s) {
                            choice = Some((rank, anchor + terminal));
                        }
                    }
                    // The policy picks the next mover's action. A different
                    // head supplies the previous mover's terminal expectation.
                    value += choice.map_or(leaf.native, |(_, z)| 1. / (1. + f64::from(z).exp()));
                }
                if value > best.1 || (value == best.1 && r.index < best.0) {
                    best = (r.index, value);
                }
            }
            chosen.push(best.0);
        }
        ensure!(scores.next().is_none());
        Ok(Some((chosen, obs.len())))
    }
}
