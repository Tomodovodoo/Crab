//! Find an additional finalist outside the native D6 top four. This is a
//! proposal stage. The terminal race that judges the proposal uses fresh deals.
use super::{Candidate, Deals, Klv, Kwg, Rng, Trajectory, View};
use rayon::prelude::*;
use std::time::Instant;

/// Return the original index of a nominee from a completed fixed-work screen.
/// Each stage adds fresh common deals to the residual estimate for surviving
/// moves. The native D6 mean is used only to rank proposals.
pub fn nominate(
    lex: &Kwg,
    klv: &Klv,
    view: &View,
    field: &[Candidate],
    seed: u64,
    deadline: Instant,
    pool: &rayon::ThreadPool,
) -> Option<usize> {
    let mut rivals: Vec<_> = (4..field.len()).collect();
    if rivals.len() < 2 {
        return rivals.first().copied();
    }
    let deals = Deals::new(lex, view);
    let mut stream = Rng::new(seed ^ 0x4fc7731d326e512f);
    let mut totals = vec![0.; field.len()];
    let mut samples = 0;
    for (rounds, retain) in [(8, 16), (16, 4), (32, 1)] {
        let tape: Vec<_> = (0..rounds).map(|_| deals.sample(stream.next())).collect();
        let corrections = pool.install(|| {
            (0..tape.len() * rivals.len())
                .into_par_iter()
                .map(|i| {
                    if Instant::now() >= deadline {
                        return None;
                    }
                    let c = &field[rivals[i % rivals.len()]];
                    let fork = deals.fork(&tape[i / rivals.len()]);
                    let d6 = fork.play(c).cutoff(klv, 5);
                    let mp = Trajectory::new(fork, c, klv, 0, None).greedy_return(klv, deadline)?;
                    Some(mp - d6)
                })
                .collect::<Option<Vec<_>>>()
        })?;
        for row in corrections.chunks_exact(rivals.len()) {
            for (&rank, &delta) in rivals.iter().zip(row) {
                totals[rank] += delta;
            }
        }
        samples += rounds;
        let estimate = |i: usize| field[i].mean + totals[i] / samples as f64;
        rivals.sort_by(|&a, &b| estimate(b).total_cmp(&estimate(a)).then(a.cmp(&b)));
        rivals.truncate(retain);
    }
    rivals.first().copied()
}
