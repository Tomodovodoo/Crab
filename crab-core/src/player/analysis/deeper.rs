//! Better worlds for a few moves, on top of what another search knows.
//!
//! A turn or a net knows the first level's part of its leading moves well.
//! This adds what better play changes: the analysis's further levels, each a
//! difference on common worlds, planned where they are likeliest to change
//! the move. It holds the moves it is given and drops none.
use super::{
    Limits, RackSampler, Settings,
    sampled::Run,
};
use crate::{
    belief::snis::Weigher,
    klv::Klv,
    movegen::{Action, Kwg},
    player::{View, next::Seen},
};
use std::{sync::atomic::AtomicBool, time::Instant};

/// How worlds are dealt and when one may start, as in [`Settings`].
#[derive(Clone, Copy, Default)]
pub struct Deals<'a> {
    pub sampler: Option<&'a RackSampler<'a>>,
    pub weigher: Option<&'a Weigher<'a>>,
    pub gate: Option<&'a (dyn Fn() + Sync)>,
}

/// What the caller's own worlds say of a move.
#[derive(Clone, Copy, Debug)]
pub struct Known {
    /// Match points, 0 to 1.
    pub value: f64,
    /// Half the sampling variance of its paired gap to the leader.
    pub noise: f64,
}

/// What is known of a move with the deeper worlds counted.
#[derive(Clone, Copy, Debug)]
pub struct Judged {
    /// Its place in the caller's list.
    pub at: usize,
    pub value: f64,
    /// How far it is behind the first one.
    pub gap: f64,
    /// The standard error of that: sampling noise, and what no world has
    /// measured yet.
    pub se: f64,
    /// Deeper worlds it has been played in, all levels together.
    pub worlds: u64,
}

pub struct Deeper<'a> {
    run: Run<'a, 'a>,
}

impl<'a> Deeper<'a> {
    /// `moves` are legal and different. The caller's worlds should be six-ply
    /// rollouts with static replies, or a better value of the same.
    pub fn new(kwg: &'a Kwg, klv: &'a Klv, view: &'a View, moves: &[(Action, i32)], deals: Deals<'a>, seed: u64) -> Self {
        let settings = Settings {
            moves: moves.to_vec(), widen: false, multipv: 1, seed, sampler: deals.sampler, weigher: deals.weigher, gate: deals.gate, ..Settings::default()
        };
        let field = super::field(kwg, klv, view, &settings);
        Self { run: Run::new(kwg, klv, view, settings, field, false, Instant::now()) }
    }

    /// Tell it what the caller knows by now, a figure for each move. Needed
    /// before the first wave.
    pub fn know(&mut self, known: &[Known]) {
        self.run.know(known.iter().map(|k| Seen { mean: k.value, noise: k.noise }).collect());
    }

    /// Plays more worlds, about `work` static moves over all threads (some 25
    /// microseconds each), or until the stop or the time. False when it holds
    /// all the worlds it keeps. The same calls give the same worlds on any
    /// number of threads.
    pub fn wave(&mut self, workers: &rayon::ThreadPool, stop: &AtomicBool, until: Option<Instant>, work: f64) -> bool {
        self.run.deepen(&Limits { stop, until, leader_worlds: None, threshold_z: None }, workers, work)
    }

    /// The moves, best first. The first keeps its place until another leads
    /// it by one standard error of their paired worlds.
    pub fn judged(&mut self) -> Vec<Judged> {
        self.run.judged()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::player::{analysis::tests::{data, midgame}, shortlist};

    #[test]
    #[ignore = "requires CRAB_KWG and CRAB_KLV"]
    fn a_few_moves_get_the_same_deeper_worlds_on_any_number_of_threads() {
        let Some((kwg, klv)) = data() else { return };
        let view = midgame();
        let moves: Vec<(Action, i32)> = shortlist(&kwg, &klv, &view, 4).iter().map(|c| (c.action, c.score)).collect();
        // The third is far behind; the others are close.
        let known: Vec<Known> = [0.140, 0.139, 0.02, 0.141].map(|value| Known { value, noise: 1e-6 }).to_vec();
        let stop = AtomicBool::new(false);
        let seen: Vec<_> = [1, 6].map(|threads| {
            let workers = rayon::ThreadPoolBuilder::new().num_threads(threads).build().unwrap();
            let mut deeper = Deeper::new(&kwg, &klv, &view, &moves, Deals::default(), 7);
            deeper.know(&known);
            assert_eq!(deeper.judged()[0].at, 3);
            let before = deeper.judged()[1].se;
            for _ in 0..2 {
                assert!(deeper.wave(&workers, &stop, None, 60_000.));
            }
            let j = deeper.judged();
            assert!(j[0].worlds >= 32 && j[1].se < before && j[3].at == 2 && j[3].worlds < j[0].worlds, "{j:?}");
            j.iter().map(|j| (j.at, j.value.to_bits(), j.gap.to_bits(), j.se.to_bits(), j.worlds)).collect::<Vec<_>>()
        }).to_vec();
        assert_eq!(seen[0], seen[1]);
    }
}
