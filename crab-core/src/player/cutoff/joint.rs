//! Joint state for a critic inside a sampled rollout. Rows never reach the
//! root policy or either simulated player's action selection.
use crate::{Rack, referee::DISTRIBUTION};
use std::time::Instant;

/// C-compatible contiguous rows for host/device transfer. All seat-indexed
/// fields are root first. `next` is relative to the root, so `1-next` made
/// the last move. The two leaves precede their respective refills.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct JointLeaf {
    pub board: [u8; 225],
    pub kept: [Rack; 2],
    /// Physical tiles off board less both observed kept leaves. Includes
    /// hidden refill tiles and the bag together, with no assignment or order.
    pub unseen: Rack,
    pub present: [u8; 2],
    pub next: u8,
    pub scoreless: u8,
    pub bag: u8,
    _reserved: u8,
    pub scores: [i32; 2],
    /// Exact native absolute spread estimate before applying a correction.
    pub baseline: f64,
}

const _: () = assert!(std::mem::size_of::<JointLeaf>() == 328);
const _: () = {
    use std::mem::offset_of;
    assert!(offset_of!(JointLeaf, kept) == 225);
    assert!(offset_of!(JointLeaf, unseen) == 279);
    assert!(offset_of!(JointLeaf, present) == 306);
    assert!(offset_of!(JointLeaf, next) == 308);
    assert!(offset_of!(JointLeaf, scoreless) == 309);
    assert!(offset_of!(JointLeaf, bag) == 310);
    assert!(offset_of!(JointLeaf, scores) == 312);
    assert!(offset_of!(JointLeaf, baseline) == 320);
};

impl JointLeaf {
    /// Regression label for this exact sampled branch continued to settlement.
    /// Both final scores must be in the same root/opponent order as this row.
    pub fn settled_spread_residual(&self, settled: [i32; 2]) -> f64 {
        f64::from(settled[0] - settled[1]) - self.baseline
    }

    /// The same packing operation is available to an offline label reader.
    /// Callers convert absolute seats to root order before packing.
    pub fn pack(
        board: [u8; 225],
        kept: [Option<Rack>; 2],
        next: usize,
        scores: [i32; 2],
        scoreless: u8,
        bag: usize,
        baseline: f64,
    ) -> Self {
        assert!(next < 2);
        let mut unseen = DISTRIBUTION;
        for tile in board.into_iter().filter(|&tile| tile != 0) {
            let physical = if tile & 128 != 0 {
                26
            } else {
                usize::from(tile - 1)
            };
            unseen[physical] -= 1;
        }
        let present = kept.map(|r| u8::from(r.is_some()));
        let kept = kept.map(Option::unwrap_or_default);
        for rack in &kept {
            for (n, held) in unseen.iter_mut().zip(rack) {
                *n -= held;
            }
        }
        Self {
            board,
            kept,
            unseen,
            present,
            next: next as u8,
            scoreless,
            bag: bag.try_into().unwrap(),
            _reserved: 0,
            scores,
            baseline,
        }
    }
}

/// Outputs additive root-spread corrections in points. Exact end states and
/// bag-empty liabilities never enter this callback.
pub type JointScorer<'a> = dyn Fn(&[JointLeaf], Instant) -> Option<Vec<f32>> + Sync + 'a;

/// The scale multiplies the native logistic spread distribution's scale.
#[derive(Clone, Copy, Debug, Default)]
pub struct Correction {
    pub points: f32,
    /// Location adjustment for the native match expectation, in spread points.
    pub mp_location: f32,
    pub log_scale: f32,
    /// Fraction of the maximum feasible draw mass at the predicted MP.
    pub draw_fraction: f32,
}

impl JointLeaf {
    pub fn calibration(&self) -> [f64; 2] {
        super::super::match_expectation::coefficients(self.bag.into(), self.next.into())
    }

    pub fn corrected_mp(&self, correction: Correction) -> f64 {
        let [bias, slope] = self.calibration();
        let margin = self.baseline + f64::from(correction.mp_location);
        let logit = (bias + slope * margin / 50.) / f64::from(correction.log_scale).exp();
        1. / (1. + (-logit).exp())
    }

    pub fn corrected_wdl(&self, correction: Correction) -> [f64; 3] {
        let mp = self.corrected_mp(correction);
        let half_draw = mp.min(1. - mp) * f64::from(correction.draw_fraction);
        [mp - half_draw, 2. * half_draw, (1. - mp) - half_draw]
    }
}

pub type DistributionScorer<'a> =
    dyn Fn(&[JointLeaf], Instant) -> Option<Vec<Correction>> + Sync + 'a;

/// Offline teacher under a uniform allocation of the unassigned physical tiles.
/// Both pre-refill leaves stay fixed. The hidden refills and bag order are
/// integrated by repeating this operation with independent seeds. This uses
/// no earlier actions as evidence about the opponent's hidden tiles.
pub fn settle_uniform_refills(
    kwg: &crate::movegen::Kwg,
    klv: &crate::klv::Klv,
    leaf: &JointLeaf,
    seed: u64,
) -> [i32; 2] {
    use super::Rng;
    let mut rng = Rng::new(seed);
    let mut pool = Vec::new();
    for (tile, &n) in leaf.unseen.iter().enumerate() {
        pool.extend(std::iter::repeat_n(tile as u8, n.into()));
    }
    rng.shuffle(&mut pool);
    finish_refills(kwg, klv, leaf, pool, rng)
}

/// Couple sibling continuations by shuffling the full physical distribution once.
/// Restricting a uniform permutation to the copies still unseen on each branch
/// gives that branch a uniform refill allocation and bag, even if the two bag
/// sizes differ. Pass the same seed for every sibling in a sampled world.
pub fn settle_common_refills(
    kwg: &crate::movegen::Kwg,
    klv: &crate::klv::Klv,
    leaf: &JointLeaf,
    seed: u64,
) -> [i32; 2] {
    let mut rng = super::Rng::new(seed);
    let mut physical: [u8; 100] = std::array::from_fn(|i| i as u8);
    rng.shuffle(&mut physical);
    let mut available = [None; 100];
    let mut offset = 0;
    for (tile, count) in DISTRIBUTION.into_iter().enumerate() {
        let unseen = usize::from(leaf.unseen[tile]);
        assert!(unseen <= usize::from(count));
        available[offset..offset + unseen].fill(Some(tile as u8));
        offset += usize::from(count);
    }
    let pool = physical
        .into_iter()
        .filter_map(|id| available[usize::from(id)])
        .collect();
    finish_refills(kwg, klv, leaf, pool, rng)
}

fn finish_refills(
    kwg: &crate::movegen::Kwg,
    klv: &crate::klv::Klv,
    leaf: &JointLeaf,
    mut pool: Vec<u8>,
    mut rng: super::Rng,
) -> [i32; 2] {
    use super::{Prepared, State, best};
    assert_eq!(leaf.present, [1; 2]);
    assert!(leaf.bag > 0 && leaf.scoreless < 6 && leaf.next < 2);
    let mut racks = leaf.kept;
    for rack in &mut racks {
        let held: usize = rack.iter().map(|&n| usize::from(n)).sum();
        assert!(held <= 7);
        for _ in held..7 {
            rack[usize::from(pool.pop().unwrap())] += 1;
        }
    }
    assert_eq!(pool.len(), usize::from(leaf.bag));
    let mut state = State {
        kwg,
        board: leaf.board,
        prepared: Prepared::new(kwg, &leaf.board),
        racks,
        bag: super::super::DrawBag::new(&pool),
        scores: leaf.scores,
        turn: usize::from(leaf.next),
        scoreless: leaf.scoreless,
        terminal: false,
    };
    while !state.terminal {
        let (action, score) = best(kwg, klv, &state);
        state.play(action, score, &mut rng);
    }
    state.scores
}

/// Settle candidate branches on one uniform common deal. Keep the exchange RNG
/// with each cloned world through settlement. Used only by the offline judge.
pub fn settle_deal(
    kwg: &crate::movegen::Kwg,
    klv: &crate::klv::Klv,
    view: &super::View,
    candidates: &[super::Candidate],
    seed: u64,
) -> Vec<(Option<JointLeaf>, bool, [i32; 2])> {
    settle_with_replies(kwg, klv, view, candidates, seed, None)
}

/// Common physical deals with an independently seeded, imperfect-information
/// search for each side's first reply. Subsequent plies play score plus leave.
/// Use the same policy seed across candidate branches for paired comparisons.
pub fn settle_with_replies(
    kwg: &crate::movegen::Kwg,
    klv: &crate::klv::Klv,
    view: &super::View,
    candidates: &[super::Candidate],
    seed: u64,
    policy_seed: Option<u64>,
) -> Vec<(Option<JointLeaf>, bool, [i32; 2])> {
    joint_samples(kwg, klv, view, candidates, seed, policy_seed, 3)
}

/// Capture a joint state after the requested number of plies and continue the
/// original physical world to settlement. Empty-bag branches have no model row.
pub fn joint_samples(
    kwg: &crate::movegen::Kwg,
    klv: &crate::klv::Klv,
    view: &super::View,
    candidates: &[super::Candidate],
    seed: u64,
    policy_seed: Option<u64>,
    plies: usize,
) -> Vec<(Option<JointLeaf>, bool, [i32; 2])> {
    assert!(plies >= 2);
    settle_horizon(
        kwg,
        klv,
        view,
        candidates,
        seed,
        policy_seed,
        plies,
        |state, kept, margin| {
            (!state.bag.is_empty()).then(|| {
                JointLeaf::pack(
                    state.board,
                    kept.map(Some),
                    state.turn,
                    state.scores,
                    state.scoreless,
                    state.bag.len(),
                    margin,
                )
            })
        },
    )
}

/// Six-ply features and completed scores on identical physical deals. The
/// first member of each tuple is absent when the branch has settled by ply six.
pub fn six_ply_samples(
    kwg: &crate::movegen::Kwg,
    klv: &crate::klv::Klv,
    view: &super::View,
    candidates: &[super::Candidate],
    seed: u64,
) -> Vec<(Option<([f64; 20], f64)>, bool, [i32; 2])> {
    use super::super::match_expectation::{state_features, value};
    settle_horizon(
        kwg,
        klv,
        view,
        candidates,
        seed,
        None,
        6,
        |state, _, margin| {
            debug_assert_eq!(state.turn, 0);
            Some((
                state_features(
                    margin,
                    state.bag.len(),
                    &state.racks[0],
                    &state.racks[1],
                    &state.board,
                ),
                value(margin, state.bag.len(), 0, false),
            ))
        },
    )
}

fn settle_horizon<T>(
    kwg: &crate::movegen::Kwg,
    klv: &crate::klv::Klv,
    view: &super::View,
    candidates: &[super::Candidate],
    seed: u64,
    policy_seed: Option<u64>,
    plies: usize,
    capture: impl Fn(&super::State<'_>, [Rack; 2], f64) -> Option<T>,
) -> Vec<(Option<T>, bool, [i32; 2])> {
    use super::{Rng, best};
    let (world, draw_seed) = uniform_deal(kwg, view, seed);
    candidates
        .iter()
        .map(|candidate| {
            let mut state = world.clone();
            let mut draws = Rng::new(draw_seed);
            let mut kept = [None; 2];
            let mut action = (candidate.action, candidate.score);
            let mut policy = policy_seed.map(Rng::new);
            for ply in 0..plies {
                if ply > 0 {
                    action = if let Some(rng) = &mut policy {
                        let public = state.reply_view();
                        let shortlist = super::super::shortlist(kwg, klv, &public, 4);
                        let choice = super::super::search_fixed_scored(
                            kwg,
                            klv,
                            &public,
                            8,
                            2,
                            rng.next(),
                            shortlist,
                            super::super::FixedObjective::MatchExpectation,
                        );
                        (choice.action, choice.score)
                    } else {
                        best(kwg, klv, &state)
                    };
                }
                let actor = state.turn;
                kept[actor] = Some(state.play(action.0, action.1, &mut draws));
                if state.terminal {
                    break;
                }
            }
            let terminal = state.terminal;
            let row = if terminal {
                None
            } else {
                let kept = kept.map(Option::unwrap);
                capture(&state, kept, state.value(klv, 0, &kept))
            };
            while !state.terminal {
                let (a, s) = best(kwg, klv, &state);
                state.play(a, s, &mut draws);
            }
            (row, terminal, state.scores)
        })
        .collect()
}

fn uniform_deal<'a>(
    kwg: &'a crate::movegen::Kwg,
    view: &super::View,
    seed: u64,
) -> (super::State<'a>, u64) {
    use super::{Prepared, Rng, State};
    let mut rng = Rng::new(seed);
    let mut pool: Vec<_> = view
        .unseen
        .iter()
        .enumerate()
        .flat_map(|(tile, n)| std::iter::repeat_n(tile as u8, *n as usize))
        .collect();
    rng.shuffle(&mut pool);
    let bag = pool.split_off(view.opponent_rack_size);
    let mut theirs = [0; 27];
    for tile in pool {
        theirs[tile as usize] += 1;
    }
    let world = State {
        kwg,
        board: view.board,
        prepared: Prepared::new(kwg, &view.board),
        racks: [view.rack, theirs],
        bag: super::super::DrawBag::new(&bag),
        scores: view.scores,
        turn: 0,
        scoreless: view.scoreless,
        terminal: false,
    };
    (world, rng.next())
}

/// Offline conditional-variance measurement. All returned racks are sampled
/// from the public inventory. Values use the same D3 cutoff as native search.
pub fn native_rack_values(
    kwg: &crate::movegen::Kwg,
    klv: &crate::klv::Klv,
    view: &super::View,
    actions: &[super::Candidate; 2],
    seed: u64,
) -> (Rack, [[f64; 2]; 2]) {
    let (mut world, draw_seed) = uniform_deal(kwg, view, seed);
    let values = |world: &super::State<'_>, draw_seed| {
        actions.each_ref().map(|candidate| {
            let mut state = world.clone();
            let mut rng = super::Rng::new(draw_seed);
            let kept = state.play(candidate.action, candidate.score, &mut rng);
            state
                .finish_rollout(
                    klv,
                    [kept, [0; 27]],
                    &mut rng,
                    2,
                    None,
                    None,
                    super::super::FixedObjective::MatchExpectation,
                )
                .expect("fixed D3 rollout")
        })
    };
    let original = values(&world, draw_seed);
    // Change only the bag permutation and exchange tape. Canonicalize the
    // remaining bag before shuffling so the two continuations share only the rack.
    world.bag.sort_unstable();
    let mut independent = super::Rng::new(seed ^ 0xedd153c1171c);
    independent.shuffle(&mut world.bag);
    let repeated = values(&world, independent.next());
    (world.racks[1], [original, repeated])
}
