use super::*;
use crate::{Seat, belief::{RackBelief, RootBelief}, player::analysis, referee::Referee};
use std::sync::atomic::AtomicBool;

/// A field whose true values are known: each world adds luck shared by every
/// move and luck of a move's own.
struct Toy {
    truth: Vec<f64>,
    shared: f64,
    own: f64,
}

impl Toy {
    fn value(&self, seed: u64, arm: usize, world: u64) -> f64 {
        let noise = |salt: u64| {
            let mut rng = Rng::new(mix(seed ^ salt.wrapping_mul(0x9e37) ^ world.wrapping_mul(0xd1342543de82ef95)));
            (0..12).map(|_| rng.below(1 << 20) as f64 / f64::from(1 << 20)).sum::<f64>() - 6.
        };
        self.truth[arm] + self.shared * noise(1) + self.own * noise(2 + arm as u64)
    }

    fn table(&self, prior: impl Fn(usize) -> f64) -> Table {
        let prior = (0..self.truth.len()).map(|a| Prior { value: [prior(a), 0.], se: [0.02, 5.], gap_se: [0.01, 5.] }).collect();
        Table::new(prior, true)
    }

    fn run(&self, table: &mut Table, seed: u64, leader: u64, multipv: usize) {
        while { let lead = table.standings()[0].arm; table.arms[lead].n < leader } {
            let job = table.next(128, multipv, leader);
            let rows: Vec<[f64; 2]> = (job.from..job.from + job.worlds)
                .flat_map(|w| job.arms.iter().map(move |&a| [self.value(seed, a, w), 100. * self.value(seed, a, w)]))
                .collect();
            table.add(&job, &rows, &vec![[1.; 2]; job.worlds as usize]);
        }
    }
}

/// A move the opening ranked last and the first worlds confirm there comes
/// back and is chosen, and moves out of it get few worlds, never none.
#[test]
fn a_late_riser_takes_the_lead_and_work_goes_to_open_moves() {
    let truth: Vec<f64> = (0..32).map(|a| 0.5 - 0.004 * a as f64).collect();
    let best = 31;
    let toy = Toy { truth: truth.iter().enumerate().map(|(a, &v)| if a == best { 0.515 } else { v }).collect(), shared: 0.3, own: 0.08 };
    let mut table = toy.table(|a| truth[a]);
    toy.run(&mut table, 5, 4000, 1);
    let order = table.standings();
    assert_eq!((order[0].arm, order[1].arm), (best, 0));
    // The gap is the true one within its error, and that error is the paired
    // one: the shared luck, four times the moves' own, is not in it.
    let se = order[1].gap.var.sqrt();
    assert!((order[1].gap.mean - 0.015).abs() < 4. * se && se < 0.0025, "{order:?}", order = (order[1].gap, se));
    let n: Vec<u64> = table.arms.iter().map(|a| a.n).collect();
    assert!(n.iter().all(|&n| n >= 4000 / 32), "{n:?}");
    let far: u64 = n[12..31].iter().sum::<u64>() / 19;
    assert!(n[0] == 4000 && far < 700, "{n:?}");
}

/// The stated errors are right: over many runs the gap misses the truth by
/// one standard error as often as a normal error does, before and after
/// blocks have merged, and with uneven weights.
#[test]
fn standard_errors_mean_what_they_say() {
    let toy = Toy { truth: vec![0.5, 0.49], shared: 0.3, own: 0.1 };
    for (worlds, weighted) in [(300u64, false), (300, true), (3000, false)] {
        let (mut z2, mut within) = (0., 0);
        let runs = 200;
        for seed in 0..runs {
            let mut table = Table::new(vec![Prior { value: [0.5, 0.], se: [1e3; 2], gap_se: [1e3; 2] }; 2], true);
            let job = Job { arms: vec![0, 1], from: 0, worlds };
            let rows: Vec<_> = (0..worlds).flat_map(|w| [0, 1].map(|a| [toy.value(seed, a, w), 0.])).collect();
            // Weights that are unrelated to the values change no mean.
            let weights: Vec<_> = (0..worlds).map(|w| [if weighted && mix(seed ^ w) % 4 != 0 { 0.1 } else { 1. }; 2]).collect();
            table.add(&job, &rows, &weights);
            assert!(table.arms[0].blocks.len() <= MAX_BLOCKS);
            let (gap, _) = table.net(0, Some(1), MP).unwrap();
            let z = (gap.mean - 0.01) / gap.var.sqrt();
            z2 += z * z / runs as f64;
            within += usize::from(z.abs() < 1.);
        }
        assert!((0.75..1.3).contains(&z2), "{worlds} worlds: mean square {z2}");
        assert!((115..=157).contains(&within), "{worlds} worlds: {within} of {runs} within one error");
    }
}

/// Merging blocks loses nothing but resolution: the means and the pairing
/// of moves with different numbers of worlds stay exact, in fixed memory.
#[test]
fn merged_blocks_keep_every_world_in_fixed_memory() {
    let toy = Toy { truth: vec![0.5, 0.48, 0.3], shared: 0.2, own: 0.1 };
    let mut table = toy.table(|a| toy.truth[a]);
    toy.run(&mut table, 3, 20_000, 1);
    assert!(table.per_block >= 16);
    for (a, arm) in table.arms.iter().enumerate() {
        assert!(arm.blocks.len() <= MAX_BLOCKS && arm.blocks.len() as u64 == arm.n.div_ceil(table.per_block));
        let mean = (0..arm.n).map(|w| toy.value(3, a, w)).sum::<f64>() / arm.n as f64;
        assert!((table.net(a, None, MP).unwrap().0.mean - mean).abs() < 1e-9, "move {a}");
    }
    let whole = table.arms[2].n / table.per_block * table.per_block;
    let gap = (0..whole).map(|w| toy.value(3, 0, w) - toy.value(3, 2, w)).sum::<f64>() / whole as f64;
    assert!(table.arms[2].n < 20_000 && whole > 0);
    assert!((table.net(0, Some(2), MP).unwrap().0.mean - gap).abs() < 1e-9);
}

/// Three moves that each lead the next, on the worlds the two share: every
/// move is still listed once, and the next wave closes the uneven worlds.
#[test]
fn a_ring_of_leaders_lists_every_move_once() {
    let mut table = Table::new(vec![Prior { value: [0.5, 0.], se: [1e3; 2], gap_se: [1e3; 2] }; 3], true);
    let job = |arms: &[usize], from| Job { arms: arms.to_vec(), from, worlds: 10 };
    table.add(&job(&[0, 1, 2], 0), &[[0.5, 0.], [0.6, 0.], [0.4, 0.]].repeat(10), &[[1.; 2]; 10]);
    table.add(&job(&[1, 2], 10), &[[0., 0.], [1., 0.]].repeat(10), &[[1.; 2]; 10]);
    for _ in 0..4 {
        let mut listed: Vec<usize> = table.standings().iter().map(|s| s.arm).collect();
        listed.sort();
        assert_eq!(listed, [0, 1, 2]);
    }
    assert_eq!(table.next(128, 1, 20), job(&[0], 10));
}

/// The prior decides while there are few worlds, and a wrong one is gone
/// after enough.
#[test]
fn the_prior_fades() {
    let toy = Toy { truth: vec![0.50, 0.53], shared: 0.3, own: 0.1 };
    let mut table = toy.table(|a| [0.55, 0.50][a]);
    assert_eq!(table.standings()[0].arm, 0);
    toy.run(&mut table, 11, 3000, 1);
    let order = table.standings();
    assert_eq!(order[0].arm, 1);
    assert!((order[1].gap.mean - 0.03).abs() < 0.008, "{:?}", order[1].gap);
}

/// Where a wave's fixed cost is longer than waves should be, they do not
/// shrink to nothing; and the last one fits the time that is left.
#[test]
fn a_slow_device_does_not_shrink_the_waves_away() {
    let seconds = |rollouts: usize| 0.3 + 0.001 * rollouts as f64;
    let mut size = 128;
    for _ in 0..20 {
        size = wave_size(128, size, (size, seconds(size)), None).unwrap().0;
    }
    assert_eq!(size, 32);
    // Back to whole packets when the device is fast again, and no smaller
    // for a wave in which one move caught up on three worlds.
    assert_eq!(wave_size(128, 32, (32, 0.02), None), Some((128, 128)));
    assert_eq!(wave_size(128, 128, (3, 0.01), None), Some((128, 128)));
    assert_eq!(wave_size(128, 128, (128, 0.2), Some(0.06)), Some((64, 38)));
    assert_eq!(wave_size(128, 128, (128, 0.2), Some(0.04)), None);
}

/// Waves are whole packets where they can be, follow one another without
/// gaps, and stop at the limit.
#[test]
fn waves_fill_the_device_and_end_at_the_limit() {
    let toy = Toy { truth: (0..64).map(|a| 0.5 - 0.01 * a as f64).collect(), shared: 0.3, own: 0.1 };
    let mut table = toy.table(|a| toy.truth[a]);
    let first = table.next(128, 1, 100);
    assert_eq!((first.arms.len(), first.from, first.worlds), (64, 0, 1));
    toy.run(&mut table, 1, 100, 1);
    assert_eq!(table.arms.iter().map(|a| a.n).max(), Some(100));
    // A clock that leaves room for a few rollouts gets the open moves first.
    let mut fresh = toy.table(|a| toy.truth[a]);
    assert_eq!(fresh.next(5, 1, u64::MAX).arms, vec![0, 1, 2, 3, 4]);
}

fn nwl23() -> (Kwg, Klv) {
    let read = |key| std::fs::read(std::env::var(key).unwrap()).unwrap();
    let kwg = Kwg::from_bytes(&read("CRAB_KWG")).unwrap();
    kwg.word_map();
    (kwg, Klv::from_bytes(&read("CRAB_KLV")).unwrap())
}

/// The first position of a static-play game whose bag is in `bags` and that
/// `wanted` takes.
fn root(kwg: &Kwg, klv: &Klv, bags: std::ops::RangeInclusive<usize>, wanted: impl Fn(&View) -> bool) -> View {
    for seed in 300.. {
        let mut game = Referee::new(seed);
        loop {
            let turn = game.observation(Seat::First).public.turn;
            let view = View::of(&game.observation(if turn == 0 { Seat::First } else { Seat::Second }));
            let bag = count(&view.unseen) - view.opponent_rack_size;
            if bags.contains(&bag) && wanted(&view) {
                return view;
            }
            if bag < *bags.start() {
                break;
            }
            let best = crate::player::static_choice(kwg, klv, &view).action;
            game.play(best.try_into().unwrap(), |w| kwg.contains_word(w)).unwrap();
        }
    }
    unreachable!()
}

fn far() -> Instant {
    Instant::now() + Duration::from_secs(3600)
}

/// The hybrid's replies and depth for a bag.
fn policy(bag: usize) -> (usize, ReplySearch) {
    if bag >= 15 {
        (4, ReplySearch { k: 4, later_k: 2, plies: reply::ReplyPlies::Every, ..ReplySearch::default() })
    } else {
        (6, ReplySearch::default())
    }
}

/// An opening on the first `n` static moves.
fn open(kwg: &Kwg, klv: &Klv, view: &View, n: usize, worlds: u64) -> Report {
    let moves = crate::player::shortlist(kwg, klv, view, n).iter().map(|c| (c.action, c.score)).collect();
    let stop = AtomicBool::new(false);
    analysis::analyze(kwg, klv, view, &analysis::Settings { moves, max_level: Some(0), ..Default::default() },
        &Limits { stop: &stop, until: None, leader_worlds: Some(worlds), threshold_z: None }, |_| ())
}

/// A world is a pure function of its number: a wave of several moves gives
/// each the values it gets alone, in pieces and on another number of threads.
#[test]
#[ignore = "requires CRAB_KWG and CRAB_KLV English NWL23"]
fn a_move_left_behind_catches_up_on_the_same_worlds() {
    let (kwg, klv) = nwl23();
    for bags in [40..=60, 16..=25, 8..=12] {
        let view = root(&kwg, &klv, bags, |_| true);
        let opening = open(&kwg, &klv, &view, 6, 8);
        let (depth, reply) = policy(count(&view.unseen) - view.opponent_rack_size);
        let settings = Settings { opening: &opening, multipv: 1, seed: 1, depth, reply, batch: 128, valuation: Valuation::ModelWithEmptyLeaves, start: Instant::now() };
        let deals = Deals { draw: None, weigher: None, refill: false };
        let field: Vec<Candidate> = opening.lines.iter().map(|l| Candidate { action: l.action, score: l.score, prior: 0., samples: 0, mean: 0. }).collect();
        let play = |threads: usize, arms: &[Candidate], from, worlds| {
            let workers = rayon::ThreadPoolBuilder::new().num_threads(threads).build().unwrap();
            let bag = count(&view.unseen) - view.opponent_rack_size;
            let rollouts = Rollouts { kwg: &kwg, klv: &klv, view: &view, settings: &settings, deals: &deals, control: Control::of(bag, depth, reply), salt: 77, workers: &workers };
            let mut slots = Slots::with_slots(super::super::sim_device::SimDevice::new(0), 2, true).unwrap();
            rollouts.play(arms, from, worlds, far(), &mut slots, &|l: Leaf<'_, '_>| l.native_mp).unwrap().unwrap().0
        };
        let together = play(3, &field, 0, 7);
        assert!(together.iter().flatten().all(|v| v.is_finite()));
        for (a, arm) in field.iter().enumerate() {
            let mut alone = play(1, std::slice::from_ref(arm), 0, 3);
            alone.extend(play(2, std::slice::from_ref(arm), 3, 4));
            for (w, x) in alone.iter().enumerate() {
                assert_eq!(x.map(f64::to_bits), together[w * field.len() + a].map(f64::to_bits), "move {a}, world {w}");
            }
        }
    }
}

/// With the native value for a net, greedy six-ply lines are the classical
/// rollout, so the accumulated values must be the classical analysis's within
/// their errors: orientation, controls, spread and deals all included.
#[test]
#[ignore = "requires CRAB_KWG and CRAB_KLV English NWL23"]
fn six_ply_values_agree_with_the_classical_analysis() {
    let (kwg, klv) = nwl23();
    let view = root(&kwg, &klv, 9..=13, |_| true);
    let opening = open(&kwg, &klv, &view, 8, 32);
    let check = open(&kwg, &klv, &view, 8, 4096);
    let (depth, reply) = policy(10);
    let settings = Settings { opening: &opening, multipv: 8, seed: 3, depth, reply, batch: 128, valuation: Valuation::ModelWithEmptyLeaves, start: Instant::now() };
    let stop = AtomicBool::new(false);
    let workers = rayon::ThreadPoolBuilder::new().num_threads(4).build().unwrap();
    let mut slots = Slots::with_slots(super::super::sim_device::SimDevice::new(0), 2, true).unwrap();
    let mut reports = 0;
    let r = analyze(&kwg, &klv, &view, &settings, &Deals { draw: None, weigher: None, refill: false },
        &Limits { stop: &stop, until: None, leader_worlds: Some(1500), threshold_z: None }, &workers, &mut slots, |l| l.native_mp, |_| reports += 1).unwrap();
    assert!(reports > 3 && r.stop == Some("worlds") && r.lines.len() == 8 && r.level == 1);
    for l in &r.lines {
        let c = check.lines.iter().find(|c| c.action == l.action).unwrap();
        eprintln!("{:?}: {:.4} ± {:.4} and {:.4} ± {:.4}; spread {:.1} ± {:.1} and {:.1} ± {:.1}; {} worlds", l.action, l.win, l.win_se, c.win, c.win_se, l.spread, l.spread_se, c.spread, c.spread_se, l.worlds);
        assert!((l.win - c.win).abs() < 4. * l.win_se.hypot(c.win_se) + 1e-3);
        assert!((l.spread - c.spread).abs() < 4. * l.spread_se.hypot(c.spread_se));
    }
}

/// The weighted worlds hold the exact posterior: each kept tile comes up as
/// often as its prior times its likelihood says, though the opening froze
/// particles of its own.
#[test]
#[ignore = "requires CRAB_KWG and CRAB_KLV English NWL23"]
fn weighted_worlds_follow_the_exact_posterior() {
    let (kwg, klv) = nwl23();
    let view = root(&kwg, &klv, 20..=60, |v| v.last.as_ref().is_some_and(|l| l.draws() == 5 && matches!(l.seen, crate::belief::Seen::Place(..))));
    let belief = RootBelief::prepare(&kwg, &klv, &view, RackBelief::searched_default(), 1, far()).unwrap();
    let weigher = belief.weigher(&kwg, &klv, 2).unwrap();
    let draw = |rng: &mut Rng| belief.sample_world(0, rng);
    let deals = Deals { draw: Some(&draw), weigher: Some(&weigher), refill: true };
    // Two kept tiles: every pair there is, by the pinned prior and the
    // likelihood.
    let mut exact: HashMap<Rack, f64> = HashMap::new();
    for leave in single::leaves(&view.unseen, 2) {
        exact.insert(leave, (crate::belief::snis::log_uniform(&view.unseen, &leave) + weigher.likelihood.log_psi(&leave)).exp());
    }
    let total: f64 = exact.values().sum();
    let (mut seen, mut sum) = (HashMap::<Rack, f64>::new(), 0.);
    let worlds: Vec<World> = (0..40_000).map(|w| deals.world(&view, 5, w, 2)).collect();
    for w in &worlds {
        let x = weigher.log_weights(std::slice::from_ref(&w.leave))[0].exp();
        *seen.entry(w.leave.leave).or_default() += x;
        sum += x;
        for (rack, bag, _) in &w.deals {
            let mut all = *rack;
            bag.iter().for_each(|&t| all[usize::from(t)] += 1);
            assert_eq!(all, view.unseen, "a world deals every unseen tile once");
            assert!(rack.iter().zip(w.leave.leave).all(|(&n, kept)| n >= kept));
        }
    }
    let off: f64 = exact.iter().map(|(leave, p)| (p / total - seen.get(leave).unwrap_or(&0.) / sum).abs()).sum::<f64>() / 2.;
    assert!(off < 0.05, "the worlds are {off} from the posterior in total variation");
}
