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
        let prior = (0..self.truth.len()).map(|a| Prior { value: [prior(a), 0.], se: [0.02, 5.], gap_se: [0.01, 5.], valued: true }).collect();
        Table::new(prior, true, 40)
    }

    fn run(&self, table: &mut Table, seed: u64, leader: u64, multipv: usize) {
        loop {
            let order = table.standings();
            if table.plain()[order[0].arm].n >= leader {
                break;
            }
            let job = table.next(&order, 128, multipv, leader);
            let rows: Vec<[f64; 2]> = (job.from..job.from + job.worlds)
                .flat_map(|w| job.arms.iter().map(move |&a| [self.value(seed, a, w), 100. * self.value(seed, a, w)]))
                .collect();
            table.add(0, &job, &rows, &vec![[1.; 2]; job.worlds as usize]);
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
    let n: Vec<u64> = table.plain().iter().map(|a| a.n).collect();
    assert!(n.iter().all(|&n| n >= 4000 / 32), "{n:?}");
    let far: u64 = n[12..31].iter().sum::<u64>() / 19;
    assert!(n[0] == 4000 && far < 700, "{n:?}");
}

/// A matched move has as many worlds as the one with the most, after every
/// wave and however far behind it is; its neighbour has few.
#[test]
fn a_matched_move_keeps_up_with_the_leader() {
    let toy = Toy { truth: vec![0.5, 0.49, 0.48, 0.3, 0.3], shared: 0.3, own: 0.1 };
    let mut table = toy.table(|a| toy.truth[a]);
    table.matched = vec![4];
    for leader in [16, 100, 700, 4000] {
        toy.run(&mut table, 5, leader, 1);
        let n: Vec<u64> = table.plain().iter().map(|a| a.n).collect();
        assert!(Some(&n[4]) == n.iter().max() && (leader < 700 || n[3] < n[4] / 4), "{n:?}");
    }
}

/// The stated errors are right: over many runs the gap misses the truth by
/// one standard error as often as a normal error does, with blocks of one
/// world and of many, and with uneven weights.
#[test]
fn standard_errors_mean_what_they_say() {
    let toy = Toy { truth: vec![0.5, 0.49], shared: 0.3, own: 0.1 };
    for (worlds, weighted) in [(300u64, false), (300, true), (3000, false)] {
        let (mut z2, mut within) = (0., 0);
        let runs = 200;
        for seed in 0..runs {
            let mut table = Table::new(vec![Prior { value: [0.5, 0.], se: [1e3; 2], gap_se: [1e3; 2], valued: true }; 2], true, 40);
            let job = Job { arms: vec![0, 1], from: 0, worlds };
            let rows: Vec<_> = (0..worlds).flat_map(|w| [0, 1].map(|a| [toy.value(seed, a, w), 0.])).collect();
            // Weights that are unrelated to the values change no mean.
            let weights: Vec<_> = (0..worlds).map(|w| [if weighted && mix(seed ^ w) % 4 != 0 { 0.1 } else { 1. }; 2]).collect();
            table.add(0, &job, &rows, &weights);
            let gap = table.net(0, Some(1), MP).unwrap().of;
            let z = (gap.mean - 0.01) / gap.var.sqrt();
            z2 += z * z / runs as f64;
            within += usize::from(z.abs() < 1.);
        }
        assert!((0.75..1.3).contains(&z2), "{worlds} worlds: mean square {z2}");
        assert!((115..=157).contains(&within), "{worlds} worlds: {within} of {runs} within one error");
    }
}

/// Blocks lose nothing but resolution: every world is in one, the means and
/// the pairing of moves with very different numbers of worlds stay exact, and
/// the memory hardly grows.
#[test]
fn blocks_keep_every_world_in_little_memory() {
    let toy = Toy { truth: vec![0.5, 0.48, 0.3], shared: 0.2, own: 0.1 };
    let mut table = toy.table(|a| toy.truth[a]);
    toy.run(&mut table, 3, 20_000, 1);
    for (a, arm) in table.plain().iter().enumerate() {
        assert_eq!(arm.blocks.iter().map(|b| b.held).sum::<u64>(), arm.n);
        let mean = (0..arm.n).map(|w| toy.value(3, a, w)).sum::<f64>() / arm.n as f64;
        assert!((table.net(a, None, MP).unwrap().of.mean - mean).abs() < 1e-9, "move {a}");
    }
    let (few, pair) = (table.plain()[2].n, table.net(0, Some(2), MP).unwrap());
    assert!(few < 20_000 && pair.worlds <= few && pair.worlds as f64 > 0.98 * few as f64, "{few}: {pair:?}");
    let gap = (0..pair.worlds).map(|w| toy.value(3, 0, w) - toy.value(3, 2, w)).sum::<f64>() / pair.worlds as f64;
    assert!((pair.of.mean - gap).abs() < 1e-9);
}

/// Three moves that each lead the next, on the worlds the two share: every
/// move is still listed once, and the next wave closes the uneven worlds.
#[test]
fn a_ring_of_leaders_lists_every_move_once() {
    let mut table = Table::new(vec![Prior { value: [0.5, 0.], se: [1e3; 2], gap_se: [1e3; 2], valued: true }; 3], true, 40);
    let job = |arms: &[usize], from| Job { arms: arms.to_vec(), from, worlds: 10 };
    table.add(0, &job(&[0, 1, 2], 0), &[[0.5, 0.], [0.6, 0.], [0.4, 0.]].repeat(10), &[[1.; 2]; 10]);
    table.add(0, &job(&[1, 2], 10), &[[0., 0.], [1., 0.]].repeat(10), &[[1.; 2]; 10]);
    for _ in 0..4 {
        let mut listed: Vec<usize> = table.standings().iter().map(|s| s.arm).collect();
        listed.sort();
        assert_eq!(listed, [0, 1, 2]);
    }
    for (a, n) in [10, 20, 20].into_iter().enumerate() {
        table.layers[0].arms[a].n = n;
    }
    let order = table.standings();
    assert_eq!(table.next(&order, 128, 1, 20), job(&[0], 10));
    // From the third move on the ring ends at the first, which lacks worlds,
    // and asked again it ends at the second, which has them all and which the
    // first is far behind. A wave for that one would never come, and the
    // analysis would never end: the wave is for the leader the limit was
    // compared with.
    table.lead = 2;
    table.layers[0].arms[0].n = 10;
    let order = table.standings();
    assert_eq!((order[0].arm, table.standings()[0].arm), (0, 1));
    assert_eq!(table.next(&order, 128, 1, 20), job(&[0], 10));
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
    let order = table.standings();
    let first = table.next(&order, 128, 1, 100);
    assert_eq!((first.arms.len(), first.from, first.worlds), (64, 0, 1));
    toy.run(&mut table, 1, 100, 1);
    assert_eq!(table.plain().iter().map(|a| a.n).max(), Some(100));
    // A clock that leaves room for a few rollouts gets the open moves first.
    let mut fresh = toy.table(|a| toy.truth[a]);
    let order = fresh.standings();
    assert_eq!(fresh.next(&order, 5, 1, u64::MAX).arms, vec![0, 1, 2, 3, 4]);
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
        let settings = Settings { opening: &opening, multipv: 1, matched: &[], seed: 1, depth, reply, batch: 128, valuation: Valuation::ModelWithEmptyLeaves, start: Instant::now() };
        let deals = Deals { draw: None, weigher: None, refill: false };
        let field: Vec<Candidate> = opening.lines.iter().map(|l| Candidate { action: l.action, score: l.score, prior: 0., samples: 0, mean: 0. }).collect();
        let play = |threads: usize, arms: &[Candidate], from, worlds| {
            let workers = rayon::ThreadPoolBuilder::new().num_threads(threads).build().unwrap();
            let bag = count(&view.unseen) - view.opponent_rack_size;
            let rollouts = Rollouts { kwg: &kwg, klv: &klv, view: &view, settings: &settings, deals: &deals, control: Control::of(bag, depth, reply), salt: 77, workers: &workers };
            let mut slots = Slots::with_slots(super::super::sim_device::SimDevice::new(0), 2, true).unwrap();
            rollouts.play(arms, from, worlds, far(), &mut slots, &|l: Leaf<'_, '_>| l.native_mp).unwrap().unwrap().values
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
    // With so many tiles in the bag no line comes to its end, where the two
    // part: the classical one stops at the empty bag.
    let view = root(&kwg, &klv, 45..=60, |_| true);
    let opening = open(&kwg, &klv, &view, 8, 32);
    let check = open(&kwg, &klv, &view, 8, 4096);
    let (depth, reply) = policy(10);
    let settings = Settings { opening: &opening, multipv: 8, matched: &[], seed: 3, depth, reply, batch: 128, valuation: Valuation::ModelWithEmptyLeaves, start: Instant::now() };
    let stop = AtomicBool::new(false);
    let workers = rayon::ThreadPoolBuilder::new().num_threads(4).build().unwrap();
    let mut slots = Slots::with_slots(super::super::sim_device::SimDevice::new(0), 2, true).unwrap();
    let mut reports = 0;
    let r = analyze(&kwg, &klv, &view, &settings, &Deals { draw: None, weigher: None, refill: false },
        &Limits { stop: &stop, until: None, leader_worlds: Some(1500), threshold_z: None }, &workers, &mut slots, |l| l.native_mp, None, |_| reports += 1).unwrap();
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
    let worlds: Vec<World> = (0..40_000).map(|w| deals.world(&view, 5, 0, w, 2)).collect();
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

/// Both judges' word: the shares at zero noise, a judge that is still noisy
/// counts for less, and another way moves the net's value as far as it is
/// known, and takes its part out of the error.
#[test]
fn each_judge_counts_by_its_error() {
    let e = |mean: f64, se: f64| Estimate { mean, var: se * se };
    let net = |mean: f64, se: f64| Some(Sight { of: e(mean, se), each: 0.01, worlds: 9 });
    let near = |x: f64, y: f64| assert!((x - y).abs() < 1e-6, "{x}, not {y}");
    let mut table = Table::new(vec![Prior { value: [0.5, 0.], se: [0.1; 2], gap_se: [0.1; 2], valued: true }; 2], true, 40);
    (table.endless, table.doubt) = (true, 0.02);
    let both = |table: &Table, net, cpu| table.both(net, 0, Some(1), cpu, 1.);
    // Equal distances, no noise: the middle. Then the net's noise alone.
    near(both(&table, net(0.02, 0.), e(0., 0.02)).gap.mean, 0.01);
    let noisy = both(&table, net(0.02, 0.02), e(0., 0.02));
    near(noisy.gap.mean, 0.02 / 3.);
    assert!(noisy.noise > 0.);
    // The CPU's word alone, and never more than three times the net's.
    near(both(&table, None, e(0.01, 0.02)).gap.mean, 0.01);
    near(both(&table, net(0.02, 0.), e(0., 0.)).gap.mean, 0.005);
    // A way nobody has tried is only a doubt. Tried, it says 0.01 less: the
    // net's part follows, and the doubt is gone.
    table.layers.push(Layer::new(Way::Views, 2, 0.01, [1e-6; 2]));
    let before = both(&table, net(0.02, 0.), e(0., 0.02));
    near(before.gap.mean, 0.02 * 4. / 9.);
    for w in 0..64 {
        table.layers[1].put(0, w, &[1.; 2], &[-0.01, 0.]);
        table.layers[1].put(1, w, &[1.; 2], &[0.; 2]);
    }
    let after = both(&table, net(0.02, 0.), e(0., 0.02));
    near(after.gap.mean, 0.005);
    assert!(after.gap.var < before.gap.var);
    for bag in 8..=86 {
        assert!((0.5..=0.8).contains(&net_share(bag)));
    }
}

/// Without an end there is always a next piece of work, and it goes where it
/// tells most: another way shows the leader worse than its plain worlds say,
/// a move nobody had looked at turns out best, every way gets a look and the
/// next step of one opens, and the errors go on shrinking.
#[test]
fn there_is_always_work_and_it_finds_what_the_plain_way_misses() {
    use super::endless::Desk;
    let action = |a: usize| Action::Exchange(std::array::from_fn(|t| u8::from(t == a)));
    let known_moves = [0.53, 0.515, 0.40];
    let unseen_best = 0.56;
    let lines = known_moves.iter().enumerate().map(|(a, &win)| Line {
        action: action(a), score: 0, leave: [0; 27], equity: 0., worlds: 100, win, win_se: 0.03, gap_se: 0.02, spread: 0., spread_se: 5.,
        endgames: 0, proved: 0, exact: false, win_exact: false, spread_exact: false, no_better: false, depth: 0, pv: Vec::new(), plies: Vec::new(),
    }).collect();
    let opening = Report {
        phase: Phase::Midgame, level: 0, plies: 4, node_cap: 0, lines, work: 0, nodes: 0, elapsed: Duration::ZERO, done: false,
        reach: Reach::default(), complete_field: false, stop: None, rack_approximate: false, belief_impossible: false, summary: None,
    };
    let settings = Settings {
        opening: &opening, multipv: 2, matched: &[], seed: 1, depth: 4, reply: policy(40).1, batch: 128, valuation: Valuation::ModelWithEmptyLeaves, start: Instant::now(),
    };
    let mut known = Known {
        table: Table::new(Vec::new(), true, 40), settings: &settings, lines: Vec::new(), field: Vec::new(), at: HashMap::new(), cpu: None,
        rack: std::array::from_fn(|t| u8::from(t < 7)), now: 0., impossible: false,
    };
    for l in &opening.lines {
        known.hear(l.clone());
    }
    let unseen = (3..7).map(|a| Candidate { action: action(a), score: 0, prior: -2. * a as f32, samples: 0, mean: 0. }).collect();
    let mut desk = Desk::new(known, unseen, [4, 2, 4, 4]);
    let toy = Toy { truth: vec![0.; 27], shared: 0.3, own: 0.08 };
    let mut seen = Vec::new();
    for turn in 1..=3000 {
        let (layer, job) = desk.take().expect("always something to do");
        let way = desk.known.table.layers[layer].way;
        let rows: Vec<[f64; 2]> = (job.from..job.from + job.worlds).flat_map(|w| job.arms.iter().map(move |&a| (w, a))).map(|(w, a)| {
            let tile = desk.known.field[a].action.consumed().iter().position(|&n| n > 0).unwrap();
            let luck = toy.value(layer as u64, tile, w);
            [match way {
                Way::Plain => luck + known_moves.get(tile).copied().unwrap_or(if tile == 5 { unseen_best } else { 0.45 }),
                Way::Views => 0.3 * luck - if tile == 0 { 0.03 } else { 0. },
                _ => 0.3 * luck,
            }, 0.]
        }).collect();
        desk.known.table.layers[layer].spent += rows.len() as f64 * 1e-3;
        desk.known.table.layers[layer].rows += (rows.len() * way.rows(4, 2, 4, 4)) as u64;
        desk.known.table.add(layer, &job, &rows, &vec![[1.; 2]; job.worlds as usize]);
        if turn % 1000 == 0 {
            let r = desk.known.report(None);
            seen.push((r.lines[0].worlds, r.lines[0].win_se, r.plies));
        }
    }
    let r = desk.known.report(None);
    let order: Vec<Action> = r.lines.iter().map(|l| l.action).collect();
    eprintln!("{seen:?} {:?}", r.lines.iter().map(|l| (l.win, l.gap_se, l.worlds)).collect::<Vec<_>>());
    assert_eq!(order[..3], [action(5), action(1), action(0)]);
    assert!((r.lines[0].win - r.lines[1].win - 0.045).abs() < 4. * r.lines[1].gap_se);
    assert_eq!(r.lines.len(), 7, "every move is in the run");
    // What it learns of the ways' sizes can raise an error a little on the way.
    assert!(seen.windows(2).all(|w| w[1].0 > w[0].0) && seen[2].1 < seen[0].1, "{seen:?}");
    assert!(r.lines[6].worlds * 3 < r.lines[0].worlds, "most of the work goes to the choice");
    let table = &desk.known.table;
    // What was read before and kept is what the blocks say now.
    for l in &table.layers {
        for (a, q) in (0..7).flat_map(|a| [(a, MP), (a, SPREAD)]) {
            for (one, other) in [(a, None), (table.lead, Some(a)), (1, Some(a))] {
                let of = |s: Option<Sight>| s.map(|s| (s.of.mean, s.of.var, s.each, s.worlds));
                assert_eq!(of(l.sees(1, one, other, q)), of(l.reads(1, one, other, q)), "{:?}, {one} and {other:?}", l.way);
            }
        }
    }
    assert!(r.plies > 4 && table.layers.iter().all(|l| l.arms[table.lead].n > 0 || l.rollouts == 0));
    assert!(table.layers.len() > 6 && table.layers[..6].iter().all(|l| l.rollouts > 0));
}

/// The lines of the part without an end, with the native value for every net.
/// The plain way is the first part's own rollout. Another way says how far it
/// moves that value: not at all when every side of the net says the same, by
/// the shift's share when the mirrored board says more, by the deeper
/// rollout's own difference two plies on, and not at all when the replies
/// compared are the same ones. And a world is a world: any pieces of a wave,
/// on any number of threads, give the same.
#[test]
#[ignore = "requires CRAB_KWG and CRAB_KLV English NWL23"]
fn every_way_moves_the_plain_value_by_what_it_should() {
    use super::super::reply::lines::Lines;
    let (kwg, klv) = nwl23();
    for bags in [45..=60, 16..=25, 8..=12] {
        // Far from level, so that a value seen from the wrong side shows.
        let mut view = root(&kwg, &klv, bags.clone(), |_| true);
        view.scores[0] = view.scores[1] + 40;
        let bag = count(&view.unseen) - view.opponent_rack_size;
        let (depth, reply) = policy(bag);
        let (opening, deals) = (open(&kwg, &klv, &view, 5, 8), Deals { draw: None, weigher: None, refill: false });
        let settings = |depth: usize| Settings { opening: &opening, multipv: 1, matched: &[], seed: 1, depth, reply, batch: 128, valuation: Valuation::ModelWithEmptyLeaves, start: Instant::now() };
        let field: Vec<Candidate> = opening.lines.iter().map(|l| Candidate { action: l.action, score: l.score, prior: 0., samples: 0, mean: 0. }).collect();
        let dealt: Vec<_> = (5..45).map(|w| deals.world(&view, 77, 0, w, 1).deals[0]).collect();
        let stop = AtomicBool::new(false);
        let encode = |l: Leaf<'_, '_>| l.native_mp;
        let play = |way: Way, arms: &[Candidate], dealt: &[(Rack, DrawBag, u64)], threads: usize, shift: f32| {
            let workers = rayon::ThreadPoolBuilder::new().num_threads(threads).build().unwrap();
            // Away from the nearer end: a net's value is a chance.
            let mirror = |l: Leaf<'_, '_>| if l.native_mp < 0.5 { l.native_mp + shift } else { l.native_mp - shift };
            let lines = Lines {
                kwg: &kwg, klv: &klv, view: &view, exchanges: [0; 2], first: reply.width_at(2, bag), later: reply.width_at(3, bag), depth,
                encode: &encode, mirror: &mirror, two_nets: true, both: bag < 15, workers: &workers, stop: &stop, until: far(),
            };
            let ask = |_: bool, rows: Vec<f32>| Some(rows);
            lines.play(&ask, way, arms, dealt).unwrap().unwrap().pop().unwrap()
        };
        let shipped = |depth: usize| {
            let workers = rayon::ThreadPoolBuilder::new().num_threads(3).build().unwrap();
            let settings = settings(depth);
            let rollouts = Rollouts { kwg: &kwg, klv: &klv, view: &view, settings: &settings, deals: &deals, control: None, salt: 77, workers: &workers };
            let mut slots = Slots::with_slots(super::super::sim_device::SimDevice::new(0), 2, true).unwrap();
            rollouts.play(&field, 5, 40, far(), &mut slots, &encode).unwrap().unwrap().values
        };
        let near = |x: f64, y: f64, what: &str| assert!((x - y).abs() < 1e-6, "bag {bag}, {what}: {x}, not {y}");
        let (plain, on) = (shipped(depth), shipped(depth + 2));
        for (x, y) in play(Way::Plain, &field, &dealt, 3, 0.).1.iter().zip(&plain) {
            near(x[MP], y[MP], "plain");
            assert!((x[SPREAD] - y[SPREAD]).abs() < 1e-3, "{x:?}, not {y:?}");
        }
        let changed = |rows: &[[f64; 2]]| rows.iter().filter(|x| x[MP].abs() > 1e-6).count();
        // A bag that can run out within the line has the curve's word too.
        if bag > 40 {
            assert_eq!(changed(&play(Way::Views, &field, &dealt, 3, 0.).1), 0);
            let moved = play(Way::Views, &field, &dealt, 3, 0.1).1;
            assert!(moved.iter().all(|x| (x[MP].abs() - 0.05).abs() < 1e-6), "{moved:?}");
            for (i, x) in play(Way::Longer(depth + 2), &field, &dealt, 3, 0.).1.iter().enumerate() {
                near(x[MP], on[i][MP] - plain[i][MP], "two plies on");
                assert!((x[SPREAD] - on[i][SPREAD] + plain[i][SPREAD]).abs() < 1e-3, "{x:?}");
            }
            assert_eq!(changed(&play(Way::Wider(4), &field, &dealt, 3, 0.).1), 0, "the plain way's own widths");
        }
        let mut told = Vec::new();
        for way in [Way::Views, Way::Longer(depth + 2), Way::Longer(depth + 4), Way::Wider(8), Way::Wider(16), Way::Thought(0), Way::Thought(1), Way::Solved(1), Way::Solved(2)] {
            let (its, together) = play(way, &field, &dealt, 3, 0.02);
            assert_eq!((its, together.len()), (way, dealt.len() * field.len()));
            for (a, arm) in field.iter().enumerate() {
                let mut alone = play(way, std::slice::from_ref(arm), &dealt[..4], 1, 0.02).1;
                alone.extend(play(way, std::slice::from_ref(arm), &dealt[4..9], 2, 0.02).1);
                for (w, x) in alone.iter().enumerate() {
                    assert_eq!(x.map(f64::to_bits), together[w * field.len() + a].map(f64::to_bits), "bag {bag}, {way:?}, move {a}, world {w}");
                }
            }
            let n = changed(&together);
            // A way changes values up and down. Seen from the wrong side it
            // would find the lead of 40 twice over, always the same way.
            let mean = |q: usize| {
                let worlds: Vec<f64> = together.chunks(field.len()).map(|w| w.iter().map(|x| x[q]).sum::<f64>() / field.len() as f64).collect();
                let m = worlds.iter().sum::<f64>() / worlds.len() as f64;
                (m, (worlds.iter().map(|x| (x - m).powi(2)).sum::<f64>()).sqrt() / worlds.len() as f64)
            };
            let (mp, spread) = (mean(MP), mean(SPREAD));
            told.push((way, n, mp, spread));
            assert!(together.iter().all(|x| x[MP].abs() <= 1.) && mp.0.abs() < 0.1 + 4. * mp.1 && spread.0.abs() < 15. + 4. * spread.1, "{told:.3?}");
        }
        eprintln!("bag {bag}, of {} rollouts: {told:.3?}", dealt.len() * field.len());
        assert!(told.iter().any(|t| matches!(t.0, Way::Thought(_)) && t.1 > 0) && told.iter().any(|t| matches!(t.0, Way::Wider(_)) && t.1 > 0));
        if bag < 15 {
            assert!(told.iter().any(|t| matches!(t.0, Way::Solved(_)) && t.1 > 0), "no ending was solved");
        }
    }
}
