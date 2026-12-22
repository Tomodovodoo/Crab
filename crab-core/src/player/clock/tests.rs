use super::*;

const fn ms(ms: u64) -> Duration {
    Duration::from_millis(ms)
}

fn at(bag: usize, spread: i32) -> Situation {
    Situation { bag, rack: 7, spread }
}

/// Clocks from half a millisecond to 25 minutes, each about a tenth longer.
fn clocks() -> impl Iterator<Item = Duration> {
    std::iter::successors(Some(0.0005f64), |s| Some(s * 1.1)).take_while(|&s| s < 1500.).map(Duration::from_secs_f64)
}

#[test]
fn every_state_gets_some_time_and_never_more_than_it_has() {
    for remaining in clocks() {
        for increment in [0, 1, 100, 5_000].map(ms) {
            for clock in [Clock::game(remaining, increment), Clock::game(remaining, increment).started_at(ms(1_500_000))] {
                for bag in 0..=93 {
                    for spread in [0, 60, -60, 500] {
                        for rack in [1, 7] {
                            let grant = clock.grant(Situation { bag, rack, spread });
                            let state = format!("{clock:?}, bag {bag}, rack {rack}, spread {spread}: {grant:?}");
                            assert!(grant.target >= LEAST && grant.target <= grant.hard, "{state}");
                            assert!(grant.hard < remaining, "{state}");
                            assert!(remaining < ms(500) || clock.initial.is_some() || grant.hard <= remaining - 2 * OVERHEAD, "{state}");
                        }
                    }
                }
            }
        }
    }
    let fallen = Clock::game(Duration::ZERO, Duration::ZERO).started_at(ms(60_000)).grant(at(3, 0));
    assert_eq!((fallen.target, fallen.hard), (LEAST, LEAST));
}

#[test]
fn neighbouring_states_get_neighbouring_grants() {
    for increment in [ms(0), ms(2_000)] {
        for remaining in clocks().filter(|&r| r > ms(100)) {
            let grant = |remaining, bag, spread| Clock::game(remaining, increment).grant(at(bag, spread));
            for bag in 0..93 {
                let (a, b) = (grant(remaining, bag, 0), grant(remaining, bag + 1, 0));
                for (a, b) in [(a.target, b.target), (a.hard, b.hard)] {
                    let step = a.as_secs_f64() / b.as_secs_f64();
                    assert!((0.7..1.45).contains(&step), "{remaining:?}, bag {bag} to {}: {a:?}, {b:?}", bag + 1);
                }
                let more = grant(remaining.mul_f64(1.01), bag, 0);
                assert!(more.target >= a.target && more.hard >= a.hard, "{remaining:?}, bag {bag}");
                assert!(more.target <= a.target.mul_f64(1.07), "{remaining:?}, bag {bag}");
            }
        }
    }
}

#[test]
fn a_decided_position_gets_less_than_a_live_one() {
    for bag in 0..=86 {
        let clock = Clock::game(ms(30_000), Duration::ZERO);
        let grants = [0, 50, 100, 200, 400].map(|spread| [clock.grant(at(bag, spread)), clock.grant(at(bag, -spread))]);
        for [ahead, behind] in grants {
            assert_eq!(ahead, behind);
        }
        for pair in grants.windows(2) {
            assert!(pair[1][0].target <= pair[0][0].target && pair[1][0].hard <= pair[0][0].hard);
        }
        assert!(grants[4][0].hard < grants[0][0].target, "bag {bag}");
        assert!(grants[4][0].target * 6 > grants[0][0].target, "bag {bag}");
    }
}

#[test]
fn a_fixed_time_per_move_is_spent_on_the_move() {
    for (time, grant) in [(20, 15), (100, 75), (1_000, 900), (10_000, 9_900), (3_600_000, 3_599_900)] {
        for bag in [0, 3, 50, 86] {
            for spread in [0, 300] {
                let g = Clock::per_move(ms(time)).grant(at(bag, spread));
                assert_eq!((g.target, g.hard), (ms(grant), ms(grant)));
            }
        }
    }
    // An interface that cuts a late search itself needs less.
    assert_eq!(Clock::per_move(ms(1_000)).with_overhead(ms(20)).grant(at(50, 0)).target, ms(980));
    // A cap binds a game clock only where the clock allows more.
    let clock = Clock::game(ms(60_000), Duration::ZERO);
    assert_eq!(clock.capped(Some(ms(400))).grant(at(86, 0)).target, ms(300));
    assert_eq!(clock.capped(Some(ms(50_000))).grant(at(86, 0)), clock.grant(at(86, 0)));
    // No clock overflows.
    let endless = Clock::per_move(Duration::MAX).grant(at(86, 0)).starting(Instant::now());
    assert!(endless.target > Instant::now() + ms(3_600_000) && endless.hard >= endless.target);
}

#[test]
fn an_increment_is_spent_as_it_comes() {
    // With five seconds a move and almost nothing banked, a turn uses what it has.
    let low = Clock::game(ms(5_000), ms(5_000)).grant(at(50, 0));
    assert!(low.target > ms(2_000), "{low:?}");
    // The same clock without one has eight more turns to pay for.
    assert!(Clock::game(ms(5_000), Duration::ZERO).grant(at(50, 0)).target < ms(500));
}

/// One recorded turn: bag, rack, spread, and the share of its grant it used.
type Played = (Situation, f64);

/// The 768 player's games of the 15 December speed match (384 games).
fn recorded() -> Vec<Vec<Played>> {
    let games: Vec<Vec<Played>> = include_str!("games.txt").lines().map(|line| line.split(' ').map(|turn| {
        let v: Vec<i32> = turn.split(',').map(|x| x.parse().unwrap()).collect();
        (Situation { bag: v[0] as usize, rack: v[1] as usize, spread: v[2] }, f64::from(v[3]) / 100.)
    }).collect()).collect();
    assert_eq!((games.len(), games.iter().map(Vec::len).sum::<usize>()), (768, 9_374));
    games
}

/// Games that run far longer than any recorded one: two tiles a turn, a long
/// run of exchanges, and a bag that stays at two and then at one.
fn long() -> Vec<Vec<Played>> {
    let turn = |bag, rack| (Situation { bag, rack, spread: 0 }, 1.);
    let last = || (1..=7).rev().map(|rack| turn(0, rack));
    let bags = |bags: Vec<usize>| bags.into_iter().map(|bag| turn(bag, 7)).chain(last()).collect();
    vec![
        bags((1..=43).rev().map(|n| 2 * n).collect()),
        bags([86; 8].into_iter().chain((1..=11).rev().map(|n| 7 * n)).collect()),
        bags((1..=14).rev().map(|n| 6 * n).chain([2; 6]).chain([1; 6]).collect()),
    ]
}

/// How late turns came back, in milliseconds at these quantiles.
const QUANTILES: [f64; 6] = [0., 0.5, 0.9, 0.95, 0.99, 1.];
/// The speed match at bags 8 and up, 2 to 7, and below. Bags 0 and 1 were never
/// late there.
const QUIET: [[f64; 6]; 3] = [MIDGAME, LATE_BAG, [0.; 6]];
const MIDGAME: [f64; 6] = [0., 0.1, 4.7, 5.8, 7.3, 12.7];
const LATE_BAG: [f64; 6] = [0., 0., 11.1, 24., 55.5, 79.1];
/// Six idle-priority threads on a machine that was busy elsewhere.
const LOADED: [f64; 6] = [0., 31., 240., 373., 595., 1159.];

struct Random(u64);

impl Random {
    fn next(&mut self) -> f64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let z = (self.0 ^ self.0 >> 30).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        let z = (z ^ z >> 27).wrapping_mul(0x94d0_49bb_1331_11eb);
        ((z ^ z >> 31) >> 11) as f64 / (1u64 << 53) as f64
    }

    fn late(&mut self, by: [f64; 6]) -> f64 {
        let u = self.next();
        let i = QUANTILES.partition_point(|&q| q <= u).min(5);
        by[i - 1] + (by[i] - by[i - 1]) * (u - QUANTILES[i - 1]) / (QUANTILES[i] - QUANTILES[i - 1])
    }
}

/// How a simulated turn uses its grant.
#[derive(Clone, Copy, Debug)]
enum Use {
    /// The share the turn used in the match. Bags 1 to 4 take the target, as a
    /// solver that has not finished does.
    AsPlayed,
    Target,
    Hard,
}

#[derive(Default)]
struct Told {
    forfeits: usize,
    /// The smallest target of a turn with tiles in the bag and of one without,
    /// in seconds.
    least: [f64; 2],
    /// Seconds used and granted by band, and turns.
    bands: [(f64, Vec<f64>, usize); 6],
    unused: Vec<f64>,
}

const BANDS: [&str; 6] = ["31+", "15-30", "8-14", "5-7", "1-4", "0"];

fn band(bag: usize) -> usize {
    match bag {
        31.. => 0,
        15.. => 1,
        8.. => 2,
        5.. => 3,
        1.. => 4,
        0 => 5,
    }
}

fn play(games: &[Vec<Played>], clock: (u64, u64), known: bool, by: Use, late: [[f64; 6]; 3]) -> Told {
    let (initial, increment) = (ms(clock.0), ms(clock.1));
    let mut random = Random(clock.0 ^ clock.1 << 32);
    let mut told = Told { least: [f64::INFINITY; 2], ..Told::default() };
    for game in games {
        let mut left = initial;
        for &(now, used) in game {
            let clock = Clock::game(left, increment);
            let grant = if known { clock.started_at(initial) } else { clock }.grant(now);
            let least = &mut told.least[usize::from(now.bag == 0)];
            *least = least.min(grant.target.as_secs_f64());
            let time = match by {
                Use::AsPlayed if !(1..=4).contains(&now.bag) => grant.target.mul_f64(used),
                Use::Target | Use::AsPlayed => grant.target,
                Use::Hard => grant.hard,
            };
            // Two milliseconds for the pipe, and the return itself.
            let time = time + Duration::from_secs_f64((2. + random.late(late[usize::from(now.bag < 8) + usize::from(now.bag < 2)])) / 1e3);
            let entry = &mut told.bands[band(now.bag)];
            entry.0 += time.as_secs_f64();
            entry.1.push(grant.target.as_secs_f64());
            entry.2 += 1;
            if time >= left {
                told.forfeits += 1;
                left = Duration::ZERO;
                break;
            }
            left = left - time + increment;
        }
        told.unused.push(left.as_secs_f64());
    }
    told
}

/// Clock and increment, in milliseconds.
const GAMES: [(u64, u64); 12] = [(500, 0), (500, 50), (1_000, 0), (1_000, 100), (3_000, 0), (5_000, 0), (5_000, 1_000),
    (15_000, 0), (60_000, 0), (60_000, 500), (300_000, 3_000), (1_500_000, 0)];

#[test]
fn no_recorded_game_is_lost_on_time_and_hardly_a_made_up_one() {
    let (recorded, long) = (recorded(), std::iter::repeat_with(long).take(20).flatten().collect::<Vec<_>>());
    for clock in GAMES {
        for by in [Use::AsPlayed, Use::Target, Use::Hard] {
            for known in [true, false] {
                // The recorded games also stand a solver at bags 0 and 1 that
                // is as late as the one at bags 2 to 7. Three late returns in
                // the last dozen turns of a made-up game can use up the reserve
                // of a clock of 5 s or less: 1 game in 600 over ten streams.
                let allowed = usize::from(clock.0 <= 5_000);
                for (games, late, most) in [(&recorded, [MIDGAME, LATE_BAG, LATE_BAG], 0), (&long, QUIET, allowed)] {
                    let lost = play(games, clock, known, by, late).forfeits;
                    assert!(lost <= most, "{clock:?}, {by:?}, start known {known}: {lost} of {} games", games.len());
                }
            }
            // An overloaded machine takes over a second on some turns, which a
            // game of a minute or more can carry.
            if clock.0 >= 60_000 {
                assert_eq!(play(&recorded, clock, true, by, [LOADED; 3]).forfeits, 0, "{clock:?}, {by:?}, loaded");
            }
        }
    }
}

#[test]
fn no_turn_is_starved_and_the_clock_is_spent() {
    let recorded = recorded();
    for clock in GAMES {
        for by in [Use::AsPlayed, Use::Target, Use::Hard] {
            let told = play(&recorded, clock, true, by, QUIET);
            let mut unused = told.unused.clone();
            unused.sort_by(f64::total_cmp);
            let of_clock = unused[384] / clock.0 as f64 * 1e3;
            if clock.0 >= 3_000 && !matches!(by, Use::Hard) {
                // Half of the recorded empty-bag turns were proved in 2.4 ms.
                let [drawing, empty] = told.least.map(|s| s * 1e3);
                assert!(drawing > clock.0 as f64 / 100. && empty > 5., "{clock:?}, {by:?}: a turn got {drawing} or {empty} ms");
                let most = if matches!(by, Use::Target) { 0.15 } else { 0.35 };
                assert!(clock.1 > 0 || of_clock < most, "{clock:?}, {by:?}: {of_clock} unused");
            }
            let line: Vec<String> = told.bands.iter().zip(BANDS).map(|((used, targets, turns), name)| {
                let mut targets = targets.clone();
                targets.sort_by(f64::total_cmp);
                format!("{name} {:.4} ({:.4})", targets[turns / 2], used / 768.)
            }).collect();
            println!("{:>7}+{:<4} {by:<8?} median target (used a game): {}; median unused {:.0}%, least {:.1?} ms",
                clock.0, clock.1, line.join(", "), of_clock * 100., told.least.map(|s| s * 1e3));
        }
    }
}
