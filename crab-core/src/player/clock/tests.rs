use super::*;

const fn ms(ms: u64) -> Duration {
    Duration::from_millis(ms)
}

fn at(bag: usize) -> Situation {
    Situation { bag, rack: 7 }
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
                    for rack in [1, 7] {
                        let grant = clock.grant(Situation { bag, rack });
                        let state = format!("{clock:?}, bag {bag}, rack {rack}: {grant:?}");
                        assert!(grant.target >= LEAST && grant.target <= grant.hard, "{state}");
                        assert!(grant.hard < remaining, "{state}");
                        assert!(remaining < ms(500) || clock.initial.is_some() || grant.hard <= remaining - 2 * OVERHEAD, "{state}");
                    }
                }
            }
        }
    }
    let fallen = Clock::game(Duration::ZERO, Duration::ZERO).started_at(ms(60_000)).grant(at(3));
    assert_eq!((fallen.target, fallen.hard), (LEAST, LEAST));
}

#[test]
fn neighbouring_states_get_neighbouring_grants() {
    for increment in [ms(0), ms(2_000)] {
        for remaining in clocks().filter(|&r| r > ms(100)) {
            let grant = |remaining, bag| Clock::game(remaining, increment).grant(at(bag));
            for bag in 0..93 {
                let (a, b) = (grant(remaining, bag), grant(remaining, bag + 1));
                for (a, b) in [(a.target, b.target), (a.hard, b.hard)] {
                    let step = a.as_secs_f64() / b.as_secs_f64();
                    assert!((0.7..1.45).contains(&step), "{remaining:?}, bag {bag} to {}: {a:?}, {b:?}", bag + 1);
                }
                let more = grant(remaining.mul_f64(1.01), bag);
                assert!(more.target >= a.target && more.hard >= a.hard, "{remaining:?}, bag {bag}");
                assert!(more.target <= a.target.mul_f64(1.07), "{remaining:?}, bag {bag}");
            }
        }
    }
}

#[test]
fn little_is_kept_for_turns_that_end_by_themselves() {
    // The first turn with the bag empty can count on this much after the last
    // one with tiles in it, beside the reserve: enough for 19 results in 20,
    // and no more than it is likely to use.
    for (left, least, most) in [(1_000, 50, 120), (10_000, 250, 700), (60_000, 700, 2_000), (600_000, 2_000, 8_000), (3_600_000, 5_000, 20_000)] {
        for bag in 1..=4 {
            let clock = Clock::game(ms(left), Duration::ZERO);
            let kept = ms(left) - clock.grant(at(bag)).hard - (ms(left) / 20).clamp(2 * OVERHEAD, ms(2_000));
            assert!(kept > ms(least) && kept < ms(most), "{left} ms, bag {bag}: {kept:?} kept");
        }
    }
}

#[test]
fn a_fixed_time_per_move_is_spent_on_the_move() {
    for (time, grant) in [(20, 15), (100, 75), (1_000, 900), (10_000, 9_900), (3_600_000, 3_599_900)] {
        for bag in [0, 3, 50, 86] {
            let g = Clock::per_move(ms(time)).grant(at(bag));
            assert_eq!((g.target, g.hard), (ms(grant), ms(grant)));
        }
    }
    // An interface that cuts a late search itself needs less.
    assert_eq!(Clock::per_move(ms(1_000)).with_overhead(ms(20)).grant(at(50)).target, ms(980));
    // A cap binds a game clock only where the clock allows more.
    let clock = Clock::game(ms(60_000), Duration::ZERO);
    assert_eq!(clock.capped(Some(ms(400))).grant(at(86)).target, ms(300));
    assert_eq!(clock.capped(Some(ms(50_000))).grant(at(86)), clock.grant(at(86)));
    // No clock overflows.
    let endless = Clock::per_move(Duration::MAX).grant(at(86)).starting(Instant::now());
    assert!(endless.target > Instant::now() + ms(3_600_000) && endless.hard >= endless.target);
}

#[test]
fn an_increment_is_spent_as_it_comes() {
    // With five seconds a move and almost nothing banked, a turn uses what it has.
    let low = Clock::game(ms(5_000), ms(5_000)).grant(at(50));
    assert!(low.target > ms(2_000), "{low:?}");
    // The same clock without one has eight more turns to pay for.
    assert!(Clock::game(ms(5_000), Duration::ZERO).grant(at(50)).target < ms(500));
}

/// One recorded turn, and when it ended by itself: `None` where it still had
/// work at its limit.
type Played = (Situation, Option<Duration>);

/// The newer engine's side of 290 games at 60 seconds, 22 December 2026: bag,
/// rack, and the time by which the turn had ended by itself.
fn recorded() -> Vec<Vec<Played>> {
    let games: Vec<Vec<Played>> = include_str!("games.txt").lines().map(|line| line.split(' ').map(|turn| {
        let v: Vec<&str> = turn.split(',').collect();
        (Situation { bag: v[0].parse().unwrap(), rack: v[1].parse().unwrap() }, v[2].parse().ok().map(ms))
    }).collect()).collect();
    assert_eq!((games.len(), games.iter().map(Vec::len).sum::<usize>()), (290, 3_621));
    games
}

/// Games that run far longer than any recorded one: two tiles a turn, a long
/// run of exchanges, and a bag that stays at two and then at one.
fn long() -> Vec<Vec<Played>> {
    let turn = |bag, rack| (Situation { bag, rack }, None);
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
    /// Until it ended by itself in the match. Otherwise to the hard limit where
    /// a proof is open, at bags 0 to 4, and to the target above.
    AsPlayed,
    Target,
    Hard,
}

#[derive(Default)]
struct Told {
    forfeits: usize,
    /// The smallest target of a turn at 8 tiles and up while a fifth of the
    /// clock is left, at 1 to 7 and with an empty bag, in seconds.
    least: [f64; 3],
    /// Seconds used and granted by band, and turns.
    bands: [(f64, Vec<f64>, usize); 6],
    unused: Vec<f64>,
    /// `unused` of the games whose last turn with tiles in the bag still had
    /// work when its time was up.
    wasted: Vec<f64>,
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
    let mut told = Told { least: [f64::INFINITY; 3], ..Told::default() };
    for game in games {
        let (mut left, mut working) = (initial, false);
        for &(now, ended) in game {
            let clock = Clock::game(left, increment);
            let grant = if known { clock.started_at(initial) } else { clock }.grant(now);
            let least = &mut told.least[usize::from(now.bag < 8) + usize::from(now.bag == 0)];
            if now.bag < 8 || left > initial / 5 {
                *least = least.min(grant.target.as_secs_f64());
            }
            let time = match by {
                Use::AsPlayed => ended.unwrap_or(Duration::MAX).min(if now.bag <= 4 { grant.hard } else { grant.target }),
                Use::Target => grant.target,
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
            if now.bag > 0 {
                working = ended.is_none_or(|t| t > grant.target);
            }
            left = left - time + increment;
        }
        told.unused.push(left.as_secs_f64());
        if working {
            told.wasted.push(left.as_secs_f64());
        }
    }
    told
}

/// Clock and increment, in milliseconds.
const GAMES: [(u64, u64); 14] = [(500, 0), (500, 50), (1_000, 0), (1_000, 100), (3_000, 0), (5_000, 0), (5_000, 1_000),
    (10_000, 0), (15_000, 0), (60_000, 0), (60_000, 500), (300_000, 3_000), (600_000, 0), (3_600_000, 0)];

#[test]
fn no_recorded_game_is_lost_on_time_and_hardly_a_made_up_one() {
    let (recorded, long) = ([recorded(), recorded()].concat(), std::iter::repeat_with(long).take(20).flatten().collect::<Vec<_>>());
    for clock in GAMES {
        for by in [Use::AsPlayed, Use::Target, Use::Hard] {
            for known in [true, false] {
                // Three late returns in the last turns can use up the reserve of
                // a clock of 5 s or less: in a made-up game, or with a solver at
                // bags 0 and 1 that is as late as the one at bags 2 to 7.
                let allowed = usize::from(clock.0 <= 5_000);
                for (games, late, most) in [(&recorded, QUIET, 0), (&recorded, [MIDGAME, LATE_BAG, LATE_BAG], allowed), (&long, QUIET, allowed)] {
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
    let at = |of: &[f64], share: f64| {
        let mut of = of.to_vec();
        of.sort_by(f64::total_cmp);
        of[(share * (of.len() - 1) as f64) as usize]
    };
    for clock in GAMES {
        for by in [Use::AsPlayed, Use::Target, Use::Hard] {
            let told = play(&recorded, clock, true, by, QUIET);
            let seconds = clock.0 as f64 / 1e3;
            let of_clock = |of: &[f64], share| at(of, share) / seconds;
            let line: Vec<String> = told.bands.iter().zip(BANDS).map(|((used, targets, turns), name)| {
                format!("{name} {:.4} ({:.4})", at(targets, 0.5), used / *turns as f64)
            }).collect();
            println!("{:>7}+{:<4} {by:<8?} median target (used a turn): {}; unused {:.1}%, one in ten {:.1}%, with open work {:.1}%, least {:.1?} ms",
                clock.0, clock.1, line.join(", "), of_clock(&told.unused, 0.5) * 100., of_clock(&told.unused, 0.9) * 100., of_clock(&told.wasted, 0.5) * 100.,
                told.least.map(|s| s * 1e3));
            if clock.0 >= 3_000 && !matches!(by, Use::Hard) {
                // A second turn at 1 to 7 tiles, or after a first one with an empty
                // bag that ran on, gets what is left, and hardly ever needs it.
                let [open, late, empty] = told.least;
                assert!(open > 0.04 * seconds && late > (0.0005 * seconds).min(1.) && empty > 0.001, "{clock:?}, {by:?}: a turn got {:?} s", told.least);
            }
            if clock.1 == 0 && clock.0 >= 10_000 {
                // A search that still had work leaves the reserve and what the
                // empty bag turned out not to need.
                let [middle, most] = [0.5, 0.9].map(|share| of_clock(&told.wasted, share));
                assert!(middle < 0.07 && most < 0.2, "{clock:?}, {by:?}: {middle} and {most} unused beside open work");
                let [middle, most] = [0.5, 0.9].map(|share| of_clock(&told.unused, share));
                assert!(middle < 0.08 && most < 0.3, "{clock:?}, {by:?}: {middle} and {most} unused");
            }
        }
    }
}
