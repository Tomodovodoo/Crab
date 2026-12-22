//! What a turn does with its clock: the hybrid's grants, an expired or short
//! turn at a low bag, and when a bag-one move comes back. A two-word lexicon
//! stands in for NWL23, so these run anywhere.
use super::*;
use std::{collections::BTreeMap, path::PathBuf, sync::Mutex};

const MINUTE: Duration = Duration::from_secs(60);

/// The hybrid's schedule as it was before it was scaled, for a 60-second clock.
fn sixty(remaining: Duration, bag: usize) -> Duration {
    let available = remaining.saturating_sub(Duration::from_secs(8));
    let (lower, stride, reserve, cap) = match bag {
        31.. => (31, 8, 41, 3750),
        15..=30 => (15, 8, 31, 6000),
        8..=14 => (8, 7, 21, 10000),
        _ => return (available * 4 / 5).min(Duration::from_secs(13)),
    };
    let visits = 1 + (bag - lower) / stride;
    let share = remaining.saturating_sub(Duration::from_secs(reserve)) / visits as u32;
    share.max(Duration::from_millis(1500)).min(Duration::from_millis(cap)).min(available / 3)
}

#[test]
fn sixty_second_grants_are_unchanged_down_to_ten_seconds_left() {
    for bag in 2..=86 {
        for us in (1..=60_000_000u64).step_by(7_003) {
            let remaining = Duration::from_nanos(us * 1000 + us % 1000).min(MINUTE);
            let (old, new) = (sixty(remaining, bag), hybrid_grant(remaining, MINUTE, bag));
            assert!(new > Duration::ZERO && new <= remaining, "bag {bag}, {remaining:?} left: {new:?}");
            if remaining >= Duration::from_secs(10) {
                assert_eq!(new, old, "bag {bag}, {remaining:?} left");
            } else {
                // The old schedule fell to nothing between 10 and 8 seconds.
                assert!(new >= old && new >= remaining / 19, "bag {bag}, {remaining:?} left: {new:?}, was {old:?}");
            }
        }
    }
}

/// `remaining_ns bag grant_us` of hybrid turns the pinned executor recorded:
/// the first pair of each part of a 384-game 60-second match, and the
/// lowest clock of its 384 games in each bag band.
#[test]
fn recorded_sixty_second_turns_get_the_grants_they_had() {
    let mut turns = 0;
    for line in include_str!("../../fixtures/hybrid-clocks.txt").lines() {
        let v: Vec<u64> = line.split(' ').map(|x| x.parse().unwrap()).collect();
        let grant = hybrid_grant(Duration::from_nanos(v[0]), MINUTE, v[1] as usize);
        assert_eq!(grant.as_micros(), u128::from(v[2]), "{line}");
        turns += 1;
    }
    assert_eq!(turns, 118);
}

#[test]
#[ignore = "set CRAB_CLOCK_GAMES to a finished 60-second match folder"]
fn every_recorded_game_gets_the_grants_it_had() -> Result<()> {
    let mut turns = 0;
    for chunk in fs::read_dir(std::env::var("CRAB_CLOCK_GAMES")?)? {
        let chunk = chunk?.path();
        for pair in 0..32 {
            for leg in 0..2 {
                let calls = chunk.join(format!("pair-{pair:03}.bridge/leg-{leg}.jsonl"));
                for line in fs::read_to_string(calls).unwrap_or_default().lines() {
                    let call: serde_json::Value = serde_json::from_str(line)?;
                    let n = |k: &str| call[k].as_u64().ok_or_else(|| anyhow!("missing {k}"));
                    if n("bag")? >= 2 {
                        let grant = hybrid_grant(Duration::from_nanos(n("remaining_ns")?), MINUTE, n("bag")? as usize);
                        assert_eq!(grant.as_micros(), u128::from(n("grant_us")?), "{line}");
                        turns += 1;
                    }
                }
            }
        }
    }
    assert_eq!(turns, 4003);
    Ok(())
}

#[test]
fn every_clock_plays_the_sixty_second_schedule_to_scale() {
    for seconds in [1u32, 5, 8, 12, 25, 300, 600, 1500] {
        let clock = Duration::from_secs(seconds.into());
        for bag in 2..=86 {
            for k in 1..=600 {
                let grant = hybrid_grant(clock * k / 600, clock, bag);
                let scaled = hybrid_grant(MINUTE * k / 600, MINUTE, bag) * seconds / 60;
                assert!(grant > Duration::ZERO && grant.abs_diff(scaled) < Duration::from_micros(1),
                    "{seconds} s, bag {bag}, {k}/600 left: {grant:?}, not {scaled:?}");
            }
        }
    }
}

#[test]
fn the_bag_one_margin_shrinks_on_a_short_turn() {
    let margin = |ms| {
        let deadline = Instant::now() + Duration::from_millis(ms);
        deadline - bag_one_search_deadline(deadline)
    };
    // Room for a slow machine between the two readings of the clock.
    assert_eq!(margin(2000), Duration::from_millis(200));
    assert!((Duration::from_millis(30)..=Duration::from_millis(50)).contains(&margin(200)));
    let past = Instant::now();
    assert_eq!(bag_one_search_deadline(past), past);
}

/// NWL23's place taken by CAT and CATS, and a leave table that knows one
/// leave: a lone A costs 50 points. Written where a session looks for them.
pub(crate) struct Tiny(tempfile::TempDir);

impl Tiny {
    pub(crate) fn new() -> Self {
        let dir = tempfile::tempdir().unwrap();
        fs::create_dir(dir.path().join("lexica")).unwrap();
        fs::write(dir.path().join("lexica/TINY.kwg"), bytes(&graph(&["CAT", "CATS"]))).unwrap();
        let leaves = [2, 1 | 1 << 22, 1 << 24 | 1 << 23 | 1 << 22, 1, (-50f32).to_bits()];
        fs::write(dir.path().join("lexica/TINY.klv2"), bytes(&leaves)).unwrap();
        Self(dir)
    }

    /// The `--data` folder.
    pub(crate) fn data(&self) -> &str {
        self.0.path().to_str().unwrap()
    }

    fn klv(&self) -> PathBuf {
        self.0.path().join("lexica/TINY.klv2")
    }

    fn kwg(&self) -> Kwg {
        Kwg::from_bytes(&fs::read(self.0.path().join("lexica/TINY.kwg")).unwrap()).unwrap()
    }

    /// crab-deep-v2's move on CAT across the centre with A and S to play,
    /// `bag` tiles left and `opponent` with the other player, all of them Vs.
    /// CATS is the only play, and it leaves the A.
    pub(crate) fn turn(&self, opponent: usize, bag: usize, time: Duration) -> String {
        let mut public = Public {
            board: [None; 225], scores: [0, 0], turn: 0, scoreless: 0, terminal: false, history: Vec::new(),
        };
        for (square, letter) in (7 * 15 + 6..).zip(*b"CAT") {
            public.board[square] = Some(crab_core::referee::Tile { letter: letter - b'A', blank: false });
        }
        let mut own = crab_core::Player { rack: [0; 27], private_history: Vec::new() };
        (own.rack[0], own.rack[18]) = (1, 1);
        let mut unseen = [0; 27];
        unseen[21] = (opponent + bag) as u8;
        let observation = Observation { public: &public, own: &own, unseen, opponent_rack_size: opponent, bag_size: bag };
        let player = crate::deep_variant("crab-deep-v2", &self.klv(), 2).unwrap().unwrap();
        player.choose(&self.kwg(), &observation, "mc", Instant::now() + time, 1)
    }
}

fn bytes(words: &[u32]) -> Vec<u8> {
    words.iter().flat_map(|w| w.to_le_bytes()).collect()
}

/// The word graph of `words`: every word split after each letter, its front
/// reversed and its back behind a separator.
fn graph(words: &[&str]) -> Vec<u32> {
    fn append(nodes: &mut Vec<u32>, paths: &[Vec<u8>]) -> u32 {
        let mut edges = BTreeMap::<u8, Vec<Vec<u8>>>::new();
        for path in paths {
            if let Some((&letter, rest)) = path.split_first() {
                edges.entry(letter).or_default().push(rest.to_vec());
            }
        }
        if edges.is_empty() {
            return 0;
        }
        let (start, end) = (nodes.len(), nodes.len() + edges.len());
        nodes.resize(end, 0);
        for (i, (letter, rest)) in (start..end).zip(edges) {
            let child = append(nodes, &rest);
            nodes[i] = u32::from(letter) << 24
                | u32::from(rest.iter().any(Vec::is_empty)) << 23
                | u32::from(i + 1 == end) << 22
                | child;
        }
        start as u32
    }
    let mut paths = Vec::new();
    for word in words {
        let letters: Vec<u8> = word.bytes().map(|c| c - b'A' + 1).collect();
        for split in 1..=letters.len() {
            let mut path: Vec<u8> = letters[..split].iter().rev().copied().collect();
            if split < letters.len() {
                path.push(0);
                path.extend(&letters[split..]);
            }
            paths.push(path);
        }
    }
    let mut nodes = vec![0, 0];
    nodes[1] = append(&mut nodes, &paths);
    nodes
}

#[test]
fn an_expired_low_bag_turn_plays_its_best_static_move() {
    let tiny = Tiny::new();
    for bag in 2..=6 {
        // The pass leads the static ranking here: CATS scores 6 and leaves
        // the A. It is still no answer for a turn that could not search.
        let row = tiny.turn(7, bag, Duration::ZERO);
        assert!(row.starts_with("8J S 6 [") && row.contains("fallback=expired"), "bag {bag}: {row}");
    }
}

/// Bag-one tables freed so far. A test that holds the lock holds them back.
static RELEASED: Mutex<usize> = Mutex::new(0);

pub(super) fn releasing() {
    *RELEASED.lock().unwrap_or_else(|p| p.into_inner()) += 1;
}

#[test]
fn a_bag_one_move_does_not_wait_for_its_table_to_be_freed() {
    let released = RELEASED.lock().unwrap_or_else(|p| p.into_inner());
    let before = *released;
    // With the release held back, only a move that does not wait for it returns.
    let row = Tiny::new().turn(1, 1, Duration::from_secs(1));
    assert!(row.contains("guard-us="), "the guard made no table: {row}");
    drop(released);
    let until = Instant::now() + Duration::from_secs(30);
    while *RELEASED.lock().unwrap_or_else(|p| p.into_inner()) == before {
        assert!(Instant::now() < until, "the table was never freed");
        std::thread::sleep(Duration::from_millis(1));
    }
}

#[test]
fn a_short_bag_one_turn_still_searches() {
    // 200 ms was the whole margin, so such a turn valued nothing.
    let row = Tiny::new().turn(1, 1, Duration::from_millis(200));
    assert!(row.contains(" nominee-mp=Some("), "{row}");
}
