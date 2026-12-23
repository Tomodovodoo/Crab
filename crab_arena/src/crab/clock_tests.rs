//! What a turn does with its clock: an expired or short turn at a low bag, and
//! a game's record of it. A two-word lexicon
//! stands in for NWL23, so these run anywhere.
use super::*;
use std::{collections::BTreeMap, path::PathBuf};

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
    // The tests of a failing GPU swap the search of the whole process.
    let _serial = crate::cli::tests::serial();
    let tiny = Tiny::new();
    for bag in 1..=6 {
        // The pass leads the static ranking here: CATS scores 6 and leaves
        // the A. It is still no answer for a turn that could not search.
        let row = tiny.turn(7, bag, Duration::ZERO);
        assert!(row.starts_with("8J S 6 [") && row.contains("fallback=expired"), "bag {bag}: {row}");
    }
}

#[test]
fn a_game_keeps_its_clocks_and_replays_with_an_increment() -> Result<()> {
    // The tests of a failing GPU swap the search of the whole process.
    let _serial = crate::cli::tests::serial();
    let tiny = Tiny::new();
    let (clock, increments) = ([2_000_000_000u64, 1_500_000_000], [100_000_000u64, 0]);
    let text = |s: &str| s.to_string();
    let m: crate::Match = serde_json::from_value(serde_json::json!({
        "args": ["run", "out", "kwg", "5", "2000+100/1500", "crab-deep-v2", "klv", "crab-deep-v2", "klv", "data", "strong", "2"],
        "players": ["crab-deep-v2", "crab-deep-v2"], "builds_sha256": [text(""), text("")], "kwg_sha256": "", "seed": 5,
        "policy_seed": 7, "clock_ns": clock[0], "second_clock_ns": clock[1], "increment_ns": increments, "games": [],
    }))?;
    let engines = crate::Engines { exe: [tiny.klv(), tiny.klv()], data: tiny.data().into(), dir: tempfile::tempdir()? };
    for leg in 0..2 {
        let game = crate::game(&m, leg, &tiny.kwg(), Some(&engines), None)?;
        assert_eq!(game.expired_actor, None);
        assert!(game.turns.len() >= 6);
        let mut left = clock;
        for t in &game.turns {
            let grant = t.grant.as_ref().expect("a Crab turn records its grant");
            let hard = grant.hard_us.expect("and its hard limit");
            assert!(grant.source == "clock" && grant.us <= hard && hard * 1000 < left[t.actor], "{grant:?} of {left:?}");
            assert_eq!(t.budget_ms, Some((grant.us / 1000).max(1)));
            left[t.actor] = left[t.actor] - t.elapsed_ns + increments[t.actor];
        }
        // The replay goes by the record alone.
        crate::game(&m, leg, &tiny.kwg(), None, Some(&game))?;
    }
    Ok(())
}

#[test]
fn a_short_pre_endgame_turn_still_searches() {
    // The tests of a failing GPU swap the search of the whole process.
    let _serial = crate::cli::tests::serial();
    for bag in 1..=4 {
        // A full machine can take such a turn's 200 ms away: one in three is enough.
        let rows = [(); 3].map(|()| Tiny::new().turn(7, bag, Duration::from_millis(200)));
        // Passing out also wins on a board where nothing else plays.
        let searched = |row: &String| row.contains(" [search=pre-endgame win=1.0000") && !row.contains("passes=0");
        assert!(rows.iter().any(searched), "bag {bag}: {rows:?}");
    }
}
