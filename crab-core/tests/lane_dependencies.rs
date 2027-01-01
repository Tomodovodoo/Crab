//! Dirty-lane reuse against fresh full recomputation on every child board.
use crab_core::Rack;
use crab_core::lanes::{Regeneration, RootLanes, ScalarWalker, child_cells};
use crab_core::movegen::{Action, Kwg, Prepared, generate};
use std::collections::BTreeMap;

/// Builds an English KWG whose GADDAG holds `words`, as `Prepared` and `walk_lane` read it.
fn kwg(words: &[String]) -> Kwg {
    let mut trie: Vec<BTreeMap<u8, (usize, bool)>> = vec![BTreeMap::new()];
    for word in words {
        let w: Vec<u8> = word.bytes().map(|c| c - b'A' + 1).collect();
        for split in 1..=w.len() {
            let mut path: Vec<u8> = w[..split].iter().rev().copied().collect();
            if split < w.len() {
                path.push(0);
                path.extend(&w[split..]);
            }
            let mut node = 0;
            for (i, &c) in path.iter().enumerate() {
                let fresh = trie.len();
                let edge = trie[node].entry(c).or_insert((fresh, false));
                edge.1 |= i + 1 == path.len();
                node = edge.0;
                if node == fresh {
                    trie.push(BTreeMap::new());
                }
            }
        }
    }
    let mut start = vec![0usize; trie.len()];
    let mut cursor = 2;
    let mut order = vec![0];
    let mut i = 0;
    while i < order.len() {
        let t = order[i];
        i += 1;
        if !trie[t].is_empty() {
            start[t] = cursor;
            cursor += trie[t].len();
            order.extend(trie[t].values().map(|&(child, _)| child));
        }
    }
    let mut nodes = vec![0u32; cursor];
    nodes[1] = start[0] as u32;
    for t in order {
        let count = trie[t].len();
        for (j, (&c, &(child, accept))) in trie[t].iter().enumerate() {
            nodes[start[t] + j] = u32::from(c) << 24
                | u32::from(accept) << 23
                | u32::from(j + 1 == count) << 22
                | start[child] as u32;
        }
    }
    Kwg::from_bytes(
        &nodes
            .iter()
            .flat_map(|n| n.to_le_bytes())
            .collect::<Vec<_>>(),
    )
    .unwrap()
}

fn words(list: &[&str]) -> Vec<String> {
    list.iter().map(|w| w.to_string()).collect()
}

fn rack(tiles: &str) -> Rack {
    let mut r = [0; 27];
    for c in tiles.bytes() {
        r[if c == b'?' { 26 } else { usize::from(c - b'A') }] += 1;
    }
    r
}

/// Placement slots for (row, column, letter, blank) tiles.
fn place(tiles: &[(usize, usize, u8, bool)]) -> [u16; 7] {
    let mut slots = [0u16; 7];
    for (i, &(r, c, letter, blank)) in tiles.iter().enumerate() {
        slots[i] =
            ((r * 15 + c + 1) as u16) << 6 | u16::from(blank) << 5 | u16::from(letter - b'A');
    }
    slots[..tiles.len()].sort_unstable();
    slots
}

fn board(tiles: &[(usize, usize, u8)]) -> [u8; 225] {
    let mut b = [0; 225];
    for &(r, c, letter) in tiles {
        b[r * 15 + c] = letter - b'A' + 1;
    }
    b
}

#[test]
fn cached_windows_follow_the_dictionary_on_this_thread() {
    use crab_core::movegen::words::{best_out, top_k};
    let short = kwg(&words(&["AT", "CAT"]));
    let long = kwg(&words(&["AT", "CAT", "CATS"]));
    let mut b = board(&[(7, 7, b'A'), (7, 8, b'T')]);
    b[7 * 15 + 7] |= 128;
    let tiles = rack("CS");
    let cats = Action::Place(place(&[(7, 6, b'C', false), (7, 9, b'S', false)]));
    // Both lexicons have the same horizontal lane cells. Only one allows
    // extending the run on both sides. Alternate the two cache entry points.
    let ranked = |lex: &Kwg| {
        top_k(&Prepared::new(lex, &b), lex.word_map(), &tiles, 0, |_| 0., 64)
            .iter()
            .any(|m| m.action == cats)
    };
    let out = |lex: &Kwg| {
        best_out(&Prepared::new(lex, &b), lex.word_map(), &tiles).map(|m| m.0)
    };
    assert!(!ranked(&short));
    assert_eq!(out(&long), Some(cats));
    assert_eq!(out(&short), None);
    assert!(ranked(&long));
}

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e3779b97f4a7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
        z ^ (z >> 31)
    }
    fn below(&mut self, n: usize) -> usize {
        (self.next() % n as u64) as usize
    }
}

fn draw(pool: &mut Vec<u8>, rng: &mut Rng, n: usize) -> Rack {
    let mut r = [0; 27];
    for _ in 0..n.min(pool.len()) {
        r[usize::from(pool.swap_remove(rng.below(pool.len())))] += 1;
    }
    r
}

fn placements(lex: &Kwg, board: &[u8; 225], rack: Rack) -> Vec<[u16; 7]> {
    generate(lex, board, &[rack], 0)
        .into_iter()
        .filter_map(|m| match m.action {
            Action::Place(slots) => Some(slots),
            _ => None,
        })
        .collect()
}

// Compare the screened windows with an independent, complete GADDAG walk.
// A constant leave makes the canonical order observable on tied scores.
fn check_ranked(lex: &Kwg, board: &[u8; 225], racks: &[Rack]) {
    use crab_core::movegen::{tiles_left::by_played, words::top_k};
    let prepared = Prepared::new(lex, board);
    // Swapping in stress blanks can exceed the physical limit of two.
    for (i, rack) in racks.iter().enumerate().filter(|(_, r)| r[26] <= 2) {
        let bag = 6 + i % 2;
        let mut moves = generate(lex, board, &[*rack], bag);
        // Static equity: the score and the value of playing that many tiles.
        let points = by_played(bag);
        let equity = |m: &crab_core::movegen::PackedMove| m.score as f32 + match m.action {
            Action::Place(slots) => points[slots.iter().filter(|&&s| s != 0).count()],
            _ => 0.,
        };
        // A first play is ranked across only.
        if *board == [0; 225] {
            moves.retain(|m| !matches!(m.action, Action::Place(s) if s[1] != 0 && (s[1] >> 6) - (s[0] >> 6) == 15));
        }
        moves.sort_unstable_by(|a, b| equity(b).total_cmp(&equity(a)).then(a.action.cmp(&b.action)));
        moves.truncate(4);
        let ranked = top_k(&prepared, lex.word_map(), rack, bag, |_| 0., 4);
        assert_eq!(ranked.len(), moves.len());
        for (got, want) in ranked.iter().zip(moves) {
            assert_eq!((got.action, got.score), (want.action, want.score));
        }
    }
}

#[derive(Default, Debug)]
struct Stats {
    roots: usize,
    children: usize,
    dirty: usize,
    max_dirty: usize,
    zero: usize,
}

/// Random roots built by legal play, up to 24 candidate placements per root and 64 rack
/// worlds drawn as 12 hypotheses with repeats. Every child is checked cell by cell, lane by
/// lane and packed row by packed row against fresh recomputation.
fn differential(lex: &Kwg, distribution: &[(u8, usize)], roots: usize, seed: u64) -> Stats {
    let mut rng = Rng(seed);
    let mut stats = Stats::default();
    for root_index in 0..roots {
        let mut pool: Vec<u8> = distribution
            .iter()
            .flat_map(|&(t, n)| std::iter::repeat_n(t, n))
            .collect();
        let mut b = [0u8; 225];
        for _ in 0..root_index % 11 {
            let r = draw(&mut pool, &mut rng, 7);
            let options = placements(lex, &b, r);
            if options.is_empty() {
                break;
            }
            b = crab_core::lanes::apply_place(&b, &options[rng.below(options.len())]);
        }
        let mover = draw(&mut pool.clone(), &mut rng, 7);
        let mut candidates = placements(lex, &b, mover);
        for i in (1..candidates.len()).rev() {
            candidates.swap(i, rng.below(i + 1));
        }
        candidates.truncate(24);
        let mut hypotheses: Vec<Rack> = (0..12)
            .map(|_| draw(&mut pool.clone(), &mut rng, 7))
            .collect();
        // One- and two-blank stress racks: swap natural tiles for blanks.
        for (h, blanks) in [(0, 1), (1, 2)] {
            for _ in 0..blanks {
                if let Some(t) = (0..26).find(|&t| hypotheses[h][t] > 0) {
                    hypotheses[h][t] -= 1;
                    hypotheses[h][26] += 1;
                }
            }
        }
        check_ranked(lex, &b, &hypotheses[..3]);
        let racks: Vec<Rack> = (0..64).map(|_| hypotheses[rng.below(12)]).collect();
        let root = RootLanes::new(lex, b, racks.clone(), ScalarWalker::new(&racks));
        for edit in &candidates {
            let bag = 6 + rng.below(2);
            let dirty = root.verify_child(edit, bag).unwrap_or_else(|e| {
                panic!("root {root_index} board {b:?} edit {edit:?} bag {bag}: {e}")
            });
            stats.children += 1;
            stats.dirty += dirty.len();
            stats.max_dirty = stats.max_dirty.max(dirty.len());
            stats.zero += usize::from(dirty.is_empty());
            // The bare cell update agrees with the cache's dirty set.
            assert_eq!(
                child_cells(lex, &b, &Prepared::new(lex, &b).cells, edit).dirty,
                dirty
            );
        }
        stats.roots += 1;
    }
    eprintln!(
        "{} roots, {} children, {:.2} mean / {} max dirty lanes per edit, {} with none",
        stats.roots,
        stats.children,
        stats.dirty as f64 / stats.children as f64,
        stats.max_dirty,
        stats.zero
    );
    stats
}

fn synthetic_lexicon(rng: &mut Rng) -> Vec<String> {
    let (vowels, consonants) = (b"AEIO", b"STRNDL");
    let mut set = std::collections::BTreeSet::new();
    for &v in vowels {
        for &c in consonants {
            set.insert(String::from_utf8(vec![v, c]).unwrap());
            set.insert(String::from_utf8(vec![c, v]).unwrap());
        }
    }
    while set.len() < 400 {
        let len = 3 + rng.below(4);
        let w: Vec<u8> = (0..len)
            .map(|i| {
                if (i + len) % 2 == 0 {
                    vowels[rng.below(4)]
                } else {
                    consonants[rng.below(6)]
                }
            })
            .collect();
        let w = String::from_utf8(w).unwrap();
        if rng.below(3) == 0 {
            set.insert(format!("{w}S"));
        }
        if rng.below(6) == 0 {
            set.insert(format!("S{w}"));
        }
        set.insert(w);
    }
    set.into_iter().collect()
}

#[test]
fn dirty_lanes_match_full_recomputation_on_random_roots() {
    let mut rng = Rng(7);
    let lex = kwg(&synthetic_lexicon(&mut rng));
    let distribution: Vec<(u8, usize)> = b"AEIOSTRNDL"
        .iter()
        .map(|&c| (c - b'A', 9))
        .chain([(26, 2)])
        .collect();
    // Fast default: a quarter of the release-gate roots, with the bound scaled.
    let stats = differential(&lex, &distribution, 3, 11);
    assert!(stats.children > 24 && stats.zero < stats.children);
        // Restored guard: cross_masks_match_complete_words_at_every_split
        {
            let lex = kwg(&words(&["AT", "CAT", "ACT", "ART", "CART", "CAST", "CAR", "SCAR"]));
            for w in ["CAT", "ART", "CAST", "SCAR", "AXE", "AZ"] {
                for gap in 0..w.len() {
                    for axis in 0..2 {
                        let stride = if axis == 0 { 15 } else { 1 };
                        let mut tiles = [0; 225];
                        for (i, t) in w.bytes().enumerate().filter(|(i, _)| *i != gap) {
                            tiles[i * stride] = t - b'A' + 1 | 128;
                        }
                        let mask = crab_core::movegen::Cell::compute(&lex, &tiles, axis, gap * stride).mask;
                        let mut whole = w.as_bytes().to_vec();
                        for t in b'A'..=b'Z' {
                            whole[gap] = t;
                            assert_eq!(mask & (1 << (t - b'A' + 1)) != 0, lex.contains_word(&whole));
                        }
                    }
                }
            }
        }

        // Restored guard: separated_fixed_letters_keep_natural_and_wildcard_hands
        {
            use crab_core::movegen::{best::exhaustive, words};
            let lex = kwg(&words(&["BOOKKEEPER"]));
            for blanks in 0..=2 {
                // B..K..E.E. has four through letters in separate runs.
                let mut b = board(&[(7, 2, b'B'), (7, 5, b'K'), (7, 8, b'E'), (7, 10, b'E')]);
                if blanks < 2 {
                    b[7 * 15 + 5] |= 128;
                }
                let p = Prepared::new(&lex, &b);
                let mut tiles = rack("OOKEPR");
                tiles[usize::from(b'O' - b'A')] -= blanks;
                tiles[26] = blanks;
                let want = exhaustive(&p, &tiles, 0, |_| 0.);
                assert!(matches!(want.action, Action::Place(_)));
                assert_eq!(want.action.consumed(), tiles);
                let rows = words::top_k(&p, lex.word_map(), &tiles, 0, |_| 0., 4);
                assert_eq!(rows[0], want);
                let out = words::best_out(&p, lex.word_map(), &tiles);
                assert_eq!(out, Some((want.action, want.score)));
            }
        }

        // Restored guard: full_length_word_is_reachable_at_every_gap
        {
            use crab_core::movegen::words::best_out;
            let word = "ABCDEFGHIJKLMNO";
            let lex = kwg(&words(&[word]));
            for gap in 0..15 {
                let mut b = [0; 225];
                for i in 0..15 {
                    if i != gap {
                        b[7 * 15 + i] = i as u8 + 1;
                    }
                }
                let p = Prepared::new(&lex, &b);
                let expected = Action::Place(place(&[(7, gap, word.as_bytes()[gap], true)]));
                let out = best_out(&p, lex.word_map(), &rack("?"));
                assert_eq!(out.map(|m| m.0), Some(expected), "gap {gap}");
            }
        }

        // Restored guard: far_end_cross_score_dirties_untouched_row_unless_blank_keeps_it_equal
        {
            let lex = kwg(&words(&["CAT", "CATS", "SCAT", "SCATS", "SO"]));
            // CAT down column 7, rows 5..7. The child plays SO along row 8, extending CAT to CATS.
            let root_board = board(&[(5, 7, b'C'), (6, 7, b'A'), (7, 7, b'T')]);
            let racks: Vec<Rack> = ["SSOAT?E", "S", "OOS?", "SSOAT?E"].map(rack).to_vec();
            let root = RootLanes::new(&lex, root_board, racks.clone(), ScalarWalker::new(&racks));
            let far_end = 4 * 15 + 7;
            for blank in [false, true] {
                let edit = place(&[(8, 7, b'S', blank), (8, 8, b'O', false)]);
                for bag in [6, 7] {
                    let dirty = root
                        .verify_child(&edit, bag)
                        .unwrap_or_else(|e| panic!("{e}"));
                    assert!(dirty.contains(8) && dirty.contains(15 + 7) && dirty.contains(9));
                    assert_eq!(dirty.contains(4), !blank, "row 4 holds no new tile");
                }
                let child = root.child(&edit, Regeneration::Dirty);
                let (before, after) = (
                    root.prepared().cells[0][far_end],
                    child.prepared().cells[0][far_end],
                );
                assert_eq!(
                    before.mask, after.mask,
                    "SCAT and SCATS admit the same front hook"
                );
                assert_eq!(
                    (before.cross_score, after.cross_score),
                    (5, if blank { 5 } else { 6 })
                );
                // Reusing the root's row 4 would mis-score SCATS after a natural S.
                assert_eq!(root.output(4) == child.output(4), blank);
            }
        }

}

#[test]
#[ignore = "release gate"]
fn dirty_lanes_match_full_recomputation_on_random_roots_release() {
    let mut rng = Rng(7);
    let lex = kwg(&synthetic_lexicon(&mut rng));
    let distribution: Vec<(u8, usize)> = b"AEIOSTRNDL"
        .iter()
        .map(|&c| (c - b'A', 9))
        .chain([(26, 2)])
        .collect();
    let stats = differential(&lex, &distribution, 12, 11);
    assert!(stats.children > 100 && stats.zero < stats.children);
}

/// `CRAB_KWG=<NWL23.kwg> cargo test --release --test lane_dependencies -- --ignored --nocapture`
#[test]
#[ignore = "needs CRAB_KWG pointing at an English KWG"]
fn dirty_lanes_match_full_recomputation_on_nwl23() {
    let path = std::env::var("CRAB_KWG").expect("set CRAB_KWG to an English KWG");
    let lex = Kwg::from_bytes(&std::fs::read(path).unwrap()).unwrap();
    let counts = [
        9, 2, 2, 4, 12, 2, 3, 2, 9, 1, 1, 4, 2, 6, 8, 2, 1, 6, 4, 6, 4, 2, 2, 1, 2, 1, 2,
    ];
    let distribution: Vec<(u8, usize)> = counts
        .iter()
        .enumerate()
        .map(|(t, &n)| (t as u8, n))
        .collect();
    let roots = std::env::var("CRAB_LANE_ROOTS").map_or(100, |n| n.parse().unwrap());
    differential(&lex, &distribution, roots, 2026);
}
