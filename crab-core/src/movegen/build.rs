//! Makes a KWG from a plain word list.
//!
//! A KWG is an array of little-endian `u32` arcs: letter in bits 24..32 (0 is
//! the GADDAG separator, 1..=26 are A..Z), bit 23 "a word ends here", bit 22
//! "last arc of this list", bits 0..22 the index of the child's first arc.
//! Entry 0 points at the word graph's root list and entry 1 at the GADDAG's.
//! Arcs of one list are sorted by letter.
//!
//! The GADDAG holds, for a word `c1..cn`, its reversal `cn..c1` and, for each
//! `0 < i < n`, `ci..c1`, the separator, `c(i+1)..cn`.
//!
//! Each string is packed into a `u128` that sorts like the string. One pass
//! over the sorted strings makes the smallest graph: a list of arcs is
//! complete once the next string has left it, and equal lists are kept once.
//! The part of a GADDAG string after its separator is a tail of a word, so
//! both graphs share most of their lists.
use super::{ACCEPT, ARC, END, Kwg};
use crate::Rack;
use rayon::prelude::*;
use std::collections::HashMap;

/// The shortest and longest words a 15x15 board has room for.
pub const LENGTHS: std::ops::RangeInclusive<usize> = 2..=15;

// Five bits a symbol, first symbol highest: 0 ends the string, 1 is the
// separator, 2..=27 are the letters. Sixteen symbols at most.
const SYMBOL: u32 = 5;
const SLOTS: u32 = 16;

fn pack(symbols: impl Iterator<Item = u8>) -> u128 {
    let mut at = SLOTS;
    symbols.fold(0, |key, s| {
        at -= 1;
        key | u128::from(s + 1) << (SYMBOL * at)
    })
}

fn symbol(key: u128, i: usize) -> u8 {
    (key >> (SYMBOL * (SLOTS - 1 - i as u32))) as u8 & 31
}

/// A list of arcs, each `child list << 32 | accepts << 8 | letter`.
type List = Vec<u64>;

/// Building is mostly hashing lists; the standard hasher takes twice as long.
#[derive(Default)]
struct Mix(u64);
impl std::hash::Hasher for Mix {
    fn write(&mut self, bytes: &[u8]) {
        for part in bytes.chunks(8) {
            let mut word = [0; 8];
            word[..part.len()].copy_from_slice(part);
            self.0 = (self.0.rotate_left(26) ^ u64::from_le_bytes(word)).wrapping_mul(0x9e37_79b9_7f4a_7c15);
        }
    }
    fn finish(&self) -> u64 {
        self.0 ^ self.0 >> 32
    }
}
type Map<K, V> = HashMap<K, V, std::hash::BuildHasherDefault<Mix>>;

#[derive(Default)]
struct Lists {
    ids: Map<List, u32>,
    all: Vec<List>,
}

impl Lists {
    fn id(&mut self, list: List) -> u32 {
        // Id 0 is the empty list: a word's end with nothing after it.
        if list.is_empty() {
            return 0;
        }
        if let Some(&id) = self.ids.get(&list) {
            return id;
        }
        self.all.push(list.clone());
        let id = self.all.len() as u32;
        self.ids.insert(list, id);
        id
    }

    /// The root list of the smallest graph of these sorted, distinct strings.
    fn graph(&mut self, strings: &[u128]) -> u32 {
        // open[d] is the unfinished list at depth d on the last string's path.
        let mut open: Vec<List> = vec![List::new()];
        let mut last = 0u128;
        for &key in strings {
            let shared = (key ^ last).leading_zeros().saturating_sub(128 - SYMBOL * SLOTS) / SYMBOL;
            self.close(&mut open, shared as usize);
            let mut i = shared as usize;
            while i < SLOTS as usize && symbol(key, i) != 0 {
                open[i].push(u64::from(symbol(key, i) - 1));
                open.push(List::new());
                i += 1;
            }
            *open[i - 1].last_mut().expect("a string has a letter") |= 1 << 8;
            last = key;
        }
        self.close(&mut open, 0);
        self.id(open.remove(0))
    }

    /// Finish every open list deeper than `depth`.
    fn close(&mut self, open: &mut Vec<List>, depth: usize) {
        while open.len() > depth + 1 {
            let child = u64::from(self.id(open.pop().expect("open list")));
            *open.last_mut().expect("open parent").last_mut().expect("open arc") |= child << 32;
        }
    }
}

/// A KWG file, word graph and GADDAG, of these words: letters A to Z in either
/// case, 2 to 15 long, in any order. Repeated words count once.
pub fn kwg_bytes(words: impl IntoIterator<Item = impl AsRef<[u8]>>) -> Result<Vec<u8>, String> {
    let mut plain = Vec::new();
    let mut gaddag = Vec::new();
    for word in words {
        let word = word.as_ref();
        if !LENGTHS.contains(&word.len()) || !word.iter().all(u8::is_ascii_alphabetic) {
            return Err(format!(
                "{:?} is not a word of 2 to 15 letters A to Z",
                String::from_utf8_lossy(word)
            ));
        }
        let letters = || word.iter().map(|c| c.to_ascii_uppercase() - b'A' + 1);
        plain.push(pack(letters()));
        gaddag.push(pack(letters().rev()));
        for i in 1..word.len() {
            gaddag.push(pack(
                letters().take(i).rev().chain([0]).chain(letters().skip(i)),
            ));
        }
    }
    if plain.is_empty() {
        return Err("the list holds no words".into());
    }
    for strings in [&mut plain, &mut gaddag] {
        strings.par_sort_unstable();
        strings.dedup();
    }
    let mut lists = Lists::default();
    let roots = [lists.graph(&plain), lists.graph(&gaddag)];
    let nodes = lay_out(&lists.all, roots)?;
    Ok(nodes.iter().flat_map(|n| n.to_le_bytes()).collect())
}

/// Give every list a place. A list equal to the end of a longer one lies
/// inside it: a list runs from its first arc to the arc marked `END`.
fn lay_out(all: &[List], roots: [u32; 2]) -> Result<Vec<u32>, String> {
    let mut order: Vec<u32> = (0..all.len() as u32).collect();
    order.sort_by_key(|&i| std::cmp::Reverse(all[i as usize].len()));
    // The list that holds each list, and where in it.
    let mut home: Vec<(u32, u32)> = vec![(0, 0); all.len()];
    let mut tails: Map<&[u64], (u32, u32)> = Map::default();
    for i in order {
        let list = &all[i as usize];
        home[i as usize] = match tails.get(list.as_slice()) {
            Some(&held) => held,
            None => {
                for at in 0..list.len() {
                    tails.entry(&list[at..]).or_insert((i, at as u32));
                }
                (i, 0)
            }
        };
    }
    // Breadth first from the GADDAG's root, so that the arcs nearest the
    // roots, which every search reads, lie together.
    let mut place = vec![0u32; all.len()];
    let mut queue = Vec::new();
    let mut next = 2u32;
    let mut visit = |id: u32, queue: &mut Vec<u32>| {
        let (holder, _) = home[id as usize - 1];
        if place[holder as usize] == 0 {
            place[holder as usize] = next;
            next += all[holder as usize].len() as u32;
            queue.push(holder);
        }
    };
    visit(roots[1], &mut queue);
    visit(roots[0], &mut queue);
    let mut at = 0;
    while at < queue.len() {
        for arc in &all[queue[at] as usize] {
            if arc >> 32 != 0 {
                visit((arc >> 32) as u32, &mut queue);
            }
        }
        at += 1;
    }
    if next > ARC {
        return Err(format!(
            "the list is too large: its graph needs {next} arcs and the file format holds {ARC}"
        ));
    }
    let start = |id: u32| {
        if id == 0 {
            return 0;
        }
        let (holder, offset) = home[id as usize - 1];
        place[holder as usize] + offset
    };
    let mut nodes = vec![END | start(roots[0]), END | start(roots[1])];
    for holder in queue {
        let list = &all[holder as usize];
        for (i, arc) in list.iter().enumerate() {
            nodes.push(
                (*arc as u32 & 31) << 24
                    | if arc & 1 << 8 != 0 { ACCEPT } else { 0 }
                    | if i + 1 == list.len() { END } else { 0 }
                    | start((arc >> 32) as u32),
            );
        }
    }
    Ok(nodes)
}

impl Kwg {
    /// Calls `f` with every word, uppercase and in alphabetical order.
    pub fn each_word(&self, mut f: impl FnMut(&[u8])) {
        fn visit(kwg: &Kwg, parent: u32, word: &mut Vec<u8>, f: &mut impl FnMut(&[u8])) {
            for arc in kwg.edges(parent) {
                word.push((arc >> 24) as u8 + b'A' - 1);
                if arc & ACCEPT != 0 {
                    f(word);
                }
                visit(kwg, arc, word, f);
                word.pop();
            }
        }
        visit(self, self.nodes[0], &mut Vec::new(), &mut f);
    }

    /// Every word, uppercase and in alphabetical order.
    pub fn word_list(&self) -> Vec<String> {
        let mut words = Vec::new();
        self.each_word(|w| words.push(String::from_utf8_lossy(w).into_owned()));
        words
    }

    /// The words of at least `shortest` letters that these tiles spell, in
    /// alphabetical order. A letter that a blank stands for is lowercase; a
    /// blank is used only where the letter itself is missing. For words that
    /// use every tile, `shortest` is the number of tiles.
    pub fn anagrams(&self, tiles: &Rack, shortest: usize) -> Vec<String> {
        fn visit(
            kwg: &Kwg,
            parent: u32,
            tiles: &mut Rack,
            shortest: usize,
            word: &mut String,
            out: &mut Vec<String>,
        ) {
            for arc in kwg.edges(parent) {
                let letter = (arc >> 24) as usize - 1;
                let tile = if tiles[letter] > 0 { letter } else { 26 };
                if tiles[tile] == 0 {
                    continue;
                }
                tiles[tile] -= 1;
                word.push(char::from(if tile == 26 { b'a' } else { b'A' } + letter as u8));
                if arc & ACCEPT != 0 && word.len() >= shortest {
                    out.push(word.clone());
                }
                visit(kwg, arc, tiles, shortest, word, out);
                word.pop();
                tiles[tile] += 1;
            }
        }
        let mut out = Vec::new();
        visit(self, self.nodes[0], &mut tiles.clone(), shortest, &mut String::new(), &mut out);
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::movegen::{Action, generate, words};

    /// Every string of the graph below `parent`, by its symbols.
    fn strings(kwg: &Kwg, parent: u32) -> Vec<Vec<u8>> {
        fn visit(kwg: &Kwg, parent: u32, path: &mut Vec<u8>, out: &mut Vec<Vec<u8>>) {
            for arc in kwg.edges(parent) {
                path.push((arc >> 24) as u8);
                if arc & ACCEPT != 0 {
                    out.push(path.clone());
                }
                visit(kwg, arc, path, out);
                path.pop();
            }
        }
        let mut out = Vec::new();
        visit(kwg, parent, &mut Vec::new(), &mut out);
        out
    }

    #[test]
    fn a_small_list_gives_its_words_and_its_moves() {
        let list = ["aa", "ZA", "cat", "cats", "scat", "Cat", "taco", "act", "acts", "abcdefghijklmno"];
        let kwg = Kwg::from_bytes(&kwg_bytes(list).unwrap()).unwrap();
        assert_eq!(kwg.word_list(), ["AA", "ABCDEFGHIJKLMNO", "ACT", "ACTS", "CAT", "CATS", "SCAT", "TACO", "ZA"]);
        assert!(kwg.contains_word(b"SCAT") && !kwg.contains_word(b"SCA") && !kwg.contains_word(b"CA"));
        // 14 splits and the reversal of the long word are in the GADDAG.
        assert_eq!(strings(&kwg, kwg.nodes[1]).iter().filter(|s| s.len() >= 15).count(), 15);

        let mut tiles = [0u8; 27];
        for t in [0, 2, 19, 26] {
            tiles[t] += 1; // A, C, T and a blank
        }
        assert_eq!(kwg.anagrams(&tiles, 2), ["Aa", "ACT", "ACTs", "CAT", "CATs", "sCAT", "TACo", "zA"]);
        assert_eq!(kwg.anagrams(&tiles, 4), ["ACTs", "CATs", "sCAT", "TACo"]);

        // CAT on the board, an S in hand: CATS and SCAT, nothing else.
        let mut board = [0u8; 225];
        board[111..114].copy_from_slice(&[3, 1, 20]);
        let mut rack = [0u8; 27];
        rack[18] = 1;
        let plays = generate(&kwg, &board, &[rack], 0);
        assert_eq!(plays.iter().filter(|m| matches!(m.action, Action::Place(_))).count(), 2);
        // The search's own table takes a list this small too.
        assert_eq!(words::WordMap::new(&kwg).words(), 9);

        // One word is a list. None, or something else than a word, is not.
        assert!(Kwg::from_bytes(&kwg_bytes(["qi"]).unwrap()).unwrap().contains_word(b"QI"));
        for bad in [&[][..], &["a"], &["don't"], &["ABCDEFGHIJKLMNOP"]] {
            assert!(kwg_bytes(bad).is_err(), "{bad:?}");
        }
    }

    /// The published graphs, taken apart and built again: the same words, the
    /// same GADDAG strings and the same moves in whole games.
    /// `CRAB_BUILD_KWGS="NWL23.kwg;CSW24.kwg" cargo test --release movegen::build -- --ignored --nocapture`
    #[test]
    fn empty_nodes_are_padding_but_never_a_hole() {
        let bytes = kwg_bytes(["CAT", "CATS", "ACT", "AT", "TA"]).unwrap();
        // ECWL holds two empty nodes between its lists.
        let padded = [&bytes[..], &[0; 8], &bytes[bytes.len() - 4..]].concat();
        assert_eq!(Kwg::from_bytes(&padded).unwrap().word_list(), Kwg::from_bytes(&bytes).unwrap().word_list());
        // The same nodes where a list or an arc needs them: a damaged file.
        for at in (8..bytes.len()).step_by(4) {
            let mut hole = bytes.clone();
            hole[at..at + 4].fill(0);
            assert!(Kwg::from_bytes(&hole).is_err(), "node {}", at / 4);
        }
    }

    #[test]
    #[ignore = "requires CRAB_BUILD_KWGS naming published .kwg files"]
    fn a_published_graph_is_rebuilt_from_its_words() {
        for path in std::env::var("CRAB_BUILD_KWGS").unwrap().split(';') {
            let bytes = std::fs::read(path).unwrap();
            let theirs = Kwg::from_bytes(&bytes).unwrap();
            // Published graphs also hold words that no board has room for.
            let playable = |letters: usize| LENGTHS.contains(&letters);
            let mut list = theirs.word_list();
            list.retain(|w| playable(w.len()));
            let start = std::time::Instant::now();
            let made = kwg_bytes(&list).unwrap();
            let took = start.elapsed();
            let ours = Kwg::from_bytes(&made).unwrap();
            assert_eq!(ours.word_list(), list);
            let mut whole = strings(&theirs, theirs.nodes[1]);
            whole.retain(|s| playable(s.iter().filter(|&&symbol| symbol != 0).count()));
            assert!(strings(&ours, ours.nodes[1]) == whole, "{path}: GADDAG strings");
            let (mut turns, mut moves, mut time) = (0, 0, [std::time::Duration::ZERO; 2]);
            for seed in 0..40u64 {
                // Greedy games from shuffled bags, both players' racks open.
                let mut state = seed.wrapping_mul(0x9e3779b97f4a7c15) | 1;
                let mut bag: Vec<u8> = crate::referee::DISTRIBUTION.iter().enumerate()
                    .flat_map(|(t, &n)| std::iter::repeat_n(t as u8, usize::from(n))).collect();
                for i in (1..bag.len()).rev() {
                    state ^= state << 13;
                    state ^= state >> 7;
                    state ^= state << 17;
                    bag.swap(i, (state % (i as u64 + 1)) as usize);
                }
                let mut board = [0u8; 225];
                let mut racks = [[0u8; 27]; 2];
                let mut passes = 0;
                let mut side = 0;
                while passes < 2 {
                    while racks[side].iter().sum::<u8>() < 7 && let Some(t) = bag.pop() {
                        racks[side][usize::from(t)] += 1;
                    }
                    let mut timed = |kwg, i: usize| {
                        let start = std::time::Instant::now();
                        let all = generate(kwg, &board, &[racks[side]], bag.len());
                        time[i] += start.elapsed();
                        all
                    };
                    let (a, b) = (timed(&theirs, 0), timed(&ours, 1));
                    assert_eq!(a, b, "{path}: seed {seed}");
                    turns += 1;
                    moves += a.len();
                    let best = a.iter().filter(|m| matches!(m.action, Action::Place(_))).max_by_key(|m| m.score);
                    passes = if best.is_some() { 0 } else { passes + 1 };
                    if let Some(best) = best {
                        let Action::Place(slots) = best.action else { unreachable!() };
                        for s in slots.into_iter().take_while(|&s| s != 0) {
                            let (square, letter) = (usize::from(s >> 6) - 1, (s & 31) as u8 + 1);
                            board[square] = letter | if s & 32 != 0 { 128 } else { 0 };
                        }
                        for (have, used) in racks[side].iter_mut().zip(best.consumed) {
                            *have -= used;
                        }
                    }
                    side ^= 1;
                }
            }
            eprintln!(
                "{path}: {} words, built in {took:.2?}, {} bytes against {}; {moves} moves in {turns} turns equal, \
                 generated in {:.2?} against {:.2?}",
                list.len(), made.len(), bytes.len(), time[1], time[0]
            );
        }
    }
}
