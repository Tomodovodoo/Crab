//! The GADDAG laid out for walking. A node is two words and its children:
//! the letters it continues with, the letters that end a word, then one word
//! for each letter in order, the child's place or 0 when nothing follows. A
//! step therefore reads one cache line, and seeing that a word ends does not
//! touch the child. Bit 0 is the separator, bits 1 to 26 the letters.
use super::{ACCEPT, ARC, END, Kwg};

pub(crate) struct Fan {
    words: Vec<u32>,
}

impl Fan {
    /// The root's place: every path starts at a word's last letter before
    /// the pivot and runs backwards, then on from the separator.
    pub(crate) const ROOT: u32 = 2;

    pub(super) fn new(kwg: &Kwg) -> Self {
        let (nodes, masks) = (&kwg.nodes, &kwg.masks);
        let mut place = vec![0u32; nodes.len()];
        let mut words = vec![0u32; Self::ROOT as usize];
        let mut todo = vec![(nodes[1] & ARC) as usize];
        while let Some(base) = todo.pop() {
            if place[base] != 0 {
                continue;
            }
            place[base] = words.len() as u32;
            let head = words.len();
            words.extend([masks[base], 0]);
            let mut i = base;
            loop {
                let n = nodes[i];
                words[head + 1] |= u32::from(n & ACCEPT != 0) << (n >> 24);
                // The list's old place until every list has its new one.
                words.push(n & ARC);
                if n & END != 0 {
                    break;
                }
                i += 1;
            }
            // The first child follows its parent.
            todo.extend(words[head + 2..].iter().rev().filter(|&&c| c != 0).map(|&c| c as usize));
        }
        let mut at = Self::ROOT as usize;
        while at < words.len() {
            let children = words[at].count_ones() as usize;
            for child in &mut words[at + 2..at + 2 + children] {
                *child = place[*child as usize];
            }
            at += 2 + children;
        }
        Self { words }
    }

    /// The letters `node` continues with. Node 0 has none.
    #[inline(always)]
    pub(crate) fn letters(&self, node: u32) -> u32 {
        self.words[node as usize]
    }

    /// The letters of `node` that end a word.
    #[inline(always)]
    pub(crate) fn ends(&self, node: u32) -> u32 {
        self.words[node as usize + 1]
    }

    /// The node after `letter`, one of `node`'s; 0 when nothing follows.
    #[inline(always)]
    pub(crate) fn after(&self, node: u32, letter: u32) -> u32 {
        let letters = self.letters(node);
        debug_assert!(letters >> letter & 1 != 0);
        self.words[node as usize + 2 + (letters & ((1 << letter) - 1)).count_ones() as usize]
    }

    /// `after` for a letter `node` may lack.
    #[inline(always)]
    pub(crate) fn step(&self, node: u32, letter: u32) -> u32 {
        if self.letters(node) >> letter & 1 != 0 { self.after(node, letter) } else { 0 }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[ignore = "requires CRAB_KWG"]
    fn every_path_matches_the_graph() {
        let kwg = Kwg::from_bytes(&std::fs::read(std::env::var("CRAB_KWG").unwrap()).unwrap()).unwrap();
        let fan = Fan::new(&kwg);
        println!("{} words, {} graph nodes", fan.words.len(), kwg.nodes.len());
        let mut seen = std::collections::HashSet::new();
        let mut todo = vec![(kwg.nodes[1], Fan::ROOT)];
        while let Some((parent, node)) = todo.pop() {
            if !seen.insert((parent & ARC, node)) {
                continue;
            }
            assert_eq!(fan.letters(node), kwg.masks[(parent & ARC) as usize]);
            for n in kwg.edges(parent) {
                assert_eq!(fan.ends(node) >> (n >> 24) & 1 != 0, n & ACCEPT != 0);
                let next = fan.after(node, n >> 24);
                assert_eq!(next == 0, n & ARC == 0);
                if next != 0 {
                    todo.push((n, next));
                }
            }
        }
    }
}
