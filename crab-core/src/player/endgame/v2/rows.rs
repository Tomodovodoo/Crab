//! Plays as columns, so that a rack's own are found eight at a time.
use super::tiles::Play;

/// The tiles each play needs, its score, its score plus the face value of
/// those tiles, the play. The columns are longer than the `len` rows in use,
/// by eight or more once there are any, so eight can be read from any row.
#[derive(Default)]
pub(in crate::player) struct Rows {
    need: Vec<u32>,
    score: Vec<i16>,
    gain: Vec<i16>,
    play: Vec<Play>,
    len: usize,
}

/// Where rows begin.
#[derive(Clone, Copy)]
pub(super) struct Columns {
    pub(super) need: *const u32,
    pub(super) score: *const i16,
    pub(super) gain: *const i16,
    pub(super) play: *const Play,
}

impl Rows {
    #[inline(always)]
    pub(in crate::player) fn len(&self) -> usize {
        self.len
    }
    #[inline(always)]
    pub(in crate::player) fn truncate(&mut self, len: usize) {
        self.len = self.len.min(len);
    }
    #[inline(always)]
    pub(in crate::player) fn need(&self) -> &[u32] {
        &self.need[..self.len]
    }
    #[inline(always)]
    pub(in crate::player) fn score(&self) -> &[i16] {
        &self.score[..self.len]
    }
    #[inline(always)]
    pub(in crate::player) fn gain(&self) -> &[i16] {
        &self.gain[..self.len]
    }
    #[inline(always)]
    pub(in crate::player) fn play(&self) -> &[Play] {
        &self.play[..self.len]
    }

    /// Place for `more` rows after the last.
    #[inline(always)]
    fn room(&mut self, more: usize) {
        if self.need.len() < self.len + more + 8 {
            self.grow(more);
        }
    }
    #[cold]
    fn grow(&mut self, more: usize) {
        let size = (2 * (self.len + more) + 8).max(256);
        self.need.resize(size, 0);
        self.score.resize(size, 0);
        self.gain.resize(size, 0);
        self.play.resize(size, Play::PASS);
    }

    #[inline(always)]
    pub(in crate::player) fn push(&mut self, need: u32, score: i32, worth: u8, play: Play) {
        self.room(1);
        let i = self.len;
        self.need[i] = need;
        self.score[i] = score as i16;
        self.gain[i] = (score + i32::from(worth)) as i16;
        self.play[i] = play;
        self.len += 1;
    }

    #[inline(always)]
    pub(super) fn columns(&self, from: usize) -> Columns {
        assert!(from <= self.need.len());
        // SAFETY: the columns are at least that long.
        unsafe {
            Columns {
                need: self.need.as_ptr().add(from),
                score: self.score.as_ptr().add(from),
                gain: self.gain.as_ptr().add(from),
                play: self.play.as_ptr().add(from),
            }
        }
    }

    /// Appends, in order, the rows that `tiles` can play.
    ///
    /// # Safety
    /// `from` begins `len` readable rows, and with `FAST` the processor has
    /// AVX2 and `need` is readable for `len` rounded up to eight. The rows
    /// may be changing: what is copied is then arbitrary, but in bounds.
    #[inline(always)]
    pub(super) unsafe fn take<const FAST: bool>(&mut self, from: Columns, len: usize, tiles: u32) {
        self.room(len);
        let to = (self.need.as_mut_ptr(), self.score.as_mut_ptr(), self.gain.as_mut_ptr(), self.play.as_mut_ptr());
        let mut at = self.len;
        // SAFETY: the caller answers for `from`; `room` made place for every
        // row of it.
        unsafe {
            let mut copy = |i: usize| {
                to.0.add(at).write(from.need.add(i).read());
                to.1.add(at).write(from.score.add(i).read());
                to.2.add(at).write(from.gain.add(i).read());
                to.3.add(at).write(from.play.add(i).read());
                at += 1;
            };
            #[cfg(target_arch = "x86_64")]
            if FAST {
                use std::arch::x86_64::*;
                let held = _mm256_set1_epi32(tiles as i32);
                let mut i = 0;
                while i < len {
                    let need = _mm256_loadu_si256(from.need.add(i).cast());
                    let fits = _mm256_cmpeq_epi32(_mm256_andnot_si256(held, need), _mm256_setzero_si256());
                    let mut mask = _mm256_movemask_ps(_mm256_castsi256_ps(fits)) as u32;
                    if len - i < 8 {
                        mask &= (1 << (len - i)) - 1;
                    }
                    while mask != 0 {
                        copy(i + mask.trailing_zeros() as usize);
                        mask &= mask - 1;
                    }
                    i += 8;
                }
            }
            if !(FAST && cfg!(target_arch = "x86_64")) {
                for i in 0..len {
                    if from.need.add(i).read() & !tiles == 0 {
                        copy(i);
                    }
                }
            }
        }
        self.len = at;
        debug_assert!(self.len <= self.need.len());
    }

    #[cfg(any(test, debug_assertions))]
    pub(super) fn all(&self) -> Vec<(u32, i16, i16, Play)> {
        (0..self.len).map(|i| (self.need[i], self.score[i], self.gain[i], self.play[i])).collect()
    }
}
