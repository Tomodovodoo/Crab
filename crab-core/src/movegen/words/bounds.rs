//! Rearrangement bounds for eight rack submultisets at once.
use super::{Hand, Window};
#[derive(Clone, Copy)]
#[repr(align(32))]
pub(super) struct HandBlock {
    pub(super) start: usize,
    len: u8,
    leaves: [f32; 8],
    top: [[i16; 8]; 7],
}
impl HandBlock {
    pub(super) fn new(start: usize, hands: &[Hand]) -> Self {
        let mut b = Self {
            start,
            len: hands.len() as u8,
            leaves: [f32::NEG_INFINITY; 8],
            top: [[0; 8]; 7],
        };
        for (i, h) in hands.iter().enumerate() {
            b.leaves[i] = h.leave;
            for t in 0..7 {
                b.top[t][i] = h.values[t];
            }
        }
        b
    }
    #[inline(always)]
    pub(super) fn mask(&self, w: &Window, base: f32, threshold: f32) -> u8 {
        #[cfg(target_arch = "x86_64")]
        {
            use std::arch::x86_64::*;
            // SAFETY: SSE2 is available on x86_64. Every load lies in an eight-entry
            // array. Seven ten-point letters with a triple letter, three triple
            // words and a triple cross multiplier score at most 6300.
            // All tile scores are exact before adding the leave.
            unsafe {
                let mut sum = _mm_mullo_epi16(
                    _mm_loadu_si128(self.top[0].as_ptr().cast()),
                    _mm_set1_epi16(w.weights[0]),
                );
                for k in 1..usize::from(w.tiles) {
                    sum = _mm_add_epi16(
                        sum,
                        _mm_mullo_epi16(
                            _mm_loadu_si128(self.top[k].as_ptr().cast()),
                            _mm_set1_epi16(w.weights[k]),
                        ),
                    );
                }
                let base = _mm_set1_ps(base);
                let thresh = _mm_set1_ps(threshold);
                let low = _mm_add_ps(
                    _mm_add_ps(
                        base,
                        _mm_cvtepi32_ps(_mm_unpacklo_epi16(sum, _mm_setzero_si128())),
                    ),
                    _mm_loadu_ps(self.leaves.as_ptr()),
                );
                let high = _mm_add_ps(
                    _mm_add_ps(
                        base,
                        _mm_cvtepi32_ps(_mm_unpackhi_epi16(sum, _mm_setzero_si128())),
                    ),
                    _mm_loadu_ps(self.leaves.as_ptr().add(4)),
                );
                ((_mm_movemask_ps(_mm_cmpnlt_ps(low, thresh))
                    | (_mm_movemask_ps(_mm_cmpnlt_ps(high, thresh)) << 4)) as u8)
                    & (255 >> (8 - self.len))
            }
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            let mut mask = 0;
            for i in 0..usize::from(self.len) {
                let sum = (0..usize::from(w.tiles))
                    .map(|k| i32::from(self.top[k][i]) * i32::from(w.weights[k]))
                    .sum::<i32>();
                mask |= u8::from(!(base + sum as f32 + self.leaves[i] < threshold)) << i;
            }
            mask
        }
    }
}
