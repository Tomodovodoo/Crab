//! Sixteen numbers at a time, written out because the compiler unrolls loops
//! of sixteen before it can vectorise them.
//!
//! `Vector` has one implementation per instruction set. They agree on every
//! value a caller may use, so the search does the same work on each.
pub(super) const WIDE: usize = 16;
pub(super) type Row = [i16; WIDE];
pub(super) type Bytes = [u8; WIDE];

/// Sixteen signed 16-bit numbers.
pub(super) trait Vector: Copy {
    fn load(row: &Row) -> Self;
    fn all(x: i16) -> Self;
    /// Zero-extends sixteen bytes.
    fn widen(row: &Bytes) -> Self;
    /// The low bytes. An entry outside 0..=255 gives any byte.
    fn narrow(self) -> Packed;
    /// Wrapping sum, difference and product.
    fn add(self, other: Self) -> Self;
    fn sub(self, other: Self) -> Self;
    fn mul(self, other: Self) -> Self;
    /// Saturating sum.
    fn adds(self, other: Self) -> Self;
    fn min(self, other: Self) -> Self;
    fn max(self, other: Self) -> Self;
    /// Eight times each entry, wrapping.
    fn times_eight(self) -> Self;
    fn store(self, row: &mut Row);
    /// One bit per entry of at least `bar`'s.
    fn at_least(self, bar: Self) -> u32;
    /// `x` where `bits` has the entry's bit, the smallest number elsewhere.
    fn pick(bits: u16, x: i16) -> Self;
    /// One bit per word that shares a bit with `mask`.
    fn touching(words: &[u32; WIDE], mask: u32) -> u32;
    /// One bit per entry of 0..=63 whose bit is in `mask`.
    fn members(mask: u64, entries: &Bytes) -> u32;
    /// `table[places[i]]`, for places below sixteen.
    fn lookup(table: &Bytes, places: &Bytes) -> Bytes;
}

/// Entry i has bit i.
static BITS: [u16; WIDE] = {
    let mut bits = [0; WIDE];
    let mut i = 0;
    while i < WIDE {
        bits[i] = 1 << i;
        i += 1;
    }
    bits
};

/// Scalar code for every machine, and the reference for the others.
#[derive(Clone, Copy)]
#[cfg_attr(target_arch = "x86_64", allow(dead_code))]
pub(super) struct Plain(Row);

#[cfg_attr(target_arch = "x86_64", allow(dead_code))]
impl Plain {
    #[inline(always)]
    fn zip(self, other: Self, f: impl Fn(i16, i16) -> i16) -> Self {
        Self(std::array::from_fn(|i| f(self.0[i], other.0[i])))
    }
}

#[inline(always)]
fn bits(f: impl Fn(usize) -> bool) -> u32 {
    (0..WIDE).fold(0, |bits, i| bits | u32::from(f(i)) << i)
}

impl Vector for Plain {
    #[inline(always)]
    fn load(row: &Row) -> Self {
        Self(*row)
    }
    #[inline(always)]
    fn all(x: i16) -> Self {
        Self([x; WIDE])
    }
    #[inline(always)]
    fn widen(row: &Bytes) -> Self {
        Self(row.map(i16::from))
    }
    #[inline(always)]
    fn narrow(self) -> Packed {
        Packed::load(&self.0.map(|x| x as u8))
    }
    #[inline(always)]
    fn add(self, other: Self) -> Self {
        self.zip(other, i16::wrapping_add)
    }
    #[inline(always)]
    fn sub(self, other: Self) -> Self {
        self.zip(other, i16::wrapping_sub)
    }
    #[inline(always)]
    fn mul(self, other: Self) -> Self {
        self.zip(other, i16::wrapping_mul)
    }
    #[inline(always)]
    fn adds(self, other: Self) -> Self {
        self.zip(other, i16::saturating_add)
    }
    #[inline(always)]
    fn min(self, other: Self) -> Self {
        self.zip(other, Ord::min)
    }
    #[inline(always)]
    fn max(self, other: Self) -> Self {
        self.zip(other, Ord::max)
    }
    #[inline(always)]
    fn times_eight(self) -> Self {
        Self(self.0.map(|x| x << 3))
    }
    #[inline(always)]
    fn store(self, row: &mut Row) {
        *row = self.0;
    }
    #[inline(always)]
    fn at_least(self, bar: Self) -> u32 {
        bits(|i| self.0[i] >= bar.0[i])
    }
    #[inline(always)]
    fn pick(bits: u16, x: i16) -> Self {
        Self(BITS.map(|bit| if bits & bit != 0 { x } else { i16::MIN }))
    }
    #[inline(always)]
    fn touching(words: &[u32; WIDE], mask: u32) -> u32 {
        bits(|i| words[i] & mask != 0)
    }
    #[inline(always)]
    fn members(mask: u64, entries: &Bytes) -> u32 {
        bits(|i| mask >> (entries[i] & 63) & 1 != 0)
    }
    #[inline(always)]
    fn lookup(table: &Bytes, places: &Bytes) -> Bytes {
        places.map(|i| table[usize::from(i & 15)])
    }
}

#[cfg(not(target_arch = "x86_64"))]
pub(super) use Plain as Base;
#[cfg(target_arch = "x86_64")]
pub(super) use x86::{Avx2, Sse2 as Base};

#[cfg(target_arch = "x86_64")]
#[allow(unused_unsafe)]
mod x86 {
    use super::*;
    use std::arch::x86_64::*;

    /// Two halves. SSE2 is part of x86_64.
    #[derive(Clone, Copy)]
    pub(in super::super) struct Sse2(__m128i, __m128i);

    impl Sse2 {
        #[inline(always)]
        fn zip(self, other: Self, f: impl Fn(__m128i, __m128i) -> __m128i) -> Self {
            Self(f(self.0, other.0), f(self.1, other.1))
        }
    }

    // SAFETY of every block below: SSE2 is part of x86_64, and each load and
    // store lies inside the array it is given.
    impl Vector for Sse2 {
        #[inline(always)]
        fn load(row: &Row) -> Self {
            let at = row.as_ptr();
            unsafe { Self(_mm_loadu_si128(at.cast()), _mm_loadu_si128(at.add(8).cast())) }
        }
        #[inline(always)]
        fn all(x: i16) -> Self {
            let x = unsafe { _mm_set1_epi16(x) };
            Self(x, x)
        }
        #[inline(always)]
        fn widen(row: &Bytes) -> Self {
            unsafe {
                let (x, zero) = (_mm_loadu_si128(row.as_ptr().cast()), _mm_setzero_si128());
                Self(_mm_unpacklo_epi8(x, zero), _mm_unpackhi_epi8(x, zero))
            }
        }
        #[inline(always)]
        fn narrow(self) -> Packed {
            Packed(unsafe { _mm_packus_epi16(self.0, self.1) })
        }
        #[inline(always)]
        fn add(self, other: Self) -> Self {
            self.zip(other, |x, y| unsafe { _mm_add_epi16(x, y) })
        }
        #[inline(always)]
        fn sub(self, other: Self) -> Self {
            self.zip(other, |x, y| unsafe { _mm_sub_epi16(x, y) })
        }
        #[inline(always)]
        fn mul(self, other: Self) -> Self {
            self.zip(other, |x, y| unsafe { _mm_mullo_epi16(x, y) })
        }
        #[inline(always)]
        fn adds(self, other: Self) -> Self {
            self.zip(other, |x, y| unsafe { _mm_adds_epi16(x, y) })
        }
        #[inline(always)]
        fn min(self, other: Self) -> Self {
            self.zip(other, |x, y| unsafe { _mm_min_epi16(x, y) })
        }
        #[inline(always)]
        fn max(self, other: Self) -> Self {
            self.zip(other, |x, y| unsafe { _mm_max_epi16(x, y) })
        }
        #[inline(always)]
        fn times_eight(self) -> Self {
            unsafe { Self(_mm_slli_epi16::<3>(self.0), _mm_slli_epi16::<3>(self.1)) }
        }
        #[inline(always)]
        fn store(self, row: &mut Row) {
            let at = row.as_mut_ptr();
            unsafe {
                _mm_storeu_si128(at.cast(), self.0);
                _mm_storeu_si128(at.add(8).cast(), self.1);
            }
        }
        #[inline(always)]
        fn at_least(self, bar: Self) -> u32 {
            let same = self.max(bar).zip(self, |x, y| unsafe { _mm_cmpeq_epi16(x, y) });
            unsafe { _mm_movemask_epi8(_mm_packs_epi16(same.0, same.1)) as u32 }
        }
        #[inline(always)]
        fn pick(bits: u16, x: i16) -> Self {
            unsafe {
                let bits = _mm_set1_epi16(bits as i16);
                let (x, low) = (_mm_set1_epi16(x), _mm_set1_epi16(i16::MIN));
                let half = |at: usize| {
                    let own = _mm_loadu_si128(BITS.as_ptr().add(at).cast());
                    let set = _mm_cmpeq_epi16(_mm_and_si128(bits, own), own);
                    _mm_or_si128(_mm_and_si128(set, x), _mm_andnot_si128(set, low))
                };
                Self(half(0), half(8))
            }
        }
        #[inline(always)]
        fn touching(words: &[u32; WIDE], mask: u32) -> u32 {
            unsafe {
                let mask = _mm_set1_epi32(mask as i32);
                let part = |at: usize| {
                    let x = _mm_loadu_si128(words.as_ptr().add(at).cast());
                    _mm_cmpeq_epi32(_mm_and_si128(x, mask), _mm_setzero_si128())
                };
                let low = _mm_packs_epi32(part(0), part(4));
                let high = _mm_packs_epi32(part(8), part(12));
                _mm_movemask_epi8(_mm_packs_epi16(low, high)) as u32 ^ 0xffff
            }
        }
        #[inline(always)]
        fn members(mask: u64, entries: &Bytes) -> u32 {
            Plain::members(mask, entries)
        }
        #[inline(always)]
        fn lookup(table: &Bytes, places: &Bytes) -> Bytes {
            Plain::lookup(table, places)
        }
    }

    /// Only `words::wide` hands out code that uses this, after it has found
    /// AVX2 on the machine.
    #[derive(Clone, Copy)]
    pub(in super::super) struct Avx2(__m256i);

    // SAFETY of every block below: the caller runs with AVX2 enabled (see the
    // type), and each load and store lies inside the array it is given.
    impl Vector for Avx2 {
        #[inline(always)]
        fn load(row: &Row) -> Self {
            Self(unsafe { _mm256_loadu_si256(row.as_ptr().cast()) })
        }
        #[inline(always)]
        fn all(x: i16) -> Self {
            Self(unsafe { _mm256_set1_epi16(x) })
        }
        #[inline(always)]
        fn widen(row: &Bytes) -> Self {
            Self(unsafe { _mm256_cvtepu8_epi16(_mm_loadu_si128(row.as_ptr().cast())) })
        }
        #[inline(always)]
        fn narrow(self) -> Packed {
            unsafe {
                Packed(_mm_packus_epi16(_mm256_castsi256_si128(self.0), _mm256_extracti128_si256::<1>(self.0)))
            }
        }
        #[inline(always)]
        fn add(self, other: Self) -> Self {
            Self(unsafe { _mm256_add_epi16(self.0, other.0) })
        }
        #[inline(always)]
        fn sub(self, other: Self) -> Self {
            Self(unsafe { _mm256_sub_epi16(self.0, other.0) })
        }
        #[inline(always)]
        fn mul(self, other: Self) -> Self {
            Self(unsafe { _mm256_mullo_epi16(self.0, other.0) })
        }
        #[inline(always)]
        fn adds(self, other: Self) -> Self {
            Self(unsafe { _mm256_adds_epi16(self.0, other.0) })
        }
        #[inline(always)]
        fn min(self, other: Self) -> Self {
            Self(unsafe { _mm256_min_epi16(self.0, other.0) })
        }
        #[inline(always)]
        fn max(self, other: Self) -> Self {
            Self(unsafe { _mm256_max_epi16(self.0, other.0) })
        }
        #[inline(always)]
        fn times_eight(self) -> Self {
            Self(unsafe { _mm256_slli_epi16::<3>(self.0) })
        }
        #[inline(always)]
        fn store(self, row: &mut Row) {
            unsafe { _mm256_storeu_si256(row.as_mut_ptr().cast(), self.0) }
        }
        #[inline(always)]
        fn at_least(self, bar: Self) -> u32 {
            unsafe {
                let below = _mm256_cmpgt_epi16(bar.0, self.0);
                let halves = _mm_packs_epi16(_mm256_castsi256_si128(below), _mm256_extracti128_si256::<1>(below));
                _mm_movemask_epi8(halves) as u32 ^ 0xffff
            }
        }
        #[inline(always)]
        fn pick(bits: u16, x: i16) -> Self {
            unsafe {
                let own = _mm256_loadu_si256(BITS.as_ptr().cast());
                let set = _mm256_cmpeq_epi16(_mm256_and_si256(_mm256_set1_epi16(bits as i16), own), own);
                Self(_mm256_blendv_epi8(_mm256_set1_epi16(i16::MIN), _mm256_set1_epi16(x), set))
            }
        }
        #[inline(always)]
        fn touching(words: &[u32; WIDE], mask: u32) -> u32 {
            unsafe {
                // No closure: it would lack the feature its intrinsics need.
                let (mask, zero) = (_mm256_set1_epi32(mask as i32), _mm256_setzero_si256());
                let low = _mm256_loadu_si256(words.as_ptr().cast());
                let high = _mm256_loadu_si256(words.as_ptr().add(8).cast());
                let low = _mm256_cmpeq_epi32(_mm256_and_si256(low, mask), zero);
                let high = _mm256_cmpeq_epi32(_mm256_and_si256(high, mask), zero);
                let low = _mm256_movemask_ps(_mm256_castsi256_ps(low)) as u32;
                (low | (_mm256_movemask_ps(_mm256_castsi256_ps(high)) as u32) << 8) ^ 0xffff
            }
        }
        #[inline(always)]
        fn members(mask: u64, entries: &Bytes) -> u32 {
            unsafe {
                let entries = _mm_loadu_si128(entries.as_ptr().cast());
                let seven = _mm_set1_epi8(7);
                // The mask's byte that holds the entry's bit, and that bit.
                let bytes = _mm_and_si128(_mm_srli_epi16::<3>(entries), seven);
                let byte = _mm_shuffle_epi8(_mm_set1_epi64x(mask as i64), bytes);
                let powers = _mm_set1_epi64x(0x8040_2010_0804_0201u64 as i64);
                let bit = _mm_shuffle_epi8(powers, _mm_and_si128(entries, seven));
                _mm_movemask_epi8(_mm_cmpeq_epi8(_mm_and_si128(byte, bit), bit)) as u32
            }
        }
        #[inline(always)]
        fn lookup(table: &Bytes, places: &Bytes) -> Bytes {
            let mut out = [0; WIDE];
            unsafe {
                let table = _mm_loadu_si128(table.as_ptr().cast());
                let places = _mm_loadu_si128(places.as_ptr().cast());
                _mm_storeu_si128(out.as_mut_ptr().cast(), _mm_shuffle_epi8(table, places));
            }
            out
        }
    }
}

/// Sixteen bytes. Every x86_64 machine handles them in one register.
#[cfg(target_arch = "x86_64")]
#[derive(Clone, Copy)]
pub(super) struct Packed(std::arch::x86_64::__m128i);
#[cfg(not(target_arch = "x86_64"))]
#[derive(Clone, Copy)]
pub(super) struct Packed(Bytes);

#[cfg(target_arch = "x86_64")]
#[allow(unused_unsafe)]
impl Packed {
    // SAFETY of every block: SSE2 is part of x86_64, and each load and store
    // lies inside the array it is given.
    #[inline(always)]
    pub(super) fn load(row: &Bytes) -> Self {
        Self(unsafe { std::arch::x86_64::_mm_loadu_si128(row.as_ptr().cast()) })
    }
    #[inline(always)]
    pub(super) fn store(self, row: &mut Bytes) {
        unsafe { std::arch::x86_64::_mm_storeu_si128(row.as_mut_ptr().cast(), self.0) }
    }
    #[inline(always)]
    pub(super) fn min(self, other: Self) -> Self {
        Self(unsafe { std::arch::x86_64::_mm_min_epu8(self.0, other.0) })
    }
    #[inline(always)]
    pub(super) fn max(self, other: Self) -> Self {
        Self(unsafe { std::arch::x86_64::_mm_max_epu8(self.0, other.0) })
    }
    #[inline(always)]
    pub(super) fn sub(self, other: Self) -> Self {
        Self(unsafe { std::arch::x86_64::_mm_sub_epi8(self.0, other.0) })
    }
    #[inline(always)]
    pub(super) fn xor(self, other: Self) -> Self {
        Self(unsafe { std::arch::x86_64::_mm_xor_si128(self.0, other.0) })
    }
    /// `other` where this holds `bar` or more, as unsigned numbers.
    #[inline(always)]
    pub(super) fn above(self, bar: u8, other: u8, below: Self) -> Self {
        use std::arch::x86_64::*;
        unsafe {
            let bar = _mm_set1_epi8(bar as i8);
            let set = _mm_cmpeq_epi8(_mm_max_epu8(self.0, bar), self.0);
            Self(_mm_or_si128(_mm_and_si128(set, _mm_set1_epi8(other as i8)), _mm_andnot_si128(set, below.0)))
        }
    }
}

#[cfg(not(target_arch = "x86_64"))]
impl Packed {
    fn zip(self, other: Self, f: impl Fn(u8, u8) -> u8) -> Self {
        Self(std::array::from_fn(|i| f(self.0[i], other.0[i])))
    }
    pub(super) fn load(row: &Bytes) -> Self {
        Self(*row)
    }
    pub(super) fn store(self, row: &mut Bytes) {
        *row = self.0;
    }
    pub(super) fn min(self, other: Self) -> Self {
        self.zip(other, Ord::min)
    }
    pub(super) fn max(self, other: Self) -> Self {
        self.zip(other, Ord::max)
    }
    pub(super) fn sub(self, other: Self) -> Self {
        self.zip(other, u8::wrapping_sub)
    }
    pub(super) fn xor(self, other: Self) -> Self {
        self.zip(other, std::ops::BitXor::bitxor)
    }
    /// `other` where this holds `bar` or more, as unsigned numbers.
    pub(super) fn above(self, bar: u8, other: u8, below: Self) -> Self {
        self.zip(below, |x, y| if x >= bar { other } else { y })
    }
}

#[cfg(all(test, target_arch = "x86_64"))]
mod tests {
    use super::*;

    fn agree<V: Vector>() {
        let mut rng = crate::player::Rng::new(5);
        let mut row = || -> Row {
            std::array::from_fn(|_| match rng.below(4) {
                0 => rng.below(300) as i16,
                1 => [i16::MIN, i16::MAX, 0, -1][rng.below(4)],
                _ => rng.below(65536) as u16 as i16,
            })
        };
        let out = |x: V| {
            let mut row = [0; WIDE];
            x.store(&mut row);
            row
        };
        for _ in 0..4096 {
            let (a, b, c, d) = (row(), row(), row(), row());
            let (x, y) = (V::load(&a), V::load(&b));
            let (p, q) = (Plain(a), Plain(b));
            assert_eq!(out(x.add(y)), p.add(q).0);
            assert_eq!(out(x.sub(y)), p.sub(q).0);
            assert_eq!(out(x.mul(y)), p.mul(q).0);
            assert_eq!(out(x.adds(y)), p.adds(q).0);
            assert_eq!(out(x.min(y)), p.min(q).0);
            assert_eq!(out(x.max(y)), p.max(q).0);
            assert_eq!(out(x.times_eight()), p.times_eight().0);
            assert_eq!(x.at_least(y), p.at_least(q));
            assert_eq!(out(V::all(a[0])), [a[0]; WIDE]);
            assert_eq!(out(V::pick(a[0] as u16, b[0])), Plain::pick(a[0] as u16, b[0]).0);
            let bytes = a.map(|x| x as u8);
            assert_eq!(out(V::widen(&bytes)), Plain::widen(&bytes).0);
            let mut narrow = [0; WIDE];
            V::widen(&bytes).narrow().store(&mut narrow);
            assert_eq!(narrow, bytes);
            let words: [u32; WIDE] = std::array::from_fn(|i| u32::from(a[i] as u16) << (i % 3 * 8));
            assert_eq!(V::touching(&words, b[0] as u32), Plain::touching(&words, b[0] as u32));
            let mask = (0..4).fold(0u64, |mask, i| mask << 16 | u64::from(c[i] as u16));
            let entries = d.map(|x| x as u8 & 63);
            assert_eq!(V::members(mask, &entries), Plain::members(mask, &entries));
            let places = d.map(|x| x as u8 & 15);
            assert_eq!(V::lookup(&bytes, &places), Plain::lookup(&bytes, &places));
        }
    }

    #[test]
    fn instruction_sets_agree() {
        agree::<Base>();
        if crate::movegen::words::wide() {
            #[target_feature(enable = "avx2,bmi1,bmi2,lzcnt,popcnt")]
            fn fast() {
                agree::<Avx2>();
            }
            // SAFETY: `wide` found every feature.
            unsafe { fast() };
        }
    }
}
