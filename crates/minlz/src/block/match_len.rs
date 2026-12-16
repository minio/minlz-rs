// Copyright 2026 MinIO Inc.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

//! Byte-wise prefix match length.
//!
//! Direct port of `asm_none.go:matchLen`.

use super::load_store::load64;

/// Extends a match forwards from `s` against `cand` (`cand < s`) and returns the first position
/// where `src[s..]` and `src[cand..]` differ. Compares 16 bytes a step with SIMD128 on wasm32
/// and returns the same position as the 8-byte xor loop.
///
/// With `TAIL` it also compares the trailing bytes one at a time (L2, L3, BalancedSimd);
/// without it, it stops where fewer than 8 bytes remain (L0, L1, SuperFastSimd, FastestSimd).
///
/// # Safety
/// `cand < s`.
#[inline(always)]
pub(super) unsafe fn match_fwd<const TAIL: bool>(src: &[u8], s: usize, cand: usize) -> usize {
    debug_assert!(cand < s);
    let len = src.len();
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128", not(miri)))]
    {
        use core::arch::wasm32::{i8x16_bitmask, i8x16_eq, v128_load};
        if s >= len {
            return s;
        }
        let p = src.as_ptr();
        // SAFETY: `cand < s < len`; every load stays within `src[..len]`.
        unsafe {
            let mut sp = p.add(s);
            let mut cp = p.add(cand);
            let end = p.add(len);
            if len >= 16 {
                let end16 = end.sub(16);
                while sp <= end16 {
                    let x = v128_load(sp.cast());
                    let y = v128_load(cp.cast());
                    let m = i8x16_bitmask(i8x16_eq(x, y)) as u32;
                    if m != 0xFFFF {
                        return sp.offset_from(p) as usize + m.trailing_ones() as usize;
                    }
                    sp = sp.add(16);
                    cp = cp.add(16);
                }
            }
            if end.offset_from(sp) as usize >= 8 {
                let diff = sp.cast::<u64>().read_unaligned().to_le()
                    ^ cp.cast::<u64>().read_unaligned().to_le();
                if diff != 0 {
                    return sp.offset_from(p) as usize + (diff.trailing_zeros() as usize >> 3);
                }
                sp = sp.add(8);
                cp = cp.add(8);
            }
            if TAIL {
                while sp < end && *sp == *cp {
                    sp = sp.add(1);
                    cp = cp.add(1);
                }
            }
            sp.offset_from(p) as usize
        }
    }
    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128", not(miri))))]
    {
        let (mut s, mut cand) = (s, cand);
        while s + 8 <= len {
            // SAFETY: s + 8 <= len and cand < s.
            let diff = unsafe { load64(src, s) ^ load64(src, cand) };
            if diff != 0 {
                return s + (diff.trailing_zeros() as usize >> 3);
            }
            s += 8;
            cand += 8;
        }
        if TAIL {
            // SAFETY: s < len and cand < s, so both indexes are in bounds.
            while s < len && unsafe { *src.as_ptr().add(s) == *src.as_ptr().add(cand) } {
                s += 1;
                cand += 1;
            }
        }
        s
    }
}

/// Returns how many leading bytes of `a` and `b` match.
///
/// Requires `a.len() <= b.len()`.
#[inline]
#[allow(
    dead_code,
    reason = "reference impl exercised only by tests; the encoders call match_fwd"
)]
pub(super) fn match_len(a: &[u8], b: &[u8]) -> usize {
    debug_assert!(a.len() <= b.len());
    let mut checked = 0;
    while a.len() - checked >= 8 {
        // SAFETY: `checked + 8 <= a.len() <= b.len()`.
        let diff = unsafe { load64(a, checked) ^ load64(b, checked) };
        if diff != 0 {
            return checked + (diff.trailing_zeros() as usize >> 3);
        }
        checked += 8;
    }
    let tail = &a[checked..];
    for (i, (&x, &y)) in tail.iter().zip(b[checked..].iter()).enumerate() {
        if x != y {
            return checked + i;
        }
    }
    a.len()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Reference impl: byte-by-byte.
    fn ref_match_len(a: &[u8], b: &[u8]) -> usize {
        a.iter().zip(b).take_while(|(x, y)| x == y).count()
    }

    /// Ports `TestMatchLen` from `minlz_test.go:1607`.
    #[test]
    fn matches_reference() {
        let nums = [
            0_usize, 1, 2, 7, 8, 9, 16, 20, 29, 30, 31, 32, 33, 34, 38, 39, 40,
        ];
        for y_index in (31..=40).rev() {
            let mut xxx = [b'x'; 40];
            if y_index < xxx.len() {
                xxx[y_index] = b'y';
            }
            for &i in &nums {
                for &j in &nums {
                    if i >= j {
                        continue;
                    }
                    let got = match_len(&xxx[j..], &xxx[i..]);
                    let want = ref_match_len(&xxx[j..], &xxx[i..]);
                    assert!(
                        got <= want,
                        "y_index={y_index} i={i} j={j} got={got} want={want}"
                    );
                    assert_eq!(
                        got, want,
                        "y_index={y_index} i={i} j={j} got={got} want={want}"
                    );
                    // SAFETY: i < j <= xxx.len().
                    let fwd_tail = unsafe { match_fwd::<true>(&xxx, j, i) } - j;
                    assert_eq!(fwd_tail, want, "match_fwd<true> y={y_index} i={i} j={j}");
                    // SAFETY: i < j <= xxx.len().
                    let fwd_no_tail = unsafe { match_fwd::<false>(&xxx, j, i) } - j;
                    let want_no_tail = if j + want + 8 <= xxx.len() {
                        want
                    } else {
                        want.min(((xxx.len() - j) / 8) * 8)
                    };
                    assert_eq!(
                        fwd_no_tail, want_no_tail,
                        "match_fwd<false> y={y_index} i={i} j={j}"
                    );
                }
            }
        }
        // Tolerate `s >= src.len()` identically on both native and wasm paths.
        let buf = [b'x'; 40];
        for s in [buf.len(), buf.len() + 5] {
            // SAFETY: `0 < s`.
            assert_eq!(unsafe { match_fwd::<true>(&buf, s, 0) }, s);
            // SAFETY: `0 < s`.
            assert_eq!(unsafe { match_fwd::<false>(&buf, s, 0) }, s);
        }
    }
}
