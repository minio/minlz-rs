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

//! SIMD128 block operation loops and stream statistics, for `wasm32` built with
//! `-C target-feature=+simd128`.
//!
//! Each statistics pass is safe Rust over 16-byte chunks: `i8x16_bitmask` counts one-bit
//! classifications in one instruction and `u16x8_extadd_pairwise_u8x16` /
//! `u32x4_extadd_pairwise_u16x8` widen and sum 16 bytes into four 32-bit lanes, exact for
//! every byte value.
//!
//! The operation loops follow the [memory rules](super::exec) of `exec_vec` / `exec_flat_vec`,
//! running batches of 8 tokens expanded with `i8x16_swizzle`, sharing one 64-bit raw-bit load
//! per pair of operations, and copying literals and matches 32 bytes at a time.
//!
//! The entry loops ([`batch_ent`], as `exec_neon`'s) run chunks of blocks of type 4 and,
//! relocating, of blocks whose content stays in place (see the [module docs](super::exec) of
//! exec): batched as above, with a stop before an operation that could write at end or later,
//! and a branch for entries. Sources before the output read the content at their address plus
//! Go's DELTA, through exposed provenance. Unlike NEON's, they compare positions, not
//! addresses: a wasm32 heap can start below the largest content, so the address of position 0
//! can wrap.

use core::arch::wasm32::*;

use super::exec::{EntFn, EntStatsFn};
use super::{MAX_LEN, OFF_TAB};

#[inline(always)]
fn ld16_arr(b: &[u8; 16]) -> v128 {
    let ([lo, hi], _) = b.as_chunks::<8>() else {
        unreachable!()
    };
    u64x2(u64::from_le_bytes(*lo), u64::from_le_bytes(*hi))
}

#[inline(always)]
unsafe fn ld16(p: *const u8) -> v128 {
    // SAFETY: the caller guarantees 16 readable bytes.
    unsafe { v128_load(p.cast()) }
}

#[inline(always)]
fn hsum(v: v128) -> usize {
    (u32x4_extract_lane::<0>(v)
        + u32x4_extract_lane::<1>(v)
        + u32x4_extract_lane::<2>(v)
        + u32x4_extract_lane::<3>(v)) as usize
}

/// Returns the summed match length codes of `b`, the operations with literals, the repeats and
/// the escaped matches over the first `b.len() & !15` bytes, and whether every token there is at
/// most 135 (Go `simdTokStatsAVX2`).
pub(crate) fn tok_stats(b: &[u8]) -> (usize, usize, usize, usize, usize, bool) {
    let (chunks, _) = b.as_chunks::<16>();
    let n = chunks.len() * 16;
    let (mut out, mut lit, mut rep, mut esc) = (u32x4_splat(0), 0usize, 0usize, 0usize);
    let mut bad_v = i8x16_splat(0);
    let max135 = u8x16_splat(135);
    // Over <= 256 vectors, max u16 lane sum is 256 * 2 * 63 = 32,256 <= u16::MAX.
    for grp in chunks.chunks(256) {
        let mut acc16 = u16x8_splat(0);
        for c in grp {
            let v = ld16_arr(c);
            // `i16x8_shl` shifts bit 1/0/2 of every byte into its bit 7 (even-byte high bits
            // shift into bits 8..14 of the odd byte, never bit 15) for `i8x16_bitmask`.
            lit += i8x16_bitmask(i16x8_shl(v, 6)).count_ones() as usize;
            rep += i8x16_bitmask(i16x8_shl(v, 7)).count_ones() as usize;
            esc += i8x16_bitmask(v128_and(i16x8_shl(v, 5), v)).count_ones() as usize;
            bad_v = v128_or(bad_v, u8x16_sub_sat(v, max135));
            acc16 = u16x8_add(acc16, u16x8_extadd_pairwise_u8x16(u8x16_shr(v, 2)));
        }
        out = u32x4_add(out, u32x4_extadd_pairwise_u16x8(acc16));
    }
    (hsum(out), lit, rep, esc, n, !v128_any_true(bad_v))
}

/// Returns the sum of the literal lengths and how many are 33 over the first `b.len() & !15`
/// bytes, and whether every length there is 1 to 33. The sum is exact for any bytes.
pub(crate) fn ll_stats(b: &[u8]) -> (usize, usize, usize, bool) {
    let (chunks, _) = b.as_chunks::<16>();
    let n = chunks.len() * 16;
    let (mut sum, mut esc) = (u32x4_splat(0), 0usize);
    let mut bad_v = i8x16_splat(0);
    let (one, max_m1, v33) = (u8x16_splat(1), u8x16_splat(32), u8x16_splat(33));
    // Over <= 128 vectors, max u16 lane sum is 128 * 2 * 255 = 65,280 <= u16::MAX.
    for grp in chunks.chunks(128) {
        let mut acc16 = u16x8_splat(0);
        for c in grp {
            let v = ld16_arr(c);
            acc16 = u16x8_add(acc16, u16x8_extadd_pairwise_u8x16(v));
            esc += i8x16_bitmask(i8x16_eq(v, v33)).count_ones() as usize;
            bad_v = v128_or(bad_v, u8x16_sub_sat(i8x16_sub(v, one), max_m1));
        }
        sum = u32x4_add(sum, u32x4_extadd_pairwise_u16x8(acc16));
    }
    (hsum(sum), esc, n, !v128_any_true(bad_v))
}

/// Returns the raw offset bits of the symbols over the first `b.len() & !15` bytes, and whether
/// every symbol there is 1 to 175.
pub(crate) fn off_stats(b: &[u8]) -> (usize, usize, bool) {
    let (chunks, _) = b.as_chunks::<16>();
    let n = chunks.len() * 16;
    let mut bits = u32x4_splat(0);
    let mut bad_v = i8x16_splat(0);
    let (one, max_m1) = (u8x16_splat(1), u8x16_splat(174));
    // Over <= 512 vectors, max u16 lane sum is 512 * 2 * 30 = 30,720 <= u16::MAX.
    for grp in chunks.chunks(512) {
        let mut acc16 = u16x8_splat(0);
        for c in grp {
            let v = ld16_arr(c);
            acc16 = u16x8_add(
                acc16,
                u16x8_extadd_pairwise_u8x16(u8x16_sub_sat(u8x16_shr(v, 3), one)),
            );
            bad_v = v128_or(bad_v, u8x16_sub_sat(i8x16_sub(v, one), max_m1));
        }
        bits = u32x4_add(bits, u32x4_extadd_pairwise_u16x8(acc16));
    }
    (hsum(bits), n, !v128_any_true(bad_v))
}

/// Returns the statistics of b, tokens of a block of type 4 whose length is a multiple of 16, as
/// [`EntStatsFn`] has them (Go `simdEntStatsNEON`): the sum of the match length codes, twice the
/// tokens with the literal bit, the repeats, the escaped matches (code 33), the entries (tokens
/// from 136 on) and the sum of their codes. ok is false for tokens above 199, and for entries
/// with bit 0 set.
pub(crate) fn ent_stats(b: &[u8]) -> (usize, usize, usize, usize, usize, usize, bool) {
    let (mut codes, mut entc) = (u32x4_splat(0), u32x4_splat(0));
    let (mut lit, mut rep, mut esc, mut ent, mut bad) = (0, 0, 0, 0, 0);
    let mut big = u8x16_splat(0);
    let (c136, c199) = (u8x16_splat(136), u8x16_splat(199));
    // Over <= 256 vectors, max u16 lane sum is 256 * 2 * 63 = 32,256 <= u16::MAX.
    for grp in b.as_chunks::<16>().0.chunks(256) {
        let (mut acc, mut acce) = (u16x8_splat(0), u16x8_splat(0));
        for c in grp {
            let v = ld16_arr(c);
            let (ml, e) = (u8x16_shr(v, 2), u8x16_ge(v, c136));
            // Bits 1, 0 and 2 of each byte in its bit 7, as in tok_stats.
            let (eb, rb) = (i8x16_bitmask(e), i8x16_bitmask(i16x8_shl(v, 7)));
            lit += i8x16_bitmask(i16x8_shl(v, 6)).count_ones() as usize;
            rep += rb.count_ones() as usize;
            esc += (i8x16_bitmask(v128_and(i16x8_shl(v, 5), v)) & !eb).count_ones() as usize;
            ent += eb.count_ones() as usize;
            bad |= eb & rb;
            big = v128_or(big, u8x16_sub_sat(v, c199));
            acc = u16x8_add(acc, u16x8_extadd_pairwise_u8x16(ml));
            acce = u16x8_add(acce, u16x8_extadd_pairwise_u8x16(v128_and(ml, e)));
        }
        codes = u32x4_add(codes, u32x4_extadd_pairwise_u16x8(acc));
        entc = u32x4_add(entc, u32x4_extadd_pairwise_u16x8(acce));
    }
    let ok = bad == 0 && !v128_any_true(big);
    (hsum(codes), 2 * lit, rep, esc, ent, hsum(entc), ok)
}

// ---------------------------------------------------------------------------------------
// Batched operation loops (8-token expansion + paired raw-bit loads).

/// [`OFF_TAB`] packed for the batched wasm loops: raw-bit mask in the low 32 bits, bit count in
/// bits 32..40, base offset in bits 40..64. Entry 0 is all zeros: expanded repeat tokens get
/// symbol 0, so `nb = 0` and `o = 0` (leaving `last` unchanged when `o == 0`).
static OFF_TAB_WASM: [u64; 256] = {
    let mut t = [0u64; 256];
    let mut s = 1;
    while s < 256 {
        let v = OFF_TAB[s] as u64;
        let nb = v >> 24;
        t[s] = ((1u64 << nb) - 1) | (nb << 32) | ((v & 0xffffff) << 40);
        s += 1;
    }
    t
};

/// Swizzle index tables repeating `0..r` across bytes `0..16` and `16..32`, for `1 <= r < 16`.
const fn perm_tabs() -> ([[u8; 16]; 16], [[u8; 16]; 16]) {
    let mut p0 = [[0u8; 16]; 16];
    let mut p1 = [[0u8; 16]; 16];
    let mut r = 1usize;
    while r < 16 {
        let mut i = 0usize;
        while i < 16 {
            p0[r][i] = (i % r) as u8;
            p1[r][i] = ((16 + i) % r) as u8;
            i += 1;
        }
        r += 1;
    }
    (p0, p1)
}

static PERM0: [[u8; 16]; 16] = perm_tabs().0;
static PERM1: [[u8; 16]; 16] = perm_tabs().1;

/// Copies 32 bytes, both halves loaded before either is stored, as the portable loop's
/// `load256`/`store256` pair does: overlapping matches need every source byte of a step to be
/// the value before the step.
#[inline(always)]
unsafe fn copy32(dst: *mut u8, src: *const u8) {
    // SAFETY: the caller guarantees 32 readable and 32 writable bytes.
    unsafe {
        let (a, b) = (ld16(src), ld16(src.add(16)));
        v128_store(dst.cast(), a);
        v128_store(dst.add(16).cast(), b);
    }
}

/// Expands the active bytes (where byte `i` of `f` is 1, else 0) from `*p` into 8 lanes of a `u64`
/// (with 0 for inactive lanes) and advances `*p` by the count of active lanes.
///
/// # Safety
/// `*p` must be readable for 8 bytes (memory rule 3).
#[inline(always)]
unsafe fn expand8(f: u64, p: &mut *const u8) -> u64 {
    const ONES: u64 = 0x0101_0101_0101_0101;
    // Exclusive prefix sum in each byte: `f * (ONES - 1) == f * ONES - f`. Inactive lanes have
    // bit 7 set (`>= 0x80`) so `i8x16_swizzle` zeroes them.
    let idx = f.wrapping_mul(ONES - 1) | ((f ^ ONES) << 7);
    // SAFETY: *p has 8 readable bytes; valid indices are 0..=7, inactive lanes are >= 0x80.
    unsafe {
        let v = v128_load64_zero((*p).cast());
        *p = p.add(f.count_ones() as usize);
        let iv = i64x2(idx as i64, 0);
        i64x2_extract_lane::<0>(i8x16_swizzle(v, iv)) as u64
    }
}

/// Adds 32 delta-reference bytes at `dst - r` (with `r < 32`) to `(a, b)` and stores to `dst`.
#[cold]
#[inline(never)]
unsafe fn store_delta_short(dst: *mut u8, r: usize, a: v128, b: v128) {
    let mut lv = [0u8; 32];
    // SAFETY: r <= d (so dst - r is in bounds), and dst has 32 writable bytes (rule 1).
    unsafe {
        v128_store(lv.as_mut_ptr().cast(), a);
        v128_store(lv.as_mut_ptr().add(16).cast(), b);
        let rs = dst.sub(r);
        let period = r.max(1);
        let mut k = 0;
        for v in &mut lv {
            *v = v.wrapping_add(*rs.add(k));
            k += 1;
            if k == period {
                k = 0;
            }
        }
        copy32(dst, lv.as_ptr());
    }
}

/// Copies `rem` bytes (`rem > 0`) in 32-byte SIMD steps (escaped literal/match tails past 32 B).
#[cold]
#[inline(never)]
unsafe fn copy_tail32(mut dst: *mut u8, mut src: *const u8, rem: usize) {
    // SAFETY: rules 1, 2, 4 cover 32-byte copies up to rem + SLACK; src/dst don't overlap < 32.
    unsafe {
        let end = dst.add(rem);
        while dst < end {
            copy32(dst, src);
            dst = dst.add(32);
            src = src.add(32);
        }
    }
}

/// Copies the bytes of an escaped length n after the first 32 from src to dst, as the AVX2 and
/// NEON loops do: lengths up to 96 take one 64-byte copy and no loop, as the number of passes
/// of one is hard to predict; longer ones go on in steps of 64 bytes.
#[cold]
#[inline(never)]
unsafe fn long_rest(dst: *mut u8, src: *const u8, n: usize) {
    // SAFETY: each 64 bytes start below n, so they end at most 63 bytes past it, which rules 1, 2
    // and 4 cover; copy32 loads each 32 bytes after the previous store, as offsets from 32 need.
    unsafe {
        copy32(dst.add(32), src.add(32));
        copy32(dst.add(64), src.add(64));
        let mut i = 96;
        while i < n {
            copy32(dst.add(i), src.add(i));
            copy32(dst.add(i + 32), src.add(i + 32));
            i += 64;
        }
    }
}

/// Fixes up an overlapping short match (`r < ml <= 32`) AFTER `copy32(dst, dst - r)` has run:
/// for `1 <= r < 16`, bytes `< dst` were untouched so `PERM0`/`PERM1` swizzles produce all 32
/// bytes; for `16 <= r < 32`, `[dst..dst+16]` already holds the exact first 16 bytes so only
/// `[dst+16..dst+32]` needs reloading from `dst - (r - 16)`.
#[cold]
#[inline(never)]
unsafe fn copy_overlap_fixup(dst: *mut u8, r: usize) {
    // SAFETY: r <= d keeps dst - r in bounds; SLACK >= 64 covers 32-byte writes at dst.
    unsafe {
        if r == 0 {
            return;
        }
        if r < 16 {
            let v = ld16(dst.sub(r));
            v128_store(dst.cast(), i8x16_swizzle(v, ld16_arr(&PERM0[r])));
            v128_store(dst.add(16).cast(), i8x16_swizzle(v, ld16_arr(&PERM1[r])));
        } else {
            v128_store(dst.add(16).cast(), ld16(dst.sub(r - 16)));
        }
    }
}

/// Byte-by-byte overlapping copy for invalid escaped matches with `r < 32` (caller sets `err=1`).
#[cold]
#[inline(never)]
unsafe fn copy_overlap_bytes(dst: *mut u8, r: usize, ml: usize) {
    // SAFETY: r <= d keeps src in dst; rule 1 covers dst writes.
    unsafe {
        let src = dst.sub(r);
        for j in 0..ml {
            *dst.add(j) = *src.add(j);
        }
    }
}

/// Runs one expanded operation with its decoded offset `o` (`0` for a repeat).
#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn step_op<const DELTA: bool, const FLAT: bool>(
    dst_base: *mut u8,
    escp: &mut *const u8,
    dp: &mut *mut u8,
    litp: &mut *const u8,
    last: &mut usize,
    err: &mut usize,
    ml_in: usize,
    mut ll: usize,
    o: usize,
) {
    // SAFETY: caller checked c.readable() and keeps memory rules 1-4.
    unsafe {
        let cur_dp = *dp;
        let cur_lp = *litp;
        let (la, lb) = (ld16(cur_lp), ld16(cur_lp.add(16)));
        if DELTA {
            let d = cur_dp.addr() - dst_base.addr();
            let r = if FLAT {
                (*last).max(MAX_LEN).min(d)
            } else {
                (*last).min(d)
            };
            if FLAT || r >= MAX_LEN {
                let rf = cur_dp.sub(r);
                v128_store(cur_dp.cast(), i8x16_add(la, ld16(rf)));
                v128_store(cur_dp.add(16).cast(), i8x16_add(lb, ld16(rf.add(16))));
            } else {
                store_delta_short(cur_dp, r, la, lb);
            }
        } else {
            v128_store(cur_dp.cast(), la);
            v128_store(cur_dp.add(16).cast(), lb);
        }
        if ll > MAX_LEN {
            let e = **escp as usize;
            *escp = escp.add(1);
            ll = (MAX_LEN + 1) + e;
            long_rest(cur_dp, cur_lp, ll);
        }
        let m_dp = cur_dp.add(ll);
        *litp = cur_lp.add(ll);
        if o != 0 {
            *last = o;
        }
        let nd = m_dp.addr() - dst_base.addr();
        let mut ml = ml_in;
        if FLAT {
            let r = (*last).max(ml.min(MAX_LEN)).min(nd);
            let sp = m_dp.sub(r);
            copy32(m_dp, sp);
            if ml > MAX_LEN {
                let e = **escp as usize;
                *escp = escp.add(1);
                ml = (MAX_LEN + 1) + e;
                long_rest(m_dp, sp, ml);
            }
        } else {
            let r = (*last).min(nd);
            if ml <= MAX_LEN {
                copy32(m_dp, m_dp.sub(r));
                if r < ml {
                    copy_overlap_fixup(m_dp, r);
                }
            } else {
                let e = **escp as usize;
                *escp = escp.add(1);
                ml = (MAX_LEN + 1) + e;
                if r < MAX_LEN {
                    *err = 1;
                    copy_overlap_bytes(m_dp, r, ml);
                } else {
                    copy32(m_dp, m_dp.sub(r));
                    long_rest(m_dp, m_dp.sub(r), ml);
                }
            }
        }
        *dp = m_dp.add(ml);
    }
}

/// Runs `n` operations in 8-token batches (2-op inner pairs sharing one 64-bit raw load).
///
/// # Safety
///
/// As for [`ExecFlatFn`](super::exec::ExecFlatFn); `pos` is 0 when `!FLAT`.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn exec_loop<const DELTA: bool, const FLAT: bool>(
    dst: *mut u8,
    lits: *const u8,
    mut tokp: *const u8,
    mut llp: *const u8,
    mut offp: *const u8,
    rawp: *const u8,
    mut escp: *const u8,
    mut left: usize,
    mut pos: usize,
    st: &mut [usize; 4],
) {
    const ONES: u64 = 0x0101_0101_0101_0101;
    // SAFETY: st[0] and st[1] are in bounds of dst and lits; memory rule 3 covers batch loads.
    unsafe {
        let (mut dp, mut litp, mut last, mut err) = (dst.add(st[0]), lits.add(st[1]), st[2], st[3]);
        while left >= 8 {
            let mut tw = tokp.cast::<u64>().read_unaligned();
            tokp = tokp.add(8);
            let mut lw = expand8((tw >> 1) & ONES, &mut llp);
            let mut sw = expand8(!tw & ONES, &mut offp);
            for _ in 0..4 {
                let mut rw = rawp.add(pos >> 3).cast::<u64>().read_unaligned() >> (pos & 7);
                let ot0 = OFF_TAB_WASM[usize::from(sw as u8)];
                let ot1 = OFF_TAB_WASM[usize::from((sw >> 8) as u8)];
                let nb0 = ((ot0 >> 32) & 0xff) as usize;
                let nb1 = ((ot1 >> 32) & 0xff) as usize;
                let o0 = (ot0 >> 40) as usize + ((rw as u32 & ot0 as u32) as usize);
                rw >>= nb0;
                let o1 = (ot1 >> 40) as usize + ((rw as u32 & ot1 as u32) as usize);
                pos += nb0 + nb1;
                step_op::<DELTA, FLAT>(
                    dst,
                    &mut escp,
                    &mut dp,
                    &mut litp,
                    &mut last,
                    &mut err,
                    (tw as u8 >> 2) as usize,
                    (lw as u8) as usize,
                    o0,
                );
                step_op::<DELTA, FLAT>(
                    dst,
                    &mut escp,
                    &mut dp,
                    &mut litp,
                    &mut last,
                    &mut err,
                    ((tw >> 8) as u8 >> 2) as usize,
                    ((lw >> 8) as u8) as usize,
                    o1,
                );
                tw >>= 16;
                lw >>= 16;
                sw >>= 16;
            }
            left -= 8;
        }
        if left > 0 {
            let mut tw = tokp.cast::<u64>().read_unaligned();
            let mut lw = expand8((tw >> 1) & ONES, &mut llp);
            let mut sw = expand8(!tw & ONES, &mut offp);
            while left > 0 {
                let rw = rawp.add(pos >> 3).cast::<u64>().read_unaligned() >> (pos & 7);
                let ot = OFF_TAB_WASM[usize::from(sw as u8)];
                let nb = ((ot >> 32) & 0xff) as usize;
                let o = (ot >> 40) as usize + ((rw as u32 & ot as u32) as usize);
                pos += nb;
                step_op::<DELTA, FLAT>(
                    dst,
                    &mut escp,
                    &mut dp,
                    &mut litp,
                    &mut last,
                    &mut err,
                    (tw as u8 >> 2) as usize,
                    (lw as u8) as usize,
                    o,
                );
                tw >>= 8;
                lw >>= 8;
                sw >>= 8;
                left -= 1;
            }
        }
        st[0] = dp.addr() - dst.addr();
        st[1] = litp.addr() - lits.addr();
        st[2] = last;
        st[3] = err;
    }
}

/// Runs the first `n` operations of a chunk (non-flat, plain literals).
#[inline(never)]
#[allow(clippy::too_many_arguments)]
pub(super) unsafe fn exec_wasm(
    dst: *mut u8,
    lits: *const u8,
    tok: *const u8,
    ll: *const u8,
    offc: *const u8,
    raw: *const u8,
    esc: *const u8,
    n: usize,
    st: &mut [usize; 4],
) {
    // SAFETY: as the caller guarantees.
    unsafe { exec_loop::<false, false>(dst, lits, tok, ll, offc, raw, esc, n, 0, st) }
}

/// Runs the first `n` operations of a chunk (non-flat, delta literals).
#[inline(never)]
#[allow(clippy::too_many_arguments)]
pub(super) unsafe fn exec_delta_wasm(
    dst: *mut u8,
    lits: *const u8,
    tok: *const u8,
    ll: *const u8,
    offc: *const u8,
    raw: *const u8,
    esc: *const u8,
    n: usize,
    st: &mut [usize; 4],
) {
    // SAFETY: as the caller guarantees.
    unsafe { exec_loop::<true, false>(dst, lits, tok, ll, offc, raw, esc, n, 0, st) }
}

/// Runs `n` operations of a flat chunk from bit `pos` of `raw` (plain literals).
#[inline(never)]
#[allow(clippy::too_many_arguments)]
pub(super) unsafe fn exec_flat_wasm(
    dst: *mut u8,
    lits: *const u8,
    tok: *const u8,
    ll: *const u8,
    offc: *const u8,
    raw: *const u8,
    esc: *const u8,
    n: usize,
    pos: usize,
    st: &mut [usize; 4],
) {
    // SAFETY: as the caller guarantees.
    unsafe { exec_loop::<false, true>(dst, lits, tok, ll, offc, raw, esc, n, pos, st) }
}

/// Runs `n` operations of a flat chunk from bit `pos` of `raw` (delta literals).
#[inline(never)]
#[allow(clippy::too_many_arguments)]
pub(super) unsafe fn exec_flat_delta_wasm(
    dst: *mut u8,
    lits: *const u8,
    tok: *const u8,
    ll: *const u8,
    offc: *const u8,
    raw: *const u8,
    esc: *const u8,
    n: usize,
    pos: usize,
    st: &mut [usize; 4],
) {
    // SAFETY: as the caller guarantees.
    unsafe { exec_loop::<true, true>(dst, lits, tok, ll, offc, raw, esc, n, pos, st) }
}

// ---------------------------------------------------------------------------------------
// Entry loops: chunks of blocks of type 4, and of blocks whose content stays in place.

/// Stores the 32 literals (a, b) at dst added to their references, which start in the content
/// at s, with x + 1 bytes of it left, continue in the output at out and repeat every r bytes
/// (Go's dcross).
#[cold]
#[inline(never)]
unsafe fn store_delta_cross(
    dst: *mut u8,
    s: *const u8,
    x: usize,
    out: *const u8,
    r: usize,
    a: v128,
    b: v128,
) {
    let mut lv = [0u8; 32];
    // SAFETY: the reference's r bytes are the x + 1 left in the content at s, r > x, and those
    // of the output before dst; dst has 32 writable bytes.
    unsafe {
        v128_store(lv.as_mut_ptr().cast(), a);
        v128_store(lv.as_mut_ptr().add(16).cast(), b);
        for (j, v) in lv.iter_mut().enumerate() {
            let k = j % r;
            let p = if k <= x { s.add(k) } else { out.add(k - x - 1) };
            *v = v.wrapping_add(*p);
        }
        copy32(dst, lv.as_ptr());
    }
}

/// Copies a match of ml bytes from the content at s, with x + 1 < ml bytes of it left, then from
/// the output at out on (Go's cross and crossbytes): byte by byte, as past the output's bytes
/// before dst it copies those it wrote.
#[cold]
#[inline(never)]
unsafe fn copy_cross(dst: *mut u8, s: *const u8, x: usize, out: *const u8, ml: usize) {
    // SAFETY: the content has x + 1 bytes at s; past them, byte j is in the output before
    // dst + j, as the offset is above 0; dst has ml writable bytes.
    unsafe {
        for j in 0..ml {
            let p = if j <= x { s.add(j) } else { out.add(j - x - 1) };
            *dst.add(j) = *p;
        }
    }
}

/// Copies an escaped match of ml bytes from src 32 bytes at a time, the last step ending exactly.
#[cold]
#[inline(never)]
unsafe fn copy_long(dst: *mut u8, src: *const u8, ml: usize) {
    // SAFETY: ml > 32; src has ml readable bytes, in the content or before dst + ml, and dst ml
    // writable bytes.
    unsafe {
        let mut i = 0;
        while i + 32 < ml {
            copy32(dst.add(i), src.add(i));
            i += 32;
        }
        copy32(dst.add(ml - 32), src.add(ml - 32));
    }
}

/// The state of an entry loop (Go `functionEnt`): that of [`exec_loop`], with BASE the address
/// of position 0, LIM the last position an operation may start at without writing at END or
/// later, and with RELOC the output at OUT, which starts at position CL, and DELTA, the distance
/// from position 0 to the content; and the phrase book.
struct EntLoop<'a> {
    base: usize,
    dp: *mut u8,
    lits: *const u8,
    litp: *const u8,
    raw: *const u8,
    pos: usize,
    esc: *const u8,
    last: usize,
    st: &'a mut [usize; 4],
    lim: usize,
    end: usize,
    out: *const u8,
    cl: usize,
    delta: usize,
    book: *const u8,
    dir: *const u32,
    mask: usize,
}

impl<'a> EntLoop<'a> {
    #[allow(clippy::too_many_arguments)]
    #[inline(always)]
    fn new(
        out: *mut u8,
        lits: *const u8,
        raw: *const u8,
        esc: *const u8,
        pos: usize,
        st: &'a mut [usize; 4],
        book: *const u8,
        dir: *const u32,
        mask: usize,
        end: usize,
        cont: *const u8,
        cl: usize,
    ) -> Self {
        let base = out.addr().wrapping_sub(cl);
        EntLoop {
            base,
            dp: out.wrapping_add(st[0] - cl),
            lits,
            litp: lits.wrapping_add(st[1]),
            raw,
            pos,
            esc,
            last: st[2],
            st,
            // An operation writes 32 literals, and up to 64 bytes after up to 32 literals.
            lim: end.saturating_sub(96),
            end,
            out,
            cl,
            // Sources before the output are read in the content, at their address plus DELTA, as
            // in Go: from another allocation, so through exposed provenance.
            delta: cont.expose_provenance().wrapping_sub(base),
            book,
            dir,
            mask,
        }
    }

    /// The output position.
    #[inline(always)]
    fn d(&self) -> usize {
        self.dp.addr().wrapping_sub(self.base)
    }

    /// Writes the state back.
    #[inline(always)]
    fn done(self) {
        self.st[0] = self.d();
        self.st[1] = self.litp.addr() - self.lits.addr();
        self.st[2] = self.last;
    }

    /// Returns the address of the source s, in the content when it is before the output, and
    /// the bytes of the content left from s, minus 1: above any length when s is in the output,
    /// where it wraps (Go's `relocate`).
    #[inline(always)]
    fn reloc(&self, s: *const u8) -> (*const u8, usize) {
        let x = self.out.addr().wrapping_sub(s.addr()).wrapping_sub(1);
        let a = if x < self.cl {
            core::ptr::with_exposed_provenance(s.addr().wrapping_add(self.delta))
        } else {
            s
        };
        (a, x)
    }

    /// Stores the first 32 literals of an operation at position d, added to their references
    /// with DELTA as [`step_op`] does; with RELOC, references before the output read the content,
    /// and those with fewer than 32 bytes of it left continue in the output.
    #[inline(always)]
    unsafe fn lits<const DELTA: bool, const FLAT: bool, const RELOC: bool>(&mut self, d: usize) {
        // SAFETY: rule 2 covers the literals, and the operation starts 96 bytes before end;
        // r <= d keeps the reference at position 0 or later, in the content with its padding
        // or in the output, and its 32 bytes end at most at dp + 32.
        unsafe {
            if !DELTA {
                return copy32(self.dp, self.litp);
            }
            let (a, b) = (ld16(self.litp), ld16(self.litp.add(16)));
            let r = if FLAT {
                self.last.max(MAX_LEN).min(d)
            } else {
                self.last.min(d)
            };
            let mut s = self.dp.wrapping_sub(r).cast_const();
            if RELOC {
                let x;
                (s, x) = self.reloc(s);
                if x < MAX_LEN - 1 {
                    return store_delta_cross(self.dp, s, x, self.out, r, a, b);
                }
            }
            if FLAT || r >= MAX_LEN {
                v128_store(self.dp.cast(), i8x16_add(a, ld16(s)));
                v128_store(self.dp.add(16).cast(), i8x16_add(b, ld16(s.add(16))));
            } else {
                store_delta_short(self.dp, r, a, b);
            }
        }
    }

    /// Moves past len literals of the operation at position d, whose first 32 are stored; from
    /// 33 on the length is 33 plus an escape. Returns false, before it takes the escape, if the
    /// literals and 64 bytes after them could reach end: the operation then runs in exec_ent.
    #[inline(always)]
    unsafe fn lit_len(&mut self, d: usize, mut len: usize) -> bool {
        // SAFETY: the literals and their 32 bytes of slack are in lits and before end.
        unsafe {
            if len > MAX_LEN {
                let e = usize::from(*self.esc);
                if d + e + 1 > self.lim {
                    return false;
                }
                self.esc = self.esc.add(1);
                len = MAX_LEN + 1 + e;
                copy_tail32(self.dp.add(32), self.litp.add(32), e + 1);
            }
            self.dp = self.dp.add(len);
            self.litp = self.litp.add(len);
        }
        true
    }

    /// Copies an entry with code ml (Go `entry`): its number is 2^n-1 plus n raw bits, with
    /// n = ml - 34, which it takes from w as [`EntLoop::op`] takes offset bits.
    #[inline(always)]
    unsafe fn entry(&mut self, ml: usize, w: &mut u64) {
        // SAFETY: dir has mask + 1 entries, and the book PAD bytes at each offset in it; the
        // operation's 64 bytes are before end.
        unsafe {
            let nb = ml - 34;
            let m = (1u64 << nb) - 1;
            let v = *w & m;
            *w >>= nb;
            self.pos += nb;
            let e = *self.dir.add((v + m) as usize & self.mask) as usize;
            let p = self.book.add(e & 0xffffff);
            copy32(self.dp, p);
            copy32(self.dp.add(32), p.add(32));
            self.dp = self.dp.add(e >> 24);
        }
    }

    /// Copies the match with length code ml as [`step_op`] does, with RELOC from the content
    /// where it starts before the output, and byte by byte where it needs more of it than is
    /// left. Escaped matches end exactly. Returns false for a match past end, which makes the
    /// block corrupt.
    #[inline(always)]
    unsafe fn copy<const FLAT: bool, const RELOC: bool>(&mut self, mut ml: usize) -> bool {
        // SAFETY: r <= d keeps the source at position 0 or later, in the content with its
        // padding or in the output, and its 32 bytes end at most at dp + 32; a raised r is at
        // most 32, and FLAT operations start at 32 or later. Escaped matches end at end at the
        // latest, the others write 32 bytes of the operation's 96.
        unsafe {
            let d = self.d();
            let r = if FLAT {
                self.last.max(ml.min(MAX_LEN)).min(d)
            } else {
                self.last.min(d)
            };
            let (mut a, mut x) = (self.dp.wrapping_sub(r).cast_const(), usize::MAX);
            if RELOC {
                (a, x) = self.reloc(a);
            }
            if ml > MAX_LEN {
                if !FLAT && r < MAX_LEN {
                    self.st[3] = 1;
                }
                ml = MAX_LEN + 1 + usize::from(*self.esc);
                self.esc = self.esc.add(1);
                if d + ml > self.end {
                    self.st[3] = 1;
                    return false;
                }
            }
            if x < ml {
                copy_cross(self.dp, a, x, self.out, ml);
            } else if ml <= MAX_LEN {
                copy32(self.dp, a);
                // In the content, x is below the offset, so only matches in the output overlap.
                if !FLAT && r < ml {
                    copy_overlap_fixup(self.dp, r);
                }
            } else {
                copy_long(self.dp, a, ml);
            }
            self.dp = self.dp.add(ml);
        }
        true
    }

    /// Runs an operation with token t, literal length len (0 without literals) and offset
    /// symbol sym (0 for a repeat or an entry), taking its raw bits from w, which it loads first
    /// with load (Go `opEnt`). Returns false if it stopped before the operation, or for a match
    /// past end.
    #[inline(always)]
    unsafe fn op<const DELTA: bool, const FLAT: bool, const RELOC: bool>(
        &mut self,
        t: usize,
        len: usize,
        sym: usize,
        load: bool,
        w: &mut u64,
    ) -> bool {
        // SAFETY: as for the loops; rule 3 covers the raw word at pos.
        unsafe {
            let d = self.d();
            if d > self.lim {
                return false;
            }
            self.lits::<DELTA, FLAT, RELOC>(d);
            if !self.lit_len(d, len) {
                return false;
            }
            if load {
                *w = self.raw.add(self.pos >> 3).cast::<u64>().read_unaligned() >> (self.pos & 7);
            }
            if t >= 136 {
                self.entry(t >> 2, w);
                return true;
            }
            let e = OFF_TAB_WASM[sym];
            let nb = ((e >> 32) & 0xff) as usize;
            let o = (e >> 40) as usize + (*w as u32 & e as u32) as usize;
            *w >>= nb;
            self.pos += nb;
            if o != 0 {
                self.last = o;
            }
            self.copy::<FLAT, RELOC>(t >> 2)
        }
    }
}

/// The entry loops (Go `functionEnt`): [`exec_loop`]'s batches with a stop before an operation
/// that could write at end or later, a branch for entries, and with RELOC the content in place.
/// Returns how many operations ran.
///
/// # Safety
///
/// As for [`EntFn`].
#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn batch_ent<const DELTA: bool, const FLAT: bool, const RELOC: bool>(
    out: *mut u8,
    lits: *const u8,
    mut tokp: *const u8,
    mut llp: *const u8,
    mut offp: *const u8,
    raw: *const u8,
    esc: *const u8,
    n: usize,
    pos: usize,
    st: &mut [usize; 4],
    book: *const u8,
    dir: *const u32,
    mask: usize,
    end: usize,
    cont: *const u8,
    cl: usize,
) -> usize {
    const ONES: u64 = 0x0101_0101_0101_0101;
    // SAFETY: rule 3: tok is readable 7 tokens past the last operation, so 8 bytes from any
    // operation; ll and offc 8 bytes past the values the operations before a batch use.
    unsafe {
        let mut s = EntLoop::new(out, lits, raw, esc, pos, st, book, dir, mask, end, cont, cl);
        let mut w = 0;
        let ran = 'run: {
            let mut k = 0;
            while k < n {
                let mut tw = tokp.cast::<u64>().read_unaligned();
                tokp = tokp.add(8);
                // Entries, tokens from 136 on, have bit 7 and one of bits 3-6, and no offset
                // symbol: adding 0x78 to bits 3-6 carries into bit 7 of the byte only.
                let ent = ((tw & 0x7878_7878_7878_7878) + 0x7878_7878_7878_7878)
                    & tw
                    & 0x8080_8080_8080_8080;
                let mut lw = expand8((tw >> 1) & ONES, &mut llp);
                let mut sw = expand8(!(tw | ent >> 7) & ONES, &mut offp);
                let b = |w: u64| w as u8 as usize;
                if n - k >= 8 {
                    for i in 0..4 {
                        if !s.op::<DELTA, FLAT, RELOC>(b(tw), b(lw), b(sw), true, &mut w) {
                            break 'run k + 2 * i;
                        }
                        let (t1, l1, s1) = (b(tw >> 8), b(lw >> 8), b(sw >> 8));
                        if !s.op::<DELTA, FLAT, RELOC>(t1, l1, s1, false, &mut w) {
                            break 'run k + 2 * i + 1;
                        }
                        (tw, lw, sw) = (tw >> 16, lw >> 16, sw >> 16);
                    }
                } else {
                    // The tail loads the raw bits of each operation.
                    for i in 0..n - k {
                        if !s.op::<DELTA, FLAT, RELOC>(b(tw), b(lw), b(sw), true, &mut w) {
                            break 'run k + i;
                        }
                        (tw, lw, sw) = (tw >> 8, lw >> 8, sw >> 8);
                    }
                }
                k += 8;
            }
            n
        };
        s.done();
        ran
    }
}

/// Writes the [`EntFn`] loops of the wasm tier.
macro_rules! ent_fns {
    ($($(#[$doc:meta])* $name:ident = <$delta:literal, $flat:literal, $reloc:literal>;)*) => {$(
        $(#[$doc])*
        ///
        /// # Safety
        ///
        /// As for [`EntFn`].
        #[inline(never)]
        #[allow(clippy::too_many_arguments)]
        pub(super) unsafe fn $name(
            dst: *mut u8,
            lits: *const u8,
            tok: *const u8,
            ll: *const u8,
            offc: *const u8,
            raw: *const u8,
            esc: *const u8,
            n: usize,
            pos: usize,
            st: &mut [usize; 4],
            book: *const u8,
            dir: *const u32,
            mask: usize,
            end: usize,
            cont: *const u8,
            cl: usize,
        ) -> usize {
            // SAFETY: as the caller guarantees.
            unsafe {
                batch_ent::<$delta, $flat, $reloc>(
                    dst, lits, tok, ll, offc, raw, esc, n, pos, st, book, dir, mask, end, cont, cl,
                )
            }
        }
    )*};
}

ent_fns! {
    /// Runs up to n operations of a chunk with entries, from bit pos of raw, and returns how
    /// many it ran, as `exec_ent_neon` does.
    exec_ent_wasm = <false, false, false>;
    /// [`exec_ent_wasm`] for chunks with delta literals.
    exec_ent_delta_wasm = <true, false, false>;
    /// [`exec_ent_wasm`] for chunks with the no-overlap flag, whose operations must start at
    /// position 32 or later.
    exec_ent_flat_wasm = <false, true, false>;
    /// [`exec_ent_flat_wasm`] for chunks with delta literals.
    exec_ent_flat_delta_wasm = <true, true, false>;
    /// [`exec_ent_wasm`] for any chunk of a block whose content stays in place, with PAD
    /// readable bytes after it: dst is the output, which starts at position cl.
    exec_reloc_wasm = <false, false, true>;
    /// [`exec_reloc_wasm`] for chunks with delta literals.
    exec_reloc_delta_wasm = <true, false, true>;
    /// [`exec_reloc_wasm`] for chunks with the no-overlap flag.
    exec_reloc_flat_wasm = <false, true, true>;
    /// [`exec_reloc_flat_wasm`] for chunks with delta literals.
    exec_reloc_flat_delta_wasm = <true, true, true>;
}

const _: EntStatsFn = ent_stats;
const _: [EntFn; 8] = [
    exec_ent_wasm,
    exec_ent_delta_wasm,
    exec_ent_flat_wasm,
    exec_ent_flat_delta_wasm,
    exec_reloc_wasm,
    exec_reloc_delta_wasm,
    exec_reloc_flat_wasm,
    exec_reloc_flat_delta_wasm,
];

#[cfg(test)]
mod tests {
    use super::super::decode::{Chunk, ent_stats, ll_stats, off_stats, tok_stats};
    use super::super::decode_tests::Rng;
    use super::super::exec::{Tier, exec_flat_go, exec_go};
    use super::super::{MAX_LEN, SLACK};
    use super::*;
    use crate::guard::Buffer;

    #[test]
    fn simd_tables_wasm() {
        assert_eq!(OFF_TAB_WASM[0], 0);
        for (s, &e) in OFF_TAB_WASM.iter().enumerate().skip(1) {
            let nb = OFF_TAB[s] >> 24;
            assert_eq!(
                (e >> 40, (e >> 32) as u8 as u32, e as u32),
                (u64::from(OFF_TAB[s] & 0xffffff), nb, (1 << nb) - 1),
                "symbol {s}"
            );
        }
        assert_eq!(PERM0[0], [0; 16]);
        assert_eq!(PERM1[0], [0; 16]);
        for r in 1..16 {
            for i in 0..16 {
                assert_eq!(PERM0[r][i] as usize, i % r, "PERM0 row {r} lane {i}");
                assert_eq!(PERM1[r][i] as usize, (16 + i) % r, "PERM1 row {r} lane {i}");
            }
        }
    }

    /// Returns n bytes of g against a guard boundary, starting with b.
    fn at<'g>(g: &'g mut Buffer, b: &[u8], n: usize, at_end: bool) -> &'g mut [u8] {
        let s = g.slice(n, at_end);
        s.copy_from_slice(&b[..n]);
        s
    }

    /// The stats sums and validity flags are exact across the u16 flush intervals (128, 256 and
    /// 512 vectors: 2, 4 and 8 KiB) up to 1 MiB, including worst-case and boundary byte fills.
    /// So are the entry stats, with entry tokens with and without bit 0 (198, 199).
    #[test]
    fn simd_stats_wasm_long() {
        let mut rng = Rng(10);
        for n in [
            2000,
            2032,
            2048,
            2064,
            4080,
            4096,
            4103,
            4112,
            8176,
            8192,
            8208,
            1 << 16,
            70000,
            1 << 17,
            1 << 20,
        ] {
            for fill in [0xff, 135, 136, 33, 34, 175, 176, 198, 199, 1, 0] {
                let mut b = vec![fill; n];
                if fill == 0 {
                    rng.read(&mut b);
                }
                let b = &b[..];
                let w = (
                    tok_stats(Tier::Wasm, b),
                    ll_stats(Tier::Wasm, b),
                    off_stats(Tier::Wasm, b),
                );
                let g = (
                    tok_stats(Tier::Go, b),
                    ll_stats(Tier::Go, b),
                    off_stats(Tier::Go, b),
                );
                let (sum, codes): (usize, usize) = (
                    b.iter().map(|&v| usize::from(v)).sum(),
                    b.iter().map(|&v| usize::from(v >> 2)).sum(),
                );
                assert_eq!((w.1.0, w.0.0), (sum, codes), "length {n} fill {fill}");
                assert_eq!(
                    (w.0.4, w.1.2, w.2.1),
                    (g.0.4, g.1.2, g.2.1),
                    "length {n} fill {fill}"
                );
                if g.0.4 {
                    assert_eq!(w.0, g.0, "tok_stats length {n} fill {fill}");
                }
                if g.1.2 {
                    assert_eq!(w.1, g.1, "ll_stats length {n} fill {fill}");
                }
                if g.2.1 {
                    assert_eq!(w.2, g.2, "off_stats length {n} fill {fill}");
                }
                let (we, ge) = (ent_stats(Tier::Wasm, b), ent_stats(Tier::Go, b));
                assert_eq!(we.6, ge.6, "ent_stats length {n} fill {fill}");
                if ge.6 {
                    assert_eq!(we, ge, "ent_stats length {n} fill {fill}");
                }
            }
        }
    }

    /// The loops keep to the memory rules for any stream bytes, read as exec_go reads them
    /// (see the module docs): buffers end at guard canaries where exec_go's reads and writes
    /// end, and dst starts at one every other run. Valid streams also match exec_go /
    /// exec_flat_go byte for byte.
    #[test]
    fn simd_exec_wasm_any_bytes() {
        let mut rng = Rng(9);
        let mut g: [Buffer; 7] = core::array::from_fn(|_| Buffer::new(1 << 20).unwrap());
        let [g0, g1, g2, g3, g4, g5, g6] = &mut g;
        for i in 0..20_000 {
            let (delta, flat) = (i & 1 != 0, i & 2 != 0);
            let n = rng.intn(40);
            let mut v = [
                vec![0u8; n + 7],
                vec![0; 1000],
                vec![0; 1000],
                vec![0; 1000],
            ];
            for s in &mut v {
                rng.read(s);
            }
            // Mix arbitrary streams, partially-valid streams (as in exec_neon), and valid streams
            // compared byte-for-byte with exec_go / exec_flat_go.
            match (i >> 2) & 3 {
                1 => {
                    v[0].iter_mut().for_each(|t| *t %= 136);
                    v[1].iter_mut().for_each(|l| *l %= 40);
                }
                2 | 3 => {
                    v[0].iter_mut().for_each(|t| *t %= 136);
                    v[1].iter_mut().for_each(|l| *l = 1 + (*l % 33));
                    v[2].iter_mut().for_each(|o| *o = 1 + (*o % 175));
                }
                _ => {}
            }
            let [tok, ll, offc, esc] = &v;
            let (d0, l0) = (
                rng.intn(100) + if flat { MAX_LEN } else { 0 },
                rng.intn(100),
            );
            let (mut d, mut l, mut li, mut oi, mut gi, mut bits) = (d0, l0, 0, 0, 0, 0);
            for &t in &tok[..n] {
                let t = usize::from(t);
                if t & 2 != 0 {
                    let mut n = usize::from(ll[li]);
                    li += 1;
                    if n > MAX_LEN {
                        n += usize::from(esc[gi]);
                        gi += 1;
                    }
                    (d, l) = (d + n, l + n);
                }
                if t & 1 == 0 {
                    bits += (OFF_TAB[usize::from(offc[oi])] >> 24) as usize;
                    oi += 1;
                }
                let mut ml = t >> 2;
                if ml > MAX_LEN {
                    ml += usize::from(esc[gi]);
                    gi += 1;
                }
                d += ml;
            }
            let mut raw = vec![0; bits / 8 + 8];
            rng.read(&mut raw);
            let (mut lv, mut dv) = (vec![0; l + SLACK], vec![0; d + SLACK]);
            rng.read(&mut lv);
            rng.read(&mut dv);
            let c = Chunk {
                tok: at(g0, tok, n + 7, true),
                ll: at(g1, ll, li + 8, true),
                offc: at(g2, offc, oi + 8, true),
                esc: at(g3, esc, gi, true),
                raw: at(g4, &raw, raw.len(), true),
                n_tok: n,
                n_ll: li,
                n_off: oi,
                n_esc: gi,
                bits,
                delta,
                flat,
            };
            let (dst, lits) = (
                at(g5, &dv, dv.len(), i & 16 != 0),
                at(g6, &lv, lv.len(), true),
            );
            let before = dst[..d0].to_vec();
            let mut st = [d0, l0, 1 + rng.intn(1 << 20), 0];
            let mut sg = st;
            let valid = tok[..n].iter().all(|&t| t <= 135)
                && ll[..li].iter().all(|&x| (1..=33).contains(&x))
                && offc[..oi].iter().all(|&x| (1..=175).contains(&x));
            if flat {
                // SAFETY: simd128 is enabled, the counts above are what the tokens read,
                // and dst and lits end SLACK bytes past what exec_go uses.
                unsafe { Tier::Wasm.exec_flat(dst, lits, &c, 0, n, [0; 4], &mut st) };
            } else {
                // SAFETY: as above.
                unsafe { Tier::Wasm.exec(dst, lits, &c, n, &mut st) };
            }
            assert!(
                st[0] <= d && st[1] <= l && dst[..d0] == before[..],
                "case {i} (delta {delta}, flat {flat}): state {st:?}, exec_go ends at {d}, {l}"
            );
            if valid {
                let mut dst_go = dv;
                if flat {
                    exec_flat_go(&mut dst_go, lits, &c, 0, n, [0; 4], &mut sg);
                } else {
                    exec_go(&mut dst_go, lits, &c, n, &mut sg);
                }
                assert_eq!(
                    st, sg,
                    "case {i} (delta {delta}, flat {flat}): state mismatch"
                );
                assert_eq!(
                    dst[..st[0]],
                    dst_go[..sg[0]],
                    "case {i} (delta {delta}, flat {flat}): output mismatch"
                );
            }
        }
    }
}
