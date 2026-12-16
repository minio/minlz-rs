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
//! The loops run a chunk's operations through raw pointers, in batches of 8 tokens: the token,
//! literal length and offset streams are expanded into 8 bytes of lane values with shifts and
//! `i8x16_swizzle`, the raw offset bits of a pair of operations are read once, and literals
//! and matches are copied 16 bytes at a time.
//!
//! Each statistics pass is 16 lanes of one-bit classifications plus exact sums:
//! `i8x16_bitmask` turns a comparison into the lane mask in one instruction, and
//! `u16x8_extadd_pairwise_u8x16` / `i32x4_extadd_pairwise_i16x8` widen and sum 16 bytes
//! into four 32-bit lanes, exact for every byte value.

use core::arch::wasm32::*;

#[inline(always)]
unsafe fn ld16(p: *const u8) -> v128 {
    // SAFETY: the caller guarantees 16 readable bytes.
    unsafe { v128_load(p.cast()) }
}

#[inline(always)]
fn hsum(v: v128) -> usize {
    (i32x4_extract_lane::<0>(v)
        + i32x4_extract_lane::<1>(v)
        + i32x4_extract_lane::<2>(v)
        + i32x4_extract_lane::<3>(v)) as usize
}

/// Returns the summed match length codes of `b`, the operations with literals, the repeats and
/// the escaped matches over the first `b.len() & !15` bytes, and whether every token there is at
/// most 135 (Go `simdTokStatsAVX2`).
pub(crate) fn tok_stats(b: &[u8]) -> (usize, usize, usize, usize, usize, bool) {
    let n = b.len() & !15;
    let (mut out, mut lit, mut rep, mut esc) = (i32x4_splat(0), 0usize, 0usize, 0usize);
    let mut bad_v = i8x16_splat(0);
    let max135 = u8x16_splat(135);
    let p = b.as_ptr();
    let mut i = 0;
    // SAFETY: 16 tokens are read while i + 16 <= n.
    // Over <= 2048 bytes (128 iters), max u16 lane sum is 128 * 2 * 63 = 16,128 < 32,768.
    unsafe {
        while i < n {
            let chunk_end = (i + 2048).min(n);
            let mut acc16 = i16x8_splat(0);
            while i < chunk_end {
                let v = ld16(p.add(i));
                lit += i8x16_bitmask(i16x8_shl(v, 6)).count_ones() as usize;
                rep += i8x16_bitmask(i16x8_shl(v, 7)).count_ones() as usize;
                esc += i8x16_bitmask(v128_and(i16x8_shl(v, 5), v)).count_ones() as usize;
                bad_v = v128_or(bad_v, u8x16_sub_sat(v, max135));
                acc16 = i16x8_add(acc16, u16x8_extadd_pairwise_u8x16(u8x16_shr(v, 2)));
                i += 16;
            }
            out = i32x4_add(out, i32x4_extadd_pairwise_i16x8(acc16));
        }
    }
    (hsum(out), lit, rep, esc, n, !v128_any_true(bad_v))
}

/// Returns the sum of the literal lengths and how many are 33 over the first `b.len() & !15`
/// bytes, and whether every length there is 1 to 33. The sum is exact for any bytes.
pub(crate) fn ll_stats(b: &[u8]) -> (usize, usize, usize, bool) {
    let n = b.len() & !15;
    let (mut sum, mut esc) = (i32x4_splat(0), 0usize);
    let mut bad_v = i8x16_splat(0);
    let p = b.as_ptr();
    let (one, max_m1, v33) = (u8x16_splat(1), u8x16_splat(32), u8x16_splat(33));
    let mut i = 0;
    // SAFETY: 16 lengths are read while i + 16 <= n.
    // Over <= 1024 bytes (64 iters), max u16 lane sum is 64 * 2 * 255 = 32,640 < 32,768.
    unsafe {
        while i < n {
            let chunk_end = (i + 1024).min(n);
            let mut acc16 = i16x8_splat(0);
            while i < chunk_end {
                let v = ld16(p.add(i));
                acc16 = i16x8_add(acc16, u16x8_extadd_pairwise_u8x16(v));
                esc += i8x16_bitmask(i8x16_eq(v, v33)).count_ones() as usize;
                bad_v = v128_or(bad_v, u8x16_sub_sat(i8x16_sub(v, one), max_m1));
                i += 16;
            }
            sum = i32x4_add(sum, i32x4_extadd_pairwise_i16x8(acc16));
        }
    }
    (hsum(sum), esc, n, !v128_any_true(bad_v))
}

/// Returns the raw offset bits of the symbols over the first `b.len() & !15` bytes, and whether
/// every symbol there is 1 to 175.
pub(crate) fn off_stats(b: &[u8]) -> (usize, usize, bool) {
    let n = b.len() & !15;
    let mut bits = i32x4_splat(0);
    let mut bad_v = i8x16_splat(0);
    let p = b.as_ptr();
    let (one, max_m1) = (u8x16_splat(1), u8x16_splat(174));
    let mut i = 0;
    // SAFETY: 16 symbols are read while i + 16 <= n.
    // Over <= 4096 bytes (256 iters), max u16 lane sum is 256 * 2 * 30 = 15,360 < 32,768.
    unsafe {
        while i < n {
            let chunk_end = (i + 4096).min(n);
            let mut acc16 = i16x8_splat(0);
            while i < chunk_end {
                let v = ld16(p.add(i));
                acc16 = i16x8_add(
                    acc16,
                    u16x8_extadd_pairwise_u8x16(u8x16_sub_sat(u8x16_shr(v, 3), one)),
                );
                bad_v = v128_or(bad_v, u8x16_sub_sat(i8x16_sub(v, one), max_m1));
                i += 16;
            }
            bits = i32x4_add(bits, i32x4_extadd_pairwise_i16x8(acc16));
        }
    }
    (hsum(bits), n, !v128_any_true(bad_v))
}

// ---------------------------------------------------------------------------------------
// Batched operation loops (8-token NEON-style expansion + paired raw-bit loads).

use super::{MAX_LEN, OFF_TAB};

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

#[repr(C, align(16))]
struct PermTab([[u8; 16]; 16]);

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

static PERM0: PermTab = PermTab(perm_tabs().0);
static PERM1: PermTab = PermTab(perm_tabs().1);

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
    // Exclusive prefix sum in each byte: `f * (ONES - 1) == f * ONES - f`. Since each byte of `f`
    // is 0 or 1, `f.count_ones()` equals the sum of bytes (replacing a second `imulq` with `popcnt`).
    let idx = f.wrapping_mul(ONES - 1) | ((f ^ ONES) << 7);
    // SAFETY: *p has 8 readable bytes; valid indices are 0..=7, inactive lanes are >= 0x80 (zeroed).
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

/// Copies `rem` bytes (`rem > 0`) in 32-byte SIMD steps (used for escaped literal/match tails
/// past the first 32 bytes). Takes only register values so callers never spill locals to the
/// wasm shadow stack.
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

/// Fixes up an overlapping short match (`r < ml <= 32`) AFTER `copy32(dst, dst - r)` has already
/// run: for `1 <= r < 16`, bytes `< dst` were untouched so `PERM0`/`PERM1` swizzles produce all
/// 32 bytes; for `16 <= r < 32`, `[dst..dst+16]` already holds the exact first 16 bytes so only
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
            v128_store(dst.cast(), i8x16_swizzle(v, ld16(PERM0.0[r].as_ptr())));
            v128_store(
                dst.add(16).cast(),
                i8x16_swizzle(v, ld16(PERM1.0[r].as_ptr())),
            );
        } else {
            let b = ld16(dst.sub(r - 16));
            v128_store(dst.add(16).cast(), b);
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

/// Plain-literal, non-escaped operation with `last_cur` already resolved for this op, so `rawp`,
/// `rw`, `ot`, `nb`, `pos`, and `sw` are all dead during both 32-byte SIMD copies.
#[inline(always)]
unsafe fn step_plain_no_esc<const FLAT: bool>(
    dst_base: *mut u8,
    dp: &mut *mut u8,
    litp: &mut *const u8,
    last_cur: usize,
    ml: usize,
    ll: usize,
) {
    // SAFETY: caller checked c.readable() and keeps memory rules 1-4; ll <= MAX_LEN, ml <= MAX_LEN.
    unsafe {
        let cur_dp = *dp;
        let cur_lp = *litp;
        copy32(cur_dp, cur_lp);
        let m_dp = cur_dp.add(ll);
        *litp = cur_lp.add(ll);
        let nd = m_dp.addr() - dst_base.addr();
        if FLAT {
            let r = last_cur.max(ml).min(nd);
            copy32(m_dp, m_dp.sub(r));
        } else {
            let r = last_cur.min(nd);
            copy32(m_dp, m_dp.sub(r));
            if r < ml {
                copy_overlap_fixup(m_dp, r);
            }
        }
        *dp = m_dp.add(ml);
    }
}

/// Runs one expanded operation using running `dp`/`litp`/`escp` pointers and register-resident
/// `err` (no `&mut` escapes to `#[inline(never)]` helpers).
/// When `NO_ESC` is true, the caller proved `ll <= MAX_LEN` and `ml_in <= MAX_LEN`, so the
/// entire operation runs straight-line with no escape branches or `copy_tail32` loops.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn step_op<const DELTA: bool, const FLAT: bool, const LOAD_RAW: bool, const NO_ESC: bool>(
    dst_base: *mut u8,
    rawp: *const u8,
    escp: &mut *const u8,
    dp: &mut *mut u8,
    litp: &mut *const u8,
    last: &mut usize,
    pos: &mut usize,
    rw: &mut u64,
    err: &mut usize,
    ml_in: usize,
    mut ll: usize,
    sym: usize,
) {
    // SAFETY: caller checked c.readable() and keeps memory rules 1-4.
    unsafe {
        if LOAD_RAW {
            *rw = rawp.add(*pos >> 3).cast::<u64>().read_unaligned() >> (*pos & 7);
        }
        let ot = *OFF_TAB_WASM.get_unchecked(sym);
        let nb = ((ot >> 32) & 0xff) as usize;
        let o = (ot >> 40) as usize + ((*rw as u32 & ot as u32) as usize);
        *pos += nb;
        if LOAD_RAW {
            *rw >>= nb;
        }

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
        if !NO_ESC && ll > MAX_LEN {
            let e = **escp as usize;
            *escp = escp.add(1);
            ll = (MAX_LEN + 1) + e;
            copy_tail32(cur_dp.add(32), cur_lp.add(32), e + 1);
        }
        let m_dp = cur_dp.add(ll);
        *litp = cur_lp.add(ll);
        if o != 0 {
            *last = o;
        }
        let nd = m_dp.addr() - dst_base.addr();
        let mut ml = ml_in;
        if FLAT {
            let r = if NO_ESC {
                (*last).max(ml).min(nd)
            } else {
                (*last).max(ml.min(MAX_LEN)).min(nd)
            };
            let sp = m_dp.sub(r);
            copy32(m_dp, sp);
            if !NO_ESC && ml > MAX_LEN {
                let e = **escp as usize;
                *escp = escp.add(1);
                ml = (MAX_LEN + 1) + e;
                copy_tail32(m_dp.add(32), sp.add(32), e + 1);
            }
        } else {
            let r = (*last).min(nd);
            if NO_ESC || ml <= MAX_LEN {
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
                    copy_tail32(m_dp, m_dp.sub(r), ml);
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
        let (mut dp, mut litp, mut last) = (dst.add(st[0]), lits.add(st[1]), st[2]);
        let (mut rw, mut err) = (0u64, st[3]);
        while left >= 8 {
            let mut tw = tokp.cast::<u64>().read_unaligned();
            tokp = tokp.add(8);
            let mut lw = expand8((tw >> 1) & ONES, &mut llp);
            let mut sw = expand8(!tw & ONES, &mut offp);
            // SWAR escape check across all 8 ops: ll == 33 has bits 5 & 0 set (valid ll <= 33);
            // ml == 33 (tok in 132..=135) has bits 7 & 2 set (valid tok <= 135). Neither shift
            // bleeds across byte boundaries into the masked bit.
            let has_esc = (((lw & (lw >> 5)) & ONES) | ((tw & (tw >> 5)) & (ONES << 2))) != 0;
            if !has_esc {
                if !DELTA {
                    // Unroll all 8 plain-literal ops straight-line for both `exec_flat_wasm` and
                    // `exec_wasm`, decoding each pair's two offsets and advancing `pos` up front
                    // so `rw`, `ot0/ot1`, `nb0/nb1`, and `pos` are dead during both 32B copies.
                    macro_rules! pair {
                        ($s0:expr, $s1:expr) => {{
                            let mut rw_p =
                                rawp.add(pos >> 3).cast::<u64>().read_unaligned() >> (pos & 7);
                            let ot0 = *OFF_TAB_WASM.get_unchecked(((sw >> $s0) as u8) as usize);
                            let ot1 = *OFF_TAB_WASM.get_unchecked(((sw >> $s1) as u8) as usize);
                            let nb0 = ((ot0 >> 32) & 0xff) as usize;
                            let nb1 = ((ot1 >> 32) & 0xff) as usize;
                            let o0 = (ot0 >> 40) as usize + ((rw_p as u32 & ot0 as u32) as usize);
                            rw_p >>= nb0;
                            let o1 = (ot1 >> 40) as usize + ((rw_p as u32 & ot1 as u32) as usize);
                            pos += nb0 + nb1;
                            if o0 != 0 {
                                last = o0;
                            }
                            let last0 = last;
                            if o1 != 0 {
                                last = o1;
                            }
                            step_plain_no_esc::<FLAT>(
                                dst,
                                &mut dp,
                                &mut litp,
                                last0,
                                ((tw >> $s0) as u8 >> 2) as usize,
                                ((lw >> $s0) as u8) as usize,
                            );
                            step_plain_no_esc::<FLAT>(
                                dst,
                                &mut dp,
                                &mut litp,
                                last,
                                ((tw >> $s1) as u8 >> 2) as usize,
                                ((lw >> $s1) as u8) as usize,
                            );
                        }};
                    }
                    pair!(0, 8);
                    pair!(16, 24);
                    pair!(32, 40);
                    pair!(48, 56);
                } else {
                    for _ in 0..4 {
                        step_op::<DELTA, FLAT, true, true>(
                            dst,
                            rawp,
                            &mut escp,
                            &mut dp,
                            &mut litp,
                            &mut last,
                            &mut pos,
                            &mut rw,
                            &mut err,
                            (tw as u8 >> 2) as usize,
                            (lw as u8) as usize,
                            (sw as u8) as usize,
                        );
                        step_op::<DELTA, FLAT, false, true>(
                            dst,
                            rawp,
                            &mut escp,
                            &mut dp,
                            &mut litp,
                            &mut last,
                            &mut pos,
                            &mut rw,
                            &mut err,
                            ((tw >> 8) as u8 >> 2) as usize,
                            ((lw >> 8) as u8) as usize,
                            ((sw >> 8) as u8) as usize,
                        );
                        tw >>= 16;
                        lw >>= 16;
                        sw >>= 16;
                    }
                }
            } else {
                for _ in 0..4 {
                    step_op::<DELTA, FLAT, true, false>(
                        dst,
                        rawp,
                        &mut escp,
                        &mut dp,
                        &mut litp,
                        &mut last,
                        &mut pos,
                        &mut rw,
                        &mut err,
                        (tw as u8 >> 2) as usize,
                        (lw as u8) as usize,
                        (sw as u8) as usize,
                    );
                    step_op::<DELTA, FLAT, false, false>(
                        dst,
                        rawp,
                        &mut escp,
                        &mut dp,
                        &mut litp,
                        &mut last,
                        &mut pos,
                        &mut rw,
                        &mut err,
                        ((tw >> 8) as u8 >> 2) as usize,
                        ((lw >> 8) as u8) as usize,
                        ((sw >> 8) as u8) as usize,
                    );
                    tw >>= 16;
                    lw >>= 16;
                    sw >>= 16;
                }
            }
            left -= 8;
        }
        if left > 0 {
            let mut tw = tokp.cast::<u64>().read_unaligned();
            let mut lw = expand8((tw >> 1) & ONES, &mut llp);
            let mut sw = expand8(!tw & ONES, &mut offp);
            while left > 0 {
                step_op::<DELTA, FLAT, true, false>(
                    dst,
                    rawp,
                    &mut escp,
                    &mut dp,
                    &mut litp,
                    &mut last,
                    &mut pos,
                    &mut rw,
                    &mut err,
                    (tw as u8 >> 2) as usize,
                    (lw as u8) as usize,
                    (sw as u8) as usize,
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
