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

//! SIMD128 pivco decode and encode kernels, for `wasm32` built with `-C target-feature=+simd128`.
//!
//! `i8x16_swizzle` is PSHUFB: 16 lanes, index `& 15`, and a zero lane where the index has
//! bit 7 set. The merge kernels are therefore the AVX2 ones at 16 lanes: one table add
//! builds the 16 shuffle indices of a step, one swizzle per child, and an OR. The flat
//! unpacks take 16 lanes at a time (`vert_unpack_ln`), and the natural layout unpacks through
//! `i8x16_swizzle` lookup tables (`nat_unpack_wasm`). The encode side pairs 16-lane `gather`
//! and `pack` with 16-lane `part_*` kernels that compact via a single 256-row swizzle table.

use core::arch::wasm32::*;

use super::generic_exec::{Kernels, exec_with};
use super::{Program, vert_split};

/// `shuf0[m]`: R lanes index R, L lanes hold 0xFF minus their L index, bytes 8..15 popcount.
/// `shuf1[m]`: the same for lanes 8..15 relative to the low byte's popcount, low half zero.
/// These are the AVX2 tables (`g_x86_merge_shuf0/shuf1`).
const fn merge_tabs() -> [[[u8; 16]; 256]; 2] {
    let mut t = [[[0u8; 16]; 256]; 2];
    let mut m = 0;
    while m < 256 {
        let pop = (m as u32).count_ones() as u8;
        let (mut rs, mut rc) = (0u8, 0u8);
        let mut i = 0;
        while i < 8 {
            if m >> i & 1 != 0 {
                (t[0][m][i], rs) = (rs, rs + 1);
            } else {
                (t[0][m][i], rc) = (255 - rc, rc + 1);
            }
            t[0][m][8 + i] = pop;
            i += 1;
        }
        (rs, rc) = (0, 0);
        i = 0;
        while i < 8 {
            if m >> i & 1 != 0 {
                (t[1][m][8 + i], rs) = (rs, rs + 1);
            } else {
                (t[1][m][8 + i], rc) = (247 - rc, rc + 1);
            }
            i += 1;
        }
        m += 1;
    }
    t
}

/// A 16-byte-aligned table row, so the table loads are single aligned vector loads.
#[repr(C, align(16))]
struct Row<const N: usize>([[u8; 16]; N]);

static SHUF0: Row<256> = Row(merge_tabs()[0]);
static SHUF1: Row<256> = Row(merge_tabs()[1]);

/// SIMD128 decode kernels plugged into `generic_exec::exec_with`.
struct Merge;

#[inline(always)]
unsafe fn ld16(p: *const u8) -> v128 {
    // SAFETY: the caller guarantees 16 readable bytes.
    unsafe { v128_load(p.cast()) }
}

#[inline(always)]
unsafe fn st16(p: *mut u8, v: v128) {
    // SAFETY: the caller guarantees 16 writable bytes.
    unsafe { v128_store(p.cast(), v) }
}

/// The 16 shuffle indices of a merge step with bitmap mask `m`.
#[inline(always)]
fn merge_idx(m: u16) -> v128 {
    // SAFETY: both rows hold 256 16-byte entries.
    unsafe {
        i8x16_add(
            ld16(SHUF0.0[usize::from(m as u8)].as_ptr()),
            ld16(SHUF1.0[usize::from(m >> 8)].as_ptr()),
        )
    }
}

/// `out[j] = bit j ? r[j - nr] : l[nl + j]`, 16 lanes.
#[inline(always)]
unsafe fn merge16(m: u16, l: *const u8, r: *const u8) -> v128 {
    let x = merge_idx(m);
    // SAFETY: the caller guarantees 16 readable bytes at both children.
    unsafe {
        let y = i8x16_swizzle(ld16(r), x);
        let z = i8x16_swizzle(ld16(l), v128_not(x));
        v128_or(y, z)
    }
}

/// `out[j] = bit j ? r[j - nr] : c`, 16 lanes.
/// `i8x16_swizzle` already zeroes L lanes (whose index is 240..=255), and `u8x16_le(x, 15)`
/// (`vpminub` + `vpcmpeqb`) avoids LLVM turning `i8x16_lt(x, 0)` into 5-instruction x86-64
/// `i8x16.shr_s(x, 7)` emulation.
#[inline(always)]
unsafe fn merge_cv16(m: u16, r: *const u8, c: v128, v15: v128) -> v128 {
    let x = merge_idx(m);
    // SAFETY: the caller guarantees 16 readable bytes at r.
    unsafe {
        let y = i8x16_swizzle(ld16(r), x);
        v128_or(y, v128_andnot(c, u8x16_le(x, v15)))
    }
}

/// `out[j] = bit j ? q : p`, 16 lanes, from `pv` and `diff = pv ^ qv` (`pv ^ (diff & mask)`
/// saves `vpandn` over `v128_bitselect` on x86-64).
#[inline(always)]
fn merge_cc16(m: u16, pv: v128, diff: v128, bits: v128) -> v128 {
    let v = u32x4_splat(u32::from(m));
    let spread = i8x16_shuffle::<0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1>(v, v);
    let mask = i8x16_eq(v128_and(spread, bits), bits);
    v128_xor(pv, v128_and(diff, mask))
}

/// The inverse of `vert_pack` for SIMD128 lanes: 16 code fields of `d` bits per lane are cut
/// out of the `d` columns with compile-time constant shifts and mapped through `lut` with a
/// zeroing `i8x16_swizzle` cascade (wasm `i8x16.swizzle` zeroes any lane with index >= 16).
/// Non-generic in `ln` (`64` for V512 or `16` for V128) so LLVM emits one dispatcher instead of
/// duplicating `vert_unpack_d::<2..=5>` twice (~11 KB code savings).
#[inline(never)]
fn vert_unpack_ln(out: &mut [u8], src: &[u8], d: u8, lut: &[u8], ln: usize) {
    match d {
        2 => vert_unpack_d::<2>(out, src, lut, ln),
        3 => vert_unpack_d::<3>(out, src, lut, ln),
        4 => vert_unpack_d::<4>(out, src, lut, ln),
        5 => vert_unpack_d::<5>(out, src, lut, ln),
        6 => vert_unpack_d::<6>(out, src, lut, ln),
        7 => vert_unpack_d::<7>(out, src, lut, ln),
        _ => unreachable!(),
    }
}

/// Const-`D` vertical unpacker; `ln` is 64 (V512) or 16 (V128), keeping 6 monomorphizations
/// instead of 12 while fully unrolling all shifts and LUT rows for depth `D`.
fn vert_unpack_d<const D: usize>(out: &mut [u8], src: &[u8], lut: &[u8], ln: usize) {
    debug_assert!(ln == 64 || ln == 16);
    debug_assert_eq!(out.len() % (8 * ln), 0);
    debug_assert_eq!(src.len(), (out.len() / 8) * D);
    assert!(lut.len() >= 16.max(1 << D));
    let mask = u8x16_splat(((1u32 << D) - 1) as u8);
    let s16 = u8x16_splat(16);
    let rows = if D <= 4 { 1 } else { 1usize << (D - 4) };
    let lutp = lut.as_ptr();
    // SAFETY: `lut` is `&r2s[p..]` with `lut.len() >= 16.max(1 << D)` (checked above), so the
    // 16-byte loads at offsets `0, 16, ..., 16*(rows - 1)` all stay strictly inside `lut`.
    let tab0 = unsafe { ld16(lutp) };
    let (mut op, mut bp) = (out.as_mut_ptr(), src.as_ptr());
    let stride_out = 8 * ln;
    let stride_in = ln * D;
    // SAFETY: `out.len()` is a multiple of `8 * ln` and `src.len() == (out.len() / 8) * D`.
    unsafe {
        let end = op.add(out.len());
        while op < end {
            let mut q = 0usize;
            while q < ln {
                let mut cols = [i8x16_splat(0); 8];
                for (j, col) in cols[..D].iter_mut().enumerate() {
                    *col = ld16(bp.add(j * ln + q));
                }
                for s in 0..8 {
                    let bit = s * D;
                    let b0 = bit >> 3;
                    let r0 = (bit & 7) as u32;
                    let code = if r0 == 0 {
                        v128_and(cols[b0], mask)
                    } else if r0 + (D as u32) == 8 {
                        u8x16_shr(cols[b0], r0)
                    } else if r0 + (D as u32) < 8 {
                        // u16x8_shr leaks upper byte bits into bits >= 8-r0 > D, which `mask` clears,
                        // avoiding u8x16_shr's extra byte-shift mask on x86-64 V8.
                        v128_and(u16x8_shr(cols[b0], r0), mask)
                    } else {
                        let lo_mask = ((1u32 << (8 - r0)) - 1) as u8;
                        let hi_mask = (((1u32 << D) - 1) as u8) & !lo_mask;
                        let lo = v128_and(u16x8_shr(cols[b0], r0), u8x16_splat(lo_mask));
                        let hi = v128_and(i16x8_shl(cols[b0 + 1], 8 - r0), u8x16_splat(hi_mask));
                        v128_or(lo, hi)
                    };
                    // wasm i8x16_swizzle yields 0 whenever the unsigned lane index is >= 16, so
                    // subtracting 16 per row partitions codes in 0..128 with zero branches or masks.
                    // Load rows 1..rows on demand from lut (hot in L1D) to keep cols[] in XMM regs.
                    let mut sym = i8x16_swizzle(tab0, code);
                    if D > 4 {
                        let mut c = code;
                        for row in 1..rows {
                            c = i8x16_sub(c, s16);
                            let t = ld16(lutp.add(16 * row));
                            sym = v128_or(sym, i8x16_swizzle(t, c));
                        }
                    }
                    st16(op.add(s * ln + q), sym);
                }
                q += 16;
            }
            op = op.add(stride_out);
            bp = bp.add(stride_in);
        }
    }
}

/// Precomputed gather/multiply-shift tables for SIMD128 `nat_unpack` (depths 2..=7).
/// For each depth `d`, 16 codes occupy `2*d <= 14` bytes loaded in one `v128_load`.
/// `idx[0]`/`idx[1]` gather the 16-bit pair `[b, b+1]` for codes `0..8` and `8..16`;
/// `mul[0]`/`mul[1]` hold `1u16 << (8 - (k*d & 7))` per lane so `i16x8_mul` aligns every code's
/// LSB to bit 8 (never overflowing bit 15 since `r + d <= 14`) for a single byte-extract shuffle.
struct NatTabs {
    idx: [[[u8; 16]; 2]; 8],
    mul: [[[u8; 16]; 2]; 8],
}

#[repr(C, align(16))]
struct NatTabsAligned(NatTabs);

const fn nat_unpack_tabs() -> NatTabs {
    let mut idx = [[[0u8; 16]; 2]; 8];
    let mut mul = [[[0u8; 16]; 2]; 8];
    let mut d = 2usize;
    while d <= 7 {
        let mut half = 0usize;
        while half < 2 {
            let mut k = 0usize;
            while k < 8 {
                let bit = (half * 8 + k) * d;
                let b = bit >> 3;
                let r = bit & 7;
                idx[d][half][2 * k] = b as u8;
                idx[d][half][2 * k + 1] = (b + 1) as u8;
                let m = 1u16 << (8 - r);
                mul[d][half][2 * k] = m as u8;
                mul[d][half][2 * k + 1] = (m >> 8) as u8;
                k += 1;
            }
            half += 1;
        }
        d += 1;
    }
    NatTabs { idx, mul }
}

static NAT_TABS: NatTabsAligned = NatTabsAligned(nat_unpack_tabs());

/// Loads `len` (`0..=7`) little-endian bytes from `p` into a `u64` without a byte loop.
#[inline(always)]
unsafe fn load_le_upto7(mut p: *const u8, len: usize) -> u64 {
    let mut w = 0u64;
    let mut sh = 0u32;
    // SAFETY: `p` has `len` readable bytes (0..=7).
    unsafe {
        if len & 4 != 0 {
            w = u64::from(p.cast::<u32>().read_unaligned().to_le());
            p = p.add(4);
            sh = 32;
        }
        if len & 2 != 0 {
            w |= u64::from(p.cast::<u16>().read_unaligned().to_le()) << sh;
            p = p.add(2);
            sh += 16;
        }
        if len & 1 != 0 {
            w |= u64::from(*p) << sh;
        }
    }
    w
}

/// Fast natural-layout unpacker for `< 16` symbols (and tails after SIMD): unpacks 8 symbols
/// from one `u64` via constant-stride `w >>= du` (no per-symbol `k * d` multiply or `.fold()`).
#[inline(always)]
unsafe fn nat_unpack_tail(
    mut op: *mut u8,
    mut sp: *const u8,
    src_len: usize,
    mut n: usize,
    du: usize,
    lutp: *const u8,
) {
    let mask = (1usize << du) - 1;
    let mut so = 0usize;
    // SAFETY: `src_len >= (n * du).div_ceil(8)`, `op` has `n` writable bytes, `lutp` has `1 << du`.
    unsafe {
        if n >= 8 {
            let mut x = if so + 8 <= src_len {
                sp.cast::<u64>().read_unaligned().to_le()
            } else {
                load_le_upto7(sp, src_len - so)
            };
            *op = *lutp.add((x as usize) & mask);
            x >>= du;
            *op.add(1) = *lutp.add((x as usize) & mask);
            x >>= du;
            *op.add(2) = *lutp.add((x as usize) & mask);
            x >>= du;
            *op.add(3) = *lutp.add((x as usize) & mask);
            x >>= du;
            *op.add(4) = *lutp.add((x as usize) & mask);
            x >>= du;
            *op.add(5) = *lutp.add((x as usize) & mask);
            x >>= du;
            *op.add(6) = *lutp.add((x as usize) & mask);
            x >>= du;
            *op.add(7) = *lutp.add((x as usize) & mask);
            op = op.add(8);
            sp = sp.add(du);
            so += du;
            n -= 8;
        }
        if n > 0 {
            let rem_b = src_len - so;
            let mut x = if rem_b >= 8 {
                sp.cast::<u64>().read_unaligned().to_le()
            } else {
                load_le_upto7(sp, rem_b)
            };
            while n > 0 {
                *op = *lutp.add((x as usize) & mask);
                x >>= du;
                op = op.add(1);
                n -= 1;
            }
        }
    }
}

/// SIMD128 natural-layout unpacker: handles `< 16` symbols directly with zero SIMD setup,
/// fast-paths `d == 4` as pure nibble interleave, and runs SIMD on EVERY 16-symbol group
/// (using exact-length tail loads when `so + 2*d <= src.len() < so + 16`) with zero `[v128; 8]`
/// stack array or dynamic LUT row loop.
fn nat_unpack_wasm(out: &mut [u8], src: &[u8], d: u8, lut: &[u8]) {
    if !(2..=7).contains(&d) {
        return super::generic_exec::Generic::nat_unpack(out, src, d, lut);
    }
    let n = out.len();
    let du = usize::from(d);
    assert!(lut.len() >= 16.max(1 << du));
    let (op, sp, lutp) = (out.as_mut_ptr(), src.as_ptr(), lut.as_ptr());
    // SAFETY: `lut.len() >= 16.max(1 << du)` (checked above) covers all 16-byte LUT loads inside
    // `lut`'s borrow, and `src.len() >= (n * du).div_ceil(8)`.
    unsafe {
        if n < 16 {
            nat_unpack_tail(op, sp, src.len(), n, du, lutp);
            return;
        }
        let (mut oo, mut so) = (0usize, 0usize);
        if du == 4 {
            let t0 = ld16(lutp);
            let m0f = u8x16_splat(0x0f);
            while oo + 16 <= n {
                let raw = v128_load64_zero(sp.add(so).cast());
                let lo = v128_and(raw, m0f);
                let hi = u8x16_shr(raw, 4);
                let code =
                    i8x16_shuffle::<0, 16, 1, 17, 2, 18, 3, 19, 4, 20, 5, 21, 6, 22, 7, 23>(lo, hi);
                st16(op.add(oo), i8x16_swizzle(t0, code));
                oo += 16;
                so += 8;
            }
            if oo < n {
                nat_unpack_tail(op.add(oo), sp.add(so), src.len() - so, n - oo, 4, lutp);
            }
            return;
        }
        let idx0 = ld16(NAT_TABS.0.idx[du][0].as_ptr());
        let idx1 = ld16(NAT_TABS.0.idx[du][1].as_ptr());
        let mul0 = ld16(NAT_TABS.0.mul[du][0].as_ptr());
        let mul1 = ld16(NAT_TABS.0.mul[du][1].as_ptr());
        let mask = u8x16_splat(((1u32 << du) - 1) as u8);
        let t0 = ld16(lutp);
        let step = 2 * du;
        let slen = src.len();
        macro_rules! nat_step16 {
            ($raw:expr) => {{
                let lo16 = i16x8_mul(i8x16_swizzle($raw, idx0), mul0);
                let hi16 = i16x8_mul(i8x16_swizzle($raw, idx1), mul1);
                let packed =
                    i8x16_shuffle::<1, 3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 23, 25, 27, 29, 31>(
                        lo16, hi16,
                    );
                let code = v128_and(packed, mask);
                let mut sym = i8x16_swizzle(t0, code);
                if du > 4 {
                    let s16 = u8x16_splat(16);
                    let mut c = i8x16_sub(code, s16);
                    sym = v128_or(sym, i8x16_swizzle(ld16(lutp.add(16)), c));
                    if du >= 6 {
                        c = i8x16_sub(c, s16);
                        sym = v128_or(sym, i8x16_swizzle(ld16(lutp.add(32)), c));
                        c = i8x16_sub(c, s16);
                        sym = v128_or(sym, i8x16_swizzle(ld16(lutp.add(48)), c));
                        if du == 7 {
                            c = i8x16_sub(c, s16);
                            sym = v128_or(sym, i8x16_swizzle(ld16(lutp.add(64)), c));
                            c = i8x16_sub(c, s16);
                            sym = v128_or(sym, i8x16_swizzle(ld16(lutp.add(80)), c));
                            c = i8x16_sub(c, s16);
                            sym = v128_or(sym, i8x16_swizzle(ld16(lutp.add(96)), c));
                            c = i8x16_sub(c, s16);
                            sym = v128_or(sym, i8x16_swizzle(ld16(lutp.add(112)), c));
                        }
                    }
                }
                st16(op.add(oo), sym);
                oo += 16;
                so += step;
            }};
        }
        // Fast loop while a full 16-byte unaligned load stays inside `src` (~99.5% of iterations).
        while oo + 16 <= n && so + 16 <= slen {
            let raw = ld16(sp.add(so));
            nat_step16!(raw);
        }
        // Final 16-symbol group(s) near the very end of the compressed input buffer.
        while oo + 16 <= n {
            let raw = if du == 2 {
                v128_load32_zero(sp.add(so).cast())
            } else if du == 3 {
                let lo = sp.add(so).cast::<u32>().read_unaligned().to_le();
                let hi = sp.add(so + 4).cast::<u16>().read_unaligned().to_le();
                i64x2((u64::from(lo) | (u64::from(hi) << 32)) as i64, 0)
            } else {
                // du in 5..=7, so step in {10, 12, 14} >= 8 and so + step <= slen.
                let lo = sp.add(so).cast::<u64>().read_unaligned().to_le();
                let hi = sp.add(so + step - 8).cast::<u64>().read_unaligned().to_le()
                    >> ((16 - step) * 8);
                i64x2(lo as i64, hi as i64)
            };
            nat_step16!(raw);
        }
        if oo < n {
            nat_unpack_tail(op.add(oo), sp.add(so), slen - so, n - oo, du, lutp);
        }
    }
}

/// The `t` (1..=15) low bitmap bits at `bm`, read exactly.
#[inline(always)]
fn tail_bits(bm: &[u8], t: usize) -> u16 {
    let m = if t > 8 {
        u16::from_le_bytes([bm[0], bm[1]])
    } else {
        u16::from(bm[0])
    };
    m & ((1u16 << t) - 1)
}

/// Stores the `n` (1..=15) low bytes of `v` at `p`, writing nothing past them.
/// Uses overlapping fixed-width stores (`1..=3`, `4..=7`, `8..=15`) with at most 2 branches
/// instead of `copy_nonoverlapping` (which emits a C++ `wasm_memory_copy` call) or a 4-branch
/// `8/4/2/1` cascade.
#[inline(never)]
unsafe fn store_exact(p: *mut u8, n: usize, v: v128) {
    debug_assert!((1..=15).contains(&n));
    // SAFETY: the caller guarantees `n` writable bytes at `p`.
    unsafe {
        let lo = i64x2_extract_lane::<0>(v) as u64;
        if n >= 8 {
            p.cast::<u64>().write_unaligned(lo.to_le());
            if n > 8 {
                let hi = i64x2_extract_lane::<1>(v) as u64;
                let sh = (n - 8) * 8;
                let tail = (lo >> sh) | (hi << (64 - sh));
                p.add(n - 8).cast::<u64>().write_unaligned(tail.to_le());
            }
        } else if n >= 4 {
            p.cast::<u32>().write_unaligned((lo as u32).to_le());
            let tail = (lo >> ((n - 4) * 8)) as u32;
            p.add(n - 4).cast::<u32>().write_unaligned(tail.to_le());
        } else {
            *p = lo as u8;
            let mid = n >> 1;
            *p.add(mid) = (lo >> (mid * 8)) as u8;
            *p.add(n - 1) = (lo >> ((n - 1) * 8)) as u8;
        }
    }
}

/// The SIMD128 kernels behind [`Tier::Wasm`](super::Tier::Wasm).
impl Kernels for Merge {
    unsafe fn merge_vv(out: *mut u8, k: usize, bm: &[u8], l: *const u8, r: *const u8) -> usize {
        let (mut op, mut lp, mut rp, mut bp) = (out, l, r, bm.as_ptr());
        // SAFETY: 32 outputs are stored while op + 32 <= out + k, bm has ceil(k/8) bytes so
        // 4 bytes are readable per 32 outputs, and each 16-byte load ends within ARENA_SLACK.
        unsafe {
            let end32 = out.add(k & !31);
            while op < end32 {
                let w = bp.cast::<u32>().read_unaligned().to_le();
                bp = bp.add(4);
                let (m0, m1) = (w as u16, (w >> 16) as u16);
                let (pc0, pc1) = (m0.count_ones() as usize, m1.count_ones() as usize);
                let l1 = lp.add(16 - pc0);
                let r1 = rp.add(pc0);
                let v0 = merge16(m0, lp, rp);
                let v1 = merge16(m1, l1, r1);
                st16(op, v0);
                st16(op.add(16), v1);
                op = op.add(32);
                lp = l1.add(16 - pc1);
                rp = r1.add(pc1);
            }
            let mut rem = k & 31;
            if rem >= 16 {
                let m = bp.cast::<u16>().read_unaligned().to_le();
                bp = bp.add(2);
                let pc = m.count_ones() as usize;
                st16(op, merge16(m, lp, rp));
                op = op.add(16);
                lp = lp.add(16 - pc);
                rp = rp.add(pc);
                rem -= 16;
            }
            if rem > 0 {
                let m = tail_bits(core::slice::from_raw_parts(bp, rem.div_ceil(8)), rem);
                let v = merge16(m, lp, rp);
                rp = rp.add(m.count_ones() as usize);
                store_exact(op, rem, v);
            }
            rp.offset_from(r) as usize
        }
    }

    unsafe fn merge_cv(out: *mut u8, k: usize, bm: &[u8], r: *const u8, c: u8) -> usize {
        let (cv, v15) = (i8x16_splat(c as i8), u8x16_splat(15));
        let (mut op, mut rp, mut bp) = (out, r, bm.as_ptr());
        // SAFETY: as for merge_vv, without the left child.
        unsafe {
            let end32 = out.add(k & !31);
            while op < end32 {
                let w = bp.cast::<u32>().read_unaligned().to_le();
                bp = bp.add(4);
                let (m0, m1) = (w as u16, (w >> 16) as u16);
                let (pc0, pc1) = (m0.count_ones() as usize, m1.count_ones() as usize);
                let r1 = rp.add(pc0);
                let v0 = merge_cv16(m0, rp, cv, v15);
                let v1 = merge_cv16(m1, r1, cv, v15);
                st16(op, v0);
                st16(op.add(16), v1);
                op = op.add(32);
                rp = r1.add(pc1);
            }
            let mut rem = k & 31;
            if rem >= 16 {
                let m = bp.cast::<u16>().read_unaligned().to_le();
                bp = bp.add(2);
                st16(op, merge_cv16(m, rp, cv, v15));
                op = op.add(16);
                rp = rp.add(m.count_ones() as usize);
                rem -= 16;
            }
            if rem > 0 {
                let m = tail_bits(core::slice::from_raw_parts(bp, rem.div_ceil(8)), rem);
                let v = merge_cv16(m, rp, cv, v15);
                rp = rp.add(m.count_ones() as usize);
                store_exact(op, rem, v);
            }
            rp.offset_from(r) as usize
        }
    }

    fn merge_cc(out: &mut [u8], bm: &[u8], p: u8, q: u8) {
        let pv = i8x16_splat(p as i8);
        let diff = v128_xor(pv, i8x16_splat(q as i8));
        let bits = i64x2_splat(0x8040_2010_0804_0201u64 as i64);
        let k = out.len();
        let (mut op, mut bp) = (out.as_mut_ptr(), bm.as_ptr());
        // SAFETY: 32 outputs are stored while op + 32 <= out + k, and the tail exactly.
        unsafe {
            let end32 = op.add(k & !31);
            while op < end32 {
                let v = v128_load32_zero(bp.cast());
                bp = bp.add(4);
                let s0 = i8x16_shuffle::<0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1>(v, v);
                let s1 = i8x16_shuffle::<2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 3>(v, v);
                let m0 = i8x16_eq(v128_and(s0, bits), bits);
                let m1 = i8x16_eq(v128_and(s1, bits), bits);
                st16(op, v128_xor(pv, v128_and(diff, m0)));
                st16(op.add(16), v128_xor(pv, v128_and(diff, m1)));
                op = op.add(32);
            }
            let mut rem = k & 31;
            if rem >= 16 {
                let v = v128_load16_splat(bp.cast());
                bp = bp.add(2);
                let spread = i8x16_shuffle::<0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1>(v, v);
                let mask = i8x16_eq(v128_and(spread, bits), bits);
                st16(op, v128_xor(pv, v128_and(diff, mask)));
                op = op.add(16);
                rem -= 16;
            }
            if rem > 0 {
                let m = tail_bits(core::slice::from_raw_parts(bp, rem.div_ceil(8)), rem);
                store_exact(op, rem, merge_cc16(m, pv, diff, bits));
            }
        }
    }

    fn vert_unpack<const LN: usize>(out: &mut [u8], src: &[u8], d: u8, lut: &[u8]) {
        vert_unpack_ln(out, src, d, lut, LN)
    }

    fn nat_unpack(out: &mut [u8], src: &[u8], d: u8, lut: &[u8]) {
        nat_unpack_wasm(out, src, d, lut)
    }
}

/// Runs `p` with the SIMD128 merges. The op checks are the portable executor's, so a
/// malformed op fails closed here too.
pub(super) fn exec(p: &mut Program<'_>) -> Result<(), usize> {
    exec_with::<Merge>(p)
}

#[inline(always)]
fn ld16_arr(b: &[u8; 16]) -> v128 {
    let ([lo, hi], _) = b.as_chunks::<8>() else {
        unreachable!()
    };
    u64x2(u64::from_le_bytes(*lo), u64::from_le_bytes(*hi))
}

#[inline(always)]
fn st16_arr(dst: &mut [u8; 16], v: v128) {
    dst[..8].copy_from_slice(&u64x2_extract_lane::<0>(v).to_le_bytes());
    dst[8..].copy_from_slice(&u64x2_extract_lane::<1>(v).to_le_bytes());
}

#[inline(always)]
fn ld8_arr(b: &[u8; 8]) -> v128 {
    u64x2(u64::from_le_bytes(*b), 0)
}

#[inline(always)]
fn st8_lo(dst: &mut [u8], v: v128) {
    dst[..8].copy_from_slice(&u64x2_extract_lane::<0>(v).to_le_bytes());
}

/// Sets `ranks[i] = s2r[src[i]]` and returns the largest rank written.
///
/// Packs 16 lookups into one vector store and tracks the maximum in a SIMD register so
/// the lookup loop has no per-byte branch or store-to-load stall.
pub(super) fn gather(ranks: &mut [u8], src: &[u8], s2r: &[u8; 256]) -> u8 {
    let n = src.len();
    let (r_chunks, r_tail) = ranks[..n].as_chunks_mut::<16>();
    let (s_chunks, s_tail) = src.as_chunks::<16>();
    let mut maxv = u8x16_splat(0);
    for (dst, s) in r_chunks.iter_mut().zip(s_chunks) {
        let pack4 = |o: usize| -> u32 {
            u32::from(s2r[usize::from(s[o])])
                | (u32::from(s2r[usize::from(s[o + 1])]) << 8)
                | (u32::from(s2r[usize::from(s[o + 2])]) << 16)
                | (u32::from(s2r[usize::from(s[o + 3])]) << 24)
        };
        let v = u32x4(pack4(0), pack4(4), pack4(8), pack4(12));
        st16_arr(dst, v);
        maxv = u8x16_max(maxv, v);
    }
    let v = u8x16_max(
        maxv,
        i8x16_shuffle::<8, 9, 10, 11, 12, 13, 14, 15, 0, 1, 2, 3, 4, 5, 6, 7>(maxv, maxv),
    );
    let v = u8x16_max(
        v,
        i8x16_shuffle::<4, 5, 6, 7, 0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3>(v, v),
    );
    let v = u8x16_max(
        v,
        i8x16_shuffle::<2, 3, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1>(v, v),
    );
    let v = u8x16_max(
        v,
        i8x16_shuffle::<1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0>(v, v),
    );
    let mut mx = u8x16_extract_lane::<0>(v);
    for (dst, &s) in r_tail.iter_mut().zip(s_tail) {
        let r = s2r[usize::from(s)];
        *dst = r;
        mx = mx.max(r);
    }
    mx
}

/// Packs 8 `d`-bit codes sitting in the low `d` bits of each byte of `x` into the low `8*d`
/// bits of the returned `u64` via a 3-stage SWAR pyramid (valid for `2 <= d <= 7`).
#[inline(always)]
fn pack8_swar(x: u64, d: usize) -> u64 {
    let p1 = (x & 0x00ff_00ff_00ff_00ff) | (((x >> 8) & 0x00ff_00ff_00ff_00ff) << d);
    let p2 = (p1 & 0x0000_ffff_0000_ffff) | (((p1 >> 16) & 0x0000_ffff_0000_ffff) << (2 * d));
    (p2 & 0x0000_0000_ffff_ffff) | ((p2 >> 32) << (4 * d))
}

/// Stores the `dst.len()` (`0..=7`) low little-endian bytes of `w` into `dst`.
#[inline(always)]
fn store_le_upto7(mut dst: &mut [u8], mut w: u64) {
    debug_assert!(dst.len() <= 7);
    if dst.len() & 4 != 0 {
        let (head, tail) = dst.split_at_mut(4);
        head.copy_from_slice(&(w as u32).to_le_bytes());
        dst = tail;
        w >>= 32;
    }
    if dst.len() & 2 != 0 {
        let (head, tail) = dst.split_at_mut(2);
        head.copy_from_slice(&(w as u16).to_le_bytes());
        dst = tail;
        w >>= 16;
    }
    if dst.len() & 1 != 0 {
        dst[0] = w as u8;
    }
}

/// SIMD128 + SWAR natural-layout packer for `2 <= d <= 7`: subtracts `base` and masks 16 codes
/// per iteration in SIMD, packs every 8-code group with `pack8_swar` (including the final
/// groups near the end of `dst`), and packs the remaining `< 8` codes in a single `u64`.
fn nat_pack_wasm(dst: &mut [u8], ranks: &[u8], d: u8, base: u8) {
    let n = ranks.len();
    if n == 0 {
        return;
    }
    let du = usize::from(d);
    debug_assert!((2..=7).contains(&d));
    debug_assert_eq!(dst.len(), (n * du).div_ceil(8));
    let mask_u8 = ((1u32 << du) - 1) as u8;
    let bias = u8x16_splat(base);
    let mask = u8x16_splat(mask_u8);
    let (mut i, mut o) = (0usize, 0usize);
    if du == 4 {
        let (r16, _) = ranks.as_chunks::<16>();
        let (d8, _) = dst.as_chunks_mut::<8>();
        for (out8, r) in d8.iter_mut().zip(r16) {
            let v = v128_and(u8x16_sub(ld16_arr(r), bias), mask);
            let lo = i8x16_shuffle::<0, 2, 4, 6, 8, 10, 12, 14, 0, 0, 0, 0, 0, 0, 0, 0>(v, v);
            let hi = i8x16_shuffle::<1, 3, 5, 7, 9, 11, 13, 15, 0, 0, 0, 0, 0, 0, 0, 0>(v, v);
            // Every lane of `hi` is masked to 0..16, so `i16x8_shl(_, 4)` cannot bleed across bytes.
            let packed = v128_or(lo, i16x8_shl(hi, 4));
            *out8 = u64x2_extract_lane::<0>(packed).to_le_bytes();
        }
        i = r16.len() * 16;
        o = r16.len() * 8;
    } else {
        while i + 16 <= n && o + du + 8 <= dst.len() {
            let r: &[u8; 16] = ranks[i..i + 16].try_into().unwrap();
            let v = v128_and(u8x16_sub(ld16_arr(r), bias), mask);
            let w0 = pack8_swar(u64x2_extract_lane::<0>(v), du);
            let w1 = pack8_swar(u64x2_extract_lane::<1>(v), du);
            dst[o..o + 8].copy_from_slice(&w0.to_le_bytes());
            dst[o + du..o + du + 8].copy_from_slice(&w1.to_le_bytes());
            i += 16;
            o += 2 * du;
        }
    }
    while i + 8 <= n {
        let r: &[u8; 8] = ranks[i..i + 8].try_into().unwrap();
        let v = v128_and(u8x16_sub(ld8_arr(r), bias), mask);
        let w0 = pack8_swar(u64x2_extract_lane::<0>(v), du);
        if let Some(slot) = dst.get_mut(o..o + 8) {
            slot.copy_from_slice(&w0.to_le_bytes());
        } else {
            store_le_upto7(&mut dst[o..o + du], w0);
        }
        i += 8;
        o += du;
    }
    if i < n {
        let mut acc = 0u64;
        let mut bit = 0u32;
        for &r in &ranks[i..] {
            let c = r.wrapping_sub(base) & mask_u8;
            acc |= u64::from(c) << bit;
            bit += du as u32;
        }
        store_le_upto7(&mut dst[o..], acc);
    }
}

/// Packs the codes of a flat region; see [`Tier::pack`](super::Tier::pack). The vertical parts
/// run 16 lanes at a time with compile-time constant shifts per depth; `d == 8` runs 16-byte
/// SIMD subtracts.
pub(super) fn pack(dst: &mut [u8], ranks: &[u8], d: u8, base: u8) {
    let n = ranks.len();
    if n == 0 {
        return;
    }
    if d == 8 {
        let bias = u8x16_splat(base);
        let (d_chunks, d_tail) = dst[..n].as_chunks_mut::<16>();
        let (r_chunks, r_tail) = ranks.as_chunks::<16>();
        for (out, r) in d_chunks.iter_mut().zip(r_chunks) {
            st16_arr(out, u8x16_sub(ld16_arr(r), bias));
        }
        for (o, &r) in d_tail.iter_mut().zip(r_tail) {
            *o = r.wrapping_sub(base);
        }
        return;
    }
    if !(2..=7).contains(&d) {
        return super::generic_pack::pack_generic(dst, ranks, d, base);
    }
    let du = usize::from(d);
    let dst = &mut dst[..(n * du).div_ceil(8)];
    let (n512, n128) = vert_split(n, d);
    let (dst512, dst) = dst.split_at_mut(n512 * du / 8);
    if n512 > 0 {
        vert_pack(dst512, &ranks[..n512], d, base, 64);
    }
    let ranks = &ranks[n512..];
    let (dst128, dst_nat) = dst.split_at_mut(n128 * du / 8);
    if n128 > 0 {
        vert_pack(dst128, &ranks[..n128], d, base, 16);
    }
    nat_pack_wasm(dst_nat, &ranks[n128..], d, base);
}

fn vert_pack(dst: &mut [u8], ranks: &[u8], d: u8, base: u8, ln: usize) {
    match d {
        2 => vert_pack_d::<2>(dst, ranks, base, ln),
        3 => vert_pack_d::<3>(dst, ranks, base, ln),
        4 => vert_pack_d::<4>(dst, ranks, base, ln),
        5 => vert_pack_d::<5>(dst, ranks, base, ln),
        6 => vert_pack_d::<6>(dst, ranks, base, ln),
        7 => vert_pack_d::<7>(dst, ranks, base, ln),
        _ => unreachable!(),
    }
}

/// Packs `ranks.len()`, a multiple of 8*ln, codes into `ln`-lane vertical blocks with constant `D`.
fn vert_pack_d<const D: usize>(dst: &mut [u8], ranks: &[u8], base: u8, ln: usize) {
    assert!(ln == 64 || ln == 16);
    assert_eq!(ranks.len() % (8 * ln), 0);
    assert_eq!(dst.len(), (ranks.len() / 8) * D);
    let mask = u8x16_splat(((1u32 << D) - 1) as u8);
    let bias = u8x16_splat(base);
    let qn = ln / 16;
    let (in_chunks, _) = ranks.as_chunks::<16>();
    let (out_chunks, _) = dst.as_chunks_mut::<16>();
    for (out_blk, in_blk) in out_chunks
        .chunks_exact_mut(qn * D)
        .zip(in_chunks.chunks_exact(8 * qn))
    {
        for q in 0..qn {
            let mut codes = [i8x16_splat(0); 8];
            for (s, c) in codes.iter_mut().enumerate() {
                let v = ld16_arr(&in_blk[s * qn + q]);
                *c = v128_and(u8x16_sub(v, bias), mask);
            }
            for j in 0..D {
                let mut acc = i8x16_splat(0);
                let mut first = true;
                for (s, &c) in codes.iter().enumerate() {
                    let sh = (s * D) as i32 - (8 * j) as i32;
                    if sh > -(D as i32) && sh < 8 {
                        let v = if sh == 0 {
                            c
                        } else if sh > 0 {
                            // `c` is already masked to D low bits, so when sh + D <= 8, i16x8_shl
                            // cannot overflow into the next byte and needs no byte-shift mask.
                            if (sh as usize) + D <= 8 {
                                i16x8_shl(c, sh as u32)
                            } else {
                                u8x16_shl(c, sh as u32)
                            }
                        } else {
                            u8x16_shr(c, (-sh) as u32)
                        };
                        acc = if first {
                            first = false;
                            v
                        } else {
                            v128_or(acc, v)
                        };
                    }
                }
                st16_arr(&mut out_blk[j * qn + q], acc);
            }
        }
    }
}

/// `CTAB_BOTH[m]` packs both compaction tables for 8-bit mask `m` into one 16-byte vector:
/// lanes `0..8` hold the indices of set bits (R-lanes), and lanes `8..16` hold the indices of
/// clear bits (L-lanes), each padded with 0x80 (`i8x16_swizzle` zeroes lanes >= 16). One
/// swizzle on `CTAB_BOTH[m]` therefore compacts BOTH sides of `part_full` at once (low u64 = R,
/// high u64 = L), while `part_right` loads only the low 8 bytes.
const fn ctabs_both() -> [[u8; 16]; 256] {
    let mut t = [[0x80u8; 16]; 256];
    let mut m = 0;
    while m < 256 {
        let (mut qr, mut ql, mut k) = (0, 8, 0);
        while k < 8 {
            if m >> k & 1 != 0 {
                t[m][qr] = k as u8;
                qr += 1;
            } else {
                t[m][ql] = k as u8;
                ql += 1;
            }
            k += 1;
        }
        m += 1;
    }
    t
}

static CTAB_BOTH: [[u8; 16]; 256] = ctabs_both();

/// The R-only compaction index vector of mask `m` (lanes 0..8 valid; lanes 8..16 zero).
#[inline(always)]
fn ctab(m: u8) -> v128 {
    let ([lo, _], _) = CTAB_BOTH[usize::from(m)].as_chunks::<8>() else {
        unreachable!()
    };
    ld8_arr(lo)
}

/// The paired R (lanes 0..8) and L (lanes 8..16) compaction index vector of mask `m`.
#[inline(always)]
fn ctab_both(m: u8) -> v128 {
    ld16_arr(&CTAB_BOTH[usize::from(m)])
}

/// Returns a 16-bit mask with bit `k` set where lane `k` satisfies `v <= tv` (via unsigned
/// saturating subtract `u8x16_sub_sat(v, tv) == 0`); callers invert the mask for `v > thr`.
#[inline(always)]
fn u8x16_le_mask(v: v128, tv: v128, zero: v128) -> u16 {
    i8x16_bitmask(i8x16_eq(u8x16_sub_sat(v, tv), zero))
}

/// Writes the bitmap of `rank > thr` and returns how many ranks are above it.
#[inline(never)]
pub(super) fn part_none(ranks: &[u8], bm: &mut [u8], thr: u8) -> usize {
    let n = ranks.len();
    let bm = &mut bm[..n.div_ceil(8)];
    let tv = u8x16_splat(thr);
    let zero = i8x16_splat(0);
    let mut nr = 0usize;
    let (r32, mut r_rem) = ranks.as_chunks::<32>();
    let (b_head, mut b_rem) = bm.split_at_mut(r32.len() * 4);
    let (b4, _) = b_head.as_chunks_mut::<4>();
    for (b, r) in b4.iter_mut().zip(r32) {
        let ([r0, r1], _) = r.as_chunks::<16>() else {
            unreachable!()
        };
        let b0 = u8x16_le_mask(ld16_arr(r0), tv, zero) as u32;
        let b1 = u8x16_le_mask(ld16_arr(r1), tv, zero) as u32;
        let bits = !(b0 | (b1 << 16));
        *b = bits.to_le_bytes();
        nr += bits.count_ones() as usize;
    }
    if let Some((r16, tail)) = r_rem.split_first_chunk::<16>() {
        let bits = !u8x16_le_mask(ld16_arr(r16), tv, zero);
        let (b2, bt) = b_rem.split_at_mut(2);
        b2.copy_from_slice(&bits.to_le_bytes());
        nr += bits.count_ones() as usize;
        r_rem = tail;
        b_rem = bt;
    }
    if let Some((r8, tail)) = r_rem.split_first_chunk::<8>() {
        let bits = !(u8x16_le_mask(ld8_arr(r8), tv, zero) as u8);
        b_rem[0] = bits;
        nr += bits.count_ones() as usize;
        r_rem = tail;
        b_rem = &mut b_rem[1..];
    }
    if !r_rem.is_empty() {
        let mut m = 0u8;
        for (k, &r) in r_rem.iter().enumerate() {
            if r > thr {
                m |= 1 << k;
                nr += 1;
            }
        }
        b_rem[0] = m;
    }
    nr
}

/// Writes the bitmap of `rank > thr` and the above-threshold ranks, in order, to `right`.
/// Processes 16 ranks per iteration using one vector compare/bitmask and two 8-lane swizzles
/// (duplicating the high 8 bytes of `v` via `i64x2_shuffle::<1, 1>` avoids an `+8` offset vector).
#[inline(never)]
pub(super) fn part_right(ranks: &[u8], right: &mut [u8], bm: &mut [u8], thr: u8) -> usize {
    let n = ranks.len();
    let mut rem_r = &mut right[..n];
    let bm = &mut bm[..n.div_ceil(8)];
    let tv = u8x16_splat(thr);
    let zero = i8x16_splat(0);
    let (r16, mut r_rem) = ranks.as_chunks::<16>();
    let (b_head, mut b_rem) = bm.split_at_mut(r16.len() * 2);
    let (b2, _) = b_head.as_chunks_mut::<2>();
    for (b, r) in b2.iter_mut().zip(r16) {
        let v = ld16_arr(r);
        let bits = !u8x16_le_mask(v, tv, zero);
        *b = bits.to_le_bytes();
        let (b0, b1) = (bits as u8, (bits >> 8) as u8);
        let c0 = i8x16_swizzle(v, ctab(b0));
        st8_lo(rem_r, c0);
        rem_r = &mut rem_r[b0.count_ones() as usize..];
        let c1 = i8x16_swizzle(i64x2_shuffle::<1, 1>(v, v), ctab(b1));
        st8_lo(rem_r, c1);
        rem_r = &mut rem_r[b1.count_ones() as usize..];
    }
    if let Some((r8, tail)) = r_rem.split_first_chunk::<8>() {
        let v = ld8_arr(r8);
        let bits = !(u8x16_le_mask(v, tv, zero) as u8);
        b_rem[0] = bits;
        let c = i8x16_swizzle(v, ctab(bits));
        st8_lo(rem_r, c);
        rem_r = &mut rem_r[bits.count_ones() as usize..];
        r_rem = tail;
        b_rem = &mut b_rem[1..];
    }
    if !r_rem.is_empty() {
        let mut m = 0u8;
        let mut nr = 0usize;
        for (k, &v) in r_rem.iter().enumerate() {
            if v > thr {
                m |= 1 << k;
                rem_r[nr] = v;
                nr += 1;
            }
        }
        rem_r = &mut rem_r[nr..];
        b_rem[0] = m;
    }
    n - rem_r.len()
}

/// Like [`part_right`], and compacts the ranks at or below `thr` in place into `ranks[..n-nr]`.
#[inline(never)]
pub(super) fn part_full(ranks: &mut [u8], right: &mut [u8], bm: &mut [u8], thr: u8) -> usize {
    let n = ranks.len();
    let mut rem_r = &mut right[..n];
    let bm = &mut bm[..n.div_ceil(8)];
    let tv = u8x16_splat(thr);
    let zero = i8x16_splat(0);
    let n16 = n & !15;
    let (b_head, mut b_rem) = bm.split_at_mut(n16 / 8);
    let (b2, _) = b_head.as_chunks_mut::<2>();
    let (mut i, mut nl) = (0usize, 0usize);
    for b in b2 {
        let r: &[u8; 16] = ranks[i..i + 16].try_into().unwrap();
        let v = ld16_arr(r);
        i += 16;
        let bits = !u8x16_le_mask(v, tv, zero);
        *b = bits.to_le_bytes();
        let (b0, b1) = (bits as u8, (bits >> 8) as u8);
        let (pc0, pc1) = (b0.count_ones() as usize, b1.count_ones() as usize);
        // One swizzle compacts both R (low u64) and L (high u64) for each 8-byte half,
        // halving table loads and `i8x16_swizzle` instructions (4 -> 2 per 16 ranks).
        let p0 = i8x16_swizzle(v, ctab_both(b0));
        st8_lo(rem_r, p0);
        rem_r = &mut rem_r[pc0..];
        ranks[nl..nl + 8].copy_from_slice(&u64x2_extract_lane::<1>(p0).to_le_bytes());
        nl += 8 - pc0;
        let p1 = i8x16_swizzle(i64x2_shuffle::<1, 1>(v, v), ctab_both(b1));
        st8_lo(rem_r, p1);
        rem_r = &mut rem_r[pc1..];
        ranks[nl..nl + 8].copy_from_slice(&u64x2_extract_lane::<1>(p1).to_le_bytes());
        nl += 8 - pc1;
    }
    if i + 8 <= n {
        let r: &[u8; 8] = ranks[i..i + 8].try_into().unwrap();
        let v = ld8_arr(r);
        let bits = !(u8x16_le_mask(v, tv, zero) as u8);
        b_rem[0] = bits;
        b_rem = &mut b_rem[1..];
        let pc = bits.count_ones() as usize;
        let p = i8x16_swizzle(v, ctab_both(bits));
        st8_lo(rem_r, p);
        rem_r = &mut rem_r[pc..];
        ranks[nl..nl + 8].copy_from_slice(&u64x2_extract_lane::<1>(p).to_le_bytes());
        nl += 8 - pc;
        i += 8;
    }
    if i < n {
        let mut m = 0u8;
        let mut nr = 0usize;
        for k in 0..(n - i) {
            let v = ranks[i + k];
            if v > thr {
                m |= 1 << k;
                rem_r[nr] = v;
                nr += 1;
            } else {
                ranks[nl] = v;
                nl += 1;
            }
        }
        rem_r = &mut rem_r[nr..];
        b_rem[0] = m;
    }
    n - rem_r.len()
}
