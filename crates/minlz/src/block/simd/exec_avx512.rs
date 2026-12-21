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

//! The AVX-512 operation loops and stream stats of SIMD blocks: intrinsics ports of the
//! assembly Go's `_generate/gen-simd.go` generates (`genSIMDExec512`, `genSIMDStats512`), with
//! the contracts of `asm_amd64.go` and `decode_amd64.go`.
//!
//! Every function needs [`AVX512`](crate::cpu::AVX512): AVX-512 F/BW/VL/VBMI/VBMI2, AVX2,
//! BMI2 and POPCNT. The loops keep the [memory rules](super::exec). Their stream reads are
//! exact: tokens and raw bits are loaded masked (raw up to `nraw`), and literal lengths, offset
//! symbols and, with [`ESC_WIDE`], escapes by expand loads, which only read the values they place.
//!
//! The entry loops for chunks of blocks of type 4 (Go `simdExecEnt*AVX512`) are the same loops
//! with [`ESC_WIDE`] in [`exec_ent`]: the expansion also gives entries their numbers through the raw bits of the
//! offsets, and the copy loop selects their source from the phrase book without a branch.
//! There are no relocating AVX-512 loops, as in Go: with the content in place, AVX-512 runs the
//! AVX2 ones.

use core::arch::asm;
use core::arch::x86_64::*;

use super::MAX_LEN;
use super::exec::{ESC_BRANCH, ESC_WIDE};

/// How many operations the loops expand at a time (Go `simdBatch`).
const BATCH: usize = 64;

/// VPERMB indexes by min(offset, 32) (Go `simdPermTable`): byte i of row r is i % r, and i in
/// row 32. Row 0 is row 1: a delta reference at position 0 repeats dst[0], which is 0.
/// Go has 33 rows. The rows after 32 repeat it, so the match length codes above 33 that
/// the decoder rejects before running a chunk still index inside the table.
static PERM_TAB: [[u8; 32]; 64] = {
    let mut t = [[0u8; 32]; 64];
    let mut r = 0;
    while r < 64 {
        let p = if r == 0 {
            1
        } else if r > MAX_LEN {
            MAX_LEN
        } else {
            r
        };
        let mut i = 0;
        while i < 32 {
            t[r][i] = (i % p) as u8;
            i += 1;
        }
        r += 1;
    }
    t
};

/// The literal lengths and offsets of a batch (Go's stack frame), and with [`ESC_WIDE`] its
/// literal and match lengths as words instead of the literal lengths.
#[repr(C, align(64))]
struct Batch {
    llx: [u8; BATCH],
    offx: [u32; BATCH],
    llw: [u16; BATCH],
    mlw: [u16; BATCH],
}

/// A batch of the entry loops (Go's stack frame with `simdEscEnt`): the offsets, and the
/// literal and match lengths as words, as with [`ESC_WIDE`]; the descriptors of the entries, 0
/// for other operations, and their numbers; and the tokens without the entries, whose match
/// length codes the loops then see as 0.
#[repr(C, align(64))]
struct EntBatch {
    offx: [u32; BATCH],
    llw: [u16; BATCH],
    mlw: [u16; BATCH],
    entx: [u32; BATCH],
    entn: [u32; BATCH],
    tokx: [u8; BATCH],
}

/// Marks the path that calls it as rare, so LLVM moves it out of the loop as Go's assembly does.
#[cold]
#[inline(always)]
fn cold() {}

/// Returns a zeroed vector that LLVM cannot see is zero, for the expand loads to merge into.
/// Zen 4/5 give the zero-masking form of VPEXPANDB a dependency on its old destination. Go's
/// lands in the register its tokens were just loaded into, but LLVM picks the copy loop's
/// register, so each expansion waited for the last copy of the batch before: the expansion
/// alone took 1.8 times Go's.
#[inline]
#[target_feature(enable = "avx2,bmi2,avx512f,avx512bw,avx512vl,avx512vbmi,avx512vbmi2,popcnt")]
fn zreg() -> __m512i {
    let mut v = _mm512_setzero_si512();
    // SAFETY: the template is empty; it neither reads nor writes memory.
    unsafe { asm!("/* {0} */", inout(zmm_reg) v, options(pure, nomem, nostack, preserves_flags)) };
    v
}

/// Returns the mask k, which LLVM cannot see through. Without it, LLVM moves the new offset
/// mask of groups 2 and 3 through the stack into a vector register, as an 8-byte store that a
/// 16-byte load reads back, which cannot be forwarded, instead of shifting it with KSHIFTRQ.
#[inline]
#[target_feature(enable = "avx2,bmi2,avx512f,avx512bw,avx512vl,avx512vbmi,avx512vbmi2,popcnt")]
fn kbar(mut k: u64) -> u64 {
    // SAFETY: the template is empty; it neither reads nor writes memory.
    unsafe { asm!("/* {0} */", inout(kreg) k, options(pure, nomem, nostack, preserves_flags)) };
    k
}

/// Returns x, which LLVM cannot see through.
#[inline(always)]
fn opaque(mut x: usize) -> usize {
    // SAFETY: the template is empty; it neither reads nor writes memory.
    unsafe { asm!("/* {0} */", inout(reg) x, options(pure, nomem, nostack, preserves_flags)) };
    x
}

/// # Safety
/// p has 32 readable bytes.
#[inline]
#[target_feature(enable = "avx2,bmi2,avx512f,avx512bw,avx512vl,avx512vbmi,avx512vbmi2,popcnt")]
unsafe fn load32(p: *const u8) -> __m256i {
    // SAFETY: the caller's.
    unsafe { _mm256_loadu_si256(p.cast()) }
}

/// # Safety
/// p has 32 writable bytes.
#[inline]
#[target_feature(enable = "avx2,bmi2,avx512f,avx512bw,avx512vl,avx512vbmi,avx512vbmi2,popcnt")]
unsafe fn store32(p: *mut u8, v: __m256i) {
    // SAFETY: the caller's.
    unsafe { _mm256_storeu_si256(p.cast(), v) }
}

/// # Safety
/// p has 64 readable bytes.
#[inline]
#[target_feature(enable = "avx2,bmi2,avx512f,avx512bw,avx512vl,avx512vbmi,avx512vbmi2,popcnt")]
unsafe fn load64(p: *const u8) -> __m512i {
    // SAFETY: the caller's.
    unsafe { _mm512_loadu_si512(p.cast()) }
}

/// # Safety
/// p has 64 writable bytes.
#[inline]
#[target_feature(enable = "avx2,bmi2,avx512f,avx512bw,avx512vl,avx512vbmi,avx512vbmi2,popcnt")]
unsafe fn store64(p: *mut u8, v: __m512i) {
    // SAFETY: the caller's.
    unsafe { _mm512_storeu_si512(p.cast(), v) }
}

/// Copies n bytes, n > 0, from s to p in steps of W bytes, 32 or 64 (Go's `steps`). Each step
/// loads after the previous store, as matches that overlap their output need.
///
/// # Safety
/// s and p have n bytes rounded up to W, readable and writable.
#[inline]
#[target_feature(enable = "avx2,bmi2,avx512f,avx512bw,avx512vl,avx512vbmi,avx512vbmi2,popcnt")]
unsafe fn steps<const W: usize>(mut p: *mut u8, mut s: *const u8, n: usize) {
    let mut k = n.div_ceil(W);
    loop {
        // SAFETY: the caller's.
        unsafe {
            if W == 64 {
                store64(p, load64(s));
            } else {
                store32(p, load32(s));
            }
            (p, s) = (p.add(W), s.add(W));
        }
        k -= 1;
        if k == 0 {
            break;
        }
    }
}

/// Copies n bytes, n >= W, from s to p exactly (Go's `stepsExact`): in steps of W bytes, 32 or
/// 64, from byte from on, then the last W bytes, which an offset of at least W makes valid.
///
/// # Safety
/// s and p have n bytes, readable and writable.
#[inline]
#[target_feature(enable = "avx2,bmi2,avx512f,avx512bw,avx512vl,avx512vbmi,avx512vbmi2,popcnt")]
unsafe fn steps_exact<const W: usize>(p: *mut u8, s: *const u8, from: usize, n: usize) {
    let mut i = from;
    // SAFETY: the caller's; every step ends at most at n.
    unsafe {
        while i + W < n {
            if W == 64 {
                store64(p.add(i), load64(s.add(i)));
            } else {
                store32(p.add(i), load32(s.add(i)));
            }
            i += W;
        }
        if W == 64 {
            store64(p.add(n - W), load64(s.add(n - W)));
        } else {
            store32(p.add(n - W), load32(s.add(n - W)));
        }
    }
}

/// Stores the literal and match lengths of a batch as words in llw and mlw, from its literal
/// lengths l (0 without literals) and tokens t, and returns the escape cursor after the batch
/// (Go `simdResolve512`). Escaped lengths (33) add the next escape byte, and an operation's
/// literal length escape comes before its match escape.
///
/// # Safety
/// esc holds an escape for each literal length of 33 in l and match length code of 33 in t.
#[inline]
#[target_feature(enable = "avx2,bmi2,avx512f,avx512bw,avx512vl,avx512vbmi,avx512vbmi2,popcnt")]
unsafe fn resolve(
    l: __m512i,
    t: __m512i,
    mut esc: *const u8,
    llw: &mut [u16; BATCH],
    mlw: &mut [u16; BATCH],
) -> *const u8 {
    let a = _mm512_cmpeq_epi8_mask(l, _mm512_set1_epi8(MAX_LEN as i8 + 1));
    // Length code 33 is tokens 132 and up.
    let b = _mm512_cmpge_epu8_mask(t, _mm512_set1_epi8(132u8 as i8));
    let cff = _mm512_set1_epi16(0xff);
    // Up to 128 escapes: 32 operations at a time, two escape lanes each. A macro, as LLVM
    // keeps a loop over the halves, with a select of the half's lengths.
    macro_rules! half {
        ($h:literal, $ly:expr, $ty:expr) => {{
            // Bit 2i is the literal escape of operation 32h+i, bit 2i+1 its match escape.
            let k = _pdep_u64(a >> (32 * $h), 0x5555555555555555)
                | _pdep_u64(b >> (32 * $h), 0xaaaaaaaaaaaaaaaa);
            // SAFETY: k selects the escapes of these operations, the next ones of the run, and
            // the arrays have 64 words.
            unsafe {
                let e = _mm512_mask_expandloadu_epi8(zreg(), k, esc.cast());
                esc = esc.add(k.count_ones() as usize);
                let w = _mm512_add_epi16(_mm512_cvtepu8_epi16($ly), _mm512_and_si512(e, cff));
                _mm512_store_si512(llw.as_mut_ptr().add(32 * $h).cast(), w);
                let w = _mm512_srli_epi16::<2>(_mm512_cvtepu8_epi16($ty));
                let w = _mm512_add_epi16(w, _mm512_srli_epi16::<8>(e));
                _mm512_store_si512(mlw.as_mut_ptr().add(32 * $h).cast(), w);
            }
        }};
    }
    half!(0, _mm512_castsi512_si256(l), _mm512_castsi512_si256(t));
    half!(
        1,
        _mm512_extracti64x4_epi64::<1>(l),
        _mm512_extracti64x4_epi64::<1>(t)
    );
    esc
}

/// Copies the bytes of an escaped length 33+e after the first 32 from s to p (Go
/// `simdLongRest`): lengths up to 96 take one 64-byte copy and no loop, as the number of
/// passes of one is hard to predict; longer ones go on in steps of 64 bytes. Each 32 bytes
/// load after the previous store, as overlapping matches with offsets of 32 to 63 need.
///
/// # Safety
/// s and p have 33+e bytes and 63 bytes after them, readable and writable.
#[inline]
#[target_feature(enable = "avx2,bmi2,avx512f,avx512bw,avx512vl,avx512vbmi,avx512vbmi2,popcnt")]
unsafe fn copy_tail(p: *mut u8, s: *const u8, e: usize) {
    // SAFETY: the caller's: each 64 bytes start below 33+e, so they end at most 63 past it.
    unsafe {
        store32(p.add(32), load32(s.add(32)));
        store32(p.add(64), load32(s.add(64)));
        let mut i = 96;
        while i < 33 + e {
            store32(p.add(i), load32(s.add(i)));
            store32(p.add(i + 32), load32(s.add(i + 32)));
            i += 64;
        }
    }
}

/// Returns the 32 bytes at `dst[i..]` repeated with period r, which is below 64 (VPERMB row r).
///
/// # Safety
/// `dst[i..]` has 32 readable bytes.
#[inline]
#[target_feature(enable = "avx2,bmi2,avx512f,avx512bw,avx512vl,avx512vbmi,avx512vbmi2,popcnt")]
unsafe fn pattern(r: usize, dst: *const u8, i: usize) -> __m256i {
    // SAFETY: rows have 32 bytes, and dst[i..] is the caller's. The row is loaded first, so
    // LLVM doesn't hoist the source address out of the branches, which costs an add.
    unsafe {
        let row = load32(PERM_TAB[r].as_ptr());
        _mm256_permutexvar_epi8(row, load32(dst.add(i)))
    }
}

/// Runs the first n operations of a chunk, see [`exec_go`](super::exec::exec_go) (Go
/// `genSIMDExec512`). Each batch of [`BATCH`] operations is first expanded into the literal
/// length and the resolved offset of each operation, so the copy loop does no stream
/// bookkeeping. With DELTA, the first 32 literals of each operation are added to their delta
/// references. With FLAT, the chunk has the no-overlap flag, see
/// [`exec_flat_go`](super::exec::exec_flat_go), and its offset bits start at bit pos. ESC
/// selects how escaped lengths are handled: [`ESC_BRANCH`], none for chunks without escapes, or
/// with [`ESC_WIDE`], for chunks with many escapes, the expansion also resolves them, and the
/// loop copies 64 literals and 64 match bytes at once, so only lengths above 64 branch.
///
/// The functions that run it start with [`page_align`](crate::block::decode::page_align): on
/// AMD Zen 5, corpus decode ran 6-8% slower than at 0 or 32 bytes past 64 when unrelated changes
/// to the crate put its copy loop at 48.
///
/// # Safety
/// As for [`ExecFlatRawFn`](super::exec::ExecFlatRawFn).
#[inline]
#[target_feature(enable = "avx2,bmi2,avx512f,avx512bw,avx512vl,avx512vbmi,avx512vbmi2,popcnt")]
#[allow(clippy::too_many_arguments)]
unsafe fn exec<const DELTA: bool, const FLAT: bool, const ESC: u8>(
    dst: *mut u8,
    lits: *const u8,
    mut tok: *const u8,
    mut ll: *const u8,
    mut offc: *const u8,
    raw: *const u8,
    nraw: usize,
    mut esc: *const u8,
    n: usize,
    pos: usize,
    st: &mut [usize; 4],
) {
    // The copy loop runs at least one operation.
    if n == 0 {
        return;
    }
    let mut d = st[0];
    // SAFETY: the run has n tokens, and st[1] is a literal position.
    let (end, mut litp) = unsafe { (tok.add(n), lits.add(st[1])) };
    // The offset in effect after the last expanded operation, in every lane.
    let mut carry = _mm512_set1_epi32(st[2] as i32);
    let mut last = st[2];
    let mut s_pos = pos;
    let zero = _mm512_setzero_si512();
    let ones = _mm512_set1_epi32(-1);
    let (c1, c2, c1f) = (
        _mm512_set1_epi32(0x01010101),
        _mm512_set1_epi32(0x02020202),
        _mm512_set1_epi32(0x1f1f1f1f),
    );
    let (c7, c8, c15) = (
        _mm512_set1_epi32(7),
        _mm512_set1_epi32(8),
        _mm512_set1_epi32(15),
    );
    let iota = _mm512_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15);
    // Dword lanes 0-7 select qword 0, lanes 8-15 qword 1.
    let gidx = _mm512_maskz_mov_epi32(0xff00, c2);
    let c0123 = _mm512_set1_epi32(0x03020100);
    // Selects the low byte of each dword into all its bytes.
    let lowb = _mm512_broadcast_i32x4(_mm_setr_epi8(
        0, 0, 0, 0, 4, 4, 4, 4, 8, 8, 8, 8, 12, 12, 12, 12,
    ));
    // Without delta, the expansion raises the offsets, from the tokens of the batch.
    let raise = FLAT && !DELTA;
    let c32 = _mm512_set1_epi32(MAX_LEN as i32);
    let wide = ESC == ESC_WIDE;
    let mut x = Batch {
        llx: [0; BATCH],
        offx: [0; BATCH],
        llw: [0; BATCH],
        mlw: [0; BATCH],
    };
    loop {
        // The largest offset of the batch, and of the one in effect before it, in each lane.
        let mut omax = carry;
        let m = (end as usize - tok as usize).min(BATCH);
        let kv = _bzhi_u64(u64::MAX, m as u32);
        // SAFETY: kv selects the next m tokens of the run.
        let tokv = unsafe { _mm512_maskz_loadu_epi8(kv, tok.cast()) };
        // The lanes of the batch's operations with literals and with new offsets.
        let k_lit = _mm512_test_epi8_mask(tokv, c2);
        let k_new = _mm512_mask_testn_epi8_mask(kv, tokv, c1);
        // SAFETY: the expand loads only read the values they place, the next literal lengths,
        // escapes and offset symbols of the run, and the batch's arrays have 64 values.
        let sym = unsafe {
            let l = _mm512_mask_expandloadu_epi8(zreg(), k_lit, ll.cast());
            ll = ll.add(k_lit.count_ones() as usize);
            if wide {
                esc = resolve(l, tokv, esc, &mut x.llw, &mut x.mlw);
            } else {
                _mm512_store_si512(x.llx.as_mut_ptr().cast(), l);
            }
            let s = _mm512_mask_expandloadu_epi8(zreg(), k_new, offc.cast());
            offc = offc.add(k_new.count_ones() as usize);
            s
        };
        // The offset symbols of the batch with 0 for repeats, their raw bit counts, the bit
        // counts before each within its 8 operations, and the bit position of each 8 operations.
        // nb = max(s>>3 - 1, 0). Its sums within 8 operations fit in bytes.
        let nb8 = _mm512_subs_epu8(_mm512_and_si512(_mm512_srli_epi16::<3>(sym), c1f), c1);
        let mut y = nb8;
        y = _mm512_add_epi8(y, _mm512_slli_epi64::<8>(y));
        y = _mm512_add_epi8(y, _mm512_slli_epi64::<16>(y));
        y = _mm512_add_epi8(y, _mm512_slli_epi64::<32>(y));
        let exc8 = _mm512_sub_epi8(y, nb8);
        let t8 = _mm512_sad_epu8(nb8, zero);
        let mut q = t8;
        q = _mm512_add_epi64(q, _mm512_alignr_epi64::<7>(q, zero));
        q = _mm512_add_epi64(q, _mm512_alignr_epi64::<6>(q, zero));
        q = _mm512_add_epi64(q, _mm512_alignr_epi64::<4>(q, zero));
        let qabs = _mm512_add_epi64(_mm512_sub_epi64(q, t8), _mm512_set1_epi64(s_pos as i64));
        s_pos += _mm_cvtsi128_si64(_mm512_castsi512_si128(_mm512_alignr_epi64::<7>(q, q))) as usize;

        // Decodes the offsets of operations 16h to 16h+15 of the batch into offx.
        // Symbol 0 decodes as offset 0, which then takes the offset before it.
        macro_rules! group {
            ($h:literal) => {{
                // The lane each operation takes its offset from: the last new offset up to
                // it, or -1 for the carry.
                let kg = _kshiftri_mask64::<{ 16 * $h }>(kbar(k_new)) as u16;
                let mut from = _mm512_mask_mov_epi32(ones, kg, iota);
                from = _mm512_max_epi32(_mm512_alignr_epi32::<15>(from, ones), from);
                from = _mm512_max_epi32(_mm512_alignr_epi32::<14>(from, ones), from);
                from = _mm512_max_epi32(_mm512_alignr_epi32::<12>(from, ones), from);
                from = _mm512_max_epi32(_mm512_alignr_epi32::<8>(from, ones), from);
                let s = _mm512_cvtepu8_epi32(_mm512_extracti32x4_epi32::<$h>(sym));
                let nb = _mm512_cvtepu8_epi32(_mm512_extracti32x4_epi32::<$h>(nb8));
                let mut bp = _mm512_cvtepu8_epi32(_mm512_extracti32x4_epi32::<$h>(exc8));
                let qs = _mm512_alignr_epi64::<{ 2 * $h }>(qabs, qabs);
                bp = _mm512_add_epi32(_mm512_permutexvar_epi32(gidx, qs), bp);
                // The 64 raw bytes from the byte holding the first bit position. Offset symbols
                // above 175, which the stats reject, take 21 to 30 bits here where OFF_TAB gives
                // them none, so in a chunk that bypassed the stats (only direct calls of the
                // loops do) the position can pass nraw: the mask then loads nothing, and the
                // offsets, wrong but clamped, keep the memory rules.
                let wb = _mm_cvtsi128_si64(_mm512_castsi512_si128(qs)) as usize >> 3;
                let kr = _bzhi_u64(u64::MAX, nraw.saturating_sub(wb).min(64) as u32);
                // SAFETY: kr selects the bytes from wb up to nraw, if any, and a masked load
                // touches no memory outside its mask.
                let mut w = unsafe { _mm512_maskz_loadu_epi8(kr, raw.wrapping_add(wb).cast()) };
                // Gather the 4 bytes from each bit position, then shift and mask.
                let mut xi = _mm512_sub_epi32(bp, _mm512_set1_epi32((wb << 3) as i32));
                xi = _mm512_shuffle_epi8(_mm512_srli_epi32::<3>(xi), lowb);
                xi = _mm512_add_epi8(c0123, xi);
                w = _mm512_permutexvar_epi8(xi, w);
                w = _mm512_srlv_epi32(w, _mm512_and_si512(c7, bp));
                w = _mm512_andnot_si512(_mm512_sllv_epi32(ones, nb), w);
                // The offset is (s&7 | min(s, 8)&8) << nb, plus the bits.
                let base = _mm512_ternarylogic_epi32::<0xd8>(_mm512_min_epu32(c8, s), s, c7);
                w = _mm512_add_epi32(_mm512_sllv_epi32(base, nb), w);
                let from = _mm512_permutex2var_epi32(w, from, carry);
                omax = _mm512_max_epu32(from, omax);
                let o = if raise {
                    // The copy loop uses the offsets raised to min(ml, 32); the carry stays
                    // the repeat offset.
                    let ml = _mm512_cvtepu8_epi32(_mm512_extracti32x4_epi32::<$h>(tokv));
                    let ml = _mm512_min_epu32(c32, _mm512_srli_epi32::<2>(ml));
                    _mm512_max_epu32(from, ml)
                } else {
                    from
                };
                // SAFETY: offx has 64 dwords.
                unsafe { _mm512_store_si512(x.offx.as_mut_ptr().add(16 * $h).cast(), o) };
                carry = _mm512_permutexvar_epi32(c15, from);
            }};
        }
        group!(0);
        if m > 16 {
            group!(1);
            if m > 32 {
                group!(2);
                if m > 48 {
                    group!(3);
                }
            }
        }

        // Runs the operations of the batch (Go's copyLoop). With check, offsets beyond the
        // position are clamped to it: in a branch out of the loop, which our encoders never
        // need, and for delta references with a move.
        //
        // The operations keep the memory rules: they end SLACK bytes before the end of dst,
        // each store ends at most SLACK bytes past its operation (32 without wide, but for
        // escaped lengths), literals are readable SLACK bytes past those they use, the escapes
        // are the run's, and offsets are at most the position, so sources are inside dst.
        macro_rules! delta_ref {
            ($check:literal) => {{
                // The references use the offset from before this operation, clamped to the
                // position.
                let mut dr = last;
                if FLAT {
                    // Raised to 32 first. The position is at least 32, so the references don't
                    // repeat.
                    dr = dr.max(MAX_LEN);
                }
                if $check {
                    dr = opaque(dr.min(d));
                }
                let rs = d - dr;
                // SAFETY: rs is at most d, and the operation's 32 bytes at d are inside dst.
                if !FLAT && dr < MAX_LEN {
                    cold();
                    unsafe { pattern(dr, dst, rs) }
                } else {
                    unsafe { load32(dst.add(rs)) }
                }
            }};
        }
        macro_rules! copy_loop {
            ($check:literal) => {
                for j in 0..m {
                    // With wide, the match length comes from the expansion, and only the raise
                    // needs the length code.
                    // SAFETY: j < m, so this is a token of the run.
                    let mut t = if !wide || FLAT && DELTA {
                        unsafe { *tok.add(j) as usize }
                    } else {
                        0
                    };
                    // SAFETY (both): literals are readable SLACK bytes from the next one, and
                    // the operation's SLACK bytes at d are inside dst.
                    if wide {
                        let mut lv = unsafe { load64(litp) };
                        if DELTA {
                            // The 32-byte references leave the upper half 0, so only the first
                            // 32 literals add.
                            lv = _mm512_add_epi8(lv, _mm512_zextsi256_si512(delta_ref!($check)));
                        }
                        unsafe { store64(dst.add(d), lv) };
                    } else {
                        let mut lv = unsafe { load32(litp) };
                        if DELTA {
                            lv = _mm256_add_epi8(lv, delta_ref!($check));
                        }
                        unsafe { store32(dst.add(d), lv) };
                    }
                    let mut llv = if wide {
                        x.llw[j] as usize
                    } else {
                        x.llx[j] as usize
                    };
                    let mut o = x.offx[j] as usize;
                    if wide {
                        if llv > 64 {
                            cold();
                            // SAFETY: the literals and output of the operation, llv bytes,
                            // have SLACK bytes of slack.
                            unsafe { steps::<64>(dst.add(d + 64), litp.add(64), llv - 64) };
                        }
                    } else if ESC == ESC_BRANCH && llv == MAX_LEN + 1 {
                        cold();
                        // Escaped literal lengths are 33 plus an escape byte; the first 32
                        // literals are stored.
                        // SAFETY: the run has an escape for each literal length of 33, and the
                        // literals and output of the operation, 33+e bytes, have SLACK bytes of
                        // slack.
                        let e = unsafe { *esc } as usize;
                        esc = unsafe { esc.add(1) };
                        llv = e + MAX_LEN + 1;
                        unsafe { copy_tail(dst.add(d), litp, e) };
                    }
                    d += llv;
                    // SAFETY: the operation's literals are inside lits.
                    litp = unsafe { litp.add(llv) };
                    if DELTA {
                        last = o;
                    }
                    if FLAT && DELTA {
                        // Without delta, the expansion raised the offset. Encoders only take it
                        // with an escaped match (code 33) at offset 32, which keeps o: escaped
                        // matches only raise it to 32.
                        t >>= 2;
                        if o < t {
                            cold();
                            o = if t == MAX_LEN + 1 { o.max(MAX_LEN) } else { t };
                        }
                    }
                    if $check && o > d {
                        // Matches copy from the offset clamped to the position.
                        cold();
                        o = d;
                    }
                    // Without the barrier, LLVM keeps o for the check of long matches instead of
                    // taking d - src, as Go does, which costs a register on the pattern path.
                    let src = opaque(d - o);
                    if wide {
                        // Opaque, or LLVM compares the word and zero-extends it twice.
                        t = opaque(x.mlw[j] as usize);
                        // SAFETY: src is at most d, the match's t bytes from d have SLACK bytes
                        // of slack, and copies from src end before d + SLACK.
                        if o < t {
                            cold();
                            // Offsets below the length: up to 32 bytes from the pattern table,
                            // longer in 32-byte steps.
                            if !FLAT && t <= MAX_LEN {
                                unsafe { store32(dst.add(d), pattern(o, dst, src)) };
                            } else {
                                // Matches longer than 32 bytes need an offset of at least 32.
                                if !FLAT && o < MAX_LEN {
                                    st[3] = 1;
                                }
                                unsafe { steps::<32>(dst.add(d), dst.add(src), t) };
                            }
                        } else {
                            // One 64-byte copy when the offset is at least the length: the
                            // source bytes it needs are all written.
                            unsafe { store64(dst.add(d), load64(dst.add(src))) };
                            if t > 64 {
                                cold();
                                unsafe { steps::<64>(dst.add(d + 64), dst.add(src + 64), t - 64) };
                            }
                        }
                    } else {
                        if !(FLAT && DELTA) {
                            t >>= 2;
                        }
                        // SAFETY: src is at most d, and the match's first 32 bytes at d are
                        // inside dst.
                        let v = if !FLAT && o < t {
                            // Taken when the offset is below min(ml, 33). Row 32 is a plain
                            // copy.
                            cold();
                            unsafe { pattern(o, dst, src) }
                        } else {
                            unsafe { load32(dst.add(src)) }
                        };
                        unsafe { store32(dst.add(d), v) };
                        if ESC == ESC_BRANCH && t == MAX_LEN + 1 {
                            cold();
                            // Matches longer than 32 bytes need an offset of at least 32.
                            if !FLAT && d - src < MAX_LEN {
                                st[3] = 1;
                            }
                            // SAFETY: the run has an escape for each match length code of 33,
                            // and the match, 33+e bytes from d, has SLACK bytes of slack; src is
                            // before d.
                            let e = unsafe { *esc } as usize;
                            esc = unsafe { esc.add(1) };
                            unsafe { copy_tail(dst.add(d), dst.add(src), e) };
                            // Added here, so the loop adds the length code without a merge.
                            d += e;
                        }
                    }
                    d += t;
                }
            };
        }
        // Positions only grow, so when neither the offsets of the batch nor the one in effect
        // before it are beyond the position at its start, no operation of the batch clamps,
        // and it runs without the checks. Valid encoders never need the clamp, so outside the
        // start of a block this is the common case.
        if _mm512_reduce_max_epu32(omax) as usize <= d {
            copy_loop!(false);
        } else {
            copy_loop!(true);
        }
        // SAFETY: the batch's m tokens are the run's.
        tok = unsafe { tok.add(m) };
        if tok >= end {
            break;
        }
    }
    st[0] = d;
    st[1] = litp as usize - lits as usize;
    st[2] = if DELTA {
        last
    } else {
        _mm_cvtsi128_si32(_mm512_castsi512_si128(carry)) as u32 as usize
    };
}

/// Runs the first n operations of a chunk (Go `simdExecAVX512`, and `simdExecAVX512NoEsc` and
/// `simdExecAVX512Esc` with [`ESC_NONE`](super::exec::ESC_NONE) and [`ESC_WIDE`]).
///
/// # Safety
/// As for [`ExecRawFn`](super::exec::ExecRawFn).
#[target_feature(enable = "avx2,bmi2,avx512f,avx512bw,avx512vl,avx512vbmi,avx512vbmi2,popcnt")]
#[allow(clippy::too_many_arguments)]
pub(super) unsafe fn exec_avx512<const ESC: u8>(
    dst: *mut u8,
    lits: *const u8,
    tok: *const u8,
    ll: *const u8,
    offc: *const u8,
    raw: *const u8,
    nraw: usize,
    esc: *const u8,
    n: usize,
    st: &mut [usize; 4],
) {
    crate::block::decode::page_align();
    // SAFETY: the caller's.
    unsafe { exec::<false, false, ESC>(dst, lits, tok, ll, offc, raw, nraw, esc, n, 0, st) }
}

/// Runs the first n operations of a chunk with delta literals (Go `simdExecDeltaAVX512`, and
/// `simdExecDeltaAVX512NoEsc` and `simdExecDeltaAVX512Esc` with
/// [`ESC_NONE`](super::exec::ESC_NONE) and [`ESC_WIDE`]).
///
/// # Safety
/// As for [`ExecRawFn`](super::exec::ExecRawFn).
#[target_feature(enable = "avx2,bmi2,avx512f,avx512bw,avx512vl,avx512vbmi,avx512vbmi2,popcnt")]
#[allow(clippy::too_many_arguments)]
pub(super) unsafe fn exec_delta_avx512<const ESC: u8>(
    dst: *mut u8,
    lits: *const u8,
    tok: *const u8,
    ll: *const u8,
    offc: *const u8,
    raw: *const u8,
    nraw: usize,
    esc: *const u8,
    n: usize,
    st: &mut [usize; 4],
) {
    crate::block::decode::page_align();
    // SAFETY: the caller's.
    unsafe { exec::<true, false, ESC>(dst, lits, tok, ll, offc, raw, nraw, esc, n, 0, st) }
}

/// Runs the first n operations of a chunk with the no-overlap flag, from bit pos of raw (Go
/// `simdExecFlatAVX512`, and `simdExecFlatAVX512NoEsc` and `simdExecFlatAVX512Esc` with
/// [`ESC_NONE`](super::exec::ESC_NONE) and [`ESC_WIDE`]). The operations start at position 32
/// or later.
///
/// # Safety
/// As for [`ExecFlatRawFn`](super::exec::ExecFlatRawFn).
#[target_feature(enable = "avx2,bmi2,avx512f,avx512bw,avx512vl,avx512vbmi,avx512vbmi2,popcnt")]
#[allow(clippy::too_many_arguments)]
pub(super) unsafe fn exec_flat_avx512<const ESC: u8>(
    dst: *mut u8,
    lits: *const u8,
    tok: *const u8,
    ll: *const u8,
    offc: *const u8,
    raw: *const u8,
    nraw: usize,
    esc: *const u8,
    n: usize,
    pos: usize,
    st: &mut [usize; 4],
) {
    crate::block::decode::page_align();
    // SAFETY: the caller's.
    unsafe { exec::<false, true, ESC>(dst, lits, tok, ll, offc, raw, nraw, esc, n, pos, st) }
}

/// Runs the first n operations of a chunk with the no-overlap flag and delta literals, from
/// bit pos of raw (Go `simdExecFlatDeltaAVX512`, and `simdExecFlatDeltaAVX512NoEsc` and
/// `simdExecFlatDeltaAVX512Esc` with [`ESC_NONE`](super::exec::ESC_NONE) and [`ESC_WIDE`]).
/// The operations start at position 32 or later.
///
/// # Safety
/// As for [`ExecFlatRawFn`](super::exec::ExecFlatRawFn).
#[target_feature(enable = "avx2,bmi2,avx512f,avx512bw,avx512vl,avx512vbmi,avx512vbmi2,popcnt")]
#[allow(clippy::too_many_arguments)]
pub(super) unsafe fn exec_flat_delta_avx512<const ESC: u8>(
    dst: *mut u8,
    lits: *const u8,
    tok: *const u8,
    ll: *const u8,
    offc: *const u8,
    raw: *const u8,
    nraw: usize,
    esc: *const u8,
    n: usize,
    pos: usize,
    st: &mut [usize; 4],
) {
    crate::block::decode::page_align();
    // SAFETY: the caller's.
    unsafe { exec::<true, true, ESC>(dst, lits, tok, ll, offc, raw, nraw, esc, n, pos, st) }
}

/// The type 1 loops, which start with [`page_align`](crate::block::decode::page_align), for its
/// test.
#[cfg(all(test, not(target_vendor = "apple")))]
pub(in crate::block) fn page_aligned() -> [*const (); 12] {
    use super::exec::ESC_NONE;
    [
        exec_avx512::<ESC_BRANCH> as *const (),
        exec_avx512::<ESC_NONE> as *const (),
        exec_avx512::<ESC_WIDE> as *const (),
        exec_delta_avx512::<ESC_BRANCH> as *const (),
        exec_delta_avx512::<ESC_NONE> as *const (),
        exec_delta_avx512::<ESC_WIDE> as *const (),
        exec_flat_avx512::<ESC_BRANCH> as *const (),
        exec_flat_avx512::<ESC_NONE> as *const (),
        exec_flat_avx512::<ESC_WIDE> as *const (),
        exec_flat_delta_avx512::<ESC_BRANCH> as *const (),
        exec_flat_delta_avx512::<ESC_NONE> as *const (),
        exec_flat_delta_avx512::<ESC_WIDE> as *const (),
    ]
}

/// Runs up to n operations of a chunk with entries of the phrase book of a block of type 4, see
/// [`exec_ent`](super::exec::exec_ent), and returns how many it ran (Go `genSIMDExec512` with
/// `simdEscEnt`). It is [`exec`] with [`ESC_WIDE`], whose expansion also gives each entry its
/// number, from the raw bits of the offsets, and its descriptor, which the copy loop selects
/// without a branch. It stops before an operation that could write at position end or later;
/// its escaped matches end exactly, and its escaped literals run only where they and 64 bytes
/// after them stay before end. Without delta, the copy loop raises the
/// offsets, as it keeps the repeat offset of each operation. A separate function, so the type 1
/// loops of [`exec`] compile as before.
///
/// One difference from Go, for the memory rules: a batch with a literal length above 33, which
/// only invalid streams have, runs the checked copy loop, as its output is unbounded without
/// an escape.
///
/// # Safety
/// As for [`EntRawFn`](super::exec::EntRawFn).
#[inline]
#[target_feature(enable = "avx2,bmi2,avx512f,avx512bw,avx512vl,avx512vbmi,avx512vbmi2,popcnt")]
#[allow(clippy::too_many_arguments)]
unsafe fn exec_ent<const DELTA: bool, const FLAT: bool>(
    dst: *mut u8,
    lits: *const u8,
    mut tok: *const u8,
    mut ll: *const u8,
    mut offc: *const u8,
    raw: *const u8,
    nraw: usize,
    mut esc: *const u8,
    n: usize,
    pos: usize,
    st: &mut [usize; 4],
    book: *const u8,
    dir: *const u32,
    mask: usize,
    end_pos: usize,
) -> usize {
    // The copy loop runs at least one operation.
    if n == 0 {
        return 0;
    }
    let tok0 = tok;
    // The last position an operation starts from: it writes 64 literals and 64 bytes after up
    // to 64 literals.
    let lim = end_pos.wrapping_sub(128) as isize;
    let mut d = st[0];
    // SAFETY: the run has n tokens, and st[1] is a literal position.
    let (end, mut litp) = unsafe { (tok.add(n), lits.add(st[1])) };
    // The offset in effect after the last expanded operation, in every lane.
    let mut carry = _mm512_set1_epi32(st[2] as i32);
    // The repeat offset before each operation with delta; without, the offset in effect after
    // the operations run.
    let mut last = st[2];
    let mut s_pos = pos;
    let zero = _mm512_setzero_si512();
    let ones = _mm512_set1_epi32(-1);
    let (c1, c2, c1f) = (
        _mm512_set1_epi32(0x01010101),
        _mm512_set1_epi32(0x02020202),
        _mm512_set1_epi32(0x1f1f1f1f),
    );
    let (c7, c8, c15) = (
        _mm512_set1_epi32(7),
        _mm512_set1_epi32(8),
        _mm512_set1_epi32(15),
    );
    let iota = _mm512_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15);
    // Dword lanes 0-7 select qword 0, lanes 8-15 qword 1.
    let gidx = _mm512_maskz_mov_epi32(0xff00, c2);
    let c0123 = _mm512_set1_epi32(0x03020100);
    // Selects the low byte of each dword into all its bytes.
    let lowb = _mm512_broadcast_i32x4(_mm_setr_epi8(
        0, 0, 0, 0, 4, 4, 4, 4, 8, 8, 8, 8, 12, 12, 12, 12,
    ));
    let (c34, c3f, c136) = (
        _mm512_set1_epi8(34),
        _mm512_set1_epi8(0x3f),
        _mm512_set1_epi8(136u8 as i8),
    );
    let mut x = EntBatch {
        offx: [0; BATCH],
        llw: [0; BATCH],
        mlw: [0; BATCH],
        entx: [0; BATCH],
        entn: [0; BATCH],
        tokx: [0; BATCH],
    };
    loop {
        // The largest offset of the batch, and of the one in effect before it, in each lane.
        let mut omax = carry;
        if !DELTA {
            last = _mm_cvtsi128_si32(_mm512_castsi512_si128(carry)) as u32 as usize;
        }
        let m = (end as usize - tok as usize).min(BATCH);
        let kv = _bzhi_u64(u64::MAX, m as u32);
        // SAFETY: kv selects the next m tokens of the run.
        let tokv = unsafe { _mm512_maskz_loadu_epi8(kv, tok.cast()) };
        // The lanes of the batch's operations with literals, with entries, tokens 136 and up,
        // which have no offset symbol, and with new offsets, and the tokens without the entries.
        let k_lit = _mm512_test_epi8_mask(tokv, c2);
        let k_ent = _mm512_mask_cmpge_epu8_mask(kv, tokv, c136);
        let k_new = _mm512_mask_testn_epi8_mask(kv, tokv, c1) & !k_ent;
        let tm = _mm512_maskz_mov_epi8(!k_ent, tokv);
        // The escapes of the batch, and the operations with literal lengths above 33.
        let (s_esc, big);
        // SAFETY: the expand loads only read the values they place, the next literal lengths,
        // escapes and offset symbols of the run, and the batch's arrays have 64 values.
        let sym = unsafe {
            _mm512_store_si512(x.tokx.as_mut_ptr().cast(), tm);
            let l = _mm512_mask_expandloadu_epi8(zreg(), k_lit, ll.cast());
            ll = ll.add(k_lit.count_ones() as usize);
            let e0 = esc;
            esc = resolve(l, tm, esc, &mut x.llw, &mut x.mlw);
            s_esc = esc as usize - e0 as usize;
            big = _mm512_cmpgt_epu8_mask(l, _mm512_set1_epi8(MAX_LEN as i8 + 1));
            let s = _mm512_mask_expandloadu_epi8(zreg(), k_new, offc.cast());
            offc = offc.add(k_new.count_ones() as usize);
            s
        };
        // The offset symbols of the batch with 0 for repeats, their raw bit counts, the bit
        // counts before each within its 8 operations, and the bit position of each 8 operations.
        // nb = max(s>>3 - 1, 0), and entry numbers have code-34 raw bits. Their sums within 8
        // operations fit in bytes.
        let nb8 = _mm512_subs_epu8(_mm512_and_si512(_mm512_srli_epi16::<3>(sym), c1f), c1);
        let c = _mm512_and_si512(_mm512_srli_epi16::<2>(tokv), c3f);
        let nb8 = _mm512_mask_sub_epi8(nb8, k_ent, c, c34);
        let mut y = nb8;
        y = _mm512_add_epi8(y, _mm512_slli_epi64::<8>(y));
        y = _mm512_add_epi8(y, _mm512_slli_epi64::<16>(y));
        y = _mm512_add_epi8(y, _mm512_slli_epi64::<32>(y));
        let exc8 = _mm512_sub_epi8(y, nb8);
        let t8 = _mm512_sad_epu8(nb8, zero);
        let mut q = t8;
        q = _mm512_add_epi64(q, _mm512_alignr_epi64::<7>(q, zero));
        q = _mm512_add_epi64(q, _mm512_alignr_epi64::<6>(q, zero));
        q = _mm512_add_epi64(q, _mm512_alignr_epi64::<4>(q, zero));
        let qabs = _mm512_add_epi64(_mm512_sub_epi64(q, t8), _mm512_set1_epi64(s_pos as i64));
        s_pos += _mm_cvtsi128_si64(_mm512_castsi512_si128(_mm512_alignr_epi64::<7>(q, q))) as usize;

        // Decodes the offsets of operations 16h to 16h+15 of the batch into offx, and the
        // numbers of its entries into entn. Symbol 0 decodes as offset 0, which then takes the
        // offset before it.
        macro_rules! group {
            ($h:literal) => {{
                // The lane each operation takes its offset from: the last new offset up to
                // it, or -1 for the carry.
                let kg = _kshiftri_mask64::<{ 16 * $h }>(kbar(k_new)) as u16;
                let mut from = _mm512_mask_mov_epi32(ones, kg, iota);
                from = _mm512_max_epi32(_mm512_alignr_epi32::<15>(from, ones), from);
                from = _mm512_max_epi32(_mm512_alignr_epi32::<14>(from, ones), from);
                from = _mm512_max_epi32(_mm512_alignr_epi32::<12>(from, ones), from);
                from = _mm512_max_epi32(_mm512_alignr_epi32::<8>(from, ones), from);
                let s = _mm512_cvtepu8_epi32(_mm512_extracti32x4_epi32::<$h>(sym));
                let nb = _mm512_cvtepu8_epi32(_mm512_extracti32x4_epi32::<$h>(nb8));
                let mut bp = _mm512_cvtepu8_epi32(_mm512_extracti32x4_epi32::<$h>(exc8));
                let qs = _mm512_alignr_epi64::<{ 2 * $h }>(qabs, qabs);
                bp = _mm512_add_epi32(_mm512_permutexvar_epi32(gidx, qs), bp);
                // The 64 raw bytes from the byte holding the first bit position. The expansion
                // gives offset symbols above 175, which the stats reject, up to 30 raw bits
                // where OFF_TAB gives them none, so the position can pass the raw bits of the
                // run: the window then is empty.
                let wb = _mm_cvtsi128_si64(_mm512_castsi512_si128(qs)) as usize >> 3;
                let kr = _bzhi_u64(u64::MAX, nraw.saturating_sub(wb).min(64) as u32);
                // SAFETY: kr selects the bytes from wb up to nraw, if any; the masked load
                // reads no other.
                let mut w = unsafe { _mm512_maskz_loadu_epi8(kr, raw.wrapping_add(wb).cast()) };
                // Gather the 4 bytes from each bit position, then shift and mask.
                let mut xi = _mm512_sub_epi32(bp, _mm512_set1_epi32((wb << 3) as i32));
                xi = _mm512_shuffle_epi8(_mm512_srli_epi32::<3>(xi), lowb);
                xi = _mm512_add_epi8(c0123, xi);
                w = _mm512_permutexvar_epi8(xi, w);
                w = _mm512_srlv_epi32(w, _mm512_and_si512(c7, bp));
                let hi = _mm512_sllv_epi32(ones, nb);
                w = _mm512_andnot_si512(hi, w);
                // The offset is (s&7 | min(s, 8)&8) << nb, plus the bits. The number of an
                // entry is 2^nb-1 plus the bits: the bits that hi doesn't have.
                let base = _mm512_ternarylogic_epi32::<0xd8>(_mm512_min_epu32(c8, s), s, c7);
                let base = _mm512_sllv_epi32(base, nb);
                let ke = (k_ent >> (16 * $h)) as u16;
                w = _mm512_add_epi32(_mm512_mask_andnot_epi32(base, ke, hi, ones), w);
                let from = _mm512_permutex2var_epi32(w, from, carry);
                omax = _mm512_max_epu32(from, omax);
                // The numbers, and descriptor 0 for every operation: the entries get theirs
                // after the expansion.
                // SAFETY: offx, entn and entx have 64 dwords.
                unsafe {
                    _mm512_store_si512(x.offx.as_mut_ptr().add(16 * $h).cast(), from);
                    _mm512_store_si512(x.entn.as_mut_ptr().add(16 * $h).cast(), w);
                    _mm512_store_si512(x.entx.as_mut_ptr().add(16 * $h).cast(), zero);
                }
                carry = _mm512_permutexvar_epi32(c15, from);
            }};
        }
        group!(0);
        if m > 16 {
            group!(1);
            if m > 32 {
                group!(2);
                if m > 48 {
                    group!(3);
                }
            }
        }
        // The descriptors of the entries, from the directory. Go found a gather of 16 lanes
        // slower than loading them one at a time, and a lookup in the copy loop delays the copies
        // of all operations.
        let mut k = k_ent;
        while k != 0 {
            let i = k.trailing_zeros() as usize;
            // SAFETY: dir has mask + 1 entries.
            x.entx[i] = unsafe { *dir.add(x.entn[i] as usize & mask) };
            k &= k - 1;
        }

        // Runs the operations of the batch (Go's copyLoop). With check, offsets beyond the
        // position are clamped to it: in a branch out of the loop, which our encoders never
        // need, and for delta references with a move; and operations that could write at end
        // or later stop the loop, and run in the Go loop.
        //
        // The operations keep the memory rules of the entry loops: each starts at lim or
        // before, and writes up to 64 literals and 64 bytes after up to 64 literals; longer
        // literals check that they and 64 bytes after them stay before end, and longer matches
        // check their end and end exactly. Literals are readable
        // SLACK bytes past those they use, the escapes are the run's, offsets are at most the
        // position, so sources are inside dst, and entries read 64 bytes of the book at their
        // offset.
        macro_rules! delta_ref {
            ($check:literal) => {{
                // The references use the offset from before this operation, clamped to the
                // position.
                let mut dr = last;
                if FLAT {
                    // Raised to 32 first. The position is at least 32, so the references don't
                    // repeat.
                    dr = dr.max(MAX_LEN);
                }
                if $check {
                    dr = opaque(dr.min(d));
                }
                let rs = d - dr;
                // SAFETY: rs is at most d, and the operation's 32 bytes at d are inside dst.
                if !FLAT && dr < MAX_LEN {
                    cold();
                    unsafe { pattern(dr, dst, rs) }
                } else {
                    unsafe { load32(dst.add(rs)) }
                }
            }};
        }
        // The operation the copy loop stopped before, which runs in the Go loop.
        let mut stop = m;
        macro_rules! copy_loop {
            ($check:literal) => {
                for j in 0..m {
                    if $check && d as isize > lim {
                        cold();
                        stop = j;
                        break;
                    }
                    // SAFETY (all): literals are readable SLACK bytes from the next one, and
                    // the operation's 128 bytes at d are inside dst.
                    let mut lv = unsafe { load64(litp) };
                    if DELTA {
                        // The 32-byte references leave the upper half 0, so only the first 32
                        // literals add.
                        lv = _mm512_add_epi8(lv, _mm512_zextsi256_si512(delta_ref!($check)));
                    }
                    unsafe { store64(dst.add(d), lv) };
                    let llv = x.llw[j] as usize;
                    let mut o = x.offx[j] as usize;
                    if llv > 64 {
                        cold();
                        // The literals and 64 bytes after them must stay before end, or the
                        // operation runs in the Go loop.
                        if (d + llv - 64) as isize > lim {
                            stop = j;
                            break;
                        }
                        unsafe { steps::<64>(dst.add(d + 64), litp.add(64), llv - 64) };
                    }
                    d += llv;
                    // SAFETY: the operation's literals are inside lits.
                    litp = unsafe { litp.add(llv) };
                    if DELTA {
                        last = o;
                    }
                    if FLAT {
                        // Entries have code 0 here, so they aren't raised. Encoders only take
                        // it with an escaped match (code 33) at offset 32, which keeps o:
                        // escaped matches only raise it to 32.
                        let t = x.tokx[j] as usize >> 2;
                        if o < t {
                            cold();
                            o = if t == MAX_LEN + 1 { o.max(MAX_LEN) } else { t };
                        }
                    }
                    if $check && o > d {
                        // Matches copy from the offset clamped to the position.
                        cold();
                        o = d;
                    }
                    // Without the barrier, LLVM keeps o for the check of long matches instead of
                    // taking d - src, as Go does, which costs a register on the pattern path.
                    let src = opaque(d - o);
                    // The descriptor of an entry, 0 for other operations.
                    let e = x.entx[j] as usize;
                    // Opaque, or LLVM compares the word and zero-extends it twice.
                    let t = opaque(x.mlw[j] as usize);
                    // SAFETY: src is at most d, and copies of more than 64 bytes end exactly,
                    // before end, else the block is corrupt.
                    if o < t {
                        cold();
                        // Offsets below the length: up to 32 bytes from the pattern table,
                        // longer in 32-byte steps.
                        if !FLAT && t <= MAX_LEN {
                            unsafe { store32(dst.add(d), pattern(o, dst, src)) };
                        } else {
                            // Matches longer than 32 bytes need an offset of at least 32.
                            if !FLAT && o < MAX_LEN {
                                st[3] = 1;
                            }
                            if (d + t).wrapping_sub(128) as isize > lim {
                                st[3] = 1;
                                stop = j;
                                break;
                            }
                            unsafe { steps_exact::<32>(dst.add(d), dst.add(src), 0, t) };
                        }
                    } else {
                        // One 64-byte copy when the offset is at least the length: the source
                        // bytes it needs are all written. Entries copy from the phrase book:
                        // their descriptors are not 0, and their match lengths are. An entry
                        // past the count of the phrase book has descriptor 0, and copies
                        // nothing as a match of 0 bytes.
                        let sp = if e != 0 {
                            book.wrapping_add(e & 0xffffff)
                        } else {
                            dst.wrapping_add(src).cast_const()
                        };
                        unsafe { store64(dst.add(d), load64(sp)) };
                        if t > 64 {
                            cold();
                            if (d + t).wrapping_sub(128) as isize > lim {
                                st[3] = 1;
                                stop = j;
                                break;
                            }
                            unsafe { steps_exact::<64>(dst.add(d), dst.add(src), 64, t) };
                        }
                    }
                    d += t + (e >> 24);
                }
            };
        }
        // Positions only grow, so when neither the offsets of the batch nor the one in effect
        // before it are beyond the position at its start, no operation of the batch clamps;
        // nor can one of the batch start past lim when operations without escapes output at
        // most 32 literals and 64 bytes, and each escape adds at most 256. Then the batch runs
        // without the checks. Literal lengths above 33 have no such bound.
        if _mm512_reduce_max_epu32(omax) as usize <= d
            && big == 0
            && (d + (m << 7) + (s_esc << 8)) as isize <= lim
        {
            copy_loop!(false);
        } else {
            copy_loop!(true);
        }
        if stop < m {
            // Operations from stop on run in the Go loop.
            // SAFETY: stop < m tokens of the run.
            tok = unsafe { tok.add(stop) };
            if !DELTA && stop > 0 {
                // The offset after the operations run: that of the last one, or the one before
                // the batch.
                last = x.offx[stop - 1] as usize;
            }
            break;
        }
        // SAFETY: the batch's m tokens are the run's.
        tok = unsafe { tok.add(m) };
        if tok >= end {
            if !DELTA {
                last = _mm_cvtsi128_si32(_mm512_castsi512_si128(carry)) as u32 as usize;
            }
            break;
        }
    }
    st[0] = d;
    st[1] = litp as usize - lits as usize;
    st[2] = last;
    tok as usize - tok0 as usize
}

/// Writes the [`EntRawFn`](super::exec::EntRawFn) loops of the AVX-512 tier.
macro_rules! ent_fns {
    ($($(#[$doc:meta])* $name:ident = <$delta:literal, $flat:literal>;)*) => {$(
        $(#[$doc])*
        ///
        /// # Safety
        /// As for [`EntRawFn`](super::exec::EntRawFn).
        #[target_feature(
            enable = "avx2,bmi2,avx512f,avx512bw,avx512vl,avx512vbmi,avx512vbmi2,popcnt"
        )]
        #[allow(clippy::too_many_arguments)]
        pub(super) unsafe fn $name(
            dst: *mut u8,
            lits: *const u8,
            tok: *const u8,
            ll: *const u8,
            offc: *const u8,
            raw: *const u8,
            nraw: usize,
            esc: *const u8,
            n: usize,
            pos: usize,
            st: &mut [usize; 4],
            book: *const u8,
            dir: *const u32,
            mask: usize,
            end: usize,
        ) -> usize {
            // SAFETY: the caller's.
            unsafe {
                exec_ent::<$delta, $flat>(
                    dst, lits, tok, ll, offc, raw, nraw, esc, n, pos, st, book, dir, mask, end,
                )
            }
        }
    )*};
}

ent_fns! {
    /// Runs up to n operations of a chunk with entries, from bit pos of raw, and returns how
    /// many it ran (Go `simdExecEntAVX512`).
    exec_ent_avx512 = <false, false>;
    /// [`exec_ent_avx512`] for chunks with delta literals (Go `simdExecEntDeltaAVX512`).
    exec_ent_delta_avx512 = <true, false>;
    /// [`exec_ent_avx512`] for chunks with the no-overlap flag (Go `simdExecEntFlatAVX512`).
    exec_ent_flat_avx512 = <false, true>;
    /// [`exec_ent_flat_avx512`] for chunks with delta literals (Go
    /// `simdExecEntFlatDeltaAVX512`).
    exec_ent_flat_delta_avx512 = <true, true>;
}

/// Runs f on the bytes of b, which is not empty, in steps of 64 with the lanes past its end 0,
/// and their lanes (Go `simdStats512Load`, `simdStats512Next`). Returns whether no step
/// returned a bad lane.
#[inline]
#[target_feature(enable = "avx2,bmi2,avx512f,avx512bw,avx512vl,avx512vbmi,avx512vbmi2,popcnt")]
fn each64(b: &[u8], mut f: impl FnMut(__m512i, u64) -> u64) -> bool {
    let (mut p, mut rem, mut bad) = (b.as_ptr(), b.len() as isize, 0);
    loop {
        let k = _bzhi_u64(u64::MAX, (rem as usize).min(64) as u32);
        // SAFETY: rem > 0 bytes of b follow p, and k selects at most rem of them.
        bad |= f(unsafe { _mm512_maskz_loadu_epi8(k, p.cast()) }, k);
        p = p.wrapping_add(64);
        rem -= 64;
        if rem <= 0 {
            return bad == 0;
        }
    }
}

/// Returns the sum of the quadwords of v.
#[inline]
#[target_feature(enable = "avx2,bmi2,avx512f,avx512bw,avx512vl,avx512vbmi,avx512vbmi2,popcnt")]
fn sum(v: __m512i) -> usize {
    _mm512_reduce_add_epi64(v) as usize
}

/// Returns the token statistics of b, which is not empty (Go `simdTokStatsAVX512`): the
/// summed match length codes, twice the operations with literals, the repeats, four times the
/// escaped matches, and whether every token is at most 135.
///
/// # Safety
/// The CPU has [`AVX512`](crate::cpu::AVX512).
#[target_feature(enable = "avx2,bmi2,avx512f,avx512bw,avx512vl,avx512vbmi,avx512vbmi2,popcnt")]
pub(super) unsafe fn tok_stats_avx512(b: &[u8]) -> (usize, usize, usize, usize, bool) {
    let zero = _mm512_setzero_si512();
    let (mut out, mut lit, mut rep, mut esc) = (zero, zero, zero, zero);
    let (m3f, m4, m2, m1) = (
        _mm512_set1_epi8(0x3f),
        _mm512_set1_epi8(4),
        _mm512_set1_epi8(2),
        _mm512_set1_epi8(1),
    );
    let max = _mm512_set1_epi8(135u8 as i8);
    let ok = each64(b, |t, _| {
        let x = _mm512_and_si512(_mm512_srli_epi16::<2>(t), m3f);
        out = _mm512_add_epi64(_mm512_sad_epu8(x, zero), out);
        lit = _mm512_add_epi64(_mm512_sad_epu8(_mm512_and_si512(t, m2), zero), lit);
        rep = _mm512_add_epi64(_mm512_sad_epu8(_mm512_and_si512(t, m1), zero), rep);
        // Match length code 33 has bits 7 and 2.
        let x = _mm512_and_si512(_mm512_and_si512(_mm512_srli_epi16::<5>(t), t), m4);
        esc = _mm512_add_epi64(_mm512_sad_epu8(x, zero), esc);
        _mm512_cmpgt_epu8_mask(t, max)
    });
    (sum(out), sum(lit), sum(rep), sum(esc), ok)
}

/// Returns the sum of b, which is not empty, and how many bytes are 33, and whether every
/// byte is 1 to 33 (Go `simdLLStatsAVX512`).
///
/// # Safety
/// The CPU has [`AVX512`](crate::cpu::AVX512).
#[target_feature(enable = "avx2,bmi2,avx512f,avx512bw,avx512vl,avx512vbmi,avx512vbmi2,popcnt")]
pub(super) unsafe fn ll_stats_avx512(b: &[u8]) -> (usize, usize, bool) {
    let zero = _mm512_setzero_si512();
    let (mut acc, mut cnt) = (zero, 0);
    let c33 = _mm512_set1_epi8(MAX_LEN as i8 + 1);
    let ok = each64(b, |t, kv| {
        cnt += _mm512_cmpeq_epi8_mask(t, c33).count_ones() as usize;
        acc = _mm512_add_epi64(_mm512_sad_epu8(t, zero), acc);
        _mm512_mask_cmpgt_epu8_mask(kv, t, c33) | _mm512_mask_testn_epi8_mask(kv, t, t)
    });
    (sum(acc), cnt, ok)
}

/// Returns the sum of b>>3 over b, which is not empty, how often it is 0, and whether every
/// byte is 1 to 175 (Go `simdOffStatsAVX512`).
///
/// # Safety
/// The CPU has [`AVX512`](crate::cpu::AVX512).
#[target_feature(enable = "avx2,bmi2,avx512f,avx512bw,avx512vl,avx512vbmi,avx512vbmi2,popcnt")]
pub(super) unsafe fn off_stats_avx512(b: &[u8]) -> (usize, usize, bool) {
    let zero = _mm512_setzero_si512();
    let (mut acc, mut cnt) = (zero, 0);
    let (c175, m1f) = (_mm512_set1_epi8(175u8 as i8), _mm512_set1_epi8(0x1f));
    let ok = each64(b, |t, kv| {
        let x = _mm512_and_si512(_mm512_srli_epi16::<3>(t), m1f);
        cnt += _mm512_mask_testn_epi8_mask(kv, x, x).count_ones() as usize;
        acc = _mm512_add_epi64(_mm512_sad_epu8(x, zero), acc);
        _mm512_mask_cmpgt_epu8_mask(kv, t, c175) | _mm512_mask_testn_epi8_mask(kv, t, t)
    });
    (sum(acc), cnt, ok)
}

/// Returns the statistics of b, tokens of a block of type 4, which is not empty (Go
/// `simdEntStatsAVX512`): the sum of the match length codes, twice the tokens with the literal
/// bit, the repeats, how many have code 33 and entry codes (tokens from 136 on), and the sum of
/// the entry codes. ok is false for tokens above 199, and for entry tokens with bit 0 set.
///
/// # Safety
/// The CPU has [`AVX512`](crate::cpu::AVX512).
#[target_feature(enable = "avx2,bmi2,avx512f,avx512bw,avx512vl,avx512vbmi,avx512vbmi2,popcnt")]
pub(super) unsafe fn ent_stats_avx512(
    b: &[u8],
) -> (usize, usize, usize, usize, usize, usize, bool) {
    let zero = _mm512_setzero_si512();
    let (mut codes, mut lit, mut rep, mut entc) = (zero, zero, zero, zero);
    let (mut esc, mut ent) = (0, 0);
    let (m3f, m2, m1) = (
        _mm512_set1_epi8(0x3f),
        _mm512_set1_epi8(2),
        _mm512_set1_epi8(1),
    );
    let (c33, c136, c199) = (
        _mm512_set1_epi8(33),
        _mm512_set1_epi8(136u8 as i8),
        _mm512_set1_epi8(199u8 as i8),
    );
    let ok = each64(b, |t, _| {
        let ke = _mm512_cmpge_epu8_mask(t, c136);
        ent += ke.count_ones() as usize;
        let x = _mm512_and_si512(_mm512_srli_epi16::<2>(t), m3f);
        esc += _mm512_cmpeq_epi8_mask(x, c33).count_ones() as usize;
        entc = _mm512_add_epi64(_mm512_sad_epu8(_mm512_maskz_mov_epi8(ke, x), zero), entc);
        codes = _mm512_add_epi64(_mm512_sad_epu8(x, zero), codes);
        lit = _mm512_add_epi64(_mm512_sad_epu8(_mm512_and_si512(t, m2), zero), lit);
        rep = _mm512_add_epi64(_mm512_sad_epu8(_mm512_and_si512(t, m1), zero), rep);
        _mm512_cmpgt_epu8_mask(t, c199) | _mm512_mask_test_epi8_mask(ke, t, m1)
    });
    (sum(codes), sum(lit), sum(rep), esc, ent, sum(entc), ok)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::block::simd::decode::Chunk;
    use crate::block::simd::exec::{
        Book, ESC_NONE, ExecFlatRawFn, UNLIMITED, exec_flat_go, exec_go,
    };
    use crate::block::simd::{OFF_TAB, PAD, SLACK};
    use crate::guard::Buffer;

    /// The AVX-512 loops read the streams exactly: up to the last token, literal length,
    /// offset symbol and escape the operations use, and raw bytes up to nraw, the offset bits
    /// rounded up to whole bytes. Each stream ends at an inaccessible page; the Go loops run
    /// the same operations on padded copies. Flat runs start at a random operation, from its
    /// stream positions, as after `Chunk::head`.
    #[test]
    fn exec_exact_streams() {
        if !crate::cpu::has(crate::cpu::AVX512) {
            return;
        }
        let mut s = 0x9e3779b97f4a7c15u64;
        let mut rng = |n: usize| {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            (s % n as u64) as usize
        };
        let mut guards: [Buffer; 5] = core::array::from_fn(|_| Buffer::new(1 << 16).unwrap());
        let mut lits = vec![0u8; 300 * (MAX_LEN + 256) + 1000 + PAD];
        for i in 0..2000 {
            let (delta, flat) = (i & 1 != 0, i & 2 != 0);
            // Wide chunks: mostly new offsets with 20 raw bits.
            let wide = i % 3 == 1;
            // Chunks without escapes run loops without escape checks.
            let no_esc = i % 7 == 3;
            let d0 = MAX_LEN + rng(5000);
            let (l0, mut last) = (rng(1000), 1 + rng(1 << 24));
            let mut v: [Vec<u8>; 5] = Default::default();
            let (mut acc, mut nacc, mut bits, mut d) = (0u64, 0, 0, d0);
            let ops = 1 + rng(300);
            let k0 = if flat { rng(ops) } else { 0 };
            let mut cur = [0; 4];
            for j in 0..ops {
                if j == k0 {
                    cur = [v[1].len(), v[2].len(), v[3].len(), bits];
                }
                let mut t = rng(4) as u8;
                if wide && rng(16) > 0 {
                    t &= !1;
                }
                if t & 2 != 0 {
                    let mut n = 1 + rng(MAX_LEN + 1);
                    if no_esc {
                        n = n.min(MAX_LEN);
                    }
                    v[1].push(n as u8);
                    d += n;
                    if n > MAX_LEN {
                        let e = rng(256);
                        v[3].push(e as u8);
                        d += e;
                    }
                }
                if t & 1 == 0 {
                    let sym = if wide { 168 + rng(8) } else { 1 + rng(175) };
                    v[2].push(sym as u8);
                    let nb = (OFF_TAB[sym] >> 24) as usize;
                    let r = (rng(1 << 20) as u64) & ((1 << nb) - 1);
                    last = (OFF_TAB[sym] & 0xffffff) as usize + r as usize;
                    acc |= r << nacc;
                    (nacc, bits) = (nacc + nb, bits + nb);
                    while nacc >= 8 {
                        v[4].push(acc as u8);
                        (acc, nacc) = (acc >> 8, nacc - 8);
                    }
                }
                let mut ml = rng(MAX_LEN + 2);
                if no_esc {
                    ml = ml.min(MAX_LEN);
                }
                let r = if flat { last.max(MAX_LEN) } else { last }.min(d);
                if ml > MAX_LEN && r < MAX_LEN {
                    ml = MAX_LEN;
                } else if ml > MAX_LEN {
                    let e = rng(256);
                    v[3].push(e as u8);
                    d += e;
                }
                d += ml;
                v[0].push(t | (ml << 2) as u8);
            }
            if nacc > 0 {
                v[4].push(acc as u8);
            }
            for b in &mut lits {
                *b = rng(256) as u8;
            }
            let mut want = vec![0u8; d + SLACK];
            for b in &mut want[..d0] {
                *b = rng(256) as u8;
            }
            let got = want.clone();
            let n = v[0].len();
            let st0 = [d0, l0, rng(1 << 24) + 1, 0];
            let pad: Vec<Vec<u8>> = v.iter().map(|s| [&s[..], &[0; PAD]].concat()).collect();
            let c = Chunk {
                tok: &pad[0],
                ll: &pad[1],
                offc: &pad[2],
                esc: &pad[3],
                raw: &pad[4],
                n_tok: n,
                n_ll: v[1].len(),
                n_off: v[2].len(),
                n_esc: v[3].len(),
                bits,
                delta,
                flat,
            };
            let mut sw = st0;
            if flat {
                exec_flat_go(&mut want, &lits, &c, 0, n, [0; 4], &mut sw);
            } else {
                exec_go(&mut want, &lits, &c, n, &mut sw);
            }
            let p: Vec<*const u8> = (0..5)
                .map(|k| {
                    let g = guards[k].slice(v[k].len(), true);
                    g.copy_from_slice(&v[k]);
                    g.as_ptr()
                })
                .collect();
            let mut fs = vec![
                ("branch", kernel::<ESC_BRANCH>(delta, flat)),
                ("wide", kernel::<ESC_WIDE>(delta, flat)),
                ("entry", ent_kernel(delta, flat)),
            ];
            if v[3].is_empty() {
                fs.push(("none", kernel::<ESC_NONE>(delta, flat)));
            }
            for (name, f) in fs {
                let (mut got, mut sg) = (got.clone(), st0);
                if k0 > 0 {
                    exec_flat_go(&mut got, &lits, &c, 0, k0, [0; 4], &mut sg);
                }
                // SAFETY: the CPU has AVX512; the streams hold exactly the values of the n
                // operations, k0 and cur are stream positions inside them, raw holds their
                // bits, got and lits have SLACK bytes past them.
                unsafe {
                    f(
                        got.as_mut_ptr(),
                        lits.as_ptr(),
                        p[0].add(k0),
                        p[1].add(cur[0]),
                        p[2].add(cur[1]),
                        p[4],
                        v[4].len(),
                        p[3].add(cur[2]),
                        n - k0,
                        cur[3],
                        &mut sg,
                    )
                };
                assert!(
                    sw == sg && want[..sw[0]] == got[..sw[0]],
                    "case {i} {name} (delta {delta}, flat {flat}, operations {k0} to {n}): state {sg:?}, want {sw:?}"
                );
            }
        }
    }

    /// The loop of delta and flat with escape handling E, as an [`ExecFlatRawFn`].
    fn kernel<const E: u8>(delta: bool, flat: bool) -> ExecFlatRawFn {
        match (delta, flat) {
            // SAFETY (both): as for the caller's call; pos is 0.
            (false, false) => |a, b, c, d, e, f, g, h, i, _, k| unsafe {
                exec_avx512::<E>(a, b, c, d, e, f, g, h, i, k)
            },
            (true, false) => |a, b, c, d, e, f, g, h, i, _, k| unsafe {
                exec_delta_avx512::<E>(a, b, c, d, e, f, g, h, i, k)
            },
            (false, true) => exec_flat_avx512::<E>,
            (true, true) => exec_flat_delta_avx512::<E>,
        }
    }

    /// The entry loop of delta and flat, as an [`ExecFlatRawFn`]: with the empty phrase book of
    /// blocks of type 2, and no end, it runs every operation.
    fn ent_kernel(delta: bool, flat: bool) -> ExecFlatRawFn {
        macro_rules! ent {
            ($f:ident) => {
                // SAFETY: as for the caller's call; the book is the empty one, and the
                // operations end SLACK bytes before dst.
                |a, b, c, d, e, f, g, h, i, j, k| unsafe {
                    let bk = Book::EMPTY;
                    let (p, q) = (bk.buf.as_ptr(), bk.dir.as_ptr());
                    $f(a, b, c, d, e, f, g, h, i, j, k, p, q, 0, UNLIMITED);
                }
            };
        }
        match (delta, flat) {
            (false, false) => ent!(exec_ent_avx512),
            (true, false) => ent!(exec_ent_delta_avx512),
            (false, true) => ent!(exec_ent_flat_avx512),
            (true, true) => ent!(exec_ent_flat_delta_avx512),
        }
    }
}
