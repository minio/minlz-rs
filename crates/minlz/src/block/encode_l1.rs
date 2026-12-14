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

//! L1 / Fastest encoder.
//!
//! Ports `encode_l1.go:encodeBlockGo` (for inputs > 64 KiB) and
//! `encode_l1.go:encodeBlockGo64K` (for inputs ≤ 64 KiB), and the encoders of blocks after the
//! content of a dictionary: those two from the content, and `encodeBlockDictB`.

use super::emit::{emit_copy, emit_copy_lits2, emit_copy_lits3, emit_literal, emit_repeat};
use super::format::{
    INPUT_MARGIN, MAX_COPY2_LITS, MAX_COPY2_OFFSET, MAX_COPY3_LITS, MAX_COPY3_OFFSET,
    MIN_COPY2_OFFSET, MIN_NON_LITERAL_BLOCK_SIZE,
};
use super::hash::{hash5, hash6};
use super::load_store::{load32, load64};
use super::simd::match_at;
use super::table_pool::{self, U32_15};
use crate::dict::encode::{
    B_CLASSES, B_FASTEST, B_LONG, BClass, BLOCK_GO, BLOCK_GO_64K, Hasher, Setup, b_class_of, b_run,
    setup_for,
};
use crate::{Dict, Level};

/// Entry point: dispatches on `src.len()`.  Returns the number of bytes
/// written into `dst` or `0` if the block is incompressible.
pub(super) fn encode_block(dst: &mut [u8], src: &[u8]) -> usize {
    if src.len() < MIN_NON_LITERAL_BLOCK_SIZE {
        return 0;
    }
    if src.len() <= SMALL_TABLE_MAX_LEN {
        encode_block_64k::<SMALL_TABLE_SIZE>(dst, src)
    } else if src.len() <= 65536 {
        encode_block_64k::<{ 1 << 13 }>(dst, src)
    } else {
        encode_block_big(dst, src)
    }
}

/// Encodes the block after the content in buf with the Go encoders, whose tables it takes
/// whatever the size, Go's `(d *Dict) encodeBlockGo`.
pub(super) fn encode_dict(dst: &mut [u8], buf: &[u8], d: &Dict) -> usize {
    let (s0, r0) = (d.content_size(), d.repeat());
    let setup = setup_for(Level::Fastest, buf.len() - s0);
    if setup == Setup::B {
        return encode_dict_b(dst, buf, d);
    }
    if buf.len() <= 64 << 10 {
        return d.dict_run(BLOCK_GO_64K, setup, buf, s0, |w| {
            encode_block_64k_with(dst, buf, w.u16::<{ 1 << 13 }>(), s0, r0)
        });
    }
    d.dict_run(BLOCK_GO, setup, buf, s0, |w| {
        encode_block_big_with(dst, buf, w.u32(), s0, r0)
    })
}

/// L1 encoder for inputs > 64 KiB (port of `encodeBlockGo`).
fn encode_block_big(dst: &mut [u8], src: &[u8]) -> usize {
    let mut table = table_pool::get(&U32_15);
    let n = encode_block_big_with(dst, src, &mut table, 0, 1);
    table_pool::put(&U32_15, table);
    n
}

/// Encodes `src[s0..]` after the content of a dictionary, `src[..s0]`, starting with repeat offset
/// r0. table holds positions of the content, or is zeroed for s0 = 0.
// Not inlined into the callers that own pooled tables or a dictionary's, whose drops the panic
// paths need (see encode_l2).
#[inline(never)]
fn encode_block_big_with(
    dst: &mut [u8],
    src: &[u8],
    table: &mut [u32; 1 << 15],
    s0: usize,
    r0: usize,
) -> usize {
    const TABLE_BITS: u32 = 15;
    const SKIP_LOG: u32 = 6;

    let s_limit = src.len() - INPUT_MARGIN;
    let n = src.len() - s0;
    let dst_limit = n - (n >> 5) - 6;
    let mut next_emit: usize = s0;
    let mut s: usize = s0.max(1);
    // SAFETY: s + 8 ≤ src.len(): the block after s0 has at least MIN_NON_LITERAL_BLOCK_SIZE = 16
    // bytes.
    let mut cv = unsafe { load64(src, s) };
    let mut repeat: usize = r0;
    let mut d: usize = 0;

    'outer: loop {
        // Inner search loop — find a 4-byte match.
        let candidate;
        loop {
            let next_s = s + ((s - next_emit) >> SKIP_LOG) + 4;
            if next_s > s_limit {
                break 'outer;
            }
            let hash0 = hash6(cv, TABLE_BITS) as usize;
            let hash1 = hash6(cv >> 8, TABLE_BITS) as usize;
            let c0 = table[hash0] as usize;
            let c1 = table[hash1] as usize;
            table[hash0] = s as u32;
            table[hash1] = (s + 1) as u32;
            let hash2 = hash6(cv >> 16, TABLE_BITS) as usize;

            // Repeat check at offset +1.
            let prev = s.wrapping_sub(repeat).wrapping_add(1);
            if prev <= s {
                // SAFETY: prev + 4 ≤ s + 5 ≤ src.len() (we're well below s_limit + INPUT_MARGIN).
                if ((cv >> 8) as u32) == unsafe { load32(src, prev) } {
                    let mut base = s + 1;
                    // Extend backwards.  base ≥ repeat at this point because
                    // base = s + 1 and we maintain `s ≥ repeat` after the
                    // first emit (repeat is updated to base - candidate ≤ base).
                    let mut i = base - repeat;
                    while base > next_emit && i > 0 && src[i - 1] == src[base - 1] {
                        i -= 1;
                        base -= 1;
                    }
                    if d + (base - next_emit) > dst_limit {
                        return 0;
                    }
                    d += emit_literal(&mut dst[d..], &src[next_emit..base]);
                    let mut cand = s - repeat + 4 + 1;
                    s += 4 + 1;
                    while s <= s_limit {
                        // SAFETY: s + 8 ≤ src.len(), cand + 8 ≤ src.len() (cand < s).
                        let diff = unsafe { load64(src, s) ^ load64(src, cand) };
                        if diff != 0 {
                            s += (diff.trailing_zeros() as usize) >> 3;
                            break;
                        }
                        s += 8;
                        cand += 8;
                    }
                    d += emit_repeat(&mut dst[d..], s - base);
                    next_emit = s;
                    if s >= s_limit {
                        break 'outer;
                    }
                    // SAFETY: s ≤ s_limit ⇒ s + 8 ≤ src.len().
                    cv = unsafe { load64(src, s) };
                    continue;
                }
            }

            // SAFETY for the three load32s below: c{0,1,2} are previously
            // recorded `s` values (≤ current s) or 0; in either case
            // c + 4 ≤ s + 4 ≤ s_limit + 4 ≤ src.len().  c2 may equal `s`
            // or `s+1` after hash-collision with hash0/hash1 — that's a
            // legitimate self-referential RLE-style match, handled by the
            // decoder's forward-copy path.
            //
            // c1 is matched at s+1 and c2 at s+2, so each offset is bounded
            // at its own position.  An offset over MAX_COPY3_OFFSET would wrap
            // `encode_copy3`'s offset field (see `l1_max_copy3_offset_boundary`).
            if c0 + MAX_COPY3_OFFSET >= s && (cv as u32) == unsafe { load32(src, c0) } {
                candidate = c0;
                break;
            }
            let c2 = table[hash2] as usize;
            if c1 + MAX_COPY3_OFFSET > s && ((cv >> 8) as u32) == unsafe { load32(src, c1) } {
                table[hash2] = (s + 2) as u32;
                candidate = c1;
                s += 1;
                break;
            }
            table[hash2] = (s + 2) as u32;
            if c2 + MAX_COPY3_OFFSET >= s + 2 && ((cv >> 16) as u32) == unsafe { load32(src, c2) } {
                candidate = c2;
                s += 2;
                break;
            }
            // SAFETY: next_s ≤ s_limit ⇒ next_s + 8 ≤ src.len().
            cv = unsafe { load64(src, next_s) };
            s = next_s;
        }

        // Found a 4-byte match.  Extend backwards.
        let mut candidate_pos = candidate;
        while candidate_pos > 0 && s > next_emit && src[candidate_pos - 1] == src[s - 1] {
            candidate_pos -= 1;
            s -= 1;
        }
        let base = s;
        repeat = base - candidate_pos;

        // Extend forwards.
        let mut cand = candidate_pos + 4;
        s += 4;
        while s + 8 <= src.len() {
            // SAFETY: s + 8 ≤ src.len(); cand + 8 ≤ src.len() because cand < s.
            let diff = unsafe { load64(src, s) ^ load64(src, cand) };
            if diff != 0 {
                s += (diff.trailing_zeros() as usize) >> 3;
                break;
            }
            s += 8;
            cand += 8;
        }
        let length = s - base;

        if next_emit != base {
            let lit_count = base - next_emit;
            if lit_count > MAX_COPY3_LITS || repeat < MIN_COPY2_OFFSET {
                if d + (base - next_emit) > dst_limit {
                    return 0;
                }
                d += emit_literal(&mut dst[d..], &src[next_emit..base]);
                d += emit_copy(&mut dst[d..], repeat, length);
            } else if repeat <= MAX_COPY2_OFFSET {
                d += emit_copy_lits2(&mut dst[d..], &src[next_emit..base], repeat, length);
            } else {
                d += emit_copy_lits3(&mut dst[d..], &src[next_emit..base], repeat, length);
            }
        } else {
            d += emit_copy(&mut dst[d..], repeat, length);
        }

        // Inner immediate-match loop.
        loop {
            next_emit = s;
            if s >= s_limit {
                break 'outer;
            }
            // SAFETY: s ≥ 5 (post-main-emit), s + 6 ≤ s_limit + 6 ≤ src.len().
            let x = unsafe { load64(src, s - 2) };
            if d > dst_limit {
                return 0;
            }
            let m2_hash = hash6(x, TABLE_BITS) as usize;
            let x_top = x >> 16;
            let curr_hash = hash6(x_top, TABLE_BITS) as usize;
            let cand = table[curr_hash] as usize;
            table[m2_hash] = (s - 2) as u32;
            table[curr_hash] = s as u32;
            // SAFETY: cand was a previously recorded `s` value (< current s)
            // or 0; cand + 4 ≤ src.len().
            if s.saturating_sub(cand) > MAX_COPY3_OFFSET
                || (x_top as u32) != unsafe { load32(src, cand) }
            {
                // SAFETY: s < s_limit ⇒ s + 1 + 8 ≤ src.len().
                cv = unsafe { load64(src, s + 1) };
                s += 1;
                break;
            }
            repeat = s - cand;
            let base2 = s;
            let mut c2 = cand + 4;
            s += 4;
            while s + 8 <= src.len() {
                // SAFETY: s + 8 ≤ src.len(); c2 + 8 ≤ src.len() (c2 < s).
                let diff = unsafe { load64(src, s) ^ load64(src, c2) };
                if diff != 0 {
                    s += (diff.trailing_zeros() as usize) >> 3;
                    break;
                }
                s += 8;
                c2 += 8;
            }
            d += emit_copy(&mut dst[d..], repeat, s - base2);
        }
    }

    // emitRemainder
    if next_emit < src.len() {
        if d + src.len() - next_emit > dst_limit {
            return 0;
        }
        d += emit_literal(&mut dst[d..], &src[next_emit..]);
    }
    d
}

/// Inputs up to this length use a [`SMALL_TABLE_SIZE`]-entry hash table.
const SMALL_TABLE_MAX_LEN: usize = 2 << 10;
/// Hash table entries for inputs up to [`SMALL_TABLE_MAX_LEN`] (2 KiB of
/// `u16`s).  Zeroing the full 16 KiB table would dominate the encode time
/// for such inputs, and most of it would stay empty.
const SMALL_TABLE_SIZE: usize = 1 << 10;

/// L1 encoder for inputs ≤ 64 KiB (port of `encodeBlockGo64K`), with a
/// `TABLE_SIZE`-entry hash table.
///
/// Go's `encodeBlockGo64K` always uses 8192 entries; small inputs use
/// [`SMALL_TABLE_SIZE`] instead (Go's amd64 assembly encoders also size the
/// table to the input).  Each size is a separate instantiation, so the hash
/// shift is a constant and table indexing needs no bounds checks.
fn encode_block_64k<const TABLE_SIZE: usize>(dst: &mut [u8], src: &[u8]) -> usize {
    encode_block_64k_with(dst, src, &mut [0; TABLE_SIZE], 0, 1)
}

/// [`encode_block_big_with`] for src of at most 64 KiB.
#[inline(never)]
fn encode_block_64k_with<const TABLE_SIZE: usize>(
    dst: &mut [u8],
    src: &[u8],
    table: &mut [u16; TABLE_SIZE],
    s0: usize,
    r0: usize,
) -> usize {
    const { assert!(TABLE_SIZE.is_power_of_two()) };
    const SKIP_LOG: u32 = 5;

    let table_bits = TABLE_SIZE.trailing_zeros();
    let s_limit = src.len() - INPUT_MARGIN;
    let n = src.len() - s0;
    let dst_limit = n - (n >> 5) - 6;
    let mut next_emit: usize = s0;
    let mut s: usize = s0.max(1);
    // SAFETY: the block after s0 has at least MIN_NON_LITERAL_BLOCK_SIZE = 16 bytes ⇒ s + 8 ≤
    // src.len().
    let mut cv = unsafe { load64(src, s) };
    let mut repeat: usize = r0;
    let mut d: usize = 0;

    'outer: loop {
        let candidate;
        loop {
            let next_s = s + ((s - next_emit) >> SKIP_LOG) + 4;
            if next_s > s_limit {
                break 'outer;
            }
            let hash0 = hash5(cv, table_bits) as usize;
            let hash1 = hash5(cv >> 8, table_bits) as usize;
            let c0 = table[hash0] as usize;
            let c1 = table[hash1] as usize;
            table[hash0] = s as u16;
            table[hash1] = (s + 1) as u16;
            let hash2 = hash5(cv >> 16, table_bits) as usize;

            // Repeat check at offset +1.
            let prev = s.wrapping_sub(repeat).wrapping_add(1);
            if prev <= s {
                // SAFETY: prev + 4 ≤ s + 5 ≤ src.len().
                if ((cv >> 8) as u32) == unsafe { load32(src, prev) } {
                    let mut base = s + 1;
                    let mut i = base - repeat;
                    while base > next_emit && i > 0 && src[i - 1] == src[base - 1] {
                        i -= 1;
                        base -= 1;
                    }
                    if d + (base - next_emit) > dst_limit {
                        return 0;
                    }
                    d += emit_literal(&mut dst[d..], &src[next_emit..base]);
                    let mut cand = s - repeat + 4 + 1;
                    s += 4 + 1;
                    while s <= s_limit {
                        let diff = unsafe { load64(src, s) ^ load64(src, cand) };
                        if diff != 0 {
                            s += (diff.trailing_zeros() as usize) >> 3;
                            break;
                        }
                        s += 8;
                        cand += 8;
                    }
                    d += emit_repeat(&mut dst[d..], s - base);
                    next_emit = s;
                    if s >= s_limit {
                        break 'outer;
                    }
                    cv = unsafe { load64(src, s) };
                    continue;
                }
            }

            if (cv as u32) == unsafe { load32(src, c0) } {
                candidate = c0;
                break;
            }
            let c2 = table[hash2] as usize;
            if ((cv >> 8) as u32) == unsafe { load32(src, c1) } {
                table[hash2] = (s + 2) as u16;
                s += 1;
                candidate = c1;
                break;
            }
            table[hash2] = (s + 2) as u16;
            if ((cv >> 16) as u32) == unsafe { load32(src, c2) } {
                s += 2;
                candidate = c2;
                break;
            }
            cv = unsafe { load64(src, next_s) };
            s = next_s;
        }

        let mut candidate_pos = candidate;
        while candidate_pos > 0 && s > next_emit && src[candidate_pos - 1] == src[s - 1] {
            candidate_pos -= 1;
            s -= 1;
        }
        let base = s;
        repeat = base - candidate_pos;
        let mut cand = candidate_pos + 4;
        s += 4;
        while s + 8 <= src.len() {
            let diff = unsafe { load64(src, s) ^ load64(src, cand) };
            if diff != 0 {
                s += (diff.trailing_zeros() as usize) >> 3;
                break;
            }
            s += 8;
            cand += 8;
        }
        let length = s - base;

        if next_emit != base {
            let lit_count = base - next_emit;
            if lit_count > MAX_COPY2_LITS || repeat < MIN_COPY2_OFFSET {
                if d + (base - next_emit) > dst_limit {
                    return 0;
                }
                d += emit_literal(&mut dst[d..], &src[next_emit..base]);
                d += emit_copy(&mut dst[d..], repeat, length);
            } else {
                d += emit_copy_lits2(&mut dst[d..], &src[next_emit..base], repeat, length);
            }
        } else {
            d += emit_copy(&mut dst[d..], repeat, length);
        }

        loop {
            next_emit = s;
            if s >= s_limit {
                break 'outer;
            }
            let x = unsafe { load64(src, s - 2) };
            if d > dst_limit {
                return 0;
            }
            let m2_hash = hash5(x, table_bits) as usize;
            let x_top = x >> 16;
            let curr_hash = hash5(x_top, table_bits) as usize;
            let cand = table[curr_hash] as usize;
            table[m2_hash] = (s - 2) as u16;
            table[curr_hash] = s as u16;
            if (x_top as u32) != unsafe { load32(src, cand) } {
                cv = unsafe { load64(src, s + 1) };
                s += 1;
                break;
            }
            repeat = s - cand;
            let base2 = s;
            let mut c2 = cand + 4;
            s += 4;
            while s + 8 <= src.len() {
                let diff = unsafe { load64(src, s) ^ load64(src, c2) };
                if diff != 0 {
                    s += (diff.trailing_zeros() as usize) >> 3;
                    break;
                }
                s += 8;
                c2 += 8;
            }
            d += emit_copy(&mut dst[d..], repeat, s - base2);
        }
    }

    if next_emit < src.len() {
        if d + src.len() - next_emit > dst_limit {
            return 0;
        }
        d += emit_literal(&mut dst[d..], &src[next_emit..]);
    }
    d
}

/// Encodes the block after the content in buf with setup B, Go's `(d *Dict) encodeBlockGoB`.
fn encode_dict_b(dst: &mut [u8], buf: &[u8], d: &Dict) -> usize {
    let s0 = d.content_size();
    let c = b_class_of(buf.len() - s0);
    let dt = d.b_content(B_LONG);
    b_run(B_FASTEST, c, |t| {
        encode_block_dict_b(dst, buf, t, dt, &B_CLASSES[B_FASTEST][c], s0, d.repeat())
    })
}

/// Encodes the block after the content in `src[..s0]` with setup B, starting with repeat offset
/// r0, as Go's `encodeBlockAsm1K` to `encodeBlockAsm64K` do with size class c. table holds the
/// positions of the block, and dt those of the content, which is probed where table has no
/// match: at s and s+1 in the search, and after a match. Go's `encodeBlockDictB`.
#[inline(never)]
fn encode_block_dict_b(
    dst: &mut [u8],
    src: &[u8],
    table: &mut [u32],
    dt: &[u32],
    c: &BClass,
    s0: usize,
    r0: usize,
) -> usize {
    // Of the input and the output.
    const MARGIN: usize = 17;
    // The largest literal header in blocks of up to 64 KiB.
    const LIT_MAX: usize = 3;
    let (th, ch) = (Hasher::new(c.hash, c.bits[0]), Hasher::of_b(dt, B_LONG));
    let (skip_log, inc) = (c.skip_log as u32, c.inc as usize);
    let s_limit = src.len() - MARGIN;
    let n = src.len() - s0;
    // Every path fails a check of a limit of 0 or less.
    let dst_limit = match (n - (n >> 5)).checked_sub(MARGIN) {
        Some(l) if l > 0 => l,
        _ => return 0,
    };
    let (mut next_emit, mut s, mut repeat) = (s0, s0.max(1), r0);
    let mut d = 0;
    // The loads are at most at s + 1 + 8 < s_limit + MARGIN, of positions before s, or of
    // positions of the content with 8 bytes in it.
    'outer: loop {
        let mut candidate;
        loop {
            let next_s = s + ((s - next_emit) >> skip_log) + inc;
            if next_s >= s_limit {
                break 'outer;
            }
            // SAFETY: s + 8 < s_limit + MARGIN = src.len().
            let mut cv = unsafe { load64(src, s) };
            let (h0, h1) = (th.hash(cv), th.hash(cv >> 8));
            candidate = table[h0] as usize;
            let candidate2 = table[h1] as usize;
            (table[h0], table[h1]) = (s as u32, (s + 1) as u32);
            let h2 = th.hash(cv >> 16);
            // SAFETY: repeat is at most s.
            if (cv >> 8) as u32 == unsafe { load32(src, s - repeat + 1) } {
                let mut base = s + 1;
                let mut i = base - repeat;
                while i > 0 && base > next_emit && src[i - 1] == src[base - 1] {
                    i -= 1;
                    base -= 1;
                }
                if d + base - next_emit + LIT_MAX >= dst_limit {
                    return 0;
                }
                d += emit_literal(&mut dst[d..], &src[next_emit..base]);
                s += 5;
                // SAFETY: repeat ≥ 1, and s < s_limit + 5.
                s += unsafe { match_at(src, s, s - repeat) };
                d += emit_repeat(&mut dst[d..], s - base);
                next_emit = s;
                continue;
            }
            // SAFETY: the tables hold 0 or positions before s.
            if cv as u32 == unsafe { load32(src, candidate) } {
                break;
            }
            candidate = table[h2] as usize;
            // SAFETY: as candidate.
            if (cv >> 8) as u32 == unsafe { load32(src, candidate2) } {
                table[h2] = (s + 2) as u32;
                candidate = candidate2;
                s += 1;
                break;
            }
            table[h2] = (s + 2) as u32;
            // SAFETY: as above.
            if (cv >> 16) as u32 == unsafe { load32(src, candidate) } {
                s += 2;
                break;
            }
            candidate = dt[ch.hash(cv)] as usize;
            // SAFETY: dt holds positions with 8 bytes of content.
            if cv as u32 == unsafe { load32(src, candidate) } {
                break;
            }
            // SAFETY: as cv.
            cv = unsafe { load64(src, s + 1) };
            candidate = dt[ch.hash(cv)] as usize;
            // SAFETY: as above.
            if cv as u32 == unsafe { load32(src, candidate) } {
                s += 1;
                break;
            }
            s = next_s;
        }

        while candidate > 0 && s > next_emit && src[candidate - 1] == src[s - 1] {
            candidate -= 1;
            s -= 1;
        }
        if d >= dst_limit {
            return 0;
        }
        let base = s;
        repeat = base - candidate;
        // SAFETY: candidate < s, and the 4 bytes at s match.
        s += 4 + unsafe { match_at(src, s + 4, candidate + 4) };
        let length = s - base;
        let lit_len = base - next_emit;
        if lit_len == 0 {
            d += emit_copy(&mut dst[d..], repeat, length);
        } else if lit_len <= MAX_COPY3_LITS && repeat >= MIN_COPY2_OFFSET {
            if repeat > MAX_COPY2_OFFSET {
                d += emit_copy_lits3(&mut dst[d..], &src[next_emit..base], repeat, length);
            } else {
                d += emit_copy_lits2(&mut dst[d..], &src[next_emit..base], repeat, length);
            }
        } else {
            if d + lit_len + LIT_MAX >= dst_limit {
                return 0;
            }
            d += emit_literal(&mut dst[d..], &src[next_emit..base]);
            d += emit_copy(&mut dst[d..], repeat, length);
        }
        next_emit = s;

        loop {
            if s >= s_limit {
                break 'outer;
            }
            if d >= dst_limit {
                return 0;
            }
            // SAFETY: 2 ≤ s < s_limit after a match.
            let (x, cv) = unsafe { (load64(src, s - 2), load64(src, s)) };
            let h1 = th.hash(cv);
            candidate = table[h1] as usize;
            table[th.hash(x)] = (s - 2) as u32;
            table[h1] = s as u32;
            let base = s;
            s += 1;
            // SAFETY: the tables hold 0 or positions before base.
            if cv as u32 != unsafe { load32(src, candidate) } {
                candidate = dt[ch.hash(cv)] as usize;
                // SAFETY: dt holds positions with 8 bytes of content.
                if cv as u32 != unsafe { load32(src, candidate) } {
                    break;
                }
            }
            repeat = base - candidate;
            // SAFETY: candidate < base.
            s = base + 4 + unsafe { match_at(src, base + 4, candidate + 4) };
            d += emit_copy(&mut dst[d..], repeat, s - base);
            next_emit = s;
        }
    }

    if next_emit < src.len() {
        if d + src.len() - next_emit + LIT_MAX >= dst_limit {
            return 0;
        }
        d += emit_literal(&mut dst[d..], &src[next_emit..]);
    }
    d
}

#[cfg(test)]
mod tests {
    use super::super::format::max_encoded_len;
    use super::super::{Level, decode, encode};
    use super::*;

    /// `n` bytes of compressible text: random words from a 256-word
    /// vocabulary of random letters.
    fn words(n: usize, seed: u64) -> Vec<u8> {
        let mut x = seed | 1;
        let mut next = move || {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            x
        };
        let vocab: Vec<Vec<u8>> = (0..256)
            .map(|_| {
                let len = 2 + next() % 7;
                let mut w: Vec<u8> = (0..len).map(|_| b'a' + (next() % 26) as u8).collect();
                w.push(b' ');
                w
            })
            .collect();
        let mut src = Vec::with_capacity(n + 16);
        while src.len() < n {
            src.extend_from_slice(&vocab[(next() % 256) as usize]);
        }
        src.truncate(n);
        src
    }

    fn encode_with(src: &[u8], f: impl FnOnce(&mut [u8], &[u8]) -> usize) -> Vec<u8> {
        let mut dst = vec![0; max_encoded_len(src.len()).unwrap()];
        let n = f(&mut dst, src);
        dst.truncate(n);
        dst
    }

    /// Inputs up to `SMALL_TABLE_MAX_LEN` use the small table and longer ones
    /// the full table; both round-trip.
    #[test]
    fn small_table_threshold() {
        for n in [SMALL_TABLE_MAX_LEN, SMALL_TABLE_MAX_LEN + 1] {
            let src = words(n, 1);
            let small = encode_with(&src, encode_block_64k::<SMALL_TABLE_SIZE>);
            let full = encode_with(&src, encode_block_64k::<{ 1 << 13 }>);
            assert_ne!(small, full, "n={n}: input does not tell the tables apart");
            let want = if n <= SMALL_TABLE_MAX_LEN {
                small
            } else {
                full
            };
            assert_eq!(encode_with(&src, encode_block), want, "n={n}");

            let mut enc = Vec::new();
            encode(&mut enc, &src, Level::Fastest).unwrap();
            let mut dec = Vec::new();
            decode(&mut dec, &enc).unwrap();
            assert_eq!(dec, src, "n={n}");
        }
    }
}
