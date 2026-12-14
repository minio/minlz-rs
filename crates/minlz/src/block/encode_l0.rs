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

//! L0 / SuperFast encoder.
//!
//! Ports `encode_l0.go:encodeFastBlockGo` (for inputs > 64 KiB) and
//! `encode_l0.go:encodeFastBlockGo64K` (for inputs ≤ 64 KiB), and the encoders of blocks after
//! the content of a dictionary: those two from the content, and `encodeFastBlockDictB`.

use super::emit::{emit_copy, emit_copy_lits2, emit_copy_lits3, emit_literal, emit_repeat};
use super::format::{
    INPUT_MARGIN, MAX_COPY2_LITS, MAX_COPY2_OFFSET, MAX_COPY3_LITS, MAX_COPY3_OFFSET,
    MIN_COPY2_OFFSET, MIN_NON_LITERAL_BLOCK_SIZE,
};
use super::hash::hash8;
use super::load_store::{load32, load64};
use super::simd::match_at;
use super::table_pool::{self, U32_13};
use crate::dict::encode::{
    B_CLASSES, B_LONG, B_SUPER_FAST, BClass, FAST_GO, FAST_GO_64K, Hasher, Setup, b_class_of,
    b_run, setup_for,
};
use crate::{Dict, Level};

/// Entry point: dispatches on `src.len()`.  Returns the number of bytes
/// written into `dst` or `0` if the block is incompressible.
pub(super) fn encode_block(dst: &mut [u8], src: &[u8]) -> usize {
    if src.len() < MIN_NON_LITERAL_BLOCK_SIZE {
        0
    } else if src.len() <= 65536 {
        encode_block_64k(dst, src)
    } else {
        encode_block_big(dst, src)
    }
}

/// Encodes the block after the content in buf with the Go encoders, Go's `(d *Dict) encodeFastGo`.
pub(super) fn encode_dict(dst: &mut [u8], buf: &[u8], d: &Dict) -> usize {
    let (s0, r0) = (d.content_size(), d.repeat());
    let setup = setup_for(Level::SuperFast, buf.len() - s0);
    if setup == Setup::B {
        return encode_dict_b(dst, buf, d);
    }
    if buf.len() <= 64 << 10 {
        return d.dict_run(FAST_GO_64K, setup, buf, s0, |w| {
            encode_block_64k_with(dst, buf, w.u16(), s0, r0)
        });
    }
    d.dict_run(FAST_GO, setup, buf, s0, |w| {
        encode_block_big_with(dst, buf, w.u32(), s0, r0)
    })
}

/// SuperFast encoder for inputs > 64 KiB (port of `encodeFastBlockGo`).
fn encode_block_big(dst: &mut [u8], src: &[u8]) -> usize {
    let mut table = table_pool::get(&U32_13);
    let n = encode_block_big_with(dst, src, &mut table, 0, 1);
    table_pool::put(&U32_13, table);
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
    table: &mut [u32; 1 << 13],
    s0: usize,
    r0: usize,
) -> usize {
    const TABLE_BITS: u32 = 13;
    const SKIP_LOG: u32 = 5;

    let s_limit = src.len() - INPUT_MARGIN;
    let n = src.len() - s0;
    let dst_limit = n - (n >> 3) - 6;
    let mut next_emit = s0;
    let mut s = s0.max(1);
    // SAFETY: the block after s0 has at least MIN_NON_LITERAL_BLOCK_SIZE bytes.
    let mut cv = unsafe { load64(src, s) };
    let mut repeat = r0;
    let mut d = 0;

    'outer: loop {
        let mut candidate;
        loop {
            let next_s = s + ((s - next_emit) >> SKIP_LOG) + 5;
            if next_s > s_limit {
                break 'outer;
            }
            let min_src_pos = s as isize - MAX_COPY3_OFFSET as isize;
            let hash0 = hash8(cv, TABLE_BITS) as usize;
            // SAFETY: s + 5 ≤ next_s ≤ s_limit.
            let cv1 = unsafe { load64(src, s + 1) };
            let hash1 = hash8(cv1, TABLE_BITS) as usize;
            candidate = table[hash0] as usize;
            let candidate2 = table[hash1] as usize;
            table[hash0] = s as u32;
            table[hash1] = (s + 1) as u32;
            // SAFETY: as cv1.
            let cv2 = unsafe { load64(src, s + 2) };
            let hash2 = hash8(cv2, TABLE_BITS) as usize;

            // SAFETY: as cv1; repeat is a past offset or that of the content, so at most s.
            if cv1 as u32 == unsafe { load32(src, s - repeat + 1) } {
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
                    // SAFETY: cand < s ≤ s_limit.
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
                // SAFETY: s < s_limit.
                cv = unsafe { load64(src, s) };
                continue;
            }

            // SAFETY for the loads below: the table holds 0 or positions ≤ s + 2 < s_limit.
            if candidate as isize >= min_src_pos && cv == unsafe { load64(src, candidate) } {
                break;
            }
            candidate = table[hash2] as usize;
            if candidate2 as isize > min_src_pos && cv1 == unsafe { load64(src, candidate2) } {
                table[hash2] = (s + 2) as u32;
                candidate = candidate2;
                s += 1;
                break;
            }
            table[hash2] = (s + 2) as u32;
            if candidate as isize >= min_src_pos + 2 && cv2 == unsafe { load64(src, candidate) } {
                s += 2;
                break;
            }
            // SAFETY: next_s ≤ s_limit.
            cv = unsafe { load64(src, next_s) };
            s = next_s;
        }

        // No backward extension: Go's loop for it is disabled (`for false && ...`).
        let base = s;
        repeat = base - candidate;
        s += 8;
        candidate += 8;
        while s + 8 <= src.len() {
            // SAFETY: candidate < s.
            let diff = unsafe { load64(src, s) ^ load64(src, candidate) };
            if diff != 0 {
                s += (diff.trailing_zeros() as usize) >> 3;
                break;
            }
            s += 8;
            candidate += 8;
        }
        let length = s - base;

        if next_emit != base {
            if base - next_emit > MAX_COPY3_LITS || repeat < MIN_COPY2_OFFSET {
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

        loop {
            next_emit = s;
            if s >= s_limit {
                break 'outer;
            }
            if d > dst_limit {
                return 0;
            }
            // SAFETY: 9 ≤ s < s_limit after a match.
            let m2_hash = hash8(unsafe { load64(src, s - 2) }, TABLE_BITS) as usize;
            let x = unsafe { load64(src, s) };
            let curr_hash = hash8(x, TABLE_BITS) as usize;
            candidate = table[curr_hash] as usize;
            table[m2_hash] = (s - 2) as u32;
            table[curr_hash] = s as u32;
            // SAFETY: the table holds 0 or positions below s.
            if s - candidate > MAX_COPY3_OFFSET || x != unsafe { load64(src, candidate) } {
                // SAFETY: s < s_limit.
                cv = unsafe { load64(src, s + 1) };
                s += 1;
                break;
            }
            repeat = s - candidate;
            let base = s;
            s += 8;
            candidate += 8;
            while s + 8 <= src.len() {
                // SAFETY: candidate < s.
                let diff = unsafe { load64(src, s) ^ load64(src, candidate) };
                if diff != 0 {
                    s += (diff.trailing_zeros() as usize) >> 3;
                    break;
                }
                s += 8;
                candidate += 8;
            }
            d += emit_copy(&mut dst[d..], repeat, s - base);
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

/// SuperFast encoder for inputs ≤ 64 KiB (port of `encodeFastBlockGo64K`).
fn encode_block_64k(dst: &mut [u8], src: &[u8]) -> usize {
    // Go's dstLimit is negative below 34 bytes. Every path then fails a dstLimit check: the
    // first copy has literals before it and an offset below MIN_COPY2_OFFSET.
    if src.len() < 34 {
        return 0;
    }
    encode_block_64k_with(dst, src, &mut [0; 1 << 12], 0, 1)
}

/// [`encode_block_big_with`] for src of at most 64 KiB.
#[inline(never)]
fn encode_block_64k_with(
    dst: &mut [u8],
    src: &[u8],
    table: &mut [u16; 1 << 12],
    s0: usize,
    r0: usize,
) -> usize {
    const TABLE_BITS: u32 = 12;
    const SKIP_LOG: u32 = 4;

    let s_limit = src.len() - INPUT_MARGIN;
    let n = src.len() - s0;
    // Negative below 34 bytes. After content, a copy without literals can still take the block.
    let dst_limit = n as isize - (n >> 4) as isize - 32;
    let mut next_emit = s0;
    let mut s = s0.max(1);
    // SAFETY: the block after s0 has at least MIN_NON_LITERAL_BLOCK_SIZE = 16 bytes ⇒ s + 8 ≤
    // src.len().
    let mut cv = unsafe { load64(src, s) };
    let mut repeat = r0;
    let mut d: usize = 0;

    'outer: loop {
        let mut candidate;
        loop {
            let next_s = s + ((s - next_emit) >> SKIP_LOG) + 4;
            if next_s > s_limit {
                break 'outer;
            }
            let hash0 = hash8(cv, TABLE_BITS) as usize;
            // SAFETY: s + 4 ≤ next_s ≤ s_limit.
            let cv1 = unsafe { load64(src, s + 1) };
            let hash1 = hash8(cv1, TABLE_BITS) as usize;
            candidate = table[hash0] as usize;
            let candidate2 = table[hash1] as usize;
            table[hash0] = s as u16;
            table[hash1] = (s + 1) as u16;
            // SAFETY: as cv1.
            let cv2 = unsafe { load64(src, s + 2) };
            let hash2 = hash8(cv2, TABLE_BITS) as usize;

            // SAFETY: as cv1; repeat is a past offset or that of the content, so at most s.
            if (cv >> 8) as u32 == unsafe { load32(src, s - repeat + 1) } {
                let mut base = s + 1;
                let mut i = base - repeat;
                while base > next_emit && i > 0 && src[i - 1] == src[base - 1] {
                    i -= 1;
                    base -= 1;
                }
                if (d + (base - next_emit)) as isize > dst_limit {
                    return 0;
                }
                d += emit_literal(&mut dst[d..], &src[next_emit..base]);
                let mut cand = s - repeat + 4 + 1;
                s += 4 + 1;
                while s <= s_limit {
                    // SAFETY: cand < s ≤ s_limit.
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
                // SAFETY: s < s_limit.
                cv = unsafe { load64(src, s) };
                continue;
            }

            // SAFETY for the loads below: the table holds 0 or positions ≤ s + 2 < s_limit.
            if cv == unsafe { load64(src, candidate) } {
                break;
            }
            candidate = table[hash2] as usize;
            if cv1 == unsafe { load64(src, candidate2) } {
                table[hash2] = (s + 2) as u16;
                candidate = candidate2;
                s += 1;
                break;
            }
            table[hash2] = (s + 2) as u16;
            if cv2 == unsafe { load64(src, candidate) } {
                s += 2;
                break;
            }
            // SAFETY: next_s ≤ s_limit.
            cv = unsafe { load64(src, next_s) };
            s = next_s;
        }

        let base = s;
        repeat = base - candidate;
        s += 8;
        candidate += 8;
        while s + 8 <= src.len() {
            // SAFETY: candidate < s.
            let diff = unsafe { load64(src, s) ^ load64(src, candidate) };
            if diff != 0 {
                s += (diff.trailing_zeros() as usize) >> 3;
                break;
            }
            s += 8;
            candidate += 8;
        }
        let length = s - base;

        if next_emit != base {
            if base - next_emit > MAX_COPY2_LITS || repeat < MIN_COPY2_OFFSET {
                if (d + (base - next_emit)) as isize > dst_limit {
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
            if d as isize > dst_limit {
                return 0;
            }
            // SAFETY: 9 ≤ s < s_limit after a match.
            let m2_hash = hash8(unsafe { load64(src, s - 2) }, TABLE_BITS) as usize;
            let x = unsafe { load64(src, s) };
            let curr_hash = hash8(x, TABLE_BITS) as usize;
            candidate = table[curr_hash] as usize;
            table[m2_hash] = (s - 2) as u16;
            table[curr_hash] = s as u16;
            // SAFETY: the table holds 0 or positions below s.
            if x != unsafe { load64(src, candidate) } {
                // SAFETY: s < s_limit.
                cv = unsafe { load64(src, s + 1) };
                s += 1;
                break;
            }
            repeat = s - candidate;
            let base = s;
            s += 8;
            candidate += 8;
            while s + 8 <= src.len() {
                // SAFETY: candidate < s.
                let diff = unsafe { load64(src, s) ^ load64(src, candidate) };
                if diff != 0 {
                    s += (diff.trailing_zeros() as usize) >> 3;
                    break;
                }
                s += 8;
                candidate += 8;
            }
            d += emit_copy(&mut dst[d..], repeat, s - base);
        }
    }

    if next_emit < src.len() {
        if (d + src.len() - next_emit) as isize > dst_limit {
            return 0;
        }
        d += emit_literal(&mut dst[d..], &src[next_emit..]);
    }
    d
}

/// Encodes the block after the content in buf with setup B, Go's `(d *Dict) encodeFastGoB`.
fn encode_dict_b(dst: &mut [u8], buf: &[u8], d: &Dict) -> usize {
    let s0 = d.content_size();
    let c = b_class_of(buf.len() - s0);
    let dt = d.b_content(B_LONG);
    b_run(B_SUPER_FAST, c, |t| {
        encode_block_dict_b(dst, buf, t, dt, &B_CLASSES[B_SUPER_FAST][c], s0, d.repeat())
    })
}

/// Encodes the block after the content in `src[..s0]` with setup B, starting with repeat offset
/// r0, as Go's `encodeFastBlockAsm1K` to `encodeFastBlockAsm64K` do with size class c. table
/// holds the positions of the block, and dt those of the content, which is probed where table
/// has no match: at s and s+1 in the search, and after a match. Go's `encodeFastBlockDictB`.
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
    let dst_limit = match (n - (n >> 3)).checked_sub(MARGIN) {
        Some(l) if l > 0 => l,
        _ => return 0,
    };
    let (mut next_emit, mut s, mut repeat) = (s0, s0.max(1), r0);
    let mut d = 0;
    // The loads are at most at s + 2 + 8 < s_limit + MARGIN, of positions before s, or of
    // positions of the content with 8 bytes in it.
    'outer: loop {
        let mut candidate;
        loop {
            let next_s = s + ((s - next_emit) >> skip_log) + inc;
            if next_s >= s_limit {
                break 'outer;
            }
            // SAFETY: s + 2 + 8 < s_limit + MARGIN = src.len().
            let (cv, cv1, cv2) =
                unsafe { (load64(src, s), load64(src, s + 1), load64(src, s + 2)) };
            let (h0, h1) = (th.hash(cv), th.hash(cv1));
            candidate = table[h0] as usize;
            let candidate2 = table[h1] as usize;
            (table[h0], table[h1]) = (s as u32, (s + 1) as u32);
            let h2 = th.hash(cv2);
            // SAFETY: repeat is at most s.
            if cv1 as u32 == unsafe { load32(src, s - repeat + 1) } {
                let base = s + 1;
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
            if cv == unsafe { load64(src, candidate) } {
                break;
            }
            candidate = table[h2] as usize;
            // SAFETY: as candidate.
            if cv1 == unsafe { load64(src, candidate2) } {
                table[h2] = (s + 2) as u32;
                candidate = candidate2;
                s += 1;
                break;
            }
            table[h2] = (s + 2) as u32;
            // SAFETY: as above.
            if cv2 == unsafe { load64(src, candidate) } {
                s += 2;
                break;
            }
            candidate = dt[ch.hash(cv)] as usize;
            // SAFETY: dt holds positions with 8 bytes of content.
            if cv == unsafe { load64(src, candidate) } {
                break;
            }
            candidate = dt[ch.hash(cv1)] as usize;
            // SAFETY: as above.
            if cv1 == unsafe { load64(src, candidate) } {
                s += 1;
                break;
            }
            s = next_s;
        }

        if d >= dst_limit {
            return 0;
        }
        let base = s;
        repeat = base - candidate;
        // SAFETY: candidate < s, and the 8 bytes at s match.
        s += 8 + unsafe { match_at(src, s + 8, candidate + 8) };
        let lit_len = base - next_emit;
        if lit_len > 0 {
            if d + lit_len + LIT_MAX >= dst_limit {
                return 0;
            }
            d += emit_literal(&mut dst[d..], &src[next_emit..base]);
        }
        d += emit_copy(&mut dst[d..], repeat, s - base);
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
            if cv != unsafe { load64(src, candidate) } {
                candidate = dt[ch.hash(cv)] as usize;
                // SAFETY: dt holds positions with 8 bytes of content.
                if cv != unsafe { load64(src, candidate) } {
                    break;
                }
            }
            repeat = base - candidate;
            // SAFETY: candidate < base.
            s = base + 8 + unsafe { match_at(src, base + 8, candidate + 8) };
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
