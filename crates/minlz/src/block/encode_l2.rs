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

//! L2 / Balanced encoder.
//!
//! Ports `encode_l2.go:encodeBlockBetterGo` (for inputs > 64 KiB) and
//! `encode_l2.go:encodeBlockBetterGo64K` (for inputs ≤ 64 KiB), and the encoders of blocks after
//! the content of a dictionary: those two from the content, and `encodeBetterBlockDictB`. Uses a
//! long (8-byte hash) table and a short (4-byte hash) table, from
//! [`table_pool`] except the 8 KiB short table of the 64 KiB path, so the
//! SIMD Balanced parser shares the big ones (Go's `encLPool`).

use super::emit::{emit_copy, emit_copy_lits2, emit_copy_lits3, emit_literal, emit_repeat};
use super::format::{
    INPUT_MARGIN, MAX_COPY2_LITS, MAX_COPY2_OFFSET, MAX_COPY3_LITS, MAX_COPY3_OFFSET,
    MIN_COPY2_OFFSET, MIN_NON_LITERAL_BLOCK_SIZE,
};
use super::hash::{hash4, hash6, hash7};
use super::load_store::{load32, load64};
use super::simd::match_at;
use super::table_pool::{self, U16_15, U32_14, U32_17};
use crate::dict::encode::{
    B_BALANCED, B_CLASSES, B_LONG, B_SHORT, BClass, BETTER_GO, BETTER_GO_64K, Hasher, Setup,
    b_class_of, b_run, setup_for,
};
use crate::{Dict, Level};

/// Entry point: dispatches on `src.len()`.  Returns the number of bytes
/// written into `dst` or `0` if the block is incompressible.
pub(super) fn encode_block(dst: &mut [u8], src: &[u8]) -> usize {
    if src.len() < MIN_NON_LITERAL_BLOCK_SIZE {
        return 0;
    }
    if src.len() <= 64 << 10 {
        encode_block_64k(dst, src)
    } else {
        encode_block_big(dst, src)
    }
}

const L_TABLE_BITS_BIG: u32 = 17;
const L_TABLE_SIZE_BIG: usize = 1 << L_TABLE_BITS_BIG;
const S_TABLE_BITS_BIG: u32 = 14;
const S_TABLE_SIZE_BIG: usize = 1 << S_TABLE_BITS_BIG;
const L_TABLE_BITS_64K: u32 = 15;
const L_TABLE_SIZE_64K: usize = 1 << L_TABLE_BITS_64K;
const S_TABLE_BITS_64K: u32 = 12;
const S_TABLE_SIZE_64K: usize = 1 << S_TABLE_BITS_64K;
/// The largest block whose long-table slots encode_block_64k clears one by one, Go's
/// `betterRehashMax`.
pub(super) const REHASH_MAX_64K: usize = 512;

/// Encodes the block after the content in buf with the Go encoders, Go's
/// `(d *Dict) encodeBetterGo`.
pub(super) fn encode_dict(dst: &mut [u8], buf: &[u8], d: &Dict) -> usize {
    let (s0, r0) = (d.content_size(), d.repeat());
    let setup = setup_for(Level::Balanced, buf.len() - s0);
    if setup == Setup::B {
        return encode_dict_b(dst, buf, d);
    }
    if buf.len() <= 64 << 10 {
        return d.dict_run(BETTER_GO_64K, setup, buf, s0, |w| {
            let (l, s) = w.u16x2();
            encode_better_inner_64k(dst, buf, l, s, s0, r0)
        });
    }
    d.dict_run(BETTER_GO, setup, buf, s0, |w| {
        let (l, s) = w.u32x2();
        encode_better_inner_big(dst, buf, l, s, s0, r0)
    })
}

/// L2 encoder for inputs > 64 KiB.  Port of `encodeBlockBetterGo`.
fn encode_block_big(dst: &mut [u8], src: &[u8]) -> usize {
    let mut l_table = table_pool::get(&U32_17);
    let mut s_table = table_pool::get(&U32_14);
    let n = encode_better_inner_big(dst, src, &mut l_table, &mut s_table, 0, 1);
    table_pool::put(&U32_14, s_table);
    table_pool::put(&U32_17, l_table);
    n
}

/// Encodes `src[s0..]` after the content of a dictionary, `src[..s0]`, starting with repeat offset
/// r0. The tables hold positions of the content, or are zeroed for s0 = 0.
// Inlined next to the pooled tables, whose drops the panic paths need, the loops ran up to 2.5%
// slower.
#[inline(never)]
fn encode_better_inner_big(
    dst: &mut [u8],
    src: &[u8],
    l_table: &mut [u32; L_TABLE_SIZE_BIG],
    s_table: &mut [u32; S_TABLE_SIZE_BIG],
    s0: usize,
    r0: usize,
) -> usize {
    const S_TABLE_BITS: u32 = S_TABLE_BITS_BIG;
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
        let candidate_l;
        let mut next_s: usize;
        loop {
            // Blocks can be long, limit max skipping.
            next_s = s + (((s - next_emit) >> 7) + 1).min(100);
            if next_s > s_limit {
                break 'outer;
            }
            let min_src_pos = (s as isize) - (MAX_COPY3_OFFSET as isize) + 1;
            let hash_l = hash7(cv, L_TABLE_BITS_BIG) as usize;
            let hash_s = hash4(cv, S_TABLE_BITS) as usize;
            let cand_l = l_table[hash_l] as usize;
            let cand_s = s_table[hash_s] as usize;
            l_table[hash_l] = s as u32;
            s_table[hash_s] = s as u32;

            // SAFETY: cand_l/cand_s are previously-recorded s values (< current s)
            // or 0; in either case + 8 ≤ s + 8 ≤ s_limit + INPUT_MARGIN = src.len().
            let val_long = unsafe { load64(src, cand_l) };
            let val_short = unsafe { load64(src, cand_s) };

            // 8-byte long match — best case.
            if (cand_l as isize) > min_src_pos && cv == val_long {
                candidate_l = cand_l;
                break;
            }

            // Repeat check at offset +1: matches bytes [s+1..s+5] vs
            // [s-repeat+1..s-repeat+5].
            let repeat_mask: u64 = 0x0000_00ff_ffff_ff00;
            if repeat > 0 && s >= repeat {
                // SAFETY: s + 8 ≤ src.len() (s ≤ s_limit); s - repeat is valid since s ≥ repeat.
                let prev_v = unsafe { load64(src, s - repeat) };
                if cv & repeat_mask == prev_v & repeat_mask {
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
                    while s < src.len() {
                        if src.len() - s < 8 {
                            if src[s] == src[cand] {
                                s += 1;
                                cand += 1;
                                continue;
                            }
                            break;
                        }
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
                    // Index in-between positions.
                    let mut idx0 = base + 1;
                    let mut idx1 = s.saturating_sub(2);
                    while idx0 < idx1 {
                        // SAFETY: idx0 < idx1 < s ≤ src.len() - 8; idx0 + 8 ≤ src.len().
                        let cv0 = unsafe { load64(src, idx0) };
                        let cv1 = unsafe { load64(src, idx1) };
                        l_table[hash7(cv0, L_TABLE_BITS_BIG) as usize] = idx0 as u32;
                        s_table[hash4(cv0 >> 8, S_TABLE_BITS) as usize] = (idx0 + 1) as u32;
                        l_table[hash7(cv1, L_TABLE_BITS_BIG) as usize] = idx1 as u32;
                        s_table[hash4(cv1 >> 8, S_TABLE_BITS) as usize] = (idx1 + 1) as u32;
                        idx0 += 2;
                        idx1 = idx1.saturating_sub(2);
                    }
                    // SAFETY: s ≤ s_limit ⇒ s + 8 ≤ src.len().
                    cv = unsafe { load64(src, s) };
                    continue;
                }
            }

            // 4-byte long match.
            if (cand_l as isize) >= min_src_pos && (cv as u32) == (val_long as u32) {
                candidate_l = cand_l;
                break;
            }

            // 4-byte short match, then try long at s+1.
            if (cand_s as isize) >= min_src_pos && (cv as u32) == (val_short as u32) {
                let hash_l2 = hash7(cv >> 8, L_TABLE_BITS_BIG) as usize;
                let cand_l2 = l_table[hash_l2] as usize;
                l_table[hash_l2] = (s + 1) as u32;
                // SAFETY: cand_l2 was a recorded s-value < current s; + 4 ≤ src.len().
                if (cand_l2 as isize) > min_src_pos
                    && ((cv >> 8) as u32) == unsafe { load32(src, cand_l2) }
                {
                    candidate_l = cand_l2;
                    s += 1;
                    break;
                }
                candidate_l = cand_s;
                break;
            }

            // SAFETY: next_s ≤ s_limit ⇒ next_s + 8 ≤ src.len().
            cv = unsafe { load64(src, next_s) };
            s = next_s;
        }

        // Extend backwards.
        let mut candidate_pos = candidate_l;
        while candidate_pos > 0 && s > next_emit && src[candidate_pos - 1] == src[s - 1] {
            candidate_pos -= 1;
            s -= 1;
        }

        if d + (s - next_emit) > dst_limit {
            return 0;
        }

        let base = s;
        let offset = base - candidate_pos;

        // Extend forwards.
        let mut cand = candidate_pos + 4;
        s += 4;
        while s < src.len() {
            if src.len() - s < 8 {
                if src[s] == src[cand] {
                    s += 1;
                    cand += 1;
                    continue;
                }
                break;
            }
            // SAFETY: s + 8 ≤ src.len(), cand + 8 ≤ src.len() (cand < s).
            let diff = unsafe { load64(src, s) ^ load64(src, cand) };
            if diff != 0 {
                s += (diff.trailing_zeros() as usize) >> 3;
                break;
            }
            s += 8;
            cand += 8;
        }

        // Bail if 3-byte-offset Copy3 with length ≤ 4 — won't compress.
        if offset > 65535 && s - base <= 4 && repeat != offset {
            s = next_s + 1;
            if s >= s_limit {
                break 'outer;
            }
            // SAFETY: s ≤ s_limit ⇒ s + 8 ≤ src.len().
            cv = unsafe { load64(src, s) };
            continue;
        }

        let lits = &src[next_emit..base];
        let match_len = s - base;
        if !lits.is_empty() {
            if offset <= MAX_COPY2_OFFSET {
                if lits.len() > MAX_COPY2_LITS || offset < 64 {
                    d += emit_literal(&mut dst[d..], lits);
                    d += emit_copy(&mut dst[d..], offset, match_len);
                } else {
                    d += emit_copy_lits2(&mut dst[d..], lits, offset, match_len);
                }
            } else if lits.len() > MAX_COPY3_LITS {
                d += emit_literal(&mut dst[d..], lits);
                d += emit_copy(&mut dst[d..], offset, match_len);
            } else {
                d += emit_copy_lits3(&mut dst[d..], lits, offset, match_len);
            }
        } else {
            d += emit_copy(&mut dst[d..], offset, match_len);
        }
        repeat = offset;

        next_emit = s;
        if s >= s_limit {
            break 'outer;
        }
        if d > dst_limit {
            return 0;
        }

        // Index short & long for the bytes we just consumed.
        let mut idx0 = base + 1;
        let mut idx1 = s - 2;
        // SAFETY: idx0 + 8 ≤ s + 8 ≤ src.len(); same for idx1.
        let cv0 = unsafe { load64(src, idx0) };
        let cv1 = unsafe { load64(src, idx1) };
        l_table[hash7(cv0, L_TABLE_BITS_BIG) as usize] = idx0 as u32;
        s_table[hash4(cv0 >> 8, S_TABLE_BITS) as usize] = (idx0 + 1) as u32;
        l_table[hash7(cv1, L_TABLE_BITS_BIG) as usize] = idx1 as u32;
        s_table[hash4(cv1 >> 8, S_TABLE_BITS) as usize] = (idx1 + 1) as u32;
        idx0 += 1;
        idx1 = idx1.saturating_sub(1);

        // SAFETY: s ≤ s_limit ⇒ s + 8 ≤ src.len().
        cv = unsafe { load64(src, s) };

        // Sparse long-only indexing for the middle of the range.
        let mut idx2 = (idx0 + idx1 + 1) >> 1;
        while idx2 < idx1 {
            // SAFETY: idx0/idx2 < idx1 < s ≤ src.len() - 8.
            l_table[hash7(unsafe { load64(src, idx0) }, L_TABLE_BITS_BIG) as usize] = idx0 as u32;
            l_table[hash7(unsafe { load64(src, idx2) }, L_TABLE_BITS_BIG) as usize] = idx2 as u32;
            idx0 += 2;
            idx2 += 2;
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

/// L2 encoder for inputs ≤ 64 KiB.  Port of `encodeBlockBetterGo64K`.
fn encode_block_64k(dst: &mut [u8], src: &[u8]) -> usize {
    let mut l_table = table_pool::get_clean(&U16_15);
    let mut s_table = [0u16; S_TABLE_SIZE_64K];
    let n = encode_better_inner_64k(dst, src, &mut l_table, &mut s_table, 0, 1);
    // The table goes back clean, as a slot left behind could point past the end of the next
    // block. encode_better_inner_64k only writes the slots of positions in src: on small blocks
    // zeroing those is faster than clearing 64 KiB.
    if src.len() <= REHASH_MAX_64K {
        for i in 0..src.len() - 7 {
            // SAFETY: i + 8 <= src.len().
            l_table[hash6(unsafe { load64(src, i) }, L_TABLE_BITS_64K) as usize] = 0;
        }
    } else {
        l_table.fill(0);
    }
    table_pool::put(&U16_15, l_table);
    n
}

/// [`encode_better_inner_big`] for src of at most 64 KiB.
#[inline(never)]
fn encode_better_inner_64k(
    dst: &mut [u8],
    src: &[u8],
    l_table: &mut [u16; L_TABLE_SIZE_64K],
    s_table: &mut [u16; S_TABLE_SIZE_64K],
    s0: usize,
    r0: usize,
) -> usize {
    const S_TABLE_BITS: u32 = S_TABLE_BITS_64K;
    let s_limit = src.len() - INPUT_MARGIN;
    let n = src.len() - s0;
    let dst_limit = n - (n >> 5) - 6;
    let mut next_emit: usize = s0;
    let mut s: usize = s0.max(1);
    // SAFETY: the block after s0 has at least MIN_NON_LITERAL_BLOCK_SIZE = 16 bytes.
    let mut cv = unsafe { load64(src, s) };
    let mut repeat: usize = r0;
    let mut d: usize = 0;

    'outer: loop {
        let candidate_l;
        let mut next_s: usize;
        loop {
            next_s = s + ((s - next_emit) >> 7) + 1;
            if next_s > s_limit {
                break 'outer;
            }
            let hash_l = hash6(cv, L_TABLE_BITS_64K) as usize;
            let hash_s = hash4(cv, S_TABLE_BITS) as usize;
            let cand_l = l_table[hash_l] as usize;
            let cand_s = s_table[hash_s] as usize;
            l_table[hash_l] = s as u16;
            s_table[hash_s] = s as u16;

            // SAFETY: cand_l / cand_s are previously-recorded s-values (< current s)
            // or 0; cand + 8 ≤ s + 8 ≤ src.len().
            let val_long = unsafe { load64(src, cand_l) };
            let val_short = unsafe { load64(src, cand_s) };

            if cv == val_long {
                candidate_l = cand_l;
                break;
            }

            // Repeat check at +1.
            let repeat_mask: u64 = 0x0000_00ff_ffff_ff00;
            if repeat > 0 && s >= repeat {
                // SAFETY: s ≤ s_limit ⇒ s + 8 ≤ src.len().
                let prev_v = unsafe { load64(src, s - repeat) };
                if cv & repeat_mask == prev_v & repeat_mask {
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
                    while s < src.len() {
                        if src.len() - s < 8 {
                            if src[s] == src[cand] {
                                s += 1;
                                cand += 1;
                                continue;
                            }
                            break;
                        }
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
                    let mut idx0 = base + 1;
                    let mut idx1 = s.saturating_sub(2);
                    while idx0 < idx1 {
                        let cv0 = unsafe { load64(src, idx0) };
                        let cv1 = unsafe { load64(src, idx1) };
                        l_table[hash6(cv0, L_TABLE_BITS_64K) as usize] = idx0 as u16;
                        s_table[hash4(cv0 >> 8, S_TABLE_BITS) as usize] = (idx0 + 1) as u16;
                        l_table[hash6(cv1, L_TABLE_BITS_64K) as usize] = idx1 as u16;
                        s_table[hash4(cv1 >> 8, S_TABLE_BITS) as usize] = (idx1 + 1) as u16;
                        idx0 += 2;
                        idx1 = idx1.saturating_sub(2);
                    }
                    cv = unsafe { load64(src, s) };
                    continue;
                }
            }

            if (cv as u32) == (val_long as u32) {
                candidate_l = cand_l;
                break;
            }

            if (cv as u32) == (val_short as u32) {
                let hash_l2 = hash6(cv >> 8, L_TABLE_BITS_64K) as usize;
                let cand_l2 = l_table[hash_l2] as usize;
                l_table[hash_l2] = (s + 1) as u16;
                if ((cv >> 8) as u32) == unsafe { load32(src, cand_l2) } {
                    candidate_l = cand_l2;
                    s += 1;
                    break;
                }
                candidate_l = cand_s;
                break;
            }

            cv = unsafe { load64(src, next_s) };
            s = next_s;
        }

        let mut candidate_pos = candidate_l;
        while candidate_pos > 0 && s > next_emit && src[candidate_pos - 1] == src[s - 1] {
            candidate_pos -= 1;
            s -= 1;
        }
        if d + (s - next_emit) > dst_limit {
            return 0;
        }
        let base = s;
        let offset = base - candidate_pos;
        let mut cand = candidate_pos + 4;
        s += 4;
        while s < src.len() {
            if src.len() - s < 8 {
                if src[s] == src[cand] {
                    s += 1;
                    cand += 1;
                    continue;
                }
                break;
            }
            let diff = unsafe { load64(src, s) ^ load64(src, cand) };
            if diff != 0 {
                s += (diff.trailing_zeros() as usize) >> 3;
                break;
            }
            s += 8;
            cand += 8;
        }

        let lits = &src[next_emit..base];
        let match_len = s - base;
        if !lits.is_empty() {
            if lits.len() > MAX_COPY2_LITS || offset < 64 {
                d += emit_literal(&mut dst[d..], lits);
                d += emit_copy(&mut dst[d..], offset, match_len);
            } else {
                d += emit_copy_lits2(&mut dst[d..], lits, offset, match_len);
            }
        } else {
            d += emit_copy(&mut dst[d..], offset, match_len);
        }
        repeat = offset;
        next_emit = s;
        if s >= s_limit {
            break 'outer;
        }
        if d > dst_limit {
            return 0;
        }

        let mut idx0 = base + 1;
        let mut idx1 = s - 2;
        let cv0 = unsafe { load64(src, idx0) };
        let cv1 = unsafe { load64(src, idx1) };
        l_table[hash6(cv0, L_TABLE_BITS_64K) as usize] = idx0 as u16;
        s_table[hash4(cv0 >> 8, S_TABLE_BITS) as usize] = (idx0 + 1) as u16;
        l_table[hash6(cv1, L_TABLE_BITS_64K) as usize] = idx1 as u16;
        s_table[hash4(cv1 >> 8, S_TABLE_BITS) as usize] = (idx1 + 1) as u16;
        idx0 += 1;
        idx1 = idx1.saturating_sub(1);

        cv = unsafe { load64(src, s) };

        let mut idx2 = (idx0 + idx1 + 1) >> 1;
        while idx2 < idx1 {
            l_table[hash6(unsafe { load64(src, idx0) }, L_TABLE_BITS_64K) as usize] = idx0 as u16;
            l_table[hash6(unsafe { load64(src, idx2) }, L_TABLE_BITS_64K) as usize] = idx2 as u16;
            idx0 += 2;
            idx2 += 2;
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

/// Encodes the block after the content in buf with setup B, Go's `(d *Dict) encodeBetterGoB`.
fn encode_dict_b(dst: &mut [u8], buf: &[u8], d: &Dict) -> usize {
    let s0 = d.content_size();
    if buf.len() - s0 <= MIN_NON_LITERAL_BLOCK_SIZE {
        return 0;
    }
    let c = b_class_of(buf.len() - s0);
    let (dt, dts) = (d.b_content(B_LONG), d.b_content(B_SHORT));
    let cl = &B_CLASSES[B_BALANCED][c];
    b_run(B_BALANCED, c, |t| {
        let (l, s) = t.split_at_mut(1 << cl.bits[0]);
        encode_block_dict_b(dst, buf, l, s, dt, dts, cl, s0, d.repeat())
    })
}

/// Encodes the block after the content in `src[..s0]` with setup B, starting with repeat offset
/// r0, as Go's `encodeBetterBlockAsm1K` to `encodeBetterBlockAsm64K` do with size class c. The
/// tables hold positions of the block, and dt and dts those of the content, hashed as the long
/// and the short table. Where the long table has no match at s, dt is probed before the short
/// table, and dts where neither table has a match. Go's `encodeBetterBlockDictB`.
#[allow(clippy::too_many_arguments)]
#[inline(never)]
fn encode_block_dict_b(
    dst: &mut [u8],
    src: &[u8],
    l_table: &mut [u32],
    s_table: &mut [u32],
    dt: &[u32],
    dts: &[u32],
    c: &BClass,
    s0: usize,
    r0: usize,
) -> usize {
    const OUTPUT_MARGIN: usize = 11;
    // The largest literal header in blocks of up to 64 KiB.
    const LIT_MAX: usize = 3;
    // The repeat is checked at s+1, for 4 bytes.
    const REPEAT_MASK: u64 = 0xffff_ffff << 8;
    let (lh, sh) = (Hasher::new(c.hash, c.bits[0]), Hasher::new(4, c.bits[1]));
    let (ch, chs) = (Hasher::of_b(dt, B_LONG), Hasher::of_b(dts, B_SHORT));
    let skip_log = c.skip_log as u32;
    let s_limit = src.len() - INPUT_MARGIN;
    let n = src.len() - s0;
    // Positive, as n > 16.
    let dst_limit = n - OUTPUT_MARGIN - (n >> 5);
    let (mut next_emit, mut s, mut repeat) = (s0, s0.max(1), r0);
    let mut d = 0;
    // The loads are of positions before s_limit = src.len() - 8: those of the tables before s, or
    // of the content with 4 or 8 bytes in it.
    'outer: loop {
        let (mut candidate, mut next_s);
        loop {
            next_s = s + ((s - next_emit) >> skip_log) + 1;
            if next_s >= s_limit {
                break 'outer;
            }
            // SAFETY: s < s_limit.
            let cv = unsafe { load64(src, s) };
            let (hl, hs) = (lh.hash(cv), sh.hash(cv));
            candidate = l_table[hl] as usize;
            let candidate_s = s_table[hs] as usize;
            (l_table[hl], s_table[hs]) = (s as u32, s as u32);
            // SAFETY: the tables hold 0 or positions before s.
            let long_val = unsafe { load64(src, candidate) };
            if long_val == cv {
                break;
            }
            // SAFETY: repeat is at most s.
            if (unsafe { load64(src, s - repeat) } ^ cv) & REPEAT_MASK == 0 {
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
                if s >= s_limit {
                    break 'outer;
                }
                let (mut i0, mut i1) = (base + 1, s - 2);
                while i0 < i1 {
                    // SAFETY: i0 < i1 < s < s_limit.
                    let (x0, x1) = unsafe { (load64(src, i0), load64(src, i1)) };
                    l_table[lh.hash(x0)] = i0 as u32;
                    s_table[sh.hash(x0 >> 8)] = (i0 + 1) as u32;
                    l_table[lh.hash(x1)] = i1 as u32;
                    s_table[sh.hash(x1 >> 8)] = (i1 + 1) as u32;
                    (i0, i1) = (i0 + 2, i1 - 2);
                }
                continue;
            }
            if long_val as u32 == cv as u32 {
                break;
            }
            candidate = dt[ch.hash(cv)] as usize;
            // SAFETY: dt holds positions with 8 bytes of content.
            if cv as u32 == unsafe { load32(src, candidate) } {
                break;
            }
            // SAFETY: as candidate.
            if cv as u32 == unsafe { load32(src, candidate_s) } {
                // A long match at s+1 goes first.
                let h = lh.hash(cv >> 8);
                candidate = l_table[h] as usize;
                l_table[h] = (s + 1) as u32;
                // SAFETY: as candidate.
                if (cv >> 8) as u32 == unsafe { load32(src, candidate) } {
                    s += 1;
                    break;
                }
                candidate = candidate_s;
                break;
            }
            candidate = dts[chs.hash(cv)] as usize;
            // SAFETY: dts holds positions with 4 bytes of content.
            if cv as u32 == unsafe { load32(src, candidate) } {
                break;
            }
            s = next_s;
        }

        while candidate > 0 && s > next_emit && src[candidate - 1] == src[s - 1] {
            candidate -= 1;
            s -= 1;
        }
        if d + s - next_emit + LIT_MAX >= dst_limit {
            return 0;
        }
        let base = s;
        // SAFETY: candidate < s, and the 4 bytes at s match.
        let length = 4 + unsafe { match_at(src, s + 4, candidate + 4) };
        let offset = base - candidate;
        // A match of 4 bytes at a copy3 offset saves nothing, unless it is a repeat.
        if length == 4 && offset > MAX_COPY2_OFFSET && offset != repeat {
            s = next_s + 1;
            continue;
        }
        repeat = offset;
        s = base + length;
        let lits = &src[next_emit..base];
        if lits.is_empty() {
            d += emit_copy(&mut dst[d..], offset, length);
        } else if offset < MIN_COPY2_OFFSET
            || lits.len() > MAX_COPY2_LITS
            || offset > MAX_COPY2_OFFSET && lits.len() > MAX_COPY3_LITS
        {
            d += emit_literal(&mut dst[d..], lits);
            d += emit_copy(&mut dst[d..], offset, length);
        } else if offset > MAX_COPY2_OFFSET {
            d += emit_copy_lits3(&mut dst[d..], lits, offset, length);
        } else {
            d += emit_copy_lits2(&mut dst[d..], lits, offset, length);
        }
        next_emit = s;
        if s >= s_limit {
            break 'outer;
        }
        if d >= dst_limit {
            return 0;
        }
        // The two ends of the match, then every other position from base+2 and from the middle
        // in the long table.
        let (i0, i1) = (base + 1, s - 2);
        // SAFETY: i0 ≤ i1 < s < s_limit.
        let (x0, x1) = unsafe { (load64(src, i0), load64(src, i1)) };
        l_table[lh.hash(x0)] = i0 as u32;
        l_table[lh.hash(x1)] = i1 as u32;
        s_table[sh.hash(x0 >> 8)] = (i0 + 1) as u32;
        s_table[sh.hash(x1 >> 8)] = (i1 + 1) as u32;
        let (mut i0, mut i2) = (i0 + 1, (i0 + i1 + 1) >> 1);
        while i2 + 1 < i1 {
            // SAFETY: i0 < i2 < i1.
            let (x0, x2) = unsafe { (load64(src, i0), load64(src, i2)) };
            l_table[lh.hash(x0)] = i0 as u32;
            l_table[lh.hash(x2)] = i2 as u32;
            (i0, i2) = (i0 + 2, i2 + 2);
        }
    }

    if d + src.len() - next_emit + LIT_MAX >= dst_limit {
        return 0;
    }
    d + emit_literal(&mut dst[d..], &src[next_emit..])
}
