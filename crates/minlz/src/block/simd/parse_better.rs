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

//! The parser of LevelBalancedSIMD, a port of `(*simdEncoder).encodeBlockBetterGo`,
//! `encodeBlockBetterGo64K` and `encodeBlockBetterGoB` of Go's `encode_l2.go`.

use super::MAX_LEN;
use super::encode::{Encoder, match_at, match_back};
use super::opts::NEAR_OFF;
use super::parse_block::Entry;
use crate::block::Sink;
use crate::block::format::INPUT_MARGIN;
use crate::block::hash::{hash4, hash7};
use crate::block::load_store::{load32, load64};
use crate::block::table_pool::{self, U16_13, U16_16, U32_14, U32_17};
use crate::dict::encode::{B_LONG, B_SHORT, BClass, Hasher};

/// Returns the largest offsets of new 4 and 5 byte matches that Balanced SIMD takes in a block of n
/// bytes, indexed by length&1 (Go's `simdBetterMaxOff`). Farther short matches cost more than their
/// literals: up to 2 KB the operation streams are stored, so every token, literal length and offset
/// symbol costs 8 bits; in larger blocks the offset bits grow with the offset. Between 2 and 8 KB
/// fewer operations can make a coded stream go stored, so the bound is looser there.
pub(super) fn better_max_off(n: usize) -> [usize; 2] {
    if n <= 2 << 10 {
        [127, 511]
    } else if n <= 8 << 10 {
        [2047, 16383]
    } else {
        [1023, 16383]
    }
}

impl<'a, Sk: Sink> Encoder<'a, Sk> {
    /// Returns better_max_off(n), with the limits of min_match(1). Go's `betterMaxOff`.
    pub(super) fn better_max_off(&self, n: usize) -> [usize; 2] {
        let m = better_max_off(n);
        if self.min_near {
            [0, m[1].min(NEAR_OFF)]
        } else {
            m
        }
    }

    /// Parses src like Go's function `encodeBlockBetterGo`, without its size and offset limits.
    pub(super) fn encode_block_better(&mut self, src: &'a [u8]) {
        let mut l_table = table_pool::get(&U32_17);
        let mut s_table = table_pool::get(&U32_14);
        self.parse_better::<_, _, _, false>(src, &mut l_table, &mut s_table);
        table_pool::put(&U32_14, s_table);
        table_pool::put(&U32_17, l_table);
    }

    /// Parses src as [`Encoder::encode_block_better`] does, for blocks of at most 64 KB, with fewer
    /// and 16 bit table entries.
    pub(super) fn encode_block_better_64k(&mut self, src: &'a [u8]) {
        let mut l_table = table_pool::get(&U16_16);
        let mut s_table = table_pool::get(&U16_13);
        self.parse_better::<_, _, _, false>(src, &mut l_table, &mut s_table);
        table_pool::put(&U16_13, s_table);
        table_pool::put(&U16_16, l_table);
    }

    /// The body of encode_block_better and encode_block_better_64k, which differ only in their
    /// tables. With AT, a block after the content of a dictionary starts at self.pos with
    /// repeat offset self.rep, and the tables hold the content. Without, it starts at 0 with
    /// repeat offset 1, as every block without content does.
    pub(super) fn parse_better<E: Entry, const L: usize, const S: usize, const AT: bool>(
        &mut self,
        src: &'a [u8],
        l_table: &mut [E; L],
        s_table: &mut [E; S],
    ) {
        if self.parse_opts {
            self.parse_better_with::<E, L, S, AT, true>(src, l_table, s_table);
        } else {
            self.parse_better_with::<E, L, S, AT, false>(src, l_table, s_table);
        }
    }

    /// parse_better, with the checks of the options (parse_opts) if O.
    ///
    /// Its loads are unchecked, as Go's: the block from self.pos has more than MIN_SAVING bytes,
    /// s and the entries of the tables stay at most s_limit, and the candidates read from the
    /// tables and repeat sources are below s: the tables hold 0, positions of the content or
    /// positions they stored.
    // Not inlined, see parse_fast. The start is a constant without AT: LevelBalancedSIMD parses
    // 2-3% faster for it.
    #[inline(never)]
    fn parse_better_with<
        E: Entry,
        const L: usize,
        const S: usize,
        const AT: bool,
        const O: bool,
    >(
        &mut self,
        src: &'a [u8],
        l_table: &mut [E; L],
        s_table: &mut [E; S],
    ) {
        const CHECK_REP: usize = 1;
        const WANT_REPEAT_BYTES: usize = 4;
        const REPEAT_MASK: u64 = ((1 << (WANT_REPEAT_BYTES * 8)) - 1) << (8 * CHECK_REP);
        let (l_bits, s_bits) = (L.trailing_zeros(), S.trailing_zeros());
        let s_limit = src.len() - INPUT_MARGIN;
        debug_assert!(AT || self.pos == 0 && self.rep == 1);
        let s0 = if AT { self.pos } else { 0 };
        let (mut next_emit, mut s, mut repeat) = (s0, s0.max(1), if AT { self.rep } else { 1 });
        // SAFETY: the block from s has more than MIN_SAVING bytes.
        let mut cv = unsafe { load64(src, s) };

        let max_off = self.better_max_off(src.len() - s0);
        'outer: loop {
            let mut candidate_l;
            let mut next_s;
            let (mut base, mut offset, mut length, mut rep) = (0, 0, 0, false);
            loop {
                next_s = s + 100.min(((s - next_emit) >> 7) + 1);
                if next_s > s_limit {
                    break 'outer;
                }
                let mut hash_l = hash7(cv, l_bits) as usize;
                let hash_s = hash4(cv, s_bits) as usize;
                candidate_l = l_table[hash_l].get();
                let candidate_s = s_table[hash_s].get();
                l_table[hash_l] = E::new(s);
                s_table[hash_s] = E::new(s);

                // SAFETY: the tables hold 0 or positions below s.
                let val_long = unsafe { load64(src, candidate_l) };
                let val_short = unsafe { load64(src, candidate_s) };
                if cv == val_long {
                    break;
                }

                // SAFETY: the repeat offset is at most the output, so at most s.
                if cv & REPEAT_MASK == unsafe { load64(src, s - repeat) } & REPEAT_MASK {
                    base = s + CHECK_REP;
                    let i = base - repeat;
                    // SAFETY: i < base <= s + 1.
                    base -= unsafe { match_back(src, base, i, i.min(base - next_emit)) };
                    // SAFETY: as i.
                    let n = unsafe { match_at(src, base, base - repeat) };
                    (offset, length, rep) = (repeat, n, true);
                    break;
                }

                if cv as u32 == val_long as u32 {
                    break;
                }
                if cv as u32 == val_short as u32 {
                    hash_l = hash7(cv >> 8, l_bits) as usize;
                    candidate_l = l_table[hash_l].get();
                    l_table[hash_l] = E::new(s + 1);
                    // SAFETY: as val_long; a position this loop stored is at most s.
                    if (cv >> 8) as u32 == unsafe { load32(src, candidate_l) } {
                        s += 1;
                        break;
                    }
                    candidate_l = candidate_s;
                    break;
                }
                // SAFETY: next_s <= s_limit.
                cv = unsafe { load64(src, next_s) };
                s = next_s;
            }

            if !rep {
                // SAFETY: candidate_l < s.
                let n = unsafe { match_back(src, s, candidate_l, candidate_l.min(s - next_emit)) };
                (candidate_l, s) = (candidate_l - n, s - n);
                base = s;
                offset = base - candidate_l;
                // SAFETY: as above.
                length = unsafe { match_at(src, base, candidate_l) };
                // Bail if the match is equal or worse to the encoding.
                if length <= 5 && offset > max_off[length & 1] && repeat != offset {
                    s = next_s + 1;
                    if s >= s_limit {
                        break 'outer;
                    }
                    // SAFETY: s < s_limit.
                    cv = unsafe { load64(src, s) };
                    continue;
                }
            }

            // A match of MAX_LEN+1 bytes needs an escape, so leave its last byte as a literal.
            if length == MAX_LEN + 1 {
                length -= 1;
            }
            if O {
                if offset > self.back_ref {
                    s = next_s + 1;
                    if s >= s_limit {
                        break 'outer;
                    }
                    // SAFETY: s < s_limit.
                    cv = unsafe { load64(src, s) };
                    continue;
                }
                if length < self.min_match && (!rep || length < self.min_rep) {
                    // The match stays literals (min_match), and the search resumes after it.
                    s = base + length;
                    if s >= s_limit {
                        break 'outer;
                    }
                    // SAFETY: s < s_limit.
                    cv = unsafe { load64(src, s) };
                    continue;
                }
            }
            if O && self.opts.near_align {
                self.emit_near(src, next_emit, base, offset, length, rep);
            } else if !self.fast::<O>(src, next_emit, base, base + length, offset) {
                if rep {
                    self.emit_repeat_lits(&src[next_emit..base], length);
                } else {
                    self.emit_copy_lits(&src[next_emit..base], offset, length);
                }
            } else if rep {
                self.put_lits(src, next_emit, base - next_emit);
                let t = 1 | self.put_ll(base - next_emit);
                if self.put_match(t, offset, length) {
                    self.end_chunk();
                }
            } else {
                let b = self.put_offset(offset);
                self.put_bits(b);
                self.put_lits(src, next_emit, base - next_emit);
                let t = self.put_ll(base - next_emit);
                if self.put_match(t, offset, length) {
                    self.end_chunk();
                }
            }
            repeat = self.rep;
            s = base + length;
            next_emit = s;
            if s >= s_limit {
                break 'outer;
            }

            let (mut index0, mut index1) = (base + 1, s - 2);
            // SAFETY: s < s_limit and the indexes are below s, for the loads that follow.
            if rep {
                while index0 < index1 {
                    let (cv0, cv1) = unsafe { (load64(src, index0), load64(src, index1)) };
                    l_table[hash7(cv0, l_bits) as usize] = E::new(index0);
                    s_table[hash4(cv0 >> 8, s_bits) as usize] = E::new(index0 + 1);
                    l_table[hash7(cv1, l_bits) as usize] = E::new(index1);
                    s_table[hash4(cv1 >> 8, s_bits) as usize] = E::new(index1 + 1);
                    index0 += 2;
                    index1 -= 2;
                }
                cv = unsafe { load64(src, s) };
                continue;
            }

            let (cv0, cv1) = unsafe { (load64(src, index0), load64(src, index1)) };
            l_table[hash7(cv0, l_bits) as usize] = E::new(index0);
            s_table[hash4(cv0 >> 8, s_bits) as usize] = E::new(index0 + 1);
            l_table[hash7(cv1, l_bits) as usize] = E::new(index1);
            s_table[hash4(cv1 >> 8, s_bits) as usize] = E::new(index1 + 1);
            index0 += 1;
            index1 -= 1;
            cv = unsafe { load64(src, s) };

            let mut index2 = (index0 + index1 + 1) >> 1;
            while index2 < index1 {
                let (cv0, cv2) = unsafe { (load64(src, index0), load64(src, index2)) };
                l_table[hash7(cv0, l_bits) as usize] = E::new(index0);
                l_table[hash7(cv2, l_bits) as usize] = E::new(index2);
                index0 += 2;
                index2 += 2;
            }
        }

        if next_emit < src.len() {
            self.emit_literals(&src[next_emit..]);
        }
    }

    /// Parses the block after the content in src at self.pos as parse_better does, with setup B.
    /// The tables of size class c hold positions of the block, and dt and dts those of the
    /// content, hashed on 8 and 4 bytes: dt is probed where the long table has no match, dts
    /// where neither has. Go's `encodeBlockBetterGoB`.
    pub(super) fn parse_better_b(
        &mut self,
        src: &'a [u8],
        l_table: &mut [u32],
        s_table: &mut [u32],
        dt: &[u32],
        dts: &[u32],
        c: &BClass,
    ) {
        if self.parse_opts {
            self.parse_better_b_with::<true>(src, l_table, s_table, dt, dts, c);
        } else {
            self.parse_better_b_with::<false>(src, l_table, s_table, dt, dts, c);
        }
    }

    /// parse_better_b, with the checks of the options (parse_opts) if O.
    ///
    /// Its loads are unchecked as parse_better's. dt and dts hold positions with 8 and 4 bytes
    /// of content.
    #[inline(never)]
    fn parse_better_b_with<const O: bool>(
        &mut self,
        src: &'a [u8],
        l_table: &mut [u32],
        s_table: &mut [u32],
        dt: &[u32],
        dts: &[u32],
        c: &BClass,
    ) {
        const CHECK_REP: usize = 1;
        const WANT_REPEAT_BYTES: usize = 4;
        const REPEAT_MASK: u64 = ((1 << (WANT_REPEAT_BYTES * 8)) - 1) << (8 * CHECK_REP);
        let (lh, sh) = (Hasher::new(c.hash, c.bits[0]), Hasher::new(4, c.bits[1]));
        let (ch, chs) = (Hasher::of_b(dt, B_LONG), Hasher::of_b(dts, B_SHORT));
        let s_limit = src.len() - INPUT_MARGIN;
        let (mut next_emit, mut s, mut repeat) = (self.pos, self.pos.max(1), self.rep);
        // SAFETY: the block from s has more than MIN_SAVING bytes.
        let mut cv = unsafe { load64(src, s) };

        let max_off = self.better_max_off(src.len() - self.pos);
        'outer: loop {
            let mut candidate_l;
            let mut next_s;
            let (mut base, mut offset, mut length, mut rep) = (0, 0, 0, false);
            loop {
                next_s = s + 100.min(((s - next_emit) >> 7) + 1);
                if next_s > s_limit {
                    break 'outer;
                }
                let mut hash_l = lh.hash(cv);
                let hash_s = sh.hash(cv);
                candidate_l = l_table[hash_l] as usize;
                let candidate_s = s_table[hash_s] as usize;
                l_table[hash_l] = s as u32;
                s_table[hash_s] = s as u32;

                // SAFETY: the tables hold 0, positions of the content or positions below s.
                let val_long = unsafe { load64(src, candidate_l) };
                let val_short = unsafe { load64(src, candidate_s) };
                if cv == val_long {
                    break;
                }

                // SAFETY: the repeat offset is at most the output, so at most s.
                if cv & REPEAT_MASK == unsafe { load64(src, s - repeat) } & REPEAT_MASK {
                    base = s + CHECK_REP;
                    let i = base - repeat;
                    // SAFETY: i < base <= s + 1.
                    base -= unsafe { match_back(src, base, i, i.min(base - next_emit)) };
                    // SAFETY: as i.
                    let n = unsafe { match_at(src, base, base - repeat) };
                    (offset, length, rep) = (repeat, n, true);
                    break;
                }

                if cv as u32 == val_long as u32 {
                    break;
                }
                candidate_l = dt[ch.hash(cv)] as usize;
                // SAFETY: dt holds positions with 8 bytes of content.
                if cv as u32 == unsafe { load32(src, candidate_l) } {
                    break;
                }
                if cv as u32 == val_short as u32 {
                    hash_l = lh.hash(cv >> 8);
                    candidate_l = l_table[hash_l] as usize;
                    l_table[hash_l] = (s + 1) as u32;
                    // SAFETY: as val_long; a position this loop stored is at most s.
                    if (cv >> 8) as u32 == unsafe { load32(src, candidate_l) } {
                        s += 1;
                        break;
                    }
                    candidate_l = candidate_s;
                    break;
                }
                candidate_l = dts[chs.hash(cv)] as usize;
                // SAFETY: dts holds positions with 4 bytes of content.
                if cv as u32 == unsafe { load32(src, candidate_l) } {
                    break;
                }
                // SAFETY: next_s <= s_limit.
                cv = unsafe { load64(src, next_s) };
                s = next_s;
            }

            if !rep {
                // SAFETY: candidate_l < s.
                let n = unsafe { match_back(src, s, candidate_l, candidate_l.min(s - next_emit)) };
                (candidate_l, s) = (candidate_l - n, s - n);
                base = s;
                offset = base - candidate_l;
                // SAFETY: as above.
                length = unsafe { match_at(src, base, candidate_l) };
                if length <= 5 && offset > max_off[length & 1] && repeat != offset {
                    s = next_s + 1;
                    if s >= s_limit {
                        break 'outer;
                    }
                    // SAFETY: s < s_limit.
                    cv = unsafe { load64(src, s) };
                    continue;
                }
            }

            // A match of MAX_LEN+1 bytes needs an escape, so leave its last byte as a literal.
            if length == MAX_LEN + 1 {
                length -= 1;
            }
            if O {
                if offset > self.back_ref {
                    s = next_s + 1;
                    if s >= s_limit {
                        break 'outer;
                    }
                    // SAFETY: s < s_limit.
                    cv = unsafe { load64(src, s) };
                    continue;
                }
                if length < self.min_match && (!rep || length < self.min_rep) {
                    // The match stays literals (min_match), and the search resumes after it.
                    s = base + length;
                    if s >= s_limit {
                        break 'outer;
                    }
                    // SAFETY: s < s_limit.
                    cv = unsafe { load64(src, s) };
                    continue;
                }
            }
            if O && self.opts.near_align {
                self.emit_near(src, next_emit, base, offset, length, rep);
            } else if !self.fast::<O>(src, next_emit, base, base + length, offset) {
                if rep {
                    self.emit_repeat_lits(&src[next_emit..base], length);
                } else {
                    self.emit_copy_lits(&src[next_emit..base], offset, length);
                }
            } else if rep {
                self.put_lits(src, next_emit, base - next_emit);
                let t = 1 | self.put_ll(base - next_emit);
                if self.put_match(t, offset, length) {
                    self.end_chunk();
                }
            } else {
                let b = self.put_offset(offset);
                self.put_bits(b);
                self.put_lits(src, next_emit, base - next_emit);
                let t = self.put_ll(base - next_emit);
                if self.put_match(t, offset, length) {
                    self.end_chunk();
                }
            }
            repeat = self.rep;
            s = base + length;
            next_emit = s;
            if s >= s_limit {
                break 'outer;
            }

            let (mut index0, mut index1) = (base + 1, s - 2);
            // SAFETY: s < s_limit and the indexes are below s, for the loads that follow.
            if rep {
                while index0 < index1 {
                    let (cv0, cv1) = unsafe { (load64(src, index0), load64(src, index1)) };
                    l_table[lh.hash(cv0)] = index0 as u32;
                    s_table[sh.hash(cv0 >> 8)] = (index0 + 1) as u32;
                    l_table[lh.hash(cv1)] = index1 as u32;
                    s_table[sh.hash(cv1 >> 8)] = (index1 + 1) as u32;
                    index0 += 2;
                    index1 -= 2;
                }
                cv = unsafe { load64(src, s) };
                continue;
            }

            let (cv0, cv1) = unsafe { (load64(src, index0), load64(src, index1)) };
            l_table[lh.hash(cv0)] = index0 as u32;
            s_table[sh.hash(cv0 >> 8)] = (index0 + 1) as u32;
            l_table[lh.hash(cv1)] = index1 as u32;
            s_table[sh.hash(cv1 >> 8)] = (index1 + 1) as u32;
            index0 += 1;
            index1 -= 1;
            cv = unsafe { load64(src, s) };

            let mut index2 = (index0 + index1 + 1) >> 1;
            while index2 < index1 {
                let (cv0, cv2) = unsafe { (load64(src, index0), load64(src, index2)) };
                l_table[lh.hash(cv0)] = index0 as u32;
                l_table[lh.hash(cv2)] = index2 as u32;
                index0 += 2;
                index2 += 2;
            }
        }

        if next_emit < src.len() {
            self.emit_literals(&src[next_emit..]);
        }
    }
}
