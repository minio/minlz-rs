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

//! The parsers of blocks of type 4 (`SPEC_DICT.md` 2.4) at LevelSuperFastSIMD, LevelFastestSIMD
//! and LevelBalancedSIMD, the SIMD part of Go's `encode_phrase.go`: the parsers of
//! `parse_fast.rs`, `parse_block.rs` and `parse_better.rs`, which also take entries of the phrase
//! book of the dictionary from the tables keyed as their match tables.
//!
//! Go has a variable, `phraseKeys`, for where the levels look for entries. These parsers take its
//! defaults, which Go's assembly parsers have too: SuperFast checks the slot of s against a match
//! found there, and the slots of the loop after a match, also where it finds no match; Fastest
//! also the slots of s+1 and s+2, and Balanced the slots of both its hashes at s. All take the
//! entry of the slot of s where the search finds no match, if it gains.

use super::MAX_LEN;
use super::encode::{Encoder, MAX_LONG, Parser, level_of, match_at, match_back};
use super::parse_block::Entry;
use crate::Level;
use crate::block::Sink;
use crate::block::encode_phrase::entry_cost;
use crate::block::format::INPUT_MARGIN;
use crate::block::hash::hash8;
use crate::block::load_store::{load32, load64};
use crate::dict::encode::{
    B_BALANCED_SIMD, B_CLASSES, B_FASTEST_SIMD, B_LONG, B_SHORT, BClass, BETTER_GO, BLOCK_GO,
    FAST_GO, Hasher, SIMD_BETTER_64K, SIMD_BLOCK_64K, SIMD_FAST_64K, Setup, b_class_of, bc,
    setup_for,
};
use crate::dict::{Dict, PhraseTab};

/// The longest match that an entry can replace (entry_wins): an entry of `MAX_ENTRY` bytes against
/// a match at an offset of 23 bits, as blocks have. The parsers check no entries against longer
/// matches, which are many in data that repeats much. Go's `simdEntryMatchMax`.
pub(super) const ENTRY_MATCH_MAX: usize = 68;

/// The classes of the parsers of blocks of type 4 with setup A: those of encode_block,
/// encode_block_64k, encode_block_better and encode_block_better_64k. Go's `simdBlockA` and the
/// others.
const BLOCK_A: BClass = bc([15, 0], 6, 6, 4);
const BLOCK_A_64K: BClass = bc([14, 0], 6, 6, 4);
const BETTER_A: BClass = bc([17, 14], 7, 7, 1);
const BETTER_A_64K: BClass = bc([16, 13], 7, 7, 1);

fn bit_len(x: usize) -> usize {
    (usize::BITS - x.leading_zeros()) as usize
}

/// Reports whether entry idx of n bytes saves more than a match of length bytes at offset in a
/// SIMD block, or at the repeat offset if rep. Both take a token. An entry takes the raw bits of
/// its number, and a new offset a symbol of about 7 bits and its raw bits. A match over 32 bytes
/// takes an escape of about 8 bits. Go's `simdEntryWins`.
pub(super) fn entry_wins(idx: usize, n: usize, offset: usize, length: usize, rep: bool) -> bool {
    let mut m = 0;
    if !rep {
        m = 7 + bit_len(offset).saturating_sub(4);
    }
    if length > MAX_LEN {
        m += 8;
    }
    (8 * n + 1) as isize - bit_len(idx + 1) as isize > (8 * length) as isize - m as isize
}

/// The value of an entry of n bytes and number idx, in bits: its bytes less the raw bits of its
/// number, which Balanced compares the entries of its two slots by.
fn entry_value(idx: usize, n: usize) -> usize {
    8 * n - bit_len(idx + 1)
}

impl<'a, Sk: Sink> Encoder<'a, Sk> {
    /// Parses src, which starts with the content of d, at LevelSuperFastSIMD, LevelFastestSIMD or
    /// LevelBalancedSIMD, k, with the parsers that take entries of the phrase book of d. The
    /// parsers have the tables of those that parse and parse_dict take without a phrase book, and
    /// parse as those where they find no entries: setup B, the classes of up to 64 KiB of content
    /// and block, or those of larger blocks. Go's `parsePhrases`.
    pub(super) fn parse_phrases(&mut self, d: &'a Dict, src: &'a [u8], level: i32, k: Parser) {
        let mut setup = setup_for(level_of(level), src.len() - self.pos);
        if self.pos > 0 && setup == Setup::B {
            self.parse_dict_b(d, src, k);
            return;
        }
        if self.pos == 0 {
            // Without content, every setup starts from empty tables. Go takes setup A, as its
            // setup F would read past src, which has no padding then, to restore them. Rust's
            // restore reads nothing past src, so A only saves that restore.
            setup = Setup::A;
        }
        let p = d.phrases().expect("a phrase book");
        let small = src.len() <= 64 << 10;
        let c = match (k, small) {
            (Parser::Fast, true) => SIMD_FAST_64K,
            (Parser::Fast, false) => FAST_GO,
            (Parser::Block, true) => SIMD_BLOCK_64K,
            (Parser::Block, false) => BLOCK_GO,
            (Parser::Better, true) => SIMD_BETTER_64K,
            (Parser::Better, false) => BETTER_GO,
        };
        d.dict_run(c, setup, src, self.pos, |w| {
            match (k, small) {
                (Parser::Fast, true) => {
                    self.parse_fast_phrases(src, w.u16::<{ 1 << 13 }>(), p.key_tab(8, 13));
                }
                (Parser::Fast, false) => {
                    self.parse_fast_phrases(src, w.u32::<{ 1 << 13 }>(), p.key_tab(8, 13));
                }
                (Parser::Block, true) => {
                    let t = w.u16::<{ 1 << 14 }>();
                    self.parse_block_phrases(src, t, None, &BLOCK_A_64K, p.key_tab(6, 14));
                }
                (Parser::Block, false) => {
                    let t = w.u32::<{ 1 << 15 }>();
                    self.parse_block_phrases(src, t, None, &BLOCK_A, p.key_tab(6, 15));
                }
                (Parser::Better, true) => {
                    let (l, s) = w.u16x2::<{ 1 << 16 }, { 1 << 13 }>();
                    let pts = [p.key_tab(7, 16), p.key_tab(4, 13)];
                    self.parse_better_phrases(src, l, s, None, &BETTER_A_64K, pts);
                }
                (Parser::Better, false) => {
                    let (l, s) = w.u32x2::<{ 1 << 17 }, { 1 << 14 }>();
                    let pts = [p.key_tab(7, 17), p.key_tab(4, 14)];
                    self.parse_better_phrases(src, l, s, None, &BETTER_A, pts);
                }
            }
            0
        });
    }

    /// Adds the literals `src[from..base]`, then an operation that copies entry idx of n bytes.
    /// Go's `putEntryLits`.
    #[inline(always)]
    fn put_entry_lits(&mut self, src: &'a [u8], from: usize, base: usize, idx: usize, n: usize) {
        if self.fast_ok && base - from <= MAX_LONG && src.len() - from >= MAX_LEN {
            self.put_lits(src, from, base - from);
            let t = self.put_ll(base - from);
            if self.put_entry(t, idx, n) {
                self.end_chunk();
            }
            return;
        }
        self.emit_entry_lits(&src[from..base], idx, n);
    }

    /// Parses src as parse_fast does, and also takes entries of pt, keyed as table. Go's
    /// `simdFastPhrases`.
    pub(super) fn parse_fast_phrases<E: Entry, const N: usize>(
        &mut self,
        src: &'a [u8],
        table: &mut [E; N],
        pt: PhraseTab<'_>,
    ) {
        if self.parse_opts {
            self.parse_fast_phrases_with::<E, N, true>(src, table, pt);
        } else {
            self.parse_fast_phrases_with::<E, N, false>(src, table, pt);
        }
    }

    /// parse_fast_phrases, with the checks of the options (parse_opts) if O.
    ///
    /// Its loads are unchecked as parse_fast's. An entry is in src: pt checks the bytes of one of
    /// more than 8 bytes against the end of src, and 8 bytes are readable at s.
    #[inline(never)]
    fn parse_fast_phrases_with<E: Entry, const N: usize, const O: bool>(
        &mut self,
        src: &'a [u8],
        table: &mut [E; N],
        pt: PhraseTab<'_>,
    ) {
        const SKIP_LOG: usize = 5;
        const CHECK_REP: usize = 1;
        let table_bits = N.trailing_zeros();
        debug_assert_eq!(pt.t.len(), N);
        let s_limit = src.len() - INPUT_MARGIN;
        let (mut next_emit, mut s, mut repeat) = (self.pos, self.pos.max(1), self.rep);
        // SAFETY: the block from s has more than MIN_SAVING bytes.
        let mut cv = unsafe { load64(src, s) };
        'outer: loop {
            // The slot of the match, if it was found at s: the other slots of the search are not
            // checked.
            let mut candidate;
            let (mut ps, mut ent, mut e_len) = (None, 0, 0);
            loop {
                let next_s = s + ((s - next_emit) >> SKIP_LOG) + 5;
                if next_s > s_limit {
                    break 'outer;
                }
                let hash0 = hash8(cv, table_bits) as usize;
                // SAFETY: s + 5 <= next_s <= s_limit.
                let cv1 = unsafe { load64(src, s + 1) };
                let hash1 = hash8(cv1, table_bits) as usize;
                candidate = table[hash0].get();
                let candidate2 = table[hash1].get();
                let p0 = pt.t[hash0];
                table[hash0] = E::new(s);
                table[hash1] = E::new(s + 1);
                // SAFETY: as cv1.
                let cv2 = unsafe { load64(src, s + 2) };
                let hash2 = hash8(cv2, table_bits) as usize;

                // SAFETY: as cv1; the repeat offset is at most the output, so at most s.
                if cv1 as u32 == unsafe { load32(src, s - repeat + CHECK_REP) } {
                    let mut base = s + CHECK_REP;
                    let i = base - repeat;
                    // SAFETY: i < base <= s + 1.
                    base -= unsafe { match_back(src, base, i, i.min(base - next_emit)) };
                    let mut candidate = s - repeat + 4 + CHECK_REP;
                    s += 4 + CHECK_REP;
                    while s <= s_limit {
                        // SAFETY: candidate < s <= s_limit.
                        let diff = unsafe { load64(src, s) ^ load64(src, candidate) };
                        if diff != 0 {
                            s += diff.trailing_zeros() as usize >> 3;
                            break;
                        }
                        s += 8;
                        candidate += 8;
                    }
                    if O && s - base < self.min_rep {
                        // The match stays literals (min_match), and the search resumes after it.
                        repeat = self.rep;
                        if s >= s_limit {
                            break 'outer;
                        }
                        // SAFETY: s < s_limit.
                        cv = unsafe { load64(src, s) };
                        continue;
                    }
                    if self.fast::<O>(src, next_emit, base, s, repeat) {
                        self.put_lits(src, next_emit, base - next_emit);
                        let t = 1 | self.put_ll(base - next_emit);
                        if self.put_match(t, repeat, s - base) {
                            self.end_chunk();
                        }
                    } else {
                        self.emit_repeat_lits(&src[next_emit..base], s - base);
                        repeat = self.rep;
                    }
                    next_emit = s;
                    if s >= s_limit {
                        break 'outer;
                    }
                    // SAFETY: s < s_limit.
                    cv = unsafe { load64(src, s) };
                    continue;
                }

                // SAFETY: the table holds 0 or positions below s_limit.
                if cv == unsafe { load64(src, candidate) } {
                    ps = Some(p0);
                    break;
                }
                candidate = table[hash2].get();
                // SAFETY: as candidate.
                if cv1 == unsafe { load64(src, candidate2) } {
                    table[hash2] = E::new(s + 2);
                    candidate = candidate2;
                    s += 1;
                    break;
                }
                table[hash2] = E::new(s + 2);
                // SAFETY: as above.
                if cv2 == unsafe { load64(src, candidate) } {
                    s += 2;
                    break;
                }
                let (i, l) = pt.at(src, s, cv, p0);
                if l > entry_cost(s - next_emit, i) {
                    (ent, e_len) = (i, l);
                    break;
                }
                // SAFETY: next_s <= s_limit.
                cv = unsafe { load64(src, next_s) };
                s = next_s;
            }

            if O && e_len == 0 && s - candidate > self.back_ref {
                // The search has put s up to 2 positions on in the table, which would match
                // themselves.
                s += 3;
                if s >= s_limit {
                    break 'outer;
                }
                // SAFETY: s < s_limit.
                cv = unsafe { load64(src, s) };
                continue;
            }
            if e_len == 0 {
                let base = s;
                let offset = base - candidate;
                s += 8;
                candidate += 8;
                while s + 8 <= src.len() {
                    // SAFETY: candidate < s.
                    let diff = unsafe { load64(src, s) ^ load64(src, candidate) };
                    if diff != 0 {
                        s += diff.trailing_zeros() as usize >> 3;
                        break;
                    }
                    s += 8;
                    candidate += 8;
                }
                if let Some(ps) = ps
                    && s - base <= ENTRY_MATCH_MAX
                {
                    // SAFETY: base < s_limit.
                    let (i, l) = pt.at(src, base, unsafe { load64(src, base) }, ps);
                    if l > 0 && entry_wins(i, l, offset, s - base, false) {
                        (ent, e_len, s) = (i, l, base);
                    }
                }
                if e_len == 0 {
                    repeat = offset;
                    if O && s - base < self.min_match {
                        // The match stays literals (min_match), and the search resumes after it.
                        repeat = self.rep;
                        if s >= s_limit {
                            break 'outer;
                        }
                        // SAFETY: s < s_limit.
                        cv = unsafe { load64(src, s) };
                        continue;
                    }
                    if self.fast::<O>(src, next_emit, base, s, repeat) {
                        let b = self.put_offset(repeat);
                        self.put_bits(b);
                        self.put_lits(src, next_emit, base - next_emit);
                        let t = self.put_ll(base - next_emit);
                        if self.put_match(t, repeat, s - base) {
                            self.end_chunk();
                        }
                    } else {
                        self.emit_copy_lits(&src[next_emit..base], repeat, s - base);
                        repeat = self.rep;
                    }
                }
            }
            if e_len > 0 {
                self.put_entry_lits(src, next_emit, s, ent, e_len);
                s += e_len;
            }

            loop {
                next_emit = s;
                if s >= s_limit {
                    break 'outer;
                }
                // SAFETY: 5 <= s < s_limit after a match or an entry; the table as above.
                let m2_hash = hash8(unsafe { load64(src, s - 2) }, table_bits) as usize;
                let x = unsafe { load64(src, s) };
                let curr_hash = hash8(x, table_bits) as usize;
                candidate = table[curr_hash].get();
                let p1 = pt.t[curr_hash];
                table[m2_hash] = E::new(s - 2);
                table[curr_hash] = E::new(s);
                // SAFETY: the table as above.
                if x != unsafe { load64(src, candidate) } || O && s - candidate > self.back_ref {
                    let (i, l) = pt.at(src, s, x, p1);
                    if l > entry_cost(0, i) {
                        self.put_entry_lits(src, s, s, i, l);
                        s += l;
                        continue;
                    }
                    // SAFETY: s < s_limit, so s + 1 + 8 <= src.len().
                    cv = unsafe { load64(src, s + 1) };
                    s += 1;
                    break;
                }
                let offset = s - candidate;
                let base = s;
                s += 8;
                candidate += 8;
                while s + 8 <= src.len() {
                    // SAFETY: candidate < s.
                    let diff = unsafe { load64(src, s) ^ load64(src, candidate) };
                    if diff != 0 {
                        s += diff.trailing_zeros() as usize >> 3;
                        break;
                    }
                    s += 8;
                    candidate += 8;
                }
                if s - base <= ENTRY_MATCH_MAX {
                    let (i, l) = pt.at(src, base, x, p1);
                    if l > 0 && entry_wins(i, l, offset, s - base, false) {
                        self.put_entry_lits(src, base, base, i, l);
                        s = base + l;
                        continue;
                    }
                }
                repeat = offset;
                if O && s - base < self.min_match {
                    // The match stays literals (min_match), and the search resumes after it.
                    repeat = self.rep;
                    if s >= s_limit {
                        break 'outer;
                    }
                    // SAFETY: s < s_limit.
                    cv = unsafe { load64(src, s) };
                    break;
                }
                if self.one_op::<O>(repeat, s - base) {
                    let b = self.put_offset(repeat);
                    self.put_bits(b);
                    if self.put_match(0, repeat, s - base) {
                        self.end_chunk();
                    }
                } else {
                    self.emit_copy(repeat, s - base);
                    repeat = self.rep;
                }
            }
        }

        if next_emit < src.len() {
            self.emit_literals(&src[next_emit..]);
        }
    }

    /// Parses src as parse_block, or with setup B and dt, the long content table, as
    /// parse_block_b does, with class c and table, and also takes entries of pt, keyed as table.
    /// Go's `simdBlockPhrases`.
    pub(super) fn parse_block_phrases<E: Entry>(
        &mut self,
        src: &'a [u8],
        table: &mut [E],
        dt: Option<&[u32]>,
        c: &BClass,
        pt: PhraseTab<'_>,
    ) {
        if self.parse_opts {
            self.parse_block_phrases_with::<E, true>(src, table, dt, c, pt);
        } else {
            self.parse_block_phrases_with::<E, false>(src, table, dt, c, pt);
        }
    }

    /// parse_block_phrases, with the checks of the options (parse_opts) if O.
    ///
    /// Its loads are unchecked as parse_block's and parse_block_b's, and the entries are in src
    /// as parse_fast_phrases says.
    #[inline(never)]
    fn parse_block_phrases_with<E: Entry, const O: bool>(
        &mut self,
        src: &'a [u8],
        table: &mut [E],
        dt: Option<&[u32]>,
        c: &BClass,
        pt: PhraseTab<'_>,
    ) {
        const CHECK_REP: usize = 1;
        let th = Hasher::new(c.hash, c.bits[0]);
        let dt = dt.map(|t| (t, Hasher::of_b(t, B_LONG)));
        let (skip_log, inc) = (c.skip_log as usize, c.inc as usize);
        debug_assert!(inc >= 1 && table.len() == 1 << c.bits[0] && pt.t.len() == table.len());
        let s_limit = src.len() - INPUT_MARGIN;
        let (mut next_emit, mut s, mut repeat) = (self.pos, self.pos.max(1), self.rep);
        // SAFETY: the block from s has more than MIN_SAVING bytes.
        let mut cv = unsafe { load64(src, s) };
        'outer: loop {
            // The slot of the hash of the position where the match was found, and the position.
            let mut candidate;
            let (mut at, mut ps, mut ent, mut e_len) = (usize::MAX, 0, 0, 0);
            loop {
                let next_s = s + ((s - next_emit) >> skip_log) + inc;
                if next_s > s_limit {
                    break 'outer;
                }
                let hash0 = th.hash(cv);
                let hash1 = th.hash(cv >> 8);
                candidate = table[hash0].get();
                let candidate2 = table[hash1].get();
                let p0 = pt.t[hash0];
                table[hash0] = E::new(s);
                table[hash1] = E::new(s + 1);
                let hash2 = th.hash(cv >> 16);

                // SAFETY: s < next_s <= s_limit, and the repeat offset is at most s.
                if (cv >> (CHECK_REP * 8)) as u32 == unsafe { load32(src, s - repeat + CHECK_REP) }
                {
                    let mut base = s + CHECK_REP;
                    let i = base - repeat;
                    // SAFETY: i < base <= s + 1.
                    base -= unsafe { match_back(src, base, i, i.min(base - next_emit)) };
                    let mut candidate = s - repeat + 4 + CHECK_REP;
                    s += 4 + CHECK_REP;
                    while s <= s_limit {
                        // SAFETY: candidate < s <= s_limit.
                        let diff = unsafe { load64(src, s) ^ load64(src, candidate) };
                        if diff != 0 {
                            s += diff.trailing_zeros() as usize >> 3;
                            break;
                        }
                        s += 8;
                        candidate += 8;
                    }
                    if O && s - base < self.min_rep {
                        // The match stays literals (min_match), and the search resumes after it.
                        repeat = self.rep;
                        if s >= s_limit {
                            break 'outer;
                        }
                        // SAFETY: s < s_limit.
                        cv = unsafe { load64(src, s) };
                        continue;
                    }
                    if self.fast::<O>(src, next_emit, base, s, repeat) {
                        self.put_lits(src, next_emit, base - next_emit);
                        let t = 1 | self.put_ll(base - next_emit);
                        if self.put_match(t, repeat, s - base) {
                            self.end_chunk();
                        }
                    } else {
                        self.emit_repeat_lits(&src[next_emit..base], s - base);
                        repeat = self.rep;
                    }
                    next_emit = s;
                    if s >= s_limit {
                        break 'outer;
                    }
                    // SAFETY: s < s_limit.
                    cv = unsafe { load64(src, s) };
                    continue;
                }

                // SAFETY: the tables hold 0, positions of the content or positions below s.
                if cv as u32 == unsafe { load32(src, candidate) } {
                    (ps, at) = (p0, s);
                    break;
                }
                candidate = table[hash2].get();
                // SAFETY: as candidate.
                if (cv >> 8) as u32 == unsafe { load32(src, candidate2) } {
                    table[hash2] = E::new(s + 2);
                    candidate = candidate2;
                    (ps, at) = (pt.t[hash1], s + 1);
                    s += 1;
                    break;
                }
                table[hash2] = E::new(s + 2);
                // SAFETY: as above.
                if (cv >> 16) as u32 == unsafe { load32(src, candidate) } {
                    (ps, at) = (pt.t[hash2], s + 2);
                    s += 2;
                    break;
                }
                if let Some((dt, ch)) = dt {
                    candidate = dt[ch.hash(cv)] as usize;
                    // SAFETY: dt holds positions with 8 bytes of content.
                    if cv as u32 == unsafe { load32(src, candidate) } {
                        (ps, at) = (p0, s);
                        break;
                    }
                    // SAFETY: s + 1 <= next_s <= s_limit.
                    let x = unsafe { load64(src, s + 1) };
                    candidate = dt[ch.hash(x)] as usize;
                    // SAFETY: as candidate above.
                    if x as u32 == unsafe { load32(src, candidate) } {
                        (ps, at) = (pt.t[hash1], s + 1);
                        s += 1;
                        break;
                    }
                }
                let (i, l) = pt.at(src, s, cv, p0);
                if l > entry_cost(s - next_emit, i) {
                    (ent, e_len) = (i, l);
                    break;
                }
                // SAFETY: next_s <= s_limit.
                cv = unsafe { load64(src, next_s) };
                s = next_s;
            }

            if O && e_len == 0 && s - candidate > self.back_ref {
                // The search has put s up to 2 positions on in the table, which would match
                // themselves.
                s += 3;
                if s >= s_limit {
                    break 'outer;
                }
                // SAFETY: s < s_limit.
                cv = unsafe { load64(src, s) };
                continue;
            }
            if e_len == 0 {
                // SAFETY: candidate < s.
                let n = unsafe { match_back(src, s, candidate, candidate.min(s - next_emit)) };
                (candidate, s) = (candidate - n, s - n);
                let base = s;
                let offset = base - candidate;
                s += 4;
                candidate += 4;
                while s + 8 <= src.len() {
                    // SAFETY: candidate < s.
                    let diff = unsafe { load64(src, s) ^ load64(src, candidate) };
                    if diff != 0 {
                        s += diff.trailing_zeros() as usize >> 3;
                        break;
                    }
                    s += 8;
                    candidate += 8;
                }
                if at == base && s - base <= ENTRY_MATCH_MAX {
                    // SAFETY: base < s_limit.
                    let (i, l) = pt.at(src, base, unsafe { load64(src, base) }, ps);
                    if l > 0 && entry_wins(i, l, offset, s - base, false) {
                        (ent, e_len, s) = (i, l, base);
                    }
                }
                if e_len == 0 {
                    repeat = offset;
                    if O && s - base < self.min_match {
                        // The match stays literals (min_match), and the search resumes after it.
                        repeat = self.rep;
                        if s >= s_limit {
                            break 'outer;
                        }
                        // SAFETY: s < s_limit.
                        cv = unsafe { load64(src, s) };
                        continue;
                    }
                    if self.fast::<O>(src, next_emit, base, s, repeat) {
                        let b = self.put_offset(repeat);
                        self.put_bits(b);
                        self.put_lits(src, next_emit, base - next_emit);
                        let t = self.put_ll(base - next_emit);
                        if self.put_match(t, repeat, s - base) {
                            self.end_chunk();
                        }
                    } else {
                        self.emit_copy_lits(&src[next_emit..base], repeat, s - base);
                        repeat = self.rep;
                    }
                }
            }
            if e_len > 0 {
                self.put_entry_lits(src, next_emit, s, ent, e_len);
                s += e_len;
            }

            loop {
                next_emit = s;
                if s >= s_limit {
                    break 'outer;
                }
                // SAFETY: 4 < s < s_limit after a match or an entry; the tables as above.
                let mut x = unsafe { load64(src, s - 2) };
                let m2_hash = th.hash(x);
                x >>= 16;
                let curr_hash = th.hash(x);
                candidate = table[curr_hash].get();
                let p1 = pt.t[curr_hash];
                table[m2_hash] = E::new(s - 2);
                table[curr_hash] = E::new(s);
                // SAFETY: as above.
                let mut hit = x as u32 == unsafe { load32(src, candidate) };
                if !hit && let Some((dt, ch)) = dt {
                    // SAFETY: s < s_limit; dt holds positions of the content, as the tables do.
                    candidate = dt[ch.hash(unsafe { load64(src, s) })] as usize;
                    // SAFETY: as above.
                    hit = x as u32 == unsafe { load32(src, candidate) };
                }
                hit = hit && (!O || s - candidate <= self.back_ref);
                if !hit {
                    // SAFETY: s < s_limit.
                    let (i, l) = pt.at(src, s, unsafe { load64(src, s) }, p1);
                    if l > entry_cost(0, i) {
                        self.put_entry_lits(src, s, s, i, l);
                        s += l;
                        continue;
                    }
                    // SAFETY: s < s_limit, so s + 1 + 8 <= src.len().
                    cv = unsafe { load64(src, s + 1) };
                    s += 1;
                    break;
                }
                let base = s;
                let offset = s - candidate;
                s += 4;
                candidate += 4;
                while s + 8 <= src.len() {
                    // SAFETY: candidate < s.
                    let diff = unsafe { load64(src, s) ^ load64(src, candidate) };
                    if diff != 0 {
                        s += diff.trailing_zeros() as usize >> 3;
                        break;
                    }
                    s += 8;
                    candidate += 8;
                }
                if s - base <= ENTRY_MATCH_MAX {
                    // SAFETY: base < s_limit.
                    let (i, l) = pt.at(src, base, unsafe { load64(src, base) }, p1);
                    if l > 0 && entry_wins(i, l, offset, s - base, false) {
                        self.put_entry_lits(src, base, base, i, l);
                        s = base + l;
                        continue;
                    }
                }
                repeat = offset;
                if O && s - base < self.min_match {
                    // The match stays literals (min_match), and the search resumes after it.
                    repeat = self.rep;
                    if s >= s_limit {
                        break 'outer;
                    }
                    // SAFETY: s < s_limit.
                    cv = unsafe { load64(src, s) };
                    break;
                }
                if self.one_op::<O>(repeat, s - base) {
                    let b = self.put_offset(repeat);
                    self.put_bits(b);
                    if self.put_match(0, repeat, s - base) {
                        self.end_chunk();
                    }
                } else {
                    self.emit_copy(repeat, s - base);
                    repeat = self.rep;
                }
            }
        }

        if next_emit < src.len() {
            self.emit_literals(&src[next_emit..]);
        }
    }

    /// Parses src as parse_better, or with setup B and dts, the long and short content tables,
    /// as parse_better_b does, with class c and the long and short tables, and also takes entries
    /// of pts, keyed as the long and the short table. Go's `simdBetterPhrases`.
    pub(super) fn parse_better_phrases<E: Entry>(
        &mut self,
        src: &'a [u8],
        l_table: &mut [E],
        s_table: &mut [E],
        dts: Option<[&[u32]; 2]>,
        c: &BClass,
        pts: [PhraseTab<'_>; 2],
    ) {
        if self.parse_opts {
            self.parse_better_phrases_with::<E, true>(src, l_table, s_table, dts, c, pts);
        } else {
            self.parse_better_phrases_with::<E, false>(src, l_table, s_table, dts, c, pts);
        }
    }

    /// parse_better_phrases, with the checks of the options (parse_opts) if O.
    ///
    /// Its loads are unchecked as parse_better's and parse_better_b's, and the entries are in src
    /// as parse_fast_phrases says.
    #[inline(never)]
    fn parse_better_phrases_with<E: Entry, const O: bool>(
        &mut self,
        src: &'a [u8],
        l_table: &mut [E],
        s_table: &mut [E],
        dts: Option<[&[u32]; 2]>,
        c: &BClass,
        [pt_l, pt_s]: [PhraseTab<'_>; 2],
    ) {
        const CHECK_REP: usize = 1;
        const WANT_REPEAT_BYTES: usize = 4;
        const REPEAT_MASK: u64 = ((1 << (WANT_REPEAT_BYTES * 8)) - 1) << (8 * CHECK_REP);
        let (lh, sh) = (Hasher::new(c.hash, c.bits[0]), Hasher::new(4, c.bits[1]));
        let dts = dts.map(|[dt, dts]| {
            let (ch, chs) = (Hasher::of_b(dt, B_LONG), Hasher::of_b(dts, B_SHORT));
            ((dt, ch), (dts, chs))
        });
        debug_assert!(pt_l.t.len() == l_table.len() && pt_s.t.len() == s_table.len());
        let s_limit = src.len() - INPUT_MARGIN;
        let (mut next_emit, mut s, mut repeat) = (self.pos, self.pos.max(1), self.rep);
        // SAFETY: the block from s has more than MIN_SAVING bytes.
        let mut cv = unsafe { load64(src, s) };

        let max_off = self.better_max_off(src.len() - self.pos);
        'outer: loop {
            let mut candidate_l;
            let mut next_s;
            let (mut base, mut offset, mut length, mut rep) = (0, 0, 0, false);
            // The positions whose slots of the long and the short table p_l and p_s hold.
            let (mut at_l, mut at_s, mut ent, mut e_len) = (usize::MAX, usize::MAX, 0, 0);
            let (mut p_l, mut p_s);
            loop {
                next_s = s + 100.min(((s - next_emit) >> 7) + 1);
                if next_s > s_limit {
                    break 'outer;
                }
                let mut hash_l = lh.hash(cv);
                let hash_s = sh.hash(cv);
                candidate_l = l_table[hash_l].get();
                let candidate_s = s_table[hash_s].get();
                (p_l, p_s) = (pt_l.t[hash_l], pt_s.t[hash_s]);
                l_table[hash_l] = E::new(s);
                s_table[hash_s] = E::new(s);

                // SAFETY: the tables hold 0, positions of the content or positions below s.
                let val_long = unsafe { load64(src, candidate_l) };
                let val_short = unsafe { load64(src, candidate_s) };
                if cv == val_long {
                    (at_l, at_s) = (s, s);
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
                    (at_l, at_s) = (s, s);
                    break;
                }
                if let Some(((dt, ch), _)) = dts {
                    candidate_l = dt[ch.hash(cv)] as usize;
                    // SAFETY: dt holds positions with 8 bytes of content.
                    if cv as u32 == unsafe { load32(src, candidate_l) } {
                        (at_l, at_s) = (s, s);
                        break;
                    }
                }
                if cv as u32 == val_short as u32 {
                    hash_l = lh.hash(cv >> 8);
                    candidate_l = l_table[hash_l].get();
                    l_table[hash_l] = E::new(s + 1);
                    // SAFETY: as val_long; a position this loop stored is at most s.
                    if (cv >> 8) as u32 == unsafe { load32(src, candidate_l) } {
                        (p_l, at_l) = (pt_l.t[hash_l], s + 1);
                        s += 1;
                        break;
                    }
                    candidate_l = candidate_s;
                    (at_l, at_s) = (s, s);
                    break;
                }
                if let Some((_, (dts, chs))) = dts {
                    candidate_l = dts[chs.hash(cv)] as usize;
                    // SAFETY: dts holds positions with 4 bytes of content.
                    if cv as u32 == unsafe { load32(src, candidate_l) } {
                        (at_l, at_s) = (s, s);
                        break;
                    }
                }
                // The entry that saves the most, the long one on a tie, if it gains after the
                // literals.
                let mut v = 0;
                let (i, l) = pt_l.at(src, s, cv, p_l);
                if l > 0 {
                    (ent, e_len, v) = (i, l, entry_value(i, l));
                }
                let (i, l) = pt_s.at(src, s, cv, p_s);
                if l > 0 && (e_len == 0 || entry_value(i, l) > v) {
                    (ent, e_len) = (i, l);
                }
                if e_len > entry_cost(s - next_emit, ent) {
                    base = s;
                    break;
                }
                e_len = 0;
                // SAFETY: next_s <= s_limit.
                cv = unsafe { load64(src, next_s) };
                s = next_s;
            }

            if e_len == 0 && !rep {
                // SAFETY: candidate_l < s.
                let n = unsafe { match_back(src, s, candidate_l, candidate_l.min(s - next_emit)) };
                (candidate_l, s) = (candidate_l - n, s - n);
                base = s;
                offset = base - candidate_l;
                // SAFETY: as above.
                length = unsafe { match_at(src, base, candidate_l) };
            }
            if e_len == 0 && length <= ENTRY_MATCH_MAX {
                // The long slot first, then the short one if its entry saves more.
                // SAFETY: base < s_limit.
                let (cvb, mut v) = (unsafe { load64(src, base) }, 0);
                if at_l == base {
                    let (i, l) = pt_l.at(src, base, cvb, p_l);
                    if l > 0 {
                        (ent, e_len, v) = (i, l, entry_value(i, l));
                    }
                }
                if at_s == base {
                    let (i, l) = pt_s.at(src, base, cvb, p_s);
                    if l > 0 && (e_len == 0 || entry_value(i, l) > v) {
                        (ent, e_len) = (i, l);
                    }
                }
                if e_len > 0 && !entry_wins(ent, e_len, offset, length, rep) {
                    e_len = 0;
                }
            }
            if e_len > 0 {
                self.put_entry_lits(src, next_emit, base, ent, e_len);
                s = base + e_len;
                rep = false;
            } else {
                // Bail if the match is equal or worse to the encoding.
                if !rep && length <= 5 && offset > max_off[length & 1] && repeat != offset {
                    s = next_s + 1;
                    if s >= s_limit {
                        break 'outer;
                    }
                    // SAFETY: s < s_limit.
                    cv = unsafe { load64(src, s) };
                    continue;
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
            }
            next_emit = s;
            if s >= s_limit {
                break 'outer;
            }

            let (mut index0, mut index1) = (base + 1, s - 2);
            if rep {
                while index0 < index1 {
                    // SAFETY: index0 < index1 < s < s_limit.
                    let (cv0, cv1) = unsafe { (load64(src, index0), load64(src, index1)) };
                    l_table[lh.hash(cv0)] = E::new(index0);
                    s_table[sh.hash(cv0 >> 8)] = E::new(index0 + 1);
                    l_table[lh.hash(cv1)] = E::new(index1);
                    s_table[sh.hash(cv1 >> 8)] = E::new(index1 + 1);
                    index0 += 2;
                    index1 -= 2;
                }
                // SAFETY: s < s_limit.
                cv = unsafe { load64(src, s) };
                continue;
            }

            // SAFETY: index0 = base + 1 and index1 = s - 2 are below s < s_limit.
            let (cv0, cv1) = unsafe { (load64(src, index0), load64(src, index1)) };
            l_table[lh.hash(cv0)] = E::new(index0);
            s_table[sh.hash(cv0 >> 8)] = E::new(index0 + 1);
            l_table[lh.hash(cv1)] = E::new(index1);
            s_table[sh.hash(cv1 >> 8)] = E::new(index1 + 1);
            index0 += 1;
            index1 -= 1;
            // SAFETY: s < s_limit.
            cv = unsafe { load64(src, s) };

            let mut index2 = (index0 + index1 + 1) >> 1;
            while index2 < index1 {
                // SAFETY: index0 <= index2 < index1 < s < s_limit.
                let (cv0, cv2) = unsafe { (load64(src, index0), load64(src, index2)) };
                l_table[lh.hash(cv0)] = E::new(index0);
                l_table[lh.hash(cv2)] = E::new(index2);
                index0 += 2;
                index2 += 2;
            }
        }

        if next_emit < src.len() {
            self.emit_literals(&src[next_emit..]);
        }
    }
}

/// Returns the phrase tables that the parser of level looks entries up in, in blocks of n bytes
/// after c bytes of content, as `parse_phrases` and `parse_dict_b` choose them: the bytes and bits
/// of the hash of the long table, and the bits of the short table, or 0; or `None` at the levels
/// without phrase tables. The dictionary builder fits phrase books to them (Go's `phraseKeyOf`).
pub(crate) fn phrase_keys(level: Level, n: usize, c: usize) -> Option<(u8, u8, u8)> {
    let b = c > 0 && setup_for(level, n) == Setup::B;
    let small = c + n <= 64 << 10;
    let cl = match level {
        Level::SuperFastSimd | Level::SuperFastSimdDelta => return Some((8, 13, 0)),
        Level::FastestSimd | Level::FastestSimdDelta if b => {
            B_CLASSES[B_FASTEST_SIMD][b_class_of(n)]
        }
        Level::FastestSimd | Level::FastestSimdDelta if small => BLOCK_A_64K,
        Level::FastestSimd | Level::FastestSimdDelta => BLOCK_A,
        Level::BalancedSimd | Level::BalancedSimdDelta if b => {
            B_CLASSES[B_BALANCED_SIMD][b_class_of(n)]
        }
        Level::BalancedSimd | Level::BalancedSimdDelta if small => BETTER_A_64K,
        Level::BalancedSimd | Level::BalancedSimdDelta => BETTER_A,
        _ => return None,
    };
    Some((cl.hash, cl.bits[0], cl.bits[1]))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dict::MAX_ENTRY;

    /// No entry can replace a match longer than ENTRY_MATCH_MAX at any offset of a block, which
    /// the parsers don't check, and one can replace a match of that length. Go's
    /// `TestSIMDEntryMatchMax`.
    #[test]
    fn entry_match_max() {
        for rep in [false, true] {
            let mut off = 1;
            while off < crate::block::MAX_BLOCK_SIZE {
                assert!(
                    !entry_wins(0, MAX_ENTRY, off, ENTRY_MATCH_MAX + 1, rep),
                    "offset {off}, repeat {rep}: an entry replaces a match of {} bytes",
                    ENTRY_MATCH_MAX + 1
                );
                off = 2 * off + 1;
            }
        }
        assert!(entry_wins(
            0,
            MAX_ENTRY,
            crate::block::MAX_BLOCK_SIZE - 1,
            ENTRY_MATCH_MAX,
            false
        ));
    }
}
