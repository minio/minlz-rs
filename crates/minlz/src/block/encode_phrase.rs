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

//! Blocks of type 5 (`SPEC_DICT.md` 2.5), which copy entries of the phrase book of a dictionary,
//! Go's `encode_phrase.go`: the emitters and costs that every classic level takes, and the
//! encoders of Fastest and Balanced, which look for entries in the tables of the phrase book that
//! are keyed as their match tables.
//!
//! Go has a variable, `phraseKeys`, for where the fast levels look for entries. These encoders take
//! its defaults, which Go's assembly encoders have too: Fastest checks the slots of every hash it
//! computes, at s, s+1 and s+2, on a miss, and in the loop after a match; Balanced the slots of
//! both its hashes. SuperFast takes no entries, as in Go.

use super::Sink;
use super::emit::{
    emit_copy, emit_copy_lits2, emit_copy_lits3, emit_copy_size, emit_literal, emit_literal_size_n,
    emit_repeat, emit_repeat_size,
};
use super::format::{
    COPY2_LIT_MAX_LEN, MAX_BLOCK_SIZE, MAX_COPY2_LITS, MAX_COPY2_OFFSET, MAX_COPY3_LITS,
    MAX_COPY3_OFFSET, MIN_COPY2_OFFSET, MIN_NON_LITERAL_BLOCK_SIZE, TAG_REPEAT,
};
use super::load_store::{load32, load64};
use super::simd::match_at;
use crate::Level;
use crate::dict::encode::{
    B_BALANCED, B_CLASSES, B_FASTEST, B_LONG, B_SHORT, BClass, BETTER5_GO, BLOCK5_GO, Hasher,
    Setup, b_class_of, b_run, bc, setup_for,
};
use crate::dict::{Dict, PhraseTab};

/// Writes the literals lits and an operation that copies entry idx in a block of type 5, with the
/// literals fused where a form allows, and returns the number of bytes written. Go's `emitEntry`.
pub(super) fn emit_entry(dst: &mut [u8], lits: &[u8], idx: usize) -> usize {
    let ll = lits.len();
    if ll > 0 && ll <= 4 && idx < 1 << 14 {
        if idx < 64 {
            dst[..2].copy_from_slice(&[25 << 3 | TAG_REPEAT, idx as u8 | ((ll - 1) as u8) << 6]);
            dst[2..2 + ll].copy_from_slice(lits);
            return 2 + ll;
        }
        // Ties with the literals and value 26, and decodes faster.
        dst[0] = 27 << 3 | TAG_REPEAT;
        dst[1..3].copy_from_slice(&((idx | (ll - 1) << 14) as u16).to_le_bytes());
        dst[3..3 + ll].copy_from_slice(lits);
        return 3 + ll;
    }
    let d = emit_literal(dst, lits);
    if idx < 256 {
        dst[d..d + 2].copy_from_slice(&[26 << 3 | TAG_REPEAT, idx as u8]);
        return d + 2;
    }
    dst[d] = 28 << 3 | TAG_REPEAT;
    dst[d + 1..d + 3].copy_from_slice(&(idx as u16).to_le_bytes());
    d + 3
}

/// Returns the size of an operation that copies entry idx after ll literals, with the header of
/// the literals but not the literals. Go's `entryCost`.
pub(super) fn entry_cost(ll: usize, idx: usize) -> usize {
    match (ll, idx) {
        (1..=4, ..64) => 2,
        (1..=4, ..0x4000) => 3,
        (_, ..256) => emit_literal_size_n(ll) + 2,
        _ => emit_literal_size_n(ll) + 3,
    }
}

/// [`emit_repeat`] for blocks of type 5, where a repeat of 26-29 bytes takes two
/// (`SPEC_DICT.md` 2.5). A first part of 22 bytes avoids repeats of 1 and 2 bytes. Go's
/// `emitRepeatT5`.
pub(super) fn emit_repeat_t5(dst: &mut [u8], length: usize) -> usize {
    if length.wrapping_sub(26) < 4 {
        dst[..2].copy_from_slice(&[
            21 << 3 | TAG_REPEAT,
            ((length - 23) as u8) << 3 | TAG_REPEAT,
        ]);
        return 2;
    }
    emit_repeat(dst, length)
}

/// [`emit_repeat_size`] for blocks of type 5. Go's `emitRepeatSizeT5`.
pub(super) fn emit_repeat_size_t5(length: usize) -> usize {
    if length.wrapping_sub(26) < 4 {
        return 2;
    }
    emit_repeat_size(length)
}

/// [`emit_copy_lits2`] for blocks of type 5: the repeat that continues a copy of more than
/// [`COPY2_LIT_MAX_LEN`] bytes is one of type 5. Go's `emitCopyLits2T5`.
pub(super) fn emit_copy_lits2_t5(
    dst: &mut [u8],
    lits: &[u8],
    offset: usize,
    length: usize,
) -> usize {
    if length <= COPY2_LIT_MAX_LEN {
        return emit_copy_lits2(dst, lits, offset, length);
    }
    let d = emit_copy_lits2(dst, lits, offset, COPY2_LIT_MAX_LEN);
    d + emit_repeat_t5(&mut dst[d..], length - COPY2_LIT_MAX_LEN)
}

/// Returns the size of a copy of length bytes at offset after ll literals at the fast levels,
/// with the header of the literals but not the literals. Go's `phraseCopyCost`.
pub(super) fn phrase_copy_cost(ll: usize, offset: usize, length: usize) -> usize {
    if ll == 0 {
        emit_copy_size(offset, length)
    } else if ll <= MAX_COPY2_LITS && (MIN_COPY2_OFFSET..=MAX_COPY2_OFFSET).contains(&offset) {
        if length <= COPY2_LIT_MAX_LEN {
            return 3;
        }
        3 + emit_repeat_size_t5(length - COPY2_LIT_MAX_LEN)
    } else if ll <= MAX_COPY3_LITS && offset > MAX_COPY2_OFFSET {
        emit_copy_size(offset, length)
    } else {
        emit_literal_size_n(ll) + emit_copy_size(offset, length)
    }
}

/// Reports whether an entry of n bytes after ll literals gains more than a match of length bytes
/// at offset, as both cost.
#[inline(always)]
fn entry_gains(ll: usize, idx: usize, n: usize, offset: usize, length: usize) -> bool {
    (n as isize - entry_cost(ll, idx) as isize)
        > (length as isize - phrase_copy_cost(ll, offset, length) as isize)
}

/// A class of the encoders of blocks of type 5: the tables and the search of `b`, the margins of
/// the input and of the output, the largest literal header, and the longest step of the search,
/// or 0 for no limit. Go's `dict5Class`.
struct Class5 {
    b: BClass,
    input: usize,
    out: usize,
    lits: usize,
    max_skip: usize,
}

const fn c5(b: BClass, input: usize, out: usize, lits: usize, max_skip: usize) -> Class5 {
    Class5 {
        b,
        input,
        out,
        lits,
        max_skip,
    }
}

/// The classes of the encoders of Fastest and Balanced: setup B for blocks of up to 1K, 4K, 16K
/// and 64K, then setup A for content and block of up to 8M, 2M, 512K and 64K, with the tables of
/// Go's assembly encoders without a dictionary. Go's `dict5Classes`, but for SuperFast.
const CLASSES5: [[Class5; 8]; 2] = [
    [
        c5(B_CLASSES[B_FASTEST][0], 17, 17, 3, 0),
        c5(B_CLASSES[B_FASTEST][1], 17, 17, 3, 0),
        c5(B_CLASSES[B_FASTEST][2], 17, 17, 3, 0),
        c5(B_CLASSES[B_FASTEST][3], 17, 17, 3, 0),
        c5(bc([15, 0], 6, 6, 4), 17, 17, 4, 0),
        c5(bc([15, 0], 6, 6, 4), 17, 17, 4, 0),
        c5(bc([14, 0], 6, 6, 4), 17, 17, 4, 0),
        c5(bc([13, 0], 6, 5, 3), 17, 17, 3, 0),
    ],
    [
        c5(B_CLASSES[B_BALANCED][0], 8, 11, 3, 0),
        c5(B_CLASSES[B_BALANCED][1], 8, 11, 3, 0),
        c5(B_CLASSES[B_BALANCED][2], 8, 11, 3, 0),
        c5(B_CLASSES[B_BALANCED][3], 8, 11, 3, 0),
        c5(bc([17, 14], 7, 8, 1), 17, 17, 4, 100),
        c5(bc([17, 14], 7, 7, 1), 17, 17, 4, 100),
        c5(bc([16, 13], 7, 7, 1), 8, 11, 4, 100),
        c5(bc([15, 12], 6, 6, 1), 8, 11, 3, 0),
    ],
];

/// Returns the class of setup A of blocks of type 5 for n bytes of content and block: 0-3 for up
/// to 8M, 2M, 512K and 64K. Go's `dictClassA5`.
fn class_a5(n: usize) -> usize {
    match n {
        _ if n > 2 << 20 => 0,
        _ if n > 512 << 10 => 1,
        _ if n > 64 << 10 => 2,
        _ => 3,
    }
}

/// Returns the phrase tables that the type 5 encoder of Fastest or Balanced looks entries up in,
/// in blocks of n bytes after c bytes of content, as [`dict5_run`] chooses its class: the bytes and
/// bits of the hash of the long table, and the bits of the short table, or 0. The dictionary
/// builder fits phrase books to them (Go's `phraseKeyOf`).
pub(crate) fn phrase_keys(level: Level, n: usize, c: usize) -> (u8, u8, u8) {
    let l = usize::from(level == Level::Balanced);
    let cl = if setup_for(level, n) == Setup::B {
        &CLASSES5[l][b_class_of(n)]
    } else {
        &CLASSES5[l][4 + class_a5(c + n)]
    };
    (cl.b.hash, cl.b.bits[0], cl.b.bits[1])
}

/// Calls enc with the tables of the type 5 encoder of Fastest or Balanced for buf, the class of
/// [`CLASSES5`], and the content tables dt and dts of setup B, which are `None` with setup A. With
/// setup B, the tables hold the block, else the content too. Go's `dict5Run`.
fn dict5_run(
    d: &Dict,
    level: Level,
    buf: &[u8],
    mut enc: impl FnMut(
        &mut [u32],
        &mut [u32],
        &Class5,
        Option<&[u32]>,
        Option<&[u32]>,
    ) -> (usize, bool),
) -> (usize, bool) {
    let (s0, n) = (d.content_size(), buf.len() - d.content_size());
    if n <= MIN_NON_LITERAL_BLOCK_SIZE {
        return (0, false);
    }
    let (l, b, a) = match level {
        Level::Fastest => (0, B_FASTEST, BLOCK5_GO),
        _ => (1, B_BALANCED, BETTER5_GO),
    };
    let mut r = (0, false);
    let setup = setup_for(level, n);
    if setup != Setup::B {
        let c = class_a5(buf.len());
        d.dict_run(a + c, setup, buf, s0, |w| {
            let (t, t2) = w.u32s();
            r = enc(t, t2, &CLASSES5[l][4 + c], None, None);
            r.0
        });
        return r;
    }
    let c = b_class_of(n);
    let dt = d.b_content(B_LONG);
    let dts = (level == Level::Balanced).then(|| d.b_content(B_SHORT));
    b_run(b, c, |t| {
        let cl = &CLASSES5[l][c];
        let (t, t2) = t.split_at_mut(1 << cl.b.bits[0]);
        r = enc(t, t2, cl, Some(dt), dts);
        r.0
    });
    r
}

/// Encodes the block after the content in buf at Fastest as a block of type 5, and reports whether
/// it has entries, which S gets. Go's `encodeBlockGo5`.
pub(super) fn encode_block5<S: Sink>(dst: &mut [u8], buf: &[u8], d: &Dict) -> (usize, bool) {
    let (s0, r0, p) = (
        d.content_size(),
        d.repeat(),
        d.phrases().expect("a phrase book"),
    );
    dict5_run(d, Level::Fastest, buf, |t, _, c, dt, _| {
        let pt = p.key_tab(c.b.hash, c.b.bits[0]);
        encode_block_dict5::<S>(dst, buf, t, dt, c, s0, r0, pt)
    })
}

/// Encodes the block after the content in buf at Balanced as a block of type 5, and reports
/// whether it has entries, which S gets with the copies. Go's `encodeBetterGo5`.
pub(super) fn encode_better5<S: Sink>(dst: &mut [u8], buf: &[u8], d: &Dict) -> (usize, bool) {
    let (s0, r0, p) = (
        d.content_size(),
        d.repeat(),
        d.phrases().expect("a phrase book"),
    );
    dict5_run(d, Level::Balanced, buf, |l, s, c, dt, dts| {
        let (pt_l, pt_s) = (p.key_tab(c.b.hash, c.b.bits[0]), p.key_tab(4, c.b.bits[1]));
        encode_better_block_dict5::<S>(dst, buf, l, s, dt, dts, c, s0, r0, pt_l, pt_s)
    })
}

/// No position: where the search found no slot of the phrase table.
const NONE: usize = usize::MAX;

/// Encodes a block of type 5 at Fastest with class c and table, which holds the positions of the
/// block with setup B, and dt those of the content, or with setup A (dt `None`) those of the
/// content too. A match that starts where the search found it is checked against the slot of pt
/// of the hash there, and a match of the loop after a match against the slot of its hash; a miss
/// takes the entry of the slot of s, and one of the loop after a match that of its slot, if they
/// gain. An entry replaces a match where it gains more, as [`phrase_copy_cost`] counts. Go's
/// `encodeBlockDict5`.
#[allow(clippy::too_many_arguments)]
#[inline(never)]
fn encode_block_dict5<S: Sink>(
    dst: &mut [u8],
    src: &[u8],
    table: &mut [u32],
    dt: Option<&[u32]>,
    c: &Class5,
    s0: usize,
    r0: usize,
    pt: PhraseTab<'_>,
) -> (usize, bool) {
    let th = Hasher::new(c.b.hash, c.b.bits[0]);
    let ch = Hasher::of_b(dt.unwrap_or_default(), B_LONG);
    let (skip_log, inc, lit_max) = (c.b.skip_log as u32 & 31, c.b.inc as usize, c.lits);
    // The block has more than MIN_NON_LITERAL_BLOCK_SIZE bytes, so s_limit is at least s0.
    let s_limit = src.len() - c.input;
    let n = src.len() - s0;
    // Every path fails a check of a limit of 0.
    let dst_limit = n - c.out - (n >> 5);
    let (mut next_emit, mut s, mut repeat) = (s0, s0.max(1), r0);
    let (mut d, mut ents) = (0, false);
    // The loads are at most at s + 2 + 8 < s_limit + input = src.len(), of positions before s,
    // or of positions of the content with 8 bytes in it.
    'outer: loop {
        let mut candidate;
        let (mut at, mut ent, mut e_len, mut ps) = (NONE, 0, 0, 0);
        loop {
            let next_s = s + ((s - next_emit) >> skip_log) + inc;
            if next_s >= s_limit {
                break 'outer;
            }
            // Go's assembly of blocks over 2 MiB replaces candidates that a copy can't reach by
            // the furthest it can.
            let min_pos = (s + 2).saturating_sub(MAX_COPY3_OFFSET);
            // SAFETY: s < s_limit.
            let cv = unsafe { load64(src, s) };
            let (h0, h1) = (th.hash(cv), th.hash(cv >> 8));
            candidate = (table[h0] as usize).max(min_pos);
            let candidate2 = (table[h1] as usize).max(min_pos);
            let p0 = pt.t[h0];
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
                if d + base - next_emit + lit_max >= dst_limit {
                    return (0, false);
                }
                d += emit_literal(&mut dst[d..], &src[next_emit..base]);
                s += 5;
                // SAFETY: repeat ≥ 1, and s < s_limit + 5.
                s += unsafe { match_at(src, s, s - repeat) };
                d += emit_repeat_t5(&mut dst[d..], s - base);
                next_emit = s;
                continue;
            }
            // SAFETY: the tables hold 0 or positions before s.
            if cv as u32 == unsafe { load32(src, candidate) } {
                (ps, at) = (p0, s);
                break;
            }
            candidate = (table[h2] as usize).max(min_pos);
            // SAFETY: as above.
            if (cv >> 8) as u32 == unsafe { load32(src, candidate2) } {
                table[h2] = (s + 2) as u32;
                candidate = candidate2;
                (ps, at) = (pt.t[h1], s + 1);
                s += 1;
                break;
            }
            table[h2] = (s + 2) as u32;
            // SAFETY: as above.
            if (cv >> 16) as u32 == unsafe { load32(src, candidate) } {
                (ps, at) = (pt.t[h2], s + 2);
                s += 2;
                break;
            }
            if let Some(dt) = dt {
                candidate = dt[ch.hash(cv)] as usize;
                // SAFETY: dt holds positions with 8 bytes of content.
                if cv as u32 == unsafe { load32(src, candidate) } {
                    (ps, at) = (p0, s);
                    break;
                }
                // SAFETY: as cv.
                let cv1 = unsafe { load64(src, s + 1) };
                candidate = dt[ch.hash(cv1)] as usize;
                // SAFETY: as above.
                if cv1 as u32 == unsafe { load32(src, candidate) } {
                    (ps, at) = (pt.t[h1], s + 1);
                    s += 1;
                    break;
                }
            }
            let (e, l) = pt.at(src, s, cv, p0);
            if l > entry_cost(s - next_emit, e) {
                (ent, e_len) = (e, l);
                break;
            }
            s = next_s;
        }

        if e_len == 0 {
            while candidate > 0 && s > next_emit && src[candidate - 1] == src[s - 1] {
                candidate -= 1;
                s -= 1;
            }
            if d >= dst_limit {
                return (0, false);
            }
            let base = s;
            let offset = base - candidate;
            // SAFETY: candidate < s, and the 4 bytes at s match.
            s += 4 + unsafe { match_at(src, s + 4, candidate + 4) };
            let (length, ll) = (s - base, base - next_emit);
            if at == base {
                // SAFETY: base < s_limit.
                let (e, l) = pt.at(src, base, unsafe { load64(src, base) }, ps);
                if l > 0 && entry_gains(ll, e, l, offset, length) {
                    (ent, e_len, s) = (e, l, base);
                }
            }
            if e_len == 0 {
                repeat = offset;
                let lits = &src[next_emit..base];
                if ll == 0 {
                    d += emit_copy(&mut dst[d..], offset, length);
                } else if ll <= MAX_COPY3_LITS && offset >= MIN_COPY2_OFFSET {
                    if offset > MAX_COPY2_OFFSET {
                        d += emit_copy_lits3(&mut dst[d..], lits, offset, length);
                    } else {
                        d += emit_copy_lits2_t5(&mut dst[d..], lits, offset, length);
                    }
                } else {
                    if d + ll + lit_max >= dst_limit {
                        return (0, false);
                    }
                    d += emit_literal(&mut dst[d..], lits);
                    d += emit_copy(&mut dst[d..], offset, length);
                }
            }
        }
        if e_len > 0 {
            if d + s - next_emit + lit_max >= dst_limit {
                return (0, false);
            }
            d += emit_entry(&mut dst[d..], &src[next_emit..s], ent);
            s += e_len;
            ents = true;
            if S::ON {
                S::entry(ent);
            }
        }
        next_emit = s;

        loop {
            if s >= s_limit {
                break 'outer;
            }
            if d >= dst_limit {
                return (0, false);
            }
            // SAFETY: 2 ≤ s < s_limit after a match or an entry.
            let (x, cv) = unsafe { (load64(src, s - 2), load64(src, s)) };
            let h1 = th.hash(cv);
            candidate = table[h1] as usize;
            let p1 = pt.t[h1];
            table[th.hash(x)] = (s - 2) as u32;
            table[h1] = s as u32;
            let base = s;
            s += 1;
            // SAFETY: the tables hold 0 or positions before base.
            let mut hit = candidate + MAX_COPY3_OFFSET > base
                && cv as u32 == unsafe { load32(src, candidate) };
            if !hit && let Some(dt) = dt {
                candidate = dt[ch.hash(cv)] as usize;
                // SAFETY: dt holds positions with 8 bytes of content.
                hit = cv as u32 == unsafe { load32(src, candidate) };
            }
            let (e, l) = pt.at(src, base, cv, p1);
            if !hit {
                if l > entry_cost(0, e) {
                    if d + lit_max >= dst_limit {
                        return (0, false);
                    }
                    d += emit_entry(&mut dst[d..], &[], e);
                    s = base + l;
                    ents = true;
                    if S::ON {
                        S::entry(e);
                    }
                    next_emit = s;
                    continue;
                }
                break;
            }
            let offset = base - candidate;
            // SAFETY: candidate < base, and the 4 bytes at base match.
            s = base + 4 + unsafe { match_at(src, base + 4, candidate + 4) };
            if l > 0 && entry_gains(0, e, l, offset, s - base) {
                if d + lit_max >= dst_limit {
                    return (0, false);
                }
                d += emit_entry(&mut dst[d..], &[], e);
                s = base + l;
                ents = true;
                if S::ON {
                    S::entry(e);
                }
                next_emit = s;
                continue;
            }
            repeat = offset;
            d += emit_copy(&mut dst[d..], offset, s - base);
            next_emit = s;
        }
    }

    if next_emit < src.len() {
        if d + src.len() - next_emit + lit_max >= dst_limit {
            return (0, false);
        }
        d += emit_literal(&mut dst[d..], &src[next_emit..]);
    }
    (d, ents)
}

/// Encodes a block of type 5 at Balanced with class c and the long and short tables of the block:
/// with setup B, they are cleared and dt and dts hold the positions of the content, with setup
/// A, they hold them and dt and dts are `None`. A match that starts where the search found it is
/// checked against the slots of `pt_l` and `pt_s`, keyed as the long and the short table, of the
/// hashes there, and a miss takes the entry of the slots of s that gains most, if it gains. An
/// entry replaces a match where it gains more, as [`phrase_copy_cost`] counts. Go's
/// `encodeBetterBlockDict5`.
#[allow(clippy::too_many_arguments)]
#[inline(never)]
fn encode_better_block_dict5<S: Sink>(
    dst: &mut [u8],
    src: &[u8],
    l_table: &mut [u32],
    s_table: &mut [u32],
    dt: Option<&[u32]>,
    dts: Option<&[u32]>,
    c: &Class5,
    s0: usize,
    r0: usize,
    pt_l: PhraseTab<'_>,
    pt_s: PhraseTab<'_>,
) -> (usize, bool) {
    // The repeat is checked at s+1, for 4 bytes.
    const REPEAT_MASK: u64 = 0xffff_ffff << 8;
    let (lh, sh) = (
        Hasher::new(c.b.hash, c.b.bits[0]),
        Hasher::new(4, c.b.bits[1]),
    );
    let ch = Hasher::of_b(dt.unwrap_or_default(), B_LONG);
    let chs = Hasher::of_b(dts.unwrap_or_default(), B_SHORT);
    let (skip_log, lit_max) = (c.b.skip_log as u32 & 31, c.lits);
    let max_skip = if c.max_skip == 0 {
        MAX_BLOCK_SIZE
    } else {
        c.max_skip
    };
    let s_limit = src.len() - c.input;
    let n = src.len() - s0;
    // Positive, as n > 16.
    let dst_limit = n - c.out - (n >> 5);
    let (mut next_emit, mut s, mut repeat) = (s0, s0.max(1), r0);
    let (mut d, mut ents) = (0, false);
    // The loads are of positions before s_limit ≤ src.len() - 8: those of the tables before s, or
    // of the content with 4 or 8 bytes in it.
    'outer: loop {
        let (mut candidate, mut next_s, mut p_l, mut p_s);
        let (mut at_l, mut at_s, mut ent, mut e_len) = (NONE, NONE, 0, 0);
        loop {
            next_s = s + (((s - next_emit) >> skip_log) + 1).min(max_skip);
            if next_s >= s_limit {
                break 'outer;
            }
            // Go's assembly of blocks over 2 MiB replaces candidates that a copy can't reach by
            // the furthest it can.
            let min_pos = (s + 2).saturating_sub(MAX_COPY3_OFFSET);
            // SAFETY: s < s_limit.
            let cv = unsafe { load64(src, s) };
            let (hl, hs) = (lh.hash(cv), sh.hash(cv));
            candidate = (l_table[hl] as usize).max(min_pos);
            let candidate_s = (s_table[hs] as usize).max(min_pos);
            (p_l, p_s) = (pt_l.t[hl], pt_s.t[hs]);
            (l_table[hl], s_table[hs]) = (s as u32, s as u32);
            // SAFETY: the tables hold 0 or positions before s.
            let long_val = unsafe { load64(src, candidate) };
            if long_val == cv {
                (at_l, at_s) = (s, s);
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
                if d + base - next_emit + lit_max >= dst_limit {
                    return (0, false);
                }
                d += emit_literal(&mut dst[d..], &src[next_emit..base]);
                s += 5;
                // SAFETY: repeat ≥ 1, and s < s_limit + 5.
                s += unsafe { match_at(src, s, s - repeat) };
                d += emit_repeat_t5(&mut dst[d..], s - base);
                if S::ON {
                    S::copy(base - s0, s - base, repeat, true);
                }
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
                (at_l, at_s) = (s, s);
                break;
            }
            if let Some(dt) = dt {
                candidate = dt[ch.hash(cv)] as usize;
                // SAFETY: dt holds positions with 8 bytes of content.
                if cv as u32 == unsafe { load32(src, candidate) } {
                    (at_l, at_s) = (s, s);
                    break;
                }
            }
            // SAFETY: as candidate.
            if cv as u32 == unsafe { load32(src, candidate_s) } {
                // A long match at s+1 goes first.
                let h = lh.hash(cv >> 8);
                candidate = (l_table[h] as usize).max(min_pos);
                l_table[h] = (s + 1) as u32;
                // SAFETY: as candidate.
                if (cv >> 8) as u32 == unsafe { load32(src, candidate) } {
                    (p_l, at_l) = (pt_l.t[h], s + 1);
                    s += 1;
                    break;
                }
                candidate = candidate_s;
                (at_l, at_s) = (s, s);
                break;
            }
            if let Some(dts) = dts {
                candidate = dts[chs.hash(cv)] as usize;
                // SAFETY: dts holds positions with 4 bytes of content.
                if cv as u32 == unsafe { load32(src, candidate) } {
                    (at_l, at_s) = (s, s);
                    break;
                }
            }
            let ll = s - next_emit;
            let (e, l) = pt_l.at(src, s, cv, p_l);
            if l > entry_cost(ll, e) {
                (ent, e_len) = (e, l);
            }
            let (e, l) = pt_s.at(src, s, cv, p_s);
            if l > entry_cost(ll, e)
                && (e_len == 0
                    || l as isize - entry_cost(ll, e) as isize
                        > e_len as isize - entry_cost(ll, ent) as isize)
            {
                (ent, e_len) = (e, l);
            }
            if e_len > 0 {
                break;
            }
            s = next_s;
        }

        let mut base = s;
        if e_len == 0 {
            while candidate > 0 && s > next_emit && src[candidate - 1] == src[s - 1] {
                candidate -= 1;
                s -= 1;
            }
            if d + s - next_emit + lit_max >= dst_limit {
                return (0, false);
            }
            base = s;
            // SAFETY: candidate < s, and the 4 bytes at s match.
            let length = 4 + unsafe { match_at(src, s + 4, candidate + 4) };
            let offset = base - candidate;
            // A match of 4 bytes at a copy3 offset saves nothing, unless it is a repeat.
            if length == 4 && offset > MAX_COPY2_OFFSET && offset != repeat {
                s = next_s + 1;
                continue;
            }
            let ll = base - next_emit;
            // The long slot first, then the short one if its entry gains more.
            let mut gain = 0;
            // SAFETY: base < s_limit.
            let cvb = unsafe { load64(src, base) };
            if at_l == base {
                let (e, l) = pt_l.at(src, base, cvb, p_l);
                if l > 0 {
                    (ent, e_len, gain) = (e, l, l as isize - entry_cost(ll, e) as isize);
                }
            }
            if at_s == base {
                let (e, l) = pt_s.at(src, base, cvb, p_s);
                if l > 0 && (e_len == 0 || l as isize - entry_cost(ll, e) as isize > gain) {
                    (ent, e_len, gain) = (e, l, l as isize - entry_cost(ll, e) as isize);
                }
            }
            if e_len > 0 && gain <= length as isize - phrase_copy_cost(ll, offset, length) as isize
            {
                e_len = 0;
            }
            if e_len == 0 {
                repeat = offset;
                s = base + length;
                let lits = &src[next_emit..base];
                if ll == 0 {
                    d += emit_copy(&mut dst[d..], offset, length);
                } else if offset < MIN_COPY2_OFFSET
                    || ll > MAX_COPY2_LITS
                    || offset > MAX_COPY2_OFFSET && ll > MAX_COPY3_LITS
                {
                    d += emit_literal(&mut dst[d..], lits);
                    d += emit_copy(&mut dst[d..], offset, length);
                } else if offset > MAX_COPY2_OFFSET {
                    d += emit_copy_lits3(&mut dst[d..], lits, offset, length);
                } else {
                    d += emit_copy_lits2_t5(&mut dst[d..], lits, offset, length);
                }
                if S::ON {
                    S::copy(base - s0, length, offset, false);
                }
            }
        }
        if e_len > 0 {
            if d + base - next_emit + lit_max >= dst_limit {
                return (0, false);
            }
            d += emit_entry(&mut dst[d..], &src[next_emit..base], ent);
            s = base + e_len;
            ents = true;
            if S::ON {
                S::entry(ent);
            }
        }
        next_emit = s;
        if s >= s_limit {
            break 'outer;
        }
        if d >= dst_limit {
            return (0, false);
        }
        // The two ends of the match or entry, then every other position from base+2 and from the
        // middle in the long table.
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

    if d + src.len() - next_emit + lit_max >= dst_limit {
        return (0, false);
    }
    (d + emit_literal(&mut dst[d..], &src[next_emit..]), ents)
}
