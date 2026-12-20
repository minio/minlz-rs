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

//! L3 / Smallest encoder.
//!
//! Port of `encode_l3.go:encodeBlockBest`.  Multi-candidate search with
//! encoded-size scoring.  Two hash tables (20-bit long, 18-bit short),
//! each slot storing two candidates (current + previous) packed into a
//! `u64`. Blocks after the content of a dictionary start with tables that hold it, and with a
//! phrase book are of type 5: they also take its entries at s, s+1 and s+2.

use super::Sink;
use super::emit::{
    emit_copy, emit_copy_lits2, emit_copy_lits3, emit_copy_size, emit_literal, emit_literal_size_n,
    emit_repeat, emit_repeat_size, encode_copy2,
};
use super::encode_phrase::{emit_entry, emit_repeat_t5, entry_cost};
use super::format::{
    COPY2_LIT_MAX_LEN, MAX_COPY1_OFFSET, MAX_COPY2_LITS, MAX_COPY2_OFFSET, MAX_COPY3_LITS,
    MAX_COPY3_OFFSET, MIN_NON_LITERAL_BLOCK_SIZE,
};
use super::hash::{hash4, hash8};
use super::load_store::{load32, load64};
use super::table_pool::{self, U64_18, U64_20};
use crate::dict::PhraseChains;
use crate::dict::encode::{BEST, Setup, Work, setup_for};
use crate::{Dict, Level};

const INPUT_MARGIN_L3: usize = 8 + 2;
const L_TABLE_BITS: u32 = 20;
const L_TABLE_SIZE: usize = 1 << L_TABLE_BITS;
const S_TABLE_BITS: u32 = 18;
const S_TABLE_SIZE: usize = 1 << S_TABLE_BITS;
const MAX_SKIP: usize = 64;
/// The largest block whose table slots put_tables clears one by one, Go's `bestRehashMax`.
pub(crate) const REHASH_MAX: usize = 512 << 10;

/// Returns clean hash tables for the Smallest encoders, Go's `getBestTables`.
pub(super) fn get_tables() -> (Box<[u64; L_TABLE_SIZE]>, Box<[u64; S_TABLE_SIZE]>) {
    (
        table_pool::get_clean(&U64_20),
        table_pool::get_clean(&U64_18),
    )
}

/// Clears the tables that encoded src and returns them to their pools, Go's `putBestTables`.
/// The encoders only write the slots of positions in src: on small blocks zeroing those is much
/// faster than clearing 10 MiB.
pub(super) fn put_tables(
    mut l: Box<[u64; L_TABLE_SIZE]>,
    mut s: Box<[u64; S_TABLE_SIZE]>,
    src: &[u8],
) {
    if src.len() <= REHASH_MAX {
        for i in 0..src.len().saturating_sub(7) {
            // SAFETY: i + 8 <= src.len().
            let cv = unsafe { load64(src, i) };
            l[hash8(cv, L_TABLE_BITS) as usize] = 0;
            s[hash4(cv, S_TABLE_BITS) as usize] = 0;
        }
    } else {
        l.fill(0);
        s.fill(0);
    }
    table_pool::put(&U64_20, l);
    table_pool::put(&U64_18, s);
}

#[inline(always)]
fn get_cur(x: u64) -> usize {
    (x & 0xffff_ffff) as usize
}

#[inline(always)]
fn get_prev(x: u64) -> usize {
    (x >> 32) as usize
}

#[inline(always)]
fn pack_entry(new_cur: usize, prev_entry: u64) -> u64 {
    // New "current" goes in the low 32 bits, the previous "current" gets
    // shifted into the high 32 bits.  Matches Go: `uint64(s) | cand << 32`.
    (new_cur as u64) | (prev_entry << 32)
}

#[derive(Clone, Copy, Default)]
struct Match {
    offset: usize,
    s: usize,
    length: usize,
    score: i64,
    rep: bool,
    nextrep: bool,
    /// The number + 1 of an entry of the phrase book, which is the match, or 0.
    ent: u32,
}

/// Entry point.
pub(super) fn encode_block(dst: &mut [u8], src: &[u8]) -> usize {
    if src.len() < MIN_NON_LITERAL_BLOCK_SIZE {
        return 0;
    }
    // The SIMD Smallest parser shares the tables (Go's encBestLPool and encBestSPool).
    let (mut l_table, mut s_table) = get_tables();
    let (n, _) = inner::<false, ()>(dst, src, &mut l_table, &mut s_table, 0, 1, None);
    put_tables(l_table, s_table, src);
    n
}

/// Encodes the block after the content in buf, as a block of type 5 if d has a phrase book, and
/// reports whether it has entries, which S gets with the copies. Go's `(d *Dict)
/// encodeBlockBest` and `bestRun`.
pub(super) fn encode_dict<S: Sink>(dst: &mut [u8], buf: &[u8], d: &Dict) -> (usize, bool) {
    let (s0, r0) = (d.content_size(), d.repeat());
    if buf.len() - s0 < MIN_NON_LITERAL_BLOCK_SIZE {
        return (0, false);
    }
    let ph = d.phrases().map(|p| p.chains());
    let setup = setup_for(Level::Smallest, buf.len() - s0);
    let mut ents = false;
    let n = best_run(d, setup, buf, |l, s| {
        let r = match ph {
            Some(_) => inner::<true, S>(dst, buf, l, s, s0, r0, ph),
            None => inner::<false, S>(dst, buf, l, s, s0, r0, None),
        };
        ents = r.1;
        r.0
    });
    (n, ents)
}

/// Calls enc with tables of the Smallest encoders that hold the content of d before its block in
/// buf, as setup says, and returns its result. Go's `bestRun`.
pub(crate) fn best_run(
    d: &Dict,
    setup: Setup,
    buf: &[u8],
    enc: impl FnOnce(&mut [u64; L_TABLE_SIZE], &mut [u64; S_TABLE_SIZE]) -> usize,
) -> usize {
    let s0 = d.content_size();
    if setup == Setup::F {
        return d.dict_run(BEST, setup, buf, s0, |w| {
            let (l, s) = w.u64x2();
            enc(l, s)
        });
    }
    // The clean tables of the level hold 10 MiB, which put_tables cleans after the block, content
    // included.
    let (l, s) = get_tables();
    let mut w = Work::of_u64(l, s);
    d.dict_prepare(BEST, setup, &mut w, true, buf, s0);
    let (l, s) = w.u64x2();
    let n = enc(l, s);
    let (l, s) = w.into_u64();
    put_tables(l, s, buf);
    n
}

/// Encodes `src[s0..]` after the content of a dictionary, `src[..s0]`, starting with repeat offset
/// r0. The tables hold positions of the content, or are clean for s0 = 0. With T5 and the index ph
/// of a phrase book, it encodes a block of type 5, and reports whether it has entries. S gets the
/// entries and the copies.
// Not inlined into the callers that own pooled tables or a dictionary's, whose drops the panic
// paths need (see encode_l2). T5 keeps the encoder without entries as it was.
#[inline(never)]
fn inner<const T5: bool, S: Sink>(
    dst: &mut [u8],
    src: &[u8],
    l_table: &mut [u64; L_TABLE_SIZE],
    s_table: &mut [u64; S_TABLE_SIZE],
    s0: usize,
    r0: usize,
    ph: Option<PhraseChains<'_>>,
) -> (usize, bool) {
    let ph = if T5 { ph } else { None };
    let mut ents = false;
    let s_limit = src.len() - INPUT_MARGIN_L3;
    let dst_limit = src.len() - s0 - 5;

    let mut next_emit: usize = s0;
    let mut s: usize = s0.max(1);
    let mut repeat: usize = r0;
    // SAFETY: the block after s0 has at least MIN_NON_LITERAL_BLOCK_SIZE = 16 bytes.
    let mut cv = unsafe { load64(src, s) };
    let mut d: usize = 0;

    'outer: loop {
        let mut best = Match::default();
        loop {
            // Next position to skip to if we find no match.
            let step = (s - next_emit) >> 8;
            let next_s = if step + 1 > MAX_SKIP {
                s + MAX_SKIP
            } else {
                s + step + 1
            };
            if next_s > s_limit {
                break 'outer;
            }

            let hash_l = hash8(cv, L_TABLE_BITS) as usize;
            let hash_s = hash4(cv, S_TABLE_BITS) as usize;
            let cand_l_entry = l_table[hash_l];
            let cand_s_entry = s_table[hash_s];

            // Search at primary candidates.
            if s > 0 {
                best = best_of(
                    best,
                    match_at(
                        src,
                        get_cur(cand_l_entry),
                        s,
                        cv as u32,
                        &best,
                        next_emit,
                        s_limit,
                    ),
                );
                best = best_of(
                    best,
                    match_at(
                        src,
                        get_prev(cand_l_entry),
                        s,
                        cv as u32,
                        &best,
                        next_emit,
                        s_limit,
                    ),
                );
                best = best_of(
                    best,
                    match_at(
                        src,
                        get_cur(cand_s_entry),
                        s,
                        cv as u32,
                        &best,
                        next_emit,
                        s_limit,
                    ),
                );
                best = best_of(
                    best,
                    match_at(
                        src,
                        get_prev(cand_s_entry),
                        s,
                        cv as u32,
                        &best,
                        next_emit,
                        s_limit,
                    ),
                );
            }

            // Repeat-style matches at s and s+1.
            if repeat > 0 && s >= repeat {
                best = best_of(
                    best,
                    match_at_repeat(src, s - repeat, s, cv as u32, &best, next_emit, s_limit, T5),
                );
                if s + 1 >= repeat && s < s_limit {
                    best = best_of(
                        best,
                        match_at_repeat(
                            src,
                            s + 1 - repeat,
                            s + 1,
                            (cv >> 8) as u32,
                            &best,
                            next_emit,
                            s_limit,
                            T5,
                        ),
                    );
                }
            }
            if let Some(ph) = ph {
                if s == 1 && s0 == 0 {
                    // Copies start at 1, but an entry can start a block without content.
                    ent_at(src, ph, 0, next_emit, &mut best);
                }
                ent_at(src, ph, s, next_emit, &mut best);
            }

            if best.length > 0 {
                if let Some(ph) = ph {
                    ent_at(src, ph, s + 1, next_emit, &mut best);
                    ent_at(src, ph, s + 2, next_emit, &mut best);
                }
                // Look at s+1, s+2 candidates.
                let s_fwd1 = s + 1;
                if s_fwd1 + 8 <= src.len() {
                    let hash_s1 = hash4(cv >> 8, S_TABLE_BITS) as usize;
                    let next_short = s_table[hash_s1];
                    // SAFETY: s_fwd1 + 8 ≤ src.len() (checked above).
                    let cv1 = unsafe { load64(src, s_fwd1) };
                    let hash_l1 = hash8(cv1, L_TABLE_BITS) as usize;
                    let next_long = l_table[hash_l1];
                    best = best_of(
                        best,
                        match_at(
                            src,
                            get_cur(next_short),
                            s_fwd1,
                            cv1 as u32,
                            &best,
                            next_emit,
                            s_limit,
                        ),
                    );
                    best = best_of(
                        best,
                        match_at(
                            src,
                            get_prev(next_short),
                            s_fwd1,
                            cv1 as u32,
                            &best,
                            next_emit,
                            s_limit,
                        ),
                    );
                    best = best_of(
                        best,
                        match_at(
                            src,
                            get_cur(next_long),
                            s_fwd1,
                            cv1 as u32,
                            &best,
                            next_emit,
                            s_limit,
                        ),
                    );
                    best = best_of(
                        best,
                        match_at(
                            src,
                            get_prev(next_long),
                            s_fwd1,
                            cv1 as u32,
                            &best,
                            next_emit,
                            s_limit,
                        ),
                    );

                    let s_fwd2 = s + 2;
                    if s_fwd2 + 8 <= src.len() {
                        // SAFETY: s_fwd2 + 8 ≤ src.len().
                        let cv2 = unsafe { load64(src, s_fwd2) };
                        let hash_l2 = hash8(cv2, L_TABLE_BITS) as usize;
                        let next_long2 = l_table[hash_l2];
                        if repeat > 0 && s_fwd2 >= repeat {
                            best = best_of(
                                best,
                                match_at_repeat(
                                    src,
                                    s_fwd2 - repeat,
                                    s_fwd2,
                                    cv2 as u32,
                                    &best,
                                    next_emit,
                                    s_limit,
                                    T5,
                                ),
                            );
                        }
                        let hash_s2 = hash4(cv2, S_TABLE_BITS) as usize;
                        let next_short2 = s_table[hash_s2];
                        best = best_of(
                            best,
                            match_at(
                                src,
                                get_cur(next_short2),
                                s_fwd2,
                                cv2 as u32,
                                &best,
                                next_emit,
                                s_limit,
                            ),
                        );
                        best = best_of(
                            best,
                            match_at(
                                src,
                                get_prev(next_short2),
                                s_fwd2,
                                cv2 as u32,
                                &best,
                                next_emit,
                                s_limit,
                            ),
                        );
                        best = best_of(
                            best,
                            match_at(
                                src,
                                get_cur(next_long2),
                                s_fwd2,
                                cv2 as u32,
                                &best,
                                next_emit,
                                s_limit,
                            ),
                        );
                        best = best_of(
                            best,
                            match_at(
                                src,
                                get_prev(next_long2),
                                s_fwd2,
                                cv2 as u32,
                                &best,
                                next_emit,
                                s_limit,
                            ),
                        );
                    }
                }

                // Search for a match starting near the end of the current
                // best match — gives small extra savings on very repetitive
                // inputs.  See Go's "skipBeginning / skipEnd" block.
                const SKIP_BEGIN: usize = 2;
                const SKIP_END: usize = 1;
                let s_at = best.s + best.length - SKIP_END;
                if s_at < s_limit {
                    let s_back = best.s + SKIP_BEGIN - SKIP_END;
                    let back_l = best.length - SKIP_BEGIN;
                    if s_back + 8 <= src.len() && s_at + 8 <= src.len() {
                        // SAFETY: indices checked above.
                        let cv_back = unsafe { load64(src, s_back) };
                        let cv_at = unsafe { load64(src, s_at) };
                        let h_l = hash8(cv_at, L_TABLE_BITS) as usize;
                        let next = l_table[h_l];
                        if let Some(check_at) = get_cur(next).checked_sub(back_l)
                            && check_at > 0
                        {
                            best = best_of(
                                best,
                                match_at(
                                    src,
                                    check_at,
                                    s_back,
                                    cv_back as u32,
                                    &best,
                                    next_emit,
                                    s_limit,
                                ),
                            );
                        }
                        if let Some(check_at) = get_prev(next).checked_sub(back_l)
                            && check_at > 0
                        {
                            best = best_of(
                                best,
                                match_at(
                                    src,
                                    check_at,
                                    s_back,
                                    cv_back as u32,
                                    &best,
                                    next_emit,
                                    s_limit,
                                ),
                            );
                        }
                        let h_s = hash4(cv_at, S_TABLE_BITS) as usize;
                        let next_s_tbl = s_table[h_s];
                        if let Some(check_at) = get_cur(next_s_tbl).checked_sub(back_l)
                            && check_at > 0
                        {
                            best = best_of(
                                best,
                                match_at(
                                    src,
                                    check_at,
                                    s_back,
                                    cv_back as u32,
                                    &best,
                                    next_emit,
                                    s_limit,
                                ),
                            );
                        }
                        if let Some(check_at) = get_prev(next_s_tbl).checked_sub(back_l)
                            && check_at > 0
                        {
                            best = best_of(
                                best,
                                match_at(
                                    src,
                                    check_at,
                                    s_back,
                                    cv_back as u32,
                                    &best,
                                    next_emit,
                                    s_limit,
                                ),
                            );
                        }
                    }
                }
            }

            // Update tables — keep s as new "current", push previous current
            // to "previous" slot.
            l_table[hash_l] = pack_entry(s, cand_l_entry);
            s_table[hash_s] = pack_entry(s, cand_s_entry);

            if best.length > 0 {
                break;
            }
            // SAFETY: next_s ≤ s_limit ⇒ next_s + INPUT_MARGIN_L3 ≤ src.len().
            cv = unsafe { load64(src, next_s) };
            s = next_s;
        }

        let start_idx = s + 1;
        s = best.s;
        let ent = if T5 { best.ent as usize } else { 0 };

        if d + (s - next_emit) > dst_limit {
            return (0, false);
        }
        let base = s;
        let offset = s - best.offset;
        let mut s_after = s + best.length;

        // Bail if match doesn't justify its encoding cost.
        if !best.rep
            && ent == 0
            && best.length <= 4
            && (offset > 65535
                || (offset > MAX_COPY1_OFFSET
                    && offset <= MAX_COPY2_OFFSET
                    && base - next_emit > MAX_COPY2_LITS))
        {
            s = start_idx + 1;
            if s >= s_limit {
                break 'outer;
            }
            // SAFETY: s ≤ s_limit ⇒ s + 8 ≤ src.len().
            cv = unsafe { load64(src, s) };
            continue;
        }

        // A length one past an encoding border costs a byte, so those matches
        // are shortened by one and the last byte is searched again.
        if ent > 0 {
            d += emit_entry(&mut dst[d..], &src[next_emit..base], ent - 1);
            ents = true;
            if S::ON {
                S::entry(ent - 1);
            }
        } else if best.rep {
            d += emit_literal(&mut dst[d..], &src[next_emit..base]);
            // One past the repeats of 1 byte costs a byte more: 30 bytes, or 26 in type 5.
            if best.length == if T5 { 26 } else { 30 } {
                best.length -= 1;
                s_after -= 1;
            }
            d += if T5 {
                emit_repeat_t5(&mut dst[d..], best.length)
            } else {
                emit_repeat(&mut dst[d..], best.length)
            };
        } else {
            let lits = &src[next_emit..base];
            if !lits.is_empty() {
                if offset <= MAX_COPY2_OFFSET {
                    let must_split_emit = lits.len() > MAX_COPY2_LITS
                        || offset < 64
                        || (offset <= MAX_COPY1_OFFSET && best.length > COPY2_LIT_MAX_LEN);
                    if must_split_emit {
                        d += emit_literal(&mut dst[d..], lits);
                        if best.length > 18 && best.length <= 64 && offset >= 64 {
                            // Size is equal. Prefer Copy2, since it decodes faster.
                            d += encode_copy2(&mut dst[d..], offset, best.length);
                        } else {
                            if best.length == 19 {
                                best.length -= 1;
                                s_after -= 1;
                            }
                            d += emit_copy(&mut dst[d..], offset, best.length);
                        }
                    } else if best.length > 11 {
                        // Emit the maximum-fused-Copy2 and let the next
                        // iteration find the residual match.
                        d += emit_copy_lits2(&mut dst[d..], lits, offset, 11);
                        s_after = best.s + 11;
                    } else {
                        d += emit_copy_lits2(&mut dst[d..], lits, offset, best.length);
                    }
                } else {
                    if best.length == 65 {
                        best.length -= 1;
                        s_after -= 1;
                    }
                    if lits.len() > MAX_COPY3_LITS {
                        d += emit_literal(&mut dst[d..], lits);
                        d += emit_copy(&mut dst[d..], offset, best.length);
                    } else {
                        d += emit_copy_lits3(&mut dst[d..], lits, offset, best.length);
                    }
                }
            } else if best.length > 18 {
                if offset <= MAX_COPY2_OFFSET {
                    if best.length <= 64 && offset >= 64 {
                        // Size is equal. Prefer Copy2, since it decodes faster.
                        d += encode_copy2(&mut dst[d..], offset, best.length);
                    } else {
                        if offset <= MAX_COPY1_OFFSET {
                            if best.length == 19 {
                                best.length -= 1;
                                s_after -= 1;
                            }
                        } else if best.length == 65 {
                            best.length -= 1;
                            s_after -= 1;
                        }
                        d += emit_copy(&mut dst[d..], offset, best.length);
                    }
                } else {
                    if best.length == 65 {
                        best.length -= 1;
                        s_after -= 1;
                    }
                    d += emit_copy(&mut dst[d..], offset, best.length);
                }
            } else {
                d += emit_copy(&mut dst[d..], offset, best.length);
            }
        }
        // Entries don't change the repeat offset.
        if ent == 0 {
            if S::ON {
                S::copy(base - s0, s_after - base, offset, best.rep);
            }
            repeat = offset;
        }

        s = s_after;
        next_emit = s;
        if s >= s_limit {
            break 'outer;
        }
        if d > dst_limit {
            return (0, false);
        }

        // Fill tables for the bytes consumed by the match.
        let mut i = start_idx;
        while i < s {
            // SAFETY: i < s ≤ s_limit ⇒ i + 8 ≤ src.len().
            let cv0 = unsafe { load64(src, i) };
            let long0 = hash8(cv0, L_TABLE_BITS) as usize;
            let short0 = hash4(cv0, S_TABLE_BITS) as usize;
            l_table[long0] = pack_entry(i, l_table[long0]);
            s_table[short0] = pack_entry(i, s_table[short0]);
            i += 1;
        }
        // SAFETY: s ≤ s_limit ⇒ s + 8 ≤ src.len().
        cv = unsafe { load64(src, s) };
    }

    // emitRemainder
    if next_emit < src.len() {
        let lit_len = src.len() - next_emit;
        if d + lit_len + emit_literal_size_n(lit_len) > dst_limit {
            return (0, false);
        }
        d += emit_literal(&mut dst[d..], &src[next_emit..]);
    }
    (d, ents)
}

/// Makes the entry of the phrase book at p the best match, if it scores better: the longest one of
/// the lowest number in its chain, or a shorter one that costs less. An entry starts at p and
/// doesn't extend back. Go's `entAt`.
#[inline]
fn ent_at(src: &[u8], ph: PhraseChains<'_>, p: usize, next_emit: usize, best: &mut Match) {
    // SAFETY: p ≤ s + 2 < s_limit + 2, so p + 8 ≤ src.len().
    let cv = unsafe { load64(src, p) };
    let ll = p - next_emit;
    let least = (p + entry_cost(ll, 0)) as i64;
    for e in ph.chain(cv) {
        let (idx, n) = (e.idx as usize, e.n as i64);
        // The chain goes on with entries of n bytes or fewer.
        if best.length != 0 && n - least <= best.score {
            return;
        }
        if !ph.is_at(e, src, p, cv) {
            continue;
        }
        let score = n - p as i64 - entry_cost(ll, idx) as i64;
        if score > -(p as i64) && (best.length == 0 || score > best.score) {
            *best = Match {
                offset: p,
                s: p,
                length: n as usize,
                score,
                rep: false,
                nextrep: false,
                ent: idx as u32 + 1,
            };
        }
    }
}

/// Scores m, a repeat in a block of type 5 if t5, which has no repeats of 26-29 bytes: they take
/// two.
#[inline]
fn score(m: &Match, next_emit: usize, t5: bool) -> i64 {
    let ll = (m.s - next_emit) as i64;
    let mut score =
        (m.length as i64) - (emit_literal_size_n(m.s - next_emit) as i64) - (m.s as i64);
    let offset = (m.s as i64) - (m.offset as i64);
    if m.rep {
        let split = t5 && m.length.wrapping_sub(26) < 4;
        return score - (emit_repeat_size(m.length) as i64) - i64::from(split);
    }
    if ll > 0 && offset > 1024 {
        // Fused-copy bonus: 1-4 lits free for Copy2, 0-3 free for Copy3.
        let fused_copy2 =
            ll <= MAX_COPY2_LITS as i64 && offset < 65536 + 63 && m.length <= COPY2_LIT_MAX_LEN;
        let fused_copy3 = ll <= MAX_COPY3_LITS as i64;
        if fused_copy2 || fused_copy3 {
            score += 1;
        }
    }
    if offset <= 0 {
        return i64::MIN;
    }
    score - (emit_copy_size(offset as usize, m.length) as i64)
}

#[inline]
fn match_at(
    src: &[u8],
    offset: usize,
    s: usize,
    first: u32,
    best: &Match,
    next_emit: usize,
    s_limit: usize,
) -> Match {
    // Filter out non-matches and same-offset retests, matching Go's guards.
    if (best.length != 0 && best.s.wrapping_sub(best.offset) == s.wrapping_sub(offset))
        || s.saturating_sub(offset) >= MAX_COPY3_OFFSET
        || s <= offset
        || offset + 4 > src.len()
    {
        return Match {
            offset,
            s,
            ..Match::default()
        };
    }
    // SAFETY: offset + 4 ≤ src.len() (checked).
    if unsafe { load32(src, offset) } != first {
        return Match {
            offset,
            s,
            ..Match::default()
        };
    }

    let mut m = Match {
        offset,
        s,
        length: 4 + offset,
        rep: false,
        ..Match::default()
    };
    let mut sx = s + 4;

    while sx < src.len() {
        if src.len() - sx < 8 {
            if src[sx] == src[m.length] {
                m.length += 1;
                sx += 1;
                continue;
            }
            break;
        }
        // SAFETY: sx + 8 ≤ src.len() (just checked).  m.length is in
        // [offset+4, offset+(s-offset)] ⊆ [0, src.len()) — same condition
        // we just verified for the src side.
        let diff = unsafe { load64(src, sx) ^ load64(src, m.length) };
        if diff != 0 {
            m.length += (diff.trailing_zeros() as usize) >> 3;
            break;
        }
        sx += 8;
        m.length += 8;
    }

    // Extend backwards.
    while m.s > next_emit && m.offset > 0 && src[m.offset - 1] == src[m.s - 1] {
        m.s -= 1;
        m.offset -= 1;
        m.length += 1;
    }
    m.length -= offset;

    m.score = score(&m, next_emit, false);
    if m.score <= -(m.s as i64) {
        m.length = 0;
    }
    if m.s + m.length < s_limit {
        const CHECKOFF: usize = 1;
        let a = m.s + m.length + CHECKOFF;
        let b = m.offset + m.length + CHECKOFF;
        if a + 4 <= src.len() && b + 4 <= src.len() {
            // SAFETY: both ranges checked.
            m.nextrep = unsafe { load32(src, a) == load32(src, b) };
        }
    }
    m
}

#[allow(clippy::too_many_arguments)]
#[inline]
fn match_at_repeat(
    src: &[u8],
    offset: usize,
    s: usize,
    first: u32,
    best: &Match,
    next_emit: usize,
    s_limit: usize,
    t5: bool,
) -> Match {
    if best.rep || s <= offset || offset + 4 > src.len() {
        return Match {
            offset,
            s,
            ..Match::default()
        };
    }
    const CHECKBYTES: usize = 3;
    let mask: u32 = (1 << (8 * CHECKBYTES)) - 1;
    // SAFETY: offset + 4 ≤ src.len() (checked above).
    if (unsafe { load32(src, offset) } & mask) != (first & mask) {
        return Match {
            offset,
            s,
            ..Match::default()
        };
    }

    let mut m = Match {
        offset,
        s,
        length: CHECKBYTES + offset,
        rep: true,
        ..Match::default()
    };
    let mut sx = s + CHECKBYTES;
    while sx < src.len() {
        if src.len() - sx < 8 {
            if src[sx] == src[m.length] {
                m.length += 1;
                sx += 1;
                continue;
            }
            break;
        }
        // SAFETY: sx + 8 ≤ src.len(), and m.length < sx because offset < s.
        let diff = unsafe { load64(src, sx) ^ load64(src, m.length) };
        if diff != 0 {
            m.length += (diff.trailing_zeros() as usize) >> 3;
            break;
        }
        sx += 8;
        m.length += 8;
    }
    while m.s > next_emit && m.offset > 0 && src[m.offset - 1] == src[m.s - 1] {
        m.s -= 1;
        m.offset -= 1;
        m.length += 1;
    }
    m.length -= offset;
    if m.s + m.length < s_limit {
        const CHECKOFF: usize = 1;
        let a = m.s + m.length + CHECKOFF;
        let b = m.offset + m.length + CHECKOFF;
        if a + 4 <= src.len() && b + 4 <= src.len() {
            // SAFETY: both ranges checked.
            m.nextrep = unsafe { load32(src, a) == load32(src, b) };
        }
    }
    m.score = score(&m, next_emit, t5);
    m
}

#[inline]
fn best_of(a: Match, b: Match) -> Match {
    if b.length == 0 {
        return a;
    }
    if a.length == 0 {
        return b;
    }
    if a.score > b.score {
        return a;
    }
    if b.score > a.score {
        return b;
    }
    // Tiebreaker: prefer earlier start, then a repeat candidate, then
    // smaller offset.
    if a.s != b.s {
        return if a.s < b.s { a } else { b };
    }
    if a.nextrep != b.nextrep {
        return if a.nextrep { a } else { b };
    }
    if a.offset > b.offset { a } else { b }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `s <= offset` is what keeps `m.length` behind `sx`, and so the
    /// `load64(src, m.length)` in bounds.
    #[test]
    fn match_at_repeat_rejects_offset_not_before_s() {
        let src = [0u8; 32];
        let m = match_at_repeat(
            &src,
            20,
            4,
            0,
            &Match::default(),
            0,
            src.len() - INPUT_MARGIN_L3,
            false,
        );
        assert_eq!(m.length, 0);
    }
}
